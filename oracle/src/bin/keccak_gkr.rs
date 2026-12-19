//! Upstream's Keccak GKR reduction (`keccak_gkr`), on batches of random, all-zero and
//! partly filled inputs, and whole batch proofs that `verifier::verify_keccak_batch` accepts.
//!
//!     cargo run --release --bin keccak_gkr -- <output directory>
//!
//! Every number is little-endian `u64` words. An `E` is three words, `c0`, `c1`, then `c2`, and a
//! `K` one.
//!
//! `reduction_d<depth>_n<instances>.bin`, one file per case (`_zero` when every input is the
//! all-zero state), a run of `Witness::prove` on a transcript that binds the output claim alone:
//!
//! - `instances`, `depth`, `n_log`, `stack_log`;
//! - the transcript's seed: the IV, `keccak256(b"keccak-gkr-vectors")`, as four words, then the
//!   public input, four words: `n_log`, `depth`, `log_inv_rate = 1` and zero;
//! - the inputs, `instances` states of 25 words, instance after instance;
//! - the committed block, `2^stack_log` words of `K`: slot `s` of instance `i` at `s * n + i`. The
//!   first `slots * n` are what `Witness::write_committed` writes, the rest random words that ride
//!   the spare slots, which the openings fold;
//! - the output claim: the instance point (`n_log` `E`), the lane point (`LANE_BITS` = 5 `E`),
//!   the block weights count (`u64`) and weights (`E` each), and the claimed output `value` (`E`).
//!   Before the reduction the transcript samples `instance` and `lanes` and binds `output.value`;
//! - the stream the transcript holds after the reduction, from its first scalar: its count (`u64`),
//!   then the scalars (`E` each);
//! - the opening: its point's count (`u64`), coordinates (`E` each), and its 64 slice values (`E`
//!   each).
//!
//! `batch_d<depth>_n<instances>.bin`, a whole proof of a batch proved alone, as
//! `benches/hash_batch.rs` makes it at `log_inv_rate = 1` (commitment, OOD sample, output claim,
//! reduction, ring switch and opening), which `verifier::verify_keccak_batch` accepts:
//!
//! - `instances`, `depth`, `n_log`, `stack_log`, `log_inv_rate`;
//! - the IV, `keccak256(b"keccak-gkr-batch-vectors")`, four words;
//! - the inputs and the committed block, as above;
//! - the proof bytes: its byte count (`u64`), then the bytes, zero-padded to whole words.

use std::fs;
use std::path::Path;

use fiat_shamir_prover::ProverState;
use keccak_gkr::{OutputClaim, Shape, Witness};
use pcs::ood::ood_sample;
use pcs::stack_open::open_batch_mixed_whir_stacked;
use pcs::whir::commit as whir_commit;
use primitives::field::{F64, F192};
use primitives::hash::STATE_LANES;
use verifier::keccak::LANE_BITS;

const REDUCTION_LABEL: &[u8] = b"keccak-gkr-vectors";
const BATCH_LABEL: &[u8] = b"keccak-gkr-batch-vectors";
const LOG_INV_RATE: usize = 1;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn element(&mut self) -> F192 {
        F192::new(self.next(), self.next(), self.next())
    }
}

#[derive(Clone, Copy)]
enum Inputs {
    Random,
    Zero,
}

struct Out(Vec<u8>);

impl Out {
    fn word(&mut self, value: u64) {
        self.0.extend(value.to_le_bytes());
    }

    fn words(&mut self, values: &[u64]) {
        for &value in values {
            self.word(value);
        }
    }

    fn elements(&mut self, values: &[F192]) {
        for value in values {
            self.words(&value.to_limbs());
        }
    }

    fn stream(&mut self, bytes: &[u8]) {
        assert_eq!(bytes.len() % 24, 0);
        self.0.extend(bytes);
    }
}

fn batch_transcript(label: &[u8], shape: Shape, log_inv_rate: usize) -> ProverState {
    let iv = verifier::Digest(primitives::hash::hash(label)).words();
    let statement = [shape.n_log(), shape.depth(), log_inv_rate, 0].map(|w| w as u64);
    ProverState::new(iv, statement)
}

struct Batch {
    shape: Shape,
    states: Vec<[u64; STATE_LANES]>,
    committed: Vec<F64>,
    witness: Witness,
}

fn batch(rng: &mut SplitMix64, instances: usize, depth: usize, inputs: Inputs) -> Batch {
    let shape = Shape::new(instances, depth);
    let states: Vec<[u64; STATE_LANES]> = (0..instances)
        .map(|_| match inputs {
            Inputs::Random => std::array::from_fn(|_| rng.next()),
            Inputs::Zero => [0; STATE_LANES],
        })
        .collect();
    let mut committed = vec![F64(0); 1 << shape.stack_log()];
    let used = shape.slots() * shape.n();
    // SAFETY: `write_committed` writes every element of `committed[..used]`.
    unsafe {
        Witness::write_committed(
            shape,
            &states,
            primitives::as_uninit_mut(&mut committed[..used]),
        );
    }
    for word in &mut committed[used..] {
        *word = F64(rng.next());
    }
    let witness = Witness::from_committed(shape, states.len(), &committed);
    Batch {
        shape,
        states,
        committed,
        witness,
    }
}

impl Batch {
    fn header(&self, out: &mut Out) {
        let shape = self.shape;
        out.words(
            &[
                self.states.len(),
                shape.depth(),
                shape.n_log(),
                shape.stack_log(),
            ]
            .map(|w| w as u64),
        );
    }

    fn data(&self, out: &mut Out) {
        for state in &self.states {
            out.words(state);
        }
        for word in &self.committed {
            out.word(word.0);
        }
    }
}

fn reduction(
    directory: &Path,
    rng: &mut SplitMix64,
    instances: usize,
    depth: usize,
    inputs: Inputs,
    with_block_weights: bool,
) {
    let batch = batch(rng, instances, depth, inputs);
    let shape = batch.shape;
    let mut out = Out(Vec::new());
    batch.header(&mut out);
    out.words(&verifier::Digest(primitives::hash::hash(REDUCTION_LABEL)).words());
    out.words(&[shape.n_log(), shape.depth(), LOG_INV_RATE, 0].map(|w| w as u64));
    batch.data(&mut out);

    let mut ps = batch_transcript(REDUCTION_LABEL, shape, LOG_INV_RATE);
    let instance = ps.sample_vec(shape.n_log());
    let lanes = ps.sample_vec(LANE_BITS);
    let mut output = OutputClaim::of_inputs(shape, &batch.states, instance.clone(), &lanes);
    if with_block_weights {
        for w in &mut output.block_weights {
            *w = rng.element();
        }
    }
    ps.add_scalar(output.value);
    let opening = batch.witness.prove(&mut ps, &batch.committed, &output);
    out.elements(&instance);
    out.elements(&lanes);
    out.word(output.block_weights.len() as u64);
    out.elements(&output.block_weights);
    out.elements(&[output.value]);

    let stream = ps.into_proof();
    assert_eq!(stream.len() % 24, 0);
    let scalars = stream.len() / 24;
    out.word(scalars as u64);
    out.stream(&stream);
    out.word(opening.point.len() as u64);
    out.elements(&opening.point);
    assert_eq!(opening.slices.len(), 64);
    out.elements(&opening.slices);

    let suffix = match (inputs, with_block_weights) {
        (Inputs::Zero, _) => "_zero",
        (Inputs::Random, true) => "_bw",
        (Inputs::Random, false) => "",
    };
    let name = format!("reduction_d{depth}_n{instances}{suffix}.bin");
    fs::write(directory.join(&name), &out.0).expect("write the vector");
    println!("{name}: {} bytes, {scalars} scalars", out.0.len());
}

fn batch_proof(directory: &Path, rng: &mut SplitMix64, instances: usize, depth: usize) {
    let mut batch = batch(rng, instances, depth, Inputs::Random);
    let shape = batch.shape;
    let held = shape.committed_len();
    batch.committed[held..].fill(F64::ZERO);
    let mut out = Out(Vec::new());
    batch.header(&mut out);
    out.word(LOG_INV_RATE as u64);
    let iv = primitives::hash::hash(BATCH_LABEL);
    out.words(&verifier::Digest(iv).words());
    batch.data(&mut out);

    let config = verifier::derive_config(shape.stack_log(), LOG_INV_RATE).expect("whir config");
    let mut ps = batch_transcript(BATCH_LABEL, shape, LOG_INV_RATE);
    let (commitment, prover_data) = whir_commit(&batch.committed[..held], shape.stack_log(), LOG_INV_RATE);
    ps.add_root(&commitment.root);
    let ood = ood_sample(&mut ps, &batch.committed[..held], shape.stack_log());
    let instance = ps.sample_vec(shape.n_log());
    let lanes = ps.sample_vec(LANE_BITS);
    let output = OutputClaim::of_inputs(shape, &batch.states, instance, &lanes);
    ps.add_scalar(output.value);
    let opening = batch.witness.prove(&mut ps, &batch.committed, &output);
    let ring = opening.into_pcs_claims(0);
    let mut committed = batch.committed;
    committed.truncate(held);
    open_batch_mixed_whir_stacked(&mut ps, shape.stack_log(), committed, prover_data, &config, &[ood], &ring);
    let bytes = ps.into_proof();
    verifier::verify_keccak_batch(&iv, shape.n_log(), shape.depth(), LOG_INV_RATE, &bytes)
        .expect("the batch proof verifies");

    out.word(bytes.len() as u64);
    let mut padded = bytes.clone();
    padded.resize(bytes.len().div_ceil(8) * 8, 0);
    out.0.extend(&padded);

    let name = format!("batch_d{depth}_n{instances}.bin");
    fs::write(directory.join(&name), &out.0).expect("write the vector");
    println!("{name}: {} bytes, {} proof bytes", out.0.len(), bytes.len());
}

fn main() {
    let arguments: Vec<String> = std::env::args().collect();
    let [_, directory] = arguments.as_slice() else {
        eprintln!("usage: keccak_gkr <output directory>");
        std::process::exit(2);
    };
    let directory = Path::new(directory);
    fs::create_dir_all(directory).expect("create the directory");

    let mut rng = SplitMix64(0x6b65_6363_616b_676b);
    reduction(directory, &mut rng, 512, 12, Inputs::Random, false);
    reduction(directory, &mut rng, 1024, 12, Inputs::Random, false);
    reduction(directory, &mut rng, 1024, 12, Inputs::Random, true);
    reduction(directory, &mut rng, 4096, 12, Inputs::Random, false);
    reduction(directory, &mut rng, 1024, 12, Inputs::Zero, false);
    reduction(directory, &mut rng, 2600, 12, Inputs::Random, false);
    reduction(directory, &mut rng, 0, 12, Inputs::Random, false);
    reduction(directory, &mut rng, 1100, 6, Inputs::Random, false);
    reduction(directory, &mut rng, 600, 8, Inputs::Random, false);
    reduction(directory, &mut rng, 300, 24, Inputs::Random, false);
    reduction(directory, &mut rng, 300, 1, Inputs::Random, false);

    batch_proof(directory, &mut rng, 1024, 12);
    batch_proof(directory, &mut rng, 600, 8);
}
