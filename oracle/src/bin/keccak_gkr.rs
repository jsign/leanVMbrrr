//! Upstream's Keccak GKR reduction (`stable_keccak_gkr`), on batches of random, all-zero and
//! partly filled inputs, and whole batch proofs that `verifier::verify_keccak_batch` accepts.
//!
//!     cargo run --release --bin keccak_gkr -- <output directory>
//!
//! Every number is a little-endian `u64` word. An `E` is two words, `c0` then `c1`, and a `K` one.
//!
//! `reduction_d<depth>_n<instances>.bin`, one file per case (`_zero` when every input is the
//! all-zero state), a run of `Witness::prove` on a transcript that binds the output claim alone:
//!
//! - `instances`, `depth`, `n_log`, `stack_log`;
//! - the transcript's seed: the IV, `keccak256(b"keccak-gkr-vectors")`, as four words, then the
//!   public input, four words: `n_log`, `depth`, `log_inv_rate = 1` and zero (what
//!   `batch_bench::batch_transcript` binds);
//! - the inputs, `instances` states of 25 words, instance after instance;
//! - the committed block, `2^stack_log` words of `K`: slot `s` of instance `i` at `s * n + i`. The
//!   first `slots * n` are what `Witness::generate` writes, the rest random words that ride the
//!   spare slots, which the openings fold;
//! - the output claim: the instance point, `n_log` `E`, and the 25 output lanes there, `E` each.
//!   Before the reduction the transcript grinds `grinding_bits(n_log)`, samples the point, and
//!   binds the lanes (`batch_bench::output_claim`);
//! - the stream the transcript holds after the reduction, from its first scalar: its count, then
//!   the scalars;
//! - the openings: whether a committed output is opened (0 or 1), its point's count and
//!   coordinates, then the inputs' point's count and coordinates. Their values are the stream's:
//!   the scalar the output opening sends, and its last 64.
//!
//! `batch_d<depth>_n<instances>.bin`, a whole proof of a batch proved alone, as
//! `batch_bench::run` makes it at `log_inv_rate = 1` (commitment, output claim, reduction, ring
//! switch and opening), which `verifier::verify_keccak_batch` accepts:
//!
//! - `instances`, `depth`, `n_log`, `stack_log`, `log_inv_rate`;
//! - the IV, `keccak256(b"keccak-gkr-batch-vectors")`, four words;
//! - the inputs and the committed block, as above;
//! - the proof as `Proof::to_bytes` writes it: its byte count, then the bytes, zero-padded to
//!   whole words. Its stream starts with the root's two scalars, the OOD sample's nonce and
//!   value, the instance's nonce and the 25 output lanes, then the reduction's scalars.

use std::fs;
use std::path::Path;

use fiat_shamir_prover::grinding_bits;
use stable_keccak_gkr::{Openings, OutputClaim, Shape, Witness};
use stable_primitives::field::{F64, F128, F128Unreduced};
use stable_primitives::hash::STATE_LANES;
use stable_primitives::multilinear::eq_table;
use stable_primitives::transcript::ProverState;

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
}

/// How a case's inputs are drawn.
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

    fn elements(&mut self, values: &[F128]) {
        for value in values {
            self.words(&value.to_limbs());
        }
    }

    fn stream(&mut self, bytes: &[u8]) {
        assert_eq!(bytes.len() % 16, 0);
        self.0.extend(bytes);
    }
}

/// Copied from `crates/stable_prover/keccak_gkr/src/batch_bench.rs`, lines 104 to 108
/// (`batch_transcript`), which is `pub(crate)`.
fn batch_transcript(label: &[u8], shape: Shape, log_inv_rate: usize) -> ProverState {
    let iv = verifier::Digest(stable_primitives::hash::hash(label)).words();
    let statement = [shape.n_log(), shape.depth(), log_inv_rate, 0].map(|w| w as u64);
    ProverState::new(iv, statement)
}

/// Copied from `crates/stable_prover/keccak_gkr/src/batch_bench.rs`, lines 112 to 141
/// (`output_claim`), which is `pub(crate)`.
fn output_claim(ps: &mut ProverState, shape: Shape, inputs: &[[u64; STATE_LANES]]) -> OutputClaim {
    ps.grind(grinding_bits(shape.n_log() as u128));
    let instance = ps.sample_vec(shape.n_log());
    let permute = |mut state: [u64; STATE_LANES]| {
        stable_primitives::hash::keccak_f(&mut state);
        state
    };
    let padding = permute([0; STATE_LANES]);
    let eq = eq_table(&instance);
    let lanes = stable_parallel::fold_reduce(
        shape.n(),
        || [F128Unreduced::ZERO; STATE_LANES],
        |acc, i| {
            let output = inputs.get(i).map_or(padding, |&x| permute(x));
            for (acc, word) in acc.iter_mut().zip(output) {
                *acc ^= eq[i].mul_base_unreduced(F64(word));
            }
        },
        |mut a, b| {
            for (a, b) in a.iter_mut().zip(b) {
                *a ^= b;
            }
            a
        },
    );
    OutputClaim {
        instance,
        lanes: lanes.map(F128Unreduced::reduce),
    }
}

/// Copied from `crates/stable_prover/keccak_gkr/src/batch_bench.rs`, lines 145 to 148
/// (`open_commitment`), which is `pub(crate)`.
fn open_commitment(
    ps: &mut ProverState,
    committed: stable_pcs::Committed,
    stack: Vec<F64>,
    openings: Openings,
) {
    let (ring, outputs) = openings.into_pcs_claims(0);
    stable_pcs::open(ps, committed, stack, outputs.as_slice(), &ring);
}

/// The inputs of a case, and its committed block: what `Witness::generate` writes, then random
/// words in the spare slots.
fn batch(rng: &mut SplitMix64, instances: usize, depth: usize, inputs: Inputs) -> Batch {
    let shape = Shape::new(instances, depth);
    let states: Vec<[u64; STATE_LANES]> = (0..instances)
        .map(|_| match inputs {
            Inputs::Random => std::array::from_fn(|_| rng.next()),
            Inputs::Zero => [0; STATE_LANES],
        })
        .collect();
    let mut committed = vec![F64(0); 1 << shape.stack_log()];
    stable_keccak_gkr::commit_states(shape, &states, &mut committed[..shape.slots() * shape.n()]);
    for word in &mut committed[shape.slots() * shape.n()..] {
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

struct Batch {
    shape: Shape,
    states: Vec<[u64; STATE_LANES]>,
    committed: Vec<F64>,
    witness: Witness,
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
) {
    let batch = batch(rng, instances, depth, inputs);
    let shape = batch.shape;
    let mut out = Out(Vec::new());
    batch.header(&mut out);
    out.words(&verifier::Digest(stable_primitives::hash::hash(REDUCTION_LABEL)).words());
    out.words(&[shape.n_log(), shape.depth(), LOG_INV_RATE, 0].map(|w| w as u64));
    batch.data(&mut out);

    let mut ps = batch_transcript(REDUCTION_LABEL, shape, LOG_INV_RATE);
    let output = output_claim(&mut ps, shape, &batch.states);
    ps.add_scalars(&output.lanes);
    let openings = batch.witness.prove(&mut ps, &batch.committed, &output);
    out.elements(&output.instance);
    out.elements(&output.lanes);
    // Only scalars were sent (no Merkle openings), so the raw proof is the stream.
    let stream = ps.into_proof();
    assert_eq!(stream.len() % 16, 0);
    let scalars = stream.len() / 16;
    out.word(scalars as u64);
    out.stream(&stream);
    match &openings.outputs {
        Some(point) => {
            out.words(&[1, point.len() as u64]);
            out.elements(point);
        }
        None => out.words(&[0, 0]),
    }
    out.word(openings.inputs.len() as u64);
    out.elements(&openings.inputs);

    let suffix = match inputs {
        Inputs::Random => "",
        Inputs::Zero => "_zero",
    };
    let name = format!("reduction_d{depth}_n{instances}{suffix}.bin");
    fs::write(directory.join(&name), &out.0).expect("write the vector");
    println!("{name}: {} bytes, {scalars} scalars", out.0.len());
}

/// A whole batch proof, as `batch_bench::run` makes it (lines 37 to 45), checked by upstream's
/// verifier before it is written.
fn batch_proof(directory: &Path, rng: &mut SplitMix64, instances: usize, depth: usize) {
    let mut batch = batch(rng, instances, depth, Inputs::Random);
    let shape = batch.shape;
    // Words past `committed_len` are not part of the commitment and remain zero.
    batch.committed[shape.committed_len()..].fill(F64::ZERO);
    let held = &batch.committed[..shape.committed_len()];
    let mut out = Out(Vec::new());
    batch.header(&mut out);
    out.word(LOG_INV_RATE as u64);
    let iv = stable_primitives::hash::hash(BATCH_LABEL);
    out.words(&verifier::Digest(iv).words());
    batch.data(&mut out);

    let mut ps = batch_transcript(BATCH_LABEL, shape, LOG_INV_RATE);
    let commitment = stable_pcs::commit(&mut ps, held, shape.stack_log(), LOG_INV_RATE);
    let output = output_claim(&mut ps, shape, &batch.states);
    ps.add_scalars(&output.lanes);
    let openings = batch.witness.prove(&mut ps, &batch.committed, &output);
    open_commitment(&mut ps, commitment, held.to_vec(), openings);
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
    // The VM's depth: one block, two, eight.
    reduction(directory, &mut rng, 512, 12, Inputs::Random);
    reduction(directory, &mut rng, 1024, 12, Inputs::Random);
    reduction(directory, &mut rng, 4096, 12, Inputs::Random);
    // Every state the padding block's, written as inputs.
    reduction(directory, &mut rng, 1024, 12, Inputs::Zero);
    // Fewer inputs than the batch: a partial block, and padding blocks after it; then no input
    // at all, the padding block alone.
    reduction(directory, &mut rng, 2600, 12, Inputs::Random);
    reduction(directory, &mut rng, 0, 12, Inputs::Random);
    // Other depths: four segments, three (a segment index past the last), one (no committed
    // output), and twenty-four (a slot index of ten variables).
    reduction(directory, &mut rng, 1100, 6, Inputs::Random);
    reduction(directory, &mut rng, 600, 8, Inputs::Random);
    reduction(directory, &mut rng, 300, 24, Inputs::Random);
    reduction(directory, &mut rng, 300, 1, Inputs::Random);

    batch_proof(directory, &mut rng, 1024, 12);
    batch_proof(directory, &mut rng, 600, 8);
}
