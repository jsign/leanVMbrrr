//! Upstream's polynomial commitment (`pcs`): the additive NTT, the prover's Merkle helpers
//! (`fiat_shamir_prover::merkle`), and whole commitments and openings of stacks.
//!
//!     cargo run --release --bin pcs -- <output directory>
//!
//! Every file is a sequence of little-endian `u64` words. An `E` is three words, `c0`, `c1`, then
//! `c2`, a digest four words, its bytes in order. A list is its count, one word, then its entries.
//!
//! The inputs are drawn from SplitMix64 (the reference algorithm: add `0x9E3779B97F4A7C15`, then
//! the two multiply-xorshift rounds), and every input is in the files except the stacks of
//! `open_*.bin`, which are made from a seed by `stack_words` below.
//!
//! `ntt.bin`, three lists:
//!
//! - twiddles: records `dim, layer, block, twiddle` of `AdditiveNttF64::standard(dim)`.
//! - inverse transforms: cases `dim, log_d, lanes`, then the `lanes << log_d` input words and the
//!   words `inverse_transform(.., lanes)` leaves.
//! - in-place encodes: cases `dim, log_d, lanes, log_inv_rate`, then the message,
//!   `lanes << (log_d - log_inv_rate)` words, and the `lanes << log_d` words
//!   `encode_interleaved_in_place(.., lanes, log_inv_rate)` leaves.
//!
//! `merkle.bin`, two lists:
//!
//! - `hash_words`: cases of a word list and its digest.
//! - `open`: cases `num_leaves, row_words`, the positions as a list, then the opening byte
//!   count (`u64`) and its pruned opening bytes zero-padded to whole words. The node `i` of level `l`
//!   is `hash_words([l, i, 0x6e6f6465])`, and word `j` of row `q` is `q << 32 | j << 8 | 0x5a`.
//!
//! `open_<log_n>_<log_inv_rate>.bin`: a stack committed with `whir::commit` + `ood::ood_sample`
//! then opened with `open_batch_mixed_whir_stacked`, as `lean_vm_core` drives them, on a
//! `ProverState` seeded with the IV and the public input:
//!
//! - `log_n, log_inv_rate, lanes, stack_seed`, then the IV and the public input, four words each;
//! - the point claims as a list, each `offset, variables`, its `variables` coordinates, and its
//!   claimed value (`E`);
//! - the ring-switched claims: `offset, count, variables`, then `count` points of `variables`
//!   coordinates each;
//! - the root `commit` sent (four words), and `ProverState::into_proof` as its byte count and its
//!   bytes, zero-padded to whole words.

use std::fs;
use std::path::Path;

use fiat_shamir_prover::ProverState;
use fiat_shamir_prover::merkle::{hash_words, open as open_paths};
use pcs::ntt::AdditiveNttF64;
use pcs::ood::ood_sample;
use pcs::stack_open::{RingSwitchClaim, RingSwitchOpen, StackClaim, open_batch_mixed_whir_stacked};
use pcs::whir::commit as whir_commit;
use primitives::field::{F64, F192};
use primitives::multilinear::mle_eval_par;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn words(&mut self, n: usize) -> Vec<F64> {
        (0..n).map(|_| F64(self.next())).collect()
    }

    fn elements(&mut self, n: usize) -> Vec<F192> {
        (0..n).map(|_| F192::new(self.next(), self.next(), self.next())).collect()
    }
}

struct Out(Vec<u8>);

impl Out {
    fn word(&mut self, value: u64) {
        self.0.extend(value.to_le_bytes());
    }

    fn words(&mut self, values: &[F64]) {
        for value in values {
            self.word(value.0);
        }
    }

    fn elements(&mut self, values: &[F192]) {
        for value in values {
            let [c0, c1, c2] = value.to_limbs();
            self.word(c0);
            self.word(c1);
            self.word(c2);
        }
    }

    fn bytes(&mut self, bytes: &[u8]) {
        self.0.extend(bytes);
        self.0.resize(self.0.len().next_multiple_of(8), 0);
    }

    fn write(&self, directory: &Path, name: &str) {
        fs::write(directory.join(name), &self.0).expect("write the vector");
        println!("{} ({} bytes)", directory.join(name).display(), self.0.len());
    }
}

fn ntt(directory: &Path) {
    let mut rng = SplitMix64(0x6e74_745f_7631);
    let mut out = Out(Vec::new());

    let mut records = Vec::new();
    for dim in [1usize, 2, 7, 12, 18, 33, 63] {
        let ntt = AdditiveNttF64::standard(dim);
        for layer in 0..dim {
            let mask = (1usize << layer) - 1;
            let blocks: Vec<usize> = if layer <= 6 {
                (0..=mask).collect()
            } else {
                let drawn: Vec<usize> = (0..3).map(|_| rng.next() as usize & mask).collect();
                [0, 1, 5, mask].into_iter().chain(drawn).collect()
            };
            for block in blocks {
                records.push([dim, layer, block, ntt.twiddle(layer, block).0 as usize]);
            }
        }
    }
    out.word(records.len() as u64);
    for record in &records {
        for &word in record {
            out.word(word as u64);
        }
    }

    let inverses = [
        (1usize, 1usize, 1usize),
        (3, 3, 2),
        (6, 6, 3),
        (10, 10, 8),
        (12, 12, 1),
        (9, 9, 48),
        (7, 7, 64),
        (11, 11, 2),
        (16, 16, 1),
    ];
    out.word(inverses.len() as u64);
    for (dim, log_d, lanes) in inverses {
        let ntt = AdditiveNttF64::standard(dim);
        let mut data = rng.words(lanes << log_d);
        for word in [dim, log_d, lanes] {
            out.word(word as u64);
        }
        out.words(&data);
        ntt.inverse_transform(&mut data, lanes);
        out.words(&data);
    }

    let encodes = [
        (1usize, 1usize, 1usize, 0usize),
        (1, 1, 1, 1),
        (2, 2, 2, 1),
        (3, 3, 3, 2),
        (4, 4, 8, 4),
        (5, 5, 48, 3),
        (6, 6, 64, 4),
        (7, 7, 1, 1),
        (7, 7, 3, 2),
        (8, 8, 2, 3),
        (9, 9, 48, 1),
        (10, 10, 64, 2),
        (12, 12, 8, 4),
        (13, 13, 3, 1),
        (16, 16, 1, 1),
        (15, 15, 3, 1),
        (12, 12, 64, 2),
        (11, 11, 48, 1),
        (17, 17, 2, 3),
        (14, 14, 8, 2),
        (12, 12, 2, 0),
    ];
    out.word(encodes.len() as u64);
    for (dim, log_d, lanes, rate) in encodes {
        let ntt = AdditiveNttF64::standard(dim);
        let message = rng.words((lanes << log_d) >> rate);
        let mut data = vec![F64(0); lanes << log_d];
        data[..message.len()].copy_from_slice(&message);
        ntt.encode_interleaved_in_place(&mut data, lanes, rate);
        for word in [dim, log_d, lanes, rate] {
            out.word(word as u64);
        }
        out.words(&message);
        out.words(&data);
    }
    out.write(directory, "ntt.bin");
}

fn merkle(directory: &Path) {
    let mut rng = SplitMix64(0x6d65_726b_6c65);
    let mut out = Out(Vec::new());

    let lengths = [0usize, 1, 2, 4, 16, 17, 18, 33, 34, 35, 64];
    out.word(lengths.len() as u64);
    for length in lengths {
        let words: Vec<u64> = (0..length).map(|_| rng.next()).collect();
        let digest = hash_words(words.iter().copied());
        out.word(length as u64);
        for &word in &words {
            out.word(word);
        }
        out.bytes(&digest);
    }

    let cases = [
        (1usize, 4usize),
        (2, 1),
        (8, 64),
        (64, 5),
        (1024, 32),
        (16, 3),
    ];
    out.word(cases.len() as u64);
    for (num_leaves, row_words) in cases {
        let mut positions: Vec<usize> = (0..7).map(|_| rng.next() as usize % num_leaves).collect();
        positions.extend([0, num_leaves - 1, positions[0]]);
        let node = |level: usize, i: usize| hash_words([level as u64, i as u64, 0x6e6f_6465]);
        let row = |q: usize| (0..row_words).map(move |j| (q as u64) << 32 | (j as u64) << 8 | 0x5a);
        let opening = open_paths(num_leaves, &positions, node, row);
        for word in [num_leaves, row_words, positions.len()] {
            out.word(word as u64);
        }
        for &position in &positions {
            out.word(position as u64);
        }
        out.word(opening.len() as u64);
        out.bytes(&opening);
    }
    out.write(directory, "merkle.bin");
}

/// The stack the module header describes.
fn stack_words(seed: u64, len: usize) -> Vec<F64> {
    let mut rng = SplitMix64(seed);
    let mut words = vec![F64(0); len];
    for b in 0..len / 64 {
        let kind = rng.next() % 8;
        for i in 0..64 {
            words[64 * b + i] = match kind {
                0 => F64(0),
                1 if b == 0 => F64(0),
                1 => words[64 * (b - 1) + i],
                2 => F64(rng.next() & 0xFF),
                _ => F64(rng.next()),
            };
        }
    }
    words
}

fn eval_slice(stack: &[F64], offset: usize, point: &[F192]) -> F192 {
    let len = 1usize << point.len();
    let start = offset.min(stack.len());
    let end = (offset + len).min(stack.len());
    let slice = &stack[start..end];
    if slice.len() == len {
        mle_eval_par(slice, point)
    } else if slice.is_empty() {
        F192::ZERO
    } else {
        let mut padded = vec![F64::ZERO; len];
        padded[..slice.len()].copy_from_slice(slice);
        mle_eval_par(&padded, point)
    }
}

fn point_claims(rng: &mut SplitMix64, stack: &[F64], log_n: usize, lanes: usize, ring: (usize, usize)) -> Vec<StackClaim> {
    let lane_vars = log_n - 6;
    let (lane_block, n) = (1usize << lane_vars, 1usize << log_n);
    let (used, last) = (lanes * lane_block, (lanes - 1) * lane_block);
    let separated = rng.elements(10);
    let shared = rng.elements(lane_vars);
    let mut shapes: Vec<(usize, usize, Option<Vec<F192>>)> = vec![
        (1024, 10, Some(separated.clone())),
        (6144, 10, Some(separated)),
        (last, lane_vars, Some(shared.clone())),
        (0, lane_vars, Some(shared)),
        (last, lane_vars, None),
        (8, 3, None),
        (8, 3, None),
        (0, 0, None),
        (last + 4, 2, None),
        (0, lane_vars + 1, None),
        (0, lane_vars + 2, None),
        (0, log_n, None),
    ];
    if ring.1 > 0 {
        shapes.push((ring.0, ring.1, None));
        shapes.push((ring.0, ring.1, None));
    }
    for k in 0..24 {
        let vars = lane_vars - (rng.next() % 4) as usize;
        let offset = (rng.next() as usize % (n >> vars)) << vars;
        let point = (k % 6 == 5).then(|| {
            let mut point = vec![F192::ZERO; vars];
            point[0] = rng.elements(1)[0];
            point
        });
        shapes.push((offset, vars, point));
    }
    let past = used.next_multiple_of(1 << (lane_vars - 1));
    shapes.push((past, lane_vars - 1, None));
    shapes
        .into_iter()
        .filter(|&(offset, vars, _)| offset + (1 << vars) <= n)
        .map(|(offset, vars, point)| {
            let low_point = point.unwrap_or_else(|| rng.elements(vars));
            let value = eval_slice(stack, offset, &low_point);
            StackClaim::Point {
                offset,
                low_point,
                value,
            }
        })
        .collect()
}

/// `log_n, log_inv_rate, lanes, (ring offset, ring variables, ring points)`.
const CASES: [(usize, usize, usize, (usize, usize, usize)); 12] = [
    (16, 1, 5, (0, 10, 1)),
    (16, 2, 64, (4096, 12, 2)),
    (16, 3, 1, (0, 0, 0)),
    (16, 4, 13, (2048, 11, 1)),
    (17, 1, 37, (8192, 13, 1)),
    (17, 2, 3, (64, 6, 1)),
    (17, 3, 64, (0, 17, 1)),
    (17, 4, 2, (0, 0, 0)),
    (18, 1, 20, (3 * 16384, 14, 1)),
    (18, 2, 64, (512, 9, 2)),
    (18, 3, 7, (4096, 12, 1)),
    (18, 4, 1, (272, 4, 1)),
];

fn open_case(directory: &Path, case: (usize, usize, usize, (usize, usize, usize))) {
    let (log_n, log_inv_rate, lanes, (ring_offset, ring_vars, ring_count)) = case;
    let mut rng = SplitMix64(0x7063_735f_6f70 ^ (log_n << 8 | log_inv_rate) as u64);
    let stack_seed = rng.next();
    let iv: [u64; 4] = std::array::from_fn(|_| rng.next());
    let public_input: [u64; 4] = std::array::from_fn(|_| rng.next());
    let stack = stack_words(stack_seed, lanes << (log_n - 6));
    let claims = point_claims(&mut rng, &stack, log_n, lanes, (ring_offset, ring_vars));
    let ring_points: Vec<Vec<F192>> = (0..ring_count).map(|_| rng.elements(ring_vars)).collect();
    let ring = RingSwitchOpen {
        offset: ring_offset,
        claims: ring_points
            .iter()
            .map(|p| RingSwitchClaim {
                suffix_point: p.clone(),
                s_hat_v: None,
            })
            .collect(),
    };

    let cfg = verifier::derive_config(log_n, log_inv_rate).expect("whir config");
    let mut state = ProverState::new(iv, public_input);
    let (commitment, prover_data) = whir_commit(&stack, log_n, log_inv_rate);
    state.add_root(&commitment.root);
    let ood = ood_sample(&mut state, &stack, log_n);
    let all_claims = [claims.as_slice(), &[ood]].concat();
    open_batch_mixed_whir_stacked(&mut state, log_n, stack, prover_data, &cfg, &all_claims, &ring);
    let wire = state.into_proof();

    let mut out = Out(Vec::new());
    for word in [log_n, log_inv_rate, lanes] {
        out.word(word as u64);
    }
    out.word(stack_seed);
    for &word in iv.iter().chain(&public_input) {
        out.word(word);
    }
    out.word(claims.len() as u64);
    for claim in &claims {
        let StackClaim::Point {
            offset,
            low_point,
            value,
        } = claim;
        out.word(*offset as u64);
        out.word(low_point.len() as u64);
        out.elements(low_point);
        out.elements(&[*value]);
    }
    for word in [ring.offset, ring_points.len(), ring_vars] {
        out.word(word as u64);
    }
    for point in &ring_points {
        out.elements(point);
    }
    assert!(wire.len() >= 32);
    out.bytes(&commitment.root);
    out.word(wire.len() as u64);
    out.bytes(&wire);
    out.write(directory, &format!("open_{log_n}_{log_inv_rate}.bin"));
}

fn main() {
    let arguments: Vec<String> = std::env::args().collect();
    let [_, directory] = arguments.as_slice() else {
        eprintln!("usage: pcs <output directory>");
        std::process::exit(2);
    };
    let directory = Path::new(directory);
    fs::create_dir_all(directory).expect("create the directory");
    ntt(directory);
    merkle(directory);
    for case in CASES {
        open_case(directory, case);
    }
}
