//! A scripted run of upstream's prover transcript (`fiat_shamir_prover::ProverState`).
//!
//!     cargo run --release --bin prover_transcript -- <output directory>
//!
//! Every number is little-endian. An `E` is its two limbs, `c0` then `c1`.
//!
//! `script.bin`: the seed, the IV then the public input, 32 bytes each, then operations until the
//! end of the file, each a tag byte and its payload:
//!
//! - `1` add_scalar: the `E` sent.
//! - `2` sample: the `E` drawn.
//! - `3` grind: the bits, one byte.
//! - `4` add_round_poly: the coefficient count, one byte, whether the eq weight was factored out,
//!   one byte, then the coefficients.
//! - `5` add_root: the 32 bytes of the root.
//! - `6` grind_sample: the bits, one byte, a mask, one byte, then the `E` drawn. A challenge is
//!   usable when `c0 & mask == 0`.
//!
//! `stream.bin`: the scalar stream of the proof the run leaves, an `E` each.

use std::fs;
use std::path::Path;

use fiat_shamir_prover::{ProverState, Sequential};
use verifier::E;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn element(&mut self) -> E {
        E::new(self.next(), self.next())
    }
}

fn put_e(out: &mut Vec<u8>, value: E) {
    out.extend(value.c0.to_le_bytes());
    out.extend(value.c1.to_le_bytes());
}

/// The grind sizes: mostly short searches, and a few long enough to run on the pool.
fn grind_bits(rng: &mut SplitMix64, step: u32) -> u8 {
    match step % 97 {
        13 => 16,
        41 => 18,
        77 => 20,
        _ => 1 + (rng.next() % 13) as u8,
    }
}

fn main() {
    let arguments: Vec<String> = std::env::args().collect();
    let [_, directory] = arguments.as_slice() else {
        eprintln!("usage: prover_transcript <output directory>");
        std::process::exit(2);
    };
    let directory = Path::new(directory);
    fs::create_dir_all(directory).expect("create the directory");

    let mut rng = SplitMix64(0x7472_616e_7363);
    let iv: [u64; 4] = std::array::from_fn(|_| rng.next());
    let public_input: [u64; 4] = std::array::from_fn(|_| rng.next());
    let mut out: Vec<u8> = iv.iter().chain(&public_input).flat_map(|word| word.to_le_bytes()).collect();
    let mut state = ProverState::<E, Sequential>::new(iv, public_input);

    // A grind is followed by a challenge, so the operation after one that may grind is a sample.
    let mut after_grind = false;
    for step in 0..1200u32 {
        let choice = if after_grind { 2 } else { 1 + rng.next() % 6 };
        after_grind = false;
        out.push(choice as u8);
        match choice {
            1 => {
                let value = rng.element();
                state.add_scalar(value);
                put_e(&mut out, value);
            }
            2 => put_e(&mut out, state.sample()),
            3 => {
                let bits = grind_bits(&mut rng, step);
                state.grind(u32::from(bits));
                out.push(bits);
                after_grind = true;
            }
            4 => {
                // Up to 20 coefficients: a round of degree above 8 grinds.
                let count = 2 + (rng.next() % 19) as usize;
                let eq = rng.next() % 2 == 1;
                let coefficients: Vec<E> = (0..count).map(|_| rng.element()).collect();
                state.add_round_poly(&coefficients, eq);
                out.push(count as u8);
                out.push(u8::from(eq));
                for &coefficient in &coefficients {
                    put_e(&mut out, coefficient);
                }
                after_grind = true;
            }
            5 => {
                let root: [u8; 32] = std::array::from_fn(|_| rng.next() as u8);
                state.add_root(&root);
                out.extend(root);
            }
            _ => {
                let bits = 1 + (rng.next() % 10) as u8;
                let mask = [0u8, 1, 3, 7][(rng.next() % 4) as usize];
                let challenge = state.grind_sample(u32::from(bits), |c: E| c.c0 & u64::from(mask) == 0);
                out.push(bits);
                out.push(mask);
                put_e(&mut out, challenge);
            }
        }
    }
    out.push(2);
    put_e(&mut out, state.sample());

    // Only scalars were written (no Merkle openings), so the raw proof is the stream bytes.
    let stream = state.into_proof();
    assert_eq!(stream.len() % 16, 0);
    for (name, bytes) in [("script.bin", &out), ("stream.bin", &stream)] {
        fs::write(directory.join(name), bytes).expect("write the vector");
        println!("{} ({} bytes)", directory.join(name).display(), bytes.len());
    }
}
