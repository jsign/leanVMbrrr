//! The field, Keccak and sponge vectors, computed by upstream's code.
//!
//!     cargo run --release --bin primitives -- <output directory>
//!
//! Every number is little-endian. An `E` is its three limbs, `c0`, `c1`, then `c2`.
//!
//! `field/k.bin`: records of five `u64`: `a`, `b`, `a * b`, `a * a`, `a^-1`.
//! `field/e.bin`: records of seven `E`: `a`, `b`, `a * b`, `a * a`, `a^-1`, `a * K(b.c0)`,
//! `a^(b.c1)`.
//! `keccak/permutations.bin`: records of two 25-lane states: the input of Keccak-f and its output.
//! `keccak/stream.bin`: a byte stream. `keccak/hashes.bin`: the Keccak-256 digest of each of its
//! prefixes, the empty one first.
//! `sponge/trace.bin`: the transcript's seed, the IV then the public input, 32 bytes each, then
//! operations until the end of the file, each a tag byte and its payload: `1` observe (an `E`),
//! `2` sample (the `E` drawn), `3` grind (the bits, one byte, then the `u64` nonce found, the
//! smallest that passes).

use std::fs;
use std::path::Path;

use fiat_shamir_prover::FiatShamirState;
use primitives::field::F192;
use verifier::{E, K};

/// The inputs are in the files, so no reader has to reproduce this generator.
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
        E::new(self.next(), self.next(), self.next())
    }
}

/// Operands that drive the reduction's spill, then the generator's.
const CORNERS: [u64; 8] = [0, 1, 2, u64::MAX, 1 << 63, 0xF000_0000_0000_0000, 0x1B, 0x8000_0000_0000_001B];

fn put_e(out: &mut Vec<u8>, value: E) {
    out.extend(value.c0.to_le_bytes());
    out.extend(value.c1.to_le_bytes());
    out.extend(value.c2.to_le_bytes());
}

fn to_f192(value: E) -> F192 {
    F192::new(value.c0, value.c1, value.c2)
}

fn from_f192(value: F192) -> E {
    E::new(value.c0, value.c1, value.c2)
}

fn field_k(rng: &mut SplitMix64) -> Vec<u8> {
    let mut operands: Vec<(u64, u64)> = Vec::new();
    for a in CORNERS {
        for b in CORNERS {
            operands.push((a, b));
        }
    }
    operands.extend((0..4096).map(|_| (rng.next(), rng.next())));
    let mut out = Vec::new();
    for (a, b) in operands {
        let (ka, kb) = (K(a), K(b));
        for word in [a, b, (ka * kb).0, ka.square().0, ka.inv().0] {
            out.extend(word.to_le_bytes());
        }
    }
    out
}

fn field_e(rng: &mut SplitMix64) -> Vec<u8> {
    let mut operands: Vec<(E, E)> = Vec::new();
    for a in CORNERS {
        for b in CORNERS {
            operands.push((E::new(a, b, a ^ b), E::new(b, a ^ b, a)));
            operands.push((E::new(a, 0, b), E::new(0, b, a)));
        }
    }
    operands.extend((0..4096).map(|_| (rng.element(), rng.element())));
    let mut out = Vec::new();
    for (a, b) in operands {
        for value in [a, b, a * b, a.square(), a.inv(), a * K(b.c0), a.pow(b.c1)] {
            put_e(&mut out, value);
        }
    }
    out
}

fn keccak_permutations(rng: &mut SplitMix64) -> Vec<u8> {
    let mut out = Vec::new();
    let mut states: Vec<[u64; 25]> = vec![[0; 25], [u64::MAX; 25]];
    states.extend((0..254).map(|_| std::array::from_fn(|_| rng.next())));
    for mut state in states {
        out.extend(state.iter().flat_map(|lane| lane.to_le_bytes()));
        keccak256::keccak_f(&mut state);
        out.extend(state.iter().flat_map(|lane| lane.to_le_bytes()));
    }
    out
}

fn keccak_hashes(rng: &mut SplitMix64) -> (Vec<u8>, Vec<u8>) {
    let stream: Vec<u8> = (0..700).map(|_| rng.next() as u8).collect();
    let hashes = (0..=stream.len()).flat_map(|length| keccak256::hash(&stream[..length])).collect();
    (stream, hashes)
}

fn sponge_trace(rng: &mut SplitMix64) -> Vec<u8> {
    let iv: [u64; 4] = std::array::from_fn(|_| rng.next());
    let public_input: [u64; 4] = std::array::from_fn(|_| rng.next());
    let mut out: Vec<u8> = iv.iter().chain(&public_input).flat_map(|word| word.to_le_bytes()).collect();
    let mut state = FiatShamirState::new(iv, public_input);
    // A grind is followed by a challenge, so the operation after a grind is a sample.
    let mut after_grind = false;
    for step in 0..6000u32 {
        let choice = if after_grind { 2 } else if step < 8 { [2, 1, 1, 1, 1, 2, 1, 3][step as usize] } else { 1 + rng.next() % 3 };
        after_grind = false;
        out.push(choice as u8);
        match choice {
            1 => {
                let value = rng.element();
                state.observe(to_f192(value));
                put_e(&mut out, value);
            }
            2 => put_e(&mut out, from_f192(state.sample())),
            _ => {
                let bits = 1 + (rng.next() % 12) as u8;
                let nonce = state.grind(u32::from(bits)).expect("a grind of at least one bit finds a nonce");
                out.push(bits);
                out.extend(nonce.to_le_bytes());
                after_grind = true;
            }
        }
    }
    // The trace ends on a sample, which binds everything before it.
    out.push(2);
    put_e(&mut out, from_f192(state.sample()));
    out
}

fn write(directory: &Path, name: &str, bytes: &[u8]) {
    let path = directory.join(name);
    fs::create_dir_all(path.parent().expect("a vector sits in a directory")).expect("create the directory");
    fs::write(&path, bytes).expect("write the vector");
    println!("{} ({} bytes)", path.display(), bytes.len());
}

fn main() {
    let arguments: Vec<String> = std::env::args().collect();
    let [_, directory] = arguments.as_slice() else {
        eprintln!("usage: primitives <output directory>");
        std::process::exit(2);
    };
    let directory = Path::new(directory);
    let mut rng = SplitMix64(0x6c65_616e_766d);
    write(directory, "field/k.bin", &field_k(&mut rng));
    write(directory, "field/e.bin", &field_e(&mut rng));
    write(directory, "keccak/permutations.bin", &keccak_permutations(&mut rng));
    let (stream, hashes) = keccak_hashes(&mut rng);
    write(directory, "keccak/stream.bin", &stream);
    write(directory, "keccak/hashes.bin", &hashes);
    write(directory, "sponge/trace.bin", &sponge_trace(&mut rng));
}
