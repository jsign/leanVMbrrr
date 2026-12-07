//! Upstream's product sumcheck (`stable_pcs::sumcheck::product_sumcheck`), on scripted tables.
//!
//!     cargo run --release --bin pcs_sumcheck -- <output directory>
//!
//! Every number is little-endian. An `E` is its two limbs, `c0` then `c1`.
//!
//! `cases.bin`: cases until the end of the file. A case is: the row width (`u32`), the row count,
//! a power of two (`u32`), the scale (`E`), the tables `a` then `b`, each `width * rows` elements;
//! then what the run leaves: the point, `log2(rows)` elements, the last row of `a` and of `b`,
//! `width` elements each, the count of scalars the run put on the stream (`u32`) and those
//! scalars. Every case runs on a transcript seeded with a zero IV and a zero public input.

use std::fs;
use std::path::Path;

use stable_primitives::multilinear::product_sumcheck;
use stable_primitives::field::F128;
use stable_primitives::transcript::ProverState;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn elements(&mut self, n: usize) -> Vec<F128> {
        (0..n).map(|_| F128::new(self.next(), self.next())).collect()
    }
}

fn put(out: &mut Vec<u8>, values: &[F128]) {
    for value in values {
        let [c0, c1] = value.to_limbs();
        out.extend(c0.to_le_bytes());
        out.extend(c1.to_le_bytes());
    }
}

fn main() {
    let arguments: Vec<String> = std::env::args().collect();
    let [_, directory] = arguments.as_slice() else {
        eprintln!("usage: pcs_sumcheck <output directory>");
        std::process::exit(2);
    };
    let directory = Path::new(directory);
    fs::create_dir_all(directory).expect("create the directory");

    let mut rng = SplitMix64(0x7375_6d63_6865_636b);
    let mut out = Vec::new();
    // A table of one row runs no round. The widths cover one column, a few, and a lane block.
    for (width, rows) in [(1, 1), (1, 2), (1, 8), (2, 4), (3, 16), (5, 2), (8, 64), (64, 32), (1, 1024)] {
        let scale = rng.elements(1)[0];
        let (a, b) = (rng.elements(width * rows), rng.elements(width * rows));
        out.extend((width as u32).to_le_bytes());
        out.extend((rows as u32).to_le_bytes());
        put(&mut out, &[scale]);
        put(&mut out, &a);
        put(&mut out, &b);

        let mut state = ProverState::new([0; 4], [0; 4]);
        let (a_row, b_row, point) = product_sumcheck(&mut state, a, b, width, scale);
        // No Merkle openings: the proof bytes are the scalar stream.
        let stream = state.into_proof();
        assert_eq!(point.len(), rows.trailing_zeros() as usize);
        assert_eq!(stream.len() % 16, 0);
        put(&mut out, &point);
        put(&mut out, &a_row);
        put(&mut out, &b_row);
        out.extend(((stream.len() / 16) as u32).to_le_bytes());
        out.extend(&stream);
    }
    fs::write(directory.join("cases.bin"), &out).expect("write the vector");
    println!("{} ({} bytes)", directory.join("cases.bin").display(), out.len());
}
