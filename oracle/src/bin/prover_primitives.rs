//! The vectors of the prover's primitives, computed by upstream's `stable_primitives`.
//!
//!     cargo run --release --bin prover_primitives -- <output directory>
//!
//! Every file is a sequence of little-endian `u64` words, so a list in it is a slice of `K` or of
//! `E` once the file is read into words. A `K` is one word. An `E` is its two limbs, `c0` then
//! `c1`, and a `u128` its low word then its high one. Bytes are padded with zeros to whole words.
//! A "count" is one word that says how many records or elements follow. The inputs are in the
//! files, corner cases first.
//!
//! `field/scalars.bin`: a count, then records: `a`, `b` (`E`), `k` (`K`), then
//! `a.mul_unreduced(b).reduce()`, `a.mul_base_unreduced(k).reduce()`, the reduction of the XOR of
//! every unreduced product of the file so far (`E` each), `mul_by_g(k)`, `div_by_g(k)`,
//! `u128::from(a)`, and `a.as_base()` as two words: whether it is some, and its value or zero.
//!
//! `field/powers.bin`: a count, then pairs `index`, `g_pow(index)`. A count, then that many words:
//! `g_powers(count)`. A count, then cases: `base` (`E`), a count `n`, `powers(base, n)`.
//!
//! `field/dot.bin`: a count, then cases: the counts of `left` and of `right`, `left`, `right`,
//! `dot(left, right)`. The counts differ only where one is zero, which gives zero.
//!
//! `lanes/field.bin`: a count, then records. Inputs: `a`, `b`, `c` (eight `E` each), `p`, `q`
//! (eight words each, also read as the lanes `k`, `l` of `K`), `r` (`E`), `t` (`K`). Outputs:
//! `k + l`, `k * l`, `splat(t) * k` (eight words each); `a + b`, `a * b`, `a.mul_base(k)`,
//! `(a + b) * c`, `splat(r) * a` (eight `E` each); with
//! `acc = a.mul_unreduced(b) + c.mul_base_unreduced(k) + b.mul_unreduced(c)`, `acc.reduce()`
//! (eight `E`) and `acc.sum()`; `clmul8_low(p, q)` (eight words); the eight lanes of
//! `Wide8::mul(p, q)` (a `u128` each, each read as the sum of the product with the other lanes of
//! `p` zeroed); `(Wide8::mul(p, q) + Wide8::mul(q, q)).sum()`.
//!
//! `lanes/bytes.bin`: a count, then records. Inputs: the eight images of a `ByteMap` (one word,
//! image `c` its byte `c`), `x` (eight words), the sixteen images of a `Linear16` (a word each),
//! eight rows of eight words, sixteen rows of eight words. Outputs: `map_bytes(x)` (eight words),
//! `map_fields(x)` (four outputs of eight words), `apply` of the low 16 bits of each word of `x`
//! (eight words), `transpose_words` of the eight rows (64 words), `transpose_bits(x)` (eight
//! words), `transpose_bytes` of the sixteen rows (64 `u128`).
//!
//! `bit_fold.bin`: a count, then cases: `chunks` (the bytes of a row), the `8 * chunks` weights,
//! 64 rows of `chunks` bytes end to end (padded once, after the last), `fold_row` of each row
//! (64 `E`), `fold_columns` of the 64 rows as byte columns (64 `E`).
//!
//! `multilinear/scalars.bin`: a count, then records `lo`, `hi`, `t`, `interp(lo, hi, t)`. A count,
//! then cases: a count `n`, `r`, `x` (`n` `E` each), `eq_eval(r, x)`. A count, then cases: a
//! count `n`, `n` coefficients, `point`, `poly_eval(coefficients, point)`.
//!
//! `multilinear/fold.bin`: a count, then cases: `width`, `challenge`, the count of the table, the
//! table, the count of the result, `fold(table, width, challenge)`. Some tables end in an odd row,
//! which upstream leaves out.
//!
//! `multilinear/eq_table.bin`: a count, then cases: a count `n`, the point, the `2^n` entries of
//! `eq_table(point)`, which `eq_table_serial(point)` equals.
//!
//! `multilinear/shrink_eq_high.bin`: a count, then cases: the count of the table, the table, the
//! count of the result, the table after `shrink_eq_high`.
//!
//! `multilinear/mle_eval.bin`: a count, then cases: a count `n`, the point, the count of the
//! table, the table (`K`), `mle_eval_par(table, point)`. Where the table has `2^n` entries,
//! `mle_eval(table, point)` is the same value. A shorter table is zero past its end.
//!
//! `utilities.bin`: a count, then pairs `n`, `log2_ceil_usize(n)`. A count, then pairs `n`,
//! `log2_strict_usize(n)`, every `n` a power of two. Then four `E`, the same memory through
//! `cast_slice` as eight `K`, and through `cast_slice` as 64 bytes.
//!
//! `hash/keccak_f_many.bin`: a count, then cases: a count `n`, `n` states of 25 lanes, the states
//! after `keccak_f_many`, and `digest_of` each of those (32 bytes each).
//!
//! `hash/hash_many.bin`: `zero_prefix_state(blocks)` for `blocks` from 0 to 4 (25 lanes each).
//! A count, then cases: `zero_blocks`, `len`, `n`, the `n * len` bytes of the inputs, and the `n`
//! digests of `hash_many_from_state` from `zero_prefix_state(zero_blocks)`, which `hash_many`
//! gives too where `zero_blocks` is zero.
//!
//! `hash/pairs.bin`: a count, then records of 32 bytes each: `left`, `right`,
//! `hash_pair(left, right)`. A count `n`, then `permutations(len)` for `len` from 0 to `n - 1`.
//!
//! `hash/positions.bin`: `row_positions(row, z)` for `row` from 0 to 4 and, inside, `z` from 0 to
//! 63 (five words each). For each round from 1 to 24, one word whose bit `z` is
//! `iota_bit(round, z)`. A count, then cases: 1600 words, one per bit position, and `linear` of
//! them under XOR.

use std::fs;
use std::path::Path;

use stable_primitives::bit_fold::{BLOCK, BitFold};
use stable_primitives::field::lanes::{
    ByteMap, Linear16, Wide8, map_bytes, map_fields, transpose_bits, transpose_bytes, transpose_words,
};
use stable_primitives::field::{
    Acc8, F64, F64x8, F128, F128Unreduced, F128x8, clmul8_low, div_by_g, dot, g_pow, g_powers, mul_by_g, powers,
};
use stable_primitives::hash;
use stable_primitives::{cast_slice, log2_ceil_usize, log2_strict_usize};
use stable_primitives::multilinear::{
    eq_eval, eq_table, eq_table_serial, fold, interp, mle_eval, mle_eval_par, poly_eval, shrink_eq_high,
};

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

    fn element(&mut self) -> F128 {
        F128::new(self.next(), self.next())
    }

    fn elements(&mut self, n: usize) -> Vec<F128> {
        (0..n).map(|_| self.element()).collect()
    }

    fn words(&mut self, n: usize) -> Vec<u64> {
        (0..n).map(|_| self.next()).collect()
    }

    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next() as u8).collect()
    }
}

/// Operands that drive the reduction's spill, then the generator's.
const CORNERS: [u64; 8] = [0, 1, 2, u64::MAX, 1 << 63, 0xF000_0000_0000_0000, 0x1B, 0x8000_0000_0000_001B];

/// Elements whose products drive every spill: the identities, `y`, all ones, the top bits.
const CORNER_ELEMENTS: [F128; 4] = [F128::ZERO, F128::ONE, F128::Y, F128::new(u64::MAX, u64::MAX)];

/// A file of words.
#[derive(Default)]
struct Out(Vec<u8>);

impl Out {
    fn word(&mut self, value: u64) {
        self.0.extend(value.to_le_bytes());
    }

    fn count(&mut self, value: usize) {
        self.word(value as u64);
    }

    fn words(&mut self, values: &[u64]) {
        values.iter().for_each(|&value| self.word(value));
    }

    fn wide(&mut self, value: u128) {
        self.word(value as u64);
        self.word((value >> 64) as u64);
    }

    fn e(&mut self, value: F128) {
        self.word(value.c0);
        self.word(value.c1);
    }

    fn es(&mut self, values: &[F128]) {
        values.iter().for_each(|&value| self.e(value));
    }

    fn ks(&mut self, values: &[F64]) {
        values.iter().for_each(|&value| self.word(value.0));
    }

    /// Bytes, padded with zeros to whole words.
    fn bytes(&mut self, values: &[u8]) {
        self.0.extend(values);
        self.0.resize(self.0.len().next_multiple_of(8), 0);
    }
}

fn field_scalars(rng: &mut SplitMix64) -> Out {
    let mut operands: Vec<(F128, F128, F64)> = Vec::new();
    for a in CORNERS {
        for b in CORNERS {
            operands.push((F128::new(a, b), F128::new(b, a), F64(a)));
        }
    }
    for i in 0..1024 {
        let mut a = rng.element();
        if i % 16 == 0 {
            a.c1 = 0;
        }
        operands.push((a, rng.element(), F64(rng.next())));
    }
    let mut out = Out::default();
    out.count(operands.len());
    let mut acc = F128Unreduced::ZERO;
    for (a, b, k) in operands {
        out.e(a);
        out.e(b);
        out.word(k.0);
        let (full, mixed) = (a.mul_unreduced(b), a.mul_base_unreduced(k));
        out.e(full.reduce());
        out.e(mixed.reduce());
        acc ^= full;
        acc ^= mixed;
        out.e(acc.reduce());
        out.word(mul_by_g(k).0);
        out.word(div_by_g(k).0);
        out.wide(u128::from(a));
        out.word(u64::from(a.as_base().is_some()));
        out.word(a.as_base().map_or(0, |k| k.0));
    }
    out
}

fn field_powers(rng: &mut SplitMix64) -> Out {
    let mut out = Out::default();
    let mut indexes: Vec<u64> = vec![
        0,
        1,
        2,
        63,
        64,
        65,
        127,
        128,
        0xFFFF,
        0x1_0000,
        0x1_0001,
        u64::from(u32::MAX),
        1 << 32,
        (1 << 32) + 1,
        1 << 63,
        u64::MAX - 1,
        u64::MAX,
    ];
    indexes.extend((0..32).map(|_| rng.next()));
    out.count(indexes.len());
    for index in indexes {
        out.word(index);
        out.word(g_pow(index as usize).0);
    }

    // Past both of the tables `isa::g_pow` reads, and not a whole number of the pool's claims.
    let count = (1 << 16) + 4097;
    out.count(count);
    out.ks(&g_powers(count));

    let mut cases: Vec<(F128, usize)> = vec![(F128::ZERO, 3), (F128::ONE, 3), (F128::Y, 4)];
    cases.extend([0, 1, 2, 3, 5, 128, 129].map(|n| (rng.element(), n)));
    out.count(cases.len());
    for (base, n) in cases {
        out.e(base);
        out.count(n);
        out.es(&powers(base, n));
    }
    out
}

fn field_dot(rng: &mut SplitMix64) -> Out {
    let mut shapes: Vec<(usize, usize)> = [0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 255, 256, 257, 1000]
        .map(|n| (n, n))
        .to_vec();
    // One side alone empty: upstream gives zero.
    shapes.extend([(0, 5), (5, 0)]);
    let mut out = Out::default();
    out.count(shapes.len());
    for (left_count, right_count) in shapes {
        let (mut left, right) = (rng.elements(left_count), rng.elements(right_count));
        // Corners at both ends of a group of lanes.
        for (i, corner) in CORNER_ELEMENTS.into_iter().enumerate() {
            if let Some(slot) = left.get_mut(7 * i) {
                *slot = corner;
            }
        }
        out.count(left_count);
        out.count(right_count);
        out.es(&left);
        out.es(&right);
        out.e(dot(&left, &right));
    }
    out
}

/// Upstream's `ext8`, then a first few records made of corners alone.
fn lanes_e(rng: &mut SplitMix64, record: usize) -> [F128; 8] {
    if record < 16 {
        return std::array::from_fn(|i| {
            let (c0, c1) = (CORNERS[(record + i) % 8], CORNERS[(record / 2 + 3 * i) % 8]);
            F128::new(c0, c1)
        });
    }
    let mut e: [F128; 8] = std::array::from_fn(|_| rng.element());
    e[2] = F128::new(u64::MAX, u64::MAX);
    e[5] = F128::ZERO;
    e[6] = F128::new(1 << 63, 1 << 63);
    e
}

/// Upstream's `base8`, then a first few records made of corners alone.
fn lanes_k(rng: &mut SplitMix64, record: usize) -> [u64; 8] {
    if record < 16 {
        return std::array::from_fn(|i| CORNERS[(record + 5 * i) % 8]);
    }
    let mut k: [u64; 8] = std::array::from_fn(|_| rng.next());
    k[1] = u64::MAX;
    k[4] = 0xF000_0000_0000_0000;
    k
}

fn lanes_field(rng: &mut SplitMix64) -> Out {
    let records = 16 + 240;
    let mut out = Out::default();
    out.count(records);
    for record in 0..records {
        let (a, b, c) = (lanes_e(rng, record), lanes_e(rng, record + 1), lanes_e(rng, record + 2));
        let (p, q) = (lanes_k(rng, record), lanes_k(rng, record + 3));
        let (r, t) = (rng.element(), F64(rng.next()));
        out.es(&a);
        out.es(&b);
        out.es(&c);
        out.words(&p);
        out.words(&q);
        out.e(r);
        out.word(t.0);

        let (va, vb, vc) = (F128x8::from_array(&a), F128x8::from_array(&b), F128x8::from_array(&c));
        let (vk, vl) = (F64x8::from_array(&p.map(F64)), F64x8::from_array(&q.map(F64)));
        out.ks(&(vk + vl).to_array());
        out.ks(&(vk * vl).to_array());
        out.ks(&(F64x8::splat(t) * vk).to_array());

        out.es(&(va + vb).to_array());
        out.es(&(va * vb).to_array());
        out.es(&va.mul_base(vk).to_array());
        out.es(&((va + vb) * vc).to_array());
        out.es(&(F128x8::splat(r) * va).to_array());

        let acc: Acc8 = va.mul_unreduced(vb) + vc.mul_base_unreduced(vk) + vb.mul_unreduced(vc);
        out.es(&acc.reduce().to_array());
        out.e(acc.sum());

        out.words(&clmul8_low(p, q));
        // `Wide8::to_array` is not public: with the other lanes of `p` zeroed, the sum is one lane.
        for lane in 0..8 {
            let only: [u64; 8] = std::array::from_fn(|i| if i == lane { p[i] } else { 0 });
            out.wide(Wide8::mul(only, q).sum());
        }
        out.wide((Wide8::mul(p, q) + Wide8::mul(q, q)).sum());
    }
    out
}

fn lanes_bytes(rng: &mut SplitMix64) -> Out {
    let records = 4 + 60;
    let mut out = Out::default();
    out.count(records);
    for record in 0..records {
        let mut images8: [u8; 8] = std::array::from_fn(|_| rng.next() as u8);
        let mut x: [u64; 8] = std::array::from_fn(|_| rng.next());
        let mut images16: [u32; 16] = std::array::from_fn(|_| rng.next() as u32);
        let mut rows8: [[u64; 8]; 8] = std::array::from_fn(|_| std::array::from_fn(|_| rng.next()));
        let mut rows16: [[u64; 8]; 16] = std::array::from_fn(|_| std::array::from_fn(|_| rng.next()));
        match record {
            // Everything zero, everything set, the identity maps, the zero maps.
            0 => (images8, x, images16, rows8, rows16) = ([0; 8], [0; 8], [0; 16], [[0; 8]; 8], [[0; 8]; 16]),
            1 => {
                (images8, x, images16) = ([u8::MAX; 8], [u64::MAX; 8], [u32::MAX; 16]);
                (rows8, rows16) = ([[u64::MAX; 8]; 8], [[u64::MAX; 8]; 16]);
            }
            2 => (images8, images16) = (std::array::from_fn(|c| 1 << c), std::array::from_fn(|t| 1 << t)),
            3 => (images8, images16) = ([0; 8], [0; 16]),
            _ => {}
        }
        out.word(u64::from_le_bytes(images8));
        out.words(&x);
        out.words(&images16.map(u64::from));
        out.words(rows8.as_flattened());
        out.words(rows16.as_flattened());

        out.words(&map_bytes(&ByteMap::new(images8), x));
        let linear = Linear16::new(images16);
        out.words(map_fields(&linear, x).as_flattened());
        out.words(&x.map(|word| u64::from(linear.apply(word as u16))));
        out.words(transpose_words(&rows8).as_flattened());
        out.words(&transpose_bits(x));
        transpose_bytes(&rows16).into_iter().for_each(|value| out.wide(value));
    }
    out
}

/// One row width of `bit_fold.bin`.
fn bit_fold_case<const CHUNKS: usize>(rng: &mut SplitMix64, out: &mut Out) {
    let mut weights = rng.elements(8 * CHUNKS);
    for (i, corner) in CORNER_ELEMENTS.into_iter().enumerate() {
        if let Some(slot) = weights.get_mut(3 * i) {
            *slot = corner;
        }
    }
    let mut rows: Vec<[u8; CHUNKS]> = (0..BLOCK).map(|_| std::array::from_fn(|_| rng.next() as u8)).collect();
    // No bit, every bit, then one bit at a time.
    rows[0] = [0; CHUNKS];
    rows[1] = [u8::MAX; CHUNKS];
    for p in 2..18 {
        rows[p] = [0; CHUNKS];
        if CHUNKS > 0 {
            rows[p][(p * 7) % CHUNKS] = 1 << (p % 8);
        }
    }
    let fold = BitFold::new(&weights);
    out.count(CHUNKS);
    out.es(&weights);
    out.bytes(rows.as_flattened());
    for row in &rows {
        out.e(fold.fold_row(row));
    }
    let cols: [[u8; BLOCK]; CHUNKS] = std::array::from_fn(|j| std::array::from_fn(|p| rows[p][j]));
    let mut folded = [F128::ZERO; BLOCK];
    fold.fold_columns(&cols, &mut folded);
    out.es(&folded);
}

fn bit_fold(rng: &mut SplitMix64) -> Out {
    let mut out = Out::default();
    out.count(8);
    bit_fold_case::<0>(rng, &mut out);
    bit_fold_case::<1>(rng, &mut out);
    bit_fold_case::<2>(rng, &mut out);
    bit_fold_case::<8>(rng, &mut out);
    bit_fold_case::<16>(rng, &mut out);
    bit_fold_case::<32>(rng, &mut out);
    bit_fold_case::<64>(rng, &mut out);
    bit_fold_case::<128>(rng, &mut out);
    out
}

fn multilinear_scalars(rng: &mut SplitMix64) -> Out {
    let mut out = Out::default();

    let mut triples: Vec<[F128; 3]> = Vec::new();
    for lo in CORNER_ELEMENTS {
        for hi in CORNER_ELEMENTS {
            for t in CORNER_ELEMENTS {
                triples.push([lo, hi, t]);
            }
        }
    }
    triples.extend((0..64).map(|_| [rng.element(), rng.element(), rng.element()]));
    out.count(triples.len());
    for [lo, hi, t] in triples {
        out.es(&[lo, hi, t, interp(lo, hi, t)]);
    }

    let mut pairs: Vec<(Vec<F128>, Vec<F128>)> =
        [0, 1, 2, 3, 8, 17, 30, 63].map(|n| (rng.elements(n), rng.elements(n))).to_vec();
    // A Boolean point against itself is one, and against its neighbour zero.
    let bits = |index: u64| -> Vec<F128> { (0..6).map(|i| F128::new(index >> i & 1, 0)).collect() };
    pairs.extend([(bits(37), bits(37)), (bits(37), bits(36))]);
    out.count(pairs.len());
    for (r, x) in pairs {
        out.count(r.len());
        out.es(&r);
        out.es(&x);
        out.e(eq_eval(&r, &x));
    }

    let mut polynomials: Vec<(Vec<F128>, F128)> =
        [0, 1, 2, 3, 4, 17].map(|n| (rng.elements(n), rng.element())).to_vec();
    polynomials.extend([(rng.elements(5), F128::ZERO), (rng.elements(5), F128::ONE)]);
    out.count(polynomials.len());
    for (coefficients, point) in polynomials {
        out.count(coefficients.len());
        out.es(&coefficients);
        out.e(point);
        out.e(poly_eval(&coefficients, point));
    }
    out
}

fn multilinear_fold(rng: &mut SplitMix64) -> Out {
    // The width of a row, then the length of the table: some end in an odd row.
    let shapes: [(usize, usize); 26] = [
        (1, 0),
        (1, 1),
        (1, 2),
        (1, 3),
        (1, 4),
        (1, 8),
        (1, 64),
        (1, 256),
        (1, 1024),
        (2, 0),
        (2, 4),
        (2, 6),
        (2, 8),
        (3, 6),
        (3, 12),
        (3, 18),
        (4, 8),
        (4, 64),
        (5, 30),
        (8, 16),
        (8, 64),
        (8, 256),
        (64, 128),
        (64, 1024),
        (100, 200),
        (7, 40),
    ];
    let mut out = Out::default();
    out.count(shapes.len());
    for (case, (width, len)) in shapes.into_iter().enumerate() {
        let challenge = if case < 4 { CORNER_ELEMENTS[case] } else { rng.element() };
        let table = rng.elements(len);
        let folded = fold(&table, width, challenge);
        out.count(width);
        out.e(challenge);
        out.count(table.len());
        out.es(&table);
        out.count(folded.len());
        out.es(&folded);
    }
    out
}

fn multilinear_eq_table(rng: &mut SplitMix64) -> Out {
    // Both sides of `EQ_PAR_VARS`, which is 16: a table of that many variables is the tensor form.
    let variables = [0, 1, 2, 3, 4, 5, 6, 9, 10, 11, 15, 16];
    let mut out = Out::default();
    out.count(variables.len() + 2);
    let mut points: Vec<Vec<F128>> = variables.map(|n| rng.elements(n)).to_vec();
    // A Boolean point, whose table is an indicator, and a point with a zero and a one in it.
    points.push((0..7).map(|i| F128::new(0b1011001 >> i & 1, 0)).collect());
    points.push(vec![rng.element(), F128::ZERO, rng.element(), F128::ONE, F128::Y]);
    for point in points {
        let table = eq_table(&point);
        assert_eq!(table, eq_table_serial(&point), "the tensor form is the serial table");
        out.count(point.len());
        out.es(&point);
        out.es(&table);
    }
    out
}

fn multilinear_shrink(rng: &mut SplitMix64) -> Out {
    let lengths = [0, 1, 2, 3, 4, 5, 7, 8, 64, 1024];
    let mut out = Out::default();
    out.count(lengths.len());
    for len in lengths {
        let mut table = rng.elements(len);
        out.count(table.len());
        out.es(&table);
        shrink_eq_high(&mut table);
        out.count(table.len());
        out.es(&table);
    }
    out
}

fn multilinear_mle_eval(rng: &mut SplitMix64) -> Out {
    // The point, the table.
    let mut cases: Vec<(Vec<F128>, Vec<F64>)> = Vec::new();
    let random_table = |rng: &mut SplitMix64, len: usize| -> Vec<F64> { (0..len).map(|_| F64(rng.next())).collect() };
    // Full tables, on both sides of `MLE_LOW_VARS` (10) and of `MLE_PAR_LEN` (2^12).
    for n in [0, 1, 2, 3, 4, 5, 9, 10, 11, 12, 13, 16] {
        cases.push((rng.elements(n), random_table(rng, 1 << n)));
    }
    // The inputs of upstream's `mle_matches_folding`, and a Boolean point.
    for n in [5, 12] {
        let table = (0..1u64 << n).map(|i| F64(i.wrapping_mul(0x9E37_79B9_7F4A_7C15))).collect();
        cases.push(((0..n).map(|i| F128::new(17 + i, 231 + 3 * i)).collect(), table));
    }
    cases.push(((0..11).map(|i| F128::new(i % 2, 0)).collect(), random_table(rng, 1 << 11)));
    // Shorter tables, zero past their end: whole rows of `2^min(n, 10)` entries.
    for (n, len) in [
        (4, 0),
        (10, 0),
        (13, 0),
        (13, 1024),
        (13, 3072),
        (13, 7168),
        (16, 5120),
        (16, 64512),
        (20, 3072),
        // The high table of this one has 17 variables, so it is built in parallel.
        (27, 2048),
    ] {
        cases.push((rng.elements(n), random_table(rng, len)));
    }
    let mut out = Out::default();
    out.count(cases.len());
    for (point, table) in cases {
        let value = mle_eval_par(&table, &point);
        if table.len() == 1 << point.len() {
            assert_eq!(value, mle_eval(&table, &point), "the pooled evaluation is the serial one");
        }
        out.count(point.len());
        out.es(&point);
        out.count(table.len());
        out.ks(&table);
        out.e(value);
    }
    out
}

fn utilities(rng: &mut SplitMix64) -> Out {
    let mut out = Out::default();
    let mut sizes: Vec<usize> = (0..=1025).collect();
    sizes.extend([(1 << 40) - 1, 1 << 40, (1 << 40) + 1, 1 << 63, (1 << 63) + 1, usize::MAX]);
    out.count(sizes.len());
    for n in sizes {
        out.count(n);
        out.count(log2_ceil_usize(n));
    }
    out.count(64);
    for log in 0..64 {
        out.count(1 << log);
        out.count(log2_strict_usize(1 << log));
    }
    let elements = rng.elements(4);
    let words: &[F64] = cast_slice(&elements);
    let bytes: &[u8] = cast_slice(&elements);
    out.es(&elements);
    out.ks(words);
    out.bytes(bytes);
    out
}

fn hash_keccak_f_many(rng: &mut SplitMix64) -> Out {
    let counts = [0, 1, 2, 3, 4, 5, 7, 8, 9, 17];
    let mut out = Out::default();
    out.count(counts.len());
    for (case, count) in counts.into_iter().enumerate() {
        let mut states: Vec<[u64; hash::STATE_LANES]> =
            (0..count).map(|_| std::array::from_fn(|_| rng.next())).collect();
        if case == 1 {
            states[0] = [0; hash::STATE_LANES];
        }
        if case == 2 {
            states[1] = [u64::MAX; hash::STATE_LANES];
        }
        out.count(count);
        out.words(states.as_flattened());
        hash::keccak_f_many(&mut states);
        out.words(states.as_flattened());
        for state in &states {
            out.bytes(&hash::digest_of(state));
        }
    }
    out
}

fn hash_many(rng: &mut SplitMix64) -> Out {
    let mut out = Out::default();
    for blocks in 0..5 {
        out.words(&hash::zero_prefix_state(blocks));
    }
    // Upstream's `batched_hash_matches_one_shot`, with batches of one, four and nine inputs.
    out.count(3 * 9 * 3);
    for zero_blocks in [0, 1, 3] {
        let state = hash::zero_prefix_state(zero_blocks);
        for len in [0, 8, 64, 135, 136, 137, 200, 408, 512] {
            for n in [1, 4, 9] {
                let data = rng.bytes(n * len);
                let mut digests = vec![0u8; n * hash::OUT_LEN];
                hash::hash_many_from_state(&data, len, &state, &mut digests);
                if zero_blocks == 0 {
                    let mut plain = vec![0u8; n * hash::OUT_LEN];
                    hash::hash_many(&data, len, &mut plain);
                    assert_eq!(plain, digests, "from the zero state, the two entry points agree");
                }
                out.count(zero_blocks);
                out.count(len);
                out.count(n);
                out.bytes(&data);
                out.bytes(&digests);
            }
        }
    }
    out
}

fn hash_pairs(rng: &mut SplitMix64) -> Out {
    let mut out = Out::default();
    let mut pairs: Vec<([u8; 32], [u8; 32])> = vec![([0; 32], [0; 32]), ([u8::MAX; 32], [0; 32])];
    pairs.extend((0..16).map(|_| (std::array::from_fn(|_| rng.next() as u8), std::array::from_fn(|_| rng.next() as u8))));
    out.count(pairs.len());
    for (left, right) in pairs {
        out.bytes(&left);
        out.bytes(&right);
        out.bytes(&hash::hash_pair(&left, &right));
    }
    let lengths = 1025;
    out.count(lengths);
    for len in 0..lengths {
        out.count(hash::permutations(len));
    }
    out
}

fn hash_positions(rng: &mut SplitMix64) -> Out {
    const BITS: usize = 64 * hash::STATE_LANES;
    let mut out = Out::default();
    for row in 0..5 {
        for z in 0..64 {
            hash::positions::row_positions(row, z).into_iter().for_each(|position| out.count(position));
        }
    }
    for round in 1..=hash::ROUNDS {
        out.word((0..64).fold(0, |word, z| word | u64::from(hash::positions::iota_bit(round, z)) << z));
    }
    let mut inputs: Vec<Vec<u64>> = vec![
        vec![0; BITS],
        vec![u64::MAX; BITS],
        // The position itself, so the result shows where each position lands.
        (0..BITS as u64).collect(),
        (0..BITS).map(|j| 1 << (j % 64)).collect(),
    ];
    inputs.extend((0..4).map(|_| rng.words(BITS)));
    out.count(inputs.len());
    for a in inputs {
        let mut result = vec![0u64; BITS];
        hash::positions::linear(&a, &mut result, |x, y| x ^ y);
        out.words(&a);
        out.words(&result);
    }
    out
}

fn write(directory: &Path, name: &str, out: &Out) {
    let path = directory.join(name);
    assert!(out.0.len().is_multiple_of(8), "a file is whole words");
    fs::create_dir_all(path.parent().expect("a vector sits in a directory")).expect("create the directory");
    fs::write(&path, &out.0).expect("write the vector");
    println!("{} ({} bytes)", path.display(), out.0.len());
}

fn main() {
    let arguments: Vec<String> = std::env::args().collect();
    let [_, directory] = arguments.as_slice() else {
        eprintln!("usage: prover_primitives <output directory>");
        std::process::exit(2);
    };
    let directory = Path::new(directory);
    // The vectors do not depend on the thread count. A few threads take the pooled paths.
    stable_parallel::set_num_threads(4);
    let mut rng = SplitMix64(0x7072_6f76_6572);
    write(directory, "field/scalars.bin", &field_scalars(&mut rng));
    write(directory, "field/powers.bin", &field_powers(&mut rng));
    write(directory, "field/dot.bin", &field_dot(&mut rng));
    write(directory, "lanes/field.bin", &lanes_field(&mut rng));
    write(directory, "lanes/bytes.bin", &lanes_bytes(&mut rng));
    write(directory, "bit_fold.bin", &bit_fold(&mut rng));
    write(directory, "multilinear/scalars.bin", &multilinear_scalars(&mut rng));
    write(directory, "multilinear/fold.bin", &multilinear_fold(&mut rng));
    write(directory, "multilinear/eq_table.bin", &multilinear_eq_table(&mut rng));
    write(directory, "multilinear/shrink_eq_high.bin", &multilinear_shrink(&mut rng));
    write(directory, "multilinear/mle_eval.bin", &multilinear_mle_eval(&mut rng));
    write(directory, "utilities.bin", &utilities(&mut rng));
    write(directory, "hash/keccak_f_many.bin", &hash_keccak_f_many(&mut rng));
    write(directory, "hash/hash_many.bin", &hash_many(&mut rng));
    write(directory, "hash/pairs.bin", &hash_pairs(&mut rng));
    write(directory, "hash/positions.bin", &hash_positions(&mut rng));
}
