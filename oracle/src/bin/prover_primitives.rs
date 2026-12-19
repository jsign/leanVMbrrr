//! The vectors of the prover's primitives, computed by upstream's `primitives`.
//!
//!     cargo run --release --bin prover_primitives -- <output directory>
//!
//! Every file is a sequence of little-endian `u64` words, so a list in it is a slice of `K` or of
//! `E` once the file is read into words. A `K` is one word. An `E` is its three limbs, `c0`, `c1`,
//! then `c2`. Bytes are padded with zeros to whole words. A "count" is one word that says how many
//! records or elements follow. The inputs are in the files, corner cases first.
//!
//! `field/scalars.bin`: a count, then records: `a`, `b` (`E`), `k` (`K`), then
//! `a.mul_unreduced(b).reduce()`, `a.mul_base_unreduced(k).reduce()`, the reduction of the XOR of
//! every unreduced product of the file so far (`E` each), `k.mul_by_g()`, `k.div_by_g()`,
//! and `a.as_base()` as two words: whether it is some, and its value or zero.
//!
//! `field/powers.bin`: a count, then pairs `index`, `g_pow(index)`. A count, then that many words:
//! `g_powers(count)`. A count, then cases: `base` (`E`), a count `n`, `powers(base, n)`.
//!
//! `field/dot.bin`: a count, then cases: `n` (multiple of 8), `n` weights (`E`), `n` base words
//! (`K`), `dot_base(packed_weights, words).reduce()` (`E`).
//!
//! `lanes/field.bin`: a count, then records. Inputs: `a`, `b`, `c` (eight `E` each), `p`, `q`
//! (eight words each, read as `F64x8`), `r` (`E`). Outputs: `k + l` (eight words);
//! `a + b`, `a * b`, `(a + b) * c`, `splat(r) * a`, `a.mul_base_unreduced(k).reduce_lanes()`
//! (eight `E` each); with
//! `acc = a.mul_unreduced(b) ^ c.mul_base_unreduced(k) ^ b.mul_unreduced(c)`,
//! `acc.reduce_lanes()` (eight `E`) and `acc.reduce()` (`E`);
//! `even_odd(a, b)` (sixteen `E`); `bit_transpose_64bytes(bytes_of(p))` (eight words).
//!
//! `bit_fold.bin`: a count, then cases: `chunks` (8, 16, 32, 64 or 128), the `8 * chunks` weights,
//! 64 rows of `chunks` bytes end to end, `fold_columns` of the 64 rows as byte columns (64 `E`).
//!
//! `multilinear/scalars.bin`: a count, then records `lo`, `hi`, `t`, `interp(lo, hi, t)`. A count,
//! then cases: a count `n`, `r`, `x` (`n` `E` each), `eq_eval(r, x)`. A count, then cases: a
//! count `n`, `n` coefficients, `point`, `poly_eval(coefficients, point)`.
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
//! `cast_slice` as twelve `K`, and through `cast_slice` as 96 bytes.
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

use primitives::bit_fold::{BLOCK, BitFold};
use primitives::bits::bit_transpose_64bytes;
use primitives::field::{
    F64, F64x8, F192, F192Unreduced, F192x8, Prod8, Weights8, dot_base, g_pow, g_powers, powers,
};
use primitives::hash;
use primitives::multilinear::{
    eq_eval, eq_table, eq_table_serial, interp, mle_eval, mle_eval_par, poly_eval, shrink_eq_high,
};
use primitives::{cast_slice, log2_ceil_usize, log2_strict_usize};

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

    fn element(&mut self) -> F192 {
        F192::new(self.next(), self.next(), self.next())
    }

    fn elements(&mut self, n: usize) -> Vec<F192> {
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
const CORNER_ELEMENTS: [F192; 4] = [
    F192::ZERO,
    F192::ONE,
    F192::Y,
    F192::new(u64::MAX, u64::MAX, u64::MAX),
];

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

    fn e(&mut self, value: F192) {
        self.word(value.c0);
        self.word(value.c1);
        self.word(value.c2);
    }

    fn es(&mut self, values: &[F192]) {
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
    let mut operands: Vec<(F192, F192, F64)> = Vec::new();
    for a in CORNERS {
        for b in CORNERS {
            operands.push((F192::new(a, b, a ^ b), F192::new(b, a ^ b, a), F64(a)));
        }
    }
    for i in 0..1024 {
        let mut a = rng.element();
        if i % 16 == 0 {
            a.c1 = 0;
            a.c2 = 0;
        }
        operands.push((a, rng.element(), F64(rng.next())));
    }
    let mut out = Out::default();
    out.count(operands.len());
    let mut acc = F192Unreduced::ZERO;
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
        out.word(k.mul_by_g().0);
        out.word(k.div_by_g().0);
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

    let mut cases: Vec<(F192, usize)> = vec![(F192::ZERO, 3), (F192::ONE, 3), (F192::Y, 4)];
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
    let shapes: [usize; 10] = [0, 8, 16, 24, 32, 64, 72, 256, 264, 1024];
    let mut out = Out::default();
    out.count(shapes.len());
    for n in shapes {
        let mut weights = rng.elements(n);
        let words: Vec<F64> = (0..n).map(|_| F64(rng.next())).collect();
        for (i, corner) in CORNER_ELEMENTS.into_iter().enumerate() {
            if let Some(slot) = weights.get_mut(7 * i) {
                *slot = corner;
            }
        }
        let packed: Vec<Weights8> = weights.as_chunks::<8>().0.iter().map(Weights8::new).collect();
        out.count(n);
        out.es(&weights);
        out.ks(&words);
        out.e(dot_base(&packed, &words).reduce());
    }
    out
}

fn lanes_e(rng: &mut SplitMix64, record: usize) -> [F192; 8] {
    if record < 16 {
        return std::array::from_fn(|i| {
            let (c0, c1, c2) = (
                CORNERS[(record + i) % 8],
                CORNERS[(record / 2 + 3 * i) % 8],
                CORNERS[(record + 5 * i) % 8],
            );
            F192::new(c0, c1, c2)
        });
    }
    let mut e: [F192; 8] = std::array::from_fn(|_| rng.element());
    e[2] = F192::new(u64::MAX, u64::MAX, u64::MAX);
    e[5] = F192::ZERO;
    e[6] = F192::new(1 << 63, 1 << 63, 1 << 63);
    e
}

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
        let r = rng.element();
        out.es(&a);
        out.es(&b);
        out.es(&c);
        out.words(&p);
        out.words(&q);
        out.e(r);

        let (va, vb, vc) = (F192x8::from_array(&a), F192x8::from_array(&b), F192x8::from_array(&c));
        let (vk, vl) = (F64x8::from_array(&p.map(F64)), F64x8::from_array(&q.map(F64)));
        let sum_kl: [F64; 8] = std::array::from_fn(|i| F64(p[i] ^ q[i]));
        let _ = vk + vl;
        out.ks(&sum_kl);

        out.es(&(va + vb).to_array());
        out.es(&(va * vb).to_array());
        out.es(&((va + vb) * vc).to_array());
        out.es(&(F192x8::splat(r) * va).to_array());
        out.es(&va.mul_base_unreduced(vk).reduce_lanes().to_array());

        let acc: Prod8 = va.mul_unreduced(vb) ^ vc.mul_base_unreduced(vk) ^ vb.mul_unreduced(vc);
        out.es(&acc.reduce_lanes().to_array());
        out.e(acc.reduce());

        let (even, odd) = F192x8::even_odd(va, vb);
        out.es(&even.to_array());
        out.es(&odd.to_array());

        let mut in_bytes = [0u8; 64];
        for (i, &w) in p.iter().enumerate() {
            in_bytes[8 * i..8 * i + 8].copy_from_slice(&w.to_le_bytes());
        }
        let mut out_bytes = [0u8; 64];
        bit_transpose_64bytes(&in_bytes, &mut out_bytes);
        out.bytes(&out_bytes);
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
        rows[p][(p * 7) % CHUNKS] = 1 << (p % 8);
    }
    let fold = BitFold::new(&weights);
    out.count(CHUNKS);
    out.es(&weights);
    out.bytes(rows.as_flattened());
    let cols: [[u8; BLOCK]; CHUNKS] = std::array::from_fn(|j| std::array::from_fn(|p| rows[p][j]));
    let mut folded = [F192::ZERO; BLOCK];
    fold.fold_columns(&cols, &mut folded);
    out.es(&folded);
}

fn bit_fold(rng: &mut SplitMix64) -> Out {
    let mut out = Out::default();
    out.count(5);
    bit_fold_case::<8>(rng, &mut out);
    bit_fold_case::<16>(rng, &mut out);
    bit_fold_case::<32>(rng, &mut out);
    bit_fold_case::<64>(rng, &mut out);
    bit_fold_case::<128>(rng, &mut out);
    out
}

fn multilinear_scalars(rng: &mut SplitMix64) -> Out {
    let mut out = Out::default();

    let mut triples: Vec<[F192; 3]> = Vec::new();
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

    let mut pairs: Vec<(Vec<F192>, Vec<F192>)> =
        [0, 1, 2, 3, 8, 17, 30, 63].map(|n| (rng.elements(n), rng.elements(n))).to_vec();
    let bits = |index: u64| -> Vec<F192> { (0..6).map(|i| F192::new(index >> i & 1, 0, 0)).collect() };
    pairs.extend([(bits(37), bits(37)), (bits(37), bits(36))]);
    out.count(pairs.len());
    for (r, x) in pairs {
        out.count(r.len());
        out.es(&r);
        out.es(&x);
        out.e(eq_eval(&r, &x));
    }

    let mut polynomials: Vec<(Vec<F192>, F192)> =
        [0, 1, 2, 3, 4, 17].map(|n| (rng.elements(n), rng.element())).to_vec();
    polynomials.extend([(rng.elements(5), F192::ZERO), (rng.elements(5), F192::ONE)]);
    out.count(polynomials.len());
    for (coefficients, point) in polynomials {
        out.count(coefficients.len());
        out.es(&coefficients);
        out.e(point);
        out.e(poly_eval(&coefficients, point));
    }
    out
}

fn multilinear_eq_table(rng: &mut SplitMix64) -> Out {
    let variables = [0, 1, 2, 3, 4, 5, 6, 9, 10, 11, 15, 16];
    let mut out = Out::default();
    out.count(variables.len() + 2);
    let mut points: Vec<Vec<F192>> = variables.map(|n| rng.elements(n)).to_vec();
    points.push((0..7).map(|i| F192::new(0b1011001 >> i & 1, 0, 0)).collect());
    points.push(vec![rng.element(), F192::ZERO, rng.element(), F192::ONE, F192::Y]);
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
    let mut cases: Vec<(Vec<F192>, Vec<F64>)> = Vec::new();
    let random_table = |rng: &mut SplitMix64, len: usize| -> Vec<F64> { (0..len).map(|_| F64(rng.next())).collect() };
    for n in [0, 1, 2, 3, 4, 5, 9, 10, 11, 12, 13, 16] {
        cases.push((rng.elements(n), random_table(rng, 1 << n)));
    }
    for n in [5, 12] {
        let table = (0..1u64 << n).map(|i| F64(i.wrapping_mul(0x9E37_79B9_7F4A_7C15))).collect();
        cases.push(((0..n).map(|i| F192::new(17 + i, 231 + 3 * i, 5 + 7 * i)).collect(), table));
    }
    cases.push(((0..11).map(|i| F192::new(i % 2, 0, 0)).collect(), random_table(rng, 1 << 11)));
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
    parallel::set_num_threads(4);
    let mut rng = SplitMix64(0x7072_6f76_6572);
    write(directory, "field/scalars.bin", &field_scalars(&mut rng));
    write(directory, "field/powers.bin", &field_powers(&mut rng));
    write(directory, "field/dot.bin", &field_dot(&mut rng));
    write(directory, "lanes/field.bin", &lanes_field(&mut rng));
    write(directory, "bit_fold.bin", &bit_fold(&mut rng));
    write(directory, "multilinear/scalars.bin", &multilinear_scalars(&mut rng));
    write(directory, "multilinear/eq_table.bin", &multilinear_eq_table(&mut rng));
    write(directory, "multilinear/shrink_eq_high.bin", &multilinear_shrink(&mut rng));
    write(directory, "multilinear/mle_eval.bin", &multilinear_mle_eval(&mut rng));
    write(directory, "utilities.bin", &utilities(&mut rng));
    write(directory, "hash/keccak_f_many.bin", &hash_keccak_f_many(&mut rng));
    write(directory, "hash/hash_many.bin", &hash_many(&mut rng));
    write(directory, "hash/pairs.bin", &hash_pairs(&mut rng));
    write(directory, "hash/positions.bin", &hash_positions(&mut rng));
}
