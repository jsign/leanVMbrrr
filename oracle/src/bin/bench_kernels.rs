//! The Rust half of the kernel benchmark: micro-benchmarks of upstream's kernels.
//! `src/bench/kernels.zig` is the Zig half, with the same input generator, sizes, pass counts and lines.
//!
//!     cargo run --release --bin bench_kernels -- [check] [filter]
//!
//! It writes no vectors. One line per kernel and size: its name, the element count, the timed passes,
//! the nanoseconds per element, and a checksum of the output. `check` runs every kernel once at a
//! small odd size and times nothing: its checksums are the ones the Zig tests hold. `filter` keeps the
//! kernels whose name contains it.
//!
//! Every kernel runs one warm-up pass and then its timed passes, so an in-place kernel has been applied
//! `passes + 1` times when its output is hashed.
//!
//! Upstream's kernels are called through their public entry points where they have one. The NTT
//! butterflies are `pub(super)`, so `mod kernels` copies them verbatim from
//! `crates/experimental_prover/pcs/src/ntt/kernels.rs` at the pinned commit, each with its lines, and
//! `keccak_f_reference` copies the verifier's permutation. `kernels::avx2_pclmul` is the one piece that
//! is not upstream's as it stands: see its comment.

#![allow(clippy::too_many_arguments, clippy::needless_range_loop, dead_code)]

// Upstream's `pcs` names the crate `primitives`, and the copies below keep its paths.
extern crate experimental_primitives as primitives;

use std::hint::black_box;
use std::time::Instant;

use primitives::field::gf2_64::{mul_wide, reduce};
use primitives::field::{F64, F128, F128Unreduced, mul4};
use primitives::{cast_slice, cast_slice_mut};

/// The generator of `src/kernels/generator.zig`.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn fill(&mut self, words: &mut [u64]) {
        for word in words {
            *word = self.next();
        }
    }
}

/// The checksum of `src/kernels/generator.zig`.
fn checksum(words: &[u64]) -> u64 {
    let mut hash = 0u64;
    for &word in words {
        hash = (hash ^ word).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        hash ^= hash >> 29;
    }
    hash
}

/// Every input is drawn from this seed, the operands one after the other.
const SEED: u64 = 1;

/// Words on a cache-line boundary, as the Zig side allocates them.
struct Words {
    ptr: *mut u64,
    len: usize,
}

impl Words {
    fn layout(len: usize) -> std::alloc::Layout {
        std::alloc::Layout::from_size_align(8 * len.max(1), 64).unwrap()
    }

    fn zeroed(len: usize) -> Self {
        // SAFETY: the layout has a nonzero size.
        let ptr = unsafe { std::alloc::alloc_zeroed(Self::layout(len)) }.cast::<u64>();
        assert!(!ptr.is_null());
        Self { ptr, len }
    }

    fn random(rng: &mut SplitMix64, len: usize) -> Self {
        let mut words = Self::zeroed(len);
        rng.fill(&mut words);
        words
    }
}

impl std::ops::Deref for Words {
    type Target = [u64];
    fn deref(&self) -> &[u64] {
        // SAFETY: `len` zero-initialized words, owned by `self`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl std::ops::DerefMut for Words {
    fn deref_mut(&mut self) -> &mut [u64] {
        // SAFETY: as `deref`, and the borrow is unique.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for Words {
    fn drop(&mut self) {
        // SAFETY: allocated in `zeroed` with this layout.
        unsafe { std::alloc::dealloc(self.ptr.cast(), Self::layout(self.len)) }
    }
}

struct Config {
    check: bool,
    filter: Option<String>,
}

impl Config {
    fn wants(&self, name: &str) -> bool {
        self.filter.as_deref().is_none_or(|filter| name.contains(filter))
    }

    /// The timed passes that cover `total` elements, or none when checking.
    fn passes(&self, total: usize, n: usize) -> usize {
        if self.check { 0 } else { total / n }
    }
}

/// One warm-up pass, then the timed ones: the nanoseconds the timed passes took.
fn time(passes: usize, mut pass: impl FnMut()) -> u128 {
    pass();
    let start = Instant::now();
    for _ in 0..passes {
        pass();
    }
    start.elapsed().as_nanos()
}

fn report(name: &str, n: usize, passes: usize, nanoseconds: u128, checksum: u64) {
    let per_element = if passes == 0 { 0.0 } else { nanoseconds as f64 / (passes as f64 * n as f64) };
    println!("{name}\t{n}\t{passes}\t{per_element:.4}\t{checksum:016x}");
}

// The field kernels: loops of ours over upstream's products.

#[inline(never)]
fn k_mul(out: &mut [F64], a: &[F64], b: &[F64]) {
    for ((out, &a), &b) in out.iter_mut().zip(a).zip(b) {
        *out = a * b;
    }
}

#[inline(never)]
fn e_mul(out: &mut [F128], a: &[F128], b: &[F128]) {
    for ((out, &a), &b) in out.iter_mut().zip(a).zip(b) {
        *out = a * b;
    }
}

/// Upstream's four-wide entry point. Without VPCLMULQDQ it is four scalar products.
#[inline(never)]
fn e_mul4(out: &mut [F128], a: &[F128], b: &[F128]) {
    let (out, a, b) = (out.as_chunks_mut::<4>().0, a.as_chunks::<4>().0, b.as_chunks::<4>().0);
    for ((out, a), b) in out.iter_mut().zip(a).zip(b) {
        *out = mul4(*a, *b);
    }
}

#[inline(never)]
fn e_dot(a: &[F128], b: &[F128]) -> F128 {
    let mut sum = F128Unreduced::ZERO;
    for (&a, &b) in a.iter().zip(b) {
        sum ^= a.mul_unreduced(b);
    }
    sum.reduce()
}

/// The four squares: upstream's `F64::square`, which is PDEP wherever BMI2 is on; PCLMULQDQ of the word
/// with itself, as upstream's `square_wide` does without BMI2; the product of the word with itself; and
/// the verifier's shifts and masks.
#[derive(Clone, Copy)]
enum Square {
    Deposit,
    Carryless,
    Product,
    Spread,
}

impl Square {
    const ALL: [(Self, &str); 4] = [
        (Self::Deposit, "deposit"),
        (Self::Carryless, "carryless"),
        (Self::Product, "product"),
        (Self::Spread, "spread"),
    ];

    #[inline(always)]
    fn one(self, a: u64) -> u64 {
        match self {
            Self::Deposit => F64(a).square().0,
            Self::Carryless => reduce(mul_wide(a, a)),
            Self::Product => (F64(a) * F64(a)).0,
            Self::Spread => verifier::K(a).square().0,
        }
    }
}

macro_rules! square_kernels {
    ($($array:ident, $chain:ident, $method:expr;)*) => {$(
        #[inline(never)]
        fn $array(out: &mut [u64], a: &[u64]) {
            for (out, &a) in out.iter_mut().zip(a) {
                *out = $method.one(a);
            }
        }

        #[inline(never)]
        fn $chain(mut x: u64, count: usize) -> u64 {
            for _ in 0..count {
                x = $method.one(x);
            }
            x
        }
    )*};
}

square_kernels! {
    square_deposit, square_chain_deposit, Square::Deposit;
    square_carryless, square_chain_carryless, Square::Carryless;
    square_product, square_chain_product, Square::Product;
    square_spread, square_chain_spread, Square::Spread;
}

fn square_array(method: Square) -> fn(&mut [u64], &[u64]) {
    match method {
        Square::Deposit => square_deposit,
        Square::Carryless => square_carryless,
        Square::Product => square_product,
        Square::Spread => square_spread,
    }
}

fn square_chain(method: Square) -> fn(u64, usize) -> u64 {
    match method {
        Square::Deposit => square_chain_deposit,
        Square::Carryless => square_chain_carryless,
        Square::Product => square_chain_product,
        Square::Spread => square_chain_spread,
    }
}

// The Keccak kernels.

type State = [u64; 25];

#[inline(never)]
fn keccak_4(states: &mut [State]) {
    keccak256::keccak_f_many(states);
}

#[inline(never)]
fn keccak_1(states: &mut [State]) {
    for state in states {
        keccak256::keccak_f(state);
    }
}

#[inline(never)]
fn keccak_reference(states: &mut [State]) {
    for state in states {
        keccak_f_reference(state);
    }
}

const STATE_LANES: usize = 25;
const KECCAK_RC: [u64; 24] = keccak256::RC;
const KECCAK_RHO: [u32; STATE_LANES] = keccak256::RHO;
const KECCAK_PI: [usize; STATE_LANES] = keccak256::PI;

// Upstream: crates/verifier/src/hash.rs, lines 49 to 68, `keccak_f`: the permutation `src/keccak.zig`
// transcribes. Its module is private, and its constants are the `keccak256` crate's.
fn keccak_f_reference(a: &mut [u64; STATE_LANES]) {
    for rc in KECCAK_RC {
        // Row by row, so every index is a constant: an index computed per lane vectorizes to gathers.
        let c: [u64; 5] = std::array::from_fn(|x| a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20]);
        let d: [u64; 5] = std::array::from_fn(|x| c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1));
        for row in a.as_chunks_mut::<5>().0 {
            for (lane, d) in row.iter_mut().zip(d) {
                *lane ^= d;
            }
        }
        let mut b = [0u64; STATE_LANES];
        for i in 0..STATE_LANES {
            b[KECCAK_PI[i]] = a[i].rotate_left(KECCAK_RHO[i]);
        }
        for (row, b) in a.as_chunks_mut::<5>().0.iter_mut().zip(b.as_chunks::<5>().0) {
            *row = std::array::from_fn(|x| b[x] ^ (!b[(x + 1) % 5] & b[(x + 2) % 5]));
        }
        a[0] ^= rc;
    }
}

// The NTT kernels.

#[inline(never)]
fn ntt_layer(block: &mut [F64], twiddle: F64, half: usize, lanes: usize) {
    kernels::butterfly_interleaved_block(block, twiddle, half, lanes);
}

/// What upstream runs here: with no VPCLMULQDQ, its radix-8 sweep is twelve row butterflies per group.
#[inline(never)]
fn ntt_radix8_rows(block: &mut [F64], t: &[F64; 7], eighth: usize, lanes: usize) {
    kernels::butterfly_interleaved_fused_3layer(block, None, t, eighth, lanes);
}

/// Upstream's register kernel on PCLMULQDQ: see `avx2_pclmul`.
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx2"))]
#[inline(never)]
fn ntt_radix8_registers(block: &mut [F64], t: &[F64; 7], eighth: usize, lanes: usize) {
    kernels::avx2_pclmul::butterfly_interleaved_fused_3layer(block, None, t, eighth, lanes);
}

/// Verbatim copies from `crates/experimental_prover/pcs/src/ntt/kernels.rs` at the pinned commit, all
/// but `avx2_pclmul` at the end. The `cfg` arms are upstream's: on a machine without VPCLMULQDQ the
/// radix-8 sweep compiles to `fused_rows` over `radix8_butterflies`, and with it to `avx2::fused_sweep`.
mod kernels {
    use primitives::field::F64;

    // Upstream: kernels.rs, lines 7 to 49, `fused_rows`.
    /// Visit every row group of a fused multi-layer block.
    ///
    /// ```text
    ///     the block is N slabs of equal height
    ///
    ///     slab 0:     row 0   row 1   ...   row r   ...
    ///     slab 1:     row 0   row 1   ...   row r   ...
    ///     ...
    ///     slab N-1:   row 0   row 1   ...   row r   ...
    ///
    ///     group r  =  row r of every slab
    /// ```
    ///
    /// - Each slab hands out its rows in turn, so the groups are disjoint without any pointer arithmetic.
    /// - A source, when given, is a separate buffer of the block's length, cut the same way.
    /// - With no source, a group is read in place.
    #[inline(always)]
    fn fused_rows<const N: usize>(
        block: &mut [F64],
        src: Option<&[F64]>,
        stride_rows: usize,
        num_ntts: usize,
        do_one: impl Fn(Option<[&[F64]; N]>, &mut [&mut [F64]; N]),
    ) {
        // Words from one slab to the next.
        let stride = stride_rows * num_ntts;
        let len = block.len();
        debug_assert_eq!(len, N * stride);
        let mut slabs = block.chunks_exact_mut(stride);
        let mut block_rows: [_; N] = std::array::from_fn(|_| slabs.next().unwrap().chunks_exact_mut(num_ntts));
        let mut src_rows = src.map(|src| {
            debug_assert_eq!(src.len(), len);
            let mut slabs = src.chunks_exact(stride);
            std::array::from_fn::<_, N, _>(|_| slabs.next().unwrap().chunks_exact(num_ntts))
        });
        for _ in 0..stride_rows {
            let mut rows: [&mut [F64]; N] = block_rows.each_mut().map(|slab| slab.next().unwrap());
            let srcs = src_rows
                .as_mut()
                .map(|slabs| slabs.each_mut().map(|slab| slab.next().unwrap()));
            do_one(srcs, &mut rows);
        }
    }

    // Upstream: kernels.rs, lines 51 to 72, `radix8_schedule`.
    /// The twelve butterflies of one radix-8 row group, as `butterfly(top row, bottom row, twiddle)` calls in order.
    ///
    /// - Layer L: rows 4 apart, one twiddle for the whole block.
    /// - Layer L+1: rows 2 apart, one twiddle per half.
    /// - Layer L+2: adjacent rows, one twiddle per quarter.
    ///
    /// The twiddles are breadth-first, as in [`butterfly_interleaved_fused_3layer`].
    #[inline(always)]
    fn radix8_schedule(mut butterfly: impl FnMut(usize, usize, usize)) {
        butterfly(0, 4, 0);
        butterfly(1, 5, 0);
        butterfly(2, 6, 0);
        butterfly(3, 7, 0);
        butterfly(0, 2, 1);
        butterfly(1, 3, 1);
        butterfly(4, 6, 2);
        butterfly(5, 7, 2);
        butterfly(0, 1, 3);
        butterfly(2, 3, 4);
        butterfly(4, 5, 5);
        butterfly(6, 7, 6);
    }

    // Upstream: kernels.rs, lines 86 to 171, `butterfly_interleaved_fused_3layer`.
    /// Layers L, L+1 and L+2 fused into one sweep over a layer-L block.
    ///
    /// ```text
    ///     a group is 8 rows, e = (block rows) / 8 apart:  r, r + e, ..., r + 7e
    ///
    ///     layer L     pairs rows 4e apart
    ///     layer L+1   pairs rows 2e apart
    ///     layer L+2   pairs rows  e apart
    /// ```
    ///
    /// - The eight rows stay in L1 across all twelve butterflies.
    /// - The seven twiddles are breadth-first: one for layer L, two for L+1, four for L+2.
    pub(super) fn butterfly_interleaved_fused_3layer(
        block: &mut [F64],
        src: Option<&[F64]>,
        t: &[F64; 7],
        eighth: usize,
        num_ntts: usize,
    ) {
        // On AVX-512 the whole sweep is one target-feature function, so each group's butterflies run on registers
        // inside the sweep's loop: a call per group would pass the vectors through memory.
        #[cfg(all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"))]
        {
            #[inline]
            #[target_feature(enable = "vpclmulqdq", enable = "avx512f", enable = "avx512bw")]
            fn sweep(block: &mut [F64], src: Option<&[F64]>, t: &[F64; 7], eighth: usize, num_ntts: usize) {
                fused_sweep_avx512::<8, 7>(
                    block,
                    src,
                    eighth,
                    num_ntts,
                    t,
                    #[inline(always)]
                    |v, t, vectors| {
                        radix8_schedule(
                            #[inline(always)]
                            |top, bot, k| butterfly_regs(v, top, bot, t[k], vectors),
                        );
                    },
                );
            }
            // SAFETY: this code is compiled only where VPCLMULQDQ and AVX-512F are enabled, and `primitives`
            // refuses to build there without the AVX-512BW the sweep adds.
            unsafe { sweep(block, src, t, eighth, num_ntts) }
        }
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "vpclmulqdq",
            target_feature = "avx2",
            not(target_feature = "avx512f")
        ))]
        {
            #[inline]
            #[target_feature(enable = "vpclmulqdq", enable = "avx2")]
            fn sweep(block: &mut [F64], src: Option<&[F64]>, t: &[F64; 7], eighth: usize, num_ntts: usize) {
                avx2::fused_sweep::<8, 7>(
                    block,
                    src,
                    eighth,
                    num_ntts,
                    t,
                    #[inline(always)]
                    |v, t| {
                        radix8_schedule(
                            #[inline(always)]
                            |top, bot, k| avx2::butterfly_regs(v, top, bot, t[k]),
                        );
                    },
                );
            }
            // SAFETY: this code is compiled only where VPCLMULQDQ and AVX2 are enabled.
            unsafe { sweep(block, src, t, eighth, num_ntts) }
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"),
            all(
                target_arch = "x86_64",
                target_feature = "vpclmulqdq",
                target_feature = "avx2",
                not(target_feature = "avx512f")
            )
        )))]
        fused_rows::<8>(block, src, eighth, num_ntts, |src, rows| {
            radix8_butterflies(src, rows, t)
        });
    }

    // Upstream: kernels.rs, lines 196 to 243, `radix8_butterflies`, `butterfly_rows` and `copy_rows`.
    /// The twelve butterflies of one radix-8 row group, with its seven twiddles breadth-first.
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"),
        all(
            target_arch = "x86_64",
            target_feature = "vpclmulqdq",
            target_feature = "avx2",
            not(target_feature = "avx512f")
        )
    )))]
    #[inline(always)]
    fn radix8_butterflies(src: Option<[&[F64]; 8]>, rows: &mut [&mut [F64]; 8], t: &[F64; 7]) {
        copy_rows(src, rows);
        radix8_schedule(|top, bot, k| butterfly_rows(rows, top, bot, t[k]));
    }

    /// [`butterfly_lanes`] on rows `top` and `bot` of a row group.
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"),
        all(
            target_arch = "x86_64",
            target_feature = "vpclmulqdq",
            target_feature = "avx2",
            not(target_feature = "avx512f")
        )
    )))]
    #[inline(always)]
    fn butterfly_rows<const N: usize>(rows: &mut [&mut [F64]; N], top: usize, bot: usize, twiddle: F64) {
        let [top, bot] = rows.get_disjoint_mut([top, bot]).unwrap();
        butterfly_lanes(top, bot, twiddle);
    }

    /// Copy the rows that are read from a source into the rows that are written, where the two differ.
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"),
        all(
            target_arch = "x86_64",
            target_feature = "vpclmulqdq",
            target_feature = "avx2",
            not(target_feature = "avx512f")
        )
    )))]
    #[inline(always)]
    fn copy_rows<const N: usize>(src: Option<[&[F64]; N]>, rows: &mut [&mut [F64]; N]) {
        for (from, row) in src.iter().flatten().zip(rows.iter_mut()) {
            row.copy_from_slice(from);
        }
    }

    // Upstream: kernels.rs, lines 337 to 345, `butterfly_interleaved_block`.
    #[inline]
    pub(super) fn butterfly_interleaved_block(block: &mut [F64], twiddle: F64, block_size_half: usize, num_ntts: usize) {
        let half_offset = block_size_half * num_ntts;
        let (top, bot) = block.split_at_mut(half_offset);
        for r in 0..block_size_half {
            let off = r * num_ntts;
            butterfly_lanes(&mut top[off..off + num_ntts], &mut bot[off..off + num_ntts], twiddle);
        }
    }

    // Upstream: kernels.rs, lines 347 to 400, `butterfly_lanes`.
    /// Butterfly all `num_ntts` lanes of one (top row, bottom row) pair with a
    /// shared twiddle: new_u = u + v*t; new_v = v + new_u.
    ///
    /// On NEON this processes eight lanes per iteration, and the scalar path handles the rest.
    #[inline]
    fn butterfly_lanes(top: &mut [F64], bot: &mut [F64], twiddle: F64) {
        debug_assert_eq!(top.len(), bot.len());
        // The lanes the vector kernels cover; the scalar loop at the end takes the rest.
        let done: usize;
        // Every layer's block 0 has twiddle zero: the butterfly is then `v' = v + u`, no product.
        if twiddle == F64::ZERO {
            for (v, &u) in bot.iter_mut().zip(top.iter()) {
                *v += u;
            }
            return;
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "vpclmulqdq", target_feature = "avx512f"))]
        {
            // SAFETY: this code is compiled only where VPCLMULQDQ and AVX-512F are enabled, and `primitives`
            // refuses to build there without the AVX-512BW the kernel adds.
            unsafe { butterfly_lanes_avx512(top, bot, twiddle.0) };
            done = top.len();
        }
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "pclmulqdq",
            target_feature = "avx2",
            not(all(target_feature = "vpclmulqdq", target_feature = "avx512f"))
        ))]
        {
            // SAFETY: this code is compiled only where PCLMULQDQ and AVX2 are enabled, and every such
            // machine runs the kernel's features.
            unsafe { butterfly_lanes_avx2(top, bot, twiddle.0) };
            done = top.len();
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
        {
            // SAFETY: the aes target feature is enabled at compile time, and NEON is in the aarch64 baseline.
            done = unsafe { butterfly_lanes_neon(top, bot, twiddle.0) };
        }
        #[cfg(not(any(
            all(target_arch = "aarch64", target_feature = "aes"),
            all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx2")
        )))]
        {
            done = 0;
        }
        for lane in done..top.len() {
            let v = bot[lane];
            let new_u = top[lane] + v * twiddle;
            top[lane] = new_u;
            bot[lane] = v + new_u;
        }
    }

    // Upstream: kernels.rs, lines 437 to 518, `butterfly_lanes_avx2` and `butterfly_ymm`.
    /// [`butterfly_lanes_avx512`] at half the width, for a machine with AVX2 but not both
    /// VPCLMULQDQ and AVX-512.
    ///
    /// A tail of fewer than four lanes goes through a zero-padded vector, where the butterfly of zeros is zero.
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "pclmulqdq",
        target_feature = "avx2",
        not(all(target_feature = "vpclmulqdq", target_feature = "avx512f"))
    ))]
    #[inline]
    #[target_feature(enable = "pclmulqdq", enable = "avx2")]
    #[cfg_attr(target_feature = "vpclmulqdq", target_feature(enable = "vpclmulqdq"))]
    fn butterfly_lanes_avx2(top: &mut [F64], bot: &mut [F64], twiddle: u64) {
        use core::arch::x86_64::*;
        use primitives::{load_at, store_at};

        let vectors = top.len() / 4;
        for i in 0..vectors {
            let (new_u, new_v) = butterfly_ymm(load_at(top, 4 * i), load_at(bot, 4 * i), twiddle);
            store_at(top, 4 * i, new_u);
            store_at(bot, 4 * i, new_v);
        }
        let tail = top.len() - 4 * vectors;
        if tail != 0 {
            let (mut u, mut v) = ([F64::ZERO; 4], [F64::ZERO; 4]);
            u[..tail].copy_from_slice(&top[4 * vectors..]);
            v[..tail].copy_from_slice(&bot[4 * vectors..]);
            let (new_u, new_v) = butterfly_ymm(load_at::<_, __m256i>(&u, 0), load_at::<_, __m256i>(&v, 0), twiddle);
            store_at(&mut u, 0, new_u);
            store_at(&mut v, 0, new_v);
            top[4 * vectors..].copy_from_slice(&u[..tail]);
            bot[4 * vectors..].copy_from_slice(&v[..tail]);
        }
    }

    /// Four butterflies `u' = u + v * t`, `v' = v + u'` in registers: the products one per 128-bit
    /// lane, even lanes then odd lanes as in `mul_xor_avx512`, then one shift-and-XOR reduction.
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "pclmulqdq",
        target_feature = "avx2",
        not(all(target_feature = "vpclmulqdq", target_feature = "avx512f"))
    ))]
    #[inline]
    #[target_feature(enable = "pclmulqdq", enable = "avx2")]
    #[cfg_attr(target_feature = "vpclmulqdq", target_feature(enable = "vpclmulqdq"))]
    fn butterfly_ymm(
        u: core::arch::x86_64::__m256i,
        v: core::arch::x86_64::__m256i,
        twiddle: u64,
    ) -> (core::arch::x86_64::__m256i, core::arch::x86_64::__m256i) {
        use core::arch::x86_64::*;
        use primitives::field::gf2_64x2::x86_64::reduce_halves256;

        #[cfg(target_feature = "vpclmulqdq")]
        let (even, odd) = {
            let tw = _mm256_set1_epi64x(twiddle as i64);
            (
                _mm256_clmulepi64_epi128::<0x00>(v, tw),
                _mm256_clmulepi64_epi128::<0x11>(v, tw),
            )
        };
        // Four 128-bit multiplies; immediate bit 0 picks the qword of `v`.
        #[cfg(not(target_feature = "vpclmulqdq"))]
        let (even, odd) = {
            let tw = _mm_cvtsi64_si128(twiddle as i64);
            let (v01, v23) = (_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
            (
                _mm256_set_m128i(
                    _mm_clmulepi64_si128::<0x00>(v23, tw),
                    _mm_clmulepi64_si128::<0x00>(v01, tw),
                ),
                _mm256_set_m128i(
                    _mm_clmulepi64_si128::<0x01>(v23, tw),
                    _mm_clmulepi64_si128::<0x01>(v01, tw),
                ),
            )
        };
        let new_u = _mm256_xor_si256(u, reduce_halves256(even, odd));
        (new_u, _mm256_xor_si256(v, new_u))
    }

    // Upstream: kernels.rs, lines 747 to 900, `mod avx2` without `transpose_butterfly_lanes`.
    /// The AVX-512 register kernels at half the width, for a machine with VPCLMULQDQ but no AVX-512.
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "vpclmulqdq",
        target_feature = "avx2",
        not(target_feature = "avx512f")
    ))]
    mod avx2 {
        use core::arch::x86_64::*;

        use primitives::field::F64;
        use primitives::field::gf2_64x2::x86_64::reduce_halves256;
        use primitives::{load_at, store_at};

        use super::fused_rows;

        /// Four-lane vectors of every row that a register kernel keeps in flight, as on AVX-512.
        const LANE_VECTORS: usize = 2;

        /// A broadcast twiddle, and whether it is zero: the butterfly is then `v' = v + u`, with no product.
        pub(super) type Twiddle = (__m256i, bool);

        /// The vectors of `N` rows held in registers: `v[row][k]` is vector `k` of the row.
        pub(super) type RowVectors<const N: usize> = [[__m256i; LANE_VECTORS]; N];

        /// `u ^ v * tw` in each of the four lanes, as `mul_xor_avx512`.
        #[inline]
        #[target_feature(enable = "vpclmulqdq", enable = "avx2")]
        fn mul_xor(u: __m256i, v: __m256i, tw: __m256i) -> __m256i {
            let even = _mm256_clmulepi64_epi128::<0x00>(v, tw);
            let odd = _mm256_clmulepi64_epi128::<0x11>(v, tw);
            _mm256_xor_si256(u, reduce_halves256(even, odd))
        }

        /// Words `4i..4i + n` of `src`, then zeros.
        ///
        /// A short tail goes through a padded copy rather than `vpmaskmovq`, which AMD lets fault on masked-out words.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn load_prefix(src: &[F64], i: usize, n: usize) -> __m256i {
            if n == 0 {
                return _mm256_setzero_si256();
            }
            assert!(n <= 4 && 4 * i + n <= src.len());
            if n == 4 {
                return load_at(src, 4 * i);
            }
            let mut words = [F64::ZERO; 4];
            words[..n].copy_from_slice(&src[4 * i..4 * i + n]);
            load_at(&words, 0)
        }

        /// Store the first `n` words of `v` at word `4i` of `dst`, as [`load_prefix`] reads them.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn store_prefix(dst: &mut [F64], i: usize, n: usize, v: __m256i) {
            if n == 0 {
                return;
            }
            assert!(n <= 4 && 4 * i + n <= dst.len());
            if n == 4 {
                return store_at(dst, 4 * i, v);
            }
            let mut words = [F64::ZERO; 4];
            store_at(&mut words, 0, v);
            dst[4 * i..4 * i + n].copy_from_slice(&words[..n]);
        }

        /// Butterfly rows `top` and `bot` of every vector in flight.
        #[inline]
        #[target_feature(enable = "vpclmulqdq", enable = "avx2")]
        pub(super) fn butterfly_regs<const N: usize>(v: &mut RowVectors<N>, top: usize, bot: usize, (tw, zero): Twiddle) {
            for k in 0..LANE_VECTORS {
                let (u, w) = (v[top][k], v[bot][k]);
                let new_u = if zero { u } else { mul_xor(u, w, tw) };
                v[top][k] = new_u;
                v[bot][k] = _mm256_xor_si256(w, new_u);
            }
        }

        /// The sweep of [`fused_rows`] with `kernel` on registers: [`fused_lanes`] for each row group.
        #[inline]
        #[target_feature(enable = "vpclmulqdq", enable = "avx2")]
        pub(super) fn fused_sweep<const N: usize, const T: usize>(
            block: &mut [F64],
            src: Option<&[F64]>,
            stride_rows: usize,
            num_ntts: usize,
            twiddles: &[F64; T],
            kernel: impl Fn(&mut RowVectors<N>, &[Twiddle; T]),
        ) {
            fused_rows::<N>(block, src, stride_rows, num_ntts, |src, rows| {
                fused_lanes(
                    src,
                    rows,
                    twiddles,
                    #[inline(always)]
                    |v, t| kernel(v, t),
                )
            });
        }

        /// `fused_lanes_avx512` at half the width: [`LANE_VECTORS`] four-lane vectors of every row at a time.
        #[inline]
        #[target_feature(enable = "vpclmulqdq", enable = "avx2")]
        fn fused_lanes<const N: usize, const T: usize>(
            src: Option<[&[F64]; N]>,
            rows: &mut [&mut [F64]; N],
            twiddles: &[F64; T],
            kernel: impl Fn(&mut RowVectors<N>, &[Twiddle; T]),
        ) {
            const CHUNK: usize = 4 * LANE_VECTORS;
            let len = rows[0].len();
            debug_assert!(rows.iter().all(|row| row.len() == len));
            debug_assert!(src.iter().flatten().all(|row| row.len() == len));
            let tw = twiddles.map(|t| (_mm256_set1_epi64x(t.0 as i64), t == F64::ZERO));
            let mut lane = 0;
            while lane + CHUNK <= len {
                let chunks: [&mut [F64; CHUNK]; N] = rows
                    .each_mut()
                    .map(|row| (&mut row[lane..lane + CHUNK]).try_into().unwrap());
                let mut v: RowVectors<N> = match &src {
                    Some(src) => std::array::from_fn(|i| {
                        let from: &[F64; CHUNK] = src[i][lane..lane + CHUNK].try_into().unwrap();
                        std::array::from_fn(|k| load_at(from, 4 * k))
                    }),
                    None => std::array::from_fn(|i| std::array::from_fn(|k| load_at(&*chunks[i], 4 * k))),
                };
                kernel(&mut v, &tw);
                for i in 0..N {
                    for k in 0..LANE_VECTORS {
                        store_at(chunks[i], 4 * k, v[i][k]);
                    }
                }
                lane += CHUNK;
            }
            if lane < len {
                let reg = lane / 4;
                // The lanes of vector `k` of the short chunk: all four, the row's last few, or none.
                let n = |k: usize| len.saturating_sub(lane + 4 * k).min(4);
                let mut v: RowVectors<N> = std::array::from_fn(|i| {
                    std::array::from_fn(|k| match &src {
                        Some(src) => load_prefix(src[i], reg + k, n(k)),
                        None => load_prefix(&*rows[i], reg + k, n(k)),
                    })
                });
                kernel(&mut v, &tw);
                for i in 0..N {
                    for k in 0..LANE_VECTORS {
                        store_prefix(rows[i], reg + k, n(k), v[i][k]);
                    }
                }
            }
        }
    }

    /// NOT A VERBATIM COPY. Upstream's register kernel for a machine with VPCLMULQDQ and no AVX-512 (`mod avx2` of kernels.rs,
    /// lines 754 to 900), made to run without VPCLMULQDQ. Two things differ from upstream, and nothing else:
    ///
    /// - `mul_xor` takes its four 128-bit products as upstream's `butterfly_ymm` does without VPCLMULQDQ
    ///   (lines 501 to 515), where upstream's has two 256-bit ones, so a twiddle is one qword in an XMM
    ///   register and not a broadcast.
    /// - The `target_feature` attributes name `pclmulqdq` for `vpclmulqdq`.
    ///
    /// This is the like-for-like counterpart of `fused_radix8_registers` in `src/kernels/ntt.zig`. Upstream
    /// does not build this on such a machine: it falls back to the row form. It sits in this module to reach
    /// `fused_rows` and `radix8_schedule`.
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq", target_feature = "avx2"))]
    pub(super) mod avx2_pclmul {
        use core::arch::x86_64::*;

        use primitives::field::F64;
        use primitives::field::gf2_64x2::x86_64::reduce_halves256;
        use primitives::{load_at, store_at};

        use super::{fused_rows, radix8_schedule};

        /// Four-lane vectors of every row that a register kernel keeps in flight, as on AVX-512.
        const LANE_VECTORS: usize = 2;

        /// A broadcast twiddle, and whether it is zero: the butterfly is then `v' = v + u`, with no product.
        pub(super) type Twiddle = (__m128i, bool);

        /// The vectors of `N` rows held in registers: `v[row][k]` is vector `k` of the row.
        pub(super) type RowVectors<const N: usize> = [[__m256i; LANE_VECTORS]; N];

        /// `u ^ v * tw` in each of the four lanes, as `mul_xor_avx512`.
        #[inline]
        #[target_feature(enable = "pclmulqdq", enable = "avx2")]
        fn mul_xor(u: __m256i, v: __m256i, tw: __m128i) -> __m256i {
            // Four 128-bit multiplies; immediate bit 0 picks the qword of `v`.
            let (v01, v23) = (_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
            let even = _mm256_set_m128i(
                _mm_clmulepi64_si128::<0x00>(v23, tw),
                _mm_clmulepi64_si128::<0x00>(v01, tw),
            );
            let odd = _mm256_set_m128i(
                _mm_clmulepi64_si128::<0x01>(v23, tw),
                _mm_clmulepi64_si128::<0x01>(v01, tw),
            );
            _mm256_xor_si256(u, reduce_halves256(even, odd))
        }

        /// Words `4i..4i + n` of `src`, then zeros.
        ///
        /// A short tail goes through a padded copy rather than `vpmaskmovq`, which AMD lets fault on masked-out words.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn load_prefix(src: &[F64], i: usize, n: usize) -> __m256i {
            if n == 0 {
                return _mm256_setzero_si256();
            }
            assert!(n <= 4 && 4 * i + n <= src.len());
            if n == 4 {
                return load_at(src, 4 * i);
            }
            let mut words = [F64::ZERO; 4];
            words[..n].copy_from_slice(&src[4 * i..4 * i + n]);
            load_at(&words, 0)
        }

        /// Store the first `n` words of `v` at word `4i` of `dst`, as [`load_prefix`] reads them.
        #[inline]
        #[target_feature(enable = "avx2")]
        fn store_prefix(dst: &mut [F64], i: usize, n: usize, v: __m256i) {
            if n == 0 {
                return;
            }
            assert!(n <= 4 && 4 * i + n <= dst.len());
            if n == 4 {
                return store_at(dst, 4 * i, v);
            }
            let mut words = [F64::ZERO; 4];
            store_at(&mut words, 0, v);
            dst[4 * i..4 * i + n].copy_from_slice(&words[..n]);
        }

        /// Butterfly rows `top` and `bot` of every vector in flight.
        #[inline]
        #[target_feature(enable = "pclmulqdq", enable = "avx2")]
        pub(super) fn butterfly_regs<const N: usize>(v: &mut RowVectors<N>, top: usize, bot: usize, (tw, zero): Twiddle) {
            for k in 0..LANE_VECTORS {
                let (u, w) = (v[top][k], v[bot][k]);
                let new_u = if zero { u } else { mul_xor(u, w, tw) };
                v[top][k] = new_u;
                v[bot][k] = _mm256_xor_si256(w, new_u);
            }
        }

        /// The sweep of [`fused_rows`] with `kernel` on registers: [`fused_lanes`] for each row group.
        #[inline]
        #[target_feature(enable = "pclmulqdq", enable = "avx2")]
        pub(super) fn fused_sweep<const N: usize, const T: usize>(
            block: &mut [F64],
            src: Option<&[F64]>,
            stride_rows: usize,
            num_ntts: usize,
            twiddles: &[F64; T],
            kernel: impl Fn(&mut RowVectors<N>, &[Twiddle; T]),
        ) {
            fused_rows::<N>(block, src, stride_rows, num_ntts, |src, rows| {
                fused_lanes(
                    src,
                    rows,
                    twiddles,
                    #[inline(always)]
                    |v, t| kernel(v, t),
                )
            });
        }

        /// `fused_lanes_avx512` at half the width: [`LANE_VECTORS`] four-lane vectors of every row at a time.
        #[inline]
        #[target_feature(enable = "pclmulqdq", enable = "avx2")]
        fn fused_lanes<const N: usize, const T: usize>(
            src: Option<[&[F64]; N]>,
            rows: &mut [&mut [F64]; N],
            twiddles: &[F64; T],
            kernel: impl Fn(&mut RowVectors<N>, &[Twiddle; T]),
        ) {
            const CHUNK: usize = 4 * LANE_VECTORS;
            let len = rows[0].len();
            debug_assert!(rows.iter().all(|row| row.len() == len));
            debug_assert!(src.iter().flatten().all(|row| row.len() == len));
            let tw = twiddles.map(|t| (_mm_cvtsi64_si128(t.0 as i64), t == F64::ZERO));
            let mut lane = 0;
            while lane + CHUNK <= len {
                let chunks: [&mut [F64; CHUNK]; N] = rows
                    .each_mut()
                    .map(|row| (&mut row[lane..lane + CHUNK]).try_into().unwrap());
                let mut v: RowVectors<N> = match &src {
                    Some(src) => std::array::from_fn(|i| {
                        let from: &[F64; CHUNK] = src[i][lane..lane + CHUNK].try_into().unwrap();
                        std::array::from_fn(|k| load_at(from, 4 * k))
                    }),
                    None => std::array::from_fn(|i| std::array::from_fn(|k| load_at(&*chunks[i], 4 * k))),
                };
                kernel(&mut v, &tw);
                for i in 0..N {
                    for k in 0..LANE_VECTORS {
                        store_at(chunks[i], 4 * k, v[i][k]);
                    }
                }
                lane += CHUNK;
            }
            if lane < len {
                let reg = lane / 4;
                // The lanes of vector `k` of the short chunk: all four, the row's last few, or none.
                let n = |k: usize| len.saturating_sub(lane + 4 * k).min(4);
                let mut v: RowVectors<N> = std::array::from_fn(|i| {
                    std::array::from_fn(|k| match &src {
                        Some(src) => load_prefix(src[i], reg + k, n(k)),
                        None => load_prefix(&*rows[i], reg + k, n(k)),
                    })
                });
                kernel(&mut v, &tw);
                for i in 0..N {
                    for k in 0..LANE_VECTORS {
                        store_prefix(rows[i], reg + k, n(k), v[i][k]);
                    }
                }
            }
        }

        /// The radix-8 sweep over the register kernel: upstream's arm of `butterfly_interleaved_fused_3layer`
        /// for VPCLMULQDQ without AVX-512 (lines 138 to 157).
        pub(crate) fn butterfly_interleaved_fused_3layer(
            block: &mut [F64],
            src: Option<&[F64]>,
            t: &[F64; 7],
            eighth: usize,
            num_ntts: usize,
        ) {
            #[inline]
            #[target_feature(enable = "pclmulqdq", enable = "avx2")]
            fn sweep(block: &mut [F64], src: Option<&[F64]>, t: &[F64; 7], eighth: usize, num_ntts: usize) {
                fused_sweep::<8, 7>(
                    block,
                    src,
                    eighth,
                    num_ntts,
                    t,
                    #[inline(always)]
                    |v, t| {
                        radix8_schedule(
                            #[inline(always)]
                            |top, bot, k| butterfly_regs(v, top, bot, t[k]),
                        );
                    },
                );
            }
            // SAFETY: this code is compiled only where PCLMULQDQ and AVX2 are enabled.
            unsafe { sweep(block, src, t, eighth, num_ntts) }
        }
    }
}

// The benchmarks. Each draws its inputs, runs its passes and prints one line.

fn bench_field(config: &Config, n: usize) {
    let passes = config.passes(1 << 26, n);
    if config.wants("k_mul") {
        let mut rng = SplitMix64(SEED);
        let (a, b, mut out) = (Words::random(&mut rng, n), Words::random(&mut rng, n), Words::zeroed(n));
        let ns = time(passes, || k_mul(cast_slice_mut(black_box(&mut out)), cast_slice(&a), cast_slice(&b)));
        report("k_mul", n, passes, ns, checksum(&out));
    }
    let mut rng = SplitMix64(SEED);
    let (a, b) = (Words::random(&mut rng, 2 * n), Words::random(&mut rng, 2 * n));
    if config.wants("e_mul") {
        let mut out = Words::zeroed(2 * n);
        let ns = time(passes, || e_mul(cast_slice_mut(black_box(&mut out)), cast_slice(&a), cast_slice(&b)));
        report("e_mul", n, passes, ns, checksum(&out));
    }
    if config.wants("e_mul4") && n % 4 == 0 {
        let mut out = Words::zeroed(2 * n);
        let ns = time(passes, || e_mul4(cast_slice_mut(black_box(&mut out)), cast_slice(&a), cast_slice(&b)));
        report("e_mul4", n, passes, ns, checksum(&out));
    }
    if config.wants("e_dot") {
        let mut sum = F128::ZERO;
        let ns = time(passes, || sum = e_dot(cast_slice(black_box(&a)), cast_slice(black_box(&b))));
        report("e_dot", n, passes, ns, checksum(&[sum.c0, sum.c1]));
    }
}

fn bench_squares(config: &Config, n: usize) {
    let mut rng = SplitMix64(SEED);
    let a = Words::random(&mut rng, n);
    for (method, label) in Square::ALL {
        // PDEP is microcoded on Zen 2, so it gets fewer passes: the same on both sides.
        let total = if matches!(method, Square::Deposit) { 1 << 23 } else { 1 << 26 };
        let passes = config.passes(total, n);
        let name = format!("k_square_{label}");
        if config.wants(&name) {
            let mut out = Words::zeroed(n);
            let kernel = square_array(method);
            let ns = time(passes, || kernel(black_box(&mut out), black_box(&a)));
            report(&name, n, passes, ns, checksum(&out));
        }
        let name = format!("k_square_chain_{label}");
        if config.wants(&name) {
            let mut x = a[0];
            let kernel = square_chain(method);
            let ns = time(passes, || x = kernel(black_box(x), black_box(n)));
            report(&name, n, passes, ns, checksum(&[x]));
        }
    }
}

fn bench_keccak(config: &Config, n: usize) {
    let passes = config.passes(1 << 21, n);
    let kernels: [(&str, fn(&mut [State])); 3] =
        [("keccak_4", keccak_4), ("keccak_1", keccak_1), ("keccak_reference", keccak_reference)];
    for (name, kernel) in kernels {
        if !config.wants(name) {
            continue;
        }
        let mut rng = SplitMix64(SEED);
        let mut words = Words::random(&mut rng, 25 * n);
        let states: &mut [State] = words.as_chunks_mut::<25>().0;
        let ns = time(passes, || kernel(black_box(states)));
        report(name, n, passes, ns, checksum(&words));
    }
}

/// `zero` clears the twiddles a layer's block 0 has at zero: the kernels then skip the product.
fn bench_ntt(config: &Config, slab_rows: [usize; 2], lanes: usize, zero: bool) {
    let suffix = if zero { "_zero" } else { "" };
    let name = format!("ntt_layer{suffix}");
    if config.wants(&name) {
        let n = 2 * slab_rows[0] * lanes;
        let passes = config.passes(1 << 26, n);
        let mut rng = SplitMix64(SEED);
        let mut block = Words::random(&mut rng, n);
        let twiddle = F64(if zero { 0 } else { rng.next() });
        let ns = time(passes, || {
            ntt_layer(cast_slice_mut(black_box(&mut block)), black_box(twiddle), black_box(slab_rows[0]), black_box(lanes))
        });
        report(&name, n, passes, ns, checksum(&block));
    }
    type Radix8 = fn(&mut [F64], &[F64; 7], usize, usize);
    let kernels: [(&str, Radix8); 2] =
        [("ntt_radix8_rows", ntt_radix8_rows), ("ntt_radix8_registers", ntt_radix8_registers)];
    for (name, kernel) in kernels {
        let name = format!("{name}{suffix}");
        if !config.wants(&name) {
            continue;
        }
        let n = 8 * slab_rows[1] * lanes;
        let passes = config.passes(1 << 26, n);
        let mut rng = SplitMix64(SEED);
        let mut block = Words::random(&mut rng, n);
        let mut t: [F64; 7] = std::array::from_fn(|_| F64(rng.next()));
        if zero {
            (t[0], t[1], t[3]) = (F64::ZERO, F64::ZERO, F64::ZERO);
        }
        let ns = time(passes, || {
            kernel(cast_slice_mut(black_box(&mut block)), black_box(&t), black_box(slab_rows[1]), black_box(lanes))
        });
        report(&name, n, passes, ns, checksum(&block));
    }
}

fn main() {
    let mut arguments: Vec<String> = std::env::args().skip(1).collect();
    let check = arguments.first().is_some_and(|argument| argument == "check");
    if check {
        arguments.remove(0);
    }
    let config = Config {
        check,
        filter: arguments.pop(),
    };
    if config.check {
        // Odd sizes, so that every tail runs: a lone state, a short vector, a short chunk.
        bench_field(&config, 1003);
        bench_squares(&config, 1003);
        bench_keccak(&config, 7);
        for zero in [false, true] {
            bench_ntt(&config, [5, 3], 13, zero);
            bench_ntt(&config, [2, 1], 128, zero);
        }
        return;
    }
    // One size that stays in L1 or L2 and one that does not. A row has 128 lanes, as a level-0 WHIR leaf.
    for n in [1 << 12, 1 << 22] {
        bench_field(&config, n);
        bench_squares(&config, n);
    }
    for n in [1 << 10, 1 << 18] {
        bench_keccak(&config, n);
    }
    // A radix-8 slab of 4 rows is 4 KiB, so the eight rows of a group fall in the same L1 sets, and
    // the block is the size of L1. Slabs of 3 rows do not line up, and slabs of 32 rows make an L2 block.
    for eighth in [3, 1 << 2, 1 << 5, 1 << 12] {
        bench_ntt(&config, [4 * eighth, eighth], 128, false);
    }
}
