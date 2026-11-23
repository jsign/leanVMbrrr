//! Products and squares in K and E on PCLMULQDQ, with their scalar twins.
//!
//! A K product is one carry-less product and a reduction. An E product is Karatsuba: three
//! carry-less products, the fold by y^2 = x*y + 1, and one reduction of both coefficients in one
//! register. Both folds are linear, so a sum of products accumulates unreduced and reduces once.
//!
//! K elements travel as their words, `[]u64`, and E elements as `[]E`.
//!
//! Upstream: `crates/experimental_prover/primitives/src/field/gf2_64.rs` (`x86_64::mul`,
//! `x86_64::clmul`, `x86_64::spread`, `reduce`) and `gf2_64x2.rs` (`x86_64::karatsuba`, `fold`,
//! `times_x`, `reduce`, `reduce_lanes256`, `reduce_halves256`, `F128Unreduced`).

const std = @import("std");
const stdx = @import("../stdx.zig");
const reference = @import("../field.zig");
const instructions = @import("instructions.zig");
const generator = @import("generator.zig");
const assert = stdx.assert;
const K = reference.K;
const E = reference.E;
const V2 = instructions.V2;
const V4 = instructions.V4;
const Bytes16 = instructions.Bytes16;
const Bytes32 = instructions.Bytes32;
const tier = instructions.tier;
const carryless_multiply = instructions.carryless_multiply;

/// The modulus of K below x^64, in the low qword. Upstream: `R64`.
const modulus_tail: V2 = .{ 0x1B, 0 };

/// `n * 0x1B` for a nibble `n`, which fits a byte. Upstream: `SPILL`.
const spill_table: Bytes16 = blk: {
    var table: [16]u8 = undefined;
    for (0..16) |n| table[n] = n ^ (n << 1) ^ (n << 3) ^ (n << 4);
    break :blk table;
};

/// `g(spill)` per top nibble `n` of a high word, in each 128-bit half: `spill = n ^ n>>1 ^ n>>3`
/// are the bits that `g(high) = high * 0x1B` pushes past x^63. Upstream: `G_SPILL_256`.
const g_spill_table: Bytes32 = blk: {
    var table: [32]u8 = undefined;
    for (0..32) |i| {
        const n = i % 16;
        const spill = n ^ (n >> 1) ^ (n >> 3);
        table[i] = spill ^ (spill << 1) ^ (spill << 3) ^ (spill << 4);
    }
    break :blk table;
};

comptime {
    // An index byte of zero must look up zero: every byte but the nibble's is one.
    assert(@as([16]u8, spill_table)[0] == 0);
    assert(@as([32]u8, g_spill_table)[0] == 0);
    assert(@as([32]u8, g_spill_table)[16] == 0);
}

/// One K product that never leaves the vector register: the carry-less product, one carry-less
/// fold of its high word by 0x1B, and a byte lookup for the four bits that fold spills past x^63.
///
/// Upstream: `gf2_64::x86_64::mul`.
pub inline fn product_k(a: u64, b: u64) u64 {
    const product = carryless_multiply(.{ a, 0 }, .{ b, 0 }, 0x00);
    const fold = carryless_multiply(product, modulus_tail, 0x01);
    // The spill is the nibble in byte 8. Moved to byte 0, every other index byte looks up zero.
    const fold_high: V2 = .{ fold[1], 0 };
    const spill: V2 = @bitCast(instructions.shuffle_bytes(spill_table, @bitCast(fold_high)));
    return (product ^ fold ^ spill)[0];
}

/// A 128-bit carry-less product modulo x^64 + x^4 + x^3 + x + 1, on integer registers.
///
/// Upstream: `gf2_64::reduce`.
pub inline fn reduce_words(low: u64, high: u64) u64 {
    const spill = (high >> 63) ^ (high >> 61) ^ (high >> 60);
    const folded = high ^ spill;
    return low ^ folded ^ (folded << 1) ^ (folded << 3) ^ (folded << 4);
}

/// How a K square forms its 128-bit carry-less square.
pub const SquareMethod = enum {
    /// PDEP spreads each half onto the even bits. Upstream: `x86_64::spread`, its choice with BMI2.
    deposit,
    /// PCLMULQDQ of the word with itself, reduced on integer registers. Upstream: `mul_wide`.
    carryless,
    /// The K product of the word with itself, which stays in the vector register.
    product,
    /// The reference arithmetic: shifts and masks.
    spread,
};

pub inline fn square_k_one(a: u64, comptime method: SquareMethod) u64 {
    switch (method) {
        .deposit => {
            const even: u64 = 0x5555_5555_5555_5555;
            const low = instructions.deposit_bits(a, even);
            const high = instructions.deposit_bits(a >> 32, even);
            return reduce_words(low, high);
        },
        .carryless => {
            const wide = carryless_multiply(.{ a, 0 }, .{ a, 0 }, 0x00);
            return reduce_words(wide[0], wide[1]);
        },
        .product => return product_k(a, a),
        .spread => return (K{ .word = a }).square().word,
    }
}

/// `x * p` for a 128-bit polynomial of degree at most 126: a one-bit shift across the qwords.
///
/// Upstream: `gf2_64x2::x86_64::times_x`.
inline fn times_x(p: V2) V2 {
    const carry = p >> @splat(63);
    // The carry of the low qword moves up, as one byte shift of the register.
    const zero: V2 = @splat(0);
    return (p << @splat(1)) | @shuffle(u64, carry, zero, [2]i32{ -1, 0 });
}

/// The Karatsuba product of two E elements, folded by y^2 = x*y + 1 and not reduced: the two
/// 128-bit coefficients of y^0 and y^1.
///
/// Upstream: `gf2_64x2::x86_64::karatsuba` and `fold`.
pub inline fn product_e_unreduced(a: V2, b: V2) [2]V2 {
    // `{ c0 ^ c1, 0 }`, as upstream's `pair(a.c0 ^ a.c1, 0)`: an operand loaded from memory then
    // takes its high word by a broadcast load. The product reads the low qwords alone, but the
    // compiler cannot see into the instruction, and a swap in place of the broadcast measured
    // slower.
    const a_sum = a ^ @shuffle(u64, a, undefined, [2]i32{ 1, 1 });
    const b_sum = b ^ @shuffle(u64, b, undefined, [2]i32{ 1, 1 });
    const p0 = carryless_multiply(a, b, 0x00);
    const p1 = carryless_multiply(a, b, 0x11);
    const p01 = carryless_multiply(a_sum, b_sum, 0x00);
    const d0 = p0 ^ p1;
    return .{ d0, p01 ^ d0 ^ times_x(p1) };
}

/// Qword `i` of the result is the reduction of `high[i] * x^64 + low[i]`:
/// `low ^ g(high) ^ g(spill)`, with `g(v) = z ^ z<<3` for `z = v ^ v<<1`, and `g(spill)` one byte
/// lookup on the top nibble of `high`.
///
/// Upstream: the body of `gf2_64x2::x86_64::reduce`.
inline fn reduce_pair(low: V2, high: V2) V2 {
    const table: Bytes16 = @as([32]u8, g_spill_table)[0..16].*;
    const nibbles: Bytes16 = @bitCast(high >> @splat(60));
    const g_spill: V2 = @bitCast(instructions.shuffle_bytes(table, nibbles));
    const z = high ^ (high << @splat(1));
    return (low ^ z) ^ (g_spill ^ (z << @splat(3)));
}

/// Both coefficients of an unreduced E element, reduced in one register.
///
/// Upstream: `gf2_64x2::x86_64::reduce`.
pub inline fn reduce_e(coefficients: [2]V2) V2 {
    const low: V2 = .{ coefficients[0][0], coefficients[1][0] };
    const high: V2 = .{ coefficients[0][1], coefficients[1][1] };
    return reduce_pair(low, high);
}

/// `reduce_pair` on the four qwords of a YMM register.
///
/// Upstream: `gf2_64x2::x86_64::reduce_lanes256`.
pub inline fn reduce_lanes(low: V4, high: V4) V4 {
    const nibbles: Bytes32 = @bitCast(high >> @splat(60));
    const g_spill: V4 = @bitCast(instructions.shuffle_bytes_256(g_spill_table, nibbles));
    const z = high ^ (high << @splat(1));
    return (low ^ z) ^ (g_spill ^ (z << @splat(3)));
}

/// Qword `i` is the reduction of lane `i`'s 128-bit product, `even` holding the products of
/// lanes 0 and 2 and `odd` those of lanes 1 and 3, one per 128-bit half.
///
/// Upstream: `gf2_64x2::x86_64::reduce_halves256`.
pub inline fn reduce_halves(even: V4, odd: V4) V4 {
    const low = @shuffle(u64, even, odd, [4]i32{ 0, -1, 2, -3 });
    const high = @shuffle(u64, even, odd, [4]i32{ 1, -2, 3, -4 });
    return reduce_lanes(low, high);
}

inline fn load_e(element: *const E) V2 {
    const words: *const [2]u64 = @ptrCast(element);
    return words.*;
}

inline fn store_e(element: *E, value: V2) void {
    const words: *[2]u64 = @ptrCast(element);
    words.* = value;
}

/// `products[i] = a[i] * b[i]` in K.
pub fn multiply_k(products: []u64, a: []const u64, b: []const u64) void {
    assert(products.len == a.len);
    assert(products.len == b.len);
    if (tier == .portable) return multiply_k_scalar(products, a, b);
    {
        @setRuntimeSafety(false);
        for (products, a, b) |*product, x, y| product.* = product_k(x, y);
    }
}

pub fn multiply_k_scalar(products: []u64, a: []const u64, b: []const u64) void {
    assert(products.len == a.len);
    assert(products.len == b.len);
    for (products, a, b) |*product, x, y| {
        product.* = (K{ .word = x }).multiply(.{ .word = y }).word;
    }
}

/// `products[i] = a[i] * b[i]` in E.
pub fn multiply_e(products: []E, a: []const E, b: []const E) void {
    assert(products.len == a.len);
    assert(products.len == b.len);
    if (tier == .portable) return multiply_e_scalar(products, a, b);
    {
        @setRuntimeSafety(false);
        for (products, a, b) |*product, *x, *y| {
            store_e(product, reduce_e(product_e_unreduced(load_e(x), load_e(y))));
        }
    }
}

/// `products[i] = a[i] * b[i]` in E, four at a time, two products reduced in one YMM register.
/// A tail of fewer than four goes through `multiply_e`.
///
/// Upstream: a loop over `mul4`, which without VPCLMULQDQ and AVX-512 is four `F128` products
/// that the compiler pairs into YMM reductions itself. It cannot pair two `vpshufb` written as
/// inline assembly, so the pairs are explicit here, with upstream's `reduce_halves256`.
pub fn multiply_e_4(products: []E, a: []const E, b: []const E) void {
    assert(products.len == a.len);
    assert(products.len == b.len);
    if (tier == .portable) return multiply_e_scalar(products, a, b);
    const groups = products.len / 4;
    {
        @setRuntimeSafety(false);
        for (0..groups) |group| {
            const at = 4 * group;
            var x: [4]V2 = undefined;
            var y: [4]V2 = undefined;
            inline for (0..4) |k| {
                x[k] = load_e(&a[at + k]);
                y[k] = load_e(&b[at + k]);
            }
            inline for (0..2) |half| {
                const p = product_e_unreduced(x[2 * half], y[2 * half]);
                const q = product_e_unreduced(x[2 * half + 1], y[2 * half + 1]);
                // Qwords 0 and 1 of the result are the coefficients of `p`, 2 and 3 those of `q`.
                const even = std.simd.join(p[0], q[0]);
                const odd = std.simd.join(p[1], q[1]);
                const reduced: [4]u64 = reduce_halves(even, odd);
                store_e(&products[at + 2 * half], reduced[0..2].*);
                store_e(&products[at + 2 * half + 1], reduced[2..4].*);
            }
        }
    }
    const done = 4 * groups;
    multiply_e(products[done..], a[done..], b[done..]);
}

pub fn multiply_e_scalar(products: []E, a: []const E, b: []const E) void {
    assert(products.len == a.len);
    assert(products.len == b.len);
    for (products, a, b) |*product, x, y| product.* = x.multiply(y);
}

/// The sum of `a[i] * b[i]` in E: the products accumulate unreduced, and one reduction ends it.
///
/// Upstream: a fold of `F128::mul_unreduced` into an `F128Unreduced`, then its `reduce`.
pub fn inner_product_e(a: []const E, b: []const E) E {
    assert(a.len == b.len);
    if (tier == .portable) return inner_product_e_scalar(a, b);
    var sum: [2]V2 = .{ @splat(0), @splat(0) };
    {
        @setRuntimeSafety(false);
        for (a, b) |*x, *y| {
            const product = product_e_unreduced(load_e(x), load_e(y));
            sum[0] ^= product[0];
            sum[1] ^= product[1];
        }
    }
    const reduced = reduce_e(sum);
    return .{ .c0 = reduced[0], .c1 = reduced[1] };
}

pub fn inner_product_e_scalar(a: []const E, b: []const E) E {
    assert(a.len == b.len);
    var sum = E.zero;
    for (a, b) |x, y| sum = sum.add(x.multiply(y));
    return sum;
}

/// `squares[i] = values[i]^2` in K.
pub fn square_k(squares: []u64, values: []const u64, comptime method: SquareMethod) void {
    assert(squares.len == values.len);
    if (tier == .portable) return square_k_scalar(squares, values);
    {
        @setRuntimeSafety(false);
        for (squares, values) |*square, value| square.* = square_k_one(value, method);
    }
}

pub fn square_k_scalar(squares: []u64, values: []const u64) void {
    assert(squares.len == values.len);
    for (squares, values) |*square, value| square.* = (K{ .word = value }).square().word;
}

/// `value^(2^count)` in K: `count` squarings, each waiting on the one before.
pub fn square_k_times(value: u64, count: u64, comptime method: SquareMethod) u64 {
    if (tier == .portable) return square_k_times_scalar(value, count);
    var result = value;
    {
        @setRuntimeSafety(false);
        for (0..count) |_| result = square_k_one(result, method);
    }
    return result;
}

pub fn square_k_times_scalar(value: u64, count: u64) u64 {
    var result: K = .{ .word = value };
    for (0..count) |_| result = result.square();
    return result.word;
}

/// Operands that drive the reduction's spill, then the identities.
const corners = [_]u64{
    0,                     1,    2,                     std.math.maxInt(u64), 1 << 63,
    0xF000_0000_0000_0000, 0x1B, 0x8000_0000_0000_001B,
};

const test_elements = 1003;

/// `corners` against each other, then the generator's words.
fn test_operands(a: []u64, b: []u64) void {
    assert(a.len == b.len);
    assert(a.len >= corners.len * corners.len);
    var random = generator.SplitMix64.init(0x6669656c64);
    random.fill(a);
    random.fill(b);
    for (corners, 0..) |x, i| {
        for (corners, 0..) |y, j| {
            a[i * corners.len + j] = x;
            b[i * corners.len + j] = y;
        }
    }
}

fn words_of(elements: []const E) []const u64 {
    return @ptrCast(elements);
}

test "kernels: K products and squares match the reference" {
    var a: [test_elements]u64 = undefined;
    var b: [test_elements]u64 = undefined;
    test_operands(&a, &b);
    var want: [test_elements]u64 = undefined;
    var got: [test_elements]u64 = undefined;

    multiply_k_scalar(&want, &a, &b);
    multiply_k(&got, &a, &b);
    try std.testing.expectEqualSlices(u64, &want, &got);

    square_k_scalar(&want, &a);
    inline for (comptime std.enums.values(SquareMethod)) |method| {
        square_k(&got, &a, method);
        try std.testing.expectEqualSlices(u64, &want, &got);
        for (a[0..80]) |value| {
            const chain = square_k_times(value, 67, method);
            try std.testing.expectEqual(square_k_times_scalar(value, 67), chain);
        }
    }
}

test "kernels: E products and inner products match the reference" {
    var a_words: [2 * test_elements]u64 = undefined;
    var b_words: [2 * test_elements]u64 = undefined;
    test_operands(&a_words, &b_words);
    const a: *const [test_elements]E = @ptrCast(&a_words);
    const b: *const [test_elements]E = @ptrCast(&b_words);
    var want: [test_elements]E = undefined;
    var got: [test_elements]E = undefined;

    multiply_e_scalar(&want, a, b);
    multiply_e(&got, a, b);
    try std.testing.expectEqualSlices(u64, words_of(&want), words_of(&got));
    // Every tail of four, and no group at all.
    for ([_]u32{ 0, 1, 2, 3, 4, 5, 6, 7, test_elements }) |length| {
        @memset(&got, E.zero);
        multiply_e_4(got[0..length], a[0..length], b[0..length]);
        try std.testing.expectEqualSlices(u64, words_of(want[0..length]), words_of(got[0..length]));
    }

    // Every length, so that an empty sum and a sum of one are covered.
    for (0..70) |length| {
        const sum_want = inner_product_e_scalar(a[0..length], b[0..length]);
        const sum_got = inner_product_e(a[0..length], b[0..length]);
        try std.testing.expect(sum_want.equal(sum_got));
    }
    try std.testing.expect(inner_product_e_scalar(a, b).equal(inner_product_e(a, b)));
}

test "kernels: lane reductions match the reference" {
    if (tier != .avx2) return error.SkipZigTest;
    var random = generator.SplitMix64.init(0x6c616e6573);
    for (0..1000) |round| {
        var a: [4]u64 = undefined;
        var b: [4]u64 = undefined;
        random.fill(&a);
        random.fill(&b);
        if (round < corners.len) a = @splat(corners[round]);
        if (round < corners.len) b[round % 4] = std.math.maxInt(u64);
        var even: [4]u64 = undefined;
        var odd: [4]u64 = undefined;
        inline for (0..2) |half| {
            const x: V2 = a[2 * half ..][0..2].*;
            const y: V2 = b[2 * half ..][0..2].*;
            even[2 * half ..][0..2].* = carryless_multiply(x, y, 0x00);
            odd[2 * half ..][0..2].* = carryless_multiply(x, y, 0x11);
        }
        const got: [4]u64 = reduce_halves(even, odd);
        var want: [4]u64 = undefined;
        multiply_k_scalar(&want, &a, &b);
        try std.testing.expectEqualSlices(u64, &want, &got);
    }
}
