//! Products and squares in K and E on PCLMULQDQ, with their scalar twins.
//!
//! A K product is one carry-less product and a reduction. An E product is Karatsuba over
//! K[y]/(y^3 + y + 1): six carry-less products, the fold by y^3 = y + 1 and y^4 = y^2 + y, and
//! base reduction of the three coefficients. Both folds are linear, so a sum of products
//! accumulates unreduced and reduces once.
//!
//! K elements travel as their words, `[]u64`, and E elements as `[]E`.
//!
//! Upstream: `crates/prover/primitives/src/field/gf2_64.rs` (`x86_64::mul`, `x86_64::clmul`,
//! `x86_64::spread`, `reduce`) and `gf2_64x3.rs` (`x86_64::karatsuba`, `fold`, `reduce`,
//! `reduce_lanes256`, `reduce_halves256`, `F192Unreduced`).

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

/// The Karatsuba product of two E elements, folded by y^3 = y + 1 and y^4 = y^2 + y and not
/// reduced: the three 128-bit coefficients of y^0, y^1 and y^2.
///
/// Upstream: `gf2_64x3::x86_64::karatsuba` and `fold`.
pub inline fn product_e_unreduced(a: E, b: E) [3]V2 {
    const a01: V2 = .{ a.c0, a.c1 };
    const b01: V2 = .{ b.c0, b.c1 };
    const a2: V2 = .{ a.c2, a.c2 };
    const b2: V2 = .{ b.c2, b.c2 };
    const a_s: V2 = .{ a.c0 ^ a.c1, 0 };
    const b_s: V2 = .{ b.c0 ^ b.c1, 0 };
    const a_t = a01 ^ a2;
    const b_t = b01 ^ b2;
    const p0 = carryless_multiply(a01, b01, 0x00);
    const p1 = carryless_multiply(a01, b01, 0x11);
    const p2 = carryless_multiply(a2, b2, 0x00);
    const p01 = carryless_multiply(a_s, b_s, 0x00);
    const p02 = carryless_multiply(a_t, b_t, 0x00);
    const p12 = carryless_multiply(a_t, b_t, 0x11);
    const q = p0 ^ p12;
    return .{ (q ^ p1) ^ p2, q ^ p01, (p0 ^ p1) ^ p02 };
}

/// The mixed product `a * k`, unreduced: three carry-less products.
///
/// Upstream: `gf2_64x3::x86_64::mul_base_unreduced`.
pub inline fn product_e_base_unreduced(a: E, k: u64) [3]V2 {
    const a01: V2 = .{ a.c0, a.c1 };
    const a2: V2 = .{ a.c2, 0 };
    const kv: V2 = .{ k, 0 };
    return .{
        carryless_multiply(a01, kv, 0x00),
        carryless_multiply(a01, kv, 0x01),
        carryless_multiply(a2, kv, 0x00),
    };
}

/// Qword `i` of the result is the reduction of `high[i] * x^64 + low[i]`:
/// `low ^ g(high) ^ g(spill)`, with `g(v) = z ^ z<<3` for `z = v ^ v<<1`, and `g(spill)` one byte
/// lookup on the top nibble of `high`.
///
/// Upstream: `gf2_64x3::x86_64::reduce_lanes128`.
pub inline fn reduce_pair(low: V2, high: V2) V2 {
    const table: Bytes16 = @as([32]u8, g_spill_table)[0..16].*;
    const nibbles: Bytes16 = @bitCast(high >> @splat(60));
    const g_spill: V2 = @bitCast(instructions.shuffle_bytes(table, nibbles));
    const z = high ^ (high << @splat(1));
    return (low ^ z) ^ (g_spill ^ (z << @splat(3)));
}

/// All three coefficients of an unreduced E element, reduced in two XMM registers.
///
/// Upstream: `gf2_64x3::x86_64::reduce`.
pub inline fn reduce_e(coefficients: [3]V2) E {
    const low01: V2 = .{ coefficients[0][0], coefficients[1][0] };
    const high01: V2 = .{ coefficients[0][1], coefficients[1][1] };
    const c01 = reduce_pair(low01, high01);
    const c2 = reduce_pair(coefficients[2], .{ coefficients[2][1], coefficients[2][1] });
    return .{ .c0 = c01[0], .c1 = c01[1], .c2 = c2[0] };
}

/// `reduce_pair` on the four qwords of a YMM register.
///
/// Upstream: `gf2_64x3::x86_64::reduce_lanes256`.
pub inline fn reduce_lanes(low: V4, high: V4) V4 {
    const nibbles: Bytes32 = @bitCast(high >> @splat(60));
    const g_spill: V4 = @bitCast(instructions.shuffle_bytes_256(g_spill_table, nibbles));
    const z = high ^ (high << @splat(1));
    return (low ^ z) ^ (g_spill ^ (z << @splat(3)));
}

/// Qword `i` is the reduction of lane `i`'s 128-bit product, `even` holding the products of
/// lanes 0 and 2 and `odd` those of lanes 1 and 3, one per 128-bit half.
///
/// Upstream: `gf2_64x3::x86_64::reduce_halves256`.
pub inline fn reduce_halves(even: V4, odd: V4) V4 {
    const low = @shuffle(u64, even, odd, [4]i32{ 0, -1, 2, -3 });
    const high = @shuffle(u64, even, odd, [4]i32{ 1, -2, 3, -4 });
    return reduce_lanes(low, high);
}

/// Two unreduced E elements reduced in one YMM register (for `c0, c1`) and one XMM register (for
/// `c2`).
pub inline fn reduce_e_2(p: [3]V2, q: [3]V2) [2]E {
    const c01: [4]u64 = reduce_halves(std.simd.join(p[0], q[0]), std.simd.join(p[1], q[1]));
    const c2 = reduce_pair(.{ p[2][0], q[2][0] }, .{ p[2][1], q[2][1] });
    return .{
        .{ .c0 = c01[0], .c1 = c01[1], .c2 = c2[0] },
        .{ .c0 = c01[2], .c1 = c01[3], .c2 = c2[1] },
    };
}

/// Four unreduced E elements reduced in three YMM registers: all twelve qwords full.
pub inline fn reduce_e_4(u: [4][3]V2) [4]E {
    const c01_a: [4]u64 = reduce_halves(
        std.simd.join(u[0][0], u[1][0]),
        std.simd.join(u[0][1], u[1][1]),
    );
    const c01_b: [4]u64 = reduce_halves(
        std.simd.join(u[2][0], u[3][0]),
        std.simd.join(u[2][1], u[3][1]),
    );
    const c2: [4]u64 = reduce_halves(
        std.simd.join(u[0][2], u[2][2]),
        std.simd.join(u[1][2], u[3][2]),
    );
    return .{
        .{ .c0 = c01_a[0], .c1 = c01_a[1], .c2 = c2[0] },
        .{ .c0 = c01_a[2], .c1 = c01_a[3], .c2 = c2[1] },
        .{ .c0 = c01_b[0], .c1 = c01_b[1], .c2 = c2[2] },
        .{ .c0 = c01_b[2], .c1 = c01_b[3], .c2 = c2[3] },
    };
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
        for (products, a, b) |*product, x, y| {
            product.* = reduce_e(product_e_unreduced(x, y));
        }
    }
}

/// `products[i] = a[i] * b[i]` in E, four at a time, all twelve coefficients reduced in three YMM
/// registers. A tail of fewer than four goes through `multiply_e`.
///
/// Upstream: a loop over `mul4`, which without VPCLMULQDQ and AVX-512 is four `F192` products.
pub fn multiply_e_4(products: []E, a: []const E, b: []const E) void {
    assert(products.len == a.len);
    assert(products.len == b.len);
    if (tier == .portable) return multiply_e_scalar(products, a, b);
    const groups = products.len / 4;
    {
        @setRuntimeSafety(false);
        for (0..groups) |group| {
            const at = 4 * group;
            var u: [4][3]V2 = undefined;
            inline for (0..4) |k| u[k] = product_e_unreduced(a[at + k], b[at + k]);
            products[at..][0..4].* = reduce_e_4(u);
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
/// Upstream: a fold of `F192::mul_unreduced` into an `F192Unreduced`, then its `reduce`.
pub fn inner_product_e(a: []const E, b: []const E) E {
    assert(a.len == b.len);
    if (tier == .portable) return inner_product_e_scalar(a, b);
    var sum: [3]V2 = .{ @splat(0), @splat(0), @splat(0) };
    {
        @setRuntimeSafety(false);
        for (a, b) |x, y| {
            const product = product_e_unreduced(x, y);
            sum[0] ^= product[0];
            sum[1] ^= product[1];
            sum[2] ^= product[2];
        }
    }
    return reduce_e(sum);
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
    var a_words: [3 * test_elements]u64 = undefined;
    var b_words: [3 * test_elements]u64 = undefined;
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
