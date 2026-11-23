//! What the prover adds to the fields of `src/field.zig`: the sum of products that reduces once,
//! the products and powers of the generator `g`, and the inner product over lanes.
//!
//! Upstream: `crates/stable_prover/primitives/src/field/mod.rs`, and what its `gf2_64.rs` and
//! `gf2_64x2.rs` hold beyond the arithmetic `src/field.zig` already has. Upstream calls `K`
//! `F64` and `E` `F128`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const root_field = @import("../field.zig");
const lanes = @import("lanes.zig");
const Pool = @import("../parallel/pool.zig");
const testing = @import("testing.zig");
const assert = stdx.assert;

pub const K = root_field.K;
pub const E = root_field.E;
/// `target[i] = base^i`: the weights of a random linear combination. Upstream: `powers`.
pub const powers = root_field.powers;
/// The carry-less product of two 64-bit polynomials. Upstream: `mul_wide`.
pub const multiply_wide = root_field.multiply_wide;

/// The element y of E, a root of y^2 + x*y + 1 over K. Upstream: `F128::Y`.
pub const y: E = .{ .c0 = 0, .c1 = 1 };

/// The modulus of K below x^64. Upstream: `R64`.
const modulus_tail: u64 = 0x1B;
/// Upstream: the bound `g_powers` asserts, an index of 32 bits.
pub const g_powers_count_max = 1 << 32;

comptime {
    // The design is checked before the program runs: x^64 = x^4 + x^3 + x + 1, y^2 = x*y + 1,
    // and a word's bits are its limbs, `c0` low.
    @setEvalBranchQuota(100_000);
    assert(@sizeOf(EUnreduced) == 32);
    assert(multiply_by_g(.{ .word = 1 << 63 }).word == modulus_tail);
    assert(multiply_by_g(K.one).word == K.generator.word);
    assert(divide_by_g(K.generator).word == 1);
    assert(g_pow(0).word == 1);
    assert(g_pow(64).word == modulus_tail);
    assert(EUnreduced.multiply(y, y).reduce().equal(.{ .c0 = 1, .c1 = 2 }));
    assert(EUnreduced.multiply_k(y, K.generator).reduce().equal(.{ .c0 = 0, .c1 = 2 }));
    assert(EUnreduced.zero.reduce().equal(E.zero));
    assert(to_u128(from_u128(1 << 64)) == 1 << 64);
    assert(from_u128(1 << 64).equal(y));
    assert(as_k(y) == null);
    assert(as_k(E.generator).?.word == K.generator.word);
}

/// A sum of products of E whose two coefficients are not reduced yet: coefficient `k` is the
/// 128-bit carry-less polynomial that multiplies y^k. A product lands here already folded by
/// y^2 = x*y + 1, so a sum of them is an XOR, and one reduction ends it.
/// Upstream: `F128Unreduced`.
pub const EUnreduced = struct {
    coefficients: [2]u128,

    pub const zero: EUnreduced = .{ .coefficients = .{ 0, 0 } };

    /// `a * b`, by schoolbook: four base products into the coefficients of y^0, y^1 and y^2,
    /// then the fold of y^2. Upstream: `F128::mul_unreduced`.
    pub fn multiply(a: E, b: E) EUnreduced {
        const e0 = multiply_wide(a.c0, b.c0);
        const e1 = multiply_wide(a.c0, b.c1) ^ multiply_wide(a.c1, b.c0);
        const e2 = multiply_wide(a.c1, b.c1);
        // A product of two 64-bit polynomials has degree at most 126, so its product by x fits.
        assert(e2 >> 127 == 0);
        return .{ .coefficients = .{ e0 ^ e2, e1 ^ (e2 << 1) } };
    }

    /// `a * k`: the scalar has no y, so the two coefficients multiply on their own.
    /// Upstream: `F128::mul_base_unreduced`.
    pub fn multiply_k(a: E, k: K) EUnreduced {
        return .{ .coefficients = .{
            multiply_wide(a.c0, k.word),
            multiply_wide(a.c1, k.word),
        } };
    }

    /// Upstream: `BitXor`.
    pub fn add(a: *const EUnreduced, b: *const EUnreduced) EUnreduced {
        return .{ .coefficients = .{
            a.coefficients[0] ^ b.coefficients[0],
            a.coefficients[1] ^ b.coefficients[1],
        } };
    }

    /// Each coefficient modulo the modulus of K.
    pub fn reduce(a: *const EUnreduced) E {
        return .{
            .c0 = root_field.reduce_wide(a.coefficients[0]),
            .c1 = root_field.reduce_wide(a.coefficients[1]),
        };
    }
};

/// The word whose bits are those of `bits`: `c0` the low 64, `c1` the high.
/// Upstream: `From<u128> for F128`.
pub fn from_u128(bits: u128) E {
    const result: E = .{ .c0 = @truncate(bits), .c1 = @truncate(bits >> 64) };
    assert(to_u128(result) == bits);
    return result;
}

/// The integer whose bits spell the coefficients of a word, `c0` low.
/// Upstream: `From<F128> for u128`.
pub fn to_u128(value: E) u128 {
    return (@as(u128, value.c1) << 64) | value.c0;
}

/// The element of K this is, or null when its coefficient of y is not zero.
/// Upstream: `F128::as_base`.
pub fn as_k(value: E) ?K {
    if (value.c1 != 0) return null;
    const result: K = .{ .word = value.c0 };
    assert(E.from_k(result).equal(value));
    return result;
}

/// `g * a` in K, with `g = x`: a shift, and the fold of bit 64. Upstream: `mul_by_g`.
pub fn multiply_by_g(a: K) K {
    const carry = a.word >> 63;
    return .{ .word = (a.word << 1) ^ (modulus_tail * carry) };
}

/// `a / g` in K. Bit 0 says whether the product by `g` folded: if so, unfold it and set bit 63.
/// Upstream: `div_by_g`.
pub fn divide_by_g(a: K) K {
    const result: K = if (a.word & 1 == 1)
        .{ .word = ((a.word ^ modulus_tail) >> 1) | (1 << 63) }
    else
        .{ .word = a.word >> 1 };
    assert(multiply_by_g(result).word == a.word);
    return result;
}

/// `g^index` by square and multiply: domain separators, opcodes, and the encoding of an index.
/// Upstream: `g_pow`, over `F64::pow`.
pub fn g_pow(index: u64) K {
    var result = K.one;
    var square_current = K.generator;
    var remaining = index;
    // At most one iteration per bit of the index.
    for (0..64) |_| {
        if (remaining == 0) break;
        if (remaining & 1 == 1) result = result.multiply(square_current);
        square_current = square_current.square();
        remaining >>= 1;
    }
    assert(remaining == 0);
    // Below 64 the power is the monomial x^index, which the WOTS encoding check relies on.
    if (index < 64) assert(result.word == @as(u64, 1) << @intCast(index));
    return result;
}

/// `target[i] = g^i`, in parallel. Upstream: `g_powers`, which reads each power from the tables
/// of `isa::g_pow`. Here a range starts from `g_pow` and steps by `g`, which gives the same words.
pub fn g_powers(pool: *Pool, target: []K) void {
    assert(target.len <= g_powers_count_max);
    var context: GPowers = .{ .target = target };
    pool.for_each_range(target.len, &context, GPowers.run);
    if (target.len > 0) assert(target[0].word == 1);
    if (target.len > 1) assert(target[1].word == K.generator.word);
}

const GPowers = struct {
    target: []K,

    fn run(context: *GPowers, worker: u32, range: Pool.Range) void {
        assert(worker < Pool.workers_max);
        assert(range.end <= context.target.len);
        g_powers_from(context.target[@intCast(range.start)..@intCast(range.end)], range.start);
    }
};

/// `target[i] = g^(start + i)`.
fn g_powers_from(target: []K, start: u64) void {
    assert(target.len > 0);
    assert(start <= g_powers_count_max);
    var power = g_pow(start);
    for (target) |*slot| {
        slot.* = power;
        power = multiply_by_g(power);
    }
}

/// `sum_i left[i] * right[i]`, reduced once. Zero if either is empty, and that is upstream's
/// behaviour too: only two slices that both hold something must be as long as each other.
/// Upstream: `dot`.
pub fn dot(left: []const E, right: []const E) E {
    if (left.len == 0 or right.len == 0) return E.zero;
    assert(left.len == right.len);
    const whole = left.len - left.len % lanes.width;
    var result = dot_lanes(left[0..whole], right[0..whole]);
    for (left[whole..], right[whole..]) |a, b| result = result.add(a.multiply(b));
    return result;
}

/// The inner product of whole groups of lanes: the products stay unreduced until the end.
fn dot_lanes(left: []const E, right: []const E) E {
    assert(left.len == right.len);
    assert(left.len % lanes.width == 0);
    var sum = lanes.Acc8.zero;
    var offset: u64 = 0;
    while (offset < left.len) : (offset += lanes.width) {
        const a = lanes.E8.load(left[@intCast(offset)..][0..lanes.width]);
        const b = lanes.E8.load(right[@intCast(offset)..][0..lanes.width]);
        sum = sum.add(&a.multiply_unreduced(&b));
    }
    assert(offset == left.len);
    return sum.sum();
}

test "primitives: unreduced products, the generator and the word conversions match upstream" {
    const gpa = std.testing.allocator;
    var reader = try testing.Reader.open(gpa, "generated/prover_primitives/field/scalars.bin");
    defer reader.close(gpa);

    const records = reader.count();
    try std.testing.expectEqual(8 * 8 + 1024, records);
    var sum = EUnreduced.zero;
    for (0..records) |_| {
        const a = reader.element();
        const b = reader.element();
        const k: K = .{ .word = reader.word() };

        const full = EUnreduced.multiply(a, b);
        try std.testing.expectEqual(reader.element(), full.reduce());
        try std.testing.expectEqual(full.reduce(), a.multiply(b));
        const mixed = EUnreduced.multiply_k(a, k);
        try std.testing.expectEqual(reader.element(), mixed.reduce());
        // One reduction ends the sum of every product so far.
        sum = sum.add(&full).add(&mixed);
        try std.testing.expectEqual(reader.element(), sum.reduce());

        try std.testing.expectEqual(reader.word(), multiply_by_g(k).word);
        try std.testing.expectEqual(reader.word(), divide_by_g(k).word);
        const bits = to_u128(a);
        try std.testing.expectEqual(reader.word(), @as(u64, @truncate(bits)));
        try std.testing.expectEqual(reader.word(), @as(u64, @truncate(bits >> 64)));
        try std.testing.expectEqual(a, from_u128(bits));
        // Upstream's `as_base`: one word says whether the element lies in K, the next is it.
        const in_k = reader.word();
        const base = reader.word();
        if (as_k(a)) |value| {
            try std.testing.expectEqual(1, in_k);
            try std.testing.expectEqual(base, value.word);
        } else {
            try std.testing.expectEqual(0, in_k);
        }
    }
    try reader.expect_end();
}

test "primitives: the powers of g and of a challenge match upstream" {
    const gpa = std.testing.allocator;
    var reader = try testing.Reader.open(gpa, "generated/prover_primitives/field/powers.bin");
    defer reader.close(gpa);

    // `g_pow` at single indexes.
    const indexes = reader.count();
    try std.testing.expect(indexes >= 16);
    for (0..indexes) |_| {
        const index = reader.word();
        try std.testing.expectEqual(reader.word(), g_pow(index).word);
    }

    // `g_powers`: every shorter list is a prefix of the longest, which is in the file.
    const expected = reader.elements_k(reader.count());
    try std.testing.expect(expected.len > 1 << 16);
    const target = try gpa.alloc(K, expected.len);
    defer gpa.free(target);
    for (testing.worker_counts) |worker_count| {
        var pool: Pool = undefined;
        try pool.init(.{ .worker_count = worker_count });
        defer pool.deinit();
        for ([_]u64{ 0, 1, 2, 63, 64, 65, 4096, 4097, 1 << 16, expected.len }) |length| {
            @memset(target, .{ .word = 0xAAAA_AAAA_AAAA_AAAA });
            g_powers(&pool, target[0..@intCast(length)]);
            try std.testing.expectEqualSlices(
                u64,
                @ptrCast(expected[0..@intCast(length)]),
                @ptrCast(target[0..@intCast(length)]),
            );
        }
    }

    // `powers` of a challenge.
    const cases = reader.count();
    try std.testing.expect(cases >= 6);
    for (0..cases) |_| {
        const base = reader.element();
        const expected_powers = reader.elements(reader.count());
        const powers_target = try gpa.alloc(E, expected_powers.len);
        defer gpa.free(powers_target);
        powers(base, powers_target);
        try testing.expect_elements(expected_powers, powers_target);
    }
    try reader.expect_end();
}

test "primitives: dot matches upstream at every length around a group of lanes" {
    const gpa = std.testing.allocator;
    var reader = try testing.Reader.open(gpa, "generated/prover_primitives/field/dot.bin");
    defer reader.close(gpa);

    const cases = reader.count();
    try std.testing.expect(cases >= 16);
    var empty_cases: u32 = 0;
    for (0..cases) |_| {
        const left_count = reader.count();
        const right_count = reader.count();
        const left = reader.elements(left_count);
        const right = reader.elements(right_count);
        if (left_count != right_count) empty_cases += 1;
        try std.testing.expectEqual(reader.element(), dot(left, right));
    }
    // Upstream gives zero when one side alone is empty.
    try std.testing.expectEqual(2, empty_cases);
    try reader.expect_end();
}

// Upstream: `pow_matches_repeated_products` of `gf2_64.rs`, for the generator.
test "primitives: g_pow matches repeated products, and wraps at the order of g" {
    var expected = K.one;
    for (0..200) |index| {
        try std.testing.expectEqual(expected.word, g_pow(index).word);
        expected = multiply_by_g(expected);
    }
    // The order of g is 2^64 - 1.
    try std.testing.expectEqual(1, g_pow(std.math.maxInt(u64)).word);
    try std.testing.expectEqual(g_pow(5).invert().word, g_pow(std.math.maxInt(u64) - 5).word);
}

// Upstream: `unreduced_accumulation_matches_reduced_sum` of `gf2_64x2.rs`.
test "primitives: an unreduced sum reduces to the sum of the reduced products" {
    var state: u64 = 5;
    for (0..100) |_| {
        var sum = EUnreduced.zero;
        var expected = E.zero;
        // Sixteen full products and sixteen mixed ones, summed both ways.
        for (0..16) |_| {
            const a = testing.next_element(&state);
            const b = testing.next_element(&state);
            const k: K = .{ .word = testing.next_word(&state) };
            sum = sum.add(&EUnreduced.multiply(a, b)).add(&EUnreduced.multiply_k(a, k));
            expected = expected.add(a.multiply(b)).add(a.multiply_k(k));
        }
        try std.testing.expectEqual(expected, sum.reduce());
    }
}
