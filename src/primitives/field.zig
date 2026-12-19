//! What the prover adds to the fields of `src/field.zig`: the sum of products that reduces once,
//! the products and powers of the generator `g`, packed weights for mixed inner products, and
//! inner products over lanes.
//!
//! Upstream: `crates/prover/primitives/src/field/mod.rs`, `gf2_64.rs` and `gf2_64x3.rs`.
//! Upstream calls `K` `F64` and `E` `F192`.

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

/// The element y of E, a root of y^3 + y + 1 over K. Upstream: `F192::Y`.
pub const y: E = .{ .c0 = 0, .c1 = 1, .c2 = 0 };

/// The modulus of K below x^64. Upstream: `R64`.
const modulus_tail: u64 = 0x1B;
/// Upstream: the bound `g_powers` asserts, an index of 32 bits.
pub const g_powers_count_max = 1 << 32;

comptime {
    // The design is checked before the program runs: x^64 = x^4 + x^3 + x + 1, y^3 = y + 1,
    // and an E element has three limbs, `c0` low.
    @setEvalBranchQuota(100_000);
    assert(@sizeOf(E) == 24);
    assert(@sizeOf(EUnreduced) == 48);
    assert(multiply_by_g(.{ .word = 1 << 63 }).word == modulus_tail);
    assert(multiply_by_g(K.one).word == K.generator.word);
    assert(divide_by_g(K.generator).word == 1);
    assert(g_pow(0).word == 1);
    assert(g_pow(64).word == modulus_tail);
    const y2 = EUnreduced.multiply(y, y).reduce();
    assert(y2.equal(.{ .c0 = 0, .c1 = 0, .c2 = 1 }));
    assert(EUnreduced.multiply(y2, y).reduce().equal(.{ .c0 = 1, .c1 = 1, .c2 = 0 }));
    assert(EUnreduced.multiply_k(y, K.generator).reduce().equal(.{ .c0 = 0, .c1 = 2, .c2 = 0 }));
    assert(EUnreduced.zero.reduce().equal(E.zero));
    assert(basis_element(64).equal(y));
    assert(basis_element(128).equal(.{ .c0 = 0, .c1 = 0, .c2 = 1 }));
    assert(bit_at(y, 64) == 1);
    assert(as_k(y) == null);
    assert(as_k(E.generator).?.word == K.generator.word);
}

/// A sum of products of E whose three coefficients are not reduced yet: coefficient `k` is the
/// 128-bit carry-less polynomial that multiplies y^k. A product lands here already folded by
/// y^3 = y + 1 and y^4 = y^2 + y, so a sum of them is an XOR, and one reduction ends it.
/// Upstream: `F192Unreduced`.
pub const EUnreduced = struct {
    coefficients: [3]u128,

    pub const zero: EUnreduced = .{ .coefficients = .{ 0, 0, 0 } };

    pub fn from_e(value: E) EUnreduced {
        return .{ .coefficients = .{ value.c0, value.c1, value.c2 } };
    }

    /// `a * b`, by Karatsuba: six base products, then the fold of y^3 and y^4.
    /// Upstream: `F192::mul_unreduced`.
    pub fn multiply(a: E, b: E) EUnreduced {
        const p0 = multiply_wide(a.c0, b.c0);
        const p1 = multiply_wide(a.c1, b.c1);
        const p2 = multiply_wide(a.c2, b.c2);
        const e1 = multiply_wide(a.c0 ^ a.c1, b.c0 ^ b.c1) ^ p0 ^ p1;
        const e2 = multiply_wide(a.c0 ^ a.c2, b.c0 ^ b.c2) ^ p0 ^ p1 ^ p2;
        const e3 = multiply_wide(a.c1 ^ a.c2, b.c1 ^ b.c2) ^ p1 ^ p2;
        return .{ .coefficients = .{ p0 ^ e3, e1 ^ e3 ^ p2, e2 ^ p2 } };
    }

    /// `a * k`: the scalar has no y, so the three coefficients multiply on their own.
    /// Upstream: `F192::mul_base_unreduced`.
    pub fn multiply_k(a: E, k: K) EUnreduced {
        return .{ .coefficients = .{
            multiply_wide(a.c0, k.word),
            multiply_wide(a.c1, k.word),
            multiply_wide(a.c2, k.word),
        } };
    }

    /// Upstream: `BitXor`.
    pub fn add(a: *const EUnreduced, b: *const EUnreduced) EUnreduced {
        return .{ .coefficients = .{
            a.coefficients[0] ^ b.coefficients[0],
            a.coefficients[1] ^ b.coefficients[1],
            a.coefficients[2] ^ b.coefficients[2],
        } };
    }

    /// Each coefficient modulo the modulus of K.
    pub fn reduce(a: *const EUnreduced) E {
        return .{
            .c0 = root_field.reduce_wide(a.coefficients[0]),
            .c1 = root_field.reduce_wide(a.coefficients[1]),
            .c2 = root_field.reduce_wide(a.coefficients[2]),
        };
    }
};

/// The element of E with bit `w` set (`0 <= w < 192`).
pub fn basis_element(w: u32) E {
    assert(w < 192);
    var limbs: [3]u64 = .{ 0, 0, 0 };
    limbs[w / 64] = @as(u64, 1) << @intCast(w % 64);
    return .{ .c0 = limbs[0], .c1 = limbs[1], .c2 = limbs[2] };
}

/// Bit `w` of `value` (`0 <= w < 192`), `c0` low.
pub fn bit_at(value: E, w: u32) u1 {
    assert(w < 192);
    const word = switch (w / 64) {
        0 => value.c0,
        1 => value.c1,
        else => value.c2,
    };
    return @truncate(word >> @intCast(w % 64));
}

pub fn to_limbs(value: E) [3]u64 {
    return .{ value.c0, value.c1, value.c2 };
}

pub fn from_limbs(limbs: [3]u64) E {
    return .{ .c0 = limbs[0], .c1 = limbs[1], .c2 = limbs[2] };
}

/// The element of K this is, or null when its coefficients of y or y^2 are not zero.
/// Upstream: `F192::as_base`.
pub fn as_k(value: E) ?K {
    if (value.c1 != 0 or value.c2 != 0) return null;
    const result: K = .{ .word = value.c0 };
    assert(E.from_k(result).equal(value));
    return result;
}

/// `g * a` in K, with `g = x`: a shift, and the fold of bit 64. Upstream: `mul_by_g`.
pub fn multiply_by_g(a: K) K {
    return a.multiply_by_g();
}

/// `a / g` in K. Bit 0 says whether the product by `g` folded: if so, unfold it and set bit 63.
/// Upstream: `div_by_g`.
pub fn divide_by_g(a: K) K {
    const result = a.divide_by_g();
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

/// `target[i] = g^i`, in parallel. Upstream: `g_powers`.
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

/// Eight weights in lane layout, ready for `dot_base`. Upstream: `Weights8`.
pub const Weights8 = struct {
    lanes: lanes.E8,

    pub fn init(weights: *const [lanes.width]E) Weights8 {
        const result: Weights8 = .{ .lanes = lanes.E8.from_array(weights) };
        assert(result.get(0).equal(weights[0]));
        assert(result.get(lanes.width - 1).equal(weights[lanes.width - 1]));
        return result;
    }

    pub fn get(packed_weights: *const Weights8, index: u32) E {
        assert(index < lanes.width);
        return packed_weights.lanes.to_array()[index];
    }
};

/// Mixed inner product `sum_i weights[i] * words[i]` over groups of eight, reduced once.
/// Upstream: `dot_base`.
pub fn dot_base(weights: []const Weights8, words: []const K) E {
    assert(words.len == weights.len * lanes.width);
    var sum = lanes.Acc8.zero;
    for (weights, 0..) |*group, index| {
        const k = lanes.K8.load(words[lanes.width * index ..][0..lanes.width]);
        sum = sum.add(&group.lanes.multiply_k_unreduced(&k));
    }
    return sum.sum();
}

/// `sum_i left[i] * right[i]`, reduced once. Zero if either is empty.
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

test "primitives: unreduced products and the generator match upstream" {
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

test "primitives: dot_base matches upstream" {
    const gpa = std.testing.allocator;
    var reader = try testing.Reader.open(gpa, "generated/prover_primitives/field/dot.bin");
    defer reader.close(gpa);

    const cases = reader.count();
    try std.testing.expectEqual(10, cases);
    for (0..cases) |_| {
        const count = reader.count();
        const weights = reader.elements(count);
        const words = reader.elements_k(count);
        const groups = try gpa.alloc(Weights8, @intCast(count / lanes.width));
        defer gpa.free(groups);
        for (groups, 0..) |*group, i| {
            group.* = Weights8.init(weights[lanes.width * i ..][0..lanes.width]);
        }
        const expected = reader.element();
        try std.testing.expectEqual(expected, dot_base(groups, words));
    }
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

// Upstream: `unreduced_accumulation_matches_reduced_sum` of `gf2_64x3.rs`.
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
