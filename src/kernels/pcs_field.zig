//! The field products of the PCS's level-0 rounds, unreduced where they are summed: an element
//! of E times a word of K (two carry-less products), an element of E times one of E (Karatsuba,
//! three), and the dot products of slices of them, reduced once.
//!
//! An unreduced element is the two 128-bit coefficients of `y^0` and `y^1` after the fold by
//! `y^2 = x y + 1`: a sum of them is an XOR, and one reduction ends it. On the portable tier a
//! product is reduced at once and its high halves are zero, so the same sums hold.
//!
//! Upstream: `crates/experimental_prover/primitives/src/field/gf2_64x2.rs` (`mul_base_unreduced`,
//! `dot_base`, `F128Unreduced`) and `f128x8.rs` (`mul_base_splat8`, `msg_lone8_ext`).

const std = @import("std");
const stdx = @import("../stdx.zig");
const reference = @import("../field.zig");
const instructions = @import("instructions.zig");
const field = @import("field.zig");
const generator = @import("generator.zig");
const assert = stdx.assert;
const K = reference.K;
const E = reference.E;
const V2 = instructions.V2;
const tier = instructions.tier;
const carryless_multiply = instructions.carryless_multiply;

/// An element of E, unreduced: the 128-bit coefficients of `y^0` and `y^1`, each low word first.
pub const Wide = [2]V2;
pub const wide_zero: Wide = .{ @splat(0), @splat(0) };

pub inline fn words(a: E) V2 {
    return .{ a.c0, a.c1 };
}

/// `a * k`, unreduced. Upstream: `mul_base_unreduced`.
pub inline fn product_k(a: E, k: u64) Wide {
    if (tier == .portable) return embed(a.multiply_k(.{ .word = k }));
    const k_vector: V2 = .{ k, 0 };
    return .{
        carryless_multiply(words(a), k_vector, 0x00),
        carryless_multiply(words(a), k_vector, 0x01),
    };
}

/// `a * b`, unreduced. Upstream: `mul_unreduced`.
pub inline fn product(a: E, b: E) Wide {
    if (tier == .portable) return embed(a.multiply(b));
    return field.product_e_unreduced(words(a), words(b));
}

pub inline fn add(a: Wide, b: Wide) Wide {
    return .{ a[0] ^ b[0], a[1] ^ b[1] };
}

pub inline fn reduce(a: Wide) E {
    if (tier == .portable) {
        assert(a[0][1] == 0);
        assert(a[1][1] == 0);
        return .{ .c0 = a[0][0], .c1 = a[1][0] };
    }
    const result = field.reduce_e(a);
    return .{ .c0 = result[0], .c1 = result[1] };
}

/// Two unreduced elements reduced in one register. Upstream: `reduce_lanes`.
pub inline fn reduce_pair(a: Wide, b: Wide) [2]E {
    if (tier == .portable) return .{ reduce(a), reduce(b) };
    const first = std.simd.join(a[0], a[1]);
    const second = std.simd.join(b[0], b[1]);
    const low = @shuffle(u64, first, second, [4]i32{ 0, 2, -1, -3 });
    const high = @shuffle(u64, first, second, [4]i32{ 1, 3, -2, -4 });
    const result = field.reduce_lanes(low, high);
    return .{ .{ .c0 = result[0], .c1 = result[1] }, .{ .c0 = result[2], .c1 = result[3] } };
}

/// A reduced element as an unreduced one: zero high halves.
inline fn embed(a: E) Wide {
    return .{ .{ a.c0, 0 }, .{ a.c1, 0 } };
}

/// `sum_i weights[i] * k[i]`. Upstream: `dot_base`.
pub fn dot_k(weights: []const E, k: []const u64) E {
    assert(weights.len == k.len);
    if (tier == .portable) return dot_k_scalar(weights, k);
    @setRuntimeSafety(false);
    var sums: [4]Wide = @splat(wide_zero);
    const quads = weights.len / 4;
    for (0..quads) |q| {
        inline for (0..4) |j| sums[j] = add(sums[j], product_k(weights[4 * q + j], k[4 * q + j]));
    }
    for (4 * quads..weights.len) |i| sums[0] = add(sums[0], product_k(weights[i], k[i]));
    return reduce(add(add(sums[0], sums[1]), add(sums[2], sums[3])));
}

pub fn dot_k_scalar(weights: []const E, k: []const u64) E {
    assert(weights.len == k.len);
    var sum = E.zero;
    for (weights, k) |w, word| sum = sum.add(w.multiply_k(.{ .word = word }));
    return sum;
}

/// `sum_i a[i] * b[i]`. Upstream: `msg_lone8_ext` summed.
pub fn dot(a: []const E, b: []const E) E {
    assert(a.len == b.len);
    if (tier == .portable) return dot_scalar(a, b);
    @setRuntimeSafety(false);
    var sums: [2]Wide = @splat(wide_zero);
    const pairs = a.len / 2;
    for (0..pairs) |p| {
        sums[0] = add(sums[0], product(a[2 * p], b[2 * p]));
        sums[1] = add(sums[1], product(a[2 * p + 1], b[2 * p + 1]));
    }
    if (a.len % 2 == 1) sums[0] = add(sums[0], product(a[a.len - 1], b[a.len - 1]));
    return reduce(add(sums[0], sums[1]));
}

pub fn dot_scalar(a: []const E, b: []const E) E {
    assert(a.len == b.len);
    var sum = E.zero;
    for (a, b) |x, y| sum = sum.add(x.multiply(y));
    return sum;
}

test "kernels: the PCS dots and unreduced products match the reference" {
    var random = generator.SplitMix64.init(0x7063735f66);
    var a: [67]E = undefined;
    var b: [67]E = undefined;
    var k: [67]u64 = undefined;
    for (&a, &b, &k) |*x, *y, *z| {
        x.* = .{ .c0 = random.next(), .c1 = random.next() };
        y.* = .{ .c0 = random.next(), .c1 = random.next() };
        z.* = random.next();
    }
    a[3] = .{ .c0 = std.math.maxInt(u64), .c1 = std.math.maxInt(u64) };
    k[5] = std.math.maxInt(u64);
    for (0..a.len + 1) |n| {
        try std.testing.expect(dot_k_scalar(a[0..n], k[0..n]).equal(dot_k(a[0..n], k[0..n])));
        try std.testing.expect(dot_scalar(a[0..n], b[0..n]).equal(dot(a[0..n], b[0..n])));
    }
    for (a[0 .. a.len - 1], a[1..], b[0 .. b.len - 1], k[0 .. k.len - 1]) |x, w, y, z| {
        const pair = reduce_pair(product(x, y), product_k(w, z));
        try std.testing.expect(pair[0].equal(x.multiply(y)));
        try std.testing.expect(pair[1].equal(w.multiply_k(.{ .word = z })));
    }
    for (a, b, k) |x, y, z| {
        try std.testing.expect(reduce(product(x, y)).equal(x.multiply(y)));
        try std.testing.expect(reduce(product_k(x, z)).equal(x.multiply_k(.{ .word = z })));
    }
}
