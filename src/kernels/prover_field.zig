//! E products for the prover's scalar kernels: two and four independent products, their
//! reductions packed into YMM registers, and the unreduced product whose sums reduce once. On the
//! portable tier each is the reference product.
//!
//! Upstream: `crates/prover/primitives/src/field/gf2_64x3.rs` (`mul2`, `mul4`, `mul_unreduced4`,
//! `F192Unreduced`).

const std = @import("std");
const stdx = @import("../stdx.zig");
const reference = @import("../field.zig");
const instructions = @import("instructions.zig");
const kernels_field = @import("field.zig");
const assert = stdx.assert;
const E = reference.E;
const V2 = instructions.V2;
const tier = instructions.tier;

pub const Element = E;

/// A product not reduced yet: the 128-bit coefficients of y^0, y^1 and y^2, each as its low and
/// high words. A sum of them is an XOR. Upstream: `F192Unreduced`.
pub const Unreduced = [3]V2;

pub const unreduced_zero: Unreduced = .{ @splat(0), @splat(0), @splat(0) };
pub const one: Element = E.one;

pub inline fn from(e: E) Element {
    return e;
}

pub inline fn to(v: Element) E {
    return v;
}

pub inline fn load(e: *const E) Element {
    return e.*;
}

pub inline fn store(e: *E, v: Element) void {
    e.* = v;
}

pub inline fn add(a: Element, b: Element) Element {
    return a.add(b);
}

/// An unreduced element: each coefficient its own 128-bit polynomial.
pub inline fn widen(v: Element) Unreduced {
    return .{ .{ v.c0, 0 }, .{ v.c1, 0 }, .{ v.c2, 0 } };
}

pub inline fn add_unreduced(a: Unreduced, b: Unreduced) Unreduced {
    return .{ a[0] ^ b[0], a[1] ^ b[1], a[2] ^ b[2] };
}

/// `a * b`, unreduced: Karatsuba's six products, folded by y^3 = y + 1 and y^4 = y^2 + y.
pub inline fn product_unreduced(a: Element, b: Element) Unreduced {
    if (tier == .portable) return product_unreduced_scalar(a, b);
    return kernels_field.product_e_unreduced(a, b);
}

fn product_unreduced_scalar(a: Element, b: Element) Unreduced {
    const p0 = reference.multiply_wide(a.c0, b.c0);
    const p1 = reference.multiply_wide(a.c1, b.c1);
    const p2 = reference.multiply_wide(a.c2, b.c2);
    const e1 = reference.multiply_wide(a.c0 ^ a.c1, b.c0 ^ b.c1) ^ p0 ^ p1;
    const e2 = reference.multiply_wide(a.c0 ^ a.c2, b.c0 ^ b.c2) ^ p0 ^ p1 ^ p2;
    const e3 = reference.multiply_wide(a.c1 ^ a.c2, b.c1 ^ b.c2) ^ p1 ^ p2;
    return .{ words_of(p0 ^ e3), words_of(e1 ^ e3 ^ p2), words_of(e2 ^ p2) };
}

fn words_of(value: u128) V2 {
    return .{ @truncate(value), @truncate(value >> 64) };
}

/// All three coefficients reduced.
pub inline fn reduce(u: Unreduced) Element {
    if (tier == .portable) return reduce_scalar(u);
    return kernels_field.reduce_e(u);
}

fn reduce_scalar(u: Unreduced) Element {
    return .{
        .c0 = reference.reduce_wide(@as(u128, u[0][1]) << 64 | u[0][0]),
        .c1 = reference.reduce_wide(@as(u128, u[1][1]) << 64 | u[1][0]),
        .c2 = reference.reduce_wide(@as(u128, u[2][1]) << 64 | u[2][0]),
    };
}

/// Two reductions in one YMM register and one XMM register.
pub inline fn reduce2(u: [2]Unreduced) [2]Element {
    if (tier == .portable) return .{ reduce_scalar(u[0]), reduce_scalar(u[1]) };
    return kernels_field.reduce_e_2(u[0], u[1]);
}

/// Four reductions in three YMM registers.
pub inline fn reduce4(u: [4]Unreduced) [4]Element {
    if (tier == .portable) {
        return .{
            reduce_scalar(u[0]),
            reduce_scalar(u[1]),
            reduce_scalar(u[2]),
            reduce_scalar(u[3]),
        };
    }
    return kernels_field.reduce_e_4(u);
}

pub inline fn multiply(a: Element, b: Element) Element {
    return reduce(product_unreduced(a, b));
}

/// Two independent products. Upstream: `mul2`.
pub inline fn multiply2(a: [2]Element, b: [2]Element) [2]Element {
    return reduce2(.{ product_unreduced(a[0], b[0]), product_unreduced(a[1], b[1]) });
}

/// Four independent products. Upstream: `mul4`.
pub inline fn multiply4(a: [4]Element, b: [4]Element) [4]Element {
    return reduce4(multiply_unreduced4(a, b));
}

/// Four independent products, unreduced. Upstream: `mul_unreduced4`.
pub inline fn multiply_unreduced4(a: [4]Element, b: [4]Element) [4]Unreduced {
    var result: [4]Unreduced = undefined;
    inline for (&result, a, b) |*slot, x, y| slot.* = product_unreduced(x, y);
    return result;
}

const corners = [_]u64{
    0,                     1,    2,                     std.math.maxInt(u64), 1 << 63,
    0xF000_0000_0000_0000, 0x1B, 0x8000_0000_0000_001B,
};

test "kernels: the prover's E products match the reference" {
    var state: u64 = 0x5eed;
    for (0..2000) |round| {
        var operands: [8]E = undefined;
        for (&operands, 0..) |*operand, i| {
            state +%= 0x9e37_79b9_7f4a_7c15;
            const word = state *% 0xbf58_476d_1ce4_e5b9;
            operand.* = .{
                .c0 = word ^ (word >> 29),
                .c1 = word *% 0x94d0_49bb_1331_11eb,
                .c2 = (word >> 13) ^ (word *% 0x517c_c1b7_2722_0a95),
            };
            if (round < corners.len) operand.c0 = corners[(round + i) % corners.len];
            if (round < corners.len) operand.c1 = corners[(round + 3 * i) % corners.len];
            if (round < corners.len) operand.c2 = corners[(round + 5 * i) % corners.len];
        }
        const a: [4]Element = operands[0..4].*;
        const b: [4]Element = operands[4..8].*;
        const products = multiply4(a, b);
        const pair = multiply2(a[0..2].*, b[0..2].*);
        const unreduced = multiply_unreduced4(a, b);
        var sum = unreduced_zero;
        var sum_want = E.zero;
        for (0..4) |i| {
            const want = operands[i].multiply(operands[4 + i]);
            try std.testing.expect(to(products[i]).equal(want));
            if (i < 2) try std.testing.expect(to(pair[i]).equal(want));
            try std.testing.expect(to(reduce(unreduced[i])).equal(want));
            try std.testing.expect(to(reduce(product_unreduced_scalar(a[i], b[i]))).equal(want));
            sum = add_unreduced(sum, unreduced[i]);
            sum_want = sum_want.add(want);
        }
        const shifted = to(reduce(add_unreduced(sum, widen(one))));
        try std.testing.expect(shifted.equal(sum_want.add(E.one)));
        try std.testing.expect(to(reduce_scalar(sum)).equal(sum_want));
    }
}
