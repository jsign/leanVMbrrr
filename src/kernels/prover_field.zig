//! E products for the prover's scalar kernels, an element per XMM register: two and four
//! independent products, their reductions paired in YMM registers, and the unreduced product
//! whose sums reduce once. On the portable tier each is the reference product.
//!
//! Upstream: `crates/experimental_prover/primitives/src/field/gf2_64x2.rs` (`mul2`, `mul4`,
//! `mul_unreduced4`, `F128Unreduced`), which without VPCLMULQDQ are scalar products whose
//! reductions the compiler pairs into YMM registers. Here the pairs are written out, as
//! `multiply_e_4` of `field.zig` does.

const std = @import("std");
const stdx = @import("../stdx.zig");
const reference = @import("../field.zig");
const instructions = @import("instructions.zig");
const kernels_field = @import("field.zig");
const assert = stdx.assert;
const E = reference.E;
const V2 = instructions.V2;
const tier = instructions.tier;

/// An element in a register: `c0` in the low qword, `c1` in the high one.
pub const Element = V2;

/// A product not reduced yet: the 128-bit coefficients of y^0 and y^1, each as its low and high
/// words. A sum of them is an XOR. Upstream: `F128Unreduced`.
pub const Unreduced = [2]V2;

pub const unreduced_zero: Unreduced = .{ @splat(0), @splat(0) };
pub const one: Element = .{ 1, 0 };

pub inline fn from(e: E) Element {
    return .{ e.c0, e.c1 };
}

pub inline fn to(v: Element) E {
    return .{ .c0 = v[0], .c1 = v[1] };
}

/// The element `e` occupies, read in place.
pub inline fn load(e: *const E) Element {
    const words: *const [2]u64 = @ptrCast(e);
    return words.*;
}

pub inline fn store(e: *E, v: Element) void {
    const words: *[2]u64 = @ptrCast(e);
    words.* = v;
}

/// An unreduced element: each coefficient its own 128-bit polynomial.
pub inline fn widen(v: Element) Unreduced {
    return .{ .{ v[0], 0 }, .{ v[1], 0 } };
}

pub inline fn add_unreduced(a: Unreduced, b: Unreduced) Unreduced {
    return .{ a[0] ^ b[0], a[1] ^ b[1] };
}

/// `a * b`, unreduced: Karatsuba's three products, folded by y^2 = x*y + 1.
pub inline fn product_unreduced(a: Element, b: Element) Unreduced {
    if (tier == .portable) return product_unreduced_scalar(a, b);
    return kernels_field.product_e_unreduced(a, b);
}

fn product_unreduced_scalar(a: Element, b: Element) Unreduced {
    const x = to(a);
    const y = to(b);
    const e0 = reference.multiply_wide(x.c0, y.c0);
    const e1 = reference.multiply_wide(x.c0, y.c1) ^ reference.multiply_wide(x.c1, y.c0);
    const e2 = reference.multiply_wide(x.c1, y.c1);
    return .{ words_of(e0 ^ e2), words_of(e1 ^ (e2 << 1)) };
}

fn words_of(value: u128) V2 {
    return .{ @truncate(value), @truncate(value >> 64) };
}

/// Both coefficients reduced.
pub inline fn reduce(u: Unreduced) Element {
    if (tier == .portable) return reduce_scalar(u);
    return kernels_field.reduce_e(u);
}

fn reduce_scalar(u: Unreduced) Element {
    const c0 = reference.reduce_wide(@as(u128, u[0][1]) << 64 | u[0][0]);
    const c1 = reference.reduce_wide(@as(u128, u[1][1]) << 64 | u[1][0]);
    return .{ c0, c1 };
}

/// Two reductions in one YMM register.
pub inline fn reduce2(u: [2]Unreduced) [2]Element {
    if (tier == .portable) return .{ reduce_scalar(u[0]), reduce_scalar(u[1]) };
    const even = std.simd.join(u[0][0], u[1][0]);
    const odd = std.simd.join(u[0][1], u[1][1]);
    const reduced: [4]u64 = kernels_field.reduce_halves(even, odd);
    return .{ reduced[0..2].*, reduced[2..4].* };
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
    const low = multiply2(a[0..2].*, b[0..2].*);
    const high = multiply2(a[2..4].*, b[2..4].*);
    return .{ low[0], low[1], high[0], high[1] };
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
            operand.* = .{ .c0 = word ^ (word >> 29), .c1 = word *% 0x94d0_49bb_1331_11eb };
            if (round < corners.len) operand.c0 = corners[(round + i) % corners.len];
            if (round < corners.len) operand.c1 = corners[(round + 3 * i) % corners.len];
        }
        var a: [4]Element = undefined;
        var b: [4]Element = undefined;
        for (&a, &b, 0..) |*x, *y, i| {
            x.* = from(operands[i]);
            y.* = from(operands[4 + i]);
        }
        const products = multiply4(a, b);
        const unreduced = multiply_unreduced4(a, b);
        var sum = unreduced_zero;
        var sum_want = E.zero;
        for (0..4) |i| {
            const want = operands[i].multiply(operands[4 + i]);
            try std.testing.expect(to(products[i]).equal(want));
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
