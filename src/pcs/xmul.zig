//! Multiplication by `X` in the novel polynomial basis of Annex D: the `beta X` of the affine
//! fold.
//!
//! `X_c = prod_(i: c_i = 1) What_i` and `What_i^2 = What_i + a_i What_(i+1)`, with
//! `a_i = W_(i+1)(beta_(i+1)) / W_i(beta_i)^2`. With `A_t = a_0 ... a_(t-1)` and `t` the trailing
//! zeros of `c`,
//!
//!     (X h)[0] = 0,    (X h)[c] = A_t (h[c - 1] + h[c + 2^t - 1]),
//!
//! reading zero past the end of `h`, so `X h` has one coefficient more than `h`. Each entry pulls
//! from two, so any range of it is computed from `h` alone, and an entry at or above `2^mu` only
//! feeds entries at or above `2^mu`.
//!
//! Upstream: `crates/experimental_prover/pcs/src/xmul.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const whir_verifier = @import("../verifier/whir.zig");
const kernels = @import("../kernels/pcs_field.zig");
const assert = stdx.assert;
const K = field.K;
const E = field.E;

/// A lane has at most this many coefficients: the largest stack's lane block, and the
/// coefficients level 0's folds add.
const coefficients_max = (1 << @import("../constants.zig").stack_log_max) + 64;

/// `A_t` for every `t < 64`, computed at compile time. Upstream computes them once at run time.
pub const constants: [64]K = constants_compute();

fn constants_compute() [64]K {
    @setEvalBranchQuota(10_000_000);
    var roots: [64]K = undefined;
    whir_verifier.subspace_roots(&roots);
    var result: [64]K = @splat(K.one);
    for (1..64) |t| {
        result[t] = result[t - 1].multiply(roots[t]).multiply(roots[t - 1].square().invert());
    }
    assert(result[0].word == 1);
    assert(result[1].word == roots[1].multiply(roots[0].square().invert()).word);
    return result;
}

comptime {
    // `W_1(x) = x^2 + x`, so `W_1(beta_1) = x^2 + x` and `a_0 = W_1(beta_1) / W_0(beta_0)^2`.
    assert(constants[1].word == 0b110);
    for (constants) |constant| assert(constant.word != 0);
}

/// `value * k`, for a coefficient in K or in E.
fn scale(comptime T: type, value: T, k: K) T {
    comptime assert(T == K or T == E);
    return switch (T) {
        K => value.multiply(k),
        E => value.multiply_k(k),
        else => @compileError("a coefficient is in K or in E"),
    };
}

fn zero(comptime T: type) T {
    comptime assert(T == K or T == E);
    return switch (T) {
        K => K.zero,
        E => E.zero,
        else => unreachable,
    };
}

/// `(X h)[c]`, coefficient `i` of `h` being `h.at(i)`, which reads zero past its end.
/// Upstream: `x_coef`.
pub fn x_coef(comptime T: type, h: anytype, c: u64) T {
    if (c == 0) return zero(T);
    if (c & 1 == 1) return h.at(c - 1).add(h.at(c));
    const t: u6 = @intCast(@ctz(c));
    // An even `c` reads a coefficient `2^t - 1` above itself, below `2 c`.
    assert(t >= 1);
    assert(c <= std.math.maxInt(u64) / 2);
    assert(c + (@as(u64, 1) << t) - 1 < 2 * c);
    const sum = h.at(c - 1).add(h.at(c + (@as(u64, 1) << t) - 1));
    return scale(T, sum, constants[t]);
}

/// The coefficients of a slice, zero past its end.
pub fn Coefficients(comptime T: type) type {
    comptime assert(T == K or T == E);
    return struct {
        values: []const T,

        pub fn at(coefficients: @This(), i: u64) T {
            assert(coefficients.values.len <= coefficients_max);
            if (i >= coefficients.values.len) return zero(T);
            return coefficients.values[@intCast(i)];
        }
    };
}

/// `(X h)[c]`. Upstream: `x_at`.
pub fn x_at(comptime T: type, h: []const T, c: u64) T {
    assert(h.len <= coefficients_max);
    const coefficients: Coefficients(T) = .{ .values = h };
    const result = x_coef(T, coefficients, c);
    // `X h` has one coefficient more than `h`, and no constant one.
    if (c > h.len) assert(is_zero(T, result));
    if (c == 0) assert(is_zero(T, result));
    return result;
}

/// The exponents `t` of the columns `c0 + j` of an aligned eight, `(X h)[c] = A_t s[c]`: the
/// trailing zeros of an even column, zero for an odd one, and `t0` for `c0`.
/// Upstream: `exponents8`.
pub fn exponents8(t0: u32) [8]u32 {
    assert(t0 < 64);
    return .{ t0, 0, 1, 0, 2, 0, 1, 0 };
}

/// `c A_t` for every `t`. Upstream: `multiples`.
pub fn multiples(c: E) [64]E {
    // `A_0` is the empty product: the first multiple is `c` itself.
    comptime assert(constants[0].word == 1);
    var result: [64]E = undefined;
    for (&result, constants) |*value, a| value.* = c.multiply_k(a);
    assert(result[0].equal(c));
    return result;
}

/// The sums `s` of columns `8q..8q + 8` of a block of a lane `h`, `(X h)[c] = A_t s[c]` with `t`
/// from `exponents8(t0)`, and `t0`. `block[i] = h[first + i]`, and `outside.at(c)` gives the
/// coefficients outside the block that the first column reads; the block's length is a power of
/// two that divides `first`. Upstream: `sums8`.
pub inline fn sums8(
    comptime T: type,
    block: []const T,
    place: struct { q: u64, first: u64 },
    outside: anytype,
) struct { sums: [8]T, t0: u32 } {
    comptime assert(T == K or T == E);
    const q = place.q;
    assert(8 * q + 8 <= block.len);
    const b = block[@intCast(8 * q)..][0..8];
    var s0: T = undefined;
    var t0: u32 = undefined;
    if (q == 0 and place.first == 0) {
        s0 = zero(T);
        t0 = 0;
    } else if (q == 0) {
        t0 = @ctz(place.first);
        const far = (@as(u64, 1) << @intCast(t0)) - 1;
        const high = if (far < block.len) block[@intCast(far)] else outside.at(place.first + far);
        s0 = outside.at(place.first - 1).add(high);
    } else {
        t0 = 3 + @as(u32, @ctz(q));
        const far = 8 * q + (@as(u64, 1) << @intCast(t0)) - 1;
        s0 = block[@intCast(8 * q - 1)].add(block[@intCast(far)]);
    }
    return .{ .sums = .{
        s0,             b[0].add(b[1]), b[1].add(b[3]), b[2].add(b[3]),
        b[3].add(b[7]), b[4].add(b[5]), b[5].add(b[7]), b[6].add(b[7]),
    }, .t0 = t0 };
}

/// `out[i] = (X h)[first + i]` from `block[i] = h[first + i]`, `outside.at(c)` giving the
/// coefficients outside the block that the first entry reads. The block's length is a power of
/// two, at least 8, that divides `first`. Upstream: `mul_x_block`.
pub fn mul_x_block(
    comptime T: type,
    block: []const T,
    first: u64,
    outside: anytype,
    out: []T,
) void {
    assert(block.len >= 8);
    assert(std.math.isPowerOfTwo(block.len));
    assert(first % block.len == 0);
    assert(out.len == block.len);
    for (0..block.len / 8) |q| {
        const sums = sums8(T, block, .{ .q = q, .first = first }, outside);
        const t = exponents8(sums.t0);
        const group = out[8 * q ..][0..8];
        if (T == E) {
            // The even columns are scaled, two to a reduction; the odd ones are their sums.
            inline for (0..2) |pair| {
                const even = 4 * pair;
                const a = kernels.product_k(sums.sums[even], constants[t[even]].word);
                const b = kernels.product_k(sums.sums[even + 2], constants[t[even + 2]].word);
                const values = kernels.reduce_pair(a, b);
                group[4 * pair] = values[0];
                group[4 * pair + 2] = values[1];
                group[4 * pair + 1] = sums.sums[4 * pair + 1];
                group[4 * pair + 3] = sums.sums[4 * pair + 3];
            }
        } else {
            for (group, sums.sums, t) |*slot, sum, exponent| {
                slot.* = if (exponent == 0) sum else scale(T, sum, constants[exponent]);
            }
        }
    }
}

fn is_zero(comptime T: type, value: T) bool {
    comptime assert(T == K or T == E);
    return switch (T) {
        K => value.word == 0,
        E => value.equal(E.zero),
        else => @compileError("a coefficient is in K or in E"),
    };
}

/// `X h` in evaluation form: encode `h` on a domain of `2^log_d` points, multiply each by its
/// point, decode. Upstream: `by_evaluation` of its tests.
fn test_by_evaluation(h: []const K, log_d: u32, target: []K) void {
    const ntt_file = @import("ntt.zig");
    assert(log_d >= 1);
    assert(target.len == @as(u64, 1) << @intCast(log_d));
    assert(h.len <= target.len);
    @memset(target, K.zero);
    @memcpy(target[0..h.len], h);
    var ntt: ntt_file.AdditiveNtt = undefined;
    ntt.standard(log_d);
    ntt.encode_interleaved_in_place(target, .{ .lanes = 1, .log_inv_rate = 0 });
    for (target, 0..) |*value, q| value.* = value.multiply(.{ .word = q });
    ntt.inverse_transform(target, 1);
}

// Upstream: `x_matches_multiplication_in_evaluation_form`, on K and E coefficients, with a high
// part.
test "pcs: X times a polynomial matches multiplication in evaluation form" {
    var state: u64 = 3;
    const next = @import("../primitives/testing.zig").next_word;
    var lo: [(1 << 11) + 6]K = undefined;
    var hi: [(1 << 11) + 6]K = undefined;
    var h: [(1 << 11) + 6]E = undefined;
    var want_lo: [1 << 12]K = undefined;
    var want_hi: [1 << 12]K = undefined;
    for (0..12) |mu| {
        for ([_]u64{ 0, 1, 3, 6 }) |high| {
            const n = (@as(u64, 1) << @intCast(mu)) + high;
            if (n + 1 > @as(u64, 2) << @intCast(mu)) continue;
            for (lo[0..n], hi[0..n], h[0..n]) |*l, *u, *e| {
                l.* = .{ .word = next(&state) };
                u.* = .{ .word = next(&state) };
                e.* = .{ .c0 = l.word, .c1 = u.word };
            }
            const domain = @as(u64, 2) << @intCast(mu);
            test_by_evaluation(lo[0..n], @intCast(mu + 1), want_lo[0..domain]);
            test_by_evaluation(hi[0..n], @intCast(mu + 1), want_hi[0..domain]);
            for (want_lo[n + 1 .. domain]) |value| try std.testing.expectEqual(0, value.word);
            for (0..n + 1) |c| {
                try std.testing.expectEqual(want_lo[c].word, x_at(K, lo[0..n], c).word);
                const both = x_at(E, h[0..n], c);
                try std.testing.expectEqual(want_lo[c].word, both.c0);
                try std.testing.expectEqual(want_hi[c].word, both.c1);
            }
        }
    }
}
