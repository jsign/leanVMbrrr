//! Ring switching: the 64 slice claims a reduction leaves become one claim on the committed
//! column.
//!
//! Upstream: `crates/verifier/src/ring_switch.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const field = @import("../field.zig");
const multilinear = @import("multilinear.zig");
const transcript_file = @import("transcript.zig");
const keccak_gkr = @import("keccak_gkr.zig");
const verifier = @import("verifier.zig");
const assert = stdx.assert;
const E = field.E;
const Transcript = transcript_file.Transcript;
const Error = verifier.Error;

const k_bits = constants.k_bits;

/// Phi's challenges come in two rows of this many: `f_p` then `g_b`. Upstream: RING_MAP_WIDTH.
const ring_map_width = 8;

comptime {
    assert(ring_map_width * ring_map_width == k_bits);
}

/// `value^(2^(8 p))`.
fn frobenius_8(value: E, p: u32) E {
    assert(p <= ring_map_width);
    var result = value;
    for (0..ring_map_width * p) |_| result = result.square();
    if (p == 0) assert(result.equal(value));
    return result;
}

/// The inner stage `Psi(v) = sum_b g_b v^(2^b)`; then `Phi(v) = sum_p f_p Psi(v)^(2^(8p))`.
fn ring_psi(value: E, g: *const [ring_map_width]E) E {
    var psi = E.zero;
    var power = value;
    for (g) |g_b| {
        psi = psi.add(g_b.multiply(power));
        power = power.square();
    }
    if (value.equal(E.zero)) assert(psi.equal(E.zero));
    return psi;
}

/// The two rows of Phi's challenges.
const RingMap = struct { f: *const [ring_map_width]E, g: *const [ring_map_width]E };

/// `T = sum_i x^i Phi(s_i) = sum_p f_p (sum_i z_p^i Psi(s_i))^(2^(8p))`, with
/// `z_p = x^(2^(64 - 8p))` in K, so each slice takes `Psi` alone.
fn ring_target(s: *const [k_bits]E, map: RingMap) E {
    var images: [k_bits]E = undefined;
    for (&images, s) |*image, value| image.* = ring_psi(value, map.g);
    var target = E.zero;
    var z = E.generator;
    for (0..ring_map_width) |step| {
        const p: u32 = @intCast(ring_map_width - 1 - step);
        z = frobenius_8(z, 1);
        target = target.add(map.f[p].multiply(frobenius_8(multilinear.poly_eval(&images, z), p)));
    }
    // After 64 squarings x is itself again: K is fixed by the Frobenius of E over it.
    assert(z.equal(E.generator));
    return target;
}

/// The same map as a Frobenius sum, `Phi(v) = sum_k c_k v^(2^k)` for k < 64:
/// `c_(8p+b) = f_p g_b^(2^(8p))`.
fn ring_coefficients(map: RingMap, coefficients: *[k_bits]E) void {
    var powers: [ring_map_width]E = map.g.*;
    for (map.f, 0..) |f_p, p| {
        for (coefficients[ring_map_width * p ..][0..ring_map_width], &powers) |*c, *g_b| {
            c.* = f_p.multiply(g_b.*);
            g_b.* = frobenius_8(g_b.*, 1);
        }
    }
    assert(coefficients[0].equal(map.f[0].multiply(map.g[0])));
}

/// The most variables the ring-switched column has: a step, then a slot.
const point_max = keccak_gkr.opening_point_max;

/// The claim on the committed column a ring switch leaves: its target, and what its weight is
/// made of.
pub const RingSwitch = struct {
    target: E,
    /// The point of the 64 slice claims.
    point: []const E,
    coefficients: [k_bits]E,

    /// The weight `W(u) = Phi(eq(r, u))`, extended and evaluated by the opening at `r_prime`:
    /// `sum_k c_k prod_n (1 + r_n^(2^k) + r'_n)`.
    /// Upstream: `ring_weight`.
    pub fn weight(ring: *const RingSwitch, r_prime: []const E) E {
        assert(ring.point.len == r_prime.len);
        assert(ring.point.len <= point_max);
        var total = E.zero;
        var frobenius_buffer: [point_max]E = undefined;
        const frobenius = frobenius_buffer[0..ring.point.len];
        @memcpy(frobenius, ring.point);
        for (ring.coefficients) |c| {
            var product = c;
            for (frobenius, r_prime) |*value, challenge| {
                product = product.multiply(E.one.add(value.*).add(challenge));
                value.* = value.square();
            }
            total = total.add(product);
        }
        return total;
    }
};

/// The 64 claims `s[i] = z(i, point)` become the one dense claim
/// `sum_u W(u) qkeccak(u) = target`.
///
/// Draw Phi once they are fixed, then take the target `T = sum_i x^i Phi(s_i)` against the
/// MLE-friendly weight `W(u) = Phi(eq(point, u))`. `target` takes the target and what W is made
/// of. `point` must outlive it.
///
/// One grind covers the map's challenges and the stacked opening's batching challenge, drawn
/// next.
pub fn ring_switch(
    target: *RingSwitch,
    transcript: *Transcript,
    claims: struct { point: []const E, s: *const [k_bits]E },
) Error!void {
    assert(claims.point.len <= point_max);
    try transcript.grind_check(constants.batch_grinding_bits);
    var challenges: [2 * ring_map_width]E = undefined;
    transcript.samples(&challenges);
    const map: RingMap = .{
        .f = challenges[0..ring_map_width],
        .g = challenges[ring_map_width..],
    };
    ring_coefficients(map, &target.coefficients);
    target.target = ring_target(claims.s, map);
    target.point = claims.point;
}

test "verifier: the ring target and coefficients expand the map" {
    // The target and the coefficients against `sum_i x^i sum_k c_k s_i^(2^k)`, with `c_k` from
    // the two stages written out.
    var state: u64 = 0x9E37_79B9_7F4A_7C15;
    var challenges: [2 * ring_map_width]E = undefined;
    for (&challenges) |*challenge| challenge.* = test_element(&state);
    const map: RingMap = .{
        .f = challenges[0..ring_map_width],
        .g = challenges[ring_map_width..],
    };
    var coefficients: [k_bits]E = undefined;
    ring_coefficients(map, &coefficients);

    var s: [k_bits]E = undefined;
    for (&s) |*value| value.* = test_element(&state);
    var expanded: [k_bits]E = undefined;
    for (s, &expanded) |value, *image| {
        var power = value;
        image.* = E.zero;
        for (coefficients) |c| {
            image.* = image.add(c.multiply(power));
            power = power.square();
        }
        const psi = ring_psi(value, map.g);
        var phi = E.zero;
        for (map.f, 0..) |f_p, p| phi = phi.add(f_p.multiply(frobenius_8(psi, @intCast(p))));
        try std.testing.expect(phi.equal(image.*));
    }
    const target = ring_target(&s, map);
    try std.testing.expect(target.equal(multilinear.poly_eval(&expanded, E.generator)));
}

test "verifier: the ring weight on the cube is Phi of the eq kernel" {
    var state: u64 = 0x2545_F491_4F6C_DD1D;
    var ring: RingSwitch = undefined;
    var point: [3]E = undefined;
    for (&point) |*coordinate| coordinate.* = test_element(&state);
    for (&ring.coefficients) |*c| c.* = test_element(&state);
    ring.point = &point;
    ring.target = E.zero;

    var kernel: [8]E = undefined;
    multilinear.eq_kernel(&point, &kernel);
    var bits: [3]E = undefined;
    for (kernel, 0..) |value, u| {
        multilinear.selector_point(u, &bits);
        var phi = E.zero;
        var power = value;
        for (ring.coefficients) |c| {
            phi = phi.add(c.multiply(power));
            power = power.square();
        }
        try std.testing.expect(ring.weight(&bits).equal(phi));
    }
}

fn test_element(state: *u64) E {
    assert(state.* != 0);
    state.* ^= state.* << 13;
    state.* ^= state.* >> 7;
    state.* ^= state.* << 17;
    return .{ .c0 = state.*, .c1 = std.math.rotl(u64, state.*, 29) };
}
