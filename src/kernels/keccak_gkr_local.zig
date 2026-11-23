//! The bit positions' sumcheck of a layer, on its small tables: entry `j` holds `w, t0, t1, t2`,
//! and a round sums `w (kappa t0 + (kappa + t1) t2)` over pairs of entries. The products are
//! Karatsuba's on PCLMULQDQ, a sum of them reduced once.
//!
//! Upstream: `crates/experimental_prover/keccak_gkr/src/prover.rs` (`local_round`, and the fold
//! of the bit positions' tables in `prove_layer`).

const std = @import("std");
const stdx = @import("../stdx.zig");
const reference = @import("../field.zig");
const instructions = @import("instructions.zig");
const field = @import("field.zig");
const generator = @import("generator.zig");
const assert = stdx.assert;
const V2 = instructions.V2;
const E = reference.E;

/// An unreduced sum of products: the coefficients of `y^0` and `y^1`, 128 bits each.
const Wide = [2]V2;
const wide_zero: Wide = @splat(@splat(0));

inline fn load(value: E) V2 {
    return .{ value.c0, value.c1 };
}

inline fn product(a: V2, b: V2) Wide {
    return field.product_e_unreduced(a, b);
}

inline fn add(a: Wide, b: Wide) Wide {
    return .{ a[0] ^ b[0], a[1] ^ b[1] };
}

inline fn reduce(a: Wide) V2 {
    return field.reduce_e(a);
}

/// The coefficients of a round in the variable it binds, the lowest. Upstream: `local_round`.
pub fn round(tables: []const [4]E, kappa: E) [4]E {
    @setRuntimeSafety(false);
    const k = load(kappa);
    var h: [4]Wide = @splat(wide_zero);
    for (0..tables.len / 2) |i| {
        // Each factor as `a + b X`.
        var low: [4]V2 = undefined;
        var slope: [4]V2 = undefined;
        inline for (&low, &slope, tables[2 * i], tables[2 * i + 1]) |*l, *s, a, b| {
            l.* = load(a);
            s.* = load(a) ^ load(b);
        }
        const u = [2]V2{ k ^ low[2], slope[2] };
        const a = [3]V2{
            reduce(add(product(k, low[1]), product(u[0], low[3]))),
            reduce(add(add(product(k, slope[1]), product(u[0], slope[3])), product(u[1], low[3]))),
            reduce(product(u[1], slope[3])),
        };
        h[0] = add(h[0], product(low[0], a[0]));
        h[1] = add(h[1], add(product(low[0], a[1]), product(slope[0], a[0])));
        h[2] = add(h[2], add(product(low[0], a[2]), product(slope[0], a[1])));
        h[3] = add(h[3], product(slope[0], a[2]));
    }
    var result: [4]E = undefined;
    for (&result, h) |*value, sum| {
        const reduced = reduce(sum);
        value.* = .{ .c0 = reduced[0], .c1 = reduced[1] };
    }
    return result;
}

/// Bind the lowest variable at `challenge`: entry `i` becomes `low + challenge (low + high)` of
/// entries `2 i` and `2 i + 1`, for the first `count` entries.
pub fn fold(tables: [][4]E, count: u32, challenge: E) void {
    @setRuntimeSafety(false);
    const c = load(challenge);
    for (0..count) |i| {
        const low = tables[2 * i];
        const high = tables[2 * i + 1];
        for (&tables[i], low, high) |*value, a, b| {
            const folded = load(a) ^ reduce(product(c, load(a) ^ load(b)));
            value.* = .{ .c0 = folded[0], .c1 = folded[1] };
        }
    }
}

/// `round` in the reference arithmetic: the twin.
pub fn round_portable(tables: []const [4]E, kappa: E) [4]E {
    var h: [4]E = @splat(E.zero);
    for (0..tables.len / 2) |i| {
        var slope: [4]E = undefined;
        for (&slope, tables[2 * i], tables[2 * i + 1]) |*s, a, b| s.* = a.add(b);
        const low = tables[2 * i];
        const u = [2]E{ kappa.add(low[2]), slope[2] };
        const a = [3]E{
            kappa.multiply(low[1]).add(u[0].multiply(low[3])),
            kappa.multiply(slope[1]).add(u[0].multiply(slope[3])).add(u[1].multiply(low[3])),
            u[1].multiply(slope[3]),
        };
        h[0] = h[0].add(low[0].multiply(a[0]));
        h[1] = h[1].add(low[0].multiply(a[1])).add(slope[0].multiply(a[0]));
        h[2] = h[2].add(low[0].multiply(a[2])).add(slope[0].multiply(a[1]));
        h[3] = h[3].add(slope[0].multiply(a[2]));
    }
    return h;
}

test "kernels: keccak gkr bit position rounds match the reference arithmetic" {
    var random = generator.SplitMix64.init(0x10ca1);
    var tables: [64][4]E = undefined;
    for (&tables) |*entry| {
        for (entry) |*value| value.* = .{ .c0 = random.next(), .c1 = random.next() };
    }
    const kappa: E = .{ .c0 = random.next(), .c1 = random.next() };
    const want = round_portable(&tables, kappa);
    const got = round(&tables, kappa);
    for (want, got) |a, b| try std.testing.expect(a.equal(b));
    const challenge: E = .{ .c0 = random.next(), .c1 = random.next() };
    var folded = tables;
    fold(&folded, 32, challenge);
    for (0..32) |i| {
        for (folded[i], tables[2 * i], tables[2 * i + 1]) |value, a, b| {
            try std.testing.expect(value.equal(a.add(challenge.multiply(a.add(b)))));
        }
    }
}
