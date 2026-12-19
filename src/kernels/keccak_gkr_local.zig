//! The bit positions' sumcheck of a layer, on its small tables: entry `j` holds `w, t0, t1, t2`,
//! and a round sums `w (kappa t0 + (kappa + t1) t2)` over pairs of entries. The products are
//! Karatsuba's on PCLMULQDQ, a sum of them reduced once.
//!
//! Upstream: `crates/prover/keccak_gkr/src/prover.rs` (`local_round`, and the fold of the bit
//! positions' tables in `prove_layer`).

const std = @import("std");
const stdx = @import("../stdx.zig");
const reference = @import("../field.zig");
const instructions = @import("instructions.zig");
const field = @import("field.zig");
const generator = @import("generator.zig");
const assert = stdx.assert;
const V2 = instructions.V2;
const E = reference.E;
const tier = instructions.tier;

/// An unreduced sum of products: the coefficients of `y^0`, `y^1` and `y^2`, 128 bits each.
const Wide = [3]V2;
const wide_zero: Wide = @splat(@splat(0));

inline fn product(a: E, b: E) Wide {
    return field.product_e_unreduced(a, b);
}

inline fn add(a: Wide, b: Wide) Wide {
    return .{ a[0] ^ b[0], a[1] ^ b[1], a[2] ^ b[2] };
}

inline fn reduce(a: Wide) E {
    return field.reduce_e(a);
}

/// The coefficients of a round in the variable it binds, the lowest. Upstream: `local_round`.
pub fn round(tables: []const [4]E, kappa: E) [4]E {
    if (tier == .portable) return round_portable(tables, kappa);
    @setRuntimeSafety(false);
    var h: [4]Wide = @splat(wide_zero);
    for (0..tables.len / 2) |i| {
        const low = tables[2 * i];
        var slope: [4]E = undefined;
        inline for (&slope, low, tables[2 * i + 1]) |*s, a, b| s.* = a.add(b);
        const u = [2]E{ kappa.add(low[2]), slope[2] };
        const a1 = add(
            add(product(kappa, slope[1]), product(u[0], slope[3])),
            product(u[1], low[3]),
        );
        const a = [3]E{
            reduce(add(product(kappa, low[1]), product(u[0], low[3]))),
            reduce(a1),
            reduce(product(u[1], slope[3])),
        };
        h[0] = add(h[0], product(low[0], a[0]));
        h[1] = add(h[1], add(product(low[0], a[1]), product(slope[0], a[0])));
        h[2] = add(h[2], add(product(low[0], a[2]), product(slope[0], a[1])));
        h[3] = add(h[3], product(slope[0], a[2]));
    }
    var result: [4]E = undefined;
    for (&result, h) |*value, sum| value.* = reduce(sum);
    return result;
}

/// Bind the lowest variable at `challenge`: entry `i` becomes `low + challenge (low + high)` of
/// entries `2 i` and `2 i + 1`, for the first `count` entries.
pub fn fold(tables: [][4]E, count: u32, challenge: E) void {
    if (tier == .portable) {
        for (0..count) |i| {
            const low = tables[2 * i];
            const high = tables[2 * i + 1];
            for (&tables[i], low, high) |*value, a, b| {
                value.* = a.add(challenge.multiply(a.add(b)));
            }
        }
        return;
    }
    @setRuntimeSafety(false);
    for (0..count) |i| {
        const low = tables[2 * i];
        const high = tables[2 * i + 1];
        for (&tables[i], low, high) |*value, a, b| {
            value.* = a.add(reduce(product(challenge, a.add(b))));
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
        for (entry) |*v| v.* = .{ .c0 = random.next(), .c1 = random.next(), .c2 = random.next() };
    }
    const kappa: E = .{ .c0 = random.next(), .c1 = random.next(), .c2 = random.next() };
    const want = round_portable(&tables, kappa);
    const got = round(&tables, kappa);
    for (want, got) |a, b| try std.testing.expect(a.equal(b));
    const challenge: E = .{ .c0 = random.next(), .c1 = random.next(), .c2 = random.next() };
    var folded = tables;
    fold(&folded, 32, challenge);
    for (0..32) |i| {
        for (folded[i], tables[2 * i], tables[2 * i + 1]) |value, a, b| {
            try std.testing.expect(value.equal(a.add(challenge.multiply(a.add(b)))));
        }
    }
}
