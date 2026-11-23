//! The claims the layers pass along (Annex C, `keccak:claims`): with `bit(y, j, i)` bit `j` of
//! instance `i` of pack `y`, in the state each segment's claim is on, a claim says
//!
//!     value = sum over segments m, packs y, positions j, instances i of
//!                 eq(point, (y, m)) * weights[j] * mu[i] * bit(y, j, i)
//!
//! Upstream: `crates/experimental_prover/keccak_gkr/src/protocol.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const multilinear = @import("../primitives/multilinear.zig");
const verifier_keccak = @import("../verifier/keccak_gkr.zig");
const Arena = @import("../memory/arena.zig");
const assert = stdx.assert;
const E = field.E;
const K = field.K;

const bits = verifier_keccak.bits;
const pack = verifier_keccak.pack;
const pack_bits = verifier_keccak.pack_bits;
const lane_bits = verifier_keccak.lane_bits;
const local_bits = verifier_keccak.local_bits;
const embed_bits = verifier_keccak.embed_bits;
const along = verifier_keccak.along;

/// The most variables a segment index has: 24 segments at a depth of one round.
pub const segment_bits_max = stdx.log2_ceil(keccak.rounds);
/// The most variables a claim's point has: a pack index, then a segment index.
pub const point_max = constants.table_log_max - pack_bits + segment_bits_max;

comptime {
    assert(segment_bits_max == 5);
    assert(1 << local_bits >= bits);
    assert(1 << lane_bits >= keccak.state_lanes);
}

pub const Claim = struct {
    /// The weight of each instance of a pack.
    mu: [pack]E,
    /// A pack index, then a segment index.
    point: [point_max]E,
    point_count: u32,
    /// The weight of each bit position.
    weights: [bits]E,

    pub fn point_slice(claim: *const Claim) []const E {
        assert(claim.point_count >= 1);
        assert(claim.point_count <= point_max);
        return claim.point[0..claim.point_count];
    }
};

/// The first claim's weights: on the outputs at the caller's `instance` point, a random
/// combination of the lanes as words, bit `z` of a word weighing `x^z`, at a random segment.
pub fn first_claim(target: *Claim, point: struct {
    instance: []const E,
    segment: []const E,
    lane: *const [lane_bits]E,
}) void {
    assert(point.instance.len > pack_bits);
    assert(point.segment.len <= segment_bits_max);
    var lanes: [1 << lane_bits]E = undefined;
    multilinear.eq_table_serial(point.lane, &lanes);
    multilinear.eq_table_serial(point.instance[0..pack_bits], &target.mu);
    const high = point.instance[pack_bits..];
    target.point_count = @intCast(high.len + point.segment.len);
    assert(target.point_count <= point_max);
    @memcpy(target.point[0..high.len], high);
    @memcpy(target.point[high.len..][0..point.segment.len], point.segment);
    for (&target.weights, 0..) |*weight, j| {
        weight.* = lanes[j / 64].multiply_k(.{ .word = @as(u64, 1) << @intCast(j % 64) });
    }
}

/// The instance weights of a claim made at the polynomial point `s`: each unit vector's embedding
/// at `s`.
pub fn instance_weights(s: E, target: *[pack]E) void {
    var powers: [embed_bits]E = undefined;
    field.powers(s, &powers);
    for (target, verifier_keccak.rmfe_embed) |*weight, embedding| {
        var sum = E.zero;
        for (powers, 0..) |power, b| {
            if ((embedding >> @intCast(b)) & 1 == 1) sum = sum.add(power);
        }
        weight.* = sum;
    }
    assert(powers[0].equal(E.one));
    assert(powers[1].equal(s));
}

/// The position weights of the claim a layer leaves, whose bit-position sumcheck ended at
/// `local`: on the state before chi, `t[k] = sum_j eq(local, j) * u[j + k]` batched by `beta`,
/// then moved through the linear map.
pub fn next_weights(arena: *Arena, target: *[bits]E, options: struct {
    local: *const [local_bits]E,
    beta: E,
}) void {
    const mark = arena.mark();
    defer arena.release(mark);
    const eq = arena.push(E, 1 << local_bits);
    multilinear.eq_table_serial(options.local, eq);
    const w = arena.push([bits]E, 1);
    @memset(&w[0], E.zero);
    const beta_squared = options.beta.square();
    for (eq[0..bits], 0..) |weight, index| {
        const j: u32 = @intCast(index);
        w[0][j] = w[0][j].add(weight);
        w[0][along(j, 1)] = w[0][along(j, 1)].add(options.beta.multiply(weight));
        w[0][along(j, 2)] = w[0][along(j, 2)].add(beta_squared.multiply(weight));
    }
    verifier_keccak.linear_transpose(E, &w[0], target);
    assert(eq.len == 1 << local_bits);
    assert(arena.used >= mark.used);
}

test "keccak gkr: instance weights embed each unit vector at s" {
    // At s = x the embedding of each unit vector is its own polynomial at x, which reduces
    // nothing below degree 64.
    var weights: [pack]E = undefined;
    instance_weights(E.generator, &weights);
    for (weights, verifier_keccak.rmfe_embed) |weight, embedding| {
        try std.testing.expectEqual(@as(u64, embedding), weight.c0);
        try std.testing.expectEqual(0, weight.c1);
    }
}
