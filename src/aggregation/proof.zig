//! The aggregate, its wire format and its native verification.
//!
//! Wire format: the deferred point (a `u64` count, then each element as two `u64` limbs, all
//! little-endian), then the VM proof. The encoding is canonical: the VM proof's decoder rejects
//! trailing bytes.
//!
//! Upstream: `crates/aggregation/src/proof.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const verifier = @import("../verifier/verifier.zig");
const prove_file = @import("../prover/prove.zig");
const aggregation = @import("aggregation.zig");
const coverage = @import("coverage.zig");
const deferred = @import("deferred.zig");
const guest_file = @import("guest.zig");
const statement = @import("statement.zig");
const assert = stdx.assert;
const E = field.E;
const AggregateClaims = aggregation.AggregateClaims;
const Guest = guest_file.Guest;

const bytecode_vars_max = guest_file.bytecode_vars_max;
const count_bytes = @sizeOf(u64);
const element_bytes = 16;

/// A proof of some `AggregateClaims`, which travel separately: `verify` checks it against the
/// claims the receiver expects. Its VM proof reads memory the caller owns: the prover's stream
/// and openings, or the bytes and the storage it was decoded from. Upstream: `AggregateProof`.
pub const AggregateProof = struct {
    /// The point of the deferred bytecode claim, `bytecode_vars` long; its value is computed
    /// from it.
    bytecode_point: [bytecode_vars_max]E,
    bytecode_point_count: u32,
    proof: verifier.Proof,

    pub fn point_slice(aggregate_proof: *const AggregateProof) []const E {
        assert(aggregate_proof.bytecode_point_count <= bytecode_vars_max);
        assert(aggregate_proof.bytecode_point_count > 0);
        return aggregate_proof.bytecode_point[0..aggregate_proof.bytecode_point_count];
    }

    /// At most what `to_bytes` writes.
    pub fn bytes_max(aggregate_proof: *const AggregateProof) u64 {
        assert(aggregate_proof.bytecode_point_count <= bytecode_vars_max);
        const point = count_bytes + element_bytes * @as(u64, aggregate_proof.bytecode_point_count);
        const result = point + verifier.Proof.bytes_max(&aggregate_proof.proof);
        assert(result > point);
        return result;
    }

    /// The encoding, at the start of `target`, which holds `bytes_max`. Upstream: `to_bytes`.
    pub fn to_bytes(aggregate_proof: *const AggregateProof, target: []u8) []u8 {
        assert(target.len >= aggregate_proof.bytes_max());
        const point = encode_point(aggregate_proof.point_slice(), target);
        const vm_proof = aggregate_proof.proof.to_bytes(target[point.len..]);
        const result = target[0 .. point.len + vm_proof.len];
        assert(result.len <= aggregate_proof.bytes_max());
        return result;
    }

    /// Decode a proof, false if the bytes are not one. This does not verify: `verify` does. The
    /// proof reads its stream out of `bytes` and its Merkle paths out of `storage`. Upstream:
    /// `from_bytes`.
    pub fn from_bytes(
        target: *AggregateProof,
        guest: *const Guest,
        storage: *verifier.Proof.Storage,
        bytes: []const u8,
    ) bool {
        const decoded = decode(bytes) orelse return false;
        if (decoded.count != guest.bytecode_vars) return false;
        assert(decoded.count <= bytecode_vars_max);
        for (target.bytecode_point[0..decoded.count], 0..) |*coordinate, index| {
            coordinate.* = E.from_bytes(decoded.point[index * element_bytes ..][0..element_bytes]);
        }
        target.bytecode_point_count = decoded.count;
        target.proof = verifier.Proof.from_bytes(storage, decoded.proof) orelse return false;
        assert(target.bytecode_point_count == guest.bytecode_vars);
        return true;
    }

    /// Whether this proves `claims`: the lists are sorted, the deferred claim holds, and the VM
    /// proof is valid. The verifier's memory serves the deferred claim's evaluation too.
    /// Upstream: `verify`.
    pub fn verify(
        aggregate_proof: *const AggregateProof,
        guest: *const Guest,
        claims: *const AggregateClaims,
        memory: *verifier.Memory,
    ) bool {
        assert(guest.bytecode_vars <= bytecode_vars_max);
        // The cheap check first: the rest evaluates the bytecode at a point the sender chose.
        if (!is_sorted(claims)) return false;
        var claim: deferred.DeferredClaim = undefined;
        claim.recompute(guest, aggregate_proof.point_slice(), .{
            .low_weights = &memory.bytecode_weights_low,
            .high_weights = memory.bytecode_weights_high,
        }) catch return false;
        const public_input = statement.statement_digest(&guest.fs_seed, claims, &claim);
        const bytes = prove_file.public_input_bytes(&public_input);
        const program = &guest.program.bytecode;
        _ = verifier.verify_execution(memory, program, &bytes, &aggregate_proof.proof) catch
            return false;
        assert(claim.point_count == guest.bytecode_vars);
        return true;
    }
};

/// Whether each list is strictly sorted, so that no claim counts twice. Upstream: `is_sorted`.
pub fn is_sorted(claims: *const AggregateClaims) bool {
    const lean_xmss_sorted = coverage.strictly_sorted(aggregation.LeanXmssClaim, claims.lean_xmss);
    const sphincs = claims.lean_sphincs;
    return lean_xmss_sorted and coverage.strictly_sorted(aggregation.LeanSphincsClaim, sphincs);
}

/// The deferred point's encoding, at the start of `target`. Upstream: the first half of
/// `encode`.
pub fn encode_point(point: []const E, target: []u8) []u8 {
    const length = count_bytes + element_bytes * point.len;
    assert(target.len >= length);
    std.mem.writeInt(u64, target[0..count_bytes], point.len, .little);
    for (point, 0..) |coordinate, index| {
        target[count_bytes + element_bytes * index ..][0..element_bytes].* = coordinate.to_bytes();
    }
    assert(length >= count_bytes);
    return target[0..length];
}

/// The deferred point's count and bytes, and the VM proof's bytes. A forged count reads nothing.
pub const Decoded = struct { count: u32, point: []const u8, proof: []const u8 };

/// Upstream: `decode`, which also rejects a count no `Vec` holds: here, one past
/// `bytecode_vars_max`, which no guest's point has.
pub fn decode(bytes: []const u8) ?Decoded {
    if (bytes.len < count_bytes) return null;
    const count = std.mem.readInt(u64, bytes[0..count_bytes], .little);
    if (count > bytecode_vars_max) return null;
    assert(element_bytes * count <= element_bytes * bytecode_vars_max);
    const rest = bytes[count_bytes..];
    const point_bytes = element_bytes * count;
    if (rest.len < point_bytes) return null;
    const result: Decoded = .{
        .count = @intCast(count),
        .point = rest[0..@intCast(point_bytes)],
        .proof = rest[@intCast(point_bytes)..],
    };
    assert(result.point.len + result.proof.len + count_bytes == bytes.len);
    return result;
}

// Upstream: `the_wire_layout_is_pinned`, `tests.rs:102`.
test "aggregation: the wire layout is pinned" {
    const point = [_]E{ .{ .c0 = 1, .c1 = 2 }, .{ .c0 = 4, .c1 = 5 } };
    const vm_proof = [_]u8{ 9, 8, 7 };
    var buffer: [64]u8 = undefined;
    const point_bytes = encode_point(&point, &buffer);
    @memcpy(buffer[point_bytes.len..][0..3], &vm_proof);
    const bytes = buffer[0 .. point_bytes.len + 3];
    var expected: [8 * 5 + 3]u8 = undefined;
    for ([_]u64{ 2, 1, 2, 4, 5 }, 0..) |word, index| {
        std.mem.writeInt(u64, expected[8 * index ..][0..8], word, .little);
    }
    expected[40..].* = vm_proof;
    try std.testing.expectEqualSlices(u8, &expected, bytes);
    const decoded = decode(bytes).?;
    try std.testing.expectEqual(2, decoded.count);
    try std.testing.expectEqualSlices(u8, bytes[8..40], decoded.point);
    try std.testing.expectEqualSlices(u8, &vm_proof, decoded.proof);
    // A count beyond the input, or beyond any input, fails whatever it claims.
    var forged = expected;
    std.mem.writeInt(u64, forged[0..8], 3, .little);
    try std.testing.expectEqual(null, decode(&forged));
    var huge: [8]u8 = undefined;
    std.mem.writeInt(u64, &huge, std.math.maxInt(u64), .little);
    try std.testing.expectEqual(null, decode(&huge));
}
