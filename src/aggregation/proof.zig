//! The aggregate, its wire format and its native verification.
//!
//! Wire format: the deferred claim (each coordinate of its point, then its value, as three `u64`
//! limbs, all little-endian), then the VM proof, the rest of the bytes. The point's length is
//! the guest's `bytecode_vars`, so it is not sent.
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
const element_bytes = 24;

/// A proof of some `AggregateClaims`, which travel separately: `verify` checks it against the
/// claims the receiver expects. Its VM proof borrows the bytes slice it was built from or decoded
/// out of. Upstream: `AggregateProof`.
pub const AggregateProof = struct {
    /// The deferred bytecode claim, its point `bytecode_vars` long: `verify` checks its value
    /// last.
    defer_claim: deferred.DeferredClaim,
    proof: []const u8,

    pub fn point_slice(aggregate_proof: *const AggregateProof) []const E {
        return aggregate_proof.defer_claim.point_slice();
    }

    /// How many bytes `to_bytes` writes.
    pub fn bytes_len(aggregate_proof: *const AggregateProof) u64 {
        assert(aggregate_proof.defer_claim.point_count <= bytecode_vars_max);
        const claim = element_bytes * (@as(u64, aggregate_proof.defer_claim.point_count) + 1);
        const result = claim + aggregate_proof.proof.len;
        assert(result >= claim);
        return result;
    }

    /// The encoding, at the start of `target`, which holds `bytes_len`. Upstream: `to_bytes`.
    pub fn to_bytes(aggregate_proof: *const AggregateProof, target: []u8) []u8 {
        assert(target.len >= aggregate_proof.bytes_len());
        const claim = encode_claim(
            aggregate_proof.defer_claim.point_slice(),
            aggregate_proof.defer_claim.value,
            target,
        );
        const len = claim.len + aggregate_proof.proof.len;
        @memcpy(target[claim.len..len], aggregate_proof.proof);
        assert(len == aggregate_proof.bytes_len());
        return target[0..len];
    }

    /// Split the bytes into the deferred claim and the VM proof, false if the bytes are shorter
    /// than the claim. This does not verify: `verify` does. Upstream: `from_bytes`.
    pub fn from_bytes(
        target: *AggregateProof,
        guest: *const Guest,
        bytes: []const u8,
    ) bool {
        const decoded = decode(bytes, guest.bytecode_vars) orelse return false;
        assert(guest.bytecode_vars <= bytecode_vars_max);
        for (target.defer_claim.point[0..guest.bytecode_vars], 0..) |*coordinate, index| {
            coordinate.* = E.from_bytes(decoded.point[index * element_bytes ..][0..element_bytes]);
        }
        target.defer_claim.point_count = guest.bytecode_vars;
        target.defer_claim.value = E.from_bytes(decoded.value[0..element_bytes]);
        target.proof = decoded.proof;
        assert(target.defer_claim.point_count == guest.bytecode_vars);
        return true;
    }

    /// Whether this proves `claims`: the lists are sorted, the VM proof is valid, and the
    /// deferred claim holds. The verifier's memory serves the deferred claim's evaluation too.
    /// Upstream: `verify`.
    pub fn verify(
        aggregate_proof: *const AggregateProof,
        guest: *const Guest,
        claims: *const AggregateClaims,
        memory: *verifier.Memory,
    ) bool {
        assert(guest.bytecode_vars <= bytecode_vars_max);
        if (!is_sorted(claims)) return false;
        const public_input = statement.statement_digest(
            &guest.fiat_shamir_iv,
            claims,
            &aggregate_proof.defer_claim,
        );
        const bytes = prove_file.public_input_bytes(&public_input);
        const program = &guest.program.bytecode;
        _ = verifier.verify_execution(memory, program, &bytes, aggregate_proof.proof) catch
            return false;
        // Last, so that only a valid proof buys this pass over the bytecode, at a point the
        // sender chose.
        var expected: deferred.DeferredClaim = undefined;
        expected.recompute(guest, aggregate_proof.defer_claim.point_slice(), .{
            .low_weights = &memory.bytecode_weights_low,
            .high_weights = memory.bytecode_weights_high,
        }) catch return false;
        assert(expected.point_count == guest.bytecode_vars);
        return expected.value.equal(aggregate_proof.defer_claim.value);
    }
};

/// Whether each list is strictly sorted, so that no claim counts twice. Upstream: `is_sorted`.
pub fn is_sorted(claims: *const AggregateClaims) bool {
    const lean_xmss_sorted = coverage.strictly_sorted(aggregation.LeanXmssClaim, claims.lean_xmss);
    const sphincs = claims.lean_sphincs;
    return lean_xmss_sorted and coverage.strictly_sorted(aggregation.LeanSphincsClaim, sphincs);
}

/// The deferred claim's encoding, at the start of `target`. Upstream: the first half of `encode`.
pub fn encode_claim(point: []const E, value: E, target: []u8) []u8 {
    const length = element_bytes * (point.len + 1);
    assert(target.len >= length);
    for (point, 0..) |coordinate, index| {
        target[element_bytes * index ..][0..element_bytes].* = coordinate.to_bytes();
    }
    target[element_bytes * point.len ..][0..element_bytes].* = value.to_bytes();
    assert(length >= element_bytes);
    return target[0..length];
}

/// The deferred claim's bytes and the VM proof's bytes.
pub const Decoded = struct { point: []const u8, value: []const u8, proof: []const u8 };

/// The deferred claim, its point `vars` long, and the VM proof's bytes, null if the bytes are
/// shorter than the claim. Upstream: `decode`.
pub fn decode(bytes: []const u8, vars: u32) ?Decoded {
    const point_bytes = element_bytes * @as(u64, vars);
    const claim_bytes = point_bytes + element_bytes;
    if (bytes.len < claim_bytes) return null;
    const result: Decoded = .{
        .point = bytes[0..@intCast(point_bytes)],
        .value = bytes[@intCast(point_bytes)..@intCast(claim_bytes)],
        .proof = bytes[@intCast(claim_bytes)..],
    };
    assert(result.point.len + result.value.len + result.proof.len == bytes.len);
    return result;
}

// Upstream: `the_wire_layout_is_pinned`, `tests.rs`.
test "aggregation: the wire layout is pinned" {
    const point = [_]E{ .{ .c0 = 1, .c1 = 2, .c2 = 3 }, .{ .c0 = 4, .c1 = 5, .c2 = 6 } };
    const value: E = .{ .c0 = 7, .c1 = 8, .c2 = 9 };
    const vm_proof = [_]u8{ 9, 8, 7 };
    var buffer: [96]u8 = undefined;
    const claim_bytes = encode_claim(&point, value, &buffer);
    @memcpy(buffer[claim_bytes.len..][0..3], &vm_proof);
    const bytes = buffer[0 .. claim_bytes.len + 3];
    var expected: [8 * 9 + 3]u8 = undefined;
    for ([_]u64{ 1, 2, 3, 4, 5, 6, 7, 8, 9 }, 0..) |word, index| {
        std.mem.writeInt(u64, expected[8 * index ..][0..8], word, .little);
    }
    expected[72..].* = vm_proof;
    try std.testing.expectEqualSlices(u8, &expected, bytes);
    const decoded = decode(bytes, 2).?;
    try std.testing.expectEqualSlices(u8, bytes[0..48], decoded.point);
    try std.testing.expectEqualSlices(u8, bytes[48..72], decoded.value);
    try std.testing.expectEqualSlices(u8, &vm_proof, decoded.proof);
    // Shorter than the claim fails whatever it claims.
    try std.testing.expectEqual(null, decode(bytes[0 .. 24 * 3 - 1], 2));
}
