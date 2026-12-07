//! Claim-list digests and a node's public statement.
//!
//! Upstream: `crates/aggregation/src/statement.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const verifier_da = @import("../verifier/da.zig");
const aggregation = @import("aggregation.zig");
const cells = @import("cells.zig");
const deferred = @import("deferred.zig");
const assert = stdx.assert;
const E = field.E;
const AggregateClaims = aggregation.AggregateClaims;
const DeferredClaim = deferred.DeferredClaim;

/// Claims the guest hashes a loop frame: 68 cells, four whole block pairs. Upstream:
/// `CLAIM_GROUP`.
pub const claim_group = 17;
/// Groups of `claim_group` the guest's main list loop hashes a frame. Upstream: `BIG_GROUPS`.
pub const big_groups = 8;
const claim_big = claim_group * big_groups;
/// A claim's bytes: its pubkey, then the message it signed.
pub const claim_bytes = 64;

/// The statement's fixed header, ahead of the deferred cells: the IV, the two claim-list
/// digests (leanXMSS then leanSPHINCS), and the DA digest. Fed to the guest as `STMT_HEADER`,
/// which pins where its deferred cells start. Upstream: `STATEMENT_HEADER`.
pub const statement_header = 8;

comptime {
    assert((claim_group * claim_bytes) % (2 * keccak.rate_bytes) == 0);
    assert(@sizeOf(aggregation.LeanXmssClaim) == claim_bytes);
    assert(@sizeOf(aggregation.LeanSphincsClaim) == claim_bytes);
}

/// How the guest splits a list of `n` claims: the whole frames of `claim_big`, then the whole
/// groups of `claim_group`, then the claims after them. Its own product identity and range checks
/// pin all three, so this only has to agree with them (`list_split` in the guest). A list is
/// never empty here: the guest hashes an empty one without a split at all. Upstream:
/// `list_split`.
pub fn list_split(n: u64) [3]E {
    assert(n > 0);
    const rest = n % claim_big;
    const result: [3]E = .{
        cells.count(n / claim_big),
        cells.count(rest / claim_group),
        cells.count(rest % claim_group),
    };
    assert(rest / claim_group < big_groups);
    return result;
}

/// A claim as the four cells the guest hashes and its verifier reads: the pubkey's two halves
/// (`to_bytes`), then the message that pubkey signed. Upstream: `claim_cells`, over both
/// schemes, whose claims are their bytes here.
pub fn claim_cells(claim: *const [claim_bytes]u8) [4]E {
    var result: [4]E = undefined;
    for (&result, 0..) |*cell, quarter| cell.* = cells.pack_16_bytes(claim[quarter * 16 ..][0..16]);
    assert(result[0].c0 == std.mem.readInt(u64, claim[0..8], .little));
    assert(result[3].c1 == std.mem.readInt(u64, claim[56..64], .little));
    return result;
}

/// One scheme's declared claims, hashed plainly: 64 bytes a claim, its pubkey then the message it
/// signed, and an empty list hashes the empty string. The guest computes this same digest
/// `claim_group` claims at a time (`claim_list_digest`). A claim's cells are its bytes, so the
/// hash of its cells is the hash of its bytes. Upstream: `claim_list_digest`.
pub fn claim_list_digest(claims: []const u8) [2]E {
    assert(claims.len % claim_bytes == 0);
    const digest = keccak.keccak256(claims);
    const result = cells.hash_to_scalars(&digest);
    assert(result.len == 2);
    return result;
}

/// A node's public statement, hashed to the two words the VM publishes as its public input. The
/// guest's `statement_digest` computes exactly this, both for itself and when it rebuilds a
/// child's, which is what forces a whole tree onto one bytecode and each child's claims, bound by
/// the two list digests, onto its parent's lists.
///
/// The preimage has a fixed length, so it is a plain hash with no domain tag of its own: every
/// field has a fixed width, and the header leads with the environment digest, which binds this
/// bytecode and the proof system's version. The header cells, then the deferred cells, each
/// hashed as its two lanes. Upstream: `statement_digest`.
pub fn statement_digest(
    fiat_shamir_iv: *const [2]E,
    claims: *const AggregateClaims,
    claim: *const DeferredClaim,
) [2]E {
    var header: [statement_header]E = undefined;
    header[0..2].* = fiat_shamir_iv.*;
    header[2..4].* = claim_list_digest(std.mem.sliceAsBytes(claims.lean_xmss));
    header[4..6].* = claim_list_digest(std.mem.sliceAsBytes(claims.lean_sphincs));
    const da_digest: keccak.Digest = .{ .bytes = verifier_da.digest(claims.da_commitment) };
    header[6..8].* = cells.hash_to_scalars(&da_digest);
    var hasher: cells.CellHasher = undefined;
    hasher.init();
    hasher.update(&header);
    hasher.update(claim.point_slice());
    hasher.update(&.{claim.value});
    assert(hasher.count == statement_header + claim.cells_count());
    assert(claim.point_count > 0);
    return hasher.finalize();
}

test "aggregation: a list's split is its frames, groups and rest" {
    const split = list_split(1400);
    try std.testing.expect(split[0].equal(cells.count(10)));
    try std.testing.expect(split[1].equal(cells.count(2)));
    try std.testing.expect(split[2].equal(cells.count(6)));
    const small = list_split(6);
    try std.testing.expect(small[0].equal(cells.count(0)));
    try std.testing.expect(small[2].equal(cells.count(6)));
    var claim: [claim_bytes]u8 = undefined;
    for (&claim, 0..) |*byte, i| byte.* = @truncate(i * 7 + 3);
    var hasher: cells.CellHasher = undefined;
    hasher.init();
    hasher.update(&claim_cells(&claim));
    const by_cells = hasher.finalize();
    const by_bytes = claim_list_digest(&claim);
    try std.testing.expect(by_cells[0].equal(by_bytes[0]));
    try std.testing.expect(by_cells[1].equal(by_bytes[1]));
}
