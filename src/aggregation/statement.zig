//! Claim-list digests and a node's public statement.
//!
//! Upstream: `crates/aggregation/src/statement.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const verifier_da = @import("../verifier/da.zig");
const lean_xmss = @import("../schemes/lean_xmss.zig");
const lean_sphincs = @import("../schemes/lean_sphincs.zig");
const aggregation = @import("aggregation.zig");
const cells = @import("cells.zig");
const deferred = @import("deferred.zig");
const assert = stdx.assert;
const E = field.E;
const AggregateClaims = aggregation.AggregateClaims;
const DeferredClaim = deferred.DeferredClaim;

/// Claims the guest hashes a loop frame: 85 cells, five whole block pairs.
/// Upstream: `CLAIM_GROUP`.
pub const claim_group = 17;
/// Groups of `claim_group` the guest's main list loop hashes a frame. Upstream: `BIG_GROUPS`.
pub const big_groups = 8;
const claim_big = claim_group * big_groups;
/// The cells a claim of either scheme has in a list, 80 bytes, 16 a cell: its key's root, its
/// public parameter `P`, then the message. Upstream: `CLAIM_CELLS`.
pub const claim_cells_count = 5;
/// A claim's bytes: `root | P | M` (80 bytes; in memory `P | root | M`, also 80 bytes).
pub const claim_bytes = claim_cells_count * 16;
/// The cells the guest hints for a raw signature's claim (`claim_hint`). Upstream: `CLAIM_HINT`.
pub const claim_hint_len = 13;

/// The statement's fixed header, ahead of the deferred cells: the IV, the two claim-list
/// digests (leanXMSS then leanSPHINCS), and the DA digest. Fed to the guest as `STMT_HEADER`,
/// which pins where its deferred cells start. Upstream: `STATEMENT_HEADER`.
pub const statement_header = 8;

/// A hash value's bytes, a root or a public parameter.
pub const Value = [20]u8;
/// A message's bytes.
pub const Message = [40]u8;

comptime {
    assert((claim_group * claim_cells_count * 16) % (2 * keccak.rate_bytes) == 0);
    assert(@sizeOf(aggregation.LeanXmssClaim) == claim_bytes);
    assert(@sizeOf(aggregation.LeanSphincsClaim) == claim_bytes);
    // Both schemes' message digests lay out `R | P | root | FRAME | M | tail` in one block.
    assert(lean_xmss.hash.hash_bytes == 20 and lean_sphincs.hash.hash_bytes == 20);
    assert(lean_xmss.wots.frame.len == 20 and lean_sphincs.hash.frame.len == 20);
    assert(lean_xmss.message_bytes == 40 and lean_sphincs.message_bytes == 40);
    assert(lean_xmss.wots.digest_input_bytes == 124);
    assert(lean_sphincs.hash.digest_input_bytes == 120);
}

/// How the guest splits a list of `n` claims: the whole frames of `claim_big`, then the whole
/// groups of `claim_group`, then the claims after them. A list is never empty here: both claim
/// lists are guarded at the call, since the guest hashes an empty one without a split at all.
/// Upstream: `list_split`.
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

/// A claim's cells in a list, its bytes `root | P | M` 16 a cell. Upstream: `claim_cells`.
pub fn claim_cells(
    root: *const Value,
    p: *const Value,
    message: *const Message,
) [claim_cells_count]E {
    var bytes: [claim_bytes]u8 = undefined;
    bytes[0..20].* = root.*;
    bytes[20..40].* = p.*;
    bytes[40..80].* = message.*;
    var result: [claim_cells_count]E = undefined;
    for (&result, 0..) |*cell, k| cell.* = cells.pack_16_bytes(bytes[16 * k ..][0..16]);
    assert(result[0].c0 == std.mem.readInt(u64, root[0..8], .little));
    assert(result[4].c1 == std.mem.readInt(u64, message[32..40], .little));
    return result;
}

/// What the guest hints for a raw signature's claim (`claim_cells` in the guest), each in a
/// cell's low limb: `P`'s five 4-byte words, the root's bytes 16..20, its limbs `root[0..8]` and
/// `root[8..16]`, then the message's five 8-byte limbs. Upstream: `claim_hint`.
pub fn claim_hint(
    root: *const Value,
    p: *const Value,
    message: *const Message,
) [claim_hint_len]E {
    var hint: [claim_hint_len]E = undefined;
    for (0..5) |i| hint[i] = cells.low_limb(p[4 * i ..][0..4]);
    hint[5] = cells.low_limb(root[16..20]);
    hint[6] = cells.low_limb(root[0..8]);
    hint[7] = cells.low_limb(root[8..16]);
    for (0..5) |i| hint[8 + i] = cells.low_limb(message[8 * i ..][0..8]);
    assert(hint[0].c1 == 0 and hint[0].c2 == 0);
    assert(hint[claim_hint_len - 1].c1 == 0 and hint[claim_hint_len - 1].c2 == 0);
    return hint;
}

/// `FRAME`'s first four bytes as the value of the high limb of the message digest's input cell 3,
/// which holds them at its bit 32, and its bytes 4 to 20, the input's cell 4: the same for every
/// claim of a scheme. Upstream: `frame_parts`.
pub fn frame_parts(frame: *const Value) struct { first: E, rest: E } {
    const first_word = @as(u64, std.mem.readInt(u32, frame[0..4], .little)) << 32;
    const first: E = .{ .c0 = first_word, .c1 = 0, .c2 = 0 };
    const rest = cells.pack_16_bytes(frame[4..20]);
    assert(first.c1 == 0 and first.c2 == 0);
    assert(rest.c2 == 0);
    return .{ .first = first, .rest = rest };
}

/// A leanXMSS claim's cells in a list. Upstream: `lean_xmss_claim_cells`.
pub fn lean_xmss_claim_cells(claim: *const aggregation.LeanXmssClaim) [claim_cells_count]E {
    const result = claim_cells(
        &claim.public_key.merkle_root,
        &claim.public_key.public_param,
        &claim.message,
    );
    assert(result[0].c2 == 0);
    assert(result[claim_cells_count - 1].c2 == 0);
    return result;
}

/// What the guest hints for a raw leanXMSS signature's claim. Upstream: `lean_xmss_claim_hint`.
pub fn lean_xmss_claim_hint(claim: *const aggregation.LeanXmssClaim) [claim_hint_len]E {
    const result = claim_hint(
        &claim.public_key.merkle_root,
        &claim.public_key.public_param,
        &claim.message,
    );
    assert(result[0].c2 == 0);
    assert(result[claim_hint_len - 1].c2 == 0);
    return result;
}

/// A leanSPHINCS claim's cells in a list, `P` being `PK.seed`.
/// Upstream: `lean_sphincs_claim_cells`.
pub fn lean_sphincs_claim_cells(claim: *const aggregation.LeanSphincsClaim) [claim_cells_count]E {
    const result = claim_cells(&claim.public_key.root, &claim.public_key.pk_seed, &claim.message);
    assert(result[0].c2 == 0);
    assert(result[claim_cells_count - 1].c2 == 0);
    return result;
}

/// What the guest hints for a raw leanSPHINCS signature's claim.
/// Upstream: `lean_sphincs_claim_hint`.
pub fn lean_sphincs_claim_hint(claim: *const aggregation.LeanSphincsClaim) [claim_hint_len]E {
    const result = claim_hint(&claim.public_key.root, &claim.public_key.pk_seed, &claim.message);
    assert(result[0].c2 == 0);
    assert(result[claim_hint_len - 1].c2 == 0);
    return result;
}

/// One scheme's declared claims, hashed plainly as `root | P | M` per claim (5 cells, 80 bytes).
/// An empty list hashes the empty string. Upstream: `claim_list_digest`.
pub fn claim_list_digest(comptime Claim: type, claims: []const Claim) [2]E {
    comptime assert(Claim == aggregation.LeanXmssClaim or Claim == aggregation.LeanSphincsClaim);
    var hasher: keccak.Hasher = undefined;
    hasher.init();
    for (claims) |*claim| {
        if (Claim == aggregation.LeanXmssClaim) {
            hasher.update(&claim.public_key.merkle_root);
            hasher.update(&claim.public_key.public_param);
        } else {
            hasher.update(&claim.public_key.root);
            hasher.update(&claim.public_key.pk_seed);
        }
        hasher.update(&claim.message);
    }
    const digest = hasher.finalize();
    const result = cells.hash_to_scalars(&digest);
    assert(result[0].c2 == 0 and result[1].c2 == 0);
    return result;
}

/// A node's public statement, hashed to the two words the VM publishes as its public input. The
/// header cells (each hashed as its two low limbs), then the deferred words (24 bytes each,
/// zero-padded to whole 16-byte cells). Upstream: `statement_digest`.
pub fn statement_digest(
    fiat_shamir_iv: *const [2]E,
    claims: *const AggregateClaims,
    claim: *const DeferredClaim,
) [2]E {
    var header: [statement_header]E = undefined;
    header[0..2].* = fiat_shamir_iv.*;
    header[2..4].* = claim_list_digest(aggregation.LeanXmssClaim, claims.lean_xmss);
    header[4..6].* = claim_list_digest(aggregation.LeanSphincsClaim, claims.lean_sphincs);
    const da_digest: keccak.Digest = .{ .bytes = verifier_da.digest(claims.da_commitment) };
    header[6..8].* = cells.hash_to_scalars(&da_digest);
    var hasher: cells.CellHasher = undefined;
    hasher.init();
    hasher.update(&header);
    hasher.update_words_padded(claim.point_slice(), claim.value);
    assert(claim.point_count > 0);
    assert(hasher.bytes >= 16 * statement_header + 24 * claim.cells_count());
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
    var claim_bytes_in: [claim_bytes]u8 = undefined;
    for (&claim_bytes_in, 0..) |*byte, i| byte.* = @truncate(i * 7 + 3);
    const claim: aggregation.LeanXmssClaim = .{
        .public_key = .from_bytes(claim_bytes_in[0..40]),
        .message = claim_bytes_in[40..80].*,
    };
    var hasher: cells.CellHasher = undefined;
    hasher.init();
    hasher.update(&lean_xmss_claim_cells(&claim));
    const by_cells = hasher.finalize();
    const by_bytes = claim_list_digest(aggregation.LeanXmssClaim, &.{claim});
    try std.testing.expect(by_cells[0].equal(by_bytes[0]));
    try std.testing.expect(by_cells[1].equal(by_bytes[1]));
}
