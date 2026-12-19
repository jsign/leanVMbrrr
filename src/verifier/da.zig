//! LeanDA's membership challenge, which the statement of an aggregate binds with its root.
//!
//! A blob row is a codeword iff it is orthogonal to `L(X) = prod_j (1 + z^(2^j) * Vhat_j(X))`,
//! `Vhat_j` the normalized subspace polynomial of degree `2^j`. The guest builds `L` from `z`; the
//! verifier derives `z` from the root here, outside the SNARK.
//!
//! Upstream: `crates/verifier/src/da.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const sponge_file = @import("../sponge.zig");
const merkle = @import("merkle.zig");
const assert = stdx.assert;
const E = field.E;
const Sponge = sponge_file.Sponge;

const label = "leanDA/rs-membership/v1";

/// `log2(k)`, `k` the blob's symbols. Upstream: LOG_BLOB_SYMBOLS.
pub const log_blob_symbols = 13;

/// `z`: the VM's transcript seeded with the label's hash as its IV and the root as its public
/// input, squeezed once. A non-codeword passes for at most `k - 1` values of `z`, out of `2^192`.
pub fn membership_challenge(root: *const [32]u8) E {
    var sponge: Sponge = undefined;
    sponge.init(.{
        .fiat_shamir_iv = keccak.keccak256(label),
        .public_input = .{ .bytes = root.* },
    });
    const z = sponge.sample();
    assert(sponge.pending_count == 0);
    assert(sponge.ground == null);
    return z;
}

/// What the statement of an aggregate carries for its DA root: `H(root || z)`, `z` as its three
/// little-endian limbs and 8 zero bytes, or zeros without a root.
pub fn digest(root: ?*const [32]u8) [32]u8 {
    const present = root orelse return @splat(0);
    const z = membership_challenge(present);
    var image: [32]u8 = @splat(0);
    std.mem.writeInt(u64, image[0..8], z.c0, .little);
    std.mem.writeInt(u64, image[8..16], z.c1, .little);
    std.mem.writeInt(u64, image[16..24], z.c2, .little);
    assert(E.from_bytes(image[0..24]).equal(z));
    assert(std.mem.allEqual(u8, image[24..], 0));
    return merkle.hash_pair(.{ .left = present, .right = &image }).bytes;
}

test "verifier: the membership challenge is squeezed from the seeded sponge" {
    const root = keccak.keccak256("a blob root").bytes;
    const z = membership_challenge(&root);

    var sponge: Sponge = undefined;
    sponge.init(.{ .fiat_shamir_iv = keccak.keccak256(label), .public_input = .{ .bytes = root } });
    try std.testing.expect(sponge.sample().equal(z));

    const other = keccak.keccak256("another blob root").bytes;
    try std.testing.expect(!membership_challenge(&other).equal(z));

    var preimage: [64]u8 = @splat(0);
    @memcpy(preimage[0..32], &root);
    std.mem.writeInt(u64, preimage[32..40], z.c0, .little);
    std.mem.writeInt(u64, preimage[40..48], z.c1, .little);
    std.mem.writeInt(u64, preimage[48..56], z.c2, .little);
    try std.testing.expectEqualSlices(u8, &keccak.keccak256(&preimage).bytes, &digest(&root));
    try std.testing.expectEqualSlices(u8, &@as([32]u8, @splat(0)), &digest(null));
}
