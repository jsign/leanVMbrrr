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

/// A non-codeword passes for at most `k - 1` values of `z`: the error numerator the grind is
/// for. Upstream: MEMBERSHIP_GRINDING_BITS.
const membership_grinding_bits = sponge_file.grinding_bits((1 << log_blob_symbols) - 1);

/// The nonces a search tries before it gives up. A nonce is valid with probability
/// `2^-membership_grinding_bits`, so none of this many being valid has probability below
/// `e^-1024`: upstream's search is unbounded, and this one ends where it does.
const membership_nonces_max = 1 << (membership_grinding_bits + 10);

comptime {
    assert(membership_grinding_bits == 10);
    assert(membership_grinding_bits < 64);
    assert(membership_nonces_max == 1 << 20);
}

/// `z`: the VM's transcript seeded with the label's hash as its IV and the root as its public
/// input, then ground with the smallest valid nonce, then squeezed once.
///
/// The nonce search is the grind: anyone trying roots for a bad `z` pays
/// `2^membership_grinding_bits` permutations a root, and so does the verifier, about that many
/// per blob root.
pub fn membership_challenge(root: *const [32]u8) E {
    var seeded: Sponge = undefined;
    seeded.init(.{
        .fiat_shamir_iv = keccak.keccak256(label),
        .public_input = .{ .bytes = root.* },
    });
    var challenge: ?E = null;
    for (0..membership_nonces_max) |nonce| {
        var ground = seeded;
        const proof_of_work = ground.absorb_nonce(.{ .c0 = nonce, .c1 = 0 });
        if (!sponge_file.grind_holds(proof_of_work, membership_grinding_bits)) continue;
        challenge = ground.sample();
        assert(ground.ground == null);
        break;
    }
    // A nonce exists, and the bound is far past where it is.
    assert(challenge != null);
    return challenge.?;
}

/// What the statement of an aggregate carries for its DA root: `H(root || z)`, `z` as its two
/// little-endian limbs and two zero words, or zeros without a root.
pub fn digest(root: ?*const [32]u8) [32]u8 {
    const present = root orelse return @splat(0);
    const z = membership_challenge(present);
    var image: [32]u8 = @splat(0);
    std.mem.writeInt(u64, image[0..8], z.c0, .little);
    std.mem.writeInt(u64, image[8..16], z.c1, .little);
    assert(E.from_bytes(image[0..16]).equal(z));
    assert(std.mem.allEqual(u8, image[16..], 0));
    return merkle.hash_pair(.{ .left = present, .right = &image }).bytes;
}

test "verifier: the membership challenge is ground with the smallest valid nonce" {
    const root = keccak.keccak256("a blob root").bytes;
    const z = membership_challenge(&root);

    // The search again, by hand: no nonce before the one that gives `z` passes the grind.
    var seeded: Sponge = undefined;
    seeded.init(.{ .fiat_shamir_iv = keccak.keccak256(label), .public_input = .{ .bytes = root } });
    var found: ?u64 = null;
    for (0..membership_nonces_max) |nonce| {
        var ground = seeded;
        const proof_of_work = ground.absorb_nonce(.{ .c0 = nonce, .c1 = 0 });
        if (proof_of_work & ((1 << membership_grinding_bits) - 1) != 0) continue;
        try std.testing.expect(ground.sample().equal(z));
        found = nonce;
        break;
    }
    try std.testing.expect(found != null);

    const other = keccak.keccak256("another blob root").bytes;
    try std.testing.expect(!membership_challenge(&other).equal(z));

    // The digest binds the root and the challenge, and is zero without a root.
    var preimage: [64]u8 = @splat(0);
    @memcpy(preimage[0..32], &root);
    std.mem.writeInt(u64, preimage[32..40], z.c0, .little);
    std.mem.writeInt(u64, preimage[40..48], z.c1, .little);
    try std.testing.expectEqualSlices(u8, &keccak.keccak256(&preimage).bytes, &digest(&root));
    try std.testing.expectEqualSlices(u8, &@as([32]u8, @splat(0)), &digest(null));
}
