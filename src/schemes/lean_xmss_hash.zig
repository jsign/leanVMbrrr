//! The tweakable hash of leanXMSS, `Th(P, A, M) = Truncate_n(H(P | A | M))`, `H` being Keccak-256,
//! with its address and the seeds.
//!
//! The public parameter and the address are 16 bytes each, as every value hashed after them is,
//! so a prover whose cells are 16 bytes never cuts a value in two: a chain step and a Merkle node
//! are one permutation. A chain step's address leaves out the chain index, which follows the value
//! instead, so the chains of a key share their step addresses.
//!
//! The two layers share one public parameter, so the address separates them: the top layer sets
//! `top_flag` in `hi`. A bottom address's `lo` is the leaf index, or a node's index
//! `leaf_index >> level`, which also separates the bottom trees. A top address's is the top
//! tree's own.
//!
//! Upstream: `crates/lean_xmss/src/hash.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const keccak = @import("../keccak.zig");
const assert = stdx.assert;
const Hasher = keccak.Hasher;

/// `n`: the length of a hash value and of a Merkle node, in bytes. Upstream: `N`.
pub const hash_bytes = 16;
pub const Digest = [hash_bytes]u8;

/// Upstream: `PUBLIC_PARAM_LEN`.
pub const public_param_bytes = 16;
pub const PublicParam = [public_param_bytes]u8;

/// Upstream: `ADDRESS_LEN`.
pub const address_bytes = 16;

/// How many bytes in a key's seed. Upstream: `SECRET_KEY_LEN`.
pub const secret_key_bytes = 32;
/// The seed of a key, its whole secret. Upstream: `SecretKey`.
pub const SecretKey = [secret_key_bytes]u8;

/// Hashed before the seed, so no other scheme derives from the same bytes. Upstream: `SEED_TAG`.
pub const seed_tag = "leanXMSS";

/// The hash types: the low five bits of the address's byte 7. Upstream: `TWEAK_PRF` and the rest.
pub const TweakType = enum(u8) {
    prf = 0,
    chain = 1,
    leaf = 2,
    node = 3,
    parameter = 5,
    randomizer = 7,
    message = 12,
};

/// The top layer's flag in `hi`. Upstream: `TOP`.
pub const top_flag: u32 = 1 << 23;

const hi_max: u32 = 1 << 24;
const step_max: u8 = 8;

comptime {
    assert(hash_bytes <= keccak.digest_bytes);
    assert(2 * hash_bytes == keccak.digest_bytes);
    assert(top_flag < hi_max);
    for (std.meta.tags(TweakType)) |tweak_type| assert(@backingInt(tweak_type) < 32);
    // A chain step and a Merkle node are one permutation.
    assert(blocks(2 * hash_bytes) == 1);
}

/// The address of a hash call: its type, a chain step, its layer, and two fields, `field` and
/// `lo`. Upstream: `Tweak`, built by `tweak` and `Tweak::step`, whose `hi` is
/// `layer_hi(layer, field)`.
pub const Tweak = struct {
    type: TweakType,
    step: u8 = 0,
    /// 0 the bottom, 1 the top.
    layer: u32,
    field: u32 = 0,
    lo: u32,

    /// The address's `hi`: the field, with the top layer's flag. Upstream: `layer_hi`.
    fn hi(tweak: Tweak) u32 {
        assert(tweak.layer <= 1);
        assert(tweak.field < top_flag);
        return tweak.field | tweak.layer * top_flag;
    }
};

/// The 16 bytes that follow `P` in a hash input: `[lo:4 | hi:3 | type + 32 step:1 | zero:8]`,
/// the fields little endian. Upstream: `address`.
pub fn address(tweak: Tweak) [address_bytes]u8 {
    const tweak_hi = tweak.hi();
    assert(tweak_hi < hi_max);
    assert(tweak.step < step_max);
    var result: [address_bytes]u8 = @splat(0);
    std.mem.writeInt(u32, result[0..4], tweak.lo, .little);
    std.mem.writeInt(u24, result[4..7], @intCast(tweak_hi), .little);
    result[7] = @backingInt(tweak.type) | tweak.step << 5;
    assert(result[7] & 31 == @backingInt(tweak.type));
    return result;
}

/// Permutations the hash spends on an input whose payload is `payload_bytes` long: one per
/// 136-byte block, the last holding the padding. Upstream: `blocks`.
pub fn blocks(payload_bytes: u32) u32 {
    const result = (public_param_bytes + address_bytes + payload_bytes) / keccak.rate_bytes + 1;
    assert(result >= 1);
    assert(result <= payload_bytes / keccak.rate_bytes + 2);
    return result;
}

/// Starts a hasher that has absorbed `P | A`. Upstream: `hasher`.
pub fn hasher(target: *Hasher, public_parameter: *const PublicParam, tweak: Tweak) void {
    target.init();
    target.update(public_parameter);
    target.update(&address(tweak));
    assert(target.offset == public_param_bytes + address_bytes);
}

/// `Truncate_n`: a hash value from a Keccak-256 output. Upstream: `keccak256::truncate`.
pub fn truncate(output: *const keccak.Digest) Digest {
    const result: Digest = output.bytes[0..hash_bytes].*;
    assert(result[0] == output.bytes[0]);
    assert(result[hash_bytes - 1] == output.bytes[hash_bytes - 1]);
    return result;
}

/// `Th` over a byte payload. A Merkle node or a leaf is `Th` over its digests, one after the
/// other. Upstream: `th`, `th_digests`.
pub fn th(public_parameter: *const PublicParam, tweak: Tweak, payload: []const u8) Digest {
    var stream: Hasher = undefined;
    hasher(&stream, public_parameter, tweak);
    stream.update(payload);
    return truncate(&stream.finalize());
}

/// The seed the scheme derives every secret from, `scheme_seed` of a key's seed: a type of its
/// own, so that a key's seed cannot stand in for it. Upstream: `SchemeSeed`.
pub const SchemeSeed = struct {
    bytes: [keccak.digest_bytes]u8,
};

/// Two secrets for one hash: the two halves of the untruncated hash of the seed.
/// Upstream: `th_pair`.
pub fn th_pair(
    public_parameter: *const PublicParam,
    tweak: Tweak,
    seed: *const SchemeSeed,
) [2]Digest {
    assert(tweak.type == .prf);
    var stream: Hasher = undefined;
    hasher(&stream, public_parameter, tweak);
    stream.update(&seed.bytes);
    const output = stream.finalize();
    const result: [2]Digest = .{ output.bytes[0..hash_bytes].*, output.bytes[hash_bytes..].* };
    assert(result[0][0] == output.bytes[0]);
    assert(result[1][0] == output.bytes[hash_bytes]);
    return result;
}

/// The seed the scheme derives from: the hash of `seed_tag` then the key's seed.
/// Upstream: `scheme_seed`.
pub fn scheme_seed(key_seed: *const SecretKey) SchemeSeed {
    var stream: Hasher = undefined;
    stream.init();
    stream.update(seed_tag);
    stream.update(key_seed);
    assert(stream.offset == seed_tag.len + secret_key_bytes);
    return .{ .bytes = stream.finalize().bytes };
}

/// The public parameter, derived from the scheme's seed under `P = 0`. Upstream: `public_param`.
pub fn public_param(seed: *const SchemeSeed) PublicParam {
    const zero: PublicParam = @splat(0);
    return th(&zero, .{ .type = .parameter, .layer = 0, .lo = 0 }, &seed.bytes);
}

// Upstream: `crates/lean_xmss/tests/lean_xmss/scheme.rs:96`, `address_layout`.
test "xmss: the address layout, and Th as the hash of P | A | M" {
    // Upstream's `tweak(TWEAK_NODE, layer_hi(1, 0x12), 0x89abcdef).step(5)`.
    const tweak: Tweak = .{ .type = .node, .layer = 1, .field = 0x12, .lo = 0x89abcdef, .step = 5 };
    const bytes = address(tweak);
    try std.testing.expectEqualSlices(
        u8,
        &.{ 0xef, 0xcd, 0xab, 0x89, 0x12, 0x00, 0x80, 0xa3 },
        bytes[0..8],
    );
    try std.testing.expectEqualSlices(u8, &@as([8]u8, @splat(0)), bytes[8..]);

    var public_parameter: PublicParam = undefined;
    for (&public_parameter, 0..) |*byte, i| byte.* = @intCast(i + 1);
    const payload: Digest = @splat(9);
    var input: [public_param_bytes + address_bytes + hash_bytes]u8 = undefined;
    input[0..public_param_bytes].* = public_parameter;
    input[public_param_bytes..][0..address_bytes].* = bytes;
    input[public_param_bytes + address_bytes ..].* = payload;
    try std.testing.expectEqualSlices(
        u8,
        keccak.keccak256(&input).bytes[0..hash_bytes],
        &th(&public_parameter, tweak, &payload),
    );
}
