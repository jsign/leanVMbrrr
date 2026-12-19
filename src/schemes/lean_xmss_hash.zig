//! The tweakable hash of leanXMSS, `Th(P, A, x) = Truncate_n(H(P | A | x))`, `H` being Keccak-256,
//! `A` FIPS 205's 22-byte compressed address at layer 0 and tree 0, and `x` the 20-byte values
//! concatenated: value `k` starts at byte `42 + n k`.
//!
//! Secrets are SHAKE256 of `P | A | S`, `S` the key's seed: one call per one-time key (type
//! `adrs_wots_prf`) and per surrogate node (type `adrs_surrogate`); key derivation uses
//! `adrs_keys`.
//!
//! Upstream: `crates/lean_xmss/src/hash.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const keccak = @import("../keccak.zig");
const xmss = @import("lean_xmss.zig");
const wots = @import("lean_xmss_wots.zig");
const assert = stdx.assert;
const Hasher = keccak.Hasher;

/// `n`: the length of a hash value and of a Merkle node, in bytes. Upstream: `N`.
pub const hash_bytes = 20;
pub const Digest = [hash_bytes]u8;

/// Upstream: `PUBLIC_PARAM_LEN`.
pub const public_param_bytes = hash_bytes;
pub const PublicParam = [public_param_bytes]u8;

/// Upstream: `ADRS_LEN`.
pub const adrs_bytes = keccak.adrs_len;
pub const Adrs = keccak.Adrs;

/// Bytes of `P | A`, where the values start. Upstream: `PREFIX_LEN`.
pub const prefix_bytes = public_param_bytes + adrs_bytes;

/// How many bytes in a key's seed. Upstream: `SECRET_KEY_LEN`.
pub const secret_key_bytes = 32;
/// The seed of a key, its whole secret. Upstream: `SecretKey`.
pub const SecretKey = [secret_key_bytes]u8;

/// The randomizer's secret. Upstream: `SkPrf`.
pub const sk_prf_bytes = 32;
pub const SkPrf = [sk_prf_bytes]u8;

/// The start of the key derivation's input, so no other scheme derives from the same bytes.
/// Upstream: `SEED_TAG`.
pub const seed_tag = "leanXMSS";

pub const adrs_chain = keccak.adrs_chain;
pub const adrs_wots_pk = keccak.adrs_wots_pk;
pub const adrs_tree = keccak.adrs_tree;
pub const adrs_wots_prf = keccak.adrs_wots_prf;
/// A pruned key's surrogate nodes: the specification's key, over every leaf, has none.
/// Upstream: `ADRS_SURROGATE`.
pub const adrs_surrogate: u8 = 8;
/// The public parameter and `SK.prf`. Upstream: `ADRS_KEYS`.
pub const adrs_keys = keccak.adrs_keys;

comptime {
    assert(hash_bytes == 20);
    assert(hash_bytes < keccak.digest_bytes);
    assert(prefix_bytes == 42);
    assert(seed_tag.len + 4 == 12);
    assert(public_param_bytes == 20);
    // A chain step and a Merkle node are one permutation.
    assert(blocks(hash_bytes) == 1);
    assert(blocks(2 * hash_bytes) == 1);
    assert(sk_prf_bytes + public_param_bytes + wots.frame.len + xmss.message_bytes + 4 == 116);
}

/// The fields of an XMSS address at layer 0 and tree 0.
pub const AdrsFields = struct {
    typ: u8,
    keypair: u32 = 0,
    word2: u32 = 0,
    word3: u32 = 0,
};

/// `keccak.adrs` at layer 0 and tree 0. Upstream: `adrs`.
pub fn adrs(fields: AdrsFields) Adrs {
    const out = keccak.adrs(.{
        .layer = 0,
        .tree = 0,
        .typ = fields.typ,
        .keypair = fields.keypair,
        .word2 = fields.word2,
        .word3 = fields.word3,
    });
    assert(out[9] == fields.typ);
    assert(out[0] == 0);
    return out;
}

/// Permutations Keccak-256 spends on `Th` of a `payload_bytes`-byte `x`. Upstream: `blocks`.
pub fn blocks(payload_bytes: u32) u32 {
    const result: u32 = @intCast(keccak.permutations(prefix_bytes + payload_bytes));
    assert(result >= 1);
    assert(result <= payload_bytes / keccak.rate_bytes + 2);
    return result;
}

/// `Truncate_n`: a hash value from a Keccak-256 output. Upstream: `keccak256::truncate`.
pub fn truncate(output: *const keccak.Digest) Digest {
    const result: Digest = output.bytes[0..hash_bytes].*;
    assert(result[0] == output.bytes[0]);
    assert(result[hash_bytes - 1] == output.bytes[hash_bytes - 1]);
    return result;
}

/// `Th(P, A, x) = Truncate_n(Keccak-256(P | A | x))`. Upstream: `th`, `th_digests`.
pub fn th(public_parameter: *const PublicParam, a: *const Adrs, payload: []const u8) Digest {
    var stream: Hasher = undefined;
    stream.init();
    stream.update(public_parameter);
    stream.update(a);
    assert(stream.offset == prefix_bytes);
    stream.update(payload);
    return truncate(&stream.finalize());
}

/// The public parameter and `SK.prf` derived from a key's seed and range.
pub const KeyValues = struct {
    public_param: PublicParam,
    sk_prf: SkPrf,
};

/// `P | SK.prf = SHAKE256("leanXMSS" | 0^4 | BE32(first) | BE32(last) | ADRSc(KEYS) | S)`.
/// Upstream: `key_values`.
pub fn key_values(seed: *const SecretKey, leaves: xmss.LeafRange) KeyValues {
    assert(leaves.valid());
    var prefix: [public_param_bytes]u8 = @splat(0);
    prefix[0..seed_tag.len].* = seed_tag.*;
    std.mem.writeInt(u32, prefix[12..16], leaves.first, .big);
    std.mem.writeInt(u32, prefix[16..20], leaves.last, .big);
    const keys_adrs = adrs(.{ .typ = adrs_keys });
    var out: [public_param_bytes + sk_prf_bytes]u8 = undefined;
    keccak.shake256(&.{ &prefix, &keys_adrs, seed }, &out);
    const values: KeyValues = .{
        .public_param = out[0..public_param_bytes].*,
        .sk_prf = out[public_param_bytes..].*,
    };
    std.crypto.secureZero(u8, &out);
    assert(prefix[0] == 'l');
    return values;
}

/// One SHAKE256 call on `P | A | S`, read to `out`. Upstream: `secrets`.
pub fn secrets(
    public_parameter: *const PublicParam,
    seed: *const SecretKey,
    a: *const Adrs,
    out: []Digest,
) void {
    assert(out.len >= 1);
    const bytes = std.mem.sliceAsBytes(out);
    assert(bytes.len == out.len * hash_bytes);
    keccak.shake256(&.{ public_parameter, a, seed }, bytes);
}

/// `PRF_msg`: the first randomizer of a signature of `message` at leaf index `e`,
/// `Trunc_n(Keccak-256(SK.prf | P | FRAME | M | BE32(e)))`. Upstream: `first_randomizer`.
pub fn first_randomizer(
    sk_prf: *const SkPrf,
    public_parameter: *const PublicParam,
    leaf_index: xmss.LeafIndex,
    message: *const xmss.Message,
) xmss.Randomizer {
    var index_be: [4]u8 = undefined;
    std.mem.writeInt(u32, &index_be, leaf_index, .big);
    var stream: Hasher = undefined;
    stream.init();
    stream.update(sk_prf);
    stream.update(public_parameter);
    stream.update(&wots.frame);
    stream.update(message);
    stream.update(&index_be);
    assert(stream.offset == 116);
    var state: keccak.State = undefined;
    stream.final_state(&state);
    keccak.keccak_f(&state);
    const result = truncate(&keccak.digest_of(&state));
    std.crypto.secureZero(u64, &stream.state);
    std.crypto.secureZero(u64, &state);
    return result;
}

// Upstream: `crates/lean_xmss/tests/lean_xmss/scheme.rs:163`, `hash_layout`.
test "xmss: the address layout and Th as the hash of P | A | x" {
    const a = adrs(.{
        .typ = 2,
        .keypair = 0x0102_0304,
        .word2 = 0x0506_0708,
        .word3 = 0x090a_0b0c,
    });
    const expected_adrs = [adrs_bytes]u8{
        0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
    };
    try std.testing.expectEqualSlices(u8, &expected_adrs, &a);

    var pp: PublicParam = undefined;
    for (&pp, 0..) |*byte, i| byte.* = @intCast(i + 1);
    const payload: Digest = @splat(9);
    var input: [prefix_bytes + hash_bytes]u8 = undefined;
    input[0..public_param_bytes].* = pp;
    input[public_param_bytes..][0..adrs_bytes].* = a;
    input[prefix_bytes..].* = payload;
    try std.testing.expectEqualSlices(
        u8,
        keccak.keccak256(&input).bytes[0..hash_bytes],
        &th(&pp, &a, &payload),
    );
}
