//! The address and the hash functions of leanSPHINCS, on Keccak-256 and SHAKE256.
//!
//! `F`, `H` and `T_l` are one function, `th`: `Th(P, A, x) = Trunc_n(Keccak-256(P | A | x))`,
//! `n = 20`, `P = PK.seed`, `A` FIPS 205's 22-byte compressed address and `x` the values
//! concatenated: value `k` starts at byte `42 + n k`.
//!
//! Secrets are SHAKE256 of `P | A | SK.seed`.
//!
//! Upstream: `crates/lean_sphincs/src/hash.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const keccak = @import("../keccak.zig");
const sphincs = @import("lean_sphincs.zig");
const assert = stdx.assert;
const Hasher = keccak.Hasher;

/// `n`: the security parameter, length of every hash value, `PK.seed` and node. Upstream: `N`.
pub const hash_bytes = 20;
pub const Digest = [hash_bytes]u8;
pub const PkSeed = [hash_bytes]u8;

/// How many bytes in a secret key. Upstream: `SECRET_KEY_LEN`.
pub const secret_key_bytes = 32;
/// `SK.seed`, a key's only secret. Upstream: `SecretKey`.
pub const SecretKey = [secret_key_bytes]u8;

/// How many bytes in a message. Upstream: `MESSAGE_LEN`.
pub const message_bytes = 40;
pub const Message = [message_bytes]u8;

/// Start of the key derivation's input, so no other scheme derives from the same bytes.
/// Upstream: `SEED_TAG`.
pub const seed_tag = "leanSPHINCS";

/// FIPS 205's compressed address: 22 bytes. Upstream: `ADRS_LEN`.
pub const adrs_bytes = keccak.adrs_len;
pub const Adrs = keccak.Adrs;

/// Bytes of `P | A`, where the values start. Upstream: `PREFIX_LEN`.
pub const prefix_bytes = hash_bytes + adrs_bytes;

pub const adrs_chain = keccak.adrs_chain;
pub const adrs_wots_pk = keccak.adrs_wots_pk;
pub const adrs_tree = keccak.adrs_tree;
pub const adrs_fors_tree: u8 = 3;
pub const adrs_fors_roots: u8 = 4;
pub const adrs_wots_prf = keccak.adrs_wots_prf;
pub const adrs_fors_prf: u8 = 6;
pub const adrs_encoding: u8 = 7;
/// Nodes of the top tree above the subtree a key keeps. Upstream: `ADRS_SURROGATE`.
pub const adrs_surrogate: u8 = 8;
/// `PK.seed` and `SK.prf` from `SK.seed`. Upstream: `ADRS_KEYS`.
pub const adrs_keys = keccak.adrs_keys;

/// The key derivation's first `n` bytes: the scheme's name, zeros, then `kept_height`.
/// Upstream: `KEYS_PREFIX`.
pub const keys_prefix: [hash_bytes]u8 = blk: {
    var out: [hash_bytes]u8 = @splat(0);
    @memcpy(out[0..seed_tag.len], seed_tag);
    out[hash_bytes - 1] = sphincs.kept_height;
    break :blk out;
};

/// The signed context: the parameter set. Upstream: `CONTEXT`.
pub const context: *const [18]u8 = "leanSPHINCS:160-v1";
/// FIPS 205's pure framing, `0 | len(CONTEXT) | CONTEXT`. Upstream: `FRAME`.
pub const frame = keccak.frame(context);

/// Bytes of the message digest's input `X = R | P | root | FRAME | M`.
/// Upstream: `DIGEST_INPUT_LEN`.
pub const digest_input_bytes = 3 * hash_bytes + frame.len + message_bytes;

comptime {
    assert(hash_bytes == 20);
    assert(adrs_bytes == 22);
    assert(prefix_bytes == 42);
    assert(digest_input_bytes == 120);
    assert(digest_input_bytes < keccak.rate_bytes);
    assert(seed_tag.len < hash_bytes - 1);
    assert(32 + hash_bytes + frame.len + message_bytes == 112);
}

/// `Trunc_n`: a hash value from a Keccak-256 output. Upstream: `keccak256::truncate`.
pub fn truncate(output: *const keccak.Digest) Digest {
    const result: Digest = output.bytes[0..hash_bytes].*;
    assert(result[0] == output.bytes[0]);
    assert(result[hash_bytes - 1] == output.bytes[hash_bytes - 1]);
    return result;
}

/// `Th(P, A, x) = Trunc_n(Keccak-256(P | A | x))`. Upstream: `th`, `th_digests`.
pub fn th(pk_seed: *const PkSeed, a: *const Adrs, payload: []const u8) Digest {
    var stream: Hasher = undefined;
    stream.init();
    stream.update(pk_seed);
    stream.update(a);
    assert(stream.offset == prefix_bytes);
    stream.update(payload);
    return truncate(&stream.finalize());
}

/// One SHAKE256 call on `P | A | SK.seed`, read to `out`. Upstream: `secrets`.
pub fn secrets(
    pk_seed: *const PkSeed,
    sk_seed: *const SecretKey,
    a: *const Adrs,
    out: []Digest,
) void {
    assert(out.len >= 1);
    const bytes = std.mem.sliceAsBytes(out);
    assert(bytes.len == out.len * hash_bytes);
    keccak.shake256(&.{ pk_seed, a, sk_seed }, bytes);
}

/// What `PRF_msg` hashes.
pub const PrfMsg = struct {
    sk_prf: *const [keccak.digest_bytes]u8,
    opt_rand: *const PkSeed,
    message: *const Message,
};

/// `PRF_msg(SK.prf, opt_rand, M) = Trunc_n(Keccak-256(SK.prf | opt_rand | FRAME | M))`, 112 bytes.
/// Upstream: `prf_msg`.
pub fn prf_msg(inputs: PrfMsg) Digest {
    var stream: Hasher = undefined;
    stream.init();
    stream.update(inputs.sk_prf);
    stream.update(inputs.opt_rand);
    stream.update(&frame);
    stream.update(inputs.message);
    assert(stream.offset == 112);
    var state: keccak.State = undefined;
    stream.final_state(&state);
    keccak.keccak_f(&state);
    const result = truncate(&keccak.digest_of(&state));
    std.crypto.secureZero(u64, &stream.state);
    std.crypto.secureZero(u64, &state);
    return result;
}

/// The message digest's input `X = R | P | root | FRAME | M`. Upstream: `digest_input`.
pub fn digest_input(
    randomizer: *const Digest,
    public_key: *const sphincs.PublicKey,
    message: *const Message,
) [digest_input_bytes]u8 {
    var out: [digest_input_bytes]u8 = undefined;
    var at: u32 = 0;
    const parts = [_][]const u8{
        randomizer,
        &public_key.pk_seed,
        &public_key.root,
        &frame,
        message,
    };
    for (parts) |part| {
        @memcpy(out[at..][0..part.len], part);
        at += @intCast(part.len);
    }
    assert(at == digest_input_bytes);
    assert(out[0] == randomizer[0]);
    return out;
}

/// `H_msg`: `Keccak-256(X)`, all 32 bytes. Upstream: `message_digest`.
pub fn message_digest(
    randomizer: *const Digest,
    public_key: *const sphincs.PublicKey,
    message: *const Message,
) keccak.Digest {
    const input = digest_input(randomizer, public_key, message);
    assert(input.len == digest_input_bytes);
    return keccak.keccak256(&input);
}

test "sphincs: compressed address layout" {
    const a = keccak.adrs(.{
        .layer = 2,
        .tree = 0x0102_0304_0506,
        .typ = adrs_fors_tree,
        .keypair = 0x0708_090a,
        .word2 = 0x0b0c_0d0e,
        .word3 = 0x0f10_1112,
    });
    const expected = [adrs_bytes]u8{
        2,
        0,
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        3,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        17,
        18,
    };
    try std.testing.expectEqualSlices(u8, &expected, &a);
}
