//! The address and the hash functions of FIPS 205, on Keccak-256.
//!
//! FIPS 205's SHAKE instances lay out `F`, `H`, `T_l` and `PRF` alike, as `PK.seed | ADRS | M`
//! truncated to `n` bytes, so here they are one function, `th`, `PRF` being `th` of `SK.seed`.
//!
//! Upstream: `crates/lean_sphincs/src/hash.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const keccak = @import("../keccak.zig");
const sphincs = @import("lean_sphincs.zig");
const assert = stdx.assert;
const Hasher = keccak.Hasher;

/// `n`: the security parameter, the length of every hash value, of `PK.seed` and of a node.
/// Upstream: `N`.
pub const hash_bytes = 16;
pub const Digest = [hash_bytes]u8;
pub const PkSeed = [hash_bytes]u8;

/// How many bytes in a secret key. Upstream: `SECRET_KEY_LEN`.
pub const secret_key_bytes = 32;
/// `SK.seed`, the only secret. Upstream: `SecretKey`.
pub const SecretKey = [secret_key_bytes]u8;

/// How many bytes in a message. Upstream: `MESSAGE_LEN`.
pub const message_bytes = 32;
pub const Message = [message_bytes]u8;

/// Hashed before `SK.seed`, so no other scheme derives from the same bytes. Upstream: `SEED_TAG`.
pub const seed_tag = "leanSPHINCS";

/// FIPS 205's address: 32 bytes, eight big-endian words. Upstream: `ADRS_LEN`.
pub const adrs_bytes = 32;
/// The bytes before a payload: `PK.seed | ADRS`. Upstream: `PREFIX_LEN`.
pub const prefix_bytes = hash_bytes + adrs_bytes;

/// The address types of FIPS 205 section 4.2, and WOTS+C's encoding, which FIPS 205 has none of.
/// Upstream: `WOTS_HASH` and the rest.
pub const AdrsType = enum(u32) {
    wots_hash = 0,
    wots_pk = 1,
    tree = 2,
    fors_tree = 3,
    fors_roots = 4,
    wots_prf = 5,
    fors_prf = 6,
    wots_enc = 7,
};

/// The three words after the type, whose meaning the type gives. Two names share each of the
/// last two words. Upstream: `with_key_pair`, `with_chain`, `with_tree_height`, `with_hash` and
/// `with_tree_index`.
pub const AdrsWord = enum {
    key_pair,
    chain,
    tree_height,
    hash,
    tree_index,

    fn offset(word: AdrsWord) u32 {
        const result: u32 = switch (word) {
            .key_pair => 20,
            .chain, .tree_height => 24,
            .hash, .tree_index => 28,
        };
        assert(result >= type_offset + 4);
        assert(result + 4 <= adrs_bytes);
        return result;
    }
};

const type_offset = 16;

/// `ADRS`: the layer address (bytes 0 to 4), the tree address (4 to 16), the type (16 to 20),
/// then three words whose meaning the type gives: the key pair address, the chain address or
/// tree height, and the hash address or tree index. Upstream: `Adrs`.
pub const Adrs = extern struct {
    bytes: [adrs_bytes]u8,

    /// The address of tree `tree` of hypertree layer `layer`, type `wots_hash`.
    /// Upstream: `Adrs::new`.
    pub fn init(layer: u32, tree: u64) Adrs {
        var result: Adrs = .{ .bytes = @splat(0) };
        std.mem.writeInt(u32, result.bytes[0..4], layer, .big);
        std.mem.writeInt(u64, result.bytes[8..16], tree, .big);
        assert(std.mem.readInt(u32, result.bytes[4..8], .big) == 0);
        assert(std.mem.readInt(u32, result.bytes[type_offset..][0..4], .big) == 0);
        return result;
    }

    /// `setTypeAndClear`: type `adrs_type`, the last three words zero. Upstream: `with_type`.
    pub fn with_type(adrs: *const Adrs, adrs_type: AdrsType) Adrs {
        var result = adrs.*;
        @memset(result.bytes[type_offset..], 0);
        std.mem.writeInt(u32, result.bytes[type_offset..][0..4], @backingInt(adrs_type), .big);
        assert(std.mem.eql(u8, result.bytes[0..type_offset], adrs.bytes[0..type_offset]));
        assert(result.bytes[adrs_bytes - 1] == 0);
        return result;
    }

    /// The same address with one of its last three words set.
    pub fn with(adrs: *const Adrs, word: AdrsWord, value: u32) Adrs {
        const offset = word.offset();
        var result = adrs.*;
        std.mem.writeInt(u32, result.bytes[offset..][0..4], value, .big);
        assert(std.mem.eql(u8, result.bytes[0..offset], adrs.bytes[0..offset]));
        assert(std.mem.eql(u8, result.bytes[offset + 4 ..], adrs.bytes[offset + 4 ..]));
        return result;
    }
};

comptime {
    assert(@sizeOf(Adrs) == adrs_bytes);
    assert(2 * hash_bytes == keccak.digest_bytes);
    assert(seed_tag.len < 256);
    assert(prefix_bytes == 48);
    // The type is the fifth of the eight words, and the encoding's is the last type.
    assert(type_offset == 4 * 4);
    assert(std.meta.tags(AdrsType).len == @backingInt(AdrsType.wots_enc) + 1);
}

/// Starts a hasher that has absorbed `PK.seed | ADRS`. Upstream: `hasher`.
pub fn hasher(target: *Hasher, pk_seed: *const PkSeed, adrs: *const Adrs) void {
    target.init();
    target.update(pk_seed);
    target.update(&adrs.bytes);
    assert(target.offset == prefix_bytes);
}

/// `Trunc_n`: a hash value from a Keccak-256 output. Upstream: `keccak256::truncate`.
pub fn truncate(output: *const keccak.Digest) Digest {
    const result: Digest = output.bytes[0..hash_bytes].*;
    assert(result[0] == output.bytes[0]);
    assert(result[hash_bytes - 1] == output.bytes[hash_bytes - 1]);
    return result;
}

/// `F`, `H` and `T_l`: `Trunc_n(H(PK.seed | ADRS | M))`. A node, a one-time key or a FORS key is
/// `th` over its values, one after the other. Upstream: `th`, `th_digests`.
pub fn th(pk_seed: *const PkSeed, adrs: *const Adrs, payload: []const u8) Digest {
    var stream: Hasher = undefined;
    hasher(&stream, pk_seed, adrs);
    stream.update(payload);
    return truncate(&stream.finalize());
}

/// `PRF(PK.seed, SK.seed, ADRS)`. Upstream: `prf`.
pub fn prf(pk_seed: *const PkSeed, sk_seed: *const SecretKey, adrs: *const Adrs) Digest {
    return th(pk_seed, adrs, sk_seed);
}

/// The context string `PRF_msg` frames the message under: the scheme's tag. It separates the
/// randomizer's hash from every other call, and binds no signature, since verification never
/// computes `PRF_msg`. Upstream: `CONTEXT`.
pub const context = seed_tag;
/// The length of `M'`. Upstream: `FRAMED_LEN`.
const framed_bytes = 2 + context.len + message_bytes;

/// `M' = 0x00 | len(ctx) | ctx | M`, pure SLH-DSA's framing (FIPS 205 Algorithms 22 and 24),
/// which `PRF_msg` hashes. Upstream: `framed`.
fn framed(message: *const Message) [framed_bytes]u8 {
    var result: [framed_bytes]u8 = undefined;
    result[0] = 0;
    result[1] = context.len;
    result[2..][0..context.len].* = context.*;
    result[2 + context.len ..].* = message.*;
    assert(result[2] == context[0]);
    assert(result[framed_bytes - 1] == message[message_bytes - 1]);
    return result;
}

/// What `PRF_msg` hashes.
pub const PrfMsg = struct {
    sk_prf: *const [keccak.digest_bytes]u8,
    opt_rand: *const [hash_bytes]u8,
    message: *const Message,
};

/// `PRF_msg(SK.prf, opt_rand, M') = Trunc_n(H(SK.prf | opt_rand | M'))`. Upstream: `prf_msg`.
pub fn prf_msg(inputs: PrfMsg) Digest {
    var stream: Hasher = undefined;
    stream.init();
    stream.update(inputs.sk_prf);
    stream.update(inputs.opt_rand);
    stream.update(&framed(inputs.message));
    assert(stream.offset == keccak.digest_bytes + hash_bytes + framed_bytes);
    return truncate(&stream.finalize());
}

/// `H_msg(R, PK.seed, PK.root, M)` in counter mode: the calls `H(Z | BE_32(i))`,
/// `Z = R | PK.seed | PK.root | M`, one block each, whole, of which the first `digest_bytes` are
/// `H_msg`. Unlike `PRF_msg`, it takes the 32-byte message unframed, so the message stays on
/// 16-byte boundaries. Upstream: `h_msg`.
pub fn h_msg(
    randomizer: *const Digest,
    public_key: *const sphincs.PublicKey,
    message: *const Message,
    target: *[keccak.digest_bytes * sphincs.digest_calls]u8,
) void {
    var prefix: Hasher = undefined;
    prefix.init();
    prefix.update(randomizer);
    prefix.update(&public_key.pk_seed);
    prefix.update(&public_key.root);
    prefix.update(message);
    assert(prefix.offset == 3 * hash_bytes + message_bytes);
    assert(prefix.offset + 4 < keccak.rate_bytes);
    for (0..sphincs.digest_calls) |call| {
        var stream = prefix;
        var counter: [4]u8 = undefined;
        std.mem.writeInt(u32, &counter, @intCast(call), .big);
        stream.update(&counter);
        target[call * keccak.digest_bytes ..][0..keccak.digest_bytes].* = stream.finalize().bytes;
    }
    // The counter separates the calls.
    assert(!std.mem.eql(u8, target[0..keccak.digest_bytes], target[keccak.digest_bytes..][0..32]));
}

// Upstream: `crates/lean_sphincs/src/hash.rs:147`, `address_layout`.
test "sphincs: the address layout" {
    const adrs = Adrs.init(2, 0x0102_0304_0506)
        .with_type(.fors_tree)
        .with(.key_pair, 0x0708_090a)
        .with(.tree_height, 0x0b0c_0d0e)
        .with(.tree_index, 0x0f10_1112);
    const expected = [adrs_bytes]u8{
        0,  0,  0,  2,
        0,  0,  0,  0,
        0,  0,  1,  2,
        3,  4,  5,  6,
        0,  0,  0,  3,
        7,  8,  9,  10,
        11, 12, 13, 14,
        15, 16, 17, 18,
    };
    try std.testing.expectEqualSlices(u8, &expected, &adrs.bytes);
    const cleared = adrs.with_type(.wots_pk);
    try std.testing.expectEqualSlices(u8, &@as([12]u8, @splat(0)), cleared.bytes[20..]);
    try std.testing.expectEqualSlices(u8, expected[0..16], cleared.bytes[0..16]);
    try std.testing.expectEqual(1, cleared.bytes[19]);

    // The chain address and the tree height are one word, as are the hash address and the tree
    // index.
    const chain = adrs.with(.chain, 0x0b0c_0d0e).with(.hash, 0x0f10_1112);
    try std.testing.expectEqualSlices(u8, &adrs.bytes, &chain.bytes);
}
