//! The one-time signature of leanSPHINCS: `chains` hash chains of `chain_length - 1` steps, and
//! the target-sum code that replaces the Winternitz checksum (WOTS+C), hashed as FIPS 205's WOTS+
//! is (section 5).
//!
//! A codeword is `chains` chunks summing to `target_sum`. Two distinct words of equal sum cannot
//! be ordered componentwise, so revealing chain position `x_i` on every chain gives a forger
//! nothing: any other codeword needs a position below one of the revealed ones, a preimage of a
//! chain step. The price is that most messages do not encode into the code at all, hence the
//! counter the signer searches for and the signature carries.
//!
//! Upstream: `crates/lean_sphincs/src/wots.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const keccak = @import("../keccak.zig");
const hash = @import("lean_sphincs_hash.zig");
const sphincs = @import("lean_sphincs.zig");
const assert = stdx.assert;
const Hasher = keccak.Hasher;
const Adrs = hash.Adrs;
const Digest = hash.Digest;
const PkSeed = hash.PkSeed;
const ExpandedKey = sphincs.ExpandedKey;

const chains = sphincs.chains;
const chain_length = sphincs.chain_length;
const digit_bits = sphincs.digit_bits;
const hash_bytes = hash.hash_bytes;

comptime {
    // The chunks of a codeword are the whole digest.
    assert(digit_bits * chains == 8 * hash_bytes);
    assert(sphincs.target_sum < chains * (chain_length - 1));
    assert(sphincs.encoding_attempts_max == 1 << 32);
    // An encoding is one permutation: `PK.seed | ADRS | M | counter` fits a block.
    assert(hash.prefix_bytes + hash_bytes + sphincs.counter_bytes < keccak.rate_bytes);
}

/// A one-time key of the hypertree: its layer, counted from the bottom, its tree on that layer,
/// and its leaf in that tree. Upstream: `OtsKey`.
pub const OtsKey = struct {
    layer: u32,
    tree: u64,
    leaf: u32,

    /// The key of `layer` on the way from bottom leaf `index` up: the bits below the layer
    /// dropped, the rest split into a tree and a leaf. Upstream: `OtsKey::of_index`.
    pub fn of_index(layer: u32, index: u64) OtsKey {
        assert(layer < sphincs.layers);
        assert(index < 1 << sphincs.height_total);
        var bits_below: u32 = 0;
        for (sphincs.layer_heights[0..layer]) |height| bits_below += height;
        assert(bits_below < sphincs.height_total);
        const height = sphincs.layer_heights[layer];
        const rest = index >> @intCast(bits_below);
        const leaf: u32 = @intCast(rest & ((@as(u64, 1) << @intCast(height)) - 1));
        const result: OtsKey = .{ .layer = layer, .tree = rest >> @intCast(height), .leaf = leaf };
        // The top layer has one tree.
        if (layer == sphincs.layers - 1) assert(result.tree == 0);
        return result;
    }

    /// The address of the key's tree, type `wots_hash`. Upstream: `OtsKey::tree_adrs`.
    pub fn tree_adrs(key: OtsKey) Adrs {
        assert(key.layer < sphincs.layers);
        assert(key.leaf < @as(u32, 1) << @intCast(sphincs.layer_heights[key.layer]));
        return Adrs.init(key.layer, key.tree);
    }

    /// The key's address of type `adrs_type`: its tree's, with its leaf as the key pair.
    /// Upstream: `OtsKey::adrs`.
    pub fn adrs(key: OtsKey, adrs_type: hash.AdrsType) Adrs {
        return key.tree_adrs().with_type(adrs_type).with(.key_pair, key.leaf);
    }
};

/// The starts of the chains of a one-time key, one `PRF` each. Upstream: `wots_secrets`.
fn wots_secrets(secret_key: *const ExpandedKey, key: OtsKey, secrets: *[chains]Digest) void {
    assert(key.layer < sphincs.layers);
    const adrs = key.adrs(.wots_prf);
    for (secrets, 0..) |*secret, i| {
        const chain_adrs = adrs.with(.chain, @intCast(i));
        secret.* = hash.prf(&secret_key.pk_seed, &secret_key.sk_seed, &chain_adrs);
    }
}

/// Where a walk on a chain starts and how far it goes.
pub const ChainWalk = struct {
    /// The chain. Upstream: `i`.
    chain: u32,
    start: u32,
    steps: u32,
};

/// `chain`: `walk.steps` steps of chain `walk.chain` from position `walk.start`. A step's hash
/// address is the position it leaves. Upstream: `chain`.
fn chain(pk_seed: *const PkSeed, key: OtsKey, walk: ChainWalk, value: Digest) Digest {
    assert(walk.chain < chains);
    assert(walk.start + walk.steps < chain_length);
    const adrs = key.adrs(.wots_hash).with(.chain, walk.chain);
    var current = value;
    for (walk.start..walk.start + walk.steps) |from| {
        const step_adrs = adrs.with(.hash, @intCast(from));
        const next = hash.th(pk_seed, &step_adrs, &current);
        current = next;
    }
    return current;
}

/// The Merkle leaf of a one-time key, its public key: `T_v` over its chain ends.
/// Upstream: `wots_leaf_hash`.
fn wots_leaf_hash(pk_seed: *const PkSeed, key: OtsKey, ends: *const [chains]Digest) Digest {
    assert(key.layer < sphincs.layers);
    const adrs = key.adrs(.wots_pk);
    const payload = std.mem.sliceAsBytes(ends);
    assert(payload.len == chains * hash_bytes);
    return hash.th(pk_seed, &adrs, payload);
}

/// Starts the hash of `Enc(K, M, c)` before its counter: `PK.seed | ADRS_enc(K) | M`.
/// Upstream: `encoder`.
fn encoder(target: *Hasher, pk_seed: *const PkSeed, key: OtsKey, message: Digest) void {
    const adrs = key.adrs(.wots_enc);
    hash.hasher(target, pk_seed, &adrs);
    target.update(&message);
    assert(target.offset == hash.prefix_bytes + hash_bytes);
}

/// `Enc(K, M, c)`: `Trunc_n(H(PK.seed | ADRS_enc(K) | M | BE_32(c)))` as a codeword, or null if
/// this counter's digest is not one. Upstream: `encode`.
fn encode(encoding: *const Hasher, counter: u32) ?[chains]u8 {
    assert(encoding.offset == hash.prefix_bytes + hash_bytes);
    var stream = encoding.*;
    var counter_bytes: [sphincs.counter_bytes]u8 = undefined;
    std.mem.writeInt(u32, &counter_bytes, counter, .big);
    stream.update(&counter_bytes);
    return codeword(&hash.truncate(&stream.finalize()));
}

/// `base_2b(D, w, v)` (FIPS 205 Algorithm 4): the digest as `chains` chunks of `digit_bits` bits,
/// most significant first, a codeword if they sum to `target_sum`. Upstream: `codeword`.
fn codeword(digest: *const Digest) ?[chains]u8 {
    const value = std.mem.readInt(u128, digest, .big);
    var result: [chains]u8 = undefined;
    var sum: u32 = 0;
    for (&result, 0..) |*chunk, i| {
        const shift = digit_bits * (chains - 1 - i);
        chunk.* = @intCast((value >> @intCast(shift)) & (chain_length - 1));
        sum += chunk.*;
    }
    assert(sum <= chains * (chain_length - 1));
    assert(result[chains - 1] == digest[hash_bytes - 1] & (chain_length - 1));
    if (sum != sphincs.target_sum) return null;
    return result;
}

/// The least counter below `encoding_attempts_max` whose encoding is a codeword, with that
/// codeword. Upstream: the search in `wots_sign`.
fn least_counter(encoding: *const Hasher, digits: *[chains]u8) ?u32 {
    assert(encoding.offset == hash.prefix_bytes + hash_bytes);
    var counter: u64 = 0;
    while (counter < sphincs.encoding_attempts_max) : (counter += 1) {
        if (encode(encoding, @intCast(counter))) |found| {
            digits.* = found;
            return @intCast(counter);
        }
    }
    assert(counter == sphincs.encoding_attempts_max);
    return null;
}

/// `Wots.sign`: the least admissible counter, and the chain value each chunk opens.
/// Deterministic in its inputs, which is what keeps one key to one codeword per message: a
/// resumed or randomized search would leak two incomparable codewords.
///
/// Upstream's `wots_sign` returns `None` when every counter misses a codeword, with probability
/// below `2^-378193`, and its caller panics on it. Here that is the assertion.
pub fn wots_sign(
    secret_key: *const ExpandedKey,
    key: OtsKey,
    message: Digest,
    signature: *sphincs.LayerSignature,
) void {
    const pk_seed = &secret_key.pk_seed;
    var encoding: Hasher = undefined;
    encoder(&encoding, pk_seed, key, message);
    var digits: [chains]u8 = undefined;
    const counter = least_counter(&encoding, &digits);
    assert(counter != null);
    signature.counter = counter.?;

    wots_secrets(secret_key, key, &signature.wots);
    for (&signature.wots, digits, 0..) |*value, digit, i| {
        assert(digit < chain_length);
        const walk: ChainWalk = .{ .chain = @intCast(i), .start = 0, .steps = digit };
        const opened = chain(pk_seed, key, walk, value.*);
        value.* = opened;
    }
}

/// `Wots.leaf`: the leaf a claimed signature recovers, the codeword it opens at going to
/// `digits`, or null if its counter is not admissible for the message. Upstream: `wots_leaf`.
pub fn wots_leaf(
    pk_seed: *const PkSeed,
    key: OtsKey,
    message: Digest,
    signature: *const sphincs.LayerSignature,
    digits: *[chains]u8,
) ?Digest {
    assert(key.layer < sphincs.layers);
    var encoding: Hasher = undefined;
    encoder(&encoding, pk_seed, key, message);
    digits.* = encode(&encoding, signature.counter) orelse return null;

    var ends: [chains]Digest = undefined;
    for (&ends, &signature.wots, digits, 0..) |*end, *value, digit, i| {
        assert(digit < chain_length);
        const walk: ChainWalk = .{
            .chain = @intCast(i),
            .start = digit,
            .steps = chain_length - 1 - digit,
        };
        end.* = chain(pk_seed, key, walk, value.*);
    }
    return wots_leaf_hash(pk_seed, key, &ends);
}

/// `wots_pkGen`: the leaf of a one-time key, from the secret key, what building a tree spends
/// its hashes on. Upstream: `wots_public_leaf`.
pub fn wots_public_leaf(secret_key: *const ExpandedKey, key: OtsKey) Digest {
    assert(key.layer < sphincs.layers);
    var ends: [chains]Digest = undefined;
    wots_secrets(secret_key, key, &ends);
    for (&ends, 0..) |*end, i| {
        const walk: ChainWalk = .{ .chain = @intCast(i), .start = 0, .steps = chain_length - 1 };
        const last = chain(&secret_key.pk_seed, key, walk, end.*);
        end.* = last;
    }
    return wots_leaf_hash(&secret_key.pk_seed, key, &ends);
}
