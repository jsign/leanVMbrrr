//! The one-time signature of leanXMSS, WOTS+C: `chains` hash chains of `chain_length - 1` steps,
//! and a target-sum code in place of the Winternitz checksum.
//!
//! A layer's message digest is `Th(P, A, M | R)`, read as `digits` digits of `digit_bits` bits,
//! little endian. It is a codeword when its last `zero_digits` digits are zero, so those have no
//! chain, and the others sum to `target_sum`. The signer grinds the randomizer `R` until it is,
//! one permutation a trial.
//!
//! Upstream: `crates/lean_xmss/src/wots.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const keccak = @import("../keccak.zig");
const hash = @import("lean_xmss_hash.zig");
const xmss = @import("lean_xmss.zig");
const assert = stdx.assert;
const Hasher = keccak.Hasher;
const Digest = hash.Digest;
const PublicParam = hash.PublicParam;
const SchemeSeed = hash.SchemeSeed;
const Randomizer = xmss.Randomizer;

const chains = xmss.chains;
const chain_length = xmss.chain_length;
const digit_bits = xmss.digit_bits;
const hash_bytes = hash.hash_bytes;

/// The bits of a digest that hold the chains' digits.
const chain_bits = digit_bits * chains;
/// The low bit of every digit.
const digits_low: u128 = std.math.maxInt(u128) / 3;
/// What `Th` absorbs before a message: `P | A`.
const prefix_bytes = hash.public_param_bytes + hash.address_bytes;
/// The longest input a randomizer is ground in: `P | A | M | R`.
const grind_input_bytes_max = prefix_bytes + xmss.message_bytes + xmss.randomizer_bytes;

comptime {
    // `is_codeword` counts two-bit digits, a digit being its low bit plus twice its high bit.
    assert(digit_bits == 2);
    assert(chain_bits < 128);
    assert(chains % 2 == 0);
    assert(xmss.target_sum < chains * (chain_length - 1));
    assert(@popCount(digits_low) == 64);
    // The randomizer of a trial lies in the last block, on a lane boundary.
    assert(grind_input_bytes_max < keccak.rate_bytes);
    assert(prefix_bytes % 8 == 0);
    assert(@sizeOf(Randomizer) == @sizeOf(u128));
}

/// A one-time key: its layer, 0 the bottom and 1 the top, and its index on that layer, the leaf
/// index at the bottom and the bottom tree's index at the top. Upstream passes them as `layer`
/// and `e`.
pub const OneTimeKey = struct {
    layer: u32,
    index: u32,

    /// The bottom key that signs at `leaf_index`. Upstream: `layer_index(leaf_index, 0)`.
    pub fn bottom(leaf_index: xmss.LeafIndex) OneTimeKey {
        const result: OneTimeKey = .{ .layer = 0, .index = leaf_index };
        assert(result.index >> xmss.layer_height == top(leaf_index).index);
        return result;
    }

    /// The top key that signs the bottom tree of `leaf_index`.
    /// Upstream: `layer_index(leaf_index, 1)`.
    pub fn top(leaf_index: xmss.LeafIndex) OneTimeKey {
        const result: OneTimeKey = .{ .layer = 1, .index = leaf_index >> xmss.layer_height };
        assert(result.index < 1 << xmss.layer_height);
        return result;
    }
};

/// The starts of the chains of `key`. One hash of the seed gives two of them: chains `2t` and
/// `2t + 1` are its two halves. Upstream: `wots_secrets`.
fn wots_secrets(
    public_parameter: *const PublicParam,
    seed: *const SchemeSeed,
    key: OneTimeKey,
    secrets: *[chains]Digest,
) void {
    assert(key.layer <= 1);
    for (0..chains / 2) |pair_index| {
        const pair = hash.th_pair(public_parameter, .{
            .type = .prf,
            .layer = key.layer,
            .field = @intCast(pair_index),
            .lo = key.index,
        }, seed);
        secrets[2 * pair_index] = pair[0];
        secrets[2 * pair_index + 1] = pair[1];
    }
}

/// Where a walk on a chain starts and how far it goes.
pub const ChainWalk = struct {
    /// The chain. Upstream: `i`.
    chain: u32,
    start: u32,
    steps: u32,
};

/// `walk.steps` steps of chain `walk.chain` from position `walk.start`. A step's address carries
/// the position it leaves, and the chain index rides after the value, so the address is the same
/// for every chain of a key. Upstream: `chain`.
pub fn chain(
    public_parameter: *const PublicParam,
    key: OneTimeKey,
    walk: ChainWalk,
    value: Digest,
) Digest {
    assert(walk.chain < chains);
    assert(walk.start + walk.steps < chain_length);
    var chain_index: [hash_bytes]u8 = undefined;
    std.mem.writeInt(u128, &chain_index, walk.chain, .little);

    var current = value;
    for (walk.start..walk.start + walk.steps) |from| {
        var stream: Hasher = undefined;
        hash.hasher(&stream, public_parameter, .{
            .type = .chain,
            .layer = key.layer,
            .lo = key.index,
            .step = @intCast(from),
        });
        stream.update(&current);
        stream.update(&chain_index);
        current = hash.truncate(&stream.finalize());
    }
    return current;
}

/// The Merkle leaf of a one-time key: `Th` over its chain ends. Upstream: `wots_leaf_hash`.
fn wots_leaf_hash(
    public_parameter: *const PublicParam,
    key: OneTimeKey,
    ends: *const [chains]Digest,
) Digest {
    assert(key.layer <= 1);
    const tweak: hash.Tweak = .{ .type = .leaf, .layer = key.layer, .lo = key.index };
    const payload = std.mem.sliceAsBytes(ends);
    assert(payload.len == chains * hash_bytes);
    return hash.th(public_parameter, tweak, payload);
}

/// The digest `key` signs: `Th(P, A, M | R)`, `M` the message at the bottom and the bottom root
/// at the top. Upstream: `message_digest`.
pub fn message_digest(
    public_parameter: *const PublicParam,
    key: OneTimeKey,
    randomizer: Randomizer,
    message: []const u8,
) Digest {
    assert(key.layer <= 1);
    var stream: Hasher = undefined;
    hash.hasher(&stream, public_parameter, .{
        .type = .message,
        .layer = key.layer,
        .lo = key.index,
    });
    stream.update(message);
    const offset_before = stream.offset;
    stream.update(&randomizer);
    // The randomizer is the last 16 bytes of the input, where a signer grinds it.
    assert((offset_before + xmss.randomizer_bytes) % keccak.rate_bytes == stream.offset);
    return hash.truncate(&stream.finalize());
}

/// The digest's first `chains` digits, if it is a codeword. Upstream: `codeword`.
pub fn codeword(digest: *const Digest) ?[chains]u8 {
    const value = std.mem.readInt(u128, digest, .little);
    if (!is_codeword(value)) return null;

    var result: [chains]u8 = undefined;
    var sum: u32 = 0;
    for (&result, 0..) |*digit, i| {
        digit.* = @intCast((value >> @intCast(digit_bits * i)) & (chain_length - 1));
        sum += digit.*;
    }
    assert(sum == xmss.target_sum);
    return result;
}

/// Whether the digest `value`, little endian, is a codeword: its digits past the last chain's are
/// zero, and the others sum to `target_sum`. Upstream: `is_codeword`.
fn is_codeword(value: u128) bool {
    if (value >> chain_bits != 0) return false;
    const low: u32 = @popCount(value & digits_low);
    const high: u32 = @popCount(value & ~digits_low);
    assert(low <= chains);
    assert(high <= chains);
    return low + 2 * high == xmss.target_sum;
}

/// The least trial below `randomizer_trials_max` whose randomizer `base + trial`, XORed into lanes
/// `lane` and `lane + 1` of `template`, makes the digest a codeword. `template` is the state the
/// hash permutes last, with the randomizer's 16 bytes zero, so a trial costs one permutation.
/// Upstream: the loop of `least_trial`, over `keccak256::digest_halves_from`.
fn grind(template: *const keccak.State, lane: u32, base: u128) ?u64 {
    // The last block ends in padding, so the randomizer stops before the rate's last lane.
    assert(lane + 2 < keccak.rate_bytes / 8);
    var trial: u64 = 0;
    while (trial < xmss.randomizer_trials_max) : (trial += 1) {
        const value = base +% trial;
        var state = template.*;
        state[lane] ^= @truncate(value);
        state[lane + 1] ^= @truncate(value >> 64);
        keccak.keccak_f(&state);
        if (is_codeword(@as(u128, state[1]) << 64 | state[0])) return trial;
    }
    assert(trial == xmss.randomizer_trials_max);
    return null;
}

/// The least trial whose randomizer `base + trial`, as the last 16 bytes of the hash input, makes
/// the digest a codeword: the least, which keeps one key to one codeword. `stream` has absorbed
/// the input before the randomizer, which lies in the last block, so the blocks before are
/// absorbed once. Upstream: `least_trial`.
fn least_trial(stream: *const Hasher, base: u128) ?u64 {
    assert(stream.offset % 8 == 0);
    assert(stream.offset + xmss.randomizer_bytes < keccak.rate_bytes);
    var padded = stream.*;
    const zero: Randomizer = @splat(0);
    padded.update(&zero);
    var template: keccak.State = undefined;
    padded.final_state(&template);
    return grind(&template, stream.offset / 8, base);
}

/// `Ots.sign`: the randomizer of the least admissible trial `R_0 + c`, `R_0` a hash of the seed
/// and the message, and the chain value each digit opens. Deterministic in its inputs, so signing
/// one message again gives the same signature and a key never opens two codewords.
///
/// Upstream's `wots_sign` returns `None` when no trial of `randomizer_trials_max` gives a
/// codeword, with probability below `2^-2954`, and both its callers panic on it. Here that is the
/// assertion.
pub fn wots_sign(
    public_parameter: *const PublicParam,
    seed: *const SchemeSeed,
    key: OneTimeKey,
    message: []const u8,
    signature: *xmss.LayerSignature,
) void {
    assert(message.len == xmss.message_bytes or message.len == hash_bytes);
    var stream: Hasher = undefined;
    hash.hasher(&stream, public_parameter, .{
        .type = .randomizer,
        .layer = key.layer,
        .lo = key.index,
    });
    stream.update(&seed.bytes);
    stream.update(message);
    const base = std.mem.readInt(u128, &hash.truncate(&stream.finalize()), .little);

    hash.hasher(&stream, public_parameter, .{
        .type = .message,
        .layer = key.layer,
        .lo = key.index,
    });
    stream.update(message);
    const trial = least_trial(&stream, base);
    assert(trial != null);
    std.mem.writeInt(u128, &signature.randomizer, base +% trial.?, .little);

    // The grind and the hash agree on the digest.
    const digest = message_digest(public_parameter, key, signature.randomizer, message);
    const digits = codeword(&digest);
    assert(digits != null);

    wots_secrets(public_parameter, seed, key, &signature.chain_values);
    for (&signature.chain_values, digits.?, 0..) |*value, digit, i| {
        const walk: ChainWalk = .{ .chain = @intCast(i), .start = 0, .steps = digit };
        const opened = chain(public_parameter, key, walk, value.*);
        value.* = opened;
    }
}

/// `Ots.leaf`: the leaf a claimed signature recovers, its codeword going to `digits`, or null if
/// the digest is not a codeword. Upstream: `wots_leaf`.
pub fn wots_leaf(
    public_parameter: *const PublicParam,
    key: OneTimeKey,
    message: []const u8,
    signature: *const xmss.LayerSignature,
    digits: *[chains]u8,
) ?Digest {
    assert(key.layer <= 1);
    const digest = message_digest(public_parameter, key, signature.randomizer, message);
    digits.* = codeword(&digest) orelse return null;

    var ends: [chains]Digest = undefined;
    for (&ends, &signature.chain_values, digits, 0..) |*end, *value, digit, i| {
        assert(digit < chain_length);
        const walk: ChainWalk = .{
            .chain = @intCast(i),
            .start = digit,
            .steps = chain_length - 1 - digit,
        };
        end.* = chain(public_parameter, key, walk, value.*);
    }
    return wots_leaf_hash(public_parameter, key, &ends);
}

/// The leaf of `key`, from the seed: what key generation spends its hashes on.
/// Upstream: `wots_public_leaf`.
pub fn wots_public_leaf(
    public_parameter: *const PublicParam,
    seed: *const SchemeSeed,
    key: OneTimeKey,
) Digest {
    assert(key.layer <= 1);
    var ends: [chains]Digest = undefined;
    wots_secrets(public_parameter, seed, key, &ends);
    for (&ends, 0..) |*end, i| {
        const walk: ChainWalk = .{ .chain = @intCast(i), .start = 0, .steps = chain_length - 1 };
        const last = chain(public_parameter, key, walk, end.*);
        end.* = last;
    }
    return wots_leaf_hash(public_parameter, key, &ends);
}
