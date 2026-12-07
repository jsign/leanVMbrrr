//! The one-time signature of leanXMSS, WOTS+C: `chains` hash chains of `chain_length - 1` steps,
//! and a target-sum code in place of the Winternitz checksum.
//!
//! A message digest is `Th(P, A, M | R)`, read as `chains` digits of `digit_bits` bits,
//! little endian. It is a codeword when they sum to `target_sum`. The signer grinds the randomizer
//! `R` until it is, one permutation a trial.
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

/// What `Th` absorbs before a message: `P | A`.
const prefix_bytes = hash.public_param_bytes + hash.address_bytes;
/// The longest input a randomizer is ground in: `P | A | M | R`.
const grind_input_bytes_max = prefix_bytes + xmss.message_bytes + xmss.randomizer_bytes;
const digits_low: u128 = 0x55555555_55555555_55555555_55555555;

comptime {
    // `is_codeword` counts two-bit digits, a digit being its low bit plus twice its high bit.
    assert(digit_bits == 2);
    assert(digit_bits * chains == 128);
    assert(chains % 2 == 0);
    assert(xmss.target_sum < chains * (chain_length - 1));
    assert(@popCount(digits_low) == 64);
    // The randomizer of a trial lies in the last block, on a lane boundary.
    assert(grind_input_bytes_max < keccak.rate_bytes);
    assert(prefix_bytes % 8 == 0);
    assert(@sizeOf(Randomizer) == @sizeOf(u128));
}

/// The starts of the chains of `leaf_index`. One hash of the seed gives two of them: chains `2t`
/// and `2t + 1` are its two halves. Upstream: `wots_secrets`.
fn wots_secrets(
    public_parameter: *const PublicParam,
    seed: *const SchemeSeed,
    leaf_index: xmss.LeafIndex,
    secrets: *[chains]Digest,
) void {
    assert(chains % 2 == 0);
    for (0..chains / 2) |pair_index| {
        const pair = hash.th_pair(public_parameter, .{
            .type = .prf,
            .hi = @intCast(pair_index),
            .lo = leaf_index,
        }, seed);
        secrets[2 * pair_index] = pair[0];
        secrets[2 * pair_index + 1] = pair[1];
    }
    assert(secrets.len == chains);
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
    leaf_index: xmss.LeafIndex,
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
            .lo = leaf_index,
            .step = @intCast(from),
        });
        stream.update(&current);
        stream.update(&chain_index);
        current = hash.truncate(&stream.finalize());
    }
    return current;
}

/// The Merkle leaf of a one-time key: `Th` over its chain ends. Upstream: `wots_leaf_hash`.
pub fn wots_leaf_hash(
    public_parameter: *const PublicParam,
    leaf_index: xmss.LeafIndex,
    ends: *const [chains]Digest,
) Digest {
    const tweak: hash.Tweak = .{ .type = .leaf, .lo = leaf_index };
    const payload = std.mem.sliceAsBytes(ends);
    assert(payload.len == chains * hash_bytes);
    return hash.th(public_parameter, tweak, payload);
}

/// The digest `leaf_index` signs: `Th(P, A, M | R)`. Upstream: `message_digest`.
pub fn message_digest(
    public_parameter: *const PublicParam,
    leaf_index: xmss.LeafIndex,
    randomizer: Randomizer,
    message: *const xmss.Message,
) Digest {
    var stream: Hasher = undefined;
    hash.hasher(&stream, public_parameter, .{ .type = .message, .lo = leaf_index });
    stream.update(message);
    const offset_before = stream.offset;
    stream.update(&randomizer);
    // The randomizer is the last 16 bytes of the input, where a signer grinds it.
    assert((offset_before + xmss.randomizer_bytes) % keccak.rate_bytes == stream.offset);
    return hash.truncate(&stream.finalize());
}

/// The digest's `chains` digits, codeword or not. Upstream: `digits`.
pub fn digits(digest: *const Digest) [chains]u8 {
    const value = std.mem.readInt(u128, digest, .little);
    var result: [chains]u8 = undefined;
    for (&result, 0..) |*digit, i| {
        digit.* = @intCast((value >> @intCast(digit_bits * i)) & (chain_length - 1));
    }
    assert(result.len == chains);
    return result;
}

/// The digest's `chains` digits, if it is a codeword. Upstream: `codeword`.
pub fn codeword(digest: *const Digest) ?[chains]u8 {
    const value = std.mem.readInt(u128, digest, .little);
    if (!is_codeword(value)) return null;
    const result = digits(digest);
    var sum: u32 = 0;
    for (result) |digit| sum += digit;
    assert(sum == xmss.target_sum);
    return result;
}

/// Whether the digest `value`, little endian, is a codeword: its digits sum to `target_sum`.
/// Upstream: `is_codeword`.
fn is_codeword(value: u128) bool {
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

/// The value of each chain of key `leaf_index` at its digit's position. Upstream: `wots_open`.
pub fn wots_open(
    public_parameter: *const PublicParam,
    seed: *const SchemeSeed,
    leaf_index: xmss.LeafIndex,
    codeword_digits: *const [chains]u8,
    values: *[chains]Digest,
) void {
    wots_secrets(public_parameter, seed, leaf_index, values);
    for (values, codeword_digits, 0..) |*value, digit, i| {
        assert(digit < chain_length);
        const walk: ChainWalk = .{ .chain = @intCast(i), .start = 0, .steps = digit };
        const opened = chain(public_parameter, leaf_index, walk, value.*);
        value.* = opened;
    }
}

/// `R_0`, the first randomizer key `leaf_index` tries for `message`. Upstream: `first_randomizer`.
fn first_randomizer(
    public_parameter: *const PublicParam,
    seed: *const SchemeSeed,
    leaf_index: xmss.LeafIndex,
    message: *const xmss.Message,
) u128 {
    var stream: Hasher = undefined;
    hash.hasher(&stream, public_parameter, .{ .type = .randomizer, .lo = leaf_index });
    stream.update(&seed.bytes);
    stream.update(message);
    assert(stream.offset > xmss.message_bytes);
    return std.mem.readInt(u128, &hash.truncate(&stream.finalize()), .little);
}

/// `Ots.sign`: the randomizer of the least admissible trial `R_0 + c`, `R_0` a hash of the seed
/// and the message, and the chain value each digit opens. Deterministic in its inputs, so signing
/// one message again gives the same signature and a key never opens two codewords.
///
/// Upstream's `wots_sign` returns `None` when no trial of `randomizer_trials_max` gives a
/// codeword, with probability below `exp(-2^14)`: impossible in practice. Here that is the
/// assertion. Upstream: `wots_sign`.
pub fn wots_sign(
    public_parameter: *const PublicParam,
    seed: *const SchemeSeed,
    leaf_index: xmss.LeafIndex,
    message: *const xmss.Message,
    signature: *xmss.Signature,
) void {
    const base = first_randomizer(public_parameter, seed, leaf_index, message);
    var stream: Hasher = undefined;
    hash.hasher(&stream, public_parameter, .{ .type = .message, .lo = leaf_index });
    stream.update(message);
    const trial = least_trial(&stream, base);
    assert(trial != null);
    std.mem.writeInt(u128, &signature.randomizer, base +% trial.?, .little);

    // The grind and the hash agree on the digest.
    const digest = message_digest(public_parameter, leaf_index, signature.randomizer, message);
    const codeword_digits = codeword(&digest);
    assert(codeword_digits != null);
    wots_open(public_parameter, seed, leaf_index, &codeword_digits.?, &signature.chain_values);
}

/// `Ots.leaf`: the leaf a claimed signature recovers, or null if the digest is not a codeword.
/// Upstream: `wots_leaf`.
pub fn wots_leaf(
    public_parameter: *const PublicParam,
    leaf_index: xmss.LeafIndex,
    message: *const xmss.Message,
    randomizer: Randomizer,
    values: *const [chains]Digest,
) ?Digest {
    const digest = message_digest(public_parameter, leaf_index, randomizer, message);
    const codeword_digits = codeword(&digest) orelse return null;

    var ends: [chains]Digest = undefined;
    for (&ends, values, codeword_digits, 0..) |*end, *value, digit, i| {
        assert(digit < chain_length);
        const walk: ChainWalk = .{
            .chain = @intCast(i),
            .start = digit,
            .steps = chain_length - 1 - digit,
        };
        end.* = chain(public_parameter, leaf_index, walk, value.*);
    }
    return wots_leaf_hash(public_parameter, leaf_index, &ends);
}

/// The leaf of `leaf_index`, from the seed: what key generation spends its hashes on.
/// Upstream: `wots_public_leaf`.
pub fn wots_public_leaf(
    public_parameter: *const PublicParam,
    seed: *const SchemeSeed,
    leaf_index: xmss.LeafIndex,
) Digest {
    var ends: [chains]Digest = undefined;
    wots_secrets(public_parameter, seed, leaf_index, &ends);
    for (&ends, 0..) |*end, i| {
        const walk: ChainWalk = .{ .chain = @intCast(i), .start = 0, .steps = chain_length - 1 };
        const last = chain(public_parameter, leaf_index, walk, end.*);
        end.* = last;
    }
    return wots_leaf_hash(public_parameter, leaf_index, &ends);
}

// Upstream: `crates/lean_xmss/src/wots.rs:226`, `sign_takes_the_least_trial`.
test "xmss: sign takes the least trial" {
    const key_seed: hash.SecretKey = @splat(7);
    const seed = hash.scheme_seed(&key_seed);
    const pp = hash.public_param(&seed, xmss.LeafRange.all);
    const e: xmss.LeafIndex = 5;
    var message: xmss.Message = @splat(0);
    std.mem.writeInt(u32, message[0..4], 1083, .little);
    const base = first_randomizer(&pp, &seed, e, &message);

    var least: ?u64 = null;
    var batch_hits: u32 = 0;
    var trial: u64 = 0;
    while (least == null or trial < (least.? / 64 + 1) * 64) : (trial += 1) {
        var r: Randomizer = undefined;
        std.mem.writeInt(u128, &r, base +% trial, .little);
        if (codeword(&message_digest(&pp, e, r, &message)) != null) {
            if (least == null) least = trial;
            batch_hits += 1;
        }
    }
    try std.testing.expect(batch_hits >= 2);
    var expected: Randomizer = undefined;
    std.mem.writeInt(u128, &expected, base +% least.?, .little);
    var signature: xmss.Signature = undefined;
    wots_sign(&pp, &seed, e, &message, &signature);
    try std.testing.expectEqualSlices(u8, &expected, &signature.randomizer);
}
