//! Keccak-256 as the prover uses it: the one-input forms of `src/keccak.zig`, the batched forms
//! over many states or many inputs of one length, and the permutation one bit position at a time
//! (`positions`).
//!
//! Every batched form is byte-identical to its one-input form. Upstream permutes several states
//! at once in vector registers. Here a batch is a loop over the one-input form, which is the
//! portable backend: a multi-way permutation goes behind these same functions.
//!
//! Upstream: `crates/stable_prover/primitives/src/hash.rs`, which re-exports `crates/keccak256`:
//! its `src/lib.rs`, and the batched entry points of its `src/lanes.rs`. What only the
//! transcript and the signature schemes use of that crate (`first_nonce`, `digest_halves_from`,
//! `final_state`, `Hasher`) is not here.

const std = @import("std");
const builtin = @import("builtin");
const stdx = @import("../stdx.zig");
const keccak = @import("../keccak.zig");
const testing = @import("testing.zig");
const assert = stdx.assert;

pub const positions = @import("positions.zig");

/// Upstream: `STATE_LANES`.
pub const state_lanes = keccak.state_lanes;
/// Upstream: `ROUNDS`.
pub const rounds = keccak.rounds;
/// The sponge rate, in bytes. Upstream: `RATE`.
pub const rate_bytes = keccak.rate_bytes;
/// Upstream: `OUT_LEN`.
pub const digest_bytes = keccak.digest_bytes;
/// Upstream: `PAD_FIRST`.
pub const pad_first = keccak.pad_first;
/// Upstream: `PAD_LAST`.
pub const pad_last = keccak.pad_last;
/// The last bit of the padding as it sits in lane 16, the last lane of the rate.
/// Upstream: `END_BIT`.
pub const end_bit: u64 = @as(u64, pad_last) << 56;

pub const State = keccak.State;
pub const Digest = keccak.Digest;
/// A digest's bytes, the form a Merkle node is hashed in. Upstream: `Hash`.
pub const Node = [digest_bytes]u8;

/// Keccak-f[1600], in place.
pub const keccak_f = keccak.keccak_f;
/// Keccak-256 of a slice. Upstream: `hash`.
pub const hash = keccak.keccak256;

comptime {
    // A message byte is XORed into the state at its own offset, which reads the lanes as bytes.
    assert(builtin.cpu.arch.endian() == .little);
    assert(@sizeOf(State) == state_lanes * 8);
    assert(rate_bytes % 8 == 0);
    assert(rate_bytes / 8 - 1 == 16);
    assert(@sizeOf(Digest) == digest_bytes);
    assert(@alignOf(Digest) == 1);
    assert(end_bit == 1 << 63);
    // A block that the message fills leaves the padding to a block of its own.
    assert(permutations(0) == 1);
    assert(permutations(rate_bytes - 1) == 1);
    assert(permutations(rate_bytes) == 2);
}

/// Permutations Keccak-256 spends on an input of `length` bytes: one per block, the last
/// holding the padding. Upstream: `permutations`.
pub const permutations = keccak.permutations;

/// The digest: the first bytes of a permuted state. Upstream: `digest_of`.
pub const digest_of = keccak.digest_of;

pub const Pair = struct { left: *const Node, right: *const Node };

/// A node of a binary Merkle tree: the hash of its two children's digests, left then right.
/// Upstream: `hash_pair`.
pub fn hash_pair(pair: Pair) Digest {
    var bytes: [2 * digest_bytes]u8 = undefined;
    bytes[0..digest_bytes].* = pair.left.*;
    bytes[digest_bytes..].* = pair.right.*;
    return hash(&bytes);
}

/// The state after absorbing `blocks` all-zero blocks.
///
/// A leaf image that starts with whole zero blocks shares that prefix with every other leaf,
/// so the committer computes this once and starts each leaf's sponge here. The digest does not
/// change: a prefix's permutations depend on nothing after them.
/// Upstream: `zero_prefix_state`.
pub fn zero_prefix_state(target: *State, blocks: u32) void {
    target.* = @splat(0);
    for (0..blocks) |_| keccak_f(target);
}

/// Keccak-f[1600] of every state, in place. Upstream: `keccak_f_many`.
pub fn keccak_f_many(states: []State) void {
    for (states) |*state| keccak_f(state);
}

/// Keccak-256 of `data` split into inputs of `length` bytes, one digest per input.
/// Upstream: `hash_many`.
pub fn hash_many(data: []const u8, length: u64, target: []Digest) void {
    const state: State = @splat(0);
    hash_many_from_state(data, length, &state, target);
}

/// `hash_many` continued from one sponge state that every input shares, and which has absorbed
/// whole blocks (see `zero_prefix_state`). Byte-identical to hashing each whole image.
/// Upstream: `hash_many_from_state`.
pub fn hash_many_from_state(
    data: []const u8,
    length: u64,
    state: *const State,
    target: []Digest,
) void {
    assert(data.len == target.len * length);
    for (target, 0..) |*digest, index| {
        digest.* = hash_from_state(data[@intCast(index * length)..][0..@intCast(length)], state);
    }
}

/// Keccak-256 continued from a sponge state that has absorbed whole blocks: `data` is the rest
/// of the message. Upstream: `hash_from_state`.
fn hash_from_state(data: []const u8, state_start: *const State) Digest {
    var state = state_start.*;
    const bytes = std.mem.asBytes(&state)[0..rate_bytes];
    var offset: u64 = 0;
    while (data.len - offset >= rate_bytes) : (offset += rate_bytes) {
        for (bytes, data[@intCast(offset)..][0..rate_bytes]) |*slot, byte| slot.* ^= byte;
        keccak_f(&state);
    }
    const tail = data[@intCast(offset)..];
    assert(tail.len < rate_bytes);
    assert(offset % rate_bytes == 0);
    // The last block: what is left of the message, then the padding.
    for (bytes[0..tail.len], tail) |*slot, byte| slot.* ^= byte;
    bytes[tail.len] ^= pad_first;
    bytes[rate_bytes - 1] ^= pad_last;
    keccak_f(&state);
    return digest_of(&state);
}

test "primitives: batched permutations and digests match upstream" {
    const gpa = std.testing.allocator;
    var reader = try testing.Reader.open(gpa, "generated/prover_primitives/hash/keccak_f_many.bin");
    defer reader.close(gpa);

    const cases = reader.count();
    try std.testing.expect(cases >= 9);
    for (0..cases) |_| {
        const count = reader.count();
        const inputs: []const State = @ptrCast(reader.words_slice(count * state_lanes));
        const expected: []const State = @ptrCast(reader.words_slice(count * state_lanes));
        const states = try gpa.dupe(State, inputs);
        defer gpa.free(states);
        keccak_f_many(states);
        for (expected, states) |*expected_state, *state| {
            try std.testing.expectEqualSlices(u64, expected_state, state);
            // Upstream's `digest_of` of each permuted state.
            const digest = reader.bytes(digest_bytes);
            try std.testing.expectEqualSlices(u8, digest, &digest_of(state).bytes);
        }
    }
    try reader.expect_end();
}

test "primitives: batched hashes match upstream, from the zero state and from a zero prefix" {
    const gpa = std.testing.allocator;
    var reader = try testing.Reader.open(gpa, "generated/prover_primitives/hash/hash_many.bin");
    defer reader.close(gpa);

    // The states after zero to four zero blocks.
    var prefixes: [5]State = undefined;
    for (&prefixes, 0..) |*prefix, blocks| {
        zero_prefix_state(prefix, @intCast(blocks));
        try std.testing.expectEqualSlices(u64, reader.words_slice(state_lanes), prefix);
    }

    const cases = reader.count();
    try std.testing.expectEqual(3 * 9 * 3, cases);
    for (0..cases) |_| {
        const zero_blocks = reader.count();
        const length = reader.count();
        const count = reader.count();
        const data = reader.bytes(count * length);
        const expected = reader.bytes(count * digest_bytes);
        const digests = try gpa.alloc(Digest, @intCast(count));
        defer gpa.free(digests);

        hash_many_from_state(data, length, &prefixes[@intCast(zero_blocks)], digests);
        try std.testing.expectEqualSlices(u8, expected, std.mem.sliceAsBytes(digests));
        if (zero_blocks == 0) {
            @memset(digests, Digest.zero);
            hash_many(data, length, digests);
            try std.testing.expectEqualSlices(u8, expected, std.mem.sliceAsBytes(digests));
        }
        // Each digest is the hash of the whole image: the zero blocks, then the input.
        const image = try gpa.alloc(u8, @intCast(zero_blocks * rate_bytes + length));
        defer gpa.free(image);
        @memset(image, 0);
        const image_tail = image[@intCast(zero_blocks * rate_bytes)..];
        for (digests, 0..) |*digest, index| {
            @memcpy(image_tail, data[@intCast(index * length)..][0..@intCast(length)]);
            try std.testing.expectEqualSlices(u8, &hash(image).bytes, &digest.bytes);
        }
    }
    try reader.expect_end();
}

test "primitives: hash_pair and permutations match upstream" {
    const gpa = std.testing.allocator;
    var reader = try testing.Reader.open(gpa, "generated/prover_primitives/hash/pairs.bin");
    defer reader.close(gpa);

    const pairs = reader.count();
    try std.testing.expect(pairs >= 16);
    for (0..pairs) |_| {
        const left = reader.bytes(digest_bytes);
        const right = reader.bytes(digest_bytes);
        const expected = reader.bytes(digest_bytes);
        const digest = hash_pair(.{
            .left = left[0..digest_bytes],
            .right = right[0..digest_bytes],
        });
        try std.testing.expectEqualSlices(u8, expected, &digest.bytes);
    }

    // `permutations` of every length from zero.
    const lengths = reader.count();
    try std.testing.expect(lengths > 5 * rate_bytes);
    for (0..lengths) |length| try std.testing.expectEqual(reader.word(), permutations(length));
    try reader.expect_end();
    try std.testing.expectEqual(0x8000_0000_0000_0000, end_bit);
}
