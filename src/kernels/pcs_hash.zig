//! Keccak-256 of many inputs of one length, four at a time on AVX2: the leaves and the nodes of
//! the PCS's Merkle trees.
//!
//! Four inputs' sponges run in memory, each block XORed in word by word, and permute four at a
//! time in `keccak_f_4`, which moves them into lanes and back. Upstream keeps the four states in
//! lanes across the blocks; here that form ran half again slower wherever the batch was not
//! inlined into its caller, with the same instructions in its loop, so the states stay in memory
//! between permutations.
//!
//! The last permutation of every input computes only the row the digest reads.
//!
//! Upstream: `crates/keccak256/src/lanes.rs` (`hash_many_from_state`, `hash_group`,
//! `permute_first_row`, `round`).

const std = @import("std");
const builtin = @import("builtin");
const stdx = @import("../stdx.zig");
const reference = @import("../keccak.zig");
const keccak = @import("keccak.zig");
const instructions = @import("instructions.zig");
const generator = @import("generator.zig");
const assert = stdx.assert;
const State = reference.State;
const Digest = reference.Digest;

const rate_bytes = reference.rate_bytes;
const rate_lanes = rate_bytes / 8;
const way = keccak.states_at_once;
/// The last bit of the padding as it sits in the last lane of the rate.
const end_bit: u64 = @as(u64, reference.pad_last) << 56;

comptime {
    assert(builtin.cpu.arch.endian() == .little);
    assert(rate_bytes % 8 == 0);
    assert(way == 4);
    assert(@sizeOf(Digest) == reference.digest_bytes);
}

/// Keccak-256 of `data` split into inputs of `length` bytes, continued from `state`, which every
/// input shares and which has absorbed whole blocks. One digest per input, into `target`.
/// Upstream: `hash_many_from_state`.
pub fn hash_many_from_state(
    data: []const u8,
    length_bytes: u64,
    state: *const State,
    target: []Digest,
) void {
    const length: usize = @intCast(length_bytes);
    assert(data.len == target.len * length);
    if (instructions.tier == .portable) {
        return hash_many_from_state_scalar(data, length, state, target);
    }
    const groups = target.len / way;
    for (0..groups) |group| {
        const inputs = data[group * way * length ..][0 .. way * length];
        hash_group(inputs.ptr, length, state, target[group * way ..][0..way]);
    }
    const done = groups * way;
    hash_many_from_state_scalar(data[done * length ..], length, state, target[done..]);
}

/// Keccak-256 of `data` split into inputs of `length` bytes. Upstream: `hash_many`.
pub fn hash_many(data: []const u8, length: u64, target: []Digest) void {
    const zero: State = @splat(0);
    hash_many_from_state(data, length, &zero, target);
}

/// One input at a time, each a sponge continued from `state`.
pub fn hash_many_from_state_scalar(
    data: []const u8,
    length_bytes: u64,
    state: *const State,
    target: []Digest,
) void {
    const length: usize = @intCast(length_bytes);
    assert(data.len == target.len * length);
    for (target, 0..) |*digest, index| {
        var st = state.*;
        const input = data[index * length ..][0..length];
        const bytes = std.mem.asBytes(&st)[0..rate_bytes];
        var offset: usize = 0;
        while (length - offset >= rate_bytes) : (offset += rate_bytes) {
            for (bytes, input[offset..][0..rate_bytes]) |*slot, byte| slot.* ^= byte;
            reference.keccak_f(&st);
        }
        const tail = input[offset..];
        for (bytes[0..tail.len], tail) |*slot, byte| slot.* ^= byte;
        bytes[tail.len] ^= reference.pad_first;
        bytes[rate_bytes - 1] ^= reference.pad_last;
        reference.keccak_f(&st);
        digest.* = reference.digest_of(&st);
    }
}

/// The digests of four inputs of `length` bytes, input `l` at `inputs[l * length..]`: four
/// states in memory, each block XORed in word by word, permuted four at a time by the kernel
/// that transposes them into lanes and back. Upstream: `hash_group`.
fn hash_group(inputs: [*]const u8, length_bytes: u64, state: *const State, out: *[way]Digest) void {
    const length: usize = @intCast(length_bytes);
    var states: [way]State = @splat(state.*);
    const blocks = length / rate_bytes;
    const tail = length % rate_bytes;
    for (0..blocks) |b| {
        inline for (0..way) |l| {
            xor_words(&states[l], inputs + l * length + b * rate_bytes, rate_lanes);
        }
        keccak.keccak_f_4(&states);
    }
    // The last block: the tail's whole words, its partial word, then the padding.
    const words = tail / 8;
    const part = tail % 8;
    const at = blocks * rate_bytes;
    inline for (0..way) |l| {
        const input = inputs + l * length + at;
        xor_words(&states[l], input, words);
        var bytes: [8]u8 = @splat(0);
        @memcpy(bytes[0..part], input[8 * words ..][0..part]);
        states[l][words] ^= std.mem.readInt(u64, &bytes, .little);
        states[l][words] ^= @as(u64, reference.pad_first) << @intCast(8 * part);
        states[l][rate_lanes - 1] ^= end_bit;
    }
    keccak_f_4_first_row(&states);
    inline for (0..way) |l| out[l] = reference.digest_of(&states[l]);
}

const Lanes4 = keccak.Lanes4;

/// The lane that pi sends to lane `x + 5y`: the inverse of `reference.pi_lanes`.
const pi_sources: [reference.state_lanes]u8 = blk: {
    var sources: [reference.state_lanes]u8 = undefined;
    for (reference.pi_lanes, 0..) |target, source| sources[target] = source;
    break :blk sources;
};

inline fn rotate_left(lane: Lanes4, comptime count: u6) Lanes4 {
    if (count == 0) return lane;
    const right: u6 = @intCast(64 - @as(u32, count));
    return (lane << @splat(count)) | (lane >> @splat(right));
}

/// One round from `a` into the first `rows` rows of `out`, `c` holding the column parities of
/// `a` on entry and, for a whole round, of `out` on exit: `kernels/keccak.zig`'s round, cut short.
/// Upstream: `round`.
inline fn round(
    comptime rows: u32,
    a: *const [reference.state_lanes]Lanes4,
    out: *[reference.state_lanes]Lanes4,
    c: *[5]Lanes4,
    round_constant: u64,
) void {
    var d: [5]Lanes4 = undefined;
    inline for (0..5) |x| d[x] = c[(x + 4) % 5] ^ rotate_left(c[(x + 1) % 5], 1);
    inline for (0..rows) |y| {
        var b: [5]Lanes4 = undefined;
        inline for (0..5) |x| {
            const source = pi_sources[5 * y + x];
            b[x] = rotate_left(a[source] ^ d[source % 5], reference.rho_offsets[source]);
        }
        inline for (0..5) |x| {
            var lane = b[x] ^ (~b[(x + 1) % 5] & b[(x + 2) % 5]);
            if (y == 0 and x == 0) lane ^= @as(Lanes4, @splat(round_constant));
            out[5 * y + x] = lane;
            c[x] = if (y == 0) lane else c[x] ^ lane;
        }
    }
}

/// Keccak-f[1600] of four states where only the digest is read: the last round computes the
/// first row alone, and only its first four lanes go back. The shape of `keccak_f_4`.
/// Upstream: `permute_first_row`.
fn keccak_f_4_first_row(states: *[way]State) void {
    var lanes: [reference.state_lanes]Lanes4 = undefined;
    inline for (0..reference.state_lanes) |i| {
        lanes[i] = .{ states[0][i], states[1][i], states[2][i], states[3][i] };
    }
    var c: [5]Lanes4 = undefined;
    inline for (0..5) |x| {
        c[x] = lanes[x] ^ lanes[x + 5] ^ lanes[x + 10] ^ lanes[x + 15] ^ lanes[x + 20];
    }
    var e: [reference.state_lanes]Lanes4 = lanes;
    var index: u32 = 0;
    while (index < reference.rounds - 2) : (index += 2) {
        round(5, &lanes, &e, &c, reference.round_constants[index]);
        round(5, &e, &lanes, &c, reference.round_constants[index + 1]);
    }
    round(5, &lanes, &e, &c, reference.round_constants[reference.rounds - 2]);
    round(1, &e, &lanes, &c, reference.round_constants[reference.rounds - 1]);
    inline for (0..4) |i| {
        inline for (0..way) |l| states[l][i] = lanes[i][l];
    }
}

/// XOR the `words` little-endian words from `input` into the first lanes of `target`.
inline fn xor_words(target: *State, input: [*]const u8, words: u64) void {
    @setRuntimeSafety(false);
    for (0..words) |w| {
        const word: *align(1) const u64 = @ptrCast(input + 8 * w);
        target[w] ^= word.*;
    }
}

test "kernels: four-way Keccak-256 matches one input at a time" {
    var random = generator.SplitMix64.init(0x68617368);
    var data_words: [4096]u64 = undefined;
    random.fill(&data_words);
    const data = std.mem.sliceAsBytes(&data_words);
    var state: State = @splat(0);
    for ([_]u32{ 0, 1, 3 }) |prefix_blocks| {
        state = @splat(0);
        for (0..prefix_blocks) |_| reference.keccak_f(&state);
        for ([_]usize{ 0, 1, 7, 8, 64, 135, 136, 137, 200, 272, 376, 512, 513 }) |length| {
            for ([_]usize{ 1, 3, 4, 5, 9, 16 }) |count| {
                var want: [16]Digest = undefined;
                var got: [16]Digest = undefined;
                const input = data[0 .. count * length];
                hash_many_from_state_scalar(input, length, &state, want[0..count]);
                hash_many_from_state(input, length, &state, got[0..count]);
                for (want[0..count], got[0..count]) |*a, *b| {
                    try std.testing.expectEqualSlices(u8, &a.bytes, &b.bytes);
                }
                if (prefix_blocks == 0) {
                    const one = reference.keccak256(input[0..length]);
                    try std.testing.expectEqualSlices(u8, &one.bytes, &got[0].bytes);
                }
            }
        }
    }
}
