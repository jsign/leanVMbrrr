//! Keccak-256 of many inputs of one length, four at a time on AVX2: the leaves and the nodes of
//! the PCS's Merkle trees.
//!
//! Four inputs stay in lane-major `[25]Lanes4` across all blocks. Words are absorbed in groups
//! of four via 4x4 YMM transposes (`keccak.transpose4`), avoiding scalar gather store-forwarding
//! stalls, and the four 32-byte digests are written out via one 4x4 YMM transpose. The
//! permutation helpers (`keccak.permute_lanes4`, `keccak.permute_lanes4_first_row`) stay out of
//! line so the absorber's loop keeps low register pressure.
//!
//! Padded leaves (`zeros(k) ++ row` with `k < 136`, a multiple of 8) start absorbing directly at
//! lane `k / 8` without staging rows into a zeroed tile.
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
const Lanes4 = keccak.Lanes4;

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

/// Arguments to `hash_many_padded`: each input is `zero_prefix_bytes` zero bytes followed by
/// `row_bytes - row_skip_bytes` bytes starting at `row_skip_bytes` within each `row_bytes`-byte
/// row of `data`, continued from `state` (which has absorbed whole blocks).
pub const Padded = struct {
    data: []const u8,
    row_bytes: u64,
    row_skip_bytes: u32 = 0,
    zero_prefix_bytes: u32,
    state: *const State,
    target: []Digest,
};

/// Keccak-256 of `data` split into inputs of `length_bytes` bytes, continued from `state`,
/// which every input shares and which has absorbed whole blocks. One digest per input, into
/// `target`. Upstream: `hash_many_from_state`.
pub fn hash_many_from_state(
    data: []const u8,
    length_bytes: u64,
    state: *const State,
    target: []Digest,
) void {
    hash_many_padded(.{
        .data = data,
        .row_bytes = length_bytes,
        .zero_prefix_bytes = 0,
        .state = state,
        .target = target,
    });
}

/// Keccak-256 of `data` split into inputs of `length` bytes. Upstream: `hash_many`.
pub fn hash_many(data: []const u8, length: u64, target: []Digest) void {
    assert(data.len == target.len * length);
    if (instructions.tier != .portable and length == 2 * reference.digest_bytes) {
        hash_many_pairs_avx2(data, target);
        return;
    }
    const zero: State = @splat(0);
    hash_many_from_state(data, length, &zero, target);
}

/// Keccak-256 of `target.len` inputs, each `zero_prefix_bytes` zeros (a multiple of 8, below
/// `rate_bytes`) followed by `row_bytes - row_skip_bytes` bytes from each `row_bytes`-byte row of
/// `data`, continued from `state`.
pub fn hash_many_padded(args: Padded) void {
    const stride: usize = @intCast(args.row_bytes);
    const skip: usize = args.row_skip_bytes;
    assert(args.data.len == args.target.len * stride);
    assert(skip <= stride);
    assert(skip == 0 or args.zero_prefix_bytes == 0);
    assert(skip % 8 == 0);
    assert(args.zero_prefix_bytes < rate_bytes);
    assert(args.zero_prefix_bytes % 8 == 0);
    if (instructions.tier == .portable) {
        return hash_many_padded_scalar(args);
    }
    const groups = args.target.len / way;
    for (0..groups) |group| {
        const inputs = args.data[group * way * stride ..][0 .. way * stride];
        hash_group_padded(.{
            .inputs = inputs.ptr + skip,
            .stride_bytes = args.row_bytes,
            .length_bytes = args.row_bytes - skip,
            .zero_lanes = args.zero_prefix_bytes / 8,
            .state = args.state,
            .out = args.target[group * way ..][0..way],
        });
    }
    const done = groups * way;
    hash_many_padded_scalar(.{
        .data = args.data[done * stride ..],
        .row_bytes = args.row_bytes,
        .row_skip_bytes = args.row_skip_bytes,
        .zero_prefix_bytes = args.zero_prefix_bytes,
        .state = args.state,
        .target = args.target[done..],
    });
}

/// One input at a time, each a sponge continued from `state`.
pub fn hash_many_from_state_scalar(
    data: []const u8,
    length_bytes: u64,
    state: *const State,
    target: []Digest,
) void {
    hash_many_padded_scalar(.{
        .data = data,
        .row_bytes = length_bytes,
        .zero_prefix_bytes = 0,
        .state = state,
        .target = target,
    });
}

/// Scalar twin of `hash_many_padded`: one input at a time.
pub fn hash_many_padded_scalar(args: Padded) void {
    const stride: usize = @intCast(args.row_bytes);
    const skip: usize = args.row_skip_bytes;
    assert(args.data.len == args.target.len * stride);
    assert(skip <= stride);
    assert(skip == 0 or args.zero_prefix_bytes == 0);
    assert(args.zero_prefix_bytes < rate_bytes);
    assert(args.zero_prefix_bytes % 8 == 0);
    const length = stride - skip;
    for (args.target, 0..) |*digest, index| {
        var st = args.state.*;
        const bytes = std.mem.asBytes(&st)[0..rate_bytes];
        const input = args.data[index * stride + skip ..][0..length];
        var pos: usize = args.zero_prefix_bytes;
        var offset: usize = 0;
        while (pos + (length - offset) >= rate_bytes) {
            const take = rate_bytes - pos;
            for (bytes[pos..rate_bytes], input[offset..][0..take]) |*slot, byte| slot.* ^= byte;
            reference.keccak_f(&st);
            offset += take;
            pos = 0;
        }
        const tail = input[offset..];
        for (bytes[pos..][0..tail.len], tail) |*slot, byte| slot.* ^= byte;
        bytes[pos + tail.len] ^= reference.pad_first;
        bytes[rate_bytes - 1] ^= reference.pad_last;
        reference.keccak_f(&st);
        digest.* = reference.digest_of(&st);
    }
}

/// Specialized four-way Merkle pair hash: 64-byte inputs from the zero state.
fn hash_many_pairs_avx2(data: []const u8, target: []Digest) void {
    const pair_bytes = 2 * reference.digest_bytes;
    const groups = target.len / way;
    {
        @setRuntimeSafety(false);
        const zero: Lanes4 = @splat(0);
        const pad_lane: Lanes4 = @splat(reference.pad_first);
        const end_lane: Lanes4 = @splat(end_bit);
        for (0..groups) |group| {
            const base = data.ptr + group * way * pair_bytes;
            var st: [reference.state_lanes]Lanes4 = @splat(zero);
            inline for (0..2) |half| {
                var rows: [way]Lanes4 = undefined;
                inline for (0..way) |l| {
                    const ptr: *align(1) const [4]u64 =
                        @ptrCast(base + l * pair_bytes + 32 * half);
                    rows[l] = ptr.*;
                }
                const cols = keccak.transpose4(rows);
                inline for (0..4) |k| st[4 * half + k] = cols[k];
            }
            st[8] = pad_lane;
            st[rate_lanes - 1] = end_lane;
            keccak.permute_lanes4_first_row(&st);
            store_digests(&st, target[group * way ..][0..way]);
        }
    }
    const done = groups * way;
    if (done < target.len) {
        const zero: State = @splat(0);
        hash_many_from_state_scalar(data[done * pair_bytes ..], pair_bytes, &zero, target[done..]);
    }
}

const GroupPadded = struct {
    inputs: [*]const u8,
    stride_bytes: u64,
    length_bytes: u64,
    zero_lanes: u32,
    state: *const State,
    out: *[way]Digest,
};

/// Four inputs of `zero_lanes * 8` leading zero bytes followed by `length_bytes` bytes spaced
/// `stride_bytes` apart in `inputs`, kept in lane-major `[25]Lanes4` across every block.
/// Upstream: `hash_group`.
fn hash_group_padded(group: GroupPadded) void {
    @setRuntimeSafety(false);
    const stride: usize = @intCast(group.stride_bytes);
    const length: usize = @intCast(group.length_bytes);
    var st: [reference.state_lanes]Lanes4 = undefined;
    inline for (0..reference.state_lanes) |i| st[i] = @splat(group.state[i]);
    var lane: usize = group.zero_lanes;
    var offset: usize = 0;
    while (lane * 8 + (length - offset) >= rate_bytes) {
        const take = rate_lanes - lane;
        absorb_lanes(&st, .{
            .first_lane = @intCast(lane),
            .count = @intCast(take),
            .inputs = group.inputs,
            .stride = group.stride_bytes,
            .offset = @intCast(offset),
        });
        keccak.permute_lanes4(&st);
        offset += take * 8;
        lane = 0;
    }
    const tail = length - offset;
    const words = tail / 8;
    const part = tail % 8;
    absorb_lanes(&st, .{
        .first_lane = @intCast(lane),
        .count = @intCast(words),
        .inputs = group.inputs,
        .stride = group.stride_bytes,
        .offset = @intCast(offset),
    });
    const pad_lane = lane + words;
    if (part > 0) {
        var partial: [way]u64 = undefined;
        const at = offset + 8 * words;
        inline for (0..way) |l| {
            var bytes: [8]u8 = @splat(0);
            for (0..part) |b| bytes[b] = group.inputs[l * stride + at + b];
            partial[l] = std.mem.readInt(u64, &bytes, .little);
        }
        st[pad_lane] ^= partial;
    }
    st[pad_lane] ^= @splat(@as(u64, reference.pad_first) << @intCast(8 * part));
    st[rate_lanes - 1] ^= @splat(end_bit);
    keccak.permute_lanes4_first_row(&st);
    store_digests(&st, group.out);
}

const Absorb = struct {
    first_lane: u32,
    count: u32,
    inputs: [*]const u8,
    stride: u64,
    offset: u64,
};

/// XOR `absorb.count` words of each of the four inputs from `absorb.offset` on into
/// `st[absorb.first_lane..]`, four words at a time via a 4x4 YMM transpose.
inline fn absorb_lanes(st: *[reference.state_lanes]Lanes4, absorb: Absorb) void {
    @setRuntimeSafety(false);
    const first_lane: usize = absorb.first_lane;
    const count: usize = absorb.count;
    const stride: usize = @intCast(absorb.stride);
    const offset: usize = @intCast(absorb.offset);
    var w: usize = 0;
    while (w + 4 <= count) : (w += 4) {
        var rows: [way]Lanes4 = undefined;
        inline for (0..way) |l| {
            const ptr: *align(1) const [4]u64 =
                @ptrCast(absorb.inputs + l * stride + offset + 8 * w);
            rows[l] = ptr.*;
        }
        const cols = keccak.transpose4(rows);
        inline for (0..4) |k| st[first_lane + w + k] ^= cols[k];
    }
    while (w < count) : (w += 1) {
        var words: [way]u64 = undefined;
        inline for (0..way) |l| {
            const ptr: *align(1) const u64 =
                @ptrCast(absorb.inputs + l * stride + offset + 8 * w);
            words[l] = ptr.*;
        }
        st[first_lane + w] ^= words;
    }
}

/// Transpose the four digest lanes of `st` into four contiguous 32-byte digests in `out`.
inline fn store_digests(st: *const [reference.state_lanes]Lanes4, out: *[way]Digest) void {
    @setRuntimeSafety(false);
    const rows = keccak.transpose4(.{ st[0], st[1], st[2], st[3] });
    inline for (0..way) |l| {
        const words: [4]u64 = rows[l];
        out[l].bytes = std.mem.toBytes(words);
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
        for ([_]usize{ 0, 1, 7, 8, 64, 135, 136, 137, 200, 272, 376, 384, 512, 513 }) |length| {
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
                    var direct: [16]Digest = undefined;
                    hash_many(input, length, direct[0..count]);
                    for (want[0..count], direct[0..count]) |*a, *b| {
                        try std.testing.expectEqualSlices(u8, &a.bytes, &b.bytes);
                    }
                    const one = reference.keccak256(input[0..length]);
                    try std.testing.expectEqualSlices(u8, &one.bytes, &got[0].bytes);
                }
            }
        }
    }
    // Padded leaves: every leading zero-word count below the rate matches explicit zero bytes.
    var padded_buf: [16 * (rate_bytes + 512)]u8 = undefined;
    for ([_]u32{ 0, 8, 32, 56, 128 }) |zeros| {
        for ([_]usize{ 0, 8, 64, 128, 384, 448 }) |length| {
            const total = zeros + length;
            for ([_]usize{ 1, 4, 5, 12 }) |count| {
                const input = data[0 .. count * length];
                for (0..count) |i| {
                    @memset(padded_buf[i * total ..][0..zeros], 0);
                    const dst = padded_buf[i * total + zeros ..][0..length];
                    @memcpy(dst, input[i * length ..][0..length]);
                }
                var want: [16]Digest = undefined;
                var got_scalar: [16]Digest = undefined;
                var got: [16]Digest = undefined;
                const flat = padded_buf[0 .. count * total];
                hash_many_from_state_scalar(flat, total, &state, want[0..count]);
                const args: Padded = .{
                    .data = input,
                    .row_bytes = length,
                    .zero_prefix_bytes = zeros,
                    .state = &state,
                    .target = got_scalar[0..count],
                };
                hash_many_padded_scalar(args);
                var fast_args = args;
                fast_args.target = got[0..count];
                hash_many_padded(fast_args);
                for (want[0..count], got_scalar[0..count], got[0..count]) |*w, *s, *g| {
                    try std.testing.expectEqualSlices(u8, &w.bytes, &s.bytes);
                    try std.testing.expectEqualSlices(u8, &w.bytes, &g.bytes);
                }
            }
        }
    }
}

test "kernels: padded hash with row_skip_bytes matches stripped rows" {
    var random = generator.SplitMix64.init(0x736b6970);
    var data_words: [2048]u64 = undefined;
    random.fill(&data_words);
    const data = std.mem.sliceAsBytes(&data_words);
    var state: State = @splat(0);
    reference.keccak_f(&state);
    var packed_buf: [16 * 512]u8 = undefined;
    for ([_]u32{ 8, 16, 48 }) |skip| {
        for ([_]usize{ 64, 144, 384 }) |row_bytes| {
            const kept = row_bytes - skip;
            for ([_]usize{ 1, 4, 5, 12 }) |count| {
                const input = data[0 .. count * row_bytes];
                for (0..count) |i| {
                    const src = input[i * row_bytes + skip ..][0..kept];
                    @memcpy(packed_buf[i * kept ..][0..kept], src);
                }
                var want: [16]Digest = undefined;
                var got_scalar: [16]Digest = undefined;
                var got: [16]Digest = undefined;
                hash_many_from_state_scalar(
                    packed_buf[0 .. count * kept],
                    kept,
                    &state,
                    want[0..count],
                );
                const args: Padded = .{
                    .data = input,
                    .row_bytes = row_bytes,
                    .row_skip_bytes = skip,
                    .zero_prefix_bytes = 0,
                    .state = &state,
                    .target = got_scalar[0..count],
                };
                hash_many_padded_scalar(args);
                var fast_args = args;
                fast_args.target = got[0..count];
                hash_many_padded(fast_args);
                for (want[0..count], got_scalar[0..count], got[0..count]) |*w, *s, *g| {
                    try std.testing.expectEqualSlices(u8, &w.bytes, &s.bytes);
                    try std.testing.expectEqualSlices(u8, &w.bytes, &g.bytes);
                }
            }
        }
    }
}
