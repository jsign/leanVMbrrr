//! Keccak-f[1600] written once over a lane type: one state on `u64`, four states at once on
//! `@Vector(4, u64)`, one YMM register per state lane.
//!
//! Each round reads one state and writes the other, a whole output row at a time: its five
//! lanes, rotated by their rho from where pi takes them, then chi, then the row is stored and
//! folded into the next round's column parities. A row at a time keeps about sixteen values
//! live, which is what AVX2 has registers for.
//!
//! Upstream: `crates/keccak256/src/lanes.rs` (`permute`, `round`, `keccak_f_many`).

const std = @import("std");
const stdx = @import("../stdx.zig");
const reference = @import("../keccak.zig");
const instructions = @import("instructions.zig");
const generator = @import("generator.zig");
const assert = stdx.assert;
pub const state_lanes = reference.state_lanes;

pub const State = [state_lanes]u64;
/// Four states, lane `i` of each in one register.
pub const Lanes4 = @Vector(4, u64);
/// How many states the widest permutation of this tier takes at once. Upstream: `LANES`.
pub const states_at_once = 4;

/// The lane that pi sends to lane `x + 5y`: the inverse of `reference.pi_lanes`.
const pi_sources: [state_lanes]u8 = blk: {
    var sources: [state_lanes]u8 = undefined;
    for (reference.pi_lanes, 0..) |target, source| sources[target] = source;
    break :blk sources;
};

comptime {
    assert(reference.rounds % 2 == 0);
    // The first row, as upstream writes it out: lanes 0, 6, 12, 18 and 24.
    assert(pi_sources[0] == 0);
    assert(pi_sources[1] == 6);
    assert(pi_sources[4] == 24);
    assert(reference.rho_offsets[pi_sources[1]] == 44);
}

inline fn rotate_left(comptime Lane: type, lane: Lane, comptime count: u6) Lane {
    if (count == 0) return lane;
    if (Lane == u64) return std.math.rotl(u64, lane, count);
    // AVX2 has no 64-bit rotate, so a rotation is a pair of shifts; shift by 1 uses vpaddq.
    const left_shifted = if (count == 1) lane +% lane else lane << @splat(count);
    const right: u6 = @intCast(64 - @as(u32, count));
    return left_shifted | (lane >> @splat(right));
}

/// The 4x4 transpose of 64-bit words across four YMM registers: word `j` of `r[i]` becomes word
/// `i` of `result[j]`. Self-inverse.
pub inline fn transpose4(r: [4]Lanes4) [4]Lanes4 {
    const a0 = @shuffle(u64, r[0], r[1], [4]i32{ 0, -1, 2, -3 });
    const a1 = @shuffle(u64, r[0], r[1], [4]i32{ 1, -2, 3, -4 });
    const a2 = @shuffle(u64, r[2], r[3], [4]i32{ 0, -1, 2, -3 });
    const a3 = @shuffle(u64, r[2], r[3], [4]i32{ 1, -2, 3, -4 });
    return .{
        @shuffle(u64, a0, a2, [4]i32{ 0, 1, -1, -2 }),
        @shuffle(u64, a1, a3, [4]i32{ 0, 1, -1, -2 }),
        @shuffle(u64, a0, a2, [4]i32{ 2, 3, -3, -4 }),
        @shuffle(u64, a1, a3, [4]i32{ 2, 3, -3, -4 }),
    };
}

inline fn broadcast(comptime Lane: type, word: u64) Lane {
    if (Lane == u64) return word;
    return @splat(word);
}

/// One round from `a` into the first `rows` rows of `out`. `c` holds the column parities of `a`
/// on entry and, for a whole round, those of `out` on exit.
///
/// Upstream: `round`.
inline fn round_rows(
    comptime Lane: type,
    comptime rows: u32,
    a: *const [state_lanes]Lane,
    out: *[state_lanes]Lane,
    c: *[5]Lane,
    round_constant: u64,
) void {
    var d: [5]Lane = undefined;
    inline for (0..5) |x| d[x] = c[(x + 4) % 5] ^ rotate_left(Lane, c[(x + 1) % 5], 1);
    inline for (0..rows) |y| {
        // Row `y` of the output takes the lanes pi sends there, each rotated by its rho.
        var b: [5]Lane = undefined;
        inline for (0..5) |x| {
            const source = pi_sources[5 * y + x];
            const offset = reference.rho_offsets[source];
            b[x] = rotate_left(Lane, a[source] ^ d[source % 5], offset);
        }
        inline for (0..5) |x| {
            var lane = b[x] ^ (~b[(x + 1) % 5] & b[(x + 2) % 5]);
            if (y == 0 and x == 0) lane ^= broadcast(Lane, round_constant);
            out[5 * y + x] = lane;
            c[x] = if (y == 0) lane else c[x] ^ lane;
        }
    }
}

/// Rounds `start..end` (even bounds) of Keccak-f[1600], in pairs: one into each of two states.
///
/// Upstream: `permute`.
pub inline fn permute_range(
    comptime Lane: type,
    a: *[state_lanes]Lane,
    comptime start: u32,
    comptime end: u32,
) void {
    comptime {
        assert(start % 2 == 0);
        assert(end % 2 == 0);
        assert(start <= end and end <= reference.rounds);
    }
    if (start == end) return;
    var c: [5]Lane = undefined;
    inline for (0..5) |x| c[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
    var e: [state_lanes]Lane = undefined;
    var index: u32 = start;
    while (index < end) : (index += 2) {
        round_rows(Lane, 5, a, &e, &c, reference.round_constants[index]);
        round_rows(Lane, 5, &e, a, &c, reference.round_constants[index + 1]);
    }
    assert(index == end);
}

/// The 24 rounds, in pairs: one into each of two states.
///
/// Upstream: `permute`.
pub inline fn permute(comptime Lane: type, a: *[state_lanes]Lane) void {
    permute_range(Lane, a, 0, reference.rounds);
}

/// `permute` where only the first row of the result is read: the last round computes row 0
/// alone. Upstream: `permute_first_row`.
pub inline fn permute_first_row(comptime Lane: type, a: *[state_lanes]Lane) void {
    var c: [5]Lane = undefined;
    inline for (0..5) |x| c[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
    var e: [state_lanes]Lane = undefined;
    var index: u32 = 0;
    while (index < reference.rounds - 2) : (index += 2) {
        round_rows(Lane, 5, a, &e, &c, reference.round_constants[index]);
        round_rows(Lane, 5, &e, a, &c, reference.round_constants[index + 1]);
    }
    round_rows(Lane, 5, a, &e, &c, reference.round_constants[reference.rounds - 2]);
    round_rows(Lane, 1, &e, a, &c, reference.round_constants[reference.rounds - 1]);
}

/// Out-of-line 4-way full permutation, keeping caller registers free across blocks.
pub noinline fn permute_lanes4(a: *[state_lanes]Lanes4) void {
    @setRuntimeSafety(false);
    permute(Lanes4, a);
}

/// Out-of-line 4-way first-row permutation, for the final block of batched Keccak-256.
pub noinline fn permute_lanes4_first_row(a: *[state_lanes]Lanes4) void {
    @setRuntimeSafety(false);
    permute_first_row(Lanes4, a);
}

/// Keccak-f[1600] of one state, in the form the multi-way permutation takes.
///
/// Upstream: `keccak256::keccak_f`.
pub fn keccak_f(state: *State) void {
    permute(u64, state);
}

/// Load four states into lane-major `[25]Lanes4` via six 4x4 YMM transposes.
inline fn load_states_4(states: *const [states_at_once]State) [state_lanes]Lanes4 {
    @setRuntimeSafety(false);
    var lanes: [state_lanes]Lanes4 = undefined;
    inline for (0..6) |g| {
        const rows = [4]Lanes4{
            states[0][4 * g ..][0..4].*,
            states[1][4 * g ..][0..4].*,
            states[2][4 * g ..][0..4].*,
            states[3][4 * g ..][0..4].*,
        };
        const cols = transpose4(rows);
        inline for (0..4) |k| lanes[4 * g + k] = cols[k];
    }
    lanes[24] = .{ states[0][24], states[1][24], states[2][24], states[3][24] };
    return lanes;
}

/// Store lane-major `[25]Lanes4` back to four states via six 4x4 YMM transposes.
inline fn store_states_4(lanes: *const [state_lanes]Lanes4, states: *[states_at_once]State) void {
    @setRuntimeSafety(false);
    inline for (0..6) |g| {
        const rows = transpose4(.{
            lanes[4 * g],
            lanes[4 * g + 1],
            lanes[4 * g + 2],
            lanes[4 * g + 3],
        });
        inline for (0..4) |l| states[l][4 * g ..][0..4].* = rows[l];
    }
    inline for (0..states_at_once) |l| states[l][24] = lanes[24][l];
}

/// Keccak-f[1600] of four states.
pub fn keccak_f_4(states: *[states_at_once]State) void {
    if (instructions.tier == .portable) {
        for (states) |*state| reference.keccak_f(state);
        return;
    }
    var lanes = load_states_4(states);
    permute(Lanes4, &lanes);
    store_states_4(&lanes, states);
}

/// Keccak-f[1600] of four states, capturing the intermediate states after `mid` rounds in
/// `mid_out` and leaving the final 24-round states in `states`.
pub fn keccak_f_4_split(
    comptime mid: u32,
    states: *[states_at_once]State,
    mid_out: *[states_at_once]State,
) void {
    comptime assert(mid % 2 == 0 and mid <= reference.rounds);
    if (instructions.tier == .portable) {
        keccak_f_4_split_scalar(mid, states, mid_out);
        return;
    }
    var lanes = load_states_4(states);
    permute_range(Lanes4, &lanes, 0, mid);
    store_states_4(&lanes, mid_out);
    permute_range(Lanes4, &lanes, mid, reference.rounds);
    store_states_4(&lanes, states);
}

/// Scalar twin of `keccak_f_4_split`.
pub fn keccak_f_4_split_scalar(
    comptime mid: u32,
    states: *[states_at_once]State,
    mid_out: *[states_at_once]State,
) void {
    comptime assert(mid % 2 == 0 and mid <= reference.rounds);
    for (states, mid_out) |*state, *mid_state| {
        permute_range(u64, state, 0, mid);
        mid_state.* = state.*;
        permute_range(u64, state, mid, reference.rounds);
    }
}

/// Keccak-f[1600] of every state in place, four at a time, and the remainder one at a time.
///
/// Upstream: `keccak_f_many`.
pub fn keccak_f_many(states: []State) void {
    const groups = states.len / states_at_once;
    for (0..groups) |group| keccak_f_4(states[group * states_at_once ..][0..states_at_once]);
    for (states[groups * states_at_once ..]) |*state| keccak_f(state);
}

pub fn keccak_f_many_scalar(states: []State) void {
    for (states) |*state| reference.keccak_f(state);
}

test "kernels: Keccak-f on one lane and on four matches the reference" {
    var random = generator.SplitMix64.init(0x6b656363616b);
    // Every remainder of four, and the zero state first.
    for (0..11) |count| {
        var states: [11]State = undefined;
        for (&states) |*state| random.fill(state);
        if (count > 0) states[0] = @splat(0);
        var want = states;
        var single = states;
        keccak_f_many_scalar(want[0..count]);
        keccak_f_many(states[0..count]);
        for (single[0..count]) |*state| keccak_f(state);
        for (0..states.len) |i| {
            try std.testing.expectEqualSlices(u64, &want[i], &states[i]);
            try std.testing.expectEqualSlices(u64, &want[i], &single[i]);
        }
    }
}

test "kernels: Keccak-f of the zero state is the known answer" {
    // The first lanes of Keccak-f[1600] of the zero state, from the Keccak reference.
    var states: [4]State = @splat(@splat(0));
    keccak_f_4(&states);
    for (states) |state| {
        try std.testing.expectEqual(0xF1258F7940E1DDE7, state[0]);
        try std.testing.expectEqual(0x84D5CCF933C0478A, state[1]);
        try std.testing.expectEqual(0xEAF1FF7B5CECA249, state[24]);
    }
}

test "kernels: split four-way Keccak-f matches scalar twin and full reference" {
    var random = generator.SplitMix64.init(0x73706c6974);
    var input: [4]State = undefined;
    for (&input) |*state| random.fill(state);
    input[0] = @splat(0);
    var want_final = input;
    var want_mid: [4]State = undefined;
    keccak_f_4_split_scalar(12, &want_final, &want_mid);
    var got_final = input;
    var got_mid: [4]State = undefined;
    keccak_f_4_split(12, &got_final, &got_mid);
    var full = input;
    keccak_f_many_scalar(&full);
    for (0..4) |i| {
        try std.testing.expectEqualSlices(u64, &want_mid[i], &got_mid[i]);
        try std.testing.expectEqualSlices(u64, &want_final[i], &got_final[i]);
        try std.testing.expectEqualSlices(u64, &full[i], &got_final[i]);
    }
}
