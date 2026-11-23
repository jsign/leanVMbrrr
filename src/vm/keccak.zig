//! The `KECCAK` glue: the lanes a state's thirteen cells hold, and the committed states `q_keccak`
//! holds for the Keccak reduction.
//!
//! The VM's `KECCAK` is Keccak-f[1600] of the 25 lanes thirteen cells hold, read and written each
//! in one of two layouts (`keccak_cell_lanes` of the verifier's layout). The committed column
//! `q_keccak` holds every step's input lanes and its state every `depth` rounds before the output,
//! a slot per lane and a word per step. The output is not committed.
//!
//! Upstream: `crates/stable_prover/lean_vm_core/src/keccak.rs`, and the semantics of
//! `commit_states` in `crates/stable_prover/keccak_gkr/src/witness.rs`, which computes the states
//! a block of steps at a time in a sliced form. Here a step's states come from the rounds
//! themselves, one step at a time. The reduction's own witness is the Keccak GKR port's.

const std = @import("std");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const verifier_layout = @import("../verifier/layout.zig");
const isa = @import("../isa/isa.zig");
const assert = stdx.assert;
const E = field.E;

pub const state_lanes = keccak.state_lanes;
pub const State = keccak.State;
pub const state_cells = isa.state_cells;

/// Rounds between two committed states. Upstream: `DEPTH`.
pub const depth = constants.keccak_depth;
/// The states a step commits: its input, then one every `depth` rounds before the output.
pub const segments = keccak.rounds / depth;
/// Slots a step's committed states occupy. Upstream: `SLOTS`.
pub const slots = state_lanes * segments;
/// `log2` of `q_keccak`'s slots a step, rounded up to a power of two. Upstream: `SLOT_LOG`.
pub const slot_log = stdx.log2_ceil(slots);
/// The fewest steps the reduction is sized for, one of its blocks. Upstream: `MIN_STEPS`.
pub const steps_min = 1 << constants.keccak_steps_log_min;

comptime {
    assert(keccak.rounds % depth == 0);
    assert(slots == verifier_layout.qkeccak_slots);
    assert((1 << slot_log) == verifier_layout.qkeccak_slots + verifier_layout.qkeccak_spare);
    assert(steps_min == 1 << verifier_layout.table_log_floors[verifier_layout.op_keccak]);
}

/// `log2` of the steps the reduction proves for `n` executed ones: the least power of two that
/// holds them, at least a block. Upstream: `n_steps_log`.
pub fn n_steps_log(n: u64) u32 {
    const result = @max(stdx.log2_ceil(n), constants.keccak_steps_log_min);
    assert(result >= constants.keccak_steps_log_min);
    assert(n <= @as(u64, 1) << @intCast(result));
    return result;
}

/// The 25 lanes the thirteen state cells hold in a layout. Upstream: `state_of_cells`.
pub fn state_of_cells(odd: bool, cells: *const [state_cells]E) State {
    var state: State = @splat(0);
    const lanes = if (odd) lanes_odd else lanes_even;
    for (lanes, cells) |cell_lanes, word| {
        if (cell_lanes.low) |lane| state[lane] = word.c0;
        if (cell_lanes.high) |lane| state[lane] = word.c1;
    }
    assert(lanes[0].high != null);
    assert(lanes[state_cells - 1].high.? == state_lanes - 1);
    return state;
}

/// The thirteen state cells holding 25 lanes in a layout, a free limb zero. Upstream:
/// `cells_of_state`.
pub fn cells_of_state(state: *const State, odd: bool) [state_cells]E {
    var cells: [state_cells]E = undefined;
    const lanes = if (odd) lanes_odd else lanes_even;
    for (&cells, lanes) |*cell, cell_lanes| {
        cell.* = .{
            .c0 = if (cell_lanes.low) |lane| state[lane] else 0,
            .c1 = if (cell_lanes.high) |lane| state[lane] else 0,
        };
    }
    assert(lanes.len == state_cells);
    assert(cells.len == state_cells);
    return cells;
}

const lanes_even = verifier_layout.keccak_cell_lanes(false);
const lanes_odd = verifier_layout.keccak_cell_lanes(true);

/// Rounds `first..first + count` of Keccak-f[1600], in place: `keccak_f` cut at a round.
pub fn rounds_apply(state: *State, options: struct { first: u32, count: u32 }) void {
    assert(options.first + options.count <= keccak.rounds);
    assert(options.count > 0);
    for (keccak.round_constants[options.first..][0..options.count]) |round_constant| {
        var c: [5]u64 = undefined;
        inline for (0..5) |x| {
            c[x] = state[x] ^ state[x + 5] ^ state[x + 10] ^ state[x + 15] ^ state[x + 20];
        }
        var d: [5]u64 = undefined;
        inline for (0..5) |x| d[x] = c[(x + 4) % 5] ^ std.math.rotl(u64, c[(x + 1) % 5], 1);
        inline for (0..state_lanes) |i| state[i] ^= d[i % 5];

        var b: [state_lanes]u64 = undefined;
        inline for (0..state_lanes) |i| {
            b[keccak.pi_lanes[i]] = std.math.rotl(u64, state[i], keccak.rho_offsets[i]);
        }
        inline for (0..5) |y| {
            inline for (0..5) |x| {
                const row = 5 * y;
                state[row + x] = b[row + x] ^ (~b[row + (x + 1) % 5] & b[row + (x + 2) % 5]);
            }
        }
        state[0] ^= round_constant;
    }
}

/// One step's committed states and its output: lane `l` of the state after `depth * m` rounds is
/// `committed[state_lanes * m + l]`, and `state` ends as the permutation's output.
pub fn step_states(state: *State, committed: *[slots]u64) void {
    for (0..segments) |segment| {
        committed[segment * state_lanes ..][0..state_lanes].* = state.*;
        rounds_apply(state, .{ .first = @intCast(segment * depth), .count = depth });
    }
    assert(committed.len == slots);
    assert(segments * depth == keccak.rounds);
}

/// The reduction's sizes. Its witness, every round's state of every step, is rebuilt from
/// `q_keccak`'s input states when it runs. Upstream: `Reduction`, whose `prove` is the Keccak GKR
/// port's.
pub const Reduction = struct {
    /// `log2` of the steps the reduction proves, padding steps included.
    log_steps: u32,
    /// The steps executed, which are the reduction's first ones.
    steps: u64,
};

test "vm: both cell layouts round trip, and the rounds cut keccak_f" {
    var state: State = undefined;
    for (&state, 0..) |*lane, i| lane.* = 0x1111 * (@as(u64, i) + 1);
    for ([_]bool{ false, true }) |odd| {
        const cells = cells_of_state(&state, odd);
        try std.testing.expectEqualSlices(u64, &state, &state_of_cells(odd, &cells));
    }
    var whole = state;
    keccak.keccak_f(&whole);
    var cut = state;
    var committed: [slots]u64 = undefined;
    step_states(&cut, &committed);
    try std.testing.expectEqualSlices(u64, &whole, &cut);
    try std.testing.expectEqualSlices(u64, &state, committed[0..state_lanes]);
    try std.testing.expectEqual(9, n_steps_log(0));
    try std.testing.expectEqual(10, n_steps_log(513));
}

/// What a `KECCAK` instruction writes, given the cells it reads. Upstream: `permute_cells`.
fn permute_cells(cells: *const [state_cells]E, layouts: struct {
    in_odd: bool,
    out_odd: bool,
}) [state_cells]E {
    var state = state_of_cells(layouts.in_odd, cells);
    keccak.keccak_f(&state);
    const result = cells_of_state(&state, layouts.out_odd);
    assert(result.len == state_cells);
    assert(state.len == state_lanes);
    return result;
}

test "vm: a padded message laid out in cells absorbs to its Keccak-256" {
    // Block `k`'s nine cells from cell `17k / 2`, XORed into the previous output, read and
    // written in the layout of each block's parity, the last written even.
    // Upstream: `layouts_absorb_a_message`.
    const lengths = [_]u32{ 0, 1, 64, 127, 135, 136, 137, 200, 271, 272, 300, 543, 1000 };
    var message: [1000]u8 = undefined;
    for (&message, 0..) |*byte, i| byte.* = @truncate(i * 7 + 3);
    for (lengths) |length| {
        const blocks = keccak.permutations(length);
        var padded: [8 * keccak.rate_bytes + 8]u8 = @splat(0);
        @memcpy(padded[0..length], message[0..length]);
        padded[length] ^= keccak.pad_first;
        padded[blocks * keccak.rate_bytes - 1] ^= keccak.pad_last;
        var state: [state_cells]E = @splat(E.zero);
        for (0..blocks) |k| {
            for (state[0..isa.rate_cells], 0..) |*cell, j| {
                const at = 16 * (17 * k / 2 + j);
                cell.* = cell.add(E.from_bytes(padded[at..][0..16]));
            }
            state = permute_cells(&state, .{
                .in_odd = k % 2 == 1,
                .out_odd = k + 1 < blocks and k % 2 == 0,
            });
        }
        var digest: [32]u8 = undefined;
        digest[0..16].* = state[0].to_bytes();
        digest[16..32].* = state[1].to_bytes();
        try std.testing.expectEqualSlices(u8, &keccak.keccak256(message[0..length]).bytes, &digest);
    }
}
