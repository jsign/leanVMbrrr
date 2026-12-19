//! Bridge to the Keccak prover (`keccak_gkr`), single-PCS.
//!
//! The committed states of every `KECCAK` step are one column of leanVM's stacked `K` witness, a
//! lane per slot and a word per step, with no separate commitment: the input and the state after
//! every `keccak_depth` rounds before the output. The output is not committed.
//!
//! Upstream: `crates/prover/lean_vm_core/src/keccak.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const keccak = @import("../keccak.zig");
const verifier_layout = @import("../verifier/layout.zig");
const isa = @import("../isa/isa.zig");
const assert = stdx.assert;

pub const state_lanes = keccak.state_lanes;
pub const State = keccak.State;
pub const state_cells = isa.state_cells;

/// Rounds between two committed states. Upstream: `KECCAK_DEPTH`.
pub const depth = constants.keccak_depth;
/// The states a step commits: its input, then one every `depth` rounds before the output.
pub const segments = keccak.rounds / depth;
/// Slots a step's committed states occupy. Upstream: `SLOTS`.
pub const slots = state_lanes * segments;
/// `log2` of `q_keccak`'s slots a step, rounded up to a power of two. Upstream: `SLOT_LOG`.
pub const slot_log = stdx.log2_ceil(slots);
/// The fewest steps the reduction is sized for, one of its blocks. Upstream: `MIN_STEPS`.
pub const steps_min = 1 << constants.keccak_steps_log_min;
/// Cells one `KECCAK` row flushes. Upstream: `ROW_CELLS`.
pub const row_cells = verifier_layout.keccak_counts;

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

/// The reduction's sizes. Its witness, every round's state of every step, is rebuilt from
/// `q_keccak`'s input states when it runs. Upstream: `Reduction`.
pub const Reduction = struct {
    /// `log2` of the steps the reduction proves, padding steps included.
    log_steps: u32,
    /// The steps executed, which are the reduction's first ones.
    steps: u64,
};

test "vm: both cell layouts round trip" {
    var state: State = undefined;
    for (&state, 0..) |*lane, i| lane.* = 0x1111 * (@as(u64, i) + 1);
    for ([_]bool{ false, true }) |odd| {
        const cells = isa.keccak.cells_of_state(odd, &state);
        try std.testing.expectEqualSlices(u64, &state, &isa.keccak.state_of_cells(odd, &cells));
    }
    try std.testing.expectEqual(9, n_steps_log(0));
    try std.testing.expectEqual(10, n_steps_log(513));
}

test "vm: a padded message laid out in cells absorbs to its Keccak-256" {
    // Upstream: `blocks_absorb_a_message`.
    const lengths = [_]u32{ 0, 1, 64, 127, 135, 136, 137, 200, 271, 272, 300, 543, 1000 };
    var message: [1000]u8 = undefined;
    for (&message, 0..) |*byte, i| byte.* = @truncate(i * 7 + 3);
    for (lengths) |length| {
        const blocks = keccak.permutations(length);
        var padded: [8 * keccak.rate_bytes + 8]u8 = @splat(0);
        @memcpy(padded[0..length], message[0..length]);
        padded[length] ^= keccak.pad_first;
        padded[blocks * keccak.rate_bytes - 1] ^= keccak.pad_last;
        var state: State = @splat(0);
        for (0..blocks) |k| {
            var block_cells: [state_cells]isa.Limbs = @splat(.{ 0, 0 });
            for (0..isa.rate_cells) |c| {
                const at = 16 * (17 * k / 2 + c);
                block_cells[c] = .{
                    std.mem.readInt(u64, padded[at..][0..8], .little),
                    std.mem.readInt(u64, padded[at + 8 ..][0..8], .little),
                };
            }
            const lanes = isa.keccak.state_of_cells(k % 2 == 1, &block_cells);
            for (&state, lanes) |*s, l| s.* ^= l;
            keccak.keccak_f(&state);
        }
        var digest: [32]u8 = undefined;
        for (0..4) |i| std.mem.writeInt(u64, digest[8 * i ..][0..8], state[i], .little);
        try std.testing.expectEqualSlices(u8, &keccak.keccak256(message[0..length]).bytes, &digest);
    }
}
