//! K-valued columns stacked into one committed witness: columns laid end to end, largest first at
//! aligned offsets, into one multilinear `q` over K. An evaluation claim on column `i` at a point
//! becomes a claim on the stack at that point and the high-bit selector of the column's offset.
//!
//! Upstream: `crates/stable_prover/lean_vm_core/src/witness.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const field = @import("../field.zig");
const multilinear = @import("../verifier/multilinear.zig");
const assert = stdx.assert;
const K = field.K;

/// `log2` of the lanes a Merkle leaf holds, which is also WHIR's initial folding factor.
/// Upstream: `pcs::LOG_BATCH`.
pub const log_batch = constants.folding_factor_initial;

/// The most columns a stack is placed from.
pub const columns_max = 256;

/// Where a column sits in the stacked witness. A virtual column has no placement of its own:
/// either its words are committed inside another column (the KECCAK columns `q_keccak` carries),
/// or they are not committed at all (the KECCAK output lanes). Upstream: `Placement`, which marks
/// a virtual one with `n_vars = usize::MAX`.
pub const Placement = struct {
    n_vars: u32,
    offset: u64,

    pub const virtual: Placement = .{ .n_vars = std.math.maxInt(u32), .offset = 0 };

    pub fn is_virtual(placement: *const Placement) bool {
        const result = placement.n_vars == virtual.n_vars;
        if (result) assert(placement.offset == 0);
        if (!result) assert(placement.n_vars < 64);
        return result;
    }
};

/// The committed stack's shape. `mu` is the log size everything public is derived from, while
/// `n_lanes` counts the `2^(mu - log_batch)`-word lane blocks that carry data: the PCS commits
/// `committed_len()` words and never encodes the zero tail past them. Upstream: `StackShape`.
pub const StackShape = struct {
    mu: u32,
    n_lanes: u32,

    /// Words actually committed: the placed columns rounded up to a whole lane.
    pub fn committed_len(shape: *const StackShape) u64 {
        assert(shape.mu >= log_batch);
        assert(shape.n_lanes <= 1 << log_batch);
        return @as(u64, shape.n_lanes) << @intCast(shape.mu - log_batch);
    }
};

/// Per-column placements and the stack's shape from the columns' log sizes alone, largest first
/// at aligned offsets. A null kappa marks a virtual column. Depends only on lengths, so the
/// verifier can reconstruct it. Upstream: `placements_of`.
pub fn placements_of(kappas: []const ?u32, placements: []Placement) StackShape {
    assert(kappas.len == placements.len);
    assert(kappas.len <= columns_max);
    var committed: [columns_max]u32 = undefined;
    var committed_count: u32 = 0;
    for (kappas) |kappa| {
        const size = kappa orelse continue;
        committed[committed_count] = size;
        committed_count += 1;
    }
    var offsets: [columns_max]u64 = undefined;
    const placed_log = multilinear.stack_offsets(
        committed[0..committed_count],
        offsets[0..committed_count],
    );
    var placed: u64 = 0;
    var next: u32 = 0;
    for (kappas, placements) |kappa, *placement| {
        const n_vars = kappa orelse {
            placement.* = Placement.virtual;
            continue;
        };
        placement.* = .{ .n_vars = n_vars, .offset = offsets[next] };
        placed += @as(u64, 1) << @intCast(n_vars);
        next += 1;
    }
    // Floor at the PCS minimum: tiny witnesses zero-pad up. The columns tile from 0, so the
    // padding is the tail: round it up to a whole lane, and the lanes past that are never
    // committed at all.
    const mu = @max(placed_log, constants.stack_log_min);
    const lane_words = @as(u64, 1) << @intCast(mu - log_batch);
    const n_lanes: u32 = @intCast(@max(stdx.div_ceil(placed, lane_words), 1));
    const shape: StackShape = .{ .mu = mu, .n_lanes = n_lanes };
    assert(shape.committed_len() >= placed);
    assert(next == committed_count);
    return shape;
}

/// Carve the stack into one window per committed column, in column order, so that each column is
/// written in its final place. A virtual column gets an empty window: it is not in the stack.
/// Upstream: `split_stack`, which also checks that the columns tile from 0 with no gap.
pub fn split_stack(q: []K, placements: []const Placement, windows: [][]K) void {
    assert(placements.len == windows.len);
    assert(placements.len <= columns_max);
    var order: [columns_max]u32 = undefined;
    var order_count: u32 = 0;
    for (placements, windows, 0..) |*placement, *window, index| {
        if (placement.is_virtual()) {
            window.* = &.{};
            continue;
        }
        const size = @as(u64, 1) << @intCast(placement.n_vars);
        window.* = q[@intCast(placement.offset)..][0..@intCast(size)];
        // Insertion by offset: a column count is small.
        var position = order_count;
        while (position > 0 and placements[order[position - 1]].offset > placement.offset) {
            order[position] = order[position - 1];
            position -= 1;
        }
        order[position] = @intCast(index);
        order_count += 1;
    }
    var placed: u64 = 0;
    for (order[0..order_count]) |index| {
        // The stacked columns tile from 0 with no gap.
        assert(placements[index].offset == placed);
        placed += windows[index].len;
    }
    assert(placed <= q.len);
}

test "vm: placements cover the columns in the fewest lanes" {
    const lanes = 1 << log_batch;
    // A power-of-two total, one word over one, one just under, a virtual column in the middle,
    // and a stack far below the floor.
    // Upstream: `placements_cover_the_columns_in_the_fewest_lanes`.
    const cases = [_][]const ?u32{
        &.{ 20, 20 },
        &.{ 20, 20, 0 },
        &.{ 20, 19, 18, 17 },
        &.{ 21, null, 19, null, 15 },
        &.{ 3, 2 },
    };
    for (cases) |kappas| {
        var placed: u64 = 0;
        for (kappas) |kappa| {
            if (kappa) |k| placed += @as(u64, 1) << @intCast(k);
        }
        var placements: [8]Placement = undefined;
        const shape = placements_of(kappas, placements[0..kappas.len]);
        const lane_block = @as(u64, 1) << @intCast(shape.mu - log_batch);
        const mu = @max(stdx.log2_ceil(placed), constants.stack_log_min);
        try std.testing.expectEqual(mu, shape.mu);
        try std.testing.expect(shape.n_lanes >= 1 and shape.n_lanes <= lanes);
        try std.testing.expect(shape.committed_len() >= placed);
        try std.testing.expect(shape.committed_len() - placed < lane_block);
        try std.testing.expect(shape.committed_len() <= @as(u64, 1) << @intCast(shape.mu));
        for (placements[0..kappas.len]) |*placement| {
            if (placement.is_virtual()) continue;
            const end = placement.offset + (@as(u64, 1) << @intCast(placement.n_vars));
            try std.testing.expect(end <= shape.committed_len());
        }
    }
}
