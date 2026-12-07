//! The guest's witness for one child proof, and the opening shapes it shares with the guest's
//! constants.
//!
//! Upstream: `crates/aggregation/src/child.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const verifier = @import("../verifier/verifier.zig");
const merkle = @import("../verifier/merkle.zig");
const vm_layout = @import("../vm/layout.zig");
const cells = @import("cells.zig");
const hints_file = @import("hints.zig");
const assert = stdx.assert;
const E = field.E;
const Hints = hints_file.Hints;
const Layout = vm_layout.Layout;
const KappaSource = vm_layout.KappaSource;

/// The path bits a query's Merkle walk dispatches on at a time, the guest's `QW` (`walk_path`).
/// Upstream: `QUERY_WINDOW_BITS`.
pub const query_window_bits = 6;
/// The cells `decode_query_windows` holds a squeezed word's windows in, the guest's
/// `QUERY_WINDOWS_CAP`. Upstream: `QUERY_WINDOWS_CAP`.
pub const query_windows_cap = 27;
/// The guest's baked buffer caps, which the recorded guest is compiled with and `gen_verify`
/// admits against: a hinted shape can never outgrow the buffer the guest was compiled with.
/// Upstream: `MU_CAP`, `STREAM_CAP`.
pub const mu_cap = 40;
pub const stream_cap = 8192;

/// The deepest cap a level's paths are walked into: at most five levels below the near depth,
/// which is at most three for `queries_max` queries.
pub const cap_depth_max = 3 + query_window_bits - 1;

comptime {
    assert(query_window_bits == 6);
    assert(std.math.log2_int(u32, constants.queries_max) - (query_window_bits - 1) <= 3);
    assert(stream_cap >= verifier.stream_scalars_max);
}

/// The stacked WHIR opening of a `2^mu` stack at a rate: the verifier's configuration, then each
/// level's message columns after its folds and its Merkle tree's depth. `init` is false for a
/// shape no proof has. Upstream: `whir_levels`.
pub const WhirLevels = struct {
    config: verifier.WhirConfig,
    log_message_columns: [constants.whir_levels_max]u32,
    depth: [constants.whir_levels_max]u32,

    pub fn init(target: *WhirLevels, shape: struct { mu: u32, log_inv_rate: u32 }) bool {
        target.config = verifier.derive_config(.{
            .log_n = shape.mu,
            .log_inv_rate = shape.log_inv_rate,
        }) catch return false;
        const mu = shape.mu;
        const levels = target.config.levels;
        assert(levels <= constants.whir_levels_max);
        var columns = mu;
        for (0..levels) |level| {
            columns -= target.config.folds[level];
            target.log_message_columns[level] = columns;
            target.depth[level] = columns + target.config.log_inv_rates[level];
        }
        assert(target.config.queries.len == levels);
        return true;
    }
};

/// The depth of the cap a level's paths are walked into, which leaves the walked part whole
/// windows of `query_window_bits` bits: at least two levels deep, and from `log2(queries) - 5` to
/// five levels below that. Upstream: `merkle_cap_depth`.
pub fn merkle_cap_depth(tree: struct { queries: u32, depth: u32 }) u32 {
    const queries = tree.queries;
    const depth = tree.depth;
    assert(queries >= 1);
    const queries_log = std.math.log2_int_ceil(u32, queries);
    const near = @min(@max(queries_log -| (query_window_bits - 1), 2), depth);
    const result = depth - (depth - near) / query_window_bits * query_window_bits;
    assert(result <= depth);
    assert(result <= cap_depth_max);
    return result;
}

/// The guest's witness for verifying one child (`guests/lean_ethereum.py`), built from the layout
/// of an execution of the `2^log_bytecode`-instruction inner program at the sizes the `summary`
/// the verifier read out of the child's proof announces, and from what its replay read: the
/// scalars and each query's whole Merkle path. Nothing here says the child verifies: the guest's
/// run does. False for a child whose shape the guest does not take. Upstream: `gen_verify`.
pub fn gen_verify(
    hints: *Hints,
    log_bytecode: u32,
    summary: *const verifier.Summary,
) bool {
    var layout: Layout = undefined;
    vm_layout.layout_of(&layout, .{
        .log_bytecode = log_bytecode,
        .log_mem = summary.log_memory,
        .rows = summary.table_rows,
    });
    // The guest's buffers have fixed capacities, so its constants do not depend on a child's
    // shape. A child that verifies fits them.
    if (!fits(&layout, summary)) return false;
    const mu = layout.shape.mu;
    const scalars = summary.read.scalars;
    assert(scalars.len <= stream_cap);
    const stream = hints.reserve(.stream, stream_cap);
    for (stream[0..scalars.len], scalars) |*cell, scalar| cell.* = scalar;
    @memset(stream[scalars.len..], E.zero);
    // The table sumcheck's round count, which the guest certifies is the largest of the taus,
    // and every table's log height, which the guest certifies against its row count.
    var tau_max: u32 = 0;
    for (layout.taus) |tau| tau_max = @max(tau_max, tau);
    hints.push_one(.zc_tau_max, cells.count(tau_max));
    const table_logs = hints.reserve(.table_logs, layout.taus.len);
    for (table_logs, layout.taus) |*cell, tau| cell.* = cells.count(tau);
    col_group_order(hints, log_bytecode, &layout);
    block_group_order(hints, log_bytecode, &layout);
    var levels: WhirLevels = undefined;
    if (!levels.init(.{ .mu = mu, .log_inv_rate = summary.log_inv_rate })) return false;
    assert(levels.config.levels >= 1);
    const zeros = (@as(u32, 1) << constants.folding_factor_initial) - layout.shape.n_lanes;
    return merkle_hints(hints, &levels, zeros, summary.read.openings);
}

/// Whether each bus side stacks within `mu_cap` and the stream within `stream_cap`.
fn fits(layout: *const Layout, summary: *const verifier.Summary) bool {
    var kappas: [vm_layout.blocks_max]u32 = undefined;
    var offsets: [vm_layout.blocks_max]u64 = undefined;
    const sides = [3][]const vm_layout.Block{ &layout.push, &layout.pull, &layout.count };
    for (sides) |blocks| {
        for (blocks, kappas[0..blocks.len]) |*block, *kappa| kappa.* = block.kappa;
        const mu = verifier.stack_offsets(kappas[0..blocks.len], offsets[0..blocks.len]);
        if (mu > mu_cap) return false;
    }
    assert(sides[0].len == sides[1].len);
    assert(sides[2].len == vm_layout.count_blocks_count);
    return summary.read.scalars.len <= stream_cap;
}

/// The first column of each column group: a maximal run of committed columns, in compact order,
/// sharing one kappa source. The stacked order (descending kappa, then index) keeps a group's
/// columns consecutive, since any other column of equal kappa lies outside it. Upstream:
/// `col_groups`.
fn col_groups(sources: []const KappaSource, target: []u32) []const u32 {
    var count: u32 = 0;
    for (sources, 0..) |source, column| {
        if (column > 0 and source_equal(source, sources[column - 1])) continue;
        target[count] = @intCast(column);
        count += 1;
    }
    assert(count <= sources.len);
    if (sources.len > 0) assert(target[0] == 0);
    return target[0..count];
}

fn source_equal(a: KappaSource, b: KappaSource) bool {
    return a.source == b.source and a.adjustment == b.adjustment;
}

/// The group of `index`: the last group whose start is at most `index`. Upstream:
/// `partition_point(|&start| start <= index) - 1`.
fn group_of(groups: []const u32, index: u32) u32 {
    assert(groups.len > 0);
    assert(groups[0] <= index);
    var result: u32 = 0;
    for (groups, 0..) |start, group| {
        if (start > index) break;
        result = @intCast(group);
    }
    return result;
}

/// `count(g)` for each run of one group `g` in `groups`, in order, into the stream `name`: each
/// group must be one run. Upstream: `group_runs`, and the count check of its callers.
fn group_runs(hints: *Hints, name: hints_file.Name, input: struct {
    sequence: []const u32,
    groups_count: u32,
}) void {
    var runs: u32 = 0;
    for (input.sequence, 0..) |group, index| {
        if (index > 0 and input.sequence[index - 1] == group) continue;
        runs += 1;
    }
    // A group that came back after another would be named twice.
    assert(runs == input.groups_count);
    const slot = hints.reserve(name, runs);
    var count: u32 = 0;
    for (input.sequence, 0..) |group, index| {
        if (index > 0 and input.sequence[index - 1] == group) continue;
        slot[count] = cells.count(group);
        count += 1;
    }
    assert(count == runs);
}

/// The committed columns in their stacking order (from `placements_of`: descending kappa, then
/// index), each run of a column group named once. The guest certifies the order before it reads
/// claims by it. Upstream: `col_group_order`.
fn col_group_order(hints: *Hints, log_bytecode: u32, layout: *const Layout) void {
    const sources = vm_layout.col_kappa_sources(log_bytecode);
    var committed: [vm_layout.columns_count]u32 = undefined;
    var compact: [vm_layout.columns_count]KappaSource = undefined;
    var count: u32 = 0;
    for (sources, 0..) |source, column| {
        const present = source orelse continue;
        committed[count] = @intCast(column);
        compact[count] = present;
        count += 1;
    }
    assert(count <= vm_layout.columns_count);
    var starts: [vm_layout.columns_count]u32 = undefined;
    const groups = col_groups(compact[0..count], &starts);
    assert(groups.len >= 1);
    var stacked: [vm_layout.columns_count]u32 = undefined;
    for (stacked[0..count], 0..) |*index, position| index.* = @intCast(position);
    var offsets: [vm_layout.columns_count]u64 = undefined;
    for (offsets[0..count], committed[0..count]) |*offset, column| {
        offset.* = layout.placements[column].offset;
    }
    std.mem.sort(u32, stacked[0..count], offsets[0..count], offset_less);
    var sequence: [vm_layout.columns_count]u32 = undefined;
    for (sequence[0..count], stacked[0..count]) |*group, index| group.* = group_of(groups, index);
    group_runs(hints, .col_group_order, .{
        .sequence = sequence[0..count],
        .groups_count = @intCast(groups.len),
    });
}

fn offset_less(offsets: []const u64, a: u32, b: u32) bool {
    assert(a < offsets.len);
    assert(b < offsets.len);
    return offsets[a] < offsets[b];
}

/// Per bus side, its blocks in their stacking order (`leaf::layout`'s offsets), each run of a
/// block group named once: a group starts at a side's first block or where the kappa source
/// changes, so it never crosses a side. The guest certifies the native verifier's order
/// (descending kappa, then index) before it derives offsets from it. Upstream:
/// `block_group_order`.
fn block_group_order(hints: *Hints, log_bytecode: u32, layout: *const Layout) void {
    const blocks_max = vm_layout.blocks_max;
    const sides = [3][]const vm_layout.Block{ &layout.push, &layout.pull, &layout.count };
    var side_starts: [4]u32 = undefined;
    side_starts[0] = 0;
    for (sides, 0..) |blocks, side| {
        side_starts[side + 1] = side_starts[side] + @as(u32, @intCast(blocks.len));
    }
    assert(side_starts[3] == blocks_max);
    var sources: [blocks_max]KappaSource = undefined;
    vm_layout.block_kappa_sources(log_bytecode, &sources);
    var starts: [blocks_max]u32 = undefined;
    var groups_count: u32 = 0;
    for (sources, 0..) |source, block| {
        const side_start = std.mem.indexOfScalar(u32, &side_starts, @intCast(block)) != null;
        if (!side_start and source_equal(source, sources[block - 1])) continue;
        starts[groups_count] = @intCast(block);
        groups_count += 1;
    }
    // Each side starts a group of its own.
    assert(groups_count >= sides.len);
    var sequence: [blocks_max]u32 = undefined;
    for (sides, side_starts[0..3]) |blocks, side_start| {
        var kappas: [blocks_max]u32 = undefined;
        var offsets: [blocks_max]u64 = undefined;
        for (blocks, kappas[0..blocks.len]) |*block, *kappa| kappa.* = block.kappa;
        _ = verifier.stack_offsets(kappas[0..blocks.len], offsets[0..blocks.len]);
        var order: [blocks_max]u32 = undefined;
        for (order[0..blocks.len], 0..) |*index, position| index.* = @intCast(position);
        std.mem.sort(u32, order[0..blocks.len], offsets[0..blocks.len], offset_less);
        for (order[0..blocks.len], 0..) |index, position| {
            sequence[side_start + position] = group_of(starts[0..groups_count], side_start + index);
        }
    }
    group_runs(hints, .block_group_order, .{
        .sequence = &sequence,
        .groups_count = groups_count,
    });
}

/// The stacked WHIR opening's Merkle witness, per level, as the guest walks it (`opening_queries`):
/// the distinct query positions in increasing order, each with the first query sampling it, its
/// path's tie to the one before, its row (at level 0 past its `zeros`) and its siblings below the
/// cap. Then each other query with the one that opened its position, the cap's nodes and which of
/// them the queries reach. False for a path of another height or position than its tree's.
/// Upstream: `merkle_hints`.
fn merkle_hints(
    hints: *Hints,
    levels: *const WhirLevels,
    zeros: u32,
    openings: []const []const verifier.MerklePath,
) bool {
    const count = @min(levels.config.levels, @as(u32, @intCast(openings.len)));
    assert(count <= constants.phases_max);
    for (0..count) |level_index| {
        const level: u32 = @intCast(level_index);
        const queries = levels.config.queries[level];
        const depth = levels.depth[level];
        const ok = merkle_level(
            hints,
            .{ .level = level, .queries = queries, .depth = depth },
            zeros,
            openings[level],
        );
        if (!ok) return false;
    }
    return true;
}

const Cap = struct {
    nodes: *[2 << cap_depth_max]merkle.Node,
    active: *[2 << cap_depth_max]E,
    depth: u32,
};

fn merkle_level(
    hints: *Hints,
    tree: struct { level: u32, queries: u32, depth: u32 },
    zeros: u32,
    paths: []const verifier.MerklePath,
) bool {
    if (paths.len > constants.queries_max) return false;
    const cap_depth = merkle_cap_depth(.{ .queries = tree.queries, .depth = tree.depth });
    assert(cap_depth <= tree.depth);
    var by_position: [constants.queries_max]u32 = undefined;
    for (by_position[0..paths.len], 0..) |*slot, query| slot.* = @intCast(query);
    const SortCtx = struct {
        paths: []const verifier.MerklePath,
        fn less(ctx: @This(), a: u32, b: u32) bool {
            const ia = ctx.paths[a].leaf_index;
            const ib = ctx.paths[b].leaf_index;
            return ia < ib or (ia == ib and a < b);
        }
    };
    const order = by_position[0..paths.len];
    std.mem.sort(u32, order, SortCtx{ .paths = paths }, SortCtx.less);
    push_merkle_distinct(hints, tree.level, order, paths);
    var nodes: [2 << cap_depth_max]merkle.Node = undefined;
    var active: [2 << cap_depth_max]E = undefined;
    const cap_len = @as(u32, 2) << @intCast(cap_depth);
    @memset(nodes[0..cap_len], @splat(0));
    @memset(active[0..cap_len], E.zero);
    const cap: Cap = .{ .nodes = &nodes, .active = &active, .depth = cap_depth };
    var before: ?u64 = null;
    var run_start: u32 = 0;
    while (run_start < order.len) {
        const position = paths[order[run_start]].leaf_index;
        var run_end = run_start + 1;
        while (run_end < order.len and paths[order[run_end]].leaf_index == position) run_end += 1;
        const ok = merkle_run(
            hints,
            .{ .level = tree.level, .depth = tree.depth },
            zeros,
            .{ .cap = &cap, .before = &before, .paths = paths, .run = order[run_start..run_end] },
        );
        if (!ok) return false;
        run_start = run_end;
    }
    const cap_nodes = hints.reserve(.merkle_caps, @as(u64, 4) << @intCast(cap_depth));
    for (nodes[0..cap_len], 0..) |*node, index| {
        const digest: keccak.Digest = .{ .bytes = node.* };
        cap_nodes[2 * index ..][0..2].* = cells.hash_to_scalars(&digest);
    }
    hints.push(.merkle_cap_active, active[0..cap_len]);
    return true;
}

fn push_merkle_distinct(
    hints: *Hints,
    level: u32,
    order: []const u32,
    paths: []const verifier.MerklePath,
) void {
    assert(order.len <= paths.len);
    var runs: u32 = 0;
    var start: u32 = 0;
    while (start < order.len) {
        const position = paths[order[start]].leaf_index;
        start += 1;
        while (start < order.len and paths[order[start]].leaf_index == position) start += 1;
        runs += 1;
    }
    assert(runs <= order.len);
    if (level == 0) {
        hints.push(.merkle_distinct, &.{ cells.count(runs / 2), cells.count(runs % 2) });
    } else {
        hints.push_one(.merkle_distinct, cells.count(runs));
    }
}

fn merkle_run(
    hints: *Hints,
    tree: struct { level: u32, depth: u32 },
    zeros: u32,
    input: struct {
        cap: *const Cap,
        before: *?u64,
        paths: []const verifier.MerklePath,
        run: []const u32,
    },
) bool {
    const first = input.run[0];
    const opening = &input.paths[first];
    if (opening.siblings.len != tree.depth) return false;
    if (opening.leaf_index >> @intCast(tree.depth) != 0) return false;
    if (tree.level == 0 and zeros > opening.leaf.len) return false;
    const path_depth = tree.depth - input.cap.depth;
    const tie: u32 = if (input.before.*) |prev| blk: {
        const diff = opening.leaf_index ^ prev;
        assert(diff != 0);
        const parting: u32 = @intCast(std.math.log2_int(u64, diff));
        break :blk if (parting < path_depth) 2 + parting else 1;
    } else 0;
    input.before.* = opening.leaf_index;
    hints.push(.merkle_slots, &.{ cells.count(first), cells.count(tie) });
    push_leaf_row(hints, tree.level, zeros, opening.leaf);
    for (opening.siblings[0..path_depth]) |*sibling| {
        const digest: keccak.Digest = .{ .bytes = sibling.* };
        hints.push(.merkle_children, &cells.hash_to_scalars(&digest));
    }
    for (input.run[1..]) |repeat| {
        hints.push(.merkle_repeats, &.{ cells.count(repeat), cells.count(first) });
    }
    climb_cap(.{ .depth = tree.depth, .path_depth = path_depth }, input.cap, opening);
    return true;
}

fn push_leaf_row(
    hints: *Hints,
    level: u32,
    zeros: u32,
    leaf: []const @import("../field.zig").K,
) void {
    if (level == 0) {
        assert(zeros <= leaf.len);
        const words = leaf[zeros..];
        const row = hints.reserve(.merkle_leaf_rows, words.len);
        for (row, words) |*cell, word| cell.* = .{ .c0 = word.word, .c1 = 0 };
        return;
    }
    assert(leaf.len % 2 == 0);
    const row = hints.reserve(.merkle_leaf_rows, leaf.len / 2);
    for (row, 0..) |*cell, index| {
        cell.* = .{ .c0 = leaf[2 * index].word, .c1 = leaf[2 * index + 1].word };
    }
}

fn climb_cap(
    tree: struct { depth: u32, path_depth: u32 },
    cap: *const Cap,
    opening: *const verifier.MerklePath,
) void {
    assert(opening.siblings.len == tree.depth);
    var node = merkle.hash_leaf(opening.leaf);
    var index: u64 = (@as(u64, 1) << @intCast(tree.depth)) + opening.leaf_index;
    for (opening.siblings, 0..) |*sibling, height| {
        const sibling_digest: keccak.Digest = .{ .bytes = sibling.* };
        const right = index & 1 == 1;
        const left_digest = if (right) sibling_digest else node;
        const right_digest = if (right) node else sibling_digest;
        if (height >= tree.path_depth) {
            cap.nodes[@intCast(index)] = node.bytes;
            cap.nodes[@intCast(index ^ 1)] = sibling.*;
            cap.active[@intCast(index)] = E.one;
        }
        node = merkle.hash_pair(.{ .left = &left_digest.bytes, .right = &right_digest.bytes });
        index >>= 1;
    }
    assert(index == 1);
    cap.nodes[1] = node.bytes;
}

test "aggregation: a cap leaves whole windows below it" {
    try std.testing.expectEqual(2, merkle_cap_depth(.{ .queries = 1, .depth = 2 }));
    try std.testing.expectEqual(2, merkle_cap_depth(.{ .queries = 4, .depth = 20 }));
    try std.testing.expectEqual(3, merkle_cap_depth(.{ .queries = 256, .depth = 21 }));
    try std.testing.expectEqual(8, merkle_cap_depth(.{ .queries = 256, .depth = 20 }));
    try std.testing.expectEqual(1, merkle_cap_depth(.{ .queries = 100, .depth = 1 }));
}
