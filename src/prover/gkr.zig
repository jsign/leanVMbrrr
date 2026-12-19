//! The bus's grand products by GKR: the push, pull and count trees in one batched pass, reducing
//! each root to a claim on its leaves at one point `zeta`.
//!
//! Two binary levels are contracted at a time, a node being the product of its four
//! grandchildren: `V_i(x) = prod_{a,b} V_{i-2}(a, b, x)`. A claim on `V_i(r)` is the sum over `x`
//! of `eq(r, x) * prod_{a,b} V_{i-2}(a, b, x)`, which a sumcheck reduces to the four values
//! `V_{i-2}(a, b, chi)`, the trees' sumchecks batched by a combiner `lambda`. The prover sends
//! them, and two challenges `(u_0, u_1)` combine them into the next claim `V_{i-2}(u_0, u_1, chi)`.
//! An odd-depth tree starts with one binary layer.
//!
//! A level is held as rows of four children, row `x` holding `V_{i-2}(., ., x)`, and only as the
//! prefix that covers its explicit nodes: every row past it is the identity. Runs of leaves known
//! to be the identity, a table's padding rows, are skipped too: a pair of identity rows adds only
//! its eq weight to a round polynomial's constant, which never travels, and folds to an identity
//! row, which is written and not computed. A round's fold writes the next round's message in the
//! same pass, from the rows it has just folded.
//!
//! Memory: the caller pushes the leaves with the two levels above them (`Leaves`). The levels
//! above go on the arena level by level, so the one a layer reads is on top when the layer runs,
//! and goes when it is done. A fold writes into a buffer of half the rows and back, so no two
//! workers write where another reads.
//!
//! Upstream: `crates/prover/lean_vm_core/src/gkr.rs`, its scalar kernels: the
//! `vertical` ones need VPCLMULQDQ.

const std = @import("std");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const field = @import("../field.zig");
const multilinear = @import("../primitives/multilinear.zig");
const verifier_bus = @import("../verifier/bus.zig");
const vm_layout = @import("../vm/layout.zig");
const ProverState = @import("transcript.zig");
const Pool = @import("../parallel/pool.zig");
const Arena = @import("../memory/arena.zig");
const pcs = @import("../pcs/pcs.zig");
const kernel = @import("../kernels/prover_field.zig");
const streaming = @import("../kernels/prover_stream.zig");
const eq = @import("eq.zig");
const two_rounds = @import("gkr_two_rounds.zig");
const assert = stdx.assert;
const E = field.E;
const Element = kernel.Element;
const Unreduced = kernel.Unreduced;

pub const trees_count = constants.bus_trees_count;
/// The deepest leaf cube of a side.
pub const depth_max = verifier_bus.depth_max;
/// Levels a tree has: one every two binary levels, the leaves and the top included.
const levels_max = depth_max / 2 + 1;
/// The most runs of identity leaves a tree has: one per block.
pub const runs_max = @max(vm_layout.side_blocks_count, vm_layout.count_blocks_count);
/// Rows below which a pass stays on the calling thread. Upstream: `PAR_THRESHOLD`.
const serial_rows_below = 1 << 11;
/// Output pairs per task of a fold, staged before they are published. Upstream: `PAIRS`.
const fold_task_pairs = 16;
/// Pairs per task of a pass that only sums its message. Upstream: `window_rows`' most.
const message_task_pairs = 256;
/// Rows per task of `next_level`. Upstream: `ROWS`.
const level_task_rows = 1 << 9;

comptime {
    assert(trees_count == 3);
    assert(fold_task_pairs % 2 == 0);
}

pub const Range = struct { start: u64, end: u64 };

/// Sorted, disjoint runs of rows known to be the identity.
pub const Runs = struct {
    ranges: [runs_max]Range,
    count: u32,

    pub const none: Runs = .{ .ranges = undefined, .count = 0 };

    pub fn push(runs: *Runs, range: Range) void {
        assert(runs.count < runs_max);
        assert(range.start < range.end);
        if (runs.count > 0) assert(runs.ranges[runs.count - 1].end <= range.start);
        runs.ranges[runs.count] = range;
        runs.count += 1;
    }

    pub fn slice(runs: *const Runs) []const Range {
        assert(runs.count <= runs_max);
        if (runs.count > 0) assert(runs.ranges[0].start < runs.ranges[0].end);
        return runs.ranges[0..runs.count];
    }

    /// The rows `shift` binary levels up whose children are all in a run. Upstream: `coarsen`.
    pub fn coarsen(runs: *const Runs, shift: u32) Runs {
        assert(shift < 64);
        var result = none;
        for (runs.slice()) |range| {
            const coarse: Range = .{
                .start = stdx.div_ceil(range.start, @as(u64, 1) << @intCast(shift)),
                .end = range.end >> @intCast(shift),
            };
            if (coarse.start < coarse.end) result.push(coarse);
        }
        assert(result.count <= runs.count);
        return result;
    }
};

/// A range split at the edges of runs into maximal pieces, each tagged with whether a run covers
/// it. Upstream: `runs`.
pub const Pieces = struct {
    runs: []const Range,
    next_run: u64,
    at: u64,
    end: u64,

    pub const Piece = struct { range: Range, ones: bool };

    pub fn init(range: Range, runs: []const Range) Pieces {
        assert(range.start <= range.end);
        var first: u64 = 0;
        while (first < runs.len and runs[@intCast(first)].end <= range.start) first += 1;
        assert(first <= runs.len);
        return .{ .runs = runs, .next_run = first, .at = range.start, .end = range.end };
    }

    pub fn next(pieces: *Pieces) ?Piece {
        assert(pieces.next_run <= pieces.runs.len);
        if (pieces.at >= pieces.end) return null;
        var piece: Piece = .{ .range = .{ .start = pieces.at, .end = pieces.end }, .ones = false };
        if (pieces.next_run < pieces.runs.len) {
            const run = pieces.runs[@intCast(pieces.next_run)];
            if (run.start <= pieces.at) {
                piece.range.end = @min(run.end, pieces.end);
                piece.ones = true;
                pieces.next_run += 1;
            } else {
                piece.range.end = @min(run.start, pieces.end);
            }
        }
        assert(piece.range.end > piece.range.start);
        pieces.at = piece.range.end;
        return piece;
    }
};

/// A tree's leaves, with the two levels above them, which the leaf builder forms while the
/// leaves are in cache, and its runs of identity leaves. Each level holds its `count` nodes and
/// room for the identity up to a whole row of four. Upstream: `Leaves`.
pub const Leaves = struct {
    values: []E,
    count: u64,
    /// `fours[i]` the product of `values[4i..4i + 4]`, `sixteens[i]` of `fours[4i..4i + 4]`, an
    /// incomplete last tuple padded with the identity.
    fours: []E,
    sixteens: []E,
    ones: Runs,

    /// The room a level of `count` nodes takes: whole rows of four, one at least.
    pub fn capacity(count: u64) u64 {
        const result = @max(4, stdx.div_ceil(count, 4) * 4);
        assert(result >= count);
        assert(result % 4 == 0);
        return result;
    }
};

/// One level of a tree: its explicit nodes, the rest the identity.
const Level = struct {
    values: []E,
    count: u64,

    fn of(values: []E, count: u64) Level {
        assert(count >= 1);
        assert(values.len >= Leaves.capacity(count));
        return .{ .values = values, .count = count };
    }
};

/// Arena marks captured just before pushing `fours` and `sixteens`, so `prove_products` can
/// release each prebuilt level once the layer above it finishes.
pub const LevelMarks = struct {
    fours: Arena.Mark,
    sixteens: Arena.Mark,
};

/// Prove the bus's grand products as one batched radix-four GKR: push, pull, then count. Push
/// and pull have one product by construction, so one root is sent for both, then the count's.
/// `leaves[t]` is tree `t`'s leaves, at most `2^mu`, the identity past them; the folds overwrite
/// them. `point` takes the point the claims end on, `mu` coordinates. Returns every tree's value
/// there. Upstream: `prove_products`.
pub fn prove_products(
    context: *const pcs.Context,
    leaves: *const [trees_count]Leaves,
    prebuilt: LevelMarks,
    point: []E,
) [trees_count]E {
    const mu: u32 = @intCast(point.len);
    assert(mu <= depth_max);
    for (leaves) |*tree| {
        assert(tree.count >= 1);
        assert(tree.count <= @as(u64, 1) << @intCast(mu));
    }
    const arena = context.arena;
    assert(prebuilt.fours.used <= prebuilt.sixteens.used);
    assert(prebuilt.sixteens.used <= arena.used);
    defer arena.release(prebuilt.fours);
    // Levels `0, 2, 4, ...` of each tree, as nodes, up to the top, which has one node, or two
    // when `mu` is odd.
    var levels: [levels_max][trees_count]Level = undefined;
    var marks: [levels_max]Arena.Mark = undefined;
    marks[1] = prebuilt.fours;
    marks[2] = prebuilt.sixteens;
    const top = mu / 2;
    for (&levels[0], leaves) |*level, *tree| level.* = .of(tree.values, tree.count);
    for (1..top + 1) |index| {
        if (index > 2) marks[index] = arena.mark();
        for (&levels[index], levels[index - 1], leaves) |*level, below, *tree| {
            const count = stdx.div_ceil(below.count, 4);
            if (index <= 2) {
                level.* = .of(if (index == 1) tree.fours else tree.sixteens, count);
                continue;
            }
            level.* = .of(arena.push(E, Leaves.capacity(count)), count);
            next_level(context.pool, below, level.*);
        }
    }
    var values = roots(context.state, &levels[top], mu);
    var point_count: u32 = 0;
    if (mu % 2 == 1) {
        binary_layer(context.state, &levels[top]);
        point[0] = context.state.sample();
        for (&values, levels[top]) |*value, level| {
            const high = if (level.count > 1) level.values[1] else E.one;
            value.* = multilinear.interp(.{ .low = level.values[0], .high = high, .at = point[0] });
        }
        point_count = 1;
    }
    var index = top;
    while (index > 0) {
        index -= 1;
        // Release the level above (including prebuilt `sixteens` and `fours`) before this layer
        // pushes its spare buffer.
        arena.release(marks[index + 1]);
        layer(context, .{
            .levels = &levels[index],
            .leaves = leaves,
            .shift = 2 * index + 2,
            .point = point,
            .point_count = point_count,
        }, &values);
        point_count += 2;
    }
    assert(point_count == mu);
    return values;
}

/// Each tree's root, sent: push and pull's once, as they must agree, then the count's.
fn roots(state: *ProverState, tops: *const [trees_count]Level, mu: u32) [trees_count]E {
    var result: [trees_count]E = undefined;
    for (&result, tops) |*root, level| {
        // Even depth leaves one node at the top, odd depth two.
        assert(level.count <= @as(u64, 1) << @intCast(mu % 2));
        root.* = level.values[0];
        if (level.count > 1) root.* = root.multiply(level.values[1]);
    }
    // Push and pull products must agree.
    assert(result[0].equal(result[1]));
    state.add_scalar(result[0]);
    state.add_scalar(result[2]);
    return result;
}

/// The root-most layer of an odd-depth tree, binary, its two children the top level, with no
/// sumcheck rounds. Its `lambda` is drawn as every layer's, though it batches nothing. The caller
/// samples `u_0`.
fn binary_layer(state: *ProverState, tops: *const [trees_count]Level) void {
    _ = state.sample();
    for (tops) |level| {
        assert(level.count >= 1);
        assert(level.count <= 2);
        const high = if (level.count > 1) level.values[1] else E.one;
        state.add_scalars(&.{ level.values[0], high });
    }
}

/// The level two above `below`: each row's product, an incomplete last row padded with the
/// identity. Upstream: `next_level`.
fn next_level(pool: *Pool, below: Level, target: Level) void {
    const rows = below.count / 4;
    assert(target.count == stdx.div_ceil(below.count, 4));
    const job: ProductsJob = .{ .values = below.values, .target = target.values };
    if (rows < serial_rows_below) {
        if (rows > 0) job.run(0, .{ .start = 0, .end = stdx.div_ceil(rows, level_task_rows) });
    } else {
        pool.for_each_range(stdx.div_ceil(rows, level_task_rows), &job, ProductsJob.run);
    }
    if (rows < target.count) {
        var tail: [4]E = @splat(E.one);
        const left = below.count - 4 * rows;
        assert(left < 4);
        @memcpy(tail[0..@intCast(left)], below.values[@intCast(4 * rows)..][0..@intCast(left)]);
        const pair = tail[0].multiply(tail[1]);
        target.values[@intCast(rows)] = pair.multiply(tail[2].multiply(tail[3]));
    }
}

const ProductsJob = struct {
    values: []const E,
    target: []E,

    fn run(job: *const ProductsJob, worker: u32, range: Pool.Range) void {
        assert(worker < Pool.workers_max);
        const rows = job.values.len / 4;
        const first = range.start * level_task_rows;
        const end = @min(range.end * level_task_rows, rows);
        assert(first <= end);
        const values = job.values[@intCast(4 * first)..@intCast(4 * end)];
        products_into(values, job.target[@intCast(first)..@intCast(end)]);
    }
};

/// `out[i]` the product of `values[4i..4i + 4]`, two rows at a time.
pub fn products_into(values: []const E, out: []E) void {
    assert(values.len == 4 * out.len);
    var row: u64 = 0;
    while (row + 2 <= out.len) : (row += 2) {
        const v = values[@intCast(4 * row)..][0..8];
        const halves = kernel.multiply4(
            .{ kernel.load(&v[0]), kernel.load(&v[2]), kernel.load(&v[4]), kernel.load(&v[6]) },
            .{ kernel.load(&v[1]), kernel.load(&v[3]), kernel.load(&v[5]), kernel.load(&v[7]) },
        );
        const products = kernel.multiply2(.{ halves[0], halves[2] }, .{ halves[1], halves[3] });
        kernel.store(&out[@intCast(row)], products[0]);
        kernel.store(&out[@intCast(row + 1)], products[1]);
    }
    if (row < out.len) {
        const v = values[@intCast(4 * row)..][0..4];
        out[@intCast(row)] = v[0].multiply(v[1]).multiply(v[2].multiply(v[3]));
    }
    assert(row + 1 >= out.len);
}

/// One tree's level as a layer's sumcheck holds it: rows of four children, the identity past
/// `rows`, and the runs of rows known to be the identity. Upstream: `QuaternaryLayerState`.
pub const LayerTree = struct {
    values: []E,
    rows: u64,
    ones: Runs,
    /// Where a fold writes: the next round's rows, then this round's buffer back.
    spare: []E,
};

/// The lines of pair `p` of `rows` rows in `values`, each child's line `[value at 0, value at 0 +
/// value at 1]`, an upper row past them the identity.
inline fn pair_lines(values: []const E, rows: u64, p: u64) [2][4]Element {
    assert(2 * p < rows);
    var low: [4]Element = undefined;
    var slope: [4]Element = undefined;
    const one = kernel.one;
    const lower = values[@intCast(8 * p)..][0..4];
    inline for (&low, &slope, 0..) |*g, *s, c| {
        g.* = kernel.load(&lower[c]);
        const upper = if (2 * p + 1 < rows) kernel.load(&values[@intCast(8 * p + 4 + c)]) else one;
        s.* = g.*.add(upper);
    }
    return .{ low, slope };
}

const LayerInput = struct {
    /// Each tree's level below the claim.
    levels: *const [trees_count]Level,
    leaves: *const [trees_count]Leaves,
    /// The binary levels from the leaves to the rows of `levels`.
    shift: u32,
    /// The claim's point in its first `point_count` coordinates; the layer writes the next ones.
    point: []E,
    point_count: u32,
};

/// Elements needed to hold `ceil(rows / 2)` folded rows of four children.
fn half_elements(rows: u64) u64 {
    assert(rows >= 1);
    const result = stdx.div_ceil(rows, 2) * 4;
    assert(result % 4 == 0);
    return result;
}

/// Elements needed to hold `ceil(rows / 4)` twice-folded rows of four children.
fn quarter_elements(rows: u64) u64 {
    assert(rows >= 1);
    const result = stdx.div_ceil(rows, 4) * 4;
    assert(result % 4 == 0);
    return result;
}

/// Tree indices sorted by descending row count so each tree's freed buffer can hold the next
/// tree's folded rows.
fn descending_rows(trees: *const [trees_count]LayerTree) [trees_count]u32 {
    var order: [trees_count]u32 = .{ 0, 1, 2 };
    if (trees[order[0]].rows < trees[order[1]].rows) std.mem.swap(u32, &order[0], &order[1]);
    if (trees[order[1]].rows < trees[order[2]].rows) std.mem.swap(u32, &order[1], &order[2]);
    if (trees[order[0]].rows < trees[order[1]].rows) std.mem.swap(u32, &order[0], &order[1]);
    assert(trees[order[0]].rows >= trees[order[1]].rows);
    assert(trees[order[1]].rows >= trees[order[2]].rows);
    return order;
}

/// One layer: the trees' claims `values` at the point become their children's at the next one,
/// `(u_0, u_1)` then the sumcheck's `chi`. Per layer: a grind and the combiner `lambda`, the
/// sumcheck rounds, the trees' children, then a grind and `(u_0, u_1)`.
fn layer(context: *const pcs.Context, input: LayerInput, values: *[trees_count]E) void {
    const rounds = input.point_count;
    assert(rounds + 2 <= input.point.len);
    const state = context.state;
    const arena = context.arena;
    const mark = arena.mark();
    defer arena.release(mark);
    var trees: [trees_count]LayerTree = undefined;
    for (&trees, input.levels, input.leaves) |*tree, level, *leaves| {
        const padded = Leaves.capacity(level.count);
        @memset(level.values[@intCast(level.count)..@intCast(padded)], E.one);
        tree.* = .{
            .values = level.values,
            .rows = padded / 4,
            .ones = leaves.ones.coarsen(input.shift),
            .spare = &.{},
        };
        assert(tree.rows <= @as(u64, 1) << @intCast(rounds));
    }
    const order = descending_rows(&trees);
    // When at least two trees have 2+ rows, push only one spare of the largest tree's folded size
    // and recycle the dead halves of the original buffers after folding round 0 one tree at a time.
    var shared_spare: ?[]E = null;
    if (rounds > 0 and trees[order[1]].rows >= 2) {
        shared_spare = arena.push(E, half_elements(trees[order[0]].rows));
    } else {
        for (&trees) |*tree| tree.spare = arena.push(E, half_elements(tree.rows));
    }
    const lambda = state.sample();
    var chi: [depth_max]E = undefined;
    sumcheck(context, &trees, .{
        .point = input.point[0..rounds],
        .lambda = lambda,
        .chi = chi[0..rounds],
        .shared_spare = shared_spare,
        .order = order,
    });
    var children: [trees_count][4]E = undefined;
    for (&children, &trees) |*four, *tree| {
        assert(tree.rows == 1);
        four.* = tree.values[0..4].*;
        state.add_scalars(four);
    }
    const u_0 = state.sample();
    const u_1 = state.sample();
    for (values, &children) |*value, four| {
        const low = multilinear.interp(.{ .low = four[0], .high = four[1], .at = u_0 });
        const high = multilinear.interp(.{ .low = four[2], .high = four[3], .at = u_0 });
        value.* = multilinear.interp(.{ .low = low, .high = high, .at = u_1 });
    }
    @memcpy(input.point[2..][0..rounds], chi[0..rounds]);
    input.point[0] = u_0;
    input.point[1] = u_1;
}

const SumcheckInput = struct {
    /// The claim's point: round `j` binds the lowest row variable, `point[j]`'s.
    point: []const E,
    lambda: E,
    chi: []E,
    /// When set, round 0 folds one tree at a time into `shared_spare` and dead value buffers, then
    /// partitions the remaining free halves as disjoint spares for all later rounds.
    shared_spare: ?[]E,
    order: [trees_count]u32,
};

/// A round's message of one tree: `[q(0) + q(1), c2, c3, c4]`, `q` its round polynomial without
/// the eq line of the round's own coordinate, which the verifier multiplies in.
const Message = [4]E;

/// Fold round 0 one tree at a time in descending size order so one spare of `max_t(half_t)`
/// suffices, then give every tree a non-overlapping spare inside the freed halves for round 1+.
fn fold_round_zero_shared(
    pool: *Pool,
    trees: *[trees_count]LayerTree,
    options: struct {
        shared_spare: []E,
        order: [trees_count]u32,
        weights: ?*const SplitEq,
        r: E,
    },
) [trees_count]Message {
    const a, const b, const c = options.order;
    const orig_a = trees[a].values;
    const orig_b = trees[b].values;
    const orig_c = trees[c].values;
    const half_a = half_elements(trees[a].rows);
    const half_b = half_elements(trees[b].rows);
    const half_c = half_elements(trees[c].rows);
    assert(options.shared_spare.len >= half_a);
    assert(orig_a.len >= half_b and orig_b.len >= half_c);

    var messages: [trees_count]Message = @splat(@splat(E.zero));
    trees[a].spare = options.shared_spare[0..@intCast(half_a)];
    messages[a] = pass(pool, trees, .{
        .weights = options.weights,
        .fold = options.r,
        .only_tree = a,
    })[a];
    trees[b].spare = orig_a[0..@intCast(half_b)];
    messages[b] = pass(pool, trees, .{
        .weights = options.weights,
        .fold = options.r,
        .only_tree = b,
    })[b];
    trees[c].spare = orig_b[0..@intCast(half_c)];
    messages[c] = pass(pool, trees, .{
        .weights = options.weights,
        .fold = options.r,
        .only_tree = c,
    })[c];

    // Partition the dead memory into three pairwise-disjoint spares for rounds 1..rounds-1.
    trees[a].spare = orig_a[@intCast(half_b)..];
    trees[b].spare = orig_b[@intCast(half_c)..];
    trees[c].spare = orig_c;
    assert(trees[a].spare.len >= half_elements(trees[a].rows));
    assert(trees[b].spare.len >= half_elements(trees[b].rows));
    assert(trees[c].spare.len >= half_elements(trees[c].rows));
    return messages;
}

/// Fold rounds 0 and 1 together one tree at a time in descending size order so one spare suffices,
/// then partition the freed value buffers into pairwise-disjoint spares for rounds 2+.
fn fold_round_zero_two_shared(
    pool: *Pool,
    trees: *[trees_count]LayerTree,
    options: struct {
        shared_spare: []E,
        order: [trees_count]u32,
        weights: ?*const SplitEq,
        r: [2]E,
    },
) [trees_count]two_rounds.RoundPair {
    const a, const b, const c = options.order;
    const orig_a = trees[a].values;
    const orig_b = trees[b].values;
    const orig_c = trees[c].values;
    const q_a = quarter_elements(trees[a].rows);
    const q_b = quarter_elements(trees[b].rows);
    const q_c = quarter_elements(trees[c].rows);
    assert(options.shared_spare.len >= q_a);
    assert(orig_a.len >= q_b and orig_b.len >= q_c);

    var pairs: [trees_count]two_rounds.RoundPair = undefined;
    trees[a].spare = options.shared_spare[0..@intCast(q_a)];
    pairs[a] = two_rounds.pass(pool, trees, .{
        .weights = options.weights,
        .fold = options.r,
        .only_tree = a,
    })[a];
    trees[b].spare = orig_a[0..@intCast(q_b)];
    pairs[b] = two_rounds.pass(pool, trees, .{
        .weights = options.weights,
        .fold = options.r,
        .only_tree = b,
    })[b];
    trees[c].spare = orig_b[0..@intCast(q_c)];
    pairs[c] = two_rounds.pass(pool, trees, .{
        .weights = options.weights,
        .fold = options.r,
        .only_tree = c,
    })[c];

    trees[a].spare = orig_a[@intCast(q_b)..];
    trees[b].spare = orig_b[@intCast(q_c)..];
    trees[c].spare = orig_c;
    assert(trees[a].spare.len >= half_elements(trees[a].rows));
    assert(trees[b].spare.len >= half_elements(trees[b].rows));
    assert(trees[c].spare.len >= half_elements(trees[c].rows));
    return pairs;
}

/// Run two-round passes while the tallest tree has at least `two_rounds.min_rows` rows and at
/// least two rounds remain. Returns the number of rounds completed.
fn sumcheck_two_rounds(
    context: *const pcs.Context,
    trees: *[trees_count]LayerTree,
    input: SumcheckInput,
    min_rows: u64,
) u32 {
    const rounds: u32 = @intCast(input.point.len);
    const tallest = input.order[0];
    if (rounds < 2 or trees[tallest].rows < min_rows) return 0;
    const arena = context.arena;
    var pairs: [trees_count]two_rounds.RoundPair = undefined;
    {
        const mark = arena.mark();
        defer arena.release(mark);
        const weights = SplitEq.push(arena, input.point[2..]);
        pairs = two_rounds.pass(context.pool, trees, .{ .weights = &weights, .fold = null });
    }
    var round: u32 = 0;
    while (round + 2 <= rounds) {
        var first_msgs: [trees_count][4]E = undefined;
        for (&first_msgs, &pairs) |*msg, *pair| msg.* = pair.first_round(input.point[round + 1]);
        const r0 = round_send_coeffs(context.state, &first_msgs, input.lambda);
        input.chi[round] = r0;
        var second_msgs: [trees_count][4]E = undefined;
        for (&second_msgs, &pairs) |*msg, *pair| msg.* = pair.second_round(r0);
        const r1 = round_send_coeffs(context.state, &second_msgs, input.lambda);
        input.chi[round + 1] = r1;

        const next_two = round + 4 <= rounds and
            stdx.div_ceil(trees[tallest].rows, 4) >= min_rows;
        const mark = arena.mark();
        defer arena.release(mark);
        const weights_value = if (next_two)
            SplitEq.push(arena, input.point[round + 4 ..])
        else
            null;
        const weights_ptr: ?*const SplitEq = if (weights_value) |*w| w else null;
        if (round == 0 and input.shared_spare != null) {
            pairs = fold_round_zero_two_shared(context.pool, trees, .{
                .shared_spare = input.shared_spare.?,
                .order = input.order,
                .weights = weights_ptr,
                .r = .{ r0, r1 },
            });
        } else {
            pairs = two_rounds.pass(context.pool, trees, .{
                .weights = weights_ptr,
                .fold = .{ r0, r1 },
            });
        }
        round += 2;
        if (!next_two) break;
    }
    assert(round <= rounds);
    assert(round % 2 == 0);
    return round;
}

/// The sumcheck rounds of the claim, the trees batched by `lambda`: their challenges `chi`, each
/// tree's rows folded to one. Tall rounds run two per pass (`gkr_two_rounds.zig`); shorter rounds
/// run one per pass.
fn sumcheck(
    context: *const pcs.Context,
    trees: *[trees_count]LayerTree,
    input: SumcheckInput,
) void {
    const rounds: u32 = @intCast(input.point.len);
    assert(input.chi.len == rounds);
    assert(rounds < depth_max);
    const start_round = sumcheck_two_rounds(context, trees, input, two_rounds.min_rows);
    if (start_round == rounds) return;
    const arena = context.arena;
    var messages: [trees_count]Message = @splat(@splat(E.zero));
    {
        const mark = arena.mark();
        defer arena.release(mark);
        const weights = SplitEq.push(arena, input.point[start_round + 1 ..]);
        messages = pass(context.pool, trees, .{ .weights = &weights, .fold = null });
    }
    for (start_round..rounds) |round| {
        const r = round_send(context.state, &messages, input.lambda);
        input.chi[round] = r;
        const mark = arena.mark();
        defer arena.release(mark);
        const weights_value = if (round + 1 < rounds)
            SplitEq.push(arena, input.point[round + 2 ..])
        else
            null;
        const weights_ptr: ?*const SplitEq = if (weights_value) |*w| w else null;
        if (round == 0 and input.shared_spare != null) {
            messages = fold_round_zero_shared(context.pool, trees, .{
                .shared_spare = input.shared_spare.?,
                .order = input.order,
                .weights = weights_ptr,
                .r = r,
            });
        } else {
            messages = pass(context.pool, trees, .{ .weights = weights_ptr, .fold = r });
        }
    }
}

/// Send wire coefficients `[c1, c2, c3, c4]` batched by `lambda` and return the challenge.
fn round_send_coeffs(state: *ProverState, messages: *const [trees_count][4]E, lambda: E) E {
    var coefficients: [4]E = undefined;
    for (&coefficients, 0..) |*coefficient, c| {
        var sum = E.zero;
        var tree: u32 = trees_count;
        while (tree > 0) {
            tree -= 1;
            sum = messages[tree][c].add(lambda.multiply(sum));
        }
        coefficient.* = sum;
    }
    state.add_scalars(&coefficients);
    assert(coefficients.len == 4);
    assert(state.stream_len >= 4 * @sizeOf(E));
    return state.sample();
}

/// Send a round's batched message `sum_t lambda^t message_t`, by Horner, then grind, and return
/// the challenge. The claim fixes `c0`, so `c1 = (q(0) + q(1)) + c2 + c3 + c4` and the rest travel.
fn round_send(state: *ProverState, messages: *const [trees_count]Message, lambda: E) E {
    var coefficients: [4]E = undefined;
    for (&coefficients, 0..) |*coefficient, c| {
        var sum = E.zero;
        var tree: u32 = trees_count;
        while (tree > 0) {
            tree -= 1;
            sum = messages[tree][c].add(lambda.multiply(sum));
        }
        coefficient.* = sum;
    }
    coefficients[0] = field.sum(&coefficients);
    state.add_scalars(&coefficients);
    assert(coefficients.len == 4);
    assert(state.stream_len >= 4 * @sizeOf(E));
    return state.sample();
}

/// `eq(point, .)` as the tensor product of a table over its low `low_bits` variables and one
/// over the rest. A sum against it weights each term by the low factor and each block of
/// `2^low_bits` terms by the high one. Upstream: `SplitEq` of `gkr.rs`.
pub const SplitEq = struct {
    low: []const E,
    high: []const E,
    low_bits: u32,

    pub fn push(arena: *Arena, point: []const E) SplitEq {
        assert(point.len < depth_max);
        const half: u32 = @intCast(stdx.div_ceil(point.len, 2));
        const low_bits: u32 = @max(half, @min(@as(u32, @intCast(point.len)), 3));
        const low = arena.push(E, @as(u64, 1) << @intCast(low_bits));
        const high = arena.push(E, @as(u64, 1) << @intCast(point.len - low_bits));
        multilinear.eq_table_serial(point[0..low_bits], low);
        multilinear.eq_table_serial(point[low_bits..], high);
        return .{ .low = low, .high = high, .low_bits = low_bits };
    }

    /// The bytes `push` takes for a point of `variables` coordinates.
    fn arena_bytes(variables: u32) u64 {
        const half: u32 = @intCast(stdx.div_ceil(variables, 2));
        const low_bits: u32 = @max(half, @min(variables, 3));
        assert(low_bits <= variables);
        return eq.bytes_of(E, @as(u64, 1) << @intCast(low_bits)) +
            eq.bytes_of(E, @as(u64, 1) << @intCast(variables - low_bits));
    }
};

/// `sum_{p in range} eq(p) * q_p` of one piece, `q_p` the pair's quartic summand: the terms of a
/// block of `2^low_bits` pairs under one high factor are summed unreduced, reduced once, and
/// scaled by it. Upstream: `SplitEq::sum`.
inline fn split_sum(
    weights: *const SplitEq,
    range: Range,
    rows: struct { values: []const E, count: u64, first: u64 },
) Message {
    const mask = (@as(u64, 1) << @intCast(weights.low_bits)) - 1;
    assert(range.start < range.end);
    assert(weights.low.len == mask + 1);
    var total: [4]Element = @splat(E.zero);
    var start = range.start;
    // A piece spans at most as many blocks as there are pairs.
    while (start < range.end) {
        const block = start >> @intCast(weights.low_bits);
        const end = @min(range.end, (block + 1) << @intCast(weights.low_bits));
        var sums: [4]Unreduced = @splat(kernel.unreduced_zero);
        for (start..end) |p| {
            const lines = pair_lines(rows.values, rows.count, p - rows.first);
            const weight = kernel.load(&weights.low[@intCast(p & mask)]);
            const terms = quartic_summand(lines, weight);
            inline for (&sums, terms) |*sum, term| sum.* = kernel.add_unreduced(sum.*, term);
        }
        const reduced_low = kernel.reduce2(sums[0..2].*);
        const reduced_high = kernel.reduce2(sums[2..4].*);
        const high = kernel.load(&weights.high[@intCast(block)]);
        const scaled = kernel.multiply4(
            .{ high, high, high, high },
            .{ reduced_low[0], reduced_low[1], reduced_high[0], reduced_high[1] },
        );
        inline for (&total, scaled) |*sum, value| sum.* = sum.*.add(value);
        start = end;
    }
    var result: Message = undefined;
    inline for (&result, total) |*slot, value| slot.* = kernel.to(value);
    return result;
}

/// The eq-weighted message terms of one pair, from each child's line `[value at 0, slope]`. The
/// weight scales child 0's line, and with it every product: two products rather than four.
/// Upstream: `quartic_summand`.
inline fn quartic_summand(lines: [2][4]Element, weight: Element) [4]Unreduced {
    const g = lines[0];
    const s = lines[1];
    const first = kernel.multiply4(.{ weight, weight, g[2], s[2] }, .{ g[0], s[0], g[3], s[3] });
    const a0 = first[0];
    const d0 = first[1];
    const right0 = first[2];
    const right2 = first[3];
    const second = kernel.multiply4(
        .{ a0, d0, a0.add(d0), g[2].add(s[2]) },
        .{ g[1], s[1], g[1].add(s[1]), g[3].add(s[3]) },
    );
    const left0 = second[0];
    const left2 = second[1];
    const left_at_one = second[2];
    const right_at_one = second[3];
    const left1 = left_at_one.add(left0).add(left2);
    const right1 = right_at_one.add(right0).add(right2);
    const products = kernel.multiply_unreduced4(
        .{ left0, left2, left1, left_at_one },
        .{ right0, right2, right1, right_at_one },
    );
    const c0 = products[0];
    const c4 = products[1];
    const middle = products[2];
    const at_one = products[3];
    const cross_even = kernel.product_unreduced(left0.add(left2), right0.add(right2));
    const cross_high = kernel.product_unreduced(left1.add(left2), right1.add(right2));
    const add = kernel.add_unreduced;
    return .{
        add(c0, at_one),
        add(add(cross_even, c0), add(c4, middle)),
        add(add(cross_high, middle), c4),
        c4,
    };
}

const PassOptions = struct {
    /// With weights, the message of the rows the pass leaves.
    weights: ?*const SplitEq,
    /// With a challenge, the rows are folded by it first, pair `(2i, 2i + 1)` to row `i`.
    fold: ?E,
    /// When set, run the pass on this tree alone (used on round 0 to fold into recycled buffers).
    only_tree: ?u32 = null,
};

/// One pass over every active tree's rows, in one dispatch: the fold if any, then the message of
/// what it leaves. A fold leaves each active tree's rows in its spare buffer and swaps the two.
fn pass(pool: *Pool, trees: *[trees_count]LayerTree, options: PassOptions) [trees_count]Message {
    var job: PassJob = .{
        .trees = trees,
        .weights = options.weights,
        .r = if (options.fold) |r| kernel.from(r) else E.zero,
        .fold = options.fold != null,
        .only_tree = options.only_tree,
        .task_pairs = if (options.fold != null) fold_task_pairs else message_task_pairs,
        .tasks_first = @splat(0),
        .identity = @splat(.none),
        .identity_pairs = @splat(.none),
        .partials = undefined,
    };
    var tasks: u64 = 0;
    var rows_total: u64 = 0;
    for (trees, 0..) |*tree, t| {
        if (options.only_tree) |only| if (t != only) continue;
        job.tasks_first[t] = tasks;
        tasks += stdx.div_ceil(job.pairs_of(tree), job.task_pairs);
        rows_total += tree.rows;
        // A fold's output rows and pairs known to be the identity, or a message's pairs.
        job.identity[t] = tree.ones.coarsen(1);
        job.identity_pairs[t] = if (job.fold) job.identity[t].coarsen(1) else job.identity[t];
    }
    for (job.partials[0..pool.worker_count]) |*partial| partial.messages = @splat(@splat(E.zero));
    assert(tasks >= 1);
    assert(pool.worker_count <= Pool.workers_max);
    if (rows_total < serial_rows_below) {
        if (tasks > 0) job.run(0, .{ .start = 0, .end = tasks });
    } else {
        pool.for_each_range(tasks, &job, PassJob.run);
    }
    var messages: [trees_count]Message = @splat(@splat(E.zero));
    for (job.partials[0..pool.worker_count]) |*partial| {
        for (&messages, partial.messages) |*message, part| {
            for (message, part) |*sum, value| sum.* = sum.add(value);
        }
    }
    if (job.fold) {
        for (trees, 0..) |*tree, t| {
            if (options.only_tree) |only| if (t != only) continue;
            const rows = stdx.div_ceil(tree.rows, 2);
            const values = tree.values;
            tree.values = tree.spare;
            tree.spare = values;
            tree.rows = rows;
            tree.ones = tree.ones.coarsen(1);
        }
    }
    return messages;
}

const PassJob = struct {
    trees: *[trees_count]LayerTree,
    weights: ?*const SplitEq,
    r: Element,
    fold: bool,
    only_tree: ?u32,
    task_pairs: u64,
    /// Each tree's first task: tasks run through the trees in order.
    tasks_first: [trees_count]u64,
    /// Per tree, the rows the pass leaves known to be the identity, and the pairs of them.
    identity: [trees_count]Runs,
    identity_pairs: [trees_count]Runs,
    /// One message per worker and tree, each on cache lines of its own.
    partials: [Pool.workers_max]Partial,

    const Partial = struct { messages: [trees_count]Message align(64) };

    /// The pairs of rows the pass leaves a tree.
    fn pairs_of(job: *const PassJob, tree: *const LayerTree) u64 {
        const rows = if (job.fold) stdx.div_ceil(tree.rows, 2) else tree.rows;
        assert(rows >= 1);
        return stdx.div_ceil(rows, 2);
    }

    fn run(job: *PassJob, worker: u32, range: Pool.Range) void {
        assert(worker < Pool.workers_max);
        var messages = job.partials[worker].messages;
        for (range.start..range.end) |task| {
            const t: u32 = job.only_tree orelse blk: {
                var idx: u32 = trees_count - 1;
                while (job.tasks_first[idx] > task) idx -= 1;
                break :blk idx;
            };
            const tree = &job.trees[t];
            const first = (task - job.tasks_first[t]) * job.task_pairs;
            const end = @min(first + job.task_pairs, job.pairs_of(tree));
            assert(first < end);
            const message = if (job.fold)
                job.fold_task(t, first, end)
            else
                job.message_task(t, first, end);
            for (&messages[t], message) |*sum, value| sum.* = sum.add(value);
        }
        if (job.fold) streaming.fence();
        job.partials[worker].messages = messages;
    }

    /// The message of pairs `first..end` of a tree's rows, its identity pairs skipped.
    fn message_task(job: *const PassJob, t: u32, first: u64, end: u64) Message {
        const weights = job.weights.?;
        const tree = &job.trees[t];
        assert(first < end);
        assert(2 * end <= tree.rows + 1);
        var message: Message = @splat(E.zero);
        var pieces: Pieces = .init(.{ .start = first, .end = end }, job.identity_pairs[t].slice());
        while (pieces.next()) |piece| {
            if (piece.ones) continue;
            const sum = split_sum(weights, piece.range, .{
                .values = tree.values,
                .count = tree.rows,
                .first = 0,
            });
            for (&message, sum) |*slot, value| slot.* = slot.add(value);
        }
        return message;
    }

    /// Pairs `first..end` of the folded rows: each row folded from the two it binds, staged, its
    /// message taken from the stage if the pass has weights, then published.
    fn fold_task(job: *const PassJob, t: u32, first: u64, end: u64) Message {
        const tree = &job.trees[t];
        const rows = stdx.div_ceil(tree.rows, 2);
        const end_row = @min(2 * end, rows);
        assert(2 * first < end_row);
        assert(end_row - 2 * first <= 2 * fold_task_pairs);
        var stage: [8 * fold_task_pairs]E = undefined;
        const identity = job.identity[t].slice();
        var pieces: Pieces = .init(.{ .start = 2 * first, .end = end_row }, identity);
        while (pieces.next()) |piece| {
            const staged_first = 4 * (piece.range.start - 2 * first);
            const staged_end = 4 * (piece.range.end - 2 * first);
            const staged = stage[@intCast(staged_first)..@intCast(staged_end)];
            if (piece.ones) {
                @memset(staged, E.one);
                continue;
            }
            fold_rows(tree.values, tree.rows, piece.range, job.r, staged);
        }
        var message: Message = @splat(E.zero);
        if (job.weights) |weights| {
            const identity_pairs = job.identity_pairs[t].slice();
            var pair_pieces: Pieces = .init(.{ .start = first, .end = end }, identity_pairs);
            while (pair_pieces.next()) |piece| {
                if (piece.ones) continue;
                const sum = split_sum(weights, piece.range, .{
                    .values = stage[0..@intCast(4 * (end_row - 2 * first))],
                    .count = end_row - 2 * first,
                    .first = first,
                });
                for (&message, sum) |*slot, value| slot.* = slot.add(value);
            }
        }
        // The next round reads it, long after this round's pass evicted it.
        const length = 4 * (end_row - 2 * first);
        const target = tree.spare[@intCast(8 * first)..][0..@intCast(length)];
        streaming.copy(target, stage[0..@intCast(length)]);
        return message;
    }
};

/// Rows `range` of `values` folded by `r` into `target`: row `i` is `low + r * (low + high)` of
/// rows `2i` and `2i + 1`, child by child, a row past `rows` the identity. Upstream: `fold_row`.
fn fold_rows(values: []const E, rows: u64, range: Range, r: Element, target: []E) void {
    assert(target.len == 4 * (range.end - range.start));
    assert(2 * range.start < rows);
    for (range.start..range.end, 0..) |row, i| {
        var low: [4]Element = undefined;
        var sum: [4]Element = undefined;
        inline for (&low, &sum, 0..) |*l, *s, c| {
            l.* = kernel.load(&values[@intCast(8 * row + c)]);
            const high = if (2 * row + 1 < rows)
                kernel.load(&values[@intCast(8 * row + 4 + c)])
            else
                kernel.one;
            s.* = l.*.add(high);
        }
        const products = kernel.multiply4(sum, .{ r, r, r, r });
        inline for (0..4) |c| kernel.store(&target[4 * i + c], low[c].add(products[c]));
    }
}

/// The total arena bytes live during `prove_products` (including the caller-pushed `values`,
/// `fours` and `sixteens`), accounting for releasing `sixteens` after layer 2, `fours` after
/// layer 1, and sharing one spare buffer on tall layers.
pub fn arena_bytes(leaves: [trees_count]u64, mu: u32) u64 {
    assert(mu <= depth_max);
    const top = mu / 2;
    var level_counts: [levels_max][trees_count]u64 = undefined;
    var level_bytes: [levels_max]u64 = @splat(0);
    for (leaves, 0..) |count, t| {
        assert(count >= 1);
        var nodes = count;
        for (0..@max(top + 1, 3)) |index| {
            level_counts[index][t] = nodes;
            level_bytes[index] += eq.bytes_of(E, Leaves.capacity(nodes));
            nodes = stdx.div_ceil(nodes, 4);
        }
    }
    // Upward pass: `values`, `fours`, `sixteens`, and every level pushed above them.
    var peak: u64 = level_bytes[0] + level_bytes[1] + level_bytes[2];
    for (3..top + 1) |index| peak += level_bytes[index];
    // Downward layers: levels above `index` have been released.
    var live: u64 = 0;
    for (0..top) |index| {
        live += level_bytes[index];
        var rows: [trees_count]u64 = undefined;
        for (&rows, level_counts[index]) |*r, count| r.* = Leaves.capacity(count) / 4;
        if (rows[0] < rows[1]) std.mem.swap(u64, &rows[0], &rows[1]);
        if (rows[1] < rows[2]) std.mem.swap(u64, &rows[1], &rows[2]);
        if (rows[0] < rows[1]) std.mem.swap(u64, &rows[0], &rows[1]);
        const rounds: u32 = mu - 2 * @as(u32, @intCast(index)) - 2;
        const spare = if (rounds > 0 and rows[1] >= 2)
            eq.bytes_of(E, half_elements(rows[0]))
        else
            eq.bytes_of(E, half_elements(rows[0])) + eq.bytes_of(E, half_elements(rows[1])) +
                eq.bytes_of(E, half_elements(rows[2]));
        const weights = if (rounds > 0) SplitEq.arena_bytes(rounds - 1) else 0;
        peak = @max(peak, live + spare + weights);
    }
    assert(peak >= level_bytes[0] + level_bytes[1] + level_bytes[2]);
    return peak;
}

/// All three trees' leaves, fours, and sixteens pushed in level order on the arena, with marks
/// matching `leaf.leaves_and_products`.
fn test_all_leaves(
    arena: *Arena,
    trees: [trees_count][]const E,
    out: *[trees_count]Leaves,
) LevelMarks {
    for (out, trees) |*tree, values| {
        assert(values.len >= 1);
        const count: u64 = values.len;
        const buf = arena.push(E, Leaves.capacity(count));
        @memcpy(buf[0..values.len], values);
        tree.* = .{
            .values = buf,
            .count = count,
            .fours = &.{},
            .sixteens = &.{},
            .ones = .none,
        };
    }
    const fours_mark = arena.mark();
    for (out) |*tree| {
        const fours_count = stdx.div_ceil(tree.count, 4);
        tree.fours = arena.push(E, Leaves.capacity(fours_count));
        test_products(tree.values, tree.count, tree.fours);
    }
    const sixteens_mark = arena.mark();
    for (out) |*tree| {
        const fours_count = stdx.div_ceil(tree.count, 4);
        tree.sixteens = arena.push(E, Leaves.capacity(stdx.div_ceil(fours_count, 4)));
        test_products(tree.fours, fours_count, tree.sixteens);
    }
    assert(sixteens_mark.used > fours_mark.used);
    return .{ .fours = fours_mark, .sixteens = sixteens_mark };
}

fn test_products(values: []const E, count: u64, target: []E) void {
    assert(target.len * 4 >= count);
    assert(values.len >= count);
    for (0..stdx.div_ceil(count, 4)) |row| {
        var product = E.one;
        for (4 * row..@min(4 * row + 4, count)) |i| product = product.multiply(values[i]);
        target[row] = product;
    }
}

test "prover: the radix-four claims are the leaves' values, a short prefix as the dense tree" {
    // Upstream: `radix_four_claims_are_true_at_even_and_odd_depths` and
    // `implicit_identity_suffix_matches_dense_padding`.
    _ = kernel;
    _ = streaming;
    _ = two_rounds;
    var pool: Pool = undefined;
    try pool.init(.{ .worker_count = 2 });
    defer pool.deinit();
    var arena: Arena = undefined;
    try arena.init(.{ .bytes = 1 << 25 });
    defer arena.deinit();
    const gpa = std.testing.allocator;
    const streams = [2][]u8{ try gpa.alloc(u8, 1 << 17), try gpa.alloc(u8, 1 << 17) };
    defer for (streams) |stream| gpa.free(stream);
    for (0..13) |mu_index| {
        const mu: u32 = @intCast(mu_index);
        try test_depth(&pool, &arena, mu, streams);
        arena.release(.{ .used = 0 });
    }
}

fn test_depth(pool: *Pool, arena: *Arena, mu: u32, streams: [2][]u8) !void {
    assert(mu <= 12);
    assert(streams[0].len == streams[1].len);
    const full = @as(u64, 1) << @intCast(mu);
    var sparse: [trees_count][]E = undefined;
    var dense: [trees_count][]E = undefined;
    var runs: [trees_count]Runs = @splat(.none);
    for (&sparse, &dense, &runs, 0..) |*tree, *copy, *tree_runs, t| {
        const count = if (mu < 3) full else full - 3 * t - @intFromBool(t == 1) * (full / 4);
        tree.* = arena.push(E, count);
        copy.* = arena.push(E, full);
        @memset(copy.*, E.one);
        for (tree.*, 0..) |*leaf, row| {
            leaf.* = .{ .c0 = 1 + row + t * 100_003, .c1 = row + t, .c2 = row * 7 + t };
        }
        // A stretch of identity leaves inside the tree, marked as a table's padding rows are.
        if (count >= 64) {
            const run: Range = .{ .start = count / 4 + 3 * t, .end = count / 2 + 5 };
            @memset(tree.*[@intCast(run.start)..@intCast(run.end)], E.one);
            tree_runs.push(run);
        }
        @memcpy(copy.*[0..tree.len], tree.*);
    }
    // The pull tree's last leaf rescaled so that its product is the push tree's.
    const last = sparse[1].len - 1;
    sparse[1][last] = E.one;
    dense[1][last] = E.one;
    const scale = test_product(dense[0]).multiply(test_product(dense[1]).invert());
    sparse[1][last] = scale;
    dense[1][last] = scale;
    var points: [2][]E = undefined;
    for (&points, [2][trees_count][]E{ sparse, dense }, streams) |*point, trees, stream| {
        var state: ProverState = undefined;
        state.init(.{
            .fiat_shamir_iv = .{ .bytes = @splat(1) },
            .public_input = .{ .bytes = @splat(2) },
            .stream = stream,
            .pool = pool,
        });
        const context: pcs.Context = .{ .state = &state, .pool = pool, .arena = arena };
        point.* = arena.push(E, mu);
        var leaves: [trees_count]Leaves = undefined;
        const marks = test_all_leaves(arena, trees, &leaves);
        if (trees[0].ptr == sparse[0].ptr) {
            for (&leaves, runs) |*tree, tree_runs| tree.ones = tree_runs;
        }
        const values = prove_products(&context, &leaves, marks, point.*);
        for (dense, values) |tree, value| {
            const want = test_mle(arena, tree, point.*);
            try std.testing.expect(want.equal(value));
        }
        const bytes = state.stream_bytes();
        try std.testing.expect(E.from_bytes(bytes[0..24]).equal(test_product(dense[0])));
        try std.testing.expect(E.from_bytes(bytes[24..48]).equal(test_product(dense[2])));
    }
    for (points[0], points[1]) |a, b| try std.testing.expect(a.equal(b));
}

fn test_product(leaves: []const E) E {
    assert(leaves.len <= 1 << 16);
    var result = E.one;
    for (leaves) |leaf| result = result.multiply(leaf);
    assert(leaves.len > 0);
    return result;
}

fn test_mle(arena: *Arena, table: []const E, point: []const E) E {
    assert(table.len == @as(u64, 1) << @intCast(point.len));
    const folded = arena.push(E, table.len);
    @memcpy(folded, table);
    var length = table.len;
    for (point) |challenge| {
        length /= 2;
        for (0..length) |row| {
            folded[row] = multilinear.interp(.{
                .low = folded[2 * row],
                .high = folded[2 * row + 1],
                .at = challenge,
            });
        }
    }
    assert(length == 1);
    return folded[0];
}

test "prover: a quartic round message is the round polynomial, evaluated directly" {
    // Upstream: `quartic_round_message_matches_direct_evaluation`.
    var pool: Pool = undefined;
    try pool.init(.{ .worker_count = 2 });
    defer pool.deinit();
    var arena: Arena = undefined;
    try arena.init(.{ .bytes = 1 << 24 });
    defer arena.deinit();
    for ([_]u64{ 2, 4, 8, 16, 1 << 13 }) |width| {
        const below = arena.push(E, 4 * width);
        for (below, 0..) |*value, i| {
            value.* = .{ .c0 = 17 * i + width + 1, .c1 = i * i + 3, .c2 = 5 * i + 7 };
        }
        const variables = std.math.log2_int(u64, width) - 1;
        const point = arena.push(E, variables);
        for (point, 0..) |*coordinate, i| {
            coordinate.* = .{ .c0 = 31 * i + 6, .c1 = 961 * i * i + 3, .c2 = 13 * i + 1 };
        }
        const equality = arena.push(E, width / 2);
        multilinear.eq_table_serial(point, equality);
        const weights = SplitEq.push(&arena, point);
        var trees: [trees_count]LayerTree = @splat(.{
            .values = below,
            .rows = width,
            .ones = .none,
            .spare = &.{},
        });
        const message = pass(&pool, &trees, .{ .weights = &weights, .fold = null })[0];
        const linear = message[0].add(message[1]).add(message[2]).add(message[3]);
        const constant = test_direct(below, equality, E.zero);
        const coefficients = [5]E{ constant, linear, message[1], message[2], message[3] };
        const y: E = .{ .c0 = 0, .c1 = 1, .c2 = 0 };
        for ([_]E{ E.zero, E.one, y, y.multiply(y), y.add(E.one) }) |x| {
            const want = test_direct(below, equality, x);
            try std.testing.expect(multilinear.poly_eval(&coefficients, x).equal(want));
        }
        arena.release(.{ .used = 0 });
    }
}

fn test_direct(rows: []const E, eq_table: []const E, x: E) E {
    assert(rows.len == 8 * eq_table.len);
    assert(eq_table.len > 0);
    var sum = E.zero;
    for (eq_table, 0..) |weight, row| {
        var product = weight;
        for (0..4) |child| {
            product = product.multiply(multilinear.interp(.{
                .low = rows[8 * row + child],
                .high = rows[8 * row + 4 + child],
                .at = x,
            }));
        }
        sum = sum.add(product);
    }
    return sum;
}

test "prover: two-round passes produce the exact same transcript as one-round passes" {
    var pool: Pool = undefined;
    try pool.init(.{ .worker_count = 3 });
    defer pool.deinit();
    var arena: Arena = undefined;
    try arena.init(.{ .bytes = 1 << 24 });
    defer arena.deinit();
    const gpa = std.testing.allocator;
    const streams = [2][]u8{ try gpa.alloc(u8, 1 << 16), try gpa.alloc(u8, 1 << 16) };
    defer for (streams) |s| gpa.free(s);
    for ([_]u32{ 4, 5, 6, 8, 12 }) |rounds| {
        const width = @as(u64, 1) << @intCast(rounds);
        const point = arena.push(E, rounds);
        for (point, 0..) |*c, i| c.* = .{ .c0 = 13 * i + 5, .c1 = 7 * i + 2, .c2 = i + 9 };
        var lengths: [2]u64 = undefined;
        var finals: [2][trees_count][4]E = undefined;
        for (0..2) |mode| {
            const mark = arena.mark();
            defer arena.release(mark);
            var trees: [trees_count]LayerTree = undefined;
            for (&trees, 0..) |*tree, t| {
                const rows = if (t == 2 and width >= 8) width - 3 else width - t;
                const vals = arena.push(E, 4 * rows);
                for (vals, 0..) |*v, i| {
                    v.* = .{ .c0 = i + 3 * t + 1, .c1 = i * 5 + t, .c2 = i ^ t };
                }
                var ones = Runs.none;
                if (rows >= 16) {
                    const r: Range = .{ .start = rows / 4 + t, .end = rows / 2 + 2 };
                    @memset(vals[@intCast(4 * r.start)..@intCast(4 * r.end)], E.one);
                    ones.push(r);
                }
                tree.* = .{ .values = vals, .rows = rows, .ones = ones, .spare = &.{} };
            }
            const order = descending_rows(&trees);
            const shared = arena.push(E, half_elements(trees[order[0]].rows));
            var state: ProverState = undefined;
            state.init(.{
                .fiat_shamir_iv = .{ .bytes = @splat(9) },
                .public_input = .{ .bytes = @splat(4) },
                .stream = streams[mode],
                .pool = &pool,
            });
            const ctx: pcs.Context = .{ .state = &state, .pool = &pool, .arena = &arena };
            var chi: [depth_max]E = undefined;
            const input: SumcheckInput = .{
                .point = point,
                .lambda = .{ .c0 = 17, .c1 = 19, .c2 = 23 },
                .chi = chi[0..rounds],
                .shared_spare = shared,
                .order = order,
            };
            const min_r: u64 = if (mode == 0) std.math.maxInt(u64) else 4;
            const done = sumcheck_two_rounds(&ctx, &trees, input, min_r);
            if (done < rounds) {
                var msgs: [trees_count]Message = undefined;
                {
                    const m = arena.mark();
                    defer arena.release(m);
                    const w = SplitEq.push(&arena, point[done + 1 ..]);
                    msgs = pass(&pool, &trees, .{ .weights = &w, .fold = null });
                }
                for (done..rounds) |r_idx| {
                    const ch = round_send(&state, &msgs, input.lambda);
                    const m = arena.mark();
                    defer arena.release(m);
                    const wv = if (r_idx + 1 < rounds)
                        SplitEq.push(&arena, point[r_idx + 2 ..])
                    else
                        null;
                    const wp: ?*const SplitEq = if (wv) |*w| w else null;
                    msgs = if (r_idx == 0)
                        fold_round_zero_shared(&pool, &trees, .{
                            .shared_spare = shared,
                            .order = order,
                            .weights = wp,
                            .r = ch,
                        })
                    else
                        pass(&pool, &trees, .{ .weights = wp, .fold = ch });
                }
            }
            lengths[mode] = state.stream_bytes().len;
            for (&finals[mode], &trees) |*dst, *tr| dst.* = tr.values[0..4].*;
        }
        try std.testing.expectEqualSlices(u8, streams[0][0..lengths[0]], streams[1][0..lengths[1]]);
        for (0..trees_count) |t| {
            for (0..4) |c| try std.testing.expect(finals[0][t][c].equal(finals[1][t][c]));
        }
        arena.release(.{ .used = 0 });
    }
}

test "prover: products_into is the product of each four" {
    var values: [4 * 7]E = undefined;
    for (&values, 0..) |*value, i| value.* = .{ .c0 = 3 * i + 1, .c1 = i * i, .c2 = i + 5 };
    var out: [7]E = undefined;
    products_into(&values, &out);
    for (out, 0..) |product, row| {
        const v = values[4 * row ..][0..4];
        try std.testing.expect(product.equal(v[0].multiply(v[1]).multiply(v[2]).multiply(v[3])));
    }
}
