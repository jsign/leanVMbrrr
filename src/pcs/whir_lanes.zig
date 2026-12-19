//! Level 0's fold rounds, on the weight's terms and the lanes' projections onto them.
//!
//! The weight stays factored as `W(l, x) = sum_t A(l, t) * K_t(x)` (`stack_open/basis.zig`), and
//! the stack's committed lanes are projected once onto the terms:
//! `P(l, t) = sum_x lane(l, x) * K_t(x)`. Each round computes the degree-2 sumcheck message over
//! adjacent lane pairs `(2m, 2m + 1)` from `A` and `P`, then folds the rows of `A` and `P`
//! multilinearly at the round's challenge `r`. After the last round, the single folded lane
//! `sum_l eq(rs, l) * lane_l` is written out and the weight is lifted from the last row of `A`.
//!
//! Upstream: `crates/prover/pcs/src/whir_lanes.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const field = @import("../field.zig");
const lanes_file = @import("../primitives/lanes.zig");
const multilinear = @import("../primitives/multilinear.zig");
const Pool = @import("../parallel/pool.zig");
const Arena = @import("../memory/arena.zig");
const kernels_field = @import("../kernels/pcs_field.zig");
const basis_file = @import("stack_open/basis.zig");
const assert = stdx.assert;
const K = field.K;
const E = field.E;
const Terms = basis_file.Terms;

const folding_factor_initial = constants.folding_factor_initial;
const lane_rows_initial: u32 = 1 << folding_factor_initial;
/// Vectors of eight elements a worker accumulates across lanes in `finish`. Upstream: `CHUNK`.
const finish_chunk_groups: u32 = 64;
const finish_chunk_elements: u64 = finish_chunk_groups * lanes_file.width;

/// One round's degree-2 sumcheck message: `(u_0, u_2)` of `q(X) = u_0 + u_1 X + u_2 X^2`.
pub const SumcheckMessage = struct {
    u_0: E,
    u_2: E,
};

/// Level 0's initial weight as terms. Upstream: `InitialBasis`.
pub const InitialBasis = struct {
    terms: *const Terms,
    a: []const E,
};

/// Level 0's projected fold rounds. Upstream: `LaneRounds`.
pub const LaneRounds = struct {
    stack: []const K,
    lane_block: u64,
    lanes_count: u32,
    terms: *const Terms,
    terms_count: u32,
    a: []E,
    p: []E,
    a_rows: u32,
    p_rows: u32,
    rs: [folding_factor_initial]E,
    rs_count: u32,

    pub const MemoryShape = struct {
        lane_vars: u32,
        lanes_count: u32,
        terms_count: u32,
    };

    /// The buffers `LaneRounds` owns on the arena's top stack until level 0 finishes.
    pub const Memory = struct {
        a: []E,
        p: []E,
        live: []bool,

        pub fn push_top(arena: *Arena, shape: MemoryShape) Memory {
            assert(shape.lanes_count >= 1);
            assert(shape.lanes_count <= lane_rows_initial);
            assert(shape.terms_count >= 1);
            return .{
                .a = arena.push_top(E, @as(u64, lane_rows_initial) * shape.terms_count),
                .p = arena.push_top(E, @as(u64, shape.lanes_count) * shape.terms_count),
                .live = arena.push_top(bool, shape.terms_count),
            };
        }

        pub fn bytes(shape: MemoryShape) u64 {
            assert(shape.lanes_count >= 1);
            assert(shape.lanes_count <= lane_rows_initial);
            const align_bytes = Arena.alignment_bytes;
            const a_bytes = std.mem.alignForward(
                u64,
                @as(u64, lane_rows_initial) * shape.terms_count * @sizeOf(E),
                align_bytes,
            );
            const p_bytes = std.mem.alignForward(
                u64,
                @as(u64, shape.lanes_count) * shape.terms_count * @sizeOf(E),
                align_bytes,
            );
            const live_bytes = std.mem.alignForward(u64, shape.terms_count, align_bytes);
            return a_bytes + p_bytes + live_bytes;
        }
    };

    pub fn init(
        target: *LaneRounds,
        pool: *Pool,
        arena: *Arena,
        stack: []const K,
        initial: *const InitialBasis,
        memory: *const Memory,
    ) void {
        const lane_block = @as(u64, 1) << @intCast(initial.terms.lane_vars);
        const lanes_count: u32 = @intCast(stack.len / lane_block);
        const terms_count = initial.terms.terms_count();
        assert(stack.len == lanes_count * lane_block);
        assert(lanes_count >= 1 and lanes_count <= lane_rows_initial);
        assert(initial.a.len == @as(u64, lane_rows_initial) * terms_count);
        assert(memory.a.len == initial.a.len);
        assert(memory.p.len == @as(u64, lanes_count) * terms_count);
        assert(memory.live.len == terms_count);

        @memcpy(memory.a, initial.a);
        @memset(memory.live, true);
        const project_task: StackProject = .{
            .stack = @ptrCast(stack),
            .terms = initial.terms,
            .live_flags = memory.live,
        };
        basis_file.project_rows(
            initial.terms,
            .{ .pool = pool, .arena = arena },
            project_task,
            .{ .lanes = lanes_count, .slots = 1 },
            memory.p,
        );
        target.* = .{
            .stack = stack,
            .lane_block = lane_block,
            .lanes_count = lanes_count,
            .terms = initial.terms,
            .terms_count = terms_count,
            .a = memory.a,
            .p = memory.p,
            .a_rows = lane_rows_initial,
            .p_rows = lanes_count,
            .rs = undefined,
            .rs_count = 0,
        };
    }

    /// The round's message: `u_0 = sum_m <P_2m, A_2m>` and
    /// `u_2 = sum_m <P_2m + P_2m+1, A_2m + A_2m+1>`. Upstream: `LaneRounds::message`.
    pub fn message(rounds: *const LaneRounds) SumcheckMessage {
        assert(rounds.a_rows >= 2);
        assert(rounds.a_rows % 2 == 0);
        const n = rounds.terms_count;
        var u_0 = kernels_field.wide_zero;
        var u_2 = kernels_field.wide_zero;
        var pair: u32 = 0;
        while (2 * pair < rounds.p_rows) : (pair += 1) {
            const a0 = rounds.a[@as(u64, 2 * pair) * n ..][0..n];
            const a1 = rounds.a[@as(u64, 2 * pair + 1) * n ..][0..n];
            const p0 = rounds.p[@as(u64, 2 * pair) * n ..][0..n];
            const has_p1 = 2 * pair + 1 < rounds.p_rows;
            const p1 = if (has_p1) rounds.p[@as(u64, 2 * pair + 1) * n ..][0..n] else &.{};
            for (0..n) |t| {
                const p_sum = if (has_p1) p0[t].add(p1[t]) else p0[t];
                const a_sum = a0[t].add(a1[t]);
                u_0 = kernels_field.add(u_0, kernels_field.product(p0[t], a0[t]));
                u_2 = kernels_field.add(u_2, kernels_field.product(p_sum, a_sum));
            }
        }
        return .{ .u_0 = kernels_field.reduce(u_0), .u_2 = kernels_field.reduce(u_2) };
    }

    /// Fold lanes `2m` and `2m + 1` at `r`, in place. Upstream: `LaneRounds::fold`.
    pub fn fold(rounds: *LaneRounds, r: E) void {
        assert(rounds.a_rows >= 2);
        assert(rounds.a_rows % 2 == 0);
        assert(rounds.rs_count < folding_factor_initial);
        const n = rounds.terms_count;
        fold_rows_in_place(rounds.a, rounds.a_rows, n, r);
        fold_rows_in_place(rounds.p, rounds.p_rows, n, r);
        rounds.a_rows /= 2;
        rounds.p_rows = (rounds.p_rows + 1) / 2;
        rounds.rs[rounds.rs_count] = r;
        rounds.rs_count += 1;
    }

    /// The folded lane and its weight once all rounds are done. Upstream: `LaneRounds::finish`.
    pub fn finish(
        rounds: *const LaneRounds,
        pool: *Pool,
        arena: *Arena,
        out: struct { lane: []E, weight: []E },
    ) void {
        assert(rounds.a_rows == 1);
        assert(rounds.rs_count == folding_factor_initial);
        assert(out.lane.len == rounds.lane_block);
        assert(out.weight.len == rounds.lane_block);
        rounds.terms.lift(pool, arena, rounds.a[0..rounds.terms_count], out.weight);
        var weights: [lane_rows_initial]E = undefined;
        multilinear.eq_table_serial(rounds.rs[0..rounds.rs_count], &weights);
        fold_lanes_par(
            pool,
            rounds.stack,
            rounds.lane_block,
            weights[0..rounds.lanes_count],
            out.lane,
        );
    }
};

/// Folds `row_count` rows of `width` elements pairwise at `r`, in place; a trailing odd row is
/// folded against zero.
fn fold_rows_in_place(rows: []E, row_count: u32, width: u32, r: E) void {
    assert(width >= 1);
    assert(rows.len >= @as(u64, row_count) * width);
    const out_rows = (row_count + 1) / 2;
    for (0..out_rows) |m| {
        const low = rows[@as(u64, 2 * m) * width ..][0..width];
        const has_high = 2 * m + 1 < row_count;
        const high = if (has_high) rows[@as(u64, 2 * m + 1) * width ..][0..width] else &.{};
        const target = rows[@as(u64, m) * width ..][0..width];
        for (0..width) |t| {
            const hi = if (has_high) high[t] else E.zero;
            target[t] = multilinear.interp(.{ .low = low[t], .high = hi, .at = r });
        }
    }
}

/// Feeds every committed lane's blocks to slot 0 of `basis_file.project_rows`.
const StackProject = struct {
    stack: []const u64,
    terms: *const Terms,
    live_flags: []const bool,

    pub fn live(task: *const StackProject, lane: u64, slot: u32) []const bool {
        assert(slot == 0);
        assert(lane < lane_rows_initial);
        return task.live_flags;
    }

    pub fn run(
        task: *const StackProject,
        worker: u32,
        lane: u64,
        span: Pool.Range,
        feeder: *basis_file.Feeder,
    ) void {
        assert(worker < Pool.workers_max);
        const block = task.terms.block_words();
        const lane_words = @as(u64, 1) << @intCast(task.terms.lane_vars);
        const offset = lane * lane_words + span.start * block;
        const count = (span.end - span.start) * block;
        assert(offset + count <= task.stack.len);
        const words = task.stack[@intCast(offset)..][0..@intCast(count)];
        const repeats = task.terms.lane_repeats(lane, span.start, span.end);
        feeder.feed(0, span.start, words, repeats);
    }
};

/// `target[x] = sum_{l < weights.len} weights[l] * stack[l * lane_block + x]`, in parallel.
/// Upstream: `fold_lanes`.
fn fold_lanes_par(
    pool: *Pool,
    stack: []const K,
    lane_block: u64,
    weights: []const E,
    target: []E,
) void {
    assert(lane_block % lanes_file.width == 0);
    assert(target.len == lane_block);
    assert(stack.len == weights.len * lane_block);
    var context: FoldLanes = .{
        .stack = stack,
        .lane_block = lane_block,
        .weights = weights,
        .target = target,
    };
    const chunks = stdx.div_ceil(lane_block, finish_chunk_elements);
    pool.for_each_range(chunks, &context, FoldLanes.run);
}

const FoldLanes = struct {
    stack: []const K,
    lane_block: u64,
    weights: []const E,
    target: []E,

    fn run(context: *FoldLanes, worker: u32, range: Pool.Range) void {
        assert(worker < Pool.workers_max);
        assert(range.start < range.end);
        var acc: [finish_chunk_groups]lanes_file.Acc8 = undefined;
        for (range.start..range.end) |chunk| {
            const start = chunk * finish_chunk_elements;
            const len = @min(finish_chunk_elements, context.lane_block - start);
            const groups = len / lanes_file.width;
            assert(len == groups * lanes_file.width);
            @memset(acc[0..@intCast(groups)], lanes_file.Acc8.zero);
            for (context.weights, 0..) |weight, lane| {
                const w8 = lanes_file.E8.splat(weight);
                const base = lane * context.lane_block + start;
                for (0..@intCast(groups)) |g| {
                    const k8 = lanes_file.K8.load(
                        context.stack[@intCast(base + g * lanes_file.width)..][0..lanes_file.width],
                    );
                    acc[g] = acc[g].add(&w8.multiply_k_unreduced(&k8));
                }
            }
            for (0..@intCast(groups)) |g| {
                const at: usize = @intCast(start + g * lanes_file.width);
                acc[g].reduce().store(context.target[at..][0..lanes_file.width]);
            }
        }
    }
};
