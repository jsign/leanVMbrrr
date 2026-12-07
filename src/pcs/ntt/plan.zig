//! The plan of an encode: where its layers split between the gathered passes and the deep pass.
//!
//! An encode of `2^log_d` rows runs layers `start..log_d`. The far layers `start..deep_start` run
//! as gathered passes of at most `g_max` layers each, the near layers `deep_start..log_d` as one
//! deep pass over sub-blocks that fit a cache. A plan holds numbers only, so an encode keeps it to
//! read rows back, which needs the plan of the same pool size.
//!
//! Upstream: `crates/experimental_prover/pcs/src/ntt/plan.rs`.

const std = @import("std");
const stdx = @import("../../stdx.zig");
const Pool = @import("../../parallel/pool.zig");
const assert = stdx.assert;

/// Words one L2-resident unit of work may span: a gathered row group or a deep sub-block. 2^16
/// words is 512 KiB, a Zen 2 core's L2; upstream sizes it for a Zen 5 L2, 2^17.
/// Upstream: `L2_WORDS`.
pub const l2_words = 1 << 16;
/// Words a deep sub-block may span when it alone covers every layer: one worker's share of L3.
/// Upstream: `L3_WORDS`.
pub const l3_words = 1 << 18;
/// Residues a lane-major first pass takes at once, as a log: one cache line of a lane block.
/// Upstream: `LOG_BATCH`.
pub const batch_log = 3;
pub const batch = 1 << batch_log;
/// Below this domain a transform is too small to split across the pool. Upstream:
/// `PARALLEL_FLOOR_LOG_D`.
const parallel_floor_log = 12;
/// The fewest rows a deep sub-block takes when splitting for parallelism. Upstream: `MIN_SUB_LOG`.
const sub_log_min = 8;

comptime {
    assert(l3_words >= l2_words);
    assert(batch == 8);
}

pub const Shape = struct {
    log_d: u32,
    /// Words a row: the transform's lanes. Upstream: `num_ntts`.
    lanes: u32,
    /// The first layer, where the cosets split.
    start: u32,
};

/// Upstream: `Plan`.
pub const Plan = struct {
    log_d: u32,
    lanes: u32,
    start: u32,
    deep_start: u32,
    /// The most layers one gathered pass runs: what the L2 budget holds. Upstream: `max_g`.
    g_max: u32,
    /// The pool's workers, as the log of the next power of two.
    workers_log: u32,

    pub fn init(shape: Shape, worker_count: u32) Plan {
        assert(shape.lanes > 0);
        assert(shape.start <= shape.log_d);
        assert(worker_count >= 1);
        const workers_log = stdx.log2_ceil(worker_count);
        const result: Plan = .{
            .log_d = shape.log_d,
            .lanes = shape.lanes,
            .start = shape.start,
            .deep_start = deep_start(shape, workers_log),
            .g_max = gathered_layers_max(shape.lanes),
            .workers_log = workers_log,
        };
        assert(result.deep_start >= result.start);
        assert(result.deep_start <= result.log_d);
        return result;
    }

    /// The layers of the gathered pass that starts at `layer`, or zero past the last.
    pub fn gathered_layers(plan: *const Plan, layer: u32) u32 {
        assert(layer >= plan.start);
        assert(layer <= plan.deep_start);
        return @min(plan.deep_start - layer, plan.g_max);
    }

    /// Whether the first gathered pass can read a lane-major message itself: it has a layer to
    /// run, whole cache lines in a row, and enough residues to batch. Upstream: `reads_lanes`.
    pub fn reads_lanes(plan: *const Plan) bool {
        assert(plan.start <= plan.log_d);
        if (plan.start >= plan.deep_start) return false;
        const g = plan.gathered_layers(plan.start);
        assert(g >= 1);
        return plan.lanes % 8 == 0 and plan.log_d - plan.start - g >= batch_log;
    }

    /// Whether an opening can rebuild a row from a lane-major message alone: one gathered pass
    /// reads it and covers every layer before the deep pass. Upstream: `rebuilds_from_lanes`.
    pub fn rebuilds_from_lanes(plan: *const Plan) bool {
        assert(plan.start <= plan.deep_start);
        assert(plan.g_max >= 1);
        return plan.reads_lanes() and plan.single_gathered_pass();
    }

    /// Upstream: `single_gathered_pass`.
    pub fn single_gathered_pass(plan: *const Plan) bool {
        assert(plan.start <= plan.deep_start);
        assert(plan.g_max >= 1);
        return plan.start < plan.deep_start and plan.deep_start - plan.start <= plan.g_max;
    }

    /// Upstream: `has_deep`.
    pub fn has_deep(plan: *const Plan) bool {
        assert(plan.start <= plan.deep_start);
        assert(plan.deep_start <= plan.log_d);
        return plan.deep_start < plan.log_d;
    }

    /// Whether the deep pass hands rows over itself: it starts past layer 0 and has layers to
    /// run. A deep pass from layer 0 is one sub-block on one thread, so its rows go over in
    /// parallel afterwards. Upstream: `fuses_rows`.
    pub fn fuses_rows(plan: *const Plan) bool {
        assert(plan.deep_start <= plan.log_d);
        assert(plan.start <= plan.deep_start);
        return 0 < plan.deep_start and plan.deep_start < plan.log_d;
    }

    /// The log of the rows of one deep sub-block: a block of layer `deep_start`.
    pub fn log_sub(plan: *const Plan) u32 {
        assert(plan.start <= plan.deep_start);
        assert(plan.deep_start <= plan.log_d);
        return plan.log_d - plan.deep_start;
    }

    pub fn sub_words(plan: *const Plan) u64 {
        assert(plan.lanes > 0);
        assert(plan.log_sub() < 64);
        return @as(u64, plan.lanes) << @intCast(plan.log_sub());
    }

    /// The log of the rows of one deep task: a run of sub-blocks of at least an L2 budget of
    /// rows, so a high rate's tiny sub-blocks still reach the hasher in whole batches.
    /// Upstream: `log_task`.
    pub fn log_task(plan: *const Plan) u32 {
        assert(plan.workers_log < 32);
        const parallel = plan.log_d - par_log(plan.log_d, plan.workers_log);
        const result = @max(plan.log_sub(), @min(plan.g_max, parallel));
        assert(result <= plan.log_d);
        return result;
    }

    /// The log of the rows of a block handed over in parallel after the last pass: four blocks
    /// a worker. Upstream: `log_handover_rows`.
    pub fn log_handover_rows(plan: *const Plan) u32 {
        assert(plan.workers_log < 32);
        assert(plan.log_d < 64);
        const tasks_log = plan.workers_log + 2;
        return plan.log_d - @min(tasks_log, plan.log_d);
    }

    /// Words of the buffer the whole encode covers.
    pub fn words(plan: *const Plan) u64 {
        assert(plan.lanes > 0);
        assert(plan.log_d < 64);
        return @as(u64, plan.lanes) << @intCast(plan.log_d);
    }

    /// The words a worker's scratch holds for any pass of this plan: a gathered pass's stage
    /// and group, and a deep task.
    pub fn scratch_words(plan: *const Plan) u64 {
        assert(plan.lanes > 0);
        assert(plan.start <= plan.deep_start);
        var result: u64 = 0;
        var layer = plan.start;
        while (layer < plan.deep_start) {
            const g = plan.gathered_layers(layer);
            // A lane-major stage is 64 words a row, other rows the transform's.
            const width = @max(plan.lanes, 8 * batch);
            result = @max(result, 2 * (width << @intCast(g)));
            layer += g;
        }
        if (plan.has_deep()) {
            result = @max(result, @as(u64, plan.lanes) << @intCast(plan.log_task()));
        }
        return result;
    }
};

/// How many rows, as a log, a cache budget of `budget` words holds: at least two, so a pass of
/// no layers never happens. Upstream: `fit`.
pub fn fit(budget: u64, lanes: u32) u32 {
    assert(budget >= 2);
    assert(lanes > 0);
    const rows = @max(budget / lanes, 2);
    return std.math.log2_int(u64, rows);
}

/// From `2^parallel_floor_log` rows on, a deep pass cuts at least a sub-block per worker: this
/// log of them. Upstream: `par_log`.
fn par_log(log_d: u32, workers_log: u32) u32 {
    assert(workers_log < 32);
    if (log_d < parallel_floor_log) return 0;
    assert(log_d >= sub_log_min);
    return @min(workers_log, log_d - sub_log_min);
}

/// The most layers one gathered pass runs: its row group, a stage of a lane-major message's 64
/// words a row or the transform's own rows, in L2. Upstream: `max_g`, which counts the
/// transform's rows alone.
fn gathered_layers_max(lanes: u32) u32 {
    assert(lanes > 0);
    assert(lanes <= l2_words);
    return fit(l2_words, @max(lanes, 8 * batch));
}

/// Where the deep pass of the transform starts: if every layer fits one L3 sub-block, the deep
/// pass is the whole transform, one sweep. Otherwise the deep pass keeps an L2 sub-block of
/// layers, or more where the layers before it would not fit one gathered pass: a larger
/// sub-block costs less than a second sweep of the buffer, and keeps the encode by halves.
/// Upstream: `deep_start`, which keeps one L2 sub-block.
fn deep_start(shape: Shape, workers_log: u32) u32 {
    assert(shape.start <= shape.log_d);
    const l3 = fit(l3_words, shape.lanes);
    const layers = shape.log_d - shape.start;
    const l2 = @max(fit(l2_words, shape.lanes), layers -| gathered_layers_max(shape.lanes));
    const deep = if (layers <= l3) l3 else l2;
    const result = @max(shape.log_d -| deep, par_log(shape.log_d, workers_log), shape.start);
    assert(result <= shape.log_d);
    return result;
}

test "pcs: the plans of the workloads' encodes" {
    // xmss1300's base encode: one gathered pass, then the deep pass.
    const plan = Plan.init(.{ .log_d = 22, .lanes = 48, .start = 2 }, 8);
    try std.testing.expectEqual(12, plan.deep_start);
    try std.testing.expectEqual(10, plan.g_max);
    // sphincs500's and blobs32's: one gathered pass of ten layers, then a larger sub-block.
    const wide = Plan.init(.{ .log_d = 22, .lanes = 40, .start = 1 }, 8);
    try std.testing.expectEqual(11, wide.deep_start);
    try std.testing.expect(wide.rebuilds_from_lanes());
    try std.testing.expect(plan.reads_lanes());
    try std.testing.expect(plan.rebuilds_from_lanes());
    try std.testing.expect(plan.fuses_rows());
    // A transform that fits one L3 sub-block is the deep pass alone.
    const small = Plan.init(.{ .log_d = 10, .lanes = 32, .start = 1 }, 8);
    try std.testing.expectEqual(1, small.deep_start);
    try std.testing.expect(!small.reads_lanes());
}
