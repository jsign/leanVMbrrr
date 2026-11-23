//! Codeword rows read back from what an encode kept: copied from a whole codeword, finished from
//! the sub-blocks before their deep layers, or rebuilt from the lane-major message.
//!
//! Upstream: `crates/experimental_prover/pcs/src/ntt/openings.rs`.

const std = @import("std");
const stdx = @import("../../stdx.zig");
const constants = @import("../../constants.zig");
const Pool = @import("../../parallel/pool.zig");
const kernels = @import("../../kernels/pcs_ntt.zig");
const plan_file = @import("plan.zig");
const passes = @import("passes.zig");
const encode_file = @import("encode.zig");
const layers_file = @import("layers.zig");
const assert = stdx.assert;
const Plan = plan_file.Plan;
const Encoder = passes.Encoder;
const Stage = passes.Stage;
const Lanes = passes.Lanes;
const Codeword = encode_file.Codeword;
const Layers = layers_file.Layers;
const run_layers = layers_file.run_layers;
const batch = plan_file.batch;

/// The most rows one read takes: every leaf of the groups of a level's queries.
pub const positions_max = constants.queries_max << 4;

/// The sub-blocks `positions` fall in, which a codeword kept as nothing rebuilds.
pub fn subs_count(plan: *const Plan, positions: []const u64) u64 {
    const log_sub = plan.log_sub();
    assert(positions.len <= positions_max);
    var count: u64 = 0;
    for (positions, 0..) |q, i| {
        if (i == 0 or q >> @intCast(log_sub) != positions[i - 1] >> @intCast(log_sub)) count += 1;
    }
    assert(count <= positions.len);
    return count;
}

/// The words `rows` needs beside its target: the rebuilt sub-blocks of a codeword kept as
/// nothing.
pub fn rebuild_words(codeword: *const Codeword, subs: u64) u64 {
    assert(subs <= positions_max);
    // Only a codeword built from a lane-major message can be kept as nothing.
    assert(codeword.kind != .nothing or codeword.lanes_count > 0);
    return if (codeword.kind == .nothing) subs * codeword.plan.sub_words() else 0;
}

/// The rows at the sorted `positions` of `codeword`, `lanes` words each, back to back into
/// `target`. A codeword kept as nothing is rebuilt from its lane-major `message` into `buffer`,
/// `rebuild_words` long. Upstream: `rows`.
/// What `rows` reads: the message of a codeword kept as nothing, the sorted positions, and the
/// buffer the sub-blocks are rebuilt in.
pub const Read = struct { message: []const u64, positions: []const u64, buffer: []u64 };

pub fn rows(
    encoder: *const Encoder,
    codeword: *const Codeword,
    read: Read,
    target: []u64,
) void {
    const plan = &codeword.plan;
    const positions = read.positions;
    assert(positions.len <= positions_max);
    assert(target.len == positions.len * plan.lanes);
    for (positions[1..], positions[0..positions.len -| 1]) |q, before| assert(before <= q);
    switch (codeword.kind) {
        .whole => for (positions, 0..) |q, i| {
            const row = codeword.words[@intCast(q * plan.lanes)..][0..plan.lanes];
            @memcpy(target[i * plan.lanes ..][0..plan.lanes], row);
        },
        .before_deep => finished_rows(encoder, plan, .{
            .positions = positions,
            .words = codeword.words,
            .indexed = false,
        }, target),
        .nothing => {
            const subs = subs_count(plan, positions);
            assert(read.buffer.len == subs * plan.sub_words());
            var rebuild: Rebuild = undefined;
            const lanes: Lanes = .{ .words = read.message, .count = codeword.lanes_count };
            rebuild.init(.{ .encoder = encoder, .plan = plan, .lanes = lanes }, positions);
            rebuild.run(read.buffer);
            finished_rows(encoder, plan, .{
                .positions = positions,
                .words = read.buffer,
                .indexed = true,
            }, target);
        },
    }
}

/// Where `finished_rows` reads its sub-blocks before their deep layers: sub-block `sub` at
/// `(sub * sub_words) % words.len` of `words`, or, `indexed`, the `k`-th one touched at
/// `k * sub_words`.
const Subs = struct {
    positions: []const u64,
    words: []const u64,
    indexed: bool,
};

/// The rows at `positions`, from the sub-blocks before their deep layers: each sub-block a
/// position falls in finishes into a worker's scratch, only its queried rows coming out right.
/// Upstream: `finished_rows` and `built_rows`.
fn finished_rows(encoder: *const Encoder, plan: *const Plan, subs: Subs, target: []u64) void {
    assert(subs.positions.len <= positions_max);
    assert(target.len == subs.positions.len * plan.lanes);
    var starts: [positions_max + 1]u32 = undefined;
    var runs: u32 = 0;
    const log_sub = plan.log_sub();
    for (subs.positions, 0..) |q, i| {
        if (i == 0 or q >> @intCast(log_sub) != subs.positions[i - 1] >> @intCast(log_sub)) {
            starts[runs] = @intCast(i);
            runs += 1;
        }
    }
    starts[runs] = @intCast(subs.positions.len);
    assert(plan.sub_words() <= encoder.scratch_words);
    const context: Finish = .{
        .encoder = encoder,
        .plan = plan,
        .subs = subs,
        .starts = starts[0 .. runs + 1],
        .target = target,
    };
    encoder.pool.for_each_range(runs, &context, Finish.run);
}

const Finish = struct {
    encoder: *const Encoder,
    plan: *const Plan,
    subs: Subs,
    starts: []const u32,
    target: []u64,

    fn run(context: *const Finish, worker: u32, range: Pool.Range) void {
        const plan = context.plan;
        const sub_words = plan.sub_words();
        const log_sub = plan.log_sub();
        const scratch = context.encoder.worker_scratch(worker, sub_words);
        var live: [positions_max]u64 = undefined;
        assert(scratch.len == sub_words);
        assert(range.end < context.starts.len);
        for (range.start..range.end) |k| {
            const first = context.starts[k];
            const end = context.starts[k + 1];
            const sub = context.subs.positions[first] >> @intCast(log_sub);
            const mask = (@as(u64, 1) << @intCast(log_sub)) - 1;
            for (live[0 .. end - first], context.subs.positions[first..end]) |*row, q| {
                row.* = q & mask;
            }
            const kept = context.subs.words;
            const at = if (context.subs.indexed) k * sub_words else (sub * sub_words) % kept.len;
            const source = context.subs.words[@intCast(at)..][0..@intCast(sub_words)];
            const layers: Layers = .{
                .log_d = plan.log_d,
                .lanes = plan.lanes,
                .first_layer = plan.deep_start,
                .outer_log = plan.deep_start,
                .sub_index = sub,
            };
            run_layers(context.encoder.twiddles, scratch, source, &layers, live[0 .. end - first]);
            for (first..end, live[0 .. end - first]) |i, row| {
                const words = scratch[@intCast(row * plan.lanes)..][0..plan.lanes];
                @memcpy(context.target[i * plan.lanes ..][0..plan.lanes], words);
            }
        }
    }
};

/// The re-run of the gathered pass of an encode that kept no buffer, for the sub-blocks a read
/// touches. That encode ran one gathered pass over its lane-major message: a group is one residue
/// of one coset, and its transform leaves row `i` of the group as row `r` of sub-block
/// `coset << g | i`. Each group transforms again here, skipping the blocks that feed no queried
/// sub-block. Upstream: `Rebuild`.
const Rebuild = struct {
    encoder: *const Encoder,
    plan: *const Plan,
    stage: Stage,
    /// The distinct sub-blocks the positions fall in, in order, and each one's group row.
    subs: [positions_max]u64,
    locals: [positions_max]u64,
    subs_count: u32,

    const Inputs = struct { encoder: *const Encoder, plan: *const Plan, lanes: Lanes };

    fn init(target: *Rebuild, inputs: Inputs, positions: []const u64) void {
        const encoder = inputs.encoder;
        const plan = inputs.plan;
        const lanes = inputs.lanes;
        assert(plan.rebuilds_from_lanes());
        const g = plan.deep_start - plan.start;
        const message_rows = @as(u64, 1) << @intCast(plan.log_d - plan.start);
        assert(lanes.words.len == lanes.count * message_rows);
        target.encoder = encoder;
        target.plan = plan;
        target.stage = Stage.init(lanes, plan.log_sub(), message_rows, plan.lanes);
        target.subs_count = 0;
        for (positions) |q| {
            const sub = q >> @intCast(plan.log_sub());
            if (target.subs_count > 0 and target.subs[target.subs_count - 1] == sub) continue;
            target.subs[target.subs_count] = sub;
            target.locals[target.subs_count] = sub & ((@as(u64, 1) << @intCast(g)) - 1);
            target.subs_count += 1;
        }
        assert(target.subs_count >= 1);
    }

    /// The sub-blocks back to back into `built`, before their deep layers. Upstream: `run`.
    fn run(rebuild: *const Rebuild, built: []u64) void {
        const plan = rebuild.plan;
        assert(built.len == rebuild.subs_count * plan.sub_words());
        const rows_per_group = @as(u64, 1) << @intCast(plan.deep_start - plan.start);
        assert(2 * rows_per_group * 8 * batch <= rebuild.encoder.scratch_words);
        const context: RebuildRun = .{ .rebuild = rebuild, .built = built };
        const residues = @as(u64, 1) << @intCast(plan.log_sub());
        rebuild.encoder.pool.for_each_range(residues / batch, &context, RebuildRun.run);
    }
};

const RebuildRun = struct {
    rebuild: *const Rebuild,
    built: []u64,

    fn run(context: *const RebuildRun, worker: u32, range: Pool.Range) void {
        const rebuild = context.rebuild;
        const plan = rebuild.plan;
        const g = plan.deep_start - plan.start;
        const stage_words = (@as(u64, 1) << @intCast(g)) * 8 * batch;
        const all = rebuild.encoder.worker_scratch(worker, 2 * stage_words);
        const stage = all[0..@intCast(stage_words)];
        const scratch = all[@intCast(stage_words)..];
        assert(plan.lanes % 8 == 0);
        assert(range.end * batch <= @as(u64, 1) << @intCast(plan.log_sub()));
        for (range.start..range.end) |t| {
            for (0..plan.lanes / 8) |octet| {
                rebuild.stage.fill(stage, t * batch, @intCast(octet));
                var first: u32 = 0;
                while (first < rebuild.subs_count) {
                    const index = rebuild.subs[first] >> @intCast(g);
                    var end = first;
                    while (end < rebuild.subs_count and rebuild.subs[end] >> @intCast(g) == index) {
                        end += 1;
                    }
                    const span: Run = .{
                        .t = t,
                        .octet = @intCast(octet),
                        .first = first,
                        .end = end,
                    };
                    context.coset(scratch, stage, span);
                    first = end;
                }
            }
        }
        kernels.stream_fence();
    }

    const Run = struct { t: u64, octet: u32, first: u32, end: u32 };

    /// One coset's groups from the stage, the queried sub-blocks' rows copied out.
    fn coset(context: *const RebuildRun, scratch: []u64, stage: []const u64, run_: Run) void {
        const rebuild = context.rebuild;
        const plan = rebuild.plan;
        const g = plan.deep_start - plan.start;
        assert(run_.first < run_.end);
        assert(run_.end <= rebuild.subs_count);
        const layers: Layers = .{
            .log_d = plan.deep_start,
            .lanes = 8 * batch,
            .first_layer = plan.start,
            .outer_log = plan.start,
            .sub_index = rebuild.subs[run_.first] >> @intCast(g),
        };
        const live = rebuild.locals[run_.first..run_.end];
        run_layers(rebuild.encoder.twiddles, scratch, stage, &layers, live);
        const sub_words = plan.sub_words();
        for (run_.first..run_.end) |j| {
            const i = rebuild.locals[j];
            for (0..batch) |s| {
                const line = scratch[@intCast((i * batch + s) * 8)..][0..8];
                const row = run_.t * batch + s;
                const at = j * sub_words + row * plan.lanes + 8 * run_.octet;
                kernels.stream_line(@ptrCast(@alignCast(context.built[@intCast(at)..].ptr)), line);
            }
        }
    }
};
