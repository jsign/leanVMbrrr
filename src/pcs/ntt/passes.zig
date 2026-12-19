//! The passes of an encode over its buffer: the gathered passes, which run a few far layers in
//! one sweep of the buffer, one row group at a time, and the deep pass, which runs the near
//! layers on cache-sized sub-blocks and hands their rows to the sink while they are in cache.
//!
//! A gathered row group is the rows `r + i * step`, `i < 2^g`, of one block of the pass's first
//! layer, `step = 2^(log_d - layer - g)` and the residue `r < step`: exactly the rows the next
//! `g` layers pair with each other. Its transform in scratch takes the twiddles of the whole one,
//! since a row's block index at those layers drops the residue. A task takes a range of residues,
//! over every block the buffer holds, so no task reads rows another writes.
//!
//! Upstream: `crates/experimental_prover/pcs/src/ntt/gathered.rs`, `stage.rs`, `deep.rs`,
//! `source.rs` and `window.rs`.

const std = @import("std");
const stdx = @import("../../stdx.zig");
const Pool = @import("../../parallel/pool.zig");
const kernels = @import("../../kernels/pcs_ntt.zig");
const plan_file = @import("plan.zig");
const layers_file = @import("layers.zig");
const Twiddles = @import("twiddles.zig").Twiddles;
const assert = stdx.assert;
const Plan = plan_file.Plan;
const Layers = layers_file.Layers;
const run_layers = layers_file.run_layers;
const batch = plan_file.batch;

/// Buffers of at least this many words take streaming stores for what a pass does not read
/// back: they are evicted from L3 before the next pass. Upstream: `STREAM_MIN_WORDS`.
pub const stream_words_min = 1 << 23;
/// Words a transpose tile of a lane-major message holds. Upstream: `TILE_WORDS`.
pub const tile_words = 4096;
/// Words a replica copy task takes. Upstream: the `CHUNK` of `replicate`.
const copy_words = 1 << 14;

/// What an encode runs on: the twiddles, the pool, and every worker's scratch, `scratch_words`
/// words each.
pub const Encoder = struct {
    twiddles: *const Twiddles,
    pool: *Pool,
    scratch: []u64,
    scratch_words: u64,

    pub fn worker_scratch(encoder: *const Encoder, worker: u32, words: u64) []u64 {
        assert(words <= encoder.scratch_words);
        assert((worker + 1) * encoder.scratch_words <= encoder.scratch.len);
        return encoder.scratch[@intCast(worker * encoder.scratch_words)..][0..@intCast(words)];
    }
};

/// The words an encode transforms, and which part of the codeword they are: all the cosets, or
/// those from row `first_row` on. Upstream: `Window`.
pub const Window = struct {
    words: []u64,
    lanes: u32,
    first_row: u64,

    pub fn init(words: []u64, lanes: u32, first_row: u64) Window {
        assert(lanes > 0);
        assert(words.len % lanes == 0);
        return .{ .words = words, .lanes = lanes, .first_row = first_row };
    }

    /// Whether this buffer's write-backs stream.
    pub fn stream(window: *const Window) bool {
        assert(window.lanes > 0);
        assert(window.words.len % window.lanes == 0);
        return window.words.len >= stream_words_min;
    }

    /// Whether write-backs stream whole aligned cache lines.
    fn streams_lines(window: *const Window) bool {
        assert(window.lanes > 0);
        assert(window.words.len % window.lanes == 0);
        const aligned = @intFromPtr(window.words.ptr) % kernels.line_bytes == 0;
        return window.stream() and window.lanes % 8 == 0 and aligned;
    }

    pub fn rows(window: *const Window) u64 {
        assert(window.lanes > 0);
        assert(window.words.len % window.lanes == 0);
        return window.words.len / window.lanes;
    }

    /// The first word of row `r` of block `block`, in blocks of `block_rows` rows.
    fn row(window: *const Window, block_rows: u64, block: u64, r: u64) u64 {
        assert(r < block_rows);
        const global = block * block_rows + r;
        assert(global >= window.first_row);
        return (global - window.first_row) * window.lanes;
    }
};

/// A lane-major message: `count` lane blocks, each as long as the message has rows.
pub const Lanes = struct {
    words: []const u64,
    count: u32,
};

/// Where the blocks of a transform's first layer come from. Upstream: `Source`.
pub const Source = union(enum) {
    /// The buffer holds them: every pass after the first.
    replicas,
    /// Each is a copy of the buffer's own block 0, which the first pass overwrites last.
    in_place,
    /// Each is a copy of this row-major message.
    rows: []const u64,
    /// Each is this lane-major message transposed; the buffer holds the cosets from its
    /// `first_row` on.
    lanes: Lanes,
};

/// One gathered pass: layers `layer..layer + g` in one sweep of the buffer. Upstream:
/// `GatheredPass`.
pub const Gathered = struct {
    encoder: *const Encoder,
    window: *const Window,
    source: Source,
    stage: Stage,
    layer: u32,
    g: u32,
    first_block: u64,
    blocks: u64,
    block_rows: u64,
    step: u64,
    /// Words of a row of the group, and of the group.
    width: u32,
    group_words: u64,
    /// Residues one step of a task takes, and the words of its stage and scratch buffers.
    batch: u32,
    stage_words: u64,
    scratch_words: u64,
    /// How a finished group drains: in pieces of `piece` words, `piece_stride` apart.
    piece: u32,
    piece_stride: u32,
    stream: bool,

    pub fn init(
        target: *Gathered,
        context: struct { encoder: *const Encoder, plan: *const Plan, window: *const Window },
        layer: u32,
        source: Source,
    ) void {
        const plan = context.plan;
        const window = context.window;
        const g = plan.gathered_layers(layer);
        assert(g >= 1);
        const log_step = plan.log_d - layer - g;
        const block_rows = @as(u64, 1) << @intCast(plan.log_d - layer);
        const blocks = window.rows() / block_rows;
        const staged = source == .lanes;
        const gathers = source == .rows or source == .in_place;
        const uses_stage = staged or gathers;
        const width: u32 = if (staged) 8 * batch else window.lanes;
        const group_words = @as(u64, width) << @intCast(g);
        const streams = window.streams_lines();
        const piece: u32 = if (staged or streams) 8 else window.lanes;
        target.* = .{
            .encoder = context.encoder,
            .window = window,
            .source = source,
            .stage = if (staged)
                Stage.init(source.lanes, log_step, block_rows, window.lanes)
            else
                undefined,
            .layer = layer,
            .g = g,
            .first_block = window.first_row / block_rows,
            .blocks = blocks,
            .block_rows = block_rows,
            .step = @as(u64, 1) << @intCast(log_step),
            .width = width,
            .group_words = group_words,
            .batch = if (staged) batch else 1,
            .stage_words = if (uses_stage) group_words else 0,
            .scratch_words = if (!uses_stage or blocks > 1) group_words else 0,
            .piece = piece,
            .piece_stride = if (staged) window.lanes else piece,
            .stream = streams,
        };
        assert(target.blocks >= 1);
        assert(window.rows() % block_rows == 0);
        assert(target.step % target.batch == 0);
        assert(target.width % target.piece == 0);
    }

    /// Sweep the buffer once, one task per range of residues. Upstream: `run`.
    pub fn run(pass: *const Gathered) void {
        assert(pass.step % pass.batch == 0);
        assert(pass.stage_words + pass.scratch_words <= pass.encoder.scratch_words);
        pass.encoder.pool.for_each_range(pass.step / pass.batch, pass, run_range);
    }

    fn run_range(pass: *const Gathered, worker: u32, range: Pool.Range) void {
        const words = pass.stage_words + pass.scratch_words;
        const all = pass.encoder.worker_scratch(worker, words);
        const stage = all[0..@intCast(pass.stage_words)];
        const scratch = all[@intCast(pass.stage_words)..];
        assert(range.start <= range.end);
        assert(range.end * pass.batch <= pass.step);
        if (pass.source == .lanes) {
            pass.range_staged(stage, scratch, range);
        } else {
            for (range.start..range.end) |t| pass.residue(stage, scratch, t);
        }
        if (pass.stream) kernels.stream_fence();
    }

    /// One octet of lanes across the task's residues at a time, keeping eight sequential streams
    /// active instead of one per lane. The last block transforms `stage` in place.
    fn range_staged(pass: *const Gathered, stage: []u64, scratch: []u64, range: Pool.Range) void {
        const lanes = pass.window.lanes;
        assert(lanes % 8 == 0);
        assert(stage.len == pass.group_words);
        for (0..lanes / 8) |octet| {
            for (range.start..range.end) |t| {
                const r = t * pass.batch;
                pass.stage.fill(stage, r, @intCast(octet));
                var block = pass.first_block + pass.blocks;
                while (block > pass.first_block) {
                    block -= 1;
                    const at = pass.window.row(pass.block_rows, block, r) + 8 * octet;
                    if (block == pass.first_block) {
                        const place: Group = .{ .block = block, .from = null, .at = at };
                        pass.transform_and_drain(stage, place);
                    } else {
                        const place: Group = .{ .block = block, .from = stage, .at = at };
                        pass.transform_and_drain(scratch, place);
                    }
                }
            }
        }
    }

    /// Residue `r`'s group in every block, block 0 last: a message may be the buffer's block 0.
    fn residue(pass: *const Gathered, stage: []u64, scratch: []u64, r: u64) void {
        assert(r < pass.step);
        assert(stage.len == pass.stage_words);
        const message: ?[]const u64 = switch (pass.source) {
            .rows => |rows| rows,
            .in_place => pass.window.words,
            .replicas, .lanes => null,
        };
        if (message) |words| {
            const first = pass.window.row(pass.block_rows, pass.first_block, r);
            pass.gather(stage, words[@intCast(first)..]);
            var block = pass.first_block + pass.blocks;
            while (block > pass.first_block) {
                block -= 1;
                const at = pass.window.row(pass.block_rows, block, r);
                if (block == pass.first_block) {
                    pass.transform_and_drain(stage, .{ .block = block, .from = null, .at = at });
                } else {
                    pass.transform_and_drain(scratch, .{
                        .block = block,
                        .from = stage,
                        .at = at,
                    });
                }
            }
        } else {
            var block = pass.first_block + pass.blocks;
            while (block > pass.first_block) {
                block -= 1;
                const at = pass.window.row(pass.block_rows, block, r);
                pass.gather(scratch, pass.window.words[@intCast(at)..]);
                pass.transform_and_drain(scratch, .{ .block = block, .from = null, .at = at });
            }
        }
    }

    /// The group's rows, `step` rows apart from the start of `source`, into `target`.
    fn gather(pass: *const Gathered, target: []u64, source: []const u64) void {
        const lanes = pass.window.lanes;
        assert(target.len == pass.group_words);
        assert(pass.width == lanes);
        for (0..@as(u64, 1) << @intCast(pass.g)) |i| {
            const from = source[@intCast(i * pass.step * lanes)..][0..lanes];
            @memcpy(target[@intCast(i * lanes)..][0..lanes], from);
        }
    }

    const Group = struct { block: u64, from: ?[]const u64, at: u64 };

    /// Transform a group as block `block` of the pass's layer (in place in `target`, or copying
    /// from `from`), and send it back to word `at` on. Upstream: `transform_and_drain`.
    fn transform_and_drain(pass: *const Gathered, target: []u64, place: Group) void {
        assert(target.len >= pass.group_words);
        assert(place.block - pass.first_block < pass.blocks);
        const buf = target[0..@intCast(pass.group_words)];
        const layers: Layers = .{
            .log_d = pass.layer + pass.g,
            .lanes = pass.width,
            .first_layer = pass.layer,
            .outer_log = pass.layer,
            .sub_index = place.block,
        };
        run_layers(pass.encoder.twiddles, buf, place.from, &layers, null);
        const stride = pass.step * pass.window.lanes;
        const pieces = pass.width / pass.piece;
        for (0..@as(u64, 1) << @intCast(pass.g)) |i| {
            const row = buf[@intCast(i * pass.width)..][0..pass.width];
            for (0..pieces) |k| {
                const at: usize = @intCast(place.at + i * stride + k * pass.piece_stride);
                const piece = row[k * pass.piece ..][0..pass.piece];
                if (pass.stream) {
                    const address = pass.window.words[at..].ptr;
                    const line: *align(64) [8]u64 = @ptrCast(@alignCast(address));
                    kernels.stream_line(line, piece[0..8]);
                } else {
                    @memcpy(pass.window.words[at..][0..pass.piece], piece);
                }
            }
        }
    }
};

/// The transpose of a lane-major message through a stage, for one gathered pass. Word `w` of a
/// row of `row_words` is lane block `row_words - 1 - w` of the message, or zero while `w` is
/// below the padding. Upstream: `Stage`.
pub const Stage = struct {
    lanes: Lanes,
    log_step: u32,
    message_rows: u64,
    row_words: u32,

    pub fn init(lanes: Lanes, log_step: u32, message_rows: u64, row_words: u32) Stage {
        assert(lanes.count <= row_words);
        assert(lanes.words.len == lanes.count * message_rows);
        return .{
            .lanes = lanes,
            .log_step = log_step,
            .message_rows = message_rows,
            .row_words = row_words,
        };
    }

    /// One octet of lanes of the `batch` residues from `t0` into `stage`, `stage.len / 64` rows
    /// of 64 words: lane `8 * octet + k` of row `t0 + s + i * step` is word `(i * 8 + s) * 8 + k`.
    /// Upstream: `Stage::fill`.
    pub fn fill(stage: *const Stage, target: []u64, t0: u64, octet: u32) void {
        assert(target.len % 64 == 0);
        assert(t0 % batch == 0);
        const rows = target.len / 64;
        if (rows == 0) return;
        const step = @as(u64, 1) << @intCast(stage.log_step);
        assert(t0 + (rows - 1) * step + batch <= stage.message_rows);
        const pad = stage.row_words - stage.lanes.count;
        var zeros: u8 = 0;
        var bases: [8][*]const u64 = undefined;
        const words = stage.lanes.words;
        for (0..8) |k| {
            const lane = 8 * octet + k;
            if (lane < pad) {
                zeros |= @as(u8, 1) << @intCast(k);
                bases[k] = words.ptr;
            } else {
                const block = (stage.row_words - 1 - lane) * stage.message_rows;
                bases[k] = words[@intCast(block + t0)..].ptr;
            }
        }
        if (zeros == 0) {
            for (0..rows) |i| {
                kernels.transpose_tile_quad(false, target[i * 64 ..][0..64], &bases, i * step, 0);
            }
        } else {
            for (0..rows) |i| {
                kernels.transpose_tile_quad(
                    true,
                    target[i * 64 ..][0..64],
                    &bases,
                    i * step,
                    zeros,
                );
            }
        }
    }
};

/// The deep pass: layers `deep_start..log_d`, one task of `2^log_task` rows at a time. With a
/// separate message each task is built in scratch, and written out if there is a buffer.
/// Otherwise the layers run where the buffer holds them, or, deferred, in scratch, the buffer
/// keeping its state before them. Each finished task goes to the sink while it is in cache, if
/// `sinks`. Upstream: `DeepPass`.
pub fn Deep(comptime Sink: type) type {
    // A sink is handed over by reference: each task's rows go to the one builder.
    comptime assert(@typeInfo(Sink) == .pointer);
    return struct {
        const Pass = @This();

        encoder: *const Encoder,
        plan: Plan,
        log_task: u32,
        task_words: u64,
        outer: u32,
        deferred: bool,
        sink: ?Sink,

        pub fn init(encoder: *const Encoder, plan: *const Plan, sink: ?Sink, deferred: bool) Pass {
            const log_task = plan.log_task();
            assert(log_task <= plan.log_d);
            const result: Pass = .{
                .encoder = encoder,
                .plan = plan.*,
                .log_task = log_task,
                .task_words = @as(u64, plan.lanes) << @intCast(log_task),
                .outer = plan.log_d - log_task,
                .deferred = deferred,
                .sink = sink,
            };
            assert(result.task_words <= encoder.scratch_words);
            return result;
        }

        fn layers(pass: *const Pass, task: u64) Layers {
            assert(pass.outer + pass.log_task == pass.plan.log_d);
            assert(task < @as(u64, 1) << @intCast(pass.outer));
            return .{
                .log_d = pass.plan.log_d,
                .lanes = pass.plan.lanes,
                .first_layer = pass.plan.deep_start,
                .outer_log = pass.outer,
                .sub_index = task,
            };
        }

        const WithMessage = struct { pass: *const Pass, out: ?*const Window, message: []const u64 };

        /// Build each task from a separate message in scratch, hand it over, then write it out
        /// once into `out`, if given. Upstream: `with_message`.
        pub fn with_message(pass: *const Pass, out: ?*const Window, message: []const u64) void {
            assert(message.len > 0);
            if (out) |window| assert(window.words.len == pass.task_words << @intCast(pass.outer));
            const context: WithMessage = .{ .pass = pass, .out = out, .message = message };
            const tasks = @as(u64, 1) << @intCast(pass.outer);
            pass.encoder.pool.for_each_range(tasks, &context, task_message);
        }

        fn task_message(context: *const WithMessage, worker: u32, range: Pool.Range) void {
            const pass = context.pass;
            const message = context.message;
            const scratch = pass.encoder.worker_scratch(worker, pass.task_words);
            const stream = if (context.out) |out| out.stream() else false;
            assert(scratch.len == pass.task_words);
            assert(range.end <= @as(u64, 1) << @intCast(pass.outer));
            for (range.start..range.end) |task| {
                // A task sits at one offset of every replica, or covers whole replicas.
                const offset = (task * pass.task_words) % message.len;
                var from: ?[]const u64 = null;
                if (pass.task_words <= message.len) {
                    from = message[@intCast(offset)..][0..@intCast(pass.task_words)];
                } else {
                    var at: u64 = 0;
                    while (at < scratch.len) : (at += message.len) {
                        @memcpy(scratch[@intCast(at)..][0..message.len], message);
                    }
                }
                run_layers(pass.encoder.twiddles, scratch, from, &pass.layers(task), null);
                if (pass.sink) |sink| sink.absorb(task << @intCast(pass.log_task), scratch);
                const out = context.out orelse continue;
                const target = out.words[@intCast(task * pass.task_words)..][0..scratch.len];
                if (stream) kernels.stream_copy(target, scratch) else @memcpy(target, scratch);
            }
            if (stream) kernels.stream_fence();
        }

        const InPlace = struct { pass: *const Pass, window: *const Window };

        /// The buffer holds the replicas: run the layers where they are, or in scratch when
        /// deferred. Upstream: `in_place`.
        pub fn in_place(pass: *const Pass, window: *const Window) void {
            assert(window.words.len % pass.task_words == 0);
            assert(window.first_row % (@as(u64, 1) << @intCast(pass.log_task)) == 0);
            const context: InPlace = .{ .pass = pass, .window = window };
            const tasks = window.words.len / pass.task_words;
            pass.encoder.pool.for_each_range(tasks, &context, task_in_place);
        }

        fn task_in_place(context: *const InPlace, worker: u32, range: Pool.Range) void {
            const pass = context.pass;
            const first_task = context.window.first_row >> @intCast(pass.log_task);
            assert(first_task << @intCast(pass.log_task) == context.window.first_row);
            assert(range.end * pass.task_words <= context.window.words.len);
            for (range.start..range.end) |local| {
                const task = first_task + local;
                const words = context.window.words[@intCast(local * pass.task_words)..];
                const block = words[0..@intCast(pass.task_words)];
                const first_row = task << @intCast(pass.log_task);
                if (pass.deferred) {
                    const scratch = pass.encoder.worker_scratch(worker, pass.task_words);
                    run_layers(pass.encoder.twiddles, scratch, block, &pass.layers(task), null);
                    if (pass.sink) |sink| sink.absorb(first_row, scratch);
                } else {
                    run_layers(pass.encoder.twiddles, block, null, &pass.layers(task), null);
                    if (pass.sink) |sink| sink.absorb(first_row, block);
                }
            }
        }
    };
}

/// Fill every replica of the buffer with a copy of `message`, or of its own block 0 when
/// `message` is null. Upstream: `replicate`.
pub fn replicate(
    encoder: *const Encoder,
    window: *const Window,
    message: ?[]const u64,
    block_words: u64,
) void {
    assert(window.words.len % block_words == 0);
    if (message) |words| assert(words.len == block_words);
    const context: Replicate = .{
        .window = window,
        .message = message orelse window.words[0..@intCast(block_words)],
        .in_place = message == null,
        .replicas = window.words.len / block_words,
    };
    const chunks = stdx.div_ceil(block_words, copy_words);
    encoder.pool.for_each_range(chunks * context.replicas, &context, Replicate.run);
}

const Replicate = struct {
    window: *const Window,
    message: []const u64,
    in_place: bool,
    replicas: u64,

    fn run(context: *const Replicate, worker: u32, range: Pool.Range) void {
        assert(worker < Pool.workers_max);
        assert(context.replicas >= 1);
        // The replica index innermost, so one worker copies a chunk into several replicas while
        // it is cached.
        for (range.start..range.end) |t| {
            const chunk = t / context.replicas;
            const replica = t % context.replicas;
            if (context.in_place and replica == 0) continue;
            const start = chunk * copy_words;
            const length = @min(copy_words, context.message.len - start);
            const at = replica * context.message.len + start;
            const source = context.message[@intCast(start)..][0..@intCast(length)];
            @memcpy(context.window.words[@intCast(at)..][0..@intCast(length)], source);
        }
    }
};

/// Transpose a lane-major message into the first `row_words << log_rows` words of the buffer,
/// rows of `row_words` with the padding lanes first and lane block `row_words - 1 - t` in lane
/// `t`, one cache-resident tile at a time. Upstream: `transpose_lane_major`.
pub fn transpose_lane_major(
    encoder: *const Encoder,
    window: *const Window,
    lanes: Lanes,
    log_rows: u32,
) void {
    const row_words = window.lanes;
    const rows = @as(u64, 1) << @intCast(log_rows);
    assert(lanes.count <= row_words);
    assert(lanes.words.len == lanes.count * rows);
    assert(row_words <= tile_words);
    const tile_log = std.math.log2_int(u64, tile_words / row_words);
    const tile_rows = @min(@as(u64, 1) << @intCast(tile_log), rows);
    const context: Transpose = .{
        .encoder = encoder,
        .out = window.words[0..@intCast(rows * row_words)],
        .lanes = lanes,
        .rows = rows,
        .row_words = row_words,
        .tile_rows = tile_rows,
    };
    encoder.pool.for_each_range(rows / tile_rows, &context, Transpose.run);
}

const Transpose = struct {
    encoder: *const Encoder,
    out: []u64,
    lanes: Lanes,
    rows: u64,
    row_words: u32,
    tile_rows: u64,

    fn run(context: *const Transpose, worker: u32, range: Pool.Range) void {
        const tile_size = context.tile_rows * context.row_words;
        const tile = context.encoder.worker_scratch(worker, tile_size);
        const pad = context.row_words - context.lanes.count;
        const stream = context.out.len >= stream_words_min;
        assert(context.lanes.count <= context.row_words);
        assert(context.rows % context.tile_rows == 0);
        for (range.start..range.end) |t| {
            const r0 = t * context.tile_rows;
            for (0..context.row_words) |lane| {
                var slot: u64 = lane;
                const block = context.row_words - 1 - lane;
                for (0..context.tile_rows) |i| {
                    const at = block * context.rows + r0 + i;
                    tile[@intCast(slot)] = if (lane < pad) 0 else context.lanes.words[@intCast(at)];
                    slot += context.row_words;
                }
            }
            const target = context.out[@intCast(t * tile_size)..][0..@intCast(tile_size)];
            if (stream) kernels.stream_copy(target, tile) else @memcpy(target, tile);
        }
        if (stream) kernels.stream_fence();
    }
};
