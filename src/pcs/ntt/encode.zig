//! The encodes: each composes the plan, the gathered passes and the deep pass into one
//! transform, and they differ in their source and in what they keep of the codeword.
//!
//! A large transform is bound by memory bandwidth, so its cost is its number of sweeps of the
//! buffer. The far layers run as gathered passes, the first of which reads the message itself,
//! so the replication into the cosets is free; the near layers run as one deep pass, whose
//! sub-blocks go to the sink while they are in cache.
//!
//! Upstream: `crates/experimental_prover/pcs/src/ntt/encode.rs`.

const std = @import("std");
const stdx = @import("../../stdx.zig");
const plan_file = @import("plan.zig");
const passes = @import("passes.zig");
const Pool = @import("../../parallel/pool.zig");
const assert = stdx.assert;
const Plan = plan_file.Plan;
const Encoder = passes.Encoder;
const Window = passes.Window;
const Source = passes.Source;
const Lanes = passes.Lanes;
const Gathered = passes.Gathered;

/// What an encode keeps of its codeword. Upstream: `Keep`.
pub const Keep = enum {
    /// All of it: the deep pass is written back.
    whole,
    /// The buffer as the gathered passes leave it: a row read runs the deep layers again.
    before_deep,
    /// None of it, if the plan allows: a row read recomputes the row from the message.
    nothing,
};

/// What an encode kept of its codeword, and its plan, for `rows` to read rows from.
/// Upstream: `Codeword`.
pub const Codeword = struct {
    kind: Keep,
    /// The codeword, or, before its deep layers, the buffer or a message every sub-block is a
    /// replica of. Empty when nothing is kept.
    words: []const u64,
    plan: Plan,
    /// The lanes of the lane-major message a codeword kept as nothing is rebuilt from.
    lanes_count: u32,
};

/// A sink that keeps nothing.
pub const NoSink = struct {
    pub fn absorb(sink: *const NoSink, first_row: u64, rows: []const u64) void {
        _ = sink;
        assert(rows.len > 0);
        assert(first_row < std.math.maxInt(u64));
    }
};

pub const LaneMajor = struct {
    message: []const u64,
    lanes_count: u32,
    row_words: u32,
    log_inv_rate: u32,
    keep: Keep,
};

/// Whether a lane-major encode that keeps nothing runs on half of the cosets at a time: one
/// gathered pass reads the message and covers the layers before the deep pass.
pub fn by_halves(plan: *const Plan, keep: Keep) bool {
    assert(plan.start <= plan.deep_start);
    assert(plan.lanes > 0);
    return keep == .nothing and plan.rebuilds_from_lanes();
}

/// The plan of a lane-major encode of `2^log_rows` message rows.
pub const LaneMajorShape = struct { log_rows: u32, row_words: u32, log_inv_rate: u32 };

pub fn lane_major_plan(shape: LaneMajorShape, worker_count: u32) Plan {
    assert(shape.row_words > 0);
    assert(shape.log_inv_rate >= 1);
    return Plan.init(.{
        .log_d = shape.log_rows + shape.log_inv_rate,
        .lanes = shape.row_words,
        .start = shape.log_inv_rate,
    }, worker_count);
}

/// The words of the buffer a lane-major encode transforms: half the codeword when it runs by
/// halves, the whole otherwise.
pub fn lane_major_buffer_words(plan: *const Plan, keep: Keep) u64 {
    assert(plan.start >= 1);
    assert(plan.lanes > 0);
    const words = plan.words();
    return if (by_halves(plan, keep)) words / 2 else words;
}

/// Encode a lane-major message, handing `sink` every finished block, and keep what `encode.keep`
/// asks for. The result equals the transpose of the message into block 0 followed by the
/// in-place encode. With `keep = .nothing` and a plan that can rebuild rows from the lanes, the
/// encode runs once per half of the cosets in a half-size buffer, and the deep pass goes to the
/// sink only. Upstream: `encode_lane_major`.
pub fn encode_lane_major(
    encoder: *const Encoder,
    encode: *const LaneMajor,
    buffer: []u64,
    sink: anytype,
) Codeword {
    assert(encode.lanes_count > 0);
    assert(encode.lanes_count <= encode.row_words);
    assert(encode.log_inv_rate >= 1);
    const message_rows = encode.message.len / encode.lanes_count;
    assert(encode.message.len == encode.lanes_count * message_rows);
    const plan = lane_major_plan(.{
        .log_rows = std.math.log2_int(u64, message_rows),
        .row_words = encode.row_words,
        .log_inv_rate = encode.log_inv_rate,
    }, encoder.pool.worker_count);
    const halves = by_halves(&plan, encode.keep);
    assert(buffer.len == lane_major_buffer_words(&plan, encode.keep));
    const held = (@as(u64, 1) << @intCast(encode.log_inv_rate)) >> @intFromBool(halves);
    var deferred = false;
    var first = @as(u64, 1) << @intCast(encode.log_inv_rate);
    while (first > 0) {
        first -= held;
        const window = Window.init(buffer, encode.row_words, first * message_rows);
        const lanes: Lanes = .{ .words = encode.message, .count = encode.lanes_count };
        deferred = transform(encoder, &window, .{
            .start = encode.log_inv_rate,
            .source = .{ .lanes = lanes },
            .defer_deep = encode.keep != .whole,
        }, sink);
    }
    const kind: Keep = if (!deferred) .whole else if (halves) .nothing else .before_deep;
    return .{
        .kind = kind,
        .words = if (kind == .nothing) &.{} else buffer,
        .plan = plan,
        .lanes_count = encode.lanes_count,
    };
}

pub const RowMajor = struct {
    message: []const u64,
    lanes: u32,
    log_inv_rate: u32,
    defer_deep: bool,
};

/// The plan of a row-major encode.
pub fn rows_plan(encode: *const RowMajor, worker_count: u32) Plan {
    assert(encode.lanes > 0);
    assert(encode.message.len % encode.lanes == 0);
    const message_rows = encode.message.len / encode.lanes;
    return Plan.init(.{
        .log_d = std.math.log2_int(u64, message_rows) + encode.log_inv_rate,
        .lanes = encode.lanes,
        .start = encode.log_inv_rate,
    }, worker_count);
}

/// Whether a row-major encode writes no buffer: deferred, every layer deep, the message every
/// sub-block is a replica of.
pub fn rows_message_only(plan: *const Plan, defer_deep: bool) bool {
    assert(plan.start <= plan.deep_start);
    assert(plan.deep_start <= plan.log_d);
    return defer_deep and plan.deep_start == plan.start and plan.fuses_rows();
}

/// The words of the buffer a row-major encode writes.
pub fn rows_buffer_words(plan: *const Plan, defer_deep: bool) u64 {
    assert(plan.lanes > 0);
    assert(plan.log_d < 64);
    return if (rows_message_only(plan, defer_deep)) 0 else plan.words();
}

/// Encode a row-major message held apart, handing `sink` every finished block of rows. With
/// `defer_deep`, the deep pass is not written back and the codeword is kept before it; when every
/// layer is deep, only the message is kept and no buffer is written.
/// Upstream: `encode_interleaved_with`.
pub fn encode_rows(
    encoder: *const Encoder,
    encode: *const RowMajor,
    buffer: []u64,
    sink: anytype,
) Codeword {
    assert(encode.lanes > 0);
    assert(encode.message.len % encode.lanes == 0);
    const plan = rows_plan(encode, encoder.pool.worker_count);
    assert(buffer.len == rows_buffer_words(&plan, encode.defer_deep));
    if (rows_message_only(&plan, encode.defer_deep)) {
        const deep = passes.Deep(@TypeOf(sink)).init(encoder, &plan, sink, true);
        deep.with_message(null, encode.message);
        return .{ .kind = .before_deep, .words = encode.message, .plan = plan, .lanes_count = 0 };
    }
    const window = Window.init(buffer, encode.lanes, 0);
    const deferred = transform(encoder, &window, .{
        .start = encode.log_inv_rate,
        .source = .{ .rows = encode.message },
        .defer_deep = encode.defer_deep,
    }, sink);
    return .{
        .kind = if (deferred) .before_deep else .whole,
        .words = buffer,
        .plan = plan,
        .lanes_count = 0,
    };
}

const Transform = struct { start: u32, source: Source, defer_deep: bool };

/// Layers `start..log_d` in as few sweeps of the buffer as the plan allows: the gathered
/// passes, the replicas a deep-only plan cannot build itself, the deep pass, and the rows handed
/// over. Returns whether the deep pass was deferred. Upstream: `transform`.
fn transform(
    encoder: *const Encoder,
    window: *const Window,
    options: Transform,
    sink: anytype,
) bool {
    var source = options.source;
    const log_d = switch (source) {
        .lanes => |lanes| std.math.log2_int(u64, lanes.words.len / lanes.count) + options.start,
        else => std.math.log2_int(u64, window.rows()),
    };
    const plan_shape: plan_file.Shape = .{
        .log_d = log_d,
        .lanes = window.lanes,
        .start = options.start,
    };
    const plan = Plan.init(plan_shape, encoder.pool.worker_count);
    assert(plan.scratch_words() <= encoder.scratch_words);
    if (source == .lanes and !plan.reads_lanes()) {
        // A partial buffer needs the gathered pass.
        assert(window.rows() == @as(u64, 1) << @intCast(log_d));
        passes.transpose_lane_major(encoder, window, source.lanes, log_d - options.start);
        source = .in_place;
    }
    var layer = plan.start;
    while (layer < plan.deep_start) {
        var pass: Gathered = undefined;
        pass.init(.{ .encoder = encoder, .plan = &plan, .window = window }, layer, source);
        pass.run();
        layer += pass.g;
        source = .replicas;
    }
    const block_words = window.words.len >> @intCast(options.start);
    switch (source) {
        .in_place => passes.replicate(encoder, window, null, block_words),
        .rows => |rows| if (!plan.has_deep()) passes.replicate(encoder, window, rows, block_words),
        .replicas, .lanes => {},
    }
    if (source == .in_place or (source == .rows and !plan.has_deep())) source = .replicas;
    const fused = plan.fuses_rows();
    const deferred = options.defer_deep and fused and source == .replicas;
    if (plan.has_deep()) {
        const deep_sink: ?@TypeOf(sink) = if (fused) sink else null;
        const deep = passes.Deep(@TypeOf(sink)).init(encoder, &plan, deep_sink, deferred);
        switch (source) {
            .rows => |rows| deep.with_message(window, rows),
            else => deep.in_place(window),
        }
    }
    if (!fused) hand_over(encoder, window, &plan, sink);
    return deferred;
}

/// Hand every row of the buffer to the sink, in parallel blocks, four a worker.
/// Upstream: `hand_over`.
fn hand_over(
    encoder: *const Encoder,
    window: *const Window,
    plan: *const Plan,
    sink: anytype,
) void {
    const Context = struct {
        window: *const Window,
        log_rows: u32,
        sink: @TypeOf(sink),

        fn run(context: *const @This(), worker: u32, range: Pool.Range) void {
            assert(worker < 64);
            const block_words = @as(u64, context.window.lanes) << @intCast(context.log_rows);
            for (range.start..range.end) |i| {
                const words = context.window.words[@intCast(i * block_words)..];
                const first_row = context.window.first_row + (i << @intCast(context.log_rows));
                context.sink.absorb(first_row, words[0..@intCast(block_words)]);
            }
        }
    };
    const log_rows = @min(plan.log_handover_rows(), std.math.log2_int(u64, window.rows()));
    const context: Context = .{ .window = window, .log_rows = log_rows, .sink = sink };
    encoder.pool.for_each_range(window.rows() >> @intCast(log_rows), &context, Context.run);
}

/// The words a worker's scratch holds for every pass of an encode of this plan and every read of
/// its rows: the passes', a transpose tile, a sub-block, and a rebuild's stage and group.
pub fn scratch_words(plan: *const Plan) u64 {
    assert(plan.lanes > 0);
    assert(plan.start <= plan.deep_start);
    var result = @max(plan.scratch_words(), passes.tile_words, plan.sub_words());
    if (plan.rebuilds_from_lanes()) {
        const g = plan.deep_start - plan.start;
        result = @max(result, 2 * (@as(u64, 8 * plan_file.batch) << @intCast(g)));
    }
    return std.mem.alignForward(u64, result, 8);
}

const Twiddles = @import("twiddles.zig").Twiddles;
const layers_file = @import("layers.zig");
const rows_file = @import("rows.zig");
const testing = @import("../../primitives/testing.zig");

/// A sink that keeps the rows it was handed, and counts them: each row must come once.
const TestSink = struct {
    rows: []u64,
    seen: []std.atomic.Value(u32),
    lanes: u32,

    pub fn absorb(sink: *const TestSink, first_row: u64, rows: []const u64) void {
        assert(rows.len % sink.lanes == 0);
        assert(first_row + rows.len / sink.lanes <= sink.seen.len);
        @memcpy(sink.rows[@intCast(first_row * sink.lanes)..][0..rows.len], rows);
        for (sink.seen[@intCast(first_row)..][0..@intCast(rows.len / sink.lanes)]) |*seen| {
            _ = seen.fetchAdd(1, .monotonic);
        }
    }
};

const TestRun = struct {
    gpa: std.mem.Allocator,
    twiddles: *const Twiddles,
    pool: *Pool,
    state: *u64,
};

/// The encoder of a plan, its scratch from `gpa`.
fn test_encoder(run: *const TestRun, plan: *const Plan) !Encoder {
    assert(run.pool.worker_count >= 1);
    assert(plan.lanes > 0);
    const words = scratch_words(plan);
    const scratch = try run.gpa.alignedAlloc(u64, .@"64", words * run.pool.worker_count);
    return .{
        .twiddles = run.twiddles,
        .pool = run.pool,
        .scratch = scratch,
        .scratch_words = words,
    };
}

fn test_free_encoder(run: *const TestRun, encoder: *const Encoder) void {
    assert(encoder.scratch_words % 8 == 0);
    assert(encoder.scratch.len > 0);
    const scratch: []align(64) u64 = @alignCast(encoder.scratch);
    run.gpa.free(scratch);
}

/// Every row handed over once, as `want`, and the rows read back at some positions.
const TestCheck = struct {
    sunk: []const u64,
    seen: []std.atomic.Value(u32),
    want: []const u64,
    message: []const u64,
};

fn test_codeword(
    run: *const TestRun,
    encoder: *const Encoder,
    codeword: *const Codeword,
    check: TestCheck,
) !void {
    assert(check.want.len == check.sunk.len);
    assert(check.want.len % codeword.plan.lanes == 0);
    const lanes = codeword.plan.lanes;
    try std.testing.expectEqualSlices(u64, check.want, check.sunk);
    for (check.seen) |*count| try std.testing.expectEqual(1, count.load(.monotonic));
    const rows_count = check.want.len / lanes;
    var positions: [7]u64 = undefined;
    for (&positions) |*q| q.* = testing.next_word(run.state) % rows_count;
    std.mem.sort(u64, &positions, {}, std.sort.asc(u64));
    const target = try run.gpa.alloc(u64, positions.len * lanes);
    defer run.gpa.free(target);
    const subs = rows_file.subs_count(&codeword.plan, &positions);
    const buffer = try run.gpa.alloc(u64, rows_file.rebuild_words(codeword, subs));
    defer run.gpa.free(buffer);
    const read: rows_file.Read = .{
        .message = check.message,
        .positions = &positions,
        .buffer = buffer,
    };
    rows_file.rows(encoder, codeword, read, target);
    for (positions, 0..) |q, i| {
        const row = check.want[q * lanes ..][0..lanes];
        try std.testing.expectEqualSlices(u64, row, target[i * lanes ..][0..lanes]);
    }
}

fn test_lane_major(run: *const TestRun, shape: [4]u32) !void {
    assert(shape[2] <= shape[3]);
    assert(run.pool.worker_count >= 1);
    const gpa = run.gpa;
    const log_rows, const rate, const lanes_count, const row_words = shape;
    const rows = @as(u64, 1) << @intCast(log_rows);
    const message = try gpa.alloc(u64, rows * lanes_count);
    defer gpa.free(message);
    for (message) |*word| word.* = testing.next_word(run.state);
    const words = (rows * row_words) << @intCast(rate);
    const want = try gpa.alloc(u64, words);
    defer gpa.free(want);
    for (0..words / row_words) |r| {
        for (0..row_words) |t| {
            const pad = row_words - lanes_count;
            const at = (row_words - 1 - t) * rows + r % rows;
            want[r * row_words + t] = if (t < pad) 0 else message[at];
        }
    }
    layers_file.test_forward_scalar(run.twiddles, want, row_words, rate);
    for ([_]Keep{ .whole, .before_deep, .nothing }) |keep| {
        const shape_plan: LaneMajorShape = .{
            .log_rows = log_rows,
            .row_words = row_words,
            .log_inv_rate = rate,
        };
        const plan = lane_major_plan(shape_plan, run.pool.worker_count);
        const encoder = try test_encoder(run, &plan);
        defer test_free_encoder(run, &encoder);
        const buffer = try gpa.alloc(u64, lane_major_buffer_words(&plan, keep));
        defer gpa.free(buffer);
        const sunk = try gpa.alloc(u64, words);
        defer gpa.free(sunk);
        const seen = try gpa.alloc(std.atomic.Value(u32), words / row_words);
        defer gpa.free(seen);
        @memset(seen, .init(0));
        const sink: TestSink = .{ .rows = sunk, .seen = seen, .lanes = row_words };
        const codeword = encode_lane_major(&encoder, &.{
            .message = message,
            .lanes_count = lanes_count,
            .row_words = row_words,
            .log_inv_rate = rate,
            .keep = keep,
        }, buffer, &sink);
        if (keep == .whole) try std.testing.expectEqualSlices(u64, want, codeword.words);
        const check: TestCheck = .{ .sunk = sunk, .seen = seen, .want = want, .message = message };
        try test_codeword(run, &encoder, &codeword, check);
    }
}

fn test_row_major(run: *const TestRun, shape: [3]u32) !void {
    assert(shape[2] <= shape[0]);
    assert(run.pool.worker_count >= 1);
    const gpa = run.gpa;
    const log_d, const lanes, const rate = shape;
    const words = @as(u64, lanes) << @intCast(log_d);
    const message = try gpa.alloc(u64, words >> @intCast(rate));
    defer gpa.free(message);
    for (message) |*word| word.* = testing.next_word(run.state);
    const want = try gpa.alloc(u64, words);
    defer gpa.free(want);
    for (want, 0..) |*word, i| word.* = message[i % message.len];
    layers_file.test_forward_scalar(run.twiddles, want, lanes, rate);
    for ([_]bool{ false, true }) |defer_deep| {
        const encode: RowMajor = .{
            .message = message,
            .lanes = lanes,
            .log_inv_rate = rate,
            .defer_deep = defer_deep,
        };
        const plan = rows_plan(&encode, run.pool.worker_count);
        const encoder = try test_encoder(run, &plan);
        defer test_free_encoder(run, &encoder);
        const buffer = try gpa.alloc(u64, rows_buffer_words(&plan, defer_deep));
        defer gpa.free(buffer);
        const sunk = try gpa.alloc(u64, words);
        defer gpa.free(sunk);
        const seen = try gpa.alloc(std.atomic.Value(u32), words / lanes);
        defer gpa.free(seen);
        @memset(seen, .init(0));
        const sink: TestSink = .{ .rows = sunk, .seen = seen, .lanes = lanes };
        const codeword = encode_rows(&encoder, &encode, buffer, &sink);
        if (codeword.kind == .whole) try std.testing.expectEqualSlices(u64, want, codeword.words);
        const check: TestCheck = .{ .sunk = sunk, .seen = seen, .want = want, .message = message };
        try test_codeword(run, &encoder, &codeword, check);
    }
}

// Upstream: `encodes_match_the_scalar_transform`, `lane_major_encode_matches_per_lane_reference`
// and `rows_read_back_match_the_codeword`, at every worker count.
test "pcs: the encodes match the scalar transform, and their rows read back" {
    const gpa = std.testing.allocator;
    const twiddles = try gpa.create(Twiddles);
    defer gpa.destroy(twiddles);
    twiddles.init(18);
    var state: u64 = 0xC0FFEE;
    const debug = @import("builtin").mode == .debug;
    // `log_rows, rate, lanes, row_words`: one gathered pass reading the lanes, a deep pass alone,
    // padding lanes, a transposed message, several gathered passes.
    const lane_shapes = [_][4]u32{
        .{ 13, 2, 48, 48 }, .{ 12, 1, 37, 40 }, .{ 9, 3, 5, 8 },  .{ 4, 2, 3, 3 },
        .{ 14, 1, 13, 16 }, .{ 10, 4, 64, 64 }, .{ 16, 2, 8, 8 },
    };
    // `log_d, lanes, rate`.
    const row_shapes = [_][3]u32{
        .{ 3, 2, 1 },  .{ 8, 8, 2 }, .{ 12, 32, 1 },   .{ 14, 32, 4 }, .{ 15, 32, 7 },
        .{ 16, 4, 1 }, .{ 4, 4, 4 }, .{ 12, 3072, 1 }, .{ 18, 32, 3 },
    };
    for (testing.worker_counts) |worker_count| {
        var pool: Pool = undefined;
        try pool.init(.{ .worker_count = worker_count });
        defer pool.deinit();
        const run: TestRun = .{ .gpa = gpa, .twiddles = twiddles, .pool = &pool, .state = &state };
        const lane_cases = if (debug) lane_shapes[0..4] else lane_shapes[0..];
        for (lane_cases) |shape| try test_lane_major(&run, shape);
        const row_cases = if (debug) row_shapes[0..6] else row_shapes[0..];
        for (row_cases) |shape| try test_row_major(&run, shape);
    }
}
