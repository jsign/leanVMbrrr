//! A range of layers run over one sub-block of the domain, in fused radix-8 and radix-4 sweeps.
//!
//! Upstream: `crates/experimental_prover/pcs/src/ntt/layers.rs`.

const std = @import("std");
const stdx = @import("../../stdx.zig");
const kernels_ntt = @import("../../kernels/ntt.zig");
const kernels = @import("../../kernels/pcs_ntt.zig");
const Twiddles = @import("twiddles.zig").Twiddles;
const assert = stdx.assert;

/// Layers `first_layer..log_d` of a domain of `2^log_d` rows of `lanes` words, cut into
/// `2^outer_log` equal sub-blocks, over sub-block `sub_index`. Upstream: `run_layers`'s
/// arguments.
pub const Layers = struct {
    log_d: u32,
    lanes: u32,
    first_layer: u32,
    outer_log: u32,
    sub_index: u64,
};

/// How many layers the next sweep fuses, with `left` still to run: radix 8 while three or more
/// remain, but a radix-4 sweep first where a lone radix-2 sweep would be left over, since a
/// radix-2 sweep costs more per layer than a radix-4 one. Upstream: `radix_layers`.
pub fn radix_layers(left: u32) u32 {
    assert(left > 0);
    const result: u32 = if (left >= 4 and left % 3 == 1) 2 else @min(left, 3);
    // No single layer is left over for a sweep of its own.
    assert(left - result != 1);
    return result;
}

/// Run the layers over `buffer`, one sub-block. With `live`, sorted rows of the buffer, only the
/// blocks that hold one of them are run, and only those rows come out right. With a `source` as
/// long as the buffer, the first sweep reads it and writes the buffer, and the blocks it skips
/// are not copied. Upstream: `run_layers`.
pub fn run_layers(
    twiddles: *const Twiddles,
    buffer: []u64,
    source_first: ?[]const u64,
    layers: *const Layers,
    live: ?[]const u64,
) void {
    assert(layers.outer_log <= layers.first_layer);
    assert(buffer.len == @as(u64, layers.lanes) << @intCast(layers.log_d - layers.outer_log));
    if (source_first) |source| assert(source.len == buffer.len);
    if (layers.first_layer >= layers.log_d) {
        if (source_first) |source| @memcpy(buffer, source);
    }
    var source = source_first;
    var layer = layers.first_layer;
    while (layer < layers.log_d) {
        const radix = radix_layers(layers.log_d - layer);
        const sweep: Sweep = .{
            .twiddles = twiddles,
            .buffer = buffer,
            .source = source,
            .layers = layers,
            .layer = layer,
            .radix = radix,
        };
        sweep.run(live);
        layer += radix;
        source = null;
    }
    assert(layer == @max(layers.log_d, layers.first_layer));
}

const Sweep = struct {
    twiddles: *const Twiddles,
    buffer: []u64,
    source: ?[]const u64,
    layers: *const Layers,
    layer: u32,
    radix: u32,

    /// Every block of the sweep's layer, or those that hold a row of `live`.
    fn run(sweep: *const Sweep, live: ?[]const u64) void {
        const log_rows = sweep.layers.log_d - sweep.layer;
        const blocks = @as(u64, 1) << @intCast(sweep.layer - sweep.layers.outer_log);
        assert(log_rows >= sweep.radix);
        const rows = live orelse {
            for (0..blocks) |index| sweep.block(index);
            return;
        };
        var at: u64 = 0;
        while (at < rows.len) {
            const index = rows[@intCast(at)] >> @intCast(log_rows);
            assert(index < blocks);
            sweep.block(index);
            while (at < rows.len and rows[@intCast(at)] >> @intCast(log_rows) == index) at += 1;
        }
    }

    /// One block of the sweep's layer, `block` counted inside the buffer.
    fn block(sweep: *const Sweep, index: u64) void {
        const layers = sweep.layers;
        const blocks_log = sweep.layer - layers.outer_log;
        assert(index < @as(u64, 1) << @intCast(blocks_log));
        assert(sweep.radix >= 1);
        const global = layers.sub_index << @intCast(blocks_log) | index;
        const block_rows = @as(u64, 1) << @intCast(layers.log_d - sweep.layer);
        const block_words = block_rows * layers.lanes;
        const start: usize = @intCast(index * block_words);
        const words = sweep.buffer[start..][0..@intCast(block_words)];
        const source: ?[]const u64 = if (sweep.source) |s| s[start..][0..words.len] else null;
        const slab_rows: u32 = @intCast(block_rows >> @intCast(sweep.radix));
        const shape: kernels.BlockShape = .{ .slab_rows = slab_rows, .lanes = layers.lanes };
        const fused: kernels.Sweep = .{ .block = words, .source = source, .shape = shape };
        switch (sweep.radix) {
            3 => kernels.radix8(&fused, &sweep.twiddles.radix8(sweep.layer, global)),
            2 => kernels.radix4(&fused, &sweep.twiddles.radix4(sweep.layer, global)),
            1 => {
                // A lone layer is rare: its block is copied before it runs, not fused with it.
                if (source) |from| @memcpy(words, from);
                const twiddle = sweep.twiddles.twiddle(sweep.layer, global);
                kernels_ntt.butterfly_block(words, twiddle, shape);
            },
            else => unreachable,
        }
    }
};

const testing = @import("../../primitives/testing.zig");

/// One butterfly at a time over `lanes` interleaved lanes, layers `start..log_d`.
pub fn test_forward_scalar(twiddles: *const Twiddles, data: []u64, lanes: u32, start: u32) void {
    const log_d = std.math.log2_int(u64, data.len / lanes);
    assert(data.len == @as(u64, lanes) << @intCast(log_d));
    assert(start <= log_d);
    for (start..log_d) |layer| {
        const half = @as(u64, 1) << @intCast(log_d - layer - 1);
        for (0..@as(u64, 1) << @intCast(layer)) |b| {
            const t = twiddles.ntt.twiddle(@intCast(layer), b);
            for (b * 2 * half..b * 2 * half + half) |row| {
                const top = data[row * lanes ..][0..lanes];
                const bottom = data[(row + half) * lanes ..][0..lanes];
                kernels_ntt.butterfly_rows_scalar(.{ .top = top, .bottom = bottom }, t.word);
            }
        }
    }
}

test "pcs: the layers of a sub-block match the scalar transform" {
    const gpa = std.testing.allocator;
    const twiddles = try gpa.create(Twiddles);
    defer gpa.destroy(twiddles);
    twiddles.init(14);
    var state: u64 = 0x6c61796572;
    // `log_d, lanes, first_layer, outer_log`: every radix mix, sub-blocks and a source.
    const shapes = [_][4]u32{
        .{ 10, 3, 0, 0 }, .{ 11, 8, 2, 2 }, .{ 12, 5, 4, 3 }, .{ 9, 16, 5, 5 }, .{ 14, 1, 1, 0 },
    };
    for (shapes) |shape| {
        const log_d, const lanes, const first, const outer = shape;
        const words = @as(u64, lanes) << @intCast(log_d);
        const whole = try gpa.alloc(u64, words);
        defer gpa.free(whole);
        for (whole) |*word| word.* = testing.next_word(&state);
        const original = try gpa.dupe(u64, whole);
        defer gpa.free(original);
        test_forward_scalar(twiddles, whole, lanes, first);
        const sub_words = words >> @intCast(outer);
        const got = try gpa.alloc(u64, sub_words);
        defer gpa.free(got);
        for (0..@as(u64, 1) << @intCast(outer)) |sub| {
            const layers: Layers = .{
                .log_d = log_d,
                .lanes = lanes,
                .first_layer = first,
                .outer_log = outer,
                .sub_index = sub,
            };
            const from = original[sub * sub_words ..][0..sub_words];
            run_layers(twiddles, got, from, &layers, null);
            try std.testing.expectEqualSlices(u64, whole[sub * sub_words ..][0..sub_words], got);
        }
    }
}
