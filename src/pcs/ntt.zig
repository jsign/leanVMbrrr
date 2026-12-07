//! The additive NTT (Lin-Chung-Han novel polynomial basis, Annex D), the Reed-Solomon encoder of
//! every WHIR commitment.
//!
//! - A buffer is `2^log_d` rows of `lanes` words, and each word of a row is one lane: an
//!   independent transform.
//! - Layer `i` cuts the rows into `2^i` blocks and pairs each block's top half with its bottom
//!   half, row by row, under one twiddle per block: layer 0 pairs rows half the domain apart, the
//!   last layer adjacent rows.
//! - A codeword is `2^r` copies of the message, `r` the log inverse rate, transformed from layer
//!   `r` on.
//! - An `E` element is two `K` words and the twiddles lie in `K`, so an `E`-valued encode is the
//!   base transform over twice the lanes.
//!
//! This file holds the transform's twiddles, its inverse, and the in-place encode, on one
//! thread, which the blob encoding runs: each block of the first layer runs its layers depth
//! first, three per pass while the block is larger than `chunk_words`, then one at a time, in
//! cache. Upstream recurses through the blocks; here each depth-first walk is a loop over an
//! explicit, bounded stack of blocks. The commitments' encodes on the pool are `ntt/`.
//!
//! Upstream: `crates/stable_prover/pcs/src/ntt.rs`. Upstream calls the lane count `num_ntts`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const primitives = @import("../primitives/primitives.zig");
const assert = stdx.assert;
const K = field.K;

/// The largest basis, so that the domain stays in K. Upstream: the `dim <= 63` of `standard`.
pub const dimension_max = 63;
/// Row `i` of the basis holds `dimension - 1 - i` values.
const rows_max = dimension_max * (dimension_max - 1) / 2;
/// Words of a block that a task transforms in cache and hands to the sink. Upstream: `CHUNK`.
pub const chunk_words = 1 << 14;
/// Words of each block a multi-layer pass takes at a time, so that they stay in L1 through every
/// layer. Upstream: `RUN`.
pub const run_words = 1 << 7;
/// The most layers one multi-layer pass of `transform_block` runs.
const pass_layers_max = 3;
const pass_pairs_max = pass_layers_max << (pass_layers_max - 1);
/// A depth-first walk over the blocks keeps at most seven siblings per level pending, and a
/// level takes three of the 64 layers.
const block_frames_max = 7 * (64 / 3) + 1;
/// The walk inside a block keeps one sibling per layer pending.
const cache_frames_max = 64 + 1;

comptime {
    assert(chunk_words % run_words == 0);
    assert(rows_max == 1953);
}

/// The additive NTT over K on the standard polynomial-basis subspace `{1, x, x^2, ...}`: the
/// integers under their natural encoding. Upstream: `AdditiveNttF64`.
pub const AdditiveNtt = struct {
    /// Row `i` holds the normalized subspace polynomial `s_i` at `x^j` for every `j > i`, rows
    /// end to end.
    rows: [rows_max]K,
    /// The basis dimension: the log of the largest domain. Upstream: `dim`.
    dimension: u32,

    /// The transform on domains of up to `2^dimension` points. Upstream: `standard`.
    ///
    /// `s_0(v) = v` and `s_(i+1)(v) = s_i(v) (s_i(v) + s_i(x^i))`. Row `i` is scaled so that
    /// `s_i(x^i) = 1`, which it leaves out.
    pub fn standard(target: *AdditiveNtt, dimension: u32) void {
        assert(dimension <= dimension_max);
        var s: [dimension_max]K = undefined;
        for (s[0..dimension], 0..) |*value, j| value.* = .{ .word = @as(u64, 1) << @intCast(j) };
        var count: u32 = 0;
        for (0..dimension) |i| {
            const first = s[i];
            const inverse = first.invert();
            for (s[i + 1 .. dimension]) |*value| {
                target.rows[count] = value.multiply(inverse);
                count += 1;
                value.* = value.multiply(value.add(first));
            }
        }
        assert(count == dimension * (dimension -| 1) / 2);
        target.dimension = dimension;
    }

    /// The twiddle of one block at one layer: `s_i(sum_j bit_j(block) x^(i+1+j))`, with
    /// `i = dimension - layer - 1`. The normalized `s_i` is F_2-linear, so this is a subset sum of
    /// row `i`. Bits of `block` from `layer` up are not read, as upstream does not read them.
    pub fn twiddle(ntt: *const AdditiveNtt, layer: u32, block: u64) K {
        assert(layer < ntt.dimension);
        const i: u64 = ntt.dimension - layer - 1;
        // Row `i` starts after `(dim - 1) + (dim - 2) + ... + (dim - i)` values.
        const start = i * ntt.dimension - i * (i + 1) / 2;
        assert(start + layer <= rows_max);
        const row = ntt.rows[@intCast(start)..][0..layer];
        var bits = block & ((@as(u64, 1) << @intCast(layer)) - 1);
        var sum: u64 = 0;
        while (bits != 0) : (bits &= bits - 1) sum ^= row[@ctz(bits)].word;
        return .{ .word = sum };
    }

    /// Layers `layer..layer + g` over block `index` of `layer`, on equal runs of words at one
    /// place in each of its `2^g` blocks of `layer + g`, `run_words` words of each at a time.
    fn layers(ntt: *const AdditiveNtt, runs: *const Runs, layer: u32, index: u64) void {
        const g = runs.count_log;
        assert(g >= 1);
        assert(g <= pass_layers_max);
        // Layer `layer + i` pairs the runs `2^(g - 1 - i)` apart, under one twiddle per
        // `2^(g - i)` runs.
        var pairs: [pass_pairs_max]Pair = undefined;
        var count: u32 = 0;
        for (0..g) |i| {
            const half = @as(u32, 1) << @intCast(g - 1 - i);
            for (0..@as(u32, 1) << @intCast(g)) |j| {
                if (j & half != 0) continue;
                const block = index << @intCast(i) | j >> @intCast(g - i);
                const t = ntt.twiddle(layer + @as(u32, @intCast(i)), block);
                pairs[count] = .{ .first = @intCast(j), .half = half, .twiddle = t };
                count += 1;
            }
        }
        assert(count == g << @intCast(g - 1));
        var at: u64 = 0;
        while (at < runs.length) : (at += run_words) {
            const length = @min(run_words, runs.length - at);
            for (pairs[0..count]) |pair| {
                butterfly(
                    runs.piece(pair.first, at, length),
                    runs.piece(pair.first + pair.half, at, length),
                    pair.twiddle,
                );
            }
        }
    }

    /// Layers `layer..` over block `index` of `layer`, depth first: three per pass while the
    /// block is larger than a task's `chunk_words`, as each pass goes to memory, then the rest in
    /// cache, after which the block goes to `sink`. `row_first` is the block's first row in the
    /// whole buffer.
    fn transform_block(
        ntt: *const AdditiveNtt,
        block: []K,
        position: *const BlockPosition,
        sink: anytype,
    ) void {
        assert(position.lanes > 0);
        assert(block.len % position.lanes == 0);
        var frames: [block_frames_max]Frame = undefined;
        frames[0] = .{
            .offset = 0,
            .words = block.len,
            .layer = position.layer,
            .index = position.index,
        };
        var count: u32 = 1;
        var visits: u64 = 0;
        while (count > 0) : (visits += 1) {
            // A visit either finishes a block or splits it, so there are fewer than words.
            assert(visits < 2 * block.len);
            count -= 1;
            const frame = frames[count];
            const piece = block[@intCast(frame.offset)..][0..@intCast(frame.words)];
            const rows = frame.words / position.lanes;
            if (frame.words <= chunk_words or rows == 1) {
                ntt.transform_in_cache(piece, &.{
                    .lanes = position.lanes,
                    .layer = frame.layer,
                    .index = frame.index,
                    .row_first = position.row_first + frame.offset / position.lanes,
                });
                sink.done(piece, position.row_first + frame.offset / position.lanes);
                continue;
            }
            const g = @min(primitives.log2_strict(rows), 3);
            const sub = frame.words >> @intCast(g);
            const runs: Runs = .{
                .data = block,
                .first = frame.offset,
                .stride = sub,
                .length = sub,
                .count_log = g,
            };
            ntt.layers(&runs, frame.layer, frame.index);
            // The children in reverse, so that the first comes off the stack first.
            var j: u64 = @as(u64, 1) << @intCast(g);
            while (j > 0) {
                j -= 1;
                frames[count] = .{
                    .offset = frame.offset + j * sub,
                    .words = sub,
                    .layer = frame.layer + g,
                    .index = frame.index << @intCast(g) | j,
                };
                count += 1;
            }
            assert(count <= block_frames_max);
        }
    }

    /// Layers `layer..` over block `index` of `layer`, one at a time, depth first.
    fn transform_in_cache(
        ntt: *const AdditiveNtt,
        block: []K,
        position: *const BlockPosition,
    ) void {
        const lanes = position.lanes;
        assert(block.len % lanes == 0);
        assert(position.layer <= ntt.dimension);
        var frames: [cache_frames_max]Frame = undefined;
        frames[0] = .{
            .offset = 0,
            .words = block.len,
            .layer = position.layer,
            .index = position.index,
        };
        var count: u32 = 1;
        var visits: u64 = 0;
        while (count > 0) : (visits += 1) {
            // Each row is a block of the walk's last layer once, and every block above it once.
            assert(visits < 2 * (block.len / lanes));
            count -= 1;
            const frame = frames[count];
            if (frame.words <= lanes) continue;
            const half = frame.words / 2;
            const top = block[@intCast(frame.offset)..][0..@intCast(half)];
            const bottom = block[@intCast(frame.offset + half)..][0..@intCast(half)];
            butterfly(top, bottom, ntt.twiddle(frame.layer, frame.index));
            frames[count] = .{
                .offset = frame.offset + half,
                .words = half,
                .layer = frame.layer + 1,
                .index = 2 * frame.index + 1,
            };
            frames[count + 1] = .{
                .offset = frame.offset,
                .words = half,
                .layer = frame.layer + 1,
                .index = 2 * frame.index,
            };
            count += 2;
            assert(count <= cache_frames_max);
        }
    }

    /// RS-encode the row-major message in the first `2^-log_inv_rate` of `data`, `lanes` lanes a
    /// row: every coset becomes a copy of it, then the transform runs from layer `log_inv_rate`,
    /// on one thread: each copy is a block of that layer, taken by the second phase alone.
    pub fn encode_interleaved_in_place(
        ntt: *const AdditiveNtt,
        data: []K,
        interleaving: Interleaving,
    ) void {
        const lanes = interleaving.lanes;
        const log_inv_rate = interleaving.log_inv_rate;
        assert(lanes > 0);
        assert(data.len % lanes == 0);
        const log_d = primitives.log2_strict(data.len / lanes);
        assert(log_d <= ntt.dimension);
        assert(log_inv_rate <= log_d);
        const coset = data.len >> @intCast(log_inv_rate);
        copy_cyclic(data[0..coset], 0, data[coset..]);
        const sink: NoSink = .{};
        for (0..@as(u64, 1) << @intCast(log_inv_rate)) |b| {
            ntt.transform_block(data[b * coset ..][0..coset], &.{
                .lanes = lanes,
                .layer = log_inv_rate,
                .index = b,
                .row_first = b * coset / lanes,
            }, &sink);
        }
    }

    /// Recover novel-basis coefficients from evaluations, `lanes` lanes a row, on one thread.
    pub fn inverse_transform(ntt: *const AdditiveNtt, data: []K, lanes: u32) void {
        assert(lanes > 0);
        assert(data.len % lanes == 0);
        const log_d = primitives.log2_strict(data.len / lanes);
        // A table transforms exactly its own domain: a smaller one has other twiddles.
        assert(log_d == ntt.dimension);
        var layer: u32 = log_d;
        while (layer > 0) {
            layer -= 1;
            const half = @as(u64, lanes) << @intCast(log_d - layer - 1);
            for (0..data.len / (2 * half)) |b| {
                const block = data[b * 2 * half ..][0 .. 2 * half];
                butterfly_inverse(block[0..half], block[half..], ntt.twiddle(layer, b));
            }
        }
    }
};

/// The shape of an in-place encode: `lanes` words a row, at a rate.
pub const Interleaving = struct {
    lanes: u32,
    log_inv_rate: u32,
};

/// A sink that keeps nothing, for the in-place encode.
const NoSink = struct {
    pub fn done(sink: *const NoSink, rows: []const K, row_first: u64) void {
        _ = sink;
        assert(rows.len > 0);
        assert(row_first < std.math.maxInt(u64));
    }
};

/// Where a block of `transform_block` sits.
const BlockPosition = struct {
    lanes: u32,
    layer: u32,
    index: u64,
    row_first: u64,
};

/// A block of a depth-first walk, in words of the block the walk started from.
const Frame = struct {
    offset: u64,
    words: u64,
    layer: u32,
    index: u64,
};

/// One butterfly of a multi-layer pass: run `first` with run `first + half`.
const Pair = struct {
    first: u32,
    half: u32,
    twiddle: K,
};

/// `2^count_log` equal runs of `data`, `stride` words apart from `first`.
const Runs = struct {
    data: []K,
    first: u64,
    stride: u64,
    length: u64,
    count_log: u32,

    fn piece(runs: *const Runs, run: u32, at: u64, length: u64) []K {
        assert(run < @as(u64, 1) << @intCast(runs.count_log));
        assert(at + length <= runs.length);
        const start = runs.first + run * runs.stride + at;
        return runs.data[@intCast(start)..][0..@intCast(length)];
    }
};

/// The words of `message` repeated end to end, from word `at`, over `out`.
fn copy_cyclic(message: []const K, at: u64, out: []K) void {
    assert(message.len > 0);
    var position = at % message.len;
    var done: u64 = 0;
    while (done < out.len) {
        const count = @min(out.len - done, message.len - position);
        const source = message[@intCast(position)..][0..@intCast(count)];
        @memcpy(out[@intCast(done)..][0..@intCast(count)], source);
        done += count;
        position = 0;
    }
    assert(done == out.len);
}

/// `u' = u + v t; v' = v + u'` on every word pair of two rows.
fn butterfly(top: []K, bottom: []K, t: K) void {
    assert(top.len == bottom.len);
    assert(top.len > 0);
    for (top, bottom) |*u, *v| {
        const u_new = u.add(v.multiply(t));
        v.* = v.add(u_new);
        u.* = u_new;
    }
}

/// The inverse of `butterfly`: `v' = v + u; u' = u + v' t`.
fn butterfly_inverse(top: []K, bottom: []K, t: K) void {
    assert(top.len == bottom.len);
    assert(top.len > 0);
    for (top, bottom) |*u, *v| {
        const v_new = v.add(u.*);
        u.* = u.add(v_new.multiply(t));
        v.* = v_new;
    }
}

const testing = @import("../primitives/testing.zig");

/// Reference: one butterfly at a time over `lanes` interleaved lanes, layers from `start`.
/// Upstream: `forward_scalar` of its tests.
fn test_forward_scalar(ntt: *const AdditiveNtt, data: []K, lanes: u32, start: u32) void {
    const log_d = primitives.log2_strict(data.len / lanes);
    assert(start <= log_d);
    for (start..log_d) |layer| {
        const half = @as(u64, 1) << @intCast(log_d - layer - 1);
        for (0..@as(u64, 1) << @intCast(layer)) |block| {
            const t = ntt.twiddle(@intCast(layer), block);
            for (block * 2 * half..block * 2 * half + half) |row| {
                for (0..lanes) |lane| {
                    const top = row * lanes + lane;
                    const bottom = (row + half) * lanes + lane;
                    const u_new = data[top].add(data[bottom].multiply(t));
                    data[bottom] = data[bottom].add(u_new);
                    data[top] = u_new;
                }
            }
        }
    }
}

fn test_words(state: *u64, target: []K) void {
    assert(target.len > 0);
    for (target) |*word| word.* = .{ .word = testing.next_word(state) };
}

test "pcs: the twiddles match upstream" {
    const gpa = std.testing.allocator;
    var reader = try testing.Reader.open(gpa, "generated/pcs/ntt.bin");
    defer reader.close(gpa);
    const ntt = try gpa.create(AdditiveNtt);
    defer gpa.destroy(ntt);

    const records = reader.count();
    try std.testing.expect(records > 1000);
    var dimension: u32 = 0;
    ntt.standard(dimension);
    for (0..records) |_| {
        const record = reader.words_slice(4);
        if (record[0] != dimension) {
            dimension = @intCast(record[0]);
            ntt.standard(dimension);
        }
        try std.testing.expectEqual(record[3], ntt.twiddle(@intCast(record[1]), record[2]).word);
    }
    // The other two lists are the next tests'.
    try std.testing.expect(reader.position < reader.words.len);
}

test "pcs: inverse transforms and in-place encodes match upstream" {
    const gpa = std.testing.allocator;
    var reader = try testing.Reader.open(gpa, "generated/pcs/ntt.bin");
    defer reader.close(gpa);
    const ntt = try gpa.create(AdditiveNtt);
    defer gpa.destroy(ntt);
    _ = reader.words_slice(4 * reader.count());

    const inverses = reader.count();
    try std.testing.expect(inverses >= 8);
    for (0..inverses) |_| {
        const shape = reader.words_slice(3);
        const words = @as(u64, shape[2]) << @intCast(shape[1]);
        const data = try gpa.dupe(K, reader.elements_k(words));
        defer gpa.free(data);
        ntt.standard(@intCast(shape[0]));
        ntt.inverse_transform(data, @intCast(shape[2]));
        try std.testing.expectEqualSlices(u64, @ptrCast(reader.elements_k(words)), @ptrCast(data));
    }

    const encodes = reader.count();
    try std.testing.expect(encodes >= 20);
    for (0..encodes) |_| {
        const shape = reader.words_slice(4);
        const words = @as(u64, shape[2]) << @intCast(shape[1]);
        const message = reader.elements_k(words >> @intCast(shape[3]));
        const data = try gpa.alloc(K, words);
        defer gpa.free(data);
        @memcpy(data[0..message.len], message);
        ntt.standard(@intCast(shape[0]));
        ntt.encode_interleaved_in_place(data, .{
            .lanes = @intCast(shape[2]),
            .log_inv_rate = @intCast(shape[3]),
        });
        try std.testing.expectEqualSlices(u64, @ptrCast(reader.elements_k(words)), @ptrCast(data));
    }
    try reader.expect_end();
}

// Upstream: `twiddles_match_the_subspace_polynomials`.
test "pcs: the twiddles are the subset sums of the normalized subspace polynomials" {
    const dimension = 12;
    var ntt: AdditiveNtt = undefined;
    ntt.standard(dimension);
    for (0..dimension) |layer| {
        const i = dimension - layer - 1;
        for ([_]u64{ 0, 1, 5, (@as(u64, 1) << @intCast(layer)) - 1 }) |block| {
            const point: K = .{ .word = (block << @intCast(i + 1)) & ((1 << dimension) - 1) };
            const normalizer = test_subspace(i, .{ .word = @as(u64, 1) << @intCast(i) });
            const want = test_subspace(i, point).multiply(normalizer.invert());
            try std.testing.expectEqual(want.word, ntt.twiddle(@intCast(layer), block).word);
        }
    }
}

/// `s_i(v) = prod_(u in span(1, x, ..., x^(i-1))) (v + u)`.
fn test_subspace(i: u64, v: K) K {
    assert(i < 16);
    var product = K.one;
    for (0..@as(u64, 1) << @intCast(i)) |u| product = product.multiply(v.add(.{ .word = u }));
    return product;
}

// Upstream: `encodes_match_the_scalar_transform`, for the in-place encode.
test "pcs: the in-place encode matches the scalar transform, and the inverse undoes it" {
    const gpa = std.testing.allocator;
    const ntt = try gpa.create(AdditiveNtt);
    defer gpa.destroy(ntt);
    ntt.standard(18);
    var state: u64 = 0xC0FFEE;
    const shapes = [_][3]u32{
        .{ 1, 1, 0 },   .{ 3, 1, 1 },  .{ 7, 3, 0 },   .{ 8, 40, 1 }, .{ 12, 8, 2 },
        .{ 14, 5, 1 },  .{ 16, 2, 4 }, .{ 4, 2, 4 },   .{ 14, 5, 2 }, .{ 11, 37, 2 },
        .{ 13, 40, 4 }, .{ 15, 3, 0 }, .{ 18, 24, 1 },
    };
    // Upstream's largest shape takes long in Debug, where the scalar arithmetic is slow.
    const debug = @import("builtin").mode == .debug;
    for (if (debug) shapes[0 .. shapes.len - 1] else shapes[0..]) |shape| {
        const log_d, const lanes, const rate = shape;
        ntt.standard(log_d);
        const words = @as(u64, lanes) << @intCast(log_d);
        const message = try gpa.alloc(K, words >> @intCast(rate));
        defer gpa.free(message);
        test_words(&state, message);
        const want = try gpa.alloc(K, words);
        defer gpa.free(want);
        for (want, 0..) |*word, i| word.* = message[i % message.len];
        test_forward_scalar(ntt, want, lanes, rate);

        const got = try gpa.alloc(K, words);
        defer gpa.free(got);
        @memcpy(got[0..message.len], message);
        ntt.encode_interleaved_in_place(got, .{ .lanes = lanes, .log_inv_rate = rate });
        try std.testing.expectEqualSlices(u64, @ptrCast(want), @ptrCast(got));
        if (lanes == 1 and rate == 0) {
            ntt.inverse_transform(got, 1);
            try std.testing.expectEqualSlices(u64, @ptrCast(message), @ptrCast(got));
        }
    }
}
