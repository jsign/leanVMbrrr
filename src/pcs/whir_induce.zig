//! The LCH novel basis over K (standard basis `v_i = x^i`), and the induction of a level's query
//! weights onto the message's coefficients.
//!
//! Upstream: `crates/experimental_prover/pcs/src/whir_induce.rs`: the dense induction and its
//! sparse transposed-NTT path.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const constants = @import("../constants.zig");
const whir_verifier = @import("../verifier/whir.zig");
const lanes = @import("../primitives/lanes.zig");
const Pool = @import("../parallel/pool.zig");
const Arena = @import("../memory/arena.zig");
const assert = stdx.assert;
const K = field.K;
const E = field.E;
const Subspace = whir_verifier.Subspace;

/// A level's message has at most this many variables: level 0's lanes.
pub const message_log_max = constants.whir_message_log_max;

/// `target[j] = sum_i w_i X_j(q_i)` over the `2^log_msg_cols` coefficients `j`: the queries'
/// column weights, batched by `weights`.
///
/// `X_j` is the product of `What_k` over the bits `k` of `j`, so it splits into a factor
/// `L(j_lo)` on the low bits and `H(j_hi)` on the high ones, and a run of coefficients that share
/// `j_hi` is `sum_i (w_i H_i(j_hi)) L_i(j_lo)`. Upstream: `induce_basis`.
pub fn induce_basis(
    pool: *Pool,
    arena: *Arena,
    batch: *const Batch,
    target: []E,
) void {
    assert(batch.queries.len == batch.weights.len);
    assert(batch.queries.len > 0);
    assert(batch.log_msg_cols <= message_log_max);
    assert(target.len == @as(u64, 1) << @intCast(batch.log_msg_cols));
    const mark = arena.mark();
    defer arena.release(mark);

    const low_log = batch.log_msg_cols / 2;
    const subspace = arena.push(Subspace, 1);
    subspace[0].init(batch.log_msg_cols);
    // Whole lanes of eight, zero past the table.
    const low_count = std.mem.alignForward(u64, @as(u64, 1) << @intCast(low_log), lanes.width);
    const high_count = @as(u64, 1) << @intCast(batch.log_msg_cols - low_log);
    var context: Induce = .{
        .subspace = &subspace[0],
        .batch = batch.*,
        .low_log = low_log,
        .lows = arena.push(K, batch.queries.len * low_count),
        .highs = arena.push(K, batch.queries.len * high_count),
        .target = target,
        .sums = arena.push(lanes.Acc8, pool.worker_count * (low_count / lanes.width)),
    };
    pool.for_each_range(batch.queries.len, &context, Induce.run_tables);
    pool.for_each_range(high_count, &context, Induce.run_basis);
}

pub const Batch = struct {
    log_msg_cols: u32,
    queries: []const u64,
    weights: []const E,
};

const Induce = struct {
    subspace: *const Subspace,
    batch: Batch,
    low_log: u32,
    /// Each query's `L`, then each query's `H`.
    lows: []K,
    highs: []K,
    target: []E,
    /// Each worker's unreduced sums over one run of coefficients.
    sums: []lanes.Acc8,

    fn low_count(induce: *const Induce) u64 {
        assert(induce.batch.queries.len > 0);
        assert(induce.lows.len % induce.batch.queries.len == 0);
        return induce.lows.len / induce.batch.queries.len;
    }

    fn high_count(induce: *const Induce) u64 {
        assert(induce.batch.queries.len > 0);
        assert(induce.highs.len % induce.batch.queries.len == 0);
        return induce.highs.len / induce.batch.queries.len;
    }

    fn run_tables(induce: *Induce, worker: u32, range: Pool.Range) void {
        assert(worker < Pool.workers_max);
        assert(range.end <= induce.batch.queries.len);
        const log_msg_cols = induce.batch.log_msg_cols;
        var what: [message_log_max + 1]K = undefined;
        for (range.start..range.end) |i| {
            novel_basis_at(induce.subspace, induce.batch.queries[i], what[0 .. log_msg_cols + 1]);
            const low = induce.lows[i * induce.low_count() ..][0..@intCast(induce.low_count())];
            const low_used = @as(u64, 1) << @intCast(induce.low_log);
            tensor(what[0..induce.low_log], low[0..@intCast(low_used)]);
            @memset(low[@intCast(low_used)..], K.zero);
            const high = induce.highs[i * induce.high_count() ..][0..@intCast(induce.high_count())];
            tensor(what[induce.low_log..log_msg_cols], high);
        }
    }

    fn run_basis(induce: *Induce, worker: u32, range: Pool.Range) void {
        assert(worker < Pool.workers_max);
        assert(range.end <= induce.high_count());
        const groups = induce.low_count() / lanes.width;
        const sums = induce.sums[worker * groups ..][0..@intCast(groups)];
        const run = @as(u64, 1) << @intCast(induce.low_log);
        for (range.start..range.end) |j_high| {
            @memset(sums, lanes.Acc8.zero);
            for (induce.batch.weights, 0..) |weight, i| {
                const high = induce.highs[i * induce.high_count() + j_high];
                const low = induce.lows[i * induce.low_count() ..][0..@intCast(induce.low_count())];
                accumulate(sums, weight.multiply_k(high), low);
            }
            const out = induce.target[j_high * run ..][0..@intCast(run)];
            for (sums, 0..) |*sum, group| {
                const reduced = sum.reduce().to_array();
                const count = @min(lanes.width, out.len - group * lanes.width);
                @memcpy(out[group * lanes.width ..][0..count], reduced[0..count]);
            }
        }
    }
};

/// `sums[g] += scale * low[8 g..8 g + 8]`, unreduced.
fn accumulate(sums: []lanes.Acc8, scale: E, low: []const K) void {
    assert(low.len == sums.len * lanes.width);
    assert(sums.len > 0);
    const scales = lanes.E8.splat(scale);
    for (sums, 0..) |*sum, group| {
        const words = lanes.K8.load(low[group * lanes.width ..][0..lanes.width]);
        sum.* = sum.add(&scales.multiply_k_unreduced(&words));
    }
}

/// `t[j] = prod_k s[k]^(bit k of j)`.
fn tensor(s: []const K, target: []K) void {
    assert(target.len == @as(u64, 1) << @intCast(s.len));
    target[0] = K.one;
    var length: u64 = 1;
    for (s) |x| {
        const low = target[0..@intCast(length)];
        for (target[@intCast(length)..][0..@intCast(length)], low) |*high, value| {
            high.* = value.multiply(x);
        }
        length *= 2;
    }
    assert(length == target.len);
}

/// `What_i(x)` for `i <= mu`, `subspace` being `Subspace(mu)`, at the domain point `x`, the
/// integer's K element. Upstream: `novel_basis_at`.
pub fn novel_basis_at(subspace: *const Subspace, x: u64, target: []K) void {
    assert(target.len == subspace.count);
    subspace.at(.{ .word = x }, target);
    // `What_0` is the identity normalized at 1.
    assert(target[0].word == x);
}

const testing = @import("../primitives/testing.zig");

/// `X_c(x)` from `what = What_i(x)` for every bit `i` of `c`.
pub fn test_novel_x_c(c: u64, what: []const K) K {
    assert(c >> @intCast(what.len) == 0);
    var product = K.one;
    for (0..64) |i| {
        if ((c >> @intCast(i)) & 1 == 1) product = product.multiply(what[i]);
    }
    return product;
}

/// `sum_j p[j] X_j(x)`, from `what = What_i(x)` for every bit `i` of the indices: the polynomial
/// of novel-basis coefficients `p` at `x`. Upstream: `novel_sum_at` of its tests.
pub fn test_novel_sum_at(p: []const E, what: []const K) E {
    // The novel basis needs `What_i` for every bit of the indices.
    assert(p.len <= @as(u64, 1) << @intCast(what.len));
    var sum = E.zero;
    for (p, 0..) |value, j| sum = sum.add(value.multiply_k(test_novel_x_c(j, what)));
    return sum;
}

// Upstream: `induce_matches_the_basis_written_out`. The induced basis is the query weights times
// each coefficient's basis polynomial at the query, written out, repeated positions included.
test "pcs: the induced basis is the query weights times the basis written out" {
    const gpa = std.testing.allocator;
    var arena: Arena = undefined;
    try arena.init(.{ .bytes = testing.arena_bytes });
    defer arena.deinit();
    var state: u64 = 9;
    const shapes = [_][3]u32{ .{ 0, 1, 3 }, .{ 6, 2, 40 }, .{ 7, 3, 40 }, .{ 12, 2, 30 } };
    for (testing.worker_counts) |worker_count| {
        var pool: Pool = undefined;
        try pool.init(.{ .worker_count = worker_count });
        defer pool.deinit();
        for (shapes) |shape| {
            const log_msg_cols, const log_inv_rate, const count = shape;
            const block_len = @as(u64, 1) << @intCast(log_msg_cols + log_inv_rate);
            var queries: [41]u64 = undefined;
            for (queries[0..count]) |*q| q.* = testing.next_word(&state) % block_len;
            queries[count] = queries[0];
            var weights: [41]E = undefined;
            field.powers(testing.next_element(&state), weights[0 .. count + 1]);

            var subspace: Subspace = undefined;
            subspace.init(log_msg_cols);
            const want = try gpa.alloc(E, @as(u64, 1) << @intCast(log_msg_cols));
            defer gpa.free(want);
            @memset(want, E.zero);
            var what: [message_log_max + 1]K = undefined;
            for (queries[0 .. count + 1], weights[0 .. count + 1]) |q, weight| {
                novel_basis_at(&subspace, q, what[0 .. log_msg_cols + 1]);
                for (want, 0..) |*value, j| {
                    value.* = value.add(weight.multiply_k(test_novel_x_c(j, &what)));
                }
            }
            const got = try gpa.alloc(E, want.len);
            defer gpa.free(got);
            induce_basis(&pool, &arena, &.{
                .log_msg_cols = log_msg_cols,
                .queries = queries[0 .. count + 1],
                .weights = weights[0 .. count + 1],
            }, got);
            try testing.expect_elements(want, got);
        }
    }
}

/// Log of the elements per window of the sparse induction's first pass. Upstream: `WINDOW_LOG`.
const window_log_max = 10;
/// Elements per column strip of its second pass. Upstream: `STRIP`.
const strip_max = 16;
/// A level opens more than this many queries per unit of blowup before the sparse induction
/// overtakes the dense one. Upstream: `NTT_QUERIES_PER_BLOWUP`.
const sparse_queries_per_blowup = 8;

/// Whether the sparse induction runs: a large message domain and many queries.
/// Upstream: `induce_use_ntt_heuristic`.
pub fn sparse(log_msg_cols: u32, log_inv_rate: u32, queries_count: u64) bool {
    assert(log_inv_rate < 64);
    assert(log_msg_cols <= message_log_max);
    const threshold = @as(u64, sparse_queries_per_blowup) << @intCast(log_inv_rate);
    return log_msg_cols >= 12 and queries_count > threshold;
}

/// The sizes of a sparse induction over a domain of `2^(log_msg_cols + log_inv_rate)` points.
const SparseShape = struct {
    log_d: u32,
    log_keep: u32,
    log_window: u32,
    /// The windows of a replica, as a log.
    k: u32,
    replicas: u64,
    strip: u64,

    fn init(log_msg_cols: u32, log_inv_rate: u32) SparseShape {
        assert(log_msg_cols <= message_log_max);
        const log_window = @min(window_log_max, log_msg_cols);
        const result: SparseShape = .{
            .log_d = log_msg_cols + log_inv_rate,
            .log_keep = log_msg_cols,
            .log_window = log_window,
            .k = log_msg_cols - log_window,
            .replicas = @as(u64, 1) << @intCast(log_inv_rate),
            .strip = @min(strip_max, @as(u64, 1) << @intCast(log_window)),
        };
        assert(result.k < 64);
        return result;
    }

    /// A worker's scratch: two tiles of a strip's rows, a window, and its blocks.
    fn scratch_count(shape: *const SparseShape) u64 {
        assert(shape.strip <= shape.window());
        assert(shape.k < 64);
        return 2 * shape.rows() * shape.strip + 2 * shape.window();
    }

    fn window(shape: *const SparseShape) u64 {
        assert(shape.log_window <= window_log_max);
        assert(shape.log_window <= shape.log_keep);
        return @as(u64, 1) << @intCast(shape.log_window);
    }

    fn rows(shape: *const SparseShape) u64 {
        assert(shape.k < 64);
        assert(shape.k + shape.log_window == shape.log_keep);
        return @as(u64, 1) << @intCast(shape.k);
    }

    /// The most pass-2 butterflies: every block of every layer of every replica.
    fn plan_max(shape: *const SparseShape) u64 {
        assert(shape.replicas >= 1);
        assert(shape.k < 64);
        return shape.replicas * shape.rows() * @max(shape.k, 1);
    }
};

/// What `induce_sparse` pushes.
pub fn sparse_bytes(
    log_msg_cols: u32,
    log_inv_rate: u32,
    queries_count: u64,
    worker_count: u32,
) u64 {
    assert(worker_count >= 1);
    assert(queries_count <= constants.queries_max);
    const shape = SparseShape.init(log_msg_cols, log_inv_rate);
    const element: u64 = @sizeOf(E);
    const align_bytes = Arena.alignment_bytes;
    var result = std.mem.alignForward(u64, @sizeOf(Twiddles), align_bytes);
    result += std.mem.alignForward(u64, queries_count * shape.window() * element, align_bytes);
    result += std.mem.alignForward(u64, queries_count * @sizeOf(Nonzero), align_bytes);
    const windows = shape.replicas << @intCast(shape.k);
    result += std.mem.alignForward(u64, windows * @sizeOf(u32), align_bytes);
    result += std.mem.alignForward(u64, shape.plan_max() * @sizeOf(PlanEntry), align_bytes);
    result += std.mem.alignForward(u64, (shape.replicas * @max(shape.k, 1) + 1) * 8, align_bytes);
    result += std.mem.alignForward(u64, shape.rows(), align_bytes);
    const per_worker = 2 * shape.rows() * shape.strip + shape.window() + shape.window();
    result += std.mem.alignForward(u64, worker_count * per_worker * element, align_bytes);
    return result;
}

const Twiddles = @import("ntt/twiddles.zig").Twiddles;
const kernels_ntt = @import("../kernels/pcs_ntt.zig");

const Nonzero = struct {
    position: u64,
    value: E,

    fn less(_: void, a: Nonzero, b: Nonzero) bool {
        assert(a.position < 1 << 63);
        assert(b.position < 1 << 63);
        return a.position < b.position;
    }
};
const PlanEntry = struct { block: u32, twiddle: u64 };

/// `F^T` of the queries' weights scattered over the codeword domain, keeping the low
/// `2^log_msg_cols` outputs, into `target`: the same as `induce_basis`.
///
/// Transpose step `s` mixes only within `2^(s+1)`-aligned blocks, and every step acts within one
/// of the `2^log_inv_rate` replicas of the message domain. The last `log_inv_rate` steps pair
/// across replicas, and every kept output is a sum over them: the transpose of the encode's free
/// replication. Pass 1 runs the steps inside each window of `2^window_log` elements that holds a
/// query; pass 2 the steps that pair windows, one strip of columns at a time over a replica's
/// windows, skipping the blocks still zero, and sums the replicas.
/// Upstream: `induce_basis_via_ntt` and `transpose_forward_ntt_sparse_ext`.
pub fn induce_sparse(
    pool: *Pool,
    arena: *Arena,
    batch: *const Batch,
    log_inv_rate: u32,
    target: []E,
) void {
    assert(batch.queries.len == batch.weights.len);
    assert(target.len == @as(u64, 1) << @intCast(batch.log_msg_cols));
    const mark = arena.mark();
    defer arena.release(mark);
    const shape = SparseShape.init(batch.log_msg_cols, log_inv_rate);
    const twiddles = &arena.push(Twiddles, 1)[0];
    twiddles.init(shape.log_d);
    const nonzeros = arena.push(Nonzero, batch.queries.len);
    for (nonzeros, batch.queries, batch.weights) |*nonzero, q, w| {
        nonzero.* = .{ .position = q, .value = w };
    }
    std.mem.sort(Nonzero, nonzeros, {}, Nonzero.less);
    // The occupied windows, each its slot of the stage.
    const windows = shape.replicas << @intCast(shape.k);
    const slots = arena.push(u32, windows);
    @memset(slots, std.math.maxInt(u32));
    var occupied: u32 = 0;
    for (nonzeros) |nonzero| {
        const w: usize = @intCast(nonzero.position >> @intCast(shape.log_window));
        if (slots[w] != std.math.maxInt(u32)) continue;
        slots[w] = occupied;
        occupied += 1;
    }
    const sparse_pass: SparsePass = .{
        .twiddles = twiddles,
        .shape = shape,
        .nonzeros = nonzeros,
        .slots = slots,
        .stage = arena.push(E, @as(u64, occupied) * shape.window()),
        .scratch = arena.push(E, pool.worker_count * shape.scratch_count()),
        .plan = arena.push(PlanEntry, shape.plan_max()),
        .ends = arena.push(u64, shape.replicas * @max(shape.k, 1) + 1),
        .live = arena.push(bool, shape.rows()),
        .target = target,
    };
    pool.for_each_range(windows, &sparse_pass, SparsePass.run_windows);
    sparse_pass.make_plan();
    pool.for_each_range(shape.window() / shape.strip, &sparse_pass, SparsePass.run_strips);
}

const SparsePass = struct {
    twiddles: *const Twiddles,
    shape: SparseShape,
    nonzeros: []const Nonzero,
    slots: []const u32,
    stage: []E,
    scratch: []E,
    plan: []PlanEntry,
    ends: []u64,
    live: []bool,
    target: []E,

    fn worker_scratch(pass: *const SparsePass, worker: u32) []E {
        assert(worker < Pool.workers_max);
        const words = pass.shape.scratch_count();
        assert((worker + 1) * words <= pass.scratch.len);
        return pass.scratch[@intCast(worker * words)..][0..@intCast(words)];
    }

    /// Pass 1: each occupied window's steps, from its queries.
    fn run_windows(pass: *const SparsePass, worker: u32, range: Pool.Range) void {
        assert(range.end <= pass.slots.len);
        assert(pass.nonzeros.len > 0);
        const shape = &pass.shape;
        const scratch = pass.worker_scratch(worker);
        const tiles = 2 * shape.rows() * shape.strip;
        const data = scratch[@intCast(tiles)..][0..@intCast(shape.window())];
        const blocks = scratch[@intCast(tiles + shape.window())..][0..@intCast(shape.window())];
        for (range.start..range.end) |w| {
            const slot = pass.slots[w];
            if (slot == std.math.maxInt(u32)) continue;
            const offset = w << @intCast(shape.log_window);
            var first: usize = 0;
            while (pass.nonzeros[first].position < offset) first += 1;
            var end = first;
            const window_end = offset + shape.window();
            while (end < pass.nonzeros.len and pass.nonzeros[end].position < window_end) end += 1;
            @memset(data, E.zero);
            const place: WindowPlace = .{ .nonzeros = pass.nonzeros[first..end], .offset = offset };
            transpose_window(pass, place, data, @ptrCast(blocks));
            @memcpy(pass.stage[@intCast(slot * shape.window())..][0..data.len], data);
        }
    }

    /// The pass-2 butterflies: per replica and layer, the blocks of rows not all zero.
    fn make_plan(pass: *const SparsePass) void {
        assert(pass.live.len == pass.shape.rows());
        const shape = &pass.shape;
        const rows = shape.rows();
        var count: u64 = 0;
        var layer_index: u64 = 0;
        pass.ends[0] = 0;
        for (0..shape.replicas) |replica| {
            for (pass.live, 0..) |*live, r| {
                live.* = pass.slots[@intCast(replica * rows + r)] != std.math.maxInt(u32);
            }
            for (0..shape.k) |j| {
                const length = @as(u64, 2) << @intCast(j);
                const layer: u32 = @intCast(shape.log_d - shape.log_window - 1 - j);
                for (0..rows / length) |b| {
                    const blocks = pass.live[@intCast(b * length)..][0..@intCast(length)];
                    if (std.mem.indexOfScalar(bool, blocks, true) == null) continue;
                    @memset(blocks, true);
                    const index = (replica << @intCast(shape.k - 1 - j)) + b;
                    const twiddle = pass.twiddles.twiddle(layer, index);
                    pass.plan[@intCast(count)] = .{ .block = @intCast(b), .twiddle = twiddle };
                    count += 1;
                }
                layer_index += 1;
                pass.ends[@intCast(layer_index)] = count;
            }
        }
        assert(count <= pass.plan.len);
    }

    /// Pass 2: one strip of columns over every replica's windows, the replicas summed.
    fn run_strips(pass: *const SparsePass, worker: u32, range: Pool.Range) void {
        assert(range.end * pass.shape.strip <= pass.shape.window());
        assert(pass.target.len == pass.shape.rows() * pass.shape.window());
        const shape = &pass.shape;
        const rows = shape.rows();
        const strip = shape.strip;
        const scratch = pass.worker_scratch(worker);
        const sum = scratch[0..@intCast(rows * strip)];
        const tile = scratch[@intCast(rows * strip)..][0..@intCast(rows * strip)];
        for (range.start..range.end) |c| {
            for (0..shape.replicas) |replica| {
                const into = if (replica == 0) sum else tile;
                for (0..rows) |r| {
                    const row = into[@intCast(r * strip)..][0..@intCast(strip)];
                    const slot = pass.slots[@intCast(replica * rows + r)];
                    if (slot == std.math.maxInt(u32)) {
                        @memset(row, E.zero);
                    } else {
                        const at = slot * shape.window() + c * strip;
                        @memcpy(row, pass.stage[@intCast(at)..][0..@intCast(strip)]);
                    }
                }
                pass.transpose_rows(into, replica);
                if (replica > 0) {
                    for (sum, tile) |*s, t| s.* = s.add(t);
                }
            }
            for (0..rows) |r| {
                const at = r * shape.window() + c * strip;
                const values = sum[@intCast(r * strip)..][0..@intCast(strip)];
                @memcpy(pass.target[@intCast(at)..][0..@intCast(strip)], values);
            }
        }
    }

    /// The planned layers of `replica` over the `2^k` rows of `tile`, row distance `1, 2, 4, ...`.
    /// Upstream: `transpose_rows`.
    fn transpose_rows(pass: *const SparsePass, tile: []E, replica: u64) void {
        assert(replica < pass.shape.replicas);
        const shape = &pass.shape;
        assert(tile.len == shape.rows() * shape.strip);
        for (0..shape.k) |j| {
            const layer_index = replica * shape.k + j;
            const length = tile.len >> @intCast(shape.k - 1 - j);
            const first = pass.ends[@intCast(layer_index)];
            const end = pass.ends[@intCast(layer_index + 1)];
            const entries = pass.plan[@intCast(first)..@intCast(end)];
            for (entries) |entry| {
                const block = tile[@intCast(entry.block * length)..][0..@intCast(length)];
                transpose_butterfly(entry.twiddle, block[0 .. length / 2], block[length / 2 ..]);
            }
        }
    }
};

/// The transposed forward butterfly on pairs of E elements as K words: `s = a + b; top = s;
/// bottom = t s + b`, no product where `t` is zero. Upstream: `transpose_butterfly_ext`.
fn transpose_butterfly(t: u64, top: []E, bottom: []E) void {
    assert(top.len > 0);
    assert(top.len == bottom.len);
    if (t == 0) {
        for (top, bottom) |*a, b| a.* = a.add(b);
        return;
    }
    kernels_ntt.transpose_butterfly(@ptrCast(top), @ptrCast(bottom), t);
}

const WindowPlace = struct { nonzeros: []const Nonzero, offset: u64 };

/// The steps of the sparse induction that act within one window `data` at `offset`: zeros but
/// for the nonzeros, a step touching only the blocks that hold one while they are sparse.
/// Upstream: `transpose_window`.
fn transpose_window(pass: *const SparsePass, place: WindowPlace, data: []E, blocks: []u64) void {
    assert(data.len == pass.shape.window());
    assert(blocks.len >= place.nonzeros.len);
    const log_d = pass.shape.log_d;
    const log_window = pass.shape.log_window;
    for (place.nonzeros) |nonzero| {
        const at: usize = @intCast(nonzero.position - place.offset);
        data[at] = data[at].add(nonzero.value);
    }
    var s: u32 = 0;
    while (s < log_window) : (s += 1) {
        // The distinct blocks of `2^(s+1)` elements that hold a nonzero, ascending.
        var count: u64 = 0;
        for (place.nonzeros) |nonzero| {
            const b = (nonzero.position - place.offset) >> @intCast(s + 1);
            if (count > 0 and blocks[@intCast(count - 1)] == b) continue;
            blocks[@intCast(count)] = b;
            count += 1;
        }
        if (2 * (count << @intCast(s + 1)) > data.len) break;
        const half = @as(u64, 1) << @intCast(s);
        const layer = log_d - 1 - s;
        for (blocks[0..@intCast(count)]) |b| {
            const block = data[@intCast(2 * b * half)..][0..@intCast(2 * half)];
            const t = pass.twiddles.twiddle(layer, (place.offset >> @intCast(s + 1)) + b);
            transpose_butterfly(t, block[0..@intCast(half)], block[@intCast(half)..]);
        }
    }
    var layer = log_d - s;
    while (layer > log_d - log_window) {
        layer -= 1;
        const size = @as(u64, 1) << @intCast(log_d - layer);
        for (0..data.len / size) |b| {
            const block = data[@intCast(b * size)..][0..@intCast(size)];
            const t = pass.twiddles.twiddle(layer, place.offset / size + b);
            transpose_butterfly(t, block[0..@intCast(size / 2)], block[@intCast(size / 2)..]);
        }
    }
}

// Upstream: `induce_via_ntt_matches_dense`. The sparse induction gives the dense one's weight,
// repeated queries included, at every worker count.
test "pcs: the sparse induction matches the dense one" {
    var arena: Arena = undefined;
    try arena.init(.{ .bytes = 64 * 1024 * 1024 });
    defer arena.deinit();
    var state: u64 = 0x1d;
    const testing_file = @import("../primitives/testing.zig");
    for ([_]u32{ 1, 3 }) |worker_count| {
        var pool: Pool = undefined;
        try pool.init(.{ .worker_count = worker_count });
        defer pool.deinit();
        for ([_][3]u32{ .{ 12, 1, 40 }, .{ 13, 2, 90 }, .{ 14, 3, 200 }, .{ 9, 1, 30 } }) |shape| {
            const log_msg_cols, const rate, const count = shape;
            const mark = arena.mark();
            defer arena.release(mark);
            const queries = arena.push(u64, count);
            const weights = arena.push(E, count);
            for (queries, weights) |*q, *w| {
                const domain = @as(u64, 1) << @intCast(log_msg_cols + rate);
                q.* = testing_file.next_word(&state) % domain;
                w.* = testing_file.next_element(&state);
            }
            queries[3] = queries[1];
            const batch: Batch = .{
                .log_msg_cols = log_msg_cols,
                .queries = queries,
                .weights = weights,
            };
            const dense = arena.push(E, @as(u64, 1) << @intCast(log_msg_cols));
            const fast = arena.push(E, dense.len);
            induce_basis(&pool, &arena, &batch, dense);
            induce_sparse(&pool, &arena, &batch, rate, fast);
            try testing_file.expect_elements(dense, fast);
        }
    }
}
