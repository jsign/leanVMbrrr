//! The prover as the shared code above it uses it (the aggregation, the guest's hints): its
//! parallel helpers over rows of words. Its `prove` is `prove.zig`'s.
//!
//! Upstream: `crates/stable_prover/lean_vm_core/src/prover.rs` (`StableProver`), whose `init` and
//! `set_num_threads` are the caller's `Pool`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const primitives_field = @import("../primitives/field.zig");
const Pool = @import("../parallel/pool.zig");
const Arena = @import("../memory/arena.zig");
const eq = @import("eq.zig");
const assert = stdx.assert;
const K = field.K;
const E = field.E;
const EUnreduced = primitives_field.EUnreduced;

/// `target[j] = sum_r weights[r] * rows[r * width + j]`, the rows `width = rows.len /
/// weights.len` words each: the weighted sum of the rows. Each worker sums the rows it takes into
/// a vector of its own on the arena, and the vectors are added at the end, so the result does not
/// depend on the split. Upstream: `combine_rows`.
pub fn combine_rows(
    resources: eq.Resources,
    rows: []const u64,
    weights: []const E,
    target: []E,
) void {
    assert(weights.len > 0);
    assert(rows.len % weights.len == 0);
    const width = rows.len / weights.len;
    assert(target.len == width);
    const arena = resources.arena;
    const mark = arena.mark();
    defer arena.release(mark);
    const workers = resources.pool.worker_count;
    const partials = arena.push(EUnreduced, workers * width);
    @memset(partials, EUnreduced.zero);
    const job: CombineJob = .{ .rows = rows, .weights = weights, .partials = partials };
    resources.pool.for_each_range(weights.len, &job, CombineJob.run);
    for (target, 0..) |*sum, column| {
        var total = EUnreduced.zero;
        for (0..workers) |worker| total = total.add(&partials[worker * width + column]);
        sum.* = total.reduce();
    }
}

/// The bytes `combine_rows` pushes for rows of `width` words on `worker_count` workers.
pub fn combine_rows_arena_bytes(width: u64, worker_count: u32) u64 {
    assert(worker_count >= 1);
    assert(worker_count <= Pool.workers_max);
    return eq.bytes_of(EUnreduced, @as(u64, worker_count) * width);
}

const CombineJob = struct {
    rows: []const u64,
    weights: []const E,
    partials: []EUnreduced,

    fn run(job: *const CombineJob, worker: u32, range: Pool.Range) void {
        const width = job.rows.len / job.weights.len;
        assert(range.end <= job.weights.len);
        assert((@as(u64, worker) + 1) * width <= job.partials.len);
        const sums = job.partials[worker * width ..][0..width];
        for (range.start..range.end) |row| {
            add_row(sums, job.rows[row * width ..][0..width], job.weights[row]);
        }
    }
};

/// `sums[j] += weight * words[j]`, unreduced.
fn add_row(sums: []EUnreduced, words: []const u64, weight: E) void {
    assert(sums.len > 0);
    assert(sums.len == words.len);
    for (sums, words) |*sum, word| {
        sum.* = sum.add(&EUnreduced.multiply_k(weight, .{ .word = word }));
    }
}

/// `target[i] = sum_j weights[j] * rows[i * weights.len + j]`: each row's inner product with
/// the weights, a row a task. Upstream: `dot_rows`.
pub fn dot_rows(pool: *Pool, rows: []const u64, weights: []const E, target: []E) void {
    assert(weights.len > 0);
    assert(rows.len % weights.len == 0);
    assert(target.len == rows.len / weights.len);
    const job: DotJob = .{ .rows = rows, .weights = weights, .target = target };
    pool.for_each_range(target.len, &job, DotJob.run);
}

const DotJob = struct {
    rows: []const u64,
    weights: []const E,
    target: []E,

    fn run(job: *const DotJob, worker: u32, range: Pool.Range) void {
        assert(worker < Pool.workers_max);
        assert(range.end <= job.target.len);
        const width = job.weights.len;
        for (range.start..range.end) |row| {
            var sum = EUnreduced.zero;
            for (job.rows[row * width ..][0..width], job.weights) |word, weight| {
                sum = sum.add(&EUnreduced.multiply_k(weight, .{ .word = word }));
            }
            job.target[row] = sum.reduce();
        }
    }
};

/// `target[i] = function(context, i)` for every `i`, on the pool: a task's values depend on its
/// index alone, so the result does not depend on the split. Upstream: `map_collect`.
pub fn map_collect(
    comptime T: type,
    pool: *Pool,
    target: []T,
    context: anytype,
    comptime function: fn (@TypeOf(context), index: u64) T,
) void {
    const Context = @TypeOf(context);
    comptime assert(@typeInfo(Context) == .pointer);
    assert(pool.worker_count >= 1);
    const Job = struct {
        target: []T,
        context: Context,

        fn run(job: *const @This(), worker: u32, range: Pool.Range) void {
            assert(worker < Pool.workers_max);
            assert(range.end <= job.target.len);
            for (range.start..range.end) |index| job.target[index] = function(job.context, index);
        }
    };
    const job: Job = .{ .target = target, .context = context };
    pool.for_each_range(target.len, &job, Job.run);
}

test "prover: combine_rows and dot_rows are the naive sums, at every worker count" {
    var arena: Arena = undefined;
    try arena.init(.{ .bytes = 1 << 22 });
    defer arena.deinit();
    var state: u64 = 0x5eed;
    const width = 37;
    const count = 300;
    var rows: [count * width]u64 = undefined;
    for (&rows) |*word| word.* = test_word(&state);
    var weights: [count]E = undefined;
    for (&weights) |*weight| {
        weight.* = .{ .c0 = test_word(&state), .c1 = test_word(&state), .c2 = test_word(&state) };
    }
    var combined_want: [width]E = @splat(E.zero);
    var dots_want: [width]E = @splat(E.zero);
    for (0..count) |r| {
        for (0..width) |j| {
            const term = weights[r].multiply_k(.{ .word = rows[r * width + j] });
            combined_want[j] = combined_want[j].add(term);
        }
    }
    for (0..width) |i| {
        for (0..width) |j| {
            const term = weights[j].multiply_k(.{ .word = rows[i * width + j] });
            dots_want[i] = dots_want[i].add(term);
        }
    }
    for ([_]u32{ 1, 3 }) |workers| {
        var pool: Pool = undefined;
        try pool.init(.{ .worker_count = workers });
        defer pool.deinit();
        var combined: [width]E = undefined;
        combine_rows(.{ .pool = &pool, .arena = &arena }, &rows, &weights, &combined);
        for (combined_want, combined) |want, got| try std.testing.expect(want.equal(got));
        var dots: [width]E = undefined;
        dot_rows(&pool, rows[0 .. width * width], weights[0..width], &dots);
        for (dots_want, dots) |want, got| try std.testing.expect(want.equal(got));
        var squares: [100]u64 = undefined;
        map_collect(u64, &pool, &squares, &state, test_square);
        for (squares, 0..) |square, index| try std.testing.expectEqual(index * index, square);
    }
}

fn test_square(_: *u64, index: u64) u64 {
    assert(index < 1 << 32);
    const result = index * index;
    assert(result >= index);
    return result;
}

fn test_word(state: *u64) u64 {
    assert(state.* != 0);
    state.* ^= state.* << 13;
    state.* ^= state.* >> 7;
    state.* ^= state.* << 17;
    return state.*;
}
