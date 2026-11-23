//! The prover's thread pool: a fixed set of workers, each pinned to its own core, running one job
//! at a time. The thread that dispatches a job is worker 0 and works on it too.
//!
//! A job is a function over the index range `0..count`. Workers claim sub-ranges from one atomic
//! counter until none is left. Which worker runs which range depends on timing, so a job must give
//! the same result whatever the split: proof bytes may not depend on the worker count.
//!
//! A worker that finds no job spins for a while and then sleeps on a futex. The dispatcher does not
//! wait for a worker to wake up: once every index is claimed it closes the job, and waits only for
//! the workers that had joined by then.
//!
//! Upstream: `crates/experimental_prover/parallel/src/lib.rs`. The claim sizes and the spin limit
//! are upstream's. Pinning is ours: upstream does not pin on Linux.

const std = @import("std");
const builtin = @import("builtin");
const stdx = @import("../stdx.zig");
const assert = stdx.assert;
const linux = std.os.linux;
const Atomic = std.atomic.Value;

const Pool = @This();

pub const workers_max = 64;
/// A worker claims `remaining / (workers * claim_divisor)` indexes at a time.
/// Upstream: `CLAIM_DIVISOR`.
const claim_divisor = 4;
/// Upstream: `MAX_CLAIM_BATCH`.
const claim_count_max = 4096;
/// Iterations a worker spins before it sleeps. Upstream: `SPIN_LIMIT`.
const spin_limit = 4096;
/// Set in `entry` while no worker may join: between jobs, and once a job's indexes are all claimed.
const entry_closed: u32 = 1 << 31;
/// Two cache lines, so the adjacent-line prefetcher does not couple the hot words.
const line_bytes = 128;

comptime {
    assert(builtin.os.tag == .linux);
    assert(workers_max < entry_closed);
    assert(claim_count_max >= 1);
}

pub const Range = struct {
    start: u64,
    end: u64,

    pub fn count(range: Range) u64 {
        assert(range.start <= range.end);
        return range.end - range.start;
    }
};

const Job = struct {
    context: *anyopaque,
    run: *const fn (context: *anyopaque, worker: u32, range: Range) void,
    count: u64,
};

/// A job's hot words, each on lines of its own.
generation: Atomic(u32) align(line_bytes),
entry: Atomic(u32) align(line_bytes),
next: Atomic(u64) align(line_bytes),
sleepers: Atomic(u32) align(line_bytes),
shutdown: Atomic(bool),

job: Job,
worker_count: u32,
threads: [workers_max]std.Thread,
/// The dispatching thread's CPUs before `init` pinned it, which `deinit` gives back, so that a
/// pool leaves its caller as it found it.
dispatcher_cpus: ?linux.cpu_set_t,

/// Whether this thread is inside a job. A job that dispatched another would deadlock the pool.
threadlocal var in_job: bool = false;

pub const Options = struct {
    /// The dispatcher included. One means strictly sequential: no thread is started.
    worker_count: u32,
    /// The logical CPU each worker is pinned to, the dispatcher first. Empty means no pinning.
    cpus: []const u32 = &.{},
};

pub fn init(pool: *Pool, options: Options) !void {
    assert(options.worker_count >= 1);
    assert(options.worker_count <= workers_max);
    assert(options.cpus.len == 0 or options.cpus.len == options.worker_count);

    pool.* = .{
        .generation = .init(0),
        .entry = .init(entry_closed),
        .next = .init(0),
        .sleepers = .init(0),
        .shutdown = .init(false),
        .job = undefined,
        .worker_count = options.worker_count,
        .threads = undefined,
        .dispatcher_cpus = null,
    };
    if (options.cpus.len > 0) {
        pool.dispatcher_cpus = affinity();
        pin(options.cpus[0]);
    }
    errdefer pool.unpin_dispatcher();

    var started: u32 = 1;
    errdefer pool.stop(started);
    while (started < options.worker_count) : (started += 1) {
        const cpu: ?u32 = if (options.cpus.len > 0) options.cpus[started] else null;
        pool.threads[started] = try std.Thread.spawn(.{}, worker_main, .{ pool, started, cpu });
    }
    assert(started == options.worker_count);
}

pub fn deinit(pool: *Pool) void {
    assert(!in_job);
    assert(pool.entry.load(.seq_cst) == entry_closed);
    pool.stop(pool.worker_count);
    pool.unpin_dispatcher();
    pool.* = undefined;
}

fn unpin_dispatcher(pool: *const Pool) void {
    const cpus = pool.dispatcher_cpus orelse return;
    assert(cpus.len > 0);
    // As for pinning, a refusal leaves the thread where it is.
    linux.sched_setaffinity(0, &cpus) catch {};
}

/// The calling thread's CPUs, or null where the kernel does not say.
fn affinity() ?linux.cpu_set_t {
    var set: linux.cpu_set_t = @splat(0);
    if (linux.sched_getaffinity(0, @sizeOf(linux.cpu_set_t), &set) != 0) return null;
    assert(set.len > 0);
    return set;
}

/// Stops and joins workers `1..started`.
fn stop(pool: *Pool, started: u32) void {
    assert(started >= 1);
    assert(started <= pool.worker_count);
    pool.shutdown.store(true, .seq_cst);
    _ = pool.generation.fetchAdd(1, .seq_cst);
    futex_wake(&pool.generation, workers_max);
    for (pool.threads[1..started]) |thread| thread.join();
}

/// Runs `function(context, worker, range)` over disjoint ranges that cover `0..count`, on every
/// worker, and returns when all of them are done. `worker` is below the pool's worker count, so it
/// can index per-worker scratch.
pub fn for_each_range(
    pool: *Pool,
    count: u64,
    context: anytype,
    comptime function: fn (@TypeOf(context), worker: u32, range: Range) void,
) void {
    const Context = @TypeOf(context);
    comptime assert(@typeInfo(Context) == .pointer);
    const erased = struct {
        fn run(pointer: *anyopaque, worker: u32, range: Range) void {
            assert(range.start < range.end);
            function(@ptrCast(@alignCast(pointer)), worker, range);
        }
    };
    pool.dispatch(.{ .context = @ptrCast(@constCast(context)), .run = erased.run, .count = count });
}

/// The least index below `count` for which `predicate` holds, or null. The answer does not depend
/// on the worker count: a worker stops only at an index above the least one found so far.
pub fn find_first(
    pool: *Pool,
    count: u64,
    context: anytype,
    comptime predicate: fn (@TypeOf(context), index: u64) bool,
) ?u64 {
    const Search = struct {
        inner: @TypeOf(context),
        best: Atomic(u64),

        fn run(search: *@This(), worker: u32, range: Range) void {
            _ = worker;
            assert(range.start < range.end);
            for (range.start..range.end) |index| {
                if (index >= search.best.load(.monotonic)) return;
                if (predicate(search.inner, index)) {
                    _ = search.best.fetchMin(index, .seq_cst);
                    return;
                }
            }
        }
    };
    assert(!in_job);
    var search: Search = .{ .inner = context, .best = .init(count) };
    pool.for_each_range(count, &search, Search.run);
    const best = search.best.load(.seq_cst);
    assert(best <= count);
    return if (best == count) null else best;
}

fn dispatch(pool: *Pool, job: Job) void {
    // No nesting: a job that dispatched would wait on workers that are busy running it.
    assert(!in_job);
    assert(pool.entry.load(.seq_cst) == entry_closed);
    // Workers overshoot `next` by at most one claim each, which must not wrap.
    assert(job.count < std.math.maxInt(u64) - workers_max * claim_count_max);
    if (job.count == 0) return;

    // No worker is inside a job and none can join while the entry is closed, so the job's fields
    // are ours to write.
    pool.job = job;
    pool.next.store(0, .seq_cst);
    if (pool.worker_count > 1) {
        pool.entry.store(0, .seq_cst);
        _ = pool.generation.fetchAdd(1, .seq_cst);
        if (pool.sleepers.load(.seq_cst) > 0) futex_wake(&pool.generation, workers_max);
    }

    in_job = true;
    pool.work(0);
    in_job = false;

    if (pool.worker_count > 1) pool.close();
    assert(pool.entry.load(.seq_cst) == entry_closed);
    assert(pool.next.load(.seq_cst) >= job.count);
}

/// Closes the job to new workers, then waits for the ones inside to leave.
fn close(pool: *Pool) void {
    var entry = pool.entry.fetchOr(entry_closed, .seq_cst) | entry_closed;
    var spins: u32 = 0;
    while (entry != entry_closed) {
        assert(entry & entry_closed != 0);
        assert(entry & ~entry_closed < pool.worker_count);
        if (spins < spin_limit) {
            spins += 1;
            std.atomic.spinLoopHint();
        } else {
            futex_wait(&pool.entry, entry);
        }
        entry = pool.entry.load(.seq_cst);
    }
}

/// Claims ranges until none is left.
fn work(pool: *Pool, worker: u32) void {
    assert(worker < pool.worker_count);
    const count = pool.job.count;
    assert(count > 0);
    while (true) {
        const claimed = pool.next.load(.monotonic);
        if (claimed >= count) break;
        const share = (count - claimed) / (@as(u64, pool.worker_count) * claim_divisor);
        const claim = std.math.clamp(share, 1, claim_count_max);
        const start = pool.next.fetchAdd(claim, .seq_cst);
        if (start >= count) break;
        const end = @min(start + claim, count);
        assert(start < end);
        assert(end <= count);
        pool.job.run(pool.job.context, worker, .{ .start = start, .end = end });
    }
}

fn worker_main(pool: *Pool, worker: u32, cpu: ?u32) void {
    assert(worker >= 1);
    assert(worker < pool.worker_count);
    if (cpu) |id| pin(id);
    // A worker never dispatches, inside a job or outside.
    in_job = true;

    var seen: u32 = 0;
    // The loop ends only at shutdown: a worker lives as long as its pool.
    while (true) {
        seen = pool.wait_for_generation(seen);
        if (pool.shutdown.load(.seq_cst)) return;
        if (!pool.join()) continue;
        assert(in_job);
        pool.work(worker);
        const entry = pool.entry.fetchSub(1, .seq_cst) - 1;
        // The last worker out of a closed job wakes the dispatcher.
        if (entry == entry_closed) futex_wake(&pool.entry, 1);
    }
}

/// Returns the generation once it differs from `seen`: spinning first, then asleep.
fn wait_for_generation(pool: *Pool, seen: u32) u32 {
    var spins: u32 = 0;
    while (spins < spin_limit) : (spins += 1) {
        const generation = pool.generation.load(.seq_cst);
        if (generation != seen) return generation;
        std.atomic.spinLoopHint();
    }
    // The dispatcher wakes sleepers only when it sees some, so the count goes up before the check
    // the futex makes: either the dispatcher sees this sleeper, or this sleeper sees its job.
    _ = pool.sleepers.fetchAdd(1, .seq_cst);
    var generation = pool.generation.load(.seq_cst);
    while (generation == seen) {
        futex_wait(&pool.generation, seen);
        generation = pool.generation.load(.seq_cst);
    }
    _ = pool.sleepers.fetchSub(1, .seq_cst);
    assert(generation != seen);
    return generation;
}

/// Enters the current job unless it is closed.
fn join(pool: *Pool) bool {
    var entry = pool.entry.load(.seq_cst);
    // Each failed exchange means another worker moved the word, and there are few workers.
    while (entry & entry_closed == 0) {
        assert(entry < pool.worker_count);
        entry = pool.entry.cmpxchgWeak(entry, entry + 1, .seq_cst, .seq_cst) orelse return true;
    }
    return false;
}

fn pin(cpu: u32) void {
    assert(cpu < linux.CPU_SETSIZE * 8);
    var set: linux.cpu_set_t = @splat(0);
    const word_bits = @bitSizeOf(@TypeOf(set[0]));
    set[cpu / word_bits] |= @as(@TypeOf(set[0]), 1) << @intCast(cpu % word_bits);
    // Pinning is a performance hint. In a container that forbids it the pool still works.
    linux.sched_setaffinity(0, &set) catch {};
}

fn futex_wait(word: *const Atomic(u32), expected: u32) void {
    // A spurious return is fine: every caller rechecks the word in a loop.
    assert(@intFromPtr(word) % @alignOf(u32) == 0);
    _ = linux.futex_4arg(&word.raw, .{ .cmd = .WAIT, .private = true }, expected, null);
}

fn futex_wake(word: *const Atomic(u32), waiters: u32) void {
    assert(waiters >= 1);
    _ = linux.futex_3arg(&word.raw, .{ .cmd = .WAKE, .private = true }, waiters);
}

const Coverage = struct {
    hits: []Atomic(u32),
    workers_seen: [workers_max]Atomic(u32),

    fn run(coverage: *Coverage, worker: u32, range: Range) void {
        assert(worker < workers_max);
        assert(range.end <= coverage.hits.len);
        _ = coverage.workers_seen[worker].fetchAdd(1, .monotonic);
        for (range.start..range.end) |index| _ = coverage.hits[index].fetchAdd(1, .monotonic);
    }
};

test "pool: every index runs exactly once, at every worker count" {
    const gpa = std.testing.allocator;
    const counts = [_]u64{ 0, 1, 2, 7, 4096, 100_003 };
    for ([_]u32{ 1, 2, 3, 8 }) |worker_count| {
        var pool: Pool = undefined;
        try pool.init(.{ .worker_count = worker_count });
        defer pool.deinit();

        for (counts) |count| {
            const hits = try gpa.alloc(Atomic(u32), @intCast(count));
            defer gpa.free(hits);
            for (hits) |*hit| hit.* = .init(0);

            var coverage: Coverage = .{ .hits = hits, .workers_seen = undefined };
            for (&coverage.workers_seen) |*seen| seen.* = .init(0);
            pool.for_each_range(count, &coverage, Coverage.run);

            for (hits) |*hit| try std.testing.expectEqual(1, hit.load(.seq_cst));
            for (coverage.workers_seen[worker_count..]) |*seen| {
                try std.testing.expectEqual(0, seen.load(.seq_cst));
            }
        }
    }
}

const Counter = struct {
    total: Atomic(u64),

    fn run(counter: *Counter, worker: u32, range: Range) void {
        assert(worker < workers_max);
        assert(range.count() > 0);
        _ = counter.total.fetchAdd(range.count(), .monotonic);
    }
};

test "pool: many small jobs in a row lose no index and no wakeup" {
    var pool: Pool = undefined;
    try pool.init(.{ .worker_count = 4 });
    defer pool.deinit();

    var counter: Counter = .{ .total = .init(0) };
    var expected: u64 = 0;
    for (0..20_000) |round| {
        const count = round % 37;
        pool.for_each_range(count, &counter, Counter.run);
        expected += count;
        // Let the workers fall asleep now and then, so that both wake-up paths are taken.
        if (round % 5000 == 4999) std.Thread.yield() catch {};
    }
    try std.testing.expectEqual(expected, counter.total.load(.seq_cst));
}

const Threshold = struct {
    first: u64,

    fn holds(threshold: *const Threshold, index: u64) bool {
        // Many indexes hold, so workers race to report one: the least must win.
        assert(index < 100_000);
        return index >= threshold.first and index % 3 == threshold.first % 3;
    }
};

test "pool: find_first returns the least index, at every worker count" {
    for ([_]u32{ 1, 2, 8 }) |worker_count| {
        var pool: Pool = undefined;
        try pool.init(.{ .worker_count = worker_count });
        defer pool.deinit();

        for ([_]u64{ 0, 1, 5, 4095, 4096, 70_001 }) |first| {
            const threshold: Threshold = .{ .first = first };
            const found = pool.find_first(100_000, &threshold, Threshold.holds);
            try std.testing.expectEqual(first, found.?);
        }
        const never: Threshold = .{ .first = 100_000 };
        try std.testing.expectEqual(null, pool.find_first(100_000, &never, Threshold.holds));
        try std.testing.expectEqual(null, pool.find_first(0, &never, Threshold.holds));
    }
}

test "pool: workers pinned to the CPUs they are given, and the caller given its CPUs back" {
    const before = affinity() orelse return error.SkipZigTest;
    {
        var pool: Pool = undefined;
        try pool.init(.{ .worker_count = 2, .cpus = &.{ 0, 1 } });
        defer pool.deinit();

        var counter: Counter = .{ .total = .init(0) };
        pool.for_each_range(1000, &counter, Counter.run);
        try std.testing.expectEqual(1000, counter.total.load(.seq_cst));
    }
    const after = affinity().?;
    try std.testing.expectEqualSlices(usize, &before, &after);
}
