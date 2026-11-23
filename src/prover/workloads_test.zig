//! `prove` on the five benchmark workloads, the aggregation guest on what upstream's benchmark
//! aggregates and the Fibonacci program, driven by the programs, witness streams and public
//! inputs `oracle/src/bin/workloads.rs` recorded. Each proof must be upstream's `proof.wire` byte
//! for byte, with the statistics of upstream's run, and the verifier must accept it.
//!
//! These proofs take seconds each in release builds and far longer in Debug, so the test runs in
//! release builds only, at one worker count. `zig build bench:prove` measures the same proofs.
//!
//! Upstream: `bench/src/benchmark.rs`, `bench/src/fibonacci.rs`.

const std = @import("std");
const builtin = @import("builtin");
const stdx = @import("../stdx.zig");
const Pool = @import("../parallel/pool.zig");
const Arena = @import("../memory/arena.zig");
const workload_file = @import("../bench/workload.zig");
const prove_file = @import("prove.zig");
const assert = stdx.assert;
const Name = workload_file.Name;
const Workload = workload_file.Workload;

/// The workers every proof runs on.
const worker_count = 8;

test "prover: the benchmark workloads prove as upstream's" {
    if (builtin.mode == .debug) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var allocator: std.heap.ArenaAllocator = .init(gpa);
    defer allocator.deinit();
    const workload = try allocator.allocator().create(Workload);
    try workload.init(allocator.allocator());
    const proved = try allocator.allocator().create(prove_file.Proved);
    var pool: Pool = undefined;
    try pool.init(.{ .worker_count = worker_count });
    defer pool.deinit();

    for (0..workload_file.names_count) |index| {
        const name: Name = @fromBackingInt(@intCast(index));
        errdefer std.debug.print("prover: workloads/{t} failed\n", .{name});
        try workload.load(.{ .gpa = gpa, .io = std.testing.io, .name = name });
        var arena: Arena = undefined;
        try arena.init(.{ .bytes = try workload.arena_bytes(worker_count) });
        defer arena.deinit();
        try workload.prove(.{ .pool = &pool, .arena = &arena, .proved = proved });
        try workload.check(proved);
        try workload.verify(proved);
        assert(proved.arena_peak_bytes <= proved.arena_bound_bytes);
        std.debug.print("prover: {t} proves as upstream's at {d} workers, in {d} ms\n", .{
            name, worker_count, proved.times.total() / std.time.ns_per_ms,
        });
    }
}
