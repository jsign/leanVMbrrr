//! The interpreter on the six benchmark workloads: the aggregation guest
//! on what upstream's benchmark aggregates, and the Fibonacci program. `oracle/src/bin/
//! workloads.rs` recorded each program, witness and public input as upstream's aggregation asked
//! its prover to prove them, and the run's statistics and proof.
//!
//! A run must end as upstream's did: the same cycles, rows and cells used as `run.bin`, and the
//! sizes the proof announces. These programs run millions of cycles, so the test runs in release
//! builds only, and prints each run's time next to upstream's `Execute program` stage.
//!
//! Upstream: `bench/src/benchmark.rs`, `bench/src/fibonacci.rs`.

const std = @import("std");
const builtin = @import("builtin");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const Pool = @import("../parallel/pool.zig");
const Arena = @import("../memory/arena.zig");
const vectors = @import("../testing/vectors.zig");
const isa = @import("../isa/isa.zig");
const vm = @import("vm.zig");
const assert = stdx.assert;
const E = field.E;

const limits = &vm.Limits.benchmarks;
const workloads = [_][]const u8{
    "xmss1300", "sphincs500", "blobs32", "recursion2", "recursion16", "fibonacci2m",
};
/// The streams' values and entries: `blobs32`'s, the largest, hold about 525,000 values.
const stream_values_max = 1 << 20;
const stream_entries_max = 1 << 20;

const Storage = struct {
    allocator: std.heap.ArenaAllocator,
    program: isa.dump.ProgramStorage,
    streams: isa.dump.StreamsStorage,
    machine: vm.Storage,
    gpow: vm.GPow,

    fn init(target: *Storage, gpa: std.mem.Allocator) !void {
        target.allocator = .init(gpa);
        errdefer target.allocator.deinit();
        const arena = target.allocator.allocator();
        const prog_max = @as(u64, 1) << @intCast(limits.bytecode_log);
        target.program = .{
            .ops = try arena.alloc(isa.Op, prog_max),
            .hints = try arena.alloc(isa.RHint, prog_max),
            .hint_starts = try arena.alloc(u32, prog_max + 1),
            .names = try arena.alloc([]const u8, limits.names),
            .name_bytes = try arena.alloc(u8, 1 << 16),
            .arm_sizes = try arena.alloc(u32, isa.dump.arm_sizes_max),
        };
        target.streams = .{
            .streams = try arena.alloc(isa.Stream, limits.streams),
            .entry_ends = try arena.alloc(u32, stream_entries_max),
            .values = try arena.alloc(E, stream_values_max),
            .name_bytes = try arena.alloc(u8, 1 << 14),
        };
        const machine_bytes = vm.Storage.bytes(limits);
        target.machine.init(try arena.alignedAlloc(u8, .@"64", machine_bytes), limits);
        const counts = vm.GPow.storage_counts(limits.powers_log);
        target.gpow.init(.{
            .pow = try arena.alloc(u64, counts.pow),
            .slots = try arena.alloc(u32, counts.slots),
        });
        assert(target.program.ops.len == prog_max);
        assert(target.machine.cells.len == @as(u64, 1) << @intCast(limits.cells_log));
    }

    fn deinit(storage: *Storage) void {
        assert(storage.program.ops.len > 0);
        storage.allocator.deinit();
        storage.* = undefined;
    }
};

fn read(gpa: std.mem.Allocator, comptime format: []const u8, arguments: anytype) ![]u8 {
    var path_buffer: [128]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buffer, format, arguments);
    assert(path.len > 0);
    assert(std.mem.startsWith(u8, path, "generated/workloads/"));
    return vectors.read(gpa, path);
}

fn word64(bytes: []const u8, index: u64) u64 {
    assert(4 + 8 * (index + 1) <= bytes.len);
    return std.mem.readInt(u64, bytes[@intCast(4 + 8 * index)..][0..8], .little);
}

/// `run.bin` and the sizes the proof's stream announces first, against the run.
fn expect_run(run: []const u8, proof: []const u8, execution: *const vm.Execution) !void {
    assert(run.len == 4 + 9 * 8);
    try std.testing.expectEqual(word64(run, 0), execution.cycles);
    const rows = execution.rows();
    for (rows, 0..) |count, table| try std.testing.expectEqual(word64(run, 1 + table), count);
    try std.testing.expectEqual(word64(run, 8), execution.mem_used);
    try std.testing.expectEqual(0, execution.unconstrained_reads_count);

    // The proof starts with `log_mem`, the six row counts and the rate, each one scalar.
    const announced = 2 + rows.len;
    try std.testing.expect(proof.len >= 24 * announced);
    const scalar = struct {
        fn at(bytes: []const u8, index: u64) u64 {
            return std.mem.readInt(u64, bytes[@intCast(24 * index)..][0..8], .little);
        }
    };
    const log_mem = stdx.log2_exact(execution.mem.len()).?;
    try std.testing.expectEqual(log_mem, scalar.at(proof, 0));
    for (rows, 0..) |count, table| try std.testing.expectEqual(count, scalar.at(proof, 1 + table));
    const rate = std.mem.readInt(u32, run[0..4], .little);
    try std.testing.expectEqual(rate, scalar.at(proof, 1 + rows.len));
}

fn run_workload(gpa: std.mem.Allocator, storage: *Storage, name: []const u8) !u64 {
    assert(name.len > 0);
    const program_directory = if (std.mem.eql(u8, name, "fibonacci2m")) name else "guest";
    const program_path = "generated/workloads/{s}/program.bin";
    const program_bytes = try read(gpa, program_path, .{program_directory});
    defer gpa.free(program_bytes);
    var compiled: isa.CompiledProgram = undefined;
    try isa.dump.load_program(&compiled, &storage.program, program_bytes);

    const stream_bytes = try read(gpa, "generated/workloads/{s}/streams.bin", .{name});
    defer gpa.free(stream_bytes);
    const witness = try isa.dump.load_streams(&storage.streams, stream_bytes);
    const public_input = try read(gpa, "generated/workloads/{s}/public_input.bin", .{name});
    defer gpa.free(public_input);
    try std.testing.expectEqual(48, public_input.len);

    var execution: vm.Execution = undefined;
    const io = std.testing.io;
    const started = std.Io.Timestamp.now(io, .awake);
    try vm.execute(&execution, &.{
        .program = &compiled,
        .witness = witness,
        .public_input = .{ E.from_bytes(public_input[0..24]), E.from_bytes(public_input[24..48]) },
        .storage = &storage.machine,
        .gpow = &storage.gpow,
    });
    const elapsed_ns: u64 = @intCast(started.untilNow(io, .awake).nanoseconds);

    const run = try read(gpa, "generated/workloads/{s}/run.bin", .{name});
    defer gpa.free(run);
    const proof = try read(gpa, "generated/workloads/{s}/proof.bin", .{name});
    defer gpa.free(proof);
    try expect_run(run, proof, &execution);
    return elapsed_ns;
}

fn digest_execution(execution: *const vm.Execution) keccak.Digest {
    assert(execution.cycles > 0);
    assert(execution.mem_used <= execution.mem.len());
    var hasher: keccak.Hasher = undefined;
    hasher.init();
    hasher.update(std.mem.asBytes(&execution.cycles));
    hasher.update(std.mem.asBytes(&execution.mem_used));
    hasher.update(std.mem.asBytes(&execution.unconstrained_reads_count));
    hasher.update(std.mem.asBytes(&execution.trace.counts));
    for (execution.mem.cells) |cell| {
        const state_bits: u32 = @backingInt(cell.state());
        hasher.update(std.mem.asBytes(&cell.word));
        hasher.update(std.mem.asBytes(&cell.count));
        hasher.update(std.mem.asBytes(&state_bits));
    }
    hasher.update(std.mem.sliceAsBytes(execution.trace.xor));
    hasher.update(std.mem.sliceAsBytes(execution.trace.mul));
    hasher.update(std.mem.sliceAsBytes(execution.trace.set));
    hasher.update(std.mem.sliceAsBytes(execution.trace.deref));
    hasher.update(std.mem.sliceAsBytes(execution.trace.jump));
    for (execution.trace.keccak) |row| {
        hasher.update(std.mem.asBytes(&row.pc));
        hasher.update(std.mem.asBytes(&row.fp));
        hasher.update(std.mem.sliceAsBytes(&row.r));
        hasher.update(std.mem.asBytes(&row.bytecode_read));
        hasher.update(std.mem.asBytes(&row.fill));
        hasher.update(std.mem.sliceAsBytes(&row.placed));
    }
    hasher.update(std.mem.sliceAsBytes(execution.trace.bytecode_count));
    return hasher.finalize();
}

test "vm: parallel segments match serial execution on workloads" {
    if (builtin.mode == .debug) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const storage = try gpa.create(Storage);
    defer gpa.destroy(storage);
    try storage.init(gpa);
    defer storage.deinit();
    var pool: Pool = undefined;
    try pool.init(.{ .worker_count = 4 });
    defer pool.deinit();
    var arena: Arena = undefined;
    try arena.init(.{ .bytes = 1 << 30 });
    defer arena.deinit();
    const program_bytes = try read(gpa, "generated/workloads/guest/program.bin", .{});
    defer gpa.free(program_bytes);
    var compiled: isa.CompiledProgram = undefined;
    try isa.dump.load_program(&compiled, &storage.program, program_bytes);

    for ([_][]const u8{ "xmss1300", "sphincs500", "blobs32" }) |name| {
        const stream_bytes = try read(gpa, "generated/workloads/{s}/streams.bin", .{name});
        defer gpa.free(stream_bytes);
        const witness = try isa.dump.load_streams(&storage.streams, stream_bytes);
        const pub_bytes = try read(gpa, "generated/workloads/{s}/public_input.bin", .{name});
        defer gpa.free(pub_bytes);
        const public_input = [2]E{
            E.from_bytes(pub_bytes[0..24]), E.from_bytes(pub_bytes[24..48]),
        };

        var serial: vm.Execution = undefined;
        try vm.execute(&serial, &.{
            .program = &compiled,
            .witness = witness,
            .public_input = public_input,
            .storage = &storage.machine,
            .gpow = &storage.gpow,
        });
        const serial_digest = digest_execution(&serial);

        arena.used_max = 0;
        var parallel: vm.Execution = undefined;
        try vm.execute(&parallel, &.{
            .program = &compiled,
            .witness = witness,
            .public_input = public_input,
            .storage = &storage.machine,
            .gpow = &storage.gpow,
            .pool = &pool,
            .arena = &arena,
        });
        const parallel_digest = digest_execution(&parallel);
        try std.testing.expectEqualSlices(u8, &serial_digest.bytes, &parallel_digest.bytes);
        if (!std.mem.eql(u8, name, "blobs32")) {
            // Confirm `xmss1300` and `sphincs500` actually dispatched parallel segments.
            try std.testing.expect(arena.used_max > 100 << 20);
        }
    }
}

test "vm: the benchmark workloads run as upstream's" {
    if (builtin.mode == .debug) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const storage = try gpa.create(Storage);
    defer gpa.destroy(storage);
    try storage.init(gpa);
    defer storage.deinit();

    for (workloads) |name| {
        const elapsed_ns = try run_workload(gpa, storage, name);
        std.debug.print("vm: {s} runs as upstream's, in {d} ms\n", .{
            name, elapsed_ns / std.time.ns_per_ms,
        });
    }
}
