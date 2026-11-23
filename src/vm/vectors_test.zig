//! The interpreter, the layout and the witness against upstream's: the 88 cases of
//! `vectors/generated/fixtures` and `vectors/generated/corpus`, whose programs, runs, layouts and
//! witnesses `oracle/src/bin/vm.rs` dumped into `vectors/generated/vm/programs`, and the runs of
//! `vectors/generated/vm/runs`, which pin known answers and faults.
//!
//! Upstream: `formal/lean_vm/scripts/export-rust.sh` for the cases, and the tests of
//! `crates/stable_prover/lean_vm_core/src/cpu/mod.rs` and `crates/zkdsl_compiler/tests/suite/`
//! for the runs.

const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const vectors = @import("../testing/vectors.zig");
const verifier_bytecode = @import("../verifier/bytecode.zig");
const isa = @import("../isa/isa.zig");
const Pool = @import("../parallel/pool.zig");
const Arena = @import("../memory/arena.zig");
const vm = @import("vm.zig");
const assert = stdx.assert;
const E = field.E;
const K = field.K;
const Bytecode = verifier_bytecode.Bytecode;

const fixtures_count = 12;
const corpus_count = 76;
const runs_count = 114;
const directories_max = 128;
const name_bytes_max = 96;
const limits = &vm.Limits.tests;
/// The words of the largest stack, `chain5000`'s, rounded up: the arena holds it, its output
/// lanes and the g-powers of a build.
const stack_words_max = 1 << 22;
const arena_bytes = 2 * stack_words_max * @sizeOf(K);
/// Workers of the build that is compared with the one-worker build.
const workers_several = 4;

/// Everything a test runs in, taken once, from an allocator arena the harness frees whole.
const Harness = struct {
    allocator: std.heap.ArenaAllocator,
    gpa: std.mem.Allocator,
    tables: *isa.GPowTables,
    program_storage: isa.dump.ProgramStorage,
    streams_storage: isa.dump.StreamsStorage,
    storage: vm.Storage,
    gpow: vm.GPow,
    stacked: []u64,
    bytecode_storage: []align(8) u8,
    reference_bytecode_storage: []align(8) u8,
    reference_words: []u64,
    names: [directories_max][name_bytes_max]u8,
    name_lengths: [directories_max]u8,

    fn init(gpa: std.mem.Allocator) !*Harness {
        const harness = try gpa.create(Harness);
        errdefer gpa.destroy(harness);
        harness.gpa = gpa;
        harness.allocator = .init(gpa);
        errdefer harness.allocator.deinit();
        const arena = harness.allocator.allocator();
        harness.tables = try arena.create(isa.GPowTables);
        harness.tables.init();
        const prog_max = @as(u64, 1) << @intCast(limits.bytecode_log);
        harness.program_storage = .{
            .ops = try arena.alloc(isa.Op, prog_max),
            .hints = try arena.alloc(isa.RHint, prog_max),
            .hint_starts = try arena.alloc(u32, prog_max + 1),
            .names = try arena.alloc([]const u8, limits.names),
            .name_bytes = try arena.alloc(u8, 1 << 14),
            .arm_sizes = try arena.alloc(u32, isa.dump.arm_sizes_max),
        };
        harness.streams_storage = .{
            .streams = try arena.alloc(isa.Stream, limits.streams),
            .entry_ends = try arena.alloc(u32, 1 << 12),
            .values = try arena.alloc(E, 1 << 14),
            .name_bytes = try arena.alloc(u8, 1 << 12),
        };
        harness.storage.init(try arena.alignedAlloc(u8, .@"64", vm.Storage.bytes(limits)), limits);
        const counts = vm.GPow.storage_counts(limits.powers_log);
        harness.gpow.init(.{
            .pow = try arena.alloc(u64, counts.pow),
            .slots = try arena.alloc(u32, counts.slots),
        });
        const words = isa.Program.stacked_words(prog_max);
        harness.stacked = try arena.alloc(u64, words);
        harness.bytecode_storage = try arena.alignedAlloc(u8, .@"8", Bytecode.storage_size(words));
        harness.reference_bytecode_storage =
            try arena.alignedAlloc(u8, .@"8", Bytecode.storage_size(words));
        harness.reference_words = try arena.alloc(u64, words);
        assert(harness.storage.cells.len == @as(u64, 1) << @intCast(limits.cells_log));
        assert(harness.gpow.covered >= 1 << vm.hints.baby_log);
        return harness;
    }

    fn deinit(harness: *Harness) void {
        assert(harness.stacked.len > 0);
        assert(harness.storage.cells.len > 0);
        const gpa = harness.gpa;
        harness.allocator.deinit();
        gpa.destroy(harness);
    }

    /// The directories of `vectors/<set>`, sorted, so that a failure names the same one
    /// everywhere.
    fn directories(harness: *Harness, set: []const u8) !u32 {
        assert(set.len > 0);
        const io = std.testing.io;
        var path_buffer: [256]u8 = undefined;
        const vectors_path = build_options.vectors_path;
        const path = try std.fmt.bufPrint(&path_buffer, "{s}/{s}", .{ vectors_path, set });
        var dir = try std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true });
        defer dir.close(io);
        var count: u32 = 0;
        var iterator = dir.iterate();
        while (try iterator.next(io)) |entry| {
            if (entry.kind != .directory) continue;
            try std.testing.expect(count < directories_max);
            try std.testing.expect(entry.name.len <= name_bytes_max);
            @memcpy(harness.names[count][0..entry.name.len], entry.name);
            harness.name_lengths[count] = @intCast(entry.name.len);
            count += 1;
        }
        for (1..count) |index| {
            var position = index;
            while (position > 0 and harness.name_less(position, position - 1)) : (position -= 1) {
                const names = harness.names[position - 1 ..][0..2];
                std.mem.swap([name_bytes_max]u8, &names[0], &names[1]);
                const lengths = harness.name_lengths[position - 1 ..][0..2];
                std.mem.swap(u8, &lengths[0], &lengths[1]);
            }
        }
        assert(count <= directories_max);
        return count;
    }

    fn name(harness: *const Harness, index: u64) []const u8 {
        assert(index < directories_max);
        assert(harness.name_lengths[index] > 0);
        return harness.names[index][0..harness.name_lengths[index]];
    }

    fn name_less(harness: *const Harness, a: u64, b: u64) bool {
        assert(a != b);
        assert(!std.mem.eql(u8, harness.name(a), harness.name(b)));
        return std.mem.order(u8, harness.name(a), harness.name(b)) == .lt;
    }

    fn read(harness: *Harness, comptime format: []const u8, arguments: anytype) ![]u8 {
        var path_buffer: [256]u8 = undefined;
        const path = try std.fmt.bufPrint(&path_buffer, format, arguments);
        assert(path.len > 0);
        assert(harness.stacked.len > 0);
        return vectors.read(harness.gpa, path);
    }

    /// The program, the streams and the public input of `vectors/<directory>`.
    fn load(harness: *Harness, target: *Loaded, directory: []const u8) !void {
        assert(directory.len > 0);
        assert(std.mem.startsWith(u8, directory, "generated/vm/"));
        const gpa = harness.gpa;
        const program_bytes = try harness.read("{s}/program.bin", .{directory});
        defer gpa.free(program_bytes);
        try isa.dump.load_program(&target.compiled, &harness.program_storage, program_bytes);
        const stream_bytes = try harness.read("{s}/streams.bin", .{directory});
        defer gpa.free(stream_bytes);
        target.witness = try isa.dump.load_streams(&harness.streams_storage, stream_bytes);
        const public_input = try harness.read("{s}/public_input.bin", .{directory});
        defer gpa.free(public_input);
        try std.testing.expectEqual(32, public_input.len);
        target.public_input_bytes = public_input[0..32].*;
        target.public_input = .{
            E.from_bytes(public_input[0..16]),
            E.from_bytes(public_input[16..32]),
        };
    }

    fn run(harness: *Harness, loaded: *const Loaded, execution: *vm.Execution) !void {
        assert(loaded.compiled.prog.len > 0);
        assert(harness.storage.cells.len > 0);
        return vm.execute(execution, &.{
            .program = &loaded.compiled,
            .witness = loaded.witness,
            .public_input = loaded.public_input,
            .storage = &harness.storage,
            .gpow = &harness.gpow,
        });
    }
};

const Loaded = struct {
    compiled: isa.CompiledProgram,
    witness: []const isa.Stream,
    public_input: [2]E,
    public_input_bytes: [32]u8,
};

/// A little-endian cursor over a vector file.
const Cursor = struct {
    bytes: []const u8,
    at: u64 = 0,

    fn take(cursor: *Cursor, count: u64) []const u8 {
        assert(cursor.at + count <= cursor.bytes.len);
        const result = cursor.bytes[@intCast(cursor.at)..][0..@intCast(count)];
        cursor.at += count;
        assert(result.len == count);
        return result;
    }

    fn word32(cursor: *Cursor) u32 {
        const bytes = cursor.take(4);
        assert(bytes.len == 4);
        return std.mem.readInt(u32, bytes[0..4], .little);
    }

    fn word64(cursor: *Cursor) u64 {
        const bytes = cursor.take(8);
        assert(bytes.len == 8);
        return std.mem.readInt(u64, bytes[0..8], .little);
    }

    fn element(cursor: *Cursor) E {
        const bytes = cursor.take(16);
        assert(bytes.len == 16);
        return E.from_bytes(bytes[0..16]);
    }

    fn done(cursor: *const Cursor) bool {
        assert(cursor.at <= cursor.bytes.len);
        return cursor.at == cursor.bytes.len;
    }
};

/// `execution.bin`, which a run's outcome also starts with: the sizes and the reads.
fn expect_execution(cursor: *Cursor, execution: *const vm.Execution) !void {
    assert(execution.mem_used <= execution.mem.len());
    assert(execution.mem.len() <= @as(u64, 1) << @intCast(limits.cells_log));
    try std.testing.expectEqual(cursor.word64(), execution.cycles);
    try std.testing.expectEqual(cursor.word64(), execution.mem_used);
    try std.testing.expectEqual(cursor.word64(), execution.mem.len());
    for (execution.rows()) |count| try std.testing.expectEqual(cursor.word64(), count);
    const reads = cursor.word64();
    try std.testing.expectEqual(reads, execution.unconstrained_reads_count);
    for (0..@intCast(reads)) |index| {
        const cell = cursor.word32();
        if (index >= execution.unconstrained_reads.len) continue;
        try std.testing.expectEqual(cell, execution.unconstrained_reads[index]);
    }
}

fn memory_digest(gpa: std.mem.Allocator, memory: *const vm.Memory) !keccak.Digest {
    assert(std.math.isPowerOfTwo(memory.len()));
    assert(memory.len() <= @as(u64, 1) << @intCast(limits.cells_log));
    const image = try gpa.alloc(u8, @intCast(16 * memory.len()));
    defer gpa.free(image);
    for (0..@intCast(memory.len())) |index| {
        image[16 * index ..][0..16].* = memory.word(index).to_bytes();
    }
    return keccak.keccak256(image);
}

fn words_digest(words: []const K) keccak.Digest {
    assert(words.len > 0);
    assert(words.len <= stack_words_max);
    return keccak.keccak256(std.mem.sliceAsBytes(words));
}

/// A case of the fixtures or the corpus, and the program it runs: `chain1000-rate3` runs
/// `chain1000`.
const Case = struct {
    set: []const u8,
    name: []const u8,

    fn program(case: *const Case) []const u8 {
        const suffix = std.mem.lastIndexOf(u8, case.name, "-rate").?;
        assert(suffix > 0);
        assert(suffix + "-rate".len < case.name.len);
        return case.name[0..suffix];
    }
};

const programs_path = "generated/vm/programs";

/// Everything about one case but its witness: the program's encoding, the run, the image, the
/// sizes the proof announces, and the layout. The nanoseconds the run took.
fn check_case(harness: *Harness, case: *const Case, target: struct {
    execution: *vm.Execution,
    layout: *vm.Layout,
}) !u64 {
    assert(case.set.len > 0);
    assert(case.name.len > 0);
    const gpa = harness.gpa;
    var loaded: Loaded = undefined;
    var buffer: [256]u8 = undefined;
    const directory = try std.fmt.bufPrint(&buffer, programs_path ++ "/{s}", .{case.program()});
    try harness.load(&loaded, directory);
    const public_input = try harness.read("generated/{s}/{s}/public_input.bin", case.*);
    defer gpa.free(public_input);
    try std.testing.expectEqualSlices(u8, public_input, &loaded.public_input_bytes);
    try check_bytecode(harness, case, &loaded.compiled);

    const execution = target.execution;
    const io = std.testing.io;
    const start = std.Io.Clock.awake.now(io);
    harness.run(&loaded, execution) catch {
        std.debug.print("vm: faults at pc {d}: {any}\n", .{ execution.fault.pc, execution.fault });
        return error.TestUnexpectedResult;
    };
    const elapsed = start.durationTo(std.Io.Clock.awake.now(io));
    assert(elapsed.nanoseconds >= 0);
    const execution_bytes = try harness.read("{s}/execution.bin", .{directory});
    defer gpa.free(execution_bytes);
    var cursor: Cursor = .{ .bytes = execution_bytes };
    try expect_execution(&cursor, execution);
    try std.testing.expect(cursor.done());

    // The final image is the case's, byte for byte.
    const image = try harness.read("generated/{s}/{s}/memory.bin", case.*);
    defer gpa.free(image);
    try std.testing.expectEqual(16 * execution.mem.len(), image.len);
    for (0..@intCast(execution.mem.len())) |index| {
        const expected = E.from_bytes(image[16 * index ..][0..16]);
        if (expected.equal(execution.mem.word(index))) continue;
        std.debug.print("vm: cell {d} differs\n", .{index});
        return error.TestUnexpectedResult;
    }
    try check_announced(harness, case, execution);
    try check_layout(harness, directory, .{ .execution = execution, .layout = target.layout });
    return @intCast(elapsed.nanoseconds);
}

/// The stacked bytecode `Program` encodes is the case's, and so is its Fiat-Shamir IV.
fn check_bytecode(
    harness: *Harness,
    case: *const Case,
    compiled: *const isa.CompiledProgram,
) !void {
    assert(compiled.prog.len > 0);
    assert(case.name.len > 0);
    var program: isa.Program = undefined;
    try program.init(.{
        .compiled = compiled,
        .tables = harness.tables,
        .stacked_bytecode = harness.stacked,
        .bytecode_storage = harness.bytecode_storage,
    });
    const bytes = try harness.read("generated/{s}/{s}/bytecode.bin", case.*);
    defer harness.gpa.free(bytes);
    try std.testing.expectEqualSlices(u8, bytes, std.mem.sliceAsBytes(program.stacked_bytecode));
    const words = harness.reference_words[0 .. bytes.len / 8];
    @memcpy(std.mem.sliceAsBytes(words), bytes);
    var reference: Bytecode = undefined;
    try reference.init(harness.reference_bytecode_storage, words);
    try std.testing.expect(reference.fiat_shamir_iv.equal(&program.bytecode.fiat_shamir_iv));
}

/// `trace.txt`, and the sizes the proof announces: `log_mem`, the six row counts, the rate.
fn check_announced(harness: *Harness, case: *const Case, execution: *const vm.Execution) !void {
    assert(case.name.len > 0);
    assert(execution.cycles > 0);
    const gpa = harness.gpa;
    const log_mem = std.math.log2_int(u64, execution.mem.len());
    const trace = try harness.read("generated/{s}/{s}/trace.txt", case.*);
    defer gpa.free(trace);
    var fields = std.mem.tokenizeAny(u8, trace, " \n");
    try std.testing.expectEqual(log_mem, try std.fmt.parseInt(u32, fields.next().?, 10));
    try std.testing.expectEqual(execution.cycles, try std.fmt.parseInt(u64, fields.next().?, 10));
    const rate = try std.fmt.parseInt(u64, fields.next().?, 10);
    const wire = try harness.read("generated/{s}/{s}/proof.wire", case.*);
    defer gpa.free(wire);
    // The wire's stream is its length, then its scalars.
    var cursor: Cursor = .{ .bytes = wire };
    try std.testing.expect(cursor.word32() >= 8);
    try std.testing.expect(cursor.element().equal(.{ .c0 = log_mem, .c1 = 0 }));
    for (execution.rows()) |count| {
        try std.testing.expect(cursor.element().equal(.{ .c0 = count, .c1 = 0 }));
    }
    try std.testing.expect(cursor.element().equal(.{ .c0 = rate, .c1 = 0 }));
}

/// `layout.bin`: the run's layout, and the kappa sources of its bytecode.
fn check_layout(harness: *Harness, directory: []const u8, run: struct {
    execution: *const vm.Execution,
    layout: *vm.Layout,
}) !void {
    assert(directory.len > 0);
    assert(run.execution.cycles > 0);
    const bytes = try harness.read("{s}/layout.bin", .{directory});
    defer harness.gpa.free(bytes);
    var cursor: Cursor = .{ .bytes = bytes };
    const log_bytecode = cursor.word32();
    const log_mem = cursor.word32();
    const execution = run.execution;
    const bytecode_count = execution.trace.bytecode_count.len;
    try std.testing.expectEqual(std.math.log2_int(u64, bytecode_count), log_bytecode);
    try std.testing.expectEqual(std.math.log2_int(u64, execution.mem.len()), log_mem);
    const layout = run.layout;
    vm.layout_of(layout, .{
        .log_bytecode = log_bytecode,
        .log_mem = log_mem,
        .rows = execution.rows(),
    });
    for (layout.rows) |count| try std.testing.expectEqual(cursor.word64(), count);
    for (layout.taus) |tau| try std.testing.expectEqual(cursor.word32(), tau);
    try std.testing.expectEqual(cursor.word32(), layout.shape.mu);
    try std.testing.expectEqual(cursor.word32(), layout.shape.n_lanes);
    try std.testing.expectEqual(cursor.word64(), layout.shape.committed_len());
    try std.testing.expectEqual(cursor.word64(), layout.committed_size());
    try std.testing.expectEqual(cursor.word32(), vm.layout.columns_count);
    for (&layout.placements) |*placement| {
        try std.testing.expectEqual(cursor.word32(), placement.n_vars);
        try std.testing.expectEqual(cursor.word64(), placement.offset);
    }
    const none: vm.layout.KappaSource = .{ .source = std.math.maxInt(u32), .adjustment = 0 };
    for (vm.layout.col_kappa_sources(log_bytecode)) |source| {
        const expected: vm.layout.KappaSource = .{
            .source = cursor.word32(),
            .adjustment = cursor.word32(),
        };
        try std.testing.expectEqual(expected, source orelse none);
    }
    var blocks: [vm.layout.blocks_max]vm.layout.KappaSource = undefined;
    vm.layout.block_kappa_sources(log_bytecode, &blocks);
    try std.testing.expectEqual(cursor.word32(), blocks.len);
    for (blocks) |block| {
        try std.testing.expectEqual(cursor.word32(), block.source);
        try std.testing.expectEqual(cursor.word32(), block.adjustment);
    }
    try std.testing.expect(cursor.done());
}

/// The witness at one worker and at several: the same bytes, and upstream's digests.
fn check_witness(harness: *Harness, case: *const Case, run: struct {
    execution: *const vm.Execution,
    layout: *const vm.Layout,
    pools: *const [2]*Pool,
    arena: *Arena,
}) !void {
    assert(run.pools[0].worker_count == 1);
    assert(run.pools[1].worker_count > 1);
    const gpa = harness.gpa;
    var loaded: Loaded = undefined;
    var buffer: [256]u8 = undefined;
    const directory = try std.fmt.bufPrint(&buffer, programs_path ++ "/{s}", .{case.program()});
    try harness.load(&loaded, directory);
    const layout = run.layout;
    const steps = @as(u64, 1) << @intCast(layout.taus[vm.layout.tables_count - 1]);
    const first = try gpa.alloc(K, @intCast(layout.shape.committed_len()));
    defer gpa.free(first);
    for (run.pools, 0..) |pool, pass| {
        const mark = run.arena.mark();
        defer run.arena.release(mark);
        const q = run.arena.push(K, layout.shape.committed_len());
        const virt = run.arena.push(K, vm.keccak.state_lanes * steps);
        var built: vm.Witness = undefined;
        vm.build(&built, &.{
            .program = &loaded.compiled,
            .execution = run.execution,
            .layout = layout,
            .pool = pool,
            .arena = run.arena,
            .q = q,
            .virt = virt,
        });
        if (pass > 0) {
            const q_bytes = std.mem.sliceAsBytes(q);
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(first), q_bytes);
            continue;
        }
        @memcpy(first, q);
        try check_digests(harness, directory, &built);
    }
}

/// `digests.bin`, and `stack.bin` when it was written.
fn check_digests(harness: *Harness, directory: []const u8, built: *const vm.Witness) !void {
    assert(built.q.len == built.layout.shape.committed_len());
    assert(built.virt.len > 0);
    const digests = try harness.read("{s}/digests.bin", .{directory});
    defer harness.gpa.free(digests);
    var cursor: Cursor = .{ .bytes = digests };
    try std.testing.expectEqual(cursor.word64(), built.q.len);
    try std.testing.expectEqualSlices(u8, cursor.take(32), &words_digest(built.q).bytes);
    try std.testing.expectEqual(cursor.word64(), built.virt.len);
    try std.testing.expectEqualSlices(u8, cursor.take(32), &words_digest(built.virt).bytes);
    try std.testing.expectEqual(cursor.word32(), vm.layout.columns_count);
    var columns: [vm.layout.columns_count][]const K = undefined;
    built.columns(&columns);
    for (columns, 0..) |column, index| {
        if (std.mem.eql(u8, cursor.take(32), &words_digest(column).bytes)) continue;
        std.debug.print("vm: column {d} differs\n", .{index});
        return error.TestUnexpectedResult;
    }
    try std.testing.expect(cursor.done());
    const stack = harness.read("{s}/stack.bin", .{directory}) catch |err| switch (err) {
        error.FileNotFound => return,
        else => return err,
    };
    defer harness.gpa.free(stack);
    try std.testing.expectEqualSlices(u8, stack, std.mem.sliceAsBytes(built.q));
}

test "vm: the 88 cases run, lay out and build their witness as upstream's prover does" {
    const harness = try Harness.init(std.testing.allocator);
    defer harness.deinit();
    var one: Pool = undefined;
    try one.init(.{ .worker_count = 1 });
    defer one.deinit();
    var several: Pool = undefined;
    try several.init(.{ .worker_count = workers_several });
    defer several.deinit();
    var arena: Arena = undefined;
    try arena.init(.{ .bytes = arena_bytes });
    defer arena.deinit();

    var cases: u32 = 0;
    var witnesses: u32 = 0;
    var longest: struct { cycles: u64 = 0, nanoseconds: u64 = 0 } = .{};
    var program_last: [name_bytes_max]u8 = undefined;
    var program_last_length: u64 = 0;
    const sets = [_][]const u8{ "fixtures", "corpus" };
    for (sets, [_]u32{ fixtures_count, corpus_count }) |set, expected| {
        var path_buffer: [64]u8 = undefined;
        const path = try std.fmt.bufPrint(&path_buffer, "generated/{s}", .{set});
        const count = try harness.directories(path);
        try std.testing.expectEqual(expected, count);
        for (0..count) |index| {
            const case: Case = .{ .set = set, .name = harness.name(index) };
            errdefer std.debug.print("vm: {s}/{s} failed\n", .{ case.set, case.name });
            var execution: vm.Execution = undefined;
            var layout: vm.Layout = undefined;
            const nanoseconds = try check_case(harness, &case, .{
                .execution = &execution,
                .layout = &layout,
            });
            if (execution.cycles > longest.cycles) {
                longest = .{ .cycles = execution.cycles, .nanoseconds = nanoseconds };
            }
            cases += 1;
            // The rate changes neither the run nor the witness: in Debug, a program's witness is
            // built at its first case only.
            const program = case.program();
            const repeated = std.mem.eql(u8, program, program_last[0..program_last_length]);
            @memcpy(program_last[0..program.len], program);
            program_last_length = program.len;
            if (builtin.mode == .debug and repeated) continue;
            try check_witness(harness, &case, .{
                .execution = &execution,
                .layout = &layout,
                .pools = &.{ &one, &several },
                .arena = &arena,
            });
            witnesses += 1;
        }
    }
    try std.testing.expectEqual(fixtures_count + corpus_count, cases);
    std.debug.print("vm: {d} cases run as upstream's, {d} witnesses built at 1 and {d} " ++
        "workers; the longest run, {d} cycles, took {d} us\n", .{
        cases, witnesses, workers_several, longest.cycles, longest.nanoseconds / 1000,
    });
}

/// The kind of a fault as `outcome.bin` numbers it: upstream's order, and ours last.
fn fault_kind(fault: *const vm.Fault) u32 {
    const kind: u32 = @backingInt(std.meta.activeTag(fault.*));
    assert(kind <= 9);
    assert((kind == 9) == (fault.* == .limit));
    return kind;
}

/// A fault's record in `outcome.bin`: the pc, the kind, then every kind's fields.
fn expect_fault(cursor: *Cursor, error_found: *const vm.ExecError) !void {
    assert(cursor.at == 4);
    assert(error_found.pc < @as(u64, 1) << @intCast(limits.bytecode_log));
    try std.testing.expectEqual(cursor.word32(), error_found.pc);
    try std.testing.expectEqual(cursor.word32(), fault_kind(&error_found.fault));
    const cell = cursor.word32();
    const had = cursor.element();
    const new = cursor.element();
    const value = cursor.element();
    const word = cursor.word64();
    const fp = cursor.word32();
    const text = cursor.take(cursor.word32());
    var buffer: [2 * isa.dump.name_bytes_max]u8 = undefined;
    switch (error_found.fault) {
        .conflict => |conflict| {
            try std.testing.expectEqual(cell, conflict.cell);
            try std.testing.expect(had.equal(conflict.had));
            try std.testing.expect(new.equal(conflict.new));
            const hint = if (conflict.hint) |kind| isa.RHint.kind_name(kind) else "";
            try std.testing.expectEqualStrings(text, hint);
        },
        .wild_pointer => |wild| try std.testing.expect(value.equal(wild.value)),
        .not_in_k => |not_in_k| {
            try std.testing.expectEqualStrings(text, not_in_k.what.text());
            try std.testing.expect(value.equal(not_in_k.value));
        },
        .not_a_g_power => |not_a_g_power| {
            try std.testing.expectEqualStrings(text, not_a_g_power.what.text());
            try std.testing.expectEqual(word, not_a_g_power.value.word);
        },
        .witness => |*witness| {
            try std.testing.expectEqualStrings(text, witness.message(&buffer));
        },
        .halt_outside_main => |halt| try std.testing.expectEqual(fp, halt.fp),
        .back_solve_through_zero, .out_of_memory, .step_limit => {},
        // The storage is not upstream's to outgrow.
        .limit => return error.TestUnexpectedResult,
    }
}

/// The known answers upstream's tests assert about some of the runs, beside their outcome.
fn expect_known_answers(name: []const u8, execution: *const vm.Execution) !void {
    assert(name.len > 0);
    assert(execution.mem.len() >= 2);
    const eql = std.mem.eql;
    const memory = &execution.mem;
    if (eql(u8, name, "halts-in-the-final-state")) {
        // Three SETs and both JUMPs, the last slot's included.
        try std.testing.expectEqual(5, execution.cycles);
        try std.testing.expectEqual([6]u64{ 0, 0, 3, 0, 2, 0 }, execution.rows());
    } else if (eql(u8, name, "mul-128bit-word")) {
        const x: E = .{ .c0 = 0x0123_4567_89ab_cdef, .c1 = 0xfeed_face_dead_beef };
        const y: E = .{ .c0 = 0x9999_aaaa_bbbb_cccc, .c1 = 0x1357_9bdf_2468_ace0 };
        try std.testing.expect(memory.word(4).equal(x.multiply(y)));
    } else if (eql(u8, name, "keccak-writes-only-requested-cells")) {
        var input: [isa.state_cells]E = undefined;
        for (&input, 0..) |*cell, c| cell.* = memory.word(if (c < 4) 2 + c % 2 else c);
        var state = vm.keccak.state_of_cells(false, &input);
        keccak.keccak_f(&state);
        const output = vm.keccak.cells_of_state(&state, false);
        try std.testing.expect(memory.word(13).equal(output[0]));
        try std.testing.expect(memory.word(26).equal(output[0]));
        try std.testing.expect(memory.word(27).equal(output[1]));
        // A cell not requested is not written.
        for (14..26) |c| try std.testing.expect(memory.word(c).equal(E.zero));
        for (28..39) |c| try std.testing.expect(memory.word(c).equal(E.zero));
    } else if (eql(u8, name, "pack64x2")) {
        const rows = execution.rows();
        try std.testing.expectEqual([3]u64{ 1, 2, 2 }, [3]u64{ rows[0], rows[1], rows[4] });
    } else if (std.mem.startsWith(u8, name, "range-check-complement-")) {
        // With `x = g^0`, a bound `k` touches `g^(k - 1)`: `2^16` cells at `k = 2^16`, and
        // `2^17` one past it.
        const log_mem: u6 = if (std.mem.endsWith(u8, name, "65536")) 16 else 17;
        try std.testing.expectEqual(@as(u64, 1) << log_mem, memory.len());
    } else if (eql(u8, name, "range-check-hinted-g-power")) {
        try std.testing.expectEqual(1 << 13, memory.len());
    }
    if (std.mem.startsWith(u8, name, "inline")) {
        try std.testing.expectEqual(0, execution.unconstrained_reads_count);
    }
}

/// The runs whose sizes upstream's tests compare: an inlined call against its body in place.
const paired = [_][]const u8{
    "constant-arguments-call",
    "constant-arguments-in-place",
    "inline-returns-call",
    "inline-returns-in-place",
};

const RunSizes = struct { mem_used: u64, rows: [6]u64 };

/// One run of `runs/`, against its outcome. Whether it faulted.
fn check_run(harness: *Harness, name: []const u8, sizes: *[paired.len]RunSizes) !bool {
    assert(name.len > 0);
    assert(sizes.len == paired.len);
    const gpa = harness.gpa;
    var buffer: [256]u8 = undefined;
    const directory = try std.fmt.bufPrint(&buffer, "generated/vm/runs/{s}", .{name});
    var loaded: Loaded = undefined;
    try harness.load(&loaded, directory);
    const outcome = try harness.read("{s}/outcome.bin", .{directory});
    defer gpa.free(outcome);
    var cursor: Cursor = .{ .bytes = outcome };
    var execution: vm.Execution = undefined;
    const faulted = if (harness.run(&loaded, &execution)) |_| false else |_| true;
    try std.testing.expectEqual(cursor.word32(), @intFromBool(faulted));
    if (faulted) {
        try expect_fault(&cursor, &execution.fault);
    } else {
        try expect_execution(&cursor, &execution);
        const digest = try memory_digest(gpa, &execution.mem);
        try std.testing.expectEqualSlices(u8, cursor.take(32), &digest.bytes);
        try expect_known_answers(name, &execution);
        for (paired, sizes) |pair_name, *size| {
            if (!std.mem.eql(u8, name, pair_name)) continue;
            size.* = .{ .mem_used = execution.mem_used, .rows = execution.rows() };
        }
    }
    try std.testing.expect(cursor.done());
    return faulted;
}

test "vm: the runs end as upstream's interpreter's do, in a run or in the same fault" {
    const harness = try Harness.init(std.testing.allocator);
    defer harness.deinit();
    const count = try harness.directories("generated/vm/runs");
    try std.testing.expectEqual(runs_count, count);
    var faults: u32 = 0;
    var sizes: [paired.len]RunSizes = undefined;
    for (0..count) |index| {
        const name = harness.name(index);
        errdefer std.debug.print("vm: runs/{s} failed\n", .{name});
        if (try check_run(harness, name, &sizes)) faults += 1;
    }
    // An inlined call takes no more cells or rows than its body written in place.
    for ([2][2]u32{ .{ 0, 1 }, .{ 2, 3 } }) |pair| {
        try std.testing.expectEqual(sizes[pair[0]].mem_used, sizes[pair[1]].mem_used);
        try std.testing.expectEqual(sizes[pair[0]].rows, sizes[pair[1]].rows);
    }
    std.debug.print("vm: {d} runs end as upstream's, {d} of them in a fault\n", .{ count, faults });
}

/// The run of the program `vectors/generated/vm/programs/<program>` under `run_limits`, which
/// has to fault.
fn run_limited(
    harness: *Harness,
    program: []const u8,
    run_limits: *const vm.Limits,
) !vm.ExecError {
    assert(program.len > 0);
    assert(run_limits.cells_log <= limits.cells_log);
    const gpa = harness.gpa;
    var loaded: Loaded = undefined;
    var buffer: [256]u8 = undefined;
    const directory = try std.fmt.bufPrint(&buffer, programs_path ++ "/{s}", .{program});
    try harness.load(&loaded, directory);
    const memory = try gpa.alignedAlloc(u8, .@"64", vm.Storage.bytes(run_limits));
    defer gpa.free(memory);
    var storage: vm.Storage = undefined;
    storage.init(memory, run_limits);
    var execution: vm.Execution = undefined;
    try std.testing.expectError(error.Fault, vm.execute(&execution, &.{
        .program = &loaded.compiled,
        .witness = loaded.witness,
        .public_input = loaded.public_input,
        .storage = &storage,
        .gpow = &harness.gpow,
    }));
    return execution.fault;
}

test "vm: a run past its storage fails with the limit it outgrew" {
    const harness = try Harness.init(std.testing.allocator);
    defer harness.deinit();
    const Limit = vm.execute_file.Limit;
    const cases = [_]struct { program: []const u8, limit: Limit, limits: vm.Limits }{
        .{ .program = "chain1000", .limit = .cells, .limits = limits_with(.{ .cells_log = 12 }) },
        .{ .program = "chain1000", .limit = .steps, .limits = limits_with(.{ .steps = 1000 }) },
        .{ .program = "chain1000", .limit = .rows, .limits = limits_with(.{ .mul_rows = 100 }) },
        .{ .program = "hint", .limit = .streams, .limits = limits_with(.{ .streams = 0 }) },
    };
    for (cases) |case| {
        const fault = try run_limited(harness, case.program, &case.limits);
        try std.testing.expectEqual(vm.Fault{ .limit = case.limit }, fault.fault);
    }
}

fn limits_with(changes: struct {
    cells_log: ?u32 = null,
    steps: ?u64 = null,
    mul_rows: ?u64 = null,
    streams: ?u32 = null,
}) vm.Limits {
    var result = vm.Limits.tests;
    if (changes.cells_log) |cells_log| result.cells_log = cells_log;
    if (changes.steps) |steps| result.steps = steps;
    if (changes.mul_rows) |rows| result.rows[1] = rows;
    if (changes.streams) |streams| result.streams = streams;
    assert(result.cells_log <= vm.Limits.tests.cells_log);
    assert(result.steps <= vm.Limits.tests.steps);
    return result;
}
