//! `prove` against upstream's proofs: the 88 cases of `vectors/generated/fixtures` and
//! `vectors/generated/corpus`, each a proof upstream's stable prover made. The programs, witness
//! streams and public inputs behind them are in `vectors/generated/vm/programs`, and a case's rate
//! is the last field of its `trace.txt`. Every proof here is upstream's byte for byte, at one
//! worker and at several, and the verifier accepts it.
//!
//! Upstream: `formal/lean_vm/scripts/export-rust.sh` for the cases.

const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const vectors = @import("../testing/vectors.zig");
const verifier = @import("../verifier/verifier.zig");
const isa = @import("../isa/isa.zig");
const vm = @import("../vm/vm.zig");
const pcs = @import("../pcs/pcs.zig");
const Pool = @import("../parallel/pool.zig");
const Arena = @import("../memory/arena.zig");
const prove_file = @import("prove.zig");
const prover_pcs = @import("pcs.zig");
const leaf = @import("leaf.zig");
const constraints = @import("constraints.zig");
const assert = stdx.assert;
const E = field.E;
const Bytecode = verifier.Bytecode;

const fixtures_count = 12;
const corpus_count = 76;
const directories_max = 128;
const name_bytes_max = 96;
const limits = &vm.Limits.tests;
/// Every case's proof fits, `chain5000`'s at rate 4 the largest.
const arena_bytes_max = 3 << 30;
/// Workers of the proofs compared with the one-worker proof.
const workers_several = 8;
/// The largest case, whose stages the test reports.
const largest_case = "chain5000-rate4";
/// The cases Debug proves: scalar field arithmetic is slow there, so the smallest stacks at the
/// cheapest rate. ReleaseSafe proves all 88.
const debug_cases = [_][]const u8{ "chain4-rate1", "hint-rate1", "scoping-rate1" };

/// Everything a test runs in, taken once, from an allocator arena the harness frees whole.
pub const Harness = struct {
    allocator: std.heap.ArenaAllocator,
    gpa: std.mem.Allocator,
    tables: *isa.GPowTables,
    program_storage: isa.dump.ProgramStorage,
    streams_storage: isa.dump.StreamsStorage,
    storage: vm.Storage,
    gpow: vm.GPow,
    stacked: []u64,
    bytecode_storage: []align(8) u8,
    stream: []u8,
    openings: *pcs.Openings,
    verifier_buffer: []align(@alignOf(verifier.Memory)) u8,
    verifier_memory: *verifier.Memory,
    encoded: []u8,
    names: [directories_max][name_bytes_max]u8,
    name_lengths: [directories_max]u8,

    pub fn init(gpa: std.mem.Allocator) !*Harness {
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
        harness.stream = try arena.alloc(u8, verifier.stream_bytes_max);
        harness.openings = try arena.create(pcs.Openings);
        const verifier_limits: verifier.Limits = .{ .bytecode_log_max = limits.bytecode_log };
        const memory_bytes = verifier.Memory.size(verifier_limits);
        harness.verifier_buffer = try arena.alignedAlloc(u8, .of(verifier.Memory), memory_bytes);
        harness.verifier_memory = verifier.Memory.init(harness.verifier_buffer, verifier_limits);
        harness.encoded = try arena.alloc(u8, 1 << 22);
        assert(harness.storage.cells.len == @as(u64, 1) << @intCast(limits.cells_log));
        assert(harness.stream.len == verifier.stream_bytes_max);
        return harness;
    }

    pub fn deinit(harness: *Harness) void {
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
        std.mem.sortUnstable(u32, harness.order(count), harness, Harness.name_less);
        assert(count <= directories_max);
        return count;
    }

    var order_buffer: [directories_max]u32 = undefined;

    fn order(harness: *Harness, count: u32) []u32 {
        assert(count <= directories_max);
        assert(harness.names.len == directories_max);
        for (order_buffer[0..count], 0..) |*slot, index| slot.* = @intCast(index);
        return order_buffer[0..count];
    }

    fn name(harness: *const Harness, index: u64) []const u8 {
        assert(index < directories_max);
        const slot = order_buffer[@intCast(index)];
        assert(harness.name_lengths[slot] > 0);
        return harness.names[slot][0..harness.name_lengths[slot]];
    }

    fn name_less(harness: *Harness, a: u32, b: u32) bool {
        assert(a < directories_max);
        assert(b < directories_max);
        assert(a != b);
        const name_a = harness.names[a][0..harness.name_lengths[a]];
        const name_b = harness.names[b][0..harness.name_lengths[b]];
        return std.mem.order(u8, name_a, name_b) == .lt;
    }

    pub fn read(harness: *Harness, comptime format: []const u8, arguments: anytype) ![]u8 {
        var path_buffer: [256]u8 = undefined;
        const path = try std.fmt.bufPrint(&path_buffer, format, arguments);
        assert(path.len > 0);
        assert(harness.stacked.len > 0);
        return vectors.read(harness.gpa, path);
    }

    /// The program, the streams and the public input of `vectors/<directory>`.
    pub fn load(harness: *Harness, target: *Loaded, directory: []const u8) !void {
        assert(harness.stacked.len > 0);
        assert(directory.len > 0);
        const gpa = harness.gpa;
        const program_bytes = try harness.read("{s}/program.bin", .{directory});
        defer gpa.free(program_bytes);
        try isa.dump.load_program(&target.compiled, &harness.program_storage, program_bytes);
        const stream_bytes = try harness.read("{s}/streams.bin", .{directory});
        defer gpa.free(stream_bytes);
        target.witness = try isa.dump.load_streams(&harness.streams_storage, stream_bytes);
        const public_input = try harness.read("{s}/public_input.bin", .{directory});
        defer gpa.free(public_input);
        try std.testing.expectEqual(48, public_input.len);
        target.public_input = .{
            E.from_bytes(public_input[0..24]),
            E.from_bytes(public_input[24..48]),
        };
        try target.program.init(.{
            .compiled = &target.compiled,
            .tables = harness.tables,
            .stacked_bytecode = harness.stacked,
            .bytecode_storage = harness.bytecode_storage,
        });
    }

    /// Prove a loaded program at a rate on a pool, into `proved`.
    pub fn prove(harness: *Harness, loaded: *const Loaded, run: struct {
        log_inv_rate: u32,
        pool: *Pool,
        arena: *Arena,
        proved: *prove_file.Proved,
        inspection: ?*prove_file.Inspection = null,
        low_memory: bool = false,
    }) !void {
        assert(run.arena.used == 0);
        assert(loaded.compiled.prog.len > 0);
        prove_file.prove(run.proved, &.{
            .program = &loaded.program,
            .witness = loaded.witness,
            .public_input = loaded.public_input,
            .log_inv_rate = run.log_inv_rate,
            .pool = run.pool,
            .arena = run.arena,
            .storage = &harness.storage,
            .gpow = &harness.gpow,
            .stream = harness.stream,
            .openings = harness.openings,
            .inspection = run.inspection,
            .low_memory = run.low_memory,
        }) catch |err| {
            std.debug.print("prover: {t}: {any}\n", .{ err, run.proved.failure });
            return err;
        };
    }

    /// The proof's bytes, which the verifier accepts.
    pub fn encode_and_verify(
        harness: *Harness,
        loaded: *const Loaded,
        proved: *const prove_file.Proved,
    ) ![]u8 {
        assert(proved.proof_len() <= harness.encoded.len);
        const bytes = proved.write_proof(harness.encoded);
        const memory = harness.verifier_memory;
        _ = try prove_file.verify(memory, &loaded.program, &loaded.public_input, bytes);
        assert(bytes.len == proved.proof_len());
        return bytes;
    }
};

pub const Loaded = struct {
    compiled: isa.CompiledProgram,
    witness: []const isa.Stream,
    public_input: [2]E,
    program: isa.Program,
};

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

/// The rate a case was proved at: the last field of its `trace.txt`.
fn case_rate(harness: *Harness, case: *const Case) !u32 {
    assert(case.set.len > 0);
    const trace = try harness.read("generated/{s}/{s}/trace.txt", case.*);
    defer harness.gpa.free(trace);
    var fields = std.mem.tokenizeAny(u8, trace, " \n");
    _ = fields.next().?;
    _ = fields.next().?;
    const rate = try std.fmt.parseInt(u32, fields.next().?, 10);
    assert(fields.next() == null);
    return rate;
}

fn report_proof_diff(
    case: *const Case,
    proved: *const prove_file.Proved,
    expected: []const u8,
    bytes: []const u8,
) !void {
    assert(expected.len > 0);
    assert(bytes.len > 0);
    if (std.mem.findDiff(u8, expected, bytes)) |offset| {
        const stream_len = proved.state.stream_len;
        if (offset < stream_len) {
            std.debug.print("prover: {s}/{s}: the stream differs at byte {d} of {d}\n", .{
                case.set, case.name, offset, stream_len,
            });
        } else {
            std.debug.print("prover: {s}/{s}: Merkle bytes differ at {d} of {d}\n", .{
                case.set, case.name, offset, expected.len,
            });
        }
    }
    try std.testing.expectEqualSlices(u8, expected, bytes);
}

const CaseResult = struct { nanoseconds: u64, peak: u64, bound: u64 };

/// One case, at one worker and at several: upstream's bytes each time, and the verifier
/// accepts them. Returns the one-worker proof's time and arena peak.
fn check_case(harness: *Harness, case: *const Case, run: struct {
    pools: *const [2]*Pool,
    arena: *Arena,
}) !CaseResult {
    assert(run.pools[0].worker_count == 1);
    assert(run.pools[1].worker_count > 1);
    const gpa = harness.gpa;
    var loaded: Loaded = undefined;
    var buffer: [256]u8 = undefined;
    const directory = try std.fmt.bufPrint(&buffer, "generated/vm/programs/{s}", .{case.program()});
    try harness.load(&loaded, directory);
    const rate = try case_rate(harness, case);
    const expected = try harness.read("generated/{s}/{s}/proof.bin", case.*);
    defer gpa.free(expected);
    var result: CaseResult = undefined;
    for (run.pools, 0..) |pool, pass| {
        const proved = try gpa.create(prove_file.Proved);
        defer gpa.destroy(proved);
        try harness.prove(&loaded, .{
            .log_inv_rate = rate,
            .pool = pool,
            .arena = run.arena,
            .proved = proved,
        });
        const bytes = try harness.encode_and_verify(&loaded, proved);
        try report_proof_diff(case, proved, expected, bytes);
        if (std.mem.eql(u8, case.name, largest_case)) report_stages(case, proved, pool);
        if (pass == 0) result = .{
            .nanoseconds = proved.times.total(),
            .peak = proved.arena_peak_bytes,
            .bound = proved.arena_bound_bytes,
        };
    }
    return result;
}

/// A proof's stages: each one's time and the most the arena held during it.
fn report_stages(case: *const Case, proved: *const prove_file.Proved, pool: *const Pool) void {
    assert(case.name.len > 0);
    assert(pool.worker_count >= 1);
    std.debug.print("prover: {s}/{s} at {d} workers: {d} us, arena peak {d} bytes " ++
        "of a bound of {d}\n", .{
        case.set,
        case.name,
        pool.worker_count,
        proof_microseconds(proved),
        proved.arena_peak_bytes,
        proved.arena_bound_bytes,
    });
    for (0..prove_file.stages_count) |index| {
        const stage: prove_file.Stage = @fromBackingInt(@intCast(index));
        std.debug.print("prover:   {s}: {d} us, arena peak {d} bytes\n", .{
            stage.name(),
            proved.times.nanoseconds[index] / std.time.ns_per_us,
            proved.arena_peaks[index],
        });
    }
}

fn proof_microseconds(proved: *const prove_file.Proved) u64 {
    assert(proved.stats.cycles > 0);
    const total = proved.times.total();
    assert(total >= proved.times.nanoseconds[0]);
    return total / std.time.ns_per_us;
}

test "prover: the 88 cases' proofs are upstream's byte for byte, at 1 and several workers" {
    const harness = try Harness.init(std.testing.allocator);
    defer harness.deinit();
    var one: Pool = undefined;
    try one.init(.{ .worker_count = 1 });
    defer one.deinit();
    var several: Pool = undefined;
    try several.init(.{ .worker_count = workers_several });
    defer several.deinit();
    var arena: Arena = undefined;
    try arena.init(.{ .bytes = arena_bytes_max });
    defer arena.deinit();

    var cases: u32 = 0;
    var proved: u32 = 0;
    var peak: struct { bytes: u64 = 0, bound: u64 = 0 } = .{};
    const sets = [_][]const u8{ "fixtures", "corpus" };
    for (sets, [_]u32{ fixtures_count, corpus_count }) |set, expected| {
        var path_buffer: [64]u8 = undefined;
        const path = try std.fmt.bufPrint(&path_buffer, "generated/{s}", .{set});
        const count = try harness.directories(path);
        try std.testing.expectEqual(expected, count);
        for (0..count) |index| {
            const case: Case = .{ .set = set, .name = harness.name(index) };
            cases += 1;
            if (builtin.mode == .debug and !debug_case(&case)) continue;
            errdefer std.debug.print("prover: {s}/{s} failed\n", .{ case.set, case.name });
            const result = try check_case(harness, &case, .{
                .pools = &.{ &one, &several },
                .arena = &arena,
            });
            if (result.peak > peak.bytes) peak = .{ .bytes = result.peak, .bound = result.bound };
            proved += 1;
        }
    }
    try std.testing.expectEqual(fixtures_count + corpus_count, cases);
    if (builtin.mode != .debug) try std.testing.expectEqual(cases, proved);
    std.debug.print("prover: {d} of {d} cases proved as upstream's at 1 and {d} workers; " ++
        "the largest arena peak {d} bytes, of a bound of {d}\n", .{
        proved, cases, workers_several, peak.bytes, peak.bound,
    });
}

fn debug_case(case: *const Case) bool {
    assert(case.name.len > 0);
    assert(case.set.len > 0);
    for (debug_cases) |name| {
        if (std.mem.eql(u8, name, case.name)) return true;
    }
    return false;
}

/// The programs of upstream's `cpu/mod.rs` tests that prove: `vectors/generated/prove/runs`.
const runs = [_][]const u8{
    "keccak-rows-hash-through-memory",
    "value-and-placed-rows",
    "halts-in-the-final-state",
};

test "prover: the hand-assembled programs prove as upstream's, with its stats, and verify" {
    // Upstream: `keccak_writes_only_requested_cells`, `keccak_permutes_in_both_layouts` and
    // `halts_in_the_final_state`, whose proofs verify, and whose bytes and stats are upstream's.
    const harness = try Harness.init(std.testing.allocator);
    defer harness.deinit();
    const gpa = harness.gpa;
    var pools: [2]Pool = undefined;
    try pools[0].init(.{ .worker_count = 1 });
    defer pools[0].deinit();
    try pools[1].init(.{ .worker_count = workers_several });
    defer pools[1].deinit();
    var arena: Arena = undefined;
    try arena.init(.{ .bytes = 1 << 28 });
    defer arena.deinit();
    for (runs) |name| {
        errdefer std.debug.print("prover: runs/{s} failed\n", .{name});
        var buffer: [256]u8 = undefined;
        const directory = try std.fmt.bufPrint(&buffer, "generated/prove/runs/{s}", .{name});
        var loaded: Loaded = undefined;
        try harness.load(&loaded, directory);
        const expected = try harness.read("{s}/proof.bin", .{directory});
        defer gpa.free(expected);
        const stats = try harness.read("{s}/stats.bin", .{directory});
        defer gpa.free(stats);
        for (&pools) |*pool| {
            const proved = try gpa.create(prove_file.Proved);
            defer gpa.destroy(proved);
            try harness.prove(&loaded, .{
                .log_inv_rate = prover_pcs.test_log_inv_rate,
                .pool = pool,
                .arena = &arena,
                .proved = proved,
            });
            const bytes = try harness.encode_and_verify(&loaded, proved);
            try std.testing.expectEqualSlices(u8, expected, bytes);
            try expect_stats(stats, &proved.stats);
        }
        // Check low-memory mode matches standard mode byte-for-byte.
        const low_proved = try gpa.create(prove_file.Proved);
        defer gpa.destroy(low_proved);
        try harness.prove(&loaded, .{
            .log_inv_rate = prover_pcs.test_log_inv_rate,
            .pool = &pools[1],
            .arena = &arena,
            .proved = low_proved,
            .low_memory = true,
        });
        const low_bytes = try harness.encode_and_verify(&loaded, low_proved);
        try std.testing.expectEqualSlices(u8, expected, low_bytes);
    }
}

/// `stats.bin`: the cycles, the six table heights, the committed words and the memory used.
fn expect_stats(bytes: []const u8, stats: *const isa.Stats) !void {
    assert(stats.cycles > 0);
    try std.testing.expectEqual(9 * 8, bytes.len);
    var words: [9]u64 = undefined;
    for (&words, 0..) |*word, index| {
        word.* = std.mem.readInt(u64, bytes[8 * index ..][0..8], .little);
    }
    try std.testing.expectEqual(words[0], stats.cycles);
    try std.testing.expectEqualSlices(u64, words[1..7], &stats.table_heights);
    try std.testing.expectEqual(words[7], stats.total_committed);
    try std.testing.expectEqual(words[8], stats.memory_used);
    assert(stats.rows_total() == stats.cycles);
}

/// The cases of `vectors/generated/prove/stages`, with their programs and rates.
const staged = [_]struct { case: []const u8, program: []const u8, rate: u32 }{
    .{ .case = "chain4-rate1", .program = "chain4", .rate = 1 },
    .{ .case = "chain16-rate2", .program = "chain16", .rate = 2 },
};

test "prover: the stages hand on upstream's points, claims and opening claims" {
    const harness = try Harness.init(std.testing.allocator);
    defer harness.deinit();
    const gpa = harness.gpa;
    var pool: Pool = undefined;
    try pool.init(.{ .worker_count = 2 });
    defer pool.deinit();
    var arena: Arena = undefined;
    try arena.init(.{ .bytes = 1 << 28 });
    defer arena.deinit();
    const inspection = try gpa.create(prove_file.Inspection);
    defer gpa.destroy(inspection);
    for (staged) |entry| {
        errdefer std.debug.print("prover: stages/{s} failed\n", .{entry.case});
        var buffer: [256]u8 = undefined;
        const format = "generated/vm/programs/{s}";
        const directory = try std.fmt.bufPrint(&buffer, format, .{entry.program});
        var loaded: Loaded = undefined;
        try harness.load(&loaded, directory);
        const proved = try gpa.create(prove_file.Proved);
        defer gpa.destroy(proved);
        try harness.prove(&loaded, .{
            .log_inv_rate = entry.rate,
            .pool = &pool,
            .arena = &arena,
            .proved = proved,
            .inspection = inspection,
        });
        const bytes = try harness.read("generated/prove/stages/{s}/stages.bin", .{entry.case});
        defer gpa.free(bytes);
        var cursor: Cursor = .{ .bytes = bytes };
        try expect_bus(&cursor, &inspection.bus);
        try expect_tables(&cursor, &inspection.tables);
        try expect_points(&cursor, inspection.keccak_instance[0..inspection.keccak_instance_count]);
        try std.testing.expect(cursor.element().equal(inspection.keccak_value));
        try std.testing.expectEqual(cursor.word32(), inspection.stack_claims_count);
        for (inspection.stack_claims[0..inspection.stack_claims_count]) |*claim| {
            try expect_claim(&cursor, claim);
        }
        try expect_ring(&cursor, &inspection.ring);
        try std.testing.expect(cursor.done());
    }
}

fn expect_bus(cursor: *Cursor, bus: *const leaf.BusProof) !void {
    assert(bus.claims_count <= leaf.claims_max);
    assert(bus.point_count > 0);
    try expect_points(cursor, bus.point_slice());
    try std.testing.expectEqual(cursor.word32(), bus.claims_count);
    for (bus.claims_slice()) |claim| {
        try std.testing.expectEqual(cursor.word32(), claim.column);
        try std.testing.expectEqual(cursor.word32(), claim.point.len);
        try std.testing.expect(cursor.element().equal(claim.value));
    }
}

fn expect_tables(cursor: *Cursor, tables: *const constraints.TableClaims) !void {
    assert(tables.chi_count > 0);
    assert(tables.chi_count <= tables.chi.len);
    try expect_points(cursor, tables.chi[0..tables.chi_count]);
    for (tables.taus, 0..) |tau, table| {
        try std.testing.expectEqual(cursor.word32(), tau);
        try expect_points(cursor, tables.values(@intCast(table)));
    }
}

fn expect_claim(cursor: *Cursor, claim: *const prove_file.Inspection.Claim) !void {
    assert(claim.point_count > 0);
    assert(claim.point_count <= claim.point.len);
    try std.testing.expectEqual(cursor.word64(), claim.offset);
    try expect_points(cursor, claim.point_slice());
    try std.testing.expect(cursor.element().equal(claim.value));
}

fn expect_ring(cursor: *Cursor, ring: *const prove_file.Inspection.RingClaim) !void {
    assert(ring.point_count > 0);
    assert(ring.point_count <= ring.point.len);
    try std.testing.expectEqual(cursor.word64(), ring.offset);
    try expect_points(cursor, ring.point_slice());
    for (ring.slices) |slice| try std.testing.expect(cursor.element().equal(slice));
}

/// A count, then that many elements.
fn expect_points(cursor: *Cursor, points: []const E) !void {
    assert(points.len <= 1 << 16);
    assert(cursor.at <= cursor.bytes.len);
    try std.testing.expectEqual(cursor.word32(), points.len);
    for (points) |point| try std.testing.expect(cursor.element().equal(point));
}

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
        assert(cursor.at + 4 <= cursor.bytes.len);
        const bytes = cursor.take(4);
        assert(bytes.len == 4);
        return std.mem.readInt(u32, bytes[0..4], .little);
    }

    fn word64(cursor: *Cursor) u64 {
        assert(cursor.at + 8 <= cursor.bytes.len);
        const bytes = cursor.take(8);
        assert(bytes.len == 8);
        return std.mem.readInt(u64, bytes[0..8], .little);
    }

    fn element(cursor: *Cursor) E {
        assert(cursor.at + @sizeOf(E) <= cursor.bytes.len);
        const bytes = cursor.take(@sizeOf(E));
        assert(bytes.len == @sizeOf(E));
        return E.from_bytes(bytes[0..@sizeOf(E)]);
    }

    fn done(cursor: *const Cursor) bool {
        assert(cursor.at <= cursor.bytes.len);
        assert(cursor.bytes.len > 0);
        return cursor.at == cursor.bytes.len;
    }
};

test "prover: prove refuses a bad rate, a faulting run, unconstrained reads and short memory" {
    const harness = try Harness.init(std.testing.allocator);
    defer harness.deinit();
    const gpa = harness.gpa;
    var pool: Pool = undefined;
    try pool.init(.{ .worker_count = 2 });
    defer pool.deinit();
    var arena: Arena = undefined;
    try arena.init(.{ .bytes = 1 << 28 });
    defer arena.deinit();
    const proved = try gpa.create(prove_file.Proved);
    defer gpa.destroy(proved);
    var loaded: Loaded = undefined;
    try harness.load(&loaded, "generated/prove/runs/halts-in-the-final-state");
    var options: prove_file.Options = .{
        .program = &loaded.program,
        .witness = loaded.witness,
        .public_input = loaded.public_input,
        .log_inv_rate = 5,
        .pool = &pool,
        .arena = &arena,
        .storage = &harness.storage,
        .gpow = &harness.gpow,
        .stream = harness.stream,
        .openings = harness.openings,
    };
    try std.testing.expectError(error.InvalidRate, prove_file.prove(proved, &options));
    try std.testing.expectEqual(5, proved.failure.invalid_rate);
    options.log_inv_rate = prover_pcs.test_log_inv_rate;
    options.stream = harness.stream[0..100];
    try std.testing.expectError(error.StreamTooSmall, prove_file.prove(proved, &options));
    options.stream = harness.stream;
    var small: Arena = undefined;
    try small.init(.{ .bytes = 1 << 21 });
    defer small.deinit();
    options.arena = &small;
    try std.testing.expectError(error.ArenaTooSmall, prove_file.prove(proved, &options));
    try std.testing.expect(proved.failure.arena_too_small.needed > small.memory.len);
    try std.testing.expectEqual(0, small.used);
    options.arena = &arena;
    try harness.load(&loaded, "generated/vm/runs/a-failed-assert");
    options.witness = loaded.witness;
    options.public_input = loaded.public_input;
    try std.testing.expectError(error.Execution, prove_file.prove(proved, &options));
    try std.testing.expect(proved.failure.execution.fault == .conflict);
    try harness.load(&loaded, "generated/vm/runs/unconstrained-reads");
    options.witness = loaded.witness;
    options.public_input = loaded.public_input;
    try std.testing.expectError(error.UnconstrainedReads, prove_file.prove(proved, &options));
    try std.testing.expect(proved.failure.unconstrained_reads.count > 0);
    try std.testing.expectEqual(0, arena.used);
}
