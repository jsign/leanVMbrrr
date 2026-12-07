//! Upstream's six benchmark workloads, loaded for the prover: the program, the
//! witness streams, the public input and the rate `oracle/src/bin/workloads.rs` recorded, the
//! statistics of upstream's run, and upstream's `proof.bin`. `bench/prove.zig` measures with it,
//! and `prover/workloads_test.zig` requires upstream's bytes with it.
//!
//! Every buffer a proof needs but the arena is taken once, by `init`, sized from
//! `vm.Limits.benchmarks` and the protocol's bounds, and `load` reuses them from one workload to
//! the next. The arena's size follows from the run's layout, which `arena_bytes` finds by running
//! the program once.
//!
//! Upstream: `bench/src/benchmark.rs`, `bench/src/fibonacci.rs`.

const std = @import("std");
const build_options = @import("build_options");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const field = @import("../field.zig");
const verifier = @import("../verifier/verifier.zig");
const isa = @import("../isa/isa.zig");
const vm = @import("../vm/vm.zig");
const pcs = @import("../pcs/pcs.zig");
const prove_file = @import("../prover/prove.zig");
const Pool = @import("../parallel/pool.zig");
const Arena = @import("../memory/arena.zig");
const assert = stdx.assert;
const E = field.E;
const K = field.K;
const Proved = prove_file.Proved;

pub const limits = &vm.Limits.benchmarks;

/// The benchmark workloads.
pub const Name = enum(u8) {
    xmss1300,
    sphincs500,
    blobs32,
    recursion2,
    recursion16,
    fibonacci2m,

    /// The directory under `vectors/generated/workloads` of the program it runs: the
    /// aggregation workloads all run the guest.
    fn program_directory(name: Name) []const u8 {
        assert(@backingInt(name) < names_count);
        const result = if (name == .fibonacci2m) "fibonacci2m" else "guest";
        assert(result.len > 0);
        return result;
    }
};

pub const names_count = @typeInfo(Name).@"enum".field_names.len;

/// No vector file is larger. GitHub rejects files over 100 MB.
const file_bytes_max = 100 * 1000 * 1000;
/// The streams' values and entries: `blobs32`'s, the largest, hold about 525,000 values.
const stream_values_max = 1 << 20;
const stream_entries_max = 1 << 20;
const stream_name_bytes_max = 1 << 14;
const program_name_bytes_max = 1 << 16;
/// `run.bin`: the rate, then the cycles, the six table heights, the committed words and the
/// memory used.
const run_bytes = 4 + 9 * 8;

/// The most a serialized proof takes: the longest stream and every phase's openings.
pub const encoded_bytes_max: u64 =
    @as(u64, verifier.stream_scalars_max) * @sizeOf(E) + pcs.Openings.bytes_max;

comptime {
    assert(names_count == 6);
    assert(encoded_bytes_max < 1 << 23);
}

/// A loaded workload and the memory it runs in.
pub const Workload = struct {
    name: Name,
    /// The PCS rate is `2^-log_inv_rate`, as upstream's run.
    log_inv_rate: u32,
    /// The statistics of upstream's run, from `run.bin`.
    stats: isa.Stats,
    /// Upstream's proof, `proof.bin`: `proof_buffer[0..proof_bytes]`.
    proof_bytes: u64,
    compiled: isa.CompiledProgram,
    witness: []const isa.Stream,
    public_input: [2]E,
    program: isa.Program,
    /// The instructions the compiler emitted, before its pad. Upstream: `code_len`.
    code_count: u64,

    tables: *isa.GPowTables,
    program_storage: isa.dump.ProgramStorage,
    streams_storage: isa.dump.StreamsStorage,
    storage: vm.Storage,
    gpow: vm.GPow,
    stacked: []u64,
    bytecode_storage: []align(8) u8,
    stream: []E,
    openings: *pcs.Openings,
    verifier_memory: *verifier.Memory,
    layout: *vm.Layout,
    proof_buffer: []u8,
    encoded: []u8,

    /// Takes every buffer, from an allocator the caller frees whole.
    pub fn init(target: *Workload, allocator: std.mem.Allocator) !void {
        const prog_max = @as(u64, 1) << @intCast(limits.bytecode_log);
        target.tables = try allocator.create(isa.GPowTables);
        target.tables.init();
        target.program_storage = .{
            .ops = try allocator.alloc(isa.Op, prog_max),
            .hints = try allocator.alloc(isa.RHint, prog_max),
            .hint_starts = try allocator.alloc(u32, prog_max + 1),
            .names = try allocator.alloc([]const u8, limits.names),
            .name_bytes = try allocator.alloc(u8, program_name_bytes_max),
            .arm_sizes = try allocator.alloc(u32, isa.dump.arm_sizes_max),
        };
        target.streams_storage = .{
            .streams = try allocator.alloc(isa.Stream, limits.streams),
            .entry_ends = try allocator.alloc(u32, stream_entries_max),
            .values = try allocator.alloc(E, stream_values_max),
            .name_bytes = try allocator.alloc(u8, stream_name_bytes_max),
        };
        const machine_bytes = vm.Storage.bytes(limits);
        target.storage.init(try allocator.alignedAlloc(u8, .@"64", machine_bytes), limits);
        const counts = vm.GPow.storage_counts(limits.powers_log);
        target.gpow.init(.{
            .pow = try allocator.alloc(u64, counts.pow),
            .slots = try allocator.alloc(u32, counts.slots),
        });
        const words = isa.Program.stacked_words(prog_max);
        target.stacked = try allocator.alloc(u64, words);
        const bytecode_bytes = verifier.Bytecode.storage_size(words);
        target.bytecode_storage = try allocator.alignedAlloc(u8, .@"8", bytecode_bytes);
        target.stream = try allocator.alloc(E, verifier.stream_scalars_max);
        target.openings = try allocator.create(pcs.Openings);
        const verifier_limits: verifier.Limits = .{ .bytecode_log_max = limits.bytecode_log };
        const memory_bytes = verifier.Memory.size(verifier_limits);
        const buffer = try allocator.alignedAlloc(u8, .of(verifier.Memory), memory_bytes);
        target.verifier_memory = verifier.Memory.init(buffer, verifier_limits);
        target.layout = try allocator.create(vm.Layout);
        target.proof_buffer = try allocator.alloc(u8, encoded_bytes_max);
        target.encoded = try allocator.alloc(u8, encoded_bytes_max);
        assert(target.storage.cells.len == @as(u64, 1) << @intCast(limits.cells_log));
        assert(target.stream.len == verifier.stream_scalars_max);
    }

    /// Loads a workload's files into the buffers. The files are read with `gpa` and freed
    /// before it returns.
    pub fn load(workload: *Workload, options: struct {
        gpa: std.mem.Allocator,
        io: std.Io,
        name: Name,
    }) !void {
        assert(workload.stream.len > 0);
        assert(workload.proof_buffer.len == encoded_bytes_max);
        const files: Files = .{ .gpa = options.gpa, .io = options.io, .name = options.name };
        workload.name = options.name;
        const program_bytes = try files.read("{s}/program.bin", options.name.program_directory());
        defer options.gpa.free(program_bytes);
        try isa.dump.load_program(&workload.compiled, &workload.program_storage, program_bytes);
        workload.code_count = code_count(workload.compiled.prog);
        const stream_bytes = try files.read("{s}/streams.bin", @tagName(options.name));
        defer options.gpa.free(stream_bytes);
        workload.witness = try isa.dump.load_streams(&workload.streams_storage, stream_bytes);
        const public_input = try files.read("{s}/public_input.bin", @tagName(options.name));
        defer options.gpa.free(public_input);
        if (public_input.len != 32) return error.WorkloadFile;
        workload.public_input = .{
            E.from_bytes(public_input[0..16]),
            E.from_bytes(public_input[16..32]),
        };
        try workload.load_run(&files);
        try workload.program.init(.{
            .compiled = &workload.compiled,
            .tables = workload.tables,
            .stacked_bytecode = workload.stacked,
            .bytecode_storage = workload.bytecode_storage,
        });
        assert(workload.code_count < workload.compiled.prog.len);
        assert(workload.proof_bytes <= workload.proof_buffer.len);
    }

    /// `run.bin` and `proof.bin`.
    fn load_run(workload: *Workload, files: *const Files) !void {
        const run = try files.read("{s}/run.bin", @tagName(files.name));
        defer files.gpa.free(run);
        if (run.len != run_bytes) return error.WorkloadFile;
        var words: [9]u64 = undefined;
        for (&words, 0..) |*word, index| {
            word.* = std.mem.readInt(u64, run[4 + 8 * index ..][0..8], .little);
        }
        workload.log_inv_rate = std.mem.readInt(u32, run[0..4], .little);
        if (workload.log_inv_rate < constants.log_inv_rate_min) return error.WorkloadFile;
        if (workload.log_inv_rate > constants.log_inv_rate_max) return error.WorkloadFile;
        workload.stats = .{
            .cycles = words[0],
            .table_heights = words[1..7].*,
            .total_committed = words[7],
            .memory_used = words[8],
        };
        const loaded = try files.read("{s}/proof.bin", @tagName(files.name));
        defer files.gpa.free(loaded);
        if (loaded.len > workload.proof_buffer.len) return error.WorkloadFile;
        @memcpy(workload.proof_buffer[0..loaded.len], loaded);
        workload.proof_bytes = loaded.len;
        assert(workload.proof_bytes > 0);
        assert(words.len == 9);
    }

    pub fn proof(workload: *const Workload) []const u8 {
        assert(workload.proof_bytes > 0);
        assert(workload.proof_bytes <= workload.proof_buffer.len);
        return workload.proof_buffer[0..@intCast(workload.proof_bytes)];
    }

    /// The arena a proof of this workload on `worker_count` workers takes, `arena_bytes` of its
    /// layout: the program runs once, as `prove` will run it, to find the layout.
    pub fn arena_bytes(workload: *Workload, worker_count: u32) !u64 {
        return workload.arena_bytes_for(.{ .worker_count = worker_count });
    }

    pub fn arena_bytes_for(
        workload: *Workload,
        options: struct { worker_count: u32, low_memory: bool = false },
    ) !u64 {
        assert(options.worker_count >= 1);
        assert(options.worker_count <= Pool.workers_max);
        var execution: vm.Execution = undefined;
        try vm.execute(&execution, &.{
            .program = &workload.compiled,
            .witness = workload.witness,
            .public_input = workload.public_input,
            .storage = &workload.storage,
            .gpow = &workload.gpow,
        });
        vm.layout_of(workload.layout, .{
            .log_bytecode = std.math.log2_int(u64, workload.compiled.prog.len),
            .log_mem = std.math.log2_int(u64, execution.mem.len()),
            .rows = execution.rows(),
        });
        const result = prove_file.arena_bytes(workload.layout, .{
            .log_inv_rate = workload.log_inv_rate,
            .worker_count = options.worker_count,
            .low_memory = options.low_memory,
        });
        assert(execution.cycles == workload.stats.cycles);
        assert(result > 0);
        return result;
    }

    /// Proves the workload into `proved`. A refusal names its cause on stderr.
    pub fn prove(workload: *Workload, run: struct {
        pool: *Pool,
        arena: *Arena,
        proved: *Proved,
        low_memory: bool = false,
    }) !void {
        assert(run.arena.used == 0);
        assert(workload.compiled.prog.len > 0);
        prove_file.prove(run.proved, &.{
            .program = &workload.program,
            .witness = workload.witness,
            .public_input = workload.public_input,
            .log_inv_rate = workload.log_inv_rate,
            .pool = run.pool,
            .arena = run.arena,
            .storage = &workload.storage,
            .gpow = &workload.gpow,
            .stream = workload.stream,
            .openings = workload.openings,
            .low_memory = run.low_memory,
        }) catch |err| {
            std.debug.print("{t}: {t}: {any}\n", .{ workload.name, err, run.proved.failure });
            return err;
        };
        assert(run.arena.used == 0);
    }

    /// The proof's bytes, which must be upstream's `proof.bin`, with the statistics of
    /// upstream's run. A difference names the first scalar of the stream that differs.
    pub fn check(workload: *Workload, proved: *const Proved) !void {
        assert(proved.proof_len() <= workload.encoded.len);
        const bytes = proved.write_proof(workload.encoded);
        const expected = workload.proof();
        if (!std.meta.eql(proved.stats, workload.stats)) {
            std.debug.print("{t}: the run's statistics differ from upstream's\n", .{workload.name});
            return error.ProofDiffers;
        }
        if (std.mem.findDiff(u8, expected, bytes)) |offset| {
            const scalars = proved.state.stream_count;
            const index = offset / @sizeOf(E);
            if (index < scalars) {
                std.debug.print("{t}: the stream differs at scalar {d} of {d}\n", .{
                    workload.name, index, scalars,
                });
            } else {
                std.debug.print("{t}: the Merkle openings differ at byte {d} of {d}\n", .{
                    workload.name, offset, expected.len,
                });
            }
            return error.ProofDiffers;
        }
        assert(bytes.len == expected.len);
    }

    /// The verifier's verdict on the proof, upstream's `verify_execution`.
    pub fn verify(workload: *Workload, proved: *const Proved) !void {
        assert(proved.proof_len() <= workload.encoded.len);
        const bytes = proved.write_proof(workload.encoded);
        const memory = workload.verifier_memory;
        _ = try prove_file.verify(memory, &workload.program, &workload.public_input, bytes);
        assert(memory.limits.bytecode_log_max == limits.bytecode_log);
    }
};

/// The files of one workload, under `vectors/generated/workloads`.
const Files = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    name: Name,

    fn read(files: *const Files, comptime format: []const u8, directory: []const u8) ![]u8 {
        assert(directory.len > 0);
        var path_buffer: [128]u8 = undefined;
        const path = try std.fmt.bufPrint(&path_buffer, "{s}/generated/workloads/" ++ format, .{
            build_options.vectors_path, directory,
        });
        assert(path.len > 0);
        return std.Io.Dir.cwd().readFileAlloc(files.io, path, files.gpa, .limited(file_bytes_max));
    }
};

/// The instructions before the compiler's pad, which fills the bytecode to a power of two with
/// `SET 0, 0` and keeps the last slot for the halt sentinel: upstream's `code_len`, which sums
/// the functions' ranges that the dump leaves out.
fn code_count(prog: []const isa.Op) u64 {
    assert(std.math.isPowerOfTwo(prog.len));
    var count: u64 = prog.len;
    while (count > 0) : (count -= 1) {
        const op = prog[@intCast(count - 1)];
        if (op != .set) break;
        if (op.set.o != 0 or !op.set.k.equal(E.zero)) break;
    }
    assert(count < prog.len);
    return count;
}
