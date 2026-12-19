//! The in-process aggregation runtime behind the C ABI: compiles the embedded guest once, runs
//! one thread pool and prover arena, verifies aggregate proofs across threads, and rejects calls
//! from forked children.
//!
//! Process-lifetime singletons live in `boundary.process_allocator` so test leak tracking still
//! catches any handle or buffer leaked across the ABI.
//!
//! Upstream: `bindings/rust/src/aggregate.rs`, `crates/lean_vm/src/in_process.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const isa = @import("../isa/isa.zig");
const vm = @import("../vm/vm.zig");
const pcs = @import("../pcs/pcs.zig");
const verifier = @import("../verifier/verifier.zig");
const verifier_bytecode = @import("../verifier/bytecode.zig");
const prove_file = @import("../prover/prove.zig");
const Pool = @import("../parallel/pool.zig");
const topology = @import("../parallel/topology.zig");
const Arena = @import("../memory/arena.zig");
const aggregation = @import("../aggregation/aggregation.zig");
const guest_file = @import("../aggregation/guest.zig");
const unified_guest = @import("../aggregation/unified_guest.zig");
const placeholders = @import("../aggregation/placeholders.zig");
const zkdsl = @import("../zkdsl/zkdsl.zig");
const aggregate_mod = @import("aggregate.zig");
const boundary = @import("boundary.zig");
const errors = @import("errors.zig");
const assert = stdx.assert;
const linux = std.os.linux;
const Guest = guest_file.Guest;
const AggregateClaims = aggregation.AggregateClaims;
const AggregateProof = aggregation.AggregateProof;
const Error = boundary.Error;

const guest_source = @embedFile("guest_source");

pub const limits = &vm.Limits.workloads;
pub const witness_bytes_max: u64 = 1 << 30;
pub const log_inv_rate: u32 = 2;
pub const guest_bytes_max: u64 = 1 << 26;
pub const vm_proof_bytes_max: u64 = 1 << 23;
const max_recursions = aggregation.max_recursions;
const built: u32 = std.math.maxInt(u32);

comptime {
    assert(log_inv_rate >= verifier.constants.log_inv_rate_min);
    assert(log_inv_rate <= verifier.constants.log_inv_rate_max);
    assert(vm_proof_bytes_max >= verifier.stream_bytes_max);
}

const Prover = struct {
    guest: *const Guest,
    pool: Pool,
    arena: Arena,
    verifier_memory: *verifier.Memory,
    storage: vm.Storage,
    gpow: vm.GPow,
    stream: []u8,
    openings: *pcs.Openings,
    node: *aggregation.Aggregate,
    children: [max_recursions]aggregation.Child,
    child_proofs: [max_recursions]AggregateProof,
    vm_proof: []u8,
    proof_bytes: []u8,
};

var low_memory_flag: std.atomic.Value(bool) = .init(false);
var guest_owner: std.atomic.Value(u32) = .init(0);
var pool_owner: std.atomic.Value(u32) = .init(0);
var guest_mutex: std.Io.Mutex = .init;
var guest_ready: std.atomic.Value(bool) = .init(false);
var guest_ptr: *Guest = undefined;
var pool_mutex: std.Io.Mutex = .init;
var prover_mutex: std.Io.Mutex = .init;
var prover_ready: std.atomic.Value(bool) = .init(false);
var running_threads: u64 = 0;
var prover_ptr: *Prover = undefined;

fn current_pid() u32 {
    const pid = linux.getpid();
    assert(pid > 0);
    return @intCast(pid);
}

/// Fails if the process was forked after its parent started the prover.
/// Upstream: `unclaimed_or_ours`.
pub fn check_not_forked() error{Failed}!void {
    const owner = pool_owner.load(.acquire);
    const pid = current_pid();
    assert(pid < built);
    if (owner == 0 or owner == built or owner == pid) return;
    return errors.fail(.forked_after_setup);
}

fn claim(owner: *std.atomic.Value(u32)) error{Failed}!void {
    const pid = current_pid();
    assert(pid < built);
    if (owner.cmpxchgStrong(0, pid, .acq_rel, .acquire)) |other| {
        if (other != pid and other != built) return errors.fail(.forked_after_setup);
    }
}

fn available_parallelism() u64 {
    var allowed: linux.cpu_set_t = @splat(0);
    if (linux.sched_getaffinity(0, @sizeOf(linux.cpu_set_t), &allowed) != 0) return 1;
    var count: u64 = 0;
    for (allowed) |word| count += @popCount(word);
    assert(count <= topology.cpus_max);
    return if (count > 0) count else 1;
}

/// Starts the prover pool with `threads` threads (0: one per physical core) and builds the guest.
/// Upstream: `lpq_setup`, over `setup`.
pub fn setup(threads: u64) Error!void {
    const max = available_parallelism();
    assert(max >= 1);
    if (threads > max) {
        return errors.fail(.{ .too_many_threads = .{ .threads = threads, .max = max } });
    }
    if (threads > Pool.workers_max) {
        return errors.fail(.{ .too_many_threads = .{
            .threads = threads,
            .max = Pool.workers_max,
        } });
    }
    const running = try start(threads);
    if (running != threads) {
        return errors.fail(.{ .setup_threads = .{ .running = running, .threads = threads } });
    }
}

/// The ABI revision marker: a no-op whose symbol name carries the revision.
/// Upstream: `lpq_abi_4`.
pub fn abi_4() void {}

/// Upstream: `lpq_set_low_memory`.
pub fn set_low_memory(on: i32) void {
    low_memory_flag.store(on != 0, .release);
}

/// Prepares `bytes` of memory so that the next aggregation runs faster. Fails when `bytes` is
/// too large to reserve or in a process forked after the prover started.
/// Upstream: `lpq_warm_memory`, over `warm_memory`.
pub fn warm_memory(bytes: u64) Error!void {
    if (bytes > std.math.maxInt(isize)) {
        return errors.fail(.{ .warm_memory = bytes });
    }
    try check_not_forked();
    if (bytes > 0) {
        const scratch = boundary.process_allocator.alloc(u8, @intCast(bytes)) catch {
            return errors.fail(.{ .warm_memory = bytes });
        };
        defer boundary.process_allocator.free(scratch);
        touch_pages(scratch);
    }
    _ = try start(0);
    prover_mutex.lockUncancelable(boundary.io());
    defer prover_mutex.unlock(boundary.io());
    const limit = @min(bytes, prover_ptr.arena.memory.len);
    assert(prover_ptr.arena.used == 0);
    touch_pages(prover_ptr.arena.memory[0..@intCast(limit)]);
}

fn touch_pages(buffer: []u8) void {
    const page: u64 = 4096;
    var offset: u64 = 0;
    while (offset < buffer.len) : (offset += page) {
        @as(*volatile u8, &buffer[@intCast(offset)]).* = 0;
    }
    if (buffer.len > 0) assert(offset >= buffer.len);
}

/// Upstream: `lpq_protocol_version`.
pub fn protocol_version() u32 {
    comptime assert(aggregation.protocol_version >= 1);
    return aggregation.protocol_version;
}

fn ensure_guest() error{Failed}!*const Guest {
    if (guest_ready.load(.acquire)) return guest_ptr;
    try claim(&guest_owner);
    guest_mutex.lockUncancelable(boundary.io());
    defer guest_mutex.unlock(boundary.io());
    if (guest_ready.load(.acquire)) return guest_ptr;

    const allocator = boundary.process_allocator;
    const dump = compile_guest_dump(allocator) catch return boundary.out_of_memory(guest_bytes_max);
    defer allocator.free(dump);
    const guest = allocator.create(Guest) catch return boundary.out_of_memory(@sizeOf(Guest));
    guest_install(guest, allocator, dump) catch {
        allocator.destroy(guest);
        return boundary.out_of_memory(guest_bytes_max);
    };
    assert(guest.compiled.prog.len > 0);
    assert(guest.log_bytecode <= guest_file.log_bytecode_max);
    guest_ptr = guest;
    guest_ready.store(true, .release);
    guest_owner.store(built, .release);
    return guest;
}

fn compile_guest_dump(allocator: std.mem.Allocator) error{OutOfMemory}![]u8 {
    assert(guest_source.len > 0);
    const compiler = try allocator.create(zkdsl.Compiler);
    defer allocator.destroy(compiler);
    const compiler_bytes = zkdsl.Compiler.storage_bytes(unified_guest.guest_limits);
    const compiler_storage = try allocator.alloc(u8, compiler_bytes);
    defer allocator.free(compiler_storage);
    compiler.init(compiler_storage, unified_guest.guest_limits) catch unreachable;
    const compiled = try compile_unified(allocator, compiler);
    const dump_bytes = zkdsl.dump.program_bytes_count(&compiled);
    assert(dump_bytes <= guest_bytes_max);
    const result = try allocator.alloc(u8, @intCast(dump_bytes));
    var writer: std.Io.Writer = .fixed(result);
    zkdsl.dump.write_program(&writer, &compiled) catch unreachable;
    assert(writer.end == result.len);
    return result;
}

fn compile_unified(
    allocator: std.mem.Allocator,
    compiler: *zkdsl.Compiler,
) error{OutOfMemory}!isa.CompiledProgram {
    const needs = placeholders.Storage.needs();
    const entries = try allocator.alloc(placeholders.Placeholder, needs.entries);
    defer allocator.free(entries);
    const values = try allocator.alloc(u8, needs.value_bytes);
    defer allocator.free(values);
    const scratch = try allocator.alloc(u8, needs.scratch_bytes);
    defer allocator.free(scratch);
    const replacements = try allocator.alloc(zkdsl.Replacement, placeholders.entries_max);
    defer allocator.free(replacements);
    const storage: unified_guest.Storage = .{
        .placeholders = .{ .entries = entries, .values = values, .scratch = scratch },
        .replacements = replacements,
    };
    const result = unified_guest.unified_guest(compiler, &storage, guest_source) catch unreachable;
    assert(std.math.isPowerOfTwo(result.prog.len));
    assert(result.prog.len <= @as(u64, 1) << guest_file.log_bytecode_max);
    return result;
}

fn guest_install(target: *Guest, allocator: std.mem.Allocator, bytes: []const u8) !void {
    assert(bytes.len >= 16);
    const instructions = std.mem.readInt(u32, bytes[0..4], .little);
    const hints_count = std.mem.readInt(u32, bytes[8..12], .little);
    const names_count = std.mem.readInt(u32, bytes[12..16], .little);
    const tables = try allocator.create(isa.GPowTables);
    tables.init();
    const words = isa.Program.stacked_words(instructions);
    const storage: guest_file.Storage = .{
        .program = .{
            .ops = try allocator.alloc(isa.Op, instructions),
            .hints = try allocator.alloc(isa.RHint, hints_count),
            .hint_starts = try allocator.alloc(u32, @as(u64, instructions) + 1),
            .names = try allocator.alloc([]const u8, names_count),
            .name_bytes = try allocator.alloc(u8, @as(u64, names_count) * isa.dump.name_bytes_max),
            .arm_sizes = try allocator.alloc(u32, isa.dump.arm_sizes_max),
        },
        .tables = tables,
        .stacked_bytecode = try allocator.alloc(u64, words),
        .bytecode = try allocator.alignedAlloc(
            u8,
            .@"8",
            verifier_bytecode.Bytecode.storage_size(words),
        ),
    };
    try target.init(&storage, bytes);
    assert(target.compiled.prog.len == instructions);
}

fn start(threads: u64) error{Failed}!u64 {
    try claim(&pool_owner);
    const guest = try ensure_guest();
    if (prover_ready.load(.acquire)) return running_threads;
    pool_mutex.lockUncancelable(boundary.io());
    defer pool_mutex.unlock(boundary.io());
    if (prover_ready.load(.acquire)) return running_threads;

    const prover = boundary.process_allocator.create(Prover) catch {
        return boundary.out_of_memory(@sizeOf(Prover));
    };
    init_prover(prover, guest, threads) catch {
        return boundary.out_of_memory(witness_bytes_max);
    };
    prover_ptr = prover;
    running_threads = threads;
    prover_ready.store(true, .release);
    assert(prover_ptr.arena.used == 0);
    return running_threads;
}

fn pick_workers(threads: u64) u32 {
    assert(threads <= Pool.workers_max);
    if (threads != 0) return @intCast(threads);
    var cpus_buffer: [Pool.workers_max]u32 = undefined;
    const cpus = topology.physical_cpus(boundary.io(), &cpus_buffer) catch return 1;
    const count: u32 = @intCast(cpus.len);
    return if (count > 0) @min(count, Pool.workers_max) else 1;
}

fn init_prover(target: *Prover, guest: *const Guest, threads: u64) !void {
    const allocator = boundary.process_allocator;
    const workers = pick_workers(threads);
    target.guest = guest;
    // Leave calling threads unpinned when embedded in another runtime such as Go or Java.
    try target.pool.init(.{ .worker_count = workers, .cpus = &.{} });
    errdefer target.pool.deinit();
    const arena_bytes = arena_bytes_planned(guest, workers);
    try target.arena.init(.{ .bytes = arena_bytes });
    errdefer target.arena.deinit();
    try init_prover_buffers(target, allocator);
    assert(target.pool.worker_count == workers);
    assert(target.arena.memory.len >= arena_bytes);
}

fn init_prover_buffers(target: *Prover, allocator: std.mem.Allocator) !void {
    const verifier_limits: verifier.Limits = .{ .bytecode_log_max = guest_file.log_bytecode_max };
    const mem_bytes = verifier.Memory.size(verifier_limits);
    const mem_buffer = try allocator.alignedAlloc(u8, .of(verifier.Memory), mem_bytes);
    target.verifier_memory = verifier.Memory.init(mem_buffer, verifier_limits);
    const machine = try allocator.alignedAlloc(u8, .@"64", vm.Storage.bytes(limits));
    target.storage.init(machine, limits);
    const counts = vm.GPow.storage_counts(limits.powers_log);
    target.gpow.init(.{
        .pow = try allocator.alloc(u64, counts.pow),
        .slots = try allocator.alloc(u32, counts.slots),
    });
    target.stream = try allocator.alloc(u8, verifier.stream_bytes_max);
    target.openings = try allocator.create(pcs.Openings);
    target.node = try allocator.create(aggregation.Aggregate);
    target.vm_proof = try allocator.alloc(u8, vm_proof_bytes_max);
    target.proof_bytes = try allocator.alloc(u8, vm_proof_bytes_max);
    assert(target.vm_proof.len == vm_proof_bytes_max);
    assert(target.proof_bytes.len == vm_proof_bytes_max);
}

fn arena_bytes_planned(guest: *const Guest, workers: u32) u64 {
    var layout: vm.Layout = undefined;
    vm.layout_of(&layout, .{
        .log_bytecode = guest.log_bytecode,
        .log_mem = limits.cells_log,
        .rows = limits.rows,
    });
    const prove_bytes = prove_file.arena_bytes(&layout, .{
        .log_inv_rate = log_inv_rate,
        .worker_count = workers,
        .low_memory = false,
    });
    assert(prove_bytes > 0);
    assert(guest.log_bytecode <= limits.bytecode_log);
    return witness_bytes_max + prove_bytes;
}

/// Verifies `bytes` against `claims` using per-call verifier memory so threads verify in parallel.
/// Upstream: `Aggregate::from_bytes`.
pub fn verify_proof(claims: *const AggregateClaims, bytes: []const u8) error{Failed}!void {
    const guest = try ensure_guest();
    var proof: AggregateProof = undefined;
    if (!proof.from_bytes(guest, bytes)) return errors.fail(.malformed_aggregate);
    const verifier_limits: verifier.Limits = .{ .bytecode_log_max = guest_file.log_bytecode_max };
    const mem_bytes = verifier.Memory.size(verifier_limits);
    const buffer = boundary.allocator.alignedAlloc(u8, .of(verifier.Memory), mem_bytes) catch {
        return boundary.out_of_memory(mem_bytes);
    };
    defer boundary.allocator.free(buffer);
    const memory = verifier.Memory.init(buffer, verifier_limits);
    assert(proof.defer_claim.point_count == guest.bytecode_vars);
    if (!proof.verify(guest, claims, memory)) return errors.fail(.aggregate_rejected);
}

pub const Children = struct {
    claims: []const AggregateClaims,
    proofs: []const []const u8,
};

/// Proves an aggregate node under `prover_mutex` and returns a new owned `Aggregate` handle.
pub fn prove_aggregate(
    children: *const Children,
    raw_xmss: []const aggregation.RawLeanXmss,
    raw_sphincs: []const aggregation.RawLeanSphincs,
    output: aggregation.OutputClaims,
) error{Failed}!*aggregate_mod.Aggregate {
    assert(children.claims.len == children.proofs.len);
    assert(children.claims.len <= max_recursions);
    _ = try start(0);
    prover_mutex.lockUncancelable(boundary.io());
    defer prover_mutex.unlock(boundary.io());
    const prover = prover_ptr;
    const guest = prover.guest;
    for (0..children.claims.len) |index| {
        const ok = prover.child_proofs[index].from_bytes(guest, children.proofs[index]);
        assert(ok);
        prover.children[index] = .{
            .claims = children.claims[index],
            .proof = &prover.child_proofs[index],
        };
    }
    const count: u32 = @intCast(children.claims.len);
    var options = node_options(prover, count, raw_xmss, raw_sphincs, output);
    aggregation.aggregate(prover.node, &options) catch |err| {
        return errors.fail(.{ .aggregation = reason_of(err, prover.node.reason) });
    };
    const encoded = prover.node.proof.to_bytes(prover.proof_bytes);
    assert(encoded.len <= prover.proof_bytes.len);
    assert(prover.arena.used == 0);
    return aggregate_mod.Aggregate.create(&prover.node.claims, encoded);
}

fn node_options(
    prover: *Prover,
    child_count: u32,
    raw_xmss: []const aggregation.RawLeanXmss,
    raw_sphincs: []const aggregation.RawLeanSphincs,
    output: aggregation.OutputClaims,
) aggregation.Options {
    assert(child_count <= max_recursions);
    assert(prover.arena.used == 0);
    return .{
        .guest = prover.guest,
        .children = prover.children[0..child_count],
        .raw_lean_xmss = raw_xmss,
        .raw_lean_sphincs = raw_sphincs,
        .blobs = null,
        .output = output,
        .log_inv_rate = log_inv_rate,
        .low_memory = low_memory_flag.load(.acquire),
        .pool = &prover.pool,
        .arena = &prover.arena,
        .verifier_memory = prover.verifier_memory,
        .storage = &prover.storage,
        .gpow = &prover.gpow,
        .stream = prover.stream,
        .openings = prover.openings,
        .proof_buffer = prover.vm_proof,
    };
}

fn reason_of(err: aggregation.Error, reason: []const u8) []const u8 {
    const result: []const u8 = switch (err) {
        error.InvalidInput => reason,
        error.InvalidSignature => "a raw signature is invalid",
        error.InvalidChild => "a child is invalid",
        error.ProvingFailed => "proving failed",
    };
    assert(result.len > 0);
    assert(std.mem.indexOfScalar(u8, result, '\n') == null);
    return result;
}
