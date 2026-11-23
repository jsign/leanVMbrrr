//! What the sidecar proves and verifies with: the aggregation guest, and the memory every proof
//! runs in, all taken at startup. The thread that serves proves one request at a time through
//! `aggregate`, and each connection's thread verifies through `verify`, in memory of its own.
//!
//! Memory: the arena holds the largest witness the sidecar builds, `witness_bytes_max`, and above
//! it what `prove` takes for the largest layout `limits` allow at rate `log_inv_rate_sized` on
//! the pool's workers. The interpreter's storage, the proof's stream and openings, the decoded
//! children, the signatures and the blobs of the request being proved each have a buffer sized
//! for the most a request within `request_bytes_max` holds. A request larger than these limits
//! is refused as one too large for one proof, as `aggregate` refuses it, and nothing is
//! allocated after `init`.
//!
//! The guest is compiled at startup from its zkDSL source, `Config.guest_source`, in memory
//! that `init` takes for the compiler and gives back before it returns. `Config.guest_path`
//! loads a recorded compilation instead, such as `vectors/generated/workloads/guest/program.bin`.
//!
//! Upstream: `crates/sidecar/src/server.rs` (`warm_up`, `aggregate`, and the verification in
//! `connection`).

const std = @import("std");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const field = @import("../field.zig");
const isa = @import("../isa/isa.zig");
const vm = @import("../vm/vm.zig");
const pcs = @import("../pcs/pcs.zig");
const verifier = @import("../verifier/verifier.zig");
const verifier_bytecode = @import("../verifier/bytecode.zig");
const prove_file = @import("../prover/prove.zig");
const Pool = @import("../parallel/pool.zig");
const topology = @import("../parallel/topology.zig");
const Arena = @import("../memory/arena.zig");
const da = @import("../da/da.zig");
const aggregation = @import("../aggregation/aggregation.zig");
const guest_file = @import("../aggregation/guest.zig");
const unified_guest = @import("../aggregation/unified_guest.zig");
const placeholders = @import("../aggregation/placeholders.zig");
const zkdsl = @import("../zkdsl/zkdsl.zig");
const wire = @import("wire.zig");
const wire_server = @import("wire_server.zig");
const assert = stdx.assert;
const E = field.E;
const Guest = guest_file.Guest;
const AggregateProof = aggregation.AggregateProof;
const AggregateClaims = aggregation.AggregateClaims;

/// The interpreter's limits, which bound every run the sidecar proves: those of the benchmark
/// workloads, the largest statements upstream measures.
pub const limits = &vm.Limits.workloads;
/// The most a witness and the scratch that builds it take on the arena: a node whose witness
/// needs more is refused before any work, as too large for one proof.
pub const witness_bytes_max: u64 = 1 << 30;
/// The rate the arena is sized at for the largest layout: upstream's warm-up rate and the
/// bindings', the one used in practice. A request at a higher rate proves if its layout fits.
pub const log_inv_rate_sized = 2;
/// The longest guest dump read.
pub const guest_bytes_max = 1 << 26;
/// The prover the hello names. Upstream: `Prover::NAME`, which is `stable` or `experimental`:
/// this one is a port of the stable tree, and its proofs are byte for byte upstream's.
pub const prover = "stable";
/// The most connections, each verifying in memory of its own. Upstream: `MAX_CONNECTIONS`.
pub const connections_max = wire_server.connections_max;

const max_recursions = aggregation.max_recursions;
const request_bytes_max = wire_server.request_bytes_max;
/// The most signatures of each scheme a request within `request_bytes_max` carries.
pub const raw_lean_xmss_max = request_bytes_max / @sizeOf(wire.RawLeanXmss);
pub const raw_lean_sphincs_max = request_bytes_max / @sizeOf(wire.RawLeanSphincs);
/// The longest encoding of an aggregate: its point, then its proof with every path whole.
pub const proof_bytes_max: u64 = 8 + 16 * guest_file.bytecode_vars_max + 8 +
    @as(u64, verifier.stream_scalars_max) * @sizeOf(E) + constants.phases_max *
    (16 + constants.queries_max * (4 + constants.leaf_words_max * 8 + constants.height_max * 32));
/// The longest response to an aggregation: its status, the claims it publishes, at most
/// `claims_max` of each scheme and a DA root, and its proof.
pub const response_bytes_max: u64 = wire.length_bytes + 1 + 8 + (8 + 8 + 1 + 32 +
    2 * @as(u64, aggregation.claims_max) * @sizeOf(aggregation.LeanXmssClaim)) + 8 +
    proof_bytes_max;
/// The longest message a refusal formats here.
const message_bytes_max = 128;
/// The longest compiler message kept for the binary to print.
pub const compile_message_bytes_max = 256;
/// The bytes of the claims the warm-up's leaf publishes: two empty lists and the DA root.
const warm_up_claims_bytes = 8 + 8 + 1 + 32;

comptime {
    assert(raw_lean_xmss_max <= aggregation.claims_max);
    assert(raw_lean_sphincs_max <= aggregation.claims_max);
    assert(log_inv_rate_sized >= constants.log_inv_rate_min);
    assert(log_inv_rate_sized <= constants.log_inv_rate_max);
    assert(wire_server.recursions_max == max_recursions);
    assert(wire_server.da_rows_max == da.da_max_rows);
    // The wire's records and the library's signatures are the same bytes.
    assert(@sizeOf(aggregation.RawLeanXmss) == @sizeOf(wire.RawLeanXmss));
    assert(@sizeOf(aggregation.RawLeanSphincs) == @sizeOf(wire.RawLeanSphincs));
    assert(@sizeOf(da.Blob) == wire.blob_bytes);
    assert(@sizeOf(aggregation.LeanXmssClaim) == @sizeOf(aggregation.LeanSphincsClaim));
}

/// What `init` takes.
pub const Config = struct {
    io: std.Io,
    /// Used by `init` alone.
    allocator: std.mem.Allocator,
    /// Where `init` takes the memory that compiling or reading the guest needs, about half a
    /// gigabyte, and gives it all back before it returns.
    scratch: std.mem.Allocator,
    /// A recorded compilation of the guest, to load instead of compiling `guest_source`:
    /// `vectors/generated/workloads/guest/program.bin`.
    guest_path: ?[]const u8 = null,
    /// The guest's zkDSL source, `guests/lean_ethereum.py`, compiled when `guest_path` is null.
    guest_source: []const u8 = "",
    /// Workers, the serving thread included. Zero: one per physical core.
    threads: u32,
    /// The arena's bytes, null for `arena_bytes_planned`: a test proves nothing, so it takes
    /// less.
    arena_bytes: ?u64 = null,
};

/// Why `init` or `warm_up` failed, for the binary to say.
pub const Error = error{
    GuestUnreadable,
    GuestInvalid,
    /// The source does not compile: `compile_message` says why.
    GuestCompileFailed,
    TooManyThreads,
    CpusUnavailable,
    OutOfMemory,
    WarmUpFailed,
};

/// One connection's verification memory.
pub const Verifying = struct {
    memory: *verifier.Memory,
    storage: *verifier.Proof.Storage,
    proof: AggregateProof,
};

/// What a request came to: its response's frame, in the caller's storage, and for a refusal its
/// rejection and message, for the log.
pub const Answer = struct {
    frame: []const u8,
    rejected: ?wire.Rejected,
};

/// It holds pointers into itself: it is initialized in place and not moved.
pub const Aggregator = struct {
    /// The prover the hello names.
    pub const prover_name = prover;

    guest: Guest,
    /// How long `init` took to compile the guest, zero when it loaded a recorded one.
    guest_compile_ns: u64,
    /// Why the guest did not compile, the first `compile_message_length` bytes.
    compile_message: [compile_message_bytes_max]u8,
    compile_message_length: u32,
    pool: Pool,
    arena: Arena,
    /// Where the children's proofs are replayed, on the serving thread.
    verifier_memory: *verifier.Memory,
    storage: vm.Storage,
    gpow: vm.GPow,
    stream: []E,
    openings: *pcs.Openings,
    node: *aggregation.Aggregate,
    children: [max_recursions]aggregation.Child,
    child_proofs: [max_recursions]AggregateProof,
    child_storage: []verifier.Proof.Storage,
    raw_lean_xmss: []aggregation.RawLeanXmss,
    raw_lean_sphincs: []aggregation.RawLeanSphincs,
    blobs: []da.Blob,
    matrix: *da.BlobMatrix,
    proof_bytes: []u8,
    message: [message_bytes_max]u8,
    verifying: [connections_max]Verifying,
    cpus_buffer: [Pool.workers_max]u32,

    /// Takes everything the sidecar proves and verifies in, and faults the arena in.
    pub fn init(target: *Aggregator, config: *const Config) Error!void {
        const allocator = config.allocator;
        try guest_load(target, config);
        try target.pool_init(config);
        errdefer target.pool.deinit();
        const arena_bytes = config.arena_bytes orelse target.arena_bytes_planned();
        target.arena.init(.{ .bytes = arena_bytes }) catch return error.OutOfMemory;
        errdefer target.arena.deinit();
        target.arena.prefault(&target.pool);
        target.verifier_memory = try verifier_memory_create(allocator);
        const machine = try allocator.alignedAlloc(u8, .@"64", vm.Storage.bytes(limits));
        target.storage.init(machine, limits);
        const counts = vm.GPow.storage_counts(limits.powers_log);
        target.gpow.init(.{
            .pow = try allocator.alloc(u64, counts.pow),
            .slots = try allocator.alloc(u32, counts.slots),
        });
        target.stream = try allocator.alloc(E, verifier.stream_scalars_max);
        target.openings = try allocator.create(pcs.Openings);
        target.node = try allocator.create(aggregation.Aggregate);
        target.child_storage = try allocator.alloc(verifier.Proof.Storage, max_recursions);
        target.raw_lean_xmss = try allocator.alloc(aggregation.RawLeanXmss, raw_lean_xmss_max);
        target.raw_lean_sphincs = try allocator.alloc(
            aggregation.RawLeanSphincs,
            raw_lean_sphincs_max,
        );
        target.blobs = try allocator.alloc(da.Blob, da.da_max_rows);
        target.matrix = try allocator.create(da.BlobMatrix);
        target.proof_bytes = try allocator.alloc(u8, proof_bytes_max);
        for (&target.verifying) |*verifying| try verifying_init(verifying, allocator);
        assert(target.arena.memory.len >= arena_bytes);
        assert(target.arena.used == 0);
    }

    /// Stops the pool and unmaps the arena. The rest is the allocator's that `init` took.
    pub fn deinit(aggregator: *Aggregator) void {
        assert(aggregator.arena.used == 0);
        assert(aggregator.pool.worker_count >= 1);
        aggregator.arena.deinit();
        aggregator.pool.deinit();
    }

    fn pool_init(target: *Aggregator, config: *const Config) Error!void {
        if (config.threads > Pool.workers_max) return error.TooManyThreads;
        const cpus = topology.physical_cpus(config.io, &target.cpus_buffer) catch {
            return error.CpusUnavailable;
        };
        const cores: u32 = @intCast(cpus.len);
        const workers = if (config.threads == 0) @min(cores, Pool.workers_max) else config.threads;
        // Pinned to one worker per physical core when there are enough cores, as the pool is
        // meant to run.
        const pinned: []const u32 = if (workers <= cores) cpus[0..workers] else &.{};
        target.pool.init(.{ .worker_count = workers, .cpus = pinned }) catch {
            return error.OutOfMemory;
        };
        assert(target.pool.worker_count == workers);
        assert(workers >= 1);
    }

    /// The arena every request is proved in: the largest witness, and `prove`'s arena for the
    /// largest layout the limits allow.
    pub fn arena_bytes_planned(aggregator: *const Aggregator) u64 {
        var layout: vm.Layout = undefined;
        vm.layout_of(&layout, .{
            .log_bytecode = aggregator.guest.log_bytecode,
            .log_mem = limits.cells_log,
            .rows = limits.rows,
        });
        const prove_bytes = prove_file.arena_bytes(&layout, .{
            .log_inv_rate = log_inv_rate_sized,
            .worker_count = aggregator.pool.worker_count,
        });
        assert(prove_bytes > 0);
        assert(aggregator.guest.log_bytecode <= limits.bytecode_log);
        return witness_bytes_max + prove_bytes;
    }

    /// Two discarded proofs, which check the prover before the first request: a leaf of one
    /// zero blob, and a node over `max_recursions` copies of it, both at rate 1/4. A blob is the
    /// one input that needs no key. Upstream: `warm_up`.
    pub fn warm_up(aggregator: *Aggregator) Error!void {
        const blobs = aggregator.blobs[0..1];
        @memset(std.mem.sliceAsBytes(blobs), 0);
        aggregator.matrix.init(blobs) catch unreachable;
        var options = aggregator.node_options(.{ .log_inv_rate = log_inv_rate_sized });
        options.blobs = aggregator.matrix;
        aggregation.aggregate(aggregator.node, &options) catch return error.WarmUpFailed;
        // The leaf as a child, through its bytes, as a request would carry it.
        var claims_bytes: [warm_up_claims_bytes]u8 = undefined;
        assert(aggregator.node.claims.encoded_bytes() == warm_up_claims_bytes);
        const claims = AggregateClaims.from_bytes(aggregator.node.claims.to_bytes(&claims_bytes));
        assert(claims != null);
        const proof = aggregator.node.proof.to_bytes(aggregator.proof_bytes);
        const child = &aggregator.child_proofs[0];
        if (!child.from_bytes(&aggregator.guest, &aggregator.child_storage[0], proof)) {
            return error.WarmUpFailed;
        }
        for (&aggregator.children) |*slot| slot.* = .{ .claims = claims.?, .proof = child };
        options = aggregator.node_options(.{
            .children = &aggregator.children,
            .log_inv_rate = log_inv_rate_sized,
        });
        aggregation.aggregate(aggregator.node, &options) catch return error.WarmUpFailed;
        assert(aggregator.node.claims.da_commitment != null);
        assert(aggregator.arena.used == 0);
    }

    /// The options of a node over `node`, in the aggregator's memory.
    fn node_options(aggregator: *Aggregator, node: struct {
        children: []const aggregation.Child = &.{},
        raw_lean_xmss: []const aggregation.RawLeanXmss = &.{},
        raw_lean_sphincs: []const aggregation.RawLeanSphincs = &.{},
        output: aggregation.OutputClaims = .all,
        log_inv_rate: u32,
    }) aggregation.Options {
        assert(node.children.len <= max_recursions);
        assert(aggregator.arena.used == 0);
        return .{
            .guest = &aggregator.guest,
            .children = node.children,
            .raw_lean_xmss = node.raw_lean_xmss,
            .raw_lean_sphincs = node.raw_lean_sphincs,
            .blobs = null,
            .output = node.output,
            .log_inv_rate = node.log_inv_rate,
            .pool = &aggregator.pool,
            .arena = &aggregator.arena,
            .verifier_memory = aggregator.verifier_memory,
            .storage = &aggregator.storage,
            .gpow = &aggregator.gpow,
            .stream = aggregator.stream,
            .openings = aggregator.openings,
        };
    }

    /// Proves `request` and writes the response's frame to `target`, which may be the storage
    /// the request's views point into: the request is read whole before the frame is written.
    /// Upstream: `aggregate`, then `encode_response`.
    pub fn aggregate(
        aggregator: *Aggregator,
        request: *const wire_server.Request,
        target: []u8,
    ) Answer {
        assert(request.children_count <= max_recursions);
        // Whatever the outcome, its frame fits.
        assert(target.len >= response_bytes_max);
        const outcome = aggregator.prove(request);
        const frame = wire_server.encode_response(&outcome, target);
        assert(frame.len == wire_server.response_bytes(&outcome));
        return .{
            .frame = frame,
            .rejected = switch (outcome) {
                .ok => null,
                .rejected => |refused| refused,
            },
        };
    }

    fn prove(aggregator: *Aggregator, request: *const wire_server.Request) wire_server.Outcome {
        const children_count = request.children_count;
        for (request.children[0..children_count], 0..) |*proven, index| {
            const proof = &aggregator.child_proofs[index];
            const storage = &aggregator.child_storage[index];
            if (!proof.from_bytes(&aggregator.guest, storage, proven.proof)) {
                const message = std.fmt.bufPrint(
                    &aggregator.message,
                    "child {d}'s proof does not decode",
                    .{index},
                ) catch unreachable;
                return .{ .rejected = .{ .rejection = .invalid_child, .message = message } };
            }
            aggregator.children[index] = .{ .claims = proven.claims, .proof = proof };
        }
        var options = aggregator.node_options(.{
            .children = aggregator.children[0..children_count],
            .raw_lean_xmss = aggregator.raw_lean_xmss_decode(request.raw_lean_xmss),
            .raw_lean_sphincs = aggregator.raw_lean_sphincs_decode(request.raw_lean_sphincs),
            .output = if (request.output) |*claims| .{ .only = claims } else .all,
            .log_inv_rate = request.log_inv_rate,
        });
        options.blobs = aggregator.blobs_build(request.blobs);
        aggregation.aggregate(aggregator.node, &options) catch |err| {
            return .{ .rejected = rejection_of(err, aggregator.node.reason) };
        };
        const proof = aggregator.node.proof.to_bytes(aggregator.proof_bytes);
        assert(proof.len <= proof_bytes_max);
        assert(aggregator.arena.used == 0);
        return .{ .ok = .{ .claims = aggregator.node.claims, .proof = proof } };
    }

    /// The blobs' matrix, null for none. Upstream: `BlobMatrix::build`, whose error the
    /// request's decoding already rules out.
    fn blobs_build(
        aggregator: *Aggregator,
        blobs: []const [wire.blob_bytes]u8,
    ) ?*const da.BlobMatrix {
        if (blobs.len == 0) return null;
        assert(blobs.len <= da.da_max_rows);
        // The request's bytes are the symbols' little-endian encodings, at any address.
        for (aggregator.blobs[0..blobs.len], blobs) |*blob, *bytes| {
            @memcpy(std.mem.asBytes(blob), bytes);
        }
        aggregator.matrix.init(aggregator.blobs[0..blobs.len]) catch unreachable;
        assert(aggregator.matrix.blobs_count() == blobs.len);
        return aggregator.matrix;
    }

    fn raw_lean_xmss_decode(
        aggregator: *Aggregator,
        records: []const wire.RawLeanXmss,
    ) []const aggregation.RawLeanXmss {
        assert(records.len <= raw_lean_xmss_max);
        const result = aggregator.raw_lean_xmss[0..records.len];
        for (result, records) |*raw, *record| {
            raw.public_key = record.public_key;
            raw.message = record.message;
            raw.signature.from_bytes(&record.signature);
        }
        assert(result.len == records.len);
        return result;
    }

    fn raw_lean_sphincs_decode(
        aggregator: *Aggregator,
        records: []const wire.RawLeanSphincs,
    ) []const aggregation.RawLeanSphincs {
        assert(records.len <= raw_lean_sphincs_max);
        const result = aggregator.raw_lean_sphincs[0..records.len];
        for (result, records) |*raw, *record| {
            raw.public_key = record.public_key;
            raw.message = record.message;
            raw.signature.from_bytes(&record.signature);
        }
        assert(result.len == records.len);
        return result;
    }

    /// Whether `proof` proves `claims`, in connection `slot`'s memory: bytes that do not decode
    /// prove nothing. Upstream: `AggregateProof::from_bytes`, then `verify`.
    pub fn verify(
        aggregator: *Aggregator,
        slot: u32,
        claims: *const AggregateClaims,
        proof: []const u8,
    ) bool {
        assert(slot < connections_max);
        // Each connection's thread verifies in its own memory, and reads the guest alone of the
        // memory the serving thread proves in.
        const verifying = &aggregator.verifying[slot];
        const guest = &aggregator.guest;
        if (!verifying.proof.from_bytes(guest, verifying.storage, proof)) return false;
        assert(verifying.proof.bytecode_point_count == guest.bytecode_vars);
        return verifying.proof.verify(guest, claims, verifying.memory);
    }
};

/// A failed `aggregate` as the protocol says it. Upstream: the `map_err` of `aggregate`, which
/// sends an invalid input's reason alone and the other errors' `Display`.
pub fn rejection_of(err: aggregation.Error, reason: []const u8) wire.Rejected {
    const result: wire.Rejected = switch (err) {
        error.InvalidInput => .{ .rejection = .invalid_input, .message = reason },
        error.InvalidSignature => .{
            .rejection = .invalid_signature,
            .message = "a raw signature is invalid",
        },
        error.InvalidChild => .{ .rejection = .invalid_child, .message = "a child is invalid" },
        error.ProvingFailed => .{ .rejection = .proving_failed, .message = "proving failed" },
    };
    assert(result.message.len > 0);
    assert(result.rejection != .malformed);
    return result;
}

/// The guest's dump, from `config.guest_path` or compiled from `config.guest_source`, then
/// loaded with its storage sized from the dump's header. Upstream: `unified_guest`.
fn guest_load(target: *Aggregator, config: *const Config) Error!void {
    // The dump, and the compiler's memory, are given back before the warm-up: the prover's own
    // memory comes after.
    const bytes_allocator = config.scratch;
    target.guest_compile_ns = 0;
    target.compile_message_length = 0;
    const bytes = if (config.guest_path) |path|
        std.Io.Dir.cwd().readFileAlloc(
            config.io,
            path,
            bytes_allocator,
            .limited(guest_bytes_max),
        ) catch return error.GuestUnreadable
    else
        try guest_compile(target, config);
    defer bytes_allocator.free(bytes);
    try guest_install(&target.guest, config.allocator, bytes);
}

/// The dump of the guest compiled from `config.guest_source`, in memory of `config.scratch`.
/// The compiler's memory is released before it returns.
fn guest_compile(target: *Aggregator, config: *const Config) Error![]u8 {
    assert(config.guest_path == null);
    assert(config.guest_source.len > 0);
    const allocator = config.scratch;
    const start = std.Io.Clock.awake.now(config.io);
    const compiler = allocator.create(zkdsl.Compiler) catch return error.OutOfMemory;
    defer allocator.destroy(compiler);
    const compiler_bytes = zkdsl.Compiler.storage_bytes(unified_guest.guest_limits);
    const compiler_storage = allocator.alloc(u8, compiler_bytes) catch return error.OutOfMemory;
    defer allocator.free(compiler_storage);
    compiler.init(compiler_storage, unified_guest.guest_limits) catch return error.OutOfMemory;
    const needs = placeholders.Storage.needs();
    const placeholder_entries = allocator.alloc(placeholders.Placeholder, needs.entries) catch
        return error.OutOfMemory;
    defer allocator.free(placeholder_entries);
    const placeholder_values = allocator.alloc(u8, needs.value_bytes) catch
        return error.OutOfMemory;
    defer allocator.free(placeholder_values);
    const placeholder_scratch = allocator.alloc(u8, needs.scratch_bytes) catch
        return error.OutOfMemory;
    defer allocator.free(placeholder_scratch);
    const replacements = allocator.alloc(zkdsl.Replacement, placeholders.entries_max) catch
        return error.OutOfMemory;
    defer allocator.free(replacements);
    const storage: unified_guest.Storage = .{
        .placeholders = .{
            .entries = placeholder_entries,
            .values = placeholder_values,
            .scratch = placeholder_scratch,
        },
        .replacements = replacements,
    };
    const compiled = unified_guest.unified_guest(compiler, &storage, config.guest_source) catch {
        const message = compiler.message();
        const length: u32 = @intCast(@min(message.len, compile_message_bytes_max));
        @memcpy(target.compile_message[0..length], message[0..length]);
        target.compile_message_length = length;
        return error.GuestCompileFailed;
    };
    const dump_bytes = zkdsl.dump.program_bytes_count(&compiled);
    if (dump_bytes > guest_bytes_max) return error.GuestInvalid;
    const result = allocator.alloc(u8, dump_bytes) catch return error.OutOfMemory;
    errdefer allocator.free(result);
    var writer: std.Io.Writer = .fixed(result);
    zkdsl.dump.write_program(&writer, &compiled) catch return error.GuestInvalid;
    assert(writer.end == result.len);
    const elapsed = start.durationTo(std.Io.Clock.awake.now(config.io));
    target.guest_compile_ns = @intCast(@max(elapsed.toNanoseconds(), 1));
    return result;
}

/// Loads the guest of the dump `bytes`, its storage sized from the dump's header and taken from
/// `allocator`.
fn guest_install(target: *Guest, allocator: std.mem.Allocator, bytes: []const u8) Error!void {
    if (bytes.len < 16) return error.GuestInvalid;
    const instructions = std.mem.readInt(u32, bytes[0..4], .little);
    const hints_count = std.mem.readInt(u32, bytes[8..12], .little);
    const names_count = std.mem.readInt(u32, bytes[12..16], .little);
    if (!std.math.isPowerOfTwo(instructions)) return error.GuestInvalid;
    if (instructions > @as(u64, 1) << limits.bytecode_log) return error.GuestInvalid;
    // Each hint is a record of the dump, so a forged count asks for no more than the bytes.
    if (hints_count > bytes.len / 4) return error.GuestInvalid;
    if (names_count > limits.names) return error.GuestInvalid;
    const tables = try allocator.create(isa.GPowTables);
    tables.init();
    const words = isa.Program.stacked_words(instructions);
    const storage: guest_file.Storage = .{
        .program = .{
            .ops = try allocator.alloc(isa.Op, instructions),
            .hints = try allocator.alloc(isa.RHint, hints_count),
            .hint_starts = try allocator.alloc(u32, @as(u64, instructions) + 1),
            .names = try allocator.alloc([]const u8, names_count),
            .name_bytes = try allocator.alloc(u8, names_count * isa.dump.name_bytes_max),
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
    target.init(&storage, bytes) catch return error.GuestInvalid;
    assert(target.compiled.prog.len == instructions);
    assert(target.log_bytecode <= limits.bytecode_log);
}

fn verifier_memory_create(allocator: std.mem.Allocator) Error!*verifier.Memory {
    const verifier_limits: verifier.Limits = .{ .bytecode_log_max = guest_file.log_bytecode_max };
    const bytes = verifier.Memory.size(verifier_limits);
    const buffer = try allocator.alignedAlloc(u8, .of(verifier.Memory), bytes);
    const result = verifier.Memory.init(buffer, verifier_limits);
    assert(result.limits.bytecode_log_max == guest_file.log_bytecode_max);
    assert(@intFromPtr(result) == @intFromPtr(buffer.ptr));
    return result;
}

fn verifying_init(target: *Verifying, allocator: std.mem.Allocator) Error!void {
    target.memory = try verifier_memory_create(allocator);
    target.storage = try allocator.create(verifier.Proof.Storage);
    target.proof.bytecode_point_count = 0;
    assert(target.memory.limits.bytecode_log_max == guest_file.log_bytecode_max);
    assert(target.proof.bytecode_point_count == 0);
}

test "sidecar: the guest the sidecar compiles is the recorded one, byte for byte" {
    if (@import("builtin").mode == .debug) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const vectors = @import("../testing/vectors.zig");
    const source = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        "guests/lean_ethereum.py",
        gpa,
        .limited(1 << 22),
    );
    defer gpa.free(source);
    const want = try vectors.read(gpa, "generated/workloads/guest/program.bin");
    defer gpa.free(want);
    const target = try gpa.create(Aggregator);
    defer gpa.destroy(target);
    const config: Config = .{
        .io = std.testing.io,
        .allocator = gpa,
        .scratch = gpa,
        .guest_source = source,
        .threads = 1,
    };
    const got = try guest_compile(target, &config);
    defer gpa.free(got);
    try std.testing.expect(target.guest_compile_ns > 0);
    try std.testing.expectEqual(want.len, got.len);
    try std.testing.expect(std.mem.eql(u8, want, got));
    // A source that does not compile is an error with the compiler's message, not a crash.
    const broken: Config = .{
        .io = std.testing.io,
        .allocator = gpa,
        .scratch = gpa,
        .guest_source = "def main(:\n",
        .threads = 1,
    };
    try std.testing.expectError(error.GuestCompileFailed, guest_compile(target, &broken));
    try std.testing.expect(target.compile_message_length > 0);
}

comptime {
    assert(proof_bytes_max > verifier.stream_scalars_max);
    assert(message_bytes_max >= "child 15's proof does not decode".len);
}
