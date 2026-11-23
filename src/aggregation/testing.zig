//! What the aggregation's tests run in: the recorded guest, the memory a node is built and proved
//! in, and the recorded inputs of upstream's `aggregate` calls (`vectors/generated/workloads/
//! <name>/inputs.bin`, whose format `oracle/src/bin/workloads.rs` documents).
//!
//! Upstream: the helpers of `crates/aggregation/src/tests.rs`.

const std = @import("std");
const builtin = @import("builtin");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const isa = @import("../isa/isa.zig");
const vm = @import("../vm/vm.zig");
const pcs = @import("../pcs/pcs.zig");
const verifier = @import("../verifier/verifier.zig");
const verifier_bytecode = @import("../verifier/bytecode.zig");
const Pool = @import("../parallel/pool.zig");
const Arena = @import("../memory/arena.zig");
const vectors = @import("../testing/vectors.zig");
const da = @import("../da/da.zig");
const aggregation = @import("aggregation.zig");
const guest_file = @import("guest.zig");
const assert = stdx.assert;
const E = field.E;
const Guest = guest_file.Guest;
const AggregateProof = aggregation.AggregateProof;
const AggregateClaims = aggregation.AggregateClaims;
const lean_xmss = aggregation.lean_xmss;
const lean_sphincs = aggregation.lean_sphincs;

const limits = &vm.Limits.workloads;
const max_recursions = aggregation.max_recursions;
/// What a node builds its witness in: its streams, their log and its scratch.
const arena_bytes_build = 1 << 30;
/// What a node is proved in besides. The largest proof of these tests takes under 2 GiB of the
/// two together, and the whole arena has to map on a machine with 16 GiB.
const arena_bytes_prove = 3 << 30;

/// Everything a test runs in, taken once, from an allocator arena the harness frees whole.
pub const Harness = struct {
    allocator: std.heap.ArenaAllocator,
    gpa: std.mem.Allocator,
    guest: *Guest,
    pool: Pool,
    arena: Arena,
    verifier_memory: *verifier.Memory,
    storage: vm.Storage,
    gpow: vm.GPow,
    stream: []E,
    openings: *pcs.Openings,
    node: *aggregation.Aggregate,
    encoded: []u8,

    pub fn init(target: *Harness, gpa: std.mem.Allocator, setup: struct {
        workers: u32,
        prove: bool,
    }) !void {
        target.gpa = gpa;
        target.allocator = .init(gpa);
        errdefer target.allocator.deinit();
        const allocator = target.allocator.allocator();
        target.guest = try allocator.create(Guest);
        try load_guest(target.guest, allocator, gpa);
        try target.pool.init(.{ .worker_count = setup.workers });
        errdefer target.pool.deinit();
        const prove_bytes: u64 = if (setup.prove) arena_bytes_prove else 0;
        const arena_bytes = arena_bytes_build + prove_bytes;
        try target.arena.init(.{ .bytes = arena_bytes });
        errdefer target.arena.deinit();
        const verifier_limits: verifier.Limits = .{
            .bytecode_log_max = guest_file.log_bytecode_max,
        };
        const memory_bytes = verifier.Memory.size(verifier_limits);
        const buffer = try allocator.alignedAlloc(u8, .of(verifier.Memory), memory_bytes);
        target.verifier_memory = verifier.Memory.init(buffer, verifier_limits);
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
        target.encoded = try allocator.alloc(u8, 1 << 22);
        assert(target.guest.log_bytecode <= guest_file.log_bytecode_max);
        assert(target.arena.used == 0);
    }

    pub fn deinit(harness: *Harness) void {
        assert(harness.arena.used == 0);
        assert(harness.stream.len > 0);
        harness.arena.deinit();
        harness.pool.deinit();
        harness.allocator.deinit();
    }

    /// The options of a node over `inputs`, in the harness's memory.
    pub fn options(harness: *Harness, inputs: *const Inputs) aggregation.Options {
        assert(inputs.children_count <= max_recursions);
        assert(inputs.bytes.len > 0);
        return harness.node_options(.{
            .children = inputs.children[0..inputs.children_count],
            .lean_xmss = inputs.lean_xmss,
            .lean_sphincs = inputs.lean_sphincs,
            .blobs = inputs.matrix,
            .log_inv_rate = inputs.log_inv_rate,
        });
    }

    /// The options of a node over `node`, in the harness's memory.
    pub fn node_options(harness: *Harness, node: Node) aggregation.Options {
        assert(harness.stream.len > 0);
        assert(harness.arena.used == 0);
        return .{
            .guest = harness.guest,
            .children = node.children,
            .raw_lean_xmss = node.lean_xmss,
            .raw_lean_sphincs = node.lean_sphincs,
            .blobs = node.blobs,
            .output = node.output,
            .log_inv_rate = node.log_inv_rate,
            .pool = &harness.pool,
            .arena = &harness.arena,
            .verifier_memory = harness.verifier_memory,
            .storage = &harness.storage,
            .gpow = &harness.gpow,
            .stream = harness.stream,
            .openings = harness.openings,
        };
    }

    /// `aggregate` over `node` into the harness's node, the arena as it was after. Upstream:
    /// `aggregate` of `tests.rs`, at its test rate.
    pub fn aggregate(harness: *Harness, node: Node) aggregation.Error!void {
        // Nodes are built one at a time, each in the whole arena.
        assert(harness.arena.used == 0);
        const prepared = harness.node_options(node);
        aggregation.aggregate(harness.node, &prepared) catch |err| {
            if (err == error.ProvingFailed) {
                std.debug.print("proving failed: {any}\n", .{harness.node.proved.failure});
            }
            return err;
        };
        assert(harness.arena.used == 0);
    }

    /// `build_witness` over `node`, which must refuse it with `expected`, and `reason` for an
    /// invalid input.
    pub fn expect_refused(harness: *Harness, node: Node, refusal: Refusal) !void {
        assert(harness.arena.used == 0);
        const prepared = harness.node_options(node);
        const result = aggregation.build_witness(harness.node, &prepared);
        if (result) |_| {
            harness.arena.release(.{ .used = 0 });
            return error.TestExpectedError;
        } else |err| {
            try std.testing.expectEqual(refusal.expected, err);
            try std.testing.expectEqualStrings(refusal.reason, harness.node.reason);
        }
        assert(harness.arena.used == 0);
    }
};

/// Why a node is refused: its error, and its message for an invalid input.
pub const Refusal = struct {
    expected: aggregation.Error,
    reason: []const u8 = "",
};

/// What a test node aggregates.
pub const Node = struct {
    children: []const aggregation.Child = &.{},
    lean_xmss: []const aggregation.RawLeanXmss = &.{},
    lean_sphincs: []const aggregation.RawLeanSphincs = &.{},
    blobs: ?*const da.BlobMatrix = null,
    output: aggregation.OutputClaims = .all,
    /// Upstream: `TEST_LOG_INV_RATE`.
    log_inv_rate: u32 = 1,
};

/// A node's claims and proof, through their bytes, which outlive the harness's next node: what
/// a parent takes as a child.
pub const Kept = struct {
    claims_bytes: []u8,
    proof_bytes: []u8,
    storage: *verifier.Proof.Storage,
    claims: AggregateClaims,
    proof: AggregateProof,

    /// It holds pointers into itself: it is initialized in place and not moved.
    pub fn init(target: *Kept, gpa: std.mem.Allocator, harness: *const Harness) !void {
        const node = harness.node;
        target.claims_bytes = try gpa.alloc(u8, node.claims.encoded_bytes());
        _ = node.claims.to_bytes(target.claims_bytes);
        const encoded = node.proof.to_bytes(harness.encoded);
        target.proof_bytes = try gpa.dupe(u8, encoded);
        target.storage = try gpa.create(verifier.Proof.Storage);
        target.claims = AggregateClaims.from_bytes(target.claims_bytes).?;
        const decoded = target.proof.from_bytes(harness.guest, target.storage, target.proof_bytes);
        assert(decoded);
        assert(target.claims.equal(&node.claims));
    }

    pub fn deinit(kept: *Kept, gpa: std.mem.Allocator) void {
        assert(kept.claims_bytes.len > 0);
        assert(kept.proof_bytes.len > 0);
        gpa.free(kept.claims_bytes);
        gpa.free(kept.proof_bytes);
        gpa.destroy(kept.storage);
    }

    pub fn child(kept: *const Kept) aggregation.Child {
        assert(kept.proof.bytecode_point_count > 0);
        assert(kept.claims_bytes.len > 0);
        return .{ .claims = kept.claims, .proof = &kept.proof };
    }
};

/// The recorded guest, `vectors/generated/workloads/guest/program.bin`.
fn load_guest(target: *Guest, allocator: std.mem.Allocator, gpa: std.mem.Allocator) !void {
    const bytes = try vectors.read(gpa, "generated/workloads/guest/program.bin");
    defer gpa.free(bytes);
    const instructions = std.mem.readInt(u32, bytes[0..4], .little);
    const hints_count = std.mem.readInt(u32, bytes[8..12], .little);
    try std.testing.expect(std.math.isPowerOfTwo(instructions));
    try std.testing.expect(instructions <= guest_file.storage_counts().ops);
    const tables = try allocator.create(isa.GPowTables);
    tables.init();
    const words = isa.Program.stacked_words(instructions);
    const bytecode_bytes = verifier_bytecode.Bytecode.storage_size(words);
    const storage: guest_file.Storage = .{
        .program = .{
            .ops = try allocator.alloc(isa.Op, instructions),
            .hints = try allocator.alloc(isa.RHint, hints_count),
            .hint_starts = try allocator.alloc(u32, instructions + 1),
            .names = try allocator.alloc([]const u8, limits.names),
            .name_bytes = try allocator.alloc(u8, 1 << 16),
            .arm_sizes = try allocator.alloc(u32, isa.dump.arm_sizes_max),
        },
        .tables = tables,
        .stacked_bytecode = try allocator.alloc(u64, words),
        .bytecode = try allocator.alignedAlloc(u8, .@"8", bytecode_bytes),
    };
    try target.init(&storage, bytes);
    assert(target.compiled.prog.len == instructions);
    assert(target.compiled.hints.len == hints_count);
}

/// What an `aggregate` call was given, as `inputs.bin` records it.
pub const Inputs = struct {
    log_inv_rate: u32,
    lean_xmss: []aggregation.RawLeanXmss,
    lean_sphincs: []aggregation.RawLeanSphincs,
    blobs: []da.Blob,
    matrix: ?*da.BlobMatrix,
    children: [max_recursions]aggregation.Child,
    children_count: u32,
    proofs: [max_recursions]AggregateProof,
    proof_storage: []verifier.Proof.Storage,
    /// The file, which the children's claims and proofs read.
    bytes: []u8,

    pub fn deinit(inputs: *Inputs, gpa: std.mem.Allocator) void {
        assert(inputs.bytes.len > 0);
        assert(inputs.children_count <= max_recursions);
        gpa.free(inputs.lean_xmss);
        gpa.free(inputs.lean_sphincs);
        gpa.free(inputs.blobs);
        if (inputs.matrix) |matrix| gpa.destroy(matrix);
        gpa.free(inputs.proof_storage);
        gpa.free(inputs.bytes);
    }
};

const Reader = struct {
    bytes: []const u8,
    at: u64 = 0,

    fn take(reader: *Reader, count: u64) ![]const u8 {
        assert(reader.at <= reader.bytes.len);
        if (reader.bytes.len - reader.at < count) return error.InputsDump;
        const result = reader.bytes[@intCast(reader.at)..][0..@intCast(count)];
        reader.at += count;
        assert(result.len == count);
        return result;
    }

    fn word(reader: *Reader) !u32 {
        const bytes = try reader.take(4);
        assert(bytes.len == 4);
        assert(reader.at >= 4);
        return std.mem.readInt(u32, bytes[0..4], .little);
    }
};

/// The inputs of workload `name`.
pub fn inputs_read(
    target: *Inputs,
    gpa: std.mem.Allocator,
    guest: *const Guest,
    name: []const u8,
) !void {
    var path_buffer: [128]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buffer, "generated/workloads/{s}/inputs.bin", .{name});
    target.bytes = try vectors.read(gpa, path);
    var reader: Reader = .{ .bytes = target.bytes };
    target.log_inv_rate = try reader.word();
    target.lean_xmss = try gpa.alloc(aggregation.RawLeanXmss, try reader.word());
    for (target.lean_xmss) |*raw| {
        raw.public_key = .from_bytes((try reader.take(lean_xmss.public_key_bytes))[0..32]);
        raw.message = (try reader.take(lean_xmss.message_bytes))[0..32].*;
        const signature = try reader.take(lean_xmss.signature_bytes);
        raw.signature.from_bytes(signature[0..lean_xmss.signature_bytes]);
    }
    target.lean_sphincs = try gpa.alloc(aggregation.RawLeanSphincs, try reader.word());
    for (target.lean_sphincs) |*raw| {
        raw.public_key = .from_bytes((try reader.take(lean_sphincs.public_key_bytes))[0..32]);
        raw.message = (try reader.take(lean_sphincs.message_bytes))[0..32].*;
        const signature = try reader.take(lean_sphincs.signature_bytes);
        raw.signature.from_bytes(signature[0..lean_sphincs.signature_bytes]);
    }
    target.blobs = try gpa.alloc(da.Blob, try reader.word());
    for (target.blobs) |*blob| @memcpy(std.mem.asBytes(blob), try reader.take(@sizeOf(da.Blob)));
    target.matrix = null;
    if (target.blobs.len > 0) {
        target.matrix = try gpa.create(da.BlobMatrix);
        try target.matrix.?.init(target.blobs);
    }
    target.children_count = try reader.word();
    try std.testing.expect(target.children_count <= max_recursions);
    target.proof_storage = try gpa.alloc(verifier.Proof.Storage, target.children_count);
    for (0..target.children_count) |index| try child_read(target, guest, &reader, @intCast(index));
    try std.testing.expectEqual(target.bytes.len, reader.at);
    assert(target.lean_xmss.len + target.lean_sphincs.len <= reader.at);
}

fn child_read(target: *Inputs, guest: *const Guest, reader: *Reader, index: u32) !void {
    assert(index < max_recursions);
    const claims_bytes = try reader.take(try reader.word());
    const proof_bytes = try reader.take(try reader.word());
    const claims = AggregateClaims.from_bytes(claims_bytes) orelse return error.InputsDump;
    const proof = &target.proofs[index];
    if (!proof.from_bytes(guest, &target.proof_storage[index], proof_bytes)) {
        return error.InputsDump;
    }
    target.children[index] = .{ .claims = claims, .proof = proof };
    assert(proof.bytecode_point_count == guest.bytecode_vars);
}

/// The streams as `streams.bin` lays them out, into the front of `target`.
pub fn streams_bytes(streams: []const isa.Stream, target: []u8) ![]u8 {
    assert(streams.len <= aggregation.hints.names_count);
    var writer: std.Io.Writer = .fixed(target);
    try writer.writeInt(u32, @intCast(streams.len), .little);
    for (streams) |*stream| {
        try writer.writeInt(u32, @intCast(stream.name.len), .little);
        try writer.writeAll(stream.name);
        try writer.writeInt(u32, @intCast(stream.entry_ends.len), .little);
        for (0..stream.entry_ends.len) |index| {
            const entry = stream.entry(@intCast(index));
            try writer.writeInt(u32, @intCast(entry.len), .little);
            for (entry) |value| try writer.writeAll(&value.to_bytes());
        }
    }
    assert(writer.end <= target.len);
    return writer.buffered();
}

/// Where `streams` first differs from the streams of `expected`'s bytes, printed, for a failure
/// to point at.
pub fn streams_diff(
    gpa: std.mem.Allocator,
    streams: []const isa.Stream,
    expected: []const u8,
) !void {
    assert(expected.len >= 4);
    var storage: isa.dump.StreamsStorage = .{
        .streams = try gpa.alloc(isa.Stream, 64),
        .entry_ends = try gpa.alloc(u32, 1 << 20),
        .values = try gpa.alloc(E, 1 << 20),
        .name_bytes = try gpa.alloc(u8, 1 << 12),
    };
    defer {
        gpa.free(storage.streams);
        gpa.free(storage.entry_ends);
        gpa.free(storage.values);
        gpa.free(storage.name_bytes);
    }
    const loaded = try isa.dump.load_streams(&storage, expected);
    for (loaded, 0..) |*want, index| {
        if (index >= streams.len) return std.debug.print("missing stream {s}\n", .{want.name});
        const got = &streams[index];
        if (!std.mem.eql(u8, want.name, got.name)) {
            const names = .{ index, got.name, want.name };
            return std.debug.print("stream {d}: {s}, expected {s}\n", names);
        }
        if (want.entry_ends.len != got.entry_ends.len) {
            return std.debug.print("{s}: {d} entries, expected {d}\n", .{
                want.name, got.entry_ends.len, want.entry_ends.len,
            });
        }
        for (0..want.entry_ends.len) |entry| {
            const a = got.entry(@intCast(entry));
            const b = want.entry(@intCast(entry));
            const bytes_a = std.mem.sliceAsBytes(a);
            const same = a.len == b.len and std.mem.eql(u8, bytes_a, std.mem.sliceAsBytes(b));
            if (!same) return std.debug.print("{s}: entry {d} differs\n", .{ want.name, entry });
        }
    }
    if (streams.len != loaded.len) {
        std.debug.print("{d} streams, expected {d}\n", .{ streams.len, loaded.len });
    }
}

/// The test blobs of `rows` rows: symbols from `seed`'s stream. Upstream: `da_rows`, which
/// draws them from `StdRng`.
pub fn blobs_fill(blobs: []da.Blob, seed: u64) void {
    assert(blobs.len > 0);
    assert(blobs.len <= da.da_max_rows);
    const symbols: [*]da.Symbol = @ptrCast(blobs.ptr);
    da.encode.test_symbols(symbols[0 .. blobs.len * da.blob_symbols], seed);
}

comptime {
    assert(builtin.cpu.arch.endian() == .little);
}
