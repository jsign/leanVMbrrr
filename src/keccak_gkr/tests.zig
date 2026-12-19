//! The reduction against upstream's: every case `oracle/src/bin/keccak_gkr.rs` exports, at one
//! worker and at several; whole batch proofs through the verifier; and upstream's own tests.
//!
//! Upstream: `crates/prover/keccak_gkr/src/tests.rs`, and the tests of `witness.rs`.

const std = @import("std");
const builtin = @import("builtin");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const multilinear = @import("../primitives/multilinear.zig");
const positions = @import("../primitives/positions.zig");
const testing = @import("../primitives/testing.zig");
const verifier = @import("../verifier/verifier.zig");
const verifier_keccak = @import("../verifier/keccak_gkr.zig");
const verifier_transcript = @import("../verifier/transcript.zig");
const ProverState = @import("../prover/transcript.zig");
const Pool = @import("../parallel/pool.zig");
const Arena = @import("../memory/arena.zig");
const reduction = @import("keccak_gkr.zig");
const assert = stdx.assert;
const E = field.E;
const K = field.K;
const Digest = keccak.Digest;
const Shape = reduction.Shape;
const State = reduction.State;
const Witness = reduction.Witness;
const Opening = reduction.Opening;
const OutputClaim = reduction.OutputClaim;
const Reader = testing.Reader;

const state_lanes = keccak.state_lanes;
const bits = verifier_keccak.bits;
const lane_bits = verifier_keccak.lane_bits;
/// What a test's arena holds: the largest case's scratch, at the most workers a test runs.
const arena_bytes = 64 * 1024 * 1024;
/// The worker counts every case runs at: the proof's bytes are the same at each. Scalar field
/// arithmetic is slow without optimization, so a Debug build runs fewer.
const worker_counts: []const u32 = if (builtin.mode == .debug) &.{ 1, 3 } else &.{ 1, 3, 8 };
/// Stream bytes before the reduction in a reduction case: the output value alone (24 bytes).
const reduction_prefix_bytes: u32 = @sizeOf(E);
/// And in a batch proof: the 32-byte root, OOD value (24 bytes), and output value (24 bytes).
const batch_prefix_bytes: u32 = 32 + 2 * @sizeOf(E);

comptime {
    assert(reduction_prefix_bytes == 24);
    assert(batch_prefix_bytes == 80);
}

/// One reduction case, read out of its vector.
const Case = struct {
    shape: Shape,
    instances: u64,
    iv: Digest,
    public_input: Digest,
    inputs: []const State,
    committed: []const K,
    instance: []const E,
    lanes: *const [lane_bits]E,
    block_weights: []const E,
    value: E,
    stream: []const E,
    opening_point: []const E,
    opening_slices: *const [64]E,

    fn read(reader: *Reader) Case {
        const instances = reader.word();
        const depth: u32 = @intCast(reader.word());
        const shape = Shape.init(instances, depth);
        assert(reader.word() == shape.n_log);
        assert(reader.word() == shape.stack_log());
        var case: Case = undefined;
        case.shape = shape;
        case.instances = instances;
        case.iv = digest(reader.words_slice(4));
        case.public_input = digest(reader.words_slice(4));
        case.inputs = @ptrCast(reader.words_slice(state_lanes * instances));
        case.committed = reader.elements_k(@as(u64, 1) << @intCast(shape.stack_log()));
        case.instance = reader.elements(shape.n_log);
        case.lanes = reader.elements(lane_bits)[0..lane_bits];
        case.block_weights = reader.elements(reader.count());
        case.value = reader.element();
        case.stream = reader.elements(reader.count());
        case.opening_point = reader.elements(reader.count());
        case.opening_slices = reader.elements(64)[0..64];
        assert(case.inputs.len == instances);
        return case;
    }
};

fn digest(words: []const u64) Digest {
    assert(words.len == 4);
    var result: Digest = undefined;
    for (0..4) |i| std.mem.writeInt(u64, result.bytes[8 * i ..][0..8], words[i], .little);
    assert(std.mem.eql(u64, &result.words(), words));
    return result;
}

/// What a case runs on, taken once: the pool, the arena and the buffers the caller owns.
const Harness = struct {
    gpa: std.mem.Allocator,
    pool: Pool,
    arena: Arena,

    fn init(harness: *Harness, gpa: std.mem.Allocator, worker_count: u32) !void {
        harness.gpa = gpa;
        try harness.pool.init(.{ .worker_count = worker_count });
        errdefer harness.pool.deinit();
        try harness.arena.init(.{ .bytes = arena_bytes });
        assert(harness.arena.used == 0);
        assert(harness.pool.worker_count == worker_count);
    }

    fn deinit(harness: *Harness) void {
        // Every function released what it pushed.
        assert(harness.arena.used == 0);
        assert(harness.arena.used_max > 0);
        harness.arena.deinit();
        harness.pool.deinit();
    }
};

/// The committed block and the witness of a case's inputs, its spare slots the case's.
const Built = struct {
    committed: []K,
    blocks: []align(64) u64,
    witness: Witness,

    fn init(built: *Built, harness: *Harness, case: *const Case) !void {
        const shape = case.shape;
        const gpa = harness.gpa;
        built.committed = try gpa.alloc(K, case.committed.len);
        errdefer gpa.free(built.committed);
        const blocks_words = Witness.blocks_words(shape, case.instances);
        built.blocks = try gpa.alignedAlloc(u64, .fromByteUnits(64), blocks_words);
        @memset(built.committed, .{ .word = 0 });
        harness.arena.used_max = harness.arena.used;
        built.witness.generate(&harness.pool, &harness.arena, .{
            .shape = shape,
            .inputs = case.inputs,
            .committed = built.committed,
            .blocks = built.blocks,
        });
        const witness_bytes = Witness.arena_bytes(harness.pool.worker_count);
        try std.testing.expect(harness.arena.used_max <= harness.arena.used + witness_bytes);
        const states = shape.slots() * shape.n();
        const expected: []const u64 = @ptrCast(case.committed[0..states]);
        try std.testing.expectEqualSlices(u64, expected, @ptrCast(built.committed[0..states]));
        @memcpy(built.committed[states..], case.committed[states..]);
        assert(built.witness.written == stdx.div_ceil(case.instances, reduction.witness.block));
    }

    fn deinit(built: *Built, gpa: std.mem.Allocator) void {
        assert(built.blocks.len % reduction.witness.block_witness_words == 0);
        assert(built.committed.len >= built.witness.shape.slots() * built.witness.shape.n());
        gpa.free(built.blocks);
        gpa.free(built.committed);
        built.* = undefined;
    }
};

/// Stream bytes capacity for the reduction of `shape` and `prefix_bytes`.
fn stream_capacity_bytes(shape: Shape, prefix_bytes: u32) u32 {
    const scalars = verifier_keccak.stream_scalars(shape.keccak_shape());
    const result = 2 * (prefix_bytes + scalars * @sizeOf(E));
    assert(result > prefix_bytes);
    return result;
}

/// Bit weights for a lane point: `lanes[j / 64] * x^(j % 64)`.
fn lane_bit_weights(lane_point: *const [lane_bits]E, target: *[bits]E) void {
    var lanes: [1 << lane_bits]E = undefined;
    multilinear.eq_table_serial(lane_point, &lanes);
    for (target, 0..) |*weight, j| {
        weight.* = lanes[j / 64].multiply_k(.{ .word = @as(u64, 1) << @intCast(j % 64) });
    }
    assert(target[0].equal(lanes[0]));
    assert(target.len == bits);
}

/// True output claim value for `inputs` at `instance` and `lane_point`.
fn output_value_of_inputs(
    gpa: std.mem.Allocator,
    shape: Shape,
    options: struct {
        inputs: []const State,
        instance: []const E,
        lane_point: *const [lane_bits]E,
    },
) !E {
    assert(options.instance.len == shape.n_log);
    assert(options.inputs.len <= shape.n());
    var lanes: [1 << lane_bits]E = undefined;
    multilinear.eq_table_serial(options.lane_point, &lanes);
    const eq = try gpa.alloc(E, shape.n());
    defer gpa.free(eq);
    multilinear.eq_table_serial(options.instance, eq);
    var padding: State = @splat(0);
    keccak.keccak_f(&padding);
    var acc = E.zero;
    for (eq, 0..) |weight, i| {
        var output = padding;
        if (i < options.inputs.len) {
            output = options.inputs[i];
            keccak.keccak_f(&output);
        }
        var word = E.zero;
        for (lanes[0..state_lanes], output) |lane_w, w| {
            word = word.add(lane_w.multiply_k(.{ .word = w }));
        }
        acc = acc.add(weight.multiply(word));
    }
    return acc;
}

fn elements_all_zero(values: []const E) bool {
    assert(values.len > 0);
    for (values) |value| {
        if (!value.equal(E.zero)) return false;
    }
    assert(values[0].equal(E.zero));
    return true;
}

/// Decode a little-endian stream of `E` elements and compare against `expected`.
fn expect_stream_elements(expected: []const E, bytes: []const u8) !void {
    try std.testing.expectEqual(expected.len * @sizeOf(E), bytes.len);
    for (expected, 0..) |want, i| {
        const got = E.from_bytes(bytes[i * @sizeOf(E) ..][0..@sizeOf(E)]);
        try std.testing.expectEqual(want, got);
    }
}

/// The reduction of a case on its own transcript, compared with upstream's: the committed lanes,
/// the instance, the stream and the opening. Then the verifier reads the stream back when
/// `block_weights` are all zero.
fn run_case(harness: *Harness, case: *const Case) !void {
    const gpa = harness.gpa;
    const shape = case.shape;
    assert(case.instance.len == shape.n_log);
    assert(case.stream.len > 1);
    var built: Built = undefined;
    try built.init(harness, case);
    defer built.deinit(gpa);
    const stream = try gpa.alloc(u8, stream_capacity_bytes(shape, reduction_prefix_bytes));
    defer gpa.free(stream);

    var state: ProverState = undefined;
    state.init(.{
        .fiat_shamir_iv = case.iv,
        .public_input = case.public_input,
        .stream = stream,
        .pool = &harness.pool,
    });
    var instance: [constants.table_log_max]E = undefined;
    state.samples(instance[0..shape.n_log]);
    try testing.expect_elements(case.instance, instance[0..shape.n_log]);
    var lanes: [lane_bits]E = undefined;
    state.samples(&lanes);
    try testing.expect_elements(case.lanes, &lanes);
    const computed_value = try output_value_of_inputs(gpa, shape, .{
        .inputs = case.inputs,
        .instance = instance[0..shape.n_log],
        .lane_point = &lanes,
    });
    try std.testing.expectEqual(case.value, computed_value);
    state.add_scalar(case.value);
    var weights: [bits]E = undefined;
    lane_bit_weights(&lanes, &weights);
    const output: OutputClaim = .{
        .instance = instance[0..shape.n_log],
        .weights = &weights,
        .value = case.value,
        .block_weights = case.block_weights,
    };
    var opening: Opening = undefined;
    harness.arena.used_max = harness.arena.used;
    built.witness.prove(&harness.pool, &harness.arena, &state, .{
        .committed = built.committed,
        .output = &output,
    }, &opening);
    const bound = reduction.prove_arena_bytes(shape, harness.pool.worker_count);
    try std.testing.expect(harness.arena.used_max <= harness.arena.used + bound);

    try expect_stream_elements(case.stream, state.stream_bytes());
    try testing.expect_elements(case.opening_point, opening.point_slice());
    try testing.expect_elements(case.opening_slices, &opening.slices);
    if (elements_all_zero(case.block_weights)) {
        try verify_stream(gpa, case, state.stream_bytes(), &opening);
    }
}

/// The verifier's `verify_keccak` over the stream: it accepts, and leaves the same opening.
fn verify_stream(
    gpa: std.mem.Allocator,
    case: *const Case,
    stream_bytes: []const u8,
    opening: *const Opening,
) !void {
    const shape = case.shape;
    assert(stream_bytes.len > 65 * @sizeOf(E));
    assert(opening.point_count == shape.stack_log());
    const storage = try gpa.create(verifier_transcript.ReadStorage);
    defer gpa.destroy(storage);
    var transcript: verifier_transcript.Transcript = undefined;
    transcript.init(stream_bytes, &.{
        .fiat_shamir_iv = case.iv,
        .public_input = case.public_input,
        .checked = true,
        .storage = storage,
    });
    var instance: [constants.table_log_max]E = undefined;
    transcript.samples(instance[0..shape.n_log]);
    var lanes: [lane_bits]E = undefined;
    transcript.samples(&lanes);
    const output_value = try transcript.next_scalar();
    var weights: [bits]E = undefined;
    lane_bit_weights(&lanes, &weights);
    const memory = try gpa.create(verifier_keccak.Memory);
    defer gpa.destroy(memory);
    const verified = try verifier_keccak.verify_keccak(memory, &transcript, shape.keccak_shape(), .{
        .instance = instance[0..shape.n_log],
        .output = &weights,
        .output_value = output_value,
        .inputs = &.{},
        .input_value = E.zero,
    });
    _ = try transcript.finish();
    try testing.expect_elements(opening.point_slice(), verified.point);
    try testing.expect_elements(&opening.slices, verified.slices);
}

/// The cases a Debug build runs: scalar field arithmetic is slow without optimization.
const cases_debug = [_][]const u8{
    "reduction_d12_n512.bin",
    "reduction_d12_n1024_bw.bin",
    "reduction_d24_n300.bin",
};
const cases_all = [_][]const u8{
    "reduction_d12_n512.bin",
    "reduction_d12_n1024.bin",
    "reduction_d12_n1024_bw.bin",
    "reduction_d12_n4096.bin",
    "reduction_d12_n1024_zero.bin",
    "reduction_d12_n2600.bin",
    "reduction_d12_n0.bin",
    "reduction_d6_n1100.bin",
    "reduction_d8_n600.bin",
    "reduction_d24_n300.bin",
    "reduction_d1_n300.bin",
};

test "keccak gkr: the committed lanes, the stream and the opening are upstream's" {
    const gpa = std.testing.allocator;
    const names = if (builtin.mode == .debug) &cases_debug else &cases_all;
    for (worker_counts) |worker_count| {
        var harness: Harness = undefined;
        try harness.init(gpa, worker_count);
        defer harness.deinit();
        for (names) |name| {
            var path_buffer: [128]u8 = undefined;
            const path = try std.fmt.bufPrint(&path_buffer, "generated/keccak_gkr/{s}", .{name});
            var reader = try Reader.open(gpa, path);
            defer reader.close(gpa);
            const case = Case.read(&reader);
            try reader.expect_end();
            run_case(&harness, &case) catch |err| {
                std.debug.print("keccak gkr: {s} at {d} workers\n", .{ name, worker_count });
                return err;
            };
        }
    }
}

/// One whole batch proof, read out of its vector.
const Batch = struct {
    shape: Shape,
    instances: u64,
    log_inv_rate: u64,
    iv: Digest,
    inputs: []const State,
    committed: []const K,
    proof_bytes: []const u8,

    fn read(reader: *Reader) Batch {
        const instances = reader.word();
        const depth: u32 = @intCast(reader.word());
        const shape = Shape.init(instances, depth);
        assert(reader.word() == shape.n_log);
        assert(reader.word() == shape.stack_log());
        var batch: Batch = undefined;
        batch.shape = shape;
        batch.instances = instances;
        batch.log_inv_rate = reader.word();
        batch.iv = digest(reader.words_slice(4));
        batch.inputs = @ptrCast(reader.words_slice(state_lanes * instances));
        batch.committed = reader.elements_k(@as(u64, 1) << @intCast(shape.stack_log()));
        batch.proof_bytes = reader.bytes(reader.word());
        assert(batch.inputs.len == instances);
        return batch;
    }

    fn keccak_batch(batch: *const Batch) verifier.KeccakBatch {
        assert(batch.log_inv_rate >= constants.log_inv_rate_min);
        assert(batch.shape.n_log >= constants.keccak_steps_log_min);
        return .{
            .fiat_shamir_iv = &batch.iv.bytes,
            .log_steps = batch.shape.n_log,
            .depth = batch.shape.depth,
            .log_inv_rate = batch.log_inv_rate,
        };
    }

    /// The public input `verify_keccak_batch` seeds its transcript with: the shape and the rate.
    fn public_input(batch: *const Batch) Digest {
        const shape = batch.shape;
        const words = [4]u64{ shape.n_log, shape.depth, batch.log_inv_rate, 0 };
        assert(words[0] >= constants.keccak_steps_log_min);
        assert(words[3] == 0);
        return digest(&words);
    }
};

/// The Keccak check that rejects a change to scalar `at` after the 32-byte root in a batch proof
/// (scalar 0 is `ood_value`, scalar 1 is `output_value`, scalar 2 is `committed_value`, then the
/// layers, then the opening). Upstream: `keccak_check` of `tests.rs`.
fn keccak_check(shape: Shape, at: u64) ?verifier.Error {
    const product_bits = verifier_keccak.product_bits;
    const layer = product_bits +
        2 * (shape.pack_vars() + shape.segment_log()) +
        3 * verifier_keccak.local_bits + 3;
    const committed: u64 = 2;
    const layers = committed + 1;
    const opening = layers + shape.depth * layer;
    const slices = opening + 2 * shape.stack_log();
    assert(layer > product_bits);
    if (at == committed) return error.KeccakProduct;
    if (at >= layers and at < opening) {
        const in_layer = (at - layers) % layer;
        if (in_layer < product_bits) return error.KeccakProduct;
        const evaluations = layer - 3;
        if (in_layer >= evaluations and in_layer < evaluations + 3) return error.KeccakLayer;
    }
    if (at >= slices and at < slices + 64) return error.KeccakOpening;
    return null;
}

/// `verify_keccak_batch` accepts the proof, and rejects it with any one scalar changed: in the
/// reduction, with the check upstream names.
fn verify_batch(gpa: std.mem.Allocator, batch: *const Batch) !void {
    assert(batch.proof_bytes.len > 0);
    assert(batch.shape.stack_log() >= constants.stack_log_min);
    const limits: verifier.Limits = .{};
    const memory_bytes = verifier.Memory.size(limits);
    const memory_buffer = try gpa.alignedAlloc(u8, .of(verifier.Memory), memory_bytes);
    defer gpa.free(memory_buffer);
    const memory = verifier.Memory.init(memory_buffer, limits);
    try verifier.verify_keccak_batch(memory, batch.keccak_batch(), batch.proof_bytes);

    const reduction_scalars: u64 = 2 + verifier_keccak.stream_scalars(batch.shape.keccak_shape());
    const reduction_end: u64 = 32 + reduction_scalars * @sizeOf(E);
    assert(batch.proof_bytes.len >= reduction_end);
    const bad = try gpa.alloc(u8, batch.proof_bytes.len);
    defer gpa.free(bad);
    @memcpy(bad, batch.proof_bytes);

    var checked: u32 = 0;
    var at: u64 = 0;
    while (at < reduction_scalars) : (at += reduction_scalars / 31 + 1) {
        const byte_pos: usize = @intCast(32 + @sizeOf(E) * at);
        bad[byte_pos] ^= 1;
        defer bad[byte_pos] ^= 1;
        const verdict = verifier.verify_keccak_batch(memory, batch.keccak_batch(), bad);
        try std.testing.expect(std.meta.isError(verdict));
        if (keccak_check(batch.shape, at)) |expected| {
            try std.testing.expectError(expected, verdict);
            checked += 1;
        }
    }
    var byte: u64 = reduction_end;
    while (byte < bad.len) : (byte += bad.len / 31 + 1) {
        bad[@intCast(byte)] ^= 1;
        defer bad[@intCast(byte)] ^= 1;
        const verdict = verifier.verify_keccak_batch(memory, batch.keccak_batch(), bad);
        try std.testing.expect(std.meta.isError(verdict));
    }
    // Some of the changes land where the reduction's checks meet them.
    try std.testing.expect(checked >= 3);
}

/// The reduction inside a batch proof, run on the same transcript: the commitment's root and OOD
/// sample, the instance, lane point and output value, then ours, which must match the proof's
/// prefix byte-for-byte.
fn reprove_batch(harness: *Harness, batch: *const Batch) !void {
    const gpa = harness.gpa;
    const shape = batch.shape;
    const expected_bytes: u32 = batch_prefix_bytes +
        verifier_keccak.stream_scalars(shape.keccak_shape()) * @sizeOf(E);
    assert(batch.proof_bytes.len >= expected_bytes);
    assert(batch.committed.len == @as(u64, 1) << @intCast(shape.stack_log()));
    const case = batch_case(batch);
    var built: Built = undefined;
    try built.init(harness, &case);
    defer built.deinit(gpa);
    const stream = try gpa.alloc(u8, stream_capacity_bytes(shape, batch_prefix_bytes));
    defer gpa.free(stream);
    var state: ProverState = undefined;
    state.init(.{
        .fiat_shamir_iv = case.iv,
        .public_input = case.public_input,
        .stream = stream,
        .pool = &harness.pool,
    });
    const root: Digest = .{ .bytes = batch.proof_bytes[0..32].* };
    state.add_root(&root);
    var ood_point: [constants.stack_log_max]E = undefined;
    state.samples(ood_point[0..shape.stack_log()]);
    const ood_value = multilinear.mle_eval_par(
        &harness.pool,
        &harness.arena,
        built.committed[0..shape.committed_len()],
        ood_point[0..shape.stack_log()],
    );
    try std.testing.expectEqual(E.from_bytes(batch.proof_bytes[32..56]), ood_value);
    state.add_scalar(ood_value);
    var instance: [constants.table_log_max]E = undefined;
    state.samples(instance[0..shape.n_log]);
    var lanes: [lane_bits]E = undefined;
    state.samples(&lanes);
    const output_value = try output_value_of_inputs(gpa, shape, .{
        .inputs = batch.inputs,
        .instance = instance[0..shape.n_log],
        .lane_point = &lanes,
    });
    try std.testing.expectEqual(E.from_bytes(batch.proof_bytes[56..80]), output_value);
    state.add_scalar(output_value);
    var weights: [bits]E = undefined;
    lane_bit_weights(&lanes, &weights);
    const zero_block_weights = try gpa.alloc(E, @as(u64, 64) << @intCast(shape.slot_log()));
    defer gpa.free(zero_block_weights);
    @memset(zero_block_weights, E.zero);
    const output: OutputClaim = .{
        .instance = instance[0..shape.n_log],
        .weights = &weights,
        .value = output_value,
        .block_weights = zero_block_weights,
    };
    var opening: Opening = undefined;
    built.witness.prove(&harness.pool, &harness.arena, &state, .{
        .committed = built.committed,
        .output = &output,
    }, &opening);
    const expected = batch.proof_bytes[0..expected_bytes];
    try std.testing.expectEqualSlices(u8, expected, state.stream_bytes());
}

fn batch_case(batch: *const Batch) Case {
    assert(batch.inputs.len == batch.instances);
    assert(batch.committed.len == @as(u64, 1) << @intCast(batch.shape.stack_log()));
    return .{
        .shape = batch.shape,
        .instances = batch.instances,
        .iv = batch.iv,
        .public_input = batch.public_input(),
        .inputs = batch.inputs,
        .committed = batch.committed,
        .instance = &.{},
        .lanes = undefined,
        .block_weights = &.{},
        .value = E.zero,
        .stream = &.{},
        .opening_point = &.{},
        .opening_slices = undefined,
    };
}

const batches = [_][]const u8{ "batch_d12_n1024.bin", "batch_d8_n600.bin" };

test "keccak gkr: whole batch proofs verify, and the reduction in them is ours" {
    const gpa = std.testing.allocator;
    const names = if (builtin.mode == .debug) batches[0..1] else batches[0..];
    for (names) |name| {
        var path_buffer: [128]u8 = undefined;
        const path = try std.fmt.bufPrint(&path_buffer, "generated/keccak_gkr/{s}", .{name});
        var reader = try Reader.open(gpa, path);
        defer reader.close(gpa);
        const batch = Batch.read(&reader);
        try reader.expect_end();
        try verify_batch(gpa, &batch);

        for (worker_counts) |worker_count| {
            var harness: Harness = undefined;
            try harness.init(gpa, worker_count);
            defer harness.deinit();
            reprove_batch(&harness, &batch) catch |err| {
                std.debug.print("keccak gkr: {s} at {d} workers\n", .{ name, worker_count });
                return err;
            };
        }
    }
}

// Upstream: `transpose_swaps_rows_and_columns` of `witness.rs`.
test "keccak gkr: transpose64 swaps rows and columns" {
    var state: u64 = 8;
    var a: [64]u64 = undefined;
    for (&a) |*row| row.* = testing.next_word(&state);
    var t = a;
    reduction.witness.transpose64(&t);
    for (0..64) |r| {
        for (0..64) |c| {
            try std.testing.expectEqual((a[r] >> @intCast(c)) & 1, (t[c] >> @intCast(r)) & 1);
        }
    }
}

/// The inputs of the tests that draw their own: random states.
fn random_inputs(gpa: std.mem.Allocator, count: u64, seed: u64) ![]State {
    const inputs = try gpa.alloc(State, count);
    var state = seed;
    for (inputs) |*input| {
        for (input) |*lane| lane.* = testing.next_word(&state);
    }
    assert(inputs.len == count);
    assert(state != seed or count == 0);
    return inputs;
}

// Upstream: `committed_states_follow_the_permutation` of `witness.rs`.
test "keccak gkr: the committed states follow the permutation" {
    const gpa = std.testing.allocator;
    var harness: Harness = undefined;
    try harness.init(gpa, 3);
    defer harness.deinit();
    const inputs = try random_inputs(gpa, 1100, 9);
    defer gpa.free(inputs);
    const shape = Shape.init(inputs.len, 8);
    const n = shape.n();
    const states = try gpa.alloc(K, shape.slots() * n);
    defer gpa.free(states);
    reduction.commit_states(&harness.pool, &harness.arena, shape, inputs, states);

    var x: u64 = 0;
    while (x < n) : (x += 37) {
        const input: State = if (x < inputs.len) inputs[x] else @splat(0);
        for (0..state_lanes) |lane| {
            try std.testing.expectEqual(input[lane], states[lane * n + x].word);
        }
        // The state after 16 rounds, bit by bit.
        var bits_state: [bits]bool = undefined;
        for (&bits_state, 0..) |*bit, j| bit.* = (input[j / 64] >> @intCast(j % 64)) & 1 == 1;
        for (1..17) |round| {
            var u: [bits]bool = undefined;
            positions.linear(bool, &bits_state, &u, xor_bits);
            for (&bits_state, 0..) |*bit, index| {
                const j: u32 = @intCast(index);
                const b = u[verifier_keccak.along(j, 1)];
                const c = u[verifier_keccak.along(j, 2)];
                const chi = u[j] != (!b and c);
                bit.* = chi != (j < 64 and positions.iota_bit(@intCast(round), j));
            }
        }
        for (0..state_lanes) |lane| {
            var word: u64 = 0;
            for (0..64) |z| {
                word |= @as(u64, @intFromBool(bits_state[64 * lane + z])) << @intCast(z);
            }
            try std.testing.expectEqual(word, states[(2 * state_lanes + lane) * n + x].word);
        }
    }
}

fn xor_bits(a: bool, b: bool) bool {
    assert(@intFromBool(a) <= 1);
    assert(@intFromBool(b) <= 1);
    return a != b;
}

/// The stream and opening of the reduction of `inputs` on a transcript seeded from a label, the
/// output claim bound first, with `witness_built` standing for the committed block.
fn label_stream(harness: *Harness, options: struct {
    shape: Shape,
    inputs: []const State,
    committed: []const K,
    witness: *const Witness,
    stream: []u8,
}, opening: *Opening) !u32 {
    const shape = options.shape;
    var state: ProverState = undefined;
    state.init(.{
        .fiat_shamir_iv = keccak.keccak256("keccak-gkr-test"),
        .public_input = Digest.zero,
        .stream = options.stream,
        .pool = &harness.pool,
    });
    var instance: [constants.table_log_max]E = undefined;
    state.samples(instance[0..shape.n_log]);
    var lanes: [lane_bits]E = undefined;
    state.samples(&lanes);
    const output_value = try output_value_of_inputs(harness.gpa, shape, .{
        .inputs = options.inputs,
        .instance = instance[0..shape.n_log],
        .lane_point = &lanes,
    });
    state.add_scalar(output_value);
    var weights: [bits]E = undefined;
    lane_bit_weights(&lanes, &weights);
    const zero_block_weights = try harness.gpa.alloc(E, @as(u64, 64) << @intCast(shape.slot_log()));
    defer harness.gpa.free(zero_block_weights);
    @memset(zero_block_weights, E.zero);
    const output: OutputClaim = .{
        .instance = instance[0..shape.n_log],
        .weights = &weights,
        .value = output_value,
        .block_weights = zero_block_weights,
    };
    options.witness.prove(&harness.pool, &harness.arena, &state, .{
        .committed = options.committed,
        .output = &output,
    }, opening);
    assert(state.stream_len > reduction_prefix_bytes);
    assert(state.stream_len <= options.stream.len);
    return state.stream_len;
}

// Upstream: `padding_proves_as_the_blocks_it_stands_for` of `tests.rs`. The dense witness runs
// every block, the padding ones included, from the committed inputs.
test "keccak gkr: padding proves as the blocks it stands for" {
    const gpa = std.testing.allocator;
    var harness: Harness = undefined;
    try harness.init(gpa, 3);
    defer harness.deinit();
    const shapes_all = [_][2]u32{
        .{ 0, 12 }, .{ 300, 24 }, .{ 1100, 8 }, .{ 2600, 12 }, .{ 4700, 6 },
    };
    const shapes = if (builtin.mode == .debug) shapes_all[0..1] else shapes_all[0..];
    for (shapes, 0..) |instances_depth, index| {
        const inputs = try random_inputs(gpa, instances_depth[0], 79 + index);
        defer gpa.free(inputs);
        const shape = Shape.init(inputs.len, instances_depth[1]);
        const committed = try gpa.alloc(K, @as(u64, 1) << @intCast(shape.stack_log()));
        defer gpa.free(committed);
        @memset(committed, .{ .word = 0 });
        const padded_words = Witness.blocks_words(shape, inputs.len);
        const padded_blocks = try gpa.alignedAlloc(u64, .fromByteUnits(64), padded_words);
        defer gpa.free(padded_blocks);
        var padded: Witness = undefined;
        padded.generate(&harness.pool, &harness.arena, .{
            .shape = shape,
            .inputs = inputs,
            .committed = committed,
            .blocks = padded_blocks,
        });
        const dense_words = Witness.blocks_words(shape, shape.n());
        const dense_blocks = try gpa.alignedAlloc(u64, .fromByteUnits(64), dense_words);
        defer gpa.free(dense_blocks);
        var dense: Witness = undefined;
        dense.from_committed(&harness.pool, &harness.arena, .{
            .shape = shape,
            .instances = shape.n(),
            .committed = committed,
            .blocks = dense_blocks,
        });
        try std.testing.expectEqual(shape.n_blocks(), dense.written);

        const capacity = stream_capacity_bytes(shape, reduction_prefix_bytes);
        const streams = try gpa.alloc(u8, 2 * capacity);
        defer gpa.free(streams);
        var openings: [2]Opening = undefined;
        var counts: [2]u32 = undefined;
        const witnesses = [2]*const Witness{ &padded, &dense };
        for (&counts, &openings, witnesses, 0..) |*count, *opened, built, k| {
            count.* = try label_stream(&harness, .{
                .shape = shape,
                .inputs = inputs,
                .committed = committed,
                .witness = built,
                .stream = streams[k * capacity ..][0..capacity],
            }, opened);
        }
        try std.testing.expectEqual(counts[0], counts[1]);
        try std.testing.expectEqualSlices(
            u8,
            streams[0..counts[0]],
            streams[capacity..][0..counts[1]],
        );
        try testing.expect_elements(openings[0].point_slice(), openings[1].point_slice());
        try testing.expect_elements(&openings[0].slices, &openings[1].slices);
    }
}

fn state_word(built: *const Witness, round: u32, g: u64, j: u32, w: u32) u64 {
    assert(round <= keccak.rounds);
    assert(w < reduction.witness.block_words);
    const block = built.layer(round, g);
    const a = block[@as(u64, j) * reduction.witness.block_words + w];
    if (round == 0) return a;
    const b = block[@as(u64, verifier_keccak.along(j, 1)) * reduction.witness.block_words + w];
    const c = block[@as(u64, verifier_keccak.along(j, 2)) * reduction.witness.block_words + w];
    const iota: u64 = if (j < 64 and positions.iota_bit(round, j)) std.math.maxInt(u64) else 0;
    return a ^ (~b & c) ^ iota;
}

fn evaluate_claim(
    gpa: std.mem.Allocator,
    built: *const Witness,
    claim: *const reduction.protocol.Claim,
    after: bool,
) !E {
    const shape = built.shape;
    assert(claim.point_count == shape.pack_vars() + shape.segment_log());
    const eq = try gpa.alloc(E, @as(u64, 1) << @intCast(claim.point_count));
    defer gpa.free(eq);
    multilinear.eq_table_serial(claim.point_slice(), eq);
    var acc = E.zero;
    for (0..shape.segments()) |segment| {
        const round: u32 = @intCast(shape.depth * (segment + @intFromBool(after)));
        for (0..shape.n_blocks()) |g| {
            for (0..bits) |j| {
                const weight = claim.weights[j];
                if (weight.equal(E.zero)) continue;
                var inner = E.zero;
                for (0..reduction.witness.block_words) |w| {
                    const word = state_word(built, round, g, @intCast(j), @intCast(w));
                    if (word == 0) continue;
                    for (0..4) |p| {
                        const pack_idx = 4 * w + p + 32 * (g + shape.n_blocks() * segment);
                        const chunk: u16 = @truncate(word >> @intCast(16 * p));
                        for (0..16) |i| {
                            if ((chunk >> @intCast(i)) & 1 == 1) {
                                inner = inner.add(eq[pack_idx].multiply(claim.mu[i]));
                            }
                        }
                    }
                }
                acc = acc.add(inner.multiply(weight));
            }
        }
    }
    return acc;
}

fn replay_carries(
    shape: Shape,
    step: u32,
    claim: *const reduction.protocol.Claim,
    product: *const [verifier_keccak.product_bits]E,
    claim_value: E,
) bool {
    assert(step < shape.depth);
    assert(claim.point_count >= shape.pack_vars());
    var projected = E.zero;
    for (product, 0..) |coefficient, c| {
        var functional = E.zero;
        for (verifier_keccak.rmfe_project, claim.mu) |projection, weight| {
            if ((projection >> @intCast(c)) & 1 == 1) functional = functional.add(weight);
        }
        projected = projected.add(functional.multiply(coefficient));
    }
    var segments: [1 << reduction.protocol.segment_bits_max]E = undefined;
    const segment_point = claim.point_slice()[shape.pack_vars()..];
    const segment_weights = segments[0 .. @as(u64, 1) << @intCast(segment_point.len)];
    multilinear.eq_table_serial(segment_point, segment_weights);
    var iota = E.zero;
    for (segment_weights[0..shape.segments()], 0..) |weight, segment| {
        const constant = keccak.round_constants[shape.depth * (segment + 1) - step - 1];
        var flipped = E.zero;
        for (claim.weights[0..64], 0..) |position_weight, z| {
            if ((constant >> @intCast(z)) & 1 == 1) flipped = flipped.add(position_weight);
        }
        iota = iota.add(weight.multiply(flipped));
    }
    return projected.add(iota.multiply(field.sum(&claim.mu))).equal(claim_value);
}

fn replay_zero_layers(
    harness: *Harness,
    built: *const Witness,
    stream_bytes: []const u8,
    zeros: []const u32,
    expected_claim: *const reduction.protocol.Claim,
) !void {
    const shape = built.shape;
    assert(stream_bytes.len > 0);
    assert(zeros.len >= 1);
    const storage = try harness.gpa.create(verifier_transcript.ReadStorage);
    defer harness.gpa.destroy(storage);
    var transcript: verifier_transcript.Transcript = undefined;
    transcript.init(stream_bytes, &.{
        .fiat_shamir_iv = keccak.keccak256("keccak-gkr-zero-test"),
        .public_input = Digest.zero,
        .checked = true,
        .storage = storage,
    });
    var instance: [constants.table_log_max]E = undefined;
    transcript.samples(instance[0..shape.n_log]);
    var segment: [reduction.protocol.segment_bits_max]E = undefined;
    transcript.samples(segment[0..shape.segment_log()]);
    var lane: [lane_bits]E = undefined;
    transcript.samples(&lane);
    var weights: [bits]E = undefined;
    lane_bit_weights(&lane, &weights);
    var claims: [2]reduction.protocol.Claim = undefined;
    reduction.protocol.first_claim(&claims[0], .{
        .instance = instance[0..shape.n_log],
        .segment = segment[0..shape.segment_log()],
        .weights = &weights,
    });
    for (zeros) |i| claims[0].point[i] = E.zero;
    var value = try evaluate_claim(harness.gpa, built, &claims[0], true);
    for (0..shape.depth) |step| {
        const claim = &claims[step % 2];
        const next = &claims[1 - step % 2];
        value = try replay_layer(&harness.arena, &transcript, .{
            .shape = shape,
            .step = @intCast(step),
            .claim = claim,
            .value = value,
        }, next);
    }
    _ = try transcript.finish();
    const final_claim = &claims[shape.depth % 2];
    try testing.expect_elements(expected_claim.point_slice(), final_claim.point_slice());
    try testing.expect_elements(&expected_claim.mu, &final_claim.mu);
    try testing.expect_elements(&expected_claim.weights, &final_claim.weights);
    try std.testing.expect(value.equal(try evaluate_claim(harness.gpa, built, final_claim, false)));
}

fn replay_layer(
    arena: *Arena,
    transcript: *verifier_transcript.Transcript,
    options: struct {
        shape: Shape,
        step: u32,
        claim: *const reduction.protocol.Claim,
        value: E,
    },
    next: *reduction.protocol.Claim,
) !E {
    const claim = options.claim;
    assert(claim != @as(*const reduction.protocol.Claim, next));
    assert(claim.point_count > reduction.skip.skip);
    var product: [verifier_keccak.product_bits]E = undefined;
    try transcript.next_scalars(&product);
    try std.testing.expect(replay_carries(
        options.shape,
        options.step,
        claim,
        &product,
        options.value,
    ));
    const s = verifier_keccak.layer_point(transcript.sample());
    reduction.protocol.instance_weights(s, &next.mu);
    const kappa = field.sum(&next.mu);
    var value = multilinear.poly_eval(&product, s);
    next.point_count = claim.point_count;
    value = try verifier_transcript.sumcheck(
        transcript,
        .{ .claim = value, .count = 3, .equalities = claim.point_slice() },
        next.point[0..claim.point_count],
    );
    var local: [verifier_keccak.local_bits]E = undefined;
    value = try verifier_transcript.sumcheck(
        transcript,
        .{ .claim = value, .count = 4, .equalities = null },
        &local,
    );
    var t: [3]E = undefined;
    try transcript.next_scalars(&t);
    var eq_local: [1 << verifier_keccak.local_bits]E = undefined;
    multilinear.eq_table_serial(&local, &eq_local);
    var at_local = E.zero;
    for (claim.weights, 0..) |weight, j| at_local = at_local.add(eq_local[j].multiply(weight));
    const chi = kappa.multiply(t[0]).add(kappa.add(t[1]).multiply(t[2]));
    try std.testing.expect(at_local.multiply(chi).equal(value));
    const beta = transcript.sample();
    reduction.protocol.next_weights(arena, &next.weights, .{ .local = &local, .beta = beta });
    return t[0].add(beta.multiply(t[1].add(beta.multiply(t[2]))));
}

fn check_zero_coordinates(harness: *Harness, zeros: []const u32) !void {
    const gpa = harness.gpa;
    assert(zeros.len >= 1);
    const inputs = try random_inputs(gpa, 1500, 23);
    defer gpa.free(inputs);
    const shape = Shape.init(inputs.len, 2);
    const committed = try gpa.alloc(K, @as(u64, 1) << @intCast(shape.stack_log()));
    defer gpa.free(committed);
    @memset(committed, .{ .word = 0 });
    const blocks_len = Witness.blocks_words(shape, inputs.len);
    const blocks = try gpa.alignedAlloc(u64, .fromByteUnits(64), blocks_len);
    defer gpa.free(blocks);
    var built: Witness = undefined;
    built.generate(&harness.pool, &harness.arena, .{
        .shape = shape,
        .inputs = inputs,
        .committed = committed,
        .blocks = blocks,
    });
    const stream = try gpa.alloc(u8, stream_capacity_bytes(shape, reduction_prefix_bytes));
    defer gpa.free(stream);
    var state: ProverState = undefined;
    state.init(.{
        .fiat_shamir_iv = keccak.keccak256("keccak-gkr-zero-test"),
        .public_input = Digest.zero,
        .stream = stream,
        .pool = &harness.pool,
    });
    var instance: [constants.table_log_max]E = undefined;
    state.samples(instance[0..shape.n_log]);
    var segment: [reduction.protocol.segment_bits_max]E = undefined;
    state.samples(segment[0..shape.segment_log()]);
    var lane: [lane_bits]E = undefined;
    state.samples(&lane);
    const mark = harness.arena.mark();
    defer harness.arena.release(mark);
    const claim = prove_zero_layers(harness, &built, &state, .{
        .instance = instance[0..shape.n_log],
        .segment = segment[0..shape.segment_log()],
        .lane = &lane,
        .zeros = zeros,
    });
    try replay_zero_layers(harness, &built, state.stream_bytes(), zeros, claim);
}

fn prove_zero_layers(
    harness: *Harness,
    built: *const Witness,
    state: *ProverState,
    options: struct {
        instance: []const E,
        segment: []const E,
        lane: *const [lane_bits]E,
        zeros: []const u32,
    },
) *const reduction.protocol.Claim {
    const shape = built.shape;
    assert(options.zeros.len >= 1);
    const claims = harness.arena.push(reduction.protocol.Claim, 3);
    var weights: [bits]E = undefined;
    lane_bit_weights(options.lane, &weights);
    reduction.protocol.first_claim(&claims[0], .{
        .instance = options.instance,
        .segment = options.segment,
        .weights = &weights,
    });
    for (options.zeros) |i| claims[0].point[i] = E.zero;
    const rows = reduction.table.Tables.rows(shape);
    const pads_words = @as(u64, reduction.table.row_words) << @intCast(shape.segment_log());
    const tables: reduction.table.Tables = .{
        .table = harness.arena.push(u64, rows * reduction.table.row_words),
        .half = harness.arena.push(u64, rows * reduction.table.row_words / 2),
        .pads = harness.arena.push(u64, pads_words),
    };
    var claim: *const reduction.protocol.Claim = &claims[0];
    for (0..shape.depth) |step| {
        const next = &claims[1 + step % 2];
        reduction.layer.prove_layer(&harness.pool, &harness.arena, state, .{
            .witness = built,
            .step = @intCast(step),
            .claim = claim,
            .tables = &tables,
        }, next);
        claim = next;
    }
    assert(claim != &claims[0]);
    return claim;
}

// Upstream: `layers_reduce_at_zero_coordinates` of `tests.rs`.
test "keccak gkr: layers reduce at zero coordinates" {
    const gpa = std.testing.allocator;
    var harness: Harness = undefined;
    try harness.init(gpa, 1);
    defer harness.deinit();
    const y_vars = Shape.init(1500, 2).pack_vars() + Shape.init(1500, 2).segment_log();
    if (builtin.mode == .debug) {
        try check_zero_coordinates(&harness, &.{reduction.skip.skip});
        try check_zero_coordinates(&harness, &.{ reduction.skip.skip, reduction.skip.skip + 1 });
        return;
    }
    for (reduction.skip.skip..y_vars) |i| {
        try check_zero_coordinates(&harness, &.{@intCast(i)});
    }
    try check_zero_coordinates(&harness, &.{ reduction.skip.skip, reduction.skip.skip + 1 });
}
