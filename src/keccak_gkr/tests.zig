//! The reduction against upstream's: every case `oracle/src/bin/keccak_gkr.rs` exports, at one
//! worker and at several; whole batch proofs through the verifier; and upstream's own tests.
//!
//! Upstream: `crates/stable_prover/keccak_gkr/src/tests.rs`, and the tests of `witness.rs`.

const std = @import("std");
const builtin = @import("builtin");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const sponge = @import("../sponge.zig");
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
const Openings = reduction.Openings;
const OutputClaim = reduction.OutputClaim;
const Reader = testing.Reader;
const grinding_bits = sponge.grinding_bits;

const state_lanes = keccak.state_lanes;
const bits = verifier_keccak.bits;
/// What a test's arena holds: the largest case's scratch, at the most workers a test runs.
const arena_bytes = 64 * 1024 * 1024;
/// The worker counts every case runs at: the proof's bytes are the same at each. Scalar field
/// arithmetic is slow without optimization, so a Debug build runs fewer.
const worker_counts: []const u32 = if (builtin.mode == .debug) &.{ 1, 3 } else &.{ 1, 3, 8 };
/// The stream scalars before the reduction in a reduction case: the instance's nonce and the
/// output lanes.
const reduction_prefix = 1 + state_lanes;
/// And in a batch proof: the root's two scalars and the OOD sample's nonce and value first.
const batch_prefix = 4 + reduction_prefix;

comptime {
    assert(grinding_bits(constants.keccak_steps_log_min) > 0);
    assert(constants.ood_grinding_bits > 0);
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
    lanes: *const [state_lanes]E,
    stream: []const E,
    outputs: ?[]const E,
    inputs_point: []const E,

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
        case.lanes = reader.elements(state_lanes)[0..state_lanes];
        case.stream = reader.elements(reader.count());
        const has_outputs = reader.word();
        const outputs = reader.elements(reader.count());
        case.outputs = if (has_outputs == 1) outputs else null;
        case.inputs_point = reader.elements(reader.count());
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

/// The scalars a stream needs for the reduction of `shape` and what precedes it, with room for a
/// longer one to show as a failed comparison.
fn stream_capacity(shape: Shape, prefix: u32) u32 {
    const result = 2 * (prefix + verifier_keccak.stream_scalars(shape.keccak_shape()));
    assert(result > prefix);
    return result;
}

/// The reduction of a case on its own transcript, compared with upstream's: the committed lanes,
/// the instance, the stream and the openings. Then the verifier reads the stream back.
fn run_case(harness: *Harness, case: *const Case) !void {
    const gpa = harness.gpa;
    const shape = case.shape;
    assert(case.instance.len == shape.n_log);
    assert(case.stream.len > reduction_prefix);
    var built: Built = undefined;
    try built.init(harness, case);
    defer built.deinit(gpa);
    const stream = try gpa.alloc(E, stream_capacity(shape, reduction_prefix));
    defer gpa.free(stream);

    var state: ProverState = undefined;
    state.init(.{
        .fiat_shamir_iv = case.iv,
        .public_input = case.public_input,
        .stream = stream,
        .pool = &harness.pool,
    });
    state.grind(grinding_bits(shape.n_log));
    var instance: [constants.table_log_max]E = undefined;
    state.samples(instance[0..shape.n_log]);
    try testing.expect_elements(case.instance, instance[0..shape.n_log]);
    state.add_scalars(case.lanes);
    const output: OutputClaim = .{ .instance = instance[0..shape.n_log], .lanes = case.lanes.* };
    var openings: Openings = undefined;
    harness.arena.used_max = harness.arena.used;
    built.witness.prove(&harness.pool, &harness.arena, &state, .{
        .committed = built.committed,
        .output = &output,
    }, &openings);
    const bound = reduction.prove_arena_bytes(shape, harness.pool.worker_count);
    try std.testing.expect(harness.arena.used_max <= harness.arena.used + bound);

    try testing.expect_elements(case.stream, state.stream[0..state.stream_count]);
    try std.testing.expectEqual(case.outputs == null, openings.outputs() == null);
    if (case.outputs) |point| try testing.expect_elements(point, openings.outputs().?);
    try testing.expect_elements(case.inputs_point, openings.inputs());
    try verify_stream(gpa, case, &openings);
}

/// The verifier's `verify_keccak` over the stream: it accepts, and leaves the same openings, their
/// values the stream's.
fn verify_stream(gpa: std.mem.Allocator, case: *const Case, openings: *const Openings) !void {
    const shape = case.shape;
    assert(case.stream.len > reduction_prefix + 64);
    assert(openings.inputs_count == shape.stack_log());
    const proof: verifier.Proof = .{ .stream = case.stream, .merkle_openings = &.{} };
    var transcript: verifier_transcript.Transcript = undefined;
    transcript.init(&proof, &.{
        .fiat_shamir_iv = case.iv,
        .public_input = case.public_input,
        .checked = true,
    });
    try transcript.grind_check(grinding_bits(shape.n_log));
    var instance: [constants.table_log_max]E = undefined;
    transcript.samples(instance[0..shape.n_log]);
    var output: [state_lanes]E = undefined;
    try transcript.next_scalars(&output);
    const memory = try gpa.create(verifier_keccak.Memory);
    defer gpa.destroy(memory);
    const verified = try verifier_keccak.verify_keccak(memory, &transcript, shape.keccak_shape(), .{
        .instance = instance[0..shape.n_log],
        .output = &output,
    });
    try transcript.finish();
    try testing.expect_elements(openings.inputs(), verified.inputs.point);
    try testing.expect_elements(case.stream[case.stream.len - 64 ..], verified.inputs.slices);
    try std.testing.expectEqual(openings.outputs() == null, verified.outputs == null);
    if (verified.outputs) |verified_outputs| {
        try testing.expect_elements(openings.outputs().?, verified_outputs.point);
    }
}

/// The cases a Debug build runs: scalar field arithmetic is slow without optimization.
const cases_debug = [_][]const u8{
    "reduction_d12_n512.bin",
    "reduction_d24_n300.bin",
};
const cases_all = [_][]const u8{
    "reduction_d12_n512.bin",
    "reduction_d12_n1024.bin",
    "reduction_d12_n4096.bin",
    "reduction_d12_n1024_zero.bin",
    "reduction_d12_n2600.bin",
    "reduction_d12_n0.bin",
    "reduction_d6_n1100.bin",
    "reduction_d8_n600.bin",
    "reduction_d24_n300.bin",
    "reduction_d1_n300.bin",
};

test "keccak gkr: the committed lanes, the stream and the openings are upstream's" {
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

/// The true claim on the batch of `inputs`, padded with all-zero inputs, at `instance`: lane `l`
/// of every output state, as words over the instances. Upstream: `output_claim` of
/// `batch_bench.rs`, after its grind and sample.
fn output_lanes(gpa: std.mem.Allocator, shape: Shape, claim: struct {
    inputs: []const State,
    instance: []const E,
}) ![state_lanes]E {
    const inputs = claim.inputs;
    const instance = claim.instance;
    assert(instance.len == shape.n_log);
    assert(inputs.len <= shape.n());
    const eq = try gpa.alloc(E, shape.n());
    defer gpa.free(eq);
    multilinear.eq_table_serial(instance, eq);
    var padding: State = @splat(0);
    keccak.keccak_f(&padding);
    var lanes: [state_lanes]E = @splat(E.zero);
    for (eq, 0..) |weight, i| {
        var output = padding;
        if (i < inputs.len) {
            output = inputs[i];
            keccak.keccak_f(&output);
        }
        for (&lanes, output) |*lane, word| lane.* = lane.add(weight.multiply_k(.{ .word = word }));
    }
    return lanes;
}

/// The Keccak check that rejects a change to stream scalar `at` of a batch proof, if one meets it
/// before any grind does (a grind of few bits may still pass a changed transcript). After the
/// root, the OOD sample's nonce and value and the instance's nonce come the output lanes, the
/// segment and lane nonce, the committed outputs' value, which the first layer's product check
/// meets, then the layers, then the two openings. Upstream: `keccak_check` of `tests.rs`.
fn keccak_check(shape: Shape, at: u64) ?verifier.Error {
    const nonce = struct {
        fn of(numerator: u64) u64 {
            return @intFromBool(grinding_bits(numerator) > 0);
        }
    }.of;
    const product_bits = verifier_keccak.product_bits;
    const committed: u64 = @intFromBool(shape.segments() > 1);
    // A sumcheck round of degree 2 or 3 sends two scalars; the bit position's, of degree 3 with no
    // eq factor, three.
    const round2 = 2 + nonce(2);
    const round3 = 2 + nonce(3);
    const layer = product_bits + nonce(product_bits - 1) +
        round3 * (shape.pack_vars() + shape.segment_log()) +
        (round3 + 1) * verifier_keccak.local_bits + 3 + nonce(2);
    const ood: u64 = @intFromBool(constants.ood_grinding_bits > 0);
    const first = 2 + ood + 1 + nonce(shape.n_log) + state_lanes +
        nonce(shape.segment_log() + verifier_keccak.lane_bits);
    const layers = first + committed;
    const outputs = layers + shape.depth * layer;
    const word = outputs + committed * round2 * shape.slot_log();
    const inputs = word + committed;
    const slices = inputs + round2 * (4 + shape.slot_log());
    assert(layer > product_bits);
    if (at >= first and at < layers) return error.KeccakProduct;
    if (at >= layers and at < outputs) {
        const in_layer = (at - layers) % layer;
        if (in_layer < product_bits) return error.KeccakProduct;
        const evaluations = layer - 3 - nonce(2);
        if (in_layer >= evaluations and in_layer < evaluations + 3) return error.KeccakLayer;
    }
    if (at >= word and at < inputs) return error.KeccakOutputOpening;
    if (at >= slices and at < slices + 64) return error.KeccakInputOpening;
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
    const storage = try gpa.create(verifier.Proof.Storage);
    defer gpa.destroy(storage);
    const proof = verifier.Proof.from_bytes(storage, batch.proof_bytes) orelse {
        return error.TestUnexpectedResult;
    };
    try verifier.verify_keccak_batch(memory, batch.keccak_batch(), &proof);

    const stream = try gpa.alloc(E, proof.stream.len);
    defer gpa.free(stream);
    @memcpy(stream, proof.stream);
    const tampered: verifier.Proof = .{
        .stream = stream,
        .merkle_openings = proof.merkle_openings,
    };
    var checked: u32 = 0;
    var at: u64 = 2;
    while (at < stream.len) : (at += stream.len / 31 + 1) {
        stream[at] = stream[at].add(E.one);
        defer stream[at] = stream[at].add(E.one);
        const verdict = verifier.verify_keccak_batch(memory, batch.keccak_batch(), &tampered);
        try std.testing.expect(std.meta.isError(verdict));
        if (keccak_check(batch.shape, at)) |expected| {
            try std.testing.expectError(expected, verdict);
            checked += 1;
        }
    }
    // Some of the changes land where the reduction's checks meet them.
    try std.testing.expect(checked >= 4);
}

/// The reduction inside a batch proof, run on the same transcript: the commitment's root and OOD
/// sample, the instance and the output lanes, then ours, which must be the proof's next scalars.
fn reprove_batch(harness: *Harness, batch: *const Batch, proof: *const verifier.Proof) !void {
    const gpa = harness.gpa;
    const shape = batch.shape;
    assert(proof.stream.len > batch_prefix);
    assert(batch.committed.len == @as(u64, 1) << @intCast(shape.stack_log()));
    const case: Case = .{
        .shape = shape,
        .instances = batch.instances,
        .iv = batch.iv,
        .public_input = batch.public_input(),
        .inputs = batch.inputs,
        .committed = batch.committed,
        .instance = &.{},
        .lanes = undefined,
        .stream = &.{},
        .outputs = null,
        .inputs_point = &.{},
    };
    var built: Built = undefined;
    try built.init(harness, &case);
    defer built.deinit(gpa);
    const stream = try gpa.alloc(E, stream_capacity(shape, batch_prefix));
    defer gpa.free(stream);
    var state: ProverState = undefined;
    state.init(.{
        .fiat_shamir_iv = case.iv,
        .public_input = case.public_input,
        .stream = stream,
        .pool = &harness.pool,
    });
    const expected = try gpa.alloc(E, proof.stream.len);
    defer gpa.free(expected);
    @memcpy(expected, proof.stream);
    state.add_scalars(expected[0..2]);
    state.grind(constants.ood_grinding_bits);
    var ood_point: [constants.stack_log_max]E = undefined;
    state.samples(ood_point[0..shape.stack_log()]);
    const ood = ood_point[0..shape.stack_log()];
    const ood_value = multilinear.mle_eval_par(&harness.pool, &harness.arena, built.committed, ood);
    try std.testing.expect(ood_value.equal(expected[3]));
    state.add_scalar(ood_value);
    state.grind(grinding_bits(shape.n_log));
    var instance: [constants.table_log_max]E = undefined;
    state.samples(instance[0..shape.n_log]);
    const lanes = try output_lanes(gpa, shape, .{
        .inputs = batch.inputs,
        .instance = instance[0..shape.n_log],
    });
    try testing.expect_elements(expected[batch_prefix - state_lanes .. batch_prefix], &lanes);
    state.add_scalars(&lanes);
    const output: OutputClaim = .{ .instance = instance[0..shape.n_log], .lanes = lanes };
    var openings: Openings = undefined;
    built.witness.prove(&harness.pool, &harness.arena, &state, .{
        .committed = built.committed,
        .output = &output,
    }, &openings);
    const count = batch_prefix + verifier_keccak.stream_scalars(shape.keccak_shape());
    try std.testing.expectEqual(count, state.stream_count);
    try testing.expect_elements(expected[0..count], state.stream[0..count]);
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

        const storage = try gpa.create(verifier.Proof.Storage);
        defer gpa.destroy(storage);
        const proof = verifier.Proof.from_bytes(storage, batch.proof_bytes) orelse {
            return error.TestUnexpectedResult;
        };
        for (worker_counts) |worker_count| {
            var harness: Harness = undefined;
            try harness.init(gpa, worker_count);
            defer harness.deinit();
            reprove_batch(&harness, &batch, &proof) catch |err| {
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

/// The stream and openings of the reduction of `inputs` on a transcript seeded from a label, the
/// output claim bound first, with `witness_built` standing for the committed block.
fn label_stream(harness: *Harness, options: struct {
    shape: Shape,
    inputs: []const State,
    committed: []const K,
    witness: *const Witness,
    stream: []E,
}, openings: *Openings) !u32 {
    const shape = options.shape;
    var state: ProverState = undefined;
    state.init(.{
        .fiat_shamir_iv = keccak.keccak256("keccak-gkr-test"),
        .public_input = Digest.zero,
        .stream = options.stream,
        .pool = &harness.pool,
    });
    state.grind(grinding_bits(shape.n_log));
    var instance: [constants.table_log_max]E = undefined;
    state.samples(instance[0..shape.n_log]);
    const lanes = try output_lanes(harness.gpa, shape, .{
        .inputs = options.inputs,
        .instance = instance[0..shape.n_log],
    });
    state.add_scalars(&lanes);
    const output: OutputClaim = .{ .instance = instance[0..shape.n_log], .lanes = lanes };
    options.witness.prove(&harness.pool, &harness.arena, &state, .{
        .committed = options.committed,
        .output = &output,
    }, openings);
    assert(state.stream_count > reduction_prefix);
    assert(state.stream_count <= options.stream.len);
    return state.stream_count;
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

        const capacity = stream_capacity(shape, reduction_prefix);
        const streams = try gpa.alloc(E, 2 * capacity);
        defer gpa.free(streams);
        var openings: [2]Openings = undefined;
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
        try testing.expect_elements(streams[0..counts[0]], streams[capacity..][0..counts[1]]);
        try testing.expect_elements(openings[0].inputs(), openings[1].inputs());
        if (openings[0].outputs()) |point| {
            try testing.expect_elements(point, openings[1].outputs().?);
        }
    }
}
