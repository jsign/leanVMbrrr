//! The commitment to a stack and its opening: every claim on the committed stack in one WHIR
//! opening (Annex B's Open).
//!
//! The stack is `2^log_n` K words, of which only the lane blocks that carry data are held, zero
//! past them. The claims are
//!
//! - point claims (`StackClaim`): multilinear evaluations of aligned slices of the stack, the
//!   weight `eq(low_point, .)` on `[offset, offset + 2^|low_point|)`, which may reach past the
//!   committed lanes;
//! - ring-switched claims (`RingSwitchOpen`): the bit slices of the slice `q_keccak` at a suffix
//!   point, each reduced by `ring_switch.zig` to the claim `<q_keccak, Phi(eq(point, .))>`.
//!
//! After one grind, the prover samples the ring switch's map and then one batching challenge
//! `lambda`, of which the ring claims take the first powers and the point claims the next: the
//! weight is `W = sum_k lambda^k W_k` (the batching step of `thm:rbr`). The caller bound every
//! claim's slices and value through the transcript already, so none is observed here. `W` stays
//! factored (`stack_open/basis.zig`), and level 0's fold rounds run on its terms
//! (`whir_lanes.zig`).
//!
//! Memory: `commit` writes the level-0 codeword's buffer, when it keeps one, and its cut tree into
//! a `CommitMemory` the caller pushes before it, and which lives until `open` returns. `open`
//! pushes everything else it needs above that, on either of the arena's stacks, and releases it
//! before it returns, and writes the Merkle paths into an `Openings` the caller owns, which must
//! outlive the proof.
//!
//! Upstream: `crates/experimental_prover/pcs/src/stack_open.rs` and `ood.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const field = @import("../field.zig");
const multilinear = @import("../primitives/multilinear.zig");
const whir_verifier = @import("../verifier/whir.zig");
const Arena = @import("../memory/arena.zig");
const basis = @import("stack_open/basis.zig");
const merkle = @import("merkle.zig");
const ring_switch = @import("ring_switch.zig");
const whir = @import("whir.zig");
const oracle = @import("oracle.zig");
const kernels_field = @import("../kernels/pcs_field.zig");
const Pool = @import("../parallel/pool.zig");
const whir_lanes = @import("whir_lanes.zig");
const pcs = @import("pcs.zig");
const assert = stdx.assert;
const K = field.K;
const E = field.E;
const RingWeight = ring_switch.RingWeight;

pub const StackClaim = basis.StackClaim;

/// The ring-switched claims, all on the slice `q_keccak = stack[offset..offset + 2^qkeccak_vars]`,
/// `offset` a multiple of its length: per claim, the point of its 64 bit slices, which has
/// `qkeccak_vars` coordinates. The caller sends and checks the slices itself, so the opening only
/// binds them to the commitment. Upstream: `RingSwitchOpen`.
pub const RingSwitchOpen = struct {
    offset: u64,
    points: []const []const E,

    /// `log2` of `q_keccak`'s length in words: its claims' point length.
    pub fn qkeccak_vars(ring: *const RingSwitchOpen) u32 {
        assert(ring.points.len <= constants.stacked_claims_max);
        if (ring.points.len == 0) return 0;
        assert(ring.points[0].len <= constants.stack_log_max);
        return @intCast(ring.points[0].len);
    }
};

/// What `open` discharges besides the OOD sample's claim: the point claims and the ring-switched
/// ones.
pub const Claims = struct {
    points: []const StackClaim,
    ring: *const RingSwitchOpen,
};

/// A stacked size and a rate, as logs.
pub const Shape = whir.Shape;

/// A committed stack: the codeword and its Merkle tree, and the OOD sample's point, whose claim
/// `open` discharges last. Upstream: `Committed`.
pub const Committed = struct {
    prover_data: whir.ProverData,
    log_n: u32,
    log_inv_rate: u32,
    ood_point: [constants.stack_log_max]E,

    pub fn ood(committed: *const Committed) StackClaim {
        assert(committed.log_n >= constants.stack_log_min);
        assert(committed.log_n <= constants.stack_log_max);
        return .{ .offset = 0, .low_point = committed.ood_point[0..committed.log_n] };
    }
};

/// What `commit` writes, which the caller pushes before it and keeps until `open` returns.
pub const CommitMemory = oracle.CommitMemory;

/// The level-0 commitment's shape for a stack of `stack_words` words, the lane blocks that carry
/// data, of a stack of `shape`, on `worker_count` workers.
pub fn commit_shape(stack_words: u64, shape: Shape, worker_count: u32) oracle.Shape {
    assert(shape.log_n > constants.folding_factor_initial);
    const lane_words = @as(u64, 1) << @intCast(shape.log_n - constants.folding_factor_initial);
    assert(stack_words % lane_words == 0);
    return .{
        .log_n = shape.log_n,
        .log_inv_rate = shape.log_inv_rate,
        .lanes_count = @intCast(stack_words / lane_words),
        .worker_count = worker_count,
    };
}

/// The memory of a commitment to `stack`, the lane blocks that carry data of a stack of `shape`.
pub fn commit_memory(
    arena: *Arena,
    stack_words: u64,
    shape: Shape,
    worker_count: u32,
) CommitMemory {
    assert(shape.log_n <= constants.stack_log_max);
    assert(stack_words <= @as(u64, 1) << @intCast(shape.log_n));
    const commit_shape_ = commit_shape(stack_words, shape, worker_count);
    return CommitMemory.push(arena, &commit_shape_);
}

/// Commit to the `2^log_n`-word stack whose lane blocks that carry data are `stack` at rate
/// `2^-log_inv_rate`, send the root, and take the OOD sample.
///
/// The level-0 commitment takes no OOD points inside the opening, so on its own it binds a list of
/// up to `L_0` stacks. Right after its root comes its OOD sample: grind, sample `z` of the stack's
/// `m` variables, then send the stack's MLE at `z`. Upstream: `commit` and `ood_sample`.
pub fn commit(
    context: *const pcs.Context,
    target: *Committed,
    stack: []const K,
    shape: Shape,
    memory: *const CommitMemory,
) void {
    assert(shape.log_n <= constants.stack_log_max);
    assert(context.state.pool == context.pool);
    const resources: whir.Resources = .{ .pool = context.pool, .arena = context.arena };
    const commit_shape_ = commit_shape(stack.len, shape, context.pool.worker_count);
    oracle.commit(&target.prover_data, resources, stack, &commit_shape_, memory);
    target.log_n = shape.log_n;
    target.log_inv_rate = shape.log_inv_rate;
    context.state.add_root(&target.prover_data.root());
    context.state.grind(constants.ood_grinding_bits);
    const low_point = target.ood_point[0..shape.log_n];
    context.state.samples(low_point);
    const value = ood_value(context.pool, context.arena, stack, low_point);
    context.state.add_scalar(value);
}

/// The variables of the low `eq` table of the OOD value, which stays in L1 across a row.
/// Upstream: `MLE_LOW_VARS`.
pub const ood_low_variables = 10;

/// The stack's MLE at `point`, the stack zero past its words: each row of `2^10` words dotted
/// with the low `eq` table, weighted by the high one. Upstream: `mle_eval_par`.
fn ood_value(pool: *Pool, arena: *Arena, stack: []const K, point: []const E) E {
    assert(point.len >= ood_low_variables);
    assert(stack.len <= @as(u64, 1) << @intCast(point.len));
    const mark = arena.mark();
    defer arena.release(mark);
    const low = arena.push(E, 1 << ood_low_variables);
    multilinear.eq_table_serial(point[0..ood_low_variables], low);
    const high = arena.push(E, @as(u64, 1) << @intCast(point.len - ood_low_variables));
    multilinear.eq_table(pool, arena, point[ood_low_variables..], high);
    assert(stack.len % low.len == 0);
    var context: Ood = .{
        .stack = @ptrCast(stack),
        .low = low,
        .high = high,
        .partials = undefined,
    };
    for (&context.partials) |*partial| partial.sum = E.zero;
    pool.for_each_range(stack.len / low.len, &context, Ood.run);
    var result = E.zero;
    for (&context.partials) |*partial| result = result.add(partial.sum);
    return result;
}

const Ood = struct {
    stack: []const u64,
    low: []const E,
    high: []const E,
    /// A sum per worker on lines of its own: a sum of E is an XOR, whatever the split.
    partials: [Pool.workers_max]Partial,

    const Partial = struct { sum: E align(64) };

    fn run(context: *Ood, worker: u32, range: Pool.Range) void {
        const row = context.low.len;
        assert(worker < Pool.workers_max);
        assert(range.end * row <= context.stack.len);
        var sum = context.partials[worker].sum;
        for (range.start..range.end) |r| {
            const words = context.stack[@intCast(r * row)..][0..row];
            sum = sum.add(context.high[r].multiply(kernels_field.dot_k(context.low, words)));
        }
        context.partials[worker].sum = sum;
    }
};

/// Open the committed stack at every point claim, then the OOD sample's, and every ring-switched
/// claim, in one WHIR opening. `stack` is the committed message, as given to `commit`. The Merkle
/// paths go into `openings`, which must outlive the proof. Upstream: `open`.
pub fn open(
    context: *const pcs.Context,
    committed: *const Committed,
    stack: []const K,
    claims: *const Claims,
    openings: *merkle.Openings,
) void {
    const log_n = committed.log_n;
    assert(context.state.pool == context.pool);
    // The stack is the committed message: as many lanes as the codeword's rows hold.
    const lane_words = @as(u64, 1) << @intCast(log_n - constants.folding_factor_initial);
    assert(stack.len == committed.prover_data.image_words * lane_words);
    const config = whir_verifier.derive_config(.{
        .log_n = log_n,
        .log_inv_rate = committed.log_inv_rate,
    }) catch @panic("the committed shape has a WHIR config");
    const arena = context.arena;
    const mark = arena.mark();
    defer arena.release(mark);

    const point_claims = arena.push(StackClaim, claims.points.len + 1);
    @memcpy(point_claims[0..claims.points.len], claims.points);
    point_claims[claims.points.len] = committed.ood();
    check_claims(&.{ .log_n = log_n, .stack = stack, .points = point_claims, .ring = claims.ring });

    // One grind covers the map's challenges and lambda: one verifier message.
    context.state.grind(constants.batch_grinding_bits);
    var challenges: [ring_switch.map_challenges]E = undefined;
    context.state.samples(&challenges);
    var phi: [ring_switch.degree_e]E = undefined;
    ring_switch.coordinate_weights(&challenges, &phi);
    const rings_count = claims.ring.points.len;
    const lambdas = arena.push(E, rings_count + point_claims.len);
    field.powers(context.state.sample(), lambdas);
    const rings = arena.push(RingWeight, rings_count);
    for (rings, claims.ring.points, lambdas[0..rings_count]) |*ring, point, lambda| {
        for (&ring.phi, phi) |*weight, value| weight.* = lambda.multiply(value);
        ring.point = point;
    }

    const lane_vars = log_n - constants.folding_factor_initial;
    const lanes_count: u32 = @intCast(stack.len >> @intCast(lane_vars));
    const shape = basis.Shape.init(point_claims, .{
        .log_n = log_n,
        .lane_vars = lane_vars,
        .rings_count = @intCast(rings_count),
        .stack_lanes = lanes_count,
    });
    const memory = basis.Memory.push(arena, &shape);
    var terms: basis.Terms = undefined;
    basis.initial_basis(context.pool, &terms, &memory, &.{
        .log_n = log_n,
        .lane_vars = lane_vars,
        .stack = stack,
        .claims = point_claims,
        .lambdas = lambdas[rings_count..],
        .ring_offset = claims.ring.offset,
        .rings = rings,
    });
    var level0: whir_lanes.LaneRounds = undefined;
    // Level 0's lanes on the top stack: they die before the deeper levels' memory does.
    const lanes_top = arena.mark_top();
    const lanes_memory = whir_lanes.LaneRounds.Memory.push_top(arena, .{
        .lane_vars = lane_vars,
        .lanes_count = lanes_count,
        .terms_count = shape.terms_count(),
    });
    level0.init(stack, &.{ .terms = &terms, .a = memory.a }, &lanes_memory);
    whir.open(context, &config, &level0, lanes_top, &committed.prover_data, openings);
}

const CheckedClaims = struct {
    log_n: u32,
    stack: []const K,
    points: []const StackClaim,
    ring: *const RingSwitchOpen,
};

/// Every claim lies inside the stack, and the ring claims inside the committed lanes.
fn check_claims(claims: *const CheckedClaims) void {
    const qkeccak_vars = claims.ring.qkeccak_vars();
    const qkeccak = @as(u64, 1) << @intCast(qkeccak_vars);
    // `q_keccak` is aligned and lies inside the committed lanes.
    assert(claims.ring.offset % qkeccak == 0);
    assert(claims.ring.offset + qkeccak <= claims.stack.len);
    for (claims.ring.points) |point| assert(point.len == qkeccak_vars);
    for (claims.points) |claim| {
        const length = @as(u64, 1) << @intCast(claim.low_point.len);
        assert(claim.offset % length == 0);
        assert(claim.offset + length <= @as(u64, 1) << @intCast(claims.log_n));
    }
    assert(claims.ring.points.len + claims.points.len <= constants.stacked_claims_max);
}

const builtin = @import("builtin");
const keccak = @import("../keccak.zig");
const ProverState = @import("../prover/transcript.zig");
const verifier_transcript = @import("../verifier/transcript.zig");
const testing = @import("../primitives/testing.zig");

/// The cases of `vectors/generated/pcs/`, as `log_n, log_inv_rate`. Debug runs the first alone:
/// scalar field arithmetic is slow there.
const test_cases = [_][2]u32{
    .{ 16, 1 }, .{ 16, 2 }, .{ 16, 3 }, .{ 16, 4 },
    .{ 17, 1 }, .{ 17, 2 }, .{ 17, 3 }, .{ 17, 4 },
    .{ 18, 1 }, .{ 18, 2 }, .{ 18, 3 }, .{ 18, 4 },
};
const test_arena_bytes = 256 * 1024 * 1024;
const test_stream_max = 1 << 15;
const test_claims_max = 64;

/// The stack of a case: SplitMix64 from `seed`, a block of 64 words at a time, its kind by the
/// first draw modulo 8: all zero, a copy of the block before, each word a draw's low byte, or
/// each word a draw. The exporter's `stack_words`.
fn test_stack_words(seed: u64, target: []K) void {
    assert(target.len % 64 == 0);
    var state = seed;
    for (0..target.len / 64) |b| {
        const block = target[b * 64 ..][0..64];
        switch (testing.next_word(&state) % 8) {
            0 => @memset(block, K.zero),
            1 => if (b == 0) {
                @memset(block, K.zero);
            } else {
                @memcpy(block, target[(b - 1) * 64 ..][0..64]);
            },
            2 => for (block) |*word| {
                word.* = .{ .word = testing.next_word(&state) & 0xFF };
            },
            else => for (block) |*word| {
                word.* = .{ .word = testing.next_word(&state) };
            },
        }
    }
    assert(target.len == 0 or state != seed);
}

fn test_digest(words: []const u64) keccak.Digest {
    assert(words.len == 4);
    var digest: keccak.Digest = undefined;
    for (words, 0..) |word, i| std.mem.writeInt(u64, digest.bytes[i * 8 ..][0..8], word, .little);
    return digest;
}

/// One case of `vectors/generated/pcs/`, as its file gives it.
const TestCase = struct {
    shape: Shape,
    lanes: u64,
    stack_seed: u64,
    seed: []const u64,
    claims: [test_claims_max]StackClaim,
    claims_count: u32,
    ring_points: [2][]const E,
    ring: RingSwitchOpen,
    root: []const u64,
    stream: []const E,
    wire: []const u8,

    fn read(target: *TestCase, reader: *testing.Reader) void {
        const log_n: u32 = @intCast(reader.word());
        target.shape = .{ .log_n = log_n, .log_inv_rate = @intCast(reader.word()) };
        target.lanes = reader.word();
        target.stack_seed = reader.word();
        target.seed = reader.words_slice(8);
        target.claims_count = @intCast(reader.count());
        assert(target.claims_count <= test_claims_max);
        for (target.claims[0..target.claims_count]) |*claim| {
            claim.offset = reader.word();
            claim.low_point = reader.elements(reader.count());
        }
        const ring_offset = reader.word();
        const ring_count = reader.count();
        const ring_vars = reader.count();
        assert(ring_count <= target.ring_points.len);
        for (target.ring_points[0..ring_count]) |*point| point.* = reader.elements(ring_vars);
        target.ring = .{ .offset = ring_offset, .points = target.ring_points[0..ring_count] };
        target.root = reader.words_slice(4);
        target.stream = reader.elements(reader.count());
        const wire_bytes = reader.word();
        target.wire = reader.bytes(wire_bytes);
    }
};

/// Commits and opens the case's stack at `worker_count` workers, and checks the root, the stream
/// and the proof's bytes against upstream's.
fn test_case_at(
    gpa: std.mem.Allocator,
    case: *const TestCase,
    stack: []const K,
    resources: struct { arena: *Arena, worker_count: u32 },
) !void {
    const lane_vars = case.shape.log_n - constants.folding_factor_initial;
    assert(stack.len == case.lanes << @intCast(lane_vars));
    assert(case.stream.len <= test_stream_max);
    var pool: Pool = undefined;
    try pool.init(.{ .worker_count = resources.worker_count });
    defer pool.deinit();
    const stream = try gpa.alloc(E, test_stream_max);
    defer gpa.free(stream);
    var state: ProverState = undefined;
    state.init(.{
        .fiat_shamir_iv = test_digest(case.seed[0..4]),
        .public_input = test_digest(case.seed[4..8]),
        .stream = stream,
        .pool = &pool,
    });
    const arena = resources.arena;
    const mark = arena.mark();
    defer arena.release(mark);
    const context: pcs.Context = .{ .state = &state, .pool = &pool, .arena = arena };

    var committed: Committed = undefined;
    const memory = commit_memory(arena, stack.len, case.shape, pool.worker_count);
    commit(&context, &committed, stack, case.shape, &memory);
    const root = committed.prover_data.root();
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(case.root), &root.bytes);
    const openings = &arena.push(merkle.Openings, 1)[0];
    openings.init();
    open(&context, &committed, stack, &.{
        .points = case.claims[0..case.claims_count],
        .ring = &case.ring,
    }, openings);

    const proof = state.proof();
    try std.testing.expectEqualSlices(
        u8,
        std.mem.sliceAsBytes(case.stream),
        std.mem.sliceAsBytes(proof.stream),
    );
    const bytes = try gpa.alloc(u8, verifier_transcript.Proof.bytes_max(&proof));
    defer gpa.free(bytes);
    try std.testing.expectEqualSlices(u8, case.wire, proof.to_bytes(bytes));
}

test "pcs: commit and open give upstream's root, stream and proof bytes at every worker count" {
    const gpa = std.testing.allocator;
    var arena: Arena = undefined;
    try arena.init(.{ .bytes = test_arena_bytes });
    defer arena.deinit();
    const debug = builtin.mode == .debug;
    const cases = if (debug) test_cases[0..1] else test_cases[0..];
    const worker_counts: []const u32 = if (debug) &.{ 1, 3 } else &testing.worker_counts;
    for (cases) |shape| {
        var name_buffer: [64]u8 = undefined;
        const name = try std.fmt.bufPrint(&name_buffer, "generated/pcs/open_{d}_{d}.bin", .{
            shape[0], shape[1],
        });
        var reader = try testing.Reader.open(gpa, name);
        defer reader.close(gpa);
        const case = try gpa.create(TestCase);
        defer gpa.destroy(case);
        case.read(&reader);
        try reader.expect_end();
        try std.testing.expectEqual(shape[0], case.shape.log_n);
        try std.testing.expectEqual(shape[1], case.shape.log_inv_rate);

        const stack = try gpa.alloc(K, case.lanes << @intCast(case.shape.log_n - 6));
        defer gpa.free(stack);
        test_stack_words(case.stack_seed, stack);
        for (worker_counts) |worker_count| {
            try test_case_at(gpa, case, stack, .{ .arena = &arena, .worker_count = worker_count });
        }
    }
}

// Upstream: `ood_value_is_the_padded_stack_evaluation`. The OOD value sent is the zero-padded
// stack's MLE at the sampled point, written out one eq weight at a time.
test "pcs: the OOD value is the padded stack's evaluation" {
    const gpa = std.testing.allocator;
    var arena: Arena = undefined;
    try arena.init(.{ .bytes = test_arena_bytes });
    defer arena.deinit();
    var pool: Pool = undefined;
    try pool.init(.{ .worker_count = 3 });
    defer pool.deinit();
    var random: u64 = 0x919;
    const log_n = 16;
    const lane_vars = 10;
    const stack = try gpa.alloc(K, 13 << lane_vars);
    defer gpa.free(stack);
    for (stack) |*word| word.* = .{ .word = testing.next_word(&random) };
    const stream = try gpa.alloc(E, test_stream_max);
    defer gpa.free(stream);
    var state: ProverState = undefined;
    state.init(.{
        .fiat_shamir_iv = test_digest(&.{ 1, 1, 1, 1 }),
        .public_input = test_digest(&.{ 2, 2, 2, 2 }),
        .stream = stream,
        .pool = &pool,
    });
    const context: pcs.Context = .{ .state = &state, .pool = &pool, .arena = &arena };
    const shape: Shape = .{ .log_n = log_n, .log_inv_rate = 1 };
    var committed: Committed = undefined;
    const memory = commit_memory(&arena, stack.len, shape, pool.worker_count);
    commit(&context, &committed, stack, shape, &memory);
    const ood = committed.ood();
    try std.testing.expectEqual(0, ood.offset);
    try std.testing.expectEqual(log_n, ood.low_point.len);
    var naive = E.zero;
    for (stack, 0..) |word, j| {
        var weight = E.one;
        for (ood.low_point, 0..) |p, i| {
            weight = weight.multiply(if ((j >> @intCast(i)) & 1 == 1) p else E.one.add(p));
        }
        naive = naive.add(weight.multiply_k(word));
    }
    const sent = state.proof().stream;
    try std.testing.expect(naive.equal(sent[sent.len - 1]));
    arena.release(.{ .used = 0 });
}

/// Random coordinates from `arena`.
fn test_point(arena: *Arena, random: *u64, count: u64) []E {
    assert(count <= constants.stack_log_max + constants.stacked_claims_max);
    const point = arena.push(E, count);
    for (point) |*value| value.* = testing.next_element(random);
    return point;
}

/// The claims of upstream's projected-rounds test: inside one lane and spanning lanes, strides
/// above the lane bit, shared and distinct points, one over the whole stack past its lanes, and
/// two on the ring's `q_keccak`.
fn test_projected_claims(
    arena: *Arena,
    random: *u64,
    shape: struct { lane_vars: u32, lanes: u64, stack_words: u64, qkeccak_vars: u32, offset: u64 },
    target: []StackClaim,
) []StackClaim {
    const lane_rounds = constants.folding_factor_initial;
    const lane_vars = shape.lane_vars;
    const last_lane = (shape.lanes - 1) << @intCast(lane_vars);
    const shared = test_point(arena, random, lane_vars);
    // Two claims on one low point at separated offsets: a pattern active on some blocks only.
    const separated = test_point(arena, random, 10);
    const Planned = struct { offset: u64, variables: u32, point: ?[]const E };
    var planned = [_]Planned{
        .{ .offset = 1024, .variables = 10, .point = separated },
        .{ .offset = 6144, .variables = 10, .point = separated },
        .{ .offset = shape.offset, .variables = shape.qkeccak_vars, .point = null },
        .{ .offset = shape.offset, .variables = shape.qkeccak_vars, .point = null },
        .{ .offset = last_lane, .variables = lane_vars, .point = shared },
        .{ .offset = 0, .variables = lane_vars, .point = shared },
        .{ .offset = last_lane, .variables = lane_vars, .point = null },
        .{ .offset = 8, .variables = 3, .point = null },
        .{ .offset = 8, .variables = 3, .point = null },
        .{ .offset = 0, .variables = 0, .point = null },
        .{ .offset = last_lane + 4, .variables = 2, .point = null },
        .{ .offset = 0, .variables = lane_vars + 1, .point = null },
        .{ .offset = 0, .variables = lane_vars + 2, .point = null },
    };
    var count: u32 = 0;
    for (&planned, 0..) |*plan, index| {
        // The spanning claims need two and four lanes.
        if (index == 11 and shape.lanes < 2) continue;
        if (index == 12 and shape.lanes < 4) continue;
        const length = @as(u64, 1) << @intCast(plan.variables);
        if (plan.offset + length > shape.stack_words) continue;
        target[count] = .{
            .offset = plan.offset,
            .low_point = plan.point orelse test_point(arena, random, plan.variables),
        };
        count += 1;
    }
    // The whole stack, past the committed lanes.
    const whole = test_point(arena, random, lane_vars + lane_rounds);
    target[count] = .{ .offset = 0, .low_point = whole };
    count += 1;
    assert(count <= target.len);
    return target[0..count];
}

/// The dense weight of the claims and rings, written out naively, one eq entry at a time.
fn test_dense_weight(
    arena: *Arena,
    claims: []const StackClaim,
    lambdas: []const E,
    rings: struct { weights: []const RingWeight, offset: u64 },
    target: []E,
) void {
    assert(claims.len == lambdas.len);
    assert(std.math.isPowerOfTwo(target.len));
    const mark = arena.mark();
    defer arena.release(mark);
    @memset(target, E.zero);
    for (rings.weights) |*ring| {
        var fold: ring_switch.RingFold = undefined;
        const variables: u32 = @intCast(ring.point.len);
        const memory = ring_switch.RingFold.Memory.push(arena, variables);
        fold.init(&memory, &ring.phi, ring.point);
        const length = @as(u64, 1) << @intCast(variables);
        fold.add_chunk(0, target[@intCast(rings.offset)..][0..@intCast(length)]);
    }
    for (claims, lambdas) |claim, lambda| {
        const eq = arena.push(E, @as(u64, 1) << @intCast(claim.low_point.len));
        multilinear.eq_table_serial(claim.low_point, eq);
        for (target[@intCast(claim.offset)..][0..eq.len], eq) |*slot, value| {
            slot.* = slot.add(lambda.multiply(value));
        }
    }
}

/// `values` coefficient by coefficient, lanes interleaved: entry `i` is entry
/// `(i mod stride) * lane_block + i / stride`, zero past `values`.
fn test_transpose(comptime T: type, values: []const T, stride: u64, target: []E) void {
    const lane_block = target.len / stride;
    assert(target.len % stride == 0);
    assert(values.len <= target.len);
    for (target, 0..) |*slot, i| {
        const index = i % stride * lane_block + i / stride;
        if (index >= values.len) {
            slot.* = E.zero;
        } else {
            slot.* = if (T == K) E.from_k(values[index]) else values[index];
        }
    }
}

// Upstream: `projected_lane_rounds_match_the_dense_rounds`. The level-0 rounds on the factored
// weight send the tables of the dense rounds on the transposed stack and dense weight, and leave
// the same lane and weight, across claims inside one lane and spanning lanes, strides above the
// lane bit, shared and distinct points, one over the whole stack past its lanes, runs of equal
// blocks, and a q_keccak ring both spanning lanes and selected by lane bits.
test "pcs: the projected lane rounds match the dense rounds" {
    const gpa = std.testing.allocator;
    var arena: Arena = undefined;
    try arena.init(.{ .bytes = 2 * test_arena_bytes });
    defer arena.deinit();
    var pool: Pool = undefined;
    try pool.init(.{ .worker_count = 4 });
    defer pool.deinit();
    var random: u64 = 0xBA515;
    const shapes = [_][3]u32{
        .{ 6, 1, 6 },    .{ 6, 3, 7 },   .{ 8, 13, 10 }, .{ 8, 13, 8 },  .{ 8, 5, 6 },
        .{ 10, 37, 12 }, .{ 12, 5, 13 }, .{ 14, 3, 15 }, .{ 16, 3, 17 },
    };
    const debug = builtin.mode == .debug;
    for (if (debug) shapes[0..5] else shapes[0..]) |shape| {
        const lane_vars, const lanes, const qkeccak_vars = shape;
        const lane_block = @as(u64, 1) << @intCast(lane_vars);
        const stack = try gpa.alloc(K, lanes * lane_block);
        defer gpa.free(stack);
        for (stack) |*word| word.* = .{ .word = testing.next_word(&random) };
        // Runs of equal blocks, which share their projections.
        for (1..stack.len / 64) |b| {
            if (b % 4 != 0) @memcpy(stack[b * 64 ..][0..64], stack[(b - 1) * 64 ..][0..64]);
        }
        const qkeccak = @as(u64, 1) << @intCast(qkeccak_vars);
        for ([_]u64{ 0, qkeccak }) |offset| {
            if (offset + qkeccak > stack.len) continue;
            const resources: TestResources = .{ .arena = &arena, .pool = &pool, .random = &random };
            try test_projected_rounds(gpa, resources, &.{
                .stack = stack,
                .lane_vars = lane_vars,
                .qkeccak_vars = qkeccak_vars,
                .offset = offset,
            });
        }
    }
}

const TestProjected = struct {
    stack: []const K,
    lane_vars: u32,
    qkeccak_vars: u32,
    offset: u64,
};

const TestResources = struct { arena: *Arena, pool: *Pool, random: *u64 };

/// The claims, rings and weights of one projected-rounds case.
const TestWeights = struct {
    claims: []const StackClaim,
    lambdas: []const E,
    rings: []const RingWeight,
};

fn test_projected_rounds(
    gpa: std.mem.Allocator,
    resources: TestResources,
    case: *const TestProjected,
) !void {
    const arena = resources.arena;
    const random = resources.random;
    assert(case.lane_vars >= basis.lane_vars_min);
    assert(case.offset + (@as(u64, 1) << @intCast(case.qkeccak_vars)) <= case.stack.len);
    const mark = arena.mark();
    defer arena.release(mark);
    const top_mark = arena.mark_top();
    defer arena.release_top(top_mark);
    const lane_block = @as(u64, 1) << @intCast(case.lane_vars);
    const rings = arena.push(RingWeight, 2);
    for (rings) |*ring| {
        for (&ring.phi) |*value| value.* = testing.next_element(random);
        ring.point = test_point(arena, random, case.qkeccak_vars);
    }
    var claims_buffer: [16]StackClaim = undefined;
    const claims = test_projected_claims(arena, random, .{
        .lane_vars = case.lane_vars,
        .lanes = case.stack.len / lane_block,
        .stack_words = case.stack.len,
        .qkeccak_vars = case.qkeccak_vars,
        .offset = case.offset,
    }, &claims_buffer);
    const weights: TestWeights = .{
        .claims = claims,
        .lambdas = test_point(arena, random, claims.len),
        .rings = rings,
    };
    // The reference: the stack and the weight coefficient by coefficient, lanes interleaved, the
    // stack's absent ones zero.
    const dense = try gpa.alloc(E, lane_block << constants.folding_factor_initial);
    defer gpa.free(dense);
    const f = try gpa.alloc(E, dense.len);
    defer gpa.free(f);
    const w = try gpa.alloc(E, dense.len);
    defer gpa.free(w);
    var reference = test_reference(arena, case, &weights, .{ .dense = dense, .f = f, .w = w });
    var terms: basis.Terms = undefined;
    var lanes: whir_lanes.LaneRounds = undefined;
    test_lane_rounds(resources, case, &weights, .{ .terms = &terms, .lanes = &lanes });
    for (0..constants.folding_factor_initial) |_| {
        const alpha = testing.next_element(random);
        const beta = testing.next_element(random);
        const challenges: whir_lanes.FoldChallenges = .{ .alpha = alpha, .beta = beta };
        const want = reference.table(resources.pool, arena);
        const got = lanes.table(resources.pool, arena);
        try testing.expect_elements(&want, &got);
        reference.fold(resources.pool, arena, &challenges);
        lanes.fold(resources.pool, arena, &challenges);
    }
    const lifted = arena.push(E, lane_block);
    const p = arena.push(E, lane_block + constants.folding_factor_initial);
    lanes.finish(resources.pool, arena, .{ .lane = p, .weight = lifted });
    try testing.expect_elements(reference.f, p);
    try testing.expect_elements(reference.w, lifted);
}

/// The dense rounds on the transposed stack and dense weight.
fn test_reference(
    arena: *Arena,
    case: *const TestProjected,
    weights: *const TestWeights,
    memory: struct { dense: []E, f: []E, w: []E },
) whir.Dense {
    const stride = 1 << constants.folding_factor_initial;
    assert(memory.f.len == memory.dense.len);
    assert(memory.w.len == memory.dense.len);
    test_dense_weight(arena, weights.claims, weights.lambdas, .{
        .weights = weights.rings,
        .offset = case.offset,
    }, memory.dense);
    test_transpose(K, case.stack, stride, memory.f);
    test_transpose(E, memory.dense, stride, memory.w);
    return .{
        .f = memory.f,
        .w = memory.w,
        .stride = stride,
        .buffers = whir.Dense.push_buffers(arena, memory.f.len, stride),
        .folds = 0,
    };
}

/// The level-0 rounds on the factored weight.
fn test_lane_rounds(
    resources: TestResources,
    case: *const TestProjected,
    weights: *const TestWeights,
    target: struct { terms: *basis.Terms, lanes: *whir_lanes.LaneRounds },
) void {
    const arena = resources.arena;
    const log_n = case.lane_vars + constants.folding_factor_initial;
    const lanes_count = case.stack.len >> @intCast(case.lane_vars);
    assert(lanes_count >= 1);
    const shape = basis.Shape.init(weights.claims, .{
        .log_n = log_n,
        .lane_vars = case.lane_vars,
        .rings_count = @intCast(weights.rings.len),
        .stack_lanes = @intCast(lanes_count),
    });
    assert(shape.claims_count == weights.lambdas.len);
    const memory = basis.Memory.push(arena, &shape);
    basis.initial_basis(resources.pool, target.terms, &memory, &.{
        .log_n = log_n,
        .lane_vars = case.lane_vars,
        .stack = case.stack,
        .claims = weights.claims,
        .lambdas = weights.lambdas,
        .ring_offset = case.offset,
        .rings = weights.rings,
    });
    const lanes_memory = whir_lanes.LaneRounds.Memory.push_top(arena, .{
        .lane_vars = case.lane_vars,
        .lanes_count = @intCast(lanes_count),
        .terms_count = shape.terms_count(),
    });
    target.lanes.init(case.stack, &.{ .terms = target.terms, .a = memory.a }, &lanes_memory);
}
