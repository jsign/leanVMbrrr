//! The native verifier of leanVM execution proofs: single threaded, plain integer arithmetic, and
//! no allocation.
//!
//! One walk of the protocol serves two entry points. `verify_execution` checks the proof.
//! `replay_unchecked` reads the same `Summary` out of it and checks nothing: every check it
//! leaves out is behind `Transcript.checked`.
//!
//! Where upstream allocates, a walk works in a `Memory` its caller owns, whose size follows from
//! the protocol's limits and from `Limits`. A prepared `Bytecode` lives in storage sized for it.
//!
//! Upstream: `crates/verifier/src/lib.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const sponge = @import("../sponge.zig");
const multilinear = @import("multilinear.zig");
const transcript_file = @import("transcript.zig");
const whir = @import("whir.zig");
const assert = stdx.assert;
const Transcript = transcript_file.Transcript;
const Placement = multilinear.Placement;
const RingSwitch = ring_switch.RingSwitch;

pub const constants = @import("../constants.zig");
pub const bus = @import("bus.zig");
pub const bytecode = @import("bytecode.zig");
pub const da = @import("da.zig");
pub const keccak_gkr = @import("keccak_gkr.zig");
pub const layout = @import("layout.zig");
pub const merkle = @import("merkle.zig");
pub const ring_switch = @import("ring_switch.zig");

pub const E = field.E;
pub const K = field.K;
pub const Digest = keccak.Digest;
pub const Bytecode = bytecode.Bytecode;
pub const MerklePath = merkle.MerklePath;
pub const Read = transcript_file.Read;
pub const committed_lanes = layout.committed_lanes;
pub const WhirConfig = whir.WhirConfig;
pub const Subspace = whir.Subspace;
pub const derive_config = whir.derive_config;
pub const whir_queries = whir.whir_queries;
pub const subspace_roots = whir.subspace_roots;
pub const stack_offsets = multilinear.stack_offsets;
pub const min_execution_stacked_log = layout.min_execution_stacked_log;
pub const rate_scalars = sponge.rate_scalars;
pub const security_bits = sponge.security_bits;

/// Why a proof was rejected. Upstream: `VerifierError`.
pub const VerifierError = error{
    MultilinearSize,
    NotPowerOfTwo,
    ProofExhausted,
    GrindingNonce,
    MerkleRootMismatch,
    ProofNotConsumed,
    GkrLayer,
    BusCountZero,
    BytecodeShare,
    BytecodeValue,
    TableSumcheckTerminal,
    AnnouncedTableSizes,
    WhirShape,
    QueryCountLadder,
    WhirFinalQuery,
    WhirTerminal,
    WhirNoTerminalLevel,
    KeccakProduct,
    KeccakLayer,
    KeccakOpening,
    AnnouncedHighLimb,
    PcsInverseRate,
    CommittedSize,
    StackedClaims,
    BytecodeShape,
};

pub const Error = VerifierError || error{LimitExceeded};

pub const Limits = struct {
    bytecode_log_max: u32 = 24,
};

pub const Diagnostics = struct {
    gkr_layer: u32,
};

pub const StackClaim = struct {
    weight: Weight,
    value: E,

    pub const Weight = union(enum) {
        eq: []const E,
        placed: struct { placement: Placement, point: []const E },
        ring_switch: struct { placement: ?Placement, ring: *const RingSwitch },
    };

    fn weight_at(claim: *const StackClaim, x: []const E) E {
        assert(x.len <= constants.stack_log_max);
        switch (claim.weight) {
            .eq => |point| return multilinear.eq_eval(point, x),
            .placed => |placed| {
                const variables = placed.placement.variables;
                assert(variables <= x.len);
                const window = multilinear.eq_eval(placed.point, x[0..variables]);
                return window.multiply(placed.placement.eq_above(x));
            },
            .ring_switch => |switched| {
                const placement = switched.placement orelse return switched.ring.weight(x);
                assert(placement.variables <= x.len);
                const window = switched.ring.weight(x[0..placement.variables]);
                return placement.eq_above(x).multiply(window);
            },
        }
    }
};

const stack_claims_walk_max = 1 + bus.column_claims_max + 1;

comptime {
    assert(stack_claims_walk_max <= constants.stacked_claims_max);
    assert(@sizeOf(E) == 24);
    assert(keccak_gkr.output_words <= constants.keccak_input_base);
    assert(constants.keccak_input_base + keccak_gkr.input_words <= 1 << constants.keccak_word_bits);
}

pub const Memory = struct {
    limits: Limits,
    diagnostics: Diagnostics,
    summary: Summary,
    layout: layout.Layout,
    column_claims: bus.ColumnClaims,
    stack_claims: [constants.stacked_claims_max]StackClaim,
    stack_claims_count: u32,
    scales: [constants.stacked_claims_max]E,
    ood_point: [constants.stack_log_max]E,
    public_point: [constants.memory_log_max]E,
    instance: [constants.table_log_max]E,
    keccak_output_weights: [keccak_gkr.bits]E,
    bus: bus.Memory,
    keccak: keccak_gkr.Memory,
    ring: RingSwitch,
    whir: whir.Memory,
    read_storage: transcript_file.ReadStorage,
    read_scalars: [stream_scalars_max]E,
    bytecode_weights_low: [bytecode.block_words]E,
    bytecode_weights_high: []E,

    fn bytecode_weights_high_count(limits: Limits) u64 {
        assert(limits.bytecode_log_max <= constants.bytecode_log_max);
        const point_max = limits.bytecode_log_max + constants.bus_bits;
        const result = @as(u64, 1) << @intCast(point_max -| bytecode.block_log);
        assert(result >= 1);
        return result;
    }

    pub fn size(limits: Limits) u64 {
        const tail = bytecode_weights_high_count(limits) * @sizeOf(E);
        assert(@sizeOf(Memory) % @alignOf(E) == 0);
        return @sizeOf(Memory) + tail;
    }

    pub fn init(buffer: []align(@alignOf(Memory)) u8, limits: Limits) *Memory {
        assert(buffer.len >= size(limits));
        const memory: *Memory = @ptrCast(buffer[0..@sizeOf(Memory)]);
        const tail = buffer[@sizeOf(Memory)..];
        const count = bytecode_weights_high_count(limits);
        const high: []E = @alignCast(std.mem.bytesAsSlice(E, tail[0 .. count * @sizeOf(E)]));
        assert(high.len == count);
        assert(@intFromPtr(high.ptr) == @intFromPtr(memory) + @sizeOf(Memory));
        memory.limits = limits;
        memory.diagnostics = .{ .gkr_layer = 0 };
        memory.column_claims.count = 0;
        memory.stack_claims_count = 0;
        memory.bytecode_weights_high = high;
        return memory;
    }

    fn stack_claim_push(memory: *Memory, claim: StackClaim) void {
        assert(memory.stack_claims_count < constants.stacked_claims_max);
        memory.stack_claims[memory.stack_claims_count] = claim;
        memory.stack_claims_count += 1;
    }
};

const StackBasis = struct {
    claims: []const StackClaim,
    scales: []const E,

    fn evaluate(context: *const anyopaque, point: []const E) E {
        const basis: *const StackBasis = @ptrCast(@alignCast(context));
        assert(basis.claims.len == basis.scales.len);
        assert(point.len >= constants.stack_log_min);
        var result = E.zero;
        for (basis.scales, basis.claims) |scale, *claim| {
            result = result.add(scale.multiply(claim.weight_at(point)));
        }
        return result;
    }
};

const StackedOpening = struct {
    root: Digest,
    stack_log: u32,
    lanes: u32,
    log_inv_rate: u64,
};

fn verify_stacked_opening(
    memory: *Memory,
    transcript: *Transcript,
    opening: *const StackedOpening,
) Error!void {
    assert(opening.stack_log >= constants.stack_log_min);
    assert(opening.stack_log <= constants.stack_log_max);
    const claims = memory.stack_claims[0..memory.stack_claims_count];
    if (claims.len > constants.stacked_claims_max) return error.StackedClaims;
    const scales = memory.scales[0..claims.len];
    field.powers(transcript.sample(), scales);
    var target = E.zero;
    for (scales, claims) |scale, *claim| target = target.add(scale.multiply(claim.value));
    const basis: StackBasis = .{ .claims = claims, .scales = scales };
    try whir.verify_whir(&memory.whir, transcript, &.{
        .log_n = opening.stack_log,
        .lanes = opening.lanes,
        .log_inv_rate = opening.log_inv_rate,
        .target = target,
        .root = opening.root,
    }, .{ .context = &basis, .evaluate = StackBasis.evaluate });
}

/// The OOD sample read right after the root commitment. Upstream: `read_ood`.
pub fn read_ood(transcript: *Transcript, point: []E) Error!E {
    assert(point.len <= constants.stack_log_max);
    transcript.samples(point);
    return transcript.next_scalar();
}

pub const Summary = struct {
    log_memory: u32,
    table_rows: [layout.tables_count]u64,
    log_inv_rate: u32,
    bytecode_point: [bus.bytecode_point_max]E,
    bytecode_point_count: u32,
    keccak_scalars: Range,
    read: Read,

    pub const Range = struct { start: u32, end: u32 };

    pub fn bytecode_point_slice(summary: *const Summary) []const E {
        assert(summary.bytecode_point_count <= bus.bytecode_point_max);
        return summary.bytecode_point[0..summary.bytecode_point_count];
    }

    pub fn equal(a: *const Summary, b: *const Summary) bool {
        if (a.log_memory != b.log_memory) return false;
        if (a.log_inv_rate != b.log_inv_rate) return false;
        if (!std.mem.eql(u64, &a.table_rows, &b.table_rows)) return false;
        if (a.keccak_scalars.start != b.keccak_scalars.start) return false;
        if (a.keccak_scalars.end != b.keccak_scalars.end) return false;
        if (a.bytecode_point_count != b.bytecode_point_count) return false;
        for (a.bytecode_point_slice(), b.bytecode_point_slice()) |coordinate_a, coordinate_b| {
            if (!coordinate_a.equal(coordinate_b)) return false;
        }
        return a.read.equal(&b.read);
    }
};

pub const StreamShape = struct {
    bus_depth: u32,
    table_log_height: u32,
    keccak: keccak_gkr.KeccakShape,
    stack_log: u32,
};

/// Scalars recorded in `Read.scalars` for an execution proof of this shape.
pub fn stream_scalars(shape: StreamShape) u32 {
    assert(shape.stack_log >= constants.stack_log_min);
    assert(shape.stack_log <= constants.stack_log_max);
    const announced = 2 + layout.tables_count;
    // Root recorded as 2 scalar halves + 1 OOD value.
    const commitment = 3;
    const tables = bus.table_stream_scalars(shape.table_log_height);
    return announced + commitment + bus.stream_scalars(shape.bus_depth) + tables +
        keccak_gkr.stream_scalars(shape.keccak) + whir.stream_scalars(shape.stack_log);
}

pub const stream_scalars_max: u32 = blk: {
    @setEvalBranchQuota(100_000);
    var max: u32 = 0;
    for (constants.stack_log_min..constants.stack_log_max + 1) |stack_log| {
        max = @max(max, stream_scalars(.{
            .bus_depth = bus.depth_max,
            .table_log_height = constants.table_log_max,
            .keccak = .{ .log_steps = constants.table_log_max, .depth = constants.keccak_depth },
            .stack_log = stack_log,
        }));
    }
    break :blk max;
};

/// Wire bytes read from the front cursor for an execution proof of this shape: 24 bytes per
/// scalar, 32 bytes per Merkle root.
pub fn stream_bytes(shape: StreamShape) u32 {
    assert(shape.stack_log >= constants.stack_log_min);
    assert(shape.stack_log <= constants.stack_log_max);
    const announced = 2 + layout.tables_count;
    const tables = bus.table_stream_scalars(shape.table_log_height);
    const scalar_count = announced + 1 + bus.stream_scalars(shape.bus_depth) + tables +
        keccak_gkr.stream_scalars(shape.keccak);
    const bytes = scalar_count * @sizeOf(E) + keccak.digest_bytes +
        whir.stream_bytes(shape.stack_log);
    assert(bytes <= stream_scalars(shape) * @sizeOf(E));
    return bytes;
}

pub const stream_bytes_max: u32 = blk: {
    @setEvalBranchQuota(100_000);
    var max: u32 = 0;
    for (constants.stack_log_min..constants.stack_log_max + 1) |stack_log| {
        max = @max(max, stream_bytes(.{
            .bus_depth = bus.depth_max,
            .table_log_height = constants.table_log_max,
            .keccak = .{ .log_steps = constants.table_log_max, .depth = constants.keccak_depth },
            .stack_log = stack_log,
        }));
    }
    break :blk max;
};

pub fn verify_execution(
    memory: *Memory,
    program: *const Bytecode,
    public_input: *const [32]u8,
    proof: []const u8,
) Error!*const Summary {
    assert(memory.limits.bytecode_log_max <= constants.bytecode_log_max);
    assert(memory.bytecode_weights_high.len == Memory.bytecode_weights_high_count(memory.limits));
    const options: Walk = .{ .public_input = public_input, .proof = proof, .checked = true };
    return walk(memory, program, options);
}

pub fn replay_unchecked(
    memory: *Memory,
    program: *const Bytecode,
    public_input: *const [32]u8,
    proof: []const u8,
) Error!*const Summary {
    assert(memory.limits.bytecode_log_max <= constants.bytecode_log_max);
    assert(memory.bytecode_weights_high.len == Memory.bytecode_weights_high_count(memory.limits));
    const options: Walk = .{ .public_input = public_input, .proof = proof, .checked = false };
    return walk(memory, program, options);
}

pub const KeccakBatch = struct {
    fiat_shamir_iv: *const [32]u8,
    log_steps: u64,
    depth: u64,
    log_inv_rate: u64,
};

const BatchShape = struct {
    shape: keccak_gkr.KeccakShape,
    stack_log: u32,
};

fn batch_shape(batch: KeccakBatch) Error!BatchShape {
    if (batch.log_steps < constants.keccak_steps_log_min) return error.CommittedSize;
    if (batch.depth == 0) return error.CommittedSize;
    if (keccak.rounds % batch.depth != 0) return error.CommittedSize;
    const depth: u32 = @intCast(batch.depth);
    const slot_bits = (keccak_gkr.KeccakShape{
        .log_steps = constants.keccak_steps_log_min,
        .depth = depth,
    }).slot_bits();
    const stack_log_wide = std.math.add(u64, batch.log_steps, slot_bits) catch {
        return error.CommittedSize;
    };
    if (stack_log_wide < constants.stack_log_min) return error.CommittedSize;
    if (stack_log_wide > constants.stack_log_max) return error.CommittedSize;
    const stack_log: u32 = @intCast(stack_log_wide);
    const shape: keccak_gkr.KeccakShape = .{ .log_steps = stack_log - slot_bits, .depth = depth };
    assert(shape.log_steps == batch.log_steps);
    assert(shape.log_steps <= constants.table_log_max);
    return .{ .shape = shape, .stack_log = stack_log };
}

pub fn verify_keccak_batch(memory: *Memory, batch: KeccakBatch, proof: []const u8) Error!void {
    const validated = try batch_shape(batch);
    const shape = validated.shape;
    const stack_log = validated.stack_log;
    assert(shape.log_steps >= constants.keccak_steps_log_min);
    assert(stack_log <= constants.stack_log_max);

    var statement: [32]u8 = @splat(0);
    std.mem.writeInt(u64, statement[0..8], batch.log_steps, .little);
    std.mem.writeInt(u64, statement[8..16], batch.depth, .little);
    std.mem.writeInt(u64, statement[16..24], batch.log_inv_rate, .little);
    var transcript: Transcript = undefined;
    transcript.init(proof, &.{
        .fiat_shamir_iv = .{ .bytes = batch.fiat_shamir_iv.* },
        .public_input = .{ .bytes = statement },
        .checked = true,
        .storage = &memory.read_storage,
        .scalars = null,
    });
    const root = try transcript.next_digest();
    const ood_point = memory.ood_point[0..stack_log];
    const ood_value = try read_ood(&transcript, ood_point);
    const instance = memory.instance[0..shape.log_steps];
    transcript.samples(instance);
    var lane_challenges: [keccak_gkr.lane_bits]E = undefined;
    transcript.samples(&lane_challenges);
    var lane_weights: [1 << keccak_gkr.lane_bits]E = undefined;
    multilinear.eq_kernel(&lane_challenges, &lane_weights);
    const output_value = try transcript.next_scalar();
    keccak_gkr.output_weights(lane_weights[0..keccak.state_lanes], &memory.keccak_output_weights);
    const opening = try keccak_gkr.verify_keccak(&memory.keccak, &transcript, shape, .{
        .instance = instance,
        .output = &memory.keccak_output_weights,
        .output_value = output_value,
        .inputs = &.{},
        .input_value = E.zero,
    });
    ring_switch.ring_switch(&memory.ring, &transcript, .{
        .point = opening.point,
        .s = opening.slices,
    });

    memory.stack_claims_count = 0;
    memory.stack_claim_push(.{
        .weight = .{ .ring_switch = .{ .placement = null, .ring = &memory.ring } },
        .value = memory.ring.target,
    });
    memory.stack_claim_push(.{ .weight = .{ .eq = ood_point }, .value = ood_value });
    const states: u64 = @as(u64, keccak.state_lanes) * shape.segments();
    const lanes = layout.committed_lanes(states << @intCast(shape.log_steps), stack_log);
    try verify_stacked_opening(memory, &transcript, &.{
        .root = root,
        .stack_log = stack_log,
        .lanes = lanes,
        .log_inv_rate = batch.log_inv_rate,
    });
    _ = try transcript.finish();
}

const Walk = struct { public_input: *const [32]u8, proof: []const u8, checked: bool };

fn walk(memory: *Memory, program: *const Bytecode, options: Walk) Error!*const Summary {
    const bytecode_log_limit = memory.limits.bytecode_log_max + constants.bus_bits;
    if (program.len() > @as(u64, 1) << @intCast(bytecode_log_limit)) return error.LimitExceeded;
    memory.diagnostics = .{ .gkr_layer = 0 };
    memory.column_claims.count = 0;
    const public_input: Digest = .{ .bytes = options.public_input.* };
    var transcript: Transcript = undefined;
    transcript.init(options.proof, &.{
        .fiat_shamir_iv = program.fiat_shamir_iv,
        .public_input = public_input,
        .checked = options.checked,
        .storage = &memory.read_storage,
        .scalars = &memory.read_scalars,
    });
    const log_inverse_rate = try walk_announced(memory, &transcript, program);
    const stack_log = memory.layout.stack_log;
    assert(stack_log >= constants.stack_log_min);
    assert(stack_log <= constants.stack_log_max);

    const root = try transcript.next_digest();
    const ood_point = memory.ood_point[0..stack_log];
    const ood_value = try read_ood(&transcript, ood_point);

    try bus.verify_bus_balance(&memory.bus, &memory.layout, &transcript, .{
        .claims = &memory.column_claims,
        .diagnostics = &memory.diagnostics,
    });
    try walk_tables(memory, &transcript);
    try walk_public_input(memory, &transcript, &public_input);
    const opening = try walk_keccak(memory, &transcript);
    ring_switch.ring_switch(&memory.ring, &transcript, .{
        .point = opening.point,
        .s = opening.slices,
    });
    walk_stack_claims(memory, .{ .eq = ood_point }, ood_value);
    try verify_stacked_opening(memory, &transcript, &.{
        .root = root,
        .stack_log = stack_log,
        .lanes = memory.layout.stack_lanes,
        .log_inv_rate = log_inverse_rate,
    });
    try walk_bytecode(memory, program, transcript.checked);

    const summary = &memory.summary;
    summary.read = try transcript.finish();
    const bytecode_point = memory.bus.bytecode_point_slice();
    summary.log_memory = memory.layout.log_memory;
    summary.log_inv_rate = @intCast(log_inverse_rate);
    summary.bytecode_point_count = @intCast(bytecode_point.len);
    @memcpy(summary.bytecode_point[0..bytecode_point.len], bytecode_point);
    return summary;
}

fn walk_bytecode(memory: *Memory, program: *const Bytecode, checked: bool) Error!void {
    const bytecode_point = memory.bus.bytecode_point_slice();
    assert(bytecode_point.len >= constants.bus_bits);
    if (!checked) return;
    const value = try program.evaluate(bytecode_point, .{
        .low_weights = &memory.bytecode_weights_low,
        .high_weights = memory.bytecode_weights_high,
    });
    if (!value.equal(memory.bus.bytecode_value)) return error.BytecodeValue;
}

fn walk_announced(memory: *Memory, transcript: *Transcript, program: *const Bytecode) Error!u64 {
    const tables_count = layout.tables_count;
    var announced: [2 + tables_count]E = undefined;
    try transcript.next_scalars(&announced);
    for (announced) |value| {
        if (value.c1 != 0 or value.c2 != 0) return error.AnnouncedHighLimb;
    }
    const log_memory = announced[0].c0;
    const table_rows = &memory.summary.table_rows;
    for (table_rows, announced[1..][0..tables_count]) |*rows, value| rows.* = value.c0;
    const log_inverse_rate = announced[1 + tables_count].c0;
    if (log_inverse_rate < constants.log_inv_rate_min) return error.PcsInverseRate;
    if (log_inverse_rate > constants.log_inv_rate_max) return error.PcsInverseRate;
    try layout.build_layout(&memory.layout, program, log_memory, table_rows);
    if (memory.layout.stack_log < constants.stack_log_min) return error.CommittedSize;
    if (memory.layout.stack_log > constants.stack_log_max) return error.CommittedSize;
    assert(memory.layout.log_memory == log_memory);
    assert(transcript.scalars_count == announced.len);
    return log_inverse_rate;
}

fn walk_tables(memory: *Memory, transcript: *Transcript) Error!void {
    const n_constraints = layout.constraints_count;
    const n_powers = n_constraints + bus.trees_count;
    const xi = transcript.sample();
    var xi_powers: [n_powers]E = undefined;
    field.powers(xi, &xi_powers);
    const constraint_powers = xi_powers[0..n_constraints];
    const form_powers = xi_powers[n_constraints..];
    assert(xi_powers[0].equal(E.one));
    const target = multilinear.dot(form_powers, &memory.bus.totals);
    try bus.table_sumcheck(&memory.bus, &memory.layout, transcript, .{
        .constraint_powers = constraint_powers,
        .form_powers = form_powers,
        .target = target,
    });
    const count_before = memory.column_claims.count;
    for (layout.global_column_bases, memory.layout.table_log_heights, 0..) |base, height, table| {
        const point = memory.bus.table_point_slice(height);
        for (memory.bus.table_evaluations(@intCast(table)), 0..) |value, local| {
            memory.column_claims.push(.{
                .column = base + @as(u32, @intCast(local)),
                .point = point,
                .value = value,
            });
        }
    }
    assert(memory.column_claims.count == count_before + layout.table_columns_count);
}

fn walk_public_input(
    memory: *Memory,
    transcript: *Transcript,
    public_input: *const Digest,
) Error!void {
    const public_challenge = transcript.sample();
    const halves = public_input.halves();
    const variables = memory.layout.placements[layout.memory_0].?.variables;
    assert(variables >= constants.memory_log_min);
    assert(variables <= constants.memory_log_max);
    const public_point = memory.public_point[0..variables];
    @memset(public_point, E.zero);
    public_point[0] = public_challenge;
    const public_pairs = [3][2]K{
        .{ .{ .word = halves[0].c0 }, .{ .word = halves[1].c0 } },
        .{ .{ .word = halves[0].c1 }, .{ .word = halves[1].c1 } },
        .{ .{ .word = halves[0].c2 }, .{ .word = halves[1].c2 } },
    };
    const cols = [3]u32{ layout.memory_0, layout.memory_1, layout.memory_2 };
    for (cols, &public_pairs) |column, *pair| {
        var scratch: [2]E = undefined;
        const value = try multilinear.multilinear_eval(
            K,
            .{ .mle = pair, .point = public_point[0..1], .scratch = &scratch },
        );
        memory.column_claims.push(.{ .column = column, .point = public_point, .value = value });
    }
}

fn walk_keccak(memory: *Memory, transcript: *Transcript) Error!keccak_gkr.Opening {
    const summary = &memory.summary;
    const log_steps = memory.layout.table_log_heights[layout.op_keccak];
    assert(log_steps == memory.layout.keccak.log_steps);
    const values = memory.bus.table_evaluations(layout.op_keccak);
    const out_values = values[layout.keccak_out..][0..keccak_gkr.output_words];
    const in_values = values[layout.keccak_inw..][0..keccak_gkr.input_words];

    summary.keccak_scalars.start = transcript.scalars_count;
    var word_challenges: [constants.keccak_word_bits]E = undefined;
    transcript.samples(&word_challenges);
    var word_weights: [1 << constants.keccak_word_bits]E = undefined;
    multilinear.eq_kernel(&word_challenges, &word_weights);
    const w_out = word_weights[0..keccak_gkr.output_words];
    const w_in = word_weights[constants.keccak_input_base..][0..keccak_gkr.input_words];
    keccak_gkr.output_weights(w_out, &memory.keccak_output_weights);
    const opening = try keccak_gkr.verify_keccak(
        &memory.keccak,
        transcript,
        memory.layout.keccak,
        .{
            .instance = memory.bus.table_point_slice(log_steps),
            .output = &memory.keccak_output_weights,
            .output_value = multilinear.dot(w_out, out_values),
            .inputs = w_in,
            .input_value = multilinear.dot(w_in, in_values),
        },
    );
    summary.keccak_scalars.end = transcript.scalars_count;
    assert(summary.keccak_scalars.start < summary.keccak_scalars.end);
    return opening;
}

fn walk_stack_claims(memory: *Memory, ood_weight: StackClaim.Weight, ood_value: E) void {
    const qkeccak = memory.layout.placements[layout.qkeccak].?;
    assert(memory.ring.point.len == qkeccak.variables);
    memory.stack_claims_count = 0;
    memory.stack_claim_push(.{
        .weight = .{ .ring_switch = .{ .placement = qkeccak, .ring = &memory.ring } },
        .value = memory.ring.target,
    });
    for (memory.column_claims.slice()) |*claim| {
        const stacked = claim.on_stack(&memory.layout) orelse continue;
        memory.stack_claim_push(stacked);
    }
    memory.stack_claim_push(.{ .weight = ood_weight, .value = ood_value });
    assert(memory.stack_claims_count <= stack_claims_walk_max);
}

test "verifier: verify_keccak_batch rejects an overflowing log_steps" {
    const gpa = std.testing.allocator;
    const limits: Limits = .{ .bytecode_log_max = 10 };
    const buffer = try gpa.alignedAlloc(u8, .of(Memory), Memory.size(limits));
    defer gpa.free(buffer);
    const memory = Memory.init(buffer, limits);

    const iv: [32]u8 = @splat(0);
    var batch: KeccakBatch = .{
        .fiat_shamir_iv = &iv,
        .log_steps = std.math.maxInt(u64),
        .depth = 12,
        .log_inv_rate = constants.log_inv_rate_min,
    };
    try std.testing.expectError(error.CommittedSize, verify_keccak_batch(memory, batch, &.{}));
    const refused = [_][2]u64{
        .{ 8, 12 }, .{ 9, 0 }, .{ 9, 5 }, .{ 9, 48 }, .{ 9, 12 }, .{ 25, 12 }, .{ 26, 24 },
    };
    for (refused) |shape| {
        batch.log_steps = shape[0];
        batch.depth = shape[1];
        const verdict = verify_keccak_batch(memory, batch, &.{});
        try std.testing.expectError(error.CommittedSize, verdict);
    }
    for ([_][2]u64{ .{ 10, 12 }, .{ 24, 12 }, .{ 25, 24 }, .{ 20, 1 } }) |shape| {
        batch.log_steps = shape[0];
        batch.depth = shape[1];
        const verdict = verify_keccak_batch(memory, batch, &.{});
        try std.testing.expectError(error.ProofExhausted, verdict);
    }
}

test "verifier: a memory's size follows from its limits" {
    const small = Memory.size(.{ .bytecode_log_max = 0 });
    try std.testing.expectEqual(@sizeOf(Memory) + @sizeOf(E), small);
    try std.testing.expectEqual(small, Memory.size(.{ .bytecode_log_max = 10 }));
    try std.testing.expectEqual(@sizeOf(Memory) + (1 << 20) * @sizeOf(E), Memory.size(.{
        .bytecode_log_max = constants.bytecode_log_max,
    }));
    try std.testing.expectEqual(@sizeOf(Memory) + (1 << 14) * @sizeOf(E), Memory.size(.{}));
    try std.testing.expect(@sizeOf(Memory) < 1 << 22);
}

test {
    _ = bus;
    _ = bytecode;
    _ = da;
    _ = keccak_gkr;
    _ = layout;
    _ = merkle;
    _ = multilinear;
    _ = ring_switch;
    _ = transcript_file;
    _ = whir;
    _ = constants;
    _ = @import("vectors_test.zig");
}
