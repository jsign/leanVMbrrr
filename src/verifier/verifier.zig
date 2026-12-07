//! The native verifier of leanVM execution proofs: single threaded, plain integer arithmetic, and
//! no allocation.
//!
//! Kept close enough to upstream's to read side by side: the same functions, in the same order,
//! with the same constants, and the same order of transcript operations, which is the protocol.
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
pub const bus_grinding_bits = bus.bus_grinding_bits;
pub const min_execution_stacked_log = layout.min_execution_stacked_log;
pub const grinding_bits = sponge.grinding_bits;
pub const rate_scalars = sponge.rate_scalars;
pub const security_bits = sponge.security_bits;

/// Why a proof was rejected. The names are upstream's `VerifierError`. Its `GkrLayer` carries the
/// layer whose children do not match its sumcheck, which a walk leaves in `Memory.diagnostics`.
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
    InducedBasisDimensions,
    WhirFinalQuery,
    WhirTerminal,
    WhirNoTerminalLevel,
    KeccakProduct,
    KeccakLayer,
    KeccakOutputOpening,
    KeccakInputOpening,
    AnnouncedHighLimb,
    PcsInverseRate,
    CommittedSize,
    StackedClaims,
    BytecodeShape,
};

/// A verdict of upstream's, or `LimitExceeded`, which is no verdict: the statement is larger
/// than the memory its caller configured, and it was refused before any work.
pub const Error = VerifierError || error{LimitExceeded};

/// What the caller sizes a `Memory` for.
pub const Limits = struct {
    /// The largest bytecode a walk takes, as a log of its instructions. The eq table of the
    /// high coordinates of the stacked bytecode's point grows with it.
    bytecode_log_max: u32 = 24,
};

pub const Diagnostics = struct {
    /// The layer of the bus GKR that `error.GkrLayer` names, counted from the leaves. Zero when
    /// the last walk met no such error.
    gkr_layer: u32,
};

/// The weight a claim puts on the stack, and the value it claims for it. Upstream boxes a
/// closure per claim.
pub const StackClaim = struct {
    weight: Weight,
    value: E,

    pub const Weight = union(enum) {
        /// The eq weight of a point of the whole stack.
        eq: []const E,
        /// A column's claim at its placement: the eq weight of its point, then of the bits of
        /// its index above its window.
        placed: struct { placement: Placement, point: []const E },
        /// The ring-switched claim. Under a placement it is supported on that region of the
        /// stack, so its weight carries the placement's selector.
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

/// The claims a walk puts on the stack: the ring-switched one, every committed column's, and
/// the OOD sample's.
const stack_claims_walk_max = 1 + bus.column_claims_max + 1;

comptime {
    assert(stack_claims_walk_max <= constants.stacked_claims_max);
    assert(@sizeOf(E) == 16);
}

/// Everything a walk works in. The caller owns it, sizes it once with `size`, and may reuse it
/// for any number of walks, one at a time.
///
/// Every array's bound is a protocol limit, so no proof asks for more:
///
/// - `stack_claims`, `scales`: `constants.stacked_claims_max`.
/// - `ood_point`: `constants.stack_log_max`, the committed variables.
/// - `public_point`: `constants.memory_log_max`. `instance`: `constants.table_log_max`.
/// - `bus`, `keccak`, `whir`: see their `Memory`.
/// - `read_storage`, `read_scalars`: where `Summary.read` lives without allocation.
/// - `bytecode_weights_low`: `bytecode.block_words`, the eq table of the low coordinates of the
///   stacked bytecode's point.
///
/// One bound is the caller's: `bytecode_weights_high`, the eq table of the high coordinates,
/// holds `2^(limits.bytecode_log_max + bus_bits - block_log)` elements past the struct.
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
    /// The point of the steps of a Keccak batch proved alone.
    instance: [constants.table_log_max]E,
    bus: bus.Memory,
    keccak: keccak_gkr.Memory,
    ring: RingSwitch,
    whir: whir.Memory,
    read_storage: transcript_file.ReadStorage,
    read_scalars: [stream_scalars_max]E,
    bytecode_weights_low: [bytecode.block_words]E,
    bytecode_weights_high: []E,

    /// The elements of the eq table of the high coordinates, at these limits.
    fn bytecode_weights_high_count(limits: Limits) u64 {
        assert(limits.bytecode_log_max <= constants.bytecode_log_max);
        const point_max = limits.bytecode_log_max + constants.bus_bits;
        const result = @as(u64, 1) << @intCast(point_max -| bytecode.block_log);
        assert(result >= 1);
        return result;
    }

    /// The bytes a memory of these limits takes.
    pub fn size(limits: Limits) u64 {
        const tail = bytecode_weights_high_count(limits) * @sizeOf(E);
        assert(@sizeOf(Memory) % @alignOf(E) == 0);
        return @sizeOf(Memory) + tail;
    }

    /// A memory in `buffer`, which holds `size(limits)` bytes and outlives it.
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

/// The claims of a stacked opening and the powers that batch them, which is what the opening's
/// terminal check evaluates. Upstream: the closure `evaluate_basis`.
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

/// Discharge every claim on the committed stack in one opening: the same powers of one challenge
/// batch the values into the target, and the weights into the basis WHIR evaluates at its
/// terminal point.
///
/// The challenge is drawn right after the ring switch's map challenges, one verifier message
/// under their one grind (`batch_grinding_bits`), so it takes no grind of its own.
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

/// An OOD sample, read right after its commitment: a grind of `bits`, a point `z` of the
/// committed variables, which `point` takes, then the committed multilinear at `z`, which is
/// returned. Its weight is the eq weight of `z`. Level 0's claim follows every other stacked
/// claim.
pub fn read_ood(transcript: *Transcript, bits: u32, point: []E) Error!E {
    assert(bits > 0);
    assert(point.len <= constants.stack_log_max);
    try transcript.grind_check(bits);
    transcript.samples(point);
    return transcript.next_scalar();
}

/// What a walk of the proof leaves behind, for a prover that proves this verification in turn.
pub const Summary = struct {
    /// The announced sizes: the memory's log size and each table's row count.
    log_memory: u32,
    table_rows: [layout.tables_count]u64,
    log_inv_rate: u32,
    /// Where the bus's bytecode sumcheck leaves the stacked bytecode, `(zeta_low, r)`. Its value
    /// there is the claim an aggregate defers.
    bytecode_point: [bus.bytecode_point_max]E,
    bytecode_point_count: u32,
    /// The stream positions the Keccak reduction reads.
    keccak_scalars: Range,
    /// What the walk read of the proof.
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

/// The sizes that fix how many scalars the stream of an execution proof holds.
pub const StreamShape = struct {
    /// The depth of the bus's push side, which is how many layers its GKR walks.
    bus_depth: u32,
    /// The log height of the tallest table, which is the rounds of the table sumcheck.
    table_log_height: u32,
    keccak: keccak_gkr.KeccakShape,
    stack_log: u32,
};

/// The scalars a walk reads from the stream of a proof of this shape, which is the length of the
/// stream of every proof of this shape that verifies: the eight announced sizes, the root and
/// its OOD sample, the bus, the tables, the Keccak reduction, the ring switch's grind, and the
/// opening.
pub fn stream_scalars(shape: StreamShape) u32 {
    assert(shape.stack_log >= constants.stack_log_min);
    assert(shape.stack_log <= constants.stack_log_max);
    const grind_scalars = transcript_file.grind_scalars;
    const announced = 2 + layout.tables_count;
    const commitment = 2 + grind_scalars(constants.ood_grinding_bits) + 1;
    const n_powers = layout.constraints_count + bus.trees_count;
    const tables = grind_scalars(grinding_bits(n_powers - 1)) +
        bus.table_stream_scalars(shape.table_log_height);
    return announced + commitment + bus.stream_scalars(shape.bus_depth) + tables +
        keccak_gkr.stream_scalars(shape.keccak) + grind_scalars(constants.batch_grinding_bits) +
        whir.stream_scalars(shape.stack_log);
}

/// No execution proof that verifies has a longer stream: every size at the largest a proof
/// announces, and the stack at the size whose opening reads the most. The verifier needs no
/// such bound, because a decoded proof reads its stream out of its bytes. A prover's stream
/// buffer does.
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

/// Verify that `proof` shows an execution of `bytecode` (the stacked bytecode multilinear) on the
/// 256-bit `public_input`. The summary lives in `memory`, until its next walk.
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

/// NOT a verification: the `Summary` of `proof`, read out without checking it. An invalid proof
/// is accepted.
///
/// For a prover that reads its guest's witness out of a proof the guest then verifies in full.
/// It walks the same transcript as `verify_execution` and leaves out every check: the sumcheck,
/// GKR, constraint, Keccak and WHIR terminal identities, the bus count's nonzero check, the proof
/// of work, the bytecode evaluation and the Merkle roots. It still fails on a proof it cannot
/// walk: announced sizes out of range, or a proof that ends early or has bytes left over.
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

/// The shape of a batch of Keccak permutations proved alone, and the IV of its transcript.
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

/// Exposed for the Keccak reduction's benchmark and tests: a batch of `2^log_steps` permutations
/// proved alone, a state committed every `depth` rounds, the committed states the stack's first
/// words and zero past their last lane.
///
/// The proof is the commitment root and its OOD sample, the output lanes claimed at a challenge
/// point, the reduction, then the ring switch and its opening, as in an execution proof. Its
/// public input is the shape, the words `log_steps`, `depth`, `log_inv_rate` and zero, so a proof
/// of one shape verifies for no other.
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
    var halves: [2]E = undefined;
    try transcript.next_scalars(&halves);
    const root = Digest.from_halves(halves);
    const ood_point = memory.ood_point[0..stack_log];
    const ood_value = try read_ood(&transcript, constants.ood_grinding_bits, ood_point);
    // The instance pins the committed middle states, a multilinear identity of degree
    // `log_steps` in it.
    try transcript.grind_check(grinding_bits(shape.log_steps));
    const instance = memory.instance[0..shape.log_steps];
    transcript.samples(instance);
    var output: [keccak.state_lanes]E = undefined;
    try transcript.next_scalars(&output);
    const openings = try keccak_gkr.verify_keccak(
        &memory.keccak,
        &transcript,
        shape,
        .{ .instance = instance, .output = &output },
    );
    try ring_switch.ring_switch(&memory.ring, &transcript, .{
        .point = openings.inputs.point,
        .s = openings.inputs.slices,
    });

    memory.stack_claims_count = 0;
    memory.stack_claim_push(.{
        .weight = .{ .ring_switch = .{ .placement = null, .ring = &memory.ring } },
        .value = memory.ring.target,
    });
    if (openings.outputs) |outputs| {
        memory.stack_claim_push(.{ .weight = .{ .eq = outputs.point }, .value = outputs.value });
    }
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
    // A statement the memory was not sized for is refused before any work.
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

    var halves: [2]E = undefined;
    try transcript.next_scalars(&halves);
    const root = Digest.from_halves(halves);
    const ood_point = memory.ood_point[0..stack_log];
    const ood_value = try read_ood(&transcript, constants.ood_grinding_bits, ood_point);

    try bus.verify_bus_balance(&memory.bus, &memory.layout, &transcript, .{
        .claims = &memory.column_claims,
        .diagnostics = &memory.diagnostics,
    });
    try walk_tables(memory, &transcript);
    try walk_public_input(memory, &transcript, &public_input);
    const inputs = try walk_keccak(memory, &transcript);
    try ring_switch.ring_switch(&memory.ring, &transcript, .{
        .point = inputs.point,
        .s = inputs.slices,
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

/// 8] The bus's bytecode claim, last: a pass over the bytecode.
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

/// 1] The announced sizes: the memory's log size, each table's row count, and the rate, which
/// is returned. They size the layout, which `memory` takes.
fn walk_announced(memory: *Memory, transcript: *Transcript, program: *const Bytecode) Error!u64 {
    const tables_count = layout.tables_count;
    var announced: [2 + tables_count]E = undefined;
    try transcript.next_scalars(&announced);
    for (announced) |value| {
        if (value.c1 != 0) return error.AnnouncedHighLimb;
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

/// 4] The table sumcheck, proving the target the trees' leaf claims derive and that constraints
/// vanish. Every table takes a disjoint range of xi powers for its constraints, then one power
/// per bus tree, shared by every table. The batch is degree `n_powers - 1` in xi. Every table
/// column then has a claim at its table's point.
fn walk_tables(memory: *Memory, transcript: *Transcript) Error!void {
    const n_constraints = layout.constraints_count;
    const n_powers = n_constraints + bus.trees_count;
    try transcript.grind_check(grinding_bits(n_powers - 1));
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

/// 5] Binding the public input: each memory limb's claim is that limb's public line at the
/// challenge, which the verifier evaluates itself, so the prover sends nothing. A line: numerator
/// one, no grind.
fn walk_public_input(
    memory: *Memory,
    transcript: *Transcript,
    public_input: *const Digest,
) Error!void {
    const public_challenge = transcript.sample();
    const halves = public_input.halves();
    // Memory is committed.
    const variables = memory.layout.placements[layout.memory_0].?.variables;
    assert(variables >= constants.memory_log_min);
    assert(variables <= constants.memory_log_max);
    const public_point = memory.public_point[0..variables];
    @memset(public_point, E.zero);
    public_point[0] = public_challenge;
    const public_pairs = [2][2]K{
        .{ .{ .word = halves[0].c0 }, .{ .word = halves[1].c0 } },
        .{ .{ .word = halves[0].c1 }, .{ .word = halves[1].c1 } },
    };
    for ([2]u32{ layout.memory_0, layout.memory_1 }, &public_pairs) |column, *pair| {
        var scratch: [2]E = undefined;
        const value = try multilinear.multilinear_eval(
            K,
            .{ .mle = pair, .point = public_point[0..1], .scratch = &scratch },
        );
        memory.column_claims.push(.{ .column = column, .point = public_point, .value = value });
    }
}

/// 6] The Keccak reduction, from the KECCAK table's claims on its output lanes, which are the
/// reduction's claim on the permutation's output: they leave the batch, their columns having no
/// placement. The summary takes the stream positions it reads, and the committed outputs' claim
/// joins the columns'. Returns the input opening, which the ring switch takes.
fn walk_keccak(memory: *Memory, transcript: *Transcript) Error!keccak_gkr.KeccakOpenings.Input {
    const summary = &memory.summary;
    const log_steps = memory.layout.table_log_heights[layout.op_keccak];
    assert(log_steps == memory.layout.keccak.log_steps);
    const values = memory.bus.table_evaluations(layout.op_keccak);
    summary.keccak_scalars.start = transcript.scalars_count;
    const openings = try keccak_gkr.verify_keccak(
        &memory.keccak,
        transcript,
        memory.layout.keccak,
        .{
            .instance = memory.bus.table_point_slice(log_steps),
            .output = values[layout.keccak_out..][0..keccak.state_lanes],
        },
    );
    summary.keccak_scalars.end = transcript.scalars_count;
    assert(summary.keccak_scalars.start < summary.keccak_scalars.end);
    if (openings.outputs) |outputs| {
        memory.column_claims.push(.{
            .column = layout.qkeccak,
            .point = outputs.point,
            .value = outputs.value,
        });
    }
    return openings.inputs;
}

/// 7] The claims of the stacked opening. The ring-switched claim is supported on q_keccak's
/// region of the stack, so its weight carries the placement's selector, and it leads the batch,
/// taking the first power. The OOD sample's claim follows every other.
fn walk_stack_claims(memory: *Memory, ood_weight: StackClaim.Weight, ood_value: E) void {
    // q_keccak is committed.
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
    // The shape is checked before the proof is read: a batch too small, a depth that does not
    // divide the rounds, a stack outside the window. A shape in the window reads the proof.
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
    // The fixed part is what the protocol's limits come to.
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
