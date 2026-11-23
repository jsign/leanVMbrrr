//! Keccak, by GKR over its rounds: a claim on the permutation's output, `depth` layers down to
//! openings of the committed states.
//!
//! A claim is a weighted sum of the bits of one state per segment: the weight of bit `j` of
//! instance `i` of pack `y` in segment `m` is `eq(point, (y, m)) * weights[j] * mu[i]`. A pack is
//! sixteen consecutive steps.
//!
//! Upstream: `crates/verifier/src/keccak.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const sponge = @import("../sponge.zig");
const multilinear = @import("multilinear.zig");
const transcript_file = @import("transcript.zig");
const verifier = @import("verifier.zig");
const assert = stdx.assert;
const E = field.E;
const K = field.K;
const Transcript = transcript_file.Transcript;
const sumcheck = transcript_file.sumcheck;
const grinding_bits = sponge.grinding_bits;
const Error = verifier.Error;

const state_lanes = keccak.state_lanes;
const rounds = keccak.rounds;
const k_bits = constants.k_bits;

/// The variables of an instance's index within its pack. Upstream: PACK_BITS.
pub const pack_bits = 4;
pub const pack = 1 << pack_bits;
pub const embed_bits = 24;
pub const product_bits = 2 * embed_bits - 1;
/// The state's bit positions: `j = z + 64 * (x + 5 * y)` is bit `z` of lane `x + 5 * y`.
pub const bits = 64 * state_lanes;
/// The variables of the cube a bit position embeds in, `z` low, then the lane.
pub const local_bits = 11;
/// The variables of a lane's index.
pub const lane_bits = 5;
/// The variables of a bit's index within its lane.
const z_bits = local_bits - lane_bits;

/// The most segments a batch has, at a depth of one round, and the variables of their index.
const segments_max = rounds;
const segment_bits_max = stdx.log2_ceil(segments_max);
/// The most variables a slot of q_keccak has: a lane of the state each segment starts from.
pub const slot_bits_max = stdx.log2_ceil(state_lanes * segments_max);
/// The most variables a claim's point has: a pack index, then a segment index.
const claim_point_max = constants.table_log_max - pack_bits + segment_bits_max;
/// The most variables an opening's point has: a step, then a slot.
pub const opening_point_max = constants.table_log_max + slot_bits_max;

comptime {
    assert(pack == 16);
    assert(product_bits == 47);
    assert(bits == 1600);
    assert(1 << lane_bits >= state_lanes);
    assert(1 << z_bits == k_bits);
    assert(1 << local_bits >= bits);
    assert(segment_bits_max == 5);
    assert(slot_bits_max == 10);
    assert(constants.keccak_steps_log_min >= pack_bits);
    assert(product_bits <= @bitSizeOf(u64));
}

/// Sixteen bits embed in a binary polynomial of degree at most 23, and a product of two
/// embeddings projects to the AND of what they embed: each unit vector's embedding, and per bit
/// of the projection the product coefficients it is the parity of. Derived in upstream's
/// `formal/Statement/LeanVmVerifier.lean`.
pub const rmfe_embed = [pack]u32{
    0x40c50b, 0x7f79f2, 0x4b4e0a, 0x72740c, 0x5357da, 0x1d1c9e, 0x04be6e, 0x785246,
    0x097cdc, 0x109e7e, 0x1f1454, 0x213cfc, 0x4cfcc8, 0x775770, 0x187386, 0x818a16,
};
pub const rmfe_project = [pack]u64{
    0x1,            0x7fffffffffff, 0x274e9d3a74e9, 0x1d3a74e9d3a7,
    0x65cb972e5cb9, 0x5cb972e5cb97, 0x6690aec7cd21, 0x5d8f9a42bb1f,
    0x73485763e690, 0x3750967c6ea1, 0x12cf8dd4259f, 0x1ba84b3e3750,
    0x0ad0c9f715a1, 0x064fb8ad0c9f, 0x456864fb8ad0, 0x400000000000,
};

comptime {
    for (rmfe_embed) |embedding| assert(embedding >> embed_bits == 0);
    for (rmfe_project) |projection| assert(projection >> product_bits == 0);
}

/// A batch: `2^log_steps` permutations, a state committed every `depth` rounds.
pub const KeccakShape = struct {
    log_steps: u32,
    depth: u32,

    pub fn segments(shape: KeccakShape) u32 {
        assert(shape.depth > 0);
        assert(rounds % shape.depth == 0);
        return rounds / shape.depth;
    }

    /// The variables of a pack's index. Upstream: `pack_bits`.
    fn pack_index_bits(shape: KeccakShape) u32 {
        assert(shape.log_steps >= pack_bits);
        assert(shape.log_steps <= constants.table_log_max);
        return shape.log_steps - pack_bits;
    }

    /// The slot index of q_keccak: lane `l` of the state segment `m` starts from is slot
    /// `25 m + l`.
    pub fn slot_bits(shape: KeccakShape) u32 {
        const result = stdx.log2_ceil(state_lanes * shape.segments());
        assert(result >= lane_bits);
        assert(result <= slot_bits_max);
        return result;
    }
};

/// The scalars the reduction of a batch of this shape reads: the first claim's grind and the
/// committed outputs' claim; per layer the product polynomial, its grind, the two sumchecks,
/// three evaluations and the grind before beta; the output opening, if a segment's output is
/// committed; then the input opening.
pub fn stream_scalars(shape: KeccakShape) u32 {
    const grind_scalars = transcript_file.grind_scalars;
    const sumcheck_scalars = transcript_file.sumcheck_scalars;
    const segments = shape.segments();
    const segment_bits = stdx.log2_ceil(segments);
    assert(segment_bits <= segment_bits_max);
    const slot = sumcheck_scalars(.{ .rounds = shape.slot_bits(), .count = 3, .eq_factor = false });
    const layer = product_bits + grind_scalars(grinding_bits(product_bits - 1)) +
        sumcheck_scalars(.{
            .rounds = shape.pack_index_bits() + segment_bits,
            .count = 3,
            .eq_factor = true,
        }) +
        sumcheck_scalars(.{ .rounds = local_bits, .count = 4, .eq_factor = false }) +
        3 + grind_scalars(grinding_bits(2));
    const committed: u32 = if (segments > 1) 1 + slot + 1 else 0;
    const inputs = sumcheck_scalars(.{ .rounds = pack_bits, .count = 3, .eq_factor = false }) +
        slot + k_bits;
    const first = grind_scalars(grinding_bits(segment_bits + lane_bits));
    const result = first + shape.depth * layer + committed + inputs;
    assert(result > shape.depth * product_bits);
    return result;
}

const Claim = struct {
    value: E,
    /// The weight of each instance of a pack.
    mu: [pack]E,
    /// A pack index, then a segment index.
    point: [claim_point_max]E,
    point_count: u32,
    /// The weight of each bit position.
    weights: [bits]E,

    fn point_slice(claim: *const Claim) []const E {
        assert(claim.point_count <= claim_point_max);
        return claim.point[0..claim.point_count];
    }
};

/// What the reduction works in, and where it leaves its openings.
pub const Memory = struct {
    /// The first claim, which the output opening reads again, and the layers' two in turn.
    claims: [3]Claim,
    /// A layer's weights on the state before chi, which the linear map's transpose then moves.
    weights: [bits]E,
    /// The eq table of an opening's slot.
    slots: [1 << slot_bits_max]E,
    outputs_point: [opening_point_max]E,
    inputs_point: [opening_point_max]E,
    slices: [k_bits]E,
};

/// The position `k` columns along from `j`, in the same row and slice.
pub fn along(j: u32, k: u32) u32 {
    assert(j < bits);
    assert(k < 5);
    const lane = j / 64;
    const z = j % 64;
    return 64 * ((lane % 5 + k) % 5 + 5 * (lane / 5)) + z;
}

/// Where rho and pi take the weight of each position from: position `j` of theta's output
/// carries the weight of position `transpose_sources[j]`.
const transpose_sources: [bits]u16 = blk: {
    @setEvalBranchQuota(100_000);
    var sources: [bits]u16 = undefined;
    for (0..state_lanes) |lane| {
        for (0..64) |z| {
            sources[64 * lane + z] = 64 * @as(u16, keccak.pi_lanes[lane]) +
                (z + keccak.rho_offsets[lane]) % 64;
        }
    }
    break :blk sources;
};

/// The transpose of theta, rho, pi on weight vectors: `<w, L(a)> = <L^T(w), a>`. `T` is K or E.
pub fn linear_transpose(comptime T: type, weights: *const [bits]T, target: *[bits]T) void {
    assert(@intFromPtr(weights) != @intFromPtr(target));
    // The weight each column of theta's output carries.
    var columns: [5 * 64]T = @splat(T.zero);
    for (transpose_sources, 0..) |source, j| {
        const slot = &columns[64 * (j / 64 % 5) + j % 64];
        slot.* = slot.add(weights[source]);
    }
    for (target, transpose_sources, 0..) |*slot, source, j| {
        const x = j / 64 % 5;
        const z = j % 64;
        slot.* = weights[source]
            .add(columns[64 * ((x + 1) % 5) + z])
            .add(columns[64 * ((x + 4) % 5) + (z + 1) % 64]);
    }
}

/// The instance weights of a claim made at the polynomial point `s`: each unit vector's
/// embedding at `s`.
fn instance_weights(s: E, target: *[pack]E) void {
    var powers: [embed_bits]E = undefined;
    field.powers(s, &powers);
    for (target, rmfe_embed) |*weight, embedding| {
        var sum = E.zero;
        for (powers, 0..) |power, bit| {
            if ((embedding >> @intCast(bit)) & 1 == 1) sum = sum.add(power);
        }
        weight.* = sum;
    }
    assert(powers[0].equal(E.one));
}

/// Whether the product polynomial carries the claim: the claim's weighted sum of the packs'
/// unprojected chi, and iota, which flips known positions of lane 0 in every instance.
fn product_carries(
    shape: KeccakShape,
    step: u32,
    claim: *const Claim,
    product: *const [product_bits]E,
) bool {
    assert(step < shape.depth);
    assert(claim.point_count >= shape.pack_index_bits());
    var projected = E.zero;
    for (product, 0..) |coefficient, c| {
        var functional = E.zero;
        for (rmfe_project, claim.mu) |projection, weight| {
            if ((projection >> @intCast(c)) & 1 == 1) functional = functional.add(weight);
        }
        projected = projected.add(functional.multiply(coefficient));
    }

    var segments: [1 << segment_bits_max]E = undefined;
    const segment_point = claim.point_slice()[shape.pack_index_bits()..];
    const segment_weights = segments[0 .. @as(u64, 1) << @intCast(segment_point.len)];
    multilinear.eq_kernel(segment_point, segment_weights);
    var iota = E.zero;
    for (segment_weights[0..shape.segments()], 0..) |weight, segment| {
        const constant = keccak.round_constants[shape.depth * (segment + 1) - step - 1];
        var flipped = E.zero;
        for (claim.weights[0..64], 0..) |position_weight, z| {
            if ((constant >> @intCast(z)) & 1 == 1) flipped = flipped.add(position_weight);
        }
        iota = iota.add(weight.multiply(flipped));
    }
    return projected.add(iota.multiply(field.sum(&claim.mu))).equal(claim.value);
}

/// The claim's position weights at the point `local`, which position `j = 64 lane + z` splits in
/// two: `eq(local, j) = eq_z[z] * eq_lane[lane]`.
fn weights_at_local(
    weights: *const [bits]E,
    eq_z: *const [k_bits]E,
    eq_lane: *const [1 << lane_bits]E,
) E {
    var result = E.zero;
    for (eq_lane[0..state_lanes], 0..) |lane_weight, lane| {
        const lane_weights = weights[64 * lane ..][0..64];
        result = result.add(lane_weight.multiply(multilinear.dot(eq_z, lane_weights)));
    }
    assert(state_lanes * 64 == bits);
    return result;
}

/// The weights of the next claim on the state before chi. `t[k] = sum_j eq[j] T[j + k]`, and
/// position `j` is `k` columns along from `along(j, 5 - k)`, which moves the lane and keeps `z`.
fn chi_weights(
    target: *[bits]E,
    eq_z: *const [k_bits]E,
    eq_lane: *const [1 << lane_bits]E,
    beta: E,
) void {
    var lane_weights: [state_lanes]E = undefined;
    for (&lane_weights, 0..) |*weight, lane| {
        const position: u32 = @intCast(64 * lane);
        const shifted_4 = eq_lane[along(position, 4) / 64];
        const shifted_3 = eq_lane[along(position, 3) / 64];
        weight.* = eq_lane[lane].add(beta.multiply(shifted_4.add(beta.multiply(shifted_3))));
    }
    for (target, 0..) |*slot, j| slot.* = lane_weights[j / 64].multiply(eq_z[j % 64]);
    assert(along(0, 4) == 64 * 4);
    assert(along(64 * 4, 3) == 64 * 2);
}

/// A claim on the states `step` layers below the committed outputs becomes one on the states a
/// layer further down.
fn verify_layer(
    memory: *Memory,
    transcript: *Transcript,
    options: struct { shape: KeccakShape, step: u32, claim: *const Claim, next: *Claim },
) Error!void {
    const claim = options.claim;
    const next = options.next;
    assert(claim != @as(*const Claim, next));
    assert(options.step < options.shape.depth);
    // 1] The product polynomial: the claim's weighted sum of the packs' unprojected chi.
    var product: [product_bits]E = undefined;
    try transcript.next_scalars(&product);
    if (transcript.checked) {
        const carries = product_carries(options.shape, options.step, claim, &product);
        if (!carries) return error.KeccakProduct;
    }

    // 2] At a random point a pack is one field element, and the polynomial's value a sumcheck
    // claim. The polynomial has degree `product_bits - 1`.
    try transcript.grind_check(grinding_bits(product_bits - 1));
    const s = transcript.sample();
    instance_weights(s, &next.mu);
    const kappa = field.sum(&next.mu);
    var value = multilinear.poly_eval(&product, s);

    // 3] The pack and the segment.
    next.point_count = claim.point_count;
    value = try sumcheck(
        transcript,
        .{ .claim = value, .count = 3, .equalities = claim.point_slice() },
        next.point[0..claim.point_count],
    );

    // 4] The bit position: `sum_j w[j] (kappa T[j] + (kappa + T[j + 1]) T[j + 2])`, the weights
    // one more multilinear factor.
    var local: [local_bits]E = undefined;
    value = try sumcheck(transcript, .{ .claim = value, .count = 4, .equalities = null }, &local);
    var t: [3]E = undefined;
    try transcript.next_scalars(&t);
    var eq_z: [k_bits]E = undefined;
    var eq_lane: [1 << lane_bits]E = undefined;
    multilinear.eq_kernel(local[0..z_bits], &eq_z);
    multilinear.eq_kernel(local[z_bits..], &eq_lane);
    if (transcript.checked) {
        const at_local = weights_at_local(&claim.weights, &eq_z, &eq_lane);
        const chi = kappa.multiply(t[0]).add(kappa.add(t[1]).multiply(t[2]));
        if (!at_local.multiply(chi).equal(value)) return error.KeccakLayer;
    }

    // 5] One claim on the state before chi, then on the round's input through the linear map.
    // The next claim is quadratic in beta.
    try transcript.grind_check(grinding_bits(2));
    const beta = transcript.sample();
    chi_weights(&memory.weights, &eq_z, &eq_lane, beta);
    next.value = t[0].add(beta.multiply(t[1].add(beta.multiply(t[2]))));
    linear_transpose(E, &memory.weights, &next.weights);
}

/// A sumcheck over the slot: `target.slot` takes the point it ends on, `target.row` the weight
/// the claim puts on each slice there, and what is left to match is returned.
fn open(
    memory: *Memory,
    transcript: *Transcript,
    options: struct { shape: KeccakShape, claim: *const Claim, first: u32, count: u32, value: E },
    target: struct { slot: []E, row: *[k_bits]E },
) Error!E {
    const shape = options.shape;
    const claim = options.claim;
    assert(target.slot.len == shape.slot_bits());
    assert(options.first + options.count <= shape.segments());
    const value = try sumcheck(
        transcript,
        .{ .claim = options.value, .count = 3, .equalities = null },
        target.slot,
    );
    // The weight on `(slot, z)` is the segment's eq times the claim's position weight, on the
    // slots of the states the claim speaks of: segment `m` holds lane `l` at slot
    // `state_lanes * (first + m) + l`. At the slot challenges, each slot's row of 64 scales by
    // `eq(slot, s)`.
    var segments: [1 << segment_bits_max]E = undefined;
    const segment_point = claim.point_slice()[shape.pack_index_bits()..];
    const segment_weights = segments[0 .. @as(u64, 1) << @intCast(segment_point.len)];
    multilinear.eq_kernel(segment_point, segment_weights);
    const slots = memory.slots[0 .. @as(u64, 1) << @intCast(target.slot.len)];
    multilinear.eq_kernel(target.slot, slots);

    target.row.* = @splat(E.zero);
    for (segment_weights[0..options.count], 0..) |segment_weight, segment| {
        for (0..state_lanes) |lane| {
            const slot = slots[state_lanes * (options.first + segment) + lane];
            const scale = segment_weight.multiply(slot);
            row_add_scaled(target.row, claim.weights[64 * lane ..][0..64], scale);
        }
    }
    return value;
}

fn row_add_scaled(row: *[k_bits]E, weights: *const [k_bits]E, scale: E) void {
    assert(@intFromPtr(row) != @intFromPtr(weights));
    for (row, weights) |*slot, weight| slot.* = slot.add(scale.multiply(weight));
}

/// What the reduction leaves: the committed segment outputs as words at one point of q_keccak,
/// if any segment's output is committed, and the column's 64 slices at another.
pub const KeccakOpenings = struct {
    outputs: ?Output,
    inputs: Input,

    pub const Output = struct { point: []const E, value: E };
    pub const Input = struct { point: []const E, slices: *const [k_bits]E };
};

/// What the first claim is made on: the point of the steps, and the output lanes claimed there.
pub const Claimed = struct { instance: []const E, output: []const E };

/// The first claim: a random claim on every segment's output at `instance`. The last segment's
/// output is the permutation's, claimed by `output`, and the others are committed: their claim
/// is read, and returned.
fn first_claim(
    transcript: *Transcript,
    shape: KeccakShape,
    claimed: Claimed,
    first: *Claim,
) Error!E {
    assert(claimed.instance.len == shape.log_steps);
    assert(claimed.output.len == state_lanes);
    // One message, the segment then the lane: the first claim is multilinear in them.
    const segment_bits = stdx.log2_ceil(shape.segments());
    try transcript.grind_check(grinding_bits(segment_bits + lane_bits));
    var segment_point: [segment_bits_max]E = undefined;
    const segment = segment_point[0..segment_bits];
    transcript.samples(segment);
    const pack_index_bits = shape.pack_index_bits();
    @memcpy(first.point[0..pack_index_bits], claimed.instance[pack_bits..]);
    @memcpy(first.point[pack_index_bits..][0..segment_bits], segment);
    first.point_count = pack_index_bits + segment_bits;

    // The first claim combines the output lanes as words: bit z of a word weighs x^z.
    var lane_point: [lane_bits]E = undefined;
    transcript.samples(&lane_point);
    var lanes: [1 << lane_bits]E = undefined;
    multilinear.eq_kernel(&lane_point, &lanes);
    for (&first.weights, 0..) |*weight, j| {
        weight.* = lanes[j / 64].multiply_k(.{ .word = @as(u64, 1) << @intCast(j % 64) });
    }
    var segments: [1 << segment_bits_max]E = undefined;
    const segment_weights = segments[0 .. @as(u64, 1) << @intCast(segment_bits)];
    multilinear.eq_kernel(segment, segment_weights);
    const output_word = multilinear.dot(lanes[0..state_lanes], claimed.output);
    const last = segment_weights[shape.segments() - 1].multiply(output_word);
    const committed = if (shape.segments() > 1) try transcript.next_scalar() else E.zero;
    first.value = committed.add(last);
    multilinear.eq_kernel(claimed.instance[0..pack_bits], &first.mu);
    return committed;
}

/// The committed outputs, whose instance weights are an eq already: slice 0 holds the slot's
/// weight, the others x^z times it. They open as words at one point of q_keccak: the steps'
/// point, then the slot.
fn open_outputs(memory: *Memory, transcript: *Transcript, options: struct {
    shape: KeccakShape,
    first: *const Claim,
    committed: E,
    instance: []const E,
}) Error!KeccakOpenings.Output {
    const shape = options.shape;
    assert(shape.segments() > 1);
    assert(options.instance.len == shape.log_steps);
    var weights: [k_bits]E = undefined;
    const point = memory.outputs_point[0 .. shape.log_steps + shape.slot_bits()];
    const value = try open(memory, transcript, .{
        .shape = shape,
        .claim = options.first,
        .first = 1,
        .count = shape.segments() - 1,
        .value = options.committed,
    }, .{ .slot = point[shape.log_steps..], .row = &weights });
    const word = try transcript.next_scalar();
    if (transcript.checked) {
        if (!weights[0].multiply(word).equal(value)) return error.KeccakOutputOpening;
    }
    @memcpy(point[0..shape.log_steps], options.instance);
    return .{ .point = point, .value = word };
}

/// The reduction: a random claim on every segment's output at `instance`, `depth` layers down to
/// the committed inputs. The last segment's output is the permutation's, claimed by `output`, its
/// lanes as words at `instance`; the others are committed.
pub fn verify_keccak(
    memory: *Memory,
    transcript: *Transcript,
    shape: KeccakShape,
    claimed: Claimed,
) Error!KeccakOpenings {
    // A replay reaches this with a child's announced shape, where the contract is an error and
    // never a panic. The pack bound is what keeps `pack_index_bits` below from underflowing.
    if (claimed.instance.len != shape.log_steps) return error.AnnouncedTableSizes;
    if (claimed.output.len != state_lanes) return error.AnnouncedTableSizes;
    if (shape.log_steps < pack_bits) return error.AnnouncedTableSizes;
    assert(shape.log_steps <= constants.table_log_max);
    const segments = shape.segments();
    const slot_bits = shape.slot_bits();
    const pack_index_bits = shape.pack_index_bits();

    const first = &memory.claims[0];
    const committed = try first_claim(transcript, shape, claimed, first);
    var claim: *const Claim = first;
    for (0..shape.depth) |step| {
        const next = &memory.claims[1 + step % 2];
        try verify_layer(memory, transcript, .{
            .shape = shape,
            .step = @intCast(step),
            .claim = claim,
            .next = next,
        });
        claim = next;
    }

    var outputs: ?KeccakOpenings.Output = null;
    if (segments > 1) {
        outputs = try open_outputs(memory, transcript, .{
            .shape = shape,
            .first = first,
            .committed = committed,
            .instance = claimed.instance,
        });
    }

    // The inputs: the instances of a pack first, then the slot.
    var weights: [k_bits]E = undefined;
    const point = memory.inputs_point[0 .. shape.log_steps + slot_bits];
    const low = point[0..pack_bits];
    var value = try sumcheck(
        transcript,
        .{ .claim = claim.value, .count = 3, .equalities = null },
        low,
    );
    value = try open(memory, transcript, .{
        .shape = shape,
        .claim = claim,
        .first = 0,
        .count = segments,
        .value = value,
    }, .{ .slot = point[shape.log_steps..], .row = &weights });
    try transcript.next_scalars(&memory.slices);
    if (transcript.checked) {
        var scratch: [pack]E = undefined;
        const mu_at_low = try multilinear.multilinear_eval(
            E,
            .{ .mle = &claim.mu, .point = low, .scratch = &scratch },
        );
        const opened = mu_at_low.multiply(multilinear.dot(&weights, &memory.slices));
        if (!opened.equal(value)) return error.KeccakInputOpening;
    }
    @memcpy(point[pack_bits..][0..pack_index_bits], claim.point[0..pack_index_bits]);
    return .{ .outputs = outputs, .inputs = .{ .point = point, .slices = &memory.slices } };
}

fn test_carryless(a: u64, b: u64) u64 {
    var result: u64 = 0;
    for (0..64) |i| {
        if ((b >> @intCast(i)) & 1 == 1) result ^= a << @intCast(i);
    }
    return result;
}

test "verifier: the embedding projects products to AND" {
    // A product of two embeddings projects to the AND of the bits they embed.
    var x: u64 = 0x9E37_79B9_7F4A_7C15;
    for (0..1000) |_| {
        x = x *% 6364136223846793005 +% 1442695040888963407;
        const operands = [2]u16{ @truncate(x >> 16), @truncate(x >> 40) };
        var embedded: [2]u64 = .{ 0, 0 };
        for (&embedded, operands) |*embedding, operand| {
            for (rmfe_embed, 0..) |unit, i| {
                if ((operand >> @intCast(i)) & 1 == 1) embedding.* ^= unit;
            }
        }
        const product = test_carryless(embedded[0], embedded[1]);
        var projected: u16 = 0;
        for (rmfe_project, 0..) |projection, i| {
            const parity: u16 = @intCast(@popCount(product & projection) & 1);
            projected |= parity << @intCast(i);
        }
        try std.testing.expectEqual(operands[0] & operands[1], projected);
    }
}

test "verifier: linear_transpose is the adjoint of theta, rho and pi" {
    // The linear layer of a round, as `keccak.keccak_f` applies it.
    var x: u64 = 0x2545_F491_4F6C_DD1D;
    var state: [state_lanes]u64 = undefined;
    for (&state) |*lane| {
        x = x *% 6364136223846793005 +% 1442695040888963407;
        lane.* = x;
    }
    var weights: [bits]K = undefined;
    for (&weights) |*weight| {
        x = x *% 6364136223846793005 +% 1442695040888963407;
        weight.* = .{ .word = x };
    }
    var c: [5]u64 = undefined;
    for (&c, 0..) |*column, i| {
        column.* = state[i] ^ state[i + 5] ^ state[i + 10] ^ state[i + 15] ^ state[i + 20];
    }
    var theta = state;
    for (&theta, 0..) |*lane, i| {
        lane.* ^= c[(i % 5 + 4) % 5] ^ std.math.rotl(u64, c[(i % 5 + 1) % 5], 1);
    }
    var image: [state_lanes]u64 = undefined;
    for (theta, 0..) |lane, i| {
        image[keccak.pi_lanes[i]] = std.math.rotl(u64, lane, keccak.rho_offsets[i]);
    }

    var transposed: [bits]K = undefined;
    linear_transpose(K, &weights, &transposed);
    var left = K.zero;
    var right = K.zero;
    for (0..bits) |j| {
        if ((image[j / 64] >> @intCast(j % 64)) & 1 == 1) left = left.add(weights[j]);
        if ((state[j / 64] >> @intCast(j % 64)) & 1 == 1) right = right.add(transposed[j]);
    }
    try std.testing.expectEqual(left.word, right.word);
    try std.testing.expect(left.word != 0);
}

test "verifier: a Keccak shape's slots hold a state per segment" {
    const shape: KeccakShape = .{ .log_steps = 9, .depth = constants.keccak_depth };
    try std.testing.expectEqual(2, shape.segments());
    try std.testing.expectEqual(6, shape.slot_bits());
    try std.testing.expectEqual(5, shape.pack_index_bits());
    const whole: KeccakShape = .{ .log_steps = 20, .depth = 1 };
    try std.testing.expectEqual(slot_bits_max, whole.slot_bits());
    try std.testing.expectEqual(64 * 3 + 7, along(64 * 1 + 7, 2));
    try std.testing.expectEqual(64 * 5 + 7, along(64 * 9 + 7, 1));
}
