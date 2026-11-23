//! One layer: a claim on the states after a round becomes one on the states before it, in the
//! order `src/verifier/keccak_gkr.zig`'s `verify_layer` reads it (Annex C, `keccak:layer`):
//!
//! 1. the product polynomial `U` (`product.zig`);
//! 2. its evaluation point `s`;
//! 3. a sumcheck over the pack and the segment: its first three rounds from one pass over the
//!    witness (`skip.zig`), the others on a table in the power basis of `s`, which a pass folds
//!    two rounds at a time (`table.zig`);
//! 4. a sumcheck over the bit position, on tables of the 1600 positions;
//! 5. `beta`, which batches what that leaves into one claim, which the linear map takes to the
//!    round's input.
//!
//! Upstream: `crates/experimental_prover/keccak_gkr/src/prover.rs` (`prove_layer`).

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const sponge = @import("../sponge.zig");
const multilinear = @import("../primitives/multilinear.zig");
const verifier_keccak = @import("../verifier/keccak_gkr.zig");
const ProverState = @import("../prover/transcript.zig");
const Pool = @import("../parallel/pool.zig");
const Arena = @import("../memory/arena.zig");
const plan = @import("keccak_gkr.zig");
const protocol = @import("protocol.zig");
const kernels = @import("kernels.zig");
const product = @import("product.zig");
const skip = @import("skip.zig");
const table = @import("table.zig");
const witness_file = @import("witness.zig");
const basis_file = @import("basis.zig");
const bit_fold = @import("../primitives/bit_fold.zig");
const assert = stdx.assert;
const E = field.E;
const Claim = protocol.Claim;
const Witness = witness_file.Witness;
const Basis = basis_file.Basis;
const local_kernel = @import("../kernels/keccak_gkr_local.zig");

const bits = verifier_keccak.bits;
const local_bits = verifier_keccak.local_bits;
const product_bits = verifier_keccak.product_bits;
const along = verifier_keccak.along;
const grinding_bits = sponge.grinding_bits;

/// The bit positions' cube: a power of two that holds the 1600 of them.
const cube = 1 << local_bits;

/// Prove one layer: a claim on the states `step` layers below the outputs becomes `next`, one on
/// the states a layer further down. `tables` is the table step 3 folds, pushed once for every
/// layer.
pub fn prove_layer(pool: *Pool, arena: *Arena, state: *ProverState, options: struct {
    witness: *const Witness,
    step: u32,
    claim: *const Claim,
    tables: *const table.Tables,
    timings: ?*plan.Timings = null,
}, next: *Claim) void {
    const claim = options.claim;
    var clock = plan.Clock.start(options.timings);
    assert(claim != @as(*const Claim, next));
    const shape = options.witness.shape;
    assert(claim.point_count == shape.pack_vars() + shape.segment_log());
    const mark = arena.mark();
    defer arena.release(mark);
    const layer = Layer.init(options.witness, options.step);

    // 1. The product polynomial.
    var polynomial: [product_bits]E = undefined;
    const per_pack = arena.push([product_bits]E, kernels.packs);
    product.polynomial(pool, arena, .{ .layer = &layer, .claim = claim }, .{
        .total = &polynomial,
        .per_pack = per_pack,
    });
    state.add_scalars(&polynomial);
    clock.lap(.product);

    // 2. `s`: the product polynomial has degree product_bits - 1. Bad event, probability
    // `2^-64`: `s` in K (which holds every proper subfield) has no power basis. A verifier
    // accepts any passing nonce, so the prover grinds on.
    const s = state.grind_sample(grinding_bits(product_bits - 1), {}, outside_k);
    protocol.instance_weights(s, &next.mu);
    const kappa = field.sum(&next.mu);
    var sumcheck: Sumcheck = .{
        .value = multilinear.poly_eval(&polynomial, s),
        .point = undefined,
        .point_count = 0,
    };

    // 3. The pack and the segment.
    const folded = &arena.push([bits]E, 1)[0];
    prove_packs(pool, arena, state, .{
        .layer = &layer,
        .claim = claim,
        .s = s,
        .per_pack = per_pack,
        .kappa = kappa,
        .tables = options.tables,
        .clock = &clock,
    }, .{ .sumcheck = &sumcheck, .folded = folded });

    // 4. The bit position.
    var local: [local_bits]E = undefined;
    var t: [3]E = undefined;
    prove_positions(arena, state, .{
        .weights = &claim.weights,
        .folded = folded,
        .kappa = kappa,
    }, .{ .local = &local, .t = &t });
    state.add_scalars(&t);
    clock.lap(.positions);

    // 5. `beta`: the next claim is quadratic in it.
    state.grind(grinding_bits(2));
    const beta = state.sample();
    assert(sumcheck.point_count == claim.point_count);
    next.point_count = sumcheck.point_count;
    @memcpy(next.point[0..sumcheck.point_count], sumcheck.point[0..sumcheck.point_count]);
    protocol.next_weights(arena, &next.weights, .{ .local = &local, .beta = beta });
}

/// Step 3: the sumcheck over the pack and the segment, its first rounds from the skip's pass and
/// the rest on the table. Returns `T`, the state at the bound pack and segment.
fn prove_packs(pool: *Pool, arena: *Arena, state: *ProverState, options: struct {
    layer: *const Layer,
    claim: *const Claim,
    s: E,
    per_pack: []const [product_bits]E,
    kappa: E,
    tables: *const table.Tables,
    clock: *plan.Clock,
}, target: struct { sumcheck: *Sumcheck, folded: *[bits]E }) void {
    const claim = options.claim;
    const sumcheck = target.sumcheck;
    assert(sumcheck.point_count == 0);
    const mark = arena.mark();
    defer arena.release(mark);
    const basis = &arena.push(Basis, 1)[0];
    basis.init(arena.push(bit_fold.Table, basis_file.tables_count), options.s);
    var sums: [skip.ternary_count]E = undefined;
    skip.sums(pool, arena, .{
        .layer = options.layer,
        .claim = claim,
        .s = options.s,
        .basis = basis,
        .per_pack = options.per_pack,
    }, &sums);
    skip.prove_rounds(state, claim, &sums, sumcheck);
    options.clock.lap(.skip);
    const round = &arena.push(table.Round, 1)[0];
    round.init(.{
        .claim = claim,
        .basis = basis,
        .s = options.s,
        .kappa = options.kappa,
        .weights = &arena.push([2 * table.row_words]u64, 1)[0],
        .constant = &arena.push([table.row_words]u64, 1)[0],
        .scratch = &arena.push([table.row_words]u64, 1)[0],
    });
    table.prove_rounds(pool, arena, state, .{
        .layer = options.layer,
        .claim = claim,
        .round = round,
        .tables = options.tables,
        .sumcheck = sumcheck,
        .clock = options.clock,
    }, target.folded);
    assert(sumcheck.point_count == claim.point_count);
    options.clock.lap(.tail);
}

/// The most `prove_layer` pushes on the arena, the table aside: the packs' parts of `U`, then the
/// largest of the product pass, step 3 (the summand, then the skip or the table), step 4 and the
/// next weights.
pub fn arena_bytes(shape: witness_file.Shape, worker_count: u32) u64 {
    const per_pack = plan.arena_bytes([product_bits]E, kernels.packs);
    const basis = plan.arena_bytes(Basis, 1) +
        plan.arena_bytes(bit_fold.Table, basis_file.tables_count);
    const packs = basis + plan.arena_bytes(table.Round, 1) + table.round_arena_bytes() +
        @max(skip.arena_bytes(shape, worker_count), table.arena_bytes(shape, worker_count));
    const positions = plan.arena_bytes([4]E, bits + 1);
    const weights = plan.arena_bytes(E, cube) + plan.arena_bytes([bits]E, 1);
    const polynomial = product.arena_bytes(shape, worker_count);
    const folded = plan.arena_bytes([bits]E, 1);
    const result = per_pack + @max(polynomial, folded + @max(packs, positions, weights));
    assert(result > per_pack);
    assert(worker_count >= 1);
    return result;
}

/// A challenge that lies outside K, so that its powers below 128 are a basis of E.
fn outside_k(context: void, challenge: E) bool {
    _ = context;
    return challenge.c1 != 0;
}

/// The states a layer's passes walk: a task per segment and block held by the witness, the
/// blocks after the written ones all standing for the padding block, which is walked once.
pub const Layer = struct {
    witness: *const Witness,
    /// Per segment, the round whose chi its claim is on.
    rounds: [witness_file.segments_max]u32,
    segment_count: u32,

    fn init(witness: *const Witness, step: u32) Layer {
        const shape = witness.shape;
        assert(step < shape.depth);
        var layer: Layer = .{
            .witness = witness,
            .rounds = undefined,
            .segment_count = shape.segments(),
        };
        for (layer.rounds[0..layer.segment_count], 0..) |*round, m| {
            round.* = shape.round(@intCast(m), step);
        }
        assert(layer.segment_count <= witness_file.segments_max);
        assert(layer.rounds[0] == shape.depth - step);
        return layer;
    }

    pub fn segments(layer: *const Layer) u32 {
        assert(layer.segment_count >= 1);
        assert(layer.segment_count <= witness_file.segments_max);
        return layer.segment_count;
    }

    pub fn n_blocks(layer: *const Layer) u64 {
        const result = layer.witness.shape.n_blocks();
        assert(result >= layer.witness.held());
        assert(result == layer.witness.shape.n_blocks());
        return result;
    }

    /// The blocks holding inputs: every later one is the padding block.
    pub fn written(layer: *const Layer) u64 {
        assert(layer.witness.written <= layer.n_blocks());
        assert(layer.witness.held() >= layer.witness.written);
        return layer.witness.written;
    }

    pub fn n_tasks(layer: *const Layer) u64 {
        const result = layer.segments() * layer.witness.held();
        assert(result >= 1);
        assert(result <= layer.segments() * layer.n_blocks());
        return result;
    }

    /// Block `g` of segment `segment`'s state, sliced: the padding block for every `g` past the
    /// written ones.
    pub fn state(layer: *const Layer, segment: u64, g: u64) *const [witness_file.block_len]u64 {
        assert(segment < layer.segments());
        assert(g < layer.n_blocks());
        return layer.witness.layer(layer.rounds[@intCast(segment)], g);
    }

    /// Task `held * segment + g`'s block.
    pub fn task(layer: *const Layer, index: u64) *const [witness_file.block_len]u64 {
        const held = layer.witness.held();
        assert(index < layer.n_tasks());
        assert(held >= 1);
        return layer.state(index / held, index % held);
    }

    /// Each task's weight in `eq`, a table over the blocks then the segment: the padding block's
    /// is the sum over the blocks it stands for.
    pub fn task_weights(layer: *const Layer, eq: []const E, target: []E) void {
        const blocks = layer.n_blocks();
        const written_count = layer.written();
        const held = layer.witness.held();
        assert(eq.len >= blocks * layer.segments());
        assert(target.len == layer.n_tasks());
        for (0..layer.segments()) |m| {
            const row = eq[m * blocks ..][0..blocks];
            const out = target[m * held ..][0..held];
            @memcpy(out[0..written_count], row[0..written_count]);
            if (written_count < blocks) out[written_count] = field.sum(row[written_count..]);
        }
    }
};

/// The normalized sumcheck over the pack and the segment: `value` is what the rounds still to come
/// must sum to.
pub const Sumcheck = struct {
    value: E,
    point: [protocol.point_max]E,
    point_count: u32,

    /// The values of a round's polynomial without the `eq` factor on its variable, at `0`, `1`
    /// and infinity, and the claim's coordinate on that variable.
    pub const Round = struct { zero: E, one: ?E, infinity: E, r: E };

    /// Send the next round and bind its variable. Returns the challenge. Without `one`,
    /// `value = (1 + r) h(0) + r h(1) = c0 + r (c1 + c2)` gives the coefficient the other values
    /// do not, which needs `r` nonzero.
    pub fn round(sumcheck: *Sumcheck, state: *ProverState, values: Round) E {
        assert(sumcheck.point_count < protocol.point_max);
        const c0 = values.zero;
        const c2 = values.infinity;
        const c1 = if (values.one) |one|
            values.zero.add(one).add(values.infinity)
        else
            sumcheck.value.add(c0).multiply(values.r.invert()).add(c2);
        const coefficients = [3]E{ c0, c1, c2 };
        state.add_round_poly(&coefficients, true);
        const challenge = state.sample();
        sumcheck.value = multilinear.poly_eval(&coefficients, challenge);
        sumcheck.point[sumcheck.point_count] = challenge;
        sumcheck.point_count += 1;
        assert(sumcheck.point_count <= protocol.point_max);
        return challenge;
    }
};

/// Step 4: the sumcheck of `sum over j of w[j] (kappa T[j] + (kappa + T[j + 1]) T[j + 2])` over
/// the bit position, `T` being `folded`, the state at the bound pack and segment. Writes its point
/// and `T`, `T[j + 1]` and `T[j + 2]` there. The cube's entries past the positions are zero, so
/// the tables hold only the positions, and a zero where a round's last pair needs one.
/// Upstream: the bit positions' rounds of `prove_layer`.
fn prove_positions(arena: *Arena, state: *ProverState, options: struct {
    weights: *const [bits]E,
    folded: []const E,
    kappa: E,
}, target: struct { local: *[local_bits]E, t: *[3]E }) void {
    assert(options.folded.len == bits);
    const mark = arena.mark();
    defer arena.release(mark);
    // Entry `j`: the weight, then `T` at `j`, one along and two along.
    const tables = arena.push([4]E, bits + 1);
    for (tables[0..bits], 0..) |*entry, index| {
        const j: u32 = @intCast(index);
        entry.* = .{
            options.weights[j],
            options.folded[j],
            options.folded[along(j, 1)],
            options.folded[along(j, 2)],
        };
    }
    var size: u32 = bits;
    for (target.local) |*coordinate| {
        if (size % 2 == 1) {
            tables[size] = @splat(E.zero);
            size += 1;
        }
        const coefficients = local_kernel.round(tables[0..size], options.kappa);
        state.add_round_poly(&coefficients, false);
        const challenge = state.sample();
        coordinate.* = challenge;
        size /= 2;
        local_kernel.fold(tables, size, challenge);
    }
    assert(size == 1);
    target.t.* = .{ tables[0][1], tables[0][2], tables[0][3] };
}
