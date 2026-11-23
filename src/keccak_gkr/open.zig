//! From the two claims the layers leave to openings of the commitment.
//!
//! A claim weighs every bit of the committed states it speaks of. The commitment holds those bits
//! as lanes, 64 positions to a word, so an opening is the 64 partial evaluations along `z` at one
//! point of the word index, an instance then a slot. A short sumcheck over the slot (and, for a
//! claim whose instance weights are not an `eq`, over the instances of a pack) gets there. The
//! first claim weighs the bits of a word as the word itself does, so its 64 evaluations are only
//! ever needed as the one they add up to: the committed polynomial at that point.
//!
//! Upstream: `crates/experimental_prover/keccak_gkr/src/open.rs`, which folds the inputs' packs
//! from the sliced witness; here they are folded from the committed block, 64 packs at a time.
//! Its `Openings::into_pcs_claims`, which builds the PCS's claim types, belongs with the PCS and
//! is not here.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const primitives_field = @import("../primitives/field.zig");
const bit_fold = @import("../primitives/bit_fold.zig");
const multilinear = @import("../primitives/multilinear.zig");
const verifier_keccak = @import("../verifier/keccak_gkr.zig");
const sumcheck = @import("../pcs/sumcheck.zig");
const ProverState = @import("../prover/transcript.zig");
const Pool = @import("../parallel/pool.zig");
const Arena = @import("../memory/arena.zig");
const plan = @import("keccak_gkr.zig");
const protocol = @import("protocol.zig");
const witness = @import("witness.zig");
const slices_kernel = @import("../kernels/keccak_gkr_slices.zig");
const kernels_field = @import("../kernels/field.zig");
const assert = stdx.assert;
const E = field.E;
const K = field.K;
const BitFold = bit_fold.BitFold;
const Claim = protocol.Claim;
const Shape = witness.Shape;

const bits = verifier_keccak.bits;
const pack = verifier_keccak.pack;
const pack_bits = verifier_keccak.pack_bits;
const state_lanes = keccak.state_lanes;
const opening_point_max = verifier_keccak.opening_point_max;
/// Bits of a word: an opening of the inputs sends one evaluation per bit position along `z`.
const word_bits = 64;

/// What the reduction leaves for the commitment to answer, both sent: the committed segment
/// outputs as words at the point `outputs`, if a segment's output is committed at all, and the
/// inputs' 64 slices (bit `z` of every word, as a multilinear) at the point `inputs`. A point is
/// an instance, then a slot.
pub const Openings = struct {
    outputs_point: [opening_point_max]E,
    /// Zero when no segment's output is committed.
    outputs_count: u32,
    inputs_point: [opening_point_max]E,
    inputs_count: u32,

    /// Upstream: `outputs`.
    pub fn outputs(openings: *const Openings) ?[]const E {
        assert(openings.outputs_count <= opening_point_max);
        if (openings.outputs_count == 0) return null;
        assert(openings.outputs_count == openings.inputs_count);
        return openings.outputs_point[0..openings.outputs_count];
    }

    /// Upstream: `inputs`.
    pub fn inputs(openings: *const Openings) []const E {
        assert(openings.inputs_count > pack_bits);
        assert(openings.inputs_count <= opening_point_max);
        return openings.inputs_point[0..openings.inputs_count];
    }
};

/// The most `output_words` pushes on the arena: an evaluation's two `eq` tables and the high one's
/// scratch, then the word weights.
pub fn output_words_arena_bytes(shape: Shape) u64 {
    const low = @min(shape.n_log, multilinear.mle_low_variables);
    const serial = multilinear.mle_eval_scratch_count(shape.n_log);
    const evaluation = plan.arena_bytes(E, @as(u64, 1) << @intCast(low)) +
        plan.eq_arena_bytes(shape.n_log - low) + plan.arena_bytes(E, serial);
    const result = @max(evaluation, plan.arena_bytes(E, @as(u64, 1) << @intCast(shape.slot_log())));
    assert(result >= evaluation);
    assert(low >= 1);
    return result;
}

/// The most `open_outputs` or `open_inputs` pushes on the arena: the folded slices, then the
/// largest of their scratch (the packs' `eq` table and its bit folds) and the slot weights with
/// the rows at the instance.
pub fn arena_bytes(shape: Shape, worker_count: u32) u64 {
    const slot_count = @as(u64, 1) << @intCast(shape.slot_log());
    const high_vars = shape.pack_vars() - @min(shape.pack_vars(), chunk_vars);
    const folded = plan.arena_bytes(E, pack * word_bits * slot_count);
    const scratch = plan.arena_bytes(slices_kernel.Tables, 1) + plan.eq_arena_bytes(high_vars) +
        plan.arena_bytes(slices_kernel.Sums, worker_count);
    const rows = 2 * plan.arena_bytes(E, word_bits * slot_count);
    const result = folded + @max(scratch, rows);
    assert(result > folded);
    assert(result >= plan.arena_bytes(E, slot_count));
    return result;
}

/// The weight a claim puts on each `(slot, z)`: its position weights, on the slots of the states
/// it speaks of, scaled by the segment. `first` is the state segment 0 claims, and only the first
/// `count` segments' states are committed.
fn slot_weights(
    shape: Shape,
    claim: *const Claim,
    segments: struct { first: u32, count: u32 },
    target: []E,
) void {
    assert(target.len == @as(u64, word_bits) << @intCast(shape.slot_log()));
    assert(segments.first + segments.count <= shape.segments());
    var segment_buffer: [1 << protocol.segment_bits_max]E = undefined;
    const weights = segment_weights(shape, claim, &segment_buffer);
    @memset(target, E.zero);
    for (0..segments.count) |segment| {
        const base = word_bits * state_lanes * (segments.first + segment);
        for (target[base..][0..bits], claim.weights) |*slot, weight| {
            slot.* = weights[segment].multiply(weight);
        }
    }
}

/// The claim's weight on each segment index: `eq(point[pack_vars..], segment)`.
fn segment_weights(
    shape: Shape,
    claim: *const Claim,
    target: *[1 << protocol.segment_bits_max]E,
) []const E {
    const point = claim.point_slice()[shape.pack_vars()..];
    assert(point.len == shape.segment_log());
    const result = target[0 .. @as(u32, 1) << @intCast(point.len)];
    multilinear.eq_table_serial(point, result);
    assert(result.len >= shape.segments());
    return result;
}

/// Every slot of the committed block at a pack `point`, keeping the sixteen instances of a pack
/// apart: entry `(i + 16 * slot) * 64 + z` is the sum over packs `y` of `eq(point, y)` times bit
/// `z` of slot `slot` of instance `16 * y + i`. An opening is of the whole block, so the slots the
/// claim puts no weight on are evaluated too: the spare ones past `Shape.slots` carry other
/// columns (`lean_vm_core::cpu::keccak_value`), and the fold that follows must see them.
///
/// `eq(point, y)` is the product of a low weight, on the pack's index in a chunk of 64, and a high
/// one, on the chunk. A chunk's words, bit-transposed, give per instance and `z` a row of 64 bits,
/// one per pack, whose weighted sum is eight lookups in the low weights' subset sums, which every
/// chunk shares (`src/kernels/keccak_gkr_slices.zig`); only that sum meets the high weight.
fn slices(pool: *Pool, arena: *Arena, shape: Shape, options: struct {
    committed: []const K,
    point: []const E,
}, target: []E) void {
    const point = options.point;
    assert(point.len == shape.pack_vars());
    assert(target.len == @as(u64, pack * word_bits) << @intCast(shape.slot_log()));
    const mark = arena.mark();
    defer arena.release(mark);
    const low_vars = @min(point.len, chunk_vars);
    var low: [slices_kernel.chunk_packs]E = @splat(E.zero);
    multilinear.eq_table_serial(point[0..low_vars], low[0 .. @as(u32, 1) << @intCast(low_vars)]);
    const tables = &arena.push(slices_kernel.Tables, 1)[0];
    slices_kernel.tables_init(tables, &low);
    const high = arena.push(E, @as(u64, 1) << @intCast(point.len - low_vars));
    multilinear.eq_table(pool, arena, point[low_vars..], high);
    const job: SlicesJob = .{
        .n = shape.n(),
        .committed = options.committed,
        .tables = tables,
        .high = high,
        .sums = arena.push(slices_kernel.Sums, pool.worker_count),
        .target = target,
    };
    pool.for_each_range(@as(u64, 1) << @intCast(shape.slot_log()), &job, SlicesJob.run);
}

/// Pack variables a chunk of the slices' fold takes: 64 packs.
const chunk_vars = 6;

comptime {
    assert(1 << chunk_vars == slices_kernel.chunk_packs);
    assert(slices_kernel.pack == pack);
}

/// Every slot's slices, a slot per task, each worker summing a slot's chunks in its own sums.
const SlicesJob = struct {
    n: u64,
    committed: []const K,
    tables: *const slices_kernel.Tables,
    high: []const E,
    sums: []slices_kernel.Sums,
    target: []E,

    fn run(job: *const SlicesJob, worker: u32, range: Pool.Range) void {
        assert(worker < job.sums.len);
        assert(range.end * job.n <= job.committed.len);
        const sums = &job.sums[worker];
        for (range.start..range.end) |slot| {
            const words: []const u64 = @ptrCast(job.committed[slot * job.n ..][0..job.n]);
            @memset(std.mem.sliceAsBytes(sums), 0);
            for (job.high, 0..) |weight, chunk| {
                const start = chunk * slices_kernel.chunk_words;
                const end = @min(start + slices_kernel.chunk_words, words.len);
                slices_kernel.add_chunk(job.tables, words[start..end], weight, sums);
            }
            const out = job.target[slot * pack * word_bits ..][0 .. pack * word_bits];
            for (sums, 0..) |*rows, i| {
                for (rows, out[i * word_bits ..][0..word_bits]) |sum, *value| {
                    const reduced = kernels_field.reduce_e(sum);
                    value.* = .{ .c0 = reduced[0], .c1 = reduced[1] };
                }
            }
        }
    }
};

/// The weight a word-level claim puts on each slot of the committed segment outputs, every
/// segment's but the last: what `slot_weights` gives its bit 0.
fn word_weights(shape: Shape, claim: *const Claim, target: []E) void {
    assert(target.len == @as(u64, 1) << @intCast(shape.slot_log()));
    assert(shape.segments() > 1);
    var segment_buffer: [1 << protocol.segment_bits_max]E = undefined;
    const weights = segment_weights(shape, claim, &segment_buffer);
    @memset(target, E.zero);
    for (0..shape.segments() - 1) |segment| {
        for (0..state_lanes) |lane| {
            const weight = claim.weights[word_bits * lane];
            target[state_lanes * (1 + segment) + lane] = weights[segment].multiply(weight);
        }
    }
}

/// Every slot of the committed block as a word, at an instance point, into `words`, and the part
/// of the word-level `claim` on the committed segment outputs among them. An opening is of the
/// whole block, so the slots the claim puts no weight on are evaluated too: the spare ones past
/// `Shape.slots` carry other columns (`lean_vm_core::cpu::keccak_value`), and the fold that
/// follows must see them.
pub fn output_words(pool: *Pool, arena: *Arena, options: struct {
    shape: Shape,
    committed: []const K,
    instance: []const E,
    claim: *const Claim,
}, words: []E) E {
    const shape = options.shape;
    const n = shape.n();
    assert(options.instance.len == shape.n_log);
    assert(words.len == @as(u64, 1) << @intCast(shape.slot_log()));
    for (words, 0..) |*word, slot| {
        const column = options.committed[slot * n ..][0..n];
        word.* = multilinear.mle_eval_par(pool, arena, column, options.instance);
    }
    if (shape.segments() == 1) return E.zero;
    const mark = arena.mark();
    defer arena.release(mark);
    const weights = arena.push(E, words.len);
    word_weights(shape, options.claim, weights);
    return primitives_field.dot(words, weights);
}

/// Open the part of the first claim on the committed segment outputs, whose instance weights are
/// `eq(instance, .)` and whose position weights are those of a word, from `words`, every slot at
/// `instance`: write the opening's point into `openings`.
pub fn open_outputs(arena: *Arena, state: *ProverState, options: struct {
    shape: Shape,
    instance: []const E,
    claim: *const Claim,
    words: []E,
}, openings: *Openings) void {
    const shape = options.shape;
    assert(options.instance.len == shape.n_log);
    assert(shape.segments() > 1);
    const mark = arena.mark();
    defer arena.release(mark);
    const weights = arena.push(E, options.words.len);
    word_weights(shape, options.claim, weights);
    const point = openings.outputs_point[0 .. shape.n_log + shape.slot_log()];
    sumcheck.product_sumcheck(state, &.{
        .a = options.words,
        .b = weights,
        .width = 1,
        .scale = E.one,
    }, point[shape.n_log..]);
    state.add_scalar(options.words[0]);
    @memcpy(point[0..shape.n_log], options.instance);
    openings.outputs_count = @intCast(point.len);
}

/// Open the claim on the inputs: the instances of a pack first, then the slot. Writes the
/// opening's point into `openings`.
pub fn open_inputs(pool: *Pool, arena: *Arena, state: *ProverState, options: struct {
    shape: Shape,
    committed: []const K,
    claim: *const Claim,
}, openings: *Openings) void {
    const shape = options.shape;
    const claim = options.claim;
    const slot_count = @as(u64, 1) << @intCast(shape.slot_log());
    assert(claim.point_count == shape.pack_vars() + shape.segment_log());
    const mark = arena.mark();
    defer arena.release(mark);
    const pack_point = claim.point[0..shape.pack_vars()];
    const folded = arena.push(E, pack * word_bits * slot_count);
    slices(pool, arena, shape, .{ .committed = options.committed, .point = pack_point }, folded);
    const weights = arena.push(E, word_bits * slot_count);
    slot_weights(shape, claim, .{ .first = 0, .count = shape.segments() }, weights);

    // Per instance of a pack, the weighted sum over slots and positions.
    var per_instance: [pack]E = undefined;
    for (&per_instance, 0..) |*sum, i| {
        sum.* = E.zero;
        for (0..slot_count) |slot| {
            const row = folded[(i + pack * slot) * word_bits ..][0..word_bits];
            sum.* = sum.add(primitives_field.dot(row, weights[slot * word_bits ..][0..word_bits]));
        }
    }
    var mu = claim.mu;
    const point = openings.inputs_point[0 .. shape.n_log + shape.slot_log()];
    const low = point[0..pack_bits];
    sumcheck.product_sumcheck(state, &.{
        .a = &per_instance,
        .b = &mu,
        .width = 1,
        .scale = E.one,
    }, low);

    // The slots of the stack at that instance: entry `(i + 16 * slot) * 64 + z` folds over `i`.
    const at_instance = arena.push(E, word_bits * slot_count);
    instance_rows(folded, low, at_instance);
    sumcheck.product_sumcheck(state, &.{
        .a = at_instance,
        .b = weights,
        .width = word_bits,
        .scale = mu[0],
    }, point[shape.n_log..]);
    state.add_scalars(at_instance[0..word_bits]);
    @memcpy(point[pack_bits..][0..pack_point.len], pack_point);
    openings.inputs_count = @intCast(point.len);
}

/// Every slot's row at the instance point `low`: `target[slot * 64 + z]` is the sum over the
/// instances `i` of a pack of `eq(low, i)` times entry `(i + 16 * slot) * 64 + z` of `folded`.
fn instance_rows(folded: []const E, low: []const E, target: []E) void {
    assert(low.len == pack_bits);
    assert(folded.len == pack * target.len);
    var low_eq: [pack]E = undefined;
    multilinear.eq_table_serial(low, &low_eq);
    for (0..target.len / word_bits) |slot| {
        const out = target[slot * word_bits ..][0..word_bits];
        @memset(out, E.zero);
        for (low_eq, 0..) |weight, i| {
            const row = folded[(i + pack * slot) * word_bits ..][0..word_bits];
            for (out, row) |*value, entry| value.* = value.add(weight.multiply(entry));
        }
    }
}
