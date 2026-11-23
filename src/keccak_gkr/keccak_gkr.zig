//! A GKR proof of batched Keccak-f[1600], one layer per round: `doc/leanvm` Annex C, checked by
//! `src/verifier/keccak_gkr.zig`.
//!
//! Credit: Hashcaster 2 (<https://github.com/levs57/hashcaster2>)
//!
//! The prover commits a state every `depth` rounds, as lanes: the input of each of the
//! `24 / depth` segments, for every instance of the batch. The last segment's output is not
//! committed: the caller holds a claim on it (`OutputClaim`), in the VM the memory bus's claim on
//! the KECCAK table's output lanes. A random combination of the segments' outputs goes through
//! `depth` layers, one per round, to a claim on their committed inputs, and both end as openings
//! of the commitment (`Openings`): the protocol of Annex C (`keccak:statement`,
//! `keccak:segments`), whose soundness is `keccak:soundness`.
//!
//! The witness holds every round's state before chi, sliced by bit position: a word is one
//! position of 64 instances, a block one of 512 (`witness.zig`). A layer (`layer.zig`, whose
//! steps the items name) walks it three times:
//!
//! - `product.zig`, step 1: each block's products meet the position weights bit by bit, by digit
//!   buckets of the weights;
//! - `skip.zig`, the first three rounds of step 3, over the eight packs of a group: the summand
//!   at every point of `{0, 1, infinity}^3` with a coordinate at infinity, by carry-less products
//!   in the power basis of `s` (`basis.zig`);
//! - `table.zig`, the rest of step 3: one field element per group, block and position, in the
//!   power basis of `s`, built by byte maps of the witness; a pass over the table binds two
//!   rounds.
//!
//! Upstream's skip binds four rounds over sixteen packs. Three over eight take a third fewer
//! carry-less products, which bound that pass, for a table of twice the rows. The hot loops are
//! in `src/kernels/keccak_gkr_*.zig`, each with its scalar twin.
//!
//! Step 4 runs on tables of the 1600 positions. The blocks past the last input all equal the
//! padding block, which every pass walks once, at their summed weight.
//!
//! Memory: the caller owns the committed block, the witness's blocks (`Witness.blocks_words`) and
//! the `Openings`. Every function pushes its scratch on the arena and releases it before it
//! returns: `Witness.arena_bytes` bounds what building the witness pushes, and
//! `prove_arena_bytes` what `prove` does.
//!
//! Upstream: `crates/experimental_prover/keccak_gkr/src/lib.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const sponge = @import("../sponge.zig");
const verifier_keccak = @import("../verifier/keccak_gkr.zig");
const ProverState = @import("../prover/transcript.zig");
const Pool = @import("../parallel/pool.zig");
const Arena = @import("../memory/arena.zig");
const multilinear = @import("../primitives/multilinear.zig");
const assert = stdx.assert;
const E = field.E;
const K = field.K;

pub const witness = @import("witness.zig");
pub const protocol = @import("protocol.zig");
pub const kernels = @import("kernels.zig");
pub const layer = @import("layer.zig");
pub const product = @import("product.zig");
pub const skip = @import("skip.zig");
pub const table = @import("table.zig");
pub const open = @import("open.zig");

pub const Shape = witness.Shape;
pub const Witness = witness.Witness;
pub const State = witness.State;
pub const Openings = open.Openings;
pub const commit_states = witness.commit_states;

const lane_bits = verifier_keccak.lane_bits;
const state_lanes = keccak.state_lanes;

/// A claim on the permutation's output, from outside the reduction: `lanes[l]` is lane `l` of the
/// output state, as words over the instances, evaluated at `instance` (an instance index's low
/// four variables first). Both must be bound to the transcript before `prove` runs, the point
/// being a challenge drawn after the commitment.
pub const OutputClaim = struct {
    instance: []const E,
    lanes: [state_lanes]E,
};

/// Reduce "the committed states follow Keccak-f, to an output satisfying `output`" to openings of
/// the commitment, as `src/verifier/keccak_gkr.zig`'s `verify_keccak` reads it, into `openings`.
/// `committed` is the whole committed block, its state slots the ones this witness was built from
/// or wrote: the openings are claims on all of it, so they fold whatever rides the spare slots
/// (`lean_vm_core::cpu::keccak_value`). Upstream: `Witness::prove`.
pub fn prove(
    witness_built: *const Witness,
    pool: *Pool,
    arena: *Arena,
    state: *ProverState,
    options: struct {
        committed: []const K,
        output: *const OutputClaim,
        timings: ?*Timings = null,
    },
    openings: *Openings,
) void {
    const shape = witness_built.shape;
    const instance = options.output.instance;
    assert(instance.len == shape.n_log);
    // The openings are claims on the whole committed block.
    assert(options.committed.len == @as(u64, 1) << @intCast(shape.stack_log()));
    const mark = arena.mark();
    defer arena.release(mark);

    // One message, the segment then the lane: the first claim is multilinear in them.
    state.grind(sponge.grinding_bits(shape.segment_log() + lane_bits));
    var segment: [protocol.segment_bits_max]E = undefined;
    state.samples(segment[0..shape.segment_log()]);
    var lane: [lane_bits]E = undefined;
    state.samples(&lane);
    var clock = Clock.start(options.timings);
    const claims = arena.push(protocol.Claim, 3);
    const first = &claims[0];
    protocol.first_claim(first, .{
        .instance = instance,
        .segment = segment[0..shape.segment_log()],
        .lane = &lane,
    });
    // The last segment's output is the caller's, and the prover sends the committed ones' part.
    const words = arena.push(E, @as(u64, 1) << @intCast(shape.slot_log()));
    const committed_value = open.output_words(pool, arena, .{
        .shape = shape,
        .committed = options.committed,
        .instance = instance,
        .claim = first,
    }, words);
    if (shape.segments() > 1) state.add_scalar(committed_value);
    clock.lap(.outputs);

    const claim = prove_layers(witness_built, pool, arena, state, .{
        .claims = claims,
        .timings = options.timings,
    });
    clock = Clock.start(options.timings);
    openings.outputs_count = 0;
    if (shape.segments() > 1) {
        open.open_outputs(arena, state, .{
            .shape = shape,
            .instance = instance,
            .claim = first,
            .words = words,
        }, openings);
    }
    open.open_inputs(pool, arena, state, .{
        .shape = shape,
        .committed = options.committed,
        .claim = claim,
    }, openings);
    assert(openings.inputs_count == shape.stack_log());
    clock.lap(.openings);
}

/// The time each part of `prove` took, the layers' summed over the layers: upstream's tracing
/// spans `Outputs`, `Product`, `Skip`, `Tables`, `Tail` and `Openings`, and the bit position's
/// rounds. `witness_ns` is the caller's, for the witness it built.
pub const Timings = struct {
    witness_ns: u64 = 0,
    outputs_ns: u64 = 0,
    product_ns: u64 = 0,
    skip_ns: u64 = 0,
    tables_ns: u64 = 0,
    tail_ns: u64 = 0,
    positions_ns: u64 = 0,
    openings_ns: u64 = 0,

    pub const Part = enum { outputs, product, skip, tables, tail, positions, openings };
};

/// Adds the time since the last lap to a part of `Timings`, when there are timings to add to.
pub const Clock = struct {
    timings: ?*Timings,
    last_ns: u64,

    pub fn start(timings: ?*Timings) Clock {
        const last_ns = if (timings != null) now_ns() else 0;
        const result: Clock = .{ .timings = timings, .last_ns = last_ns };
        assert(result.timings == null or result.last_ns > 0);
        assert(result.timings != null or result.last_ns == 0);
        return result;
    }

    pub fn lap(clock: *Clock, part: Timings.Part) void {
        const timings = clock.timings orelse return;
        assert(clock.last_ns > 0);
        const time = now_ns();
        assert(time >= clock.last_ns);
        const elapsed = time - clock.last_ns;
        clock.last_ns = time;
        switch (part) {
            inline else => |tag| @field(timings, @tagName(tag) ++ "_ns") += elapsed,
        }
    }

    fn now_ns() u64 {
        var time: std.os.linux.timespec = undefined;
        const result = std.os.linux.clock_gettime(.MONOTONIC, &time);
        assert(result == 0);
        assert(time.sec >= 0);
        const seconds: u64 = @intCast(time.sec);
        return seconds * std.time.ns_per_s + @as(u64, @intCast(time.nsec));
    }
};

/// The most `prove` pushes on the arena for `shape`, on a pool of `worker_count` workers: the
/// claims and the output words, then the largest of the output evaluation, the layers with their
/// table, and the openings.
pub fn prove_arena_bytes(shape: Shape, worker_count: u32) u64 {
    assert(worker_count >= 1);
    assert(worker_count <= Pool.workers_max);
    const slot_count = @as(u64, 1) << @intCast(shape.slot_log());
    const base = arena_bytes(protocol.Claim, 3) + arena_bytes(E, slot_count);
    const outputs = open.output_words_arena_bytes(shape);
    const rows = table.Tables.rows(shape);
    const pads = @as(u64, table.row_words) << @intCast(shape.segment_log());
    const layers = arena_bytes(u64, rows * table.row_words) +
        arena_bytes(u64, rows * table.row_words / 2) + arena_bytes(u64, pads) +
        layer.arena_bytes(shape, worker_count);
    const openings = open.arena_bytes(shape, worker_count);
    const result = base + @max(outputs, layers, openings);
    assert(result > base);
    return result;
}

/// What a push of `count` values of `T` takes: whole cache lines.
pub fn arena_bytes(comptime T: type, count: u64) u64 {
    const result = stdx.div_ceil(count * @sizeOf(T), Arena.alignment_bytes) * Arena.alignment_bytes;
    assert(result >= count * @sizeOf(T));
    assert(result % Arena.alignment_bytes == 0);
    return result;
}

/// What an `eq` table of `variables` and `multilinear.eq_table`'s own scratch take: past
/// `eq_parallel_variables`, the smaller high factors, which sum to below `2^(variables - 9)`
/// elements, and the low factor.
pub fn eq_arena_bytes(variables: u32) u64 {
    assert(variables <= multilinear.variables_max);
    const table_bytes = arena_bytes(E, @as(u64, 1) << @intCast(variables));
    if (variables < multilinear.eq_parallel_variables) return table_bytes;
    const high = @as(u64, 1) << @intCast(variables - multilinear.eq_low_variables + 1);
    const low = @as(u64, 1) << multilinear.eq_low_variables;
    const levels = stdx.div_ceil(variables, multilinear.eq_low_variables);
    const result = table_bytes + arena_bytes(E, high) + arena_bytes(E, low) +
        levels * Arena.alignment_bytes;
    assert(result > table_bytes);
    return result;
}

/// Every layer, from the first claim in `claims[0]`, the others taking turns: returns the last
/// claim. The table the layers fold is pushed once, and released before the openings.
fn prove_layers(
    witness_built: *const Witness,
    pool: *Pool,
    arena: *Arena,
    state: *ProverState,
    options: struct { claims: []protocol.Claim, timings: ?*Timings },
) *const protocol.Claim {
    const shape = witness_built.shape;
    const claims = options.claims;
    assert(claims.len == 3);
    const mark = arena.mark();
    defer arena.release(mark);
    const rows = table.Tables.rows(shape);
    const tables: table.Tables = .{
        .table = arena.push(u64, rows * table.row_words),
        .half = arena.push(u64, rows * table.row_words / 2),
        .pads = arena.push(u64, @as(u64, table.row_words) << @intCast(shape.segment_log())),
    };
    var claim: *const protocol.Claim = &claims[0];
    for (0..shape.depth) |step| {
        const next = &claims[1 + step % 2];
        layer.prove_layer(pool, arena, state, .{
            .witness = witness_built,
            .step = @intCast(step),
            .claim = claim,
            .tables = &tables,
            .timings = options.timings,
        }, next);
        claim = next;
    }
    assert(claim != &claims[0]);
    return claim;
}

test {
    _ = witness;
    _ = protocol;
    _ = kernels;
    _ = layer;
    _ = product;
    _ = skip;
    _ = table;
    _ = open;
    _ = @import("tests.zig");
    _ = @import("../kernels/keccak_gkr_bits.zig");
    _ = @import("../kernels/keccak_gkr_product.zig");
    _ = @import("../kernels/keccak_gkr_skip.zig");
    _ = @import("basis.zig");
    _ = @import("../kernels/keccak_gkr_power.zig");
    _ = @import("../kernels/keccak_gkr_rows.zig");
    _ = @import("../kernels/keccak_gkr_slices.zig");
    _ = @import("../kernels/keccak_gkr_local.zig");
}
