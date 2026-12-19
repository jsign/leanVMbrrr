//! The witness commitment, as the prover uses it: the stacked K-valued witness, committed by
//! WHIR and opened over E (`src/pcs/`). One opening discharges every claim of the proof: the
//! claims on the stack, folded by random powers into one weight the verifier evaluates itself, and
//! the Keccak reduction's ring-switched claim.
//!
//! Here also are the bounds of what `commit` and `open` push on the arena, from the stack's shape
//! and the claims' count, which `prove`'s `arena_bytes` adds up. Each term mirrors one push of
//! `src/pcs/`, named beside it, and rounds up where the PCS decides at run time.
//!
//! Upstream: `crates/experimental_prover/lean_vm_core/src/pcs.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const field = @import("../field.zig");
const lanes = @import("../primitives/lanes.zig");
const verifier_whir = @import("../verifier/whir.zig");
const pcs = @import("../pcs/pcs.zig");
const eq = @import("eq.zig");
const assert = stdx.assert;
const K = field.K;
const E = field.E;
const bytes_of = eq.bytes_of;

pub const commit = pcs.commit;
pub const open = pcs.open;
pub const StackClaim = pcs.StackClaim;
/// `log2` of the lanes a Merkle leaf holds, which is also WHIR's initial folding factor: the
/// level-0 commitment is reused by the opening, so the two are one knob. Upstream: `LOG_BATCH`.
pub const log_batch = constants.folding_factor_initial;
/// The rate the test suite proves at. Not a default: every entry point takes `log_inv_rate`.
/// Upstream: `TEST_LOG_INV_RATE`.
pub const test_log_inv_rate = 1;

/// A stack's shape and the claims an opening of it discharges.
pub const OpenShape = struct {
    log_n: u32,
    log_inv_rate: u32,
    /// The lane blocks of the stack that carry data.
    lanes_count: u32,
    /// The point claims, the OOD sample's not counted, and the ring-switched ones.
    claims_count: u32,
    /// Upper bound on distinct low-point patterns among the point claims (OOD included), if known.
    patterns_count_max: ?u32 = null,
    rings_count: u32,
    low_memory: bool = false,
};

/// What `commit_memory` pushes: the level-0 codeword's buffer, if it keeps one, and its cut tree.
/// Mirrors `CommitMemory.push`.
pub fn commit_memory_bytes(stack_words: u64, shape: pcs.Shape, worker_count: u32) u64 {
    const commit_shape = pcs.stack_open.commit_shape(stack_words, shape, worker_count);
    const result = pcs.oracle.CommitMemory.bytes(&commit_shape);
    assert(result > 0);
    return result;
}

/// The most `commit` pushes above its memory: the encoder and the buffer of an encode by halves
/// while it encodes, then the OOD value's `eq` tables (`mle_eval_par`).
pub fn commit_arena_bytes(stack_words: u64, shape: pcs.Shape, worker_count: u32) u64 {
    const log_n = shape.log_n;
    assert(log_n >= constants.stack_log_min);
    assert(log_n <= constants.stack_log_max);
    const commit_shape = pcs.stack_open.commit_shape(stack_words, shape, worker_count);
    const encode = pcs.oracle.commit_transient_bytes(&commit_shape);
    const low = @min(log_n, pcs.stack_open.ood_low_variables);
    const value = bytes_of(E, @as(u64, 1) << @intCast(low)) + eq.eq_table_bytes(log_n - low);
    return @max(encode, value);
}

/// The most `open` pushes, every level's memory, which lives until it returns, and the most of
/// what one of its steps pushes and releases.
pub fn open_arena_bytes(shape: OpenShape, worker_count: u32) u64 {
    assert(worker_count >= 1);
    assert(shape.lanes_count >= 1);
    const config = verifier_whir.derive_config(.{
        .log_n = shape.log_n,
        .log_inv_rate = shape.log_inv_rate,
    }) catch unreachable;
    const lane_vars = shape.log_n - log_batch;
    const claims = shape.claims_count + 1;
    const patterns = shape.patterns_count_max orelse claims;
    assert(patterns >= 1 and patterns <= claims);
    const basis_shape: pcs.basis.Shape = .{
        .log_n = shape.log_n,
        .lane_vars = lane_vars,
        .claims_count = claims,
        .patterns_count = patterns,
        .rings_count = shape.rings_count,
        .stack_lanes = shape.lanes_count,
    };
    const live = claims_bytes(shape, claims) + pcs.basis.Memory.bytes(&basis_shape);
    const lane_memory = pcs.whir_lanes.LaneRounds.Memory.bytes(.{
        .lane_vars = lane_vars,
        .lanes_count = shape.lanes_count,
        .terms_count = basis_shape.terms_count(),
    });
    const rounds = pcs.basis.project_bytes(
        &basis_shape,
        .{ .lanes = shape.lanes_count, .slots = 1 },
        worker_count,
    );
    // Level 0's folded lane and lifted weight, the lift, and its lanes on the top stack until
    // then; then the deeper oracles' slots on the top stack, and the levels.
    const lane_block = @as(u64, 1) << @intCast(lane_vars);
    const level0 = 2 * bytes_of(E, lane_block);
    const lift = pcs.basis.lift_bytes(lane_vars, shape.rings_count);
    var shapes: [constants.whir_levels_max]pcs.oracle.ExtShape = undefined;
    pcs.whir.ext_shapes(&config, lane_vars, shapes[0 .. config.levels - 1]);
    const slots = pcs.oracle.Slots.bytes(shapes[0 .. config.levels - 1], worker_count);
    const levels = levels_bytes(&config, &shape, worker_count);
    const level_zero = lane_memory + @max(rounds, level0 + lift);
    const result = live + @max(level_zero, level0 + slots + levels.live + levels.transient);
    assert(result > live);
    return result;
}

/// `stack_open.open`'s claims, their batching powers and the rings' weights.
fn claims_bytes(shape: OpenShape, claims: u64) u64 {
    assert(claims >= 1);
    assert(claims + shape.rings_count <= constants.stacked_claims_max);
    return bytes_of(StackClaim, claims) + bytes_of(E, shape.rings_count + claims) +
        bytes_of(pcs.ring_switch.RingWeight, shape.rings_count);
}

/// Every level past the first: its fold buffers and the next level's commitment, which live until
/// the opening returns, and the most a level pushes and releases: its encode, its OOD `eq`
/// table with the opening of its own oracle or with the induced weight.
fn levels_bytes(
    config: *const verifier_whir.WhirConfig,
    shape: *const OpenShape,
    worker_count: u32,
) struct { live: u64, transient: u64 } {
    assert(config.levels >= 2);
    assert(worker_count >= 1);
    var live: u64 = 0;
    var transient: u64 = 0;
    var message_vars = shape.log_n - log_batch;
    // The opening of level 0's oracle: its codeword rebuilt or finished.
    const stack_words = @as(u64, shape.lanes_count) << @intCast(message_vars);
    const commit_shape = pcs.stack_open.commit_shape(stack_words, .{
        .log_n = shape.log_n,
        .log_inv_rate = shape.log_inv_rate,
        .low_memory = shape.low_memory,
    }, worker_count);
    const commit_plan = commit_shape.plan();
    var opened = pcs.oracle.open_bytes(.{
        .plan = &commit_plan,
        .kind = if (commit_shape.buffer().kept) .before_deep else .nothing,
        .cut = pcs.merkle.CutTree.cut_of(commit_shape.log_domain()),
    }, config.queries[0], worker_count);
    for (0..config.levels - 1) |level| {
        const fold = config.folds[level + 1];
        assert(message_vars >= fold);
        // `next_level`: the next level's commitment to the folded lane, three words a coefficient.
        const ext: pcs.oracle.ExtShape = .{
            .log_message_columns = message_vars - fold,
            .log_lanes = fold,
            .log_inv_rate = config.log_inv_rates[level + 1],
        };
        transient = @max(transient, pcs.oracle.ext_transient_bytes(&ext, worker_count));
        const eq_bytes = bytes_of(E, @as(u64, 1) << @intCast(message_vars));
        transient = @max(transient, eq_bytes + @max(eq.eq_table_bytes(message_vars), opened));
        const queries = config.queries[level];
        const oracle_rate = config.log_inv_rates[level];
        const induce = if (pcs.whir_induce.sparse(message_vars, oracle_rate, queries))
            pcs.whir_induce.sparse_bytes(message_vars, oracle_rate, queries, worker_count)
        else
            induce_bytes(message_vars, queries, worker_count);
        const induced = bytes_of(E, @as(u64, 1) << @intCast(message_vars)) + induce;
        transient = @max(transient, eq_bytes + induced);
        const ext_plan = ext.plan(worker_count);
        opened = pcs.oracle.open_bytes(.{
            .plan = &ext_plan,
            .kind = .before_deep,
            .cut = pcs.merkle.CutTree.cut_of(ext.log_domain()),
        }, config.queries[level + 1], worker_count);
        // `fold_rounds_dense` of the level after: two ping-pong buffers each for `p` and `w`.
        const half = @as(u64, 1) << @intCast(message_vars - 1);
        live += 2 * (bytes_of(E, half) + bytes_of(E, half / 2));
        message_vars -= fold;
    }
    // The final level opens its oracle, then its tail sumcheck runs on stack buffers.
    transient = @max(transient, opened);
    return .{ .live = live, .transient = transient };
}

/// `whir_induce.induce_basis`: the subspace, each query's low and high tables, and the workers'
/// sums.
fn induce_bytes(message_vars: u32, queries: u64, worker_count: u32) u64 {
    assert(queries <= constants.queries_max);
    const low_log = message_vars / 2;
    const low_count = std.mem.alignForward(u64, @as(u64, 1) << @intCast(low_log), lanes.width);
    const high_count = @as(u64, 1) << @intCast(message_vars - low_log);
    const result = bytes_of(verifier_whir.Subspace, 1) + bytes_of(K, queries * low_count) +
        bytes_of(K, queries * high_count) +
        bytes_of(lanes.Acc8, @as(u64, worker_count) * (low_count / lanes.width));
    assert(result > queries);
    return result;
}

test "prover: every size in the window is configurable at every rate" {
    // What lets the verifiers check a plain range instead of rederiving the ladder.
    // Upstream: `supported_window_is_configurable`.
    for (constants.log_inv_rate_min..constants.log_inv_rate_max + 1) |rate| {
        for (constants.stack_log_min..constants.stack_log_max + 1) |log_n| {
            _ = try verifier_whir.derive_config(.{
                .log_n = @intCast(log_n),
                .log_inv_rate = @intCast(rate),
            });
        }
    }
}
