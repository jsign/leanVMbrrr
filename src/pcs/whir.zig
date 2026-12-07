//! WHIR with affine folds (Annex B, protocol `fig:protocol`): the commitment to a stack of K
//! words, and the opening of one weighted claim on it.
//!
//! Level 0 commits K words. Every challenge, round message, weight and folded lane is E, and a
//! deeper level commits its E lanes as two K words each. The encoding domains and their twiddles
//! lie in K.
//!
//! The opening runs Annex B's levels. Level `i`
//!
//! 1. folds its lanes `ell_i` times: level 0 on the weight's terms (`whir_lanes.zig`), the deeper
//!    levels in the clear (`Dense`);
//! 2. below the last level, commits the folded lane's low part as the next level's message and
//!    sends its high part, sends the message's value at an OOD point, draws the queries and
//!    `lambda`, opens its own oracle at the queries, and adds the OOD and query claims' weights
//!    to the weight, the queries' by `induce_basis`;
//! 3. at the last level, sends the folded lane, opens its oracle at the queries, and closes with
//!    the tail sumcheck.
//!
//! Memory: level 0's lanes take the arena's top stack until level 0 is done; then the deeper
//! levels' oracles take it, in two slots used in turn, since level `k`'s oracle dies with its
//! queries, before level `k + 2`'s is committed. The level's weights and lanes take the bottom.
//! Upstream drops each buffer as its last use ends.
//!
//! Upstream: `crates/experimental_prover/pcs/src/whir.rs` (`recursive_prover_with_prepared_basis`,
//! `Dense`, `sample_queries_ordered`), and `crates/stable_prover/pcs/src/whir.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const multilinear = @import("../primitives/multilinear.zig");
const primitives = @import("../primitives/primitives.zig");
const primitives_field = @import("../primitives/field.zig");
const whir_verifier = @import("../verifier/whir.zig");
const ProverState = @import("../prover/transcript.zig");
const Pool = @import("../parallel/pool.zig");
const Arena = @import("../memory/arena.zig");
const merkle = @import("merkle.zig");
const oracle = @import("oracle.zig");
const sumcheck = @import("sumcheck.zig");
const whir_induce = @import("whir_induce.zig");
const whir_lanes = @import("whir_lanes.zig");
const xmul = @import("xmul.zig");
const pcs = @import("pcs.zig");
const assert = stdx.assert;
const K = field.K;
const E = field.E;
const Digest = keccak.Digest;
const Openings = merkle.Openings;
const WhirConfig = whir_verifier.WhirConfig;
const FoldChallenges = whir_lanes.FoldChallenges;
const FoldTable = whir_lanes.FoldTable;
const LaneRounds = whir_lanes.LaneRounds;

const folding_factor_initial = constants.folding_factor_initial;
const levels_max = constants.whir_levels_max;

pub const ProverData = oracle.ProverData;
pub const CommitMemory = oracle.CommitMemory;
pub const Resources = oracle.Resources;
pub const Shape = struct {
    log_n: u32,
    log_inv_rate: u32,
    low_memory: bool = false,
};

/// Level `level`'s `count` fold rounds: each round's table, then `(alpha, beta)` after a grind.
/// `lanes` is level 0's `LaneRounds` or a deeper level's `Dense`. Upstream: `fold_rounds`.
fn fold_rounds(context: *const pcs.Context, lanes: anytype, count: u32) void {
    assert(count >= 1);
    assert(count <= folding_factor_initial);
    for (0..count) |_| {
        const sums = lanes.table(context.pool, context.arena);
        context.state.add_scalars(&sums);
        context.state.grind(constants.fold_grinding_bits);
        const alpha = context.state.sample();
        const beta = context.state.sample();
        lanes.fold(context.pool, context.arena, &.{ .alpha = alpha, .beta = beta });
    }
}

/// The elements of a parallel pass a task takes. Upstream: `CHUNK`.
const chunk_elements = 1 << 12;

/// A deeper level's lanes and weight in the clear: coefficient `c` of lane `l` at
/// `c * stride + l`, the lanes' low coefficients then the high ones the level's folds have added,
/// and the weight over the low ones. A round's pair `q` is then `(F, G) = (f[2q], f[2q + 1])`
/// under the weights `(w[2q], w[2q + 1])`. Upstream: `Dense`.
pub const Dense = struct {
    f: []const E,
    w: []E,
    stride: u64,
    /// Where the folds write the lanes, in turn.
    buffers: [2][]E,
    folds: u32,

    /// The two buffers of a level whose lanes start at `f_count` coefficients, `stride` apart.
    pub fn push_buffers(arena: *Arena, f_count: u64, stride: u64) [2][]E {
        assert(f_count % stride == 0);
        assert(stride >= 2);
        // The first fold writes the most: one column more, half the lanes.
        const count = (f_count / stride + 1) * stride / 2;
        return .{ arena.push(E, count), arena.push(E, count) };
    }

    /// `X F` at pair `q`: coefficient `c` of `X` times lane `2m`, where pair `q` is `(c, m)`.
    fn xf(dense: *const Dense, q: u64) E {
        assert(dense.stride >= 2);
        // A fold writes one column more than the lanes have.
        assert(q < (dense.f.len / dense.stride + 1) * dense.stride / 2);
        const half = dense.stride / 2;
        const lane: Strided = .{
            .values = dense.f,
            .stride = dense.stride,
            .lane = 2 * (q % half),
        };
        return xmul.x_coef(E, lane, q / half);
    }

    pub fn table(dense: *Dense, pool: *Pool, arena: *Arena) FoldTable {
        _ = arena;
        assert(dense.stride >= 2);
        assert(std.math.isPowerOfTwo(dense.stride));
        var context: DenseTable = .{ .dense = dense, .partials = undefined };
        for (&context.partials) |*partial| partial.sums = @splat(E.zero);
        pool.for_each_range(dense.w.len / 2, &context, DenseTable.run);
        var sums: FoldTable = @splat(E.zero);
        for (&context.partials) |*partial| {
            for (&sums, partial.sums) |*sum, value| sum.* = sum.add(value);
        }
        return sums;
    }

    pub fn fold(
        dense: *Dense,
        pool: *Pool,
        arena: *Arena,
        challenges: *const FoldChallenges,
    ) void {
        _ = arena;
        assert(dense.stride >= 2);
        assert(dense.w.len % dense.stride == 0);
        // One column longer: `X F` reaches one coefficient past `F`.
        const pairs = (dense.f.len / dense.stride + 1) * dense.stride / 2;
        const target = dense.buffers[dense.folds % 2][0..@intCast(pairs)];
        assert(target.ptr != dense.f.ptr);
        var context: DenseFold = .{ .dense = dense, .challenges = challenges.*, .target = target };
        pool.for_each_range(pairs, &context, DenseFold.run);
        const w_half = dense.w.len / 2;
        multilinear.fold(dense.w, 1, challenges.alpha, dense.w[0..w_half]);
        dense.* = .{
            .f = target,
            .w = dense.w[0..w_half],
            .stride = dense.stride / 2,
            .buffers = dense.buffers,
            .folds = dense.folds + 1,
        };
    }
};

/// The coefficients of one lane of a dense table, zero past it.
const Strided = struct {
    values: []const E,
    stride: u64,
    lane: u64,

    pub fn at(strided: Strided, i: u64) E {
        assert(strided.lane < strided.stride);
        const index = i * strided.stride + strided.lane;
        return if (index < strided.values.len) strided.values[@intCast(index)] else E.zero;
    }
};

fn pair_at(values: []const E, index: u64) E {
    return if (index < values.len) values[@intCast(index)] else E.zero;
}

const DenseTable = struct {
    dense: *const Dense,
    /// One table per worker, each on cache lines of its own: a sum of E is an XOR, so the result
    /// does not depend on which worker took which pairs.
    partials: [Pool.workers_max]Partial,

    const Partial = struct { sums: FoldTable align(64) };

    fn run(context: *DenseTable, worker: u32, range: Pool.Range) void {
        assert(worker < Pool.workers_max);
        assert(2 * range.end <= context.dense.w.len);
        const dense = context.dense;
        var sums = context.partials[worker].sums;
        for (range.start..range.end) |q| {
            const f = pair_at(dense.f, 2 * q);
            const g = pair_at(dense.f, 2 * q + 1);
            const w0 = dense.w[2 * q];
            const w1 = dense.w[2 * q + 1];
            const xf = dense.xf(q);
            sums[0] = sums[0].add(w0.multiply(g));
            sums[1] = sums[1].add(w0.add(w1).multiply(f));
            sums[2] = sums[2].add(w0.multiply(xf));
            sums[3] = sums[3].add(w1.multiply(xf));
        }
        context.partials[worker].sums = sums;
    }
};

const DenseFold = struct {
    dense: *const Dense,
    challenges: FoldChallenges,
    target: []E,

    fn run(context: *DenseFold, worker: u32, range: Pool.Range) void {
        assert(worker < Pool.workers_max);
        assert(range.end <= context.target.len);
        const dense = context.dense;
        for (range.start..range.end) |q| {
            const f = pair_at(dense.f, 2 * q);
            const g = pair_at(dense.f, 2 * q + 1);
            const folded = context.challenges.alpha.multiply(f)
                .add(context.challenges.beta.multiply(dense.xf(q)));
            context.target[q] = folded.add(g);
        }
    }
};

/// `target.len` query positions in `0..block_len` in transcript order, duplicates kept: each
/// challenge `c_0 + c_1 y`, as the integer `c_0 + 2^64 c_1`, gives `floor(128 / log2(block_len))`
/// of them, its runs of `log2(block_len)` bits from the low end, as the verifier reads them.
/// Upstream: `sample_queries`.
fn sample_queries(state: *ProverState, block_len: u64, target: []u64) void {
    assert(std.math.isPowerOfTwo(block_len));
    assert(block_len >= 2);
    const depth: u32 = @ctz(block_len);
    var count: u64 = 0;
    for (0..target.len) |_| {
        if (count == target.len) break;
        const sample = state.sample();
        const word = @as(u128, sample.c1) << 64 | sample.c0;
        for (0..@min(128 / depth, target.len - count)) |j| {
            const shifted: u64 = @truncate(word >> @intCast(j * depth));
            target[@intCast(count)] = shifted & (block_len - 1);
            count += 1;
        }
    }
    assert(count == target.len);
}

/// Prove the weighted claim `<W, f>` on the stack `f` committed in `committed`, `level0` holding
/// its lanes and the weight `W` as terms. The caller has bound the commitment and every claim the
/// weight batches. The paths go into `openings`, which must outlive the proof.
/// Upstream: `open`.
pub fn open(
    context: *const pcs.Context,
    config: *const WhirConfig,
    level0: *LaneRounds,
    level0_top: Arena.TopMark,
    committed: *const ProverData,
    openings: *Openings,
) void {
    const lanes_top = level0_top;
    assert(config.levels >= 2);
    assert(config.levels <= levels_max);
    const arena = context.arena;
    const mark = arena.mark();
    defer arena.release(mark);

    fold_rounds(context, level0, config.folds[0]);
    // `p`: the folded lane `P`, its `2^mu` low coefficients then the high ones; `w`: the weight
    // over the low ones.
    const w_level0 = arena.push(E, @as(u64, 1) << @intCast(level0.terms.lane_vars));
    const p_level0 = arena.push(E, w_level0.len + config.folds[0]);
    level0.finish(context.pool, arena, .{ .lane = p_level0, .weight = w_level0 });
    // Level 0's lanes are done with: the deeper oracles take the top stack in their place.
    arena.release_top(lanes_top);
    var shapes: [levels_max]oracle.ExtShape = undefined;
    ext_shapes(config, level0.terms.lane_vars, shapes[0 .. config.levels - 1]);
    const deeper = shapes[0 .. config.levels - 1];
    const slots = oracle.Slots.push_top(arena, deeper, context.pool.worker_count);
    defer arena.release_top(lanes_top);
    var lane: Lane = .{ .p = p_level0, .w = w_level0 };
    var oracles: [levels_max]ProverData = undefined;
    oracles[0] = committed.*;
    for (0..config.levels) |level| {
        if (level > 0) {
            const stride = @as(u64, 1) << @intCast(config.folds[level]);
            var dense: Dense = .{
                .f = lane.p,
                .w = lane.w,
                .stride = stride,
                .buffers = Dense.push_buffers(arena, lane.p.len, stride),
                .folds = 0,
            };
            fold_rounds(context, &dense, config.folds[level]);
            lane = .{ .p = dense.f, .w = dense.w };
        }
        if (level == config.levels - 1) {
            const last: Level = .{ .lane = lane, .oracle = &oracles[level] };
            return final_level(context, config, &last, openings);
        }
        lane.p = next_level(context, config, &.{
            .level = @intCast(level),
            .lane = lane,
            .oracle = &oracles[level],
            .next = &oracles[level + 1],
            .next_memory = slots.memory(&shapes[level], @intCast(level), context.pool.worker_count),
        }, openings);
    }
    unreachable;
}

/// A level's folded lane and its weight.
const Lane = struct {
    p: []const E,
    w: []E,
};

/// The final level's lane, and the oracle it opens.
const Level = struct { lane: Lane, oracle: *const ProverData };

/// A level below the final one: its lane, the oracle it opens, and where the next one goes.
const NextLevel = struct {
    level: u32,
    lane: Lane,
    oracle: *const ProverData,
    next: *ProverData,
    next_memory: CommitMemory,
};

/// The shape of each deeper level's oracle, level 1's first: its message the low part of the
/// level before's folded lane.
pub fn ext_shapes(config: *const WhirConfig, lane_vars: u32, target: []oracle.ExtShape) void {
    assert(target.len == config.levels - 1);
    var message_vars = lane_vars;
    for (target, 0..) |*shape, level| {
        const fold = config.folds[level + 1];
        assert(message_vars >= fold);
        shape.* = .{
            .log_message_columns = message_vars - fold,
            .log_lanes = fold,
            .log_inv_rate = config.log_inv_rates[level + 1],
        };
        message_vars -= fold;
    }
}

/// The final level: the whole folded lane, the queries, then the tail sumcheck over the low
/// part.
fn final_level(
    context: *const pcs.Context,
    config: *const WhirConfig,
    level: *const Level,
    openings: *Openings,
) void {
    const state = context.state;
    // The final level sends the low part and the high part its folds added.
    assert(level.lane.p.len == level.lane.w.len + config.folds[config.levels - 1]);
    const mu: u32 = @intCast(@ctz(level.lane.w.len));
    assert(level.lane.w.len == @as(u64, 1) << @intCast(mu));
    assert(mu <= constants.residual_log_max);
    state.add_scalars(level.lane.p);
    state.grind(constants.query_grinding_bits);
    var queries: [constants.queries_max]u64 = undefined;
    const count = config.queries[config.levels - 1];
    sample_queries(state, level.oracle.block_len(), queries[0..count]);
    const resources: Resources = .{ .pool = context.pool, .arena = context.arena };
    state.add_merkle_opening(level.oracle.open(resources, queries[0..count], openings));
    // The sumcheck folds its tables in place: the low part goes to scratch.
    const mark = context.arena.mark();
    defer context.arena.release(mark);
    const p = context.arena.push(E, level.lane.w.len);
    @memcpy(p, level.lane.p[0..p.len]);
    var point: [constants.residual_log_max]E = undefined;
    sumcheck.product_sumcheck(state, &.{
        .a = p,
        .b = level.lane.w,
        .width = 1,
        .scale = E.one,
    }, point[0..mu]);
}

/// A level below the final one: commit the low part as the next level's message and send the
/// high part, the OOD sample, then the queries and `lambda`; open this level's oracle and add the
/// OOD and query claims to the weight. Returns the next level's lanes, the low part.
fn next_level(
    context: *const pcs.Context,
    config: *const WhirConfig,
    level: *const NextLevel,
    openings: *Openings,
) []const E {
    assert(level.level + 1 < config.levels);
    assert(level.lane.p.len == level.lane.w.len + config.folds[level.level]);
    const state = context.state;
    const arena = context.arena;
    const w = level.lane.w;
    const mu: u32 = @intCast(@ctz(w.len));
    assert(w.len == @as(u64, 1) << @intCast(mu));
    assert(level.lane.p.len > w.len);
    const block_len = level.oracle.block_len();

    // (commit) The low part is the next level's message, and the high part is sent.
    const low = level.lane.p[0..w.len];
    const high = level.lane.p[w.len..];
    const k = config.folds[level.level + 1];
    const log_inv_rate = config.log_inv_rates[level.level + 1];
    const resources: Resources = .{ .pool = context.pool, .arena = arena };
    const shape: oracle.ExtShape = .{
        .log_message_columns = mu - k,
        .log_lanes = k,
        .log_inv_rate = log_inv_rate,
    };
    assert(level.next_memory.nodes.len == merkle.CutTree.nodes_count(shape.log_domain()));
    oracle.commit_ext(level.next, resources, low, &shape, &level.next_memory);
    state.add_root(&level.next.root());
    state.add_scalars(high);
    // The next oracle outlives this level, its OOD and query weights do not.
    const mark = arena.mark();
    defer arena.release(mark);

    // (ood) The message's value at a point the next level's list is bound by.
    state.grind(constants.ood_grinding_bits);
    var ood_point: [constants.whir_message_log_max]E = undefined;
    state.samples(ood_point[0..mu]);
    const eq = arena.push(E, w.len);
    multilinear.eq_table(context.pool, arena, ood_point[0..mu], eq);
    state.add_scalar(dot_par(context.pool, low, eq));

    // (query) The queries and lambda, one message; then the oracle's rows there.
    state.grind(constants.query_grinding_bits);
    var queries: [constants.queries_max]u64 = undefined;
    const count = config.queries[level.level];
    sample_queries(state, block_len, queries[0..count]);
    const lambda = state.sample();
    state.add_merkle_opening(level.oracle.open(resources, queries[0..count], openings));

    // (next level) `W += lambda eq(z, .) + sum_q lambda^(q+2) W_(x_q)`.
    var powers: [constants.queries_max + 2]E = undefined;
    field.powers(lambda, powers[0 .. count + 2]);
    const induced = arena.push(E, w.len);
    const batch: whir_induce.Batch = .{
        .log_msg_cols = mu,
        .queries = queries[0..count],
        .weights = powers[2 .. count + 2],
    };
    const oracle_rate: u32 = @intCast(@ctz(block_len) - mu);
    if (whir_induce.sparse(mu, oracle_rate, count)) {
        whir_induce.induce_sparse(context.pool, arena, &batch, oracle_rate, induced);
    } else {
        whir_induce.induce_basis(context.pool, arena, &batch, induced);
    }
    var update: WeightUpdate = .{ .w = w, .eq = eq, .induced = induced, .lambda = lambda };
    context.pool.for_each_range(w.len, &update, WeightUpdate.run);
    return low;
}

const WeightUpdate = struct {
    w: []E,
    eq: []const E,
    induced: []const E,
    lambda: E,

    fn run(update: *WeightUpdate, worker: u32, range: Pool.Range) void {
        assert(worker < Pool.workers_max);
        assert(range.end <= update.w.len);
        for (range.start..range.end) |i| {
            const ood = update.lambda.multiply(update.eq[i]);
            update.w[i] = update.w[i].add(ood).add(update.induced[i]);
        }
    }
};

/// `dot` with the pool. Upstream: `dot_par`.
fn dot_par(pool: *Pool, a: []const E, b: []const E) E {
    assert(a.len == b.len);
    assert(a.len > 0);
    var context: Dot = .{ .a = a, .b = b, .partials = undefined };
    for (&context.partials) |*partial| partial.sum = E.zero;
    pool.for_each_range(stdx.div_ceil(a.len, chunk_elements), &context, Dot.run);
    var sum = E.zero;
    for (&context.partials) |*partial| sum = sum.add(partial.sum);
    return sum;
}

const Dot = struct {
    a: []const E,
    b: []const E,
    partials: [Pool.workers_max]Partial,

    const Partial = struct { sum: E align(64) };

    fn run(context: *Dot, worker: u32, range: Pool.Range) void {
        assert(worker < Pool.workers_max);
        assert(range.start * chunk_elements < context.a.len);
        const start = range.start * chunk_elements;
        const end = @min(range.end * chunk_elements, context.a.len);
        const sum = primitives_field.dot(context.a[start..end], context.b[start..end]);
        context.partials[worker].sum = context.partials[worker].sum.add(sum);
    }
};

const builtin = @import("builtin");
const testing = @import("../primitives/testing.zig");
const stack_open = @import("stack_open.zig");

const test_arena_bytes = 256 * 1024 * 1024;

fn test_elements(state: *u64, target: []E) void {
    assert(target.len <= 1 << 24);
    for (target) |*value| value.* = testing.next_element(state);
}

fn test_challenges(state: *u64) FoldChallenges {
    assert(state.* != 0);
    const alpha = testing.next_element(state);
    return .{ .alpha = alpha, .beta = testing.next_element(state) };
}

const TestClaims = struct { log_n: u32, points: []const stack_open.StackClaim };
const TestVerdict = struct { root: Digest, challenge: E, prefix_len: u64, bytes: []u8 };

/// The proof of the claims on `message`, a stack of `2^log_n` words, with the commitment root,
/// final challenge, and non-level-0 byte prefix.
fn test_prove(
    gpa: std.mem.Allocator,
    resources: Resources,
    message: []const K,
    claims: TestClaims,
) !TestVerdict {
    const arena = resources.arena;
    assert(claims.log_n >= constants.stack_log_min);
    assert(message.len <= @as(u64, 1) << @intCast(claims.log_n));
    const mark = arena.mark();
    defer arena.release(mark);
    const stream = arena.push(E, 1 << 15);
    var state: ProverState = undefined;
    state.init(.{
        .fiat_shamir_iv = keccak.keccak256("whir-test"),
        .public_input = Digest.zero,
        .stream = stream,
        .pool = resources.pool,
    });
    const context: pcs.Context = .{ .state = &state, .pool = resources.pool, .arena = arena };
    const shape: Shape = .{ .log_n = claims.log_n, .log_inv_rate = constants.log_inv_rate_min };
    var committed: stack_open.Committed = undefined;
    const memory = stack_open.commit_memory(arena, message.len, shape, resources.pool.worker_count);
    stack_open.commit(&context, &committed, message, shape, &memory);
    const openings = &arena.push(Openings, 1)[0];
    openings.init();
    const ring: stack_open.RingSwitchOpen = .{ .offset = 0, .points = &.{} };
    const opened: stack_open.Claims = .{ .points = claims.points, .ring = &ring };
    stack_open.open(&context, &committed, message, &opened, openings);
    const bytes = try gpa.alloc(u8, state.proof_len());
    const written = state.write_proof(bytes);
    assert(written.len == bytes.len);
    assert(state.phase_count >= 1);
    return .{
        .root = committed.prover_data.root(),
        .challenge = state.sample(),
        .prefix_len = bytes.len - state.openings[0].len,
        .bytes = bytes,
    };
}

// Upstream: `truncated_lanes_match_an_explicit_zero_tail`. Committing only the lanes that carry
// data is indistinguishable from committing the whole `2^log_n` witness with an explicit zero
// tail: same root and the same transcript (only the level-0 rows differ, by those lanes).
test "pcs: committing the lanes that carry data matches committing an explicit zero tail" {
    const gpa = std.testing.allocator;
    var arena: Arena = undefined;
    try arena.init(.{ .bytes = test_arena_bytes });
    defer arena.deinit();
    var pool: Pool = undefined;
    try pool.init(.{ .worker_count = 4 });
    defer pool.deinit();
    const debug = builtin.mode == .debug;
    const cases = [_][2]u32{ .{ 16, 1 }, .{ 16, 5 }, .{ 16, 64 }, .{ 18, 5 }, .{ 18, 64 } };
    for (if (debug) cases[0..2] else cases[0..]) |case| {
        const log_n, const lanes = case;
        const lane_vars = log_n - folding_factor_initial;
        const lane_block = @as(u64, 1) << @intCast(lane_vars);
        const used = lanes * lane_block;
        var state: u64 = 0x5AFE + lanes;
        const witness = try gpa.alloc(K, @as(u64, 1) << @intCast(log_n));
        defer gpa.free(witness);
        for (witness) |*word| word.* = .{ .word = testing.next_word(&state) };
        @memset(witness[used..], K.zero);
        // The first and the last committed lane, and the whole stack, whose weight reaches past
        // them.
        var points: [3][constants.stack_log_max]E = undefined;
        const shapes = [3][2]u64{
            .{ 0, lane_vars },
            .{ used - lane_block, lane_vars },
            .{ 0, log_n },
        };
        var claims: [3]stack_open.StackClaim = undefined;
        for (&claims, &points, shapes) |*claim, *point, claim_shape| {
            test_elements(&state, point[0..@intCast(claim_shape[1])]);
            const low_point = point[0..@intCast(claim_shape[1])];
            claim.* = .{ .offset = claim_shape[0], .low_point = low_point };
        }
        const resources: Resources = .{ .pool = &pool, .arena = &arena };
        const options: TestClaims = .{ .log_n = log_n, .points = &claims };
        const truncated = try test_prove(gpa, resources, witness[0..used], options);
        defer gpa.free(truncated.bytes);
        const whole = try test_prove(gpa, resources, witness, options);
        defer gpa.free(whole.bytes);
        try std.testing.expect(truncated.root.equal(&whole.root));
        try std.testing.expect(truncated.challenge.equal(whole.challenge));
        try std.testing.expectEqualSlices(
            u8,
            whole.bytes[0..@intCast(whole.prefix_len)],
            truncated.bytes[0..@intCast(truncated.prefix_len)],
        );
    }
}

/// Lane `l` of a dense table of `stride` lanes, its first `count` coefficients.
fn test_lane(values: []const E, shape: struct { stride: u64, lane: u64 }, target: []E) void {
    assert(shape.lane < shape.stride);
    for (target, 0..) |*value, c| value.* = values[@intCast(c * shape.stride + shape.lane)];
}

fn test_inner(w: []const E, v: []const E) E {
    assert(w.len <= v.len);
    var sum = E.zero;
    for (w, v[0..w.len]) |a, b| sum = sum.add(a.multiply(b));
    return sum;
}

// Upstream: `dense_round_matches_the_direct_inner_products`. A dense round's table is the four
// inner products over the low columns, written out lane by lane, and its fold is
// `G + alpha F + beta X F` over every column and the weight's interpolation at `alpha`.
test "pcs: a dense round matches the inner products written out" {
    const gpa = std.testing.allocator;
    var arena: Arena = undefined;
    try arena.init(.{ .bytes = test_arena_bytes });
    defer arena.deinit();
    var pool: Pool = undefined;
    try pool.init(.{ .worker_count = 3 });
    defer pool.deinit();
    var state: u64 = 0xF01D;
    const shapes = [_][3]u32{
        .{ 1, 0, 0 }, .{ 1, 3, 2 }, .{ 2, 5, 0 },
        .{ 3, 4, 3 }, .{ 4, 9, 1 }, .{ 4, 12, 5 },
    };
    for (shapes) |shape| {
        const log_stride, const mu, const high = shape;
        const s = @as(u64, 1) << @intCast(log_stride);
        const low = @as(u64, 1) << @intCast(mu);
        const columns = low + high;
        const mark = arena.mark();
        defer arena.release(mark);
        const f = arena.push(E, columns * s);
        test_elements(&state, f);
        const w = arena.push(E, low * s);
        test_elements(&state, w);
        const w_want = arena.push(E, low * s / 2);
        const challenges = test_challenges(&state);
        multilinear.fold(w, 1, challenges.alpha, w_want);

        var want: FoldTable = @splat(E.zero);
        const f_want = arena.push(E, (columns + 1) * s / 2);
        const lanes = try gpa.alloc(E, 3 * (columns + 1) + 2 * low);
        defer gpa.free(lanes);
        const f_lane = lanes[0..columns];
        const g_lane = lanes[columns + 1 ..][0..columns];
        const xf = lanes[2 * (columns + 1) ..][0 .. columns + 1];
        const w_lanes = lanes[3 * (columns + 1) ..][0 .. 2 * low];
        for (0..s / 2) |m| {
            test_lane(f, .{ .stride = s, .lane = 2 * m }, f_lane);
            test_lane(f, .{ .stride = s, .lane = 2 * m + 1 }, g_lane);
            test_lane(w, .{ .stride = s, .lane = 2 * m }, w_lanes[0..low]);
            test_lane(w, .{ .stride = s, .lane = 2 * m + 1 }, w_lanes[low..]);
            for (xf, 0..) |*value, c| value.* = xmul.x_at(E, f_lane, c);
            const w0 = w_lanes[0..low];
            const w1 = w_lanes[low..];
            want[0] = want[0].add(test_inner(w0, g_lane));
            want[1] = want[1].add(test_inner(w0, f_lane)).add(test_inner(w1, f_lane));
            want[2] = want[2].add(test_inner(w0, xf));
            want[3] = want[3].add(test_inner(w1, xf));
            for (0..columns + 1) |c| {
                const fc = pair_at(f_lane, c);
                const value = pair_at(g_lane, c).add(challenges.alpha.multiply(fc))
                    .add(challenges.beta.multiply(xf[c]));
                f_want[c * (s / 2) + m] = value;
            }
        }
        var dense: Dense = .{
            .f = f,
            .w = w,
            .stride = s,
            .buffers = Dense.push_buffers(&arena, f.len, s),
            .folds = 0,
        };
        const sums = dense.table(&pool, &arena);
        try testing.expect_elements(&want, &sums);
        dense.fold(&pool, &arena, &challenges);
        try testing.expect_elements(f_want, dense.f);
        try testing.expect_elements(w_want, dense.w);
        try std.testing.expectEqual(s / 2, dense.stride);
    }
}

// Upstream: `folded_lane_matches_the_folded_codeword_rows`. After a level's folds, the folded lane
// at a domain point is the codeword's row there folded by the level's challenges.
test "pcs: the folded lane at a domain point is the codeword's row there, folded" {
    var arena: Arena = undefined;
    try arena.init(.{ .bytes = test_arena_bytes });
    defer arena.deinit();
    var pool: Pool = undefined;
    try pool.init(.{ .worker_count = 3 });
    defer pool.deinit();
    var state: u64 = 0xC0DE;
    for ([_][3]u32{ .{ 1, 4, 1 }, .{ 2, 6, 2 }, .{ 4, 8, 1 }, .{ 4, 10, 3 } }) |shape| {
        const k, const mu, const log_inv_rate = shape;
        const mark = arena.mark();
        defer arena.release(mark);
        const f = arena.push(E, @as(u64, 1) << @intCast(mu + k));
        test_elements(&state, f);
        var oracle_data: ProverData = undefined;
        const shape_ext: oracle.ExtShape = .{
            .log_message_columns = mu,
            .log_lanes = k,
            .log_inv_rate = log_inv_rate,
        };
        const memory = oracle.ext_memory(&arena, &shape_ext, pool.worker_count);
        const resources: Resources = .{ .pool = &pool, .arena = &arena };
        oracle.commit_ext(&oracle_data, resources, f, &shape_ext, &memory);
        const w = arena.push(E, f.len);
        test_elements(&state, w);
        const stride = @as(u64, 1) << @intCast(k);
        var dense: Dense = .{
            .f = f,
            .w = w,
            .stride = stride,
            .buffers = Dense.push_buffers(&arena, f.len, stride),
            .folds = 0,
        };
        var rounds: [folding_factor_initial]FoldChallenges = undefined;
        for (rounds[0..k]) |*round| {
            round.* = test_challenges(&state);
            dense.fold(&pool, &arena, round);
        }
        try std.testing.expectEqual((@as(u64, 1) << @intCast(mu)) + k, dense.f.len);
        const options: TestFold = .{ .rounds = rounds[0..k], .mu = mu, .state = &state };
        try test_folded_rows(resources, &oracle_data, dense.f, options);
    }
}

const TestFold = struct { rounds: []const FoldChallenges, mu: u32, state: *u64 };

fn test_folded_rows(
    resources: Resources,
    data: *const ProverData,
    p: []const E,
    options: TestFold,
) !void {
    assert(options.rounds.len <= folding_factor_initial);
    assert(p.len == (@as(u64, 1) << @intCast(options.mu)) + options.rounds.len);
    var subspace: whir_verifier.Subspace = undefined;
    subspace.init(options.mu + 1);
    var what: [constants.whir_message_log_max + 2]K = undefined;
    for (0..20) |_| {
        const q = testing.next_word(options.state) % data.block_len();
        const x: K = .{ .word = q };
        // The row's lanes, lane 0 first, two words each, folded pairwise round by round.
        var row_words: [2 << folding_factor_initial]K = undefined;
        data.rows(resources, &.{q}, @ptrCast(row_words[0..data.row_words]));
        var values: [1 << folding_factor_initial]E = undefined;
        var count = data.row_words / 2;
        for (values[0..count], 0..) |*value, lane| {
            value.* = .{ .c0 = row_words[2 * lane].word, .c1 = row_words[2 * lane + 1].word };
        }
        for (options.rounds) |round| {
            const affine = round.alpha.add(round.beta.multiply_k(x));
            for (0..count / 2) |i| {
                values[i] = values[2 * i + 1].add(affine.multiply(values[2 * i]));
            }
            count /= 2;
        }
        try std.testing.expectEqual(1, count);
        whir_induce.novel_basis_at(&subspace, q, what[0 .. options.mu + 2]);
        const want = whir_induce.test_novel_sum_at(p, what[0 .. options.mu + 2]);
        try std.testing.expect(values[0].equal(want));
    }
}
