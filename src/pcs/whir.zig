//! WHIR with plain multilinear folds: the commitment to a stack of K words, and the opening of
//! one weighted claim on it.
//!
//! Level 0 commits K words. Every challenge, round message, weight and folded lane is E, and a
//! deeper level commits its E lanes as three K words each. The encoding domains and their
//! twiddles lie in K.
//!
//! Each level `i`
//! 1. folds its lanes `ell_i` times by degree-2 sumcheck rounds: level 0 on the weight's terms
//!    (`whir_lanes.zig`), deeper levels directly on `(p, w)`;
//! 2. below the last level, commits the folded polynomial `p` as the next level's message, sends
//!    its OOD value, grinds and draws queries and `lambda`, opens its oracle at the queries, and
//!    adds the OOD and query claims' weights to `w`;
//! 3. at the last level, sends `p` in clear, grinds and draws queries, opens its oracle, and
//!    closes with a tail sumcheck over `(p, w)`.
//!
//! Upstream: `crates/prover/pcs/src/whir.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const multilinear = @import("../primitives/multilinear.zig");
const primitives_field = @import("../primitives/field.zig");
const lanes_file = @import("../primitives/lanes.zig");
const whir_verifier = @import("../verifier/whir.zig");
const ProverState = @import("../prover/transcript.zig");
const Pool = @import("../parallel/pool.zig");
const Arena = @import("../memory/arena.zig");
const merkle = @import("merkle.zig");
const oracle = @import("oracle.zig");
const whir_induce = @import("whir_induce.zig");
const whir_lanes = @import("whir_lanes.zig");
const pcs = @import("pcs.zig");
const assert = stdx.assert;
const K = field.K;
const E = field.E;
const Digest = keccak.Digest;
const Openings = merkle.Openings;
const WhirConfig = whir_verifier.WhirConfig;
const SumcheckMessage = whir_lanes.SumcheckMessage;
const LaneRounds = whir_lanes.LaneRounds;

const folding_factor_initial = constants.folding_factor_initial;
const levels_max = constants.whir_levels_max;
/// Below this many pairs, a round stays on the calling thread. Upstream: `PAR_THRESHOLD`.
const parallel_threshold: u64 = 4096;
/// Pairs per task when a round runs on the pool. Upstream: `ROUND_CHUNK`.
const round_chunk: u64 = 2048;

pub const ProverData = oracle.ProverData;
pub const CommitMemory = oracle.CommitMemory;
pub const Resources = oracle.Resources;
pub const Shape = struct {
    log_n: u32,
    log_inv_rate: u32,
    low_memory: bool = false,
};

fn send_message(state: *ProverState, msg: SumcheckMessage) void {
    state.add_round_poly(&.{ msg.u_0, E.zero, msg.u_2 }, false);
}

/// `(sum f0*b0, sum (f0+f1)*(b0+b1))` over adjacent pairs `(f[2j], f[2j+1])`.
fn adjacent_dots(f: []const E, b: []const E) SumcheckMessage {
    assert(f.len == b.len);
    assert(f.len % 2 == 0);
    var acc0 = lanes_file.Acc8.zero;
    var acc2 = lanes_file.Acc8.zero;
    const width = lanes_file.width;
    const width16 = 2 * width;
    const whole = f.len - f.len % width16;
    var offset: u64 = 0;
    while (offset < whole) : (offset += width16) {
        const fl = lanes_file.E8.load(f[@intCast(offset)..][0..width]);
        const fh = lanes_file.E8.load(f[@intCast(offset + width)..][0..width]);
        const bl = lanes_file.E8.load(b[@intCast(offset)..][0..width]);
        const bh = lanes_file.E8.load(b[@intCast(offset + width)..][0..width]);
        const f_eo = lanes_file.E8.even_odd(&fl, &fh);
        const b_eo = lanes_file.E8.even_odd(&bl, &bh);
        acc0 = acc0.add(&f_eo[0].multiply_unreduced(&b_eo[0]));
        const f_sum = f_eo[0].add(&f_eo[1]);
        const b_sum = b_eo[0].add(&b_eo[1]);
        acc2 = acc2.add(&f_sum.multiply_unreduced(&b_sum));
    }
    var tail0 = primitives_field.EUnreduced.zero;
    var tail2 = primitives_field.EUnreduced.zero;
    var idx = whole;
    while (idx < f.len) : (idx += 2) {
        const f0 = f[@intCast(idx)];
        const f1 = f[@intCast(idx + 1)];
        const b0 = b[@intCast(idx)];
        const b1 = b[@intCast(idx + 1)];
        tail0 = tail0.add(&primitives_field.EUnreduced.multiply(f0, b0));
        tail2 = tail2.add(&primitives_field.EUnreduced.multiply(f0.add(f1), b0.add(b1)));
    }
    return .{ .u_0 = acc0.sum().add(tail0.reduce()), .u_2 = acc2.sum().add(tail2.reduce()) };
}

/// The degree-2 round message of `f` against `b`, in parallel for large tables.
pub fn round_msg_lsb(pool: *Pool, f: []const E, b: []const E) SumcheckMessage {
    assert(f.len == b.len);
    assert(std.math.isPowerOfTwo(f.len));
    assert(f.len >= 2);
    if (f.len / 2 < parallel_threshold) return adjacent_dots(f, b);
    var context: RoundMsg = .{ .f = f, .b = b, .partials = undefined };
    for (&context.partials) |*partial| partial.msg = .{ .u_0 = E.zero, .u_2 = E.zero };
    pool.for_each_range(stdx.div_ceil(f.len, round_chunk), &context, RoundMsg.run);
    var result: SumcheckMessage = .{ .u_0 = E.zero, .u_2 = E.zero };
    for (&context.partials) |*partial| {
        result.u_0 = result.u_0.add(partial.msg.u_0);
        result.u_2 = result.u_2.add(partial.msg.u_2);
    }
    return result;
}

const RoundMsg = struct {
    f: []const E,
    b: []const E,
    partials: [Pool.workers_max]Partial,

    const Partial = struct { msg: SumcheckMessage align(64) };

    fn run(context: *RoundMsg, worker: u32, range: Pool.Range) void {
        assert(worker < Pool.workers_max);
        const start = range.start * round_chunk;
        const end = @min(range.end * round_chunk, context.f.len);
        const part = adjacent_dots(
            context.f[@intCast(start)..@intCast(end)],
            context.b[@intCast(start)..@intCast(end)],
        );
        context.partials[worker].msg.u_0 = context.partials[worker].msg.u_0.add(part.u_0);
        context.partials[worker].msg.u_2 = context.partials[worker].msg.u_2.add(part.u_2);
    }
};

/// `dst[j] = interp(src[2j], src[2j+1], r)`. `dst` and `src` must not overlap.
fn fold_adjacent_slice(src: []const E, r: E, dst: []E) void {
    assert(src.len == 2 * dst.len);
    const width8 = lanes_file.width;
    const whole = dst.len - dst.len % width8;
    const r8 = lanes_file.E8.splat(r);
    var out_idx: u64 = 0;
    while (out_idx < whole) : (out_idx += width8) {
        const s = 2 * out_idx;
        const lo = lanes_file.E8.load(src[@intCast(s)..][0..width8]);
        const hi = lanes_file.E8.load(src[@intCast(s + width8)..][0..width8]);
        const eo = lanes_file.E8.even_odd(&lo, &hi);
        const folded = eo[0].add(&eo[0].add(&eo[1]).multiply(&r8));
        folded.store(dst[@intCast(out_idx)..][0..width8]);
    }
    for (whole..dst.len) |j| {
        dst[j] = multilinear.interp(.{ .low = src[2 * j], .high = src[2 * j + 1], .at = r });
    }
}

/// Folds `src` pairwise at `r` into `dst`, in parallel for large tables.
pub fn fold_lsb(pool: *Pool, src: []const E, r: E, dst: []E) void {
    assert(src.len == 2 * dst.len);
    assert(dst.len >= 1);
    if (dst.len < parallel_threshold) return fold_adjacent_slice(src, r, dst);
    var context: FoldLsb = .{ .src = src, .r = r, .dst = dst };
    pool.for_each_range(stdx.div_ceil(dst.len, round_chunk), &context, FoldLsb.run);
}

const FoldLsb = struct {
    src: []const E,
    r: E,
    dst: []E,

    fn run(context: *FoldLsb, worker: u32, range: Pool.Range) void {
        assert(worker < Pool.workers_max);
        const start = range.start * round_chunk;
        const end = @min(range.end * round_chunk, context.dst.len);
        fold_adjacent_slice(
            context.src[@intCast(2 * start)..@intCast(2 * end)],
            context.r,
            context.dst[@intCast(start)..@intCast(end)],
        );
    }
};

/// `target.len` query positions in `0..block_len` in transcript order, duplicates kept: each
/// 192-bit challenge gives `floor(192 / log2(block_len))` positions, low bits first.
/// Upstream: `sample_queries_ordered`.
fn sample_queries(state: *ProverState, block_len: u64, target: []u64) void {
    assert(std.math.isPowerOfTwo(block_len));
    assert(block_len >= 2);
    const depth: u32 = @ctz(block_len);
    var count: u64 = 0;
    for (0..target.len) |_| {
        if (count == target.len) break;
        const s = state.sample();
        const limbs = [4]u64{ s.c0, s.c1, s.c2, 0 };
        for (0..@min(192 / depth, target.len - count)) |j| {
            const bit = j * depth;
            const limb = bit / 64;
            const shift: u7 = @intCast(bit % 64);
            const pair = @as(u128, limbs[limb]) | (@as(u128, limbs[limb + 1]) << 64);
            target[@intCast(count)] = @as(u64, @truncate(pair >> shift)) & (block_len - 1);
            count += 1;
        }
    }
    assert(count == target.len);
}

/// Prove the weighted claim `<W, f>` on the stack `f` committed in `committed`, `level0` holding
/// its lanes and the weight `W` as terms. The caller has bound the commitment and every claim the
/// weight batches. The paths go into `openings`, which must outlive the proof.
/// Upstream: `recursive_prover_with_prepared_basis`.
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

    for (0..config.folds[0]) |_| {
        send_message(context.state, level0.message());
        level0.fold(context.state.sample());
    }
    const len_level0 = @as(u64, 1) << @intCast(level0.terms.lane_vars);
    const w_level0 = arena.push(E, len_level0);
    const p_level0 = arena.push(E, len_level0);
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
            lane = fold_rounds_dense(context, lane, config.folds[level]);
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

/// A level's folded polynomial and its weight.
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

/// Runs `count` plain degree-2 sumcheck fold rounds on `lane`, leaving the folded `(p, w)` in
/// freshly pushed buffers on `context.arena` (preserving `lane.p` for the previous level's
/// oracle if it references the message directly).
fn fold_rounds_dense(context: *const pcs.Context, lane: Lane, count: u32) Lane {
    assert(count >= 1);
    assert(count <= folding_factor_initial);
    assert(lane.p.len == lane.w.len);
    const arena = context.arena;
    // Ping-pong buffers sized for the first fold (`len / 2`); `lane.p` is never overwritten
    // because the previous level's oracle may rebuild rows from it.
    const half_first = lane.p.len / 2;
    const p_bufs = [2][]E{ arena.push(E, half_first), arena.push(E, half_first / 2) };
    const w_bufs = [2][]E{ arena.push(E, half_first), arena.push(E, half_first / 2) };
    var cur_p: []const E = lane.p;
    var cur_w: []const E = lane.w;
    var out_w: []E = undefined;
    for (0..count) |j| {
        send_message(context.state, round_msg_lsb(context.pool, cur_p, cur_w));
        const r = context.state.sample();
        const next_len = cur_p.len / 2;
        const next_p = p_bufs[j % 2][0..next_len];
        const next_w = w_bufs[j % 2][0..next_len];
        fold_lsb(context.pool, cur_p, r, next_p);
        fold_lsb(context.pool, cur_w, r, next_w);
        cur_p = next_p;
        cur_w = next_w;
        out_w = next_w;
    }
    return .{ .p = cur_p, .w = out_w };
}

/// The shape of each deeper level's oracle, level 1's first.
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

/// The final level: the folded polynomial in clear, the queries, then the tail sumcheck.
fn final_level(
    context: *const pcs.Context,
    config: *const WhirConfig,
    level: *const Level,
    openings: *Openings,
) void {
    const state = context.state;
    assert(level.lane.p.len == level.lane.w.len);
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
    tail_sumcheck(state, level.lane.p, level.lane.w);
}

/// Plain degree-2 sumcheck on `<p, w>` over the low variables first (`p.len <= 32`).
fn tail_sumcheck(state: *ProverState, p_in: []const E, w_in: []const E) void {
    assert(p_in.len == w_in.len);
    assert(std.math.isPowerOfTwo(p_in.len));
    assert(p_in.len <= 1 << constants.residual_log_max);
    var p: [1 << constants.residual_log_max]E = undefined;
    var w: [1 << constants.residual_log_max]E = undefined;
    @memcpy(p[0..p_in.len], p_in);
    @memcpy(w[0..w_in.len], w_in);
    var len = p_in.len;
    while (len > 1) {
        send_message(state, adjacent_dots(p[0..len], w[0..len]));
        const r = state.sample();
        const half = len / 2;
        for (0..half) |i| {
            p[i] = multilinear.interp(.{ .low = p[2 * i], .high = p[2 * i + 1], .at = r });
            w[i] = multilinear.interp(.{ .low = w[2 * i], .high = w[2 * i + 1], .at = r });
        }
        len = half;
    }
    assert(len == 1);
}

/// A level below the final one: commit `p` as the next level's message, send the OOD value,
/// grind and draw queries and `lambda`, open this level's oracle, and add the OOD and query
/// claims to `w`. Returns the next level's message `p`.
fn next_level(
    context: *const pcs.Context,
    config: *const WhirConfig,
    level: *const NextLevel,
    openings: *Openings,
) []const E {
    assert(level.level + 1 < config.levels);
    assert(level.lane.p.len == level.lane.w.len);
    const state = context.state;
    const arena = context.arena;
    const p = level.lane.p;
    const w = level.lane.w;
    const mu: u32 = @intCast(@ctz(w.len));
    assert(w.len == @as(u64, 1) << @intCast(mu));
    const block_len = level.oracle.block_len();

    // (commit) Commit `p` as the next level's message.
    const k = config.folds[level.level + 1];
    const log_inv_rate = config.log_inv_rates[level.level + 1];
    const resources: Resources = .{ .pool = context.pool, .arena = arena };
    const shape: oracle.ExtShape = .{
        .log_message_columns = mu - k,
        .log_lanes = k,
        .log_inv_rate = log_inv_rate,
    };
    assert(level.next_memory.nodes.len == merkle.CutTree.nodes_count(shape.log_domain()));
    oracle.commit_ext(level.next, resources, p, &shape, &level.next_memory);
    state.add_root(&level.next.root());
    // The next oracle outlives this level, its OOD and query weights do not.
    const mark = arena.mark();
    defer arena.release(mark);

    // (ood) The message's value at one OOD point.
    var ood_point: [constants.whir_message_log_max]E = undefined;
    state.samples(ood_point[0..mu]);
    const eq = arena.push(E, w.len);
    multilinear.eq_table(context.pool, arena, ood_point[0..mu], eq);
    state.add_scalar(dot_par(context.pool, p, eq));

    // (query) The queries and lambda, one message; then the oracle's rows there.
    state.grind(constants.query_grinding_bits);
    var queries: [constants.queries_max]u64 = undefined;
    const count = config.queries[level.level];
    sample_queries(state, block_len, queries[0..count]);
    const lambda = state.sample();
    state.add_merkle_opening(level.oracle.open(resources, queries[0..count], openings));

    // (next level) `W += lambda * eq(z, .) + sum_q lambda^(q + 2) * W_(x_q)`.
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
    return p;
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

/// `dot` with the pool.
fn dot_par(pool: *Pool, a: []const E, b: []const E) E {
    assert(a.len == b.len);
    assert(a.len > 0);
    var context: Dot = .{ .a = a, .b = b, .partials = undefined };
    for (&context.partials) |*partial| partial.sum = E.zero;
    pool.for_each_range(stdx.div_ceil(a.len, round_chunk), &context, Dot.run);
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
        assert(range.start * round_chunk < context.a.len);
        const start = range.start * round_chunk;
        const end = @min(range.end * round_chunk, context.a.len);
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

const TestClaims = struct { log_n: u32, points: []const stack_open.StackClaim };
const TestVerdict = struct { root: Digest, challenge: E, prefix_len: u64, bytes: []u8 };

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
    const stream = arena.push(u8, (1 << 15) * @sizeOf(E));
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

// Upstream: `truncated_lanes_match_an_explicit_zero_tail`.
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

// Upstream: `adjacent_round_kernels_match_scalar`.
test "pcs: adjacent round kernels match scalar reference" {
    var arena: Arena = undefined;
    try arena.init(.{ .bytes = 64 * 1024 * 1024 });
    defer arena.deinit();
    var pool: Pool = undefined;
    try pool.init(.{ .worker_count = 3 });
    defer pool.deinit();
    var state: u64 = 0xADD;
    const r = testing.next_element(&state);
    for ([_]u32{ 1, 2, 3, 4, 5, 6, 8, 12, 13, 14 }) |log| {
        const mark = arena.mark();
        defer arena.release(mark);
        const n = @as(u64, 1) << @intCast(log);
        const f = arena.push(E, n);
        const b = arena.push(E, n);
        test_elements(&state, f);
        test_elements(&state, b);

        var want_u0 = E.zero;
        var want_u2 = E.zero;
        const nf_want = arena.push(E, n / 2);
        for (0..n / 2) |i| {
            want_u0 = want_u0.add(f[2 * i].multiply(b[2 * i]));
            want_u2 = want_u2.add(f[2 * i].add(f[2 * i + 1]).multiply(b[2 * i].add(b[2 * i + 1])));
            nf_want[i] = multilinear.interp(.{ .low = f[2 * i], .high = f[2 * i + 1], .at = r });
        }
        const got_msg = round_msg_lsb(&pool, f, b);
        try std.testing.expect(want_u0.equal(got_msg.u_0));
        try std.testing.expect(want_u2.equal(got_msg.u_2));
        const nf_got = arena.push(E, n / 2);
        fold_lsb(&pool, f, r, nf_got);
        try testing.expect_elements(nf_want, nf_got);
    }
}

// Upstream: `folded_polynomial_matches_the_folded_codeword_rows`.
test "pcs: the folded polynomial at a domain point is the codeword's row there, folded" {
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

        var cur: []const E = f;
        var buf_a = arena.push(E, f.len / 2);
        var buf_b = arena.push(E, f.len / 4);
        var rs: [folding_factor_initial]E = undefined;
        for (rs[0..k], 0..) |*r, j| {
            r.* = testing.next_element(&state);
            const next = if (j % 2 == 0) buf_a[0 .. cur.len / 2] else buf_b[0 .. cur.len / 2];
            fold_lsb(&pool, cur, r.*, next);
            cur = next;
        }
        try std.testing.expectEqual(@as(u64, 1) << @intCast(mu), cur.len);
        try test_folded_rows(resources, &oracle_data, cur, .{
            .rs = rs[0..k],
            .mu = mu,
            .state = &state,
        });
    }
}

const TestFold = struct { rs: []const E, mu: u32, state: *u64 };

fn test_folded_rows(
    resources: Resources,
    data: *const ProverData,
    p: []const E,
    options: TestFold,
) !void {
    assert(options.rs.len <= folding_factor_initial);
    assert(p.len == @as(u64, 1) << @intCast(options.mu));
    var subspace: whir_verifier.Subspace = undefined;
    subspace.init(options.mu);
    var what: [constants.whir_message_log_max + 1]K = undefined;
    for (0..20) |_| {
        const q = testing.next_word(options.state) % data.block_len();
        var row_words: [3 << folding_factor_initial]K = undefined;
        data.rows(resources, &.{q}, @ptrCast(row_words[0..data.row_words]));
        var values: [1 << folding_factor_initial]E = undefined;
        var count = data.row_words / 3;
        for (values[0..count], 0..) |*value, lane| {
            value.* = .{
                .c0 = row_words[3 * lane].word,
                .c1 = row_words[3 * lane + 1].word,
                .c2 = row_words[3 * lane + 2].word,
            };
        }
        for (options.rs) |r| {
            for (0..count / 2) |i| {
                values[i] = multilinear.interp(.{
                    .low = values[2 * i],
                    .high = values[2 * i + 1],
                    .at = r,
                });
            }
            count /= 2;
        }
        try std.testing.expectEqual(1, count);
        whir_induce.novel_basis_at(&subspace, q, what[0 .. options.mu + 1]);
        const want = whir_induce.test_novel_sum_at(p, what[0 .. options.mu + 1]);
        try std.testing.expect(values[0].equal(want));
    }
}
