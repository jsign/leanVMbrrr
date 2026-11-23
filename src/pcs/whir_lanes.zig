//! Level 0's fold rounds, on the weight's terms and the lanes' projections onto them.
//!
//! The weight is never written out over the stack: it stays `W(l, x) = sum_t A(l, t) K_t(x)`, and
//! a round's table is rows of `A` against the projections `P(l, t) = sum_x lane(l, x) K_t(x)` of
//! the lanes it needs (`stack_open/basis.zig`). Over the pairs `(F, G)`, lanes `2m` and `2m + 1`,
//!
//!     v_G = sum_m <A(2m), P(G)>,   v_F = sum_m <A(2m) + A(2m+1), P(F)>,
//!     t_i = sum_m <A(2m+i), P(X F)>.
//!
//! Round 1 projects the stack and `X` times its even lanes. A later round projects only `X F`:
//! the projections of `F`, `G` and the folded lanes are linear in the ones before. A fold folds
//! `A` and the projections only. Its lanes are written by the next round's table: one pass folds
//! the round's pairs into `P = G + alpha F + beta X F`, writes them out as the next round's pairs,
//! and projects `X` times each pair's first. The last fold's one lane is written out at the end,
//! and the weight is lifted for it.
//!
//! The stack's absent lanes are zero, so they take no projection, but `A` keeps a row for every
//! lane: a claim's weight may reach past the committed lanes. A lane without a partner folds
//! against zero. A ring claim's 128 terms are projected only where a pair's own rows of `A` weigh
//! them, and a lane's carried projections cover the rings its row weighs.
//!
//! Upstream: `crates/experimental_prover/pcs/src/whir_lanes.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const field = @import("../field.zig");
const primitives_field = @import("../primitives/field.zig");
const multilinear = @import("../primitives/multilinear.zig");
const Pool = @import("../parallel/pool.zig");
const Arena = @import("../memory/arena.zig");
const kernels = @import("../kernels/pcs_field.zig");
const kernels_ntt = @import("../kernels/pcs_ntt.zig");
const basis = @import("stack_open/basis.zig");
const xmul = @import("xmul.zig");
const assert = stdx.assert;
const K = field.K;
const E = field.E;
const Terms = basis.Terms;
const Feeder = basis.Feeder;

/// The challenges of one fold round. Upstream: `FoldChallenges`.
pub const FoldChallenges = struct {
    alpha: E,
    beta: E,
};

/// What a fold round sends, with `W_i` the weight on the lanes whose folded bit is `i`:
/// `[v_G, v_F, t_0, t_1] = [<W_0, G>, <W_0 + W_1, F>, <W_0, X F>, <W_1, X F>]`.
/// Upstream: `FoldTable`.
pub const FoldTable = [4]E;

/// Level 0 folds this many times.
const rounds_max = constants.folding_factor_initial;
/// The words of a block of a round-`r` lane `X F` that can differ from the block before when
/// the stack's blocks under it repeat: its first `r`. Later rounds skip no blocks.
/// Upstream: `HEAD`.
const head_max = 8;
/// Coefficients per task where the last lane is written out. Upstream: `COLS`.
const columns_per_task = 1 << 13;
/// A later round's projection slots per pair: the limbs of `X F`, of its first lane and of its
/// second. Upstream: `SLOTS`.
const slots_later = 6;
const sweep = basis.sweep_blocks;

comptime {
    assert(head_max >= rounds_max);
    assert(slots_later == 6);
}

/// A round's pairs `(F, G)`: round 1's, the committed lanes two by two, or a later round's,
/// `length` coefficients each, a missing `G` zero. Upstream: `Pairs`.
const Pairs = struct {
    stored: bool,
    f: []E,
    g: []E,
    length: u64,
};

/// A round's folded lanes `P = G + alpha F + beta X F`, one coefficient longer than its pairs,
/// read anywhere. Upstream: `Folded`.
const Folded = struct {
    pairs: Pairs,
    stack: []const K,
    lane_block: u64,
    n_stack: u64,
    challenges: FoldChallenges,
    /// `beta A_t` for every `t`: the challenges of `X F`.
    cx: [64]E,

    fn count(folded: *const Folded) u64 {
        assert(folded.n_stack >= 1);
        if (!folded.pairs.stored) return stdx.div_ceil(folded.n_stack, 2);
        assert(folded.pairs.f.len % folded.pairs.length == 0);
        return folded.pairs.f.len / folded.pairs.length;
    }

    fn len(folded: *const Folded) u64 {
        assert(!folded.pairs.stored or folded.pairs.length > folded.lane_block);
        assert(folded.lane_block > 0);
        return 1 + if (folded.pairs.stored) folded.pairs.length else folded.lane_block;
    }

    fn stack_lane(folded: *const Folded, l: u64) ?[]const K {
        assert(folded.stack.len == folded.n_stack * folded.lane_block);
        assert(l < 2 * folded.count() + 1);
        if (l >= folded.n_stack) return null;
        return folded.stack[@intCast(l * folded.lane_block)..][0..@intCast(folded.lane_block)];
    }

    /// `P_i[c]`, zero past the lanes.
    fn at(folded: *const Folded, i: u64, c: u64) E {
        assert(c <= folded.len());
        assert(i < folded.count() + 1);
        const alpha = folded.challenges.alpha;
        const beta = folded.challenges.beta;
        if (!folded.pairs.stored) {
            const f = folded.stack_lane(2 * i) orelse return E.zero;
            const g = if (folded.stack_lane(2 * i + 1)) |lane| coefficient(K, lane, c) else K.zero;
            const xf = xmul.x_at(K, f, c);
            return E.from_k(g).add(alpha.multiply_k(coefficient(K, f, c))).add(beta.multiply_k(xf));
        }
        const length = folded.pairs.length;
        if (i >= folded.count()) return E.zero;
        const f = folded.pairs.f[@intCast(i * length)..][0..@intCast(length)];
        const g = folded.pairs.g[@intCast(i * length)..][0..@intCast(length)];
        const xf = xmul.x_at(E, f, c);
        const folded_f = alpha.multiply(coefficient(E, f, c));
        return coefficient(E, g, c).add(folded_f).add(beta.multiply(xf));
    }

    /// `P_i` over the `out.len` coefficients from `first`, a power of two that divides `first`,
    /// inside the low part: a multiple of `X` enters as its sums, the `A_t` folded into its
    /// challenge. Upstream: `block`.
    fn block(folded: *const Folded, i: u64, first: u64, out: []E) void {
        assert(out.len >= 8);
        assert(std.math.isPowerOfTwo(out.len));
        assert(first + out.len <= folded.lane_block);
        if (!folded.pairs.stored) return folded.block_stack(i, first, out);
        const length = folded.pairs.length;
        const f = folded.pairs.f[@intCast(i * length)..][0..@intCast(length)];
        const g = folded.pairs.g[@intCast(i * length)..][0..@intCast(length)];
        const outside: Lane(E) = .{ .values = f };
        const span = f[@intCast(first)..][0..out.len];
        const alpha = folded.challenges.alpha;
        for (0..out.len / 8) |q| {
            const sums = xmul.sums8(E, span, .{ .q = q, .first = first }, outside);
            const t = xmul.exponents8(sums.t0);
            const group = out[8 * q ..][0..8];
            inline for (0..4) |pair| {
                var wide: [2]kernels.Wide = undefined;
                inline for (0..2) |side| {
                    const j = 2 * pair + side;
                    const index = 8 * q + j;
                    const by_alpha = kernels.product(alpha, span[index]);
                    const by_x = kernels.product(folded.cx[t[j]], sums.sums[j]);
                    wide[side] = kernels.add(by_alpha, by_x);
                }
                const values = kernels.reduce_pair(wide[0], wide[1]);
                inline for (0..2) |side| {
                    const index = 8 * q + 2 * pair + side;
                    group[2 * pair + side] = values[side].add(g[@intCast(first + index)]);
                }
            }
        }
    }

    fn block_stack(folded: *const Folded, i: u64, first: u64, out: []E) void {
        assert(!folded.pairs.stored);
        assert(2 * i < folded.n_stack);
        const f = folded.stack_lane(2 * i).?;
        const g = folded.stack_lane(2 * i + 1);
        const outside: Lane(K) = .{ .values = f };
        const span = f[@intCast(first)..][0..out.len];
        const alpha = folded.challenges.alpha;
        for (0..out.len / 8) |q| {
            const sums = xmul.sums8(K, span, .{ .q = q, .first = first }, outside);
            const t = xmul.exponents8(sums.t0);
            const group = out[8 * q ..][0..8];
            inline for (0..4) |pair| {
                var wide: [2]kernels.Wide = undefined;
                inline for (0..2) |side| {
                    const j = 2 * pair + side;
                    const index = 8 * q + j;
                    const by_alpha = kernels.product_k(alpha, span[index].word);
                    const by_x = kernels.product_k(folded.cx[t[j]], sums.sums[j].word);
                    wide[side] = kernels.add(by_alpha, by_x);
                }
                const values = kernels.reduce_pair(wide[0], wide[1]);
                inline for (0..2) |side| {
                    const index = 8 * q + 2 * pair + side;
                    var value = values[side];
                    if (g) |lane| value = value.add(E.from_k(lane[@intCast(first + index)]));
                    group[2 * pair + side] = value;
                }
            }
        }
    }
};

/// A lane's coefficients outside a block, zero past it.
fn Lane(comptime T: type) type {
    return struct {
        values: []const T,

        pub fn at(lane: @This(), c: u64) T {
            assert(lane.values.len > 0);
            assert(c < 2 * lane.values.len + 64);
            return coefficient(T, lane.values, c);
        }
    };
}

/// Coefficient `c` of a lane, zero past it.
fn coefficient(comptime T: type, lane: []const T, c: u64) T {
    assert(lane.len <= std.math.maxInt(u64) / 2);
    comptime assert(T == K or T == E);
    if (c < lane.len) return lane[@intCast(c)];
    return if (T == K) K.zero else E.zero;
}

/// The lanes of a round's pairs' rows: `count` of them, `terms` terms a row.
const Table = struct {
    values: []E,
    terms: u32,

    fn row(table: *const Table, index: u64) ?[]E {
        assert(table.terms > 0);
        assert(table.values.len % table.terms == 0);
        if ((index + 1) * table.terms > table.values.len) return null;
        return table.values[@intCast(index * table.terms)..][0..table.terms];
    }
};

/// `sum_t a[t] * p[t]`, `p` zero where `a` is.
fn dot(a: []const E, p: []const E) E {
    assert(a.len > 0);
    assert(a.len == p.len);
    var sum = E.zero;
    for (a, p) |x, y| {
        if (!x.equal(E.zero)) sum = sum.add(x.multiply(y));
    }
    return sum;
}

/// Level 0's rounds. Upstream: `LaneRounds`.
pub const LaneRounds = struct {
    terms: *const Terms,
    n_terms: u32,
    stack: []const K,
    lane_block: u64,
    n_stack: u64,
    /// The current lanes that carry data: their count and projections. `A` has a row for every
    /// lane.
    n_lanes: u64,
    a: []E,
    p: []E,
    pxf: []E,
    /// The pairs the last fold folded and its challenges; before round 1 none.
    folded: ?Folded,
    /// The pairs the pending round's table read: the stack's in round 1.
    pending: Pairs,
    round: u32,
    memory: Memory,

    /// What the rounds keep, which the caller pushes: the projections, and two sets of pair
    /// buffers, the even rounds' and the odd rounds'.
    pub const Memory = struct {
        p: []E,
        pxf: []E,
        rows: []E,
        needs: []bool,
        fresh: []bool,
        weighed: []bool,
        zeros: []E,
        pairs: [2][]E,

        pub const Shape = struct { lane_vars: u32, lanes_count: u32, terms_count: u32 };

        /// The memory on the arena's top stack: the rounds end before the levels after them.
        pub fn push_top(arena: *Arena, shape: Shape) Memory {
            assert(shape.terms_count > 0);
            assert(shape.lanes_count >= 1);
            const sizes = memory_sizes(shape);
            return .{
                .p = arena.push_top(E, sizes.p),
                .pxf = arena.push_top(E, sizes.pxf),
                .rows = arena.push_top(E, sizes.rows),
                .needs = arena.push_top(bool, sizes.needs),
                .fresh = arena.push_top(bool, 2 * sizes.needs),
                .weighed = arena.push_top(bool, shape.terms_count),
                .zeros = arena.push_top(E, shape.terms_count),
                .pairs = .{ arena.push_top(E, sizes.pairs[0]), arena.push_top(E, sizes.pairs[1]) },
            };
        }

        /// The bytes `push_top` pushes.
        pub fn bytes(shape: Shape) u64 {
            assert(shape.terms_count > 0);
            assert(shape.lane_vars >= basis.lane_vars_min);
            const sizes = memory_sizes(shape);
            const projections = arena_bytes(E, sizes.p) + arena_bytes(E, sizes.pxf);
            return projections + arena_bytes(E, sizes.rows) +
                arena_bytes(bool, sizes.needs) + arena_bytes(bool, 2 * sizes.needs) +
                arena_bytes(bool, shape.terms_count) + arena_bytes(E, shape.terms_count) +
                arena_bytes(E, sizes.pairs[0]) +
                arena_bytes(E, sizes.pairs[1]);
        }
    };

    const Sizes = struct { p: u64, pxf: u64, rows: u64, needs: u64, pairs: [2]u64 };

    fn memory_sizes(shape: Memory.Shape) Sizes {
        assert(shape.lanes_count >= 1);
        assert(shape.lanes_count <= 1 << rounds_max);
        const terms: u64 = shape.terms_count;
        const lanes_count: u64 = shape.lanes_count;
        const pairs_first = stdx.div_ceil(lanes_count, 2);
        // Round `r` writes the pairs of the `count` lanes round `r - 1` folded, one coefficient
        // longer than the stack's for each fold.
        var pairs: [2]u64 = .{ 0, 0 };
        var count = pairs_first;
        for (2..rounds_max + 1) |r| {
            const written = stdx.div_ceil(count, 2);
            const length = (@as(u64, 1) << @intCast(shape.lane_vars)) + r - 1;
            pairs[r % 2] = @max(pairs[r % 2], 2 * written * length);
            count = written;
        }
        return .{
            .p = lanes_count * terms,
            .pxf = pairs_first * terms,
            .rows = @max(lanes_count * 2, stdx.div_ceil(pairs_first, 2) * slots_later) * terms,
            .needs = pairs_first * terms,
            .pairs = pairs,
        };
    }

    /// The rounds on `stack`, its lanes of `2^terms.lane_vars` words end to end, against the
    /// weight with terms `terms` and table `a`.
    pub fn init(
        target: *LaneRounds,
        stack: []const K,
        weight: *const Weight,
        memory: *const Memory,
    ) void {
        const length = @as(u64, 1) << @intCast(weight.terms.lane_vars);
        assert(stack.len % length == 0);
        // A row of `A` per lane.
        assert(weight.a.len >= stack.len / length * weight.terms.terms_count());
        target.* = .{
            .terms = weight.terms,
            .n_terms = weight.terms.terms_count(),
            .stack = stack,
            .lane_block = length,
            .n_stack = stack.len / length,
            .n_lanes = stack.len / length,
            .a = weight.a,
            .p = memory.p,
            .pxf = memory.pxf,
            .folded = null,
            .pending = .{ .stored = false, .f = &.{}, .g = &.{}, .length = length },
            .round = 0,
            .memory = memory.*,
        };
        @memset(memory.zeros, E.zero);
    }

    /// The weight the rounds fold: its terms and its table `A`.
    pub const Weight = struct { terms: *const Terms, a: []E };

    fn pairs_count(rounds: *const LaneRounds) u64 {
        assert(rounds.n_lanes >= 1);
        assert(rounds.n_lanes <= 1 << rounds_max);
        return stdx.div_ceil(rounds.n_lanes, 2);
    }

    fn weighs(rounds: *const LaneRounds, l: u64, t: u64) bool {
        assert(t < rounds.n_terms);
        assert(rounds.a.len % rounds.n_terms == 0);
        const index = l * rounds.n_terms + t;
        return index < rounds.a.len and !rounds.a[@intCast(index)].equal(E.zero);
    }

    /// Which terms each pair needs: those some row of `A` weighs, a ring's only where the pair's
    /// own rows weigh them.
    fn mark_needs(rounds: *const LaneRounds) void {
        assert(rounds.memory.weighed.len == rounds.n_terms);
        assert(rounds.memory.needs.len >= rounds.pairs_count() * rounds.n_terms);
        const n_terms = rounds.n_terms;
        const claims = rounds.terms.claims_count();
        const weighed = rounds.memory.weighed;
        const rows = rounds.a.len / n_terms;
        for (weighed, 0..) |*slot, t| {
            slot.* = for (0..rows) |l| {
                if (rounds.weighs(l, t)) break true;
            } else false;
        }
        for (0..rounds.pairs_count()) |m| {
            for (0..n_terms) |t| {
                const ring = t >= claims;
                rounds.memory.needs[m * n_terms + t] = if (ring)
                    rounds.weighs(2 * m, t) or rounds.weighs(2 * m + 1, t)
                else
                    weighed[t];
            }
        }
    }

    /// A round's table. Upstream: `LaneRounds::table`.
    pub fn table(rounds: *LaneRounds, pool: *Pool, arena: *Arena) FoldTable {
        assert(rounds.round < rounds_max);
        rounds.round += 1;
        rounds.mark_needs();
        if (rounds.folded) |*folded| {
            rounds.write_pairs(pool, arena, folded);
        } else {
            rounds.project_stack(pool, arena);
        }
        const n_terms = rounds.n_terms;
        const zero_row = rounds.memory.zeros;
        assert(zero_row.len == n_terms);
        const p_values = rounds.p[0..@intCast(rounds.n_lanes * n_terms)];
        const p: Table = .{ .values = p_values, .terms = n_terms };
        const a: Table = .{ .values = rounds.a, .terms = n_terms };
        var sums: FoldTable = @splat(E.zero);
        for (0..rounds.pairs_count()) |m| {
            const f = p.row(2 * m).?;
            const g = p.row(2 * m + 1) orelse zero_row;
            const a0 = a.row(2 * m).?;
            const a1 = a.row(2 * m + 1) orelse zero_row;
            const xf = rounds.pxf[@intCast(m * n_terms)..][0..n_terms];
            sums[0] = sums[0].add(dot(a0, g));
            sums[1] = sums[1].add(dot(a0, f).add(dot(a1, f)));
            sums[2] = sums[2].add(dot(a0, xf));
            sums[3] = sums[3].add(dot(a1, xf));
        }
        return sums;
    }

    /// Round 1's projections, each pair's onto the terms it needs: every lane's into `p`, and
    /// `X F`'s per pair into `pxf`. Upstream: `project_stack`.
    fn project_stack(rounds: *LaneRounds, pool: *Pool, arena: *Arena) void {
        assert(rounds.round == 1);
        const n_terms = rounds.n_terms;
        const n = rounds.n_lanes;
        assert(n == rounds.n_stack);
        const mark = arena.mark();
        defer arena.release(mark);
        const block = rounds.terms.block_words();
        const scratch = arena.push(u64, pool.worker_count * sweep * block);
        const task: StackTask = .{ .rounds = rounds, .scratch = scratch };
        const rows = rounds.memory.rows[0..@intCast(n * 2 * n_terms)];
        const resources: basis.Resources = .{ .pool = pool, .arena = arena };
        basis.project_rows(rounds.terms, resources, &task, .{ .lanes = n, .slots = 2 }, rows);
        for (0..n) |l| {
            const own = rows[@intCast(2 * l * n_terms)..][0..n_terms];
            @memcpy(rounds.p[@intCast(l * n_terms)..][0..n_terms], own);
        }
        for (0..rounds.pairs_count()) |m| {
            const xf = rows[@intCast((4 * m + 1) * n_terms)..][0..n_terms];
            @memcpy(rounds.pxf[@intCast(m * n_terms)..][0..n_terms], xf);
        }
    }

    /// A later round's pairs, the last fold's lanes, written out as the pass projects `X F` per
    /// pair onto the terms it needs, and each lane onto the rings its pair needs and its own row
    /// does not weigh. Upstream: `write_pairs`.
    fn write_pairs(rounds: *LaneRounds, pool: *Pool, arena: *Arena, folded: *const Folded) void {
        const n_terms = rounds.n_terms;
        const count = folded.count();
        const length = folded.len();
        const n_pairs = stdx.div_ceil(count, 2);
        assert(count == rounds.n_lanes);
        rounds.mark_fresh();
        const buffer = rounds.memory.pairs[rounds.round % 2];
        assert(2 * n_pairs * length <= buffer.len);
        const pairs: Pairs = .{
            .stored = true,
            .f = buffer[0..@intCast(n_pairs * length)],
            .g = buffer[@intCast(n_pairs * length)..][0..@intCast(n_pairs * length)],
            .length = length,
        };
        const mark = arena.mark();
        defer arena.release(mark);
        const block = rounds.terms.block_words();
        const scratch_words = pairs_scratch_words(block);
        const task: PairsTask = .{
            .rounds = rounds,
            .folded = folded,
            .pairs = pairs,
            .scratch = arena.push(u64, pool.worker_count * scratch_words),
            .scratch_words = scratch_words,
        };
        const rows = rounds.memory.rows[0..@intCast(n_pairs * slots_later * n_terms)];
        const resources: basis.Resources = .{ .pool = pool, .arena = arena };
        const rows_shape: basis.Rows = .{ .lanes = n_pairs, .slots = slots_later };
        basis.project_rows(rounds.terms, resources, &task, rows_shape, rows);
        for (0..n_pairs) |m| {
            for (rounds.lane_block..length) |c| {
                pairs.f[@intCast(m * length + c)] = folded.at(2 * m, c);
                pairs.g[@intCast(m * length + c)] = folded.at(2 * m + 1, c);
            }
        }
        rounds.join_rows(rows, n_pairs);
        rounds.pending = pairs;
    }

    const Place = struct { m: u64, slot: u64, t: u64 };

    /// A projection from its limbs' in slots `slot` and `slot + 1` of pair `m`.
    fn join(rounds: *const LaneRounds, rows: []const E, at: Place) E {
        assert(at.t < rounds.n_terms);
        assert(at.slot + 1 < slots_later);
        const n_terms = rounds.n_terms;
        const low = rows[@intCast((at.m * slots_later + at.slot) * n_terms + at.t)];
        const high = rows[@intCast((at.m * slots_later + at.slot + 1) * n_terms + at.t)];
        return low.add(primitives_field.y.multiply(high));
    }

    /// `X F`'s projections per pair, and each fresh lane's own.
    fn join_rows(rounds: *LaneRounds, rows: []const E, n_pairs: u64) void {
        assert(n_pairs * rounds.n_terms <= rounds.pxf.len);
        const n_terms = rounds.n_terms;
        assert(rows.len == n_pairs * slots_later * n_terms);
        for (0..n_pairs) |m| {
            for (0..n_terms) |t| {
                const value = rounds.join(rows, .{ .m = m, .slot = 0, .t = t });
                rounds.pxf[@intCast(m * n_terms + t)] = value;
            }
        }
        for (rounds.memory.fresh[0..@intCast(2 * n_pairs * n_terms)], 0..) |fresh, i| {
            if (!fresh) continue;
            const l = i / n_terms;
            const t = i % n_terms;
            rounds.p[i] = rounds.join(rows, .{ .m = l / 2, .slot = 2 + 2 * (l % 2), .t = t });
        }
    }

    /// The rings a lane's pair needs and its own row does not weigh.
    fn mark_fresh(rounds: *const LaneRounds) void {
        assert(rounds.round >= 2);
        assert(rounds.memory.fresh.len >= 2 * rounds.pairs_count() * rounds.n_terms);
        const n_terms = rounds.n_terms;
        const claims = rounds.terms.claims_count();
        const n_pairs = rounds.pairs_count();
        for (rounds.memory.fresh[0..@intCast(2 * n_pairs * n_terms)], 0..) |*fresh, i| {
            const l = i / n_terms;
            const t = i % n_terms;
            fresh.* = l < rounds.n_lanes and t >= claims and
                rounds.memory.needs[(l / 2) * n_terms + t] and !rounds.weighs(l, t);
        }
    }

    /// A round's fold: `A`'s rows at `alpha`, and the projections of the lanes
    /// `P = G + alpha F + beta X F`, which the next table writes out. Upstream: `fold`.
    pub fn fold(
        rounds: *LaneRounds,
        pool: *Pool,
        arena: *Arena,
        challenges: *const FoldChallenges,
    ) void {
        assert(rounds.round >= 1);
        assert(rounds.a.len % rounds.n_terms == 0);
        _ = pool;
        _ = arena;
        const n_terms = rounds.n_terms;
        const n_pairs = rounds.pairs_count();
        const a_rows = rounds.a.len / n_terms;
        const folded_rows = stdx.div_ceil(a_rows, 2);
        for (0..folded_rows) |m| {
            for (0..n_terms) |t| {
                const a0 = rounds.a[@intCast(2 * m * n_terms + t)];
                const odd = (2 * m + 1) * n_terms + t;
                const a1 = if (2 * m + 1 < a_rows) rounds.a[@intCast(odd)] else E.zero;
                const alpha = challenges.alpha;
                const value = multilinear.interp(.{ .low = a0, .high = a1, .at = alpha });
                rounds.a[@intCast(m * n_terms + t)] = value;
            }
        }
        rounds.a = rounds.a[0..@intCast(folded_rows * n_terms)];
        // In place: row `m` is written after rows `2m` and `2m + 1` are read.
        for (0..n_pairs) |m| {
            for (0..n_terms) |t| {
                const f = rounds.p[@intCast(2 * m * n_terms + t)];
                const odd = (2 * m + 1) * n_terms + t;
                const g = if (2 * m + 1 < rounds.n_lanes) rounds.p[@intCast(odd)] else E.zero;
                const xf = rounds.pxf[@intCast(m * n_terms + t)];
                const folded = challenges.alpha.multiply(f).add(challenges.beta.multiply(xf));
                rounds.p[@intCast(m * n_terms + t)] = g.add(folded);
            }
        }
        rounds.folded = .{
            .pairs = rounds.pending,
            .stack = rounds.stack,
            .lane_block = rounds.lane_block,
            .n_stack = rounds.n_stack,
            .challenges = challenges.*,
            .cx = xmul.multiples(challenges.beta),
        };
        rounds.n_lanes = n_pairs;
    }

    /// The one lane left, low coefficients then high, into `lane`, and the weight lifted over its
    /// low coefficients, into `weight`. Upstream: `finish`.
    pub fn finish(
        rounds: *const LaneRounds,
        pool: *Pool,
        arena: *Arena,
        out: struct { lane: []E, weight: []E },
    ) void {
        assert(out.weight.len == rounds.lane_block);
        assert(rounds.round == rounds_max);
        // Every lane variable is folded.
        assert(rounds.n_lanes == 1);
        assert(rounds.a.len == rounds.n_terms);
        const folded = &(rounds.folded orelse unreachable);
        assert(out.lane.len == folded.len());
        const low = out.lane[0..@intCast(rounds.lane_block)];
        var context: FinishLane = .{ .folded = folded, .lane = low };
        const columns = @min(columns_per_task, rounds.lane_block);
        pool.for_each_range(rounds.lane_block / columns, &context, FinishLane.run);
        for (out.lane[@intCast(rounds.lane_block)..], rounds.lane_block..) |*value, c| {
            value.* = folded.at(0, c);
        }
        rounds.terms.lift(pool, arena, rounds.a, out.weight);
    }
};

/// The most a round's table pushes and releases: its projection, and its tasks' scratch, round 1
/// projecting the stack's lanes in two slots, a later round its pairs in six.
pub fn rounds_transient_bytes(basis_shape: *const basis.Shape, worker_count: u32) u64 {
    assert(worker_count >= 1);
    const block = @as(u64, 1) << @intCast(basis_shape.low_vars());
    const lanes_count: u64 = basis_shape.stack_lanes;
    const stack_rows: basis.Rows = .{ .lanes = lanes_count, .slots = 2 };
    var result = basis.project_bytes(basis_shape, stack_rows, worker_count) +
        arena_bytes(u64, worker_count * sweep * block);
    var count = stdx.div_ceil(lanes_count, 2);
    for (2..rounds_max + 1) |_| {
        const n_pairs = stdx.div_ceil(count, 2);
        const scratch = arena_bytes(u64, worker_count * pairs_scratch_words(block));
        const pair_rows: basis.Rows = .{ .lanes = n_pairs, .slots = slots_later };
        const project = basis.project_bytes(basis_shape, pair_rows, worker_count);
        result = @max(result, project + scratch);
        count = n_pairs;
    }
    assert(result > 0);
    return result;
}

/// A later round's task scratch: three blocks of E, and the limbs of a sweep of three.
fn pairs_scratch_words(block: u64) u64 {
    assert(std.math.isPowerOfTwo(block));
    assert(block >= 8);
    return 3 * block * 2 + 3 * 2 * sweep * block;
}

const FinishLane = struct {
    folded: *const Folded,
    lane: []E,

    fn run(context: *FinishLane, worker: u32, range: Pool.Range) void {
        assert(worker < Pool.workers_max);
        const columns = @min(columns_per_task, context.lane.len);
        assert(range.end * columns <= context.lane.len);
        for (range.start..range.end) |t| {
            const out = context.lane[@intCast(t * columns)..][0..@intCast(columns)];
            context.folded.block(0, t * columns, out);
        }
    }
};

fn arena_bytes(comptime T: type, count: u64) u64 {
    assert(@sizeOf(T) > 0);
    assert(count <= std.math.maxInt(u64) / 64);
    return std.mem.alignForward(u64, count * @sizeOf(T), Arena.alignment_bytes);
}

/// Round 1's task: a stack lane's blocks, and for an even lane, a pair's `F`, `X` times it.
/// Upstream: the task of `project_stack`.
const StackTask = struct {
    rounds: *const LaneRounds,
    scratch: []u64,

    pub fn live(task: *const StackTask, lane: u64, slot: u32) []const bool {
        assert(lane < task.rounds.n_stack);
        assert(slot < 2);
        const n_terms = task.rounds.n_terms;
        return task.rounds.memory.needs[@intCast((lane / 2) * n_terms)..][0..n_terms];
    }

    pub fn run(
        task: *const StackTask,
        worker: u32,
        lane: u64,
        blocks: Pool.Range,
        feeder: *Feeder,
    ) void {
        const rounds = task.rounds;
        const terms = rounds.terms;
        const block = terms.block_words();
        assert(lane < rounds.n_stack);
        assert(blocks.end <= terms.blocks_count());
        const lane_words = rounds.stack[@intCast(lane * rounds.lane_block)..];
        const words: []const u64 = @ptrCast(lane_words[0..@intCast(rounds.lane_block)]);
        const x = task.scratch[@intCast(worker * sweep * block)..][0..@intCast(sweep * block)];
        var x_tags: [sweep]bool = undefined;
        const tags = terms.lane_repeats(lane, blocks.start, blocks.end);
        // The block before's first word of `X F`.
        var last: ?u64 = null;
        var start = blocks.start;
        while (start < blocks.end) : (start += sweep) {
            const end = @min(start + sweep, blocks.end);
            const span = words[@intCast(start * block)..@intCast(end * block)];
            feeder.feed(0, start, span, terms.lane_repeats(lane, start, end));
            if (lane % 2 == 1) continue;
            const outside: Lane(K) = .{ .values = @ptrCast(words) };
            for (start..end, 0..) |b, k| {
                const first = b * block;
                const out: []K = @ptrCast(x[@intCast(k * block)..][0..@intCast(block)]);
                const source: []const K = @ptrCast(words[@intCast(first)..][0..@intCast(block)]);
                xmul.mul_x_block(K, source, first, outside, out);
                const repeat = b - blocks.start < tags.len and tags[@intCast(b - blocks.start)];
                x_tags[k] = last != null and last.? == out[0].word and repeat;
                last = out[0].word;
            }
            feeder.feed(1, start, x[0..span.len], x_tags[0..@intCast(end - start)]);
        }
    }
};

/// A later round's task: a pair of the last fold's lanes, block by block: written out, `X` times
/// its first, and the limbs of what it projects. Upstream: the task of `write_pairs`.
const PairsTask = struct {
    rounds: *const LaneRounds,
    folded: *const Folded,
    pairs: Pairs,
    scratch: []u64,
    scratch_words: u64,

    pub fn live(task: *const PairsTask, lane: u64, slot: u32) []const bool {
        assert(lane < stdx.div_ceil(task.rounds.n_lanes, 2));
        assert(slot < slots_later);
        const n_terms = task.rounds.n_terms;
        if (slot < 2) return task.rounds.memory.needs[@intCast(lane * n_terms)..][0..n_terms];
        const l = 2 * lane + (slot - 2) / 2;
        return task.rounds.memory.fresh[@intCast(l * n_terms)..][0..n_terms];
    }

    pub fn run(
        task: *const PairsTask,
        worker: u32,
        m: u64,
        blocks: Pool.Range,
        feeder: *Feeder,
    ) void {
        const terms = task.rounds.terms;
        const block = terms.block_words();
        assert(m < stdx.div_ceil(task.folded.count(), 2));
        assert(blocks.end <= terms.blocks_count());
        const scratch_words = task.scratch_words;
        const offset = worker * scratch_words;
        const scratch = task.scratch[@intCast(offset)..][0..@intCast(scratch_words)];
        const values: []E = @ptrCast(scratch[0..@intCast(6 * block)]);
        const pa = values[0..@intCast(block)];
        const pb = values[@intCast(block)..][0..@intCast(block)];
        const xf = values[@intCast(2 * block)..][0..@intCast(block)];
        const limbs = scratch[@intCast(6 * block)..][0..@intCast(6 * sweep * block)];
        var lives: [3]bool = undefined;
        for (&lives, 0..) |*slot_live, k| slot_live.* = any(task.live(m, @intCast(2 * k)));
        var state: PairState = .{ .last_f = null, .last_head = undefined };
        var tags: [sweep]bool = undefined;
        var start = blocks.start;
        while (start < blocks.end) : (start += sweep) {
            const end = @min(start + sweep, blocks.end);
            for (start..end, 0..) |b, k| {
                tags[k] = task.pair_block(m, b, .{ .pa = pa, .pb = pb, .xf = xf }, &state);
                const sources = [3][]const E{ xf, pa, pb };
                for (0..3) |s| {
                    if (!lives[s]) continue;
                    const at = (2 * s) * sweep * block + k * block;
                    const low = limbs[@intCast(at)..][0..@intCast(block)];
                    const high = limbs[@intCast(at + sweep * block)..][0..@intCast(block)];
                    for (low, high, sources[s]) |*lo, *hi, value| {
                        lo.* = value.c0;
                        hi.* = value.c1;
                    }
                }
            }
            const words = (end - start) * block;
            for (0..3) |s| {
                if (!lives[s]) continue;
                const no_tags: []const bool = &.{};
                const slot_tags = if (s == 0) tags[0..@intCast(end - start)] else no_tags;
                const low = limbs[@intCast((2 * s) * sweep * block)..][0..@intCast(words)];
                const high = limbs[@intCast((2 * s + 1) * sweep * block)..][0..@intCast(words)];
                feeder.feed(@intCast(2 * s), start, low, slot_tags);
                feeder.feed(@intCast(2 * s + 1), start, high, slot_tags);
            }
        }
        kernels_ntt.stream_fence();
    }

    const PairState = struct { last_f: ?E, last_head: [head_max]E };

    /// Whether the `X F` block begins with the words of the one before.
    fn same_head(xf: []const E, before: *const [head_max]E) bool {
        assert(before.len == head_max);
        assert(xf.len >= head_max);
        for (xf[0..head_max], before) |x, y| {
            if (!x.equal(y)) return false;
        }
        return true;
    }
    const Buffers = struct { pa: []E, pb: []E, xf: []E };

    /// Pair `m`'s block `b`: its two folded lanes written out and `X` times the first into
    /// `buffers`, and whether that `X F` block repeats the one before.
    fn pair_block(
        task: *const PairsTask,
        m: u64,
        b: u64,
        buffers: Buffers,
        state: *PairState,
    ) bool {
        const rounds = task.rounds;
        const folded = task.folded;
        const block = buffers.pa.len;
        assert(buffers.pb.len == block);
        assert(buffers.xf.len == block);
        const first = b * block;
        const length = task.pairs.length;
        folded.block(2 * m, first, buffers.pa);
        if (2 * m + 1 < folded.count()) {
            folded.block(2 * m + 1, first, buffers.pb);
        } else {
            @memset(buffers.pb, E.zero);
        }
        const at: usize = @intCast(m * length + first);
        kernels_ntt.stream_copy(@ptrCast(task.pairs.f[at..][0..block]), @ptrCast(buffers.pa));
        kernels_ntt.stream_copy(@ptrCast(task.pairs.g[at..][0..block]), @ptrCast(buffers.pb));
        const outside: FoldedOutside = .{
            .folded = folded,
            .i = 2 * m,
            .first = first,
            .before = state.last_f,
        };
        xmul.mul_x_block(E, buffers.pa, first, outside, buffers.xf);
        // The stack lanes under the pair's `F`, and the words of `X F` a repeat of theirs leaves
        // free.
        const group = @as(u64, 1) << @intCast(rounds.round - 1);
        const head = rounds.round;
        var repeat = state.last_f != null and head <= head_max;
        if (repeat) repeat = same_head(buffers.xf, &state.last_head);
        if (repeat) {
            const stacked_end = @min((2 * m + 1) * group, rounds.n_stack);
            for (2 * m * group..stacked_end) |l| {
                const tag = rounds.terms.lane_repeats(l, b, b + 1);
                if (tag.len == 0 or !tag[0]) repeat = false;
            }
        }
        state.last_f = buffers.pa[block - 1];
        state.last_head = buffers.xf[0..head_max].*;
        return repeat;
    }
};

/// The folded lane's coefficients outside a block: the block before's last, kept, or computed.
const FoldedOutside = struct {
    folded: *const Folded,
    i: u64,
    first: u64,
    before: ?E,

    pub fn at(outside: FoldedOutside, c: u64) E {
        assert(c + 1 >= outside.first or c >= outside.first);
        assert(outside.i < outside.folded.count() + 1);
        if (outside.before) |value| {
            if (c + 1 == outside.first) return value;
        }
        return outside.folded.at(outside.i, c);
    }
};

fn any(values: []const bool) bool {
    assert(values.len > 0);
    assert(values.len <= 128 * constants.stacked_claims_max);
    for (values) |value| {
        if (value) return true;
    }
    return false;
}
