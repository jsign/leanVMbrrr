//! The opening's weight as terms, and the projection of lanes onto them, which level 0's fold
//! rounds run on (`whir_lanes.zig`) so that the weight is never written out over the stack.
//!
//! A claim's weight is a product over the bits of the stack index `y = l * 2^lane_vars + x`, each
//! bit carrying a `Factor`. Splitting `x` into a low part `x_lo` of `low_vars = min(10,
//! lane_vars)` bits and a block index `h` gives
//!
//!     claim:  lambda * L(l) * gamma(h) * pi(x_lo)
//!     ring:   Phi(e(x) * s(l)),   e(x) = e_lo(x_lo) * e_hi(h)
//!
//! `Phi` is F_2-linear, so a ring claim is `sum_w bit_w(e(x)) * Phi(b_w * s(l))` over the
//! coordinate basis `b_w` of E. The weight is then `W(l, x) = sum_t A(l, t) * K_t(x)` over one
//! term per claim and 128 per ring claim, and level 0's rounds take a lane's projections
//! `P(t) = sum_x lane(x) * K_t(x)` in place of the lane.
//!
//! The claims with one `pi` (a `Pattern`) share its dot with each block, a run of blocks equal to
//! the one before shares their dots and ring folds, and a projection computes only the terms its
//! caller marks live.
//!
//! Upstream: `crates/experimental_prover/pcs/src/stack_open/basis.rs`.

const std = @import("std");
const stdx = @import("../../stdx.zig");
const constants = @import("../../constants.zig");
const field = @import("../../field.zig");
const primitives_field = @import("../../primitives/field.zig");
const lanes = @import("../../primitives/lanes.zig");
const bit_fold = @import("../../primitives/bit_fold.zig");
const Pool = @import("../../parallel/pool.zig");
const Arena = @import("../../memory/arena.zig");
const kernels = @import("../../kernels/pcs_field.zig");
const kernels_fold = @import("../../kernels/pcs_fold.zig");
const ring_switch = @import("../ring_switch.zig");
const assert = stdx.assert;
const K = field.K;
const E = field.E;
const BitFold = bit_fold.BitFold;
const RingWeight = ring_switch.RingWeight;
const RingFold = ring_switch.RingFold;
const degree_e = ring_switch.degree_e;

/// The most bits of a block's low part. Upstream: `LOW_VARS`.
pub const low_vars_max = 10;
/// Words of the largest block.
pub const block_words_max = 1 << low_vars_max;
/// The bit rows of a block of words, which a ring folds at once. Upstream: `ROWS`.
pub const rows = 64;
/// The fewest bits of a lane block: one row of bits.
pub const lane_vars_min = 6;
/// Blocks a projection sweeps at a time, one pass per table, so a pattern's table or a ring's
/// fold tables stay in cache across the sweep while its words stay in L2. Upstream: `SWEEP`.
pub const sweep_blocks = 32;
/// The most blocks a lane holds.
const blocks_max = 1 << (constants.whir_message_log_max - lane_vars_min);
/// The tables of a ring's bit fold: one per byte of a row of the largest block's bits.
const ring_tables_max = block_words_max / 8;

comptime {
    assert(rows == bit_fold.block_rows);
    assert(rows == constants.k_bits);
    assert(lane_vars_min == std.math.log2_int(u64, rows));
    assert(block_words_max % rows == 0);
}

/// A point claim on the stack: `eq(low_point, .)` on the aligned slice
/// `[offset, offset + 2^|low_point|)`. Upstream: `StackClaim`.
pub const StackClaim = struct {
    offset: u64,
    low_point: []const E,
};

/// What a weight does to one bit of the stack index: its factor where the bit is 0, and where it
/// is 1.
const Factor = [2]E;

/// `prod_i factors[i](bit i of x)` for every `x`. Upstream: `table`.
fn table(factors: []const Factor, target: []E) void {
    assert(target.len == @as(u64, 1) << @intCast(factors.len));
    target[0] = E.one;
    var length: u64 = 1;
    for (factors) |factor| {
        const low = target[0..@intCast(length)];
        for (target[@intCast(length)..][0..@intCast(length)], low) |*high, *value| {
            high.* = value.multiply(factor[1]);
            value.* = value.multiply(factor[0]);
        }
        length *= 2;
    }
    assert(length == target.len);
}

/// The factors on the low `target.len` bits of the stack index of a claim at `point`, placed at
/// `offset`: `eq(p, bit)` on the point's coordinates, then the offset's bits.
/// Upstream: `point_factors`.
fn point_factors(point: []const E, offset: u64, target: []Factor) void {
    assert(target.len < 64);
    assert(point.len <= constants.stack_log_max);
    for (target, 0..) |*factor, b| {
        if (b < point.len) {
            factor.* = .{ E.one.add(point[b]), point[b] };
        } else if ((offset >> @intCast(b)) & 1 == 1) {
            factor.* = .{ E.zero, E.one };
        } else {
            factor.* = .{ E.one, E.zero };
        }
    }
}

fn factors_equal(a: []const Factor, b: []const Factor) bool {
    assert(a.len <= low_vars_max or a.len < 64);
    assert(a.len == b.len);
    for (a, b) |x, y| {
        if (!x[0].equal(y[0]) or !x[1].equal(y[1])) return false;
    }
    return true;
}

/// A claim's `gamma(h)` over every block, nonzero on `range_start..range_end` only, widened to
/// whole groups of eight.
const ClaimBlocks = struct {
    gamma: []E,
    range_start: u64,
    range_end: u64,
};

/// The claims that share one low factor list, its table `pi`, and the blocks where one of them
/// is nonzero. Its claims are `pattern_claims[claims_first..][0..claims_count]`.
/// Upstream: `Pattern`.
const Pattern = struct {
    factors: [low_vars_max]Factor,
    pi: []E,
    claims_first: u32,
    claims_count: u32,
    active: []bool,
};

/// A ring claim's block structure and where its terms sit. Upstream: `Ring`.
const Ring = struct {
    /// Folds a block's 64 bit rows against `e_lo`: a byte's nibble tables per input byte and
    /// output byte.
    tables: []const kernels_fold.Nibbles,
    /// `e_hi(h)` for every block.
    e_high: []E,
    point: []const E,
    /// Where `e` starts inside a lane block.
    x_offset: u64,
    /// The first of its 128 terms.
    first: u32,
};

/// The sizes of the opening's terms.
pub const Shape = struct {
    log_n: u32,
    lane_vars: u32,
    claims_count: u32,
    patterns_count: u32,
    rings_count: u32,
    /// The stack's committed lanes, whose blocks are tagged as repeats.
    stack_lanes: u32,

    pub fn init(claims: []const StackClaim, options: struct {
        log_n: u32,
        lane_vars: u32,
        rings_count: u32,
        stack_lanes: u32,
    }) Shape {
        assert(options.lane_vars >= lane_vars_min);
        assert(options.lane_vars <= options.log_n);
        const low = @min(options.lane_vars, low_vars_max);
        var patterns: u32 = 0;
        for (claims, 0..) |*claim, c| {
            const known = for (claims[0..c]) |*earlier| {
                if (same_low_factors(claim, earlier, low)) break true;
            } else false;
            if (!known) patterns += 1;
        }
        assert(patterns <= claims.len);
        return .{
            .log_n = options.log_n,
            .lane_vars = options.lane_vars,
            .claims_count = @intCast(claims.len),
            .patterns_count = patterns,
            .rings_count = options.rings_count,
            .stack_lanes = options.stack_lanes,
        };
    }

    pub fn terms_count(shape: *const Shape) u32 {
        assert(shape.claims_count + shape.rings_count <= constants.stacked_claims_max);
        assert(shape.patterns_count <= shape.claims_count);
        return shape.claims_count + degree_e * shape.rings_count;
    }

    pub fn low_vars(shape: *const Shape) u32 {
        assert(shape.lane_vars <= shape.log_n);
        assert(shape.lane_vars >= lane_vars_min);
        return @min(shape.lane_vars, low_vars_max);
    }

    pub fn blocks_count(shape: *const Shape) u64 {
        assert(shape.lane_vars >= shape.low_vars());
        assert(shape.lane_vars <= constants.whir_message_log_max);
        return @as(u64, 1) << @intCast(shape.lane_vars - shape.low_vars());
    }

    /// The rows of `A`: one per lane of the stack.
    pub fn lane_rows(shape: *const Shape) u64 {
        assert(shape.lane_vars <= shape.log_n);
        assert(shape.log_n - shape.lane_vars <= constants.folding_factor_initial);
        return @as(u64, 1) << @intCast(shape.log_n - shape.lane_vars);
    }

    /// Whether the stack's blocks are tagged as repeats: only blocks of the largest size are.
    pub fn tags_repeats(shape: *const Shape) bool {
        assert(shape.low_vars() <= low_vars_max);
        assert(shape.stack_lanes >= 1);
        return shape.low_vars() == low_vars_max;
    }
};

fn same_low_factors(a: *const StackClaim, b: *const StackClaim, low: u32) bool {
    assert(low <= low_vars_max);
    var factors_a: [low_vars_max]Factor = undefined;
    var factors_b: [low_vars_max]Factor = undefined;
    point_factors(a.low_point, a.offset, factors_a[0..low]);
    point_factors(b.low_point, b.offset, factors_b[0..low]);
    const result = factors_equal(factors_a[0..low], factors_b[0..low]);
    // Two claims of one point at offsets that agree on the low bits share their factors.
    if (std.meta.eql(a.*, b.*)) assert(result);
    return result;
}

/// The memory of the terms and of their table `A`, which the caller pushes.
pub const Memory = struct {
    claims: []ClaimBlocks,
    gammas: []E,
    patterns: []Pattern,
    pattern_claims: []u32,
    pis: []E,
    actives: []bool,
    rings: []Ring,
    e_highs: []E,
    tables: []kernels_fold.Nibbles,
    repeats: []bool,
    a: []E,

    pub fn push(arena: *Arena, shape: *const Shape) Memory {
        assert(shape.patterns_count <= shape.claims_count);
        assert(shape.claims_count + shape.rings_count <= constants.stacked_claims_max);
        const blocks = shape.blocks_count();
        const block = @as(u64, 1) << @intCast(shape.low_vars());
        const repeats = if (shape.tags_repeats()) shape.stack_lanes * blocks else 0;
        return .{
            .claims = arena.push(ClaimBlocks, shape.claims_count),
            .gammas = arena.push(E, shape.claims_count * blocks),
            .patterns = arena.push(Pattern, shape.patterns_count),
            .pattern_claims = arena.push(u32, shape.claims_count),
            .pis = arena.push(E, shape.patterns_count * block),
            .actives = arena.push(bool, shape.patterns_count * blocks),
            .rings = arena.push(Ring, shape.rings_count),
            .e_highs = arena.push(E, shape.rings_count * blocks),
            .tables = arena.push(kernels_fold.Nibbles, shape.rings_count * 2 * block),
            .repeats = arena.push(bool, repeats),
            .a = arena.push(E, shape.terms_count() * shape.lane_rows()),
        };
    }

    /// The bytes `push` pushes.
    pub fn bytes(shape: *const Shape) u64 {
        assert(shape.patterns_count <= shape.claims_count);
        assert(shape.stack_lanes >= 1);
        const blocks = shape.blocks_count();
        const block = @as(u64, 1) << @intCast(shape.low_vars());
        const repeats = if (shape.tags_repeats()) shape.stack_lanes * blocks else 0;
        const claims: u64 = shape.claims_count;
        const patterns: u64 = shape.patterns_count;
        const ring_count: u64 = shape.rings_count;
        return arena_bytes(ClaimBlocks, claims) + arena_bytes(E, claims * blocks) +
            arena_bytes(Pattern, patterns) + arena_bytes(u32, claims) +
            arena_bytes(E, patterns * block) + arena_bytes(bool, patterns * blocks) +
            arena_bytes(Ring, ring_count) + arena_bytes(E, ring_count * blocks) +
            arena_bytes(kernels_fold.Nibbles, ring_count * 2 * block) + arena_bytes(bool, repeats) +
            arena_bytes(E, shape.terms_count() * shape.lane_rows());
    }
};

fn arena_bytes(comptime T: type, count: u64) u64 {
    assert(@sizeOf(T) > 0);
    assert(count <= std.math.maxInt(u64) / 64);
    return std.mem.alignForward(u64, count * @sizeOf(T), Arena.alignment_bytes);
}

/// The factored terms of the opening's weight. Upstream: `Terms`.
pub const Terms = struct {
    /// Bits of a lane block, and of a block's low part.
    lane_vars: u32,
    low_vars: u32,
    claims: []ClaimBlocks,
    patterns: []Pattern,
    pattern_claims: []u32,
    rings: []Ring,
    /// Per stack lane and block, whether the block equals the one before it; or empty.
    repeats: []const bool,

    pub fn blocks_count(terms: *const Terms) u64 {
        assert(terms.low_vars <= terms.lane_vars);
        assert(terms.lane_vars <= constants.whir_message_log_max);
        return @as(u64, 1) << @intCast(terms.lane_vars - terms.low_vars);
    }

    pub fn block_words(terms: *const Terms) u64 {
        assert(terms.low_vars >= lane_vars_min);
        assert(terms.low_vars <= low_vars_max);
        return @as(u64, 1) << @intCast(terms.low_vars);
    }

    /// The claims' terms, the first ones; the rings' follow.
    pub fn claims_count(terms: *const Terms) u32 {
        assert(terms.patterns.len <= terms.claims.len);
        assert(terms.claims.len <= constants.stacked_claims_max);
        return @intCast(terms.claims.len);
    }

    pub fn terms_count(terms: *const Terms) u32 {
        assert(terms.patterns.len <= terms.claims.len);
        assert(terms.claims.len + terms.rings.len <= constants.stacked_claims_max);
        return @intCast(terms.claims.len + degree_e * terms.rings.len);
    }

    fn claims_of(terms: *const Terms, pattern: *const Pattern) []const u32 {
        assert(pattern.claims_count > 0);
        assert(pattern.claims_first + pattern.claims_count <= terms.pattern_claims.len);
        return terms.pattern_claims[pattern.claims_first..][0..pattern.claims_count];
    }

    /// The repeat tags of blocks `start..end` of stack lane `lane`, or empty.
    pub fn lane_repeats(terms: *const Terms, lane: u64, start: u64, end: u64) []const bool {
        assert(start <= end);
        if (terms.repeats.len == 0) return &.{};
        const blocks = terms.blocks_count();
        assert(end <= blocks);
        return terms.repeats[@intCast(lane * blocks + start)..@intCast(lane * blocks + end)];
    }

    /// Whether a projection onto the terms `live` marks computes some pattern or ring.
    fn any_live(terms: *const Terms, live: []const bool) bool {
        assert(live.len > 0);
        assert(live.len == terms.terms_count());
        for (live) |t| {
            if (t) return true;
        }
        return false;
    }

    /// The weight over one lane block after level 0's rounds, from the last row `a` of the
    /// table, into `target`:
    /// `W[h * 2^m + x] = sum_claims a[c] * gamma_c(h) * pi_c(x) + sum_rings Phi'(e(x))`, where
    /// `Phi'` weighs the ring's coordinates by its 128 terms of `a`. Upstream: `lift`.
    pub fn lift(terms: *const Terms, pool: *Pool, arena: *Arena, a: []const E, target: []E) void {
        assert(a.len == terms.terms_count());
        assert(target.len == @as(u64, 1) << @intCast(terms.lane_vars));
        const mark = arena.mark();
        defer arena.release(mark);
        const folds = arena.push(LiftRing, terms.rings.len);
        for (folds, terms.rings) |*fold, *ring| {
            const variables: u32 = @intCast(@min(ring.point.len, terms.lane_vars));
            const memory = RingFold.Memory.push(arena, variables);
            fold.fold.init(&memory, a[ring.first..][0..degree_e], ring.point[0..variables]);
            fold.offset = ring.x_offset;
            fold.length = @as(u64, 1) << @intCast(variables);
        }
        var context: Lift = .{ .terms = terms, .a = a, .folds = folds, .target = target };
        pool.for_each_range(terms.blocks_count(), &context, Lift.run);
    }
};

/// What `lift` pushes, and what each ring's fold pushes.
pub fn lift_bytes(lane_vars: u32, rings_count: u64) u64 {
    assert(lane_vars >= lane_vars_min);
    const fold = RingFold.Memory.bytes(lane_vars);
    const result = arena_bytes(LiftRing, rings_count) + rings_count * fold;
    assert(result >= rings_count * fold);
    return result;
}

const LiftRing = struct {
    fold: RingFold,
    offset: u64,
    length: u64,
};

const Lift = struct {
    terms: *const Terms,
    a: []const E,
    folds: []const LiftRing,
    target: []E,

    fn run(lift: *Lift, worker: u32, range: Pool.Range) void {
        assert(worker < Pool.workers_max);
        const block = lift.terms.block_words();
        assert(range.end * block <= lift.target.len);
        for (range.start..range.end) |h| {
            const out = lift.target[h * block ..][0..block];
            @memset(out, E.zero);
            lift_patterns(lift.terms, lift.a, h, out);
            for (lift.folds) |*fold| {
                const low = @max(h * block, fold.offset);
                const high = @min((h + 1) * block, fold.offset + fold.length);
                if (low >= high) continue;
                fold.fold.add_chunk(low - fold.offset, out[low - h * block .. high - h * block]);
            }
        }
    }
};

/// Every pattern's share of block `h` of the lifted weight.
fn lift_patterns(terms: *const Terms, a: []const E, h: u64, out: []E) void {
    assert(h < terms.blocks_count());
    assert(a.len >= terms.claims.len);
    for (terms.patterns) |*pattern| {
        var g = E.zero;
        for (terms.claims_of(pattern)) |c| {
            const claim = &terms.claims[c];
            if (claim.range_start <= h and h < claim.range_end) {
                g = g.add(a[c].multiply(claim.gamma[@intCast(h)]));
            }
        }
        if (g.equal(E.zero)) continue;
        var group: u64 = 0;
        while (group < out.len) : (group += lanes.width) {
            const pi = lanes.E8.load(pattern.pi[@intCast(group)..][0..lanes.width]);
            const slots = out[@intCast(group)..][0..lanes.width];
            const sum = lanes.E8.load(slots).add(&pi.multiply(&lanes.E8.splat(g)));
            sum.store(out[@intCast(group)..][0..lanes.width]);
        }
    }
}

/// The sizes of one projection: its task's range of blocks, and the patterns and rings it may
/// compute.
pub const ProjectionShape = struct { per: u64, patterns: u64, rings: u64, terms: u64 };

/// Blocks `start..end` of what one `feed` is given, and their repeat tags.
const Sweep = struct { start: u64, end: u64, repeats: []const bool };

/// One slot's projection over a range of blocks, fed the blocks in order: each pattern's dot with
/// every block of the range, and each ring's folds weighted by the runs' `e_hi` mass. A run of
/// equal blocks shares its dots and its folds. Upstream: `Projection`.
pub const Projection = struct {
    terms: *const Terms,
    start: u64,
    end: u64,
    /// The patterns and rings this slot computes.
    patterns: []u32,
    patterns_count: u32,
    rings: []u32,
    rings_count: u32,
    q: []E,
    dots: []E,
    dots_valid: []bool,
    folds: [][rows]E,
    folds_valid: []bool,
    masses: []E,
    sigmas: [][rows]E,
    /// The bit rows of the block last folded, as byte columns.
    columns: []bit_fold.Column,

    /// The words of one projection's scratch.
    pub fn scratch_bytes(shape: ProjectionShape) u64 {
        assert(shape.per >= 1);
        assert(shape.patterns <= shape.terms);
        return arena_bytes(u32, shape.patterns) + arena_bytes(u32, shape.rings) +
            arena_bytes(E, shape.patterns * shape.per) + arena_bytes(E, shape.patterns) +
            arena_bytes(bool, shape.patterns) + arena_bytes([rows]E, shape.rings) +
            arena_bytes(bool, shape.rings) + arena_bytes(E, shape.rings) +
            arena_bytes([rows]E, shape.rings) + arena_bytes(bit_fold.Column, ring_tables_max);
    }

    pub fn push(arena: *Arena, shape: ProjectionShape) Projection {
        assert(shape.patterns <= shape.terms);
        assert(shape.per >= 1);
        return .{
            .terms = undefined,
            .start = 0,
            .end = 0,
            .patterns = arena.push(u32, shape.patterns),
            .patterns_count = 0,
            .rings = arena.push(u32, shape.rings),
            .rings_count = 0,
            .q = arena.push(E, shape.patterns * shape.per),
            .dots = arena.push(E, shape.patterns),
            .dots_valid = arena.push(bool, shape.patterns),
            .folds = arena.push([rows]E, shape.rings),
            .folds_valid = arena.push(bool, shape.rings),
            .masses = arena.push(E, shape.rings),
            .sigmas = arena.push([rows]E, shape.rings),
            .columns = arena.push(bit_fold.Column, ring_tables_max),
        };
    }

    /// Begin a projection onto the terms `live` marks over blocks `start..end`.
    pub fn begin(
        projection: *Projection,
        terms: *const Terms,
        live: []const bool,
        range: Pool.Range,
    ) void {
        assert(range.start < range.end);
        assert((range.end - range.start) * projection.patterns.len <= projection.q.len);
        projection.terms = terms;
        projection.start = range.start;
        projection.end = range.end;
        projection.patterns_count = 0;
        for (terms.patterns, 0..) |*pattern, p| {
            const live_claim = for (terms.claims_of(pattern)) |c| {
                if (live[c]) break true;
            } else false;
            if (!live_claim) continue;
            projection.patterns[projection.patterns_count] = @intCast(p);
            projection.dots_valid[projection.patterns_count] = false;
            projection.patterns_count += 1;
        }
        projection.rings_count = 0;
        for (terms.rings, 0..) |*ring, r| {
            const ring_live = live[ring.first..][0..degree_e];
            if (std.mem.indexOfScalar(bool, ring_live, true) == null) continue;
            const slot = projection.rings_count;
            projection.rings[slot] = @intCast(r);
            projection.folds_valid[slot] = false;
            projection.masses[slot] = E.zero;
            @memset(&projection.sigmas[slot], E.zero);
            projection.rings_count += 1;
        }
    }

    /// Feeds `words`, whole blocks from block `start` of the lane on, with their repeat tags: a
    /// tag says a block equals the one fed before it. Upstream: `feed` and `sweep`.
    pub fn feed(
        projection: *Projection,
        start: u64,
        words: []const u64,
        repeats: []const bool,
    ) void {
        const terms = projection.terms;
        const block = terms.block_words();
        const count = words.len / block;
        assert(words.len == count * block);
        assert(projection.start <= start);
        assert(start + count <= projection.end);
        var first: u64 = 0;
        while (first < count) : (first += sweep_blocks) {
            const end = @min(first + sweep_blocks, count);
            const sweep: Sweep = .{ .start = first, .end = end, .repeats = repeats };
            projection.sweep_patterns(start, words, sweep);
            projection.sweep_rings(start, words, sweep);
        }
    }

    fn sweep_patterns(projection: *Projection, start: u64, words: []const u64, sweep: Sweep) void {
        assert(sweep.start < sweep.end);
        const repeats = sweep.repeats;
        const terms = projection.terms;
        const block = terms.block_words();
        const length = projection.end - projection.start;
        assert(sweep.end * block <= words.len);
        for (projection.patterns[0..projection.patterns_count], 0..) |p, slot| {
            const pattern = &terms.patterns[p];
            for (sweep.start..sweep.end) |h| {
                if (h >= repeats.len or !repeats[@intCast(h)]) projection.dots_valid[slot] = false;
                if (!pattern.active[@intCast(start + h)]) continue;
                if (!projection.dots_valid[slot]) {
                    const at: usize = @intCast(h * block);
                    const block_words_ = words[at..][0..@intCast(block)];
                    projection.dots[slot] = kernels.dot_k(pattern.pi, block_words_);
                    projection.dots_valid[slot] = true;
                }
                const index = slot * length + start + h - projection.start;
                projection.q[@intCast(index)] = projection.dots[slot];
            }
        }
    }

    fn sweep_rings(projection: *Projection, start: u64, words: []const u64, sweep: Sweep) void {
        assert(sweep.start < sweep.end);
        assert(sweep.end * projection.terms.block_words() <= words.len);
        const repeats = sweep.repeats;
        const terms = projection.terms;
        const block = terms.block_words();
        if (projection.rings_count == 0) return;
        for (sweep.start..sweep.end) |h| {
            if (h >= repeats.len or !repeats[@intCast(h)]) projection.flush();
            var transposed = false;
            for (projection.rings[0..projection.rings_count], 0..) |r, slot| {
                const ring = &terms.rings[r];
                const e_high = ring.e_high[@intCast(start + h)];
                if (e_high.equal(E.zero)) continue;
                projection.masses[slot] = projection.masses[slot].add(e_high);
                if (projection.folds_valid[slot]) continue;
                const columns = projection.columns[0..@intCast(block / 8)];
                if (!transposed) {
                    transpose_block(words[@intCast(h * block)..][0..@intCast(block)], columns);
                    transposed = true;
                }
                kernels_fold.fold_columns(ring.tables, columns, &projection.folds[slot]);
                projection.folds_valid[slot] = true;
            }
        }
    }

    /// Adds each ring's pending fold of an ended run of equal blocks into its sum, weighted by
    /// the run's mass. Upstream: `flush`.
    fn flush(projection: *Projection) void {
        assert(projection.masses.len == projection.rings.len);
        assert(projection.rings_count <= projection.rings.len);
        for (0..projection.rings_count) |slot| {
            if (projection.folds_valid[slot]) {
                const mass = projection.masses[slot];
                for (&projection.sigmas[slot], projection.folds[slot]) |*sum, value| {
                    sum.* = sum.add(value.multiply(mass));
                }
                projection.folds_valid[slot] = false;
            }
            projection.masses[slot] = E.zero;
        }
    }

    /// Adds the projection to `row`. Upstream: `finish`.
    pub fn finish(projection: *Projection, row: []E) void {
        assert(projection.start < projection.end);
        const terms = projection.terms;
        assert(row.len == terms.terms_count());
        projection.flush();
        const length = projection.end - projection.start;
        // `P(c) = sum_h gamma_c(h) * Q(h)` over the claim's blocks, `Q(h)` its pattern's dot.
        for (projection.patterns[0..projection.patterns_count], 0..) |p, slot| {
            const q = projection.q[@intCast(slot * length)..][0..@intCast(length)];
            for (terms.claims_of(&terms.patterns[p])) |c| {
                const claim = &terms.claims[c];
                const start = @max(claim.range_start, projection.start);
                const end = @min(claim.range_end, projection.end);
                if (start >= end) continue;
                const gamma = claim.gamma[@intCast(start)..@intCast(end)];
                const from = start - projection.start;
                const dots = q[@intCast(from)..@intCast(end - projection.start)];
                row[c] = row[c].add(kernels.dot(gamma, dots));
            }
        }
        // A ring's 128 terms are the transpose of its 64 bit slices.
        for (projection.rings[0..projection.rings_count], 0..) |r, slot| {
            const ring = &terms.rings[r];
            const columns = ring_switch.transpose_s_hat(&projection.sigmas[slot]);
            for (row[ring.first..][0..degree_e], columns) |*term, k| term.* = term.add(E.from_k(k));
        }
    }
};

/// What a projection runs on.
pub const Resources = struct { pool: *Pool, arena: *Arena };

/// How many lanes a projection takes, and the rows of terms each one gets.
pub const Rows = struct { lanes: u64, slots: u32 };

/// Blocks per task of a projection of `lanes` lanes: enough tasks to balance the pool, each at
/// least one sweep of blocks where the lane allows.
pub fn blocks_per_task(blocks: u64, lanes_count: u64, worker_count: u32) u64 {
    assert(blocks >= 1);
    assert(worker_count >= 1);
    const want = stdx.div_ceil(8 * @as(u64, worker_count), @max(lanes_count, 1));
    const result = @max(blocks >> @intCast(stdx.log2_ceil(want)), @min(sweep_blocks, blocks));
    assert(result >= 1);
    return result;
}

/// What `project_rows` pushes: each task's rows and each worker's projections.
pub fn project_bytes(shape: *const Shape, rows_shape: Rows, worker_count: u32) u64 {
    assert(worker_count >= 1);
    assert(rows_shape.slots <= slots_max);
    const blocks = shape.blocks_count();
    const per = blocks_per_task(blocks, rows_shape.lanes, worker_count);
    const tasks = rows_shape.lanes * stdx.div_ceil(blocks, per);
    const slots = tasks * rows_shape.slots;
    const projection = Projection.scratch_bytes(.{
        .per = per,
        .patterns = shape.patterns_count,
        .rings = shape.rings_count,
        .terms = shape.terms_count(),
    });
    return arena_bytes(E, slots * shape.terms_count()) + arena_bytes(bool, slots) +
        arena_bytes(Projection, worker_count * rows_shape.slots) +
        worker_count * rows_shape.slots * projection;
}

/// Feeds one task's words to the projections of its slots, begun as a slot is first fed.
pub const Feeder = struct {
    terms: *const Terms,
    projections: []Projection,
    lives: [][]const bool,
    begun: []bool,
    range: Pool.Range,

    /// Feeds `words`, whole blocks from block `start` of the lane on, to slot `slot`.
    pub fn feed(
        feeder: *Feeder,
        slot: u32,
        start: u64,
        words: []const u64,
        repeats: []const bool,
    ) void {
        assert(slot < feeder.projections.len);
        assert(start >= feeder.range.start);
        const live = feeder.lives[slot];
        if (!feeder.terms.any_live(live)) return;
        if (!feeder.begun[slot]) {
            feeder.projections[slot].begin(feeder.terms, live, feeder.range);
            feeder.begun[slot] = true;
        }
        feeder.projections[slot].feed(start, words, repeats);
    }
};

/// The projections of `rows_shape.lanes` lanes, `rows_shape.slots` rows of terms each, into
/// `target`, a row per lane and slot. A task takes a range of one lane's blocks:
/// `task.run(worker, lane, blocks, feeder)` feeds each slot's words in order of blocks, and
/// `task.live(lane, slot)` marks the terms a slot projects. Upstream: `project_rows`.
pub fn project_rows(
    terms: *const Terms,
    resources: Resources,
    task: anytype,
    rows_shape: Rows,
    target: []E,
) void {
    assert(rows_shape.slots <= slots_max);
    assert(rows_shape.lanes >= 1);
    const n_terms = terms.terms_count();
    assert(target.len == rows_shape.lanes * rows_shape.slots * n_terms);
    const arena = resources.arena;
    const mark = arena.mark();
    defer arena.release(mark);
    const blocks = terms.blocks_count();
    const workers = resources.pool.worker_count;
    const per = blocks_per_task(blocks, rows_shape.lanes, workers);
    const ranges = stdx.div_ceil(blocks, per);
    const tasks = rows_shape.lanes * ranges;
    const Context = Project(@TypeOf(task));
    var context: Context = .{
        .terms = terms,
        .task = task,
        .per = per,
        .ranges = ranges,
        .slots = rows_shape.slots,
        .parts = arena.push(E, tasks * rows_shape.slots * n_terms),
        .projected = arena.push(bool, tasks * rows_shape.slots),
        .projections = arena.push(Projection, workers * rows_shape.slots),
    };
    const projection_shape: ProjectionShape = .{
        .per = per,
        .patterns = terms.patterns.len,
        .rings = terms.rings.len,
        .terms = n_terms,
    };
    for (context.projections) |*projection| projection.* = Projection.push(arena, projection_shape);
    resources.pool.for_each_range(tasks, &context, Context.run);
    @memset(target, E.zero);
    for (0..tasks) |t| {
        for (0..rows_shape.slots) |slot| {
            const index = t * rows_shape.slots + slot;
            if (!context.projected[index]) continue;
            const at = ((t / ranges) * rows_shape.slots + slot) * n_terms;
            const part = context.parts[@intCast(index * n_terms)..][0..n_terms];
            for (target[@intCast(at)..][0..n_terms], part) |*sum, value| sum.* = sum.add(value);
        }
    }
}

/// The slots a projection takes at most.
const slots_max = 8;

fn Project(comptime Task: type) type {
    return struct {
        terms: *const Terms,
        task: Task,
        per: u64,
        ranges: u64,
        slots: u32,
        parts: []E,
        projected: []bool,
        projections: []Projection,

        fn run(context: *@This(), worker: u32, range: Pool.Range) void {
            const slots = context.slots;
            assert(slots <= slots_max);
            assert(range.end * slots <= context.projected.len);
            const n_terms = context.terms.terms_count();
            const blocks = context.terms.blocks_count();
            for (range.start..range.end) |t| {
                const lane = t / context.ranges;
                const start = (t % context.ranges) * context.per;
                const end = @min(start + context.per, blocks);
                const span: Pool.Range = .{ .start = start, .end = end };
                var lives: [slots_max][]const bool = undefined;
                var begun: [slots_max]bool = @splat(false);
                for (lives[0..slots], 0..) |*live, slot| {
                    live.* = context.task.live(lane, @intCast(slot));
                }
                var feeder: Feeder = .{
                    .terms = context.terms,
                    .projections = context.projections[worker * slots ..][0..slots],
                    .lives = lives[0..slots],
                    .begun = begun[0..slots],
                    .range = span,
                };
                context.task.run(worker, lane, span, &feeder);
                for (0..slots) |slot| {
                    const index = t * slots + slot;
                    context.projected[index] = begun[slot];
                    if (!begun[slot]) continue;
                    const row = context.parts[@intCast(index * n_terms)..][0..n_terms];
                    @memset(row, E.zero);
                    feeder.projections[slot].finish(row);
                }
            }
        }
    };
}

/// The bit rows of a block of words as byte columns: byte `n` of column `j` holds bit `n` of words
/// `8j..8j + 8`.
fn transpose_block(words: []const u64, columns: []bit_fold.Column) void {
    assert(words.len == 8 * columns.len);
    assert(columns.len > 0);
    for (columns, 0..) |*column, j| {
        var group: lanes.Words = undefined;
        @memcpy(&group, words[8 * j ..][0..8]);
        column.* = std.mem.toBytes(lanes.transpose_bits(&group));
    }
}

/// What the opening batches: its point claims with their weights `lambdas`, and its ring claims,
/// which lie at `ring_offset`, over the committed `stack`.
pub const Claims = struct {
    log_n: u32,
    lane_vars: u32,
    stack: []const K,
    claims: []const StackClaim,
    lambdas: []const E,
    ring_offset: u64,
    rings: []const RingWeight,
};

/// The opening's weight as terms, into `target`, and its table `A` in `memory.a`: a row of
/// `terms_count` for each of the `2^(log_n - lane_vars)` lanes.
///
/// `lane_vars` must be at least 6, and every claim must lie inside `2^log_n` words.
/// Upstream: `initial_basis`.
pub fn initial_basis(
    pool: *Pool,
    target: *Terms,
    memory: *const Memory,
    claims: *const Claims,
) void {
    assert(claims.claims.len == claims.lambdas.len);
    assert(claims.lane_vars >= lane_vars_min);
    assert(memory.claims.len == claims.claims.len);
    assert(memory.rings.len == claims.rings.len);
    target.* = .{
        .lane_vars = claims.lane_vars,
        .low_vars = @min(claims.lane_vars, low_vars_max),
        .claims = memory.claims,
        .patterns = memory.patterns,
        .pattern_claims = memory.pattern_claims,
        .rings = memory.rings,
        .repeats = memory.repeats,
    };
    var gammas: Gammas = .{ .claims = claims, .memory = memory, .low_vars = target.low_vars };
    pool.for_each_range(claims.claims.len, &gammas, Gammas.run);
    group_patterns(target, memory, claims);
    for (memory.rings, claims.rings, 0..) |*ring, *weight, i| {
        const which: RingPlace = .{
            .weight = weight,
            .index = @intCast(i),
            .low_vars = target.low_vars,
        };
        init_ring(ring, memory, claims, which);
    }
    fill_lanes(target, memory.a, claims);
    if (memory.repeats.len > 0) {
        var repeats: Repeats = .{
            .stack = @ptrCast(claims.stack),
            .terms = target,
            .target = memory.repeats,
        };
        pool.for_each_range(memory.repeats.len, &repeats, Repeats.run);
    }
}

/// For each block of each stack lane, whether it equals the block before it in the lane.
/// Upstream: `equal_blocks`, per lane.
const Repeats = struct {
    stack: []const u64,
    terms: *const Terms,
    target: []bool,

    fn run(repeats: *Repeats, worker: u32, range: Pool.Range) void {
        assert(worker < Pool.workers_max);
        const block = repeats.terms.block_words();
        const blocks = repeats.terms.blocks_count();
        assert(range.end * block <= repeats.stack.len);
        for (range.start..range.end) |i| {
            if (i % blocks == 0) {
                repeats.target[i] = false;
                continue;
            }
            const words = repeats.stack[@intCast(i * block)..][0..@intCast(block)];
            const before = repeats.stack[@intCast((i - 1) * block)..][0..@intCast(block)];
            repeats.target[i] = std.mem.eql(u64, words, before);
        }
    }
};

const Gammas = struct {
    claims: *const Claims,
    memory: *const Memory,
    low_vars: u32,

    fn run(gammas: *Gammas, worker: u32, range: Pool.Range) void {
        assert(worker < Pool.workers_max);
        assert(range.end <= gammas.memory.claims.len);
        const lane_vars = gammas.claims.lane_vars;
        const low = gammas.low_vars;
        const blocks = @as(u64, 1) << @intCast(lane_vars - low);
        for (range.start..range.end) |c| {
            const claim = &gammas.claims.claims[c];
            var factors: [constants.stack_log_max]Factor = undefined;
            point_factors(claim.low_point, claim.offset, factors[0..lane_vars]);
            const gamma = gammas.memory.gammas[c * blocks ..][0..blocks];
            table(factors[low..lane_vars], gamma);
            var first: u64 = 0;
            while (first < blocks and gamma[first].equal(E.zero)) first += 1;
            var end: u64 = blocks;
            while (end > 0 and gamma[end - 1].equal(E.zero)) end -= 1;
            const widened = @min(std.mem.alignForward(u64, end, 8), blocks);
            const range_end = if (first < end) widened else 0;
            gammas.memory.claims[c] = .{
                .gamma = gamma,
                .range_start = if (first < end) first / 8 * 8 else 0,
                .range_end = range_end,
            };
        }
    }
};

/// The claims grouped by their low factors, patterns in the order of their first claim.
fn group_patterns(target: *Terms, memory: *const Memory, claims: *const Claims) void {
    const blocks = target.blocks_count();
    const low = target.low_vars;
    const block = target.block_words();
    var count: u32 = 0;
    for (claims.claims) |*claim| {
        var factors: [low_vars_max]Factor = undefined;
        point_factors(claim.low_point, claim.offset, factors[0..low]);
        const pattern = for (target.patterns[0..count]) |*known| {
            if (factors_equal(known.factors[0..low], factors[0..low])) break known;
        } else new: {
            const pattern = &target.patterns[count];
            pattern.factors = factors;
            pattern.pi = memory.pis[count * block ..][0..@intCast(block)];
            table(factors[0..low], pattern.pi);
            pattern.claims_count = 0;
            pattern.active = memory.actives[count * blocks ..][0..@intCast(blocks)];
            count += 1;
            break :new pattern;
        };
        pattern.claims_count += 1;
    }
    assert(count == target.patterns.len);
    var first: u32 = 0;
    for (target.patterns) |*pattern| {
        pattern.claims_first = first;
        first += pattern.claims_count;
        pattern.claims_count = 0;
        @memset(pattern.active, false);
    }
    assert(first == claims.claims.len);
    for (claims.claims, 0..) |*claim, c| {
        var factors: [low_vars_max]Factor = undefined;
        point_factors(claim.low_point, claim.offset, factors[0..low]);
        for (target.patterns) |*pattern| {
            if (!factors_equal(pattern.factors[0..low], factors[0..low])) continue;
            target.pattern_claims[pattern.claims_first + pattern.claims_count] = @intCast(c);
            pattern.claims_count += 1;
            for (target.claims[c].gamma, pattern.active) |gamma, *active| {
                if (!gamma.equal(E.zero)) active.* = true;
            }
            break;
        }
    }
}

const RingPlace = struct { weight: *const RingWeight, index: u32, low_vars: u32 };

fn init_ring(
    ring: *Ring,
    memory: *const Memory,
    claims: *const Claims,
    which: RingPlace,
) void {
    const lane_vars = claims.lane_vars;
    const low = which.low_vars;
    const blocks = @as(u64, 1) << @intCast(lane_vars - low);
    const block = @as(u64, 1) << @intCast(low);
    assert(which.index < memory.rings.len);
    assert(which.weight.point.len <= claims.log_n);
    var factors: [constants.stack_log_max]Factor = undefined;
    point_factors(which.weight.point, claims.ring_offset, factors[0..claims.log_n]);
    var weights: [block_words_max]E = undefined;
    table(factors[0..low], weights[0..@intCast(block)]);
    const tables = memory.tables[which.index * 2 * block ..][0..@intCast(2 * block)];
    kernels_fold.nibble_tables(weights[0..@intCast(block)], tables);
    ring.tables = tables;
    ring.e_high = memory.e_highs[which.index * blocks ..][0..@intCast(blocks)];
    table(factors[low..lane_vars], ring.e_high);
    ring.point = which.weight.point;
    ring.x_offset = claims.ring_offset & ((@as(u64, 1) << @intCast(lane_vars)) - 1);
    ring.first = @intCast(claims.claims.len + degree_e * which.index);
}

/// `A(l, c) = lambda_c L_c(l)`, and a ring's `A(l, w) = Phi(b_w s(l))`.
fn fill_lanes(terms: *const Terms, a: []E, claims: *const Claims) void {
    const terms_count = terms.terms_count();
    const lane_bits = claims.log_n - claims.lane_vars;
    const lane_count = @as(u64, 1) << @intCast(lane_bits);
    assert(a.len == terms_count * lane_count);
    assert(lane_bits <= constants.folding_factor_initial);
    @memset(a, E.zero);
    var factors: [constants.stack_log_max]Factor = undefined;
    var lane_table: [1 << constants.folding_factor_initial]E = undefined;
    for (claims.claims, claims.lambdas, 0..) |*claim, lambda, c| {
        point_factors(claim.low_point, claim.offset, factors[0..claims.log_n]);
        table(factors[claims.lane_vars..claims.log_n], lane_table[0..@intCast(lane_count)]);
        for (lane_table[0..@intCast(lane_count)], 0..) |value, l| {
            a[l * terms_count + c] = lambda.multiply(value);
        }
    }
    for (terms.rings, claims.rings) |*ring, *weight| {
        point_factors(weight.point, claims.ring_offset, factors[0..claims.log_n]);
        table(factors[claims.lane_vars..claims.log_n], lane_table[0..@intCast(lane_count)]);
        for (lane_table[0..@intCast(lane_count)], 0..) |value, l| {
            if (value.equal(E.zero)) continue;
            const row = a[l * terms_count + ring.first ..][0..degree_e];
            for (row, 0..) |*term, w| {
                const basis = primitives_field.from_u128(@as(u128, 1) << @intCast(w));
                term.* = weight.apply(basis.multiply(value));
            }
        }
    }
}
