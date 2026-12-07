//! WHIR opening.
//!
//! Upstream: `crates/verifier/src/whir.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const merkle = @import("merkle.zig");
const multilinear = @import("multilinear.zig");
const transcript_file = @import("transcript.zig");
const verifier = @import("verifier.zig");
const assert = stdx.assert;
const E = field.E;
const K = field.K;
const Digest = keccak.Digest;
const Transcript = transcript_file.Transcript;
const sumcheck = transcript_file.sumcheck;
const Error = verifier.Error;

const levels_max = constants.whir_levels_max;
const queries_max = constants.queries_max;
const stack_log_max = constants.stack_log_max;
const stack_log_min = constants.stack_log_min;
const message_log_max = constants.whir_message_log_max;
const folding_factor_initial = constants.folding_factor_initial;

const rates_count = constants.log_inv_rate_max - constants.log_inv_rate_min + 1;
const sizes_count = stack_log_max - stack_log_min + 1;

/// The query counts of each level, per rate, per stack size in the window. They tabulate the
/// prover's query search rather than repeat it, which would make float identity across languages
/// part of the protocol. Upstream: WHIR_QUERIES.
const whir_queries_table = [rates_count][sizes_count][]const u32{
    .{
        &.{ 230, 60, 42 },
        &.{ 225, 58, 38 },
        &.{ 222, 57, 35 },
        &.{ 220, 56, 34 },
        &.{ 219, 55, 33, 27 },
        &.{ 218, 55, 32, 25 },
        &.{ 218, 55, 32, 24 },
        &.{ 218, 55, 32, 23 },
        &.{ 218, 55, 32, 23, 20 },
        &.{ 218, 55, 32, 23, 19 },
        &.{ 218, 55, 32, 23, 18 },
        &.{ 218, 55, 32, 23, 18 },
        &.{ 218, 55, 32, 23, 18, 16 },
        &.{ 218, 55, 32, 23, 18, 15 },
        &.{ 218, 55, 32, 23, 18, 15 },
    },
    .{
        &.{ 112, 47, 35 },
        &.{ 111, 46, 32 },
        &.{ 110, 45, 31 },
        &.{ 110, 45, 29 },
        &.{ 109, 44, 29, 24 },
        &.{ 109, 44, 28, 23 },
        &.{ 109, 44, 28, 22 },
        &.{ 109, 44, 28, 21 },
        &.{ 109, 44, 28, 21, 18 },
        &.{ 109, 44, 28, 21, 17 },
        &.{ 109, 44, 28, 21, 17 },
        &.{ 109, 44, 28, 21, 17 },
        &.{ 109, 44, 28, 21, 17, 15 },
        &.{ 109, 44, 28, 21, 17, 15 },
        &.{ 109, 44, 28, 21, 17, 15 },
    },
    .{
        &.{ 74, 39, 30 },
        &.{ 74, 38, 28 },
        &.{ 73, 37, 27 },
        &.{ 73, 37, 26 },
        &.{ 73, 37, 25, 22 },
        &.{ 73, 37, 25, 20 },
        &.{ 73, 37, 25, 20 },
        &.{ 73, 37, 25, 19 },
        &.{ 73, 37, 25, 19, 17 },
        &.{ 73, 37, 25, 19, 16 },
        &.{ 73, 37, 25, 19, 16 },
        &.{ 73, 37, 25, 19, 16 },
        &.{ 73, 37, 25, 19, 16, 15 },
        &.{ 73, 37, 25, 19, 16, 14 },
        &.{ 73, 37, 25, 19, 16, 15 },
    },
    .{
        &.{ 56, 33, 27 },
        &.{ 55, 32, 25 },
        &.{ 55, 32, 24 },
        &.{ 55, 32, 23 },
        &.{ 55, 32, 23, 20 },
        &.{ 55, 32, 23, 19 },
        &.{ 55, 32, 23, 18 },
        &.{ 55, 32, 23, 18 },
        &.{ 55, 32, 23, 18, 16 },
        &.{ 55, 32, 23, 18, 15 },
        &.{ 55, 32, 23, 18, 15 },
        &.{ 55, 32, 23, 18, 15 },
        &.{ 55, 32, 23, 18, 15, 14 },
        &.{ 55, 32, 23, 18, 16, 14 },
        &.{ 55, 32, 23, 18, 16, 14 },
    },
};

/// A stacked size and a rate, as logs.
pub const Shape = struct { log_n: u64, log_inv_rate: u64 };

pub const WhirConfig = struct {
    log_inv_rates: [levels_max]u32,
    folds: [levels_max]u32,
    levels: u32,
    queries: []const u32,
};

/// The tabulated query counts at stacked size `log_n` and rate, null outside the admitted
/// shapes.
pub fn whir_queries(shape: Shape) ?[]const u32 {
    if (shape.log_inv_rate < constants.log_inv_rate_min) return null;
    if (shape.log_inv_rate > constants.log_inv_rate_max) return null;
    if (shape.log_n < stack_log_min) return null;
    if (shape.log_n > stack_log_max) return null;
    const row = &whir_queries_table[shape.log_inv_rate - constants.log_inv_rate_min];
    const queries = row[shape.log_n - stack_log_min];
    assert(queries.len >= 1);
    assert(queries.len <= levels_max);
    return queries;
}

/// The opening shape at this size and rate: the ladder geometry, then the tabulated query
/// counts.
pub fn derive_config(shape: Shape) Error!WhirConfig {
    const queries = whir_queries(shape) orelse return error.WhirShape;
    assert(shape.log_n > folding_factor_initial + constants.residual_log_max);
    var config: WhirConfig = .{
        .log_inv_rates = @splat(0),
        .folds = @splat(0),
        .levels = 1,
        .queries = queries,
    };
    config.folds[0] = folding_factor_initial;
    config.log_inv_rates[0] = @intCast(shape.log_inv_rate);
    var remaining: u32 = @as(u32, @intCast(shape.log_n)) - folding_factor_initial;
    for (1..levels_max) |level| {
        if (remaining <= constants.residual_log_max) break;
        const reduction: u32 = if (level == 1)
            constants.rs_domain_reduction_factor_initial
        else
            constants.rs_domain_reduction_factor_subsequent;
        config.log_inv_rates[level] = config.log_inv_rates[level - 1] + config.folds[level - 1] -
            reduction;
        const fold = @min(constants.folding_factor_subsequent, remaining);
        remaining -= fold;
        config.folds[level] = fold;
        config.levels += 1;
    }
    // The window of stacked sizes keeps the ladder within `levels_max`.
    assert(remaining <= constants.residual_log_max);
    if (queries.len != config.levels) return error.QueryCountLadder;
    return config;
}

comptime {
    // Every shape in the window has a ladder, its query counts are tabulated for it, and its
    // proofs fit the wire format: the Merkle phases, their queries, leaf widths and tree
    // heights.
    @setEvalBranchQuota(100_000);
    for (constants.log_inv_rate_min..constants.log_inv_rate_max + 1) |log_inv_rate| {
        for (stack_log_min..stack_log_max + 1) |log_n| {
            const shape: Shape = .{ .log_n = log_n, .log_inv_rate = log_inv_rate };
            const config = derive_config(shape) catch unreachable;
            assert(config.levels <= constants.phases_max);
            var message_log: u32 = log_n;
            for (0..config.levels) |level| {
                message_log -= config.folds[level];
                const lanes = @as(u32, 1) << config.folds[level];
                const leaf_words = if (level == 0) lanes else 2 * lanes;
                assert(config.queries[level] <= queries_max);
                assert(message_log + config.log_inv_rates[level] <= constants.height_max);
                assert(leaf_words <= constants.leaf_words_max);
                assert(config.folds[level] <= folding_factor_initial);
            }
            assert(message_log <= constants.residual_log_max);
            // The final level's folded lane reads its novel basis off the points `What_i`, a
            // doubling each: its `2^mu + k` coefficients need `k <= 2^mu`.
            assert(config.folds[config.levels - 1] <= @as(u32, 1) << message_log);
        }
    }
}

/// The scalars an opening of a stack of `2^log_n` words reads, at any rate: per level its fold
/// rounds, four scalars and a grind each; below the final level the next root, the folded lane's
/// high part, the OOD sample and the query grind; at the final level the whole folded lane, the
/// query grind and the sumcheck over its low part.
pub fn stream_scalars(log_n: u32) u32 {
    const grind_scalars = transcript_file.grind_scalars;
    const shape: Shape = .{ .log_n = log_n, .log_inv_rate = constants.log_inv_rate_min };
    // The caller's size is in the window.
    const config = derive_config(shape) catch unreachable;
    var scalars: u32 = 0;
    var message_log = log_n;
    for (config.folds[0..config.levels], 0..) |fold_count, level| {
        message_log -= fold_count;
        scalars += fold_count * (4 + grind_scalars(constants.fold_grinding_bits));
        scalars += grind_scalars(constants.query_grinding_bits);
        if (level == config.levels - 1) {
            scalars += (@as(u32, 1) << @intCast(message_log)) + fold_count;
            scalars += transcript_file.sumcheck_scalars(.{
                .rounds = message_log,
                .count = 3,
                .eq_factor = false,
            });
        } else {
            scalars += 2 + fold_count + grind_scalars(constants.ood_grinding_bits) + 1;
        }
    }
    assert(message_log <= constants.residual_log_max);
    assert(scalars >= 5 * log_n);
    return scalars;
}

/// Regroup a level's leaf words into the E values they encode, two per lane.
fn ext_row(words: []const K, target: []E) void {
    assert(words.len == 2 * target.len);
    for (target, 0..) |*value, lane| {
        value.* = .{ .c0 = words[2 * lane].word, .c1 = words[2 * lane + 1].word };
    }
}

fn sample_queries(transcript: *Transcript, block_length: u64, target: []u64) Error!void {
    const depth = try multilinear.log2_strict(block_length);
    // A level's tree has leaves to open.
    assert(depth >= 1);
    assert(target.len <= queries_max);
    const per_word = 128 / depth;
    var count: u64 = 0;
    for (0..target.len) |_| {
        if (count == target.len) break;
        const sample = transcript.sample();
        const word = @as(u128, sample.c0) | @as(u128, sample.c1) << 64;
        for (0..@min(per_word, target.len - count)) |chunk| {
            const shifted: u64 = @truncate(word >> @intCast(chunk * depth));
            target[count] = shifted & (block_length - 1);
            count += 1;
        }
    }
    assert(count == target.len);
}

/// The most variables a subspace polynomial is asked for: the subspaces are spanned by powers of
/// x in K.
pub const subspace_log_max = 63;
const subspace_roots_max = subspace_log_max + 1;

/// The subspace polynomials' normalizers, `target.len - 1` of them after the first. The
/// subspaces are spanned by powers of x, so every one lies in K.
pub fn subspace_roots(target: []K) void {
    assert(target.len >= 1);
    assert(target.len <= subspace_roots_max);
    const log_n = target.len - 1;
    var layer: [subspace_log_max]K = undefined;
    for (layer[0..log_n], 1..) |*value, i| value.* = .{ .word = @as(u64, 1) << @intCast(i) };
    target[0] = K.one;
    for (0..log_n) |step| {
        const root = target[step];
        for (layer[step..log_n]) |*value| {
            value.* = value.square().add(root.multiply(value.*));
        }
        target[step + 1] = layer[step];
    }
}

/// The normalized subspace polynomials `What_i = W_i / W_i(beta_i)` for `i <= mu`, at points of
/// the RS domain.
pub const Subspace = struct {
    roots: [subspace_roots_max]K,
    inverses: [subspace_roots_max]K,
    count: u32,

    /// Upstream: `Subspace::new`.
    pub fn init(target: *Subspace, mu: u32) void {
        assert(mu <= subspace_log_max);
        target.count = mu + 1;
        subspace_roots(target.roots[0..target.count]);
        for (target.inverses[0..target.count], target.roots[0..target.count]) |*inverse, root| {
            // A normalizer is a product of nonzero differences.
            assert(root.word != 0);
            inverse.* = root.invert();
        }
    }

    /// `What_i(x)` for `i <= mu`, by `W_(i+1) = W_i^2 + W_i(beta_i) W_i`.
    pub fn at(subspace: *const Subspace, x: K, values: []K) void {
        assert(values.len == subspace.count);
        var basis = x;
        const roots = subspace.roots[0..subspace.count];
        const inverses = subspace.inverses[0..subspace.count];
        for (values, roots, inverses) |*value, root, inverse| {
            value.* = basis.multiply(inverse);
            basis = basis.square().add(root.multiply(basis));
        }
    }
};

/// The most coefficients `novel_eval` takes: a final level's folded lane.
const novel_coefficients_max = (1 << constants.residual_log_max) + folding_factor_initial;

/// `X_c(x) = prod_{i: c_i = 1} What_i(x)` for every `c < target.len`, from `What_i(x)`.
fn novel_basis(what: []const K, target: []K) void {
    assert(target.len <= novel_coefficients_max);
    if (target.len == 0) return;
    target[0] = K.one;
    var length: u64 = 1;
    for (what) |value| {
        if (length >= target.len) break;
        const doubled = @min(length, target.len - length);
        for (0..doubled) |index| target[length + index] = target[index].multiply(value);
        length += doubled;
    }
    // The novel basis needs `What_i` for every bit of its indices.
    assert(length == target.len);
}

/// `P(x) = sum_c p_c X_c(x)`, `p` the coefficients in the novel basis.
fn novel_eval(coefficients: []const E, what: []const K) E {
    assert(coefficients.len <= novel_coefficients_max);
    var basis_buffer: [novel_coefficients_max]K = undefined;
    const basis = basis_buffer[0..coefficients.len];
    novel_basis(what, basis);
    var result = E.zero;
    for (coefficients, basis) |p, b| result = result.add(p.multiply_k(b));
    return result;
}

/// The challenges of one fold round that act on the oracle: `P = G + (alpha + beta X) F`.
const FoldRound = struct {
    alpha: E,
    beta: E,
};

/// One opened row, its lanes in eq_kernel order, folded at its domain point `x` round by round
/// as the prover folds the lanes, `F` and `G` the lanes `2m` and `2m + 1`. The row is folded in
/// place.
fn fold_row(values: []E, x: K, rounds: []const FoldRound) E {
    assert(values.len == @as(u64, 1) << @intCast(rounds.len));
    var length = values.len;
    for (rounds) |round| {
        const affine = round.alpha.add(round.beta.multiply_k(x));
        const half = length / 2;
        for (0..half) |i| values[i] = values[2 * i + 1].add(affine.multiply(values[2 * i]));
        length = half;
    }
    // One round per lane variable.
    assert(length == 1);
    return values[0];
}

/// A level's batched queries, as they are glued and as they are rebound.
const QueryBatch = struct {
    message_log: u32,
    queries: []const u64,
    query_weights: []const E,
};

/// The level's batched query claims, as one weight at `point`.
///
/// Each query contributes the novel-basis column weight `prod_k (1 + p_k (1 + What_k(x_q)))`,
/// scaled by its power of the level's batching challenge.
fn induced_weight(batch: *const QueryBatch, point: []const E) Error!E {
    assert(batch.queries.len == batch.query_weights.len);
    assert(batch.queries.len <= queries_max);
    if (point.len != batch.message_log) return error.InducedBasisDimensions;
    var subspace: Subspace = undefined;
    subspace.init(batch.message_log);
    var what_buffer: [subspace_roots_max]K = undefined;
    const what = what_buffer[0..subspace.count];
    var total = E.zero;
    for (batch.query_weights, batch.queries) |weight, query| {
        subspace.at(.{ .word = query }, what);
        var product = weight;
        for (point, what[0..point.len]) |challenge, value| {
            product = product.multiply(E.one.add(challenge.multiply_k(K.one.add(value))));
        }
        total = total.add(product);
    }
    return total;
}

/// One claim glued into the running claim, and the weight it owes back.
///
/// A level's batched queries and its out-of-domain claims differ only in that weight: both are a
/// power of the level's lambda times a function of the terminal point, restricted to the level's
/// own message coordinates.
const GluedClaim = struct {
    /// The power of lambda it was glued with.
    scalar: E,
    /// How many fold rounds preceded the level.
    fold_start: u32,
    weight: Weight,

    const Weight = union(enum) {
        /// An out-of-domain claim: eq at its point.
        ood: []const E,
        queries: QueryBatch,
    };

    fn weight_at(glued: *const GluedClaim, point: []const E) Error!E {
        assert(glued.fold_start >= folding_factor_initial);
        return switch (glued.weight) {
            .ood => |z| multilinear.eq_eval(z, point),
            .queries => |*batch| induced_weight(batch, point),
        };
    }
};

/// What a level below the final one leaves for the terminal check to read.
const LevelStorage = struct {
    ood_point: [message_log_max]E,
    queries: [queries_max]u64,
    query_weights: [queries_max]E,
};

pub const Memory = struct {
    /// The terminal point: the alphas, in round order, then the final sumcheck's challenges.
    point: [stack_log_max]E,
    /// The same, rotated left by level 0's folds, where the basis is evaluated.
    rotated: [stack_log_max]E,
    glued: [2 * (levels_max - 1)]GluedClaim,
    levels: [levels_max - 1]LevelStorage,
    /// The final level: its queries and the folded lane it sends whole.
    queries: [queries_max]u64,
    folded: [novel_coefficients_max]E,
};

/// The weights of the claims an opening discharges, evaluated together at one point of the
/// stack. Upstream passes a closure.
pub const Basis = struct {
    context: *const anyopaque,
    evaluate: *const fn (context: *const anyopaque, point: []const E) E,
};

pub const Opening = struct {
    log_n: u64,
    lanes: u32,
    log_inv_rate: u64,
    target: E,
    root: Digest,
};

/// The opening as the levels leave it.
const State = struct {
    claim: E,
    alphas_count: u32,
    glued_count: u32,
    root: Digest,
};

/// One level: its rounds' challenges, and the shape of what it opens.
const Level = struct {
    index: u32,
    rounds: [folding_factor_initial]FoldRound,
    fold_count: u32,
    /// The variables its message keeps after its folds.
    mu: u32,
    block_length: u64,
    row_words: u32,
    leaf_words: u32,
    queries_count: u32,

    /// The opened row's lanes in eq_kernel order, folded at `x`. Level 0 committed the K
    /// witness, one leaf word per lane, its leaf image reversed; every deeper level a folded E
    /// one, two words per lane.
    fn fold_leaf(level: *const Level, leaf: []const K, x: K) E {
        assert(leaf.len == level.leaf_words);
        assert(level.fold_count <= folding_factor_initial);
        var lanes_buffer: [1 << folding_factor_initial]E = undefined;
        const lanes = lanes_buffer[0 .. @as(u64, 1) << @intCast(level.fold_count)];
        if (level.index == 0) {
            for (lanes, 0..) |*lane, index| lane.* = E.from_k(leaf[leaf.len - 1 - index]);
        } else {
            ext_row(leaf, lanes);
        }
        return fold_row(lanes, x, level.rounds[0..level.fold_count]);
    }
};

/// Verify the base-field multilevel opening with a one-point terminal check.
///
/// A level's rounds fold its lanes by the affine combiner `G + (alpha + beta X) F`, the claim
/// carried by four scalars a round and the weight folded at `alpha`, so the alphas are the
/// weight's point. A non-final level then commits the folded lane's low part, sends its high
/// part, and glues its OOD claim and its queries, each opened row folded as the lanes were and
/// corrected by the high part. The final level sends the whole folded lane, checks the queries
/// against it, and closes with a sumcheck over the low part.
pub fn verify_whir(
    memory: *Memory,
    transcript: *Transcript,
    opening: *const Opening,
    basis: Basis,
) Error!void {
    const config = try derive_config(.{
        .log_n = opening.log_n,
        .log_inv_rate = opening.log_inv_rate,
    });
    const log_n: u32 = @intCast(opening.log_n);
    assert(log_n >= stack_log_min);
    // The first level is never the final one: the smallest stack folds further.
    assert(config.levels >= 2);
    var state: State = .{
        .claim = opening.target,
        .alphas_count = 0,
        .glued_count = 0,
        .root = opening.root,
    };
    for (0..config.levels) |index| {
        var level: Level = undefined;
        level.index = @intCast(index);
        level.fold_count = config.folds[index];
        try fold_rounds(memory, transcript, &state, &level);
        level.mu = log_n - state.alphas_count;
        level.block_length = @as(u64, 1) << @intCast(level.mu + config.log_inv_rates[index]);
        const lanes = @as(u32, 1) << @intCast(level.fold_count);
        level.leaf_words = if (index == 0) lanes else 2 * lanes;
        level.row_words = if (index == 0) opening.lanes else level.leaf_words;
        assert(level.row_words <= level.leaf_words);
        level.queries_count = config.queries[index];

        if (index == config.levels - 1) {
            const claim = try final_level(memory, transcript, &state, &level);
            if (!transcript.checked) return;
            const terminal = try terminal_weight(memory, &state, .{
                .lane_folds = config.folds[0],
                .mu = level.mu,
                .basis = basis,
            });
            if (!terminal.equal(claim)) return error.WhirTerminal;
            return;
        }
        try glue_level(memory, transcript, &state, &level);
    }
    return error.WhirNoTerminalLevel;
}

/// A level's fold rounds: four scalars, a grind and `(alpha, beta)` each.
fn fold_rounds(
    memory: *Memory,
    transcript: *Transcript,
    state: *State,
    level: *Level,
) Error!void {
    assert(level.fold_count >= 1);
    assert(state.alphas_count + level.fold_count <= stack_log_max);
    for (level.rounds[0..level.fold_count]) |*round| {
        var table: [4]E = undefined;
        try transcript.next_scalars(&table);
        const u_0 = table[0];
        const w = table[1];
        const c0 = table[2];
        const c1 = table[3];
        try transcript.grind_check(constants.fold_grinding_bits);
        const alpha = transcript.sample();
        const beta = transcript.sample();
        const inner = u_0.add(state.claim).add(alpha.multiply(w)).add(beta.multiply(c0.add(c1)));
        state.claim = u_0.add(beta.multiply(c0)).add(alpha.multiply(inner));
        memory.point[state.alphas_count] = alpha;
        state.alphas_count += 1;
        round.* = .{ .alpha = alpha, .beta = beta };
    }
}

/// A level below the final one: the next commitment, the folded lane's high part, the OOD
/// sample, then the queries and lambda, which glue the OOD claim and the query batch.
fn glue_level(
    memory: *Memory,
    transcript: *Transcript,
    state: *State,
    level: *const Level,
) Error!void {
    assert(level.index < levels_max - 1);
    assert(level.mu <= message_log_max);
    const storage = &memory.levels[level.index];
    var halves: [2]E = undefined;
    try transcript.next_scalars(&halves);
    const next_root = Digest.from_halves(halves);
    var high_buffer: [folding_factor_initial]E = undefined;
    const high = high_buffer[0..level.fold_count];
    try transcript.next_scalars(high);
    const ood_point = storage.ood_point[0..level.mu];
    const ood_value = try verifier.read_ood(transcript, constants.ood_grinding_bits, ood_point);
    // The queries and lambda, one message.
    try transcript.grind_check(constants.query_grinding_bits);
    const queries = storage.queries[0..level.queries_count];
    try sample_queries(transcript, level.block_length, queries);
    const lambda = transcript.sample();
    const query_weights = storage.query_weights[0..queries.len];
    field.powers(lambda, query_weights);
    const paths = try transcript.merkle(.{
        .root = &state.root,
        .block_length = level.block_length,
        .queries = queries,
        .row_words = level.row_words,
        .leaf_words = level.leaf_words,
    });
    assert(paths.len == queries.len);
    assert(state.glued_count + 2 <= memory.glued.len);

    // Each row folds to the folded lane at its point; less the high part,
    // `What_mu(x) sum_j p_(2^mu + j) X_j(x)`, it is the low part's value there, which the column
    // weight reads.
    var subspace: Subspace = undefined;
    subspace.init(level.mu);
    var what_buffer: [subspace_roots_max]K = undefined;
    const what = what_buffer[0..subspace.count];
    var batched = E.zero;
    for (queries, paths, query_weights) |query, *path, query_weight| {
        const x: K = .{ .word = query };
        subspace.at(x, what);
        const correction = novel_eval(high, what).multiply_k(what[level.mu]);
        const row = level.fold_leaf(path.leaf, x).add(correction);
        batched = batched.add(query_weight.multiply(row));
    }

    // The OOD claim takes lambda, the query batch lambda^2 times its own powers of lambda.
    const lambda2 = lambda.multiply(lambda);
    state.claim = state.claim.add(lambda.multiply(ood_value)).add(lambda2.multiply(batched));
    memory.glued[state.glued_count] = .{
        .scalar = lambda,
        .fold_start = state.alphas_count,
        .weight = .{ .ood = ood_point },
    };
    memory.glued[state.glued_count + 1] = .{
        .scalar = lambda2,
        .fold_start = state.alphas_count,
        .weight = .{ .queries = .{
            .message_log = level.mu,
            .queries = queries,
            .query_weights = query_weights,
        } },
    };
    state.glued_count += 2;
    state.root = next_root;
}

/// The final level: the whole folded lane, the queries checked against it, then the sumcheck
/// over its low part, whose challenges end the terminal point. Returns the claim it leaves.
fn final_level(
    memory: *Memory,
    transcript: *Transcript,
    state: *const State,
    level: *const Level,
) Error!E {
    assert(level.mu <= constants.residual_log_max);
    assert(level.index >= 1);
    const low_count = @as(u64, 1) << @intCast(level.mu);
    const folded = memory.folded[0 .. low_count + level.fold_count];
    try transcript.next_scalars(folded);
    try transcript.grind_check(constants.query_grinding_bits);
    const queries = memory.queries[0..level.queries_count];
    try sample_queries(transcript, level.block_length, queries);
    const paths = try transcript.merkle(.{
        .root = &state.root,
        .block_length = level.block_length,
        .queries = queries,
        .row_words = level.row_words,
        .leaf_words = level.leaf_words,
    });
    assert(paths.len == queries.len);
    if (transcript.checked) {
        var subspace: Subspace = undefined;
        subspace.init(level.mu);
        var what_buffer: [subspace_roots_max]K = undefined;
        const what = what_buffer[0..subspace.count];
        for (queries, paths) |query, *path| {
            const x: K = .{ .word = query };
            subspace.at(x, what);
            const value = level.fold_leaf(path.leaf, x);
            if (!value.equal(novel_eval(folded, what))) return error.WhirFinalQuery;
        }
    }
    const tail = memory.point[state.alphas_count..][0..level.mu];
    return sumcheck(transcript, .{ .claim = state.claim, .count = 3, .equalities = null }, tail);
}

/// What the final sumcheck's claim must be: every weight at the terminal point, times the
/// folded lane's low part there. Each glued claim is rebound at the terminal point: the alphas
/// its level drew after it was made, then the tail.
fn terminal_weight(
    memory: *Memory,
    state: *const State,
    options: struct { lane_folds: u32, mu: u32, basis: Basis },
) Error!E {
    const log_n = state.alphas_count + options.mu;
    assert(log_n <= stack_log_max);
    assert(options.lane_folds <= state.alphas_count);
    const point = memory.point[0..log_n];
    const tail = point[state.alphas_count..];
    assert(tail.len == options.mu);
    // The basis reads the committed order: level 0's lane variables last.
    const rotated = memory.rotated[0..log_n];
    @memcpy(rotated[0 .. log_n - options.lane_folds], point[options.lane_folds..]);
    @memcpy(rotated[log_n - options.lane_folds ..], point[0..options.lane_folds]);
    var weight = options.basis.evaluate(options.basis.context, rotated);
    for (memory.glued[0..state.glued_count]) |*glued| {
        const rebound = try glued.weight_at(point[glued.fold_start..]);
        weight = weight.add(glued.scalar.multiply(rebound));
    }
    var scratch: [1 << constants.residual_log_max]E = undefined;
    const low_count = @as(u64, 1) << @intCast(options.mu);
    const low = try multilinear.multilinear_eval(
        E,
        .{ .mle = memory.folded[0..low_count], .point = tail, .scratch = &scratch },
    );
    return weight.multiply(low);
}

const TestGenerator = struct {
    state: u64 = 0x2545_F491_4F6C_DD1D,

    fn next(generator: *TestGenerator) E {
        assert(generator.state != 0);
        generator.state ^= generator.state << 13;
        generator.state ^= generator.state >> 7;
        generator.state ^= generator.state << 17;
        return .{ .c0 = generator.state, .c1 = std.math.rotl(u64, generator.state, 23) };
    }
};

/// `W_i(x) = prod_(u in span(1, x, ..., x^(i-1))) (x + u)`, straight from the definition.
fn test_vanishing(i: u32, x: K) K {
    assert(i <= 8);
    var result = K.one;
    for (0..@as(u64, 1) << @intCast(i)) |u| result = result.multiply(x.add(.{ .word = u }));
    return result;
}

fn test_reference_what(i: u32, x: K) K {
    assert(i <= 8);
    const normalizer = test_vanishing(i, .{ .word = @as(u64, 1) << @intCast(i) });
    return test_vanishing(i, x).multiply(normalizer.invert());
}

/// `X * H` in the novel basis:
/// `X X_c = sum_(j < t) A_j X_(c, bits below j cleared) + A_t X_(c + 1)`, `t` the trailing ones
/// of `c`, `A_j = a_0 ... a_(j-1)`, `a_i = W_(i+1)(beta_(i+1)) / W_i(beta_i)^2`.
/// `target` holds one coefficient more than `coefficients`.
fn test_times_x(coefficients: []const E, roots: []const K, target: []E) void {
    assert(target.len == coefficients.len + 1);
    assert(roots.len >= 2);
    @memset(target, E.zero);
    for (coefficients, 0..) |h, c| {
        const trailing: u32 = @ctz(~@as(u64, c));
        var product = K.one;
        for (0..@min(trailing, roots.len - 1)) |j| {
            const cleared = c & ~((@as(u64, 1) << @intCast(j)) - 1);
            target[cleared] = target[cleared].add(h.multiply_k(product));
            product = product.multiply(roots[j + 1].multiply(roots[j].square().invert()));
        }
        target[c + 1] = target[c + 1].add(h.multiply_k(product));
    }
}

test "verifier: the novel basis matches the vanishing products" {
    // `What_i(x)` and `P(x) = sum_c p_c X_c(x)` against the vanishing polynomials multiplied out.
    var generator: TestGenerator = .{};
    const mu = 4;
    var subspace: Subspace = undefined;
    subspace.init(mu);
    var coefficients: [(1 << mu) + 3]E = undefined;
    for (&coefficients) |*coefficient| coefficient.* = generator.next();
    const points = [_]K{
        K.zero,
        .{ .word = 5 },
        .{ .word = 1 << mu },
        .{ .word = generator.next().c0 },
    };
    for (points) |x| {
        var what: [mu + 1]K = undefined;
        subspace.at(x, &what);
        for (what, 0..) |value, i| {
            try std.testing.expectEqual(test_reference_what(@intCast(i), x).word, value.word);
        }
        var expected = E.zero;
        for (coefficients, 0..) |p, c| {
            var term = p;
            for (0..mu + 1) |i| {
                if ((c >> @intCast(i)) & 1 == 1) {
                    term = term.multiply_k(test_reference_what(@intCast(i), x));
                }
            }
            expected = expected.add(term);
        }
        try std.testing.expect(novel_eval(&coefficients, &what).equal(expected));
    }
}

test "verifier: times x is multiplication by x" {
    // The multiplication by X the prover folds with is multiplication by x at every point.
    var generator: TestGenerator = .{};
    const mu = 4;
    var subspace: Subspace = undefined;
    subspace.init(mu + 1);
    var buffers: [2][(1 << mu) + 3]E = undefined;
    var length: u32 = 1 << mu;
    for (buffers[0][0..length]) |*value| value.* = generator.next();
    for (0..3) |step| {
        const h = buffers[step % 2][0..length];
        const product = buffers[(step + 1) % 2][0 .. length + 1];
        test_times_x(h, subspace.roots[0..subspace.count], product);
        const x: K = .{ .word = generator.next().c0 };
        var what: [mu + 2]K = undefined;
        subspace.at(x, &what);
        const expected = novel_eval(h, &what).multiply_k(x);
        try std.testing.expect(novel_eval(product, &what).equal(expected));
        length += 1;
    }
}

test "verifier: the affine row fold and the high part's correction" {
    // A row of lane values folds to the folded lane's value at its point, and the What_mu
    // correction of the high part leaves the low part's value.
    var generator: TestGenerator = .{};
    const mu = 4;
    const k = 3;
    const width = (1 << mu) + k;
    var subspace: Subspace = undefined;
    subspace.init(mu + 1);
    const roots = subspace.roots[0..subspace.count];
    var lanes: [1 << k][width]E = undefined;
    for (&lanes) |*lane| {
        for (lane[0 .. 1 << mu]) |*value| value.* = generator.next();
    }
    var rounds: [k]FoldRound = undefined;
    for (&rounds) |*round| {
        const alpha = generator.next();
        round.* = .{ .alpha = alpha, .beta = generator.next() };
    }
    var points: [4]K = undefined;
    for (&points) |*point| point.* = .{ .word = generator.next().c0 };
    var rows: [points.len][1 << k]E = undefined;
    var what: [mu + 2]K = undefined;
    for (points, &rows) |x, *row| {
        subspace.at(x, &what);
        for (row, &lanes) |*value, *lane| value.* = novel_eval(lane[0 .. 1 << mu], &what);
    }

    // The prover's fold: `G + alpha F + beta X F`, lanes `2m` and `2m + 1` into lane `m`.
    var length: u32 = 1 << mu;
    for (rounds, 0..) |round, step| {
        for (0..@as(u32, 1 << k) >> @intCast(step + 1)) |m| {
            const f = lanes[2 * m];
            const g = lanes[2 * m + 1];
            var xf: [width]E = undefined;
            test_times_x(f[0..length], roots, xf[0 .. length + 1]);
            for (lanes[m][0 .. length + 1], 0..) |*value, index| {
                value.* = round.beta.multiply(xf[index]);
                if (index < length) {
                    value.* = value.add(g[index]).add(round.alpha.multiply(f[index]));
                }
            }
        }
        length += 1;
    }
    const folded = lanes[0][0..length];
    try std.testing.expectEqual(width, folded.len);
    for (points, &rows) |x, *row| {
        subspace.at(x, &what);
        const value = fold_row(row, x, &rounds);
        try std.testing.expect(value.equal(novel_eval(folded, &what)));
        const corrected = value.add(novel_eval(folded[1 << mu ..], &what).multiply_k(what[mu]));
        try std.testing.expect(corrected.equal(novel_eval(folded[0 .. 1 << mu], &what)));
    }
}

test "verifier: the ladder of every shape in the window, and nothing outside it" {
    const smallest = try derive_config(.{ .log_n = 16, .log_inv_rate = 1 });
    try std.testing.expectEqual(3, smallest.levels);
    try std.testing.expectEqualSlices(u32, &.{ 6, 4, 4 }, smallest.folds[0..3]);
    try std.testing.expectEqualSlices(u32, &.{ 1, 4, 7 }, smallest.log_inv_rates[0..3]);
    try std.testing.expectEqualSlices(u32, &.{ 230, 60, 42 }, smallest.queries);
    const largest = try derive_config(.{ .log_n = 30, .log_inv_rate = 4 });
    try std.testing.expectEqual(6, largest.levels);
    try std.testing.expectEqualSlices(u32, &.{ 6, 4, 4, 4, 4, 4 }, &largest.folds);
    try std.testing.expectEqualSlices(u32, &.{ 4, 7, 10, 13, 16, 19 }, &largest.log_inv_rates);
    try std.testing.expectEqualSlices(u32, &.{ 55, 32, 23, 18, 16, 14 }, largest.queries);
    const shapes = [_]Shape{
        .{ .log_n = 15, .log_inv_rate = 1 },
        .{ .log_n = 31, .log_inv_rate = 1 },
        .{ .log_n = 20, .log_inv_rate = 0 },
        .{ .log_n = 20, .log_inv_rate = 5 },
        .{ .log_n = 20, .log_inv_rate = std.math.maxInt(u64) },
    };
    for (shapes) |shape| {
        try std.testing.expectEqual(null, whir_queries(shape));
        try std.testing.expectError(error.WhirShape, derive_config(shape));
    }
    // The normalizers of the first subspaces: `W_1(x) = x (x + 1)` at `x`, which is `x^2 + x`.
    var roots: [3]K = undefined;
    subspace_roots(&roots);
    try std.testing.expectEqual(1, roots[0].word);
    try std.testing.expectEqual(6, roots[1].word);
}
