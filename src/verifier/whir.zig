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

/// Query counts of each level, per rate, per stack size in the window. Upstream: WHIR_QUERIES.
const whir_queries_table = [rates_count][sizes_count][]const u32{
    .{
        &.{ 223, 56, 30 },
        &.{ 223, 56, 31 },
        &.{ 223, 56, 32 },
        &.{ 223, 56, 32 },
        &.{ 223, 56, 32, 22 },
        &.{ 223, 56, 32, 22 },
        &.{ 224, 56, 32, 23 },
        &.{ 224, 56, 32, 23 },
        &.{ 224, 56, 32, 23, 17 },
        &.{ 224, 56, 32, 23, 17 },
        &.{ 224, 56, 32, 23, 18 },
        &.{ 225, 56, 32, 23, 18 },
        &.{ 225, 56, 32, 23, 18, 14 },
        &.{ 225, 56, 32, 23, 18, 14 },
        &.{ 226, 56, 32, 23, 18, 14 },
    },
    .{
        &.{ 112, 45, 27 },
        &.{ 112, 45, 28 },
        &.{ 112, 45, 28 },
        &.{ 112, 45, 28 },
        &.{ 112, 45, 28, 20 },
        &.{ 112, 45, 28, 20 },
        &.{ 112, 45, 28, 21 },
        &.{ 112, 45, 28, 21 },
        &.{ 112, 45, 28, 21, 16 },
        &.{ 112, 45, 28, 21, 16 },
        &.{ 112, 45, 28, 21, 16 },
        &.{ 112, 45, 28, 21, 16 },
        &.{ 112, 45, 28, 21, 16, 13 },
        &.{ 113, 45, 28, 21, 16, 14 },
        &.{ 113, 45, 28, 21, 17, 14 },
    },
    .{
        &.{ 75, 37, 24 },
        &.{ 75, 37, 25 },
        &.{ 75, 38, 25 },
        &.{ 75, 38, 25 },
        &.{ 75, 38, 25, 18 },
        &.{ 75, 38, 25, 19 },
        &.{ 75, 38, 25, 19 },
        &.{ 75, 38, 25, 19 },
        &.{ 75, 38, 25, 19, 15 },
        &.{ 75, 38, 25, 19, 15 },
        &.{ 75, 38, 25, 19, 15 },
        &.{ 75, 38, 25, 19, 15 },
        &.{ 75, 38, 25, 19, 15, 13 },
        &.{ 75, 38, 25, 19, 15, 13 },
        &.{ 75, 38, 25, 19, 16, 13 },
    },
    .{
        &.{ 56, 32, 22 },
        &.{ 56, 32, 22 },
        &.{ 56, 32, 23 },
        &.{ 56, 32, 23 },
        &.{ 56, 32, 23, 17 },
        &.{ 56, 32, 23, 17 },
        &.{ 56, 32, 23, 18 },
        &.{ 56, 32, 23, 18 },
        &.{ 56, 32, 23, 18, 14 },
        &.{ 56, 32, 23, 18, 14 },
        &.{ 56, 32, 23, 18, 14 },
        &.{ 56, 32, 23, 18, 15 },
        &.{ 56, 32, 23, 18, 15, 12 },
        &.{ 57, 32, 23, 18, 15, 12 },
        &.{ 57, 33, 23, 18, 15, 12 },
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

/// Tabulated query counts at stacked size `log_n` and rate, null outside the admitted shapes.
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

/// The opening shape at this size and rate: ladder geometry, then tabulated query counts.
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
    assert(remaining <= constants.residual_log_max);
    if (queries.len != config.levels) return error.QueryCountLadder;
    return config;
}

comptime {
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
                const leaf_words = if (level == 0) lanes else 3 * lanes;
                assert(config.queries[level] <= queries_max);
                assert(message_log + config.log_inv_rates[level] <= constants.height_max);
                assert(leaf_words <= constants.leaf_words_max);
                assert(config.folds[level] <= folding_factor_initial);
            }
            assert(message_log <= constants.residual_log_max);
        }
    }
}

/// Scalars an opening of a stack of `2^log_n` words reads (recorded in `Read.scalars`).
pub fn stream_scalars(log_n: u32) u32 {
    const grind_scalars = transcript_file.grind_scalars;
    const sumcheck_scalars = transcript_file.sumcheck_scalars;
    const shape: Shape = .{ .log_n = log_n, .log_inv_rate = constants.log_inv_rate_min };
    const config = derive_config(shape) catch unreachable;
    var scalars: u32 = 0;
    var message_log = log_n;
    for (config.folds[0..config.levels], 0..) |fold_count, level| {
        message_log -= fold_count;
        scalars += sumcheck_scalars(.{ .rounds = fold_count, .count = 3 });
        scalars += grind_scalars(constants.query_grinding_bits);
        if (level == config.levels - 1) {
            scalars += @as(u32, 1) << @intCast(message_log);
            scalars += sumcheck_scalars(.{ .rounds = message_log, .count = 3 });
        } else {
            // Next root recorded as 2 scalar halves + 1 OOD value.
            scalars += 3;
        }
    }
    assert(message_log <= constants.residual_log_max);
    assert(scalars >= 2 * log_n);
    return scalars;
}

/// Wire bytes an opening of a stack of `2^log_n` words reads from the front cursor.
pub fn stream_bytes(log_n: u32) u32 {
    const shape: Shape = .{ .log_n = log_n, .log_inv_rate = constants.log_inv_rate_min };
    const config = derive_config(shape) catch unreachable;
    const roots = config.levels - 1;
    const scalars = stream_scalars(log_n);
    assert(scalars >= 2 * roots);
    const bytes = (scalars - 2 * roots) * @sizeOf(E) + roots * keccak.digest_bytes;
    assert(bytes <= scalars * @sizeOf(E));
    return bytes;
}

/// Regroup a level's leaf words into the E values they encode, three per lane.
fn ext_row(words: []const K, target: []E) void {
    assert(words.len == 3 * target.len);
    for (target, 0..) |*value, lane| {
        value.* = .{
            .c0 = words[3 * lane].word,
            .c1 = words[3 * lane + 1].word,
            .c2 = words[3 * lane + 2].word,
        };
    }
}

/// `target.len` positions in a block of `2^depth` rows, `192 / depth` from each challenge.
/// Upstream: `sample_queries`.
fn sample_queries(transcript: *Transcript, depth: u32, target: []u64) void {
    assert(depth >= 1 and depth <= 63);
    assert(target.len <= queries_max);
    const per_word = 192 / depth;
    const mask = (@as(u64, 1) << @intCast(depth)) - 1;
    var count: u64 = 0;
    for (0..target.len) |_| {
        if (count == target.len) break;
        const sample = transcript.sample();
        const limbs = [4]u64{ sample.c0, sample.c1, sample.c2, 0 };
        for (0..@min(per_word, target.len - count)) |chunk| {
            const bit = chunk * depth;
            const limb = bit / 64;
            const shift: u7 = @intCast(bit % 64);
            const pair = @as(u128, limbs[limb]) | (@as(u128, limbs[limb + 1]) << 64);
            target[count] = @as(u64, @truncate(pair >> shift)) & mask;
            count += 1;
        }
    }
    assert(count == target.len);
}

pub const subspace_log_max = 63;
const subspace_roots_max = subspace_log_max + 1;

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

pub const Subspace = struct {
    roots: [subspace_roots_max]K,
    inverses: [subspace_roots_max]K,
    count: u32,

    pub fn init(target: *Subspace, mu: u32) void {
        assert(mu <= subspace_log_max);
        target.count = mu + 1;
        subspace_roots(target.roots[0..target.count]);
        for (target.inverses[0..target.count], target.roots[0..target.count]) |*inverse, root| {
            assert(root.word != 0);
            inverse.* = root.invert();
        }
    }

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

const novel_coefficients_max = 1 << constants.residual_log_max;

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
    assert(length == target.len);
}

fn novel_eval(coefficients: []const E, what: []const K) E {
    assert(coefficients.len <= novel_coefficients_max);
    var basis_buffer: [novel_coefficients_max]K = undefined;
    const basis = basis_buffer[0..coefficients.len];
    novel_basis(what, basis);
    var result = E.zero;
    for (coefficients, basis) |p, b| result = result.add(p.multiply_k(b));
    return result;
}

/// One opened row, its lanes in eq_kernel order, folded round by round:
/// `values[i] = values[2i] + alpha * (values[2i] + values[2i+1])`. Upstream: `fold_row`.
fn fold_row(values: []E, alphas: []const E) E {
    assert(values.len == @as(u64, 1) << @intCast(alphas.len));
    var length = values.len;
    for (alphas) |alpha| {
        const half = length / 2;
        for (0..half) |i| {
            const even = values[2 * i];
            values[i] = even.add(alpha.multiply(even.add(values[2 * i + 1])));
        }
        length = half;
    }
    assert(length == 1);
    return values[0];
}

const QueryBatch = struct {
    message_log: u32,
    queries: []const u64,
    query_weights: []const E,
};

fn induced_weight(batch: *const QueryBatch, point: []const E) E {
    assert(batch.queries.len == batch.query_weights.len);
    assert(batch.queries.len <= queries_max);
    assert(point.len == batch.message_log);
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

const GluedClaim = struct {
    scalar: E,
    fold_start: u32,
    weight: Weight,

    const Weight = union(enum) {
        ood: []const E,
        queries: QueryBatch,
    };

    fn weight_at(glued: *const GluedClaim, point: []const E) E {
        assert(glued.fold_start >= folding_factor_initial);
        return switch (glued.weight) {
            .ood => |z| multilinear.eq_eval(z, point),
            .queries => |*batch| induced_weight(batch, point),
        };
    }
};

const LevelStorage = struct {
    ood_point: [message_log_max]E,
    queries: [queries_max]u64,
    query_weights: [queries_max]E,
};

pub const Memory = struct {
    point: [stack_log_max]E,
    rotated: [stack_log_max]E,
    glued: [2 * (levels_max - 1)]GluedClaim,
    levels: [levels_max - 1]LevelStorage,
    queries: [queries_max]u64,
    residual: [novel_coefficients_max]E,
};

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

const State = struct {
    claim: E,
    folds_count: u32,
    glued_count: u32,
    root: Digest,
};

const Level = struct {
    index: u32,
    alphas: [folding_factor_initial]E,
    fold_count: u32,
    mu: u32,
    depth: u32,
    row_words: u32,
    leaf_words: u32,
    queries_count: u32,

    fn fold_leaf(level: *const Level, leaf: []const K) E {
        assert(leaf.len == level.leaf_words);
        assert(level.fold_count <= folding_factor_initial);
        var lanes_buffer: [1 << folding_factor_initial]E = undefined;
        const lanes = lanes_buffer[0 .. @as(u64, 1) << @intCast(level.fold_count)];
        if (level.index == 0) {
            for (lanes, 0..) |*lane, index| lane.* = E.from_k(leaf[leaf.len - 1 - index]);
        } else {
            ext_row(leaf, lanes);
        }
        return fold_row(lanes, level.alphas[0..level.fold_count]);
    }
};

/// Verify the base-field multilevel opening with a one-point terminal check.
/// Upstream: `verify_whir`.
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
    assert(config.levels >= 2);
    var state: State = .{
        .claim = opening.target,
        .folds_count = 0,
        .glued_count = 0,
        .root = opening.root,
    };
    for (0..config.levels) |index| {
        var level: Level = undefined;
        level.index = @intCast(index);
        level.fold_count = config.folds[index];
        const level_folds = level.alphas[0..level.fold_count];
        state.claim = try sumcheck(
            transcript,
            .{ .claim = state.claim, .count = 3, .equalities = null },
            level_folds,
        );
        @memcpy(memory.point[state.folds_count..][0..level.fold_count], level_folds);
        state.folds_count += level.fold_count;

        level.mu = log_n - state.folds_count;
        level.depth = level.mu + config.log_inv_rates[index];
        const lanes = @as(u32, 1) << @intCast(level.fold_count);
        level.leaf_words = if (index == 0) lanes else 3 * lanes;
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

fn glue_level(
    memory: *Memory,
    transcript: *Transcript,
    state: *State,
    level: *const Level,
) Error!void {
    assert(level.index < levels_max - 1);
    assert(level.mu <= message_log_max);
    const storage = &memory.levels[level.index];
    const next_root = try transcript.next_digest();
    const ood_point = storage.ood_point[0..level.mu];
    const ood_value = try verifier.read_ood(transcript, ood_point);
    try transcript.grind_check(constants.query_grinding_bits);
    const queries = storage.queries[0..level.queries_count];
    sample_queries(transcript, level.depth, queries);
    const lambda = transcript.sample();
    const query_weights = storage.query_weights[0..queries.len];
    field.powers(lambda, query_weights);
    const paths = try transcript.merkle(.{
        .root = &state.root,
        .height = level.depth,
        .queries = queries,
        .row_words = level.row_words,
        .leaf_words = level.leaf_words,
    });
    assert(paths.len == queries.len);
    assert(state.glued_count + 2 <= memory.glued.len);

    var batched = E.zero;
    for (paths, query_weights) |*path, query_weight| {
        batched = batched.add(query_weight.multiply(level.fold_leaf(path.leaf)));
    }
    const lambda2 = lambda.multiply(lambda);
    state.claim = state.claim.add(lambda.multiply(ood_value)).add(lambda2.multiply(batched));
    memory.glued[state.glued_count] = .{
        .scalar = lambda,
        .fold_start = state.folds_count,
        .weight = .{ .ood = ood_point },
    };
    memory.glued[state.glued_count + 1] = .{
        .scalar = lambda2,
        .fold_start = state.folds_count,
        .weight = .{ .queries = .{
            .message_log = level.mu,
            .queries = queries,
            .query_weights = query_weights,
        } },
    };
    state.glued_count += 2;
    state.root = next_root;
}

fn final_level(
    memory: *Memory,
    transcript: *Transcript,
    state: *const State,
    level: *const Level,
) Error!E {
    assert(level.mu <= constants.residual_log_max);
    assert(level.index >= 1);
    const residual = memory.residual[0 .. @as(u64, 1) << @intCast(level.mu)];
    try transcript.next_scalars(residual);
    try transcript.grind_check(constants.query_grinding_bits);
    const queries = memory.queries[0..level.queries_count];
    sample_queries(transcript, level.depth, queries);
    const paths = try transcript.merkle(.{
        .root = &state.root,
        .height = level.depth,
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
            subspace.at(.{ .word = query }, what);
            if (!level.fold_leaf(path.leaf).equal(novel_eval(residual, what))) {
                return error.WhirFinalQuery;
            }
        }
    }
    const tail = memory.point[state.folds_count..][0..level.mu];
    return sumcheck(transcript, .{ .claim = state.claim, .count = 3, .equalities = null }, tail);
}

fn terminal_weight(
    memory: *Memory,
    state: *const State,
    options: struct { lane_folds: u32, mu: u32, basis: Basis },
) Error!E {
    const log_n = state.folds_count + options.mu;
    assert(log_n <= stack_log_max);
    assert(options.lane_folds <= state.folds_count);
    const point = memory.point[0..log_n];
    const tail = point[state.folds_count..];
    assert(tail.len == options.mu);
    const rotated = memory.rotated[0..log_n];
    @memcpy(rotated[0 .. log_n - options.lane_folds], point[options.lane_folds..]);
    @memcpy(rotated[log_n - options.lane_folds ..], point[0..options.lane_folds]);
    var weight = options.basis.evaluate(options.basis.context, rotated);
    for (memory.glued[0..state.glued_count]) |*glued| {
        weight = weight.add(glued.scalar.multiply(glued.weight_at(point[glued.fold_start..])));
    }
    var scratch: [1 << constants.residual_log_max]E = undefined;
    const low_count = @as(u64, 1) << @intCast(options.mu);
    const low = try multilinear.multilinear_eval(
        E,
        .{ .mle = memory.residual[0..low_count], .point = tail, .scratch = &scratch },
    );
    return weight.multiply(low);
}

const TestGenerator = struct {
    state: u64 = 0x2545_F491_4F6C_DD1D,

    fn next_word(generator: *TestGenerator) u64 {
        assert(generator.state != 0);
        generator.state ^= generator.state << 13;
        generator.state ^= generator.state >> 7;
        generator.state ^= generator.state << 17;
        return generator.state;
    }

    fn next(generator: *TestGenerator) E {
        return .{
            .c0 = generator.next_word(),
            .c1 = generator.next_word(),
            .c2 = generator.next_word(),
        };
    }
};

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

test "verifier: the novel basis matches the vanishing products" {
    var generator: TestGenerator = .{};
    const mu = 4;
    var subspace: Subspace = undefined;
    subspace.init(mu);
    var coefficients: [1 << mu]E = undefined;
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

test "verifier: row fold is the folded lane" {
    var generator: TestGenerator = .{};
    const mu = 4;
    const k = 3;
    var subspace: Subspace = undefined;
    subspace.init(mu);
    var lanes: [1 << k][1 << mu]E = undefined;
    for (&lanes) |*lane| {
        for (lane) |*c| c.* = generator.next();
    }
    var alphas: [k]E = undefined;
    for (&alphas) |*a| a.* = generator.next();
    var points: [4]K = undefined;
    for (&points) |*p| p.* = .{ .word = generator.next_word() };
    var rows: [4][1 << k]E = undefined;
    for (points, &rows) |x, *row| {
        var what: [mu + 1]K = undefined;
        subspace.at(x, &what);
        for (&lanes, row) |*lane, *cell| cell.* = novel_eval(lane, &what);
    }
    var count: u32 = 1 << k;
    for (alphas) |alpha| {
        const half = count / 2;
        for (0..half) |i| {
            for (0..1 << mu) |c| {
                const a = lanes[2 * i][c];
                lanes[i][c] = a.add(alpha.multiply(a.add(lanes[2 * i + 1][c])));
            }
        }
        count = half;
    }
    for (points, &rows) |x, *row| {
        var what: [mu + 1]K = undefined;
        subspace.at(x, &what);
        try std.testing.expect(fold_row(row, &alphas).equal(novel_eval(&lanes[0], &what)));
    }
}
