//! Step 3's first `skip` rounds, three, over the eight packs of a group (a quarter of a block
//! position), from one pass over the witness. Upstream's skip binds four rounds over sixteen
//! packs: three take a third fewer carry-less products (`src/kernels/keccak_gkr_skip.zig`).
//!
//! A round reads the summand at `0`, `1` and infinity in its variable, so the three together read
//! it at every point `p` of `{0, 1, infinity}^3`, summed over the groups `g`, the group of a
//! block, the block and the segment:
//!
//!     sums[p] = sum over g of eq(point[3..], g) * Q(p, g)
//!     Q(p, g) = sum over positions j of weights[j] * (kappa S[j] + (kappa + S[j + 1]) S[j + 2])
//!
//! where `S[j]` is group `g`'s packs at position `j` at `s`, multilinear in `p`, a coordinate at
//! infinity being the sum of the two others. At a binary point, a pack, that is the pack's part
//! of `U` at `s`, which the product pass kept. At a mixed point only
//! `weights[j] * S[j + 1] * S[j + 2]` is left, the rest being of degree one in a coordinate at
//! infinity. Everything after `s` is in the power basis of `s` (`basis.zig`): a pack's value is
//! its embedding's bits, a weight is a polynomial, and their products are carry-less ones, which
//! `src/kernels/keccak_gkr_skip.zig` sums over a block. The packs of the padding block are all
//! equal, so their extension vanishes there, and only the written blocks are walked.
//!
//! Upstream: `crates/prover/keccak_gkr/src/prover.rs` (`Layer::skip_sums`, the
//! skip rounds of `prove_layer`), on three rounds where it takes four.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const bit_fold = @import("../primitives/bit_fold.zig");
const multilinear = @import("../primitives/multilinear.zig");
const verifier_keccak = @import("../verifier/keccak_gkr.zig");
const kernel = @import("../kernels/keccak_gkr_skip.zig");
const ProverState = @import("../prover/transcript.zig");
const Pool = @import("../parallel/pool.zig");
const Arena = @import("../memory/arena.zig");
const plan = @import("keccak_gkr.zig");
const kernels = @import("kernels.zig");
const basis_file = @import("basis.zig");
const protocol = @import("protocol.zig");
const witness = @import("witness.zig");
const layer_file = @import("layer.zig");
const assert = stdx.assert;
const E = field.E;
const Basis = basis_file.Basis;
const Element = basis_file.Element;
const Claim = protocol.Claim;
const Layer = layer_file.Layer;
const Sumcheck = layer_file.Sumcheck;

const bits = verifier_keccak.bits;
const product_bits = verifier_keccak.product_bits;
const packs = kernels.packs;

/// The rounds the skip proves, and the packs of a group they bind. Upstream: `SKIP`, `GROUP`.
pub const skip = kernel.skip;
const group = kernel.group;
/// The points of `{0, 1, infinity}^skip`, infinity as digit 2 and variable `k` the `k`-th digit,
/// and those with a digit at infinity. Upstream: `TERNARY`, `MIXED`.
pub const ternary_count = kernel.ternary_count;
const mixed_count = kernel.mixed;
/// Words of a mixed point's total: a block's sum of four words times its group's weight.
const total_words = 7;

/// The groups of a block position.
const groups_per_block = kernel.groups;

comptime {
    assert(ternary_count == std.math.pow(u32, 3, skip));
    assert(groups_per_block * group == packs);
    assert(total_words * 64 >= 192 + 192 + product_bits);
}

/// The point of `{0, 1, infinity}^skip` of a pack of a group.
fn ternary(q: u32) u32 {
    assert(q < group);
    var result: u32 = 0;
    var digit: u32 = 1;
    for (0..skip) |k| {
        result += digit * ((q >> @intCast(k)) & 1);
        digit *= 3;
    }
    assert(result < ternary_count);
    return result;
}

/// The summand at every point of `{0, 1, infinity}^skip`, by its ternary digits, into `target`.
/// `per_pack` are the packs' parts of `U` from the product pass, and `basis` is `s`'s.
pub fn sums(pool: *Pool, arena: *Arena, options: struct {
    layer: *const Layer,
    claim: *const Claim,
    s: E,
    basis: *const Basis,
    per_pack: []const [product_bits]E,
}, target: *[ternary_count]E) void {
    const claim = options.claim;
    const layer = options.layer;
    const basis = options.basis;
    assert(options.per_pack.len == packs);
    assert(claim.point_count > skip);
    const mark = arena.mark();
    defer arena.release(mark);

    // Word `k` of each position's weight as a polynomial in `s`, at `words[k][j]`.
    const words: *[3][bits]u64 = &arena.push([3][bits]u64, 1)[0];
    for (claim.weights, 0..) |weight, j| {
        const polynomial = basis.to_poly(weight);
        words[0][j] = polynomial[0];
        words[1][j] = polynomial[1];
        words[2][j] = polynomial[2];
    }
    // Each group's weight, a group being a part of a block of a segment.
    const high = claim.point_slice()[skip..];
    const eq = arena.push(E, @as(u64, 1) << @intCast(high.len));
    multilinear.eq_table(pool, arena, high, eq);
    const groups = arena.push(Element, eq.len);
    for (groups, eq) |*polynomial, weight| polynomial.* = basis.to_poly(weight);

    const workers: u64 = pool.worker_count;
    const job: Job = .{
        .layer = layer,
        .words = words,
        .groups = groups,
        .skips = arena.push(kernel.Skip, workers),
        .totals = arena.push([mixed_count][total_words]u64, workers),
    };
    @memset(job.totals, @splat(@splat(0)));
    pool.for_each_range(layer.segments() * layer.written(), &job, Job.run);
    for (job.totals[1..]) |*totals| {
        for (&job.totals[0], totals) |*sum, *other| {
            for (sum, other) |*word, other_word| word.* ^= other_word;
        }
    }
    for (&job.totals[0], kernel.mixed_points) |*total, point| target[point] = basis.eval(total);
    binary_points(target, .{
        .high = claim.point[skip..][0 .. kernels.packs_log - skip],
        .s = options.s,
        .per_pack = options.per_pack,
    });
}

/// The most `sums` pushes on the arena: the weights' words, the groups' `eq` table and its
/// polynomials, and each worker's block and totals.
pub fn arena_bytes(shape: witness.Shape, worker_count: u32) u64 {
    const workers: u64 = worker_count;
    const variables = shape.pack_vars() + shape.segment_log() - skip;
    const groups = @as(u64, 1) << @intCast(variables);
    const scratch = plan.arena_bytes(kernel.Skip, workers) +
        plan.arena_bytes([mixed_count][total_words]u64, workers);
    const result = plan.arena_bytes([3][bits]u64, 1) + plan.eq_arena_bytes(variables) +
        plan.arena_bytes(Element, groups) + scratch;
    assert(result > scratch);
    assert(variables >= 1);
    return result;
}

/// At a binary point, a pack: the pack's part of `U` at `s`, summed over the groups of a block
/// position at their weights `eq(high, g)`.
fn binary_points(target: *[ternary_count]E, options: struct {
    high: []const E,
    s: E,
    per_pack: []const [product_bits]E,
}) void {
    assert(options.per_pack.len == groups_per_block * group);
    assert(@as(u32, 1) << @intCast(options.high.len) == groups_per_block);
    var weights: [groups_per_block]E = undefined;
    multilinear.eq_table_serial(options.high, &weights);
    for (0..group) |q| {
        var sum = E.zero;
        for (weights, 0..) |weight, g| {
            const value = multilinear.poly_eval(&options.per_pack[group * g + q], options.s);
            sum = sum.add(weight.multiply(value));
        }
        target[ternary(@intCast(q))] = sum;
    }
    // `s` generates E, so it is not zero.
    assert(!options.s.equal(E.zero));
}

/// The skip's pass on the pool: task `t` is block `t % written` of segment `t / written`, each
/// worker summing into its own totals.
const Job = struct {
    layer: *const Layer,
    words: *const [3][bits]u64,
    groups: []const Element,
    /// Per worker: a block's sums, and the totals so far.
    skips: []kernel.Skip,
    totals: [][mixed_count][total_words]u64,

    fn run(job: *const Job, worker: u32, range: Pool.Range) void {
        const written = job.layer.written();
        const blocks = job.layer.n_blocks();
        assert(range.end <= job.layer.segments() * written);
        assert(worker < job.skips.len);
        const skip_block = &job.skips[worker];
        for (range.start..range.end) |task| {
            const segment = task / written;
            const g = task % written;
            kernel.run(skip_block, job.layer.state(segment, g), job.words);
            const row = g + blocks * segment;
            for (0..groups_per_block) |part| {
                const weight = job.groups[groups_per_block * row + part];
                kernel.add_weighted(skip_block, @intCast(part), weight, &job.totals[worker]);
            }
        }
    }
};

/// Send the skip's rounds from the summand at every point they read.
pub fn prove_rounds(
    state: *ProverState,
    claim: *const Claim,
    sums_at: *const [ternary_count]E,
    sumcheck: *Sumcheck,
) void {
    assert(claim.point_count > skip);
    assert(sumcheck.point_count == 0);
    var values = sums_at.*;
    var count: u32 = ternary_count;
    for (0..skip) |i| {
        // The round's values at `0`, `1` and infinity, summed over the later variables' binary
        // points.
        var later: [group / 2]E = undefined;
        const later_point = claim.point[i + 1 .. skip];
        const later_weights = later[0 .. @as(u32, 1) << @intCast(later_point.len)];
        multilinear.eq_table_serial(later_point, later_weights);
        var at: [3]E = @splat(E.zero);
        for (&at, 0..) |*value, d| {
            for (later_weights, 0..) |weight, b| {
                value.* = value.add(weight.multiply(values[d + 3 * ternary(@intCast(b))]));
            }
        }
        const c = sumcheck.round(state, .{
            .zero = at[0],
            .one = at[1],
            .infinity = at[2],
            .r = claim.point[i],
        });
        // At `c`, a value along the variable is `v0 + c (v0 + v1) + (c^2 + c) v_infinity`.
        const quadratic = c.square().add(c);
        count /= 3;
        for (0..count) |k| {
            const v = values[3 * k ..][0..3];
            values[k] = v[0].add(c.multiply(v[0].add(v[1]))).add(quadratic.multiply(v[2]));
        }
    }
    assert(count == 1);
    assert(sumcheck.point_count == skip);
}
