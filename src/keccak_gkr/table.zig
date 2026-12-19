//! Step 3's rounds after the skip, over the half, the block and the segment, on a table in the
//! power basis of `s`.
//!
//! At the skip's challenges, a group's packs fold to one field element per position: at `s` a
//! pack is its embedding's bits, so a group's value is a linear map of its 32 bytes at that
//! position (`src/kernels/keccak_gkr_rows.zig`). The table holds a row of positions per group,
//! block and segment, two words a position laid out by word. A pass over it writes the rows after
//! the one or two variables bound since the last one, and while they are in cache sums the next
//! round over each quad of them and, as a quadratic in that round's challenge, the round after
//! (`Quad`), so the table is read once per two rounds.
//!
//! Upstream: `crates/prover/keccak_gkr/src/prover.rs` (`Layer::table`, `Round`,
//! `Quad`, `Rows`, and the tail of `prove_layer`).

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const multilinear = @import("../primitives/multilinear.zig");
const verifier_keccak = @import("../verifier/keccak_gkr.zig");
const power = @import("../kernels/keccak_gkr_power.zig");
const row_maps = @import("../kernels/keccak_gkr_rows.zig");
const skip_kernel = @import("../kernels/keccak_gkr_skip.zig");
const bits_kernels = @import("../kernels/keccak_gkr_bits.zig");
const ProverState = @import("../prover/transcript.zig");
const Pool = @import("../parallel/pool.zig");
const Arena = @import("../memory/arena.zig");
const plan = @import("keccak_gkr.zig");
const protocol = @import("protocol.zig");
const witness = @import("witness.zig");
const basis_file = @import("basis.zig");
const layer_file = @import("layer.zig");
const skip = @import("skip.zig");
const assert = stdx.assert;
const E = field.E;
const Element = basis_file.Element;
const Basis = basis_file.Basis;
const Claim = protocol.Claim;
const Layer = layer_file.Layer;
const Sumcheck = layer_file.Sumcheck;

const bits = verifier_keccak.bits;
const along = verifier_keccak.along;
/// A row of the table: three words a position, laid out by word. Upstream: `ROW`.
pub const row_words = 3 * bits;
/// The sums a pass accumulates, unreduced: eight polynomials of nine words. Upstream: `Sums`.
const Sums = [8][9]u64;
/// The lanes of a row, each a run of 64 positions that `quad_sums` reads shifted.
const lanes = bits / 64;
/// The groups of a block position: the table's rows per block.
const groups_per_block = skip_kernel.groups;

comptime {
    assert(bits % 64 == 0);
    assert(row_maps.RowMaps.group == 1 << skip.skip);
    assert(row_maps.RowMaps.group * groups_per_block == 32);
}

/// The table and the half it folds into, and each segment's padding row, pushed once for every
/// layer.
pub const Tables = struct {
    table: []u64,
    half: []u64,
    pads: []u64,

    /// The rows of `table`: one per group of a block, for every segment index.
    pub fn rows(shape: witness.Shape) u64 {
        const result = (groups_per_block * shape.n_blocks()) << @intCast(shape.segment_log());
        assert(result >= 2);
        assert(result % 2 == 0);
        return result;
    }
};

/// The rows of the table: per segment, the first `live` of `m`, then, if there are fewer, the
/// padding row every later one equals, kept apart. Once a segment is down to one row, the
/// segments' rows are those of one segment. Upstream: `Rows`.
const Rows = struct {
    m: u64,
    live: u64,
    segments: u64,

    fn len(layout: Rows) u64 {
        assert(layout.live <= layout.m);
        assert(layout.segments >= 1);
        return layout.segments * layout.live;
    }

    /// The layout once the next variable is bound: the group, the block's, then the segment's.
    fn next(layout: Rows) Rows {
        assert(layout.m >= 2);
        if (layout.m == 2) return .{ .m = layout.segments, .live = layout.segments, .segments = 1 };
        const result: Rows = .{
            .m = layout.m / 2,
            .live = stdx.div_ceil(layout.live, 2),
            .segments = layout.segments,
        };
        assert(result.live <= result.m);
        return result;
    }

    fn row(layout: Rows, table: []const u64, pads: []const u64, segment: u64, r: u64) []const u64 {
        assert(r < layout.m);
        assert(segment < layout.segments);
        if (r < layout.live) return table[(layout.live * segment + r) * row_words ..][0..row_words];
        return pads[segment * row_words ..][0..row_words];
    }
};

/// The round's values at `0` and infinity.
pub const Pair = struct { zero: E, infinity: E };

/// The round after a pass's next one, summed over the quads of rows `R0..R3` its pairs fold
/// from, before the next round's challenge is known: `F(R0)`, `F(R1)`, `Q(R0 + R1)`,
/// `Q(R0 + R2)`, `Q(R1 + R3)` and `Q(R0 + R1 + R2 + R3)`, with `F` a row's value at `0` and `Q`
/// the quadratic part of `F`. Upstream: `Quad`.
const Quad = struct {
    values: [6]E,

    /// The round's values once the round before it binds `r`. Its pairs are
    /// `A = R0 + r (R0 + R1)` and `B = R2 + r (R2 + R3)`, and `F` is quadratic, so
    /// `F(X + r Y) = F(X) + r (F(X + Y) + F(X) + Q(Y)) + r^2 Q(Y)`. Upstream: `Quad::at`.
    fn at(quad: *const Quad, r: E) Pair {
        const f0, const f1, const q01, const q02, const q13, const q0123 = quad.values;
        const r2 = r.square();
        const result: Pair = .{
            .zero = f0.add(r.multiply(f0.add(f1).add(q01))).add(r2.multiply(q01)),
            .infinity = q02.add(r.multiply(q02.add(q13).add(q0123))).add(r2.multiply(q0123)),
        };
        assert(r2.equal(r.multiply(r)));
        assert(quad.values.len == 6);
        return result;
    }
};

/// What a pass returns: the next round's values, and the round after's when the pass summed
/// quads of rows.
const Pass = struct { values: Pair, quad: ?Quad };

/// What a round needs of the claim, by word as a table row is: the position weights' split
/// constants, and each position's constant `kappa * (weights[j] + weights[j + 2])`. Upstream:
/// `Round`.
pub const Round = struct {
    field: power.Field,
    basis: *const Basis,
    /// Nine words a position: `power.split_row` of the weights in the power basis.
    weights: *[3 * row_words]u64,
    constant: *[row_words]u64,
    sources: [lanes][2]u32,

    pub fn init(target: *Round, options: struct {
        claim: *const Claim,
        basis: *const Basis,
        s: E,
        kappa: E,
        weights: *[3 * row_words]u64,
        constant: *[row_words]u64,
        scratch: *[row_words]u64,
    }) void {
        const basis = options.basis;
        const claim = options.claim;
        target.weights = options.weights;
        target.constant = options.constant;
        target.field = power.Field.init(basis.to_poly(options.s.power(192)));
        target.basis = basis;
        for (claim.weights, 0..) |weight, index| {
            const j: u32 = @intCast(index);
            power.set(options.scratch, bits, j, basis.to_poly(weight));
            const shifted = weight.add(claim.weights[along(j, 2)]);
            power.set(target.constant, bits, j, basis.to_poly(options.kappa.multiply(shifted)));
        }
        power.split_row(&target.field, options.scratch, bits, target.weights);
        for (&target.sources, 0..) |*source, lane| {
            source.* = .{ along(@intCast(64 * lane), 1), along(@intCast(64 * lane), 2) };
        }
        assert(target.sources[0][0] == along(0, 1));
        assert(target.basis == basis);
    }

    /// Add a quad of rows to a pass's sums, weighted by `weight`.
    fn add(round: *const Round, sums: *Sums, rows: [4][]const u64, weight: Element) void {
        assert(rows[0].len == row_words);
        assert(rows[3].len == row_words);
        const terms = power.quad_sums(&round.field, &.{
            .a = round.weights,
            .c = round.constant,
            .rows = rows,
            .width = bits,
            .run = 64,
            .sources = &round.sources,
        });
        for (sums, terms) |*sum, term| basis_file.add_mul(sum, &term, &weight);
    }
};

/// How a pass writes a segment's rows from `r` on.
const Writer = union(enum) {
    /// The table's first rows: a block's groups, by byte maps of the witness.
    fill: struct { layer: *const Layer, maps: *const row_maps.RowMaps },
    /// Rows bound at one or three weights besides the first, from the rows of `source` laid out
    /// as `from`: the split constants of `eq` of the challenges, but its first entry.
    fold: struct { source: []const u64, from: Rows, weights: []const [3]Element },
};

/// A segment's rows from `r` on, into `rows`.
fn write(round: *const Round, writer: *const Writer, ctx: struct {
    pads: []const u64,
    to: Rows,
    rows: []u64,
    segment: u64,
    r: u64,
}) void {
    assert(ctx.rows.len % row_words == 0);
    assert(ctx.r < ctx.to.m);
    switch (writer.*) {
        .fill => |filling| {
            const count = ctx.rows.len / (groups_per_block * row_words);
            for (0..count) |g| {
                const block = filling.layer.state(ctx.segment, ctx.r / groups_per_block + g);
                const rows = ctx.rows[groups_per_block * g * row_words ..];
                filling.maps.rows(block, rows, groups_per_block);
            }
        },
        .fold => |folding| {
            const count = folding.weights.len + 1;
            for (0..ctx.rows.len / row_words) |index| {
                const v = ctx.to.m * ctx.segment + ctx.r + index;
                var others: [3]power.Other = undefined;
                for (others[0 .. count - 1], folding.weights, 1..) |*other, weights, b| {
                    const u = count * v + b;
                    const from = folding.from;
                    const row = from.row(folding.source, ctx.pads, u / from.m, u % from.m);
                    other.* = .{ .row = row, .constants = weights };
                }
                const u = count * v;
                const from = folding.from;
                const low = from.row(folding.source, ctx.pads, u / from.m, u % from.m);
                const out = ctx.rows[index * row_words ..][0..row_words];
                power.fold_row(&round.field, out, low, others[0 .. count - 1], bits);
            }
        },
    }
}

/// One pass over the table: write the rows laid out as `to` into `dst`, and sum over them, while
/// they are in cache, the round that binds their first variable, `point` the claim's coordinates
/// after it. Where a segment holds quads of rows, a quad's weight is `eq` at the coordinates
/// after the first, which splits it between the quad's two pairs. Its sums then give the round
/// after's values too (`Quad`), so the next pass binds both variables and reads the rows once.
/// Elsewhere a pair is summed as the quad of its rows twice, and so is the last row, whose sums
/// nothing reads. Upstream: `Round::pass`.
fn pass(pool: *Pool, arena: *Arena, round: *const Round, options: struct {
    to: Rows,
    dst: []u64,
    pads: []const u64,
    point: []const E,
    writer: *const Writer,
}) Pass {
    const to = options.to;
    assert(options.dst.len >= to.len() * row_words);
    assert(options.pads.len % row_words == 0);
    const mark = arena.mark();
    defer arena.release(mark);
    const group = @min(to.m, 4);
    const eq_point = if (group == 4) options.point[1..] else options.point;
    const eq = arena.push(E, @as(u64, 1) << @intCast(eq_point.len));
    multilinear.eq_table(pool, arena, eq_point, eq);
    const workers: u64 = pool.worker_count;
    const job: PassJob = .{
        .round = round,
        .writer = options.writer,
        .to = to,
        .dst = options.dst,
        .pads = options.pads,
        .eq = eq,
        .group = group,
        .tasks = stdx.div_ceil(to.live, group),
        .scratch = arena.push(u64, workers * 4 * row_words),
        .sums = arena.push(Sums, workers),
    };
    @memset(job.sums, @splat(@splat(0)));
    pool.for_each_range(to.segments * job.tasks, &job, PassJob.run);
    const sums = &job.sums[0];
    for (job.sums[1..]) |*other| {
        for (sums, other) |*sum, other_sum| {
            for (sum, other_sum) |*a, b| a.* ^= b;
        }
    }
    pass_padding(round, &job, sums);
    return pass_values(round, sums, .{ .group = group, .point = options.point });
}

/// The groups of padding rows alone: each segment's padding row, once, at the sum of their
/// weights.
fn pass_padding(round: *const Round, job: *const PassJob, sums: *Sums) void {
    const groups = job.to.m / job.group;
    assert(job.tasks <= groups);
    assert(job.eq.len % groups == 0);
    if (job.tasks == groups) return;
    const segments = @min(job.eq.len / groups, job.pads.len / row_words);
    for (0..segments) |segment| {
        const pad = job.pads[segment * row_words ..][0..row_words];
        const weight = field.sum(job.eq[groups * segment + job.tasks .. groups * (segment + 1)]);
        round.add(sums, .{ pad, pad, pad, pad }, round.basis.to_poly(weight));
    }
}

/// The sums at `s`: the next round's values, and the round after's when the pass summed quads.
fn pass_values(round: *const Round, sums: *const Sums, options: struct {
    group: u64,
    point: []const E,
}) Pass {
    var values: [8]E = undefined;
    for (&values, sums) |*value, *sum| value.* = round.basis.eval(sum);
    const f0, const q01, const f2, const q23, const f1, const q02, const q13, const q0123 = values;
    assert(options.group >= 1);
    if (options.group < 4) return .{ .values = .{ .zero = f0, .infinity = q01 }, .quad = null };
    const r = options.point[0];
    assert(options.point.len >= 1);
    return .{
        .values = .{
            .zero = multilinear.interp(.{ .low = f0, .high = f2, .at = r }),
            .infinity = multilinear.interp(.{ .low = q01, .high = q23, .at = r }),
        },
        .quad = .{ .values = .{ f0, f1, q01, q02, q13, q0123 } },
    };
}

/// A pass on the pool: task `segment * tasks + t` writes rows `group t ..` of the segment, at most
/// `group` of them, and sums them as a quad, padded with the segment's padding row.
const PassJob = struct {
    round: *const Round,
    writer: *const Writer,
    to: Rows,
    dst: []u64,
    pads: []const u64,
    eq: []const E,
    group: u64,
    tasks: u64,
    /// Per worker: a quad's rows, and the sums so far.
    scratch: []u64,
    sums: []Sums,

    fn run(job: *const PassJob, worker: u32, range: Pool.Range) void {
        assert(range.end <= job.to.segments * job.tasks);
        assert(worker < job.sums.len);
        const groups = job.to.m / job.group;
        const scratch = job.scratch[worker * 4 * row_words ..][0 .. 4 * row_words];
        for (range.start..range.end) |task| {
            const segment = task / job.tasks;
            const t = task % job.tasks;
            const n = @min(job.to.live - job.group * t, job.group);
            const rows = scratch[0 .. n * row_words];
            write(job.round, job.writer, .{
                .pads = job.pads,
                .to = job.to,
                .rows = rows,
                .segment = segment,
                .r = job.group * t,
            });
            var quad: [4][]const u64 = undefined;
            for (&quad, 0..) |*row, k| {
                const at = k % job.group;
                row.* = if (at < n)
                    rows[at * row_words ..][0..row_words]
                else
                    job.pads[segment * row_words ..][0..row_words];
            }
            // The last row's sums are the round after the last one: nothing reads them.
            if (job.to.len() > 1) {
                const weight = job.round.basis.to_poly(job.eq[groups * segment + t]);
                job.round.add(&job.sums[worker], quad, weight);
            }
            // Stream large passes out of cache so they do not evict live inputs; keep smaller
            // passes cached for the fold that immediately reads them.
            const offset = (job.to.live * segment + job.group * t) * row_words;
            if (job.to.len() * row_words >= 1 << 20) {
                bits_kernels.stream_copy(job.dst[offset..][0..rows.len], rows);
            } else {
                @memcpy(job.dst[offset..][0..rows.len], rows);
            }
        }
        if (job.to.len() * row_words >= 1 << 20) bits_kernels.stream_fence();
    }
};

/// The table the remaining rounds fold, a row per group: `T[j]`, the value at `s` of position
/// `j`'s embeddings, folded over the group's packs at the skip's `challenges`. A block's four
/// groups are the first of those rounds' quad, so the pass that builds the rows sums over them.
/// The padding block's groups are one row, its segment's padding row. Upstream: `Layer::table`.
fn fill(pool: *Pool, arena: *Arena, round: *const Round, options: struct {
    layer: *const Layer,
    claim: *const Claim,
    challenges: *const [skip.skip]E,
    tables: *const Tables,
}) Pass {
    const layer = options.layer;
    const shape = layer.witness.shape;
    assert(options.claim.point_count > skip.skip + 1);
    assert(options.tables.table.len == Tables.rows(shape) * row_words);
    const mark = arena.mark();
    defer arena.release(mark);
    var eq: [row_maps.RowMaps.group]E = undefined;
    multilinear.eq_table_serial(options.challenges, &eq);
    var weights: [3][row_maps.RowMaps.group]u64 = undefined;
    for (eq, 0..) |weight, q| {
        const polynomial = round.basis.to_poly(weight);
        weights[0][q] = polynomial[0];
        weights[1][q] = polynomial[1];
        weights[2][q] = polynomial[2];
    }
    const maps = &arena.push(row_maps.RowMaps, 1)[0];
    maps.init(&round.field, &weights);
    const layout: Rows = .{
        .m = groups_per_block * shape.n_blocks(),
        .live = groups_per_block * layer.written(),
        .segments = @as(u64, 1) << @intCast(shape.segment_log()),
    };
    const segments = layer.segments();
    // Rows of segments that do not exist are zero, and so is their product.
    const table = options.tables.table;
    @memset(table[segments * layout.live * row_words .. layout.len() * row_words], 0);
    @memset(options.tables.pads[segments * row_words ..], 0);
    if (layer.written() < shape.n_blocks()) {
        for (0..segments) |segment| {
            const pad = options.tables.pads[segment * row_words ..][0..row_words];
            maps.rows(layer.state(segment, layer.written()), pad, 1);
        }
    }
    const writer: Writer = .{ .fill = .{ .layer = layer, .maps = maps } };
    return pass(pool, arena, round, .{
        .to = .{ .m = layout.m, .live = layout.live, .segments = segments },
        .dst = options.tables.table,
        .pads = options.tables.pads,
        .point = options.claim.point_slice()[skip.skip + 1 ..],
        .writer = &writer,
    });
}

/// Bind one or two variables, at `challenges`, on the rows of `source`, laid out as `from`, into
/// `dst`, and sum over what was written (`pass`). Upstream: `Round::fold`.
fn fold(pool: *Pool, arena: *Arena, round: *const Round, options: struct {
    source: []const u64,
    from: Rows,
    dst: []u64,
    pads: []const u64,
    challenges: []const E,
    point: []const E,
}) Pass {
    assert(options.challenges.len == 1 or options.challenges.len == 2);
    var to = options.from;
    for (options.challenges) |_| to = to.next();
    var eq: [4]E = undefined;
    const weights_eq = eq[0 .. @as(u32, 1) << @intCast(options.challenges.len)];
    multilinear.eq_table_serial(options.challenges, weights_eq);
    var weights: [3][3]Element = undefined;
    for (weights[0 .. weights_eq.len - 1], weights_eq[1..]) |*constants, weight| {
        constants.* = power.split(&round.field, round.basis.to_poly(weight));
    }
    const writer: Writer = .{ .fold = .{
        .source = options.source,
        .from = options.from,
        .weights = weights[0 .. weights_eq.len - 1],
    } };
    assert(to.len() * row_words <= options.dst.len);
    return pass(pool, arena, round, .{
        .to = to,
        .dst = options.dst,
        .pads = options.pads,
        .point = options.point,
        .writer = &writer,
    });
}

/// The round's values at `1` on `table`, laid out as `rows`: each pair's second row, weighted by
/// `eq` at `point`.
fn value_at_one(
    arena: *Arena,
    round: *const Round,
    options: struct {
        table: []const u64,
        rows: Rows,
        pads: []const u64,
        point: []const E,
    },
) E {
    const rows = options.rows;
    assert(rows.m >= 2);
    assert(rows.m % 2 == 0);
    const half_m = rows.m / 2;
    const count = @as(u64, 1) << @intCast(options.point.len);
    assert(count == rows.segments * half_m);
    const mark = arena.mark();
    defer arena.release(mark);
    const eq = arena.push(E, count);
    multilinear.eq_table_serial(options.point, eq);
    var sums: Sums = @splat(@splat(0));
    for (eq, 0..) |weight, k| {
        const segment = k / half_m;
        const r = 2 * (k % half_m) + 1;
        const high = rows.row(options.table, options.pads, segment, r);
        round.add(&sums, .{ high, high, high, high }, round.basis.to_poly(weight));
    }
    return round.basis.eval(&sums[0]);
}

/// When a claim coordinate `r` is zero, the claim is `h(0)` alone, so `h(1)` is summed directly
/// over the rows where that variable is `1`.
fn round_one_value(
    arena: *Arena,
    round: *const Round,
    options: struct {
        value: E,
        zero_value: E,
        r: E,
        table: []const u64,
        rows: Rows,
        pads: []const u64,
        point: []const E,
    },
) ?E {
    assert(options.rows.m >= 2);
    if (!options.r.equal(E.zero)) return null;
    assert(options.value.equal(options.zero_value));
    return value_at_one(arena, round, .{
        .table = options.table,
        .rows = options.rows,
        .pads = options.pads,
        .point = options.point,
    });
}

/// Emit one sumcheck round for `prove_rounds`.
fn table_round(
    arena: *Arena,
    state: *ProverState,
    round: *const Round,
    sumcheck: *Sumcheck,
    options: struct {
        values: Pair,
        r: E,
        table: []const u64,
        rows: Rows,
        pads: []const u64,
        point: []const E,
    },
) E {
    const one = round_one_value(arena, round, .{
        .value = sumcheck.value,
        .zero_value = options.values.zero,
        .r = options.r,
        .table = options.table,
        .rows = options.rows,
        .pads = options.pads,
        .point = options.point,
    });
    return sumcheck.round(state, .{
        .zero = options.values.zero,
        .one = one,
        .infinity = options.values.infinity,
        .r = options.r,
    });
}

/// Send the rounds after the skip, and write `T`, the table's last row in the standard basis:
/// the state at the bound pack and segment. Each pass folds one table into the other.
pub fn prove_rounds(pool: *Pool, arena: *Arena, state: *ProverState, options: struct {
    layer: *const Layer,
    claim: *const Claim,
    round: *const Round,
    tables: *const Tables,
    sumcheck: *Sumcheck,
    clock: *plan.Clock,
}, target: *[bits]E) void {
    const claim = options.claim;
    const sumcheck = options.sumcheck;
    const shape = options.layer.witness.shape;
    assert(sumcheck.point_count == skip.skip);
    var layout: Rows = .{
        .m = groups_per_block * shape.n_blocks(),
        .live = groups_per_block * options.layer.written(),
        .segments = @as(u64, 1) << @intCast(shape.segment_log()),
    };
    var source = options.tables.table;
    var dst = options.tables.half;
    var result = fill(pool, arena, options.round, .{
        .layer = options.layer,
        .claim = claim,
        .challenges = sumcheck.point[0..skip.skip],
        .tables = options.tables,
    });
    options.clock.lap(.tables);
    var bound: [2]E = undefined;
    var bound_count: u32 = 0;
    for (skip.skip..claim.point_count) |i| {
        bound[bound_count] = table_round(arena, state, options.round, sumcheck, .{
            .values = result.values,
            .r = claim.point[i],
            .table = source,
            .rows = layout,
            .pads = options.tables.pads,
            .point = claim.point[i + 1 .. claim.point_count],
        });
        bound_count += 1;
        // Only reuse `quad` when the next round's coordinate is non-zero; otherwise fold so
        // `source` is current for `value_at_one`.
        if (result.quad) |quad| {
            if (i + 1 < claim.point_count and !claim.point[i + 1].equal(E.zero)) {
                result = .{ .values = quad.at(bound[bound_count - 1]), .quad = null };
                continue;
            }
        }
        result = fold(pool, arena, options.round, .{
            .source = source,
            .from = layout,
            .dst = dst,
            .pads = options.tables.pads,
            .challenges = bound[0..bound_count],
            .point = claim.point[@min(i + 2, claim.point_count)..claim.point_count],
        });
        for (0..bound_count) |_| layout = layout.next();
        bound_count = 0;
        std.mem.swap([]u64, &source, &dst);
    }
    assert(layout.len() == 1);
    for (target, 0..) |*value, j| {
        value.* = options.round.basis.to_field(power.get(source, bits, @intCast(j)));
    }
}

/// The most `prove_rounds` pushes on the arena: the byte maps, then the largest pass's `eq`
/// table and each worker's quad of rows and sums.
pub fn arena_bytes(shape: witness.Shape, worker_count: u32) u64 {
    const workers: u64 = worker_count;
    const point = shape.pack_vars() + shape.segment_log() - skip.skip - 1;
    const scratch = plan.arena_bytes(u64, workers * 4 * row_words) +
        plan.arena_bytes(Sums, workers);
    const result = plan.arena_bytes(row_maps.RowMaps, 1) + plan.eq_arena_bytes(point) + scratch;
    assert(result > scratch);
    assert(workers >= 1);
    return result;
}

/// What a `Round` takes on the arena: the weights' split constants, the constant, and the
/// weights in the power basis, which the split reads.
pub fn round_arena_bytes() u64 {
    const result = plan.arena_bytes(u64, 3 * row_words) + 2 * plan.arena_bytes(u64, row_words);
    assert(result > 0);
    assert(result % Arena.alignment_bytes == 0);
    return result;
}
