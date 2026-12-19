//! A tall bus-GKR layer's sumcheck rounds two per pass on AVX2.
//!
//! Four rows sharing all but their two lowest index bits form a block. Each child of a block is
//! bilinear in those two bits, `Y1` the lowest:
//!
//!     V_c(Y1, Y2) = v_0 + Y1 (v_0 + v_1) + Y2 (v_0 + v_2) + Y1 Y2 (v_0 + v_1 + v_2 + v_3)
//!
//! One pass sums `P(Y1, Y2) = sum_q eq(q) prod_c V_c(Y1, Y2)` over blocks `q`, of degree four in
//! each variable. It gives the first round's message and, once the first challenge is drawn, the
//! second's. The next pass folds each block of four rows into one row at both challenges and sums
//! the next pair's polynomial from the L1-staged folded rows, reading a tall layer once every two
//! rounds instead of once per round and cutting DRAM writes by two thirds.
//!
//! Upstream: `crates/prover/lean_vm_core/src/gkr/two_rounds.rs` (upstream enables this only on
//! AVX-512; here it runs on AVX2 using 4-wide `prover_field` reductions and unreduced grid sums).

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const multilinear = @import("../primitives/multilinear.zig");
const lanes = @import("../primitives/lanes.zig");
const Pool = @import("../parallel/pool.zig");
const kernel = @import("../kernels/prover_field.zig");
const streaming = @import("../kernels/prover_stream.zig");
const gkr = @import("gkr.zig");
const assert = stdx.assert;
const E = field.E;
const E4 = lanes.ELanes(4);
const Acc4 = lanes.AccLanes(4);
const Element = kernel.Element;
const Unreduced = kernel.Unreduced;
const LayerTree = gkr.LayerTree;
const SplitEq = gkr.SplitEq;
const Runs = gkr.Runs;
const Range = gkr.Range;
const Pieces = gkr.Pieces;
const trees_count = gkr.trees_count;

/// Blocks (each 4 rows of 4 children) per task of a message-only pass.
const message_task_blocks = 128;
/// Output blocks (each 4 folded rows = 16 input rows) per task of a fold pass.
/// Staged folded rows are `4 * fold_task_blocks = 64` rows = 256 elements (6 KiB, L1-resident).
const fold_task_blocks = 16;
const fold_stage_rows = 4 * fold_task_blocks;
/// Minimum rows to use two-round passes instead of one-round passes.
pub const min_rows: u64 = 1 << 11;

comptime {
    assert(fold_stage_rows % 4 == 0);
    assert(min_rows >= 4);
}

/// Grid evaluations `P(x_i, y_j)` at `{0, 1, y, y + 1, inf}^2`, indexed `[y1_point][y2_point]`.
const Values = [5][5]E;
const Sums = [5][5]Unreduced;

/// The polynomial `P(Y1, Y2)` of two consecutive rounds, as coefficients `[y2_power][y1_power]`.
pub const RoundPair = struct {
    coeffs: [5][5]E,

    /// Interpolate `P(Y1, Y2)` from its values on `{0, 1, y, y + 1, inf}^2`.
    fn interpolate(values: Values) RoundPair {
        var in_y2: [5][5]E = undefined;
        for (&in_y2, values) |*dst, row| dst.* = coefficients(row);
        var coeffs: [5][5]E = undefined;
        for (&coeffs, 0..) |*row, m| {
            const col: [5]E = .{ in_y2[0][m], in_y2[1][m], in_y2[2][m], in_y2[3][m], in_y2[4][m] };
            row.* = coefficients(col);
        }
        assert(coeffs[0][0].equal(values[0][0]));
        assert(coeffs[4][4].equal(values[4][4]));
        return .{ .coeffs = coeffs };
    }

    /// First round's wire coefficients `[c1, c2, c3, c4]`, pairs weighted by `eq(p, Y2)`:
    /// `[X^k] = P_{0,k} + p * sum_{m >= 1} P_{m,k}`.
    pub fn first_round(pair: *const RoundPair, p: E) [4]E {
        var out: [4]E = undefined;
        for (&out, 1..) |*slot, k| {
            var upper = E.zero;
            for (1..5) |m| upper = upper.add(pair.coeffs[m][k]);
            slot.* = pair.coeffs[0][k].add(p.multiply(upper));
        }
        assert(out.len == 4);
        assert(pair.coeffs.len == 5);
        return out;
    }

    /// Second round's wire coefficients `[c1, c2, c3, c4]` once `Y1` is bound to `r`:
    /// `[Y2^m] = sum_k P_{m,k} * r^k`.
    pub fn second_round(pair: *const RoundPair, r: E) [4]E {
        var out: [4]E = undefined;
        for (&out, 1..) |*slot, m| {
            slot.* = multilinear.poly_eval(&pair.coeffs[m], r);
        }
        assert(out.len == 4);
        assert(pair.coeffs.len == 5);
        return out;
    }
};

const y_elem: E = .{ .c0 = 0, .c1 = 1, .c2 = 0 };
const y_plus_one: E = .{ .c0 = 1, .c1 = 1, .c2 = 0 };

/// Inverse of `[x, x^2, x^3]` at `x in {1, y, y + 1}` for recovering `(c1, c2, c3)`.
const middle_inv: [3][3]E = blk: {
    @setEvalBranchQuota(100_000);
    const xs = [3]E{ E.one, y_elem, y_plus_one };
    var m: [3][3]E = undefined;
    for (&m, xs) |*row, x| {
        const x2 = x.multiply(x);
        row.* = .{ x, x2, x2.multiply(x) };
    }
    var cof: [3][3]E = undefined;
    for (0..3) |i| {
        for (0..3) |j| {
            const r0 = (i + 1) % 3;
            const r1 = (i + 2) % 3;
            const c0 = (j + 1) % 3;
            const c1 = (j + 2) % 3;
            cof[i][j] = m[r0][c0].multiply(m[r1][c1]).add(m[r0][c1].multiply(m[r1][c0]));
        }
    }
    const det = m[0][0].multiply(cof[0][0])
        .add(m[0][1].multiply(cof[0][1]))
        .add(m[0][2].multiply(cof[0][2]));
    const inv = det.invert();
    var out: [3][3]E = undefined;
    for (0..3) |i| {
        for (0..3) |j| out[i][j] = cof[j][i].multiply(inv);
    }
    // Check M * M^-1 == I at comptime.
    for (0..3) |i| {
        for (0..3) |j| {
            var dot = E.zero;
            for (0..3) |k| dot = dot.add(m[i][k].multiply(out[k][j]));
            assert(dot.equal(if (i == j) E.one else E.zero));
        }
    }
    break :blk out;
};

const y_fourth: E = blk: {
    const y2 = y_elem.multiply(y_elem);
    break :blk y2.multiply(y2);
};
const y1_fourth: E = blk: {
    const y2 = y_plus_one.multiply(y_plus_one);
    break :blk y2.multiply(y2);
};

/// Recover `[c0, c1, c2, c3, c4]` from `[p(0), p(1), p(y), p(y + 1), c4]`.
fn coefficients(vals: [5]E) [5]E {
    const at0, const at1, const at_t, const at_t1, const lead = vals;
    const residual = [3]E{
        at1.add(at0).add(lead),
        at_t.add(at0).add(lead.multiply(y_fourth)),
        at_t1.add(at0).add(lead.multiply(y1_fourth)),
    };
    var mid: [3]E = undefined;
    for (&mid, middle_inv) |*slot, row| {
        slot.* = row[0].multiply(residual[0])
            .add(row[1].multiply(residual[1]))
            .add(row[2].multiply(residual[2]));
    }
    assert(mid.len == 3);
    assert(vals.len == 5);
    return .{ at0, mid[0], mid[1], mid[2], lead };
}

/// Multiplication by `y` in `E = K[y] / (y^3 + y + 1)`: one XOR.
inline fn mul_y(a: Element) Element {
    return .{ .c0 = a.c2, .c1 = a.c0 ^ a.c2, .c2 = a.c1 };
}

/// Evaluate quadratic `[a0, a1, a2]` at `{0, 1, y, y + 1, inf}`.
inline fn at_points(a: [3]Element) [5]Element {
    const high = a[1].add(a[2]);
    const at_t = a[0].add(mul_y(a[1].add(mul_y(a[2]))));
    return .{ a[0], a[0].add(high), at_t, at_t.add(high), a[2] };
}

/// Evaluate biquadratic `[y2_pow][y1_pow]` on `{0, 1, y, y + 1, inf}^2` as `[y1_pt][y2_pt]`.
inline fn on_grid(poly: [3][3]Element) [5][5]Element {
    var in_y1: [3][5]Element = undefined;
    inline for (0..3) |m| in_y1[m] = at_points(poly[m]);
    var grid: [5][5]Element = undefined;
    inline for (0..5) |i| grid[i] = at_points(.{ in_y1[0][i], in_y1[1][i], in_y1[2][i] });
    return grid;
}

/// Bilinear coefficients `[[v0, v0+v1], [v0+v2, v0+v1+v2+v3]]` of one child across 4 rows.
inline fn bilinear_child(v0: Element, v1: Element, v2: Element, v3: Element) [2][2]Element {
    const y1 = v0.add(v1);
    return .{ .{ v0, y1 }, .{ v0.add(v2), y1.add(v2).add(v3) } };
}

/// Product of two bilinear pairs `((a0,b0), (c0,d0))` batched into 4-wide and 2-wide `E` muls.
inline fn two_biquadratics(
    a: [2][2]Element,
    b: [2][2]Element,
    c: [2][2]Element,
    d: [2][2]Element,
) [2][3][3]Element {
    const as0 = a[0][0].add(a[1][0]);
    const as1 = a[0][1].add(a[1][1]);
    const bs0 = b[0][0].add(b[1][0]);
    const bs1 = b[0][1].add(b[1][1]);
    const cs0 = c[0][0].add(c[1][0]);
    const cs1 = c[0][1].add(c[1][1]);
    const ds0 = d[0][0].add(d[1][0]);
    const ds1 = d[0][1].add(d[1][1]);
    // 18 Karatsuba products across both biquadratics: 4x multiply4 + 1x multiply2.
    const m0 = kernel.multiply4(
        .{ a[0][0], a[0][1], a[0][0].add(a[0][1]), a[1][0] },
        .{ b[0][0], b[0][1], b[0][0].add(b[0][1]), b[1][0] },
    );
    const m1 = kernel.multiply4(
        .{ a[1][1], a[1][0].add(a[1][1]), as0, as1 },
        .{ b[1][1], b[1][0].add(b[1][1]), bs0, bs1 },
    );
    const m2 = kernel.multiply4(
        .{ as0.add(as1), c[0][0], c[0][1], c[0][0].add(c[0][1]) },
        .{ bs0.add(bs1), d[0][0], d[0][1], d[0][0].add(d[0][1]) },
    );
    const m3 = kernel.multiply4(
        .{ c[1][0], c[1][1], c[1][0].add(c[1][1]), cs0 },
        .{ d[1][0], d[1][1], d[1][0].add(d[1][1]), ds0 },
    );
    const m4 = kernel.multiply2(.{ cs1, cs0.add(cs1) }, .{ ds1, ds0.add(ds1) });
    const l_lo = [3]Element{ m0[0], m0[2].add(m0[0]).add(m0[1]), m0[1] };
    const l_hi = [3]Element{ m0[3], m1[1].add(m0[3]).add(m1[0]), m1[0] };
    const l_cr = [3]Element{ m1[2], m2[0].add(m1[2]).add(m1[3]), m1[3] };
    const r_lo = [3]Element{ m2[1], m2[3].add(m2[1]).add(m2[2]), m2[2] };
    const r_hi = [3]Element{ m3[0], m3[2].add(m3[0]).add(m3[1]), m3[1] };
    const r_cr = [3]Element{ m3[3], m4[1].add(m3[3]).add(m4[0]), m4[0] };
    return .{ finish_biquad(l_lo, l_hi, l_cr), finish_biquad(r_lo, r_hi, r_cr) };
}

inline fn finish_biquad(
    low: [3]Element,
    high: [3]Element,
    cross: [3]Element,
) [3][3]Element {
    return .{
        low,
        .{
            cross[0].add(low[0]).add(high[0]),
            cross[1].add(low[1]).add(high[1]),
            cross[2].add(low[2]).add(high[2]),
        },
        high,
    };
}

/// Load a block of 4 rows (`4 * q .. 4 * q + 4`), completing rows past `rows` with identity.
inline fn load_block(values: []const E, rows: u64, q: u64) [4][4]Element {
    assert(4 * q < rows);
    var out: [4][4]Element = undefined;
    inline for (0..4) |r| {
        if (4 * q + r < rows) {
            const base: usize = @intCast(4 * (4 * q + r));
            inline for (0..4) |c| out[r][c] = kernel.load(&values[base + c]);
        } else {
            out[r] = @splat(kernel.one);
        }
    }
    return out;
}

/// Evaluate quadratic `[a0, a1, a2]` of 4-lane vectors at `{0, 1, y, y + 1, inf}`.
inline fn at_points_e4(a: [3]E4) [5]E4 {
    const high = a[1].add(&a[2]);
    const at_t = a[0].add(&a[1].add(&a[2].mul_y()).mul_y());
    return .{ a[0], a[0].add(&high), at_t, at_t.add(&high), a[2] };
}

/// Evaluate biquadratic `[y2_pow][y1_pow]` on `{0, 1, y, y + 1, inf}^2` as flat `[25]E4`.
inline fn on_grid_e4(poly: [3][3]E4) [25]E4 {
    var in_y1: [3][5]E4 = undefined;
    inline for (0..3) |m| in_y1[m] = at_points_e4(poly[m]);
    var grid: [25]E4 = undefined;
    inline for (0..5) |i| {
        grid[5 * i ..][0..5].* = at_points_e4(.{ in_y1[0][i], in_y1[1][i], in_y1[2][i] });
    }
    return grid;
}

/// Product of two lines of `E4` by Karatsuba (3 multiplies).
inline fn line_product_e4(u: [2]E4, w: [2]E4) [3]E4 {
    const low = u[0].multiply(&w[0]);
    const high = u[1].multiply(&w[1]);
    const mid = u[0].add(&u[1]).multiply(&w[0].add(&w[1])).add(&low).add(&high);
    return .{ low, mid, high };
}

/// Product of two bilinear `E4` polynomials `[y2_pow][y1_pow]` (9 multiplies).
inline fn biquadratic_e4(a: [2][2]E4, b: [2][2]E4) [3][3]E4 {
    const low = line_product_e4(a[0], b[0]);
    const high = line_product_e4(a[1], b[1]);
    const cross = line_product_e4(
        .{ a[0][0].add(&a[1][0]), a[0][1].add(&a[1][1]) },
        .{ b[0][0].add(&b[1][0]), b[0][1].add(&b[1][1]) },
    );
    return .{
        low,
        .{
            cross[0].add(&low[0]).add(&high[0]),
            cross[1].add(&low[1]).add(&high[1]),
            cross[2].add(&low[2]).add(&high[2]),
        },
        high,
    };
}

/// Bilinear coefficients `[[v0, v0+v1], [v0+v2, v0+v1+v2+v3]]` of one child across 4 blocks.
inline fn bilinear_child_e4(v0: E4, v1: E4, v2: E4, v3: E4) [2][2]E4 {
    const y1 = v0.add(&v1);
    return .{ .{ v0, y1 }, .{ v0.add(&v2), y1.add(&v2).add(&v3) } };
}

/// Load children `child0` and `child0 + 1` of 4 consecutive full blocks (16 rows) into `[2][4]E4`.
inline fn load_pair_blocks(values: []const E, q: u64, comptime child0: u32) [2][4]E4 {
    const base: usize = @intCast(16 * q);
    var out: [2][4]E4 = undefined;
    inline for (0..2) |dc| {
        inline for (0..4) |r| {
            const off = 4 * r + child0 + dc;
            const slice = [4]E{
                values[base + off],
                values[base + 16 + off],
                values[base + 32 + off],
                values[base + 48 + off],
            };
            out[dc][r] = E4.from_array(&slice);
        }
    }
    return out;
}

/// Evaluate the product of two bilinear children on the 5x5 grid into `out`.
noinline fn grid_of_pair(a: *const [2][2]E4, b: *const [2][2]E4, out: *[25]E4) void {
    assert(a.len == 2);
    assert(out.len == 25);
    const poly = biquadratic_e4(a.*, b.*);
    out.* = on_grid_e4(poly);
}

/// Accumulate 25 unreduced 4-lane grid products into `sums` with zero register pressure from
/// polynomial setup.
noinline fn accum_grid(sums: *[25]Acc4, left: *const [25]E4, right: *const [25]E4) void {
    assert(sums.len == 25);
    assert(left.len == 25);
    for (sums, left, right) |*sum, *u, *w| {
        sum.* = sum.add(&u.multiply_unreduced(w));
    }
}

/// Add four blocks' 25 weighted grid evaluations into `sums` using 4-wide SoA lanes.
noinline fn add_four_blocks(values: []const E, q: u64, weight: *const E4, sums: *[25]Acc4) void {
    assert(16 * (q + 4) <= values.len);
    assert(sums.len == 25);
    const ab = load_pair_blocks(values, q, 0);
    const c0 = bilinear_child_e4(
        ab[0][0].multiply(weight),
        ab[0][1].multiply(weight),
        ab[0][2].multiply(weight),
        ab[0][3].multiply(weight),
    );
    const c1 = bilinear_child_e4(ab[1][0], ab[1][1], ab[1][2], ab[1][3]);
    var left: [25]E4 = undefined;
    grid_of_pair(&c0, &c1, &left);
    const cd = load_pair_blocks(values, q, 2);
    const c2 = bilinear_child_e4(cd[0][0], cd[0][1], cd[0][2], cd[0][3]);
    const c3 = bilinear_child_e4(cd[1][0], cd[1][1], cd[1][2], cd[1][3]);
    var right: [25]E4 = undefined;
    grid_of_pair(&c2, &c3, &right);
    accum_grid(sums, &left, &right);
}

/// Add one block's 25 weighted grid evaluations into `sums`, scaling child 0 by `weight`.
noinline fn add_block(v: [4][4]Element, weight: Element, sums: *Sums) void {
    assert(sums.len == 5);
    assert(v.len == 4);
    const w0 = kernel.multiply4(
        .{ v[0][0], v[1][0], v[2][0], v[3][0] },
        .{ weight, weight, weight, weight },
    );
    const c0 = bilinear_child(w0[0], w0[1], w0[2], w0[3]);
    const c1 = bilinear_child(v[0][1], v[1][1], v[2][1], v[3][1]);
    const c2 = bilinear_child(v[0][2], v[1][2], v[2][2], v[3][2]);
    const c3 = bilinear_child(v[0][3], v[1][3], v[2][3], v[3][3]);
    const quads = two_biquadratics(c0, c1, c2, c3);
    const left = on_grid(quads[0]);
    const right = on_grid(quads[1]);
    for (0..5) |i| {
        for (0..5) |j| {
            sums[i][j] = kernel.add_unreduced(
                sums[i][j],
                kernel.product_unreduced(left[i][j], right[i][j]),
            );
        }
    }
}

/// Reduce 25 4-lane sums and 25 scalar sums, scale by `high`, and add into `total`.
fn reduce_and_scale(
    sums4: *const [25]Acc4,
    sums1: *const Sums,
    high: Element,
    total: *Values,
) void {
    assert(sums4.len == 25);
    assert(total.len == 5);
    var combined: [25]Element = undefined;
    for (0..25) |k| {
        const s4 = sums4[k].sum();
        const s1 = kernel.reduce(sums1[k / 5][k % 5]);
        combined[k] = kernel.from(s4).add(s1);
    }
    var k: u32 = 0;
    while (k + 4 <= 25) : (k += 4) {
        const scaled = kernel.multiply4(.{ high, high, high, high }, combined[k..][0..4].*);
        inline for (0..4) |j| {
            const idx = k + j;
            total[idx / 5][idx % 5] = total[idx / 5][idx % 5].add(kernel.to(scaled[j]));
        }
    }
    total[4][4] = total[4][4].add(kernel.to(kernel.multiply(high, combined[24])));
}

/// Sum `eq(q) * P_q` over blocks `range`, grouping by SplitEq blocks to reduce once per block.
fn split_sum_blocks(
    weights: *const SplitEq,
    range: Range,
    rows: struct { values: []const E, count: u64, first_block: u64 },
) Values {
    const mask = (@as(u64, 1) << @intCast(weights.low_bits)) - 1;
    assert(range.start < range.end);
    assert(weights.low.len == mask + 1);
    const full_blocks = rows.count / 4;
    var total: Values = @splat(@splat(E.zero));
    var start = range.start;
    while (start < range.end) {
        const block = start >> @intCast(weights.low_bits);
        const end = @min(range.end, (block + 1) << @intCast(weights.low_bits));
        var sums4: [25]Acc4 = @splat(Acc4.zero);
        var sums1: Sums = @splat(@splat(kernel.unreduced_zero));
        var q = start;
        while (q + 4 <= end and (q - rows.first_block) + 4 <= full_blocks) : (q += 4) {
            const w4 = E4.load(weights.low[@intCast(q & mask)..][0..4]);
            add_four_blocks(rows.values, q - rows.first_block, &w4, &sums4);
        }
        while (q < end) : (q += 1) {
            const v = load_block(rows.values, rows.count, q - rows.first_block);
            const w = kernel.load(&weights.low[@intCast(q & mask)]);
            add_block(v, w, &sums1);
        }
        reduce_and_scale(&sums4, &sums1, kernel.load(&weights.high[@intCast(block)]), &total);
        start = end;
    }
    return total;
}

/// Fold blocks `range` of `values` at `(r0, r1)` using `eq(r0, r1)` weights (`w1, w2, w3`) with
/// one 4-lane reduction per block.
fn fold_blocks(
    values: []const E,
    rows: u64,
    range: Range,
    weights: [3]Element,
    target: []E,
) void {
    assert(target.len == 4 * (range.end - range.start));
    assert(4 * range.start < rows);
    const w1 = E4.splat(weights[0]);
    const w2 = E4.splat(weights[1]);
    const w3 = E4.splat(weights[2]);
    const full_blocks = rows / 4;
    for (range.start..range.end, 0..) |q, idx| {
        if (q < full_blocks) {
            const base: usize = @intCast(16 * q);
            const r0 = E4.load(values[base..][0..4]);
            const r1 = E4.load(values[base + 4 ..][0..4]);
            const r2 = E4.load(values[base + 8 ..][0..4]);
            const r3 = E4.load(values[base + 12 ..][0..4]);
            const acc = r0.add(&r1).multiply_unreduced(&w1)
                .add(&r0.add(&r2).multiply_unreduced(&w2))
                .add(&r0.add(&r3).multiply_unreduced(&w3));
            r0.add(&acc.reduce()).store(target[4 * idx ..][0..4]);
        } else {
            const v = load_block(values, rows, q);
            const r0 = E4.from_array(&v[0]);
            const r1 = E4.from_array(&v[1]);
            const r2 = E4.from_array(&v[2]);
            const r3 = E4.from_array(&v[3]);
            const acc = r0.add(&r1).multiply_unreduced(&w1)
                .add(&r0.add(&r2).multiply_unreduced(&w2))
                .add(&r0.add(&r3).multiply_unreduced(&w3));
            r0.add(&acc.reduce()).store(target[4 * idx ..][0..4]);
        }
    }
}

pub const PassOptions = struct {
    weights: ?*const SplitEq,
    /// When set, fold 4 rows -> 1 row at `[r0, r1]` first, then sum `weights` on folded blocks.
    fold: ?[2]E,
    only_tree: ?u32 = null,
};

fn fold_weights_of(fold: ?[2]E) [3]Element {
    const r = fold orelse return @splat(E.zero);
    const w3 = r[0].multiply(r[1]);
    assert(r.len == 2);
    assert(w3.equal(r[0].multiply(r[1])));
    return .{ kernel.from(r[0].add(w3)), kernel.from(r[1].add(w3)), kernel.from(w3) };
}

fn combine_partials(
    partials: []const PassJob.Partial,
    interpolate: bool,
) [trees_count]RoundPair {
    assert(partials.len >= 1);
    assert(partials.len <= Pool.workers_max);
    var totals: [trees_count]Values = @splat(@splat(@splat(E.zero)));
    for (partials) |*partial| {
        for (&totals, partial.values) |*dst, src| {
            for (dst, src) |*row, part| {
                for (row, part) |*cell, val| cell.* = cell.add(val);
            }
        }
    }
    var pairs: [trees_count]RoundPair = undefined;
    for (&pairs, totals) |*pair, total| {
        pair.* = if (interpolate) RoundPair.interpolate(total) else .{
            .coeffs = @splat(@splat(E.zero)),
        };
    }
    return pairs;
}

/// One two-round pass: either sums the next pair's `RoundPair`, or folds `(r0, r1)` (4 rows -> 1)
/// and optionally sums the following pair's `RoundPair` from the L1-staged folded rows.
pub fn pass(
    pool: *Pool,
    trees: *[trees_count]LayerTree,
    options: PassOptions,
) [trees_count]RoundPair {
    var job: PassJob = .{
        .trees = trees,
        .weights = options.weights,
        .fold_weights = fold_weights_of(options.fold),
        .fold = options.fold != null,
        .only_tree = options.only_tree,
        .task_units = if (options.fold != null) fold_task_blocks else message_task_blocks,
        .tasks_first = @splat(0),
        .identity = @splat(.none),
        .identity_blocks = @splat(.none),
        .partials = undefined,
    };
    var tasks: u64 = 0;
    var rows_total: u64 = 0;
    for (trees, 0..) |*tree, t| {
        if (options.only_tree) |only| if (t != only) continue;
        job.tasks_first[t] = tasks;
        tasks += stdx.div_ceil(job.units_of(tree), job.task_units);
        rows_total += tree.rows;
        job.identity[t] = tree.ones.coarsen(2);
        job.identity_blocks[t] = if (job.fold) job.identity[t].coarsen(2) else job.identity[t];
    }
    for (job.partials[0..pool.worker_count]) |*partial| {
        partial.values = @splat(@splat(@splat(E.zero)));
    }
    assert(tasks >= 1);
    assert(pool.worker_count <= Pool.workers_max);
    if (rows_total < min_rows) {
        job.run(0, .{ .start = 0, .end = tasks });
    } else {
        pool.for_each_range(tasks, &job, PassJob.run);
    }
    if (job.fold) {
        for (trees, 0..) |*tree, t| {
            if (options.only_tree) |only| if (t != only) continue;
            const new_rows = stdx.div_ceil(tree.rows, 4);
            const values = tree.values;
            tree.values = tree.spare;
            tree.spare = values;
            tree.rows = new_rows;
            tree.ones = tree.ones.coarsen(2);
        }
    }
    return combine_partials(job.partials[0..pool.worker_count], options.weights != null);
}

const PassJob = struct {
    trees: *[trees_count]LayerTree,
    weights: ?*const SplitEq,
    fold_weights: [3]Element,
    fold: bool,
    only_tree: ?u32,
    task_units: u64,
    tasks_first: [trees_count]u64,
    identity: [trees_count]Runs,
    identity_blocks: [trees_count]Runs,
    partials: [Pool.workers_max]Partial,

    const Partial = struct { values: [trees_count]Values align(64) };

    /// Output blocks of 4 rows the pass leaves (when folding) or input blocks (message-only).
    fn units_of(job: *const PassJob, tree: *const LayerTree) u64 {
        const rows = if (job.fold) stdx.div_ceil(tree.rows, 4) else tree.rows;
        assert(rows >= 1);
        return stdx.div_ceil(rows, 4);
    }

    fn run(job: *PassJob, worker: u32, range: Pool.Range) void {
        assert(worker < Pool.workers_max);
        var values = job.partials[worker].values;
        for (range.start..range.end) |task| {
            const t: u32 = job.only_tree orelse blk: {
                var idx: u32 = trees_count - 1;
                while (job.tasks_first[idx] > task) idx -= 1;
                break :blk idx;
            };
            const tree = &job.trees[t];
            const first = (task - job.tasks_first[t]) * job.task_units;
            const end = @min(first + job.task_units, job.units_of(tree));
            assert(first < end);
            const part = if (job.fold)
                job.fold_task(t, first, end)
            else
                job.message_task(t, first, end);
            for (&values[t], part) |*row, part_row| {
                for (row, part_row) |*cell, val| cell.* = cell.add(val);
            }
        }
        if (job.fold) streaming.fence();
        job.partials[worker].values = values;
    }

    fn message_task(job: *const PassJob, t: u32, first: u64, end: u64) Values {
        const weights = job.weights.?;
        const tree = &job.trees[t];
        assert(first < end);
        assert(4 * first < tree.rows);
        var total: Values = @splat(@splat(E.zero));
        var pieces: Pieces = .init(.{ .start = first, .end = end }, job.identity_blocks[t].slice());
        while (pieces.next()) |piece| {
            if (piece.ones) continue;
            const sum = split_sum_blocks(weights, piece.range, .{
                .values = tree.values,
                .count = tree.rows,
                .first_block = 0,
            });
            for (&total, sum) |*row, sum_row| {
                for (row, sum_row) |*cell, val| cell.* = cell.add(val);
            }
        }
        return total;
    }

    fn fold_task(job: *const PassJob, t: u32, first: u64, end: u64) Values {
        const tree = &job.trees[t];
        const new_rows = stdx.div_ceil(tree.rows, 4);
        const start_row = 4 * first;
        const end_row = @min(4 * end, new_rows);
        assert(start_row < end_row);
        assert(end_row - start_row <= fold_stage_rows);
        var stage: [4 * fold_stage_rows]E = undefined;
        var pieces: Pieces = .init(
            .{ .start = start_row, .end = end_row },
            job.identity[t].slice(),
        );
        while (pieces.next()) |piece| {
            const s0 = 4 * (piece.range.start - start_row);
            const s1 = 4 * (piece.range.end - start_row);
            const staged = stage[@intCast(s0)..@intCast(s1)];
            if (piece.ones) {
                @memset(staged, E.one);
                continue;
            }
            fold_blocks(tree.values, tree.rows, piece.range, job.fold_weights, staged);
        }
        var total: Values = @splat(@splat(E.zero));
        if (job.weights) |weights| {
            var block_pieces: Pieces = .init(
                .{ .start = first, .end = end },
                job.identity_blocks[t].slice(),
            );
            while (block_pieces.next()) |piece| {
                if (piece.ones) continue;
                const sum = split_sum_blocks(weights, piece.range, .{
                    .values = stage[0..@intCast(4 * (end_row - start_row))],
                    .count = end_row - start_row,
                    .first_block = first,
                });
                for (&total, sum) |*row, sum_row| {
                    for (row, sum_row) |*cell, val| cell.* = cell.add(val);
                }
            }
        }
        const length = 4 * (end_row - start_row);
        const target = tree.spare[@intCast(4 * start_row)..][0..@intCast(length)];
        streaming.copy(target, stage[0..@intCast(length)]);
        return total;
    }
};

test "prover: quartic grid interpolation recovers every coefficient" {
    const coeffs = [5]E{
        .{ .c0 = 3, .c1 = 5, .c2 = 7 },
        .{ .c0 = 11, .c1 = 13, .c2 = 17 },
        .{ .c0 = 19, .c1 = 23, .c2 = 29 },
        .{ .c0 = 31, .c1 = 37, .c2 = 41 },
        .{ .c0 = 43, .c1 = 47, .c2 = 53 },
    };
    const vals = [5]E{
        multilinear.poly_eval(&coeffs, E.zero),
        multilinear.poly_eval(&coeffs, E.one),
        multilinear.poly_eval(&coeffs, y_elem),
        multilinear.poly_eval(&coeffs, y_plus_one),
        coeffs[4],
    };
    const got = coefficients(vals);
    for (coeffs, got) |a, b| try std.testing.expect(a.equal(b));
}
