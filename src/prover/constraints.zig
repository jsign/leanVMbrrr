//! The table sumcheck: one sumcheck over every table, for its identities and its share of each
//! bus tree.
//!
//! Table `j`'s summand is one degree-two `Form` over its columns: its identities, each weighted
//! by its own power of `xi`, plus each tree's bus form (from `leaf.zig`), weighted by the tree's
//! power, which every table shares. Against `eq(zeta_{<tau_j}, .)` the identities sum to zero and
//! the bus forms to what the tables owe each tree, which the verifier derives from the GKR's leaf
//! claims: the batch's claim is never sent.
//!
//! The tables share one cube of `tau_max` variables, table `j` lifted by `prod_{k >= tau_j} X_k`,
//! which sums to one over the variables it does not use. Rounds bind `X_{tau_max - 1}` first, so
//! table `j` waits `tau_max - tau_j` rounds before it joins. Binding `X_m` to `Y`, a waiting table
//! adds `Y * k * sigma_j` (`k` the challenges so far, `sigma_j` its sum) and a joined one
//! `eq(zeta_m, Y) * p_j(Y)`, its summand's restriction, of degree two. The round polynomial is the
//! cubic `h(Y)`: the claim fixes its linear coefficient and the other three travel. Each table's
//! columns end on the nested point `chi_{<tau_j}`. The prover takes `sigma_j` from the first round
//! table `j` is active in, which reads no challenge: `eq` factors, so
//! `sigma_j = (1 + zeta_m) * p_j(0) + zeta_m * p_j(1)` at `m = tau_j - 1`.
//!
//! A summand is `constant + lin(v) + sum_g v[left_g] * right_g(v)`, its products grouped by a
//! shared column, so a table is held from its first round on as its few linear parts, folded as
//! E columns, rather than as every column it reads. Its first round reads the K columns once, and
//! writes its message and its unfolded state (`expand`); every later round folds the state and
//! writes the next round's message in the same pass (`fold_and_message`). Both run on eight rows
//! at a time, in the field lanes.
//!
//! Memory: the eq table and every joined table's state are pushed on the arena, and released
//! before the column evaluations. The claims go into a `TableClaims` the caller owns.
//!
//! Upstream: `crates/prover/lean_vm_core/src/constraints.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const field = @import("../field.zig");
const multilinear = @import("../primitives/multilinear.zig");
const lanes = @import("../primitives/lanes.zig");
const verifier_layout = @import("../verifier/layout.zig");
const ProverState = @import("transcript.zig");
const Pool = @import("../parallel/pool.zig");
const Arena = @import("../memory/arena.zig");
const pcs = @import("../pcs/pcs.zig");
const eq = @import("eq.zig");
const dot = @import("../kernels/prover_dot.zig");
const assert = stdx.assert;
const K = field.K;
const E = field.E;
const K8 = lanes.K8;
const E8 = lanes.E8;
const Acc8 = lanes.Acc8;

const tables_count = verifier_layout.tables_count;
pub const width_max = verifier_layout.table_width_max;
/// The most distinct products a table's summand has: its flushes' monomials, and its identities'.
pub const products_max = verifier_layout.monomials_max + verifier_layout.constraints_max;
/// The most groups of products sharing a column.
const groups_max = width_max;
/// The most columns of a table's state: the linear part, then each group's two.
const state_width_max = 1 + 2 * groups_max;
/// Rows of a block, the lanes' width.
const block_rows = lanes.width;
/// Blocks per task of `expand`, which reads a task's rows in both halves one column at a time:
/// the columns start at multiples of their power-of-two length, so a block's rows across them
/// share cache sets. Long enough runs of each column that a task's reads stream, with the next
/// task's prefetched. Upstream: `TASK_BLOCKS`, 16.
const expand_task_blocks = 64;
/// Blocks per quarter per task of `fold_and_message`, which reads four quarters: few enough
/// that the middle rounds still spread over the pool. Upstream: `FOLD_BLOCKS`.
const fold_task_blocks = 32;
/// Tasks below which a pass stays on the calling thread.
const serial_tasks_below = 4;

comptime {
    assert(block_rows == 8);
    assert(state_width_max >= 1 + 2 * products_max or groups_max >= 1);
}

/// A degree-two form over one table's columns:
/// `constant + sum_c linear[c] * col_c + sum weight * col_left * col_right` over `products`, in the
/// table's local column indexes. Two products of one pair are one. Upstream: `Form`.
pub const Form = struct {
    constant: E,
    linear: [width_max]E,
    products: [products_max]Product,
    products_count: u32,
    width: u32,

    pub const Product = struct { left: u32, right: u32, weight: E };

    /// The zero form over `width` columns. Upstream: `Form::new`.
    pub fn init(target: *Form, width: u32) void {
        assert(width > 0);
        assert(width <= width_max);
        target.constant = E.zero;
        target.linear = @splat(E.zero);
        target.products_count = 0;
        target.width = width;
    }

    pub fn add_linear(form: *Form, column: u32, weight: E) void {
        assert(form.width <= width_max);
        assert(column < form.width);
        form.linear[column] = form.linear[column].add(weight);
    }

    /// Add `weight * col_a * col_b`, which is symmetric in the two.
    pub fn add_product(form: *Form, a: u32, b: u32, weight: E) void {
        assert(a < form.width);
        assert(b < form.width);
        const left = @min(a, b);
        const right = @max(a, b);
        for (form.products[0..form.products_count]) |*product| {
            if (product.left != left or product.right != right) continue;
            product.weight = product.weight.add(weight);
            return;
        }
        assert(form.products_count < products_max);
        form.products[form.products_count] = .{ .left = left, .right = right, .weight = weight };
        form.products_count += 1;
    }

    /// `form += weight * source`, over the same columns. Upstream: `Form::scaled` and `Form::sum`.
    pub fn add_scaled(form: *Form, source: *const Form, weight: E) void {
        assert(form.width == source.width);
        assert(source.products_count <= products_max);
        form.constant = form.constant.add(weight.multiply(source.constant));
        for (form.linear[0..form.width], source.linear[0..form.width]) |*slot, value| {
            slot.* = slot.add(weight.multiply(value));
        }
        for (source.products[0..source.products_count]) |product| {
            form.add_product(product.left, product.right, weight.multiply(product.weight));
        }
    }

    /// The form at one row, `values` the columns' values there. Upstream: `Form::eval`.
    pub fn evaluate(form: *const Form, values: []const E) E {
        assert(values.len == form.width);
        assert(form.products_count <= products_max);
        var result = form.constant;
        for (form.linear[0..form.width], values) |weight, value| {
            result = result.add(weight.multiply(value));
        }
        for (form.products[0..form.products_count]) |product| {
            const value = values[product.left].multiply(values[product.right]);
            result = result.add(product.weight.multiply(value));
        }
        return result;
    }
};

/// One table in the batch. Upstream: `Air`.
pub const Air = struct {
    tau: u32,
    /// Its committed columns, `2^tau` values each, read in place.
    columns: []const []const K,
    /// Its summand.
    form: *const Form,
};

/// Every table's columns at its point `chi_{<tau_j}`, table after table: the table sumcheck's
/// claims. Upstream: a `Claims` per table.
pub const TableClaims = struct {
    chi: [constants.table_log_max]E,
    chi_count: u32,
    taus: [tables_count]u32,
    evaluations: [verifier_layout.table_columns_count]E,

    /// Table `table`'s point.
    pub fn point(claims: *const TableClaims, table: u32) []const E {
        assert(table < tables_count);
        assert(claims.taus[table] <= claims.chi_count);
        return claims.chi[0..claims.taus[table]];
    }

    /// Table `table`'s columns at its point.
    pub fn values(claims: *const TableClaims, table: u32) []const E {
        assert(table < tables_count);
        const bases = verifier_layout.global_column_bases;
        const base = bases[table] - verifier_layout.global_columns_count;
        assert(base + verifier_layout.table_widths[table] <= claims.evaluations.len);
        return claims.evaluations[base..][0..verifier_layout.table_widths[table]];
    }
};

/// Where each table's range of `xi` powers starts, given each one's identity count.
/// Upstream: `xi_offsets`.
pub fn xi_offsets(identities_counts: [tables_count]u32) [tables_count]u32 {
    var offsets: [tables_count]u32 = undefined;
    var offset: u32 = 0;
    for (&offsets, identities_counts) |*start, count| {
        start.* = offset;
        offset += count;
    }
    assert(offsets[0] == 0);
    assert(offset >= offsets[tables_count - 1]);
    return offsets;
}

/// A term of a linear form: a column and its weight.
const Linear = struct { column: u32, weight: E };

/// A `Form` as the rounds read it: `P(v) = constant + lin(v) + sum_g v[left_g] * right_g(v)`,
/// its products grouped by a greedy vertex cover: the column with the most products left
/// becomes a group's left factor. The `right_g` and `lin` are linear, so a joined table folds
/// them as single E columns: its state is `[lin, left_0, right_0, left_1, right_1, ...]`.
/// Upstream: `Form`.
const Summand = struct {
    constant: E,
    lin: [width_max]Linear,
    lin_count: u32,
    /// Group `g`'s right terms are `rights[group_starts[g]..group_starts[g + 1]]`.
    lefts: [groups_max]u32,
    group_starts: [groups_max + 1]u32,
    groups_count: u32,
    rights: [products_max]Linear,
    /// The terms of `lin`, then of the rights, as the dot kernel reads them.
    lin_weights: [width_max]E,
    lin_columns: [width_max]u32,
    right_weights: [products_max]E,
    right_columns: [products_max]u32,
    /// Every column a term reads, ascending.
    used: [width_max]u32,
    used_count: u32,
    width: u32,

    fn init(target: *Summand, form: *const Form) void {
        assert(form.width <= width_max);
        target.constant = form.constant;
        target.width = form.width;
        target.lin_count = 0;
        for (form.linear[0..form.width], 0..) |weight, column| {
            if (weight.equal(E.zero)) continue;
            target.lin[target.lin_count] = .{ .column = @intCast(column), .weight = weight };
            target.lin_count += 1;
        }
        var edges: [products_max]Form.Product = undefined;
        var edges_count: u32 = 0;
        for (form.products[0..form.products_count]) |product| {
            if (product.weight.equal(E.zero)) continue;
            edges[edges_count] = product;
            edges_count += 1;
        }
        target.groups_count = 0;
        var rights_count: u32 = 0;
        // Each group takes at least one edge.
        for (0..products_max + 1) |_| {
            if (edges_count == 0) break;
            const left = most_products(edges[0..edges_count], form.width);
            target.lefts[target.groups_count] = left;
            target.group_starts[target.groups_count] = rights_count;
            target.groups_count += 1;
            var kept: u32 = 0;
            for (edges[0..edges_count]) |edge| {
                if (edge.left != left and edge.right != left) {
                    edges[kept] = edge;
                    kept += 1;
                    continue;
                }
                const partner = if (edge.left == left) edge.right else edge.left;
                target.rights[rights_count] = .{ .column = partner, .weight = edge.weight };
                rights_count += 1;
            }
            edges_count = kept;
        }
        assert(edges_count == 0);
        target.group_starts[target.groups_count] = rights_count;
        target.init_used();
    }

    /// The columns the terms read, ascending, each once.
    fn init_used(target: *Summand) void {
        var reads: [width_max]bool = @splat(false);
        for (target.lin[0..target.lin_count]) |term| reads[term.column] = true;
        for (target.lefts[0..target.groups_count]) |left| reads[left] = true;
        const rights = target.rights[0..target.group_starts[target.groups_count]];
        for (rights) |term| reads[term.column] = true;
        target.used_count = 0;
        for (reads[0..target.width], 0..) |read, column| {
            if (!read) continue;
            target.used[target.used_count] = @intCast(column);
            target.used_count += 1;
        }
        for (target.lin[0..target.lin_count], 0..) |term, t| {
            target.lin_weights[t] = term.weight;
            target.lin_columns[t] = term.column;
        }
        for (rights, 0..) |term, t| {
            target.right_weights[t] = term.weight;
            target.right_columns[t] = term.column;
        }
        assert(target.used_count <= target.width);
        assert(target.groups_count <= groups_max);
    }

    /// If greedy cover exceeded a table's static vertex-cover bound (possible in theory if zeroed
    /// edges alter tie-breaking), rebuild the groups using the static monomial cover first so the
    /// arena bound always holds.
    fn clamp_to_cover(
        target: *Summand,
        form: *const Form,
        cover: []const u32,
        bound: u32,
    ) void {
        assert(bound <= groups_max);
        if (target.groups_count <= bound) return;
        var edges: [products_max]Form.Product = undefined;
        var edges_count: u32 = 0;
        for (form.products[0..form.products_count]) |product| {
            if (product.weight.equal(E.zero)) continue;
            edges[edges_count] = product;
            edges_count += 1;
        }
        target.groups_count = 0;
        var rights_count: u32 = 0;
        for (cover) |left| {
            if (edges_count == 0) break;
            var matched: u32 = 0;
            var kept: u32 = 0;
            for (edges[0..edges_count]) |edge| {
                if (edge.left != left and edge.right != left) {
                    edges[kept] = edge;
                    kept += 1;
                    continue;
                }
                const partner = if (edge.left == left) edge.right else edge.left;
                target.rights[rights_count + matched] = .{
                    .column = partner,
                    .weight = edge.weight,
                };
                matched += 1;
            }
            if (matched == 0) continue;
            target.lefts[target.groups_count] = left;
            target.group_starts[target.groups_count] = rights_count;
            target.groups_count += 1;
            rights_count += matched;
            edges_count = kept;
        }
        for (0..products_max + 1) |_| {
            if (edges_count == 0) break;
            const left = most_products(edges[0..edges_count], form.width);
            target.lefts[target.groups_count] = left;
            target.group_starts[target.groups_count] = rights_count;
            target.groups_count += 1;
            var kept: u32 = 0;
            for (edges[0..edges_count]) |edge| {
                if (edge.left != left and edge.right != left) {
                    edges[kept] = edge;
                    kept += 1;
                    continue;
                }
                const partner = if (edge.left == left) edge.right else edge.left;
                target.rights[rights_count] = .{ .column = partner, .weight = edge.weight };
                rights_count += 1;
            }
            edges_count = kept;
        }
        assert(edges_count == 0);
        assert(target.groups_count <= bound);
        target.group_starts[target.groups_count] = rights_count;
        target.init_used();
    }

    fn group_rights(summand: *const Summand, group: u32) []const Linear {
        assert(group < summand.groups_count);
        const start = summand.group_starts[group];
        const end = summand.group_starts[group + 1];
        assert(start < end);
        return summand.rights[start..end];
    }

    /// Columns of the state: `lin`, then `left_g` and `right_g` per group.
    fn state_width(summand: *const Summand) u32 {
        assert(summand.groups_count <= groups_max);
        const result = 1 + 2 * summand.groups_count;
        assert(result <= state_width_max);
        return result;
    }
};

/// The column with the most products among `edges`, a square counted once; the last of equals.
fn most_products(edges: []const Form.Product, width: u32) u32 {
    assert(edges.len > 0);
    assert(width <= width_max);
    var degrees: [width_max]u32 = @splat(0);
    for (edges) |edge| {
        degrees[edge.left] += 1;
        if (edge.left != edge.right) degrees[edge.right] += 1;
    }
    var best: u32 = 0;
    for (degrees[0..width], 0..) |degree, column| {
        if (degree >= degrees[best]) best = @intCast(column);
    }
    assert(degrees[best] > 0);
    return best;
}

/// One table of the batch, and what the rounds have made of it. Upstream: `Table`.
const Table = struct {
    tau: u32,
    /// Its factor: the challenges it waited, then `eq(zeta_m, chi_m)` of each round since it
    /// joined.
    weight: E,
    summand: Summand,
    columns: []const []const K,
    /// From its first active round: per block of eight rows its state columns side by side,
    /// `state[block * state_width + c]`, the blocks below the round's half first, then those
    /// above. Below eight rows a half, one vector per column holds every row.
    state: []E8,
    joined: bool,
    /// The next round's message, which the last fold built.
    next_message: ?[2]E,

    fn init(target: *Table, air: *const Air) void {
        target.* = .{
            .tau = air.tau,
            .weight = E.one,
            .summand = undefined,
            .columns = air.columns,
            .state = &.{},
            .joined = false,
            .next_message = null,
        };
        target.summand.init(air.form);
        assert(target.summand.width == air.columns.len);
        assert(target.tau <= constants.table_log_max);
    }
};

/// The state's vectors of a table of `2^tau` rows and `width` state columns.
fn state_vectors(tau: u32, width: u32) u64 {
    assert(tau >= 1);
    assert(width <= state_width_max);
    const rows = @as(u64, 1) << @intCast(tau);
    return @max(1, rows / block_rows) * width;
}

/// Prove what every table's summand sums to against `eq(zeta_{<tau}, .)`, as one sumcheck over
/// `tau_max` variables, the eq point `zeta` the bus GKR's. Writes each table's column claims.
/// Upstream: `prove`.
pub fn prove(
    context: *const pcs.Context,
    airs: *const [tables_count]Air,
    zeta: []const E,
    target: *TableClaims,
) void {
    var n: u32 = 0;
    for (airs) |*air| n = @max(n, air.tau);
    // The eq point covers the tallest table, which has at least two variables.
    assert(zeta.len >= n);
    assert(n >= 1);
    const arena = context.arena;
    const mark = arena.mark();
    defer arena.release(mark);
    const tables = arena.push(Table, tables_count);
    inline for (0..tables_count) |index| {
        assert(airs[index].columns.len == verifier_layout.table_widths[index]);
        tables[index].init(&airs[index]);
        const cover = comptime table_monomial_cover(index);
        tables[index].summand.clamp_to_cover(
            airs[index].form,
            cover.vertices[0..cover.count],
            comptime table_groups_bound(index),
        );
    }
    var eqr: []E = arena.push(E, @as(u64, 1) << @intCast(n - 1));
    multilinear.eq_table(context.pool, arena, zeta[0 .. n - 1], eqr);
    // The states die with the rounds: the evaluations read the columns.
    const states_mark = arena.mark();
    var sumcheck: Sumcheck = .{ .claim = E.zero, .slope = E.zero };
    var m = n;
    while (m > 0) {
        m -= 1;
        // The joined tables' `p(Y)`: an endpoint and its quadratic coefficient.
        var p: [2]E = @splat(E.zero);
        for (tables) |*table| {
            if (table.tau <= m) continue;
            const message = table_message(context, table, .{
                .eqr = eqr,
                .m = m,
                .zeta = zeta[m],
                .slope = &sumcheck.slope,
            });
            p[0] = p[0].add(table.weight.multiply(message[0]));
            p[1] = p[1].add(table.weight.multiply(message[1]));
        }
        if (m > 0) eqr = multilinear.shrink_eq_high(eqr);
        const r = sumcheck.round(context.state, p, zeta[m]);
        target.chi[m] = r;
        for (tables) |*table| {
            if (table.tau <= m) {
                table.weight = table.weight.multiply(r);
                continue;
            }
            table.weight = table.weight.multiply(E.one.add(zeta[m]).add(r));
            // The last round's fold is never read: the claims come from the columns.
            if (m > 0) table_bind(context.pool, table, .{
                .r = r,
                .m = m,
                .eqr = eqr,
                .at_one = zeta[m - 1].equal(E.zero),
            });
        }
    }
    arena.release(states_mark);
    target.chi_count = n;
    evaluations(context, airs, target);
}

/// The running claim, and the waiting tables' slope `u = k * sum sigma`. Both start at zero, not
/// at the target `sum sigma` over every table: they then sit `k * target` off, and only
/// `claim + u` reaches a sent coefficient, the linear one not being sent, so the offset cancels.
/// A joining table's `sigma` leaves `u`.
const Sumcheck = struct {
    claim: E,
    slope: E,

    /// Send the round polynomial, take the challenge, and move the claim to it.
    fn round(sumcheck: *Sumcheck, state: *ProverState, p: [2]E, zeta: E) E {
        const h = round_polynomial(p, .{
            .zeta = zeta,
            .claim = sumcheck.claim,
            .slope = sumcheck.slope,
        });
        // The claim fixes the linear coefficient: `h(0) + h(1)` is the claim.
        const ends = multilinear.poly_eval(&h, E.zero).add(multilinear.poly_eval(&h, E.one));
        assert(ends.equal(sumcheck.claim));
        state.add_round_poly(&h, false);
        const r = state.sample();
        sumcheck.claim = multilinear.poly_eval(&h, r);
        sumcheck.slope = sumcheck.slope.multiply(r);
        assert(h[3].equal(p[1]));
        return r;
    }
};

/// The round polynomial `h(Y) = eq(zeta, Y) * p(Y) + Y * u`, `eq(zeta, Y) = 1 + zeta + Y`, from
/// `p`'s endpoint at `0` (at `1` when `zeta = 0`) and its quadratic coefficient: the claim
/// `h(0) + h(1) = (1 + zeta) * p(0) + zeta * p(1) + u` gives the other. Upstream:
/// `round_polynomial`.
fn round_polynomial(p: [2]E, at: struct { zeta: E, claim: E, slope: E }) [4]E {
    const end = p[0];
    const quadratic = p[1];
    const eq0 = E.one.add(at.zeta);
    const offset = at.claim.add(at.slope);
    var p0 = end;
    var p1 = offset.add(eq0.multiply(end)).multiply(at.zeta.invert());
    if (at.zeta.equal(E.zero)) {
        p0 = offset;
        p1 = end;
    }
    // `p(Y) = p0 + (p0 + p1 + quadratic) Y + quadratic Y^2`, and `h1 = claim + h2 + h3`.
    const h2 = eq0.multiply(quadratic).add(p0).add(p1).add(quadratic);
    const result = [4]E{ eq0.multiply(p0), at.claim.add(h2).add(quadratic), h2, quadratic };
    assert(result[3].equal(quadratic));
    assert(result[2].equal(h2));
    return result;
}

const MessageInput = struct {
    eqr: []const E,
    /// The round binds variable `m`, of weight `half = 2^m`.
    m: u32,
    zeta: E,
    slope: *E,
};

/// `[sum_i eqr[i] * P(end_i), sum_i eqr[i] * Q(lo_i + hi_i)]` for the round binding variable `m`:
/// `P` the summand, `Q` its quadratic part, `lo` and `hi` the rows `i` and `i + half`, `end` the
/// upper ones when `zeta_m = 0`. The first round a table is active expands its state, and adds
/// the table's `weight * sigma` to `u`; every later one was built by the fold before it.
/// Upstream: `Table::message`.
fn table_message(context: *const pcs.Context, table: *Table, input: MessageInput) [2]E {
    const half = @as(u64, 1) << @intCast(input.m);
    assert(input.eqr.len == half);
    if (table.next_message) |message| {
        assert(table.joined);
        table.next_message = null;
        return message;
    }
    assert(!table.joined);
    assert(input.m + 1 == table.tau);
    const width = table.summand.state_width();
    table.state = context.arena.push(E8, state_vectors(table.tau, width));
    table.joined = true;
    const sums = expand(context, table, input.eqr);
    const p0 = sums[0];
    const p1 = sums[1];
    const sigma = E.one.add(input.zeta).multiply(p0).add(input.zeta.multiply(p1));
    input.slope.* = input.slope.add(table.weight.multiply(sigma));
    return .{ if (input.zeta.equal(E.zero)) p1 else p0, sums[2] };
}

const BindInput = struct {
    r: E,
    /// The round bound variable `m > 0`, of weight `half = 2^m`.
    m: u32,
    /// The next round's eq table and endpoint.
    eqr: []const E,
    at_one: bool,
};

/// Bind variable `m` to `r`, folding the state, and build the next round's message on the way.
/// Upstream: `Table::bind`.
fn table_bind(pool: *Pool, table: *Table, input: BindInput) void {
    assert(table.joined);
    assert(input.m > 0);
    assert(input.m < table.tau);
    const half = @as(u64, 1) << @intCast(input.m);
    assert(input.eqr.len * 2 == half);
    table.next_message = fold_and_message(pool, table, .{
        .r = input.r,
        .half = half,
        .eqr = input.eqr,
        .at_one = input.at_one,
    });
    if (half >= 2 * block_rows) {
        table.state = table.state[0 .. table.state.len / 2];
    } else if (half == block_rows) {
        table.state = table.state[0 .. table.state.len / 2];
    }
}

/// A table's message from its accumulated terms: the eq weights sum to one, so the form's constant
/// enters the endpoint once. Upstream: `finish`.
fn finish(sums: *const [2]Acc8, constant: E) [2]E {
    assert(sums.len == 2);
    const result = [2]E{ sums[0].sum().add(constant), sums[1].sum() };
    assert(result.len == 2);
    return result;
}

/// A block's state entries from its K values: `lin`, then per group `left` embedded and `right`.
/// Upstream: `entries` of `expand`.
inline fn entries(summand: *const Summand, values: []const K8, out: []E8) void {
    assert(out.len == summand.state_width());
    comptime assert(@sizeOf(K8) == @sizeOf([dot.rows]u64));
    const words: []const [dot.rows]u64 = @ptrCast(values);
    const count = summand.lin_count;
    var lin_rows: [dot.rows]E = undefined;
    dot.dot8(summand.lin_weights[0..count], summand.lin_columns[0..count], words, &lin_rows);
    out[0] = E8.from_array(&lin_rows);
    for (summand.lefts[0..summand.groups_count], 0..) |left, group| {
        const start = summand.group_starts[group];
        const end = summand.group_starts[group + 1];
        out[1 + 2 * group] = E8.from_k(&values[left]);
        var right_rows: [dot.rows]E = undefined;
        const weights = summand.right_weights[start..end];
        dot.dot8(weights, summand.right_columns[start..end], words, &right_rows);
        out[2 + 2 * group] = E8.from_array(&right_rows);
    }
}

/// The first round a table is active: its state over all its rows, unfolded, and its message with
/// both endpoints, `[p(0), p(1), quadratic]`, in one pass over the K columns, which no later round
/// reads. Upstream: `expand`.
fn expand(context: *const pcs.Context, table: *const Table, eqr: []const E) [3]E {
    const half = eqr.len;
    const summand = &table.summand;
    assert(table.columns[0].len == 2 * half);
    const arena = context.arena;
    const mark = arena.mark();
    defer arena.release(mark);
    if (half < block_rows) return expand_small(table, eqr);
    const pool = context.pool;
    const blocks = half / block_rows;
    const tasks = stdx.div_ceil(blocks, expand_task_blocks);
    const columns: u64 = table.columns.len;
    var job: ExpandJob = .{
        .table = table,
        .eqr = eqr,
        .values = arena.push(K8, pool.worker_count * 2 * columns * expand_task_blocks),
        .sums = arena.push([3]Acc8, pool.worker_count),
    };
    @memset(job.sums, @splat(Acc8.zero));
    if (tasks < serial_tasks_below) {
        job.run(0, .{ .start = 0, .end = tasks });
    } else {
        pool.for_each_range(tasks, &job, ExpandJob.run);
    }
    var total: [3]Acc8 = @splat(Acc8.zero);
    for (job.sums) |*sums| {
        for (&total, sums) |*sum, *part| sum.* = sum.add(part);
    }
    const constant = summand.constant;
    return .{ total[0].sum().add(constant), total[1].sum().add(constant), total[2].sum() };
}

const ExpandJob = struct {
    table: *const Table,
    eqr: []const E,
    /// Per worker, a task's K values: per block, the lower rows' columns then the upper rows'.
    values: []K8,
    /// Per worker, the sums of `P(lo)`, `P(hi)` and `Q(lo + hi)` against the eq weights.
    sums: [][3]Acc8,

    fn run(job: *ExpandJob, worker: u32, range: Pool.Range) void {
        const columns: u64 = job.table.columns.len;
        const scratch = job.values[worker * 2 * columns * expand_task_blocks ..][0 .. 2 *
            columns * expand_task_blocks];
        const half = job.eqr.len;
        const blocks = half / block_rows;
        assert(range.end <= stdx.div_ceil(blocks, expand_task_blocks));
        for (range.start..range.end) |task| {
            const first = task * expand_task_blocks;
            const count = @min(expand_task_blocks, blocks - first);
            // The next task's rows, a few hundred short runs the hardware does not follow.
            if (task + 1 < range.end) job.prefetch(first + count);
            job.load(scratch, first, count);
            for (0..count) |b| {
                const values = scratch[b * 2 * columns ..][0 .. 2 * columns];
                job.block(first + b, values, &job.sums[worker]);
            }
        }
    }

    /// Start fetching the K values of the task from block `first`.
    fn prefetch(job: *const ExpandJob, first: u64) void {
        const half = job.eqr.len;
        const blocks = half / block_rows;
        assert(first < blocks);
        const count = @min(expand_task_blocks, blocks - first);
        const summand = &job.table.summand;
        for (summand.used[0..summand.used_count]) |c| {
            const column = job.table.columns[c];
            assert(column.len == 2 * half);
            for (0..count) |b| {
                const row = (first + b) * block_rows;
                @prefetch(&column[row], .{});
                @prefetch(&column[row + half], .{});
            }
        }
    }

    /// The K values of `count` blocks from `first`, one column at a time.
    fn load(job: *const ExpandJob, scratch: []K8, first: u64, count: u64) void {
        const columns: u64 = job.table.columns.len;
        const half = job.eqr.len;
        assert(count <= expand_task_blocks);
        const summand = &job.table.summand;
        for (summand.used[0..summand.used_count]) |c| {
            const column = job.table.columns[c];
            assert(column.len == 2 * half);
            for (0..count) |b| {
                const row = (first + b) * block_rows;
                const slots = scratch[b * 2 * columns ..][0 .. 2 * columns];
                slots[c] = K8.load(column[row..][0..block_rows]);
                slots[columns + c] = K8.load(column[row + half ..][0..block_rows]);
            }
        }
    }

    /// One block's state entries in both halves, and its terms of the message.
    fn block(job: *const ExpandJob, index: u64, values: []const K8, sums: *[3]Acc8) void {
        const summand = &job.table.summand;
        const width = summand.state_width();
        const columns = job.table.columns.len;
        const blocks = job.eqr.len / block_rows;
        assert(values.len == 2 * columns);
        const low_k = values[0..columns];
        const high_k = values[columns..];
        const low = job.table.state[index * width ..][0..width];
        const high = job.table.state[(blocks + index) * width ..][0..width];
        entries(summand, low_k, low);
        entries(summand, high_k, high);
        var p0 = Acc8.zero;
        var p1 = Acc8.zero;
        var slope = Acc8.zero;
        for (summand.lefts[0..summand.groups_count], 0..) |left, group| {
            const right_low = &low[2 + 2 * group];
            const right_high = &high[2 + 2 * group];
            p0 = p0.add(&right_low.multiply_k_unreduced(&low_k[left]));
            p1 = p1.add(&right_high.multiply_k_unreduced(&high_k[left]));
            const left_sum = low_k[left].add(&high_k[left]);
            slope = slope.add(&right_low.add(right_high).multiply_k_unreduced(&left_sum));
        }
        const weights = E8.load(job.eqr[index * block_rows ..][0..block_rows]);
        const end_low = p0.reduce().add(&low[0]);
        const end_high = p1.reduce().add(&high[0]);
        sums[0] = sums[0].add(&end_low.multiply_unreduced(&weights));
        sums[1] = sums[1].add(&end_high.multiply_unreduced(&weights));
        sums[2] = sums[2].add(&slope.reduce().multiply_unreduced(&weights));
    }
};

/// `expand` below eight rows per half: one vector per column holds both halves, padded with
/// zeros. Upstream: the small arm of `expand`.
fn expand_small(table: *const Table, eqr: []const E) [3]E {
    const half = eqr.len;
    assert(half < block_rows);
    const summand = &table.summand;
    var values: [width_max]K8 = undefined;
    for (values[0..table.columns.len], table.columns) |*vector, column| {
        assert(column.len == 2 * half);
        var padded: [block_rows]K = @splat(K.zero);
        @memcpy(padded[0..column.len], column);
        vector.* = K8.from_array(&padded);
    }
    entries(summand, values[0..table.columns.len], table.state);
    const at_zero = message_small(summand, table.state, eqr, false);
    const at_one = message_small(summand, table.state, eqr, true);
    assert(at_zero[1].equal(at_one[1]));
    return .{ at_zero[0], at_one[0], at_zero[1] };
}

/// A table's message below eight rows per half, where one vector per column holds both halves:
/// each half moved into the low lanes, the rest zero, makes one block. Upstream: `message_small`.
fn message_small(summand: *const Summand, state: []const E8, eqr: []const E, at_one: bool) [2]E {
    const half = eqr.len;
    assert(half < block_rows);
    assert(state.len == summand.state_width());
    var low: [state_width_max]E8 = undefined;
    var high: [state_width_max]E8 = undefined;
    for (state, low[0..state.len], high[0..state.len]) |*vector, *l, *h| {
        const rows = vector.to_array();
        var low_rows: [block_rows]E = @splat(E.zero);
        var high_rows: [block_rows]E = @splat(E.zero);
        @memcpy(low_rows[0..half], rows[0..half]);
        @memcpy(high_rows[0..half], rows[half..][0..half]);
        l.* = E8.from_array(&low_rows);
        h.* = E8.from_array(&high_rows);
    }
    var weights: [block_rows]E = @splat(E.zero);
    @memcpy(weights[0..half], eqr);
    var sums: [2]Acc8 = @splat(Acc8.zero);
    const width = state.len;
    const block: BlockState = .{ .low = low[0..width], .high = high[0..width] };
    block_message(block, &E8.from_array(&weights), at_one, &sums);
    return finish(&sums, summand.constant);
}

/// Adds one block's terms to a table's message: `low` and `high` are its state entries in the two
/// halves, `weights` its rows' eq weights. Upstream: `block_message`.
const BlockState = struct { low: []const E8, high: []const E8 };

inline fn block_message(
    block: BlockState,
    weights: *const E8,
    at_one: bool,
    sums: *[2]Acc8,
) void {
    assert(block.low.len == block.high.len);
    assert(block.low.len % 2 == 1);
    const end = if (at_one) block.high else block.low;
    var endpoint = Acc8.zero;
    var slope = Acc8.zero;
    var g: u64 = 1;
    while (g < block.low.len) : (g += 2) {
        endpoint = endpoint.add(&end[g].multiply_unreduced(&end[g + 1]));
        const left = block.low[g].add(&block.high[g]);
        const right = block.low[g + 1].add(&block.high[g + 1]);
        slope = slope.add(&left.multiply_unreduced(&right));
    }
    sums[0] = sums[0].add(&endpoint.reduce().add(&end[0]).multiply_unreduced(weights));
    sums[1] = sums[1].add(&slope.reduce().multiply_unreduced(weights));
}

const FoldInput = struct {
    r: E,
    /// The bound variable's weight: the state holds `2 * half` rows.
    half: u64,
    /// The next round's eq table and endpoint.
    eqr: []const E,
    at_one: bool,
};

/// The state folded by `r`, `v[i] = v[i] + r * (v[i] + v[i + half])` in every column, the upper
/// half dropped, and the next round's message from the folded state. From sixteen rows per half,
/// in one pass: a task folds block `k` of every quarter into block `k` of both next halves, the
/// pair that message reads. Upstream: `fold_and_message`.
fn fold_and_message(pool: *Pool, table: *const Table, input: FoldInput) [2]E {
    const summand = &table.summand;
    const width = summand.state_width();
    if (input.half < 2 * block_rows) return fold_small(table, input);
    const blocks = input.half / (2 * block_rows);
    assert(table.state.len == 4 * blocks * width);
    assert(input.eqr.len == blocks * block_rows);
    const tasks = stdx.div_ceil(blocks, fold_task_blocks);
    var job: FoldJob = .{
        .state = table.state,
        .width = width,
        .blocks = blocks,
        .r = E8.splat(input.r),
        .eqr = input.eqr,
        .at_one = input.at_one,
        .sums = undefined,
    };
    for (job.sums[0..pool.worker_count]) |*sums| sums.* = .{ .values = @splat(Acc8.zero) };
    if (tasks < serial_tasks_below) {
        job.run(0, .{ .start = 0, .end = tasks });
    } else {
        pool.for_each_range(tasks, &job, FoldJob.run);
    }
    var total: [2]Acc8 = @splat(Acc8.zero);
    for (job.sums[0..pool.worker_count]) |*sums| {
        for (&total, &sums.values) |*sum, *part| sum.* = sum.add(part);
    }
    return finish(&total, summand.constant);
}

const FoldJob = struct {
    state: []E8,
    width: u32,
    /// Blocks per quarter of the state.
    blocks: u64,
    r: E8,
    eqr: []const E,
    at_one: bool,
    /// Per worker, on cache lines of its own.
    sums: [Pool.workers_max]Sums,

    const Sums = struct { values: [2]Acc8 align(64) };

    fn run(job: *FoldJob, worker: u32, range: Pool.Range) void {
        assert(worker < Pool.workers_max);
        const width = job.width;
        const quarter = job.blocks * width;
        assert(range.end <= stdx.div_ceil(job.blocks, fold_task_blocks));
        var sums = job.sums[worker].values;
        const first = range.start * fold_task_blocks;
        const end = @min(range.end * fold_task_blocks, job.blocks);
        for (first..end) |k| {
            const low = job.state[k * width ..][0..width];
            const high = job.state[quarter + k * width ..][0..width];
            const upper_low = job.state[2 * quarter + k * width ..][0..width];
            const upper_high = job.state[3 * quarter + k * width ..][0..width];
            fold_vectors(low, upper_low, &job.r);
            fold_vectors(high, upper_high, &job.r);
            const weights = E8.load(job.eqr[k * block_rows ..][0..block_rows]);
            block_message(.{ .low = low, .high = high }, &weights, job.at_one, &sums);
        }
        job.sums[worker].values = sums;
    }
};

/// `values[c] = values[c] + r * (values[c] + upper[c])`.
inline fn fold_vectors(values: []E8, upper: []const E8, r: *const E8) void {
    assert(values.len == upper.len);
    assert(values.len > 0);
    for (values, upper) |*value, *other| {
        value.* = value.add(&value.add(other).multiply(r));
    }
}

/// `fold_and_message` below sixteen rows per half: at eight the halves are one block each,
/// below that one vector per column holds both. Upstream: `fold_small`.
fn fold_small(table: *const Table, input: FoldInput) [2]E {
    const summand = &table.summand;
    const width = summand.state_width();
    const half = input.half;
    assert(half < 2 * block_rows);
    const r8 = E8.splat(input.r);
    var state = table.state;
    if (half == block_rows) {
        assert(state.len == 2 * width);
        fold_vectors(state[0..width], state[width..], &r8);
        state = state[0..width];
    } else {
        assert(state.len == width);
        for (state) |*vector| {
            var rows = vector.to_array();
            for (0..half) |i| {
                rows[i] = multilinear.interp(.{
                    .low = rows[i],
                    .high = rows[i + half],
                    .at = input.r,
                });
            }
            vector.* = E8.from_array(&rows);
        }
    }
    return message_small(summand, state, input.eqr, input.at_one);
}

/// Every column at its table's point, a table's in one pass: the columns themselves were never
/// folded. Upstream: the "Constraint evals" stage of `prove`.
fn evaluations(
    context: *const pcs.Context,
    airs: *const [tables_count]Air,
    target: *TableClaims,
) void {
    const resources: eq.Resources = .{ .pool = context.pool, .arena = context.arena };
    var cursor: u32 = 0;
    for (airs, &target.taus) |*air, *tau| {
        tau.* = air.tau;
        var terms: [eq.terms_max]eq.Term = undefined;
        for (terms[0..air.columns.len], air.columns) |*term, column| term.* = .{ .a = column };
        const values = target.evaluations[cursor..][0..air.columns.len];
        eq.eq_sums(resources, target.chi[0..air.tau], terms[0..air.columns.len], values);
        context.state.add_scalars(values);
        cursor += @intCast(air.columns.len);
    }
    assert(cursor == target.evaluations.len);
    assert(target.chi_count >= target.taus[0]);
}

/// Greedy vertex cover of a table's comptime degree-two flush monomials.
fn table_monomial_cover(comptime table: u32) struct { vertices: [width_max]u32, count: u32 } {
    @setEvalBranchQuota(100_000);
    const meta = verifier_layout.tables[table];
    const width = meta.width();
    var edges: [verifier_layout.monomials_max][2]u32 = undefined;
    var edges_count: u32 = 0;
    for (meta.monomials) |monomial| {
        if (monomial.a == verifier_layout.Monomial.none or
            monomial.b == verifier_layout.Monomial.none) continue;
        edges[edges_count] = .{ monomial.a, monomial.b };
        edges_count += 1;
    }
    var vertices: [width_max]u32 = @splat(0);
    var count: u32 = 0;
    while (edges_count > 0) {
        var degrees: [width_max]u32 = @splat(0);
        for (edges[0..edges_count]) |edge| {
            degrees[edge[0]] += 1;
            if (edge[1] != edge[0]) degrees[edge[1]] += 1;
        }
        var best: u32 = 0;
        for (1..width) |c| {
            if (degrees[c] > degrees[best]) best = @intCast(c);
        }
        vertices[count] = best;
        count += 1;
        var kept: u32 = 0;
        for (edges[0..edges_count]) |edge| {
            if (edge[0] != best and edge[1] != best) {
                edges[kept] = edge;
                kept += 1;
            }
        }
        edges_count = kept;
    }
    return .{ .vertices = vertices, .count = count };
}

/// Upper bound on the number of product groups a table's summand can have: a vertex cover of its
/// degree-two flush monomials plus one group per AIR identity.
fn table_groups_bound(comptime table: u32) u32 {
    const meta = verifier_layout.tables[table];
    const cover = table_monomial_cover(table);
    const bound = @min(meta.width(), cover.count + meta.constraints_count);
    assert(bound <= width_max);
    assert(bound >= cover.count);
    return bound;
}

/// The bytes `prove` pushes on the arena for tables of log heights `taus` on `worker_count`
/// workers: the tables and the eq table, then the larger of every state with the first round's
/// scratch, and the evaluations' scratch.
pub fn arena_bytes(taus: [tables_count]u32, worker_count: u32) u64 {
    var n: u32 = 0;
    for (taus) |tau| n = @max(n, tau);
    assert(n >= 1);
    assert(worker_count >= 1);
    var states: u64 = 0;
    var scratch: u64 = 0;
    inline for (0..tables_count) |table| {
        const tau = taus[table];
        // A table of one row never joins: no round binds a variable of it.
        if (tau != 0) {
            const width = verifier_layout.table_widths[table];
            const groups = comptime table_groups_bound(table);
            const state_width: u32 = 1 + 2 * groups;
            states += eq.bytes_of(E8, state_vectors(tau, state_width));
            const values = eq.bytes_of(K8, @as(u64, worker_count) * 2 * width * expand_task_blocks);
            const sums = eq.bytes_of([3]Acc8, worker_count);
            scratch = @max(scratch, values + sums);
        }
    }
    const eq_table = eq.eq_table_bytes(n - 1);
    const evaluations_bytes = eq.eq_sums_arena_bytes(n, width_max, worker_count);
    const result = eq.bytes_of(Table, tables_count) + eq_table +
        @max(states + scratch, evaluations_bytes);
    assert(result > eq_table);
    return result;
}

test "prover: a table's round messages, expanded and folded, match the naive evaluation" {
    // Upstream: `round_messages_match_naive_evaluation`.
    var pool: Pool = undefined;
    try pool.init(.{ .worker_count = 3 });
    defer pool.deinit();
    var arena: Arena = undefined;
    try arena.init(.{ .bytes = 1 << 26 });
    defer arena.deinit();
    var state_rng: u64 = 7;
    const columns_count = 6;
    var powers: [3]E = undefined;
    for (&powers) |*power| power.* = test_element(&state_rng);
    var form: Form = undefined;
    test_form(&form, &powers);
    for ([_]u32{ 1, 3, 4, 5, 11 }) |m_top| {
        for ([_]bool{ false, true }) |at_one| {
            try test_table_rounds(&pool, &arena, .{
                .form = &form,
                .m_top = m_top,
                .at_one = at_one,
                .random = &state_rng,
            });
        }
        arena.release(.{ .used = 0 });
    }
    _ = columns_count;
}

const RoundsTest = struct { form: *const Form, m_top: u32, at_one: bool, random: *u64 };

/// Every round of one table's life against the naive formula: the expanded state's message, then
/// each fold's message for the round after it.
fn test_table_rounds(pool: *Pool, arena: *Arena, input: RoundsTest) !void {
    const form = input.form;
    const rows = @as(u64, 2) << @intCast(input.m_top);
    var columns: [6][]const K = undefined;
    var naive: [6][]E = undefined;
    for (&columns, &naive) |*column, *copy| {
        const values = arena.push(K, rows);
        for (values) |*value| value.* = .{ .word = test_word(input.random) };
        column.* = values;
        copy.* = arena.push(E, rows);
        for (copy.*, values) |*slot, value| slot.* = E.from_k(value);
    }
    var state: ProverState = undefined;
    const context: pcs.Context = .{ .state = &state, .pool = pool, .arena = arena };
    var table: Table = .{
        .tau = input.m_top + 1,
        .weight = E.one,
        .summand = undefined,
        .columns = &columns,
        .state = &.{},
        .joined = false,
        .next_message = null,
    };
    table.summand.init(form);
    var point: [12]E = undefined;
    for (&point) |*coordinate| coordinate.* = test_element(input.random);
    var eqr: []E = arena.push(E, @as(u64, 1) << @intCast(input.m_top));
    multilinear.eq_table_serial(point[0..input.m_top], eqr);
    var slope = E.zero;
    const zeta = if (input.at_one) E.zero else E.one;
    const first = table_message(&context, &table, .{
        .eqr = eqr,
        .m = input.m_top,
        .zeta = zeta,
        .slope = &slope,
    });
    const expected = naive_message(form, &naive, eqr, input.at_one);
    try std.testing.expect(first[0].equal(expected[0]));
    try std.testing.expect(first[1].equal(expected[1]));
    // `sigma`, affine in zeta, so its ends pin it.
    try std.testing.expect(slope.equal(naive_message(form, &naive, eqr, !input.at_one)[0]));
    var m = input.m_top;
    while (m > 0) : (m -= 1) {
        const half = @as(u64, 1) << @intCast(m);
        const r = test_element(input.random);
        eqr = multilinear.shrink_eq_high(eqr);
        for (&naive) |*copy| {
            for (0..half) |i| {
                copy.*[i] = multilinear.interp(.{
                    .low = copy.*[i],
                    .high = copy.*[i + half],
                    .at = r,
                });
            }
            copy.* = copy.*[0..half];
        }
        table_bind(pool, &table, .{ .r = r, .m = m, .eqr = eqr, .at_one = input.at_one });
        const message = table_message(&context, &table, .{
            .eqr = eqr,
            .m = m - 1,
            .zeta = zeta,
            .slope = &slope,
        });
        const want = naive_message(form, &naive, eqr, input.at_one);
        try std.testing.expect(message[0].equal(want[0]));
        try std.testing.expect(message[1].equal(want[1]));
    }
}

/// Products sharing column 0, one of them named twice and either way round, a square, linear
/// terms and a constant.
fn test_form(form: *Form, powers: *const [3]E) void {
    assert(!powers[0].equal(E.zero));
    form.init(6);
    form.constant = E.one;
    form.add_linear(2, powers[0]);
    form.add_linear(1, powers[1]);
    form.add_linear(4, powers[2]);
    form.add_product(0, 1, powers[0]);
    form.add_product(3, 0, powers[1]);
    form.add_product(0, 4, powers[1]);
    form.add_product(5, 5, powers[2]);
    form.add_product(1, 0, powers[2]);
    assert(form.products_count == 4);
}

test "prover: a grouped summand is its form" {
    // Upstream: `grouped_form_reproduces_the_summand`.
    _ = dot;
    var random: u64 = 1;
    var powers: [3]E = undefined;
    for (&powers) |*power| power.* = test_element(&random);
    var form: Form = undefined;
    test_form(&form, &powers);
    var summand: Summand = undefined;
    summand.init(&form);
    // Column 0 covers three products, the square is the other group.
    try std.testing.expectEqual(2, summand.groups_count);
    for (0..4) |_| {
        var values: [6]E = undefined;
        for (&values) |*value| value.* = test_element(&random);
        var quadratic = E.zero;
        for (summand.lefts[0..summand.groups_count], 0..) |left, group| {
            var right = E.zero;
            for (summand.group_rights(@intCast(group))) |term| {
                right = right.add(term.weight.multiply(values[term.column]));
            }
            quadratic = quadratic.add(values[left].multiply(right));
        }
        var linear = summand.constant;
        for (summand.lin[0..summand.lin_count]) |term| {
            linear = linear.add(term.weight.multiply(values[term.column]));
        }
        try std.testing.expect(linear.add(quadratic).equal(form.evaluate(&values)));
    }
}

/// `[sum eqr P(end), sum eqr Q(lo + hi)]` by evaluating the summand row by row.
fn naive_message(form: *const Form, columns: []const []E, eqr: []const E, at_one: bool) [2]E {
    assert(columns.len == form.width);
    const half = eqr.len;
    var result: [2]E = @splat(E.zero);
    var quadratic_form = form.*;
    quadratic_form.constant = E.zero;
    quadratic_form.linear = @splat(E.zero);
    for (0..half) |i| {
        var end: [width_max]E = undefined;
        var sum: [width_max]E = undefined;
        for (columns, 0..) |column, c| {
            end[c] = if (at_one) column[i + half] else column[i];
            sum[c] = column[i].add(column[i + half]);
        }
        const width = columns.len;
        result[0] = result[0].add(eqr[i].multiply(form.evaluate(end[0..width])));
        result[1] = result[1].add(eqr[i].multiply(quadratic_form.evaluate(sum[0..width])));
    }
    assert(half > 0);
    return result;
}

fn test_word(state: *u64) u64 {
    // Xorshift never leaves zero, nor reaches it.
    assert(state.* != 0);
    state.* ^= state.* << 13;
    state.* ^= state.* >> 7;
    state.* ^= state.* << 17;
    return state.*;
}

fn test_element(state: *u64) E {
    const result: E = .{ .c0 = test_word(state), .c1 = test_word(state), .c2 = test_word(state) };
    assert(result.c0 != 0);
    assert(result.c1 != 0);
    return result;
}
