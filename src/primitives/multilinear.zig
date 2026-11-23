//! Multilinear helpers: interpolation and folding in one variable, the equality polynomial and
//! its tables, and the evaluation of a committed table's multilinear extension. A table is
//! indexed little-endian: variable `k` is bit `k` of the index. Committed data is in K and
//! randomness in E.
//!
//! A function that runs on the pool takes it, with the arena its scratch comes from, and must
//! not be called from inside a job. The others run on the calling thread, in memory the caller
//! hands them, so a job may call them.
//!
//! Upstream: `crates/stable_prover/primitives/src/multilinear.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const root_field = @import("../field.zig");
const field = @import("field.zig");
const Pool = @import("../parallel/pool.zig");
const Arena = @import("../memory/arena.zig");
const testing = @import("testing.zig");
const assert = stdx.assert;
const K = root_field.K;
const E = root_field.E;
const EUnreduced = field.EUnreduced;

/// A point has fewer coordinates than this: a table's length is a `u64`.
pub const variables_max = 63;
/// Tables of at least this many variables are built in parallel. Upstream: `EQ_PAR_VARS`.
pub const eq_parallel_variables = 16;
/// The variables of the row factor of a large `eq` table. Upstream: `EQ_LOW_VARS`.
pub const eq_low_variables = 10;
/// A large `eq` table is a tensor product of at most this many factors above the first.
const eq_levels_max = 32;
/// The variables of the low `eq` table of an evaluation. Upstream: `MLE_LOW_VARS`.
pub const mle_low_variables = 10;
/// Below this many entries, an evaluation stays on the calling thread. Upstream: `MLE_PAR_LEN`.
pub const mle_parallel_count = 1 << 12;

comptime {
    assert(eq_low_variables >= 1);
    assert(eq_low_variables <= eq_parallel_variables);
    assert(eq_parallel_variables <= variables_max);
    assert(mle_low_variables <= variables_max);
    assert(variables_max / eq_low_variables <= eq_levels_max);
}

/// Multilinear interpolation in one variable: `low + at * (low + high)`, the form
/// `(1 - at) * low + at * high` takes in characteristic 2. Upstream: `interp(lo, hi, t)`.
pub fn interp(ends: struct { low: E, high: E, at: E }) E {
    return ends.low.add(ends.at.multiply(ends.low.add(ends.high)));
}

/// `table`, rows of `width`, with the lowest variable of the row index bound at `challenge`:
/// row `i` of `target` interpolates rows `2i` and `2i + 1`. An odd last row is left out, as
/// upstream leaves it. `target` may be the front of `table`, since a row is read before the
/// place it folds to is written. Upstream: `fold`.
pub fn fold(table: []const E, width: u32, challenge: E, target: []E) void {
    assert(width > 0);
    const pairs = table.len / (2 * @as(u64, width));
    assert(target.len == pairs * width);
    const in_place = target.ptr == table.ptr;
    const apart = @intFromPtr(target.ptr) >= @intFromPtr(table.ptr) + table.len * @sizeOf(E) or
        @intFromPtr(table.ptr) >= @intFromPtr(target.ptr) + target.len * @sizeOf(E);
    assert(in_place or apart);
    for (0..pairs) |pair| {
        const rows = table[2 * pair * width ..][0 .. 2 * width];
        for (target[pair * width ..][0..width], rows[0..width], rows[width..]) |*slot, low, high| {
            slot.* = interp(.{ .low = low, .high = high, .at = challenge });
        }
    }
}

/// `eq(left, right)`, the product of `1 + left_i + right_i`: for a Boolean `left` the indicator
/// of `right = left`, for any `left` the multilinear interpolation weight of `right`.
/// Upstream: `eq_eval`.
pub fn eq_eval(left: []const E, right: []const E) E {
    assert(left.len == right.len);
    assert(left.len <= variables_max);
    var result = E.one;
    for (left, right) |x, y| result = result.multiply(E.one.add(x).add(y));
    return result;
}

/// The thresholds of the tensor form of an `eq` table.
const EqShape = struct {
    /// Tables of fewer variables are built on the calling thread.
    parallel_variables: u32,
    /// The variables of each low factor.
    low_variables: u32,

    const upstream: EqShape = .{
        .parallel_variables = eq_parallel_variables,
        .low_variables = eq_low_variables,
    };

    /// How many low factors a table of `variables` splits off before what is left is built on
    /// the calling thread. Upstream recurses once for each.
    fn levels(shape: EqShape, variables: u64) u32 {
        assert(shape.low_variables >= 1);
        assert(shape.parallel_variables >= shape.low_variables);
        assert(variables <= variables_max);
        var count: u32 = 0;
        // Each level takes at least one variable, so there are no more levels than variables.
        for (0..variables_max + 1) |_| {
            const left = variables - @as(u64, count) * shape.low_variables;
            if (left < shape.parallel_variables) break;
            count += 1;
        }
        assert(@as(u64, count) * shape.low_variables <= variables);
        assert(variables - @as(u64, count) * shape.low_variables < shape.parallel_variables);
        return count;
    }
};

/// The table of `eq(point, .)`, over `point.len` variables, into `target`.
///
/// A small one is `eq_table_serial`. A large one is a tensor product, each entry written once,
/// in parallel:
///
///     eq[h * 2^L + l] = high[h] * low[l],    low = eq(point[..L]),  high = eq(point[L..])
///
/// Upstream: `eq_table`.
pub fn eq_table(pool: *Pool, arena: *Arena, point: []const E, target: []E) void {
    eq_table_shaped(pool, arena, EqShape.upstream, point, target);
}

fn eq_table_shaped(
    pool: *Pool,
    arena: *Arena,
    shape: EqShape,
    point: []const E,
    target: []E,
) void {
    assert(point.len <= variables_max);
    assert(target.len == @as(u64, 1) << @intCast(point.len));
    const levels = shape.levels(point.len);
    assert(levels <= eq_levels_max);
    if (levels == 0) return eq_table_serial(point, target);

    const mark = arena.mark();
    defer arena.release(mark);
    // `tables[level]` is the table over the coordinates from `level * L` up: the target first,
    // then each smaller high factor.
    var tables: [eq_levels_max + 1][]E = undefined;
    tables[0] = target;
    for (1..levels + 1) |level| {
        const variables = point.len - level * shape.low_variables;
        tables[level] = arena.push(E, @as(u64, 1) << @intCast(variables));
    }
    const low = arena.push(E, @as(u64, 1) << @intCast(shape.low_variables));

    eq_table_serial(point[levels * shape.low_variables ..], tables[levels]);
    var level = levels;
    while (level > 0) {
        level -= 1;
        eq_table_serial(point[level * shape.low_variables ..][0..shape.low_variables], low);
        var tensor: Tensor = .{ .target = tables[level], .high = tables[level + 1], .low = low };
        pool.for_each_range(tensor.target.len, &tensor, Tensor.run);
    }
    assert(level == 0);
    assert_eq_corners(point, target);
}

const Tensor = struct {
    target: []E,
    high: []const E,
    low: []const E,

    fn run(tensor: *Tensor, worker: u32, range: Pool.Range) void {
        assert(worker < Pool.workers_max);
        assert(range.end <= tensor.target.len);
        const target = tensor.target[@intCast(range.start)..@intCast(range.end)];
        tensor_from(target, range.start, tensor.high, tensor.low);
    }
};

/// `target[i] = high[(start + i) / low.len] * low[(start + i) % low.len]`.
fn tensor_from(target: []E, start: u64, high: []const E, low: []const E) void {
    assert(std.math.isPowerOfTwo(low.len));
    assert(start + target.len <= high.len * low.len);
    const low_variables: u6 = @intCast(@ctz(low.len));
    const low_mask = low.len - 1;
    for (target, start..) |*slot, index| {
        slot.* = high[index >> low_variables].multiply(low[index & low_mask]);
    }
}

/// The table of `eq(point, .)`, built on the calling thread a level at a time: each level
/// writes the high half from the low half, then rewrites the low half. In characteristic 2 the
/// low child is the high child plus the parent, so each pair costs one product.
/// Upstream: `eq_table_serial`.
pub fn eq_table_serial(point: []const E, target: []E) void {
    assert(point.len <= variables_max);
    assert(target.len == @as(u64, 1) << @intCast(point.len));
    target[0] = E.one;
    for (point, 0..) |coordinate, level| {
        eq_table_level(target[0 .. @as(u64, 2) << @intCast(level)], coordinate);
    }
    assert_eq_corners(point, target);
}

/// The low half holds the table of the coordinates so far, and the high half takes it times
/// the next one.
fn eq_table_level(values: []E, coordinate: E) void {
    assert(values.len >= 2);
    assert(values.len % 2 == 0);
    const half = values.len / 2;
    for (values[0..half], values[half..]) |*low, *high| {
        high.* = low.multiply(coordinate);
        low.* = low.add(high.*);
    }
}

/// The two entries of an `eq` table that cost a product per coordinate to know: the first is
/// the product of every `1 + r`, the last the product of every `r`.
fn assert_eq_corners(point: []const E, table: []const E) void {
    assert(table.len == @as(u64, 1) << @intCast(point.len));
    var first = E.one;
    var last = E.one;
    for (point) |coordinate| {
        first = first.multiply(E.one.add(coordinate));
        last = last.multiply(coordinate);
    }
    assert(table[0].equal(first));
    assert(table[table.len - 1].equal(last));
}

/// Sums the highest variable out of an `eq` table, in place, for a sumcheck that binds the top
/// variable first: `eq(r, 0) + eq(r, 1) = 1`, so adding the two halves drops it without a
/// product. Returns the half that is left, the front of `table`. Upstream: `shrink_eq_high`,
/// which truncates its vector.
pub fn shrink_eq_high(table: []E) []E {
    const half = table.len / 2;
    for (table[0..half], table[half..][0..half]) |*low, high| low.* = low.add(high);
    return table[0..half];
}

/// A polynomial at `point`, by Horner over its coefficients, constant first.
/// Upstream: `poly_eval`.
pub fn poly_eval(coefficients: []const E, point: E) E {
    var result = E.zero;
    var index = coefficients.len;
    while (index > 0) {
        index -= 1;
        result = result.multiply(point).add(coefficients[index]);
    }
    assert(index == 0);
    if (coefficients.len == 1) assert(result.equal(coefficients[0]));
    return result;
}

/// How many elements `mle_eval` needs as scratch for a point of `variables` coordinates: its
/// low and its high `eq` table.
pub fn mle_eval_scratch_count(variables: u64) u64 {
    assert(variables <= variables_max);
    const low_variables = @min(variables, mle_low_variables);
    const low = @as(u64, 1) << @intCast(low_variables);
    const high = @as(u64, 1) << @intCast(variables - low_variables);
    assert(low * high == @as(u64, 1) << @intCast(variables));
    return low + high;
}

/// The multilinear extension of a table in K at a point in E of `log2(table.len)` coordinates.
///
/// The `eq` weights factor into a low and a high table, so the evaluation is one inner product
/// per row of `2^L` entries, each reduced once:
///
///     f(point) = sum_h eq(point_high, h) * sum_l eq(point_low, l) * f[h * 2^L + l]
///
/// `scratch` holds `mle_eval_scratch_count(point.len)` elements. Upstream: `mle_eval`.
pub fn mle_eval(table: []const K, point: []const E, scratch: []E) E {
    assert(point.len <= variables_max);
    assert(table.len == @as(u64, 1) << @intCast(point.len));
    assert(scratch.len >= mle_eval_scratch_count(point.len));
    const low_variables = @min(point.len, mle_low_variables);
    const low = scratch[0 .. @as(u64, 1) << @intCast(low_variables)];
    const high = scratch[low.len..][0 .. @as(u64, 1) << @intCast(point.len - low_variables)];
    eq_table_serial(point[0..low_variables], low);
    eq_table_serial(point[low_variables..], high);
    return mle_rows(table, 0, low, high);
}

/// `mle_eval` with the rows spread over the pool. A shorter `table` is zero past its end, which
/// must be a whole number of rows. Upstream: `mle_eval_par`.
pub fn mle_eval_par(pool: *Pool, arena: *Arena, table: []const K, point: []const E) E {
    assert(point.len <= variables_max);
    const count_full = @as(u64, 1) << @intCast(point.len);
    assert(table.len <= count_full);
    const mark = arena.mark();
    defer arena.release(mark);
    if (table.len == count_full and table.len < mle_parallel_count) {
        return mle_eval(table, point, arena.push(E, mle_eval_scratch_count(point.len)));
    }

    const low_variables = @min(point.len, mle_low_variables);
    const low = arena.push(E, @as(u64, 1) << @intCast(low_variables));
    const high = arena.push(E, @as(u64, 1) << @intCast(point.len - low_variables));
    eq_table_serial(point[0..low_variables], low);
    eq_table(pool, arena, point[low_variables..], high);
    assert(table.len % low.len == 0);

    var rows: MleRows = .{ .table = table, .low = low, .high = high, .partials = undefined };
    for (&rows.partials) |*partial| partial.sum = E.zero;
    pool.for_each_range(table.len / low.len, &rows, MleRows.run);
    var result = E.zero;
    for (&rows.partials) |*partial| result = result.add(partial.sum);
    return result;
}

const MleRows = struct {
    table: []const K,
    low: []const E,
    high: []const E,
    /// One sum per worker, each on cache lines of its own. A sum of E is an XOR, so the result
    /// does not depend on which worker took which rows.
    partials: [Pool.workers_max]Partial,

    const Partial = struct { sum: E align(64) };

    fn run(rows: *MleRows, worker: u32, range: Pool.Range) void {
        assert(worker < Pool.workers_max);
        assert(range.end * rows.low.len <= rows.table.len);
        const table = rows.table[@intCast(range.start * rows.low.len)..];
        const claimed = table[0..@intCast(range.count() * rows.low.len)];
        const sum = mle_rows(claimed, range.start, rows.low, rows.high);
        rows.partials[worker].sum = rows.partials[worker].sum.add(sum);
    }
};

/// The rows of `table`, the first of them row `row_first` of the whole table, each against the
/// low weights and then scaled by its high weight.
fn mle_rows(table: []const K, row_first: u64, low: []const E, high: []const E) E {
    assert(table.len % low.len == 0);
    assert(row_first + table.len / low.len <= high.len);
    var result = E.zero;
    var offset: u64 = 0;
    var row = row_first;
    while (offset < table.len) : (offset += low.len) {
        const inner = dot_k(low, table[@intCast(offset)..][0..low.len]);
        result = result.add(high[@intCast(row)].multiply(inner));
        row += 1;
    }
    assert(offset == table.len);
    assert(row - row_first == table.len / low.len);
    return result;
}

/// `sum_i weights[i] * values[i]`, reduced once. Upstream: the `dot` of `multilinear.rs`.
fn dot_k(weights: []const E, values: []const K) E {
    assert(weights.len == values.len);
    var sum = EUnreduced.zero;
    for (weights, values) |weight, value| sum = sum.add(&EUnreduced.multiply_k(weight, value));
    return sum.reduce();
}

test "primitives: interp, eq_eval and poly_eval match upstream" {
    const gpa = std.testing.allocator;
    const path = "generated/prover_primitives/multilinear/scalars.bin";
    var reader = try testing.Reader.open(gpa, path);
    defer reader.close(gpa);

    const interpolations = reader.count();
    try std.testing.expect(interpolations >= 64);
    for (0..interpolations) |_| {
        const low = reader.element();
        const high = reader.element();
        const at = reader.element();
        const result = interp(.{ .low = low, .high = high, .at = at });
        try std.testing.expectEqual(reader.element(), result);
    }

    const equalities = reader.count();
    try std.testing.expect(equalities >= 8);
    for (0..equalities) |_| {
        const variables = reader.count();
        const left = reader.elements(variables);
        const right = reader.elements(variables);
        try std.testing.expectEqual(reader.element(), eq_eval(left, right));
    }

    const polynomials = reader.count();
    try std.testing.expect(polynomials >= 6);
    for (0..polynomials) |_| {
        const coefficients = reader.elements(reader.count());
        const point = reader.element();
        try std.testing.expectEqual(reader.element(), poly_eval(coefficients, point));
    }
    try reader.expect_end();
}

test "primitives: fold matches upstream, apart and in place" {
    const gpa = std.testing.allocator;
    var reader = try testing.Reader.open(gpa, "generated/prover_primitives/multilinear/fold.bin");
    defer reader.close(gpa);

    const cases = reader.count();
    try std.testing.expect(cases >= 24);
    var ragged: u32 = 0;
    for (0..cases) |_| {
        const width: u32 = @intCast(reader.count());
        const challenge = reader.element();
        const table = reader.elements(reader.count());
        const expected = reader.elements(reader.count());
        if (table.len % (2 * width) != 0) ragged += 1;

        const target = try gpa.alloc(E, expected.len);
        defer gpa.free(target);
        fold(table, width, challenge, target);
        try testing.expect_elements(expected, target);

        const in_place = try gpa.dupe(E, table);
        defer gpa.free(in_place);
        fold(in_place, width, challenge, in_place[0..expected.len]);
        try testing.expect_elements(expected, in_place[0..expected.len]);
    }
    // Upstream leaves an odd last row out, and so does the port.
    try std.testing.expect(ragged >= 2);
    try reader.expect_end();
}

test "primitives: eq tables match upstream on both sides of the parallel threshold" {
    const gpa = std.testing.allocator;
    const path = "generated/prover_primitives/multilinear/eq_table.bin";
    var reader = try testing.Reader.open(gpa, path);
    defer reader.close(gpa);
    var arena: Arena = undefined;
    try arena.init(.{ .bytes = testing.arena_bytes });
    defer arena.deinit();

    const cases = reader.count();
    try std.testing.expect(cases >= 10);
    var variables_most: u64 = 0;
    for (0..cases) |_| {
        const point = reader.elements(reader.count());
        const expected = reader.elements(@as(u64, 1) << @intCast(point.len));
        variables_most = @max(variables_most, point.len);

        const mark = arena.mark();
        defer arena.release(mark);
        const target = arena.push(E, expected.len);
        @memset(target, E.zero);
        eq_table_serial(point, target);
        try testing.expect_elements(expected, target);

        // Narrow factors split a table of a few variables into as many levels as upstream's
        // recursion would give one of a billion entries.
        const narrow: EqShape = .{ .parallel_variables = 4, .low_variables = 2 };
        const uneven: EqShape = .{ .parallel_variables = 7, .low_variables = 3 };
        for (testing.worker_counts) |worker_count| {
            var pool: Pool = undefined;
            try pool.init(.{ .worker_count = worker_count });
            defer pool.deinit();
            for ([_]EqShape{ EqShape.upstream, narrow, uneven }) |shape| {
                @memset(target, E.zero);
                eq_table_shaped(&pool, &arena, shape, point, target);
                try testing.expect_elements(expected, target);
            }
            @memset(target, E.zero);
            eq_table(&pool, &arena, point, target);
            try testing.expect_elements(expected, target);
        }
        // The scratch is released: only the target is left on the arena.
        const target_bytes = stdx.div_ceil(expected.len * @sizeOf(E), Arena.alignment_bytes);
        try std.testing.expectEqual(mark.used + target_bytes * Arena.alignment_bytes, arena.used);
    }
    try std.testing.expect(variables_most >= eq_parallel_variables);
    try std.testing.expectEqual(3, EqShape.upstream.levels(36));
    try std.testing.expectEqual(0, EqShape.upstream.levels(15));
    try reader.expect_end();
}

test "primitives: shrink_eq_high matches upstream" {
    const gpa = std.testing.allocator;
    var reader = try testing.Reader.open(
        gpa,
        "generated/prover_primitives/multilinear/shrink_eq_high.bin",
    );
    defer reader.close(gpa);

    const cases = reader.count();
    try std.testing.expect(cases >= 8);
    for (0..cases) |_| {
        const table = try gpa.dupe(E, reader.elements(reader.count()));
        defer gpa.free(table);
        const expected = reader.elements(reader.count());
        const shrunk = shrink_eq_high(table);
        try std.testing.expectEqual(table.ptr, shrunk.ptr);
        try testing.expect_elements(expected, shrunk);
    }
    try reader.expect_end();
}

test "primitives: evaluations of a multilinear extension match upstream" {
    const gpa = std.testing.allocator;
    const path = "generated/prover_primitives/multilinear/mle_eval.bin";
    var reader = try testing.Reader.open(gpa, path);
    defer reader.close(gpa);
    var arena: Arena = undefined;
    try arena.init(.{ .bytes = testing.arena_bytes });
    defer arena.deinit();

    const cases = reader.count();
    try std.testing.expect(cases >= 20);
    var short_tables: u32 = 0;
    var parallel_tables: u32 = 0;
    for (0..cases) |_| {
        const point = reader.elements(reader.count());
        const table = reader.elements_k(reader.count());
        const expected = reader.element();
        const full = table.len == @as(u64, 1) << @intCast(point.len);
        if (!full) short_tables += 1;
        if (table.len >= mle_parallel_count) parallel_tables += 1;

        if (full) {
            const scratch = try gpa.alloc(E, @intCast(mle_eval_scratch_count(point.len)));
            defer gpa.free(scratch);
            try std.testing.expectEqual(expected, mle_eval(table, point, scratch));
        }
        for (testing.worker_counts) |worker_count| {
            var pool: Pool = undefined;
            try pool.init(.{ .worker_count = worker_count });
            defer pool.deinit();
            try std.testing.expectEqual(expected, mle_eval_par(&pool, &arena, table, point));
            try std.testing.expectEqual(0, arena.used);
        }
    }
    try std.testing.expect(short_tables >= 6);
    try std.testing.expect(parallel_tables >= 4);
    try reader.expect_end();
}

/// The evaluation by folding one variable at a time, lowest first. Upstream: `folded`.
fn test_folded(gpa: std.mem.Allocator, table: []const K, point: []const E) !E {
    assert(table.len == @as(u64, 1) << @intCast(point.len));
    const values = try gpa.alloc(E, table.len);
    defer gpa.free(values);
    for (values, table) |*slot, value| slot.* = E.from_k(value);
    var length = values.len;
    for (point) |coordinate| {
        fold(values[0..length], 1, coordinate, values[0 .. length / 2]);
        length /= 2;
    }
    assert(length == 1);
    return values[0];
}

// Upstream: `mle_matches_folding`, on its own inputs.
test "primitives: an evaluation matches folding one variable at a time" {
    const gpa = std.testing.allocator;
    var arena: Arena = undefined;
    try arena.init(.{ .bytes = testing.arena_bytes });
    defer arena.deinit();
    var pool: Pool = undefined;
    try pool.init(.{ .worker_count = 4 });
    defer pool.deinit();

    for ([_]u32{ 0, 1, 2, 3, 4, 5, 9, 11, 12, 13, 16 }) |variables| {
        const table = try gpa.alloc(K, @as(u64, 1) << @intCast(variables));
        defer gpa.free(table);
        for (table, 0..) |*slot, i| slot.* = .{ .word = @as(u64, i) *% 0x9E37_79B9_7F4A_7C15 };
        const scratch = try gpa.alloc(E, @intCast(mle_eval_scratch_count(variables)));
        defer gpa.free(scratch);

        var point: [16]E = undefined;
        for (point[0..variables], 0..) |*slot, i| slot.* = .{ .c0 = 17 + i, .c1 = 231 + 3 * i };
        var expected = try test_folded(gpa, table, point[0..variables]);
        try std.testing.expectEqual(expected, mle_eval(table, point[0..variables], scratch));
        const parallel = mle_eval_par(&pool, &arena, table, point[0..variables]);
        try std.testing.expectEqual(expected, parallel);
        const empty = mle_eval_par(&pool, &arena, &.{}, point[0..variables]);
        try std.testing.expectEqual(E.zero, empty);

        // A Boolean point reads one entry of the table.
        var index: u64 = 0;
        for (point[0..variables], 0..) |*slot, i| {
            slot.* = .{ .c0 = i % 2, .c1 = 0 };
            index |= @as(u64, i % 2) << @intCast(i);
        }
        expected = try test_folded(gpa, table, point[0..variables]);
        try std.testing.expectEqual(expected, E.from_k(table[@intCast(index)]));
        try std.testing.expectEqual(expected, mle_eval(table, point[0..variables], scratch));
        const boolean = mle_eval_par(&pool, &arena, table, point[0..variables]);
        try std.testing.expectEqual(expected, boolean);
    }
}
