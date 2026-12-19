//! Sums against `eq(point, .)`, with the table split in two so that none of the hypercube's size
//! is built: `eq(point, z) = low[z mod 2^low_bits] * high[z >> low_bits]`.
//!
//! Upstream: `crates/stable_prover/lean_vm_core/src/eq.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const primitives_field = @import("../primitives/field.zig");
const multilinear = @import("../primitives/multilinear.zig");
const lanes = @import("../primitives/lanes.zig");
const verifier_layout = @import("../verifier/layout.zig");
const Pool = @import("../parallel/pool.zig");
const Arena = @import("../memory/arena.zig");
const assert = stdx.assert;
const K = field.K;
const E = field.E;
const EUnreduced = primitives_field.EUnreduced;

/// Rows below which a pass stays on the calling thread: waking the pool would cost more than it
/// saves. Upstream: `SERIAL_BELOW`, counted in vectors of eight rows.
pub const serial_below = 1 << 13;

/// The pool and the arena a pass runs on.
pub const Resources = struct { pool: *Pool, arena: *Arena };

/// `eq(point, .)` as a low table over the first `low_bits` variables and a high one over the
/// rest. Upstream: `SplitEq`.
pub const SplitEq = struct {
    low: []const E,
    high: []const E,
    low_bits: u32,

    /// The low table's variables: a few kilobytes, which stay in cache. Upstream: `LO_BITS`.
    pub const low_bits_max = 10;

    /// The tables of `point`, pushed on the arena.
    pub fn push(resources: Resources, point: []const E) SplitEq {
        assert(point.len <= multilinear.variables_max);
        const low_bits: u32 = @intCast(@min(point.len, low_bits_max));
        const low = resources.arena.push(E, @as(u64, 1) << @intCast(low_bits));
        const high = resources.arena.push(E, @as(u64, 1) << @intCast(point.len - low_bits));
        multilinear.eq_table_serial(point[0..low_bits], low);
        multilinear.eq_table(resources.pool, resources.arena, point[low_bits..], high);
        assert(low.len * high.len == @as(u64, 1) << @intCast(point.len));
        return .{ .low = low, .high = high, .low_bits = low_bits };
    }

    /// The bytes `push` takes for a point of `variables` coordinates, its scratch included.
    pub fn arena_bytes(variables: u32) u64 {
        assert(variables <= multilinear.variables_max);
        const low_bits = @min(variables, low_bits_max);
        const low = bytes_of(E, @as(u64, 1) << @intCast(low_bits));
        const high = eq_table_bytes(variables - low_bits);
        assert(low > 0);
        return low + high;
    }

    /// `eq(point, z)`, zero past the hypercube.
    pub fn at(split: *const SplitEq, z: u64) E {
        assert(std.math.isPowerOfTwo(split.low.len));
        assert(split.low.len == @as(u64, 1) << @intCast(split.low_bits));
        const block = z >> @intCast(split.low_bits);
        if (block >= split.high.len) return E.zero;
        return split.low[@intCast(z & (split.low.len - 1))].multiply(split.high[@intCast(block)]);
    }
};

/// What a push of `count` values of `T` takes: whole cache lines.
pub fn bytes_of(comptime T: type, count: u64) u64 {
    const result = stdx.div_ceil(count * @sizeOf(T), Arena.alignment_bytes) *
        Arena.alignment_bytes;
    assert(result >= count * @sizeOf(T));
    assert(result % Arena.alignment_bytes == 0);
    return result;
}

/// What `multilinear.eq_table` of `variables` takes, its table and its scratch: past
/// `eq_parallel_variables`, the smaller high factors, which sum to below
/// `2^(variables - eq_low_variables + 1)` elements, and the low factor.
pub fn eq_table_bytes(variables: u32) u64 {
    assert(variables <= multilinear.variables_max);
    const table = bytes_of(E, @as(u64, 1) << @intCast(variables));
    if (variables < multilinear.eq_parallel_variables) return table;
    const high = @as(u64, 1) << @intCast(variables - multilinear.eq_low_variables + 1);
    const low = @as(u64, 1) << multilinear.eq_low_variables;
    const levels = stdx.div_ceil(variables, multilinear.eq_low_variables);
    const result = table + bytes_of(E, high) + bytes_of(E, low) +
        levels * Arena.alignment_bytes;
    assert(result > table);
    return result;
}

/// One term of `eq_sums`: the column `a`, times the column `b` when there is one. A column
/// shorter than the hypercube is zero past its end.
pub const Term = struct { a: []const K, b: ?[]const K = null };

/// The most terms one `eq_sums` takes: a table's columns.
pub const terms_max = @max(128, verifier_layout.table_width_max);

/// `sum_z eq(point, z) * a(z) * b(z)` for every term, in one pass over the rows, into `target`.
/// A task is a row of the high table: its terms are summed against the low one and scaled once.
/// Upstream: `eq_sums`.
pub fn eq_sums(resources: Resources, point: []const E, terms: []const Term, target: []E) void {
    assert(terms.len == target.len);
    assert(terms.len <= terms_max);
    const arena = resources.arena;
    const mark = arena.mark();
    defer arena.release(mark);
    const split = SplitEq.push(resources, point);
    const workers = resources.pool.worker_count;
    const partials = arena.push(E, @as(u64, workers) * terms.len);
    @memset(partials, E.zero);
    const job: SumsJob = .{ .split = &split, .terms = terms, .partials = partials };
    if (split.high.len * split.low.len < serial_below) {
        job.run(0, .{ .start = 0, .end = split.high.len });
    } else {
        resources.pool.for_each_range(split.high.len, &job, SumsJob.run);
    }
    @memset(target, E.zero);
    for (0..workers) |worker| {
        for (target, partials[worker * terms.len ..][0..terms.len]) |*sum, partial| {
            sum.* = sum.add(partial);
        }
    }
}

/// The bytes `eq_sums` pushes on the arena for a point of `variables` coordinates and `terms`
/// terms.
pub fn eq_sums_arena_bytes(variables: u32, terms: u32, worker_count: u32) u64 {
    assert(terms <= terms_max);
    assert(worker_count >= 1);
    return SplitEq.arena_bytes(variables) + bytes_of(E, @as(u64, worker_count) * terms);
}

const SumsJob = struct {
    split: *const SplitEq,
    terms: []const Term,
    /// One sum per worker and term. A sum of E is an XOR, so the result does not depend on which
    /// worker took which rows.
    partials: []E,

    fn run(job: *const SumsJob, worker: u32, range: Pool.Range) void {
        const terms = job.terms;
        assert(range.end <= job.split.high.len);
        assert((@as(u64, worker) + 1) * terms.len <= job.partials.len);
        const low = job.split.low;
        const sums = job.partials[worker * terms.len ..][0..terms.len];
        for (range.start..range.end) |h| {
            const first = h * low.len;
            const high = job.split.high[h];
            for (terms, sums) |term, *sum| {
                const row = row_sum(low, term.a, term.b, first);
                sum.* = sum.add(high.multiply(row));
            }
        }
    }
};

/// `sum_l low[l] * a[first + l] * b[first + l]`, zero past the end of `a`, reduced once: eight
/// terms at a time in the field lanes, the rest one at a time.
fn row_sum(low: []const E, a: []const K, b: ?[]const K, first: u64) E {
    if (b) |column| assert(column.len == a.len);
    if (first >= a.len) return E.zero;
    const count: u64 = @min(low.len, a.len - first);
    assert(count > 0);
    const a_row = a[@intCast(first)..][0..@intCast(count)];
    const b_row = if (b) |column| column[@intCast(first)..][0..@intCast(count)] else null;
    const width = lanes.width;
    const whole = count - count % width;
    var sums = lanes.Acc8.zero;
    var at: u64 = 0;
    while (at < whole) : (at += width) {
        var values = lanes.K8.load(a_row[@intCast(at)..][0..width]);
        if (b_row) |row| values = values.multiply(&lanes.K8.load(row[@intCast(at)..][0..width]));
        const weights = lanes.E8.load(low[@intCast(at)..][0..width]);
        sums = sums.add(&weights.multiply_k_unreduced(&values));
    }
    var tail = EUnreduced.zero;
    while (at < count) : (at += 1) {
        var value = a_row[@intCast(at)];
        if (b_row) |row| value = value.multiply(row[@intCast(at)]);
        tail = tail.add(&EUnreduced.multiply_k(low[@intCast(at)], value));
    }
    return sums.sum().add(tail.reduce());
}

test "prover: eq_sums is the sum against the eq table, a short column zero past its end" {
    var pool: Pool = undefined;
    try pool.init(.{ .worker_count = 3 });
    defer pool.deinit();
    var arena: Arena = undefined;
    try arena.init(.{ .bytes = 1 << 24 });
    defer arena.deinit();
    const resources: Resources = .{ .pool = &pool, .arena = &arena };
    var state: u64 = 0x1234_5678;
    const variables = 12;
    var point: [variables]E = undefined;
    for (&point) |*coordinate| coordinate.* = test_element(&state);
    var a: [1 << variables]K = undefined;
    var b: [1 << variables]K = undefined;
    for (&a, &b) |*x, *y| {
        x.* = .{ .word = test_word(&state) };
        y.* = .{ .word = test_word(&state) };
    }
    const terms = [_]Term{ .{ .a = &a }, .{ .a = &a, .b = &b }, .{ .a = a[0..1000] } };
    var sums: [terms.len]E = undefined;
    eq_sums(resources, &point, &terms, &sums);
    const table = arena.push(E, 1 << variables);
    multilinear.eq_table_serial(&point, table);
    var expected: [terms.len]E = @splat(E.zero);
    for (table, 0..) |weight, z| {
        expected[0] = expected[0].add(weight.multiply_k(a[z]));
        expected[1] = expected[1].add(weight.multiply_k(a[z].multiply(b[z])));
        if (z < 1000) expected[2] = expected[2].add(weight.multiply_k(a[z]));
    }
    for (expected, sums) |want, got| try std.testing.expect(want.equal(got));
    const split = SplitEq.push(resources, &point);
    try std.testing.expect(split.at(1234).equal(table[1234]));
    try std.testing.expect(split.at(1 << variables).equal(E.zero));
    arena.release(.{ .used = 0 });
}

fn test_word(state: *u64) u64 {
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
