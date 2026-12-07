//! The sumcheck of a product of two tables.
//!
//! Upstream: `crates/stable_prover/pcs/src/sumcheck.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const multilinear = @import("../primitives/multilinear.zig");
const ProverState = @import("../prover/transcript.zig");
const Pool = @import("../parallel/pool.zig");
const vectors = @import("../testing/vectors.zig");
const assert = stdx.assert;
const E = field.E;

/// A table has at most `2^rounds_max` rows.
pub const rounds_max = 63;

pub const Tables = struct {
    /// Rows of `width`, a power of two of them. Both tables are folded in place: on return their
    /// first `width` elements are the last row.
    a: []E,
    b: []E,
    width: u32,
    scale: E,
};

/// The sumcheck of `scale * sum of a * b` over the row index, its lowest variable first, down to
/// one row of each. `point` receives one challenge per round. A round sends its constant and
/// `X^2` coefficients, and the running claim fixes the linear one.
pub fn product_sumcheck(state: *ProverState, tables: *const Tables, point: []E) void {
    const width: u64 = tables.width;
    assert(width > 0);
    assert(tables.a.len == tables.b.len);
    assert(point.len <= rounds_max);
    assert(tables.a.len == width << @intCast(point.len));

    var rows: u64 = @as(u64, 1) << @intCast(point.len);
    for (point) |*challenge| {
        const a = tables.a[0..@intCast(rows * width)];
        const b = tables.b[0..@intCast(rows * width)];
        const sums = round_sums(a, b, tables.width);
        state.add_round_poly(&.{
            tables.scale.multiply(sums.zero),
            E.zero,
            tables.scale.multiply(sums.infinity),
        }, false);
        challenge.* = state.sample();

        rows /= 2;
        multilinear.fold(a, tables.width, challenge.*, tables.a[0..@intCast(rows * width)]);
        multilinear.fold(b, tables.width, challenge.*, tables.b[0..@intCast(rows * width)]);
    }
    assert(rows == 1);
}

const RoundSums = struct { zero: E, infinity: E };

/// The round polynomial at zero and its leading coefficient, summed over the row pairs.
fn round_sums(a: []const E, b: []const E, width: u32) RoundSums {
    assert(a.len == b.len);
    assert(a.len % (2 * @as(u64, width)) == 0);
    var sums: RoundSums = .{ .zero = E.zero, .infinity = E.zero };
    var pair: u64 = 0;
    while (pair < a.len) : (pair += 2 * @as(u64, width)) {
        const a_low = a[@intCast(pair)..][0..width];
        const a_high = a[@intCast(pair + width)..][0..width];
        const b_low = b[@intCast(pair)..][0..width];
        const b_high = b[@intCast(pair + width)..][0..width];
        for (a_low, a_high, b_low, b_high) |al, ah, bl, bh| {
            sums.zero = sums.zero.add(al.multiply(bl));
            sums.infinity = sums.infinity.add(al.add(ah).multiply(bl.add(bh)));
        }
    }
    return sums;
}

const Cursor = struct {
    bytes: []const u8,
    offset: u64,

    fn word(cursor: *Cursor) u32 {
        assert(cursor.offset <= cursor.bytes.len);
        assert(cursor.offset + 4 <= cursor.bytes.len);
        const value = std.mem.readInt(u32, cursor.bytes[@intCast(cursor.offset)..][0..4], .little);
        cursor.offset += 4;
        return value;
    }

    fn elements(cursor: *Cursor, target: []E) void {
        assert(cursor.offset <= cursor.bytes.len);
        assert(cursor.offset + 16 * target.len <= cursor.bytes.len);
        for (target) |*element| {
            element.* = E.from_bytes(cursor.bytes[@intCast(cursor.offset)..][0..16]);
            cursor.offset += 16;
        }
    }
};

fn expect_elements(expected: []const E, actual: []align(1) const E) !void {
    try std.testing.expectEqual(expected.len, actual.len);
    for (expected, actual) |e, a| try std.testing.expect(e.equal(a));
}

test "pcs sumcheck: the rows, the point and the stream are upstream's" {
    const gpa = std.testing.allocator;
    const bytes = try vectors.read(gpa, "generated/pcs_sumcheck/cases.bin");
    defer gpa.free(bytes);
    var pool: Pool = undefined;
    try pool.init(.{ .worker_count = 1 });
    defer pool.deinit();

    const elements_max = 1 << 12;
    const a = try gpa.alloc(E, elements_max);
    defer gpa.free(a);
    const b = try gpa.alloc(E, elements_max);
    defer gpa.free(b);
    const expected = try gpa.alloc(E, elements_max);
    defer gpa.free(expected);
    var stream: [64]E = undefined;
    var point: [rounds_max]E = undefined;

    var cursor: Cursor = .{ .bytes = bytes, .offset = 0 };
    var cases: u32 = 0;
    while (cursor.offset < bytes.len) : (cases += 1) {
        const width = cursor.word();
        const rows = cursor.word();
        const rounds = stdx.log2_exact(rows).?;
        var scale: [1]E = undefined;
        cursor.elements(&scale);
        cursor.elements(a[0 .. width * rows]);
        cursor.elements(b[0 .. width * rows]);

        var state: ProverState = undefined;
        state.init(.{
            .fiat_shamir_iv = .zero,
            .public_input = .zero,
            .stream = &stream,
            .pool = &pool,
        });
        product_sumcheck(&state, &.{
            .a = a[0 .. width * rows],
            .b = b[0 .. width * rows],
            .width = width,
            .scale = scale[0],
        }, point[0..rounds]);

        cursor.elements(expected[0..rounds]);
        try expect_elements(expected[0..rounds], point[0..rounds]);
        cursor.elements(expected[0..width]);
        try expect_elements(expected[0..width], a[0..width]);
        cursor.elements(expected[0..width]);
        try expect_elements(expected[0..width], b[0..width]);
        const scalars = cursor.word();
        cursor.elements(expected[0..scalars]);
        try expect_elements(expected[0..scalars], state.stream_slice());
    }
    try std.testing.expectEqual(9, cases);
    try std.testing.expectEqual(bytes.len, cursor.offset);
}
