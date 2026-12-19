//! Weighted sums of packed bit rows, the fold that turns witness bits into values of E.
//!
//! A row is a whole number of bytes, and every bit of it carries a fixed weight in E:
//!
//!     fold(row) = the sum of w_s over the bits s of the row that are set
//!
//! The map is linear over GF(2) in the row's bits, so it splits into one piece per byte: a table
//! of the 256 subset sums of a byte's eight weights, and one lookup per byte.
//!
//! Upstream: `crates/prover/primitives/src/bit_fold.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const root_field = @import("../field.zig");
const testing = @import("testing.zig");
const assert = stdx.assert;
const E = root_field.E;

/// Rows per `fold_columns` and `fold_block_pair`. Upstream: `BLOCK`.
pub const block_rows = 64;
/// The subset sums of one byte's weights, each an element of E.
pub const Table = [256]E;
/// The bytes of one byte column of a block: byte `j` of each of its rows.
pub const Column = [block_rows]u8;

comptime {
    assert(@sizeOf(E) == 24);
    assert(@import("builtin").cpu.arch.endian() == .little);
}

/// The weights of every bit of a row, prepared for folding. Upstream: `BitFold`.
pub const BitFold = struct {
    /// One table per byte of a row: entry `[j][v]` sums the weights of the set bits of `v` at
    /// byte `j`. The memory is the caller's.
    tables: []const Table,

    /// Prepares `weights`, one per bit of a row, into `tables`, one per byte of a row.
    /// Upstream: `BitFold::new`.
    pub fn init(target: *BitFold, tables: []Table, weights: []const E) void {
        // A row is a whole number of bytes.
        assert(weights.len % 8 == 0);
        assert(tables.len == weights.len / 8);
        for (tables, 0..) |*table, byte| subset_sums(table, weights[8 * byte ..][0..8]);
        target.* = .{ .tables = tables };
    }

    /// The fold of one row: one lookup per byte.
    pub fn fold_row(fold: *const BitFold, row: []const u8) E {
        assert(row.len == fold.tables.len);
        var sum = E.zero;
        for (row, fold.tables) |byte, *table| sum = sum.add(table[byte]);
        return sum;
    }

    /// Folds up to `block_rows` rows split across `head_rows` (using `fold`) and `tail_rows`
    /// (using `tail`), writing the sum into `target[0..head_rows.len]`.
    /// Upstream: `BitFold::fold_block_pair`.
    pub fn fold_block_pair(
        fold: *const BitFold,
        comptime a_bytes: u32,
        comptime b_bytes: u32,
        tail: *const BitFold,
        head_rows: []const [a_bytes]u8,
        tail_rows: []const [b_bytes]u8,
        target: *[block_rows]E,
    ) void {
        assert(fold.tables.len == a_bytes);
        assert(tail.tables.len == b_bytes);
        assert(head_rows.len == tail_rows.len);
        assert(head_rows.len <= block_rows);
        for (head_rows, tail_rows, target[0..head_rows.len]) |*head_row, *tail_row, *slot| {
            slot.* = fold.fold_row(head_row).add(tail.fold_row(tail_row));
        }
    }

    /// Folds 64 rows given as byte columns: `columns[j][p]` is byte `j` of row `p`.
    pub fn fold_columns(
        fold: *const BitFold,
        columns: []const Column,
        target: *[block_rows]E,
    ) void {
        assert(columns.len == fold.tables.len);
        fold_columns_rows(fold.tables, columns, target);
    }
};

/// The 256 subset sums of eight weights: each entry adds the weight of its lowest set bit to an
/// entry already built.
fn subset_sums(table: *Table, weights: *const [8]E) void {
    table[0] = E.zero;
    for (1..256) |v| {
        const low: u32 = @ctz(v);
        const rest = v & (v - 1);
        assert(low < 8);
        assert(rest < v);
        table[v] = table[rest].add(weights[low]);
    }
    assert(table[1].equal(weights[0]));
    assert(table[128].equal(weights[7]));
}

fn fold_columns_rows(tables: []const Table, columns: []const Column, target: *[block_rows]E) void {
    assert(tables.len == columns.len);
    for (target, 0..) |*slot, row| {
        var sum = E.zero;
        for (columns, tables) |*column, *table| sum = sum.add(table[column[row]]);
        slot.* = sum;
    }
}

/// The definition: the sum of the weights of the set bits, bit `s` being bit `s % 8` of byte
/// `s / 8`.
fn test_direct(weights: []const E, row: []const u8) E {
    assert(weights.len == 8 * row.len);
    var sum = E.zero;
    for (weights, 0..) |weight, s| {
        if ((row[s / 8] >> @intCast(s % 8)) & 1 == 1) sum = sum.add(weight);
    }
    if (row.len == 0) assert(sum.equal(E.zero));
    return sum;
}

test "primitives: bit folds match upstream at every row width" {
    const gpa = std.testing.allocator;
    var reader = try testing.Reader.open(gpa, "generated/prover_primitives/bit_fold.bin");
    defer reader.close(gpa);

    const cases = reader.count();
    try std.testing.expectEqual(5, cases);
    var widths_seen: u32 = 0;
    for (0..cases) |_| {
        const chunks = reader.count();
        const weights = reader.elements(8 * chunks);
        const rows = reader.bytes(block_rows * chunks);
        const tables = try gpa.alloc(Table, @intCast(chunks));
        defer gpa.free(tables);
        const columns = try gpa.alloc(Column, @intCast(chunks));
        defer gpa.free(columns);

        var fold: BitFold = undefined;
        fold.init(tables, weights);
        for (columns, 0..) |*column, j| {
            for (column, 0..) |*byte, p| byte.* = rows[p * chunks + j];
        }
        var folded: [block_rows]E = undefined;
        fold.fold_columns(columns, &folded);

        const expected_columns = reader.elements(block_rows);
        for (expected_columns, 0..) |expected, p| {
            const row = rows[p * chunks ..][0..@intCast(chunks)];
            try std.testing.expectEqual(expected, fold.fold_row(row));
            try std.testing.expectEqual(expected, test_direct(weights, row));
        }
        try testing.expect_elements(expected_columns, &folded);
        widths_seen |= @as(u32, 1) << @intCast(std.math.log2_int(u64, chunks));
    }
    // Rows of 8, 16, 32, 64 and 128 bytes.
    try std.testing.expectEqual(0b1111_1000, widths_seen);
    try reader.expect_end();
}

test "primitives: fold_block_pair matches two row folds" {
    var state: u64 = 0x0009_A12B;
    var weights: [192]E = undefined;
    for (&weights) |*w| w.* = testing.next_element(&state);
    var head_tables: [16]Table = undefined;
    var tail_tables: [8]Table = undefined;
    var head: BitFold = undefined;
    var tail: BitFold = undefined;
    head.init(&head_tables, weights[0..128]);
    tail.init(&tail_tables, weights[128..192]);

    for ([_]u32{ block_rows, 5 }) |len| {
        var head_rows: [block_rows][16]u8 = undefined;
        var tail_rows: [block_rows][8]u8 = undefined;
        for (0..len) |p| {
            for (&head_rows[p]) |*b| b.* = @truncate(testing.next_word(&state));
            for (&tail_rows[p]) |*b| b.* = @truncate(testing.next_word(&state));
        }
        var out: [block_rows]E = @splat(E.zero);
        head.fold_block_pair(16, 8, &tail, head_rows[0..len], tail_rows[0..len], &out);
        for (0..len) |p| {
            const want = head.fold_row(&head_rows[p]).add(tail.fold_row(&tail_rows[p]));
            try std.testing.expectEqual(want, out[p]);
        }
    }
}
