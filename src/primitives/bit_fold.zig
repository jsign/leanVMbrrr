//! Weighted sums of packed bit rows, the fold that turns witness bits into values of E.
//!
//! A row is a whole number of bytes, and every bit of it carries a fixed weight in E:
//!
//!     fold(row) = the sum of w_s over the bits s of the row that are set
//!
//! The map is linear over GF(2) in the row's bits, so it splits into one piece per byte: a table
//! of the 256 subset sums of a byte's eight weights, and one lookup per byte.
//!
//! Upstream: `crates/stable_prover/primitives/src/bit_fold.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const root_field = @import("../field.zig");
const field = @import("field.zig");
const testing = @import("testing.zig");
const assert = stdx.assert;
const E = root_field.E;

/// Rows per `fold_columns`. Upstream: `BLOCK`.
pub const block_rows = 64;
/// The subset sums of one byte's weights, each the `u128` of its limbs, low first: one load per
/// lookup.
pub const Table = [256]u128;
/// The bytes of one byte column of a block: byte `j` of each of its rows.
pub const Column = [block_rows]u8;

comptime {
    // A table entry is read as an element of E: the same bytes, `c0` first.
    assert(@sizeOf(u128) == @sizeOf(E));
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
        var sum: u128 = 0;
        for (row, fold.tables) |byte, *table| sum ^= table[byte];
        return field.from_u128(sum);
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
    table[0] = 0;
    for (1..256) |v| {
        const low: u32 = @ctz(v);
        const rest = v & (v - 1);
        assert(low < 8);
        assert(rest < v);
        table[v] = table[rest] ^ field.to_u128(weights[low]);
    }
    assert(table[1] == field.to_u128(weights[0]));
    assert(table[128] == field.to_u128(weights[7]));
}

fn fold_columns_rows(tables: []const Table, columns: []const Column, target: *[block_rows]E) void {
    assert(tables.len == columns.len);
    for (target, 0..) |*slot, row| {
        var sum: u128 = 0;
        for (columns, tables) |*column, *table| sum ^= table[column[row]];
        slot.* = field.from_u128(sum);
    }
}

/// The definition: the sum of the weights of the set bits, bit `s` being bit `s % 8` of byte
/// `s / 8`. Upstream: `direct`.
fn test_direct(weights: []const E, row: []const u8) E {
    assert(weights.len == 8 * row.len);
    var sum = E.zero;
    for (weights, 0..) |weight, s| {
        if ((row[s / 8] >> @intCast(s % 8)) & 1 == 1) sum = sum.add(weight);
    }
    if (row.len == 0) assert(sum.equal(E.zero));
    return sum;
}

// The vectors cover upstream's `folds_match_definition`, and narrower rows than its own.
test "primitives: bit folds match upstream at every row width" {
    const gpa = std.testing.allocator;
    var reader = try testing.Reader.open(gpa, "generated/prover_primitives/bit_fold.bin");
    defer reader.close(gpa);

    const cases = reader.count();
    try std.testing.expectEqual(8, cases);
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

        // Upstream's `fold_row` of each row, then its `fold_columns` of the block.
        const expected_rows = reader.elements(block_rows);
        const expected_columns = reader.elements(block_rows);
        for (expected_rows, 0..) |expected, p| {
            const row = rows[p * chunks ..][0..@intCast(chunks)];
            try std.testing.expectEqual(expected, fold.fold_row(row));
            try std.testing.expectEqual(expected, test_direct(weights, row));
        }
        try testing.expect_elements(expected_columns, &folded);
        widths_seen |= @as(u32, 1) << @intCast(std.math.log2_int(u64, @max(chunks, 1)));
    }
    // Rows of 1, 2, 8, 16, 32, 64 and 128 bytes, and the empty row.
    try std.testing.expectEqual(0b1111_1011, widths_seen);
    try reader.expect_end();
}
