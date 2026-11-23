//! The statistics a proof returns with it.
//!
//! Upstream: `crates/isa/src/prover.rs`. Its `Prover` trait, which the crates both provers share
//! dispatch through, has no port: there is one prover here.

const std = @import("std");
const stdx = @import("../stdx.zig");
const assert = stdx.assert;

const tables_count = 6;

/// Run statistics returned with a proof. Upstream: `Stats`.
pub const Stats = struct {
    /// Executed instructions.
    cycles: u64,
    /// Rows per table the program executed, in the order of `tables`.
    table_heights: [tables_count]u64,
    /// Committed words: the columns' lengths, before the stack's pad to a power of two.
    total_committed: u64,
    /// Cells actually touched, before the pad to a power of two.
    memory_used: u64,

    /// Table names in `table_heights` order. Upstream: `Stats::TABLES`.
    pub const tables = [tables_count][]const u8{ "XOR", "MUL", "SET", "DEREF", "JUMP", "KECCAK" };

    /// Each executed instruction is a row of one table.
    pub fn rows_total(stats: *const Stats) u64 {
        var total: u64 = 0;
        for (stats.table_heights) |height| total += height;
        assert(total == stats.cycles);
        assert(total <= std.math.maxInt(u64) / 2);
        return total;
    }
};

comptime {
    assert(Stats.tables.len == tables_count);
    assert(std.mem.eql(u8, Stats.tables[5], "KECCAK"));
}
