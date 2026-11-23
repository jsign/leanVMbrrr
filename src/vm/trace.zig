//! Per-opcode trace rows, emitted during execution and assembled into a `Trace`.
//!
//! A row carries only what the witness fill cannot recover: the step's `(pc, fp)` and the access
//! counts read at access time. Everything else is a function of those: operands and immediates
//! come from `prog[pc]`, addresses from `fp` plus those operands, and values from the final memory
//! image, which is write-once and so still holds what each accessed cell held when it was
//! accessed. An access count is held as its exponent: the column holds `g^k`, the row `k`.
//!
//! Upstream: `crates/stable_prover/lean_vm_core/src/cpu/trace.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const isa = @import("../isa/isa.zig");
const assert = stdx.assert;

pub const tables_count = 6;
/// Cells one `KECCAK` row flushes: thirteen read, thirteen written or, past what it writes,
/// cancelled. Upstream: `keccak::ROW_CELLS`.
pub const row_cells = 2 * isa.state_cells;

/// An `XOR` or `MUL` row: the three cells are `fp + a`, `fp + b`, `fp + c`. Upstream: `Xrow`.
pub const Xrow = extern struct {
    pc: u32,
    fp: u32,
    ra: u32,
    rb: u32,
    rc: u32,
    bytecode_read: u32,
};

/// Upstream: `Srow`.
pub const Srow = extern struct {
    pc: u32,
    fp: u32,
    r: u32,
    bytecode_read: u32,
};

/// Upstream: `Drow`.
pub const Drow = extern struct {
    pc: u32,
    fp: u32,
    r1: u32,
    r2: u32,
    r3: u32,
    bytecode_read: u32,
};

/// Upstream: `Jrow`.
pub const Jrow = extern struct {
    pc: u32,
    fp: u32,
    rc: u32,
    rd: u32,
    rf: u32,
    bytecode_read: u32,
};

/// A `KECCAK` row: the access count of each cell, in the order the table flushes them (the four
/// `m` cells, the four `tail` cells, `b8`, the four `cap` cells, then the thirteen output cells),
/// zero for one the row does not write. Upstream: `Krow`.
pub const Krow = extern struct {
    pc: u32,
    fp: u32,
    r: [row_cells]u32,
    bytecode_read: u32,
};

/// The rows of a run, a slice per table, and the per-pc execution counts. Upstream: `Trace`.
pub const Trace = struct {
    xor: []const Xrow,
    mul: []const Xrow,
    set: []const Srow,
    deref: []const Drow,
    jump: []const Jrow,
    keccak: []const Krow,
    /// Per-pc execution count: the column holds `g^bytecode_count[pc]`.
    bytecode_count: []const u32,
    /// One past the highest access count, of a cell or a pc: the g-powers a fill looks up.
    counts: u64,

    /// Rows per instruction table, in `Stats.tables` order. Upstream: `row_counts`.
    pub fn row_counts(trace: *const Trace) [tables_count]u64 {
        const result = [tables_count]u64{
            trace.xor.len,   trace.mul.len,  trace.set.len,
            trace.deref.len, trace.jump.len, trace.keccak.len,
        };
        assert(result[0] == trace.xor.len);
        assert(trace.counts >= 1);
        return result;
    }
};

comptime {
    assert(@sizeOf(Xrow) == 24);
    assert(@sizeOf(Krow) == 4 * (3 + row_cells));
    assert(isa.Stats.tables.len == tables_count);
}
