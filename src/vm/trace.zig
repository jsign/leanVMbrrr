//! Per-opcode trace rows, emitted during execution and assembled into a `Trace`.
//!
//! A row carries only what the witness fill cannot recover: the step's `(pc, fp)` and the access
//! counts read at access time (plus `KECCAK`'s unpinned read fill and placed-write fills).
//! Everything else is a function of those: operands and immediates come from `prog[pc]`,
//! addresses from `fp` plus those operands, and values from the final memory image, which is
//! write-once and so still holds what each accessed cell held when it was accessed. An access
//! count is held as its exponent: the column holds `g^k`, the row `k`.
//!
//! Upstream: `crates/prover/lean_vm_core/src/cpu/trace.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const verifier_layout = @import("../verifier/layout.zig");
const isa = @import("../isa/isa.zig");
const assert = stdx.assert;

pub const tables_count = 6;
/// Cells one `KECCAK` row flushes: nine message cells, four capacity cells, the value slots' four
/// read, then thirteen written or, past what it writes, cancelled. Upstream: `keccak::ROW_CELLS`.
pub const row_cells = verifier_layout.keccak_counts;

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

/// A `KECCAK` row: the access count of each cell in flush order (nine message cells, four
/// capacity cells, four value-slot cells, then thirteen output cells, zero for one not written),
/// the read limb with no lane, and a placed write's fills `[fill_b, part_b, part_a, fill_a]`.
/// Upstream: `Krow`.
pub const Krow = extern struct {
    pc: u32,
    fp: u32,
    r: [row_cells]u32,
    bytecode_read: u32,
    fill: u64,
    placed: [4]u64,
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
    assert(row_cells == 30);
    assert(@sizeOf(Xrow) == 24);
    assert(@sizeOf(Krow) == 176);
    assert(isa.Stats.tables.len == tables_count);
}
