//! The lowered instructions and hints, between the AST and the bytecode: frame offsets resolved,
//! function entries and jump targets not yet.
//!
//! Upstream: `crates/zkdsl_compiler/src/ir.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const isa = @import("../isa/isa.zig");
const ast = @import("ast.zig");
const assert = stdx.assert;
const E = field.E;
const Sym = ast.Sym;

/// A frame offset. Upstream: `Off`.
pub const Off = u32;

/// A `SET` immediate. Upstream: `KVal`.
pub const KVal = union(enum) {
    /// The stride to the next frame in a reserved loop run.
    frame_size,
    constant: E,
    /// A function's entry address.
    entry: Sym,
    /// The halt sentinel pc `g^(B-1)`.
    end_sentinel,
    /// Instruction `index` of this function, backpatched (`patch_local`).
    local: u32,
    /// Instruction `index` of the function `name`: a `match` arm's entry.
    at: struct { name: Sym, index: u32 },
};

/// Upstream: `LOp`.
pub const LOp = union(enum) {
    set: struct { o: Off, k: KVal },
    xor: isa.Op.Ternary,
    mul: isa.Op.Ternary,
    /// `x * b = c`, `c` already written: the `MUL` back-solves the unwritten `x`.
    solve: struct { x: Off, b: Off, c: Off },
    /// `dst = src * one`, a copy: `one` is a cell the lowering set to 1 on every path to here.
    copy: struct { src: Off, one: Off, dst: Off },
    deref: isa.Op.Deref,
    jump: isa.Op.Jump,
    /// `dst = m[x * g^(tables + first)]`: slot `x = g^j` of the jump table at `first`.
    slot: struct { x: Off, first: u32, dst: Off },
    keccak: isa.Op.Keccak,
};

/// A loop run's frame count: constant, or `log_g(m[cell] / g^start)` at run time.
/// Upstream: `LoopCount`.
pub const LoopCount = union(enum) {
    constant: u64,
    bound: struct { cell: Off, start: u64 },
};

/// A prover hint attached to an instruction, its sizes resolved once every frame is laid out.
/// Upstream: `Hint`. A resolved hint's witness name or print label is a symbol here, and becomes
/// an index into the program's names at assembly.
pub const Hint = union(enum) {
    next_frame_address,
    /// Reserve the loop run, the final untaken call's frame included.
    alloc_loop_frames: struct { ptr: Off, callee: Sym, count: LoopCount, tail: u32 },
    alloc_frame: struct { ptr: Off, callee: Sym },
    /// `alloc_frame` for a dispatched call: the frame of `callees[k]`, a run of the node items
    /// (symbols), where `m[fp * g^sel] = g^k` selects the arm.
    alloc_arm: struct { ptr: Off, sel: Off, callees: ast.List },
    alloc_buffer: struct { ptr: Off, size: u32 },
    alloc_buffer_dyn: struct { ptr: Off, size: Off },
    resolved: isa.RHint,
};

/// Upstream: `LInstr`. Its hints are `hints[hints_start..][0..hints_count]` of the lowering.
pub const LInstr = struct {
    op: LOp,
    line: u32,
    hints_start: u32,
    hints_count: u32,
};

/// A resolved run of consecutive cells: a frame run, or a heap slice (the pointer's cell and the
/// first g-power offset). Upstream: `CellRun`.
pub const CellRun = union(enum) {
    stack: struct { base: Off, len: u32 },
    heap: struct { ptr: Off, lo: u32, len: u32 },

    pub fn len(run: CellRun) u32 {
        const result = switch (run) {
            .stack => |s| s.len,
            .heap => |h| h.len,
        };
        assert(result < 1 << 32);
        assert(@TypeOf(result) == u32);
        return result;
    }
};

comptime {
    assert(@sizeOf(LInstr) <= 72);
}
