//! The leanVM instruction set, shared by the compiler, which emits it, and the prover, which runs
//! and proves it: the opcodes (`Op`), the hints a compiled program carries for its prover
//! (`RHint`), the program as the compiler hands it over (`CompiledProgram`), and as the prover
//! proves it (`Program`, with its stacked bytecode). Machine words are the verifier's field
//! elements, and `g_pow` is the g-power a bytecode operand or index holds.
//!
//! Upstream: `crates/isa/src/lib.rs`. Its `pretty.rs` formats counts for people and is not ported,
//! and neither is the `Prover` trait of its `prover.rs`, which only `Stats` (`prover.zig`) is.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const assert = stdx.assert;
const E = field.E;
const K = field.K;

pub const program = @import("program.zig");
pub const prover = @import("prover.zig");
pub const dump = @import("dump.zig");
pub const Program = program.Program;
pub const GPowTables = program.GPowTables;
pub const g_pow = program.g_pow;
pub const encode = program.encode;
pub const Stats = prover.Stats;

/// Cells a sponge state occupies. Upstream: `STATE_CELLS`.
pub const state_cells = 13;
/// The rate cells of a state, the nine a block of a message laid out in cells covers.
/// Upstream: `RATE_CELLS`.
pub const rate_cells = 9;

/// An instruction's kind, which is also its table's index and the exponent of its bytecode tag.
/// Upstream: the variants of `Op`, in `verifier::layout`'s `OP_*` order.
pub const Opcode = enum(u8) { xor = 0, mul = 1, set = 2, deref = 3, jump = 4, keccak = 5 };

/// Upstream: `Op`.
pub const Op = union(Opcode) {
    xor: Ternary,
    mul: Ternary,
    /// The immediate stored into `mem[fp + o]`: a full machine word. A `K`-valued constant rides
    /// the low limb with `c1 = 0`.
    set: Set,
    deref: Deref,
    jump: Jump,
    /// The Keccak-f[1600] permutation of a 25-lane state held in thirteen cells, read in the
    /// layout `in_odd` names and written to consecutive cells from `out` in the layout `out_odd`
    /// names (`keccak_cell_lanes` of the verifier's layout): the first `out_cells` of the thirteen
    /// output cells, the others untouched. The cells read are four independently addressed cells
    /// `m`, four consecutive cells from `tail`, the cell `b8`, and four consecutive cells from
    /// `cap`.
    keccak: Keccak,

    pub const Ternary = struct { a: u32, b: u32, c: u32 };
    pub const Set = struct { o: u32, k: E };
    pub const Deref = struct { o1: u32, o2: u32, o3: u32, mode: DerefMode };
    pub const Jump = struct { oc: u32, od: u32, of: u32 };
    pub const Keccak = struct {
        m: [4]u32,
        tail: u32,
        b8: u32,
        cap: u32,
        out: u32,
        in_odd: bool,
        out_odd: bool,
        out_cells: OutCells,
    };
};

/// How many of a `KECCAK`'s thirteen output cells it writes, from `out` on: the first, the first
/// two (a 256-bit digest), or all thirteen (a state a later block reads). Two bytecode flags carry
/// the choice, so the program fixes it, never the prover. Upstream: `OutCells`.
pub const OutCells = enum(u8) {
    one,
    two,
    all,

    pub fn cells(out_cells: OutCells) u32 {
        const result: u32 = switch (out_cells) {
            .one => 1,
            .two => 2,
            .all => state_cells,
        };
        assert(result >= 1);
        assert(result <= state_cells);
        return result;
    }

    /// The bytecode flags: whether output cell 1 is written, and whether cells `2..13` are.
    pub fn flags(out_cells: OutCells) struct { two: bool, all: bool } {
        const two = out_cells != .one;
        const all = out_cells == .all;
        // Writing every cell writes the second.
        if (all) assert(two);
        assert(@as(u32, @intFromBool(two)) + @intFromBool(all) <= 2);
        return .{ .two = two, .all = all };
    }
};

/// The source `DEREF` stores at `mem[loc_o1 * o2]`: a local cell, the return address `g^2 * pc`,
/// or the frame pointer. Encoded as two boolean flags `(f_pc, f_fp)`, at most one of them set.
/// Upstream: `DerefMode`.
pub const DerefMode = enum(u8) {
    cell,
    pc,
    fp,

    pub fn f_pc(mode: DerefMode) bool {
        assert(@backingInt(mode) <= 2);
        const result = mode == .pc;
        if (result) assert(mode != .fp);
        return result;
    }

    pub fn f_fp(mode: DerefMode) bool {
        assert(@backingInt(mode) <= 2);
        const result = mode == .fp;
        if (result) assert(mode != .pc);
        return result;
    }
};

/// Where a computed-advice bit buffer lives: frame cells `fp + base + k` (`stack`), or heap cells
/// from the pointer in `m[fp + ptr]` (`heap`), read at run time. Upstream: `BitsDest`.
pub const BitsDest = union(enum) {
    stack: u32,
    heap: u32,
};

/// A hint resolved to concrete offsets and sizes. Names are indexes into the program's `names`.
/// Upstream: `RHint`, whose variants these are, in its order.
pub const RHint = union(enum) {
    /// Announce a pointer into a reserved run of frames.
    frame_address: struct { offset: u32 },
    /// Reserve `log_g(m[end] * start_inverse)` consecutive frames of `size` cells, then `tail`
    /// cells more, the final, untaken call's frame, of which the call writes only those.
    alloc_frames: struct { ptr: u32, size: u32, end: u32, start_inverse: K, tail: u32 },
    /// Allocate a fresh region of `size` cells and write `g^base` to the cell.
    alloc: struct { ptr: u32, size: u32 },
    /// `alloc` with the cell count read at run time as the g-power exponent of `m[fp + size]`.
    alloc_dyn: struct { ptr: u32, size: u32 },
    /// `alloc` of `sizes[k]` cells, where `m[fp + sel] = g^k`: a dispatched call's frame, sized by
    /// the arm it selects.
    alloc_arm: struct { ptr: u32, sel: u32, sizes: []const u32 },
    /// Write the address of frame cell `cell`, `g^(fp + cell)`, to `fp + ptr`.
    cell_address: struct { ptr: u32, cell: u32 },
    /// Pop stream `name`'s next entry (`len` values) into frame cells `fp + base + k`.
    witness_stack: struct { name: u32, base: u32, len: u32 },
    /// Pop stream `name`'s next entry (`len` values) into heap cells `m[fp + ptr] * g^(lo + k)`.
    witness_heap: struct { name: u32, ptr: u32, lo: u32, len: u32 },
    /// Write `g^max(log2_ceil(value), floor)` into `fp + dst`, where `value` is the integer
    /// reconstructed from the `nbits` bits at `bits`.
    log2_ceil: struct { bits: BitsDest, dst: u32, nbits: u32, floor: u32 },
    /// Write the low `nbits` bits of `m[fp + value]` into `bits`.
    bit_decompose: struct { value: u32, bits: BitsDest, nbits: u32 },
    /// Write the `nbits` bits of `n`, where `m[fp + value] = g^n`, into `bits`.
    bit_decompose_exp: struct { value: u32, bits: BitsDest, nbits: u32 },
    /// Write `g^d_j` for the `ndigits` base-`2^digit_bits` digits `d_j` of `n >> s` into `dst`,
    /// where `m[fp + value] = g^n` with `n < 2^nbits` and `s` is `start` or, given `start_cell`,
    /// the exponent of `m[fp + start_cell]`.
    digit_decompose_exp: struct {
        value: u32,
        dst: BitsDest,
        nbits: u32,
        ndigits: u32,
        digit_bits: u32,
        start: u32,
        start_cell: ?u32,
    },
    /// Write `count` windows of `width` bits of `m[fp + value]`, from bit `start` on, into `dest`
    /// from cell `at` on, as g-powers.
    windows_exp: struct { value: u32, dest: BitsDest, at: u32, start: u32, width: u32, count: u32 },
    /// Write the first `len` limbs of `m[fp + value]` to `m[fp + base..]`.
    field_limbs: struct { value: u32, base: u32, len: u32 },
    /// Write `m[fp + value]^-1` to `m[fp + dst]`, or zero when the value is zero.
    inverse: struct { value: u32, dst: u32 },
    /// A debug print of `m[fp + cell]`, labelled with the name `label`.
    print: struct { label: u32, cell: u32 },

    pub const Kind = std.meta.Tag(RHint);

    /// The hint's name in upstream's spelling, which a conflict it caused reports.
    /// Upstream: `hint_name`.
    pub fn kind_name(kind: Kind) []const u8 {
        const names = [_][]const u8{
            "FrameAddress", "AllocFrames",  "Alloc",           "AllocDyn",
            "AllocArm",     "CellAddress",  "WitnessStack",    "WitnessHeap",
            "Log2Ceil",     "BitDecompose", "BitDecomposeExp", "DigitDecomposeExp",
            "WindowsExp",   "FieldLimbs",   "Inverse",         "Print",
        };
        comptime assert(names.len == @typeInfo(RHint).@"union".field_names.len);
        const index = @backingInt(kind);
        assert(index < names.len);
        return names[index];
    }
};

/// A named witness stream: the entries the `hint_witness` calls of a program pop, in order.
/// Upstream: one `(String, Vec<Vec<E>>)` of the `witness` an execution takes.
pub const Stream = struct {
    name: []const u8,
    /// Entry `i` is `values[entry_ends[i - 1]..entry_ends[i]]`, the first from zero.
    entry_ends: []const u32,
    values: []const E,

    pub fn entry(stream: *const Stream, index: u32) []const E {
        assert(index < stream.entry_ends.len);
        const start: u32 = if (index == 0) 0 else stream.entry_ends[index - 1];
        const end = stream.entry_ends[index];
        assert(start <= end);
        assert(end <= stream.values.len);
        return stream.values[start..end];
    }
};

/// A compiled program: the bytecode, a power of two long, and what its prover needs besides.
/// Upstream: `CompiledProgram`. Its `fn_ranges` and `src_lines` are debug data for failure reports,
/// and are left out: a fault here reports its pc.
pub const CompiledProgram = struct {
    prog: []const Op,
    /// The size of `main`'s frame.
    main_frame: u32,
    /// The allocation and advice hints, by pc: the hints of pc `p` are
    /// `hints[hint_starts[p]..hint_starts[p + 1]]`, in the order they run. Upstream keeps a map
    /// from pc to a `Vec`.
    hints: []const RHint,
    hint_starts: []const u32,
    /// The witness stream names and print labels the hints name.
    names: []const []const u8,

    pub fn hints_at(compiled: *const CompiledProgram, pc: u32) []const RHint {
        assert(pc < compiled.prog.len);
        assert(compiled.hint_starts.len == compiled.prog.len + 1);
        const start = compiled.hint_starts[pc];
        const end = compiled.hint_starts[pc + 1];
        assert(start <= end);
        assert(end <= compiled.hints.len);
        return compiled.hints[start..end];
    }

    pub fn name(compiled: *const CompiledProgram, index: u32) []const u8 {
        assert(index < compiled.names.len);
        const result = compiled.names[index];
        assert(result.len <= dump.name_bytes_max);
        return result;
    }
};

comptime {
    assert(state_cells == 2 * rate_cells - 5);
    assert(@backingInt(Opcode.keccak) == 5);
}

test "isa: the hint names and the output cells are upstream's" {
    try std.testing.expectEqualStrings("FrameAddress", RHint.kind_name(.frame_address));
    try std.testing.expectEqualStrings("AllocArm", RHint.kind_name(.alloc_arm));
    try std.testing.expectEqualStrings("CellAddress", RHint.kind_name(.cell_address));
    try std.testing.expectEqualStrings("Inverse", RHint.kind_name(.inverse));
    try std.testing.expectEqualStrings("Print", RHint.kind_name(.print));
    try std.testing.expectEqual(13, OutCells.all.cells());
    try std.testing.expect(!OutCells.one.flags().two);
    try std.testing.expect(OutCells.two.flags().two and !OutCells.two.flags().all);
    try std.testing.expect(DerefMode.pc.f_pc() and !DerefMode.pc.f_fp());
}

test {
    _ = program;
    _ = prover;
    _ = dump;
}
