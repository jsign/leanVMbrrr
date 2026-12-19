//! The leanVM instruction set, shared by the compiler, which emits it, and the prover, which runs
//! and proves it: the opcodes (`Op`), the hints a compiled program carries for its prover
//! (`RHint`), the program as the compiler hands it over (`CompiledProgram`), and as the prover
//! proves it (`Program`, with its stacked bytecode). Machine words are the verifier's field
//! elements, and `g_pow` is the g-power a bytecode operand or index holds.
//!
//! Upstream: `crates/isa/src/lib.rs`. Its `pretty.rs` formats counts for people and is not ported.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const verifier_bytecode = @import("../verifier/bytecode.zig");
const verifier_layout = @import("../verifier/layout.zig");
const assert = stdx.assert;
const E = field.E;
const K = field.K;

pub const keccak = @import("keccak.zig");
pub const program = @import("program.zig");
pub const prover = @import("prover.zig");
pub const dump = @import("dump.zig");
pub const Program = program.Program;
pub const GPowTables = program.GPowTables;
pub const g_pow = program.g_pow;
pub const encode = program.encode;
pub const Stats = prover.Stats;
pub const KeccakOp = keccak.KeccakOp;
pub const Limbs = keccak.Limbs;

/// Message cells a `KECCAK` reads: a block's nine, the rate lanes 0..17 in a layout.
/// Upstream: `RATE_CELLS`.
pub const rate_cells = verifier_layout.keccak_reads;
/// Capacity cells a `KECCAK` reads, lanes 17..25 two to a cell. Upstream: `CAP_CELLS`.
pub const cap_cells = verifier_layout.keccak_cap_cells;
/// Cells a sponge state occupies: nine rate cells then four capacity cells.
/// Upstream: `STATE_CELLS`.
pub const state_cells = verifier_layout.keccak_state_cells;

/// An instruction's kind, which is also its table's index and the exponent of its bytecode tag.
/// Upstream: the variants of `Op`, in `verifier::layout`'s `OP_*` order.
pub const Opcode = enum(u8) { xor = 0, mul = 1, set = 2, deref = 3, jump = 4, keccak = 5 };

/// Upstream: `Op`.
pub const Op = union(Opcode) {
    xor: Ternary,
    mul: Ternary,
    /// The immediate stored into `mem[fp + o]`: a full 192-bit machine word. A `K`-valued
    /// constant rides the low limb with `c1 = c2 = 0`.
    set: Set,
    deref: Deref,
    jump: Jump,
    /// `KECCAK`: the Keccak-f[1600] permutation of a state whose rate lanes 0..17 nine message
    /// cells give (from byte 0, or byte 8 under `in_odd`) and whose capacity lanes 17..25 four
    /// cells from `cap` give; under `val` input bytes 42..62 and 62..82 come from value slots
    /// `x[0]` and `x[1]`. Writes output under `state` (13 cells), `two` (2 cells), or
    /// `place = o` (20 bytes at byte `o` in 2 or 3 cells).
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
        x: [2]u32,
        flags: KeccakFlags,
    };
};

/// A `KECCAK`'s flags, the bits of one bytecode word (`verifier::layout::KECCAK_FLAG_*`).
/// Upstream: `KeccakFlags`.
pub const KeccakFlags = struct {
    in_odd: bool = false,
    out_odd: bool = false,
    val: bool = false,
    state: bool = false,
    two: bool = false,
    place: ?u8 = null,

    /// The bytecode word, or `null` if `place` names no flag or the flags combine invalidly.
    /// Upstream: `KeccakFlags::word`.
    pub fn word(flags: KeccakFlags) ?u64 {
        const place_bit: u64 = if (flags.place) |o| blk: {
            if (o % 2 != 0 or o >= 16) return null;
            break :blk @as(u64, 1) << @intCast(verifier_layout.keccak_flag_place + o / 2);
        } else 0;
        const result = place_bit |
            (@as(u64, @intFromBool(flags.in_odd)) << verifier_layout.keccak_flag_in_odd) |
            (@as(u64, @intFromBool(flags.out_odd)) << verifier_layout.keccak_flag_out_odd) |
            (@as(u64, @intFromBool(flags.val)) << verifier_layout.keccak_flag_val) |
            (@as(u64, @intFromBool(flags.state)) << verifier_layout.keccak_flag_state) |
            (@as(u64, @intFromBool(flags.two)) << verifier_layout.keccak_flag_two);
        if (!verifier_bytecode.keccak_flags_are_valid(result)) return null;
        assert(result != 0);
        return result;
    }

    /// Decode a bytecode flag word, or `null` if invalid.
    pub fn from_word(raw: u64) ?KeccakFlags {
        if (!verifier_bytecode.keccak_flags_are_valid(raw)) return null;
        var place: ?u8 = null;
        for (0..8) |k| {
            if ((raw >> @intCast(verifier_layout.keccak_flag_place + k)) & 1 == 1) {
                place = @intCast(2 * k);
            }
        }
        const decoded: KeccakFlags = .{
            .in_odd = (raw >> verifier_layout.keccak_flag_in_odd) & 1 == 1,
            .out_odd = (raw >> verifier_layout.keccak_flag_out_odd) & 1 == 1,
            .val = (raw >> verifier_layout.keccak_flag_val) & 1 == 1,
            .state = (raw >> verifier_layout.keccak_flag_state) & 1 == 1,
            .two = (raw >> verifier_layout.keccak_flag_two) & 1 == 1,
            .place = place,
        };
        assert(decoded.word().? == raw);
        return decoded;
    }

    /// Cells written from `out`: 13 under `state`, 2 under `two`, or `placed_cells(o)`.
    /// Upstream: `KeccakFlags::written`.
    pub fn written(flags: KeccakFlags) u32 {
        const result: u32 = if (flags.place) |o|
            verifier_layout.placed_cells(o)
        else if (flags.two)
            2
        else
            state_cells;
        assert(result >= 2);
        assert(result <= state_cells);
        return result;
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
    /// `hints[hint_starts[p]..hint_starts[p + 1]]`, in the order they run.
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
    assert(state_cells == rate_cells + cap_cells);
    assert(state_cells == 13);
    assert(@backingInt(Opcode.keccak) == 5);
}

test "isa: the hint names and KECCAK flags are upstream's" {
    try std.testing.expectEqualStrings("FrameAddress", RHint.kind_name(.frame_address));
    try std.testing.expectEqualStrings("AllocArm", RHint.kind_name(.alloc_arm));
    try std.testing.expectEqualStrings("CellAddress", RHint.kind_name(.cell_address));
    try std.testing.expectEqualStrings("Inverse", RHint.kind_name(.inverse));
    try std.testing.expectEqualStrings("Print", RHint.kind_name(.print));
    const placed14: KeccakFlags = .{ .place = 14 };
    try std.testing.expect(placed14.word() != null);
    try std.testing.expectEqual(3, placed14.written());
    try std.testing.expectEqual(placed14, KeccakFlags.from_word(placed14.word().?).?);
    try std.testing.expectEqual(@as(?u64, null), (KeccakFlags{ .place = 16 }).word());
    try std.testing.expectEqual(@as(?u64, null), (KeccakFlags{ .place = 3 }).word());
    try std.testing.expectEqual(@as(?u64, null), (KeccakFlags{ .two = true, .place = 0 }).word());
    try std.testing.expect(DerefMode.pc.f_pc() and !DerefMode.pc.f_fp());
}

test {
    _ = keccak;
    _ = program;
    _ = prover;
    _ = dump;
}
