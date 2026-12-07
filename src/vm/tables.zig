//! The six instruction tables of the prover: their committed columns, and how a run fills them.
//!
//! Columns are K-valued. The pc, fp, operands, counts and flags are single K columns; a machine
//! word is two, a limb each. Nothing a row derives is a column: an address `fp * o`, an `XOR` or
//! `MUL` result, the `DEREF` store and the `JUMP` successors each ride the bus as the degree-two
//! coordinate that carries them. The tables themselves, their column names, flushes and padding
//! rows, are the verifier's (`src/verifier/layout.zig`): here are the prover's local indexes, which
//! are checked against those names, and the fill.
//!
//! Upstream: `crates/stable_prover/lean_vm_core/src/tables.rs`. A table's flushes
//! (`FlushBuilder`, `Table::flushes`) are the verifier's tuples, over the table's monomials
//! (`tables` of `src/verifier/layout.zig`), which `src/vm/layout.zig` makes the bus blocks of: the
//! same polynomials, so they are not written twice. Its identities (`Table::constraint`) are
//! here, beside its columns, and so is its fill. Upstream dispatches through a `dyn Table` per
//! table; here a table is its opcode, and its fill a function of the row.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const primitives_field = @import("../primitives/field.zig");
const keccak = @import("../keccak.zig");
const verifier_layout = @import("../verifier/layout.zig");
const isa = @import("../isa/isa.zig");
const Pool = @import("../parallel/pool.zig");
const trace_file = @import("trace.zig");
const execute_file = @import("execute.zig");
const vm_keccak = @import("keccak.zig");
const assert = stdx.assert;
const K = field.K;
const E = field.E;
const Op = isa.Op;
const Opcode = isa.Opcode;
const Trace = trace_file.Trace;
const Memory = execute_file.Memory;

pub const tables_count = verifier_layout.tables_count;
pub const table_widths = verifier_layout.table_widths;
const state_lanes = keccak.state_lanes;
const state_cells = isa.state_cells;
const row_cells = trace_file.row_cells;

// ---- XOR / MUL ---------------------------------------------------------------------------------
//
// `XOR` and `MUL` share their columns and their fill. They differ in their opcode tag and in how
// the destination cell's value rides the bus: `va + vb` for `XOR`, `va * vb` in E for `MUL`.

/// Upstream: `mod arith`.
pub const arith = struct {
    pub const pc = 0;
    pub const fp = 1;
    pub const o_a = 2;
    pub const o_b = 3;
    pub const o_c = 4;
    /// The two read words, two limbs each. The result is derived.
    pub const va_lo = 5;
    pub const va_hi = 6;
    pub const vb_lo = 7;
    pub const vb_hi = 8;
    pub const ra = 9;
    pub const rb = 10;
    pub const rc = 11;
    pub const rbc = 12;
    pub const width = 13;
};

// ---- SET ---------------------------------------------------------------------------------------

/// Upstream: `mod set`.
pub const set = struct {
    pub const pc = 0;
    pub const fp = 1;
    pub const o = 2;
    /// The stored immediate's two limbs ride the bytecode's spare slots.
    pub const k_lo = 3;
    pub const k_hi = 4;
    pub const r = 5;
    pub const rbc = 6;
    pub const width = 7;
};

// ---- DEREF -------------------------------------------------------------------------------------

/// Upstream: `mod deref`.
pub const deref = struct {
    pub const pc = 0;
    pub const fp = 1;
    pub const o1 = 2;
    pub const o2 = 3;
    pub const o3 = 4;
    pub const fpc = 5;
    pub const ffp = 6;
    /// The pointer word is a single K limb: its extension limb is provably zero.
    pub const p = 7;
    /// The local cell, a full machine word. The store is derived from it, the flags, pc and fp.
    pub const v3_lo = 8;
    pub const v3_hi = 9;
    pub const r1 = 10;
    pub const r2 = 11;
    pub const r3 = 12;
    pub const rbc = 13;
    pub const width = 14;
};

// ---- JUMP --------------------------------------------------------------------------------------

/// Upstream: `mod jump`.
pub const jump = struct {
    pub const pc = 0;
    pub const fp = 1;
    pub const oc = 2;
    pub const od = 3;
    pub const of = 4;
    /// The condition, destination and frame words are K-valued, a limb each.
    pub const v_cond = 5;
    pub const v_pc = 6;
    pub const v_fp = 7;
    pub const rc = 8;
    pub const rd = 9;
    pub const rf = 10;
    pub const rbc = 11;
    /// Committed, never flushed: the inverse hint `w = cond^-1` and the taken flag `b` it
    /// certifies.
    pub const w = 12;
    pub const b = 13;
    pub const width = 14;
};

/// One identity of a table, `linear + left * right` over its local columns, which vanishes on
/// every valid row. A table's identities are weighted by its own range of `xi` powers and summed
/// into its summand. Upstream: a term of `Table::constraint`.
pub const Identity = struct { linear: u32, left: u32, right: u32 };

/// `JUMP`'s two identities, `b = cond * w` and `cond * (b + 1) = 0`, which together force
/// `b = [cond != 0]`: with `cond != 0` the second gives `b = 1` and the first `w = cond^-1`, and
/// with `cond = 0` the first gives `b = 0`. The selections need none: the state push carries each
/// as its own degree-two coordinate. The condition is K-valued, so both are single-lane.
/// Upstream: `JumpTable::constraint`.
const jump_identities = [_]Identity{
    .{ .linear = jump.b, .left = jump.v_cond, .right = jump.w },
    .{ .linear = jump.v_cond, .left = jump.v_cond, .right = jump.b },
};

/// Table `opcode`'s identities: none but `JUMP`'s. A value that rides the bus as a coordinate
/// needs no identity. Upstream: `Table::constraint` and `Table::n_constraints`.
pub fn identities(opcode: u32) []const Identity {
    assert(opcode < tables_count);
    const jumps = opcode == verifier_layout.op_jump;
    const result: []const Identity = if (jumps) &jump_identities else &.{};
    assert(result.len == verifier_layout.tables[opcode].n_constraints());
    return result;
}

test "vm: JUMP's identities vanish on an honest row, taken or not" {
    // Upstream: `jump_identities_vanish_on_an_honest_row`.
    for ([_]u64{ 0, 0x9e37_79b9_7f4a_7c15 }) |condition| {
        var row: [jump.width]E = @splat(E.zero);
        row[jump.v_cond] = .{ .c0 = condition, .c1 = 0 };
        if (condition != 0) {
            row[jump.w] = .{ .c0 = (K{ .word = condition }).invert().word, .c1 = 0 };
            row[jump.b] = E.one;
        }
        var expected: [2]E = undefined;
        verifier_layout.tables[verifier_layout.op_jump].constraints(&row, &expected);
        for (identities(verifier_layout.op_jump), expected) |identity, value| {
            const product = row[identity.left].multiply(row[identity.right]);
            try std.testing.expect(row[identity.linear].add(product).equal(E.zero));
            try std.testing.expect(value.equal(E.zero));
        }
    }
}

// ---- KECCAK ------------------------------------------------------------------------------------
//
// The four `m` cells and `b8` are addressed independently at `fp * o_i`, and the four `tail`
// cells, the four `cap` cells and the thirteen output cells are runs from `fp * o_T`, `fp * o_C`
// and `fp * o_O`. The fifty lanes are value columns with local indexes, but no committed block of
// their own: an input lane is a slot of `q_keccak`, and the output lanes' claims are the Keccak
// reduction's claim on the output.

/// Upstream: `mod keccakt`.
pub const keccakt = struct {
    pub const pc = 0;
    pub const fp = 1;
    /// The g-powers of the eight offset operands, as `KeccakOp` orders them.
    pub const o_m0 = 2;
    pub const in_odd = o_m0 + 8;
    pub const out_odd = in_odd + 1;
    /// Whether output cell 1 is written, and whether cells `2..13` are.
    pub const out_two = out_odd + 1;
    pub const out_all = out_two + 1;
    /// The read limb that holds no lane.
    pub const free = out_all + 1;
    pub const v_in = free + 1;
    pub const v_out = v_in + state_lanes;
    /// One read count per cell, in flush order.
    pub const r0 = v_out + state_lanes;
    pub const rbc = r0 + row_cells;
    pub const width = rbc + 1;
};

/// The fewest committed columns of a table's row, `SET`'s: a run of `n` steps commits at least
/// `n` times it, which bounds the steps of a provable run. Upstream: `MIN_COMMITTED_COLUMNS`.
pub const min_committed_columns = set.width;

/// What each cell a `KECCAK` row touches is addressed by, in flush order (the four `m` cells, the
/// four `tail` cells, `b8`, the four `cap` cells, then the thirteen output cells): the offset
/// operand it follows, in the order of their bytecode slots, and how far. Upstream:
/// `KECCAK_CELLS`.
const keccak_cells: [row_cells]KeccakCell = blk: {
    var cells: [row_cells]KeccakCell = undefined;
    for (&cells, 0..) |*cell, c| {
        cell.* = if (c < 4)
            .{ .operand = c, .step = 0 }
        else if (c < 8)
            .{ .operand = 4, .step = c - 4 }
        else if (c == 8)
            .{ .operand = 5, .step = 0 }
        else if (c < state_cells)
            .{ .operand = 6, .step = c - 9 }
        else
            .{ .operand = 7, .step = c - state_cells };
    }
    break :blk cells;
};

const KeccakCell = struct { operand: u32, step: u32 };

/// A `KECCAK` instruction: its offset operands `m`, `tail`, `b8`, `cap` and `out` in the order of
/// their bytecode slots, its two layout flags, and the output cells it writes. Upstream:
/// `KeccakOp`.
pub const KeccakOp = struct {
    offsets: [8]u32,
    in_odd: bool,
    out_odd: bool,
    out_cells: isa.OutCells,

    pub fn of(op: *const Op.Keccak) KeccakOp {
        const result: KeccakOp = .{
            .offsets = .{ op.m[0], op.m[1], op.m[2], op.m[3], op.tail, op.b8, op.cap, op.out },
            .in_odd = op.in_odd,
            .out_odd = op.out_odd,
            .out_cells = op.out_cells,
        };
        assert(result.offsets[7] == op.out);
        assert(result.out_cells.cells() <= state_cells);
        return result;
    }

    /// Cell `c`, in flush order, of a row at frame `fp`. Upstream: `cell`.
    pub fn cell(op: *const KeccakOp, fp: u32, c: u32) u32 {
        const parts = op.cell_parts(c);
        const result = fp + parts.offset + parts.step;
        assert(result >= fp);
        assert(result - fp >= parts.step);
        return result;
    }

    /// Cell `c` of a row at frame `fp` is `fp + offset + step`. Upstream: `cell_parts`.
    pub fn cell_parts(op: *const KeccakOp, c: u32) struct { offset: u32, step: u32 } {
        assert(c < row_cells);
        const entry = keccak_cells[c];
        assert(entry.operand < op.offsets.len);
        return .{ .offset = op.offsets[entry.operand], .step = entry.step };
    }
};

/// The one limb of a row's read cells that holds no lane, in the even layout and in the odd one.
/// Upstream: `FREE_LIMB`.
const free_limb = [2]FreeLimb{ free_limb_of(false), free_limb_of(true) };

const FreeLimb = struct { cell: u32, high: bool };

fn free_limb_of(comptime odd: bool) FreeLimb {
    const lanes = verifier_layout.keccak_cell_lanes(odd);
    // A state's 25 lanes fill 26 limbs but one.
    comptime assert(2 * lanes.len == state_lanes + 1);
    comptime assert(lanes.len == state_cells);
    for (lanes, 0..) |cell_lanes, c| {
        if (cell_lanes.low == null) return .{ .cell = c, .high = false };
        if (cell_lanes.high == null) return .{ .cell = c, .high = true };
    }
    unreachable;
}

comptime {
    // Each table's columns are the verifier's, in number and in name.
    const names = struct {
        fn check(opcode: u32, index: u32, name: []const u8) void {
            assert(std.mem.eql(u8, verifier_layout.tables[opcode].columns[index], name));
        }
    };
    @setEvalBranchQuota(100_000);
    for ([_]u32{ verifier_layout.op_xor, verifier_layout.op_mul }) |opcode| {
        assert(table_widths[opcode] == arith.width);
        names.check(opcode, arith.va_lo, "va_0");
        names.check(opcode, arith.rbc, "cnt_bc");
    }
    assert(table_widths[verifier_layout.op_set] == set.width);
    names.check(verifier_layout.op_set, set.k_hi, "k_1");
    assert(table_widths[verifier_layout.op_deref] == deref.width);
    names.check(verifier_layout.op_deref, deref.p, "ptr");
    names.check(verifier_layout.op_deref, deref.r2, "cnt_target");
    assert(table_widths[verifier_layout.op_jump] == jump.width);
    names.check(verifier_layout.op_jump, jump.w, "w");
    names.check(verifier_layout.op_jump, jump.rf, "cnt_f");
    assert(table_widths[verifier_layout.op_keccak] == keccakt.width);
    assert(keccakt.v_in == verifier_layout.keccak_in);
    assert(keccakt.v_out == verifier_layout.keccak_out);
    assert(keccakt.r0 == verifier_layout.keccak_cnt);
    names.check(verifier_layout.op_keccak, keccakt.free, "free");
    // A table's read counts, each flushed alone on the count tree, are one run of its columns
    // that ends at the bytecode read's. Upstream: `Table::count_columns`.
    const first_counts = [tables_count]u32{
        arith.ra, arith.ra, set.r, deref.r1, jump.rc, keccakt.r0,
    };
    const last_counts = [tables_count]u32{
        arith.rbc, arith.rbc, set.rbc, deref.rbc, jump.rbc, keccakt.rbc,
    };
    for (&verifier_layout.tables, first_counts, last_counts) |*table, first, last| {
        assert(table.count_columns.len == last - first + 1);
        for (table.count_columns, first..) |column, expected| assert(column == expected);
    }
    // SET has the fewest columns.
    for (table_widths) |width| assert(width >= min_committed_columns);
    assert(free_limb[0].cell == 8 and free_limb[0].high);
    assert(free_limb[1].cell == 0 and !free_limb[1].high);
}

// ---- The fill ----------------------------------------------------------------------------------

/// What a table needs to fill its columns: the trace rows, the final memory image for the values
/// read, and `g^0..` for the addresses, operands and counts. Upstream: `FillCtx`.
pub const FillContext = struct {
    trace: *const Trace,
    memory: *const Memory,
    gpow: []const K,
    prog: []const Op,

    /// `g^i`, from `gpow` or computed past it: a `DEREF`'s `o2` can exceed every cell the run used.
    fn g_at(context: *const FillContext, k: u64) u64 {
        const result = if (k < context.gpow.len)
            context.gpow[@intCast(k)].word
        else
            primitives_field.g_pow(k).word;
        assert(result != 0);
        return result;
    }

    /// The two limbs of the word in memory cell `address`. Upstream: `limbs`.
    fn limbs(context: *const FillContext, address: u64) [2]u64 {
        const word = context.memory.word(address);
        assert(address < context.memory.len());
        assert(context.gpow.len > 0);
        return .{ word.c0, word.c1 };
    }
};

/// The values a row of table `opcode` holds, in its local column order. A `KECCAK` row holds its
/// committed states too: the state after `depth` rounds follows its columns.
fn row_width(comptime opcode: Opcode) u32 {
    const keccak_extra: u32 = if (opcode == .keccak) state_lanes else 0;
    comptime assert(@backingInt(opcode) < tables_count);
    comptime assert(table_widths[@backingInt(opcode)] >= min_committed_columns);
    return table_widths[@backingInt(opcode)] + keccak_extra;
}

fn row_arith(context: *const FillContext, row: *const trace_file.Xrow, values: []u64) void {
    assert(values.len == arith.width);
    const operands = switch (context.prog[row.pc]) {
        .xor, .mul => |ternary| ternary,
        else => unreachable,
    };
    const va = context.limbs(@as(u64, row.fp) + operands.a);
    const vb = context.limbs(@as(u64, row.fp) + operands.b);
    values[0..arith.width].* = .{
        context.g_at(row.pc),            context.g_at(row.fp),     context.g_at(operands.a),
        context.g_at(operands.b),        context.g_at(operands.c), va[0],
        va[1],                           vb[0],                    vb[1],
        context.g_at(row.ra),            context.g_at(row.rb),     context.g_at(row.rc),
        context.g_at(row.bytecode_read),
    };
    assert(values[arith.va_lo] == va[0]);
}

fn row_set(context: *const FillContext, row: *const trace_file.Srow, values: []u64) void {
    assert(values.len == set.width);
    const instruction = switch (context.prog[row.pc]) {
        .set => |instruction| instruction,
        else => unreachable,
    };
    values[0..set.width].* = .{
        context.g_at(row.pc),            context.g_at(row.fp), context.g_at(instruction.o),
        instruction.k.c0,                instruction.k.c1,     context.g_at(row.r),
        context.g_at(row.bytecode_read),
    };
    assert(values[set.k_hi] == instruction.k.c1);
}

fn row_deref(context: *const FillContext, row: *const trace_file.Drow, values: []u64) void {
    assert(values.len == deref.width);
    const instruction = switch (context.prog[row.pc]) {
        .deref => |instruction| instruction,
        else => unreachable,
    };
    const pointer = context.memory.word(@as(u64, row.fp) + instruction.o1);
    // The interpreter refuses a pointer outside K.
    assert(pointer.c1 == 0);
    const v3 = context.limbs(@as(u64, row.fp) + instruction.o3);
    values[0..deref.width].* = .{
        context.g_at(row.pc),                  context.g_at(row.fp),
        context.g_at(instruction.o1),          context.g_at(instruction.o2),
        context.g_at(instruction.o3),          @intFromBool(instruction.mode.f_pc()),
        @intFromBool(instruction.mode.f_fp()), pointer.c0,
        v3[0],                                 v3[1],
        context.g_at(row.r1),                  context.g_at(row.r2),
        context.g_at(row.r3),                  context.g_at(row.bytecode_read),
    };
}

fn row_jump(context: *const FillContext, row: *const trace_file.Jrow, values: []u64) void {
    assert(values.len == jump.width);
    const instruction = switch (context.prog[row.pc]) {
        .jump => |instruction| instruction,
        else => unreachable,
    };
    const condition = context.memory.word(@as(u64, row.fp) + instruction.oc);
    const target = context.memory.word(@as(u64, row.fp) + instruction.od);
    const frame = context.memory.word(@as(u64, row.fp) + instruction.of);
    // The three cells are K-valued on every row: the interpreter refuses anything else.
    assert(condition.c1 == 0);
    // The is-nonzero witness `w = cond^-1`, zero where the condition is, and the taken flag
    // `b = [cond != 0]`. The condition lies in K, so the inversion runs in K.
    const taken = condition.c0 != 0;
    const inverse: u64 = if (taken) (K{ .word = condition.c0 }).invert().word else 0;
    values[0..jump.width].* = .{
        context.g_at(row.pc),         context.g_at(row.fp),         context.g_at(instruction.oc),
        context.g_at(instruction.od), context.g_at(instruction.of), condition.c0,
        target.c0,                    frame.c0,                     context.g_at(row.rc),
        context.g_at(row.rd),         context.g_at(row.rf),         context.g_at(row.bytecode_read),
        inverse,                      @intFromBool(taken),
    };
}

/// Every column of a `KECCAK` row, its committed states after them: the input lanes are the
/// states' first, and the output lanes the input permuted again, since a row writes only the
/// output cells its bytecode requests.
fn row_keccak(context: *const FillContext, row: *const trace_file.Krow, values: []u64) void {
    assert(values.len == keccakt.width + state_lanes);
    const op = switch (context.prog[row.pc]) {
        .keccak => |*instruction| KeccakOp.of(instruction),
        else => unreachable,
    };
    for (op.offsets, values[keccakt.o_m0..][0..8]) |offset, *value| value.* = context.g_at(offset);
    values[keccakt.pc] = context.g_at(row.pc);
    values[keccakt.fp] = context.g_at(row.fp);
    const flags = op.out_cells.flags();
    values[keccakt.in_odd] = @intFromBool(op.in_odd);
    values[keccakt.out_odd] = @intFromBool(op.out_odd);
    values[keccakt.out_two] = @intFromBool(flags.two);
    values[keccakt.out_all] = @intFromBool(flags.all);
    const free = free_limb[@intFromBool(op.in_odd)];
    const free_word = context.memory.word(op.cell(row.fp, free.cell));
    values[keccakt.free] = if (free.high) free_word.c1 else free_word.c0;
    var input: [state_cells]E = undefined;
    for (&input, 0..) |*word, c| word.* = context.memory.word(op.cell(row.fp, @intCast(c)));
    var state = vm_keccak.state_of_cells(op.in_odd, &input);
    keccak_states(&state, values);
    for (row.r, values[keccakt.r0..][0..row_cells]) |count, *value| value.* = context.g_at(count);
    values[keccakt.rbc] = context.g_at(row.bytecode_read);
    // Lane 0 is cell 0's low limb in the even layout, its high one in the odd layout.
    assert(values[keccakt.v_in] == if (op.in_odd) input[0].c1 else input[0].c0);
}

/// The input lanes, the output lanes, and after the columns the state after `depth` rounds.
fn keccak_states(state: *vm_keccak.State, values: []u64) void {
    assert(values.len == keccakt.width + state_lanes);
    var committed: [vm_keccak.slots]u64 = undefined;
    vm_keccak.step_states(state, &committed);
    values[keccakt.v_in..][0..state_lanes].* = committed[0..state_lanes].*;
    values[keccakt.v_out..][0..state_lanes].* = state.*;
    values[keccakt.width..][0..state_lanes].* = committed[state_lanes..][0..state_lanes].*;
    assert(vm_keccak.segments == 2);
}

/// The row a padding row holds, past the rows the program executed: zero, but for `KECCAK`, whose
/// padding row permutes zeros. Upstream: `Table::padding`, with the committed states of a
/// padding step, which the Keccak reduction pads with.
fn padding_row(comptime opcode: Opcode) [row_width(opcode)]u64 {
    var values: [row_width(opcode)]u64 = @splat(0);
    if (opcode == .keccak) {
        var state: vm_keccak.State = @splat(0);
        keccak_states(&state, &values);
        assert(values[keccakt.v_out] == 0xF1258F7940E1DDE7);
    }
    const padding = verifier_layout.tables[@backingInt(opcode)].padding;
    for (padding, values[0..padding.len]) |expected, value| assert(expected.c0 == value);
    return values;
}

/// Rows staged at a time: a row's values go to windows a power of two apart, which share cache
/// sets, so they are written a column's run at a time. Upstream: `STAGE`.
const stage_rows = 32;

/// Fill table `opcode`'s windows, the table's height long, row by row on the pool: row `i` is
/// a function of the trace's row `i` alone, so the bytes do not depend on the split. An empty
/// window is a column this fill leaves alone. Upstream: `Table::fill`.
pub fn fill(comptime opcode: Opcode, options: struct {
    context: *const FillContext,
    /// One per value of `row_width(opcode)`.
    windows: []const []K,
    height: u64,
    pool: *Pool,
}) void {
    const width = comptime row_width(opcode);
    assert(options.windows.len == width);
    const rows = @field(options.context.trace, @tagName(opcode)).len;
    assert(rows <= options.height);
    for (options.windows) |window| assert(window.len == 0 or window.len == options.height);
    const Job = struct {
        context: *const FillContext,
        windows: []const []K,
        rows: u64,
        padding: [width]u64,

        fn run(job: *const @This(), worker: u32, range: Pool.Range) void {
            assert(worker < Pool.workers_max);
            assert(range.end <= job.windows[0].len or job.windows[0].len == 0);
            var staged: [stage_rows][width]u64 = undefined;
            var row = range.start;
            while (row < range.end) {
                const count: u64 = @min(stage_rows, range.end - row);
                for (staged[0..@intCast(count)], 0..) |*values, i| {
                    if (row + i < job.rows) {
                        row_values(opcode, job.context, row + i, values);
                    } else {
                        values.* = job.padding;
                    }
                }
                for (job.windows, 0..) |window, column| {
                    if (window.len == 0) continue;
                    for (staged[0..@intCast(count)], window[@intCast(row)..][0..@intCast(count)]) |
                        *values,
                        *slot,
                    | slot.* = .{ .word = values[column] };
                }
                row += count;
            }
        }
    };
    const job: Job = .{
        .context = options.context,
        .windows = options.windows,
        .rows = rows,
        .padding = padding_row(opcode),
    };
    options.pool.for_each_range(options.height, &job, Job.run);
}

fn row_values(comptime opcode: Opcode, context: *const FillContext, row: u64, values: []u64) void {
    const rows = @field(context.trace, @tagName(opcode));
    assert(row < rows.len);
    assert(values.len == row_width(opcode));
    const entry = &rows[@intCast(row)];
    switch (opcode) {
        .xor, .mul => row_arith(context, entry, values),
        .set => row_set(context, entry, values),
        .deref => row_deref(context, entry, values),
        .jump => row_jump(context, entry, values),
        .keccak => row_keccak(context, entry, values),
    }
}
