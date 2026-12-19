//! The six instruction tables of the prover: their committed columns, and how a run fills them.
//!
//! Columns are K-valued. The pc, fp, operands, counts and flags are single K columns; a machine
//! word is three, a limb each. Nothing a row derives is a column: an address `fp * o`, an `XOR`
//! or `MUL` result, the `DEREF` store and the `JUMP` successors each ride the bus as the
//! degree-two coordinate that carries them. The tables themselves, their column names, flushes
//! and padding rows, are the verifier's (`src/verifier/layout.zig`): here are the prover's local
//! indexes, which are checked against those names, and the fill.
//!
//! Upstream: `crates/prover/lean_vm_core/src/tables.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const primitives_field = @import("../primitives/field.zig");
const keccak = @import("../keccak.zig");
const verifier_keccak = @import("../verifier/keccak_gkr.zig");
const verifier_layout = @import("../verifier/layout.zig");
const isa = @import("../isa/isa.zig");
const Pool = @import("../parallel/pool.zig");
const trace_file = @import("trace.zig");
const execute_file = @import("execute.zig");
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
const row_cells = trace_file.row_cells;
const output_words = verifier_keccak.output_words;
const input_words = verifier_keccak.input_words;

// ---- XOR / MUL ---------------------------------------------------------------------------------

/// Upstream: `mod arith`.
pub const arith = struct {
    pub const pc = 0;
    pub const fp = 1;
    pub const o_a = 2;
    pub const o_b = 3;
    pub const o_c = 4;
    /// The two read words, three limbs each. The result is derived.
    pub const va_0 = 5;
    pub const va_1 = 6;
    pub const va_2 = 7;
    pub const vb_0 = 8;
    pub const vb_1 = 9;
    pub const vb_2 = 10;
    pub const ra = 11;
    pub const rb = 12;
    pub const rc = 13;
    pub const rbc = 14;
    pub const width = 15;
};

// ---- SET ---------------------------------------------------------------------------------------

/// Upstream: `mod set`.
pub const set = struct {
    pub const pc = 0;
    pub const fp = 1;
    pub const o = 2;
    /// The stored immediate's three limbs ride the bytecode's spare slots.
    pub const k_0 = 3;
    pub const k_1 = 4;
    pub const k_2 = 5;
    pub const r = 6;
    pub const rbc = 7;
    pub const width = 8;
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
    /// The pointer word is a single K limb: its extension limbs are provably zero.
    pub const p = 7;
    /// The local cell, a full 192-bit machine word. The store is derived.
    pub const v3_0 = 8;
    pub const v3_1 = 9;
    pub const v3_2 = 10;
    pub const r1 = 11;
    pub const r2 = 12;
    pub const r3 = 13;
    pub const rbc = 14;
    pub const width = 15;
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
    /// Committed, never flushed: the inverse hint `w = cond^-1` and the taken flag `b`.
    pub const w = 12;
    pub const b = 13;
    pub const width = 14;
};

/// One identity of a table, `linear + left * right` over its local columns, which vanishes on
/// every valid row. Upstream: a term of `Table::constraint`.
pub const Identity = struct { linear: u32, left: u32, right: u32 };

/// `JUMP`'s two identities, `b = cond * w` and `cond * (b + 1) = 0`.
/// Upstream: `JumpTable::constraint`.
const jump_identities = [_]Identity{
    .{ .linear = jump.b, .left = jump.v_cond, .right = jump.w },
    .{ .linear = jump.v_cond, .left = jump.v_cond, .right = jump.b },
};

/// Table `opcode`'s identities: none but `JUMP`'s.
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
        row[jump.v_cond] = .{ .c0 = condition, .c1 = 0, .c2 = 0 };
        if (condition != 0) {
            row[jump.w] = .{ .c0 = (K{ .word = condition }).invert().word, .c1 = 0, .c2 = 0 };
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

/// Upstream: `mod keccakt`.
pub const keccakt = struct {
    pub const pc = 0;
    pub const fp = 1;
    pub const flag_word = 2;
    pub const part_b = 3;
    pub const part_a = 4;
    /// The g-powers of the ten offset operands, as `isa.KeccakOp` orders them.
    pub const o_m0 = 5;
    /// The read limb that holds no lane.
    pub const fill_col = o_m0 + 10;
    pub const fill_b = fill_col + 1;
    pub const fill_a = fill_b + 1;
    pub const v_in = fill_a + 1;
    pub const v_out = v_in + state_lanes;
    pub const v_inw = v_out + output_words;
    /// One read count per cell, in flush order.
    pub const r0 = v_inw + input_words;
    pub const rbc = r0 + row_cells;
    pub const width = rbc + 1;
};

/// The fewest committed columns of a table's row, `SET`'s. Upstream: `MIN_COMMITTED_COLUMNS`.
pub const min_committed_columns = set.width;

comptime {
    const names = struct {
        fn check(opcode: u32, index: u32, name: []const u8) void {
            assert(std.mem.eql(u8, verifier_layout.tables[opcode].columns[index], name));
        }
    };
    @setEvalBranchQuota(100_000);
    for ([_]u32{ verifier_layout.op_xor, verifier_layout.op_mul }) |opcode| {
        assert(table_widths[opcode] == arith.width);
        names.check(opcode, arith.va_0, "va_0");
        names.check(opcode, arith.vb_2, "vb_2");
        names.check(opcode, arith.rbc, "cnt_bc");
    }
    assert(table_widths[verifier_layout.op_set] == set.width);
    names.check(verifier_layout.op_set, set.k_2, "k_2");
    assert(table_widths[verifier_layout.op_deref] == deref.width);
    names.check(verifier_layout.op_deref, deref.p, "ptr");
    names.check(verifier_layout.op_deref, deref.v3_2, "v3_2");
    names.check(verifier_layout.op_deref, deref.r2, "cnt_target");
    assert(table_widths[verifier_layout.op_jump] == jump.width);
    names.check(verifier_layout.op_jump, jump.w, "w");
    names.check(verifier_layout.op_jump, jump.rf, "cnt_f");
    assert(table_widths[verifier_layout.op_keccak] == keccakt.width);
    assert(keccakt.flag_word == verifier_layout.keccak_flag_col);
    assert(keccakt.part_b == verifier_layout.keccak_part_b_col);
    assert(keccakt.part_a == verifier_layout.keccak_part_a_col);
    assert(keccakt.fill_col == verifier_layout.keccak_fill_col);
    assert(keccakt.fill_b == verifier_layout.keccak_fill_b_col);
    assert(keccakt.fill_a == verifier_layout.keccak_fill_a_col);
    assert(keccakt.v_in == verifier_layout.keccak_in);
    assert(keccakt.v_out == verifier_layout.keccak_out);
    assert(keccakt.v_inw == verifier_layout.keccak_inw);
    assert(keccakt.r0 == verifier_layout.keccak_cnt);
    assert(keccakt.rbc == verifier_layout.keccak_cnt_bc);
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
    for (table_widths) |width| assert(width >= min_committed_columns);
}

// ---- The fill ----------------------------------------------------------------------------------

/// What a table needs to fill its columns: the trace rows, the final memory image for the values
/// read, `g^0..`, and `q_keccak`'s input lanes. Upstream: `FillCtx`.
pub const FillContext = struct {
    trace: *const Trace,
    memory: *const Memory,
    gpow: []const K,
    prog: []const Op,
    /// `KECCAK` input lanes, lane `l` of row `j` at `l * keccak_height + j`.
    keccak_inputs: []const K,
    keccak_height: u64,

    /// `g^i`, from `gpow` or computed past it: a `DEREF`'s `o2` can exceed every cell the run used.
    fn g_at(context: *const FillContext, k: u64) u64 {
        const result = if (k < context.gpow.len)
            context.gpow[@intCast(k)].word
        else
            primitives_field.g_pow(k).word;
        assert(result != 0);
        return result;
    }

    /// The three limbs of the word in memory cell `address`. Upstream: `limbs`.
    fn limbs(context: *const FillContext, address: u64) [3]u64 {
        const word = context.memory.word(address);
        assert(address < context.memory.len());
        assert(context.gpow.len > 0);
        return .{ word.c0, word.c1, word.c2 };
    }
};

fn row_arith(context: *const FillContext, row: *const trace_file.Xrow, values: []u64) void {
    assert(values.len == arith.width);
    const operands = switch (context.prog[row.pc]) {
        .xor, .mul => |ternary| ternary,
        else => unreachable,
    };
    const va = context.limbs(@as(u64, row.fp) + operands.a);
    const vb = context.limbs(@as(u64, row.fp) + operands.b);
    values[0..arith.width].* = .{
        context.g_at(row.pc),     context.g_at(row.fp),     context.g_at(operands.a),
        context.g_at(operands.b), context.g_at(operands.c), va[0],
        va[1],                    va[2],                    vb[0],
        vb[1],                    vb[2],                    context.g_at(row.ra),
        context.g_at(row.rb),     context.g_at(row.rc),     context.g_at(row.bytecode_read),
    };
    assert(values[arith.va_0] == va[0]);
}

fn row_set(context: *const FillContext, row: *const trace_file.Srow, values: []u64) void {
    assert(values.len == set.width);
    const instruction = switch (context.prog[row.pc]) {
        .set => |instruction| instruction,
        else => unreachable,
    };
    values[0..set.width].* = .{
        context.g_at(row.pc), context.g_at(row.fp),            context.g_at(instruction.o),
        instruction.k.c0,     instruction.k.c1,                instruction.k.c2,
        context.g_at(row.r),  context.g_at(row.bytecode_read),
    };
    assert(values[set.k_2] == instruction.k.c2);
}

fn row_deref(context: *const FillContext, row: *const trace_file.Drow, values: []u64) void {
    assert(values.len == deref.width);
    const instruction = switch (context.prog[row.pc]) {
        .deref => |instruction| instruction,
        else => unreachable,
    };
    const pointer = context.memory.word(@as(u64, row.fp) + instruction.o1);
    assert(pointer.c1 == 0 and pointer.c2 == 0);
    const v3 = context.limbs(@as(u64, row.fp) + instruction.o3);
    values[0..deref.width].* = .{
        context.g_at(row.pc),                  context.g_at(row.fp),
        context.g_at(instruction.o1),          context.g_at(instruction.o2),
        context.g_at(instruction.o3),          @intFromBool(instruction.mode.f_pc()),
        @intFromBool(instruction.mode.f_fp()), pointer.c0,
        v3[0],                                 v3[1],
        v3[2],                                 context.g_at(row.r1),
        context.g_at(row.r2),                  context.g_at(row.r3),
        context.g_at(row.bytecode_read),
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
    assert(condition.c1 == 0 and condition.c2 == 0);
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

/// Every column of a `KECCAK` row, reading its input lanes from `q_keccak`.
fn row_keccak(
    context: *const FillContext,
    row_index: u64,
    row: *const trace_file.Krow,
    values: []u64,
) void {
    assert(values.len == keccakt.width);
    assert(row_index < context.keccak_height);
    @memset(values, 0);
    const op = isa.KeccakOp.from_op(&context.prog[row.pc]);
    const flag_word = op.flags.word().?;
    values[keccakt.pc] = context.g_at(row.pc);
    values[keccakt.fp] = context.g_at(row.fp);
    values[keccakt.flag_word] = flag_word;
    const fill_b, const part_b, const part_a, const fill_a = row.placed;
    values[keccakt.part_b] = part_b;
    values[keccakt.part_a] = part_a;
    for (op.offsets, values[keccakt.o_m0..][0..10]) |offset, *value| value.* = context.g_at(offset);
    values[keccakt.fill_col] = row.fill;
    values[keccakt.fill_b] = fill_b;
    values[keccakt.fill_a] = fill_a;
    var input: keccak.State = undefined;
    for (&input, 0..) |*lane, l| {
        const at: usize = @intCast(@as(u64, l) * context.keccak_height + row_index);
        lane.* = context.keccak_inputs[at].word;
    }
    var output = input;
    keccak.keccak_f(&output);
    values[keccakt.v_out..][0..output_words].* = verifier_keccak.output_words_of(&output);
    values[keccakt.v_inw..][0..input_words].* =
        verifier_keccak.input_words_of(&input, flag_word, part_b, part_a);
    for (row.r, values[keccakt.r0..][0..row_cells]) |count, *value| value.* = context.g_at(count);
    values[keccakt.rbc] = context.g_at(row.bytecode_read);
}

/// The row a padding row holds, past the rows the program executed: zero, but for `KECCAK`, whose
/// padding row holds the output words of `keccak_f(0)`. Upstream: `Table::padding`.
fn padding_row(comptime opcode: Opcode) [table_widths[@backingInt(opcode)]]u64 {
    var values: [table_widths[@backingInt(opcode)]]u64 = @splat(0);
    if (opcode == .keccak) {
        var state: keccak.State = @splat(0);
        keccak.keccak_f(&state);
        values[keccakt.v_out..][0..output_words].* = verifier_keccak.output_words_of(&state);
        assert(values[keccakt.v_out] == 0xF1258F7940E1DDE7);
    }
    const padding = verifier_layout.tables[@backingInt(opcode)].padding;
    for (padding, values[0..padding.len]) |expected, value| assert(expected.c0 == value);
    return values;
}

/// Rows staged at a time: written a column's run at a time to avoid cache-set thrashing.
const stage_rows = 32;

/// Fill table `opcode`'s windows, the table's height long, row by row on the pool: row `i` is
/// a function of the trace's row `i` alone, so the bytes do not depend on the split. An empty
/// window is a column this fill leaves alone (the `KECCAK` input lanes in `q_keccak`).
pub fn fill(comptime opcode: Opcode, options: struct {
    context: *const FillContext,
    windows: []const []K,
    height: u64,
    pool: *Pool,
}) void {
    const width = table_widths[@backingInt(opcode)];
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
    assert(values.len == table_widths[@backingInt(opcode)]);
    const entry = &rows[@intCast(row)];
    switch (opcode) {
        .xor, .mul => row_arith(context, entry, values),
        .set => row_set(context, entry, values),
        .deref => row_deref(context, entry, values),
        .jump => row_jump(context, entry, values),
        .keccak => row_keccak(context, row, entry, values),
    }
}
