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
const kernels_ntt = @import("../kernels/pcs_ntt.zig");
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
/// read, and `g^0..`. Upstream: `FillCtx`.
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

    /// The three limbs of the word in memory cell `address`. Upstream: `limbs`.
    fn limbs(context: *const FillContext, address: u64) [3]u64 {
        const word = context.memory.word(address);
        assert(address < context.memory.len());
        assert(context.gpow.len > 0);
        return .{ word.c0, word.c1, word.c2 };
    }
};

/// Rows staged at a time: written column by column as four cache lines per column.
const stage_rows = 32;
/// Tables at least this tall stream their columns out, avoiding RFO reads on the stack.
const stream_height_min = 1 << 12;

fn fill_arith_run(
    context: *const FillContext,
    rows: []const trace_file.Xrow,
    start: u64,
    active: u32,
    staged: *[arith.width][stage_rows]u64,
) void {
    assert(active <= stage_rows);
    assert(start + active <= rows.len);
    for (0..active) |j| {
        const row = &rows[@intCast(start + j)];
        const operands = switch (context.prog[row.pc]) {
            .xor, .mul => |ternary| ternary,
            else => unreachable,
        };
        const va = context.limbs(@as(u64, row.fp) + operands.a);
        const vb = context.limbs(@as(u64, row.fp) + operands.b);
        const vals = [arith.width]u64{
            context.g_at(row.pc),     context.g_at(row.fp),     context.g_at(operands.a),
            context.g_at(operands.b), context.g_at(operands.c), va[0],
            va[1],                    va[2],                    vb[0],
            vb[1],                    vb[2],                    context.g_at(row.ra),
            context.g_at(row.rb),     context.g_at(row.rc),     context.g_at(row.bytecode_read),
        };
        inline for (0..arith.width) |c| staged[c][j] = vals[c];
    }
}

fn fill_set_run(
    context: *const FillContext,
    rows: []const trace_file.Srow,
    start: u64,
    active: u32,
    staged: *[set.width][stage_rows]u64,
) void {
    assert(active <= stage_rows);
    assert(start + active <= rows.len);
    for (0..active) |j| {
        const row = &rows[@intCast(start + j)];
        const instruction = switch (context.prog[row.pc]) {
            .set => |instruction| instruction,
            else => unreachable,
        };
        const vals = [set.width]u64{
            context.g_at(row.pc), context.g_at(row.fp),            context.g_at(instruction.o),
            instruction.k.c0,     instruction.k.c1,                instruction.k.c2,
            context.g_at(row.r),  context.g_at(row.bytecode_read),
        };
        inline for (0..set.width) |c| staged[c][j] = vals[c];
    }
}

fn fill_deref_run(
    context: *const FillContext,
    rows: []const trace_file.Drow,
    start: u64,
    active: u32,
    staged: *[deref.width][stage_rows]u64,
) void {
    assert(active <= stage_rows);
    assert(start + active <= rows.len);
    for (0..active) |j| {
        const row = &rows[@intCast(start + j)];
        const instruction = switch (context.prog[row.pc]) {
            .deref => |instruction| instruction,
            else => unreachable,
        };
        const pointer = context.memory.word(@as(u64, row.fp) + instruction.o1);
        assert(pointer.c1 == 0 and pointer.c2 == 0);
        const v3 = context.limbs(@as(u64, row.fp) + instruction.o3);
        const vals = [deref.width]u64{
            context.g_at(row.pc),                  context.g_at(row.fp),
            context.g_at(instruction.o1),          context.g_at(instruction.o2),
            context.g_at(instruction.o3),          @intFromBool(instruction.mode.f_pc()),
            @intFromBool(instruction.mode.f_fp()), pointer.c0,
            v3[0],                                 v3[1],
            v3[2],                                 context.g_at(row.r1),
            context.g_at(row.r2),                  context.g_at(row.r3),
            context.g_at(row.bytecode_read),
        };
        inline for (0..deref.width) |c| staged[c][j] = vals[c];
    }
}

/// Fills a run of `JUMP` rows with one batched Montgomery inversion for `w = cond^-1`.
/// Upstream: `JumpTable::fill`.
fn fill_jump_run(
    context: *const FillContext,
    rows: []const trace_file.Jrow,
    start: u64,
    active: u32,
    staged: *[jump.width][stage_rows]u64,
) void {
    assert(active <= stage_rows);
    assert(start + active <= rows.len);
    var acc = K.one;
    for (0..active) |j| {
        const row = &rows[@intCast(start + j)];
        const instruction = switch (context.prog[row.pc]) {
            .jump => |instruction| instruction,
            else => unreachable,
        };
        const condition = context.memory.word(@as(u64, row.fp) + instruction.oc);
        const target = context.memory.word(@as(u64, row.fp) + instruction.od);
        const frame = context.memory.word(@as(u64, row.fp) + instruction.of);
        assert(condition.c1 == 0 and condition.c2 == 0);
        const cond: K = .{ .word = condition.c0 };
        const taken = condition.c0 != 0;
        const vals = [jump.width]u64{
            context.g_at(row.pc),         context.g_at(row.fp),
            context.g_at(instruction.oc), context.g_at(instruction.od),
            context.g_at(instruction.of), condition.c0,
            target.c0,                    frame.c0,
            context.g_at(row.rc),         context.g_at(row.rd),
            context.g_at(row.rf),         context.g_at(row.bytecode_read),
            acc.word,                     @intFromBool(taken),
        };
        inline for (0..jump.width) |c| staged[c][j] = vals[c];
        if (taken) acc = acc.multiply(cond);
    }
    var inv = acc.invert();
    var j: u32 = active;
    while (j > 0) {
        j -= 1;
        const cond: K = .{ .word = staged[jump.v_cond][j] };
        if (cond.word == 0) {
            staged[jump.w][j] = 0;
        } else {
            const prefix: K = .{ .word = staged[jump.w][j] };
            staged[jump.w][j] = prefix.multiply(inv).word;
            inv = inv.multiply(cond);
        }
    }
}

/// Fills only the non-virtual, non-Keccak-state columns of a `KECCAK` run (`v_in`, `v_out`, and
/// `v_inw` are filled directly by `layout.build_keccak_columns`).
fn fill_keccak_run(
    context: *const FillContext,
    rows: []const trace_file.Krow,
    start: u64,
    active: u32,
    staged: *[keccakt.width][stage_rows]u64,
) void {
    assert(active <= stage_rows);
    assert(start + active <= rows.len);
    for (0..active) |j| {
        const row = &rows[@intCast(start + j)];
        const op = isa.KeccakOp.from_op(&context.prog[row.pc]);
        const flag_word = op.flags.word().?;
        const fill_b, const part_b, const part_a, const fill_a = row.placed;
        staged[keccakt.pc][j] = context.g_at(row.pc);
        staged[keccakt.fp][j] = context.g_at(row.fp);
        staged[keccakt.flag_word][j] = flag_word;
        staged[keccakt.part_b][j] = part_b;
        staged[keccakt.part_a][j] = part_a;
        for (op.offsets, 0..) |offset, k| staged[keccakt.o_m0 + k][j] = context.g_at(offset);
        staged[keccakt.fill_col][j] = row.fill;
        staged[keccakt.fill_b][j] = fill_b;
        staged[keccakt.fill_a][j] = fill_a;
        for (row.r, 0..) |count, k| staged[keccakt.r0 + k][j] = context.g_at(count);
        staged[keccakt.rbc][j] = context.g_at(row.bytecode_read);
    }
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

/// Fill table `opcode`'s windows, the table's height long, in column-major runs on the pool:
/// row `i` is a function of the trace's row `i` alone, so the bytes do not depend on the split.
/// An empty window is a column this fill leaves alone (`KECCAK`'s `v_in`, `v_out` and `v_inw`).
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
        height: u64,
        stream: bool,
        padding: [width]u64,

        fn run(job: *const @This(), worker: u32, range: Pool.Range) void {
            assert(worker < Pool.workers_max);
            assert(range.start <= range.end);
            var staged: [width][stage_rows]u64 align(64) = undefined;
            const zero_line: [stage_rows]u64 align(64) = @splat(0);
            for (range.start..range.end) |block| {
                const start = block * stage_rows;
                const count: u32 = @intCast(@min(stage_rows, job.height - start));
                const active: u32 = if (start < job.rows)
                    @intCast(@min(count, job.rows - start))
                else
                    0;
                if (active > 0) {
                    fill_run(opcode, job.context, start, active, &staged);
                    if (active < count) {
                        for (job.windows, 0..) |window, col| {
                            if (window.len == 0) continue;
                            @memset(staged[col][active..count], job.padding[col]);
                        }
                    }
                }
                for (job.windows, 0..) |window, col| {
                    if (window.len == 0) continue;
                    const dst: []u64 = @ptrCast(window[@intCast(start)..][0..count]);
                    const src: []const u64 = if (active > 0)
                        staged[col][0..count]
                    else if (job.padding[col] == 0)
                        zero_line[0..count]
                    else blk: {
                        @memset(staged[col][0..count], job.padding[col]);
                        break :blk staged[col][0..count];
                    };
                    if (job.stream) kernels_ntt.stream_copy(dst, src) else @memcpy(dst, src);
                }
            }
            if (job.stream) kernels_ntt.stream_fence();
        }
    };
    const job: Job = .{
        .context = options.context,
        .windows = options.windows,
        .rows = rows,
        .height = options.height,
        .stream = options.height >= stream_height_min,
        .padding = padding_row(opcode),
    };
    options.pool.for_each_range(stdx.div_ceil(options.height, stage_rows), &job, Job.run);
}

fn fill_run(
    comptime opcode: Opcode,
    context: *const FillContext,
    start: u64,
    active: u32,
    staged: *[table_widths[@backingInt(opcode)]][stage_rows]u64,
) void {
    const rows = @field(context.trace, @tagName(opcode));
    assert(active > 0 and active <= stage_rows);
    assert(start + active <= rows.len);
    switch (opcode) {
        .xor, .mul => fill_arith_run(context, rows, start, active, staged),
        .set => fill_set_run(context, rows, start, active, staged),
        .deref => fill_deref_run(context, rows, start, active, staged),
        .jump => fill_jump_run(context, rows, start, active, staged),
        .keccak => fill_keccak_run(context, rows, start, active, staged),
    }
}
