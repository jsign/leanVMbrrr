//! The instruction tables, their bus flushes, and where every committed column sits in the stack.
//!
//! The tables are the protocol's definition, so they are built at comptime: `tables` is constant
//! data, and a walk only fills in the sizes its proof announces.
//!
//! Upstream: `crates/verifier/src/layout.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const multilinear = @import("multilinear.zig");
const keccak_gkr = @import("keccak_gkr.zig");
const verifier = @import("verifier.zig");
const Bytecode = @import("bytecode.zig").Bytecode;
const assert = stdx.assert;
const E = field.E;
const Placement = multilinear.Placement;
const KeccakShape = keccak_gkr.KeccakShape;
const Error = verifier.Error;

const bus_bits = constants.bus_bits;
const state_lanes = keccak.state_lanes;

/// A monomial of degree at most 2 in a table's columns: 1, `x_a`, or `x_a * x_b` with `a <= b`.
pub const Monomial = struct {
    a: u8,
    b: u8,

    /// No column: `b` of a monomial of degree 1, and both of the monomial 1.
    pub const none: u8 = std.math.maxInt(u8);
    pub const unit: Monomial = .{ .a = none, .b = none };

    fn key(monomial: Monomial) u32 {
        if (monomial.a == none) assert(monomial.b == none);
        if (monomial.b != none) assert(monomial.a <= monomial.b);
        const a: u32 = if (monomial.a == none) 0 else @as(u32, monomial.a) + 1;
        const b: u32 = if (monomial.b == none) 0 else @as(u32, monomial.b) + 1;
        return a * monomial_keys_side + b;
    }

    fn scale(monomial: Monomial, coefficient: E, column: []const E) E {
        if (monomial.a == none) assert(monomial.b == none);
        var product = coefficient;
        if (monomial.a != none) product = product.multiply(column[monomial.a]);
        if (monomial.b != none) product = product.multiply(column[monomial.b]);
        return product;
    }
};

/// A column index is below this, and so is a monomial's key along each of its two columns.
const monomial_keys_side = 192;

/// One term of a form over a table's columns: a coefficient, and which of the table's monomials
/// it scales.
pub const Term = struct { monomial: u16, coefficient: E };

/// The tuple one flush puts on the bus: a form per slot, over the owner's own columns.
pub const Tuple = []const []const Term;

/// A polynomial of degree at most 2 in a table's columns: a coefficient per monomial of the
/// table. Upstream keeps a map from monomial to coefficient.
pub const Form = struct {
    monomials: []const Monomial,
    coefficients: []E,

    pub fn add_scaled(form: *const Form, terms: []const Term, weight: E) void {
        assert(form.monomials.len == form.coefficients.len);
        for (terms) |term| {
            assert(term.monomial < form.coefficients.len);
            const slot = &form.coefficients[term.monomial];
            slot.* = slot.add(weight.multiply(term.coefficient));
        }
    }

    pub fn evaluate(form: *const Form, column: []const E) E {
        assert(form.monomials.len == form.coefficients.len);
        assert(column.len <= table_width_max);
        var result = E.zero;
        for (form.monomials, form.coefficients) |monomial, coefficient| {
            if (coefficient.equal(E.zero)) continue;
            result = result.add(monomial.scale(coefficient, column));
        }
        return result;
    }
};

/// The form of one bus block, as the few terms it is built from: the fingerprint of the tuple
/// the block flushes, one tuple slot at a time. Two terms may share a monomial.
pub const BlockForm = struct {
    terms: [block_terms_max]Term,
    count: u32,

    pub fn constant(target: *BlockForm, value: E) void {
        target.count = 1;
        target.terms[0] = .{ .monomial = 0, .coefficient = value };
    }

    pub fn add_scaled(form: *BlockForm, terms: []const Term, weight: E) void {
        assert(form.count >= 1);
        assert(form.count + terms.len <= block_terms_max);
        for (terms) |term| {
            form.terms[form.count] = .{
                .monomial = term.monomial,
                .coefficient = weight.multiply(term.coefficient),
            };
            form.count += 1;
        }
    }

    pub fn slice(form: *const BlockForm) []const Term {
        assert(form.count >= 1);
        assert(form.count <= block_terms_max);
        return form.terms[0..form.count];
    }

    pub fn evaluate(form: *const BlockForm, monomials: []const Monomial, column: []const E) E {
        assert(form.count >= 1);
        assert(monomials.len <= monomials_max);
        assert(column.len <= table_width_max);
        var result = E.zero;
        for (form.slice()) |term| {
            result = result.add(monomials[term.monomial].scale(term.coefficient, column));
        }
        return result;
    }
};

/// One block of a bus side, always owned by a table.
pub const BusBlock = struct {
    log_rows: u32,
    rows: u64,
    coordinates: Tuple,
    owner: u32,
};

// Columns no instruction table owns. They come first in the global column numbering.
pub const global_columns_count = 6; // Upstream: NUM_GLOBAL_COLUMNS.
pub const memory_0 = 0;
pub const memory_1 = 1;
pub const memory_2 = 2;
pub const memory_final_counters = 3;
pub const bytecode_final_counters = 4;
pub const qkeccak = 5;

pub const sep_state: E = E.one;
pub const sep_mem: E = E.generator;
pub const sep_bytecode: E = .{ .c0 = 4, .c1 = 0, .c2 = 0 };

pub const op_xor = 0;
pub const op_mul = 1;
pub const op_set = 2;
pub const op_deref = 3;
pub const op_jump = 4;
pub const op_keccak = 5;
pub const tables_count = 6; // Upstream: N_TABLES.

const arith_columns = [_][]const u8{
    "pc",   "fp",   "o_a",  "o_b",   "o_c",   "va_0",  "va_1",   "va_2",
    "vb_0", "vb_1", "vb_2", "cnt_a", "cnt_b", "cnt_c", "cnt_bc",
};
const set_columns = [_][]const u8{ "pc", "fp", "o", "k_0", "k_1", "k_2", "cnt", "cnt_bc" };
const deref_columns = [_][]const u8{
    "pc",   "fp",   "o1",   "o2",      "o3",         "f_pc",      "f_fp",   "ptr",
    "v3_0", "v3_1", "v3_2", "cnt_ptr", "cnt_target", "cnt_local", "cnt_bc",
};
const jump_columns = [_][]const u8{
    "pc",   "fp",    "o_c",   "o_d",   "o_f",    "v_cond", "v_pc",
    "v_fp", "cnt_c", "cnt_d", "cnt_f", "cnt_bc", "w",      "b",
};
const keccak_head = [_][]const u8{
    "pc",     "fp",   "F",     "part_b", "part_a", "o_m0", "o_m1", "o_m2",   "o_m3",
    "o_tail", "o_b8", "o_cap", "o_out",  "o_x0",   "o_x1", "fill", "fill_b", "fill_a",
};

/// Message cells a `KECCAK` reads: a block's nine. Upstream: KECCAK_READS.
pub const keccak_reads: u32 = 9;
/// Capacity cells a `KECCAK` reads, lanes 17..25 two to a cell. Upstream: KECCAK_CAP_CELLS.
pub const keccak_cap_cells: u32 = 4;
/// Cells a state takes in memory. Upstream: KECCAK_STATE_CELLS.
pub const keccak_state_cells: u32 = keccak_reads + keccak_cap_cells;
/// Cells of a `KECCAK`'s two value slots, two each. Upstream: KECCAK_SLOT_CELLS.
pub const keccak_slot_cells: u32 = 4;
/// Cells a `KECCAK` reads: a state's, then the value slots'. Upstream: KECCAK_READ_CELLS.
pub const keccak_read_cells: u32 = keccak_state_cells + keccak_slot_cells;
/// Backwards-compatible alias for `keccak_state_cells`.
pub const keccak_cells = keccak_state_cells;

/// `KECCAK`'s flags, bit `k` of its flag word `F`. Upstream: KECCAK_FLAG_*.
pub const keccak_flag_in_odd: u32 = 0;
pub const keccak_flag_out_odd: u32 = 1;
pub const keccak_flag_val: u32 = 2;
pub const keccak_flag_state: u32 = 3;
pub const keccak_flag_two: u32 = 4;
pub const keccak_flag_place: u32 = 5;
pub const keccak_flags: u32 = 13;

pub const keccak_flag_col: u32 = column_of(&keccak_head, "F");
pub const keccak_part_b_col: u32 = column_of(&keccak_head, "part_b");
pub const keccak_part_a_col: u32 = column_of(&keccak_head, "part_a");
pub const keccak_fill_col: u32 = column_of(&keccak_head, "fill");
pub const keccak_fill_b_col: u32 = column_of(&keccak_head, "fill_b");
pub const keccak_fill_a_col: u32 = column_of(&keccak_head, "fill_a");

pub const keccak_in: u32 = keccak_head.len;
pub const keccak_out: u32 = keccak_in + state_lanes;
pub const keccak_inw: u32 = keccak_out + keccak_gkr.output_words;
pub const keccak_cnt: u32 = keccak_inw + keccak_gkr.input_words;
pub const keccak_counts: u32 = keccak_read_cells + keccak_state_cells;
pub const keccak_cnt_bc: u32 = keccak_cnt + keccak_counts;

/// Slots of the run the committed states occupy, and the ones they leave over.
pub const qkeccak_slots: u32 = state_lanes * (keccak.rounds / constants.keccak_depth);
pub const qkeccak_spare: u32 = (1 << stdx.log2_ceil(qkeccak_slots)) - qkeccak_slots;

pub const table_widths = [tables_count]u32{
    arith_columns.len, arith_columns.len, set_columns.len,
    deref_columns.len, jump_columns.len,  keccak_cnt_bc + 1,
};
pub const global_column_bases: [tables_count]u32 = blk: {
    var bases: [tables_count]u32 = @splat(global_columns_count);
    for (1..tables_count) |table| bases[table] = bases[table - 1] + table_widths[table - 1];
    break :blk bases;
};
pub const columns_count = global_column_bases[op_keccak] + table_widths[op_keccak];
pub const table_width_max = table_widths[op_keccak];
pub const table_columns_count = columns_count - global_columns_count;
pub const table_log_floors = [tables_count]u32{ 0, 0, 0, 0, 0, constants.keccak_steps_log_min };

pub const Layout = struct {
    log_memory: u32,
    log_bytecode: u32,
    bytecode: *const Bytecode,
    push: [push_blocks_count]BusBlock,
    pull: [push_blocks_count]BusBlock,
    count: [count_blocks_count]BusBlock,
    /// Where each column sits, `null` for a column nothing commits: KECCAK output/input words.
    placements: [columns_count]?Placement,
    stack_log: u32,
    stack_lanes: u32,
    table_log_heights: [tables_count]u32,
    keccak: KeccakShape,
};

pub fn gpow(index: u64) E {
    const result = E.generator.power(index);
    assert(result.c1 == 0 and result.c2 == 0);
    assert(result.c0 != 0);
    return result;
}

fn column_of(columns: []const []const u8, name: []const u8) u32 {
    assert(name.len > 0);
    for (columns, 0..) |candidate, index| {
        if (std.mem.eql(u8, candidate, name)) return @intCast(index);
    }
    @panic("unknown column");
}

const RawTerm = struct { monomial: Monomial, coefficient: E };

/// The most terms a coordinate has: a placed write limb combines up to 8 modes.
const raw_terms_max = 48;
/// The most pairs a table flushes: KECCAK's state, bytecode read, 17 read cells, 13 write cells.
const flushes_max = 2 + keccak_counts;

const RawForm = struct {
    terms: [raw_terms_max]RawTerm = undefined,
    count: u32 = 0,

    fn term(monomial: Monomial, coefficient: E) RawForm {
        var form: RawForm = .{};
        form.terms[0] = .{ .monomial = monomial, .coefficient = coefficient };
        form.count = 1;
        assert(monomial.key() < monomial_keys_side * monomial_keys_side);
        assert(coefficient.c1 == 0 and coefficient.c2 == 0);
        return form;
    }

    fn add(a: RawForm, b: RawForm) RawForm {
        var result = a;
        for (b.terms[0..b.count]) |term_b| {
            var merged = false;
            for (result.terms[0..result.count]) |*term_a| {
                if (term_a.monomial.key() != term_b.monomial.key()) continue;
                term_a.coefficient = term_a.coefficient.add(term_b.coefficient);
                merged = true;
            }
            if (merged) continue;
            assert(result.count < raw_terms_max);
            result.terms[result.count] = term_b;
            result.count += 1;
        }
        assert(result.count >= a.count);
        return result;
    }

    fn sum(forms: []const RawForm) RawForm {
        var result: RawForm = .{};
        for (forms) |form| result = result.add(form);
        assert(result.count <= raw_terms_max);
        return result;
    }
};

fn constant(value: E) RawForm {
    return RawForm.term(Monomial.unit, value);
}

fn col(index: u32, exponent: u64) RawForm {
    assert(index < table_width_max);
    return RawForm.term(.{ .a = @intCast(index), .b = Monomial.none }, gpow(exponent));
}

fn prod(a: u32, b: u32, exponent: u64) RawForm {
    assert(a < table_width_max);
    assert(b < table_width_max);
    return RawForm.term(.{ .a = @intCast(@min(a, b)), .b = @intCast(@max(a, b)) }, gpow(exponent));
}

const RawTuple = struct {
    forms: [constants.bus_slots]RawForm = undefined,
    count: u32 = 0,

    fn concat(parts: []const []const RawForm) RawTuple {
        var tuple: RawTuple = .{};
        for (parts) |part| {
            for (part) |form| {
                assert(tuple.count < constants.bus_slots);
                tuple.forms[tuple.count] = form;
                tuple.count += 1;
            }
        }
        assert(tuple.count > 0);
        return tuple;
    }
};

const Flushes = struct {
    push: [flushes_max]RawTuple = undefined,
    pull: [flushes_max]RawTuple = undefined,
    count: u32 = 0,

    fn pair(flushes: *Flushes, sides: struct { push: RawTuple, pull: RawTuple }) void {
        assert(flushes.count < flushes_max);
        assert(sides.push.count == sides.pull.count);
        flushes.push[flushes.count] = sides.push;
        flushes.pull[flushes.count] = sides.pull;
        flushes.count += 1;
    }

    fn state_derived(
        flushes: *Flushes,
        state: struct { pc: u32, fp: u32, npc: RawForm, nfp: RawForm },
    ) void {
        assert(state.pc != state.fp);
        flushes.pair(.{
            .push = RawTuple.concat(&.{&.{ constant(sep_state), state.npc, state.nfp }}),
            .pull = RawTuple.concat(&.{
                &.{ constant(sep_state), col(state.pc, 0), col(state.fp, 0) },
            }),
        });
    }

    fn state_step(flushes: *Flushes, state: struct { pc: u32, fp: u32 }) void {
        assert(state.pc != state.fp);
        flushes.state_derived(.{
            .pc = state.pc,
            .fp = state.fp,
            .npc = col(state.pc, 1),
            .nfp = col(state.fp, 0),
        });
    }

    fn counted(flushes: *Flushes, options: struct {
        prefix: [2]RawForm,
        counter: RawForm,
        count: u32,
        suffix: []const RawForm,
    }) void {
        assert(options.suffix.len > 0);
        assert(options.suffix.len <= constants.bus_slots - 3);
        flushes.pair(.{
            .push = RawTuple.concat(&.{ &options.prefix, &.{options.counter}, options.suffix }),
            .pull = RawTuple.concat(&.{
                &options.prefix,
                &.{col(options.count, 0)},
                options.suffix,
            }),
        });
    }

    fn bytecode(flushes: *Flushes, options: struct {
        pc: u32,
        count: u32,
        opcode: u32,
        operands: []const RawForm,
    }) void {
        assert(options.opcode < tables_count);
        assert(options.operands.len <= constants.bus_slots - 4);
        const suffix = RawTuple.concat(&.{ &.{constant(gpow(options.opcode))}, options.operands });
        flushes.counted(.{
            .prefix = .{ constant(sep_bytecode), col(options.pc, 0) },
            .counter = col(options.count, 1),
            .count = options.count,
            .suffix = suffix.forms[0..suffix.count],
        });
    }

    fn memory(flushes: *Flushes, options: struct {
        address: RawForm,
        count: u32,
        values: [3]RawForm,
    }) void {
        assert(options.address.count == 1);
        flushes.counted(.{
            .prefix = .{ constant(sep_mem), options.address },
            .counter = col(options.count, 1),
            .count = options.count,
            .suffix = &options.values,
        });
    }

    fn memory_if_any(flushes: *Flushes, options: struct {
        flags: []const u32,
        address: RawForm,
        count: u32,
        values: [3]RawForm,
    }) void {
        assert(options.flags.len >= 1);
        var counter = col(options.count, 0);
        for (options.flags) |flag| {
            assert(flag != options.count);
            counter = counter.add(prod(flag, options.count, 1)).add(prod(flag, options.count, 0));
        }
        flushes.counted(.{
            .prefix = .{ constant(sep_mem), options.address },
            .counter = counter,
            .count = options.count,
            .suffix = &options.values,
        });
    }

    fn memory_cols(flushes: *Flushes, options: struct {
        address: RawForm,
        count: u32,
        columns: []const u32,
    }) void {
        assert(options.columns.len >= 1);
        assert(options.columns.len <= 3);
        var values: [3]RawForm = .{ constant(E.zero), constant(E.zero), constant(E.zero) };
        for (options.columns, 0..) |limb_column, limb| values[limb] = col(limb_column, 0);
        flushes.memory(.{ .address = options.address, .count = options.count, .values = values });
    }
};

/// One instruction's table: its columns, its bus flushes, its constraints.
pub const Table = struct {
    opcode: u32,
    columns: []const []const u8,
    padding: []const E,
    push: []const Tuple,
    pull: []const Tuple,
    count_columns: []const u32,
    counts: []const Tuple,
    constraints_count: u32,
    constraints: *const fn (columns: []const E, target: []E) void,
    monomials: []const Monomial,

    pub fn n_constraints(table: *const Table) u32 {
        assert(table.constraints_count <= constraints_max);
        return table.constraints_count;
    }

    pub fn width(table: *const Table) u32 {
        assert(table.columns.len == table_widths[table.opcode]);
        return @intCast(table.columns.len);
    }
};

fn flushes_arith(opcode: u32, multiply: bool) Flushes {
    assert(opcode == op_xor or opcode == op_mul);
    assert(multiply == (opcode == op_mul));
    const columns = &arith_columns;
    const pc = column_of(columns, "pc");
    const fp = column_of(columns, "fp");
    const o_a = column_of(columns, "o_a");
    const o_b = column_of(columns, "o_b");
    const o_c = column_of(columns, "o_c");
    const va = [3]u32{
        column_of(columns, "va_0"), column_of(columns, "va_1"), column_of(columns, "va_2"),
    };
    const vb = [3]u32{
        column_of(columns, "vb_0"), column_of(columns, "vb_1"), column_of(columns, "vb_2"),
    };
    var flushes: Flushes = .{};
    flushes.state_step(.{ .pc = pc, .fp = fp });
    flushes.bytecode(.{
        .pc = pc,
        .count = column_of(columns, "cnt_bc"),
        .opcode = opcode,
        .operands = &.{ col(o_a, 0), col(o_b, 0), col(o_c, 0), constant(E.zero), constant(E.zero) },
    });
    flushes.memory_cols(.{
        .address = prod(fp, o_a, 0),
        .count = column_of(columns, "cnt_a"),
        .columns = &va,
    });
    flushes.memory_cols(.{
        .address = prod(fp, o_b, 0),
        .count = column_of(columns, "cnt_b"),
        .columns = &vb,
    });
    // `E = K[y] / (y^3 + y + 1)`: each product lane's terms `(j, k)`.
    const result: [3]RawForm = if (multiply) .{
        RawForm.sum(&.{ prod(va[0], vb[0], 0), prod(va[1], vb[2], 0), prod(va[2], vb[1], 0) }),
        RawForm.sum(&.{
            prod(va[0], vb[1], 0), prod(va[1], vb[0], 0), prod(va[1], vb[2], 0),
            prod(va[2], vb[1], 0), prod(va[2], vb[2], 0),
        }),
        RawForm.sum(&.{
            prod(va[0], vb[2], 0), prod(va[1], vb[1], 0), prod(va[2], vb[0], 0),
            prod(va[2], vb[2], 0),
        }),
    } else .{
        col(va[0], 0).add(col(vb[0], 0)),
        col(va[1], 0).add(col(vb[1], 0)),
        col(va[2], 0).add(col(vb[2], 0)),
    };
    flushes.memory(.{
        .address = prod(fp, o_c, 0),
        .count = column_of(columns, "cnt_c"),
        .values = result,
    });
    assert(flushes.count == 5);
    assert(flushes.push[1].count == 9);
    return flushes;
}

fn flushes_set() Flushes {
    const columns = &set_columns;
    const pc = column_of(columns, "pc");
    const fp = column_of(columns, "fp");
    const o = column_of(columns, "o");
    const k = [3]u32{
        column_of(columns, "k_0"), column_of(columns, "k_1"), column_of(columns, "k_2"),
    };
    var flushes: Flushes = .{};
    flushes.state_step(.{ .pc = pc, .fp = fp });
    flushes.bytecode(.{
        .pc = pc,
        .count = column_of(columns, "cnt_bc"),
        .opcode = op_set,
        .operands = &.{ col(o, 0), col(k[0], 0), col(k[1], 0), col(k[2], 0), constant(E.zero) },
    });
    flushes.memory_cols(.{
        .address = prod(fp, o, 0),
        .count = column_of(columns, "cnt"),
        .columns = &k,
    });
    assert(flushes.count == 3);
    assert(flushes.push[2].count == 6);
    return flushes;
}

fn flushes_deref() Flushes {
    const columns = &deref_columns;
    const pc = column_of(columns, "pc");
    const fp = column_of(columns, "fp");
    const o1 = column_of(columns, "o1");
    const o2 = column_of(columns, "o2");
    const o3 = column_of(columns, "o3");
    const f_pc = column_of(columns, "f_pc");
    const f_fp = column_of(columns, "f_fp");
    const ptr = column_of(columns, "ptr");
    const v3 = [3]u32{
        column_of(columns, "v3_0"), column_of(columns, "v3_1"), column_of(columns, "v3_2"),
    };
    const store = [3]RawForm{
        RawForm.sum(&.{
            col(v3[0], 0),     prod(f_pc, v3[0], 0), prod(f_fp, v3[0], 0),
            prod(f_pc, pc, 2), prod(f_fp, fp, 0),
        }),
        RawForm.sum(&.{ col(v3[1], 0), prod(f_pc, v3[1], 0), prod(f_fp, v3[1], 0) }),
        RawForm.sum(&.{ col(v3[2], 0), prod(f_pc, v3[2], 0), prod(f_fp, v3[2], 0) }),
    };
    var flushes: Flushes = .{};
    flushes.state_step(.{ .pc = pc, .fp = fp });
    flushes.bytecode(.{
        .pc = pc,
        .count = column_of(columns, "cnt_bc"),
        .opcode = op_deref,
        .operands = &.{ col(o1, 0), col(o2, 0), col(o3, 0), col(f_pc, 0), col(f_fp, 0) },
    });
    flushes.memory_cols(.{
        .address = prod(fp, o1, 0),
        .count = column_of(columns, "cnt_ptr"),
        .columns = &.{ptr},
    });
    flushes.memory(.{
        .address = prod(ptr, o2, 0),
        .count = column_of(columns, "cnt_target"),
        .values = store,
    });
    flushes.memory_cols(.{
        .address = prod(fp, o3, 0),
        .count = column_of(columns, "cnt_local"),
        .columns = &v3,
    });
    assert(flushes.count == 5);
    return flushes;
}

fn flushes_jump() Flushes {
    const columns = &jump_columns;
    const pc = column_of(columns, "pc");
    const fp = column_of(columns, "fp");
    const o_c = column_of(columns, "o_c");
    const o_d = column_of(columns, "o_d");
    const o_f = column_of(columns, "o_f");
    const dest = column_of(columns, "v_pc");
    const frame = column_of(columns, "v_fp");
    const b = column_of(columns, "b");
    var flushes: Flushes = .{};
    flushes.state_derived(.{
        .pc = pc,
        .fp = fp,
        .npc = RawForm.sum(&.{ prod(b, dest, 0), prod(b, pc, 1), col(pc, 1) }),
        .nfp = RawForm.sum(&.{ prod(b, frame, 0), prod(b, fp, 0), col(fp, 0) }),
    });
    flushes.bytecode(.{
        .pc = pc,
        .count = column_of(columns, "cnt_bc"),
        .opcode = op_jump,
        .operands = &.{ col(o_c, 0), col(o_d, 0), col(o_f, 0), constant(E.zero), constant(E.zero) },
    });
    flushes.memory_cols(.{
        .address = prod(fp, o_c, 0),
        .count = column_of(columns, "cnt_c"),
        .columns = &.{column_of(columns, "v_cond")},
    });
    flushes.memory_cols(.{
        .address = prod(fp, o_d, 0),
        .count = column_of(columns, "cnt_d"),
        .columns = &.{dest},
    });
    flushes.memory_cols(.{
        .address = prod(fp, o_f, 0),
        .count = column_of(columns, "cnt_f"),
        .columns = &.{frame},
    });
    assert(flushes.count == 5);
    return flushes;
}

/// The most constraints a table has, which are JUMP's.
pub const constraints_max = 2;

fn jump_constraints(columns: []const E, target: []E) void {
    assert(columns.len == jump_columns.len);
    assert(target.len == 2);
    const condition = columns[comptime column_of(&jump_columns, "v_cond")];
    const inverse = columns[comptime column_of(&jump_columns, "w")];
    const flag = columns[comptime column_of(&jump_columns, "b")];
    target[0] = flag.add(condition.multiply(inverse));
    target[1] = condition.multiply(flag.add(E.one));
}

fn no_constraints(columns: []const E, target: []E) void {
    assert(columns.len > 0);
    assert(target.len == 0);
}

/// The lanes a cell holds, `null` marking a limb that holds no lane.
pub const CellLanes = struct { low: ?u32, high: ?u32 };

/// Lanes each of a state's thirteen cells holds in the even or odd layout.
/// Upstream: `keccak_cell_lanes`.
pub fn keccak_cell_lanes(odd: bool) [keccak_state_cells]CellLanes {
    var lanes: [keccak_state_cells]CellLanes = undefined;
    for (&lanes, 0..) |*slot, index| {
        const cell: u32 = @intCast(index);
        slot.* = if (cell >= 9 or (odd and cell >= 1))
            .{ .low = 2 * cell - 1, .high = 2 * cell }
        else if (odd)
            .{ .low = null, .high = 0 }
        else if (cell == 8)
            .{ .low = 16, .high = null }
        else
            .{ .low = 2 * cell, .high = 2 * cell + 1 };
    }
    assert(lanes[keccak_state_cells - 1].high.? == state_lanes - 1);
    assert(lanes[8].low.? == 16 - @as(u32, @intFromBool(odd)));
    return lanes;
}

fn value_column(from: u32, to: u32, at: u32) ?u32 {
    if (from >= to) return null;
    if (from % 8 == 0 and to == from + 8 and at == 0) return keccak_in + from / 8;
    return keccak_inw + keccak_gkr.value_word(from, to, at);
}

/// What limb `high` of message cell `cell` adds under `val` to its layout lane.
/// Upstream: `keccak_limb_terms`.
pub fn keccak_limb_terms(cell: u32, high: bool) ?u32 {
    assert(cell < keccak_state_cells);
    const pair = keccak_cell_lanes(false)[cell];
    const lane = (if (high) pair.high else pair.low) orelse return null;
    const start = keccak_gkr.value_at[0];
    const end = keccak_gkr.value_at[1] + keccak_gkr.value_bytes;
    const from = @max(8 * lane, start);
    const to = @min(8 * lane + 8, end);
    return value_column(from, to, from % 8);
}

/// Columns cell `k` of the two value slots holds under `val`. Upstream: `keccak_slot_limbs`.
pub fn keccak_slot_limbs(k: u32) [2]?u32 {
    assert(k < keccak_slot_cells);
    const at = keccak_gkr.value_at[k / 2] + 16 * (k % 2);
    const end = keccak_gkr.value_at[k / 2] + keccak_gkr.value_bytes;
    return .{
        value_column(at, @min(at + 8, end), 0),
        value_column(at + 8, @min(at + 16, end), 0),
    };
}

/// Cells a placed write at byte `o` writes. Upstream: `placed_cells`.
pub fn placed_cells(o: u32) u32 {
    assert(o < 16 and o % 2 == 0);
    const cells: u32 = @intCast(stdx.div_ceil(o + keccak_gkr.value_bytes, 16));
    assert(cells == 2 or cells == 3);
    return cells;
}

/// Under placed write `place = 2c`, local columns whose sum is limb `k` of the cells written.
/// Upstream: `keccak_place_limb`.
pub fn keccak_place_limb(c: u32, k: u32) [4]?u32 {
    assert(c < 8);
    assert(k < 2 * keccak_state_cells);
    const o = 2 * c;
    const from = 8 * k;
    const to = 8 * k + 8;
    if (to <= o) return .{ keccak_fill_b_col, null, null, null };
    if (from >= o + keccak_gkr.value_bytes) return .{ keccak_fill_a_col, null, null, null };
    const below = o -| from;
    const past = to -| (o + keccak_gkr.value_bytes);
    const lo_b: ?u32 = if (below > 0) keccak_inw + keccak_gkr.iw_part_lo + below / 2 - 1 else null;
    const pa: ?u32 = if (past > 0) keccak_part_a_col else null;
    const lo_a: ?u32 = if (past > 0 and 8 - past > 0)
        keccak_inw + keccak_gkr.iw_part_lo + 3 + (8 - past) / 2 - 1
    else
        null;
    const offset: i32 = @as(i32, @intCast(from)) - @as(i32, @intCast(o));
    return .{ keccak_out + keccak_gkr.window_word(offset), lo_b, pa, lo_a };
}

fn layout_limb(limb: struct { even: ?u32, odd: ?u32, flag: u32, missing: ?u32 }) RawForm {
    const a: ?u32 = limb.even orelse limb.missing;
    const b: ?u32 = limb.odd orelse limb.missing;
    if (a == b) return if (a) |lane| col(lane, 0) else constant(E.zero);
    var result: RawForm = .{};
    if (a) |lane| result = result.add(col(lane, 0)).add(prod(limb.flag, lane, 0));
    if (b) |lane| result = result.add(prod(limb.flag, lane, 0));
    assert(result.count >= 1);
    return result;
}

fn keccak_read_address(cell: u32) RawForm {
    assert(cell < keccak_state_cells);
    const head = &keccak_head;
    const fp = column_of(head, "fp");
    const o_m = [4]u32{
        column_of(head, "o_m0"), column_of(head, "o_m1"),
        column_of(head, "o_m2"), column_of(head, "o_m3"),
    };
    const address = if (cell < 4)
        prod(fp, o_m[cell], 0)
    else if (cell < 8)
        prod(fp, column_of(head, "o_tail"), cell - 4)
    else if (cell == 8)
        prod(fp, column_of(head, "o_b8"), 0)
    else
        prod(fp, column_of(head, "o_cap"), cell - keccak_reads);
    assert(address.count == 1);
    return address;
}

fn keccak_read_values(cell: u32) [3]RawForm {
    assert(cell < keccak_state_cells);
    const in_odd = keccak_inw + keccak_flag_in_odd;
    const val = keccak_inw + keccak_flag_val;
    const even = keccak_cell_lanes(false)[cell];
    const odd = keccak_cell_lanes(true)[cell];
    const limbs = [2]struct { even: ?u32, odd: ?u32, high: bool }{
        .{
            .even = if (even.low) |l| keccak_in + l else null,
            .odd = if (odd.low) |l| keccak_in + l else null,
            .high = false,
        },
        .{
            .even = if (even.high) |l| keccak_in + l else null,
            .odd = if (odd.high) |l| keccak_in + l else null,
            .high = true,
        },
    };
    var out: [3]RawForm = .{ constant(E.zero), constant(E.zero), constant(E.zero) };
    for (limbs, 0..) |limb, j| {
        var f = layout_limb(.{
            .even = limb.even,
            .odd = limb.odd,
            .flag = in_odd,
            .missing = keccak_fill_col,
        });
        if (keccak_limb_terms(cell, limb.high)) |c| f = f.add(prod(val, c, 0));
        out[j] = f;
    }
    return out;
}

fn keccak_write_values(cell: u32) [3]RawForm {
    assert(cell < keccak_state_cells);
    const out_odd = keccak_inw + keccak_flag_out_odd;
    const even = keccak_cell_lanes(false)[cell];
    const odd = keccak_cell_lanes(true)[cell];
    const limbs = [2]struct { even: ?u32, odd: ?u32, k: u32 }{
        .{
            .even = if (even.low) |l| keccak_out + l else null,
            .odd = if (odd.low) |l| keccak_out + l else null,
            .k = 2 * cell,
        },
        .{
            .even = if (even.high) |l| keccak_out + l else null,
            .odd = if (odd.high) |l| keccak_out + l else null,
            .k = 2 * cell + 1,
        },
    };
    var out: [3]RawForm = .{ constant(E.zero), constant(E.zero), constant(E.zero) };
    for (limbs, 0..) |limb, j| {
        var f = layout_limb(.{
            .even = limb.even,
            .odd = limb.odd,
            .flag = out_odd,
            .missing = null,
        });
        for (0..8) |c_usize| {
            const c: u32 = @intCast(c_usize);
            if (limb.k >= 2 * placed_cells(2 * c)) continue;
            const flag = keccak_inw + keccak_flag_place + c;
            f = f.add(prod(flag, keccak_out + limb.k, 0));
            for (keccak_place_limb(c, limb.k)) |maybe_col| {
                if (maybe_col) |column| f = f.add(prod(flag, column, 0));
            }
        }
        out[j] = f;
    }
    return out;
}

fn flushes_keccak() Flushes {
    const head = &keccak_head;
    const pc = column_of(head, "pc");
    const fp = column_of(head, "fp");
    const o_out = column_of(head, "o_out");
    const o_x = [2]u32{ column_of(head, "o_x0"), column_of(head, "o_x1") };
    const val = keccak_inw + keccak_flag_val;
    const state = keccak_inw + keccak_flag_state;

    var flushes: Flushes = .{};
    flushes.state_step(.{ .pc = pc, .fp = fp });
    const operand_names = [_][]const u8{
        "o_m0", "o_m1", "o_m2", "o_m3", "o_tail", "o_b8", "o_cap", "o_out", "o_x0", "o_x1", "F",
    };
    var operands: [operand_names.len]RawForm = undefined;
    for (&operands, operand_names) |*operand, name| operand.* = col(column_of(head, name), 0);
    flushes.bytecode(.{
        .pc = pc,
        .count = keccak_cnt_bc,
        .opcode = op_keccak,
        .operands = &operands,
    });

    for (0..keccak_state_cells) |cell_usize| {
        const cell: u32 = @intCast(cell_usize);
        flushes.memory(.{
            .address = keccak_read_address(cell),
            .count = keccak_cnt + cell,
            .values = keccak_read_values(cell),
        });
    }
    for (0..keccak_slot_cells) |k_usize| {
        const k: u32 = @intCast(k_usize);
        const limbs = keccak_slot_limbs(k);
        const lo = if (limbs[0]) |c| prod(val, c, 0) else constant(E.zero);
        const hi = if (limbs[1]) |c| prod(val, c, 0) else constant(E.zero);
        flushes.memory(.{
            .address = prod(fp, o_x[k / 2], k % 2),
            .count = keccak_cnt + keccak_state_cells + k,
            .values = .{ lo, hi, constant(E.zero) },
        });
    }
    flushes_keccak_writes(&flushes, .{ .fp = fp, .o_out = o_out, .state = state });
    assert(flushes.count == flushes_max);
    return flushes;
}

fn flushes_keccak_writes(flushes: *Flushes, cols: struct { fp: u32, o_out: u32, state: u32 }) void {
    var three_flags: [9]u32 = undefined;
    var three_count: u32 = 1;
    three_flags[0] = cols.state;
    for (0..8) |c_usize| {
        const c: u32 = @intCast(c_usize);
        if (placed_cells(2 * c) == 3) {
            three_flags[three_count] = keccak_inw + keccak_flag_place + c;
            three_count += 1;
        }
    }
    const base = keccak_cnt + keccak_read_cells;
    for (0..keccak_state_cells) |cell_usize| {
        const cell: u32 = @intCast(cell_usize);
        const values = keccak_write_values(cell);
        const address = prod(cols.fp, cols.o_out, cell);
        if (cell == 0 or cell == 1) {
            flushes.memory(.{ .address = address, .count = base + cell, .values = values });
        } else {
            const flags = if (cell == 2) three_flags[0..three_count] else &.{cols.state};
            flushes.memory_if_any(.{
                .flags = flags,
                .address = address,
                .count = base + cell,
                .values = values,
            });
        }
    }
    assert(three_count >= 1);
    assert(three_count <= three_flags.len);
}

/// The local KECCAK column riding spare slot `k`. Upstream: `spare_local`.
pub fn spare_local(k: u32) u32 {
    assert(k < qkeccak_spare);
    const local = if (k < keccak_in) k else keccak_cnt + (k - keccak_in);
    assert(local < table_widths[op_keccak]);
    return local;
}

comptime {
    for (table_widths) |width| assert(width < Monomial.none);
    assert(table_width_max < monomial_keys_side);
    assert(qkeccak_slots == 50);
    assert(qkeccak_spare == 14);
    for (0..qkeccak_spare) |k| {
        const local = spare_local(k);
        assert(k == 0 or spare_local(k - 1) < local);
        assert(local < keccak_in or (local >= keccak_cnt and local < table_widths[op_keccak]));
    }
    // Check flag / part_b / part_a spare slots match keccak_gkr constants.
    assert(spare_local(keccak_gkr.flag_slot - qkeccak_slots) == keccak_flag_col);
    assert(spare_local(keccak_gkr.part_b_slot - qkeccak_slots) == keccak_part_b_col);
    assert(spare_local(keccak_gkr.part_a_slot - qkeccak_slots) == keccak_part_a_col);
}

/// The slot of `q_keccak` the global column `column` IS, if it is one. Upstream: `qkeccak_slot`.
pub fn qkeccak_slot(column: u32) ?u32 {
    assert(column < columns_count);
    if (column < global_column_bases[op_keccak]) return null;
    const local = column - global_column_bases[op_keccak];
    for (0..qkeccak_spare) |k| {
        if (spare_local(@intCast(k)) == local) return qkeccak_slots + @as(u32, @intCast(k));
    }
    if (local >= keccak_in and local < keccak_out) return local - keccak_in;
    return null;
}

/// A KECCAK column with no block of its own in the stack. Upstream: `KeccakColumn`.
pub const KeccakColumn = union(enum) {
    slot: u32,
    virtual,

    pub fn is_virtual(col_kind: KeccakColumn) bool {
        return col_kind == .virtual;
    }
};

/// Global column `column` as a KECCAK column with no block of its own in the stack.
/// Upstream: `keccak_column`.
pub fn keccak_column(column: u32) ?KeccakColumn {
    assert(column < columns_count);
    if (qkeccak_slot(column)) |s| return .{ .slot = s };
    if (column < global_column_bases[op_keccak]) return null;
    const local = column - global_column_bases[op_keccak];
    if (local >= keccak_out and local < keccak_cnt) return .virtual;
    return null;
}

fn keccak_columns() []const []const u8 {
    var names: [table_widths[op_keccak]][]const u8 = undefined;
    var count: u32 = 0;
    for (keccak_head) |name| {
        names[count] = name;
        count += 1;
    }
    for (0..state_lanes) |lane| {
        names[count] = std.fmt.comptimePrint("in_{d}", .{lane});
        count += 1;
    }
    for (0..keccak_gkr.output_words) |w| {
        names[count] = std.fmt.comptimePrint("out_{d}", .{w});
        count += 1;
    }
    for (0..keccak_gkr.input_words) |v| {
        names[count] = std.fmt.comptimePrint("inw_{d}", .{v});
        count += 1;
    }
    for (0..keccak_counts) |cell| {
        names[count] = std.fmt.comptimePrint("cnt_{d}", .{cell});
        count += 1;
    }
    names[count] = "cnt_bc";
    assert(count == keccak_cnt_bc);
    const frozen = names;
    return &frozen;
}

fn padding_row(opcode: u32) []const E {
    assert(opcode < tables_count);
    var padding: [table_widths[opcode]]E = @splat(E.zero);
    if (opcode == op_keccak) {
        var output: [state_lanes]u64 = @splat(0);
        keccak.keccak_f(&output);
        const words = keccak_gkr.output_words_of(&output);
        for (words, 0..) |word, w| padding[keccak_out + w] = .{ .c0 = word, .c1 = 0, .c2 = 0 };
        assert(output[0] != 0);
    }
    const frozen = padding;
    return &frozen;
}

fn freeze(comptime T: type, items: []const T) []const T {
    assert(items.len > 0);
    const frozen: [items.len]T = items[0..items.len].*;
    return &frozen;
}

const MonomialIndex = struct {
    monomials: []const Monomial,
    by_key: [monomial_keys_side * monomial_keys_side]u16,

    fn init(flushes: *const Flushes, count_columns: []const u32) MonomialIndex {
        var present: [monomial_keys_side * monomial_keys_side]?Monomial = @splat(null);
        present[Monomial.unit.key()] = Monomial.unit;
        const sides = [2][]const RawTuple{
            flushes.push[0..flushes.count],
            flushes.pull[0..flushes.count],
        };
        for (sides) |side| {
            for (side) |tuple| {
                for (tuple.forms[0..tuple.count]) |form| {
                    for (form.terms[0..form.count]) |raw| {
                        present[raw.monomial.key()] = raw.monomial;
                    }
                }
            }
        }
        for (count_columns) |local| {
            const monomial: Monomial = .{ .a = @intCast(local), .b = Monomial.none };
            present[monomial.key()] = monomial;
        }

        var index: MonomialIndex = .{ .monomials = undefined, .by_key = @splat(0) };
        var monomials: [monomials_capacity]Monomial = undefined;
        var count: u32 = 0;
        for (present, 0..) |entry, key| {
            const monomial = entry orelse continue;
            assert(count < monomials_capacity);
            assert(monomial.key() == key);
            monomials[count] = monomial;
            index.by_key[key] = @intCast(count);
            count += 1;
        }
        index.monomials = freeze(Monomial, monomials[0..count]);
        assert(index.monomials[0].key() == Monomial.unit.key());
        return index;
    }

    fn tuple_freeze(index: *const MonomialIndex, raw: *const RawTuple) Tuple {
        assert(raw.count > 0);
        var forms: [constants.bus_slots][]const Term = undefined;
        for (raw.forms[0..raw.count], 0..) |form, slot| {
            assert(form.count > 0);
            var terms: [raw_terms_max]Term = undefined;
            for (form.terms[0..form.count], 0..) |raw_term, position| {
                terms[position] = .{
                    .monomial = index.by_key[raw_term.monomial.key()],
                    .coefficient = raw_term.coefficient,
                };
            }
            forms[slot] = freeze(Term, terms[0..form.count]);
        }
        return freeze([]const Term, forms[0..raw.count]);
    }

    fn tuples_freeze(index: *const MonomialIndex, raw: []const RawTuple) []const Tuple {
        assert(raw.len > 0);
        assert(raw.len <= flushes_max);
        var result: [flushes_max]Tuple = undefined;
        for (raw, 0..) |*raw_tuple, position| result[position] = index.tuple_freeze(raw_tuple);
        return freeze(Tuple, result[0..raw.len]);
    }
};

const monomials_capacity = 2048;

fn table_build(spec: struct {
    opcode: u32,
    columns: []const []const u8,
    flushes: Flushes,
    constraints_count: u32,
    constraints: *const fn (columns: []const E, target: []E) void,
}) Table {
    assert(spec.columns.len == table_widths[spec.opcode]);
    var count_columns: [table_width_max]u32 = undefined;
    var counts_raw: [table_width_max]RawTuple = undefined;
    var counts: u32 = 0;
    for (spec.columns, 0..) |name, local| {
        if (!std.mem.startsWith(u8, name, "cnt")) continue;
        count_columns[counts] = @intCast(local);
        counts_raw[counts] = RawTuple.concat(&.{&.{col(@intCast(local), 0)}});
        counts += 1;
    }
    assert(counts > 0);

    const index = MonomialIndex.init(&spec.flushes, count_columns[0..counts]);
    var count_tuples: [table_width_max]Tuple = undefined;
    for (counts_raw[0..counts], 0..) |*raw, position| {
        count_tuples[position] = index.tuple_freeze(raw);
    }
    return .{
        .opcode = spec.opcode,
        .columns = spec.columns,
        .padding = padding_row(spec.opcode),
        .push = index.tuples_freeze(spec.flushes.push[0..spec.flushes.count]),
        .pull = index.tuples_freeze(spec.flushes.pull[0..spec.flushes.count]),
        .count_columns = freeze(u32, count_columns[0..counts]),
        .counts = freeze(Tuple, count_tuples[0..counts]),
        .constraints_count = spec.constraints_count,
        .constraints = spec.constraints,
        .monomials = index.monomials,
    };
}

/// Upstream: `tables()`.
pub const tables: [tables_count]Table = blk: {
    @setEvalBranchQuota(50_000_000);
    break :blk .{
        table_build(.{
            .opcode = op_xor,
            .columns = &arith_columns,
            .flushes = flushes_arith(op_xor, false),
            .constraints_count = 0,
            .constraints = no_constraints,
        }),
        table_build(.{
            .opcode = op_mul,
            .columns = &arith_columns,
            .flushes = flushes_arith(op_mul, true),
            .constraints_count = 0,
            .constraints = no_constraints,
        }),
        table_build(.{
            .opcode = op_set,
            .columns = &set_columns,
            .flushes = flushes_set(),
            .constraints_count = 0,
            .constraints = no_constraints,
        }),
        table_build(.{
            .opcode = op_deref,
            .columns = &deref_columns,
            .flushes = flushes_deref(),
            .constraints_count = 0,
            .constraints = no_constraints,
        }),
        table_build(.{
            .opcode = op_jump,
            .columns = &jump_columns,
            .flushes = flushes_jump(),
            .constraints_count = 2,
            .constraints = jump_constraints,
        }),
        table_build(.{
            .opcode = op_keccak,
            .columns = keccak_columns(),
            .flushes = flushes_keccak(),
            .constraints_count = 0,
            .constraints = no_constraints,
        }),
    };
};

pub const push_blocks_count = blk: {
    var count: u32 = 0;
    for (tables) |table| count += table.push.len;
    break :blk count;
};
pub const count_blocks_count = blk: {
    var count: u32 = 0;
    for (tables) |table| count += table.counts.len;
    break :blk count;
};
pub const monomials_max = blk: {
    var max: u32 = 0;
    for (tables) |table| max = @max(max, table.monomials.len);
    break :blk max;
};
pub const table_monomial_bases: [tables_count]u32 = blk: {
    var bases: [tables_count]u32 = @splat(0);
    for (1..tables_count) |table| {
        bases[table] = bases[table - 1] + @as(u32, @intCast(tables[table - 1].monomials.len));
    }
    break :blk bases;
};
pub const monomials_total: u32 = table_monomial_bases[tables_count - 1] +
    @as(u32, @intCast(tables[tables_count - 1].monomials.len));
pub const constraints_count = blk: {
    var count: u32 = 0;
    for (tables) |table| count += table.constraints_count;
    break :blk count;
};
pub const block_terms_max = blk: {
    @setEvalBranchQuota(2_000_000);
    var max: u32 = 0;
    for (tables) |table| {
        for ([3][]const Tuple{ table.push, table.pull, table.counts }) |side| {
            for (side) |tuple| {
                var terms: u32 = 1;
                for (tuple) |coordinate| terms += coordinate.len;
                max = @max(max, terms);
            }
        }
    }
    break :blk max;
};

comptime {
    assert(constraints_count == 2);
    assert(monomials_max <= monomials_capacity);
    for (tables, 0..) |table, opcode| {
        assert(table.opcode == opcode);
        assert(table.push.len == table.pull.len);
        assert(table.padding.len == table_widths[opcode]);
        assert(table.monomials.len <= std.math.maxInt(u16));
    }
}

/// The columns with a block of their own in the stack. Upstream: `stacked_blocks`.
pub const stacked_blocks: [stacked_blocks_count]u32 = blk: {
    @setEvalBranchQuota(100_000);
    var blocks: [stacked_blocks_count]u32 = undefined;
    var count: u32 = 0;
    for (0..columns_count) |column_index| {
        if (keccak_column(@intCast(column_index)) != null) continue;
        blocks[count] = @intCast(column_index);
        count += 1;
    }
    assert(count == stacked_blocks_count);
    break :blk blocks;
};
const stacked_blocks_count = columns_count - (qkeccak_spare + state_lanes) -
    (keccak_gkr.output_words + keccak_gkr.input_words);

fn keccak_shape(table_log_heights: *const [tables_count]u32) KeccakShape {
    const shape: KeccakShape = .{
        .log_steps = table_log_heights[op_keccak],
        .depth = constants.keccak_depth,
    };
    assert(shape.log_steps >= constants.keccak_steps_log_min);
    assert(shape.log_steps <= constants.table_log_max);
    return shape;
}

pub const Sizes = struct {
    log_memory: u32,
    log_bytecode: u32,
    table_log_heights: *const [tables_count]u32,
};

fn column_kappas(sizes: Sizes, kappas: *[columns_count]u32) void {
    assert(sizes.log_memory <= constants.memory_log_max);
    assert(sizes.log_bytecode <= constants.bytecode_log_max);
    const shape = keccak_shape(sizes.table_log_heights);
    kappas[memory_0] = sizes.log_memory;
    kappas[memory_1] = sizes.log_memory;
    kappas[memory_2] = sizes.log_memory;
    kappas[memory_final_counters] = sizes.log_memory;
    kappas[bytecode_final_counters] = sizes.log_bytecode;
    kappas[qkeccak] = shape.log_steps + shape.slot_bits();
    for (global_column_bases, table_widths, sizes.table_log_heights) |base, width, height| {
        @memset(kappas[base..][0..width], height);
    }
}

pub const StackShape = struct {
    stack_log: u32,
    stack_lanes: u32,
};

pub fn committed_lanes(placed: u64, stack_log: u32) u32 {
    assert(stack_log >= constants.stack_log_min);
    assert(stack_log < 64);
    assert(placed <= (@as(u64, 1) << @intCast(stack_log)));
    const lane_words = @as(u64, 1) << @intCast(stack_log - constants.folding_factor_initial);
    const lanes = stdx.div_ceil(placed, lane_words);
    assert(lanes <= (@as(u64, 1) << constants.folding_factor_initial));
    return @intCast(lanes);
}

fn stack(kappas: *const [columns_count]u32, offsets: *[columns_count]?u64) StackShape {
    var block_kappas: [stacked_blocks_count]u32 = undefined;
    for (&block_kappas, stacked_blocks) |*kappa, block| kappa.* = kappas[block];
    var block_offsets: [stacked_blocks_count]u64 = undefined;
    const total_log = multilinear.stack_offsets(&block_kappas, &block_offsets);
    offsets.* = @splat(null);
    for (stacked_blocks, block_offsets) |block, offset| offsets[block] = offset;
    assert(offsets[qkeccak] != null);
    assert(total_log < 64);
    const stack_log = @max(constants.stack_log_min, total_log);
    assert(stack_log >= total_log);
    var placed: u64 = 0;
    for (block_kappas) |kappa| placed += @as(u64, 1) << @intCast(kappa);
    return .{
        .stack_log = stack_log,
        .stack_lanes = committed_lanes(placed, stack_log),
    };
}

/// Each column's place in the stack at the announced sizes (`null` for `keccak_column`).
/// Upstream: `stacked_placements`.
pub fn stacked_placements(
    sizes: Sizes,
    placements: *[columns_count]?Placement,
) StackShape {
    var kappas: [columns_count]u32 = undefined;
    column_kappas(sizes, &kappas);
    var offsets: [columns_count]?u64 = undefined;
    const shape = stack(&kappas, &offsets);
    for (placements, kappas, offsets) |*p, kappa, maybe_offset| {
        p.* = if (maybe_offset) |index| .{ .variables = kappa, .index = index } else null;
    }
    assert(placements[qkeccak] != null);
    return shape;
}

/// A kappa source: `kappa = value(source) + adj`.
pub const KappaSource = struct { source: u32, adj: u32 };

/// Each column's log size as a source and offset. Upstream: `column_kappa_sources`.
pub fn column_kappa_sources(log_bytecode: u32) [columns_count]?KappaSource {
    assert(log_bytecode <= constants.bytecode_log_max);
    var sources: [columns_count]?KappaSource = @splat(.{ .source = 0, .adj = 0 });
    sources[memory_0] = .{ .source = 1, .adj = 0 };
    sources[memory_1] = .{ .source = 1, .adj = 0 };
    sources[memory_2] = .{ .source = 1, .adj = 0 };
    sources[memory_final_counters] = .{ .source = 1, .adj = 0 };
    sources[bytecode_final_counters] = .{ .source = 0, .adj = log_bytecode };
    sources[qkeccak] = .{ .source = 2 + op_keccak, .adj = stdx.log2_ceil(qkeccak_slots) };
    for (0..tables_count) |t| {
        const base = global_column_bases[t];
        const source: KappaSource = .{ .source = 2 + @as(u32, @intCast(t)), .adj = 0 };
        @memset(sources[base..][0..table_widths[t]], source);
    }
    for (&sources, 0..) |*source, col_idx| {
        if (keccak_column(@intCast(col_idx)) != null) source.* = null;
    }
    assert(sources[qkeccak] != null);
    return sources;
}

pub const total_bus_blocks_count =
    3 + push_blocks_count + 3 + push_blocks_count + count_blocks_count;

/// Bus blocks' kappa sources in side order (push, pull, count). Upstream: `block_kappa_sources`.
pub fn block_kappa_sources(log_bytecode: u32) [total_bus_blocks_count]KappaSource {
    assert(log_bytecode <= constants.bytecode_log_max);
    var out: [total_bus_blocks_count]KappaSource = undefined;
    var at: u32 = 0;
    const fw = [3]KappaSource{
        .{ .source = 0, .adj = 0 },
        .{ .source = 1, .adj = 0 },
        .{ .source = 0, .adj = log_bytecode },
    };
    for (0..2) |_| {
        out[at..][0..3].* = fw;
        at += 3;
        for (&tables) |*table| {
            const src: KappaSource = .{ .source = 2 + table.opcode, .adj = 0 };
            @memset(out[at..][0..table.push.len], src);
            at += @intCast(table.push.len);
        }
    }
    for (&tables) |*table| {
        const src: KappaSource = .{ .source = 2 + table.opcode, .adj = 0 };
        @memset(out[at..][0..table.counts.len], src);
        at += @intCast(table.counts.len);
    }
    assert(at == total_bus_blocks_count);
    return out;
}

/// The stack of the smallest execution of a bytecode of `2^log_bytecode` instructions.
pub fn min_execution_stacked_log(log_bytecode: u32) u32 {
    assert(log_bytecode <= constants.bytecode_log_max);
    var kappas: [columns_count]u32 = undefined;
    column_kappas(.{
        .log_memory = constants.memory_log_min,
        .log_bytecode = log_bytecode,
        .table_log_heights = &table_log_floors,
    }, &kappas);
    var offsets: [columns_count]?u64 = undefined;
    const stacked = stack(&kappas, &offsets);
    assert(stacked.stack_log >= constants.stack_log_min);
    return stacked.stack_log;
}

pub fn build_layout(
    target: *Layout,
    bytecode: *const Bytecode,
    log_memory: u64,
    table_rows: *const [tables_count]u64,
) Error!void {
    const bytecode_length_log = try multilinear.log2_strict(bytecode.len());
    var sizes_valid = log_memory >= constants.memory_log_min and
        log_memory <= constants.memory_log_max;
    for (table_rows) |rows| sizes_valid = sizes_valid and rows <= 1 << constants.table_log_max;
    sizes_valid = sizes_valid and bytecode_length_log >= bus_bits and
        bytecode_length_log <= constants.bytecode_log_max + bus_bits;
    if (!sizes_valid) return error.AnnouncedTableSizes;

    target.log_memory = @intCast(log_memory);
    target.log_bytecode = bytecode_length_log - bus_bits;
    target.bytecode = bytecode;
    assert(target.log_bytecode <= constants.bytecode_log_max);
    for (&target.table_log_heights, table_rows, table_log_floors) |*height, rows, floor| {
        height.* = @max(multilinear.log2_ceil(rows), floor);
        assert(height.* <= constants.table_log_max);
    }
    build_blocks(target, table_rows);

    target.keccak = keccak_shape(&target.table_log_heights);
    var kappas: [columns_count]u32 = undefined;
    column_kappas(.{
        .log_memory = target.log_memory,
        .log_bytecode = target.log_bytecode,
        .table_log_heights = &target.table_log_heights,
    }, &kappas);
    var offsets: [columns_count]?u64 = undefined;
    const stacked = stack(&kappas, &offsets);
    target.stack_log = stacked.stack_log;
    target.stack_lanes = stacked.stack_lanes;
    for (&target.placements, kappas, offsets, 0..) |*placement, kappa, offset, column_index| {
        placement.* = null;
        if (qkeccak_slot(@intCast(column_index))) |slot| {
            const index = offsets[qkeccak].? + (@as(u64, slot) << @intCast(kappa));
            placement.* = .{ .variables = kappa, .index = index };
        } else if (offset) |index| {
            placement.* = .{ .variables = kappa, .index = index };
        }
    }
    assert(target.placements[memory_0] != null);
    assert(target.placements[qkeccak] != null);
    assert(target.stack_log >= constants.stack_log_min);
}

fn build_blocks(target: *Layout, table_rows: *const [tables_count]u64) void {
    var push: u32 = 0;
    var count: u32 = 0;
    for (&tables, target.table_log_heights, table_rows) |*table, height, rows| {
        assert(rows <= @as(u64, 1) << @intCast(height));
        for (table.push, table.pull) |push_tuple, pull_tuple| {
            const block: BusBlock = .{
                .log_rows = height,
                .rows = rows,
                .coordinates = push_tuple,
                .owner = table.opcode,
            };
            target.push[push] = block;
            target.pull[push] = block;
            target.pull[push].coordinates = pull_tuple;
            push += 1;
        }
        for (table.counts) |tuple| {
            target.count[count] = .{
                .log_rows = height,
                .rows = rows,
                .coordinates = tuple,
                .owner = table.opcode,
            };
            count += 1;
        }
    }
    assert(push == push_blocks_count);
    assert(count == count_blocks_count);
}

test "verifier: the tables are upstream's: widths, bases, flushes and the stacked columns" {
    try std.testing.expectEqualSlices(u32, &.{ 15, 15, 8, 15, 14, 137 }, &table_widths);
    try std.testing.expectEqualSlices(u32, &.{ 6, 21, 36, 44, 59, 73 }, &global_column_bases);
    const flushes = [tables_count]u32{ 5, 5, 3, 5, 5, 32 };
    const counts = [tables_count]u32{ 4, 4, 2, 4, 4, 31 };
    for (&tables, flushes, counts) |*table, flush_count, count_columns| {
        try std.testing.expectEqual(flush_count, table.push.len);
        try std.testing.expectEqual(count_columns, table.counts.len);
        try std.testing.expectEqual(table_widths[table.opcode], table.width());
        const read = table.push[1];
        try std.testing.expectEqual(@as(u64, if (table.opcode == op_keccak) 15 else 9), read.len);
        try std.testing.expect(read[0][0].coefficient.equal(sep_bytecode));
        try std.testing.expect(read[3][0].coefficient.equal(gpow(table.opcode)));
    }
    const padding = tables[op_keccak].padding;
    try std.testing.expectEqual(0xF1258F7940E1DDE7, padding[keccak_out].c0);
    try std.testing.expect(padding[keccak_out - 1].equal(E.zero));

    try std.testing.expectEqual(null, qkeccak_slot(qkeccak));
    const base = global_column_bases[op_keccak];
    try std.testing.expectEqual(50, qkeccak_slot(base).?);
    try std.testing.expectEqual(63, qkeccak_slot(base + 13).?);
    try std.testing.expectEqual(null, qkeccak_slot(base + 14));
    try std.testing.expectEqual(0, qkeccak_slot(base + keccak_in).?);
    try std.testing.expectEqual(null, qkeccak_slot(base + keccak_out));
    try std.testing.expect(keccak_column(base + keccak_out).?.is_virtual());
    try std.testing.expect(keccak_column(base + keccak_inw).?.is_virtual());
}

test "verifier: the JUMP constraints and the MUL flush are the instruction's" {
    var row: [jump_columns.len]E = @splat(E.zero);
    const condition: E = .{ .c0 = 0x1234, .c1 = 0, .c2 = 0 };
    row[column_of(&jump_columns, "v_cond")] = condition;
    row[column_of(&jump_columns, "w")] = condition.invert();
    row[column_of(&jump_columns, "b")] = E.one;
    var values: [2]E = undefined;
    tables[op_jump].constraints(&row, &values);
    try std.testing.expect(values[0].equal(E.zero));
    try std.testing.expect(values[1].equal(E.zero));
    row[column_of(&jump_columns, "b")] = E.zero;
    tables[op_jump].constraints(&row, &values);
    try std.testing.expect(!values[0].equal(E.zero));

    const a: E = .{
        .c0 = 0x8a1d921ca352a3c3,
        .c1 = 0xa10d04b240699a83,
        .c2 = 0x123456789abcdef0,
    };
    const b: E = .{
        .c0 = 0x936d4747ab0e6d1c,
        .c1 = 0xe46ab5adb68f9c7d,
        .c2 = 0xfedcba9876543210,
    };
    var arith: [arith_columns.len]E = @splat(E.zero);
    arith[column_of(&arith_columns, "va_0")] = .{ .c0 = a.c0, .c1 = 0, .c2 = 0 };
    arith[column_of(&arith_columns, "va_1")] = .{ .c0 = a.c1, .c1 = 0, .c2 = 0 };
    arith[column_of(&arith_columns, "va_2")] = .{ .c0 = a.c2, .c1 = 0, .c2 = 0 };
    arith[column_of(&arith_columns, "vb_0")] = .{ .c0 = b.c0, .c1 = 0, .c2 = 0 };
    arith[column_of(&arith_columns, "vb_1")] = .{ .c0 = b.c1, .c1 = 0, .c2 = 0 };
    arith[column_of(&arith_columns, "vb_2")] = .{ .c0 = b.c2, .c1 = 0, .c2 = 0 };
    const table = &tables[op_mul];
    const write = table.push[4];
    var limbs: [3]E = undefined;
    for (&limbs, write[3..6]) |*limb, terms| {
        var form: BlockForm = undefined;
        form.constant(E.zero);
        form.add_scaled(terms, E.one);
        limb.* = form.evaluate(table.monomials, &arith);
    }
    const product = a.multiply(b);
    try std.testing.expect(limbs[0].equal(.{ .c0 = product.c0, .c1 = 0, .c2 = 0 }));
    try std.testing.expect(limbs[1].equal(.{ .c0 = product.c1, .c1 = 0, .c2 = 0 }));
    try std.testing.expect(limbs[2].equal(.{ .c0 = product.c2, .c1 = 0, .c2 = 0 }));
}
