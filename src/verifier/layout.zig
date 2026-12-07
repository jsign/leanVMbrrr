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

    /// Orders the monomials as upstream's map does: 1, then by `a`, a monomial before its
    /// products.
    fn key(monomial: Monomial) u32 {
        if (monomial.a == none) assert(monomial.b == none);
        if (monomial.b != none) assert(monomial.a <= monomial.b);
        const a: u32 = if (monomial.a == none) 0 else @as(u32, monomial.a) + 1;
        const b: u32 = if (monomial.b == none) 0 else @as(u32, monomial.b) + 1;
        return a * monomial_keys_side + b;
    }

    /// `coefficient` times the monomial at the row `column`.
    fn scale(monomial: Monomial, coefficient: E, column: []const E) E {
        if (monomial.a == none) assert(monomial.b == none);
        var product = coefficient;
        if (monomial.a != none) product = product.multiply(column[monomial.a]);
        if (monomial.b != none) product = product.multiply(column[monomial.b]);
        return product;
    }
};

/// A column index is below this, and so is a monomial's key along each of its two columns.
const monomial_keys_side = 128;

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
            // A monomial another tree's forms brought to the table.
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

    /// Upstream: `constant`.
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

    /// The form at the row `column` of the table whose monomials these are.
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

/// One block of a bus side, always owned by a table. The three blocks no table owns are the
/// framework, on the bus's own layout.
pub const BusBlock = struct {
    /// The owner's height: the block spans `2^log_rows` rows.
    log_rows: u32,
    /// Of which the first `rows` flush, the rest being padding rows, whose leaves are 1.
    rows: u64,
    /// The tuple flushed, which stays symbolic until its table sumcheck.
    coordinates: Tuple,
    /// Whose block it is, by opcode.
    owner: u32,
};

// The columns no instruction table owns. They come first in the global column numbering, the
// tables after.
pub const global_columns_count = 5; // Upstream: NUM_GLOBAL_COLUMNS.
pub const memory_0 = 0;
pub const memory_1 = 1;
pub const memory_final_counters = 2;
pub const bytecode_final_counters = 3;
pub const qkeccak = 4;

pub const sep_state: E = E.one;
pub const sep_mem: E = E.generator;
pub const sep_bytecode: E = .{ .c0 = 4, .c1 = 0 }; // The generator squared.

pub const op_xor = 0;
pub const op_mul = 1;
pub const op_set = 2;
pub const op_deref = 3;
pub const op_jump = 4;
pub const op_keccak = 5;
pub const tables_count = 6; // Upstream: N_TABLES.

const arith_columns = [_][]const u8{
    "pc",   "fp",   "o_a",   "o_b",   "o_c",   "va_0",   "va_1",
    "vb_0", "vb_1", "cnt_a", "cnt_b", "cnt_c", "cnt_bc",
};
const set_columns = [_][]const u8{ "pc", "fp", "o", "k_0", "k_1", "cnt", "cnt_bc" };
const deref_columns = [_][]const u8{
    "pc",  "fp",   "o1",   "o2",      "o3",         "f_pc",      "f_fp",
    "ptr", "v3_0", "v3_1", "cnt_ptr", "cnt_target", "cnt_local", "cnt_bc",
};
const jump_columns = [_][]const u8{
    "pc",   "fp",    "o_c",   "o_d",   "o_f",    "v_cond", "v_pc",
    "v_fp", "cnt_c", "cnt_d", "cnt_f", "cnt_bc", "w",      "b",
};
// KECCAK's columns: these, then the input lanes `in_l`, the output lanes `out_l`, a read count
// `cnt_c` for each cell read then each written, and `cnt_bc`. The fifty value lanes are not
// committed in the table: an input lane is one of q_keccak's slots, and the output lanes' claims
// are the Keccak reduction's claim on the output.
const keccak_head = [_][]const u8{
    "pc",    "fp",    "o_m0",   "o_m1",    "o_m2",    "o_m3",    "o_tail", "o_b8",
    "o_cap", "o_out", "odd_in", "odd_out", "out_two", "out_all", "free",
};
/// A sponge state, read then written.
pub const keccak_cells = 13;
pub const keccak_in: u32 = keccak_head.len;
pub const keccak_out: u32 = keccak_in + state_lanes;
pub const keccak_cnt: u32 = keccak_out + state_lanes;
const keccak_cnt_bc: u32 = keccak_cnt + 2 * keccak_cells;

pub const table_widths = [tables_count]u32{
    arith_columns.len, arith_columns.len, set_columns.len,
    deref_columns.len, jump_columns.len,  keccak_cnt_bc + 1,
};
pub const global_column_bases: [tables_count]u32 = blk: {
    var bases: [tables_count]u32 = @splat(global_columns_count);
    for (1..tables_count) |table| bases[table] = bases[table - 1] + table_widths[table - 1];
    break :blk bases;
};
/// Every column, the framework's and the tables'.
pub const columns_count = global_column_bases[op_keccak] + table_widths[op_keccak];
pub const table_width_max = table_widths[op_keccak];
/// The columns the tables own, which is how many evaluations the table sumcheck reads.
pub const table_columns_count = columns_count - global_columns_count;

/// Each table's least log height: 0, but the Keccak reduction's block of steps for KECCAK.
pub const table_log_floors = [tables_count]u32{ 0, 0, 0, 0, 0, constants.keccak_steps_log_min };

pub const Layout = struct {
    log_memory: u32,
    log_bytecode: u32,
    bytecode: *const Bytecode,
    push: [push_blocks_count]BusBlock,
    pull: [push_blocks_count]BusBlock,
    count: [count_blocks_count]BusBlock,
    /// Where each column sits, `null` for a column nothing commits: the KECCAK output lanes.
    placements: [columns_count]?Placement,
    stack_log: u32,
    /// The level-0 lanes the commitment encodes (`committed_lanes`).
    stack_lanes: u32,
    table_log_heights: [tables_count]u32,
    keccak: KeccakShape,
};

pub fn gpow(index: u64) E {
    const result = E.generator.power(index);
    // The generator lies in K, and so do its powers, none of them zero.
    assert(result.c1 == 0);
    assert(result.c0 != 0);
    return result;
}

// `tables` is built at comptime by what follows: the raw forms and tuples, `Flushes`, the
// `flushes_*` of each table, then `MonomialIndex` and `table_build`. The declarations are in
// upstream's order, so the few that also run in a walk sit among them: `Table`, the constraints,
// `keccak_cell_lanes`, `spare_local` and `qkeccak_slot`.

fn column_of(columns: []const []const u8, name: []const u8) u32 {
    assert(name.len > 0);
    for (columns, 0..) |candidate, index| {
        if (std.mem.eql(u8, candidate, name)) return @intCast(index);
    }
    @panic("unknown column");
}

const RawTerm = struct { monomial: Monomial, coefficient: E };

/// The most terms a coordinate has: DEREF's stored low limb.
const raw_terms_max = 6;
/// The most pairs a table flushes: KECCAK's state, bytecode read and twenty-six cells.
const flushes_max = 2 + 2 * keccak_cells;

/// A form while the tables are built: a term per monomial.
const RawForm = struct {
    terms: [raw_terms_max]RawTerm = undefined,
    count: u32 = 0,

    fn term(monomial: Monomial, coefficient: E) RawForm {
        var form: RawForm = .{};
        form.terms[0] = .{ .monomial = monomial, .coefficient = coefficient };
        form.count = 1;
        assert(monomial.key() < monomial_keys_side * monomial_keys_side);
        // A table's forms have coefficients in K.
        assert(coefficient.c1 == 0);
        return form;
    }

    /// The sum, which is symmetric.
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

    /// The sum of `forms`, the empty sum being the zero polynomial.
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

/// `g^exponent` times the product of two columns, which is symmetric in them.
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

    /// A pull at `count` and a push at `counter`, the same otherwise.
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
        values: [2]RawForm,
    }) void {
        assert(options.address.count == 1);
        flushes.counted(.{
            .prefix = .{ constant(sep_mem), options.address },
            .counter = col(options.count, 1),
            .count = options.count,
            .suffix = &options.values,
        });
    }

    /// `memory` when the column `flag` is 1. The push's counter is `count * (1 + flag * (g + 1))`:
    /// `g * count` at 1, and the pull's `count` at 0, so the pair cancels and touches no cell.
    fn memory_if(flushes: *Flushes, options: struct {
        flag: u32,
        address: RawForm,
        count: u32,
        values: [2]RawForm,
    }) void {
        assert(options.flag != options.count);
        const counter = RawForm.sum(&.{
            col(options.count, 0),
            prod(options.flag, options.count, 1),
            prod(options.flag, options.count, 0),
        });
        flushes.counted(.{
            .prefix = .{ constant(sep_mem), options.address },
            .counter = counter,
            .count = options.count,
            .suffix = &options.values,
        });
    }

    /// The cell's limbs are the named columns, a missing high one zero.
    fn memory_cols(flushes: *Flushes, options: struct {
        address: RawForm,
        count: u32,
        columns: []const u32,
    }) void {
        assert(options.columns.len >= 1);
        assert(options.columns.len <= 2);
        var values: [2]RawForm = .{ constant(E.zero), constant(E.zero) };
        for (options.columns, 0..) |limb_column, limb| values[limb] = col(limb_column, 0);
        flushes.memory(.{ .address = options.address, .count = options.count, .values = values });
    }
};

/// One instruction's table: its columns, its bus flushes, its constraints.
pub const Table = struct {
    /// Also its index in the table list, so `g^opcode` is its bytecode tag.
    opcode: u32,
    columns: []const []const u8,
    /// The row a padding row holds.
    padding: []const E,
    /// The tuples it pushes, and the ones it pulls: a pair per flush.
    push: []const Tuple,
    pull: []const Tuple,
    /// The columns that count reads, and each one flushed alone on the count tree.
    count_columns: []const u32,
    counts: []const Tuple,
    constraints_count: u32,
    constraints: *const fn (columns: []const E, target: []E) void,
    /// Every monomial of its flushes, the monomial 1 first.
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
    const va = [2]u32{ column_of(columns, "va_0"), column_of(columns, "va_1") };
    const vb = [2]u32{ column_of(columns, "vb_0"), column_of(columns, "vb_1") };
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
    // Each product lane's terms `g^e va_j vb_k`: y^2 = x y + 1, and x = g.
    const result: [2]RawForm = if (multiply) .{
        RawForm.sum(&.{ prod(va[0], vb[0], 0), prod(va[1], vb[1], 0) }),
        RawForm.sum(&.{ prod(va[0], vb[1], 0), prod(va[1], vb[0], 0), prod(va[1], vb[1], 1) }),
    } else .{
        col(va[0], 0).add(col(vb[0], 0)),
        col(va[1], 0).add(col(vb[1], 0)),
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
    const k = [2]u32{ column_of(columns, "k_0"), column_of(columns, "k_1") };
    var flushes: Flushes = .{};
    flushes.state_step(.{ .pc = pc, .fp = fp });
    flushes.bytecode(.{
        .pc = pc,
        .count = column_of(columns, "cnt_bc"),
        .opcode = op_set,
        .operands = &.{ col(o, 0), col(k[0], 0), col(k[1], 0), constant(E.zero), constant(E.zero) },
    });
    flushes.memory_cols(.{
        .address = prod(fp, o, 0),
        .count = column_of(columns, "cnt"),
        .columns = &k,
    });
    assert(flushes.count == 3);
    assert(flushes.push[2].count == 5);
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
    const v3 = [2]u32{ column_of(columns, "v3_0"), column_of(columns, "v3_1") };

    // v2 = (1 + f_pc + f_fp)*v3 + f_pc*(g^2*pc) + f_fp*fp, lane-wise: only the low lane takes
    // the two K-valued sources.
    const store = [2]RawForm{
        RawForm.sum(&.{
            col(v3[0], 0),     prod(f_pc, v3[0], 0), prod(f_fp, v3[0], 0),
            prod(f_pc, pc, 2), prod(f_fp, fp, 0),
        }),
        RawForm.sum(&.{ col(v3[1], 0), prod(f_pc, v3[1], 0), prod(f_fp, v3[1], 0) }),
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
    // next_pc = b*dest + (b+1)*g*pc, next_fp = b*frame + (b+1)*fp, both derived.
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

/// The lanes each of a sponge state's thirteen cells holds, in the even layout or the odd one:
/// nine rate cells, lanes 0..16 two to a cell then lane 16 in a low limb (even), or lane 0 in a
/// high limb then lanes 1..17 two to a cell (odd), then the capacity lanes 17..25.
pub fn keccak_cell_lanes(odd: bool) [keccak_cells]CellLanes {
    var lanes: [keccak_cells]CellLanes = undefined;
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
    assert(lanes[keccak_cells - 1].high.? == state_lanes - 1);
    assert(lanes[8].low.? == 16 - @as(u32, @intFromBool(odd)));
    return lanes;
}

/// A cell limb holding lane `even` in the even layout and `odd` in the odd one, as `flag`
/// selects: `a + flag * (a + b)`, a missing lane being the column `missing`, or zero.
fn layout_limb(limb: struct { even: ?u32, odd: ?u32, flag: u32, missing: ?u32 }) RawForm {
    assert(limb.flag < keccak_in);
    const a: ?u32 = limb.even orelse limb.missing;
    const b: ?u32 = limb.odd orelse limb.missing;
    if (a == b) return if (a) |lane| col(lane, 0) else constant(E.zero);
    var result: RawForm = .{};
    if (a) |lane| result = result.add(col(lane, 0)).add(prod(limb.flag, lane, 0));
    if (b) |lane| result = result.add(prod(limb.flag, lane, 0));
    assert(result.count >= 1);
    return result;
}

/// The address of the cell `cell` of the state KECCAK reads: four addressed cells, the tail run,
/// b8, then the cap run.
fn keccak_read_address(cell: u32) RawForm {
    assert(cell < keccak_cells);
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
        prod(fp, column_of(head, "o_cap"), cell - 9);
    // An address is the frame pointer times one offset column.
    assert(address.count == 1);
    assert(address.terms[0].monomial.a == fp);
    return address;
}

/// The two limbs of a cell, read (`side` 0) or written (`side` 1), each holding its lanes in the
/// layout its flag names: a read cell's free lane is the column `free`, a written one's zero.
fn keccak_cell_values(side: u32, cell: u32) [2]RawForm {
    assert(side < 2);
    assert(cell < keccak_cells);
    const head = &keccak_head;
    const lanes: u32 = if (side == 0) keccak_in else keccak_out;
    const flag = column_of(head, if (side == 0) "odd_in" else "odd_out");
    const missing: ?u32 = if (side == 0) column_of(head, "free") else null;
    const even = keccak_cell_lanes(false)[cell];
    const odd = keccak_cell_lanes(true)[cell];
    var limbs = [2]struct { even: ?u32, odd: ?u32 }{
        .{ .even = even.low, .odd = odd.low },
        .{ .even = even.high, .odd = odd.high },
    };
    var values: [2]RawForm = undefined;
    for (&values, &limbs) |*value, *limb| {
        if (limb.even) |lane| limb.even = lanes + lane;
        if (limb.odd) |lane| limb.odd = lanes + lane;
        value.* = layout_limb(.{
            .even = limb.even,
            .odd = limb.odd,
            .flag = flag,
            .missing = missing,
        });
    }
    return values;
}

fn flushes_keccak() Flushes {
    const head = &keccak_head;
    const pc = column_of(head, "pc");
    const fp = column_of(head, "fp");
    const o_out = column_of(head, "o_out");
    var flushes: Flushes = .{};
    flushes.state_step(.{ .pc = pc, .fp = fp });
    const operand_names = [_][]const u8{
        "o_m0",  "o_m1",  "o_m2",   "o_m3",    "o_tail",  "o_b8",
        "o_cap", "o_out", "odd_in", "odd_out", "out_two", "out_all",
    };
    var operands: [operand_names.len]RawForm = undefined;
    for (&operands, operand_names) |*operand, name| operand.* = col(column_of(head, name), 0);
    flushes.bytecode(.{
        .pc = pc,
        .count = keccak_cnt_bc,
        .opcode = op_keccak,
        .operands = &operands,
    });
    // The thirteen cells read, then the thirteen written. Output cell 0 is always written, cell 1
    // when `out_two` is 1, and cells 2..13 when `out_all` is 1.
    for (0..2) |side| {
        for (0..keccak_cells) |cell_index| {
            const cell: u32 = @intCast(cell_index);
            const values = keccak_cell_values(@intCast(side), cell);
            const count = keccak_cnt + keccak_cells * @as(u32, @intCast(side)) + cell;
            if (side == 0) {
                flushes.memory(.{
                    .address = keccak_read_address(cell),
                    .count = count,
                    .values = values,
                });
            } else if (cell == 0) {
                const address = prod(fp, o_out, 0);
                flushes.memory(.{ .address = address, .count = count, .values = values });
            } else {
                flushes.memory_if(.{
                    .flag = column_of(head, if (cell == 1) "out_two" else "out_all"),
                    .address = prod(fp, o_out, cell),
                    .count = count,
                    .values = values,
                });
            }
        }
    }
    assert(flushes.count == flushes_max);
    return flushes;
}

/// Slots of the run the committed states occupy, and the ones they leave over.
pub const qkeccak_slots = state_lanes * (keccak.rounds / constants.keccak_depth);
pub const qkeccak_spare = (1 << stdx.log2_ceil(qkeccak_slots)) - qkeccak_slots;

/// The local KECCAK column riding spare slot `k`: its committed columns in local order, the ones
/// before the value lanes then the read counts after them.
pub fn spare_local(k: u32) u32 {
    assert(k < qkeccak_spare);
    const local = if (k < keccak_in) k else keccak_cnt + (k - keccak_in);
    assert(local < table_widths[op_keccak]);
    return local;
}

comptime {
    for (table_widths) |width| assert(width < Monomial.none);
    assert(table_width_max < monomial_keys_side);
    assert(columns_count == 158);
    assert(qkeccak_slots == 50);
    assert(qkeccak_spare == 14);
    // The same guard the prover carries: every spare slot needs a committed column of the table
    // to put in it, distinct from the others and not one of the value lanes. It holds at this
    // depth, not at every divisor of 24, and the two sides must refuse together.
    for (0..qkeccak_spare) |k| {
        const local = spare_local(k);
        assert(k == 0 or spare_local(k - 1) < local);
        assert(local < keccak_in or (local >= keccak_cnt and local < table_widths[op_keccak]));
    }
}

/// The slot of `q_keccak` the global column `column` IS, if it is one: an input lane (slot =
/// lane), or one of the KECCAK table's own columns riding a slot past the committed states. The
/// reduction weighs nothing on those spare slots, so the stack carries those columns there
/// rather than a block of zeros and a block of its own.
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

fn keccak_columns() []const []const u8 {
    var names: [table_widths[op_keccak]][]const u8 = undefined;
    var count: u32 = 0;
    for (keccak_head) |name| {
        names[count] = name;
        count += 1;
    }
    for ([_][]const u8{ "in", "out" }) |prefix| {
        for (0..state_lanes) |lane| {
            names[count] = std.fmt.comptimePrint("{s}_{d}", .{ prefix, lane });
            count += 1;
        }
    }
    for (0..2 * keccak_cells) |cell| {
        names[count] = std.fmt.comptimePrint("cnt_{d}", .{cell});
        count += 1;
    }
    names[count] = "cnt_bc";
    assert(count == keccak_cnt_bc);
    const frozen = names;
    return &frozen;
}

/// A padding row is zero, but for KECCAK's output lanes: a padding row permutes zeros.
fn padding_row(opcode: u32) []const E {
    assert(opcode < tables_count);
    var padding: [table_widths[opcode]]E = @splat(E.zero);
    if (opcode == op_keccak) {
        var output: [state_lanes]u64 = @splat(0);
        keccak.keccak_f(&output);
        for (output, 0..) |lane, index| padding[keccak_out + index] = .{ .c0 = lane, .c1 = 0 };
        assert(output[0] != 0);
    }
    const frozen = padding;
    return &frozen;
}

fn freeze(comptime T: type, items: []const T) []const T {
    // Nothing the tables are made of is empty: a form has a term, a tuple a form, a table a
    // flush.
    assert(items.len > 0);
    const frozen: [items.len]T = items[0..items.len].*;
    return &frozen;
}

/// The table's monomials, in the order of their keys, and where each key sits among them.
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
            index.by_key[key] = count;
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

/// More than the monomials of any table.
const monomials_capacity = 1024;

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
    @setEvalBranchQuota(20_000_000);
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

/// The blocks every table's flushes put on the push side, which is the pull side's count too,
/// and on the count side.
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
/// The most monomials a table's forms have.
pub const monomials_max = blk: {
    var max: u32 = 0;
    for (tables) |table| max = @max(max, table.monomials.len);
    break :blk max;
};
/// The constraints of every table.
pub const constraints_count = blk: {
    var count: u32 = 0;
    for (tables) |table| count += table.constraints_count;
    break :blk count;
};
/// The most terms a bus block's form is built from: the constant, then its coordinates' terms.
pub const block_terms_max = blk: {
    @setEvalBranchQuota(1_000_000);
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
    assert(push_blocks_count == 51);
    assert(count_blocks_count == 45);
    assert(constraints_count == 2);
    assert(monomials_max <= monomials_capacity);
    for (tables, 0..) |table, opcode| {
        assert(table.opcode == opcode);
        assert(table.push.len == table.pull.len);
        assert(table.padding.len == table_widths[opcode]);
        assert(table.monomials.len <= std.math.maxInt(u16));
    }
}

/// The columns with a block of their own in the stack. A column q_keccak carries gets none: it
/// is one of its slots, `2^height` words, whether an input lane or a KECCAK column riding a spare
/// slot (`qkeccak_slot`). An output lane is not committed at all, nothing ever opening it.
/// Upstream: `stacked_blocks`.
pub const stacked_blocks: [stacked_blocks_count]u32 = blk: {
    @setEvalBranchQuota(100_000);
    var blocks: [stacked_blocks_count]u32 = undefined;
    var count: u32 = 0;
    for (0..columns_count) |column_index| {
        if (!column_is_stacked(@intCast(column_index))) continue;
        blocks[count] = @intCast(column_index);
        count += 1;
    }
    assert(count == stacked_blocks_count);
    break :blk blocks;
};
const stacked_blocks_count = columns_count - (qkeccak_spare + state_lanes) - state_lanes;

fn column_is_stacked(column_index: u32) bool {
    assert(column_index < columns_count);
    const outputs = global_column_bases[op_keccak] + keccak_out;
    if (column_index >= outputs and column_index < outputs + state_lanes) return false;
    return qkeccak_slot(column_index) == null;
}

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

/// Every column's log size, in global order: the framework's, q_keccak's, then each table's
/// block.
fn column_kappas(sizes: Sizes, kappas: *[columns_count]u32) void {
    assert(sizes.log_memory <= constants.memory_log_max);
    assert(sizes.log_bytecode <= constants.bytecode_log_max);
    const shape = keccak_shape(sizes.table_log_heights);
    kappas[memory_0] = sizes.log_memory;
    kappas[memory_1] = sizes.log_memory;
    kappas[memory_final_counters] = sizes.log_memory;
    kappas[bytecode_final_counters] = sizes.log_bytecode;
    kappas[qkeccak] = shape.log_steps + shape.slot_bits();
    for (global_column_bases, table_widths, sizes.table_log_heights) |base, width, height| {
        @memset(kappas[base..][0..width], height);
    }
}

/// The stack of columns of these log sizes: each stacked column's offset, and its log size,
/// floored at the PCS minimum.
const StackShape = struct {
    stack_log: u32,
    stack_lanes: u32,
};

/// The level-0 lanes a commitment to the first `placed` words of a `2^stack_log`-word stack
/// encodes: lane `l` holds words `l 2^(stack_log - folding_factor_initial)` on, and the lanes
/// past the placed words are zero.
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

/// The stack of the smallest execution of a bytecode of `2^log_bytecode` instructions: the least
/// memory, every table at its floor. A recursion guest, whose children are proofs of its own
/// bytecode, need open no smaller one.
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
    // A table's height is the least power of two holding its rows.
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

/// Every table's blocks on the three bus sides, at the table's height and row count.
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
    try std.testing.expectEqualSlices(u32, &.{ 13, 13, 7, 14, 14, 92 }, &table_widths);
    try std.testing.expectEqualSlices(u32, &.{ 5, 18, 31, 38, 52, 66 }, &global_column_bases);
    const flushes = [tables_count]u32{ 5, 5, 3, 5, 5, 28 };
    const counts = [tables_count]u32{ 4, 4, 2, 4, 4, 27 };
    for (&tables, flushes, counts) |*table, flush_count, count_columns| {
        try std.testing.expectEqual(flush_count, table.push.len);
        try std.testing.expectEqual(count_columns, table.counts.len);
        try std.testing.expectEqual(table_widths[table.opcode], table.width());
        // The bytecode read is the second flush, and it fills the tuple for KECCAK alone.
        const read = table.push[1];
        try std.testing.expectEqual(@as(u64, if (table.opcode == op_keccak) 16 else 9), read.len);
        try std.testing.expect(read[0][0].coefficient.equal(sep_bytecode));
        try std.testing.expect(read[3][0].coefficient.equal(gpow(table.opcode)));
    }
    try std.testing.expectEqualStrings("out_24", tables[op_keccak].columns[keccak_out + 24]);
    try std.testing.expectEqualStrings("cnt_25", tables[op_keccak].columns[keccak_cnt_bc - 1]);
    // A padding row of KECCAK holds the permutation of zeros: its first lane, from FIPS 202.
    const padding = tables[op_keccak].padding;
    try std.testing.expectEqual(0xF1258F7940E1DDE7, padding[keccak_out].c0);
    try std.testing.expect(padding[keccak_out - 1].equal(E.zero));

    try std.testing.expectEqual(94, stacked_blocks.len);
    try std.testing.expectEqual(null, qkeccak_slot(qkeccak));
    const base = global_column_bases[op_keccak];
    try std.testing.expectEqual(50, qkeccak_slot(base).?);
    try std.testing.expectEqual(63, qkeccak_slot(base + 13).?);
    try std.testing.expectEqual(null, qkeccak_slot(base + 14));
    try std.testing.expectEqual(0, qkeccak_slot(base + keccak_in).?);
    try std.testing.expectEqual(null, qkeccak_slot(base + keccak_out));
}

test "verifier: the smallest execution's stack, and a layout at its floors" {
    // The least memory and every table at its floor: q_keccak's 64 slots of 512 words, then the
    // 28 KECCAK columns with a block of their own, and the bytecode's final counters.
    try std.testing.expectEqual(16, min_execution_stacked_log(4));
    try std.testing.expectEqual(16, min_execution_stacked_log(14));
    try std.testing.expectEqual(17, min_execution_stacked_log(15));
    try std.testing.expectEqual(21, min_execution_stacked_log(20));

    var kappas: [columns_count]u32 = undefined;
    column_kappas(.{
        .log_memory = 3,
        .log_bytecode = 5,
        .table_log_heights = &table_log_floors,
    }, &kappas);
    try std.testing.expectEqual(3, kappas[memory_1]);
    try std.testing.expectEqual(5, kappas[bytecode_final_counters]);
    try std.testing.expectEqual(9 + 6, kappas[qkeccak]);
    try std.testing.expectEqual(0, kappas[global_column_bases[op_jump]]);
    try std.testing.expectEqual(9, kappas[columns_count - 1]);
    var offsets: [columns_count]?u64 = undefined;
    try std.testing.expectEqual(16, stack(&kappas, &offsets).stack_log);
    // The largest block leads the stack, and the columns it carries have no block.
    try std.testing.expectEqual(0, offsets[qkeccak].?);
    try std.testing.expectEqual(null, offsets[global_column_bases[op_keccak]]);
    try std.testing.expectEqual(1 << 15, offsets[global_column_bases[op_keccak] + 14].?);
}

test "verifier: the JUMP constraints and the MUL flush are the instruction's" {
    // A taken jump: the condition is nonzero, `w` its inverse, and the flag is one.
    var row: [jump_columns.len]E = @splat(E.zero);
    const condition: E = .{ .c0 = 0x1234, .c1 = 0 };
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

    // MUL writes the product of its operands as elements of E: the last two slots of its third
    // memory flush are the product's limbs.
    const a: E = .{ .c0 = 0x8a1d921ca352a3c3, .c1 = 0xa10d04b240699a83 };
    const b: E = .{ .c0 = 0x936d4747ab0e6d1c, .c1 = 0xe46ab5adb68f9c7d };
    var arith: [arith_columns.len]E = @splat(E.zero);
    arith[column_of(&arith_columns, "va_0")] = .{ .c0 = a.c0, .c1 = 0 };
    arith[column_of(&arith_columns, "va_1")] = .{ .c0 = a.c1, .c1 = 0 };
    arith[column_of(&arith_columns, "vb_0")] = .{ .c0 = b.c0, .c1 = 0 };
    arith[column_of(&arith_columns, "vb_1")] = .{ .c0 = b.c1, .c1 = 0 };
    const table = &tables[op_mul];
    const write = table.push[4];
    var limbs: [2]E = undefined;
    for (&limbs, write[3..5]) |*limb, terms| {
        var form: BlockForm = undefined;
        form.constant(E.zero);
        form.add_scaled(terms, E.one);
        limb.* = form.evaluate(table.monomials, &arith);
    }
    const product = a.multiply(b);
    try std.testing.expect(limbs[0].equal(.{ .c0 = product.c0, .c1 = 0 }));
    try std.testing.expect(limbs[1].equal(.{ .c0 = product.c1, .c1 = 0 }));
}
