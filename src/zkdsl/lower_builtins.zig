//! The precompile and the hints: `keccak` and `keccak_cells`, which write a sponge state into a
//! run the program names, and the `hint_*` builtins, whose values the prover chooses and the
//! program must constrain. Each is a frame of the lowering's machine where it lowers an operand.
//!
//! Upstream: `crates/zkdsl_compiler/src/lower/builtins.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const isa = @import("../isa/isa.zig");
const ast = @import("ast.zig");
const ir = @import("ir.zig");
const lower = @import("lower.zig");
const subst_file = @import("subst.zig");
const eval_file = @import("lower_eval.zig");
const exprs = @import("lower_exprs.zig");
const frames = @import("lower_frames.zig");
const assert = stdx.assert;
const E = field.E;
const Error = lower.Error;
const Lowerer = lower.Lowerer;
const ExprId = ast.ExprId;
const Sym = ast.Sym;
const List = ast.List;
const Off = ir.Off;
const SpongeCell = lower.SpongeCell;
const KeccakOut = lower.KeccakOut;

/// Cells a sponge state occupies. Upstream: `STATE_CELLS`.
const state_cells = isa.state_cells;
/// The rate cells a block covers. Upstream: `BLOCK_CELLS`.
const block_cells = isa.rate_cells;
/// Bytes a block absorbs. Upstream: `keccak256::RATE`.
const rate = 136;
const pad_first: u8 = 0x01;
const pad_last: u8 = 0x80;
/// The largest `nbits` a `hint_decompose_*_exponent` accepts. Upstream: `MAX_EXPONENT_BITS`.
const exponent_bits_max = isa.dump.exponent_bits_max;

/// The last rate lane of a 64-byte message's one block. Upstream: `two_to_one_close`.
pub const two_to_one_close: E = .{ .c0 = 0x80 << 56, .c1 = 0, .c2 = 0 };
/// A cell holding the padding's first byte. Upstream: `keccak_pad_value`.
const pad_value: E = .{ .c0 = pad_first, .c1 = 0, .c2 = 0 };

/// The five cells `[pad, 0, 0, 0, 0]` every `keccak` of the scope shares. Upstream:
/// `keccak_pad_run`.
pub fn keccak_pad_run(l: *Lowerer) Error!Off {
    assert(l.code.count >= l.code_start);
    if (l.scope.keccak_pad) |o| return o;
    const o = try l.alloc_stack(5);
    for (0..5) |k| {
        const value = if (k == 0) pad_value else E.zero;
        const cell = o + @as(u32, @intCast(k));
        try l.set_const(cell, value);
        const key = @import("scope.zig").Scope.const_key(value);
        if (l.scope.const_cells.get(key) == null) try l.scope.const_cells.put(key, cell);
    }
    l.scope.keccak_pad = o;
    assert(l.next >= o + 5);
    return o;
}

/// The shared run of four zero cells, inside `keccak_pad_run`. Upstream: `keccak_zero_run`.
pub fn keccak_zero_run(l: *Lowerer) Error!Off {
    const pad = try keccak_pad_run(l);
    assert(l.next >= pad + 5);
    return pad + 1;
}

/// A statement-position builtin, or a call that discards its returns. Upstream: `lower_builtin`,
/// and the `StmtKind::Call` arm of `stmt`.
pub const Builtin = struct {
    callee: Sym,
    args: List,
    state: enum { start, bits, value, start_cell, in_k_a, in_k_b, gpow, limbs, call } = .start,
    kind: enum { decompose, decompose_exponent, windows, digits, other } = .other,
    nbits: u32 = 0,
    bits: isa.BitsDest = .{ .stack = 0 },
    value: Off = 0,
    start: u32 = 0,
    width: u32 = 0,
    count: u32 = 0,
    at: u32 = 0,
    ndigits: u32 = 0,
    digit_bits: u32 = 0,
    base: Off = 0,
    len: u32 = 0,
};

pub fn builtin_step(l: *Lowerer, f: *Builtin) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    const args = l.list(f.args);
    switch (f.state) {
        .start => return builtin_start(l, f),
        .bits => {
            f.bits = l.r_bits;
            f.state = .value;
            return frames.push(l, .{ .expr = .{ .e = args[1] } });
        },
        .value => {
            f.value = l.r_off;
            return builtin_hint(l, f);
        },
        .start_cell => return digits_hint(l, f, 0, l.r_off),
        .in_k_a => {
            f.value = l.r_off;
            f.state = .in_k_b;
            return frames.push(l, .{ .expr = .{ .e = args[1] } });
        },
        .in_k_b => {
            const zero = try l.zero();
            try l.emit(.{ .jump = .{ .oc = zero, .od = f.value, .of = l.r_off } });
            return frames.finish(l);
        },
        .gpow => {
            const t = try l.fresh();
            try l.deref(l.r_off, 0, t, .cell);
            return frames.finish(l);
        },
        .limbs => {
            try l.pending.push(
                .{
                    .resolved = .{
                        .field_limbs = .{ .value = l.r_off, .base = f.base, .len = f.len },
                    },
                },
            );
            return frames.finish(l);
        },
        .call => {
            l.bindings.truncate(l.r_list.start);
            return frames.finish(l);
        },
    }
}

fn builtin_hint(l: *Lowerer, f: *Builtin) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    const name = l.text(f.callee);
    switch (f.kind) {
        .decompose => {
            if (f.nbits > 192) return l.fail(
                "{s} reads {d} bits of a 192-bit word",
                .{ name, f.nbits },
            );
            try l.pending.push(
                .{
                    .resolved = .{
                        .bit_decompose = .{ .value = f.value, .bits = f.bits, .nbits = f.nbits },
                    },
                },
            );
        },
        .decompose_exponent => {
            try l.pending.push(
                .{
                    .resolved = .{
                        .bit_decompose_exp = .{
                            .value = f.value,
                            .bits = f.bits,
                            .nbits = f.nbits,
                        },
                    },
                },
            );
        },
        .windows => try l.pending.push(.{ .resolved = .{ .windows_exp = .{
            .value = f.value,
            .dest = f.bits,
            .at = f.at,
            .start = f.start,
            .width = f.width,
            .count = f.count,
        } } }),
        .digits => {
            const start_e = l.list(f.args)[5];
            if (try eval_file.try_const_int(l, start_e) != null) {
                return digits_hint(l, f, try eval_file.const_index(l, start_e), null);
            }
            f.state = .start_cell;
            return frames.push(l, .{ .expr = .{ .e = start_e } });
        },
        .other => unreachable,
    }
    return frames.finish(l);
}

fn digits_hint(l: *Lowerer, f: *Builtin, start: u32, start_cell: ?Off) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    try l.pending.push(.{ .resolved = .{ .digit_decompose_exp = .{
        .value = f.value,
        .dst = f.bits,
        .nbits = f.nbits,
        .ndigits = f.ndigits,
        .digit_bits = f.digit_bits,
        .start = start,
        .start_cell = start_cell,
    } } });
    return frames.finish(l);
}

fn builtin_start(l: *Lowerer, f: *Builtin) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    const name = l.text(f.callee);
    const args = l.list(f.args);
    if (std.mem.eql(
        u8,
        name,
        "hint_decompose_bits",
    ) or std.mem.eql(u8, name, "hint_decompose_bits_exponent")) {
        const plain = std.mem.eql(u8, name, "hint_decompose_bits");
        if (args.len != 3) return l.fail(
            "{s} takes `(bits, value, nbits)`, got {d} arguments",
            .{ name, args.len },
        );
        f.nbits = try eval_file.const_index(l, args[2]);
        if (!plain and f.nbits > exponent_bits_max) {
            return l.fail(
                "{s} writes at most {d} bits, got {d}",
                .{ name, exponent_bits_max, f.nbits },
            );
        }
        f.kind = if (plain) .decompose else .decompose_exponent;
        f.state = .bits;
        return frames.push(
            l,
            .{ .bits_dest = .{ .e = args[0], .nbits = f.nbits, .what = f.callee } },
        );
    }
    if (std.mem.eql(u8, name, "hint_windows_exponent")) return windows_start(l, f);
    if (std.mem.eql(u8, name, "hint_decompose_digits_exponent")) return digits_start(l, f);
    if (std.mem.eql(
        u8,
        name,
        "keccak",
    )) return frames.replace(l, .{ .keccak = .{ .args = f.args } });
    if (std.mem.eql(
        u8,
        name,
        "keccak_cells",
    )) return frames.replace(l, .{ .keccak_cells = .{ .args = f.args } });
    if (std.mem.eql(
        u8,
        name,
        "keccak_row",
    )) return frames.replace(l, .{ .keccak_row = .{ .args = f.args } });
    if (std.mem.eql(u8, name, "assert_in_k")) {
        if (args.len != 2) return l.fail("assert_in_k(a, b) takes two scalar cells", .{});
        f.state = .in_k_a;
        return frames.push(l, .{ .expr = .{ .e = args[0] } });
    }
    if (std.mem.eql(u8, name, "assert_gpow")) {
        if (args.len != 1) return l.fail("assert_gpow(x) takes one scalar cell", .{});
        f.state = .gpow;
        return frames.push(l, .{ .expr = .{ .e = args[0] } });
    }
    if (std.mem.eql(u8, name, "hint_limbs")) return limbs_start(l, f);
    // A call statement discards the callee's returns into cells nothing reads.
    const n_ret: u32 = if (l.def_of(f.callee)) |def| def.return_shapes.len else 0;
    f.state = .call;
    return frames.push(l, .{ .call = .{ .callee = f.callee, .args = f.args, .n_ret = n_ret } });
}

fn windows_start(l: *Lowerer, f: *Builtin) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    const name = l.text(f.callee);
    const args = l.list(f.args);
    if (args.len < 5 or args.len > 6) {
        return l.fail(
            "{s} takes `(dest, value, start, width, count[, at])`, got {d} arguments",
            .{ name, args.len },
        );
    }
    f.start = try eval_file.const_index(l, args[2]);
    f.width = try eval_file.const_index(l, args[3]);
    f.count = try eval_file.const_index(l, args[4]);
    if (f.width < 1 or f.width > 16 or @as(u64, f.start) + @as(u64, f.width) * f.count > 192) {
        return l.fail("{s}: windows of 1..=16 bits inside a 192-bit word", .{name});
    }
    f.at = if (args.len == 6) try eval_file.const_index(l, args[5]) else 0;
    f.kind = .windows;
    f.state = .bits;
    return frames.push(
        l,
        .{ .bits_dest = .{ .e = args[0], .nbits = f.at +| f.count, .what = f.callee } },
    );
}

fn digits_start(l: *Lowerer, f: *Builtin) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    const name = l.text(f.callee);
    const args = l.list(f.args);
    if (args.len != 6) {
        return l.fail(
            "{s} takes `(dest, value, nbits, ndigits, digit_bits, start)`, got {d} arguments",
            .{ name, args.len },
        );
    }
    f.nbits = try eval_file.const_index(l, args[2]);
    f.ndigits = try eval_file.const_index(l, args[3]);
    f.digit_bits = try eval_file.const_index(l, args[4]);
    if (f.nbits > exponent_bits_max or f.digit_bits < 1 or f.digit_bits > 16) {
        return l.fail("{s}: nbits <= {d} and 1 <= digit_bits <= 16", .{ name, exponent_bits_max });
    }
    f.kind = .digits;
    f.state = .bits;
    return frames.push(
        l,
        .{ .bits_dest = .{ .e = args[0], .nbits = f.ndigits, .what = f.callee } },
    );
}

fn limbs_start(l: *Lowerer, f: *Builtin) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    const args = l.list(f.args);
    if (args.len != 2) return l.fail(
        "hint_limbs takes two arguments, `(dest, value)`, got {d}",
        .{args.len},
    );
    try l.check_bound(args[0]);
    const run = l.stack_of(args[0]) orelse return l.fail("hint_limbs writes 1..=3 frame " ++
        "cells, so its " ++
        "destination must be a StackBuf, got `{s}`", .{try l.debug(0, args[0])});
    if (run.size < 1 or run.size > 3) return l.fail(
        "hint_limbs destination must have 1..=3 cells",
        .{},
    );
    f.base = run.base;
    f.len = run.size;
    f.state = .limbs;
    return frames.push(l, .{ .expr = .{ .e = args[1] } });
}

/// A computed-advice bit buffer's destination. Upstream: `bits_dest`.
pub const BitsDest = struct {
    e: ExprId,
    nbits: u32,
    what: Sym,
    state: enum { start, heap } = .start,
};

pub fn bits_dest_step(l: *Lowerer, f: *BitsDest) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    if (f.state == .heap) {
        l.r_bits = .{ .heap = l.r_off };
        return frames.finish(l);
    }
    if (l.stack_of(f.e)) |run| {
        if (run.size < f.nbits) {
            return l.fail(
                "{s} needs {d} cells, its StackBuf destination has {d}",
                .{ l.text(f.what), f.nbits, run.size },
            );
        }
        l.r_bits = .{ .stack = run.base };
        return frames.finish(l);
    }
    try exprs.check_heap_bound(l, f.e, 0, f.nbits);
    f.state = .heap;
    return frames.push(l, .{ .expr = .{ .e = f.e } });
}

/// `hint_witness(dest, "name")`. Upstream: `lower_hint_witness`.
pub const HintWitness = struct {
    dest: ExprId,
    name: Sym,
    started: bool = false,
};

pub fn hint_witness_step(l: *Lowerer, f: *HintWitness) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    if (!f.started) {
        f.started = true;
        return frames.push(l, .{ .cell_run = .{ .e = f.dest } });
    }
    const hint: isa.RHint = switch (l.r_run) {
        .stack => |s| .{ .witness_stack = .{ .name = f.name, .base = s.base, .len = s.len } },
        .heap => |h| .{
            .witness_heap = .{ .name = f.name, .ptr = h.ptr, .lo = h.lo, .len = h.len },
        },
    };
    try l.pending.push(.{ .resolved = hint });
    return frames.finish(l);
}

/// The message cells `e` names, appended to `cells`; with `expect`, exactly that many.
/// Upstream: `sponge_cells` and `keccak_operand`.
pub const SpongeCells = struct {
    e: ExprId,
    expect: ?u32,
    state: enum { start, word, run } = .start,
    start: u32 = 0,
    index: u32 = 0,
};

pub fn sponge_cells_step(l: *Lowerer, f: *SpongeCells) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    const node = l.expr(f.e);
    switch (f.state) {
        .start => {
            f.start = l.cells.count;
            if (node != .list_lit) {
                f.state = .run;
                return frames.push(l, .{ .cell_run = .{ .e = f.e } });
            }
        },
        .word => {
            try l.cells.push(.{ .cell = l.r_off });
            f.index += 1;
        },
        .run => {
            const base, const len = switch (l.r_run) {
                .stack => |s| .{ s.base, s.len },
                .heap => |h| .{ try heap_to_stack(l, h.ptr, h.lo, h.len), h.len },
            };
            for (0..len) |k| try l.cells.push(.{ .cell = base + @as(u32, @intCast(k)) });
            return sponge_cells_done(l, f);
        },
    }
    const words = l.list(node.list_lit);
    while (f.index < words.len) {
        const w = words[f.index];
        if (try eval_file.try_const_int(l, w) == @as(?u128, 0)) {
            try l.cells.push(.zero);
            f.index += 1;
            continue;
        }
        f.state = .word;
        return frames.push(l, .{ .expr = .{ .e = w } });
    }
    return sponge_cells_done(l, f);
}

fn sponge_cells_done(l: *Lowerer, f: *SpongeCells) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    const count = l.cells.count - f.start;
    if (f.expect) |n| {
        if (count != n) {
            if (l.expr(f.e) == .list_lit) {
                return l.fail(
                    "a keccak operand written as a list needs exactly {d} words, got {d}",
                    .{ n, count },
                );
            }
            return l.fail(
                "this keccak operand spans exactly {d} cells; slice a larger buffer: `buf[lo:lo " ++
                    "+ {d}]`",
                .{ n, n },
            );
        }
    }
    return frames.ret_list(l, .{ .start = f.start, .len = count });
}

/// A fresh stack run holding a heap run. Upstream: `heap_to_stack`.
pub fn heap_to_stack(l: *Lowerer, ptr: Off, lo: u32, len: u32) Error!Off {
    assert(l.code.count >= l.code_start);
    assert(l.frames.count <= lower.lower_depth_max);
    const run = try l.alloc_stack(len);
    try deref_run(l, .{ .ptr = ptr, .lo = lo, .len = len, .run = run });
    return run;
}

/// One `DEREF` per cell between a heap run and a stack run. Upstream: `deref_run`.
pub fn deref_run(
    l: *Lowerer,
    options: struct { ptr: Off, lo: u32, len: u32, run: Off },
) Error!void {
    assert(options.lo <= std.math.maxInt(u32) - options.len);
    assert(l.code.count >= l.code_start);
    for (0..options.len) |k| {
        const offset: u32 = @intCast(k);
        try l.deref(options.ptr, options.lo + offset, options.run + offset, .cell);
    }
    assert(options.len < 1 << 31);
}

/// Cells `from..len` of `run`, which must hold `len` cells (else fail with `what`), as
/// consecutive frame cells. Upstream: `exact_run`.
pub fn exact_run(l: *Lowerer, run: ir.CellRun, len: u32, from: u32, what: []const u8) Error!Off {
    assert(from <= len);
    assert(l.code.count >= l.code_start);
    return switch (run) {
        .stack => |s| if (s.len == len) s.base + from else l.fail("{s}", .{what}),
        .heap => |h| if (h.len == len)
            heap_to_stack(l, h.ptr, h.lo + from, len - from)
        else
            l.fail("{s}", .{what}),
    };
}

/// Cells `from..13` of the state `e` (a 13-cell run or a pointer to one). Upstream: `state_run`.
pub const StateRun = struct {
    e: ExprId,
    from: u32,
    started: bool = false,
};

pub fn state_run_step(l: *Lowerer, f: *StateRun) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    const what = "a keccak state is a 13-cell run, or a pointer to one";
    if (!f.started) {
        f.started = true;
        const node = l.expr(f.e);
        if (node == .slice or (node == .variable and l.stack_of(f.e) != null)) {
            return frames.push(l, .{ .cell_run = .{ .e = f.e } });
        }
        if (node == .list_lit or node == .list_comp) return l.fail(what, .{});
        const lo = try l.context.nodes.lit(0);
        const hi = try l.context.nodes.lit(state_cells);
        const slice = try l.context.nodes.add_expr(.{ .slice = .{
            .base = f.e,
            .lo = lo,
            .hi = hi,
        } });
        return frames.push(l, .{ .cell_run = .{ .e = slice } });
    }
    const base = try exact_run(l, l.r_run, state_cells, f.from, what);
    return frames.ret_off(l, base);
}

/// Where a `keccak` writes. Upstream: `keccak_out`.
pub const KeccakOutFrame = struct {
    e: ExprId,
    state: bool,
    started: bool = false,
};

pub fn keccak_out_step(l: *Lowerer, f: *KeccakOutFrame) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    if (!f.started) {
        f.started = true;
        return frames.push(l, .{ .cell_run = .{ .e = f.e } });
    }
    const want: u32 = if (f.state) state_cells else 2;
    switch (l.r_run) {
        .stack => |s| if (s.len == want) {
            l.r_out = .{ .run = s.base, .cells = s.len, .heap = null };
            return frames.finish(l);
        },
        .heap => |h| if (h.len == want) {
            l.r_out = .{
                .run = try l.alloc_stack(h.len),
                .cells = h.len,
                .heap = .{ .ptr = h.ptr, .lo = h.lo },
            };
            return frames.finish(l);
        },
    }
    if (f.state) return l.fail("a keccak state is written to a 13-cell run", .{});
    return l.fail("a keccak destination is a 2-cell run (the digest)", .{});
}

/// Copy what `keccak_out` promised to a heap destination. Upstream: `keccak_finish`.
pub fn keccak_finish(l: *Lowerer, out: KeccakOut) Error!void {
    assert(l.code.count >= l.code_start);
    assert(l.frames.count <= lower.lower_depth_max);
    const heap = out.heap orelse return;
    try deref_run(
        l,
        .{ .ptr = heap.ptr, .lo = heap.lo, .len = out.cells, .run = out.run },
    );
}

pub const Keccak = @import("lower_keccak.zig").Keccak;
pub const KeccakCells = @import("lower_keccak.zig").KeccakCells;
pub const KeccakRow = @import("lower_keccak.zig").KeccakRow;
pub const ValueSlot = @import("lower_keccak.zig").ValueSlot;
pub const keccak_step = @import("lower_keccak.zig").keccak_step;
pub const keccak_cells_step = @import("lower_keccak.zig").keccak_cells_step;
pub const keccak_row_step = @import("lower_keccak.zig").keccak_row_step;
pub const value_slot_step = @import("lower_keccak.zig").value_slot_step;
