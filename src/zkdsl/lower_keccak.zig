//! `keccak(a, b, out, ...)`, `keccak_cells(cells, out, ...)` and `keccak_row(cells, out, ...)`:
//! the Keccak-256 of a message laid out in cells, one `KECCAK` instruction per block, a duplex
//! step of the transcript (`state=`), or a raw `KECCAK` row with every operand and flag named.
//!
//! Upstream: `lower_keccak`, `lower_keccak_row`, `lower_keccak_cells`, `keccak_kwargs`,
//! `keccak_len`, `emit_keccak_message`, `emit_keccak` and the sponge helpers of
//! `crates/zkdsl_compiler/src/lower/builtins.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const isa = @import("../isa/isa.zig");
const verifier_keccak = @import("../verifier/keccak_gkr.zig");
const ast = @import("ast.zig");
const ir = @import("ir.zig");
const lower = @import("lower.zig");
const subst_file = @import("subst.zig");
const eval_file = @import("lower_eval.zig");
const frames = @import("lower_frames.zig");
const builtins = @import("lower_builtins.zig");
const assert = stdx.assert;
const E = field.E;
const Error = lower.Error;
const Lowerer = lower.Lowerer;
const ExprId = ast.ExprId;
const List = ast.List;
const Off = ir.Off;
const SpongeCell = lower.SpongeCell;
const KeccakOut = lower.KeccakOut;

const state_cells = isa.state_cells;
const cap_cells = isa.cap_cells;
const block_cells = isa.rate_cells;
const rate = 136;
const pad_first: u8 = 0x01;
const pad_last: u8 = 0x80;
const pad_value: E = .{ .c0 = pad_first, .c1 = 0, .c2 = 0 };

/// Message cells that hold only value bytes under `val`. Upstream: `VALUE_CELLS`.
const value_cells_start: u32 = stdx.div_ceil(verifier_keccak.value_at[0], 16);
const value_cells_end: u32 = (verifier_keccak.value_at[1] + verifier_keccak.value_bytes) / 16;

comptime {
    assert(value_cells_start == 3);
    assert(value_cells_end == 5);
}

/// The keyword arguments, by their index in the builtin's list of allowed keywords.
const kwargs_max = 9;
const Kwargs = [kwargs_max]?ExprId;

/// The keywords after builtin `f`'s positional arguments, checked. Upstream: `keccak_kwargs`.
fn keccak_kwargs(
    l: *Lowerer,
    args: List,
    comptime f: []const u8,
    comptime positional: []const []const u8,
    comptime allowed: []const []const u8,
) Error!Kwargs {
    comptime assert(allowed.len <= kwargs_max);
    assert(args.start + args.len <= l.context.nodes.items.count);
    const all = l.list(args);
    var first_kw: u32 = @intCast(all.len);
    for (all, 0..) |a, i| {
        if (keyword_of(l, a) != null) {
            first_kw = @intCast(i);
            break;
        }
    }
    if (first_kw != positional.len) {
        return l.fail(
            "{s} takes {d} positional arguments: ({s})",
            .{ f, positional.len, comptime join(positional) },
        );
    }
    const kws = all[first_kw..];
    for (kws) |kw| {
        const key = keyword_of(l, kw) orelse return l.fail(
            "keyword arguments must follow the positional keccak arguments",
            .{},
        );
        if (l.expr(kw).call.args.len != 1) return l.fail(
            "keyword arguments must follow the positional keccak arguments",
            .{},
        );
        assert(key.len > 0);
    }
    for (kws, 0..) |kw, i| {
        const key = keyword_of(l, kw).?;
        for (kws[0..i]) |earlier| {
            if (std.mem.eql(u8, keyword_of(l, earlier).?, key)) {
                return l.fail("duplicate keccak keyword `{s}`", .{key});
            }
        }
    }
    var result: Kwargs = @splat(null);
    var bad: [16][]const u8 = undefined;
    var bad_count: u32 = 0;
    for (kws) |kw| {
        const key = keyword_of(l, kw).?;
        const index = for (allowed, 0..) |name, i| {
            if (std.mem.eql(u8, name, key)) break i;
        } else null;
        if (index) |i| {
            result[i] = l.list(l.expr(kw).call.args)[0];
        } else if (bad_count < bad.len) {
            bad[bad_count] = key;
            bad_count += 1;
        }
    }
    if (bad_count > 0) return unknown_keywords(l, bad[0..bad_count], allowed);
    return result;
}

/// Rust's `{:?}` of the sorted unknown keys and of the allowed ones.
fn unknown_keywords(l: *Lowerer, bad: [][]const u8, comptime allowed: []const []const u8) Error {
    assert(l.code.count >= l.code_start);
    assert(l.frames.count <= lower.lower_depth_max);
    std.mem.sortUnstable([]const u8, bad, {}, struct {
        fn less(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.less);
    var buffer: [512]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buffer);
    writer.writeAll("[") catch {};
    for (bad, 0..) |key, i| {
        if (i > 0) writer.writeAll(", ") catch {};
        writer.print("\"{s}\"", .{key}) catch {};
    }
    writer.writeAll("]") catch {};
    return l.fail(
        "unknown keccak keyword {s}; the keywords are {s}",
        .{ writer.buffered(), comptime debug_list(allowed) },
    );
}

fn join(comptime names: []const []const u8) []const u8 {
    comptime assert(names.len > 0);
    comptime assert(names.len < 8);
    comptime var result: []const u8 = "";
    inline for (names, 0..) |name, i| result = result ++ (if (i > 0) ", " else "") ++ name;
    return result;
}

fn debug_list(comptime names: []const []const u8) []const u8 {
    comptime assert(names.len > 0);
    comptime assert(names.len <= 16);
    comptime var result: []const u8 = "[";
    inline for (names, 0..) |name, i| {
        result = result ++ (if (i > 0) ", " else "") ++ "\"" ++ name ++ "\"";
    }
    return result ++ "]";
}

/// The key of a `__kw_key(value)` argument.
fn keyword_of(l: *const Lowerer, e: ExprId) ?[]const u8 {
    assert(e < l.context.nodes.exprs.count);
    assert(l.code.count >= l.code_start);
    const node = l.expr(e);
    if (node != .call) return null;
    const name = l.text(node.call.name);
    if (!std.mem.startsWith(u8, name, "__kw_")) return null;
    return name["__kw_".len..];
}

/// The compile-time integer keyword `key`, at most `max`, if given. Upstream: `keccak_int`.
fn keccak_int(l: *Lowerer, kw: ?ExprId, key: []const u8, max: u128) Error!?u128 {
    assert(l.code.count >= l.code_start);
    const e = kw orelse return null;
    const v = try eval_file.try_const_int(l, e) orelse return l.fail(
        "keccak `{s}` must be a compile-time integer, got `{s}`",
        .{ key, try l.debug(0, e) },
    );
    if (v > max) return l.fail("keccak `{s}` is at most {d}, got {d}", .{ key, max, v });
    return v;
}

/// The message length `len=` names, at most the `n` cells' bytes, and below `2^32`.
/// Upstream: `keccak_len`.
fn keccak_len(l: *Lowerer, len_kw: ?ExprId, n: u32) Error!u32 {
    assert(l.code.count >= l.code_start);
    assert(l.frames.count <= lower.lower_depth_max);
    const bytes: u128 = 16 * @as(u128, n);
    const len = (try keccak_int(l, len_kw, "len", std.math.maxInt(u128))) orelse bytes;
    if (len > bytes) return l.fail(
        "keccak len= {d} is past the {d} bytes of its {d} cells",
        .{ len, bytes, n },
    );
    return std.math.cast(u32, len) orelse
        l.fail("a keccak message of {d} bytes is not below 2^32", .{len});
}

/// Rust's `{:?}` of `isa.KeccakFlags`.
fn format_flags(flags: isa.KeccakFlags, buffer: *[160]u8) []const u8 {
    assert(buffer.len == 160);
    var writer: std.Io.Writer = .fixed(buffer);
    writer.print(
        "KeccakFlags {{ in_odd: {}, out_odd: {}, val: {}, state: {}, two: {}, place: ",
        .{ flags.in_odd, flags.out_odd, flags.val, flags.state, flags.two },
    ) catch unreachable;
    if (flags.place) |p| {
        writer.print("Some({d}) }}", .{p}) catch unreachable;
    } else {
        writer.writeAll("None }") catch unreachable;
    }
    assert(writer.end > 0);
    return writer.buffered();
}

/// `keccak(a, b, out, tail=, len=, state=)`. Upstream: `lower_keccak`.
pub const Keccak = struct {
    args: List,
    state: enum { start, a, b, tail, kept, state_out, out } = .start,
    kwargs: Kwargs = @splat(null),
    cells_start: u32 = 0,
    kept: Off = 0,
    len: u32 = 0,
};

const keccak_allowed = [_][]const u8{ "tail", "len", "state" };

pub fn keccak_step(l: *Lowerer, f: *Keccak) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    const args = l.list(f.args);
    switch (f.state) {
        .start => {
            f.kwargs = try keccak_kwargs(
                l,
                f.args,
                "keccak",
                &.{ "a", "b", "out" },
                &keccak_allowed,
            );
            f.cells_start = l.cells.count;
            f.state = .a;
            return frames.push(l, .{ .sponge_cells = .{ .e = args[0], .expect = 2 } });
        },
        .a => {
            f.state = .b;
            return frames.push(l, .{ .sponge_cells = .{ .e = args[1], .expect = 2 } });
        },
        .b => if (f.kwargs[0]) |tail| {
            f.state = .tail;
            return frames.push(l, .{ .sponge_cells = .{ .e = tail, .expect = 4 } });
        },
        .tail => {},
        .kept => {
            f.kept = l.r_off;
            while (l.cells.count - f.cells_start < block_cells - 1) try l.cells.push(.zero);
            try l.cells.push(.{ .cell = f.kept });
            f.state = .state_out;
            return frames.push(l, .{ .keccak_out = .{ .e = args[2], .state = true } });
        },
        .state_out => return keccak_state_emit(l, f),
        .out => {
            const count = l.cells.count - f.cells_start;
            try emit_keccak_message(
                l,
                .{ .start = f.cells_start, .len = count },
                f.len,
                null,
                l.r_out,
            );
            try builtins.keccak_finish(l, l.r_out);
            l.cells.truncate(f.cells_start);
            return frames.finish(l);
        },
    }
    return keccak_after_tail(l, f);
}

fn keccak_after_tail(l: *Lowerer, f: *Keccak) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    if (f.kwargs[2]) |state| {
        if (f.kwargs[1] != null) {
            return l.fail("keccak state= is a duplex step: it takes no len=", .{});
        }
        f.state = .kept;
        return frames.push(l, .{ .state_run = .{ .e = state, .from = block_cells - 1 } });
    }
    f.len = try keccak_len(l, f.kwargs[1], l.cells.count - f.cells_start);
    f.state = .out;
    return frames.push(l, .{ .keccak_out = .{ .e = l.list(f.args)[2], .state = false } });
}

fn keccak_state_emit(l: *Lowerer, f: *Keccak) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    const out = l.r_out;
    const ops = try block_operands(l, l.cells.slice(f.cells_start, block_cells));
    const zero = try builtins.keccak_zero_run(l);
    try emit_keccak(l, .{
        .m = ops.m,
        .tail = ops.tail,
        .b8 = ops.b8,
        .cap = f.kept + 1,
        .out = out.run,
        .x = .{ zero, zero },
        .flags = .{ .state = true },
    });
    try builtins.keccak_finish(l, out);
    l.cells.truncate(f.cells_start);
    return frames.finish(l);
}

/// `keccak_row(cells, out, cap=, x0=, x1=, place=, odd=, out_odd=, val=, state=, two=)`.
/// Upstream: `lower_keccak_row`.
pub const KeccakRow = struct {
    args: List,
    state: enum { start, cells, cap, x0, x1, out } = .start,
    kwargs: Kwargs = @splat(null),
    flags: isa.KeccakFlags = .{},
    cells_start: u32 = 0,
    m: [4]Off = undefined,
    tail: Off = 0,
    b8: Off = 0,
    cap: Off = 0,
    x: [2]Off = .{ 0, 0 },
};

const row_allowed = [_][]const u8{
    "cap", "x0", "x1", "place", "odd", "out_odd", "val", "state", "two",
};

pub fn keccak_row_step(l: *Lowerer, f: *KeccakRow) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    switch (f.state) {
        .start => return keccak_row_start(l, f),
        .cells => return keccak_row_cells(l, f),
        .cap => {
            f.cap = try builtins.exact_run(
                l,
                l.r_run,
                cap_cells,
                0,
                "keccak_row cap= is a run of 4 cells",
            );
            f.state = .x0;
            return frames.push(l, .{ .value_slot = .{ .e = f.kwargs[1] } });
        },
        .x0 => {
            f.x[0] = l.r_off;
            f.state = .x1;
            return frames.push(l, .{ .value_slot = .{ .e = f.kwargs[2] } });
        },
        .x1 => {
            f.x[1] = l.r_off;
            f.state = .out;
            return frames.push(l, .{ .cell_run = .{ .e = l.list(f.args)[1] } });
        },
        .out => return keccak_row_finish(l, f),
    }
}

fn keccak_row_start(l: *Lowerer, f: *KeccakRow) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    f.kwargs = try keccak_kwargs(l, f.args, "keccak_row", &.{ "cells", "out" }, &row_allowed);
    const in_odd = (try keccak_int(l, f.kwargs[4], "odd", 1)) == @as(?u128, 1);
    const out_odd = (try keccak_int(l, f.kwargs[5], "out_odd", 1)) == @as(?u128, 1);
    const val = (try keccak_int(l, f.kwargs[6], "val", 1)) == @as(?u128, 1);
    const state = (try keccak_int(l, f.kwargs[7], "state", 1)) == @as(?u128, 1);
    const two = (try keccak_int(l, f.kwargs[8], "two", 1)) == @as(?u128, 1);
    const place_int = try keccak_int(l, f.kwargs[3], "place", std.math.maxInt(u8));
    f.flags = .{
        .in_odd = in_odd,
        .out_odd = out_odd,
        .val = val,
        .state = state,
        .two = two,
        .place = if (place_int) |p| @intCast(p) else null,
    };
    if (f.flags.word() == null) {
        var buffer: [160]u8 = undefined;
        return l.fail(
            "keccak_row's flags {s} combine as no bytecode word may " ++
                "(`verifier::keccak_flags_are_valid`)",
            .{format_flags(f.flags, &buffer)},
        );
    }
    f.cells_start = l.cells.count;
    f.state = .cells;
    return frames.push(l, .{ .sponge_cells = .{ .e = l.list(f.args)[0], .expect = null } });
}

fn keccak_row_cells(l: *Lowerer, f: *KeccakRow) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    const count = l.cells.count - f.cells_start;
    if (count != block_cells) {
        return l.fail("keccak_row reads {d} message cells, got {d}", .{ block_cells, count });
    }
    const cells = l.cells.slice(f.cells_start, block_cells);
    if (f.flags.val) {
        for (value_cells_start..value_cells_end) |c| {
            if (cells[c] == .cell and !l.zero_cells.contains(cells[c].cell)) {
                return l.fail(
                    "keccak_row val=1 reads message cell {d} as value bytes, so it must hold " ++
                        "zero: a literal 0 or a frame cell a literal 0 was stored into",
                    .{c},
                );
            }
        }
    } else if (f.kwargs[1] != null) {
        return l.fail(
            "keccak_row x0= is read only under val=1: without it both value slots must hold zero",
            .{},
        );
    } else if (f.kwargs[2] != null) {
        return l.fail(
            "keccak_row x1= is read only under val=1: without it both value slots must hold zero",
            .{},
        );
    }
    const ops = try block_operands(l, cells);
    l.cells.truncate(f.cells_start);
    f.m = ops.m;
    f.tail = ops.tail;
    f.b8 = ops.b8;
    if (f.kwargs[0]) |cap_e| {
        f.state = .cap;
        return frames.push(l, .{ .cell_run = .{ .e = cap_e } });
    }
    f.cap = try builtins.keccak_zero_run(l);
    f.state = .x0;
    return frames.push(l, .{ .value_slot = .{ .e = f.kwargs[1] } });
}

fn keccak_row_finish(l: *Lowerer, f: *KeccakRow) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    const written = f.flags.written();
    const c = switch (l.r_run) {
        .stack => |s| if (s.len == written)
            s.base
        else
            return l.fail(
                "keccak_row's flags write a {d}-cell out, got {d} cells",
                .{ written, s.len },
            ),
        .heap => return l.fail("keccak_row writes a stack run", .{}),
    };
    try emit_keccak(l, .{
        .m = f.m,
        .tail = f.tail,
        .b8 = f.b8,
        .cap = f.cap,
        .out = c,
        .x = f.x,
        .flags = f.flags,
    });
    return frames.finish(l);
}

/// A `keccak_row` value slot's two consecutive cells. Upstream: `value_slot`.
pub const ValueSlot = struct {
    e: ?ExprId,
    state: enum { start, list_word, run } = .start,
    cells: [2]SpongeCell = .{ .zero, .zero },
    index: u32 = 0,
};

pub fn value_slot_step(l: *Lowerer, f: *ValueSlot) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    const e = f.e orelse return frames.ret_off(l, try builtins.keccak_zero_run(l));
    switch (f.state) {
        .start => {
            if (l.expr(e) == .list_lit) {
                const words = l.list(l.expr(e).list_lit);
                if (words.len != 2) {
                    return l.fail(
                        "a keccak_row value slot is 2 cells, got {d} words",
                        .{words.len},
                    );
                }
                return value_slot_list(l, f, words);
            }
            f.state = .run;
            return frames.push(l, .{ .cell_run = .{ .e = e } });
        },
        .list_word => {
            f.cells[f.index] = .{ .cell = l.r_off };
            f.index += 1;
            return value_slot_list(l, f, l.list(l.expr(e).list_lit));
        },
        .run => {
            const base = try builtins.exact_run(
                l,
                l.r_run,
                2,
                0,
                "a keccak_row value slot is a run of 2 cells or a list of 2 words",
            );
            return frames.ret_off(l, base);
        },
    }
}

fn value_slot_list(l: *Lowerer, f: *ValueSlot, words: []const u32) Error!void {
    assert(words.len == 2);
    assert(f.index <= 2);
    while (f.index < 2) {
        const w = words[f.index];
        if (try eval_file.try_field_const(l, w)) |v| {
            f.cells[f.index] = if (v.equal(E.zero)) .zero else .{ .constant = v };
            f.index += 1;
            continue;
        }
        f.state = .list_word;
        return frames.push(l, .{ .expr = .{ .e = w } });
    }
    return frames.ret_off(l, try sponge_run(l, &f.cells));
}

/// `keccak_cells(cells, out, state=, len=, final=)`. Upstream: `lower_keccak_cells`.
pub const KeccakCells = struct {
    args: List,
    state: enum { start, cells, previous, out } = .start,
    kwargs: Kwargs = @splat(null),
    cells_start: u32 = 0,
    final_len: ?u32 = null,
    is_final: bool = true,
    previous: ?Off = null,
};

const cells_allowed = [_][]const u8{ "state", "len", "final" };

pub fn keccak_cells_step(l: *Lowerer, f: *KeccakCells) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    switch (f.state) {
        .start => {
            f.kwargs = try keccak_kwargs(
                l,
                f.args,
                "keccak_cells",
                &.{ "cells", "out" },
                &cells_allowed,
            );
            const list = try comprehension(l, l.list(f.args)[0]);
            f.cells_start = l.cells.count;
            f.state = .cells;
            return frames.push(l, .{ .sponge_cells = .{ .e = list, .expect = null } });
        },
        .cells => return keccak_cells_after(l, f),
        .previous => {
            f.previous = l.r_off;
            f.state = .out;
            return frames.push(l, .{
                .keccak_out = .{ .e = l.list(f.args)[1], .state = !f.is_final },
            });
        },
        .out => {
            const cells: List = .{ .start = f.cells_start, .len = l.cells.count - f.cells_start };
            try emit_keccak_message(l, cells, f.final_len, f.previous, l.r_out);
            try builtins.keccak_finish(l, l.r_out);
            l.cells.truncate(f.cells_start);
            return frames.finish(l);
        },
    }
}

/// The most words a list comprehension expands to. Upstream: `MAX_COMPREHENSION_WORDS`.
const comprehension_words_max: u128 = 1 << 20;

/// A list comprehension as the list literal it spells, or `e` itself.
fn comprehension(l: *Lowerer, e: ExprId) Error!ExprId {
    assert(e < l.context.nodes.exprs.count);
    assert(l.code.count >= l.code_start);
    const node = l.expr(e);
    if (node != .list_comp) return e;
    const comp = node.list_comp;
    const lo = try eval_file.try_const_int(l, comp.lo) orelse return l.fail(
        "a list comprehension's bounds must be compile-time integers, got `{s}`",
        .{try l.debug(0, comp.lo)},
    );
    const hi = try eval_file.try_const_int(l, comp.hi) orelse return l.fail(
        "a list comprehension's bounds must be compile-time integers, got `{s}`",
        .{try l.debug(0, comp.hi)},
    );
    if (hi > lo and hi - lo > comprehension_words_max) {
        return l.fail(
            "a list comprehension expands to at most {d} words",
            .{comprehension_words_max},
        );
    }
    const start = l.syms.count;
    defer l.syms.truncate(start);
    var i = lo;
    while (i < hi) : (i += 1) {
        const literal = try l.context.nodes.lit(i);
        try l.syms.push(try subst_file.subst_expr(
            l.context,
            l.subst,
            comp.body,
            &.{.{ .name = comp.variable, .to = literal }},
        ));
    }
    const words = try l.context.nodes.add_list(l.syms.slice(start, l.syms.count - start));
    return l.context.nodes.add_expr(.{ .list_lit = words });
}

fn keccak_cells_after(l: *Lowerer, f: *KeccakCells) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    const count = l.cells.count - f.cells_start;
    if (count == 0) return l.fail("keccak_cells hashes at least one cell", .{});
    const final_val = try keccak_int(l, f.kwargs[2], "final", std.math.maxInt(u128));
    f.is_final = if (final_val) |v| v != 0 else true;
    if (f.is_final) {
        f.final_len = try keccak_len(l, f.kwargs[1], count);
    } else if (f.kwargs[1] != null) {
        return l.fail("keccak_cells final=0 absorbs whole cells: it takes no len=", .{});
    }
    if (f.kwargs[0]) |state| {
        f.state = .previous;
        return frames.push(l, .{ .state_run = .{ .e = state, .from = 0 } });
    }
    f.state = .out;
    return frames.push(l, .{ .keccak_out = .{ .e = l.list(f.args)[1], .state = !f.is_final } });
}

/// The `KECCAK` blocks absorbing `cells` into `state`, the last writing `out`.
/// Upstream: `emit_keccak_message`.
fn emit_keccak_message(
    l: *Lowerer,
    cells_first: List,
    final_len: ?u32,
    state_first: ?Off,
    out: KeccakOut,
) Error!void {
    assert(l.code.count >= l.code_start);
    var cells = cells_first;
    assert(cells.start + cells.len == l.cells.count);
    const blocks: u32 = if (final_len) |len| len / rate + 1 else @intCast(
        stdx.div_ceil(16 * @as(u64, cells.len), rate),
    );
    // Block `k` reads the nine cells from `17k / 2`.
    const read = 17 * (blocks - 1) / 2 + block_cells;
    while (cells.len < read) : (cells.len += 1) try l.cells.push(.zero);
    if (final_len) |len| {
        const past = stdx.div_ceil(len, 16);
        for (past..cells.len) |k| {
            if (l.cells.items[cells.start + k] != .zero) {
                return l.fail(
                    "keccak len= {d} ends before message cell {d}, which is not a literal 0",
                    .{ len, k },
                );
            }
        }
        try xor_byte(l, cells, len, pad_first);
        try xor_byte(l, cells, blocks * rate - 1, pad_last);
    }
    var state = state_first;
    for (0..blocks) |k| {
        const last = k + 1 == blocks;
        const block = l.cells.slice(cells.start + @as(u32, @intCast(17 * k / 2)), block_cells);
        var copy: [block_cells]SpongeCell = undefined;
        @memcpy(&copy, block);
        const ops = if (state) |st|
            try block_operands_into(l, &copy, st)
        else
            try block_operands(l, &copy);
        const cap = if (state) |st| st + block_cells else try builtins.keccak_zero_run(l);
        const state_out = !last or out.cells == state_cells;
        const flags: isa.KeccakFlags = .{
            .in_odd = k % 2 == 1,
            .out_odd = !last and k % 2 == 0,
            .state = state_out,
            .two = !state_out,
        };
        const c = if (last) out.run else try l.alloc_stack(state_cells);
        const zero = try builtins.keccak_zero_run(l);
        try emit_keccak(l, .{
            .m = ops.m,
            .tail = ops.tail,
            .b8 = ops.b8,
            .cap = cap,
            .out = c,
            .x = .{ zero, zero },
            .flags = flags,
        });
        state = c;
    }
}

/// Emit a `KECCAK`, rejecting one that writes a cell it reads. Upstream: `emit_keccak`.
fn emit_keccak(l: *Lowerer, op: isa.Op.Keccak) Error!void {
    assert(l.code.count >= l.code_start);
    const written = op.flags.written();
    assert(written > 0 and written <= state_cells);
    var offset: u32 = 0;
    while (offset < written) : (offset += 1) {
        const o = op.out + offset;
        const read_m = o == op.m[0] or o == op.m[1] or o == op.m[2] or o == op.m[3];
        const read_tail = o >= op.tail and o < op.tail + 4;
        const read_cap = o >= op.cap and o < op.cap + cap_cells;
        const read_x0 = o >= op.x[0] and o < op.x[0] + 2;
        const read_x1 = o >= op.x[1] and o < op.x[1] + 2;
        if (read_m or o == op.b8 or read_tail or read_cap or read_x0 or read_x1) {
            return l.fail(
                "a keccak writes a cell it reads: its out overlaps its message, state, cap or " ++
                    "a value slot",
                .{},
            );
        }
    }
    try l.emit(.{ .keccak = op });
}

/// XOR the byte `v` into byte `at` of the message cells. Upstream: `xor_byte`.
fn xor_byte(l: *Lowerer, cells: List, at: u32, v: u8) Error!void {
    assert(l.code.count >= l.code_start);
    const cell = at / 16;
    const byte = at % 16;
    assert(cell < cells.len);
    const w = @as(u64, v) << @intCast(8 * (byte % 8));
    const value: E = if (byte < 8)
        .{ .c0 = w, .c1 = 0, .c2 = 0 }
    else
        .{ .c0 = 0, .c1 = w, .c2 = 0 };
    const slot = &l.cells.items[cells.start + cell];
    slot.* = switch (slot.*) {
        .zero => .{ .constant = value },
        .constant => |c| .{ .constant = c.add(value) },
        .cell => |o| blk: {
            const k = try l.const_cell(value);
            const dst = try l.fresh();
            try l.emit(.{ .xor = .{ .a = o, .b = k, .c = dst } });
            break :blk .{ .cell = dst };
        },
    };
}

const BlockOps = struct { m: [4]Off, tail: Off, b8: Off };

/// A block's nine cells as a `KECCAK`'s operands. Upstream: `block_operands`.
fn block_operands(l: *Lowerer, block: []const SpongeCell) Error!BlockOps {
    assert(l.code.count >= l.code_start);
    assert(block.len == block_cells);
    var m: [4]Off = undefined;
    for (&m, 0..) |*slot, i| slot.* = try sponge_cell(l, block[i]);
    const tail = try sponge_run(l, block[4..8]);
    return .{ .m = m, .tail = tail, .b8 = try sponge_cell(l, block[8]) };
}

/// A block's nine cells XORed into the rate cells of state `st`. Upstream: `block_operands_into`.
fn block_operands_into(l: *Lowerer, block: []const SpongeCell, st: Off) Error!BlockOps {
    assert(l.code.count >= l.code_start);
    assert(block.len == block_cells);
    var m: [4]Off = undefined;
    for (&m, 0..) |*slot, i| slot.* = try sponge_xor(l, st + @as(u32, @intCast(i)), block[i], null);
    const all_zero = for (block[4..8]) |cell| {
        if (cell != .zero) break false;
    } else true;
    const tail = if (all_zero) st + 4 else blk: {
        const t = try l.alloc_stack(4);
        for (0..4) |j| {
            const offset: u32 = @intCast(j);
            _ = try sponge_xor(l, st + 4 + offset, block[4 + j], t + offset);
        }
        break :blk t;
    };
    return .{ .m = m, .tail = tail, .b8 = try sponge_xor(l, st + 8, block[8], null) };
}

/// `state ^ c`, into `dst` if given. Upstream: `sponge_xor`.
fn sponge_xor(l: *Lowerer, state: Off, c: SpongeCell, dst: ?Off) Error!Off {
    assert(l.code.count >= l.code_start);
    assert(l.frames.count <= lower.lower_depth_max);
    if (c == .zero) {
        const d = dst orelse return state;
        try l.copy(state, d);
        return d;
    }
    const other = try sponge_cell(l, c);
    const d = dst orelse try l.fresh();
    try l.emit(.{ .xor = .{ .a = state, .b = other, .c = d } });
    return d;
}

/// Consecutive frame cells holding `cells` (four `tail` cells, or two value-slot cells).
/// Upstream: `sponge_run`.
fn sponge_run(l: *Lowerer, cells: []const SpongeCell) Error!Off {
    assert(l.code.count >= l.code_start);
    assert(cells.len == 2 or cells.len == 4);
    if (cells[0] == .cell) {
        const base = cells[0].cell;
        const contiguous = for (cells[1..], 1..) |cell, k| {
            if (cell != .cell or cell.cell < k or cell.cell - @as(
                u32,
                @intCast(k),
            ) != base) break false;
        } else true;
        if (contiguous) return base;
    }
    const all_zero = for (cells) |cell| {
        if (cell != .zero) break false;
    } else true;
    if (all_zero) return builtins.keccak_zero_run(l);
    const rest_zero = for (cells[1..]) |cell| {
        if (cell != .zero) break false;
    } else true;
    const pad_first_cell = cells[0] == .constant and cells[0].constant.equal(pad_value);
    if (pad_first_cell and rest_zero) return builtins.keccak_pad_run(l);
    const t = try l.alloc_stack(@intCast(cells.len));
    for (cells, 0..) |cell, j| {
        const dst = t + @as(u32, @intCast(j));
        switch (cell) {
            .zero => try l.set_const(dst, E.zero),
            .constant => |v| try l.set_const(dst, v),
            .cell => |o| try l.copy(o, dst),
        }
    }
    return t;
}

/// A frame cell holding `c`. Upstream: `sponge_cell`.
fn sponge_cell(l: *Lowerer, c: SpongeCell) Error!Off {
    assert(l.code.count >= l.code_start);
    assert(l.frames.count <= lower.lower_depth_max);
    return switch (c) {
        .zero => builtins.keccak_zero_run(l),
        .constant => |v| if (v.equal(pad_value)) builtins.keccak_pad_run(l) else l.const_cell(v),
        .cell => |o| o,
    };
}
