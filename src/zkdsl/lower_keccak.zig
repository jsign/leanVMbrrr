//! `keccak(a, b, out, ...)` and `keccak_cells(cells, out, ...)`: the Keccak-256 of a message laid
//! out in cells, one `KECCAK` instruction per block, or a duplex step of the transcript (`cap=`).
//!
//! Upstream: `lower_keccak`, `lower_keccak_cells`, `pad_tail_in_place`, `keccak_kwargs`,
//! `keccak_len`, `emit_keccak_message` and the sponge helpers of
//! `crates/zkdsl_compiler/src/lower/builtins.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const isa = @import("../isa/isa.zig");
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
const Sym = ast.Sym;
const List = ast.List;
const Off = ir.Off;
const SpongeCell = lower.SpongeCell;
const KeccakOut = lower.KeccakOut;

const state_cells = isa.state_cells;
const block_cells = isa.rate_cells;
const rate = 136;
const pad_first: u8 = 0x01;
const pad_last: u8 = 0x80;
const pad_value: E = .{ .c0 = pad_first, .c1 = 0 };

/// The keyword arguments, by their index in the builtin's list of allowed keywords.
const Kwargs = [4]?ExprId;

/// The keywords after builtin `f`'s positional arguments, checked. Upstream: `keccak_kwargs`.
fn keccak_kwargs(
    l: *Lowerer,
    args: List,
    comptime f: []const u8,
    comptime positional: []const []const u8,
    comptime allowed: []const []const u8,
) Error!Kwargs {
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
        const key = keyword_of(
            l,
            kw,
        ) orelse return l.fail(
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
            if (std.mem.eql(
                u8,
                keyword_of(l, earlier).?,
                key,
            )) return l.fail("duplicate keccak keyword `{s}`", .{key});
        }
    }
    var result: Kwargs = @splat(null);
    var bad: [8][]const u8 = undefined;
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
    comptime assert(names.len < 8);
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

/// The message length `len=` names, at most the `n` cells' bytes, and below `2^32`.
/// Upstream: `keccak_len`.
fn keccak_len(l: *Lowerer, len_kw: ?ExprId, n: u32) Error!u32 {
    assert(l.code.count >= l.code_start);
    assert(l.frames.count <= lower.lower_depth_max);
    const bytes: u128 = 16 * @as(u128, n);
    const len = if (len_kw) |e| try eval_file.try_const_int(l, e) orelse
        return l.fail(
            "keccak `len` must be a compile-time integer, got `{s}`",
            .{try l.debug(0, e)},
        ) else bytes;
    if (len > bytes) return l.fail(
        "keccak len= {d} is past the {d} bytes of its {d} cells",
        .{ len, bytes, n },
    );
    return std.math.cast(u32, len) orelse
        l.fail("a keccak message of {d} bytes is not below 2^32", .{len});
}

/// `keccak(a, b, out, tail=, len=, cap=, pad_tail=)`. Upstream: `lower_keccak`.
pub const Keccak = struct {
    args: List,
    state: enum { start, a, b, tail, cap, cap_out, padded, out } = .start,
    kwargs: Kwargs = @splat(null),
    cells_start: u32 = 0,
    cap: Off = 0,
    len: u32 = 0,
};

const keccak_allowed = [_][]const u8{ "tail", "len", "cap", "pad_tail" };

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
        .cap => {
            f.cap = l.r_opt orelse return l.fail(
                "keccak cap= must be a previous 13-cell output or its last five cells",
                .{},
            );
            while (l.cells.count - f.cells_start < 8) try l.cells.push(.zero);
            f.state = .cap_out;
            return frames.push(l, .{ .keccak_out = .{ .e = args[2] } });
        },
        .cap_out => return keccak_cap_emit(l, f),
        .padded => {
            f.state = .out;
            return frames.push(l, .{ .keccak_out = .{ .e = args[2] } });
        },
        .out => {
            const count = l.cells.count - f.cells_start;
            try emit_keccak_message(
                l,
                .{ .start = f.cells_start, .len = count },
                f.len,
                null,
                l.r_out,
                f.kwargs[3] != null,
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
    if (f.kwargs[2]) |cap| {
        if (f.kwargs[1] != null or f.kwargs[3] != null) {
            return l.fail(
                "keccak cap= is an overwrite duplex step: it takes no len= or pad_tail=",
                .{},
            );
        }
        f.state = .cap;
        return frames.push(l, .{ .prev_state = .{ .e = cap, .n = 5 } });
    }
    f.len = try keccak_len(l, f.kwargs[1], l.cells.count - f.cells_start);
    if (f.kwargs[3] != null) {
        f.state = .padded;
        return frames.push(l, .{ .pad_tail = .{
            .pad = f.kwargs[3].?,
            .tail = f.kwargs[0],
            .cells = .{ .start = f.cells_start, .len = l.cells.count - f.cells_start },
            .len = f.len,
        } });
    }
    f.state = .out;
    return frames.push(l, .{ .keccak_out = .{ .e = l.list(f.args)[2] } });
}

fn keccak_cap_emit(l: *Lowerer, f: *Keccak) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    const out = l.r_out;
    const cells = l.cells.slice(f.cells_start, 8);
    const rate_cells = try keccak_rate(l, cells, null);
    try l.emit(.{ .keccak = .{
        .m = rate_cells.m,
        .tail = rate_cells.tail,
        .b8 = f.cap,
        .cap = f.cap + 1,
        .out = out.state,
        .in_odd = false,
        .out_odd = false,
        .out_cells = out.cells,
    } });
    try builtins.keccak_finish(l, out);
    l.cells.truncate(f.cells_start);
    return frames.finish(l);
}

/// `pad_tail=1`: set the `tail` slice's cells from `len` on to the padding. Upstream:
/// `pad_tail_in_place`.
pub const PadTail = struct {
    pad: ExprId,
    tail: ?ExprId,
    cells: List,
    len: u32,
    started: bool = false,
};

pub fn pad_tail_step(l: *Lowerer, f: *PadTail) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    const tail_count = 4;
    if (!f.started) {
        f.started = true;
        if (try eval_file.try_const_int(
            l,
            f.pad,
        ) != @as(?u128, 1)) return l.fail("keccak pad_tail= takes 1", .{});
        const tail = f.tail orelse return l.fail(
            "keccak pad_tail=1 needs tail= a StackBuf slice",
            .{},
        );
        const node = l.expr(tail);
        if (node != .variable and node != .slice) return l.fail(
            "keccak pad_tail=1 needs tail= a StackBuf slice",
            .{},
        );
        return frames.push(l, .{ .cell_run = .{ .e = tail } });
    }
    const base = switch (l.r_run) {
        .stack => |s| s.base,
        .heap => return l.fail("keccak pad_tail=1 needs tail= a StackBuf slice", .{}),
    };
    const past = f.len / 16;
    if (f.len % 16 != 0 or past < tail_count or past >= f.cells.len) {
        return l.fail(
            "keccak pad_tail=1 needs len= ending a tail cell (64, 80, 96 or 112), got {d}",
            .{f.len},
        );
    }
    const set_start = base + (past - tail_count);
    const set_end = base + (f.cells.len - tail_count);
    for (l.cells.slice(f.cells.start, tail_count)) |cell| {
        if (cell == .cell and cell.cell >= set_start and cell.cell < set_end) {
            return l.fail(
                "keccak pad_tail=1: a or b reads a cell past len, which the padding sets",
                .{},
            );
        }
    }
    var o = set_start;
    while (o < set_end) : (o += 1) try l.set_const(o, if (o == set_start) pad_value else E.zero);
    return frames.finish(l);
}

/// `keccak_cells(cells, out, state=, len=, final=)`. Upstream: `lower_keccak_cells`.
pub const KeccakCells = struct {
    args: List,
    state: enum { start, cells, previous, out } = .start,
    kwargs: Kwargs = @splat(null),
    cells_start: u32 = 0,
    final_len: ?u32 = null,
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
            f.previous = l.r_opt orelse return l.fail(
                "keccak_cells state= must be the 13-cell run a previous keccak wrote",
                .{},
            );
            f.state = .out;
            return frames.push(l, .{ .keccak_out = .{ .e = l.list(f.args)[1] } });
        },
        .out => {
            const cells: List = .{ .start = f.cells_start, .len = l.cells.count - f.cells_start };
            try emit_keccak_message(l, cells, f.final_len, f.previous, l.r_out, false);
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
    const lo = try eval_file.try_const_int(
        l,
        comp.lo,
    ) orelse return l.fail("a list comprehension's bounds must be " ++
        "compile-time integers, got `{s}`", .{try l.debug(0, comp.lo)});
    const hi = try eval_file.try_const_int(
        l,
        comp.hi,
    ) orelse return l.fail("a list comprehension's bounds must be " ++
        "compile-time integers, got `{s}`", .{try l.debug(0, comp.hi)});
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
        try l.syms.push(
            try subst_file.subst_expr(
                l.context,
                l.subst,
                comp.body,
                &.{.{ .name = comp.variable, .to = literal }},
            ),
        );
    }
    const words = try l.context.nodes.add_list(l.syms.slice(start, l.syms.count - start));
    return l.context.nodes.add_expr(.{ .list_lit = words });
}

fn keccak_cells_after(l: *Lowerer, f: *KeccakCells) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    const count = l.cells.count - f.cells_start;
    if (count == 0) return l.fail("keccak_cells hashes at least one cell", .{});
    var is_final = true;
    if (f.kwargs[2]) |e| {
        const value = try eval_file.try_const_int(l, e) orelse
            return l.fail(
                "keccak `final` must be a compile-time integer, got `{s}`",
                .{try l.debug(0, e)},
            );
        is_final = value != 0;
    }
    if (is_final) {
        f.final_len = try keccak_len(l, f.kwargs[1], count);
    } else if (f.kwargs[1] != null) {
        return l.fail("keccak_cells final=0 absorbs whole cells: it takes no len=", .{});
    }
    if (f.kwargs[0]) |state| {
        f.state = .previous;
        return frames.push(l, .{ .prev_state = .{ .e = state, .n = state_cells } });
    }
    f.state = .out;
    return frames.push(l, .{ .keccak_out = .{ .e = l.list(f.args)[1] } });
}

/// The `KECCAK` blocks absorbing `cells` (a run of the lowerer's `cells`, which may grow) into
/// `state`, the last writing `out`. Upstream: `emit_keccak_message`.
fn emit_keccak_message(
    l: *Lowerer,
    cells_first: List,
    final_len: ?u32,
    state_first: ?Off,
    out: KeccakOut,
    padded: bool,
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
        if (!padded) {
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
        }
        try xor_byte(l, cells, blocks * rate - 1, pad_last);
    }
    var state = state_first;
    for (0..blocks) |k| {
        const last = k + 1 == blocks;
        const c: Off, const written: isa.OutCells = if (last) .{
            out.state,
            out.cells,
        } else .{ try l.alloc_stack(state_cells), .all };
        const block = l.cells.slice(cells.start + @as(u32, @intCast(17 * k / 2)), block_cells);
        var copy: [block_cells]SpongeCell = undefined;
        @memcpy(&copy, block);
        const rate_cells = try keccak_rate(l, copy[0..8], state);
        const b8 = if (state) |st| try sponge_xor(
            l,
            st + 8,
            copy[8],
            null,
        ) else try sponge_cell(l, copy[8]);
        const cap = if (state) |st| st + 9 else try builtins.keccak_pad_run(l) + 1;
        try l.emit(.{ .keccak = .{
            .m = rate_cells.m,
            .tail = rate_cells.tail,
            .b8 = b8,
            .cap = cap,
            .out = c,
            .in_odd = k % 2 == 1,
            .out_odd = !last and k % 2 == 0,
            .out_cells = written,
        } });
        state = c;
    }
}

/// XOR the byte `v` into byte `at` of the message cells. Upstream: `xor_byte`.
fn xor_byte(l: *Lowerer, cells: List, at: u32, v: u8) Error!void {
    assert(l.code.count >= l.code_start);
    const cell = at / 16;
    const byte = at % 16;
    assert(cell < cells.len);
    const w = @as(u64, v) << @intCast(8 * (byte % 8));
    const value: E = if (byte < 8) .{ .c0 = w, .c1 = 0 } else .{ .c0 = 0, .c1 = w };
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

const Rate = struct { m: [4]Off, tail: Off };

/// The `m` and `tail` cells reading a block's first eight cells. Upstream: `keccak_rate`.
fn keccak_rate(l: *Lowerer, block: []const SpongeCell, previous: ?Off) Error!Rate {
    assert(l.code.count >= l.code_start);
    assert(block.len >= 8);
    var m: [4]Off = undefined;
    const st = previous orelse {
        for (&m, 0..) |*slot, i| slot.* = try sponge_cell(l, block[i]);
        return .{ .m = m, .tail = try sponge_run(l, block[4..8]) };
    };
    for (&m, 0..) |*slot, i| slot.* = try sponge_xor(l, st + @as(u32, @intCast(i)), block[i], null);
    const all_zero = for (block[4..8]) |cell| {
        if (cell != .zero) break false;
    } else true;
    if (all_zero) return .{ .m = m, .tail = st + 4 };
    const tail = try l.alloc_stack(4);
    for (0..4) |j| {
        const offset: u32 = @intCast(j);
        _ = try sponge_xor(l, st + 4 + offset, block[4 + j], tail + offset);
    }
    return .{ .m = m, .tail = tail };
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

/// Four consecutive frame cells holding `cells`. Upstream: `sponge_run`.
fn sponge_run(l: *Lowerer, cells: []const SpongeCell) Error!Off {
    assert(l.code.count >= l.code_start);
    assert(cells.len == 4);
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
    if (all_zero) return try builtins.keccak_pad_run(l) + 1;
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
        .zero => try builtins.keccak_pad_run(l) + 1,
        .constant => |v| if (v.equal(pad_value)) builtins.keccak_pad_run(l) else l.const_cell(v),
        .cell => |o| o,
    };
}
