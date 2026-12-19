//! The call boundary: arguments in, return values out, and the two ways a callee disappears into
//! its caller (`Const` specialization and `@inline` expansion), and `match`, which dispatches
//! through a jump table. Each is a frame of the lowering's machine.
//!
//! Upstream: `crates/zkdsl_compiler/src/lower/call.rs`, and `lower_match`,
//! `lower_match_dispatch`, `ret_targets` of `lower.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const ast = @import("ast.zig");
const ir = @import("ir.zig");
const text = @import("text.zig");
const lower = @import("lower.zig");
const scope_file = @import("scope.zig");
const walks_file = @import("walks.zig");
const subst_file = @import("subst.zig");
const eval_file = @import("lower_eval.zig");
const frames = @import("lower_frames.zig");
const hoist = @import("hoist.zig");
const builtins = @import("lower_builtins.zig");
const assert = stdx.assert;
const E = field.E;
const Error = lower.Error;
const Lowerer = lower.Lowerer;
const Abi = lower.Abi;
const ExprId = ast.ExprId;
const Sym = ast.Sym;
const List = ast.List;
const Off = ir.Off;
const Binding = scope_file.Binding;

fn is_keccak(l: *const Lowerer, callee: Sym) bool {
    assert(callee < l.context.symbols.spans.count);
    assert(l.code.count >= l.code_start);
    const names = l.context.names;
    return callee == names.keccak or callee == names.keccak_cells;
}

/// Refuse a call binding other than `callee`'s number of returns. Upstream: `check_returns`.
fn check_returns(l: *Lowerer, callee: Sym, n: u32) Error!void {
    assert(callee < l.context.symbols.spans.count);
    assert(l.code.count >= l.code_start);
    const def = l.def_of(callee) orelse return;
    if (def.return_shapes.len != n) {
        return l.fail(
            "`{s}` returns {d} values, call binds {d}",
            .{ l.text(callee), def.return_shapes.len, n },
        );
    }
}

/// A call; its bindings, one per return value, are left on `bindings`. Upstream: `call`.
pub const Call = struct {
    callee: Sym,
    args: List,
    n_ret: u32,
    state: enum { start, inlined, lowered } = .start,
    binds_start: u32 = 0,
    physical_start: u32 = 0,
};

pub fn call_step(l: *Lowerer, f: *Call) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    switch (f.state) {
        .start => {},
        .inlined => return frames.finish(l),
        .lowered => {
            l.offs.truncate(f.physical_start);
            return frames.ret_list(l, .{ .start = f.binds_start, .len = f.n_ret });
        },
    }
    if (is_keccak(l, f.callee)) {
        return l.fail("{s} is a statement: it returns nothing", .{l.text(f.callee)});
    }
    try check_returns(l, f.callee, f.n_ret);
    const def = l.def_of(f.callee);
    if (def != null and def.?.inline_) {
        f.state = .inlined;
        return frames.push(
            l,
            .{ .try_inline = .{ .callee = f.callee, .args = f.args, .into = null } },
        );
    }
    f.binds_start = l.bindings.count;
    f.physical_start = l.offs.count;
    for (0..f.n_ret) |i| {
        const shape: ast.Shape = if (def) |d|
            l.context.nodes.shape_list(d.return_shapes)[i]
        else
            .scalar;
        switch (shape) {
            .scalar => {
                const dst = try l.fresh();
                try l.offs.push(dst);
                try l.bindings.push(.{ .scalar = dst });
            },
            .stack_buf => |size| {
                if (size == 0) return l.fail("a returned StackBuf must not be empty", .{});
                const base = try l.alloc_stack(size);
                for (0..size) |k| try l.offs.push(base + @as(u32, @intCast(k)));
                try l.bindings.push(.{ .stack = .{ .base = base, .size = size } });
            },
        }
    }
    const dsts: List = .{ .start = f.physical_start, .len = l.offs.count - f.physical_start };
    f.state = .lowered;
    return frames.push(
        l,
        .{
            .lower_call = .{
                .callee = f.callee,
                .args = f.args,
                .cond = null,
                .dsts = dsts,
                .tail = false,
            },
        },
    );
}

/// A call into the cells `dsts` (a run of `offs`). Upstream: `call_into`.
pub const CallInto = struct {
    callee: Sym,
    args: List,
    dsts: List,
    state: enum { start, inlined, lowered } = .start,
};

pub fn call_into_step(l: *Lowerer, f: *CallInto) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    switch (f.state) {
        .start => {},
        .inlined => {
            l.bindings.truncate(l.r_list.start);
            return frames.finish(l);
        },
        .lowered => return frames.finish(l),
    }
    if (is_keccak(l, f.callee)) {
        return l.fail("{s} is a statement, not a value-returning call", .{l.text(f.callee)});
    }
    try check_returns(l, f.callee, f.dsts.len);
    const def = l.def_of(f.callee);
    if (def != null and def.?.inline_) {
        f.state = .inlined;
        return frames.push(
            l,
            .{ .try_inline = .{ .callee = f.callee, .args = f.args, .into = f.dsts } },
        );
    }
    if (def) |d| {
        for (l.context.nodes.shape_list(d.return_shapes)) |shape| {
            if (shape != .scalar) return l.fail(
                "a normal function's multi-cell StackBuf return needs a `let` binding",
                .{},
            );
        }
    }
    f.state = .lowered;
    return frames.push(
        l,
        .{
            .lower_call = .{
                .callee = f.callee,
                .args = f.args,
                .cond = null,
                .dsts = f.dsts,
                .tail = false,
            },
        },
    );
}

/// The `Const` arguments' literals, as substitutions, or the message of why not.
/// Upstream: `const_substs`.
fn const_substs(
    l: *Lowerer,
    def: *const ast.Func,
    args: List,
    target: *[subst_file.substitutions_max]subst_file.Substitution,
) Error!union(enum) { ok: u32, message: void } {
    assert(l.code.count >= l.code_start);
    assert(l.frames.count <= lower.lower_depth_max);
    const params = l.context.nodes.param_list(def.params);
    if (args.len != params.len) {
        l.context.fail("call to `{s}`: wrong arity", .{l.text(def.name)}) catch {};
        return .message;
    }
    var count: u32 = 0;
    for (params, l.list(args)) |param, arg| {
        if (!param.constant) continue;
        const literal = try const_arg(l, arg) orelse {
            l.context.fail("argument for Const parameter `{s}` of `{s}` must be a compile-time " ++
                "constant, got `{s}`", .{
                l.text(param.name), l.text(def.name), try l.debug(0, arg),
            }) catch {};
            return .message;
        };
        if (count == target.len) return l.context.exhausted.fail("substitutions_max");
        target[count] = .{ .name = param.name, .to = literal };
        count += 1;
    }
    return .{ .ok = count };
}

/// The literal a `Const` parameter takes. Upstream: `const_arg`.
fn const_arg(l: *Lowerer, a: ExprId) Error!?ExprId {
    assert(a < l.context.nodes.exprs.count);
    assert(l.code.count >= l.code_start);
    return switch (l.expr(a)) {
        .lit, .wide_lit, .gpow => a,
        .gen => try l.context.nodes.add_expr(.{ .gpow = .from(1) }),
        else => {
            const k = try eval_file.try_const_int(l, a) orelse return null;
            return try l.context.nodes.lit(k);
        },
    };
}

/// A `Const` message from `const_substs`, prefixed, as a lowering failure.
fn fail_message(l: *Lowerer, comptime prefix: []const u8, arguments: anytype) Error {
    assert(l.code.count >= l.code_start);
    assert(l.frames.count <= lower.lower_depth_max);
    var buffer: [@import("context.zig").message_bytes_max]u8 = undefined;
    const message = l.context.message_text();
    @memcpy(buffer[0..message.len], message);
    return l.fail(prefix ++ "{s}", arguments ++ .{buffer[0..message.len]});
}

/// Monomorphize a call of a function with `Const` parameters. Upstream: `specialize`.
pub fn specialize(l: *Lowerer, callee: Sym, args: List) Error!struct { callee: Sym, args: List } {
    assert(callee < l.context.symbols.spans.count);
    assert(args.start + args.len <= l.context.nodes.items.count);
    if (callee == l.context.names.main) return l.fail(
        "`main` is the entry point, so it cannot be called",
        .{},
    );
    const def = l.def_of(callee) orelse return .{ .callee = callee, .args = args };
    if (!l.context.nodes.has_const_params(def)) return .{ .callee = callee, .args = args };
    var substitutions: [subst_file.substitutions_max]subst_file.Substitution = undefined;
    const count = switch (try const_substs(l, def, args, &substitutions)) {
        .ok => |count| count,
        .message => return fail_message(l, "", .{}),
    };
    const name = try specialization_name(l, callee, substitutions[0..count]);
    const params = l.context.nodes.param_list(def.params);
    const runtime_start = l.syms.count;
    defer l.syms.truncate(runtime_start);
    for (params, l.list(args)) |param, arg| {
        if (!param.constant) try l.syms.push(arg);
    }
    const runtime = try l.context.nodes.add_list(
        l.syms.slice(runtime_start, l.syms.count - runtime_start),
    );
    if (!l.queued.contains(name)) {
        if (l.queue.count >= 10_000) return l.fail(
            "Const specialization explosion (recursive constants?)",
            .{},
        );
        const nodes = &l.context.nodes;
        const params_start = nodes.params.count;
        for (params) |param| {
            if (!param.constant) try nodes.params.push(param);
        }
        const body = try subst_file.subst_all(
            l.context,
            l.subst,
            def.body,
            substitutions[0..count],
        );
        try frames.queue_push(l, .{
            .name = name,
            .params = .{ .start = params_start, .len = nodes.params.count - params_start },
            .return_shapes = def.return_shapes,
            .body = body,
            .inline_ = false,
        });
    }
    return .{ .callee = name, .args = runtime };
}

fn specialization_name(
    l: *Lowerer,
    callee: Sym,
    substitutions: []const subst_file.Substitution,
) Error!Sym {
    assert(callee < l.context.symbols.spans.count);
    var buffer: [4096]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buffer);
    writer.print(
        "{s}_",
        .{l.text(callee)},
    ) catch return l.context.exhausted.fail("generated_name_bytes_max");
    for (substitutions) |substitution| {
        const printed = switch (l.expr(substitution.to)) {
            .lit => |n| writer.print("_L{d}", .{n.get()}),
            .wide_lit => |w| blk: {
                var decimal_buffer: [64]u8 = undefined;
                break :blk writer.print("_L{s}", .{text.word_decimal(w, &decimal_buffer)});
            },
            .gpow => |k| writer.print("_G{d}", .{k.get()}),
            else => unreachable,
        };
        printed catch return l.context.exhausted.fail("generated_name_bytes_max");
    }
    assert(writer.end > 0);
    return l.context.intern(writer.buffered());
}

/// An `@inline` callee expanded into the caller's frame. Upstream: `try_inline`.
pub const TryInline = struct {
    callee: Sym,
    args: List,
    /// The cells to return into (a run of `offs`), or none to bind as a `let` would.
    into: ?List,
    state: enum { start, params, param_expr, body, returns, return_bound, returned_into } = .start,
    stmts: List = .{},
    ret: List = .{},
    ret_line: u32 = 0,
    saved_line: u32 = 0,
    names_mark: u32 = 0,
    index: u32 = 0,
    pairs_start: u32 = 0,
};

pub fn try_inline_step(l: *Lowerer, f: *TryInline) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    switch (f.state) {
        .start => return inline_start(l, f),
        .params => return inline_params(l, f),
        .param_expr => {
            try push_pair(l, f, .{ .scalar = l.r_off });
            f.state = .params;
            return inline_params(l, f);
        },
        .body => {
            if (f.index < f.stmts.len) {
                const id = l.list(f.stmts)[f.index];
                f.index += 1;
                return frames.push(l, .{ .stmt = .{ .id = id } });
            }
            // The tail return binds the values in the caller and falls through.
            l.cur_line = f.ret_line;
            f.index = 0;
            if (f.into) |dsts| {
                f.state = .returned_into;
                return frames.push(l, .{ .return_into = .{ .exprs = f.ret, .dsts = dsts } });
            }
            f.state = .returns;
            return inline_returns(l, f);
        },
        .returns => return inline_returns(l, f),
        .return_bound => {
            try l.bindings.push(l.r_binding);
            f.index += 1;
            f.state = .returns;
            return inline_returns(l, f);
        },
        .returned_into => {
            const dsts = l.offs.slice(f.into.?.start, f.into.?.len);
            for (dsts) |d| try l.bindings.push(.{ .scalar = d });
            return inline_finish(l, f);
        },
    }
}

fn inline_start(l: *Lowerer, f: *TryInline) Error!void {
    assert(l.frames.count > 0);
    const def = l.def_of(f.callee).?;
    assert(def.inline_);
    const name = l.text(f.callee);
    var substitutions: [subst_file.substitutions_max]subst_file.Substitution = undefined;
    const count = switch (try const_substs(l, def, f.args, &substitutions)) {
        .ok => |count| count,
        .message => return fail_message(l, "`@inline {s}`: ", .{name}),
    };
    const body = if (count == 0) def.body else try subst_file.subst_all(
        l.context,
        l.subst,
        def.body,
        substitutions[0..count],
    );
    if (!try split_tail_return(l, f, body)) {
        return l.fail(
            "`@inline {s}` requires one tail `return`, with no nested returns or mul_range loops",
            .{name},
        );
    }
    if (std.mem.indexOfScalar(Sym, l.inline_calls.used(), f.callee) != null) {
        var chain: [2048]u8 = undefined;
        var writer: std.Io.Writer = .fixed(&chain);
        for (l.inline_calls.used(), 0..) |callee, index| {
            if (index > 0) writer.writeAll(" -> ") catch {};
            writer.writeAll(l.text(callee)) catch {};
        }
        return l.fail(
            "recursive @inline expansion is not supported: {s} -> {s}",
            .{ writer.buffered(), name },
        );
    }
    f.pairs_start = l.syms.count;
    f.index = 0;
    f.state = .params;
    return inline_params(l, f);
}

/// Split the body at its single tail return. Upstream: `split_tail_return`.
fn split_tail_return(l: *Lowerer, f: *TryInline, body: List) Error!bool {
    assert(body.start + body.len <= l.context.nodes.items.count);
    assert(l.frames.count > 0);
    if (body.len == 0) return false;
    const stmts = l.list(body);
    const last = l.context.nodes.stmt(stmts[stmts.len - 1]);
    if (last.kind != .return_) return false;
    const rest: List = .{ .start = body.start, .len = body.len - 1 };
    if (!try all_inline_safe(l, rest)) return false;
    f.stmts = rest;
    f.ret = last.kind.return_;
    f.ret_line = last.line;
    return true;
}

/// Upstream: `stmt_inline_safe`, over a block and its nested ones.
fn all_inline_safe(l: *Lowerer, body: List) Error!bool {
    assert(body.start + body.len <= l.context.nodes.items.count);
    const lists = &l.walks.lists;
    const base = lists.count;
    defer lists.truncate(base);
    try lists.push(body);
    while (lists.count > base) {
        const list = lists.pop();
        for (l.list(list)) |id| {
            switch (l.context.nodes.stmt(id).kind) {
                .let, .store, .hint_witness, .let_hint_witness, .print => {},
                .assert_eq, .assert_ne, .assert_lt => {},
                .call, .let_tuple, .match_ => {},
                .if_ => |i| {
                    try lists.push(i.then);
                    try lists.push(i.els);
                },
                .unroll => |u| try lists.push(u.body),
                .return_, .for_, .call_if_ne => return false,
            }
        }
    }
    assert(lists.count == base);
    return true;
}

fn push_pair(l: *Lowerer, f: *TryInline, b: Binding) Error!void {
    const params = l.context.nodes.param_list(l.def_of(f.callee).?.params);
    const before = l.syms.count;
    try l.syms.push(params[f.index].name);
    try l.bindings.push(b);
    f.index += 1;
    assert(l.syms.count == before + 1);
    assert(f.index <= params.len);
}

/// Bind each runtime parameter from its argument, symbolically where it can be.
fn inline_params(l: *Lowerer, f: *TryInline) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    const def = l.def_of(f.callee).?;
    const params = l.context.nodes.param_list(def.params);
    const args = l.list(f.args);
    const count = @min(params.len, args.len);
    while (f.index < count) {
        const param = params[f.index];
        const a = args[f.index];
        if (param.constant) {
            f.index += 1;
            continue;
        }
        if (param.shape == .stack_buf) {
            const n = param.shape.stack_buf;
            try l.check_bound(a);
            const run = l.stack_of(a) orelse return l.fail("`{s}` parameter {d} is a " ++
                "StackBuf({d}); pass one, got `{s}`", .{
                l.text(f.callee), f.index, n, try l.debug(0, a),
            });
            if (run.size != n) {
                return l.fail(
                    "`{s}` parameter {d} is a StackBuf({d}), got a StackBuf({d})",
                    .{ l.text(f.callee), f.index, n, run.size },
                );
            }
        }
        if (try l.alias_of(a)) |b| {
            try push_pair(l, f, b);
            continue;
        }
        if (try eval_file.try_field_const(l, a)) |c| {
            try push_pair(l, f, .{ .fconst = c });
            continue;
        }
        f.state = .param_expr;
        return frames.push(l, .{ .expr = .{ .e = a } });
    }
    return inline_enter(l, f);
}

/// Only the name bindings reset: the body runs in the caller's frame.
fn inline_enter(l: *Lowerer, f: *TryInline) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    const pair_count = l.syms.count - f.pairs_start;
    const bindings_start = l.bindings.count - pair_count;
    f.names_mark = l.scope.names.mark();
    l.scope.depth += 1;
    for (0..pair_count) |i| {
        const name = l.syms.items[f.pairs_start + i];
        try l.check_not_reserved(name);
        try l.scope.put_name(name, .{ .value = l.bindings.items[bindings_start + i], .int = null });
    }
    l.syms.truncate(f.pairs_start);
    l.bindings.truncate(bindings_start);
    f.pairs_start = bindings_start;
    f.saved_line = l.cur_line;
    try l.inline_calls.push(f.callee);
    f.index = 0;
    f.state = .body;
    return try_inline_step(l, f);
}

fn inline_returns(l: *Lowerer, f: *TryInline) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    const ret = l.list(f.ret);
    if (f.index < ret.len) {
        const e = ret[f.index];
        const known = try eval_file.eval(l, e);
        f.state = .return_bound;
        return frames.push(l, .{ .let_binding = .{ .e = e, .known = known } });
    }
    return inline_finish(l, f);
}

fn inline_finish(l: *Lowerer, f: *TryInline) Error!void {
    assert(l.frames.count > 0);
    const popped = l.inline_calls.pop();
    assert(popped == f.callee);
    l.cur_line = f.saved_line;
    l.scope.names.restore(f.names_mark);
    l.scope.depth -= 1;
    return frames.ret_list(l, .{ .start = f.pairs_start, .len = l.bindings.count - f.pairs_start });
}

/// An inlined `return` into `dsts`. Upstream: `return_into`.
pub const ReturnInto = struct {
    exprs: List,
    dsts: List,
    state: enum { start, into } = .start,
    index: u32 = 0,
    aliased_start: u32 = 0,
    started: bool = false,
};

pub fn return_into_step(l: *Lowerer, f: *ReturnInto) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    if (!f.started) {
        f.started = true;
        f.aliased_start = l.bindings.count;
    }
    const exprs = l.list(f.exprs);
    const count = @min(exprs.len, f.dsts.len);
    while (f.index < count) {
        const e = exprs[f.index];
        const d = l.offs.items[f.dsts.start + f.index];
        f.index += 1;
        if (try l.alias_of(e)) |b| {
            try l.bindings.push(b);
            try l.offs.push(d);
            continue;
        }
        return frames.push(l, .{ .expr_into = .{ .e = e, .dst = d } });
    }
    // A run or a pointer is copied in after the rest.
    const aliased = l.bindings.count - f.aliased_start;
    const dsts_start = l.offs.count - aliased;
    for (0..aliased) |i| {
        const c = try l.binding_cell(l.bindings.items[f.aliased_start + i]);
        const d = l.offs.items[dsts_start + i];
        if (c != d) try l.copy(c, d);
    }
    l.bindings.truncate(f.aliased_start);
    l.offs.truncate(dsts_start);
    return frames.finish(l);
}

/// A function's `return`. Upstream: `lower_return`.
pub const LowerReturn = struct {
    exprs: List,
    started: bool = false,
    index: u32 = 0,
    ret: Off = 0,
};

pub fn lower_return_step(l: *Lowerer, f: *LowerReturn) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    if (!f.started) {
        f.started = true;
        // A `return` in main is a no-op: main halts in its own frame.
        if (l.is_main) return frames.finish(l);
        f.ret = try Abi.ret(l.context, l.arg_cells, 0);
        if (f.exprs.len != l.return_shapes.len) {
            return l.fail(
                "function returns {d} values here, but its ABI declares {d}",
                .{ f.exprs.len, l.return_shapes.len },
            );
        }
    }
    const exprs = l.list(f.exprs);
    const shapes = l.context.nodes.shape_list(l.return_shapes);
    while (f.index < exprs.len) {
        const e = exprs[f.index];
        const shape = shapes[f.index];
        f.index += 1;
        const ret = f.ret;
        f.ret += shape.cells();
        switch (shape) {
            .scalar => return frames.push(l, .{ .expr_into = .{ .e = e, .dst = ret } }),
            .stack_buf => |size| {
                const run = l.stack_of(e) orelse
                    return l.fail(
                        "expected a StackBuf({d}) return, got `{s}`",
                        .{ size, try l.debug(0, e) },
                    );
                if (run.size != size) return l.fail(
                    "returned StackBuf has size {d}, expected {d}",
                    .{ run.size, size },
                );
                for (0..size) |k| try l.copy(
                    run.base + @as(u32, @intCast(k)),
                    ret + @as(u32, @intCast(k)),
                );
            },
        }
    }
    const one = try l.one();
    try l.returns.push(l.here());
    try l.emit(.{ .jump = .{ .oc = one, .od = 0, .of = 1 } });
    return frames.finish(l);
}

/// A call proper: frame setup, the jump, the returns read back. Upstream: `lower_call`.
pub const LowerCall = struct {
    callee: Sym,
    args: List,
    cond: ?Off,
    dsts: List,
    tail: bool,
    state: enum { start, args, arg } = .start,
    /// The specialized callee and its runtime arguments.
    target: Sym = 0,
    runtime: List = .{},
    index: u32 = 0,
    base: Off = 0,
    pairs_start: u32 = 0,
};

pub fn lower_call_step(l: *Lowerer, f: *LowerCall) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    switch (f.state) {
        .start => return lower_call_start(l, f),
        .args => return lower_call_args(l, f),
        .arg => {
            try l.offs.push(f.base);
            try l.offs.push(l.r_off);
            f.index += 1;
            f.state = .args;
            return lower_call_args(l, f);
        },
    }
}

fn lower_call_start(l: *Lowerer, f: *LowerCall) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    const name = l.text(f.callee);
    if (l.callee_def(f.callee)) |def| {
        const want = def.params.len;
        if (want != f.args.len) {
            const plural = if (want == 1) "argument" else "arguments";
            return l.fail("`{s}` takes {d} {s}, got {d}", .{ name, want, plural, f.args.len });
        }
    } else {
        return l.fail("no function named `{s}`. A builtin that writes into a destination " ++
            "(`keccak`, " ++
            "`assert_in_k`, a `hint_*`) is a statement and returns nothing, so it cannot be " ++
            "called for a value", .{
            name,
        });
    }
    const specialized = try specialize(l, f.callee, f.args);
    f.target = specialized.callee;
    f.runtime = specialized.args;
    f.pairs_start = l.offs.count;
    f.index = 0;
    f.state = .args;
    return lower_call_args(l, f);
}

fn lower_call_args(l: *Lowerer, f: *LowerCall) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    const target = l.callee_def(f.target);
    const params = if (target) |def| l.context.nodes.param_list(def.params) else &.{};
    const args = l.list(f.runtime);
    while (f.index < args.len) {
        const a = args[f.index];
        const shape: ast.Shape = if (f.index < params.len) params[f.index].shape else .scalar;
        const base = if (f.index < params.len) try frames.param_offset(
            l,
            params,
            f.index,
        ) else try Abi.fit(l.context, 2 + @as(u64, f.index));
        switch (shape) {
            .stack_buf => |n| {
                try l.check_bound(a);
                const run = l.stack_of(a) orelse return l.fail("`{s}` parameter {d} is a " ++
                    "StackBuf({d}); pass one, got `{s}`", .{
                    l.text(f.target), f.index, n, try l.debug(0, a),
                });
                if (run.size != n) {
                    return l.fail(
                        "`{s}` parameter {d} is a StackBuf({d}), got a StackBuf({d})",
                        .{ l.text(f.target), f.index, n, run.size },
                    );
                }
                for (0..n) |k| {
                    try l.offs.push(base + @as(u32, @intCast(k)));
                    try l.offs.push(run.base + @as(u32, @intCast(k)));
                }
                f.index += 1;
            },
            .scalar => {
                f.base = base;
                f.state = .arg;
                return frames.push(l, .{ .expr = .{ .e = a } });
            },
        }
    }
    try lower_call_emit(l, f, params);
    l.offs.truncate(f.pairs_start);
    return frames.finish(l);
}

fn lower_call_emit(l: *Lowerer, f: *LowerCall, params: []const ast.Param) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    const callee_arg_cells = if (params.len > 0 or l.callee_def(f.target) != null)
        try frames.param_cells(l, params)
    else
        try Abi.fit(l.context, f.runtime.len);
    const pairs = l.offs.slice(f.pairs_start, l.offs.count - f.pairs_start);
    if (f.tail and f.target == l.fn_name and l.loop_bounds.contains(f.target)) {
        return lower_call_next_frame(l, f, pairs, callee_arg_cells);
    }
    const nfp = try l.fresh();
    const entry = try l.fresh();
    // Resolved up front: nothing may sit between the retpc `DEREF` and the `JUMP`.
    const oc = f.cond orelse try l.one();
    try l.set(entry, .{ .entry = f.target });
    const end = try Abi.end(l.context, callee_arg_cells, 0);
    if (l.loop_bounds.get(f.target)) |bounds| {
        const count: ir.LoopCount = if (bounds.hi) |hi| .{
            .constant = hi - bounds.lo,
        } else .{ .bound = .{ .cell = pairs[3], .start = bounds.lo } };
        try hoist.reserve(
            l,
            .{
                .alloc_loop_frames = .{
                    .ptr = nfp,
                    .callee = f.target,
                    .count = count,
                    .tail = end + 1,
                },
            },
        );
    } else {
        try hoist.reserve(l, .{ .alloc_frame = .{ .ptr = nfp, .callee = f.target } });
    }
    var index: u32 = 0;
    while (index < pairs.len) : (index += 2) try l.deref(
        nfp,
        pairs[index],
        pairs[index + 1],
        .cell,
    );
    if (l.loop_bounds.contains(f.target)) try l.deref(nfp, end, nfp, .cell);
    if (f.tail) {
        try l.deref(nfp, 1, 1, .cell);
        try l.deref(nfp, 0, 0, .cell);
    } else {
        try l.deref(nfp, 1, 0, .fp);
        try l.deref(nfp, 0, 0, .pc);
    }
    try l.emit(.{ .jump = .{ .oc = oc, .od = entry, .of = nfp } });
    for (l.offs.slice(f.dsts.start, f.dsts.len), 0..) |d, i| {
        try l.deref(nfp, try Abi.ret(l.context, callee_arg_cells, @intCast(i)), d, .cell);
    }
}

/// A loop helper's self-call in tail position writes the next frame of its reserved run.
fn lower_call_next_frame(
    l: *Lowerer,
    f: *LowerCall,
    pairs: []const Off,
    callee_arg_cells: u32,
) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    const own_fp = try l.self_fp();
    const scale = try l.fresh();
    try l.set(scale, .frame_size);
    try l.pending.push(.next_frame_address);
    const nfp = try l.pure(.mul, own_fp, scale);
    const entry = try l.fresh();
    const oc = f.cond orelse try l.one();
    const one = try l.one();
    try l.set(entry, .{ .entry = f.target });
    var index: u32 = 0;
    while (index < pairs.len) : (index += 2) {
        try l.copy_next_frame(.{ .src = pairs[index + 1], .one = one, .off = pairs[index] });
    }
    try l.copy_next_frame(.{
        .src = nfp,
        .one = one,
        .off = try Abi.end(l.context, callee_arg_cells, 0),
    });
    try l.copy_next_frame(.{ .src = 1, .one = one, .off = Abi.ret_fp });
    try l.copy_next_frame(.{ .src = 0, .one = one, .off = Abi.ret_pc });
    try l.emit(.{ .jump = .{ .oc = oc, .od = entry, .of = nfp } });
}

/// The cells of a match's or tuple call's targets, into `offs`: a fresh cell for a name, the
/// element's own cell for a `StackBuf` element. Upstream: `ret_targets`.
pub fn ret_targets(l: *Lowerer, targets: List) Error!List {
    assert(targets.start + targets.len <= l.context.nodes.items.count);
    const start = l.offs.count;
    for (l.list(targets)) |target| {
        switch (l.expr(target)) {
            .index => |pair| {
                try l.check_bound(pair.a);
                const c = try l.frame_cell(
                    pair.a,
                    pair.b,
                ) orelse return l.fail("a `match` or tuple-call target must " ++
                    "be a name or a StackBuf element, not a heap cell: bind a name " ++
                    "and store it", .{});
                try l.offs.push(c);
            },
            .variable => try l.offs.push(try l.fresh()),
            else => return l.fail(
                "a `match` or tuple-call target must be a name or a StackBuf element, got `{s}`",
                .{try l.debug(0, target)},
            ),
        }
    }
    assert(l.offs.count - start == targets.len);
    return .{ .start = start, .len = targets.len };
}

/// Bind each name target to its cell. Upstream: `bind_targets`.
pub fn bind_targets(l: *Lowerer, targets: List, cells: List) Error!void {
    assert(targets.start + targets.len <= l.context.nodes.items.count);
    for (l.list(targets), 0..) |target, index| {
        const node = l.expr(target);
        if (node != .variable) continue;
        try l.rebind(node.variable, .{ .scalar = l.offs.items[cells.start + index] });
    }
    assert(cells.len == targets.len);
}

pub const Match = @import("lower_match.zig").Match;
pub const DispatchedCall = @import("lower_match.zig").DispatchedCall;
pub const match_step = @import("lower_match.zig").match_step;
pub const dispatched_call_step = @import("lower_match.zig").dispatched_call_step;
