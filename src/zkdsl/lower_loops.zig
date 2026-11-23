//! `for i in mul_range(g^lo, stop)`: the loop becomes a helper function that runs the body,
//! advances the counter by `g`, and calls itself while the counter is not the stop. The body's
//! free names bound out here are its captures, passed as extra parameters in the order the body
//! first reads them.
//!
//! Upstream: `lower_for` of `crates/zkdsl_compiler/src/lower.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const ast = @import("ast.zig");
const lower = @import("lower.zig");
const walks_file = @import("walks.zig");
const frames = @import("lower_frames.zig");
const stmts = @import("lower_stmts.zig");
const assert = stdx.assert;
const Error = lower.Error;
const Lowerer = lower.Lowerer;
const ExprId = ast.ExprId;
const Sym = ast.Sym;
const List = ast.List;

/// The sets of the capture analysis.
const Sets = struct {
    shadowed: u32,
    bound: u32,
    live_bound: u32,
    live_refs: u32,
    own: u32,
    seen: u32,

    fn reads_outer(sets: *const Sets, walks: *const walks_file.Walks, name: Sym) bool {
        assert(sets.live_refs < walks.sets_count);
        assert(sets.live_bound < walks.sets_count);
        return walks.contains(sets.live_refs, name) and !walks.contains(sets.live_bound, name);
    }
};

pub fn for_start(l: *Lowerer, f: *stmts.For) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    // A function numbers its own loops: the helper of its `id`th is `__loop{id}_{fn_name}`.
    const id = l.loop_counter;
    l.loop_counter += 1;
    f.loop_name = try l.context.symbols.intern_format("__loop{d}_{s}", .{ id, l.text(l.fn_name) });
    const walks = l.walks;
    walks.reset();
    var sets: Sets = undefined;
    sets.shadowed = walks.new_set();
    try walks_file.binds_anywhere(
        l.context,
        walks,
        f.body,
        .{ .live = false, .set = sets.shadowed },
    );
    // Returns and counter rebinding can change the number of iterations.
    const returns = try walks_file.returns_in(l.context, walks, f.body, .into_loops);
    if (!returns and !walks.contains(sets.shadowed, f.variable)) {
        try l.loop_bounds.put(
            f.loop_name,
            .{ .lo = f.lo, .hi = if (f.hi == .constant) f.hi.constant else null },
        );
    }
    const bound_var = try l.context.symbols.intern_format("{s}__bound", .{l.text(f.loop_name)});
    f.captures = try captures(l, f, &sets);
    try queue_helper(
        l,
        f,
        .{ .id = id, .bound_var = bound_var, .exit = try exit_expr(l, f, bound_var) },
    );
    switch (f.hi) {
        .constant => |hi| {
            if (f.lo == hi) return frames.finish(l);
            const lo_e = try gpow(l, f.lo);
            const args = try cap_args(l, f, lo_e, try gpow(l, hi));
            f.state = .called;
            return frames.push(
                l,
                .{ .call = .{ .callee = f.loop_name, .args = args, .n_ret = 0 } },
            );
        },
        .runtime => |e| {
            // The entry test and the first call both read the bound, so one with a call or an
            // allocation in it is bound once first.
            if (try walks_file.calls_or_allocates(l.context, e)) {
                const name = try l.context.symbols.intern_format(
                    "{s}__entry",
                    .{l.text(f.loop_name)},
                );
                const let = try l.context.nodes.add_stmt(
                    .{ .line = l.cur_line, .kind = .{ .let = .{ .name = name, .value = e } } },
                );
                f.entry_bound = try l.context.nodes.add_expr(.{ .variable = name });
                f.state = .entry_bound;
                return frames.push(l, .{ .stmt = .{ .id = let } });
            }
            f.entry_bound = e;
            return for_enter(l, f);
        },
    }
}

/// The runtime loop's entry: `if g^lo != stop: loop(g^lo, stop, captures)`.
pub fn for_enter(l: *Lowerer, f: *stmts.For) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    const lo_e = try gpow(l, f.lo);
    const args = try cap_args(l, f, lo_e, f.entry_bound);
    const call = try l.context.nodes.add_stmt(.{ .line = l.cur_line, .kind = .{ .call_if_ne = .{
        .lhs = lo_e,
        .rhs = f.entry_bound,
        .callee = f.loop_name,
        .args = args,
    } } });
    f.state = .done;
    return frames.push(l, .{ .stmt = .{ .id = call } });
}

fn gpow(l: *Lowerer, k: u64) Error!ExprId {
    const result = try l.context.nodes.add_expr(.{ .gpow = .from(k) });
    assert(result < l.context.nodes.exprs.count);
    assert(l.expr(result).gpow.get() == k);
    return result;
}

fn exit_expr(l: *Lowerer, f: *const stmts.For, bound_var: Sym) Error!ExprId {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    return switch (f.hi) {
        .constant => |hi| gpow(l, hi),
        .runtime => l.context.nodes.add_expr(.{ .variable = bound_var }),
    };
}

/// The body's captures, in the order it first reads them, as a list of names; each one's shape
/// is pushed to the node arena's `params` by `queue_helper`.
fn captures(l: *Lowerer, f: *const stmts.For, sets: *Sets) Error!List {
    assert(l.frames.count > 0);
    const walks = l.walks;
    const refs_start = l.syms.count;
    defer l.syms.truncate(refs_start);
    sets.bound = walks.new_set();
    _ = try walks.insert(sets.bound, f.variable);
    try walks_file.free_vars_block(
        l.context,
        walks,
        f.body,
        .{ .live = false, .set = sets.bound, .refs = &l.syms },
    );
    const live_start = l.syms.count;
    sets.live_bound = walks.new_set();
    _ = try walks.insert(sets.live_bound, f.variable);
    try walks_file.free_vars_block(
        l.context,
        walks,
        f.body,
        .{ .live = true, .set = sets.live_bound, .refs = &l.syms },
    );
    sets.live_refs = walks.new_set();
    for (l.syms.slice(
        live_start,
        l.syms.count - live_start,
    )) |name| _ = try walks.insert(sets.live_refs, name);
    l.syms.truncate(live_start);
    sets.own = walks.new_set();
    try walks_file.binds_anywhere(l.context, walks, f.body, .{ .live = true, .set = sets.own });
    sets.seen = walks.new_set();
    const result_start = l.syms.count;
    for (refs_start..live_start) |index| {
        const r = l.syms.items[index];
        if (walks.contains(sets.bound, r) and !sets.reads_outer(walks, r)) continue;
        if (try capture(l, sets, r)) try l.syms.push(r);
    }
    const result = try l.context.nodes.add_list(
        l.syms.slice(result_start, l.syms.count - result_start),
    );
    assert(result.len <= live_start - refs_start);
    return result;
}

/// Whether `r`, read by the body, is captured.
fn capture(l: *Lowerer, sets: *const Sets, r: Sym) Error!bool {
    assert(l.code.count >= l.code_start);
    assert(l.frames.count <= lower.lower_depth_max);
    const walks = l.walks;
    if (l.scope.stack(r) != null) {
        const outer = !walks.contains(
            sets.shadowed,
            r,
        ) or (sets.reads_outer(walks, r) and !walks.contains(sets.own, r));
        if (outer) return walks.insert(sets.seen, r);
    }
    const b = l.scope.bound(r) orelse return false;
    if (b.value == .stack) return false;
    return walks.insert(sets.seen, r);
}

/// The helper's arguments: the counter's, the bound's when it is a runtime one, then the
/// captures by name. Upstream: `cap_args`.
fn cap_args(l: *Lowerer, f: *const stmts.For, first: ExprId, bound: ExprId) Error!List {
    assert(first < l.context.nodes.exprs.count);
    const start = l.syms.count;
    defer l.syms.truncate(start);
    try l.syms.push(first);
    if (f.hi == .runtime) try l.syms.push(bound);
    for (l.list(f.captures)) |name| try l.syms.push(try l.context.nodes.add_expr(.{
        .variable = name,
    }));
    const result = try l.context.nodes.add_list(l.syms.slice(start, l.syms.count - start));
    assert(result.len == @as(u32, 1) + @intFromBool(f.hi == .runtime) + f.captures.len);
    return result;
}

/// Queue the helper: `loop(i, [bound,] captures)` runs the body, advances, and calls itself
/// while the advanced counter is not the stop.
fn queue_helper(
    l: *Lowerer,
    f: *const stmts.For,
    options: struct { id: u32, bound_var: Sym, exit: ExprId },
) Error!void {
    assert(l.frames.count > 0);
    assert(l.code.count >= l.code_start);
    const nodes = &l.context.nodes;
    const params_start = nodes.params.count;
    try nodes.params.push(.{ .name = f.variable, .constant = false, .shape = .scalar });
    if (f.hi == .runtime) try nodes.params.push(
        .{ .name = options.bound_var, .constant = false, .shape = .scalar },
    );
    for (l.list(f.captures)) |name| {
        const shape: ast.Shape = if (l.scope.stack(name)) |b| .{
            .stack_buf = b.stack.size,
        } else .scalar;
        try nodes.params.push(.{ .name = name, .constant = false, .shape = shape });
    }
    const next_var = try l.context.symbols.intern_format("{s}__next", .{l.text(f.loop_name)});
    const counter = try nodes.add_expr(.{ .variable = f.variable });
    const gen = try nodes.add_expr(.gen);
    const advanced = try nodes.add_expr(.{ .mul = .{ .a = counter, .b = gen } });
    const next_read = try nodes.add_expr(.{ .variable = next_var });
    const bound_read = try nodes.add_expr(.{ .variable = options.bound_var });
    const line = l.cur_line;
    const advance = try nodes.add_stmt(
        .{ .line = line, .kind = .{ .let = .{ .name = next_var, .value = advanced } } },
    );
    const self_call = try nodes.add_stmt(.{ .line = line, .kind = .{ .call_if_ne = .{
        .lhs = next_read,
        .rhs = options.exit,
        .callee = f.loop_name,
        .args = try cap_args(l, f, next_read, bound_read),
    } } });
    const ret = try nodes.add_stmt(.{ .line = line, .kind = .{ .return_ = List.empty } });
    const body_start = l.syms.count;
    defer l.syms.truncate(body_start);
    _ = try l.syms.append_slice(l.list(f.body));
    _ = try l.syms.append_slice(&.{ advance, self_call, ret });
    const body = try nodes.add_list(l.syms.slice(body_start, l.syms.count - body_start));
    try frames.queue_push(l, .{
        .name = f.loop_name,
        .params = .{ .start = params_start, .len = nodes.params.count - params_start },
        .return_shapes = List.empty,
        .body = body,
        .inline_ = false,
    });
}
