//! Substituting expressions for names, throughout a statement tree: how an `unroll` body binds
//! its counter, a `Const` call its parameters and a `match` arm its lambda's parameter. A
//! subtree that mentions no substituted name is shared, not copied.
//!
//! Upstream recurses through the tree. Here a statement list is filled by a task on an explicit
//! worklist, and an expression is rebuilt by a post-order walk over an explicit stack. Which
//! node is built first does not reach the result, which is the same tree.
//!
//! Upstream: `crates/zkdsl_compiler/src/parser/subst.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const ast = @import("ast.zig");
const walks = @import("walks.zig");
const context_file = @import("context.zig");
const assert = stdx.assert;
const Context = context_file.Context;
const Error = context_file.Error;
const ExprId = ast.ExprId;
const StmtId = ast.StmtId;
const Sym = ast.Sym;
const List = ast.List;

/// The most names one substitution replaces: the `Const` parameters of one function.
pub const substitutions_max = 64;

pub const Substitution = struct { name: Sym, to: ExprId };

/// The substitutions still active, as a bit per entry of the substitution list.
const Mask = u64;

comptime {
    assert(@bitSizeOf(Mask) == substitutions_max);
}

pub const ListTask = struct { source: List, target_start: u32, mask: Mask };
pub const ExprFrame = struct { id: ExprId, mask: Mask, visited: bool };
/// A rebuilt child, or `unchanged` when it mentions no substituted name.
const unchanged = std.math.maxInt(u32);

/// The substitution's stacks, in caller storage.
pub const Subst = struct {
    tasks: ast.Stack(ListTask),
    frames: ast.Stack(ExprFrame),
    values: ast.Stack(u32),
    substitutions: [substitutions_max]Substitution = undefined,
    substitutions_count: u32 = 0,

    pub fn init(
        target: *Subst,
        allocator: std.mem.Allocator,
        options: struct { count_max: u32, exhausted: *ast.Exhausted },
    ) error{OutOfMemory}!void {
        assert(options.count_max > 0);
        assert(substitutions_max == 64);
        target.* = .{ .tasks = undefined, .frames = undefined, .values = undefined };
        inline for (.{ "tasks", "frames", "values" }) |name| {
            try @field(target, name).init(allocator, .{
                .count_max = options.count_max,
                .limit = "subst_stack_max",
                .exhausted = options.exhausted,
            });
        }
        assert(target.tasks.count == 0);
        assert(target.substitutions_count == 0);
    }
};

/// `stmts` with every free use of each name replaced. Upstream: `subst_all`.
pub fn subst_all(
    context: *Context,
    subst: *Subst,
    stmts: List,
    substitutions: []const Substitution,
) Error!List {
    if (substitutions.len > substitutions_max) return context.exhausted.fail("substitutions_max");
    @memcpy(subst.substitutions[0..substitutions.len], substitutions);
    subst.substitutions_count = @intCast(substitutions.len);
    const full: Mask = if (substitutions.len == 64) ~@as(
        Mask,
        0,
    ) else (@as(Mask, 1) << @intCast(substitutions.len)) - 1;
    const result = try reserve_list(context, stmts.len);
    const base = subst.tasks.count;
    try subst.tasks.push(.{ .source = stmts, .target_start = result.start, .mask = full });
    while (subst.tasks.count > base) {
        const task = subst.tasks.pop();
        try fill_list(context, subst, task);
    }
    assert(subst.tasks.count == base);
    assert(result.len == stmts.len);
    return result;
}

/// `e` with each name replaced. Upstream: `subst_var`, `subst_vars`.
pub fn subst_expr(
    context: *Context,
    subst: *Subst,
    root: ExprId,
    substitutions: []const Substitution,
) Error!ExprId {
    assert(root < context.nodes.exprs.count);
    if (substitutions.len > substitutions_max) return context.exhausted.fail("substitutions_max");
    @memcpy(subst.substitutions[0..substitutions.len], substitutions);
    subst.substitutions_count = @intCast(substitutions.len);
    const full: Mask = if (substitutions.len == 64) ~@as(
        Mask,
        0,
    ) else (@as(Mask, 1) << @intCast(substitutions.len)) - 1;
    const result = try rebuild(context, subst, root, full);
    assert(result < context.nodes.exprs.count);
    return result;
}

fn reserve_list(context: *Context, len: u32) Error!List {
    const start = try context.nodes.items.reserve(len);
    assert(start + len == context.nodes.items.count);
    assert(context.nodes.items.count <= context.nodes.items.items.len);
    return .{ .start = start, .len = len };
}

/// The bit of `name` in the substitution list, if it is substituted.
fn bit_of(subst: *const Subst, name: Sym) Mask {
    var result: Mask = 0;
    for (subst.substitutions[0..subst.substitutions_count], 0..) |entry, index| {
        if (entry.name == name) result |= @as(Mask, 1) << @intCast(index);
    }
    assert(subst.substitutions_count <= substitutions_max);
    assert(@popCount(result) <= subst.substitutions_count);
    return result;
}

fn fill_list(context: *Context, subst: *Subst, task: ListTask) Error!void {
    var mask = task.mask;
    for (0..task.source.len) |index| {
        const id = context.nodes.list(task.source)[index];
        if (mask == 0) {
            context.nodes.items.items[task.target_start + index] = id;
            continue;
        }
        const stmt = context.nodes.stmt(id).*;
        const kind = try subst_kind(context, subst, &stmt.kind, mask);
        const new_id = try context.nodes.add_stmt(.{ .line = stmt.line, .kind = kind });
        context.nodes.items.items[task.target_start + index] = new_id;
        mask &= ~binds_mask(context, subst, &stmt.kind);
    }
    assert(task.target_start + task.source.len <= context.nodes.items.count);
    assert(mask & ~task.mask == 0);
}

/// The substitutions a statement's own binding ends. Upstream: `binds`, over the list.
fn binds_mask(context: *Context, subst: *const Subst, kind: *const ast.StmtKind) Mask {
    var result: Mask = 0;
    for (subst.substitutions[0..subst.substitutions_count], 0..) |entry, index| {
        if (walks.binds(context, kind, entry.name)) result |= @as(Mask, 1) << @intCast(index);
    }
    assert(@popCount(result) <= subst.substitutions_count);
    assert(subst.substitutions_count <= substitutions_max);
    return result;
}

/// A nested statement list, filled later by its own task.
fn nested(context: *Context, subst: *Subst, source: List, mask: Mask) Error!List {
    const result = try reserve_list(context, source.len);
    try subst.tasks.push(.{ .source = source, .target_start = result.start, .mask = mask });
    assert(result.len == source.len);
    assert(subst.tasks.count > 0);
    return result;
}

fn subst_kind(
    context: *Context,
    subst: *Subst,
    kind: *const ast.StmtKind,
    mask: Mask,
) Error!ast.StmtKind {
    assert(context.message_len <= context.message.len);
    assert(mask != 0);
    return switch (kind.*) {
        .let => |let| .{
            .let = .{ .name = let.name, .value = try rebuild(context, subst, let.value, mask) },
        },
        .let_tuple => |tuple| .{ .let_tuple = .{
            .names = tuple.names,
            .callee = tuple.callee,
            .args = try rebuild_list(context, subst, tuple.args, mask),
        } },
        .assert_eq => |pair| .{ .assert_eq = try rebuild_pair(context, subst, pair, mask) },
        .assert_ne => |pair| .{ .assert_ne = try rebuild_pair(context, subst, pair, mask) },
        .assert_lt => |lt| .{ .assert_lt = .{
            .value = try rebuild(context, subst, lt.value, mask),
            .bound = try rebuild_bound(context, subst, lt.bound, mask),
        } },
        .call => |c| .{
            .call = .{ .callee = c.callee, .args = try rebuild_list(context, subst, c.args, mask) },
        },
        .print => |p| .{
            .print = .{ .label = p.label, .value = try rebuild(context, subst, p.value, mask) },
        },
        .let_hint_witness => kind.*,
        .hint_witness => |h| .{ .hint_witness = .{
            .dest = try rebuild(context, subst, h.dest, mask),
            .name = h.name,
        } },
        .store => |s| .{ .store = .{
            .arr = try rebuild(context, subst, s.arr, mask),
            .idx = try rebuild(context, subst, s.idx, mask),
            .value = try rebuild(context, subst, s.value, mask),
        } },
        .return_ => |values| .{ .return_ = try rebuild_list(context, subst, values, mask) },
        .call_if_ne => |c| .{ .call_if_ne = .{
            .lhs = try rebuild(context, subst, c.lhs, mask),
            .rhs = try rebuild(context, subst, c.rhs, mask),
            .callee = c.callee,
            .args = try rebuild_list(context, subst, c.args, mask),
        } },
        else => subst_block_kind(context, subst, kind, mask),
    };
}

/// The statements that hold blocks. A loop counter shadows a substituted name of its own name in
/// the loop's body.
fn subst_block_kind(
    context: *Context,
    subst: *Subst,
    kind: *const ast.StmtKind,
    mask: Mask,
) Error!ast.StmtKind {
    assert(context.message_len <= context.message.len);
    assert(mask != 0);
    return switch (kind.*) {
        .for_ => |f| .{ .for_ = .{
            .variable = f.variable,
            .lo = f.lo,
            .hi = try rebuild_bound(context, subst, f.hi, mask),
            .body = try nested(context, subst, f.body, mask & ~bit_of(subst, f.variable)),
        } },
        .unroll => |u| .{ .unroll = .{
            .variable = u.variable,
            .lo = try rebuild(context, subst, u.lo, mask),
            .hi = try rebuild(context, subst, u.hi, mask),
            .body = try nested(context, subst, u.body, mask & ~bit_of(subst, u.variable)),
        } },
        .if_ => |i| .{ .if_ = .{
            .lhs = try rebuild(context, subst, i.lhs, mask),
            .rhs = try rebuild(context, subst, i.rhs, mask),
            .then = try nested(context, subst, i.then, mask),
            .els = try nested(context, subst, i.els, mask),
            .eq = i.eq,
            .force_const = i.force_const,
        } },
        // A name target is a binder and is never substituted; an index target is a use.
        .match_ => |m| .{ .match_ = .{
            .targets = try rebuild_targets(context, subst, m.targets, mask),
            .x = try rebuild(context, subst, m.x, mask),
            .arms = try rebuild_list(context, subst, m.arms, mask),
        } },
        else => unreachable,
    };
}

fn rebuild_pair(context: *Context, subst: *Subst, pair: ast.Pair, mask: Mask) Error!ast.Pair {
    const a = try rebuild(context, subst, pair.a, mask);
    const b = try rebuild(context, subst, pair.b, mask);
    assert(a < context.nodes.exprs.count);
    assert(b < context.nodes.exprs.count);
    return .{ .a = a, .b = b };
}

fn rebuild_bound(context: *Context, subst: *Subst, bound: ast.Bound, mask: Mask) Error!ast.Bound {
    assert(mask != 0);
    assert(subst.substitutions_count > 0);
    return switch (bound) {
        .constant => bound,
        .runtime => |e| .{ .runtime = try rebuild(context, subst, e, mask) },
    };
}

/// The rebuilt elements gather on `values` (a rebuild may itself add lists to the arena), then
/// become one list.
fn rebuild_list(context: *Context, subst: *Subst, values: List, mask: Mask) Error!List {
    assert(context.message_len <= context.message.len);
    assert(context.nodes.exprs.count <= context.nodes.exprs.items.len);
    return rebuild_run(context, subst, values, .{ .mask = mask, .keep_names = false });
}

fn rebuild_targets(context: *Context, subst: *Subst, targets: List, mask: Mask) Error!List {
    assert(targets.start + targets.len <= context.nodes.items.count);
    assert(context.message_len <= context.message.len);
    return rebuild_run(context, subst, targets, .{ .mask = mask, .keep_names = true });
}

fn rebuild_run(
    context: *Context,
    subst: *Subst,
    run: List,
    options: struct { mask: Mask, keep_names: bool },
) Error!List {
    assert(run.start + run.len <= context.nodes.items.count);
    assert(options.mask != 0);
    const first = subst.values.count;
    defer subst.values.truncate(first);
    var changed = false;
    for (0..run.len) |index| {
        const old = context.nodes.list(run)[index];
        const keep = options.keep_names and context.nodes.expr(old) == .variable;
        const new = if (keep) old else try rebuild(context, subst, old, options.mask);
        changed = changed or new != old;
        try subst.values.push(new);
    }
    if (!changed) return run;
    const result = try context.nodes.add_list(subst.values.slice(first, run.len));
    assert(result.len == run.len);
    assert(subst.values.count == first + run.len);
    return result;
}

/// `root` rebuilt with the substitutions of `mask_root`, sharing every unchanged subtree.
/// Upstream: `subst_shared`.
fn rebuild(context: *Context, subst: *Subst, root: ExprId, mask_root: Mask) Error!ExprId {
    assert(root < context.nodes.exprs.count);
    const frames_base = subst.frames.count;
    const values_base = subst.values.count;
    try subst.frames.push(.{ .id = root, .mask = mask_root, .visited = false });
    while (subst.frames.count > frames_base) {
        const frame = subst.frames.pop();
        if (!frame.visited) {
            try expand(context, subst, frame);
        } else {
            try subst.values.push(try combine(context, subst, frame));
        }
    }
    assert(subst.values.count == values_base + 1);
    const result = subst.values.pop();
    return if (result == unchanged) root else result;
}

/// Push `frame`'s children, or its value when it is a leaf.
fn expand(context: *Context, subst: *Subst, frame: ExprFrame) Error!void {
    assert(context.message_len <= context.message.len);
    const expr = context.nodes.expr(frame.id);
    var children: [3]ExprId = undefined;
    var count: u32 = 0;
    var child_mask = frame.mask;
    switch (expr) {
        .variable => |name| {
            for (subst.substitutions[0..subst.substitutions_count], 0..) |entry, index| {
                const live = frame.mask & (@as(Mask, 1) << @intCast(index)) != 0;
                if (live and entry.name == name) return subst.values.push(entry.to);
            }
            return subst.values.push(unchanged);
        },
        .add, .mul, .sub, .div, .field_div, .mod, .index, .pow => |pair| {
            children[0..2].* = .{ pair.a, pair.b };
            count = 2;
        },
        .slice => |s| {
            children = .{ s.base, s.lo, s.hi };
            count = 3;
        },
        .gen_pow, .heap_buf_dyn => |inner| {
            children[0] = inner;
            count = 1;
        },
        .call, .list_lit => return expand_list(context, subst, frame),
        .list_comp => |comp| {
            // The comprehension's variable shadows a substituted name in its body only.
            children = .{ comp.body, comp.lo, comp.hi };
            count = 3;
            child_mask = frame.mask & ~bit_of(subst, comp.variable);
        },
        .lit, .wide_lit, .gen, .gpow, .heap_buf, .stack_buf => return subst.values.push(unchanged),
    }
    try subst.frames.push(.{ .id = frame.id, .mask = frame.mask, .visited = true });
    var index = count;
    while (index > 0) {
        index -= 1;
        const mask = if (expr == .list_comp and index == 0) child_mask else frame.mask;
        try subst.frames.push(.{ .id = children[index], .mask = mask, .visited = false });
    }
    assert(count <= 3);
}

fn expand_list(context: *Context, subst: *Subst, frame: ExprFrame) Error!void {
    assert(context.message_len <= context.message.len);
    const run = switch (context.nodes.expr(frame.id)) {
        .call => |c| c.args,
        .list_lit => |l| l,
        else => unreachable,
    };
    try subst.frames.push(.{ .id = frame.id, .mask = frame.mask, .visited = true });
    var index = run.len;
    while (index > 0) {
        index -= 1;
        const child = context.nodes.list(run)[index];
        try subst.frames.push(.{ .id = child, .mask = frame.mask, .visited = false });
    }
    assert(subst.frames.count > 0);
}

/// The node rebuilt from its children's values, which sit on top of `values` in order.
fn combine(context: *Context, subst: *Subst, frame: ExprFrame) Error!u32 {
    assert(context.message_len <= context.message.len);
    assert(context.nodes.exprs.count <= context.nodes.exprs.items.len);
    const expr = context.nodes.expr(frame.id);
    const arity: u32 = switch (expr) {
        .add, .mul, .sub, .div, .field_div, .mod, .index, .pow => 2,
        .slice, .list_comp => 3,
        .gen_pow, .heap_buf_dyn => 1,
        .call => |c| c.args.len,
        .list_lit => |l| l.len,
        else => unreachable,
    };
    const first = subst.values.count - arity;
    const values = subst.values.items[first..subst.values.count];
    defer subst.values.truncate(first);
    var any = false;
    for (values) |value| any = any or value != unchanged;
    if (!any) return unchanged;
    return rebuild_node(context, expr, values);
}

fn pick(new: u32, old: ExprId) ExprId {
    const result = if (new == unchanged) old else new;
    assert(result != unchanged);
    assert(old != unchanged);
    return result;
}

fn rebuild_node(context: *Context, expr: ast.Expr, values: []const u32) Error!ExprId {
    assert(context.message_len <= context.message.len);
    const rebuilt: ast.Expr = switch (expr) {
        inline .add, .mul, .sub, .div, .field_div, .mod, .index, .pow => |pair, tag| @unionInit(
            ast.Expr,
            @tagName(tag),
            .{ .a = pick(values[0], pair.a), .b = pick(values[1], pair.b) },
        ),
        .slice => |s| .{ .slice = .{
            .base = pick(values[0], s.base),
            .lo = pick(values[1], s.lo),
            .hi = pick(values[2], s.hi),
        } },
        .list_comp => |c| .{ .list_comp = .{
            .body = pick(values[0], c.body),
            .variable = c.variable,
            .lo = pick(values[1], c.lo),
            .hi = pick(values[2], c.hi),
        } },
        .gen_pow => |inner| .{ .gen_pow = pick(values[0], inner) },
        .heap_buf_dyn => |inner| .{ .heap_buf_dyn = pick(values[0], inner) },
        .call => |c| .{
            .call = .{ .name = c.name, .args = try picked_list(context, c.args, values) },
        },
        .list_lit => |l| .{ .list_lit = try picked_list(context, l, values) },
        else => unreachable,
    };
    const result = try context.nodes.add_expr(rebuilt);
    assert(std.meta.activeTag(rebuilt) == std.meta.activeTag(expr));
    return result;
}

fn picked_list(context: *Context, old: List, values: []const u32) Error!List {
    assert(values.len == old.len);
    const start = context.nodes.items.count;
    for (values, 0..) |value, index| {
        try context.nodes.items.push(pick(value, context.nodes.list(old)[index]));
    }
    assert(context.nodes.items.count == start + old.len);
    return .{ .start = start, .len = old.len };
}
