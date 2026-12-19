//! The pure walks over the AST: which names a block binds and reads, whether it returns, whether
//! two expressions are the same. Upstream recurses; each walk here is a loop over an explicit
//! stack of at most `walk_stack_max` entries. A walk that answers yes or no visits in any order;
//! the one that collects names in order (`FreeVars`) runs its tasks in upstream's order.
//!
//! Upstream: the free-variable analysis of `crates/zkdsl_compiler/src/ast.rs`, and
//! `contains_return`, `has_return`, `calls_or_allocates`, `plus_k` of `lower.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const ast = @import("ast.zig");
const fold = @import("fold.zig");
const map_file = @import("map.zig");
const context_file = @import("context.zig");
const assert = stdx.assert;
const Context = context_file.Context;
const Error = context_file.Error;
const ExprId = ast.ExprId;
const StmtId = ast.StmtId;
const Sym = ast.Sym;
const List = ast.List;

pub const Task = union(enum) {
    /// Statements `index..` of `list`, each in the set `set`.
    stmts: struct { list: List, index: u32, set: u32 },
    expr: ExprId,
    /// Drop `variable` from the names collected since `mark`: a comprehension's own.
    filter: struct { variable: Sym, mark: u32 },
    /// After an `unroll` body: unbind its counter unless the body binds it through.
    unroll_end: struct { variable: Sym, set: u32, fresh: bool, body: List },
};

/// The walks' storage.
pub const Walks = struct {
    tasks: ast.Stack(Task),
    lists: ast.Stack(List),
    pairs: ast.Stack([2]ExprId),
    /// Sets of names, keyed by the set's number and the name.
    sets: map_file.Map(u64, void),
    sets_count: u32,

    pub fn init(
        target: *Walks,
        allocator: std.mem.Allocator,
        options: struct { stack_max: u32, names_max: u32, exhausted: *ast.Exhausted },
    ) error{OutOfMemory}!void {
        assert(@intFromPtr(target) != 0);
        try target.tasks.init(allocator, .{
            .count_max = options.stack_max,
            .limit = "walk_stack_max",
            .exhausted = options.exhausted,
        });
        try target.lists.init(allocator, .{
            .count_max = options.stack_max,
            .limit = "walk_stack_max",
            .exhausted = options.exhausted,
        });
        try target.pairs.init(allocator, .{
            .count_max = options.stack_max,
            .limit = "walk_stack_max",
            .exhausted = options.exhausted,
        });
        try target.sets.init(allocator, .{
            .count_max = options.names_max,
            .limit = "walk_names_max",
            .exhausted = options.exhausted,
        });
        target.sets_count = 0;
        assert(target.tasks.count == 0);
    }

    /// A fresh, empty set.
    pub fn new_set(walks: *Walks) u32 {
        const result = walks.sets_count;
        walks.sets_count += 1;
        assert(walks.sets_count > result);
        assert(result < 1 << 31);
        return result;
    }

    fn key(set: u32, name: Sym) u64 {
        assert(set < 1 << 31);
        assert(@bitSizeOf(Sym) == 32);
        return @as(u64, set) << 32 | name;
    }

    /// Insert, and whether the name was new. Upstream: `HashSet::insert`.
    pub fn insert(walks: *Walks, set: u32, name: Sym) Error!bool {
        assert(walks.tasks.count <= walks.tasks.items.len);
        const k = key(set, name);
        if (walks.sets.contains(k)) return false;
        try walks.sets.put(k, {});
        assert(walks.sets.contains(k));
        return true;
    }

    pub fn contains(walks: *const Walks, set: u32, name: Sym) bool {
        assert(set < walks.sets_count);
        assert(walks.sets.count <= walks.sets.count_max);
        return walks.sets.contains(key(set, name));
    }

    pub fn remove(walks: *Walks, set: u32, name: Sym) void {
        _ = walks.sets.remove(key(set, name));
        assert(!walks.contains(set, name));
        assert(set < walks.sets_count);
    }

    /// Forget every set: the next analysis starts afresh.
    pub fn reset(walks: *Walks) void {
        walks.sets.clear();
        walks.sets_count = 0;
        assert(walks.sets.count == 0);
        assert(walks.tasks.count == 0);
    }
};

/// Whether the statement itself binds `name`, nested blocks aside. Upstream: `binds`.
pub fn binds(context: *const Context, kind: *const ast.StmtKind, name: Sym) bool {
    assert(context.message_len <= context.message.len);
    assert(name < context.symbols.spans.count);
    return switch (kind.*) {
        .let => |let| let.name == name,
        .let_hint_witness => |let| let.name == name,
        .let_tuple => |tuple| std.mem.indexOfScalar(
            u32,
            context.nodes.list(tuple.names),
            name,
        ) != null,
        .match_ => |m| for (context.nodes.list(m.targets)) |target| {
            const expr = context.nodes.expr(target);
            if (expr == .variable and expr.variable == name) break true;
        } else false,
        else => false,
    };
}

/// Whether `body` binds `name` where the binding may outlive the block: at its own level, or in
/// an `if` arm or an `unroll` body. Upstream: `binds_through`.
pub fn binds_through(context: *Context, walks: *Walks, body: List, name: Sym) Error!bool {
    assert(body.start + body.len <= context.nodes.items.count);
    const base = walks.lists.count;
    defer walks.lists.truncate(base);
    try walks.lists.push(body);
    while (walks.lists.count > base) {
        const list = walks.lists.pop();
        for (context.nodes.list(list)) |id| {
            const kind = &context.nodes.stmt(id).kind;
            switch (kind.*) {
                .if_ => |i| {
                    try walks.lists.push(i.then);
                    try walks.lists.push(i.els);
                },
                .unroll => |u| try walks.lists.push(u.body),
                else => if (binds(context, kind, name)) return true,
            }
        }
    }
    assert(walks.lists.count == base);
    return false;
}

/// Whether `body` rebinds `name` inside an `if` arm or an `unroll` body. Upstream:
/// `rebinds_in_block`.
pub fn rebinds_in_block(context: *Context, walks: *Walks, body: List, name: Sym) Error!bool {
    assert(body.start + body.len <= context.nodes.items.count);
    // Upstream recurses into a nested block's `rebinds_in_block` and asks `binds_through` of it:
    // the blocks to ask `binds_through` of are queued with the blocks to search.
    const base = walks.lists.count;
    defer walks.lists.truncate(base);
    try walks.lists.push(body);
    while (walks.lists.count > base) {
        const list = walks.lists.pop();
        for (context.nodes.list(list)) |id| {
            const blocks: [2]List = switch (context.nodes.stmt(id).kind) {
                .if_ => |i| .{ i.then, i.els },
                .unroll => |u| .{ u.body, List.empty },
                .for_ => |f| {
                    if (f.variable != name) try walks.lists.push(f.body);
                    continue;
                },
                else => continue,
            };
            for (blocks) |block| {
                if (block.len == 0) continue;
                if (try binds_through(context, walks, block, name)) return true;
                try walks.lists.push(block);
            }
        }
    }
    assert(walks.lists.count == base);
    return false;
}

const ReturnScope = enum { into_loops, not_into_loops };

/// Whether a `return` occurs in `stmts`, in nested `if` and `unroll` bodies, and in `mul_range`
/// bodies for `into_loops`. Upstream: `contains_return` (into loops) and `has_return`.
pub fn returns_in(context: *Context, walks: *Walks, stmts: List, scope: ReturnScope) Error!bool {
    assert(stmts.start + stmts.len <= context.nodes.items.count);
    const base = walks.lists.count;
    defer walks.lists.truncate(base);
    try walks.lists.push(stmts);
    while (walks.lists.count > base) {
        const list = walks.lists.pop();
        for (context.nodes.list(list)) |id| {
            switch (context.nodes.stmt(id).kind) {
                .return_ => return true,
                .if_ => |i| {
                    try walks.lists.push(i.then);
                    try walks.lists.push(i.els);
                },
                .unroll => |u| try walks.lists.push(u.body),
                .for_ => |f| if (scope == .into_loops) try walks.lists.push(f.body),
                else => {},
            }
        }
    }
    assert(walks.lists.count == base);
    return false;
}

/// Whether evaluating `e` calls a function or allocates. Upstream: `calls_or_allocates`.
pub fn calls_or_allocates(context: *Context, root: ExprId) Error!bool {
    assert(root < context.nodes.exprs.count);
    const base = context.walk.count;
    defer context.walk.truncate(base);
    try context.walk.push(root);
    while (context.walk.count > base) {
        const id = context.walk.pop();
        switch (context.nodes.expr(id)) {
            .call, .heap_buf, .heap_buf_dyn, .stack_buf, .list_lit, .list_comp => return true,
            .add, .mul, .sub, .div, .field_div, .mod, .index, .pow => |pair| {
                try context.walk.push(pair.a);
                try context.walk.push(pair.b);
            },
            .slice => |s| {
                try context.walk.push(s.base);
                try context.walk.push(s.lo);
                try context.walk.push(s.hi);
            },
            .gen_pow => |inner| try context.walk.push(inner),
            .lit, .wide_lit, .gen, .gpow, .variable => {},
        }
    }
    assert(context.walk.count == base);
    return false;
}

/// Structural equality: upstream's derived `PartialEq` of `Expr`.
pub fn expr_equal(context: *Context, walks: *Walks, left: ExprId, right: ExprId) Error!bool {
    assert(left < context.nodes.exprs.count);
    const base = walks.pairs.count;
    defer walks.pairs.truncate(base);
    try walks.pairs.push(.{ left, right });
    while (walks.pairs.count > base) {
        const pair = walks.pairs.pop();
        if (pair[0] == pair[1]) continue;
        const a = context.nodes.expr(pair[0]);
        const b = context.nodes.expr(pair[1]);
        if (std.meta.activeTag(a) != std.meta.activeTag(b)) return false;
        if (!try node_equal(context, walks, a, b)) return false;
    }
    assert(walks.pairs.count == base);
    return true;
}

/// Compare the nodes' own fields, and queue their children.
fn node_equal(context: *Context, walks: *Walks, a: ast.Expr, b: ast.Expr) Error!bool {
    assert(context.message_len <= context.message.len);
    assert(std.meta.activeTag(a) == std.meta.activeTag(b));
    switch (a) {
        .lit => |w| return w.get() == b.lit.get(),
        .wide_lit => |w| return w.equal(b.wide_lit),
        .gpow => |w| return w.get() == b.gpow.get(),
        .gen => return true,
        .variable => |name| return name == b.variable,
        .heap_buf => |n| return n == b.heap_buf,
        .stack_buf => |n| return n == b.stack_buf,
        .gen_pow => |inner| try walks.pairs.push(.{ inner, b.gen_pow }),
        .heap_buf_dyn => |inner| try walks.pairs.push(.{ inner, b.heap_buf_dyn }),
        inline .add, .mul, .sub, .div, .field_div, .mod, .index, .pow => |pair, tag| {
            const other = @field(b, @tagName(tag));
            try walks.pairs.push(.{ pair.a, other.a });
            try walks.pairs.push(.{ pair.b, other.b });
        },
        .slice => |s| {
            try walks.pairs.push(.{ s.base, b.slice.base });
            try walks.pairs.push(.{ s.lo, b.slice.lo });
            try walks.pairs.push(.{ s.hi, b.slice.hi });
        },
        .list_comp => |c| {
            if (c.variable != b.list_comp.variable) return false;
            try walks.pairs.push(.{ c.body, b.list_comp.body });
            try walks.pairs.push(.{ c.lo, b.list_comp.lo });
            try walks.pairs.push(.{ c.hi, b.list_comp.hi });
        },
        .call => |c| {
            if (c.name != b.call.name) return false;
            return lists_queued(context, walks, c.args, b.call.args);
        },
        .list_lit => |l| return lists_queued(context, walks, l, b.list_lit),
    }
    return true;
}

fn lists_queued(context: *Context, walks: *Walks, a: List, b: List) Error!bool {
    assert(context.message_len <= context.message.len);
    if (a.len != b.len) return false;
    for (context.nodes.list(a), context.nodes.list(b)) |x, y| try walks.pairs.push(.{ x, y });
    assert(a.len == b.len);
    return true;
}

/// The literal `k` when `hi` is syntactically `lo + k`, either operand order. Upstream: `plus_k`.
pub fn plus_k(context: *Context, walks: *Walks, lo: ExprId, hi: ExprId) Error!?u128 {
    assert(lo < context.nodes.exprs.count);
    const expr = context.nodes.expr(hi);
    if (expr != .add) return null;
    const a = context.nodes.expr(expr.add.a);
    const b = context.nodes.expr(expr.add.b);
    if (a == .lit and try expr_equal(context, walks, expr.add.b, lo)) return a.lit.get();
    if (b == .lit and try expr_equal(context, walks, expr.add.a, lo)) return b.lit.get();
    assert(expr == .add);
    return null;
}

/// Collect the variable references of `root` in source order. Upstream: `free_vars_expr`.
pub fn free_vars_expr(
    context: *Context,
    walks: *Walks,
    root: ExprId,
    refs: *ast.Stack(Sym),
) Error!void {
    assert(root < context.nodes.exprs.count);
    const base = walks.tasks.count;
    try walks.tasks.push(.{ .expr = root });
    try run_tasks(context, walks, base, .{ .refs = refs, .live = false });
    assert(walks.tasks.count == base);
}

/// Which arm of an `if` folding as written runs, when literals decide it. Upstream: `taken_arm`.
fn taken_arm(context: *Context, i: anytype) Error!?bool {
    assert(context.message_len <= context.message.len);
    assert(context.nodes.exprs.count <= context.nodes.exprs.items.len);
    const both_lit = context.nodes.expr(i.lhs) == .lit and context.nodes.expr(i.rhs) == .lit;
    if (!i.force_const and !both_lit) return null;
    const a = try fold.const_int_expr(context, i.lhs) orelse return null;
    const b = try fold.const_int_expr(context, i.rhs) orelse return null;
    return (a == b) == i.eq;
}

/// Whether literals say an `unroll` runs no copy of its body. Upstream: `empty_unroll`.
fn empty_unroll(context: *Context, lo: ExprId, hi: ExprId) Error!bool {
    const a = try fold.const_int_expr(context, lo) orelse return false;
    const b = try fold.const_int_expr(context, hi) orelse return false;
    assert(lo < context.nodes.exprs.count);
    assert(hi < context.nodes.exprs.count);
    return a >= b;
}

/// Every name `body` binds, scope ignored, into set `set`; with `live`, leaving out a block that
/// never runs. Upstream: `binds_anywhere`.
pub fn binds_anywhere(context: *Context, walks: *Walks, body: List, options: struct {
    live: bool,
    set: u32,
}) Error!void {
    assert(body.start + body.len <= context.nodes.items.count);
    assert(context.message_len <= context.message.len);
    const base = walks.lists.count;
    defer walks.lists.truncate(base);
    try walks.lists.push(body);
    while (walks.lists.count > base) {
        const list = walks.lists.pop();
        for (context.nodes.list(list)) |id| {
            try binds_anywhere_stmt(context, walks, id, options.live, options.set);
        }
    }
    assert(walks.lists.count == base);
}

fn binds_anywhere_stmt(
    context: *Context,
    walks: *Walks,
    id: StmtId,
    live: bool,
    set: u32,
) Error!void {
    assert(id < context.nodes.stmts.count);
    switch (context.nodes.stmt(id).kind) {
        .let => |let| _ = try walks.insert(set, let.name),
        .let_hint_witness => |let| _ = try walks.insert(set, let.name),
        .let_tuple => |tuple| for (context.nodes.list(tuple.names)) |name| {
            _ = try walks.insert(set, name);
        },
        .match_ => |m| for (context.nodes.list(m.targets)) |target| {
            const expr = context.nodes.expr(target);
            if (expr == .variable) _ = try walks.insert(set, expr.variable);
        },
        .if_ => |i| {
            const taken: ?bool = if (live) try taken_arm(context, i) else null;
            if (taken != false) try walks.lists.push(i.then);
            if (taken != true) try walks.lists.push(i.els);
        },
        .unroll => |u| {
            if (live and try empty_unroll(context, u.lo, u.hi)) return;
            _ = try walks.insert(set, u.variable);
            try walks.lists.push(u.body);
        },
        .for_ => |f| {
            _ = try walks.insert(set, f.variable);
            try walks.lists.push(f.body);
        },
        else => {},
    }
    assert(set < walks.sets_count);
}

/// The references of `body`'s statements, in order, into `refs`, and the names they bind into
/// set `set`. Upstream: `free_vars_stmt` over each statement of a block.
pub fn free_vars_block(context: *Context, walks: *Walks, body: List, options: struct {
    live: bool,
    set: u32,
    refs: *ast.Stack(Sym),
}) Error!void {
    assert(body.start + body.len <= context.nodes.items.count);
    assert(context.message_len <= context.message.len);
    const base = walks.tasks.count;
    try walks.tasks.push(.{ .stmts = .{ .list = body, .index = 0, .set = options.set } });
    try run_tasks(context, walks, base, .{ .refs = options.refs, .live = options.live });
    assert(walks.tasks.count == base);
    assert(options.set < walks.sets_count);
}

const RunOptions = struct { refs: *ast.Stack(Sym), live: bool };

fn run_tasks(context: *Context, walks: *Walks, base: u32, options: RunOptions) Error!void {
    assert(context.message_len <= context.message.len);
    while (walks.tasks.count > base) {
        switch (walks.tasks.pop()) {
            .expr => |id| try expand_expr(context, walks, id, options.refs),
            .filter => |f| {
                var kept = f.mark;
                for (f.mark..options.refs.count) |index| {
                    const name = options.refs.items[index];
                    if (name == f.variable) continue;
                    options.refs.items[kept] = name;
                    kept += 1;
                }
                options.refs.truncate(kept);
            },
            .unroll_end => |u| {
                if (u.fresh and !try binds_through(context, walks, u.body, u.variable)) {
                    walks.remove(u.set, u.variable);
                }
            },
            .stmts => |s| {
                if (s.index + 1 < s.list.len) {
                    try walks.tasks.push(
                        .{ .stmts = .{ .list = s.list, .index = s.index + 1, .set = s.set } },
                    );
                }
                const id = context.nodes.list(s.list)[s.index];
                try expand_stmt(context, walks, id, .{ .set = s.set, .live = options.live });
            },
        }
    }
    assert(walks.tasks.count == base);
}

fn expand_expr(context: *Context, walks: *Walks, id: ExprId, refs: *ast.Stack(Sym)) Error!void {
    assert(id < context.nodes.exprs.count);
    switch (context.nodes.expr(id)) {
        .variable => |name| try refs.push(name),
        .add, .mul, .sub, .div, .field_div, .mod, .index, .pow => |pair| try push_exprs(
            walks,
            &.{ pair.a, pair.b },
        ),
        .slice => |s| try push_exprs(walks, &.{ s.base, s.lo, s.hi }),
        .call => |c| try push_exprs(walks, context.nodes.list(c.args)),
        .list_lit => |l| try push_exprs(walks, context.nodes.list(l)),
        .list_comp => |c| {
            try walks.tasks.push(.{ .expr = c.hi });
            try walks.tasks.push(.{ .expr = c.lo });
            try walks.tasks.push(.{ .filter = .{ .variable = c.variable, .mark = refs.count } });
            try walks.tasks.push(.{ .expr = c.body });
        },
        .heap_buf_dyn, .gen_pow => |inner| try walks.tasks.push(.{ .expr = inner }),
        .lit, .wide_lit, .gen, .gpow, .heap_buf, .stack_buf => {},
    }
    assert(refs.count <= refs.items.len);
}

/// Queue `ids` to be visited in order.
fn push_exprs(walks: *Walks, ids: []const u32) Error!void {
    assert(walks.tasks.count <= walks.tasks.items.len);
    var index = ids.len;
    while (index > 0) {
        index -= 1;
        try walks.tasks.push(.{ .expr = ids[index] });
    }
    assert(ids.len < 1 << 32);
}

/// Queue a statement's walk, its parts in upstream's order. The names a statement binds do not
/// depend on the references its expressions collect, so they are bound here.
fn expand_stmt(
    context: *Context,
    walks: *Walks,
    id: StmtId,
    options: struct { set: u32, live: bool },
) Error!void {
    assert(id < context.nodes.stmts.count);
    assert(options.set < walks.sets_count);
    assert(id < context.nodes.stmts.count);
    assert(context.message_len <= context.message.len);
    const set = options.set;
    var exprs: [4]ExprId = undefined;
    var count: u32 = 0;
    switch (context.nodes.stmt(id).kind) {
        .let => |let| {
            exprs[0] = let.value;
            count = 1;
            _ = try walks.insert(set, let.name);
        },
        .let_tuple => |tuple| {
            for (context.nodes.list(tuple.names)) |name| _ = try walks.insert(set, name);
            return push_exprs(walks, context.nodes.list(tuple.args));
        },
        .assert_eq, .assert_ne => |pair| {
            exprs[0..2].* = .{ pair.a, pair.b };
            count = 2;
        },
        .assert_lt => |lt| {
            exprs[0] = lt.value;
            count = 1;
            if (lt.bound == .runtime) {
                exprs[1] = lt.bound.runtime;
                count = 2;
            }
        },
        .hint_witness => |h| {
            exprs[0] = h.dest;
            count = 1;
        },
        .let_hint_witness => |let| _ = try walks.insert(set, let.name),
        .print => |p| {
            exprs[0] = p.value;
            count = 1;
        },
        .store => |s| {
            exprs[0..3].* = .{ s.arr, s.idx, s.value };
            count = 3;
        },
        .call => |c| return push_exprs(walks, context.nodes.list(c.args)),
        .return_ => |values| return push_exprs(walks, context.nodes.list(values)),
        else => return expand_block_stmt(context, walks, id, options.set, options.live),
    }
    try push_exprs(walks, exprs[0..count]);
}

fn expand_block_stmt(
    context: *Context,
    walks: *Walks,
    id: StmtId,
    set: u32,
    live: bool,
) Error!void {
    assert(id < context.nodes.stmts.count);
    switch (context.nodes.stmt(id).kind) {
        .if_ => |i| {
            const folds = i.force_const or
                (context.nodes.expr(i.lhs) == .lit and context.nodes.expr(i.rhs) == .lit);
            // Queued last to first: the condition, then the arms.
            if (folds) {
                const taken: ?bool = if (live) try taken_arm(context, i) else null;
                if (taken != true) try push_block(walks, i.els, set);
                if (taken != false) try push_block(walks, i.then, set);
            } else {
                try push_block(walks, i.els, walks.new_set());
                try push_block(walks, i.then, walks.new_set());
            }
            try push_exprs(walks, &.{ i.lhs, i.rhs });
        },
        .match_ => |m| {
            var index = m.targets.len;
            while (index > 0) {
                index -= 1;
                const target = context.nodes.list(m.targets)[index];
                const expr = context.nodes.expr(target);
                if (expr == .variable) {
                    _ = try walks.insert(set, expr.variable);
                } else {
                    try walks.tasks.push(.{ .expr = target });
                }
            }
            try push_exprs(walks, context.nodes.list(m.arms));
            try walks.tasks.push(.{ .expr = m.x });
        },
        .call_if_ne => |c| {
            try push_exprs(walks, context.nodes.list(c.args));
            try push_exprs(walks, &.{ c.lhs, c.rhs });
        },
        .for_ => |f| {
            try push_block(walks, f.body, walks.new_set());
            if (f.hi == .runtime) try walks.tasks.push(.{ .expr = f.hi.runtime });
        },
        .unroll => |u| try expand_unroll(context, walks, u, set, live),
        else => unreachable,
    }
    assert(set < walks.sets_count);
}

fn expand_unroll(context: *Context, walks: *Walks, u: anytype, set: u32, live: bool) Error!void {
    assert(context.message_len <= context.message.len);
    assert(context.nodes.exprs.count <= context.nodes.exprs.items.len);
    if (live and try empty_unroll(context, u.lo, u.hi)) return push_exprs(walks, &.{ u.lo, u.hi });
    // The counter is bound inside the body only, so unless the body rebinds it, a read of the
    // name after the loop is the enclosing one.
    const fresh = try walks.insert(set, u.variable);
    try walks.tasks.push(
        .{ .unroll_end = .{ .variable = u.variable, .set = set, .fresh = fresh, .body = u.body } },
    );
    try push_block(walks, u.body, set);
    try push_exprs(walks, &.{ u.lo, u.hi });
}

fn push_block(walks: *Walks, list: List, set: u32) Error!void {
    if (list.len == 0) return;
    try walks.tasks.push(.{ .stmts = .{ .list = list, .index = 0, .set = set } });
    assert(set < walks.sets_count);
    assert(list.len > 0);
}
