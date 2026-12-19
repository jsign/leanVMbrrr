//! Compile-time evaluation: what an expression is worth before anything runs, in all three of its
//! readings at once (the integer an index wants, the field element a value wants, the address the
//! compiler tracks). It emits nothing. Upstream recurses; here it is a post-order walk over an
//! explicit stack, its failures (a division by zero, an index past a constant array, a `const`
//! leaf of two readings) raised in upstream's order.
//!
//! Upstream: `crates/zkdsl_compiler/src/lower/eval.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const ast = @import("ast.zig");
const fold = @import("fold.zig");
const map_file = @import("map.zig");
const scope_file = @import("scope.zig");
const lower = @import("lower.zig");
const assert = stdx.assert;
const E = field.E;
const K = field.K;
const Error = lower.Error;
const Lowerer = lower.Lowerer;
const ExprId = ast.ExprId;
const GAddr = scope_file.GAddr;

/// The readings of one expression. Upstream: `Known`.
pub const Known = struct {
    int: ?u128 = null,
    field: ?E = null,
    addr: ?GAddr = null,

    /// The integer and field readings when both exist and disagree.
    pub fn diverging_readings(known: Known) ?struct { n: u128, f: E } {
        assert(known.addr == null or known.addr.?.run == null or known.addr.?.base != null);
        const n = known.int orelse return null;
        const f = known.field orelse return null;
        if (f.equal(lower.word(n))) return null;
        assert(!f.equal(lower.word(n)));
        return .{ .n = n, .f = f };
    }
};

pub const Task = union(enum) {
    eval: ExprId,
    /// Combine the children's readings, which sit on the value stack.
    finish: ExprId,
    /// `const(e)`: its leaves checked, then its inside evaluated.
    finish_const: ExprId,
    check_leaves: ExprId,
    /// A leaf of `const(...)` was evaluated: refuse it if its readings disagree.
    check_leaf: ExprId,
};

pub const Stacks = struct {
    tasks: ast.Stack(Task),
    values: ast.Stack(Known),

    pub fn init(
        target: *Stacks,
        allocator: std.mem.Allocator,
        count_max: u32,
        exhausted: *map_file.Exhausted,
    ) error{OutOfMemory}!void {
        try target.tasks.init(
            allocator,
            .{ .count_max = count_max, .limit = "eval_stack_max", .exhausted = exhausted },
        );
        try target.values.init(
            allocator,
            .{ .count_max = count_max, .limit = "eval_stack_max", .exhausted = exhausted },
        );
        assert(target.tasks.count == 0);
        assert(target.values.count == 0);
    }
};

fn of_int(n: u128) Known {
    assert(lower.int_of(lower.word(n)).? == n);
    assert(@sizeOf(Known) >= 24);
    return .{ .int = n, .field = lower.word(n), .addr = null };
}

fn of_gpow(exp: u128) Known {
    assert(@sizeOf(Known) >= 24);
    const g = lower.gpow_e(exp);
    assert(g.c1 == 0 and g.c2 == 0);
    return .{
        .int = null,
        .field = g,
        .addr = .{ .base = null, .exp = exp, .run = null },
    };
}

/// Everything `e` is worth before anything runs. Upstream: `eval`.
pub fn eval(l: *Lowerer, root: ExprId) Error!Known {
    assert(root < l.context.nodes.exprs.count);
    const stacks = &l.eval;
    const tasks_base = stacks.tasks.count;
    const values_base = stacks.values.count;
    errdefer {
        stacks.tasks.truncate(tasks_base);
        stacks.values.truncate(values_base);
    }
    try stacks.tasks.push(.{ .eval = root });
    while (stacks.tasks.count > tasks_base) {
        switch (stacks.tasks.pop()) {
            .eval => |id| try expand(l, id),
            .finish => |id| try stacks.values.push(try finish(l, id)),
            .finish_const => {
                const inner = stacks.values.pop();
                try stacks.values.push(if (inner.int) |n| of_int(n) else .{});
            },
            .check_leaves => |id| try check_leaves(l, id),
            .check_leaf => |id| try check_leaf(l, id),
        }
    }
    assert(stacks.values.count == values_base + 1);
    return stacks.values.pop();
}

/// Push a node's readings, or the tasks that compute them.
fn expand(l: *Lowerer, id: ExprId) Error!void {
    assert(id < l.context.nodes.exprs.count);
    assert(l.code.count >= l.code_start);
    const stacks = &l.eval;
    switch (l.expr(id)) {
        .lit => |wide| {
            const n = wide.get();
            var known = of_int(n);
            if (n != 0 and std.math.isPowerOfTwo(n) and n < @as(u128, 1) << 64) {
                known.addr = .{ .base = null, .exp = @ctz(n), .run = null };
            }
            try stacks.values.push(known);
        },
        .wide_lit => |w| try stacks.values.push(.{ .int = null, .field = w, .addr = null }),
        .gen => try stacks.values.push(of_gpow(1)),
        .gpow => |wide| try stacks.values.push(of_gpow(wide.get())),
        .variable => |name| try stacks.values.push(variable(l, name)),
        .gen_pow => |inner| try push_children(l, id, &.{inner}),
        .add, .sub, .mul, .div, .mod, .pow => |pair| try push_children(l, id, &.{ pair.a, pair.b }),
        .index => |pair| {
            const arr = l.expr(pair.a);
            if (arr == .variable and l.const_arrays.contains(arr.variable)) {
                return push_children(l, id, &.{pair.b});
            }
            try stacks.values.push(.{});
        },
        .call => |call| {
            if (fold.is_const_call(l.context, id)) {
                const inner = l.list(call.args)[0];
                try stacks.tasks.push(.{ .finish_const = id });
                try stacks.tasks.push(.{ .eval = inner });
                try stacks.tasks.push(.{ .check_leaves = inner });
                return;
            }
            try stacks.values.push(if (const_len(l, id)) |n| of_int(n) else .{});
        },
        else => try stacks.values.push(.{}),
    }
}

fn push_children(l: *Lowerer, id: ExprId, children: []const ExprId) Error!void {
    assert(id < l.context.nodes.exprs.count);
    try l.eval.tasks.push(.{ .finish = id });
    var index = children.len;
    while (index > 0) {
        index -= 1;
        try l.eval.tasks.push(.{ .eval = children[index] });
    }
    assert(children.len <= 2);
}

fn variable(l: *Lowerer, name: ast.Sym) Known {
    assert(name < l.context.symbols.spans.count);
    assert(l.code.count >= l.code_start);
    const b = l.scope.bound(name) orelse return .{};
    const int = b.int;
    return switch (b.value) {
        .fconst => |c| .{ .int = int, .field = c, .addr = null },
        .gaddr => |ga| .{
            .int = int,
            .field = if (ga.base == null) lower.gpow_e(ga.exp) else null,
            .addr = ga,
        },
        .scalar => |c| .{
            .int = int,
            .field = null,
            .addr = .{ .base = c, .exp = 0, .run = null },
        },
        .stack => .{ .int = int },
    };
}

/// `len(NAME)` of a constant array. Upstream: `const_len`.
fn const_len(l: *Lowerer, id: ExprId) ?u128 {
    assert(id < l.context.nodes.exprs.count);
    assert(l.code.count >= l.code_start);
    const call = l.expr(id).call;
    if (call.name != l.context.names.len or call.args.len != 1) return null;
    const arg = l.expr(l.list(call.args)[0]);
    if (arg != .variable) return null;
    const values = l.const_arrays.get(arg.variable) orelse return null;
    return values.len;
}

/// `a * b` of addresses: exponents add, at most one side based. Upstream: `gmul`.
fn gmul(a: GAddr, b: GAddr) ?GAddr {
    assert(a.run == null or a.base != null);
    if (a.base != null and b.base != null) return null;
    const exp = std.math.add(u128, a.exp, b.exp) catch return null;
    assert(exp >= a.exp);
    return .{ .base = a.base orelse b.base, .exp = exp, .run = a.run orelse b.run };
}

/// `b^k` by square-and-multiply. Upstream: `field_pow`.
pub fn field_pow(b: E, k: u32) E {
    assert(k <= std.math.maxInt(u32));
    assert(@sizeOf(E) == 24);
    return b.power(k);
}

fn finish(l: *Lowerer, id: ExprId) Error!Known {
    assert(id < l.context.nodes.exprs.count);
    assert(l.code.count >= l.code_start);
    const stacks = &l.eval;
    const node = l.expr(id);
    switch (node) {
        .gen_pow => {
            const x = stacks.values.pop();
            const k = std.math.cast(u32, x.int orelse return .{}) orelse return .{};
            return of_gpow(k);
        },
        .index => {
            const x = stacks.values.pop();
            return const_array_element(l, id, x);
        },
        .pow => {
            const exponent = stacks.values.pop();
            const base = stacks.values.pop();
            const k: ?u32 = if (exponent.int) |n| std.math.cast(u32, n) else null;
            var result: Known = .{};
            if (base.int != null and k != null) result.int = std.math.powi(
                u128,
                base.int.?,
                k.?,
            ) catch null;
            if (base.field != null and k != null) result.field = field_pow(base.field.?, k.?);
            return result;
        },
        else => {},
    }
    const y = stacks.values.pop();
    const x = stacks.values.pop();
    if ((node == .div or node == .mod) and y.int == @as(?u128, 0)) {
        return l.fail(
            "{s}",
            .{if (node == .div) "compile-time division by zero" else "compile-time modulo by zero"},
        );
    }
    return arithmetic(node, x, y);
}

fn arithmetic(node: ast.Expr, x: Known, y: Known) Known {
    assert(node == .add or node == .sub or node == .mul or node == .div or node == .mod);
    var result: Known = .{};
    if (x.int != null and y.int != null) {
        const n = x.int.?;
        const m = y.int.?;
        result.int = switch (node) {
            .add => std.math.add(u128, n, m) catch null,
            .sub => std.math.sub(u128, n, m) catch null,
            .mul => std.math.mul(u128, n, m) catch null,
            .div => n / m,
            .mod => n % m,
            else => unreachable,
        };
    }
    if (x.field != null and y.field != null) {
        result.field = switch (node) {
            .add => x.field.?.add(y.field.?),
            .mul => x.field.?.multiply(y.field.?),
            else => null,
        };
    }
    if (node == .mul and x.addr != null and y.addr != null) result.addr = gmul(x.addr.?, y.addr.?);
    assert(result.addr == null or node == .mul);
    return result;
}

/// `NAME[i]` of a constant array at a compile-time index. Upstream: `const_array_elem`.
fn const_array_element(l: *Lowerer, id: ExprId, index: Known) Error!Known {
    assert(id < l.context.nodes.exprs.count);
    assert(l.code.count >= l.code_start);
    const pair = l.expr(id).index;
    const name = l.expr(pair.a).variable;
    const values = l.const_arrays.get(name).?;
    const i = std.math.cast(u32, index.int orelse return .{}) orelse return .{};
    if (i >= values.len) {
        return l.fail(
            "const array `{s}` index {d} out of bounds (len {d})",
            .{ l.text(name), i, values.len },
        );
    }
    const value = l.context.nodes.values.items[values.start + i];
    return .{ .int = lower.int_of(value), .field = value, .addr = null };
}

/// The leaves of a `const(...)`: an operator queues its operands, a leaf its evaluation and its
/// check. Upstream: `check_const_leaves`.
fn check_leaves(l: *Lowerer, id: ExprId) Error!void {
    assert(id < l.context.nodes.exprs.count);
    assert(l.code.count >= l.code_start);
    const stacks = &l.eval;
    switch (l.expr(id)) {
        .add, .sub, .mul, .div, .mod, .pow => |pair| {
            try stacks.tasks.push(.{ .check_leaves = pair.b });
            try stacks.tasks.push(.{ .check_leaves = pair.a });
        },
        .call => |call| if (fold.is_const_call(l.context, id)) {
            try stacks.tasks.push(.{ .check_leaves = l.list(call.args)[0] });
        } else {
            try stacks.tasks.push(.{ .check_leaf = id });
            try stacks.tasks.push(.{ .eval = id });
        },
        else => {
            try stacks.tasks.push(.{ .check_leaf = id });
            try stacks.tasks.push(.{ .eval = id });
        },
    }
}

fn check_leaf(l: *Lowerer, id: ExprId) Error!void {
    assert(id < l.context.nodes.exprs.count);
    assert(l.code.count >= l.code_start);
    const known = l.eval.values.pop();
    const diverging = known.diverging_readings() orelse return;
    return l.fail("const(...) reads its operators as integer arithmetic, but it " ++
        "cannot reinterpret " ++
        "`{s}`, which is the integer {d} and the value 0x{x}:0x{x}:0x{x}: two different " ++
        "numbers. Bind it " ++
        "in one regime and name that one", .{
        try l.debug(0, id),
        diverging.n,
        diverging.f.c2,
        diverging.f.c1,
        diverging.f.c0,
    });
}

pub fn try_field_const(l: *Lowerer, e: ExprId) Error!?E {
    assert(e < l.context.nodes.exprs.count);
    assert(l.code.count >= l.code_start);
    return (try eval(l, e)).field;
}

pub fn try_const_int(l: *Lowerer, e: ExprId) Error!?u128 {
    assert(e < l.context.nodes.exprs.count);
    assert(l.code.count >= l.code_start);
    return (try eval(l, e)).int;
}

pub fn gaddr_of(l: *Lowerer, e: ExprId) Error!?GAddr {
    assert(e < l.context.nodes.exprs.count);
    assert(l.code.count >= l.code_start);
    return (try eval(l, e)).addr;
}

/// Upstream: `try_const_index`.
pub fn try_const_index(l: *Lowerer, e: ExprId) Error!?u32 {
    assert(e < l.context.nodes.exprs.count);
    assert(l.code.count >= l.code_start);
    const n = try try_const_int(l, e) orelse return null;
    return std.math.cast(u32, n);
}

/// Upstream: `const_index`.
pub fn const_index(l: *Lowerer, idx: ExprId) Error!u32 {
    assert(idx < l.context.nodes.exprs.count);
    assert(l.code.count >= l.code_start);
    const k = try try_const_int(l, idx) orelse
        return l.fail(
            "a StackBuf index must be a compile-time integer, got `{s}`",
            .{try l.debug(0, idx)},
        );
    return std.math.cast(u32, k) orelse l.fail("stack index {d} does not fit in u32", .{k});
}

/// The exponent of `GEN ** e`. Upstream: `gpow_exp`.
pub fn gpow_exp(l: *Lowerer, e: ExprId) Error!u128 {
    assert(e < l.context.nodes.exprs.count);
    assert(l.code.count >= l.code_start);
    const k = try try_const_index(l, e) orelse
        return l.fail(
            "`GEN ** e` needs a compile-time integer exponent, got `{s}`",
            .{try l.debug(0, e)},
        );
    return k;
}

/// The operand of `a + b` that survives a compile-time zero. Upstream: `add_identity`.
pub fn add_identity(l: *Lowerer, a: ExprId, b: ExprId) Error!?ExprId {
    assert(a < l.context.nodes.exprs.count);
    assert(b < l.context.nodes.exprs.count);
    if (try try_field_const(l, a)) |v| if (v.equal(E.zero)) return b;
    if (try try_field_const(l, b)) |v| if (v.equal(E.zero)) return a;
    return null;
}

/// The operand of `a * b` that survives a compile-time one. Upstream: `mul_identity`.
pub fn mul_identity(l: *Lowerer, a: ExprId, b: ExprId) Error!?ExprId {
    assert(a < l.context.nodes.exprs.count);
    assert(b < l.context.nodes.exprs.count);
    if (try try_field_const(l, a)) |v| if (v.equal(E.one)) return b;
    if (try try_field_const(l, b)) |v| if (v.equal(E.one)) return a;
    return null;
}

/// A trivial compile-time constant. Upstream: `try_lit`.
pub fn try_lit(l: *Lowerer, e: ExprId) ?u64 {
    assert(e < l.context.nodes.exprs.count);
    assert(l.code.count >= l.code_start);
    return switch (l.expr(e)) {
        .lit => |wide| std.math.cast(u64, wide.get()),
        .variable => |name| if (l.scope.int(name)) |n| std.math.cast(u64, n) else null,
        .gpow => |wide| if (wide.get() == 0) 1 else null,
        else => null,
    };
}

/// A constant g-power small enough for a `beta` immediate. Upstream: `const_gpow`.
pub fn const_gpow(l: *Lowerer, e: ExprId) Error!?u32 {
    assert(e < l.context.nodes.exprs.count);
    assert(l.code.count >= l.code_start);
    const known = try eval(l, e);
    if (known.addr) |ga| {
        if (ga.base == null and ga.exp <= lower.fold_max) return @intCast(ga.exp);
    }
    const n = known.int orelse return null;
    if (n == 0 or !std.math.isPowerOfTwo(n) or n >= @as(u128, 1) << 64) return null;
    const j: u32 = @ctz(n);
    const f = known.field orelse return null;
    if (j <= lower.fold_max and f.equal(lower.gpow_e(j))) return j;
    return null;
}

/// The `k <= fold_max` with `g^k == c`. Upstream: `small_gpow`.
pub fn small_gpow(l: *const Lowerer, c: E) ?u128 {
    assert(l.code.count >= l.code_start);
    if (c.c1 != 0 or c.c2 != 0) return null;
    const k = l.small_gpows.get(c.c0) orelse return null;
    assert(k <= lower.fold_max);
    return k;
}
