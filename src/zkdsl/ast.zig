//! The surface AST the parser produces: expressions, statements, functions, in arenas that only
//! grow. A node is named by its index, so a substitution that leaves a subtree alone shares it,
//! as upstream's `Arc` does.
//!
//! Upstream: `crates/zkdsl_compiler/src/ast.rs` (the types; its walks are in `walks.zig`).

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const map_file = @import("map.zig");
const stack_file = @import("stack.zig");
const symbols_file = @import("symbols.zig");
const assert = stdx.assert;
const E = field.E;

pub const Sym = symbols_file.Sym;
pub const ExprId = u32;
pub const StmtId = u32;
pub const Stack = stack_file.Stack;
pub const Exhausted = map_file.Exhausted;
pub const Error = map_file.Error;

/// A run of `items`: expressions, statements or symbols.
pub const List = struct {
    start: u32 = 0,
    len: u32 = 0,

    pub const empty: List = .{};
};

/// A `u128` stored at the alignment of a `u64`, which keeps an `Expr` at 24 bytes.
pub const Wide = struct {
    low: u64,
    high: u64,

    pub fn from(value: u128) Wide {
        assert(@bitSizeOf(u128) == 128);
        const result: Wide = .{ .low = @truncate(value), .high = @truncate(value >> 64) };
        assert(result.get() == value);
        return result;
    }

    pub fn get(wide: Wide) u128 {
        assert(@sizeOf(Wide) == 16);
        assert(@alignOf(Wide) == 8);
        return @as(u128, wide.high) << 64 | wide.low;
    }
};

pub const Pair = struct { a: ExprId, b: ExprId };

/// Upstream: `Expr`. Arithmetic is the field's: `+` is XOR and `*` is `MUL`.
pub const Expr = union(enum) {
    lit: Wide,
    wide_lit: E,
    gen,
    gpow: Wide,
    gen_pow: ExprId,
    pow: Pair,
    variable: Sym,
    add: Pair,
    mul: Pair,
    sub: Pair,
    div: Pair,
    mod: Pair,
    field_div: Pair,
    call: struct { name: Sym, args: List },
    heap_buf: u32,
    heap_buf_dyn: ExprId,
    stack_buf: u32,
    index: Pair,
    slice: struct { base: ExprId, lo: ExprId, hi: ExprId },
    list_lit: List,
    list_comp: struct { body: ExprId, variable: Sym, lo: ExprId, hi: ExprId },

    pub const Tag = std.meta.Tag(Expr);
};

/// Upstream: `Shape`.
pub const Shape = union(enum) {
    scalar,
    stack_buf: u32,

    /// Upstream: `Shape::cells`.
    pub fn cells(shape: Shape) u32 {
        assert(shape == .scalar or shape == .stack_buf);
        const result: u32 = switch (shape) {
            .scalar => 1,
            .stack_buf => |n| n,
        };
        assert(shape != .scalar or result == 1);
        return result;
    }

    pub fn equal(a: Shape, b: Shape) bool {
        assert(@sizeOf(Shape) == 8);
        if (std.meta.activeTag(a) != std.meta.activeTag(b)) return false;
        assert(std.meta.activeTag(a) == std.meta.activeTag(b));
        return a == .scalar or a.stack_buf == b.stack_buf;
    }
};

/// Upstream: `Param` with its `ParamKind`: `constant` is `ParamKind::Const`.
pub const Param = struct {
    name: Sym,
    constant: bool,
    shape: Shape,
};

/// Upstream: `ForBound` and `LtBound`: a compile-time exponent or a runtime expression.
pub const Bound = union(enum) {
    constant: u64,
    runtime: ExprId,
};

/// Upstream: `StmtKind`.
pub const StmtKind = union(enum) {
    let: struct { name: Sym, value: ExprId },
    let_tuple: struct { names: List, callee: Sym, args: List },
    assert_eq: Pair,
    assert_ne: Pair,
    assert_lt: struct { value: ExprId, bound: Bound },
    call: struct { callee: Sym, args: List },
    hint_witness: struct { dest: ExprId, name: Sym },
    let_hint_witness: struct { name: Sym, stream: Sym },
    print: struct { label: Sym, value: ExprId },
    if_: struct {
        lhs: ExprId,
        rhs: ExprId,
        then: List,
        els: List,
        eq: bool,
        force_const: bool,
    },
    match_: struct { targets: List, x: ExprId, arms: List },
    store: struct { arr: ExprId, idx: ExprId, value: ExprId },
    for_: struct { variable: Sym, lo: u64, hi: Bound, body: List },
    unroll: struct { variable: Sym, lo: ExprId, hi: ExprId, body: List },
    return_: List,
    call_if_ne: struct { lhs: ExprId, rhs: ExprId, callee: Sym, args: List },

    pub const Tag = std.meta.Tag(StmtKind);
};

pub const Stmt = struct {
    line: u32,
    kind: StmtKind,
};

/// Upstream: `Func`.
pub const Func = struct {
    name: Sym,
    /// A run of `params`.
    params: List,
    /// A run of `shapes`.
    return_shapes: List,
    body: List,
    inline_: bool,
};

pub const ConstArray = struct { name: Sym, values: List };

/// The arenas every node lives in, shared by the parser and the lowering, which adds the nodes a
/// substitution makes.
pub const Nodes = struct {
    exprs: Stack(Expr),
    stmts: Stack(Stmt),
    /// The contents of every `List`: expression, statement and symbol indexes.
    items: Stack(u32),
    params: Stack(Param),
    shapes: Stack(Shape),
    /// Constant arrays' elements.
    values: Stack(E),

    pub fn expr(nodes: *const Nodes, id: ExprId) Expr {
        assert(id < nodes.exprs.count);
        assert(nodes.exprs.count <= nodes.exprs.items.len);
        return nodes.exprs.items[id];
    }

    pub fn stmt(nodes: *const Nodes, id: StmtId) *const Stmt {
        assert(id < nodes.stmts.count);
        assert(nodes.stmts.count <= nodes.stmts.items.len);
        return &nodes.stmts.items[id];
    }

    pub fn list(nodes: *const Nodes, run: List) []const u32 {
        assert(run.start <= nodes.items.count);
        assert(run.len <= nodes.items.count - run.start);
        return nodes.items.items[run.start..][0..run.len];
    }

    pub fn add_expr(nodes: *Nodes, value: Expr) Error!ExprId {
        const id = nodes.exprs.count;
        try nodes.exprs.push(value);
        assert(nodes.exprs.count == id + 1);
        assert(std.meta.activeTag(nodes.exprs.items[id]) == std.meta.activeTag(value));
        return id;
    }

    pub fn add_stmt(nodes: *Nodes, value: Stmt) Error!StmtId {
        const id = nodes.stmts.count;
        try nodes.stmts.push(value);
        assert(nodes.stmts.count == id + 1);
        assert(nodes.stmts.items[id].line == value.line);
        return id;
    }

    pub fn add_list(nodes: *Nodes, values: []const u32) Error!List {
        const start = try nodes.items.append_slice(values);
        const result: List = .{ .start = start, .len = @intCast(values.len) };
        assert(result.start + result.len == nodes.items.count);
        assert(result.len == values.len);
        return result;
    }

    pub fn lit(nodes: *Nodes, value: u128) Error!ExprId {
        const id = try nodes.add_expr(.{ .lit = .from(value) });
        assert(nodes.exprs.items[id].lit.get() == value);
        assert(id < nodes.exprs.count);
        return id;
    }

    pub fn param_list(nodes: *const Nodes, run: List) []const Param {
        assert(run.start <= nodes.params.count);
        assert(run.len <= nodes.params.count - run.start);
        return nodes.params.items[run.start..][0..run.len];
    }

    pub fn shape_list(nodes: *const Nodes, run: List) []const Shape {
        assert(run.start <= nodes.shapes.count);
        assert(run.len <= nodes.shapes.count - run.start);
        return nodes.shapes.items[run.start..][0..run.len];
    }

    pub fn value_list(nodes: *const Nodes, run: List) []const E {
        assert(run.start <= nodes.values.count);
        assert(run.len <= nodes.values.count - run.start);
        return nodes.values.items[run.start..][0..run.len];
    }

    /// Whether any parameter of `func` is `Const`. Upstream: `Func::has_const_params`.
    pub fn has_const_params(nodes: *const Nodes, func: *const Func) bool {
        assert(func.params.start <= nodes.params.count);
        for (nodes.param_list(func.params)) |param| {
            if (param.constant) return true;
        }
        assert(func.params.len <= nodes.params.count);
        return false;
    }
};

/// A whole program: its functions, `main` among them, and its constant arrays.
/// Upstream: `Ast`.
pub const Ast = struct {
    funcs: []const Func,
    const_arrays: []const ConstArray,
};
