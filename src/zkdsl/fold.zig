//! Parse-time evaluation of an expression as a compile-time INTEGER, which five syntactic
//! positions demand before lowering runs (a buffer size, a `StackBuf` parameter size, a
//! `mul_range` bound, a range-check bound, a `match` range), and the Rust `Debug` text of an
//! expression, which some of upstream's messages quote.
//!
//! Each walk is a loop over the context's explicit stack, bounded by `walk_stack_max`.
//!
//! Upstream: `crates/zkdsl_compiler/src/parser/consts.rs` (`const_int_expr`, `is_int_arith`), and
//! the `#[derive(Debug)]` of `Expr` in `ast.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const ast = @import("ast.zig");
const context_file = @import("context.zig");
const assert = stdx.assert;
const Context = context_file.Context;
const Error = context_file.Error;
const ExprId = ast.ExprId;

/// The children `const_int_expr` reads of `id`, or none for a leaf.
const Children = struct { a: ?ExprId, b: ?ExprId };

fn int_children(context: *const Context, id: ExprId) Children {
    const expr = context.nodes.expr(id);
    const result: Children = switch (expr) {
        .add, .sub, .mul, .div, .field_div, .mod, .pow => |pair| .{ .a = pair.a, .b = pair.b },
        .call => |call| if (is_const_call(context, id)) .{
            .a = context.nodes.list(call.args)[0],
            .b = null,
        } else .{ .a = null, .b = null },
        else => .{ .a = null, .b = null },
    };
    assert(result.b == null or result.a != null);
    assert(id < context.nodes.exprs.count);
    return result;
}

/// `const(e)`, the one call `const_int_expr` sees through.
pub fn is_const_call(context: *const Context, id: ExprId) bool {
    assert(id < context.nodes.exprs.count);
    const expr = context.nodes.expr(id);
    if (expr != .call) return false;
    assert(expr.call.args.len <= context.nodes.items.count);
    return expr.call.name == context.names.const_ and expr.call.args.len == 1;
}

/// The node's value from its children's (`a` then `b`), as `const_int_expr` folds it.
fn int_combine(context: *const Context, id: ExprId, a: ?u128, b: ?u128) ?u128 {
    const expr = context.nodes.expr(id);
    assert(id < context.nodes.exprs.count);
    assert(@TypeOf(a) == ?u128);
    return switch (expr) {
        .lit => |value| value.get(),
        .call => a,
        .add => std.math.add(u128, a orelse return null, b orelse return null) catch null,
        .sub => std.math.sub(u128, a orelse return null, b orelse return null) catch null,
        .mul => std.math.mul(u128, a orelse return null, b orelse return null) catch null,
        .div, .field_div => if ((b orelse return null) == 0) null else (a orelse return null) / b.?,
        .mod => if ((b orelse return null) == 0) null else (a orelse return null) % b.?,
        .pow => blk: {
            const exponent = std.math.cast(u32, b orelse return null) orelse return null;
            break :blk std.math.powi(u128, a orelse return null, exponent) catch null;
        },
        else => null,
    };
}

/// Fold a compile-time integer expression, or null. Upstream: `const_int_expr`. It is pure, so
/// the order the operands are folded in does not matter: a post-order walk.
pub fn const_int_expr(context: *Context, root: ExprId) Error!?u128 {
    const walk_base = context.walk.count;
    const values_base = context.walk_values.count;
    // An entry is a node index, its top bit set once its children are pushed.
    const visited: u32 = 1 << 31;
    try context.walk.push(root);
    while (context.walk.count > walk_base) {
        const entry = context.walk.pop();
        const id = entry & ~visited;
        const children = int_children(context, id);
        if (entry & visited == 0) {
            try context.walk.push(id | visited);
            if (children.b) |b| try context.walk.push(b);
            if (children.a) |a| try context.walk.push(a);
            continue;
        }
        const b: ?u128 = if (children.b != null) context.walk_values.pop() else null;
        const a: ?u128 = if (children.a != null) context.walk_values.pop() else null;
        try context.walk_values.push(int_combine(context, id, a, b));
    }
    assert(context.walk_values.count == values_base + 1);
    assert(context.walk.count == walk_base);
    return context.walk_values.pop();
}

/// Whether `e` is literals under integer operators only. Upstream: `is_int_arith`.
pub fn is_int_arith(context: *Context, root: ExprId) Error!bool {
    const walk_base = context.walk.count;
    defer context.walk.truncate(walk_base);
    try context.walk.push(root);
    while (context.walk.count > walk_base) {
        const id = context.walk.pop();
        switch (context.nodes.expr(id)) {
            .lit => {},
            .add, .sub, .mul, .div, .field_div, .mod, .pow => |pair| {
                try context.walk.push(pair.b);
                try context.walk.push(pair.a);
            },
            .call => |call| {
                if (!is_const_call(context, id)) return false;
                try context.walk.push(context.nodes.list(call.args)[0]);
            },
            else => return false,
        }
    }
    assert(context.walk.count == walk_base);
    assert(root < context.nodes.exprs.count);
    return true;
}

/// What the Debug walk writes next: a node, or fixed text.
const DebugItem = union(enum) { node: ExprId, text: []const u8, string: ast.Sym };

/// Upstream's `{:?}` of an `Expr`, written to `writer`.
pub fn write_debug(context: *Context, writer: *std.Io.Writer, root: ExprId) Error!void {
    var items: [debug_items_max]DebugItem = undefined;
    var count: u32 = 1;
    items[0] = .{ .node = root };
    while (count > 0) {
        count -= 1;
        switch (items[count]) {
            .text => |text| writer.writeAll(text) catch return,
            .string => |sym| write_string_debug(writer, context.text(sym)) catch return,
            .node => |id| count = try debug_expand(context, writer, &items, count, id),
        }
    }
    assert(count == 0);
    assert(root < context.nodes.exprs.count);
}

/// The most items the Debug walk holds at once: deeper text is cut short.
const debug_items_max = 4096;

/// Push `id`'s parts in reverse, so they pop in order, and write what is a leaf.
fn debug_expand(
    context: *Context,
    writer: *std.Io.Writer,
    items: *[debug_items_max]DebugItem,
    count_before: u32,
    id: ExprId,
) Error!u32 {
    assert(id < context.nodes.exprs.count);
    assert(context.message_len <= context.message.len);
    var parts: [8]DebugItem = undefined;
    var parts_count: u32 = 0;
    const expr = context.nodes.expr(id);
    const name: []const u8 = switch (expr) {
        .lit => |value| return writer_print(writer, "Lit({d})", .{value.get()}, count_before),
        .wide_lit => |w| return writer_print(
            writer,
            "WideLit(E {{ c0: {d}, c1: {d}, c2: {d} }})",
            .{ w.c0, w.c1, w.c2 },
            count_before,
        ),
        .gen => return writer_print(writer, "Gen", .{}, count_before),
        .gpow => |value| return writer_print(writer, "GPow({d})", .{value.get()}, count_before),
        .heap_buf => |n| return writer_print(writer, "HeapBuf({d})", .{n}, count_before),
        .stack_buf => |n| return writer_print(writer, "StackBuf({d})", .{n}, count_before),
        .variable => |sym| {
            writer.writeAll("Var(") catch {};
            write_string_debug(writer, context.text(sym)) catch {};
            writer.writeAll(")") catch {};
            return count_before;
        },
        .gen_pow, .heap_buf_dyn => |inner| blk: {
            parts[0] = .{ .node = inner };
            parts_count = 1;
            break :blk if (expr == .gen_pow) "GenPow(" else "HeapBufDyn(";
        },
        .pow, .add, .mul, .sub, .div, .mod, .field_div, .index => |pair| blk: {
            parts[0] = .{ .node = pair.a };
            parts[1] = .{ .text = ", " };
            parts[2] = .{ .node = pair.b };
            parts_count = 3;
            break :blk pair_name(expr);
        },
        .slice => |slice| blk: {
            parts[0..5].* = .{
                .{ .node = slice.base }, .{ .text = ", " },     .{ .node = slice.lo },
                .{ .text = ", " },       .{ .node = slice.hi },
            };
            parts_count = 5;
            break :blk "Slice(";
        },
        .list_comp => |comp| blk: {
            parts[0..7].* = .{
                .{ .node = comp.body }, .{ .text = ", " },    .{ .string = comp.variable },
                .{ .text = ", " },      .{ .node = comp.lo }, .{ .text = ", " },
                .{ .node = comp.hi },
            };
            parts_count = 7;
            break :blk "ListComp(";
        },
        .call, .list_lit => return debug_list(context, writer, items, count_before, id),
    };
    writer.writeAll(name) catch {};
    return push_reversed(items, count_before, parts[0..parts_count], ")");
}

fn pair_name(expr: ast.Expr) []const u8 {
    const result: []const u8 = switch (expr) {
        .pow => "Pow(",
        .add => "Add(",
        .mul => "Mul(",
        .sub => "Sub(",
        .div => "Div(",
        .mod => "Mod(",
        .field_div => "FieldDiv(",
        .index => "Index(",
        else => unreachable,
    };
    assert(result.len > 1);
    assert(result[result.len - 1] == '(');
    return result;
}

fn writer_print(
    writer: *std.Io.Writer,
    comptime format: []const u8,
    arguments: anytype,
    count: u32,
) u32 {
    writer.print(format, arguments) catch {};
    assert(format.len > 0);
    assert(count < debug_items_max);
    return count;
}

/// `Call("f", [a, b])` or `ListLit([a, b])`.
fn debug_list(
    context: *Context,
    writer: *std.Io.Writer,
    items: *[debug_items_max]DebugItem,
    count_before: u32,
    id: ExprId,
) Error!u32 {
    const expr = context.nodes.expr(id);
    const list = switch (expr) {
        .call => |call| blk: {
            writer.writeAll("Call(") catch {};
            write_string_debug(writer, context.text(call.name)) catch {};
            writer.writeAll(", [") catch {};
            break :blk call.args;
        },
        .list_lit => |list| blk: {
            writer.writeAll("ListLit([") catch {};
            break :blk list;
        },
        else => unreachable,
    };
    const elements = context.nodes.list(list);
    var count = count_before;
    if (debug_items_max - count < 2 * elements.len + 1) return count;
    items[count] = .{ .text = "])" };
    count += 1;
    var index = elements.len;
    while (index > 0) {
        index -= 1;
        items[count] = .{ .node = elements[index] };
        count += 1;
        if (index > 0) {
            items[count] = .{ .text = ", " };
            count += 1;
        }
    }
    assert(count <= debug_items_max);
    assert(count >= count_before + 1);
    return count;
}

fn push_reversed(
    items: *[debug_items_max]DebugItem,
    count_before: u32,
    parts: []const DebugItem,
    close: []const u8,
) u32 {
    var count = count_before;
    if (debug_items_max - count < parts.len + 1) return count;
    items[count] = .{ .text = close };
    count += 1;
    var index = parts.len;
    while (index > 0) {
        index -= 1;
        items[count] = parts[index];
        count += 1;
    }
    assert(count == count_before + parts.len + 1);
    assert(count <= debug_items_max);
    return count;
}

/// Rust's `{:?}` of a `str`: quoted, with `"`, `\` and control characters escaped.
pub fn write_string_debug(writer: *std.Io.Writer, text: []const u8) std.Io.Writer.Error!void {
    assert(writer.end <= writer.buffer.len);
    try writer.writeByte('"');
    for (text) |c| {
        switch (c) {
            '"' => try writer.writeAll("\\\""),
            '\\' => try writer.writeAll("\\\\"),
            '\n' => try writer.writeAll("\\n"),
            '\r' => try writer.writeAll("\\r"),
            '\t' => try writer.writeAll("\\t"),
            0 => try writer.writeAll("\\0"),
            1...8, 11, 12, 14...31, 127 => try writer.print("\\u{{{x}}}", .{c}),
            else => try writer.writeByte(c),
        }
    }
    try writer.writeByte('"');
    assert(text.len < 1 << 32);
}

/// The Debug text of `id`, in a buffer the caller owns, cut to its size.
pub fn debug_text(context: *Context, buffer: []u8, id: ExprId) Error![]const u8 {
    var writer: std.Io.Writer = .fixed(buffer);
    try write_debug(context, &writer, id);
    assert(writer.end <= buffer.len);
    assert(id < context.nodes.exprs.count);
    return writer.buffered();
}
