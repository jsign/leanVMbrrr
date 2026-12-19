//! The expression parser: a line's text to an `Expr`, by upstream's rules, which split the text
//! at its loosest top-level operator and parse each side. `+` and `-` split first, then `*`,
//! `/`, `//` and `%`, then `**` at its first occurrence (so it is right-associative), then the
//! atoms. Upstream recurses into each side; here each pending side is a frame on an explicit
//! stack of at most `expr_depth_max`, and the frames run in upstream's order, so the first error
//! raised is upstream's.
//!
//! Upstream: `crates/zkdsl_compiler/src/parser/expr.rs` (`parse_expr`, `fold_ops`, `split_add`,
//! `split_mul`, `not_reserved`), and `parse_const`, `gpow_bound` of `parser/consts.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const ast = @import("ast.zig");
const text = @import("text.zig");
const fold = @import("fold.zig");
const context_file = @import("context.zig");
const assert = stdx.assert;
const Context = context_file.Context;
const Error = context_file.Error;
const ExprId = ast.ExprId;
const Sym = ast.Sym;
const E = field.E;
const K = field.K;

/// The deepest an expression nests: one frame per pending operand.
pub const expr_depth_max = 256;

pub const Span = struct { start: u32, end: u32 };

const Phase = enum {
    start,
    /// An operator tier: segment `index` is next, `acc` the fold so far.
    fold,
    power_base,
    power_exponent,
    list_comp_body,
    list_comp_lo,
    list_comp_hi,
    list_items,
    index_base,
    index_idx,
    slice_lo,
    slice_hi,
    call_args,
};

pub const Frame = struct {
    s: []const u8,
    phase: Phase = .start,
    /// The frame's segments in `Parser.spans`, and for a tier its operators in `Parser.ops`.
    spans_start: u32 = 0,
    count: u32 = 0,
    index: u32 = 0,
    ops_start: u32 = 0,
    /// The frame's finished children in `Parser.results`.
    results_start: u32 = 0,
    acc: ExprId = 0,
    second: ExprId = 0,
    name: Sym = 0,
    /// A keyword argument waiting for its value: the `__kw_` name.
    keyword: ?Sym = null,
};

/// The parser's stacks, which live in caller storage: frames, and the segments, operators and
/// finished children the frames hold.
pub const Parser = struct {
    frames: ast.Stack(Frame),
    spans: ast.Stack(Span),
    ops: ast.Stack(u8),
    results: ast.Stack(u32),
    /// The cut points of one split, before they become spans.
    points: [points_max]u32 = undefined,

    pub const points_max = 4096;

    pub fn init(
        target: *Parser,
        allocator: std.mem.Allocator,
        options: struct { spans_max: u32, exhausted: *ast.Exhausted },
    ) error{OutOfMemory}!void {
        assert(options.spans_max > 0);
        assert(expr_depth_max >= 16);
        try target.frames.init(allocator, .{
            .count_max = expr_depth_max,
            .limit = "expr_depth_max",
            .exhausted = options.exhausted,
        });
        try target.spans.init(allocator, .{
            .count_max = options.spans_max,
            .limit = "parse_spans_max",
            .exhausted = options.exhausted,
        });
        try target.ops.init(allocator, .{
            .count_max = options.spans_max,
            .limit = "parse_spans_max",
            .exhausted = options.exhausted,
        });
        try target.results.init(allocator, .{
            .count_max = options.spans_max,
            .limit = "parse_spans_max",
            .exhausted = options.exhausted,
        });
        assert(target.frames.count == 0);
        assert(target.spans.count == 0);
    }
};

/// Parse `s` to an expression. Upstream: `parse_expr`.
pub fn parse_expr(context: *Context, parser: *Parser, s: []const u8) Error!ExprId {
    const base = parser.frames.count;
    const spans_base = parser.spans.count;
    const ops_base = parser.ops.count;
    const results_base = parser.results.count;
    var result: ExprId = 0;
    // A caller may recover from the error (upstream's `parse_expr(..).is_ok_and(..)`), so the
    // stacks are left as they were found.
    errdefer {
        parser.frames.truncate(base);
        parser.spans.truncate(spans_base);
        parser.ops.truncate(ops_base);
        parser.results.truncate(results_base);
    }
    try parser.frames.push(.{ .s = text.trim(s) });
    while (parser.frames.count > base) {
        const frame = parser.frames.top();
        if (try step(context, parser, frame, result)) |done| {
            const finished = parser.frames.pop();
            parser.spans.truncate(finished.spans_start);
            parser.ops.truncate(finished.ops_start);
            parser.results.truncate(finished.results_start);
            result = done;
        }
    }
    assert(parser.frames.count == base);
    assert(result < context.nodes.exprs.count);
    return result;
}

/// Run `frame` until it finishes (its expression) or pushes a child (null). `child` is the
/// expression the last finished frame produced.
fn step(context: *Context, parser: *Parser, frame: *Frame, child: ExprId) Error!?ExprId {
    assert(frame.phase == .start or child < context.nodes.exprs.count);
    assert(frame.s.len < 1 << 32);
    return switch (frame.phase) {
        .start => start(context, parser, frame),
        .fold => fold_step(context, parser, frame, child),
        .power_base => {
            frame.acc = child;
            frame.phase = .power_exponent;
            return try push_span(parser, frame, 0);
        },
        .power_exponent => try power_finish(context, frame.acc, child),
        .list_comp_body, .list_comp_lo, .list_comp_hi => list_comp_step(
            context,
            parser,
            frame,
            child,
        ),
        .list_items => list_step(context, parser, frame, child),
        .index_base, .index_idx, .slice_lo, .slice_hi => index_step(context, parser, frame, child),
        .call_args => call_step(context, parser, frame, child),
    };
}

/// Push a child frame parsing span `index` of `frame`.
fn push_span(parser: *Parser, frame: *const Frame, index: u32) Error!?ExprId {
    assert(index < frame.count);
    const span = parser.spans.items[frame.spans_start + index];
    assert(span.start <= span.end);
    try parser.frames.push(.{
        .s = text.trim(frame.s[span.start..span.end]),
        .spans_start = parser.spans.count,
        .ops_start = parser.ops.count,
        .results_start = parser.results.count,
    });
    return null;
}

fn start(context: *Context, parser: *Parser, frame: *Frame) Error!?ExprId {
    assert(context.message_len <= context.message.len);
    assert(context.nodes.exprs.count <= context.nodes.exprs.items.len);
    frame.spans_start = parser.spans.count;
    frame.ops_start = parser.ops.count;
    frame.results_start = parser.results.count;
    // An atom in parentheses is its inside, parsed in this frame: upstream's tail call.
    for (0..frame.s.len + 1) |_| {
        const s = frame.s;
        if (try split_tier(context, parser, frame, .add)) return null;
        if (try split_tier(context, parser, frame, .mul)) return null;
        if (text.split_once_top(s, "**")) |halves| {
            try record_spans(parser, frame, &.{ halves.right, halves.left }, s);
            frame.phase = .power_base;
            return try push_span(parser, frame, 1);
        }
        if (s.len >= 2 and s[0] == '(' and s[s.len - 1] == ')') {
            frame.s = text.trim(s[1 .. s.len - 1]);
            continue;
        }
        return atom(context, parser, frame);
    }
    unreachable;
}

/// Record `parts`, each a slice of `s`, as `frame`'s spans.
fn record_spans(
    parser: *Parser,
    frame: *Frame,
    parts: []const []const u8,
    s: []const u8,
) Error!void {
    frame.spans_start = parser.spans.count;
    for (parts) |piece| {
        const offset: u32 = @intCast(piece.ptr - s.ptr);
        assert(offset + piece.len <= s.len);
        try parser.spans.push(.{ .start = offset, .end = offset + @as(u32, @intCast(piece.len)) });
    }
    frame.count = @intCast(parts.len);
    assert(parser.spans.count == frame.spans_start + parts.len);
}

const Tier = enum { add, mul };

/// Split the frame's text at the top-level operators of `tier` into segments, and start folding
/// them if there is an operator. Upstream: `split_add`/`split_mul`, then `fold_ops`'s check for
/// an empty operand.
fn split_tier(context: *Context, parser: *Parser, frame: *Frame, tier: Tier) Error!bool {
    assert(context.message_len <= context.message.len);
    const s = frame.s;
    frame.spans_start = parser.spans.count;
    frame.ops_start = parser.ops.count;
    var segment_start: u32 = 0;
    var skip_until: u32 = 0;
    var scan: text.Depth0 = .{ .s = s };
    while (scan.next()) |i| {
        if (i < skip_until) continue;
        const op: u8, const length: u32 = switch (tier) {
            .add => if (s[i] == '+' or s[i] == '-') .{ s[i], 1 } else continue,
            .mul => mul_op(s, i) orelse continue,
        };
        try parser.spans.push(.{ .start = segment_start, .end = i });
        try parser.ops.push(op);
        skip_until = i + length;
        segment_start = skip_until;
    }
    if (parser.ops.count == frame.ops_start) {
        parser.spans.truncate(frame.spans_start);
        return false;
    }
    try parser.spans.push(.{ .start = segment_start, .end = @intCast(s.len) });
    frame.count = parser.spans.count - frame.spans_start;
    assert(frame.count == parser.ops.count - frame.ops_start + 1);
    try check_operands(context, parser, frame);
    frame.phase = .fold;
    frame.index = 0;
    _ = try push_span(parser, frame, 0);
    return true;
}

/// The operator at `i` of the multiplicative tier, tagged as upstream tags it (`/` for `//`, `d`
/// for `/`), and its length; null for a byte that is none or for half of a `**`.
fn mul_op(s: []const u8, i: u32) ?struct { u8, u32 } {
    assert(s.len < 1 << 32);
    assert(i < s.len);
    const next: ?u8 = if (i + 1 < s.len) s[i + 1] else null;
    return switch (s[i]) {
        '*' => if (next == '*' or (i > 0 and s[i - 1] == '*')) null else .{ '*', 1 },
        '/' => if (next == '/') .{ '/', 2 } else .{ 'd', 1 },
        '%' => .{ '%', 1 },
        else => null,
    };
}

/// An empty operand is an operator missing a side. Upstream: the check opening `fold_ops`.
fn check_operands(context: *Context, parser: *Parser, frame: *const Frame) Error!void {
    assert(context.message_len <= context.message.len);
    for (0..frame.count) |index| {
        const span = parser.spans.items[frame.spans_start + index];
        if (text.trim(frame.s[span.start..span.end]).len != 0) continue;
        const op = parser.ops.items[frame.ops_start + (if (index == 0) 0 else index - 1)];
        const side = if (index == 0) "left" else "right";
        const shown: []const u8 = switch (op) {
            '/' => "//",
            'd' => "/",
            '+' => "+",
            '-' => "-",
            '*' => "*",
            '%' => "%",
            else => unreachable,
        };
        const hint = if (op == '-' and index == 0)
            ": there is no unary minus, and field subtraction is `+`"
        else
            "";
        return context.fail("`{s}` has no {s} operand{s}", .{ shown, side, hint });
    }
    assert(frame.count >= 2);
}

fn fold_step(context: *Context, parser: *Parser, frame: *Frame, child: ExprId) Error!?ExprId {
    assert(child < context.nodes.exprs.count);
    assert(frame.index < frame.count);
    if (frame.index == 0) {
        frame.acc = child;
    } else {
        const op = parser.ops.items[frame.ops_start + frame.index - 1];
        const pair: ast.Pair = .{ .a = frame.acc, .b = child };
        frame.acc = try context.nodes.add_expr(switch (op) {
            '+' => .{ .add = pair },
            '-' => .{ .sub = pair },
            '*' => .{ .mul = pair },
            '/' => .{ .div = pair },
            'd' => .{ .field_div = pair },
            '%' => .{ .mod = pair },
            else => unreachable,
        });
    }
    frame.index += 1;
    if (frame.index == frame.count) return frame.acc;
    return try push_span(parser, frame, frame.index);
}

/// `base ** e`: `GEN ** k` folds to `g^k` when `k` is a compile-time integer.
fn power_finish(context: *Context, base: ExprId, exponent: ExprId) Error!ExprId {
    if (context.nodes.expr(base) == .gen) {
        if (try fold.const_int_expr(context, exponent)) |k| {
            return context.nodes.add_expr(.{ .gpow = .from(k) });
        }
        return context.nodes.add_expr(.{ .gen_pow = exponent });
    }
    const result = try context.nodes.add_expr(.{ .pow = .{ .a = base, .b = exponent } });
    assert(result > base);
    assert(result > exponent);
    return result;
}

/// The atoms, in upstream's order.
fn atom(context: *Context, parser: *Parser, frame: *Frame) Error!?ExprId {
    assert(context.message_len <= context.message.len);
    assert(context.nodes.exprs.count <= context.nodes.exprs.items.len);
    const s = frame.s;
    if (std.mem.eql(u8, s, "GEN")) return try context.nodes.add_expr(.gen);
    if (text.parse_u128(s)) |n| return try context.nodes.lit(n);
    if (text.parse_word(s)) |w| return try context.nodes.add_expr(.{ .wide_lit = w });
    if (text.is_digits(s)) {
        return context.fail(
            "the integer literal `{s}` is past `2^192 - 1`, so it spells no word",
            .{s},
        );
    }
    if (s.len >= 2 and s[0] == '[' and s[s.len - 1] == ']') return list(context, parser, frame);
    if (s.len >= 1 and s[s.len - 1] == ']') {
        const open = std.mem.indexOfScalar(u8, s, '[') orelse
            return context.fail("unbalanced `]` in `{s}`", .{s});
        const inner = s[open + 1 .. s.len - 1];
        frame.index = 0;
        if (text.split_once_top(inner, ":")) |halves| {
            try record_spans(parser, frame, &.{ s[0..open], halves.left, halves.right }, s);
            frame.phase = .slice_lo;
        } else {
            try record_spans(parser, frame, &.{ s[0..open], inner }, s);
            frame.phase = .index_idx;
        }
        return try push_span(parser, frame, 0);
    }
    if (std.mem.indexOfScalar(u8, s, '(')) |open| {
        if (s[s.len - 1] == ')') return call(context, parser, frame, open);
    }
    if (s.len > 0 and text.is_word(s)) {
        try not_reserved(context, s);
        return try context.nodes.add_expr(.{ .variable = try context.intern(s) });
    }
    if (s.len == 0) return context.fail("expected an expression", .{});
    return context.fail("cannot parse expression `{s}`", .{s});
}

/// The compiler's own names begin with `__`. Upstream: `not_reserved`.
pub fn not_reserved(context: *Context, name: []const u8) Error!void {
    assert(context.message_len <= context.message.len);
    if (std.mem.startsWith(u8, name, "__")) {
        return context.fail("`{s}`: a name may not begin with `__`, which is reserved for the " ++
            "names the compiler generates", .{name});
    }
    assert(name.len == 0 or name[0] != '_' or name.len < 2 or name[1] != '_');
}

/// A binding, parameter, counter or comprehension variable name, validated.
/// Upstream: `binding_name`.
pub fn binding_name(context: *Context, raw: []const u8, what: []const u8) Error!Sym {
    assert(context.message_len <= context.message.len);
    assert(context.nodes.exprs.count <= context.nodes.exprs.items.len);
    const n = text.trim(raw);
    if (text.is_ident(n)) {
        try not_reserved(context, n);
        if (std.mem.eql(u8, n, "GEN")) {
            return context.fail(
                "`GEN` is the generator wherever it stands, so a {s} called `GEN` would " ++
                    "never be read, where Python reads it from then on. Rename it",
                .{what},
            );
        }
        return context.intern(n);
    }
    return context.fail("`{s}` is not a valid {s}: a name must be a plain identifier. " ++
        "A top-level " ++
        "constant's name is reserved, and is substituted before parsing, so a " ++
        "parameter or local " ++
        "may not reuse one.", .{ n, what });
}

fn index_step(context: *Context, parser: *Parser, frame: *Frame, child: ExprId) Error!?ExprId {
    assert(child < context.nodes.exprs.count);
    assert(context.message_len <= context.message.len);
    switch (frame.phase) {
        // Both forms start with the base; the phase names what follows it.
        .index_idx, .slice_lo => if (frame.index == 0) {
            frame.acc = child;
            frame.index = 1;
            return try push_span(parser, frame, 1);
        },
        else => {},
    }
    switch (frame.phase) {
        .index_idx => return try context.nodes.add_expr(
            .{ .index = .{ .a = frame.acc, .b = child } },
        ),
        .slice_lo => {
            frame.second = child;
            frame.phase = .slice_hi;
            return try push_span(parser, frame, 2);
        },
        .slice_hi => return try context.nodes.add_expr(.{ .slice = .{
            .base = frame.acc,
            .lo = frame.second,
            .hi = child,
        } }),
        else => unreachable,
    }
}

/// `[a, b, ...]` or `[body for var in unroll(lo, hi)]`.
fn list(context: *Context, parser: *Parser, frame: *Frame) Error!?ExprId {
    assert(context.message_len <= context.message.len);
    assert(context.nodes.exprs.count <= context.nodes.exprs.items.len);
    const s = frame.s;
    const inner = text.trim(s[1 .. s.len - 1]);
    if (inner.len == 0) return context.fail("a list literal needs at least one element", .{});
    if (text.split_once_top(inner, " for ")) |halves| {
        const in_at = std.mem.indexOf(u8, halves.right, " in ") orelse return bad_comp(context, s);
        const variable = halves.right[0..in_at];
        const range = halves.right[in_at + " in ".len ..];
        const after = text.strip_prefix(
            text.trim(range),
            "unroll(",
        ) orelse return bad_comp(context, s);
        const arguments = text.strip_suffix(after, ")") orelse return bad_comp(context, s);
        const cut = text.split_points(
            arguments,
            ',',
            &parser.points,
        ) orelse return bad_comp(context, s);
        if (cut != 1) return bad_comp(context, s);
        frame.name = binding_name(context, variable, "comprehension variable") catch |e| {
            if (e == error.Failed) return bad_comp(context, s);
            return e;
        };
        const lo = text.part(arguments, parser.points[0..1], 0);
        const hi = text.part(arguments, parser.points[0..1], 1);
        try record_spans(parser, frame, &.{ halves.left, lo, hi }, s);
        frame.phase = .list_comp_body;
        frame.index = 0;
        return try push_span(parser, frame, 0);
    }
    const cut = text.split_points(inner, ',', &parser.points) orelse
        return context.exhausted.fail("parse_points_max");
    frame.spans_start = parser.spans.count;
    for (0..cut + 1) |index| {
        const piece = text.part(inner, parser.points[0..cut], @intCast(index));
        const offset: u32 = @intCast(piece.ptr - s.ptr);
        try parser.spans.push(.{ .start = offset, .end = offset + @as(u32, @intCast(piece.len)) });
    }
    frame.count = cut + 1;
    frame.index = 0;
    frame.results_start = parser.results.count;
    frame.phase = .list_items;
    return try push_span(parser, frame, 0);
}

fn bad_comp(context: *Context, s: []const u8) Error {
    assert(s.len >= 2);
    assert(s[0] == '[');
    return context.fail(
        "a list comprehension is `[body for var in unroll(lo, hi)]`, got `{s}`",
        .{s},
    );
}

fn list_comp_step(context: *Context, parser: *Parser, frame: *Frame, child: ExprId) Error!?ExprId {
    assert(child < context.nodes.exprs.count);
    assert(context.message_len <= context.message.len);
    switch (frame.phase) {
        .list_comp_body => {
            frame.acc = child;
            frame.phase = .list_comp_lo;
            return try push_span(parser, frame, 1);
        },
        .list_comp_lo => {
            frame.second = child;
            frame.phase = .list_comp_hi;
            return try push_span(parser, frame, 2);
        },
        .list_comp_hi => return try context.nodes.add_expr(.{ .list_comp = .{
            .body = frame.acc,
            .variable = frame.name,
            .lo = frame.second,
            .hi = child,
        } }),
        else => unreachable,
    }
}

fn list_step(context: *Context, parser: *Parser, frame: *Frame, child: ExprId) Error!?ExprId {
    assert(frame.index < frame.count);
    try parser.results.push(child);
    frame.index += 1;
    if (frame.index < frame.count) return try push_span(parser, frame, frame.index);
    const elements = parser.results.slice(frame.results_start, frame.count);
    const run = try context.nodes.add_list(elements);
    assert(run.len == frame.count);
    return try context.nodes.add_expr(.{ .list_lit = run });
}

/// `name(args)`: the name's checks, then each argument in order.
fn call(context: *Context, parser: *Parser, frame: *Frame, open: u64) Error!?ExprId {
    assert(context.message_len <= context.message.len);
    assert(context.nodes.exprs.count <= context.nodes.exprs.items.len);
    const s = frame.s;
    const name = text.trim(s[0..open]);
    if (std.mem.indexOf(u8, name, "__") != null) {
        return context.fail("`{s}`: a function's name may not contain `__`, which is reserved " ++
            "for the names the compiler generates", .{name});
    }
    if (std.mem.eql(u8, name, "match")) {
        return context.fail("`match(...)` is only the whole right-hand side of an assignment, " ++
            "`r = match(...)`: bind its results, then return or store them", .{});
    }
    frame.name = try context.intern(name);
    const arguments = text.trim(s[open + 1 .. s.len - 1]);
    frame.spans_start = parser.spans.count;
    frame.results_start = parser.results.count;
    frame.index = 0;
    frame.count = 0;
    if (arguments.len > 0) {
        const cut = text.split_points(arguments, ',', &parser.points) orelse
            return context.exhausted.fail("parse_points_max");
        for (0..cut + 1) |index| {
            const piece = text.part(arguments, parser.points[0..cut], @intCast(index));
            const offset: u32 = @intCast(piece.ptr - s.ptr);
            try parser.spans.push(
                .{ .start = offset, .end = offset + @as(u32, @intCast(piece.len)) },
            );
        }
        frame.count = cut + 1;
    }
    frame.phase = .call_args;
    return call_next(context, parser, frame);
}

/// Start argument `frame.index`, or finish the call when every one is parsed.
fn call_next(context: *Context, parser: *Parser, frame: *Frame) Error!?ExprId {
    assert(context.message_len <= context.message.len);
    if (frame.index == frame.count) return try call_finish(context, parser, frame);
    const span = parser.spans.items[frame.spans_start + frame.index];
    const argument = frame.s[span.start..span.end];
    frame.keyword = null;
    if (text.split_once_top(argument, "=")) |halves| {
        const key = text.trim(halves.left);
        if (key.len == 0 or !text.is_word(key)) {
            return context.fail("invalid keyword argument `{s}`", .{key});
        }
        const trimmed_value = text.trim(halves.right);
        if (text.string_literal(trimmed_value) != null) {
            return context.fail("no keyword takes a string literal: `{s}`", .{trimmed_value});
        }
        frame.keyword = try context.symbols.intern_format("__kw_{s}", .{key});
        const offset: u32 = @intCast(halves.right.ptr - frame.s.ptr);
        try parser.frames.push(.{
            .s = trimmed_value,
            .spans_start = parser.spans.count,
            .ops_start = parser.ops.count,
            .results_start = parser.results.count,
        });
        assert(offset <= frame.s.len);
        return null;
    }
    return try push_span(parser, frame, frame.index);
}

fn call_step(context: *Context, parser: *Parser, frame: *Frame, child: ExprId) Error!?ExprId {
    assert(child < context.nodes.exprs.count);
    assert(frame.index < frame.count);
    var argument = child;
    if (frame.keyword) |keyword| {
        const run = try context.nodes.add_list(&.{child});
        argument = try context.nodes.add_expr(.{ .call = .{ .name = keyword, .args = run } });
    }
    try parser.results.push(argument);
    frame.index += 1;
    return call_next(context, parser, frame);
}

/// The call, or the allocation `HeapBuf(n)`/`StackBuf(n)` it spells.
fn call_finish(context: *Context, parser: *Parser, frame: *Frame) Error!ExprId {
    assert(context.message_len <= context.message.len);
    const arguments = parser.results.slice(frame.results_start, frame.count);
    const name = frame.name;
    if (name == context.names.heap_buf or name == context.names.stack_buf) {
        const size: ?u128 = if (arguments.len == 1) try fold.const_int_expr(
            context,
            arguments[0],
        ) else null;
        const which = context.text(name);
        if (size) |n| {
            const cells = std.math.cast(u32, n) orelse
                return context.fail("{s} size {d} does not fit in u32", .{ which, n });
            if (name == context.names.heap_buf) return try context.nodes.add_expr(.{
                .heap_buf = cells,
            });
            return try context.nodes.add_expr(.{ .stack_buf = cells });
        }
        if (name == context.names.heap_buf and arguments.len == 1) {
            return try context.nodes.add_expr(.{ .heap_buf_dyn = arguments[0] });
        }
        if (name == context.names.heap_buf) return context.fail(
            "HeapBuf(size) takes one argument",
            .{},
        );
        return context.fail("StackBuf(n) needs a parse-time integer size", .{});
    }
    const run = try context.nodes.add_list(arguments);
    assert(run.len == frame.count);
    return try context.nodes.add_expr(.{ .call = .{ .name = name, .args = run } });
}

/// A compile-time constant expression to its field element. Upstream: `parse_const`.
pub fn parse_const(context: *Context, parser: *Parser, s: []const u8) Error!E {
    assert(context.message_len <= context.message.len);
    const root = try parse_expr(context, parser, s);
    const walk_base = context.walk.count;
    defer context.walk.truncate(walk_base);
    var values: [expr_depth_max]E = undefined;
    var values_count: u32 = 0;
    const visited: u32 = 1 << 31;
    try context.walk.push(root);
    while (context.walk.count > walk_base) {
        const entry = context.walk.pop();
        const id = entry & ~visited;
        const expr = context.nodes.expr(id);
        const value: E = switch (expr) {
            .lit => |n| .{ .c0 = n.low, .c1 = n.high, .c2 = 0 },
            .wide_lit => |w| w,
            .gen => E.generator,
            .gpow => |k| E.from_k(k_pow(K.generator, k.get())),
            .add, .mul => |pair| if (entry & visited == 0) {
                try context.walk.push(id | visited);
                try context.walk.push(pair.b);
                try context.walk.push(pair.a);
                continue;
            } else blk: {
                values_count -= 2;
                const a = values[values_count];
                const b = values[values_count + 1];
                break :blk if (expr == .add) a.add(b) else a.multiply(b);
            },
            else => return not_constant(context, id),
        };
        if (values_count == values.len) return context.exhausted.fail("expr_depth_max");
        values[values_count] = value;
        values_count += 1;
    }
    assert(values_count == 1);
    return values[0];
}

fn not_constant(context: *Context, id: ExprId) Error {
    assert(id < context.nodes.exprs.count);
    var buffer: [2048]u8 = undefined;
    const shown = try fold.debug_text(context, &buffer, id);
    assert(shown.len <= buffer.len);
    return context.fail("not a constant expression: `{s}`", .{shown});
}

/// `base^exponent` in K, for an exponent of up to 128 bits. Upstream: `Base::pow`.
pub fn k_pow(base: K, exponent: u128) K {
    var result = K.one;
    var square = base;
    var remaining = exponent;
    for (0..128) |_| {
        if (remaining == 0) break;
        if (remaining & 1 == 1) result = result.multiply(square);
        square = square.square();
        remaining >>= 1;
    }
    assert(remaining == 0);
    assert(base.word != 0 or exponent == 0 or result.word == 0);
    return result;
}

/// A range bound, a compile-time power of the generator, as its exponent. Upstream: `gpow_bound`.
pub fn gpow_bound(context: *Context, id: ExprId) Error!u64 {
    assert(id < context.nodes.exprs.count);
    switch (context.nodes.expr(id)) {
        .lit => |wide| {
            const n = wide.get();
            if (n != 0 and std.math.isPowerOfTwo(n) and n < @as(u128, 1) << 64) return @ctz(n);
        },
        .gen => return 1,
        .gpow => |wide| {
            const k = wide.get();
            return std.math.cast(u64, k) orelse
                context.fail("bound exponent {d} does not fit in u64", .{k});
        },
        else => {},
    }
    var buffer: [2048]u8 = undefined;
    const shown = try fold.debug_text(context, &buffer, id);
    assert(shown.len > 0);
    return context.fail(
        "a range bound must be a power of GEN (`1`, `GEN`, or `GEN ** k`), got `{s}`",
        .{shown},
    );
}
