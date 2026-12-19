//! The parser: zkDSL source (the Python-shaped syntax of `zkDSL.md`) to an `Ast`. Placeholders
//! are substituted into the text first, the leading global constants are evaluated and
//! substituted into the function lines, then each function is parsed.
//!
//! A block's statements nest by indentation. Upstream recurses from a block to its statements
//! and from a `for` or `if` back to its body's block; here the open blocks and the statements
//! waiting for their bodies are frames on one explicit stack of at most `block_depth_max`, and
//! each error is located at the line upstream names.
//!
//! Upstream: `crates/zkdsl_compiler/src/parser.rs`, and `apply_replacements`, `eval_const_int`,
//! `f128_literal` of `parser/consts.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const ast = @import("ast.zig");
const text = @import("text.zig");
const fold = @import("fold.zig");
const walks_file = @import("walks.zig");
const subst_file = @import("subst.zig");
const parse_expr_file = @import("parse_expr.zig");
const map_file = @import("map.zig");
const context_file = @import("context.zig");
const assert = stdx.assert;
const Context = context_file.Context;
const Error = context_file.Error;
const ExprId = ast.ExprId;
const StmtId = ast.StmtId;
const Sym = ast.Sym;
const List = ast.List;
const E = field.E;
const parse_expr = parse_expr_file.parse_expr;

/// The deepest blocks nest: each level is a block and the statement that opened it.
pub const block_depth_max = 128;

/// A placeholder: an identifier replaced by `value` wherever it is a whole word outside a string
/// literal. Upstream: an entry of the `replacements` map.
pub const Replacement = struct { name: []const u8, value: []const u8 };

/// Every name the lowering resolves before it looks for a user function. Upstream: `BUILTINS`.
pub const builtins = [_][]const u8{
    "GEN",                            "log",                   "print",
    "range",                          "unroll",                "mul_range",
    "addr",                           "assert_in_k",           "assert_gpow",
    "keccak",                         "keccak_cells",          "keccak_row",
    "const",                          "hint_decompose_bits",   "hint_decompose_bits_exponent",
    "hint_decompose_digits_exponent", "hint_windows_exponent", "hint_limbs",
    "hint_log2_ceil",                 "hint_witness",          "len",
    "match",                          "HeapBuf",               "StackBuf",
};

fn is_builtin(name: []const u8) bool {
    assert(name.len < 1 << 32);
    for (builtins) |builtin| {
        if (std.mem.eql(u8, builtin, name)) return true;
    }
    assert(builtins.len == 24);
    return false;
}

/// One significant source line: its 1-based line in the original file, its indentation in
/// bytes, and its text, trimmed, comment stripped, constants substituted. Upstream: `Line`.
pub const Line = struct { source_line: u32, indent: u32, text: []const u8 };

pub const Frame = union(enum) {
    block: struct { parent: u32, indent: u32, stmts_start: u32 },
    func: struct { line: u32, name: Sym, params: List, inline_: bool, indent: u32 },
    unroll: struct { line: u32, variable: Sym, lo: ExprId, hi: ExprId },
    mul_range: struct { line: u32, variable: []const u8, lo: u64, hi: ast.Bound },
    if_: struct {
        line: u32,
        indent: u32,
        lhs: ExprId,
        rhs: ExprId,
        eq: bool,
        force_const: bool,
        then: ?List,
    },
};

/// The parser's storage.
pub const Parser = struct {
    expr: parse_expr_file.Parser,
    walks: *walks_file.Walks,
    subst: *subst_file.Subst,
    /// The substituted source and every line rewritten after it.
    bytes: ast.Stack(u8),
    lines: ast.Stack(Line),
    frames: ast.Stack(Frame),
    /// The statements of the open blocks, innermost last.
    stmts: ast.Stack(StmtId),
    funcs: ast.Stack(ast.Func),
    const_arrays: ast.Stack(ast.ConstArray),
    /// Placeholders and global constants by name: the index of their value.
    replacement_of: map_file.Map(u64, u32),
    replacement_values: ast.Stack([]const u8),
    /// The cursor: the next line to parse.
    at: u32,
    /// Scratch of one statement: cut points and names.
    points: [points_max]u32,
    names: [points_max]u32,

    pub const points_max = 4096;
};

/// Parse `source` with `replacements` substituted first. Upstream: `parse_with_replacements`.
pub fn parse(
    context: *Context,
    parser: *Parser,
    source: []const u8,
    replacements: []const Replacement,
) Error!ast.Ast {
    assert(context.message_len <= context.message.len);
    assert(context.nodes.exprs.count <= context.nodes.exprs.items.len);
    for (replacements) |replacement| {
        for (replacement.value) |c| {
            if (c == '\n' or c == '#' or c == '"') {
                return context.fail("placeholder `{s}` contains a newline, `#` or `\"`, which " ++
                    "would reshape the line", .{replacement.name});
            }
        }
    }
    parser.at = 0;
    parser.lines.truncate(0);
    parser.replacement_of.clear();
    parser.replacement_values.truncate(0);
    for (replacements) |replacement| {
        const sym = try context.intern(replacement.name);
        try parser.replacement_of.put(sym, parser.replacement_values.count);
        try parser.replacement_values.push(replacement.value);
    }
    const substituted = try apply_replacements(context, parser, source, replacements.len > 0);
    try split_lines(context, parser, substituted);
    const start = try global_constants(context, parser);
    try substitute_function_lines(context, parser, start);
    return parse_functions(context, parser, start);
}

/// Replace each maximal identifier run that is a key, outside string literals. Upstream:
/// `apply_replacements`. With no key the text is unchanged.
fn apply_replacements(
    context: *Context,
    parser: *Parser,
    source: []const u8,
    any: bool,
) Error![]const u8 {
    assert(context.message_len <= context.message.len);
    if (!any) return source;
    const first = parser.bytes.count;
    var word_start: u32 = 0;
    var in_string = false;
    for (source, 0..) |c, i| {
        if (text.is_alphanumeric(c) or c == '_') continue;
        try flush_word(context, parser, source[word_start..i], in_string);
        try parser.bytes.push(c);
        word_start = @intCast(i + 1);
        // A string literal ends with its line.
        in_string = switch (c) {
            '"' => !in_string,
            '\n' => false,
            else => in_string,
        };
    }
    try flush_word(context, parser, source[word_start..], in_string);
    assert(parser.bytes.count >= first);
    return parser.bytes.items[first..parser.bytes.count];
}

fn flush_word(context: *Context, parser: *Parser, word: []const u8, in_string: bool) Error!void {
    assert(context.message_len <= context.message.len);
    const value = if (in_string) word else lookup(context, parser, word) orelse word;
    _ = try parser.bytes.append_slice(value);
    assert(parser.bytes.count <= parser.bytes.items.len);
}

fn lookup(context: *Context, parser: *Parser, word: []const u8) ?[]const u8 {
    assert(context.message_len <= context.message.len);
    if (word.len == 0) return null;
    const sym = context.symbols.find(word) orelse return null;
    const index = parser.replacement_of.get(sym) orelse return null;
    assert(index < parser.replacement_values.count);
    return parser.replacement_values.items[index];
}

/// Upstream: the loop over `src.lines()`: blanks, comments and the `snark_lib` import skipped.
fn split_lines(context: *Context, parser: *Parser, source: []const u8) Error!void {
    assert(context.message_len <= context.message.len);
    parser.lines.truncate(0);
    var iterator = std.mem.splitScalar(u8, source, '\n');
    var line_number: u32 = 0;
    while (iterator.next()) |piece| {
        // `str::lines` drops a final empty piece and a trailing carriage return.
        if (iterator.index == null and piece.len == 0) break;
        line_number += 1;
        const raw = text.strip_suffix(piece, "\r") orelse piece;
        if (try parse_source_line(context, line_number, raw)) |line| {
            try parser.lines.push(line);
        }
    }
    assert(parser.lines.count <= line_number);
}

fn format_control_char(c: u8, buffer: *[8]u8) []const u8 {
    assert(c < 0x20 or c == 0x7F);
    return switch (c) {
        0 => "'\\0'",
        '\r' => "'\\r'",
        else => std.fmt.bufPrint(buffer, "'\\u{{{x}}}'", .{c}) catch unreachable,
    };
}

fn parse_source_line(context: *Context, line_number: u32, raw: []const u8) Error!?Line {
    if (text.ascii_control_char(raw)) |bad| {
        var buffer: [8]u8 = undefined;
        return fail_at(
            context,
            line_number,
            "control character {s}, which Python reads otherwise: a lone carriage return " ++
                "ends a line, a form feed restarts the indentation",
            .{format_control_char(bad, &buffer)},
        );
    }
    const no_comment = text.strip_comment(raw);
    if (text.python_string_mismatch(no_comment)) |what| {
        return fail_at(
            context,
            line_number,
            "{s}: write a string literal as `\"\u{2026}\"`, with no backslash, quote or prefix",
            .{what},
        );
    }
    if (text.non_ascii_code(no_comment)) |bad| {
        return fail_at(
            context,
            line_number,
            "non-ASCII `{s}` outside a comment or string literal: Python reads a name " ++
                "NFKC-normalized",
            .{bad},
        );
    }
    const trimmed = text.trim(no_comment);
    if (trimmed.len == 0) return null;
    const indent: u32 = @intCast(no_comment.len - text.trim_start(no_comment).len);
    if (std.mem.indexOfScalar(u8, no_comment[0..indent], '\t') != null) {
        return fail_at(context, line_number, "a tab in the indentation: indent with spaces", .{});
    }
    if (try skip_import_line(context, line_number, indent, trimmed)) return null;
    return .{ .source_line = line_number, .indent = indent, .text = trimmed };
}

fn skip_import_line(
    context: *Context,
    line_number: u32,
    indent: u32,
    trimmed: []const u8,
) Error!bool {
    var words = std.mem.tokenizeAny(u8, trimmed, " \t\n\r\x0B\x0C");
    const first = words.next() orelse return false;
    const is_import = std.mem.eql(u8, first, "import");
    if (!is_import and !std.mem.eql(u8, first, "from")) return false;
    const module = words.next() orelse "";
    if (!std.mem.eql(u8, module, "snark_lib")) {
        return fail_at(
            context,
            line_number,
            "file imports are not supported (only the `snark_lib` stub): `{s}`",
            .{trimmed},
        );
    }
    const documented = if (is_import) words.next() == null else blk: {
        const w1 = words.next() orelse "";
        const w2 = words.next() orelse "";
        break :blk std.mem.eql(u8, w1, "import") and std.mem.eql(u8, w2, "*") and
            words.next() == null;
    };
    if (indent != 0 or !documented) {
        return fail_at(
            context,
            line_number,
            "the `snark_lib` import must be `import snark_lib` or `from snark_lib import *`, " ++
                "unindented and alone on its line: `{s}`",
            .{trimmed},
        );
    }
    return true;
}

fn fail_at(context: *Context, line: u32, comptime format: []const u8, arguments: anytype) Error {
    assert(context.message_len <= context.message.len);
    const result = context.fail(format, arguments);
    context.locate(line);
    assert(result == error.Failed);
    return result;
}

/// Peel off the leading global constants, and return the index of the first function line.
fn global_constants(context: *Context, parser: *Parser) Error!u32 {
    assert(context.message_len <= context.message.len);
    assert(context.nodes.exprs.count <= context.nodes.exprs.items.len);
    parser.const_arrays.truncate(0);
    parser.replacement_of.clear();
    parser.replacement_values.truncate(0);
    var start: u32 = 0;
    while (start < parser.lines.count) : (start += 1) {
        const line = parser.lines.items[start];
        const is_def = text.starts_with(line.text, "def ") or text.starts_with(line.text, "@");
        if (line.indent == 0 and is_def) break;
        const at = line.source_line;
        if (line.indent != 0) return fail_at(
            context,
            at,
            "unexpected indentation at top level: `{s}`",
            .{line.text},
        );
        const halves = text.split_assign(line.text) orelse return fail_at(context, at, "top " ++
            "level: expected " ++
            "`def`, a global constant `NAME = value`, or the `snark_lib` import, got `{s}`", .{
            line.text,
        });
        const name_text = text.trim(halves.left);
        if (!text.is_ident(name_text)) {
            return fail_at(
                context,
                at,
                "global constant name must be a plain identifier: `{s}`",
                .{name_text},
            );
        }
        parse_expr_file.not_reserved(context, name_text) catch |e| {
            context.locate(at);
            return e;
        };
        try constant(context, parser, .{ .name_text = name_text, .rhs = halves.right, .line = at });
    }
    return start;
}

fn constant(context: *Context, parser: *Parser, options: struct {
    name_text: []const u8,
    rhs: []const u8,
    line: u32,
}) Error!void {
    assert(context.message_len <= context.message.len);
    assert(context.nodes.exprs.count <= context.nodes.exprs.items.len);
    const at = options.line;
    const name = try context.intern(options.name_text);
    const array_declared = for (parser.const_arrays.used()) |array| {
        if (array.name == name) break true;
    } else false;
    const declared = parser.replacement_of.contains(name) or array_declared;
    if (declared) return fail_at(
        context,
        at,
        "global constant `{s}` is declared twice",
        .{options.name_text},
    );
    if (is_builtin(options.name_text)) {
        return fail_at(context, at, "`{s}` is a builtin, so a global constant of that name " ++
            "would be " ++
            "substituted into its own call sites. Rename it", .{options.name_text});
    }
    const resolved = try apply_replacements(
        context,
        parser,
        text.trim(options.rhs),
        parser.replacement_values.count > 0,
    );
    const rhs = text.trim(resolved);
    if (rhs.len >= 2 and rhs[0] == '[' and rhs[rhs.len - 1] == ']') {
        return constant_array(
            context,
            parser,
            .{ .name = name, .inner = rhs[1 .. rhs.len - 1], .line = at },
        );
    }
    if (eval_const_int(context, parser, rhs)) |value| {
        return set_constant(context, parser, name, try print_bytes(parser, "{d}", .{value}));
    } else |e| if (e == error.LimitExceeded) return e;
    if (try is_int_arith_text(context, parser, rhs)) {
        return fail_at(context, at, "global constant `{s}`: `{s}` overflows a u128, goes " ++
            "negative or " ++
            "divides by zero", .{ options.name_text, rhs });
    }
    const value = parse_expr_file.parse_const(context, &parser.expr, rhs) catch |e| {
        if (e == error.Failed) try prefix_message(
            context,
            "global constant `{s}`: ",
            .{options.name_text},
        );
        context.locate(at);
        return e;
    };
    try set_constant(context, parser, name, try print_word(parser, value));
}

fn set_constant(context: *Context, parser: *Parser, name: Sym, value: []const u8) Error!void {
    try parser.replacement_of.put(name, parser.replacement_values.count);
    try parser.replacement_values.push(value);
    assert(parser.replacement_of.contains(name));
    assert(context.symbols.spans.count > name);
}

fn print_word(parser: *Parser, value: E) Error![]const u8 {
    assert(parser.at <= parser.lines.count);
    var buffer: [64]u8 = undefined;
    const printed = text.word_decimal(value, &buffer);
    const start = try parser.bytes.append_slice(printed);
    assert(printed.len <= buffer.len);
    return parser.bytes.items[start..][0..printed.len];
}

fn print_bytes(parser: *Parser, comptime format: []const u8, arguments: anytype) Error![]const u8 {
    assert(parser.at <= parser.lines.count);
    var buffer: [64]u8 = undefined;
    const printed = std.fmt.bufPrint(&buffer, format, arguments) catch unreachable;
    const start = try parser.bytes.append_slice(printed);
    assert(printed.len <= buffer.len);
    return parser.bytes.items[start..][0..printed.len];
}

/// Put `format` in front of the message.
fn prefix_message(context: *Context, comptime format: []const u8, arguments: anytype) Error!void {
    assert(context.message_len <= context.message.len);
    var buffer: [context_file.message_bytes_max]u8 = undefined;
    const old = context.message_text();
    @memcpy(buffer[0..old.len], old);
    var writer: std.Io.Writer = .fixed(&context.message);
    writer.print(format, arguments) catch {};
    writer.writeAll(buffer[0..old.len]) catch {};
    context.message_len = @intCast(writer.end);
    assert(context.message_len <= context_file.message_bytes_max);
}

/// A compile-time integer constant expression. Upstream: `eval_const_int`.
pub fn eval_const_int(context: *Context, parser: *Parser, s: []const u8) Error!u128 {
    assert(context.message_len <= context.message.len);
    assert(context.nodes.exprs.count <= context.nodes.exprs.items.len);
    const id = parse_expr(context, &parser.expr, s) catch |e| {
        if (e == error.LimitExceeded) return e;
        return context.fail(
            "not a compile-time integer constant expression: `{s}`",
            .{text.trim(s)},
        );
    };
    return try fold.const_int_expr(context, id) orelse
        context.fail("not a compile-time integer constant expression: `{s}`", .{text.trim(s)});
}

/// `parse_expr(s).is_ok_and(is_int_arith)`.
fn is_int_arith_text(context: *Context, parser: *Parser, s: []const u8) Error!bool {
    assert(context.message_len <= context.message.len);
    assert(context.nodes.exprs.count <= context.nodes.exprs.items.len);
    const id = parse_expr(context, &parser.expr, s) catch |e| {
        if (e == error.LimitExceeded) return e;
        return false;
    };
    return fold.is_int_arith(context, id);
}

/// A constant array `NAME = [a, b, c]`, each element an integer or a field constant.
fn constant_array(
    context: *Context,
    parser: *Parser,
    options: struct { name: Sym, inner: []const u8, line: u32 },
) Error!void {
    assert(context.message_len <= context.message.len);
    const cut = text.split_points(options.inner, ',', &parser.points) orelse
        return context.exhausted.fail("const_array_elements_max");
    const first = context.nodes.values.count;
    const name_text = context.text(options.name);
    var count: u32 = cut + 1;
    // Python accepts `[]` and one trailing comma, which leave one empty part at the end.
    if (count > 0) {
        const last = text.trim(text.part(options.inner, parser.points[0..cut], count - 1));
        if (last.len == 0) count -= 1;
    }
    for (0..count) |index| {
        const piece = text.trim(text.part(options.inner, parser.points[0..cut], @intCast(index)));
        if (piece.len == 0) {
            return fail_at(
                context,
                options.line,
                "global constant array `{s}`: an empty element, which Python reads as " ++
                    "a syntax error",
                .{name_text},
            );
        }
        const element = try array_element(context, parser, piece) orelse {
            try prefix_message(context, "global constant array `{s}`: ", .{name_text});
            context.locate(options.line);
            return error.Failed;
        };
        try context.nodes.values.push(element);
    }
    const values: List = .{ .start = first, .len = context.nodes.values.count - first };
    try parser.const_arrays.push(.{ .name = options.name, .values = values });
    assert(values.start + values.len == context.nodes.values.count);
}

/// An array element, or null with the message set.
fn array_element(context: *Context, parser: *Parser, piece: []const u8) Error!?E {
    assert(context.message_len <= context.message.len);
    assert(context.nodes.exprs.count <= context.nodes.exprs.items.len);
    if (eval_const_int(context, parser, piece)) |n| {
        return .{ .c0 = @truncate(n), .c1 = @truncate(n >> 64), .c2 = 0 };
    } else |e| if (e == error.LimitExceeded) return e;
    if (try is_int_arith_text(context, parser, piece)) {
        context.fail("`{s}` overflows a u128, goes negative or divides by zero", .{piece}) catch {};
        return null;
    }
    return parse_expr_file.parse_const(context, &parser.expr, piece) catch |e| {
        if (e == error.LimitExceeded) return e;
        return null;
    };
}

/// Substitute the constants into every function line.
fn substitute_function_lines(context: *Context, parser: *Parser, start: u32) Error!void {
    assert(context.message_len <= context.message.len);
    const any = parser.replacement_values.count > 0;
    for (parser.lines.items[start..parser.lines.count]) |*line| {
        line.text = try apply_replacements(context, parser, line.text, any);
    }
    assert(start <= parser.lines.count);
}

/// The source line the cursor is on, or the last line's. Upstream: `Parser::here`.
fn here(parser: *const Parser) u32 {
    assert(parser.at <= parser.lines.count);
    assert(parser.frames.count <= block_depth_max);
    if (parser.at < parser.lines.count) return parser.lines.items[parser.at].source_line;
    if (parser.lines.count == 0) return 0;
    return parser.lines.items[parser.lines.count - 1].source_line;
}

fn parse_functions(context: *Context, parser: *Parser, start: u32) Error!ast.Ast {
    assert(context.message_len <= context.message.len);
    assert(context.nodes.exprs.count <= context.nodes.exprs.items.len);
    parser.at = start;
    parser.funcs.truncate(0);
    for (0..parser.lines.count + 1) |_| {
        if (parser.at >= parser.lines.count) break;
        try function(context, parser);
    }
    try check_functions(context, parser);
    try infer_return_shapes(context, parser);
    return .{ .funcs = parser.funcs.used(), .const_arrays = parser.const_arrays.used() };
}

/// Two names that used to be accepted and then silently picked a winner, and builtins.
fn check_functions(context: *Context, parser: *Parser) Error!void {
    assert(context.message_len <= context.message.len);
    const funcs = parser.funcs.used();
    for (funcs, 0..) |func, index| {
        const name = context.text(func.name);
        for (funcs[0..index]) |other| {
            if (other.name == func.name) return context.fail(
                "function `{s}` is defined twice",
                .{name},
            );
        }
        if (std.mem.indexOf(u8, name, "__") != null) {
            return context.fail("function name `{s}` may not contain `__`, which is reserved " ++
                "for the " ++
                "names the compiler generates (a loop helper, a `Const` specialization)", .{name});
        }
        if (is_builtin(name)) {
            return context.fail("`{s}` is a builtin, so a function of that name could never be " ++
                "called: the builtin takes every call site. Rename it", .{name});
        }
        for (parser.const_arrays.used()) |array| {
            if (array.name == func.name) {
                return context.fail(
                    "`{s}` is a top-level constant array, so the name is reserved: rename the " ++
                        "function",
                    .{name},
                );
            }
        }
    }
    assert(funcs.len == parser.funcs.count);
}

/// One function, from its decorator or `def` line through its body.
fn function(context: *Context, parser: *Parser) Error!void {
    assert(context.message_len <= context.message.len);
    const here_line = parser.lines.items[parser.at].source_line;
    var line = parser.lines.items[parser.at];
    var inline_ = false;
    if (text.strip_prefix(line.text, "@")) |decorator| {
        if (!std.mem.eql(u8, text.trim(decorator), "inline")) {
            return fail_at(
                context,
                here_line,
                "unknown decorator `@{s}` (only `@inline`)",
                .{text.trim(decorator)},
            );
        }
        parser.at += 1;
        if (parser.at >= parser.lines.count) return fail_at(
            context,
            here_line,
            "`@inline` must precede a `def`",
            .{},
        );
        line = parser.lines.items[parser.at];
        inline_ = true;
    }
    const base = parser.frames.count;
    const at_def = here(parser);
    function_header(
        context,
        parser,
        .{ .inline_ = inline_, .indent = line.indent, .line = at_def, .text = line.text },
    ) catch |e| {
        if (e == error.Failed) context.locate(at_def);
        return e;
    };
    while (parser.frames.count > base) try step(context, parser);
    assert(parser.frames.count == base);
}

fn function_header(context: *Context, parser: *Parser, options: struct {
    inline_: bool,
    indent: u32,
    line: u32,
    text: []const u8,
}) Error!void {
    assert(context.message_len <= context.message.len);
    assert(context.nodes.exprs.count <= context.nodes.exprs.items.len);
    const line = options.text;
    const after_def = text.strip_prefix(
        line,
        "def ",
    ) orelse return context.fail("expected `def`, got `{s}`", .{line});
    const header = text.strip_suffix(
        after_def,
        ":",
    ) orelse return context.fail("function header needs `:`", .{});
    const open = std.mem.indexOfScalar(
        u8,
        header,
        '(',
    ) orelse return context.fail("function header needs `(`", .{});
    const name_text = text.trim(header[0..open]);
    const close = std.mem.lastIndexOfScalar(u8, header, ')') orelse open;
    if (close <= open) return context.fail("function header needs `)` after `(`", .{});
    if (!text.is_ident(name_text)) {
        return context.fail(
            "function name `{s}` is not a plain identifier. A top-level constant's name is " ++
                "reserved, and is substituted before parsing, so a function may not reuse one",
            .{name_text},
        );
    }
    const params = try parameters(context, parser, name_text, text.trim(header[open + 1 .. close]));
    parser.at += 1;
    try parser.frames.push(.{ .func = .{
        .line = options.line,
        .name = try context.intern(name_text),
        .params = params,
        .inline_ = options.inline_,
        .indent = options.indent,
    } });
    try open_block(context, parser, options.indent);
}

fn parameters(
    context: *Context,
    parser: *Parser,
    name: []const u8,
    params_text: []const u8,
) Error!List {
    assert(context.message_len <= context.message.len);
    assert(context.nodes.exprs.count <= context.nodes.exprs.items.len);
    const first = context.nodes.params.count;
    if (params_text.len == 0) return .{ .start = first, .len = 0 };
    var pieces = std.mem.splitScalar(u8, params_text, ',');
    while (pieces.next()) |piece| {
        if (text.trim(piece).len == 0) return context.fail(
            "`def {s}`: empty parameter (a trailing comma?)",
            .{name},
        );
        var param_name = piece;
        var param: ast.Param = .{ .name = 0, .constant = false, .shape = .scalar };
        if (std.mem.indexOfScalar(u8, piece, ':')) |colon| {
            param_name = piece[0..colon];
            const annotation = text.trim(piece[colon + 1 ..]);
            if (std.mem.eql(u8, annotation, "Const")) {
                param.constant = true;
            } else {
                param.shape = .{
                    .stack_buf = try stack_buf_param(context, parser, name, annotation),
                };
            }
        }
        param.name = try binding_name(context, param_name, "parameter name");
        try context.nodes.params.push(param);
    }
    const params = context.nodes.params.items[first..context.nodes.params.count];
    for (params, 0..) |param, index| {
        for (params[0..index]) |other| {
            if (other.name == param.name) {
                return context.fail(
                    "parameter `{s}` is declared twice",
                    .{context.text(param.name)},
                );
            }
        }
    }
    return .{ .start = first, .len = @intCast(params.len) };
}

fn stack_buf_param(
    context: *Context,
    parser: *Parser,
    name: []const u8,
    annotation: []const u8,
) Error!u32 {
    assert(context.message_len <= context.message.len);
    const after = text.strip_prefix(annotation, "StackBuf(");
    const size = if (after) |a| text.strip_suffix(a, ")") else null;
    if (size == null) {
        return context.fail("unsupported parameter annotation `{s}` (`Const`, or `StackBuf(n)` " ++
            "to pass " ++
            "a run of cells)", .{annotation});
    }
    const k = eval_const_int(context, parser, size.?) catch |e| {
        if (e == error.Failed) try prefix_message(
            context,
            "`def {s}`: StackBuf parameter size: ",
            .{name},
        );
        return e;
    };
    const cells = std.math.cast(
        u32,
        k,
    ) orelse return context.fail("`def {s}`: StackBuf({d}) is too large", .{ name, k });
    if (cells == 0) return context.fail(
        "`def {s}`: a StackBuf parameter needs at least one cell",
        .{name},
    );
    assert(cells > 0);
    return cells;
}

/// A binding or parameter name, validated. Upstream: `binding_name`.
pub const binding_name = parse_expr_file.binding_name;

/// Open a block for the statements indented strictly more than `parent`. Upstream: the start of
/// `Parser::block`.
fn open_block(context: *Context, parser: *Parser, parent: u32) Error!void {
    assert(context.message_len <= context.message.len);
    if (parser.at >= parser.lines.count or parser.lines.items[parser.at].indent <= parent) {
        return fail_at(context, here(parser), "expected an indented block", .{});
    }
    const indent = parser.lines.items[parser.at].indent;
    try parser.frames.push(
        .{ .block = .{ .parent = parent, .indent = indent, .stmts_start = parser.stmts.count } },
    );
    assert(indent > parent);
}

/// Advance the innermost frame: a block parses its next statement or closes.
fn step(context: *Context, parser: *Parser) Error!void {
    assert(context.message_len <= context.message.len);
    const frame = parser.frames.top();
    assert(frame.* == .block);
    const block = frame.block;
    if (parser.at < parser.lines.count) {
        const line = parser.lines.items[parser.at];
        if (line.indent == block.indent) return statement(context, parser, block.indent);
        if (line.indent > block.parent and line.indent > block.indent) {
            return fail_at(context, here(parser), "inconsistent indentation", .{});
        }
    }
    const stmts = parser.stmts.slice(block.stmts_start, parser.stmts.count - block.stmts_start);
    const body = try context.nodes.add_list(stmts);
    parser.stmts.truncate(block.stmts_start);
    _ = parser.frames.pop();
    try close_block(context, parser, body);
}

/// A block closed: give its statements to the frame that opened it, and keep closing while the
/// frames below finish.
fn close_block(context: *Context, parser: *Parser, body_first: List) Error!void {
    assert(context.message_len <= context.message.len);
    assert(context.nodes.exprs.count <= context.nodes.exprs.items.len);
    var body = body_first;
    for (0..block_depth_max + 1) |_| {
        const frame = parser.frames.pop();
        const finished: ?StmtId = switch (frame) {
            .func => |f| return finish_function(context, parser, f, body),
            .unroll => |u| try finish_unroll(context, parser, u, body),
            .mul_range => |m| try finish_mul_range(context, parser, m, body),
            .if_ => |i| try if_body(context, parser, i, body),
            .block => unreachable,
        };
        const id = finished orelse return;
        // A nested `if` that was an `elif` is its parent's whole `else` block.
        if (parser.frames.top().* == .if_) {
            body = try context.nodes.add_list(&.{id});
            continue;
        }
        try parser.stmts.push(id);
        return;
    }
    unreachable;
}

fn finish_function(context: *Context, parser: *Parser, f: anytype, body: List) Error!void {
    assert(body.start + body.len <= context.nodes.items.count);
    for (context.nodes.param_list(f.params)) |param| {
        if (!param.constant) continue;
        if (!try walks_file.rebinds_in_block(context, parser.walks, body, param.name)) continue;
        return fail_at(context, f.line, "`def {s}`: `{s}` is a Const parameter, substituted as " ++
            "a literal " ++
            "into the body, so it cannot be rebound inside an `if` or an `unroll`; " ++
            "bind a new name", .{
            context.text(f.name), context.text(param.name),
        });
    }
    var returns: u32 = 0;
    for (context.nodes.list(body)) |id| {
        switch (context.nodes.stmt(id).kind) {
            .return_ => |values| returns = @max(returns, values.len),
            else => {},
        }
    }
    const shapes_start = context.nodes.shapes.count;
    for (0..returns) |_| try context.nodes.shapes.push(.scalar);
    try parser.funcs.push(.{
        .name = f.name,
        .params = f.params,
        .return_shapes = .{ .start = shapes_start, .len = returns },
        .body = body,
        .inline_ = f.inline_,
    });
    assert(parser.funcs.count > 0);
}

fn finish_unroll(context: *Context, parser: *Parser, u: anytype, body: List) Error!StmtId {
    assert(body.start + body.len <= context.nodes.items.count);
    if (try walks_file.rebinds_in_block(context, parser.walks, body, u.variable)) {
        return fail_at(context, u.line, "the `unroll` counter `{s}` is substituted as a literal " ++
            "into each " ++
            "copy of the body, so it cannot be rebound inside an `if` or an `unroll`; bind a " ++
            "new name", .{
            context.text(u.variable),
        });
    }
    const id = try context.nodes.add_stmt(.{ .line = u.line, .kind = .{ .unroll = .{
        .variable = u.variable,
        .lo = u.lo,
        .hi = u.hi,
        .body = body,
    } } });
    assert(id < context.nodes.stmts.count);
    return id;
}

fn finish_mul_range(context: *Context, parser: *Parser, m: anytype, body: List) Error!StmtId {
    assert(body.start + body.len <= context.nodes.items.count);
    _ = parser;
    const variable = binding_name(context, m.variable, "loop counter") catch |e| {
        if (e == error.Failed) context.locate(m.line);
        return e;
    };
    const id = try context.nodes.add_stmt(.{ .line = m.line, .kind = .{ .for_ = .{
        .variable = variable,
        .lo = m.lo,
        .hi = m.hi,
        .body = body,
    } } });
    assert(id < context.nodes.stmts.count);
    return id;
}

/// An `if`'s block closed: its `then` (then look for an `else` or `elif`) or its `else`.
fn if_body(context: *Context, parser: *Parser, frame: anytype, body: List) Error!?StmtId {
    assert(body.start + body.len <= context.nodes.items.count);
    assert(context.message_len <= context.message.len);
    if (frame.then) |then| return try if_statement(context, frame, then, body);
    var waiting = frame;
    waiting.then = body;
    if (parser.at < parser.lines.count) {
        const line = parser.lines.items[parser.at];
        if (line.indent == frame.indent) {
            if (std.mem.eql(u8, line.text, "else:")) {
                parser.at += 1;
                try parser.frames.push(.{ .if_ = waiting });
                try open_block(context, parser, frame.indent);
                return null;
            }
            if (text.strip_prefix(line.text, "elif ")) |rest| {
                try parser.frames.push(.{ .if_ = waiting });
                const at_elif = here(parser);
                if_header(
                    context,
                    parser,
                    .{ .header = rest, .indent = frame.indent, .line = at_elif },
                ) catch |e| {
                    if (e == error.Failed) context.locate(at_elif);
                    return e;
                };
                return null;
            }
        }
    }
    return try if_statement(context, frame, body, List.empty);
}

fn if_statement(context: *Context, frame: anytype, then: List, els: List) Error!StmtId {
    const id = try context.nodes.add_stmt(.{ .line = frame.line, .kind = .{ .if_ = .{
        .lhs = frame.lhs,
        .rhs = frame.rhs,
        .then = then,
        .els = els,
        .eq = frame.eq,
        .force_const = frame.force_const,
    } } });
    assert(id < context.nodes.stmts.count);
    assert(frame.lhs < context.nodes.exprs.count);
    return id;
}

/// `if a == b:` or `if a != b:`, the `if `/`elif ` already stripped: push its frame and its
/// `then` block. Upstream: the start of `if_stmt`.
fn if_header(
    context: *Context,
    parser: *Parser,
    options: struct { header: []const u8, indent: u32, line: u32 },
) Error!void {
    assert(context.message_len <= context.message.len);
    assert(context.nodes.exprs.count <= context.nodes.exprs.items.len);
    const cond_all = text.strip_suffix(
        options.header,
        ":",
    ) orelse return context.fail("`if` needs `:`", .{});
    var cond = cond_all;
    var force_const = false;
    if (text.strip_const_wrapper(cond_all)) |inner| {
        cond = inner;
        force_const = true;
    } else if (text.top_level_cmp(cond_all) == null) {
        if (text.strip_prefix(text.trim_start(cond_all), "const")) |after| {
            if (text.starts_with(text.trim_start(after), "(")) {
                return context.fail("`const(...)` must wrap the WHOLE condition and balance its " ++
                    "brackets: " ++
                    "`if const(a == b):`", .{});
            }
        }
    }
    var eq = true;
    const halves = text.split_once_top(cond, "==") orelse blk: {
        eq = false;
        break :blk text.split_once_top(cond, "!=") orelse
            return context.fail("an `if` condition must be `a == b` or `a != b`", .{});
    };
    const lhs = try parse_expr(context, &parser.expr, halves.left);
    const rhs = try parse_expr(context, &parser.expr, halves.right);
    parser.at += 1;
    try parser.frames.push(.{ .if_ = .{
        .line = options.line,
        .indent = options.indent,
        .lhs = lhs,
        .rhs = rhs,
        .eq = eq,
        .force_const = force_const,
        .then = null,
    } });
    try open_block(context, parser, options.indent);
}

/// The statement at the cursor, in a block indented `indent`. A simple one is parsed and joins
/// the block; a `for` or `if` pushes its frame and its body's block. Upstream: `Parser::stmt`.
fn statement(context: *Context, parser: *Parser, indent: u32) Error!void {
    assert(context.message_len <= context.message.len);
    const line = parser.lines.items[parser.at];
    const statement_line = line.source_line;
    const result = statement_kind(context, parser, indent, line.text) catch |e| {
        if (e == error.Failed) context.locate(statement_line);
        return e;
    };
    const kind = result orelse return;
    const id = try context.nodes.add_stmt(.{ .line = statement_line, .kind = kind });
    try parser.stmts.push(id);
    assert(id < context.nodes.stmts.count);
}

/// A simple statement's kind, or null for a `for` or `if` that opened its body.
fn statement_kind(
    context: *Context,
    parser: *Parser,
    indent: u32,
    line: []const u8,
) Error!?ast.StmtKind {
    assert(context.message_len <= context.message.len);
    assert(context.nodes.exprs.count <= context.nodes.exprs.items.len);
    if (text.strip_prefix(line, "for ")) |rest| {
        try for_header(context, parser, indent, rest);
        return null;
    }
    if (text.strip_prefix(line, "if ")) |rest| {
        try if_header(context, parser, .{ .header = rest, .indent = indent, .line = here(parser) });
        return null;
    }
    parser.at += 1;
    if (std.mem.eql(u8, line, "return")) return .{ .return_ = List.empty };
    if (text.strip_prefix(
        line,
        "return ",
    )) |rest| return .{ .return_ = try expr_list(context, parser, rest) };
    if (text.call_inside(
        line,
        "print",
    )) |inside| return try print_statement(context, parser, inside);
    if (text.call_inside(line, "hint_witness")) |inside| {
        if (text.whole_call(line)) return try hint_witness_statement(context, parser, inside);
    }
    if (text.strip_prefix(
        line,
        "assert ",
    )) |rest| return try assert_statement(context, parser, rest);
    var expanded_line = line;
    switch (text.split_aug(line)) {
        .none => {},
        .unsupported => |message| return context.fail("{s}", .{message}),
        .augmented => |aug| {
            const start = parser.bytes.count;
            _ = try parser.bytes.append_slice(aug.left);
            _ = try parser.bytes.append_slice(" = ");
            _ = try parser.bytes.append_slice(aug.left);
            _ = try parser.bytes.append_slice(" ");
            _ = try parser.bytes.append_slice(aug.op);
            _ = try parser.bytes.append_slice(" (");
            _ = try parser.bytes.append_slice(aug.right);
            _ = try parser.bytes.append_slice(")");
            expanded_line = parser.bytes.items[start..parser.bytes.count];
        },
    }
    if (text.split_assign(expanded_line)) |halves| return try assignment(context, parser, halves);
    return try bare_statement(context, parser, expanded_line);
}

/// `split_top(s, ',')`, each part parsed, in order.
fn expr_list(context: *Context, parser: *Parser, s: []const u8) Error!List {
    assert(context.message_len <= context.message.len);
    assert(context.nodes.exprs.count <= context.nodes.exprs.items.len);
    const cut = text.split_points(
        s,
        ',',
        &parser.points,
    ) orelse return context.exhausted.fail("statement_parts_max");
    var points: [Parser.points_max]u32 = undefined;
    @memcpy(points[0..cut], parser.points[0..cut]);
    var ids: [Parser.points_max]u32 = undefined;
    for (0..cut + 1) |index| {
        ids[index] = try parse_expr(
            context,
            &parser.expr,
            text.part(s, points[0..cut], @intCast(index)),
        );
    }
    return context.nodes.add_list(ids[0 .. cut + 1]);
}

/// The parts of a `call_inside`: `split_top`, zero arguments being one empty part.
fn call_parts(
    context: *Context,
    parser: *Parser,
    inside: []const u8,
    target: [][]const u8,
) Error![]const []const u8 {
    assert(context.message_len <= context.message.len);
    const cut = text.split_points(
        inside,
        ',',
        &parser.points,
    ) orelse return context.exhausted.fail("statement_parts_max");
    if (cut + 1 > target.len) return context.exhausted.fail("statement_parts_max");
    for (0..cut + 1) |index| target[index] = text.part(
        inside,
        parser.points[0..cut],
        @intCast(index),
    );
    assert(cut + 1 <= target.len);
    return target[0 .. cut + 1];
}

fn print_statement(context: *Context, parser: *Parser, inside: []const u8) Error!ast.StmtKind {
    assert(context.message_len <= context.message.len);
    assert(context.nodes.exprs.count <= context.nodes.exprs.items.len);
    var buffer: [3][]const u8 = undefined;
    const parts = call_parts(context, parser, inside, &buffer) catch |e| {
        if (e == error.LimitExceeded) return context.fail(
            "print takes `print(expr)` or `print(\"label\", expr)`",
            .{},
        );
        return e;
    };
    var label: []const u8 = undefined;
    var value: []const u8 = undefined;
    if (parts.len == 2 and text.starts_with(text.trim(parts[0]), "\"")) {
        label = text.string_literal(parts[0]) orelse
            return context.fail("print's label is a string literal: print(\"label\", expr)", .{});
        value = text.trim(parts[1]);
    } else if (parts.len == 1) {
        label = text.trim(parts[0]);
        value = label;
    } else {
        return context.fail("print takes `print(expr)` or `print(\"label\", expr)`", .{});
    }
    return .{
        .print = .{
            .label = try context.intern(label),
            .value = try parse_expr(context, &parser.expr, value),
        },
    };
}

fn hint_witness_statement(
    context: *Context,
    parser: *Parser,
    inside: []const u8,
) Error!ast.StmtKind {
    assert(context.message_len <= context.message.len);
    assert(context.nodes.exprs.count <= context.nodes.exprs.items.len);
    var buffer: [3][]const u8 = undefined;
    const parts = call_parts(context, parser, inside, &buffer) catch &.{};
    if (parts.len != 2) return context.fail(
        "hint_witness(dest, \"name\") takes two arguments",
        .{},
    );
    const dest = try parse_expr(context, &parser.expr, parts[0]);
    const name = try stream_name(context, parts[1]);
    return .{ .hint_witness = .{ .dest = dest, .name = try context.intern(name) } };
}

/// A `hint_witness` stream name: a string literal, not empty and with no whitespace, since the
/// hints' text form (upstream's `CompiledProgram::export_hints`) separates its fields with spaces.
/// Upstream: `stream_name`.
fn stream_name(context: *Context, source: []const u8) Error![]const u8 {
    const name = text.string_literal(source) orelse
        return context.fail("a stream name is a string literal: \"name\"", .{});
    if (name.len == 0 or has_whitespace(name)) return context.fail(
        "the stream name {s} must be non-empty, with no whitespace",
        .{source},
    );
    assert(name.len <= source.len);
    return name;
}

/// Whether `bytes` hold a character Rust's `char::is_whitespace` accepts: Unicode's
/// `White_Space`. A byte that starts no UTF-8 character counts as itself.
fn has_whitespace(bytes: []const u8) bool {
    var index: u64 = 0;
    while (index < bytes.len) {
        const rest = bytes[@intCast(index)..];
        const width: u64 = std.unicode.utf8ByteSequenceLength(rest[0]) catch 1;
        const code: u21 = if (width > 1 and width <= rest.len)
            std.unicode.utf8Decode(rest[0..@intCast(width)]) catch rest[0]
        else
            rest[0];
        if (is_white_space(code)) return true;
        index += if (code == rest[0]) 1 else width;
    }
    assert(index >= bytes.len);
    return false;
}

fn is_white_space(code: u21) bool {
    return switch (code) {
        0x09...0x0d, 0x20, 0x85, 0xa0, 0x1680, 0x2000...0x200a => true,
        0x2028, 0x2029, 0x202f, 0x205f, 0x3000 => true,
        else => false,
    };
}

/// `assert a == b`, `assert a != b`, or a range check `assert log X < ...`.
fn assert_statement(context: *Context, parser: *Parser, rest: []const u8) Error!ast.StmtKind {
    assert(context.message_len <= context.message.len);
    assert(context.nodes.exprs.count <= context.nodes.exprs.items.len);
    if (text.split_once_top(rest, "==")) |halves| {
        const a = try parse_expr(context, &parser.expr, halves.left);
        return .{
            .assert_eq = .{ .a = a, .b = try parse_expr(context, &parser.expr, halves.right) },
        };
    }
    if (text.split_once_top(rest, "!=")) |halves| {
        const a = try parse_expr(context, &parser.expr, halves.left);
        return .{
            .assert_ne = .{ .a = a, .b = try parse_expr(context, &parser.expr, halves.right) },
        };
    }
    const halves = text.split_once_top(rest, "<") orelse
        return context.fail("`assert` needs `==`, `!=`, or `log _ < _`", .{});
    const x = try strip_log(context, halves.left) orelse
        return context.fail(
            "a `<` assert compares logs: `assert log X < log Y` or `assert log X < k`",
            .{},
        );
    const bound = try log_bound(context, parser, halves.right);
    return .{ .assert_lt = .{ .value = try parse_expr(context, &parser.expr, x), .bound = bound } };
}

fn log_bound(context: *Context, parser: *Parser, b: []const u8) Error!ast.Bound {
    assert(context.message_len <= context.message.len);
    if (try strip_log(context, b)) |y_text| {
        const y = try parse_expr(context, &parser.expr, y_text);
        if (parse_expr_file.gpow_bound(context, y)) |k| {
            return .{ .constant = k };
        } else |e| {
            if (e == error.LimitExceeded) return e;
            if (try fold.const_int_expr(context, y) != null) return e;
            return .{ .runtime = y };
        }
    }
    const id = try parse_expr(context, &parser.expr, b);
    const k = try fold.const_int_expr(context, id) orelse
        return context.fail("a log bound must be `log _` or a parse-time integer, got `{s}`", .{b});
    const bound = std.math.cast(
        u64,
        k,
    ) orelse return context.fail("log bound {d} does not fit in u64", .{k});
    assert(bound == k);
    return .{ .constant = bound };
}

/// Strip a leading `log` token. Upstream: `strip_log`.
fn strip_log(context: *Context, s: []const u8) Error!?[]const u8 {
    assert(context.message_len <= context.message.len);
    const after = text.strip_prefix(text.trim(s), "log") orelse return null;
    if (after.len == 0 or (after[0] != ' ' and after[0] != '(')) return null;
    const r = text.trim_start(after);
    if (r.len > 0 and r[0] == '(' and !text.whole_call(r)) {
        return context.fail("`{s}`: put the whole operand inside `log(\u{2026})`", .{text.trim(s)});
    }
    assert(r.len <= s.len);
    return r;
}

fn assignment(context: *Context, parser: *Parser, halves: text.Halves) Error!ast.StmtKind {
    assert(context.message_len <= context.message.len);
    assert(context.nodes.exprs.count <= context.nodes.exprs.items.len);
    const lhs = halves.left;
    const rhs = halves.right;
    if (text.starts_with(
        text.trim_start(rhs),
        "match(",
    )) return parse_match(context, parser, lhs, rhs);
    if (text.call_inside(text.trim(rhs), "hint_witness")) |inside| {
        if (text.whole_call(text.trim(rhs))) {
            var buffer: [2][]const u8 = undefined;
            const parts = call_parts(context, parser, inside, &buffer) catch &.{};
            if (parts.len != 1) {
                return context.fail("`x = hint_witness(\"stream\")` takes one argument; to fill " ++
                    "a run, " ++
                    "write `hint_witness(dest, \"stream\")` as a statement", .{});
            }
            const name = try binding_name(context, lhs, "binding name");
            const stream = try stream_name(context, parts[0]);
            return .{ .let_hint_witness = .{ .name = name, .stream = try context.intern(stream) } };
        }
    }
    const value = try parse_expr(context, &parser.expr, rhs);
    if (text.ends_with(text.trim_end(lhs), "]")) {
        const target = text.trim(lhs);
        const open = std.mem.indexOfScalar(
            u8,
            target,
            '[',
        ) orelse return context.fail("malformed store target", .{});
        const arr = try parse_expr(context, &parser.expr, target[0..open]);
        const idx = try parse_expr(context, &parser.expr, target[open + 1 .. target.len - 1]);
        return .{ .store = .{ .arr = arr, .idx = idx, .value = value } };
    }
    const cut = text.split_points(
        lhs,
        ',',
        &parser.points,
    ) orelse return context.exhausted.fail("statement_parts_max");
    if (cut == 0) return .{
        .let = .{ .name = try binding_name(context, lhs, "binding name"), .value = value },
    };
    const expr = context.nodes.expr(value);
    if (expr != .call) return context.fail("tuple assignment requires a call on the right", .{});
    var points: [Parser.points_max]u32 = undefined;
    @memcpy(points[0..cut], parser.points[0..cut]);
    for (0..cut + 1) |index| {
        parser.names[index] = try binding_name(
            context,
            text.part(lhs, points[0..cut], @intCast(index)),
            "binding name",
        );
    }
    const names = try context.nodes.add_list(parser.names[0 .. cut + 1]);
    return .{ .let_tuple = .{ .names = names, .callee = expr.call.name, .args = expr.call.args } };
}

/// What is neither an assignment nor a keyword: a bare call, or an error naming the mistake.
fn bare_statement(context: *Context, parser: *Parser, line: []const u8) Error!ast.StmtKind {
    assert(context.message_len <= context.message.len);
    assert(context.nodes.exprs.count <= context.nodes.exprs.items.len);
    const keywords = [_][]const u8{ "while ", "elif ", "else", "for ", "def " };
    const keyword = for (keywords) |k| {
        if (text.starts_with(line, k)) break true;
    } else false;
    if (!keyword) {
        if (text.top_level_cmp(line)) |op| {
            if (std.mem.eql(u8, op, "==") or std.mem.eql(u8, op, "!=")) {
                return context.fail(
                    "`{s}` is a comparison, not a statement: write `assert {s}`",
                    .{ line, line },
                );
            }
            return context.fail("`{s}` is a comparison, not a statement: `{s}` is not a " ++
                "predicate: order " ++
                "facts come from `assert log x < k`", .{ line, op });
        }
    }
    const id = try parse_expr(context, &parser.expr, line);
    const expr = context.nodes.expr(id);
    if (expr == .call) return .{ .call = .{ .callee = expr.call.name, .args = expr.call.args } };
    return context.fail("statement has no effect: `{s}`", .{line});
}

/// `for VAR in unroll(a, b):` or `for VAR in mul_range(start, stop):`: push its frame and its
/// body's block.
fn for_header(context: *Context, parser: *Parser, indent: u32, rest_all: []const u8) Error!void {
    assert(context.message_len <= context.message.len);
    assert(context.nodes.exprs.count <= context.nodes.exprs.items.len);
    const statement_line = parser.lines.items[parser.at].source_line;
    const rest = text.strip_suffix(
        rest_all,
        ":",
    ) orelse return context.fail("`for` needs `:`", .{});
    const in_at = std.mem.indexOf(
        u8,
        rest,
        " in ",
    ) orelse return context.fail("`for` needs `in`", .{});
    const variable = rest[0..in_at];
    const iterator = rest[in_at + " in ".len ..];
    var buffer: [3][]const u8 = undefined;
    if (text.call_inside(iterator, "unroll")) |inside| {
        const parts = call_parts(context, parser, inside, &buffer) catch &.{};
        if (parts.len != 2) return context.fail("unroll needs `a, b` (compile-time integers)", .{});
        const lo = try parse_expr(context, &parser.expr, parts[0]);
        const hi = try parse_expr(context, &parser.expr, parts[1]);
        const name = try binding_name(context, variable, "loop counter");
        parser.at += 1;
        try parser.frames.push(
            .{ .unroll = .{ .line = statement_line, .variable = name, .lo = lo, .hi = hi } },
        );
        return open_block(context, parser, indent);
    }
    const inside = text.call_inside(iterator, "mul_range") orelse
        return context.fail("`for` needs `mul_range(start, stop)` or `unroll(a, b)`", .{});
    const parts = call_parts(context, parser, inside, &buffer) catch &.{};
    if (parts.len != 2) return context.fail("mul_range needs `start, stop`", .{});
    const lo = try parse_expr_file.gpow_bound(
        context,
        try parse_expr(context, &parser.expr, parts[0]),
    );
    const hi = try mul_range_stop(context, parser, lo, parts[1]);
    parser.at += 1;
    try parser.frames.push(
        .{ .mul_range = .{ .line = statement_line, .variable = variable, .lo = lo, .hi = hi } },
    );
    return open_block(context, parser, indent);
}

/// The stop bound: a compile-time power of GEN, or a runtime g-power element.
fn mul_range_stop(
    context: *Context,
    parser: *Parser,
    lo: u64,
    stop_text: []const u8,
) Error!ast.Bound {
    assert(context.message_len <= context.message.len);
    const as_bound: ?u64 = blk: {
        const id = parse_expr(context, &parser.expr, stop_text) catch |e| {
            if (e == error.LimitExceeded) return e;
            break :blk null;
        };
        break :blk parse_expr_file.gpow_bound(context, id) catch |e| {
            if (e == error.LimitExceeded) return e;
            break :blk null;
        };
    };
    if (as_bound) |hi| {
        if (lo > hi) return context.fail(
            "mul_range: start GEN**{d} must not exceed stop GEN**{d}",
            .{ lo, hi },
        );
        return .{ .constant = hi };
    }
    const stop = try parse_expr(context, &parser.expr, stop_text);
    const expr = context.nodes.expr(stop);
    if (expr == .lit) {
        return context.fail("mul_range stop bound `{d}` is not a power of GEN, so the " ++
            "multiplicative walk " ++
            "never reaches it: write `GEN ** k`", .{expr.lit.get()});
    }
    assert(stop < context.nodes.exprs.count);
    return .{ .runtime = stop };
}

/// `names = match(log(x), range(a, b), lambda i: expr, ...)`, its arms expanded. Upstream:
/// `parse_match`.
fn parse_match(
    context: *Context,
    parser: *Parser,
    lhs: []const u8,
    rhs: []const u8,
) Error!ast.StmtKind {
    assert(context.message_len <= context.message.len);
    assert(context.nodes.exprs.count <= context.nodes.exprs.items.len);
    const targets = try match_targets(context, parser, lhs);
    const inside = text.call_inside(
        rhs,
        "match",
    ) orelse return context.fail("malformed `match(\u{2026})`", .{});
    const cut = text.split_points(
        inside,
        ',',
        &parser.points,
    ) orelse return context.exhausted.fail("statement_parts_max");
    var points: [Parser.points_max]u32 = undefined;
    @memcpy(points[0..cut], parser.points[0..cut]);
    const x_text = try strip_log(context, text.part(inside, points[0..cut], 0)) orelse
        return context.fail("`match` matches logs: `match(log(x), \u{2026})`", .{});
    const x = try parse_expr(context, &parser.expr, x_text);
    if (cut == 0 or cut % 2 != 0) {
        return context.fail(
            "match needs `range(a, b), lambda i: \u{2026}` pairs after the scrutinee",
            .{},
        );
    }
    const arms_start = parser.stmts.count;
    defer parser.stmts.truncate(arms_start);
    var pair: u32 = 0;
    while (pair < cut / 2) : (pair += 1) {
        const range_text = text.part(inside, points[0..cut], 1 + 2 * pair);
        const lambda_text = text.part(inside, points[0..cut], 2 + 2 * pair);
        try match_pair(
            context,
            parser,
            .{ .range = range_text, .lambda = lambda_text, .arms_start = arms_start },
        );
    }
    const arms = try context.nodes.add_list(
        parser.stmts.slice(arms_start, parser.stmts.count - arms_start),
    );
    return .{ .match_ = .{ .targets = targets, .x = x, .arms = arms } };
}

fn match_targets(context: *Context, parser: *Parser, lhs: []const u8) Error!List {
    assert(context.message_len <= context.message.len);
    assert(context.nodes.exprs.count <= context.nodes.exprs.items.len);
    const cut = text.split_points(
        lhs,
        ',',
        &parser.points,
    ) orelse return context.exhausted.fail("statement_parts_max");
    var points: [Parser.points_max]u32 = undefined;
    @memcpy(points[0..cut], parser.points[0..cut]);
    var ids: [Parser.points_max]u32 = undefined;
    for (0..cut + 1) |index| {
        const id = try parse_expr(
            context,
            &parser.expr,
            text.part(lhs, points[0..cut], @intCast(index)),
        );
        const tag = std.meta.activeTag(context.nodes.expr(id));
        if (tag != .variable and tag != .index) {
            var buffer: [2048]u8 = undefined;
            const shown = try fold.debug_text(context, &buffer, id);
            return context.fail(
                "a `match` target must be a name or a StackBuf element, got `{s}`",
                .{shown},
            );
        }
        ids[index] = id;
    }
    return context.nodes.add_list(ids[0 .. cut + 1]);
}

/// One `range(a, b), lambda i: body` pair: arm `j` for each `j` of the range, the body with the
/// parameter replaced by the literal `j`.
fn match_pair(context: *Context, parser: *Parser, options: struct {
    range: []const u8,
    lambda: []const u8,
    arms_start: u32,
}) Error!void {
    assert(context.message_len <= context.message.len);
    assert(context.nodes.exprs.count <= context.nodes.exprs.items.len);
    const range = try parse_expr(context, &parser.expr, options.range);
    const bounds = try match_range(context, range);
    const arms_count = parser.stmts.count - options.arms_start;
    if (bounds[0] != arms_count) {
        return context.fail("match ranges must be contiguous from 0: expected a range starting " ++
            "at {d}, " ++
            "got {d}", .{ arms_count, bounds[0] });
    }
    if (bounds[1] > match_arms_max) {
        return context.fail(
            "a match has at most {d} arms, got a range up to {d}",
            .{ match_arms_max, bounds[1] },
        );
    }
    const lambda = text.strip_prefix(text.trim(options.lambda), "lambda ") orelse
        return context.fail("expected `lambda i: \u{2026}` after each range", .{});
    const halves = text.split_once_top(
        lambda,
        ":",
    ) orelse return context.fail("`lambda` needs `:`", .{});
    const param = try binding_name(context, halves.left, "lambda parameter");
    const body = try parse_expr(context, &parser.expr, halves.right);
    var j = bounds[0];
    while (j < bounds[1]) : (j += 1) {
        const literal = try context.nodes.lit(j);
        const arm = try subst_file.subst_expr(
            context,
            parser.subst,
            body,
            &.{.{ .name = param, .to = literal }},
        );
        try parser.stmts.push(arm);
    }
    assert(parser.stmts.count >= options.arms_start);
}

/// The most arms one `match` expands to.
pub const match_arms_max = 1 << 16;

fn match_range(context: *Context, range: ExprId) Error![2]u128 {
    assert(range < context.nodes.exprs.count);
    assert(context.message_len <= context.message.len);
    const expr = context.nodes.expr(range);
    if (expr == .call and expr.call.name == context.names.range) {
        const args = context.nodes.list(expr.call.args);
        if (args.len == 2) {
            const a = context.nodes.expr(args[0]);
            const b = context.nodes.expr(args[1]);
            if (a == .lit and b == .lit and a.lit.get() < b.lit.get()) return .{
                a.lit.get(),
                b.lit.get(),
            };
        }
        return context.fail("match needs `range(a, b)` with integer literals, a < b", .{});
    }
    var buffer: [2048]u8 = undefined;
    const shown = try fold.debug_text(context, &buffer, range);
    return context.fail("expected `range(a, b)`, got `{s}`", .{shown});
}

/// Infer each function's return shapes to a fixed point. Upstream: `infer_return_shapes`.
fn infer_return_shapes(context: *Context, parser: *Parser) Error!void {
    assert(context.message_len <= context.message.len);
    const funcs = parser.funcs.items[0..parser.funcs.count];
    for (0..funcs.len + 1) |_| {
        const round_start = context.nodes.shapes.count;
        var next: [funcs_max]List = undefined;
        if (funcs.len > funcs_max) return context.exhausted.fail("funcs_max");
        for (funcs, 0..) |*func, index| next[index] = try scan_returns(context, parser, func);
        var same = true;
        for (funcs, 0..) |func, index| {
            same = same and shapes_equal(context, func.return_shapes, next[index]);
        }
        if (same) {
            context.nodes.shapes.truncate(round_start);
            break;
        }
        for (funcs, 0..) |*func, index| func.return_shapes = next[index];
    }
    assert(parser.funcs.count == funcs.len);
}

/// The most functions a program defines.
pub const funcs_max = 4096;

fn shapes_equal(context: *Context, a: List, b: List) bool {
    assert(context.message_len <= context.message.len);
    if (a.len != b.len) return false;
    for (context.nodes.shape_list(a), context.nodes.shape_list(b)) |x, y| {
        if (!x.equal(y)) return false;
    }
    assert(a.len == b.len);
    return true;
}

/// One function's return shapes from the shapes known so far. Upstream: `scan`.
fn scan_returns(context: *Context, parser: *Parser, func: *const ast.Func) Error!List {
    assert(context.message_len <= context.message.len);
    assert(context.nodes.exprs.count <= context.nodes.exprs.items.len);
    const locals = &parser.replacement_of;
    locals.clear();
    // The shape of local `sym` is `shape_of_local[value]`: the map holds indexes.
    var shapes: [locals_max]ast.Shape = undefined;
    var shapes_count: u32 = 0;
    for (context.nodes.param_list(func.params)) |param| {
        try set_local(context, locals, &shapes, &shapes_count, param.name, param.shape);
    }
    var returns: ?List = null;
    for (context.nodes.list(func.body)) |id| {
        switch (context.nodes.stmt(id).kind) {
            .let => |let| try set_local(
                context,
                locals,
                &shapes,
                &shapes_count,
                let.name,
                try expr_shape(context, parser, locals, &shapes, let.value),
            ),
            .let_tuple => |tuple| for (context.nodes.list(tuple.names), 0..) |name, index| {
                const known = callee_shapes(context, parser, tuple.callee);
                const shape: ast.Shape = if (known != null and index < known.?.len)
                    context.nodes.shape_list(known.?)[index]
                else
                    .scalar;
                try set_local(context, locals, &shapes, &shapes_count, name, shape);
            },
            .unroll => |u| {
                try set_local(context, locals, &shapes, &shapes_count, u.variable, .scalar);
                for (context.nodes.list(u.body)) |inner| {
                    const kind = context.nodes.stmt(inner).kind;
                    if (kind != .let) continue;
                    const shape = try expr_shape(context, parser, locals, &shapes, kind.let.value);
                    try set_local(context, locals, &shapes, &shapes_count, kind.let.name, shape);
                }
            },
            .let_hint_witness => |let| try set_local(
                context,
                locals,
                &shapes,
                &shapes_count,
                let.name,
                .scalar,
            ),
            .return_ => |values| {
                const start = context.nodes.shapes.count;
                for (context.nodes.list(values)) |value| {
                    try context.nodes.shapes.push(
                        try expr_shape(context, parser, locals, &shapes, value),
                    );
                }
                returns = .{ .start = start, .len = values.len };
            },
            else => {},
        }
    }
    if (returns) |r| return r;
    const start = context.nodes.shapes.count;
    for (0..func.return_shapes.len) |_| try context.nodes.shapes.push(.scalar);
    return .{ .start = start, .len = func.return_shapes.len };
}

/// The most locals one function's shape scan tracks.
const locals_max = 1 << 14;

fn set_local(
    context: *Context,
    locals: *map_file.Map(u64, u32),
    shapes: *[locals_max]ast.Shape,
    count: *u32,
    name: Sym,
    shape: ast.Shape,
) Error!void {
    assert(name < context.symbols.spans.count);
    if (count.* == locals_max) return context.exhausted.fail("locals_max");
    shapes[count.*] = shape;
    try locals.put(name, count.*);
    count.* += 1;
    assert(count.* <= locals_max);
}

fn callee_shapes(context: *Context, parser: *Parser, callee: Sym) ?List {
    assert(context.message_len <= context.message.len);
    for (parser.funcs.used()) |func| {
        if (func.name == callee) return func.return_shapes;
    }
    assert(callee < context.symbols.spans.count);
    return null;
}

/// Upstream: `expr_shape`.
fn expr_shape(
    context: *Context,
    parser: *Parser,
    locals: *map_file.Map(u64, u32),
    shapes: *[locals_max]ast.Shape,
    id: ExprId,
) Error!ast.Shape {
    assert(id < context.nodes.exprs.count);
    assert(context.message_len <= context.message.len);
    return switch (context.nodes.expr(id)) {
        .variable => |name| if (locals.get(name)) |index| shapes[index] else .scalar,
        .stack_buf => |n| .{ .stack_buf = n },
        .list_lit => |list| .{ .stack_buf = list.len },
        .call => |call| blk: {
            const known = callee_shapes(context, parser, call.name) orelse break :blk .scalar;
            if (known.len != 1) break :blk .scalar;
            break :blk context.nodes.shape_list(known)[0];
        },
        else => .scalar,
    };
}
