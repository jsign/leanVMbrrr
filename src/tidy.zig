//! Style checks that `zig fmt` does not do. They run as a test, so `zig build test` enforces them.
//!
//! - Lines are at most 100 columns and functions at most 70 lines, without exception. A
//!   function that returns a type is a container, and its methods are counted one by one.
//! - No recursion: every execution that should be bounded is bounded.
//! - No `usize` in a struct field or a function signature: sizes are `u32` or `u64`. The C ABI's
//!   signatures, fixed by its header, are the exception.
//! - Assertions average at least two per function, outside the exempt files.
//! - File names are `snake_case`.

const std = @import("std");
const build_options = @import("build_options");
const stdx = @import("stdx.zig");
const assert = stdx.assert;
const Ast = std.zig.Ast;

const line_columns_max = 100;
const function_lines_max = 70;
const assertions_per_function_min = 2;
const source_bytes_max = 1 << 22;

/// Files whose functions take every bit pattern as a valid argument, so they have little to
/// assert. They are covered by comptime known answers and by differential tests instead.
const density_exempt = [_][]const u8{
    "field.zig",
    "keccak.zig",
    "kernels/",
};

/// Files whose exported functions take C's `size_t`, which is `usize` in Zig: the C ABI's
/// signatures are fixed by its header.
const usize_exempt = [_][]const u8{"c_abi/"};

/// The one file that may name `std.debug.assert`, to say why we do not use it.
const banned_exempt = [_][]const u8{ "stdx.zig", "tidy.zig" };

const banned = [_]struct { text: []const u8, why: []const u8 }{
    .{ .text = "debug.assert", .why = "use stdx.assert, which stays on in every build mode" },
    .{ .text = "std.Thread.Pool", .why = "use the prover's own pool" },
    .{ .text = "page_allocator", .why = "memory comes from the arena sized at startup" },
};

const Totals = struct {
    files: u32 = 0,
    failures: u32 = 0,
    functions: u32 = 0,
    assertions: u32 = 0,
};

const File = struct {
    path: []const u8,
    source: [:0]const u8,
    totals: *Totals,

    fn fail(file: *const File, line: u32, comptime format: []const u8, arguments: anytype) void {
        assert(line >= 1);
        assert(file.path.len > 0);
        std.debug.print("{s}:{d}: ", .{ file.path, line });
        std.debug.print(format ++ "\n", arguments);
        file.totals.failures += 1;
    }
};

test "tidy" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var dir = try std.Io.Dir.cwd().openDir(io, build_options.source_path, .{ .iterate = true });
    defer dir.close(io);

    var walker = try dir.walk(gpa);
    defer walker.deinit();

    var totals: Totals = .{};
    while (try walker.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.basename, ".zig")) continue;

        const source = try entry.dir.readFileAllocOptions(
            io,
            entry.basename,
            gpa,
            .limited(source_bytes_max),
            .of(u8),
            0,
        );
        defer gpa.free(source);

        const file: File = .{ .path = entry.path, .source = source, .totals = &totals };
        check_name(&file);
        check_lines(&file);
        try check_tree(gpa, &file);
        totals.files += 1;
    }
    check_density(&totals);

    assert(totals.files > 0);
    try std.testing.expectEqual(0, totals.failures);
}

fn check_name(file: *const File) void {
    assert(std.mem.endsWith(u8, file.path, ".zig"));
    assert(file.path[0] != '/');
    for (file.path) |byte| {
        switch (byte) {
            'a'...'z', '0'...'9', '_', '/', '.' => {},
            else => return file.fail(1, "file names are snake_case", .{}),
        }
    }
}

fn check_lines(file: *const File) void {
    assert(file.source.len <= source_bytes_max);
    var line_number: u32 = 0;
    var lines = std.mem.splitScalar(u8, file.source, '\n');
    while (lines.next()) |line| {
        line_number += 1;
        const columns = std.unicode.utf8CountCodepoints(line) catch line.len;
        if (columns > line_columns_max) {
            file.fail(line_number, "{d} columns, the limit is {d}", .{ columns, line_columns_max });
        }
        if (std.mem.indexOfAny(u8, line, "\t\r") != null) {
            file.fail(line_number, "a tab or a carriage return", .{});
        }
        if (is_exempt(file.path, &banned_exempt)) continue;
        for (banned) |entry| {
            if (std.mem.indexOf(u8, line, entry.text) != null) {
                file.fail(line_number, "`{s}`: {s}", .{ entry.text, entry.why });
            }
        }
    }
    assert(line_number >= 1);
}

fn check_tree(gpa: std.mem.Allocator, file: *const File) !void {
    var tree = try Ast.parse(gpa, file.source, .{ .mode = .zig });
    defer tree.deinit(gpa);

    if (tree.errors.len > 0) return file.fail(1, "does not parse", .{});
    assert(tree.nodes.len > 0);
    assert(tree.tokens.len > 0);

    const counted = !is_exempt(file.path, &density_exempt);
    for (0..tree.nodes.len) |node_index| {
        const node: Ast.Node.Index = @fromBackingInt(@intCast(node_index));
        switch (tree.nodeTag(node)) {
            .fn_decl => {
                check_function(file, &tree, node);
                if (counted) file.totals.functions += 1;
            },
            .container_field_init,
            .container_field_align,
            .container_field,
            => check_field(file, &tree, node),
            else => {},
        }
    }
    if (counted) file.totals.assertions += count_assertions(&tree);
}

fn check_function(file: *const File, tree: *const Ast, node: Ast.Node.Index) void {
    assert(tree.nodeTag(node) == .fn_decl);
    var buffer: [1]Ast.Node.Index = undefined;
    const proto = tree.fullFnProto(&buffer, node).?;
    const name_token = proto.name_token orelse return;
    const name = tree.tokenSlice(name_token);
    assert(name.len > 0);
    const body = tree.nodeData(node).node_and_node[1];

    const token_first = tree.firstToken(node);
    const token_body = tree.firstToken(body);
    const token_last = tree.lastToken(node);
    assert(token_first <= token_body);
    assert(token_body <= token_last);

    const line_first = line_of(tree, token_first);
    const lines = line_of(tree, token_last) - line_first + 1;
    // A function that returns a type is a generic container: its methods are checked one by one.
    if (lines > function_lines_max and !returns_type(tree, &proto)) {
        file.fail(line_first, "`{s}` is {d} lines, the limit is {d}", .{
            name, lines, function_lines_max,
        });
    }

    const usize_allowed = is_exempt(file.path, &usize_exempt);
    for (token_first..token_body) |token_index| {
        const token: Ast.TokenIndex = @intCast(token_index);
        if (usize_allowed) break;
        if (is_identifier(tree, token, "usize")) {
            file.fail(line_of(tree, token), "`usize` in the signature of `{s}`", .{name});
        }
    }
    for (token_body + 1..token_last) |token_index| {
        const token: Ast.TokenIndex = @intCast(token_index);
        if (is_recursive_call(tree, token, name)) {
            file.fail(line_of(tree, token), "`{s}` calls itself", .{name});
        }
    }
}

fn returns_type(tree: *const Ast, proto: *const Ast.full.FnProto) bool {
    const return_type = proto.ast.return_type.unwrap() orelse return false;
    const token = tree.firstToken(return_type);
    assert(token < tree.tokens.len);
    if (token != tree.lastToken(return_type)) return false;
    return is_identifier(tree, token, "type");
}

/// A call of `name` by its bare name, or through `self` or `Self`. A method of the same name on
/// another value is a different function.
fn is_recursive_call(tree: *const Ast, token: Ast.TokenIndex, name: []const u8) bool {
    assert(token >= 2);
    assert(name.len > 0);
    if (!is_identifier(tree, token, name)) return false;
    if (tree.tokenTag(token + 1) != .l_paren) return false;
    if (tree.tokenTag(token - 1) == .keyword_fn) return false;
    if (tree.tokenTag(token - 1) != .period) return true;
    return is_identifier(tree, token - 2, "self") or is_identifier(tree, token - 2, "Self");
}

fn check_field(file: *const File, tree: *const Ast, node: Ast.Node.Index) void {
    assert(tree.nodeTag(node) != .fn_decl);
    const field = tree.fullContainerField(node).?;
    const type_node = field.ast.type_expr.unwrap() orelse return;
    const token_first = tree.firstToken(type_node);
    const token_last = tree.lastToken(type_node);
    assert(token_first <= token_last);
    for (token_first..token_last + 1) |token_index| {
        const token: Ast.TokenIndex = @intCast(token_index);
        if (is_identifier(tree, token, "usize")) {
            file.fail(line_of(tree, token), "`usize` in a field", .{});
        }
    }
}

/// Calls of `assert`, the definition of `assert` itself left out.
fn count_assertions(tree: *const Ast) u32 {
    assert(tree.tokens.len >= 2);
    var count: u32 = 0;
    for (1..tree.tokens.len - 1) |token_index| {
        const token: Ast.TokenIndex = @intCast(token_index);
        if (!is_identifier(tree, token, "assert")) continue;
        if (tree.tokenTag(token + 1) != .l_paren) continue;
        if (tree.tokenTag(token - 1) == .keyword_fn) continue;
        count += 1;
    }
    assert(count < tree.tokens.len);
    return count;
}

fn check_density(totals: *Totals) void {
    assert(totals.failures < std.math.maxInt(u32));
    assert(totals.functions > 0);
    if (totals.assertions >= assertions_per_function_min * totals.functions) return;
    std.debug.print("{d} assertions in {d} functions, the minimum is {d} per function\n", .{
        totals.assertions, totals.functions, assertions_per_function_min,
    });
    totals.failures += 1;
}

fn is_identifier(tree: *const Ast, token: Ast.TokenIndex, text: []const u8) bool {
    assert(token < tree.tokens.len);
    assert(text.len > 0);
    if (tree.tokenTag(token) != .identifier) return false;
    return std.mem.eql(u8, tree.tokenSlice(token), text);
}

/// The 1-based line of a token.
fn line_of(tree: *const Ast, token: Ast.TokenIndex) u32 {
    assert(token < tree.tokens.len);
    const line: u32 = @intCast(tree.tokenLocation(0, token).line + 1);
    assert(line >= 1);
    return line;
}

fn is_exempt(path: []const u8, exempt: []const []const u8) bool {
    assert(path.len > 0);
    assert(exempt.len > 0);
    for (exempt) |entry| {
        if (std.mem.endsWith(u8, entry, "/")) {
            if (std.mem.startsWith(u8, path, entry)) return true;
        } else {
            if (std.mem.eql(u8, path, entry)) return true;
        }
    }
    return false;
}
