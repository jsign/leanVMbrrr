//! Adapts upstream's Zig binding to Zig 0.17 at build time, so that its tests run against this
//! library without a copy of upstream's files to keep in step. Upstream writes for Zig 0.16, and
//! 0.17 removed two things it uses:
//!
//! - `@cImport`. The build translates the header into a module, `lean_pq_native_h`, and
//!   `@cImport({ @cInclude("lean_pq_native.h"); })` becomes `@import("lean_pq_native_h")`.
//! - The `**` operator. `[_]u8{x} ** n` becomes `@as([n]u8, @splat(x))`.
//!
//! `zig build test:binding-zig` runs it on `bindings/zig/src/lean_pq.zig` and `lean_pq_test.zig`
//! and compiles what it writes. It fails if either construct is left, so a change upstream shows.
//!
//! Usage: `binding_shim <input> <output>`.
//!
//! Test-only. Upstream: `bindings/zig/src/lean_pq.zig`, `bindings/zig/src/lean_pq_test.zig`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const assert = stdx.assert;

const source_bytes_max = 1 << 20;
/// The most rewrites of one rule in one file.
const rewrites_max = 1024;

const header_import = "@import(\"lean_pq_native_h\")";

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const arguments = try init.minimal.args.toSlice(arena);
    if (arguments.len != 3) {
        std.debug.print("usage: binding_shim <input> <output>\n", .{});
        std.process.exit(2);
    }
    const cwd = std.Io.Dir.cwd();
    const source = try cwd.readFileAlloc(init.io, arguments[1], arena, .limited(source_bytes_max));
    assert(source.len > 0);
    const imported = try rewrite_c_import(arena, source);
    const splatted = try rewrite_repetitions(arena, imported);
    if (std.mem.indexOf(u8, splatted, "@cImport") != null) return error.CImportLeft;
    if (std.mem.indexOf(u8, splatted, " ** ") != null) return error.RepetitionLeft;
    try cwd.writeFile(init.io, .{ .sub_path = arguments[2], .data = splatted });
}

/// `@cImport({ @cInclude("lean_pq_native.h"); })` to the translated header's module.
fn rewrite_c_import(arena: std.mem.Allocator, source: []const u8) ![]const u8 {
    const start = std.mem.indexOf(u8, source, "@cImport(") orelse return source;
    var depth: u32 = 0;
    var end: u64 = start + "@cImport".len;
    for (source[@intCast(end)..]) |byte| {
        end += 1;
        if (byte == '(') depth += 1;
        if (byte == ')') depth -= 1;
        if (depth == 0) break;
    }
    assert(depth == 0);
    const call = source[start..@intCast(end)];
    const expected = "@cInclude(\"lean_pq_native.h\");";
    const body = std.mem.trim(u8, call["@cImport({".len .. call.len - "})".len], " \t\r\n");
    if (!std.mem.eql(u8, body, expected)) return error.UnexpectedCImport;
    const parts = [_][]const u8{ source[0..start], header_import, source[@intCast(end)..] };
    return std.mem.concat(arena, u8, &parts);
}

/// Every `[_]Type{expr} ** count` to `@as([count]Type, @splat(expr))`.
fn rewrite_repetitions(arena: std.mem.Allocator, source: []const u8) ![]const u8 {
    var output: std.Io.Writer.Allocating = .init(arena);
    var rest = source;
    for (0..rewrites_max) |_| {
        const start = std.mem.indexOf(u8, rest, "[_]") orelse break;
        const type_start = start + "[_]".len;
        const brace = std.mem.indexOfScalarPos(u8, rest, type_start, '{') orelse break;
        const element_end = std.mem.indexOfScalarPos(u8, rest, brace + 1, '}') orelse break;
        const after = rest[element_end + 1 ..];
        if (!std.mem.startsWith(u8, after, " ** ")) {
            try output.writer.writeAll(rest[0 .. element_end + 1]);
            rest = after;
            continue;
        }
        const count_text = after[" ** ".len..];
        const count_end = try count_slice_end(count_text);
        try output.writer.print("{s}@as([{s}]{s}, @splat({s}))", .{
            rest[0..start],
            count_text[0..count_end],
            rest[type_start..brace],
            rest[brace + 1 .. element_end],
        });
        rest = count_text[count_end..];
    } else return error.TooManyRewrites;
    try output.writer.writeAll(rest);
    return output.written();
}

fn count_slice_end(text: []const u8) !usize {
    assert(text.len > 0);
    if (text[0] == '(') {
        var depth: u32 = 0;
        for (text, 0..) |byte, index| {
            if (byte == '(') depth += 1;
            if (byte == ')') depth -= 1;
            if (depth == 0) {
                assert(index > 0);
                return index + 1;
            }
        }
        return error.UnexpectedRepetition;
    }
    const digits = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_.";
    const end = std.mem.indexOfNone(u8, text, digits) orelse text.len;
    if (end == 0) return error.UnexpectedRepetition;
    return end;
}

const testing = std.testing;

test "c abi: the binding shim rewrites what Zig 0.17 removed" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const library = "const c = @cImport({\n    @cInclude(\"lean_pq_native.h\");\n});\nx";
    try testing.expectEqualStrings(
        "const c = @import(\"lean_pq_native_h\");\nx",
        try rewrite_c_import(arena, library),
    );
    const tests =
        "f([_]u8{0x42} ** 32, [_]u8{1, 2}, [_]*const lpq.Aggregate{&x} ** (n + 1));";
    try testing.expectEqualStrings(
        "f(@as([32]u8, @splat(0x42)), [_]u8{1, 2}, " ++
            "@as([(n + 1)]*const lpq.Aggregate, @splat(&x)));",
        try rewrite_repetitions(arena, tests),
    );
    try testing.expectError(error.UnexpectedCImport, rewrite_c_import(arena, "@cImport({})"));
}
