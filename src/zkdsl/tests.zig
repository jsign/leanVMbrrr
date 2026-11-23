//! The compiler against upstream's: the case vectors of `oracle/src/bin/zkdsl.rs` (every program
//! of upstream's compiler tests, accepted and rejected), the test programs, the Fibonacci
//! workload and the aggregation guest.
//!
//! Upstream: `crates/zkdsl_compiler/tests/suite/`.

const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const stdx = @import("../stdx.zig");
const vectors = @import("../testing/vectors.zig");
const zkdsl = @import("zkdsl.zig");
const assert = stdx.assert;

pub const cases_max = 1024;
const name_bytes_max = 128;

/// The case directories of `vectors/generated/zkdsl/cases`, sorted.
pub const CaseNames = struct {
    names: [cases_max][name_bytes_max]u8,
    lengths: [cases_max]u8,
    count: u32,

    pub fn init(target: *CaseNames, set: []const u8) !void {
        assert(@intFromPtr(target) != 0);
        const io = std.testing.io;
        var path_buffer: [256]u8 = undefined;
        const path = try std.fmt.bufPrint(
            &path_buffer,
            "{s}/{s}",
            .{ build_options.vectors_path, set },
        );
        var dir = try std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true });
        defer dir.close(io);
        target.count = 0;
        for (&target.names) |*slot| slot.* = @splat(0);
        var iterator = dir.iterate();
        while (try iterator.next(io)) |entry| {
            if (entry.kind != .directory) continue;
            try std.testing.expect(target.count < cases_max);
            try std.testing.expect(entry.name.len <= name_bytes_max);
            @memcpy(target.names[target.count][0..entry.name.len], entry.name);
            target.lengths[target.count] = @intCast(entry.name.len);
            target.count += 1;
        }
        std.mem.sortUnstable([name_bytes_max]u8, target.names[0..target.count], {}, less);
        // Sorting moved the names, so their lengths are found again.
        for (0..target.count) |index| {
            target.lengths[index] = @intCast(
                std.mem.indexOfScalar(u8, &target.names[index], 0) orelse name_bytes_max,
            );
        }
        assert(target.count <= cases_max);
    }

    fn less(_: void, a: [name_bytes_max]u8, b: [name_bytes_max]u8) bool {
        assert(a.len == name_bytes_max);
        assert(b.len == name_bytes_max);
        return std.mem.order(u8, &a, &b) == .lt;
    }

    pub fn name(names: *const CaseNames, index: u32) []const u8 {
        assert(index < names.count);
        assert(names.lengths[index] > 0);
        return names.names[index][0..names.lengths[index]];
    }
};

pub fn read(gpa: std.mem.Allocator, comptime format: []const u8, arguments: anytype) ![]u8 {
    assert(gpa.vtable == std.testing.allocator.vtable);
    var path_buffer: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buffer, format, arguments);
    assert(path.len > 0);
    return vectors.read(gpa, path);
}

/// The `NAME = value` lines of a placeholder file, values unescaped (`\\` and `\n`), into
/// `target`, and their count.
pub fn read_replacements(text: []u8, target: []zkdsl.Replacement) !u32 {
    assert(target.len > 0);
    var count: u32 = 0;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        const equals = std.mem.indexOf(u8, line, " = ") orelse return error.BadReplacements;
        if (count == target.len) return error.BadReplacements;
        target[count] = .{
            .name = line[0..equals],
            .value = unescape(@constCast(line[equals + 3 ..])),
        };
        count += 1;
    }
    assert(count <= target.len);
    return count;
}

/// Undo the exporter's escapes in place.
fn unescape(value: []u8) []const u8 {
    assert(value.len < 1 << 32);
    var out: u32 = 0;
    var index: u32 = 0;
    while (index < value.len) : (index += 1) {
        var c = value[index];
        if (c == '\\' and index + 1 < value.len) {
            index += 1;
            c = if (value[index] == 'n') '\n' else value[index];
        }
        value[out] = c;
        out += 1;
    }
    assert(out <= value.len);
    return value[0..out];
}

fn trim_newline(bytes: []const u8) []const u8 {
    assert(bytes.len < 1 << 32);
    assert(@intFromPtr(bytes.ptr) != 0);
    return std.mem.trimEnd(u8, bytes, "\n");
}

pub fn new_compiler(
    gpa: std.mem.Allocator,
    arena: *std.heap.ArenaAllocator,
    limits: zkdsl.Limits,
) !*zkdsl.Compiler {
    assert(gpa.vtable == std.testing.allocator.vtable);
    const compiler = try arena.allocator().create(zkdsl.Compiler);
    const storage = try arena.allocator().alloc(u8, zkdsl.Compiler.storage_bytes(limits));
    try compiler.init(storage, limits);
    assert(compiler.context.nodes.exprs.count == 0);
    return compiler;
}

test "zkdsl: the parser accepts and rejects upstream's cases as upstream does" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const limits: zkdsl.Limits = .{
        .exprs_max = 1 << 20,
        .stmts_max = 1 << 18,
        .items_max = 1 << 20,
        .text_bytes_max = 1 << 20,
        .name_bytes_max = 1 << 20,
    };
    const compiler = try new_compiler(gpa, &arena, limits);
    const names = try arena.allocator().create(CaseNames);
    try names.init("generated/zkdsl/cases");
    try std.testing.expect(names.count > 300);
    var failures: u32 = 0;
    for (0..names.count) |index| {
        failures += @intFromBool(!try parse_case(gpa, compiler, names.name(@intCast(index))));
    }
    try std.testing.expectEqual(0, failures);
}

/// Whether the case parses as upstream's did: a parse error with the same message, or a parse.
fn parse_case(gpa: std.mem.Allocator, compiler: *zkdsl.Compiler, name: []const u8) !bool {
    assert(compiler.context.message_len <= compiler.context.message.len);
    assert(compiler.lowerer.frames.count <= compiler.lowerer.frames.items.len);
    const dir = "generated/zkdsl/cases/{s}/{s}";
    const kind = try read(gpa, dir, .{ name, "kind.txt" });
    defer gpa.free(kind);
    const outcome = try read(gpa, dir, .{ name, "outcome.txt" });
    defer gpa.free(outcome);
    const source = try read(gpa, dir, .{ name, "source.py" });
    defer gpa.free(source);
    var replacements_buffer: [64]zkdsl.Replacement = undefined;
    var replacements: []const zkdsl.Replacement = &.{};
    var replacements_text: []u8 = &.{};
    defer gpa.free(replacements_text);
    if (std.mem.eql(u8, trim_newline(kind), "replacements")) {
        replacements_text = try read(gpa, dir, .{ name, "replacements.txt" });
        const count = try read_replacements(replacements_text, &replacements_buffer);
        replacements = replacements_buffer[0..count];
    }
    compiler.reset();
    const is_const = std.mem.eql(u8, trim_newline(kind), "parse_const");
    const parsed: zkdsl.Error!void = if (is_const)
        (if (zkdsl.parse_const(compiler, source)) |_| {} else |e| e)
    else if (zkdsl.parse(compiler, source, replacements)) |_| {} else |e| e;
    const want_error = std.mem.eql(u8, trim_newline(outcome), "parse_error");
    if (parsed) |_| {
        if (!want_error) return true;
        std.debug.print("{s}: parsed, upstream refuses it\n", .{name});
        return false;
    } else |e| {
        if (e == error.LimitExceeded) {
            std.debug.print("{s}: limit {s}\n", .{ name, compiler.message() });
            return false;
        }
        if (!want_error) {
            std.debug.print(
                "{s}: refused, upstream parses it: {s}\n",
                .{ name, compiler.message() },
            );
            return false;
        }
        const want = try read(gpa, dir, .{ name, "error.txt" });
        defer gpa.free(want);
        if (std.mem.eql(u8, want, compiler.message())) return true;
        std.debug.print(
            "{s}: the message differs\n  ours:     {s}\n  upstream: {s}\n",
            .{ name, compiler.message(), want },
        );
        return false;
    }
}

/// Compare `compiled`'s dump with `want`; on a difference, print the first differing record and
/// the function it falls in, from upstream's `fn_ranges.txt` when there is one.
pub fn expect_program(
    gpa: std.mem.Allocator,
    name: []const u8,
    compiled: *const @import("../isa/isa.zig").CompiledProgram,
    want: []const u8,
    ranges: ?[]const u8,
) !bool {
    assert(name.len < 1 << 32);
    assert(gpa.vtable == std.testing.allocator.vtable);
    const got = try gpa.alloc(u8, zkdsl.dump.program_bytes_count(compiled));
    defer gpa.free(got);
    var writer: std.Io.Writer = .fixed(got);
    try zkdsl.dump.write_program(&writer, compiled);
    if (std.mem.eql(u8, got, want)) return true;
    const header_want = [4]u32{ word(want, 0), word(want, 1), word(want, 2), word(want, 3) };
    std.debug.print("{s}: differs: ours {d} instructions, main frame {d}, {d} hints, {d} names; " ++
        "upstream {any}\n", .{
        name,
        compiled.prog.len,
        compiled.main_frame,
        compiled.hints.len,
        compiled.names.len,
        header_want,
    });
    const names_end_got = names_end(got);
    const names_end_want = names_end(want);
    const count = @min(compiled.prog.len, header_want[0]);
    for (0..count) |pc| {
        const a = got[names_end_got + pc * 48 ..][0..48];
        const b = want[names_end_want + pc * 48 ..][0..48];
        if (std.mem.eql(u8, a, b)) continue;
        std.debug.print(
            "  first differing instruction at pc {d}: ours {any}\n  upstream {any}\n",
            .{ pc, words12(a), words12(b) },
        );
        if (ranges) |text| print_function(text, @intCast(pc));
        return false;
    }
    std.debug.print("  the instructions agree; the hints or names differ\n", .{});
    return false;
}

fn word(bytes: []const u8, index: u64) u32 {
    assert(index * 4 + 4 <= bytes.len);
    assert(bytes.len % 4 == 0 or bytes.len > index * 4);
    return std.mem.readInt(u32, bytes[@intCast(index * 4)..][0..4], .little);
}

fn words12(bytes: *const [48]u8) [12]u32 {
    assert(bytes.len == 48);
    assert(@sizeOf([12]u32) == 48);
    var result: [12]u32 = undefined;
    for (&result, 0..) |*w, i| w.* = std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little);
    return result;
}

fn names_end(bytes: []const u8) u64 {
    assert(bytes.len >= 16);
    var at: u64 = 16;
    for (0..word(bytes, 3)) |_| {
        at += 4 + std.mem.readInt(u32, bytes[@intCast(at)..][0..4], .little);
    }
    return at;
}

fn print_function(text: []const u8, pc: u32) void {
    assert(pc < 1 << 30);
    assert(text.len < 1 << 32);
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        var fields = std.mem.tokenizeScalar(u8, line, ' ');
        const name = fields.next() orelse continue;
        const entry = std.fmt.parseInt(u32, fields.next() orelse continue, 10) catch continue;
        const len = std.fmt.parseInt(u32, fields.next() orelse continue, 10) catch continue;
        if (pc >= entry and pc < entry + len) {
            std.debug.print(
                "  in upstream's function {s} (entry {d}, length {d}), instruction {d}\n",
                .{ name, entry, len, pc - entry },
            );
            return;
        }
    }
}

test "zkdsl: the test programs compile to upstream's bytecode" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const compiler = try new_compiler(gpa, &arena, small_limits);
    const programs = [_][]const u8{
        "conditionals", "const_params", "fibonacci",  "hash_heap_chain", "hash_slices",
        "heapbuf_dyn",  "hint",         "identities", "inline",          "loop_scopes",
        "match",        "match_arms",   "nested",     "runtime_loop",    "scoping",
        "unroll",       "wots_walk",
    };
    var failures: u32 = 0;
    for (programs) |file| {
        var dashed_buffer: [64]u8 = undefined;
        const dashed = dashed_buffer[0..file.len];
        _ = std.mem.replace(u8, file, "_", "-", dashed);
        const source = try read(gpa, "upstream/programs/{s}.py", .{file});
        defer gpa.free(source);
        const in_vm = !std.mem.eql(u8, file, "identities");
        const want = if (in_vm)
            try read(gpa, "generated/vm/programs/{s}/program.bin", .{dashed})
        else
            try read(gpa, "generated/zkdsl/programs/{s}/program.bin", .{dashed});
        defer gpa.free(want);
        const ranges = try read(gpa, "generated/zkdsl/programs/{s}/fn_ranges.txt", .{dashed});
        defer gpa.free(ranges);
        compiler.reset();
        const program = zkdsl.parse(compiler, source, &.{}) catch {
            std.debug.print("{s}: {s}\n", .{ file, compiler.message() });
            failures += 1;
            continue;
        };
        const compiled = zkdsl.compile(compiler, program) catch {
            std.debug.print("{s}: {s}\n", .{ file, compiler.message() });
            failures += 1;
            continue;
        };
        if (!try expect_program(gpa, file, &compiled, want, ranges)) failures += 1;
    }
    try std.testing.expectEqual(0, failures);
}

/// Limits for the small programs, which keep a Debug test's memory small.
pub const small_limits: zkdsl.Limits = .{
    .exprs_max = 1 << 20,
    .stmts_max = 1 << 18,
    .items_max = 1 << 20,
    .code_max = 1 << 18,
    .hints_max = 1 << 16,
    .program_max = 1 << 18,
};

test "zkdsl: upstream's cases compile to its bytecode, or are refused with its message" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const compiler = try new_compiler(gpa, &arena, small_limits);
    const names = try arena.allocator().create(CaseNames);
    try names.init("generated/zkdsl/cases");
    var failures: u32 = 0;
    var compiled_count: u32 = 0;
    for (0..names.count) |index| {
        const result = try compile_case(gpa, compiler, names.name(@intCast(index)));
        failures += @intFromBool(result == .failed);
        compiled_count += @intFromBool(result == .compiled);
    }
    try std.testing.expectEqual(0, failures);
    try std.testing.expect(compiled_count > 200);
}

const CaseResult = enum { compiled, skipped, failed };

fn compile_case(gpa: std.mem.Allocator, compiler: *zkdsl.Compiler, name: []const u8) !CaseResult {
    assert(compiler.context.message_len <= compiler.context.message.len);
    assert(compiler.lowerer.frames.count <= compiler.lowerer.frames.items.len);
    const dir = "generated/zkdsl/cases/{s}/{s}";
    const kind = try read(gpa, dir, .{ name, "kind.txt" });
    defer gpa.free(kind);
    const outcome_text = try read(gpa, dir, .{ name, "outcome.txt" });
    defer gpa.free(outcome_text);
    const outcome = trim_newline(outcome_text);
    if (std.mem.eql(
        u8,
        trim_newline(kind),
        "parse_const",
    ) or std.mem.eql(u8, outcome, "parse_error")) return .skipped;
    const source = try read(gpa, dir, .{ name, "source.py" });
    defer gpa.free(source);
    var replacements_buffer: [64]zkdsl.Replacement = undefined;
    var replacements: []const zkdsl.Replacement = &.{};
    var replacements_text: []u8 = &.{};
    defer gpa.free(replacements_text);
    if (std.mem.eql(u8, trim_newline(kind), "replacements")) {
        replacements_text = try read(gpa, dir, .{ name, "replacements.txt" });
        replacements = replacements_buffer[0..try read_replacements(
            replacements_text,
            &replacements_buffer,
        )];
    }
    compiler.reset();
    const program = zkdsl.parse(compiler, source, replacements) catch {
        std.debug.print("{s}: refused by the parser: {s}\n", .{ name, compiler.message() });
        return .failed;
    };
    const compiled = zkdsl.compile(compiler, program) catch |e| {
        if (e == error.LimitExceeded or !std.mem.eql(u8, outcome, "compile_error")) {
            std.debug.print("{s}: refused: {s}\n", .{ name, compiler.message() });
            return .failed;
        }
        const want = try read(gpa, dir, .{ name, "error.txt" });
        defer gpa.free(want);
        if (std.mem.eql(u8, want, compiler.message())) return .compiled;
        std.debug.print(
            "{s}: the message differs\n  ours:     {s}\n  upstream: {s}\n",
            .{ name, compiler.message(), want },
        );
        return .failed;
    };
    if (!std.mem.eql(u8, outcome, "ok")) {
        std.debug.print("{s}: compiled, upstream refuses it\n", .{name});
        return .failed;
    }
    const want = blk: {
        const path = read(gpa, dir, .{ name, "program_in.txt" }) catch |e| {
            if (e != error.FileNotFound) return e;
            break :blk try read(gpa, dir, .{ name, "program.bin" });
        };
        defer gpa.free(path);
        break :blk try read(gpa, "generated/{s}", .{trim_newline(path)});
    };
    defer gpa.free(want);
    return if (try expect_program(gpa, name, &compiled, want, null)) .compiled else .failed;
}

/// The Fibonacci workload's source, as `fibonacci_program` of `bench/src/fibonacci.rs` builds it
/// (`oracle/src/bin/workloads.rs` copies it), into `target`.
fn fibonacci_source(target: *std.Io.Writer, fib_n: u32) !void {
    assert(@intFromPtr(target) != 0);
    const unroll = 1000;
    assert(fib_n >= unroll and fib_n % unroll == 0);
    const blocks = fib_n / unroll;
    try target.print(
        "def main():\n    buff = HeapBuf({d})\n    buff[1] = 1\n    buff[GEN] = GEN\n",
        .{2 * blocks + 2},
    );
    try target.print("    for x in mul_range(1, GEN ** {d}):\n", .{blocks});
    try target.writeAll("        b = x * x\n        f0 = buff[b]\n        f1 = buff[b * GEN]\n");
    for (2..unroll + 2) |j| try target.print("        f{d} = f{d} * f{d}\n", .{ j, j - 2, j - 1 });
    try target.print("        buff[b * GEN ** 2] = f{d}\n", .{unroll});
    try target.print("        buff[b * GEN ** 3] = f{d}\n", .{unroll + 1});
    try target.print("    p = 1\n    p[1] = buff[GEN ** {d}]\n", .{2 * blocks});
    try target.writeAll("    return\n");
}

test "zkdsl: the Fibonacci workload compiles to upstream's bytecode" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const compiler = try new_compiler(gpa, &arena, small_limits);
    const buffer = try arena.allocator().alloc(u8, 1 << 16);
    var writer: std.Io.Writer = .fixed(buffer);
    try fibonacci_source(&writer, 2_000_000);
    const want = try read(gpa, "generated/workloads/fibonacci2m/program.bin", .{});
    defer gpa.free(want);
    compiler.reset();
    const program = zkdsl.parse(compiler, writer.buffered(), &.{}) catch |e| {
        std.debug.print("fibonacci: {s}\n", .{compiler.message()});
        return e;
    };
    const compiled = zkdsl.compile(compiler, program) catch |e| {
        std.debug.print("fibonacci: {s}\n", .{compiler.message()});
        return e;
    };
    try std.testing.expect(try expect_program(gpa, "fibonacci2m", &compiled, want, null));
}
