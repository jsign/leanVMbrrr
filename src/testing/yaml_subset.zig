//! A strict reader for the subset of YAML that EthLib's test cases use, and a walk over the
//! cases of one handler. Each case is a `data.yaml` under `<handler>/<case>/`:
//!
//!     input:
//!       <key>: <value>
//!       ...
//!     output: <value>
//!
//! A value is `null`, `true`, `false`, a decimal integer, or a quoted `'0x..'` byte string. Any
//! line outside this shape is an error. Only tests use this file.
//!
//! Upstream: `crates/lean_xmss/tests/lean_xmss/ethlib_cases.rs`.

const std = @import("std");
const build_options = @import("build_options");
const stdx = @import("../stdx.zig");
const vectors = @import("vectors.zig");
const assert = stdx.assert;

/// No case has more inputs than this.
pub const inputs_max = 4;
/// No handler has more entries than this, cases and other files together.
pub const entries_max = 256;
/// No case's directory name is longer than this.
pub const name_bytes_max = 96;
const path_bytes_max = 256;

comptime {
    // The longest case has three inputs, and the largest handler forty cases and a `format.md`.
    assert(inputs_max >= 3);
    assert(entries_max >= 41);
    // A path is the vectors' directory, the handler's, the case's name and `data.yaml`.
    assert(path_bytes_max >= name_bytes_max + 128);
}

/// One value of a case, as EthLib writes it.
pub const Value = union(enum) {
    /// `'0x..'`: a byte string, here its hex digits, an even count of them.
    bytes: []const u8,
    /// A decimal integer.
    integer: u64,
    /// `true` or `false`.
    boolean: bool,
    /// `null`: the input is rejected.
    null,

    /// One scalar. Upstream: `value`.
    pub fn parse(text: []const u8) !Value {
        // A scalar is what is left of one line.
        assert(std.mem.findScalar(u8, text, '\n') == null);
        if (std.mem.eql(u8, text, "null")) return .null;
        if (std.mem.eql(u8, text, "true")) return .{ .boolean = true };
        if (std.mem.eql(u8, text, "false")) return .{ .boolean = false };
        if (text.len >= 2 and text[0] == '\'' and text[text.len - 1] == '\'') {
            const digits = std.mem.cutPrefix(u8, text[1 .. text.len - 1], "0x") orelse {
                return error.InvalidValue;
            };
            if (digits.len % 2 != 0) return error.InvalidValue;
            for (digits) |digit| {
                if (!std.ascii.isHex(digit)) return error.InvalidValue;
            }
            assert(digits.len + 4 == text.len);
            return .{ .bytes = digits };
        }
        if (text.len == 0) return error.InvalidValue;
        for (text) |digit| {
            if (!std.ascii.isDigit(digit)) return error.InvalidValue;
        }
        const integer = std.fmt.parseUnsigned(u64, text, 10) catch return error.InvalidValue;
        return .{ .integer = integer };
    }

    /// The length of a byte string.
    pub fn bytes_count(value: *const Value) !u32 {
        if (value.* != .bytes) return error.NotBytes;
        assert(value.bytes.len % 2 == 0);
        return @intCast(value.bytes.len / 2);
    }

    /// Decodes a byte string into `target`, and returns the bytes written.
    pub fn decode(value: *const Value, target: []u8) ![]u8 {
        if (value.* != .bytes) return error.NotBytes;
        assert(value.bytes.len % 2 == 0);
        if (value.bytes.len == 0) return target[0..0];
        const result = try vectors.hex_decode(target, value.bytes);
        assert(result.len == value.bytes.len / 2);
        return result;
    }

    /// Fails unless the value is the byte string `expected`.
    pub fn expect_bytes(value: *const Value, expected: []const u8) !void {
        if (value.* != .bytes) return error.TestExpectedEqual;
        assert(value.bytes.len % 2 == 0);
        if (value.bytes.len != expected.len * 2) return error.TestExpectedEqual;
        for (expected, 0..) |byte, i| {
            const digits = value.bytes[2 * i ..][0..2];
            const decoded = std.fmt.parseUnsigned(u8, digits, 16) catch return error.InvalidHex;
            if (decoded != byte) {
                std.debug.print("byte {d}: the vector has {x}, we have {x}\n", .{
                    i, decoded, byte,
                });
                return error.TestExpectedEqual;
            }
        }
    }
};

pub const Input = struct { key: []const u8, value: Value };

/// One case: its named inputs and its output. Its slices point into the text it was read from.
pub const Case = struct {
    inputs: [inputs_max]Input,
    inputs_count: u32,
    output: Value,

    /// Reads one `data.yaml`, rejecting any line outside its fixed shape. After an error the
    /// case is undefined. Upstream: `parse`.
    pub fn parse(case: *Case, text: []const u8) !void {
        case.* = .{ .inputs = undefined, .inputs_count = 0, .output = .null };
        var lines = std.mem.splitScalar(u8, text, '\n');
        const first = lines.next() orelse return error.InvalidCase;
        if (!std.mem.eql(u8, first, "input:")) return error.InvalidCase;

        // The indented lines are the inputs, and the first unindented one is the output.
        for (0..inputs_max + 1) |_| {
            const line = lines.next() orelse return error.InvalidCase;
            const field = std.mem.cutPrefix(u8, line, "  ") orelse {
                const output = std.mem.cutPrefix(u8, line, "output: ") orelse {
                    return error.InvalidCase;
                };
                case.output = try Value.parse(output);
                // Nothing follows the output but the end of its line.
                if (lines.next()) |last| {
                    if (last.len != 0) return error.InvalidCase;
                }
                if (lines.next() != null) return error.InvalidCase;
                assert(case.inputs_count <= inputs_max);
                return;
            };
            if (case.inputs_count == inputs_max) return error.InvalidCase;
            const key, const raw = std.mem.cut(u8, field, ": ") orelse return error.InvalidCase;
            if (key.len == 0) return error.InvalidCase;
            for (key) |byte| {
                if (!std.ascii.isLower(byte) and byte != '_') return error.InvalidCase;
            }
            if (case.input(key) != null) return error.InvalidCase;
            assert(case.inputs_count < inputs_max);
            case.inputs[case.inputs_count] = .{ .key = key, .value = try Value.parse(raw) };
            case.inputs_count += 1;
        }
        return error.InvalidCase;
    }

    /// The input `key`, or null.
    pub fn input(case: *const Case, key: []const u8) ?*const Value {
        assert(key.len > 0);
        assert(case.inputs_count <= inputs_max);
        for (case.inputs[0..case.inputs_count]) |*entry| {
            if (std.mem.eql(u8, entry.key, key)) return &entry.value;
        }
        return null;
    }

    /// The byte string input `key`, decoded into `target`. Upstream: `Case::bytes`.
    pub fn bytes(case: *const Case, key: []const u8, target: []u8) ![]u8 {
        assert(key.len > 0);
        const value = case.input(key) orelse return error.InputMissing;
        const result = try value.decode(target);
        assert(result.len <= target.len);
        return result;
    }

    /// The integer input `key`. Upstream: `int` in `ethlib.rs`.
    pub fn integer(case: *const Case, key: []const u8) !u64 {
        assert(key.len > 0);
        const value = case.input(key) orelse return error.InputMissing;
        if (value.* != .integer) return error.NotInteger;
        return value.integer;
    }
};

/// Every case of one handler, in the order the directory lists them. Upstream: `cases`.
pub const Cases = struct {
    gpa: std.mem.Allocator,
    dir: std.Io.Dir,
    iterator: std.Io.Dir.Iterator,
    /// The handler's directory under `vectors/`.
    handler_path: []const u8,
    /// The text of the case `next` returned last, which that case points into.
    text: ?[]u8,
    /// The case `next` returned last.
    current: Named,
    name_buffer: [name_bytes_max]u8,
    entries_count: u32,

    pub const Named = struct { name: []const u8, case: Case };

    pub fn open(cases: *Cases, gpa: std.mem.Allocator, handler_path: []const u8) !void {
        assert(handler_path.len > 0);
        assert(handler_path[0] != '/');
        var path_buffer: [path_bytes_max]u8 = undefined;
        const path = try std.fmt.bufPrint(&path_buffer, "{s}/{s}", .{
            build_options.vectors_path, handler_path,
        });
        const dir = try std.Io.Dir.cwd().openDir(std.testing.io, path, .{ .iterate = true });
        cases.* = .{
            .gpa = gpa,
            .dir = dir,
            .iterator = dir.iterate(),
            .handler_path = handler_path,
            .text = null,
            .current = undefined,
            .name_buffer = undefined,
            .entries_count = 0,
        };
    }

    pub fn close(cases: *Cases) void {
        assert(cases.entries_count <= entries_max);
        assert(cases.handler_path.len > 0);
        if (cases.text) |text| cases.gpa.free(text);
        cases.text = null;
        cases.dir.close(std.testing.io);
    }

    /// The next case, or null after the last. The case is valid until the call after.
    pub fn next(cases: *Cases) !?*const Named {
        assert(cases.entries_count <= entries_max);
        if (cases.text) |text| cases.gpa.free(text);
        cases.text = null;

        // A handler holds its cases, one directory each, and a `format.md`.
        const name = for (0..entries_max + 1) |_| {
            const entry = try cases.iterator.next(std.testing.io) orelse return null;
            if (cases.entries_count == entries_max) return error.TooManyEntries;
            cases.entries_count += 1;
            if (entry.kind != .directory) continue;
            if (entry.name.len > name_bytes_max) return error.NameTooLong;
            @memcpy(cases.name_buffer[0..entry.name.len], entry.name);
            break cases.name_buffer[0..entry.name.len];
        } else return error.TooManyEntries;
        assert(name.len > 0);
        assert(name.len <= name_bytes_max);

        var path_buffer: [path_bytes_max]u8 = undefined;
        const path = try std.fmt.bufPrint(&path_buffer, "{s}/{s}/data.yaml", .{
            cases.handler_path, name,
        });
        const text = try vectors.read(cases.gpa, path);
        cases.text = text;
        cases.current.name = name;
        try cases.current.case.parse(text);
        return &cases.current;
    }
};

test "yaml_subset: a case parses, and only in its fixed shape" {
    const text =
        \\input:
        \\  seed: '0x0b30'
        \\  leaf_index: 65536
        \\output: '0x00ff10'
        \\
    ;
    var case: Case = undefined;
    try case.parse(text);
    try std.testing.expectEqual(2, case.inputs_count);
    var buffer: [4]u8 = undefined;
    try std.testing.expectEqualSlices(u8, &.{ 0x0b, 0x30 }, try case.bytes("seed", &buffer));
    try std.testing.expectEqual(65536, try case.integer("leaf_index"));
    try std.testing.expectEqual(3, try case.output.bytes_count());
    try case.output.expect_bytes(&.{ 0x00, 0xff, 0x10 });
    try std.testing.expectError(error.TestExpectedEqual, case.output.expect_bytes(&.{ 0, 0xff }));
    try std.testing.expectError(error.InputMissing, case.integer("message"));
    try std.testing.expectError(error.NotInteger, case.integer("seed"));
    try std.testing.expectError(error.NotBytes, case.bytes("leaf_index", &buffer));

    try case.parse("input:\noutput: null");
    try std.testing.expect(case.output == .null);
    try case.parse("input:\noutput: true\n");
    try std.testing.expect(case.output.boolean);
    try case.parse("input:\noutput: false\n");
    try std.testing.expect(!case.output.boolean);
    const empty = try Value.parse("'0x'");
    try std.testing.expectEqual(0, try empty.bytes_count());

    const rejected = [_][]const u8{
        "",
        "inputs:\noutput: null\n",
        "input:\n",
        "input:\n  seed: '0x00'\n",
        "input:\noutput: null\nmore: 1\n",
        "input:\noutput: null\n\n",
        "input:\n seed: '0x00'\noutput: null\n",
        "input:\n  seed: '0x00'\n  seed: '0x01'\noutput: null\n",
        "input:\n  seed:'0x00'\noutput: null\n",
        "input:\n  seed: '0x0'\noutput: null\n",
        "input:\n  seed: '00'\noutput: null\n",
        "input:\n  seed: '0xzz'\noutput: null\n",
        "input:\n  seed: 0x00\noutput: null\n",
        "input:\n  seed: -1\noutput: null\n",
        "input:\n  seed: 18446744073709551616\noutput: null\n",
        "input:\n  a: 1\n  b: 1\n  c: 1\n  d: 1\n  e: 1\noutput: null\n",
        "input:\noutput: yes\n",
        "input:\noutput:  null\n",
    };
    for (rejected) |bad| {
        if (case.parse(bad)) |_| {
            std.debug.print("accepted: {s}\n", .{bad});
            return error.TestUnexpectedResult;
        } else |_| {}
    }
}

test "yaml_subset: every case of a handler is read once" {
    var cases: Cases = undefined;
    try cases.open(std.testing.allocator, "upstream/lean_xmss/ethlib/signature_index");
    defer cases.close();
    var count: u32 = 0;
    var bytes_sum: u64 = 0;
    while (try cases.next()) |named| : (count += 1) {
        try std.testing.expect(std.mem.startsWith(u8, named.name, "signature_index_"));
        bytes_sum += try named.case.input("signature").?.bytes_count();
    }
    try std.testing.expectEqual(8, count);
    // Six signatures of 2404 bytes, one a byte short and one a byte long.
    try std.testing.expectEqual(8 * 2404, bytes_sum);
}
