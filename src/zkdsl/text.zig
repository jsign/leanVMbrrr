//! Reading structure out of a line: where it ends, where an operator sits. One rule governs it,
//! upstream's: a string literal is one opaque token, and every scan goes through `Depth0`, which
//! skips bracketed and quoted text.
//!
//! Upstream reads characters, and its identifier and whitespace tests are Unicode's. Here they
//! are ASCII's: a byte past 0x7F is neither a letter nor a space. Programs are ASCII outside their
//! comments, which are stripped before any of this runs.
//!
//! Upstream: `crates/zkdsl_compiler/src/parser/expr.rs` (its scanning helpers).

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const assert = stdx.assert;

/// The bytes of `s` that sit outside every `(...)`/`[...]` group and every string literal, with
/// their index. Brackets themselves are never yielded. Upstream: `depth0`.
pub const Depth0 = struct {
    s: []const u8,
    at: u32 = 0,
    depth: i32 = 0,
    in_string: bool = false,

    pub fn next(scan: *Depth0) ?u32 {
        assert(scan.at <= scan.s.len);
        while (scan.at < scan.s.len) {
            const i = scan.at;
            const c = scan.s[i];
            scan.at += 1;
            if (scan.in_string) {
                scan.in_string = c != '"';
                continue;
            }
            switch (c) {
                '"' => scan.in_string = true,
                '(', '[' => scan.depth += 1,
                ')', ']' => scan.depth -= 1,
                else => if (scan.depth == 0) return i,
            }
        }
        assert(scan.at == scan.s.len);
        return null;
    }
};

pub fn is_space(c: u8) bool {
    const result = c == ' ' or c == '\t' or c == '\n' or c == '\r' or c == 0x0B or c == 0x0C;
    assert(!result or c < 0x80);
    return result;
}

pub fn is_alphanumeric(c: u8) bool {
    const result = std.ascii.isAlphanumeric(c);
    assert(!result or c < 0x80);
    return result;
}

/// Upstream: `str::trim`.
pub fn trim(s: []const u8) []const u8 {
    var start: u32 = 0;
    var end: u32 = @intCast(s.len);
    while (start < end and is_space(s[start])) start += 1;
    while (end > start and is_space(s[end - 1])) end -= 1;
    assert(start <= end);
    assert(end <= s.len);
    return s[start..end];
}

/// Upstream: `str::trim_start`.
pub fn trim_start(s: []const u8) []const u8 {
    var start: u32 = 0;
    while (start < s.len and is_space(s[start])) start += 1;
    assert(start <= s.len);
    assert(start == s.len or !is_space(s[start]));
    return s[start..];
}

pub fn trim_end(s: []const u8) []const u8 {
    var end: u32 = @intCast(s.len);
    while (end > 0 and is_space(s[end - 1])) end -= 1;
    assert(end <= s.len);
    assert(end == 0 or !is_space(s[end - 1]));
    return s[0..end];
}

pub fn starts_with(s: []const u8, prefix: []const u8) bool {
    assert(prefix.len > 0);
    assert(s.len < 1 << 32);
    return std.mem.startsWith(u8, s, prefix);
}

pub fn ends_with(s: []const u8, suffix: []const u8) bool {
    assert(suffix.len > 0);
    assert(s.len < 1 << 32);
    return std.mem.endsWith(u8, s, suffix);
}

pub fn strip_prefix(s: []const u8, prefix: []const u8) ?[]const u8 {
    assert(s.len < 1 << 32);
    if (!starts_with(s, prefix)) return null;
    assert(s.len >= prefix.len);
    return s[prefix.len..];
}

pub fn strip_suffix(s: []const u8, suffix: []const u8) ?[]const u8 {
    assert(s.len < 1 << 32);
    if (!ends_with(s, suffix)) return null;
    assert(s.len >= suffix.len);
    return s[0 .. s.len - suffix.len];
}

/// A split of `s` in two around an operator.
pub const Halves = struct { left: []const u8, right: []const u8 };

/// Split `s` once at the first top-level occurrence of `op`. Upstream: `split_once_top`.
pub fn split_once_top(s: []const u8, op: []const u8) ?Halves {
    assert(op.len > 0);
    var scan: Depth0 = .{ .s = s };
    while (scan.next()) |i| {
        if (std.mem.startsWith(u8, s[i..], op)) {
            assert(i + op.len <= s.len);
            return .{ .left = s[0..i], .right = s[i + op.len ..] };
        }
    }
    return null;
}

/// The byte offsets of the top-level `separator`s of `s`, into `target`, and their count; null
/// when there are more than `target` holds. Upstream: `split_top`, as cut points.
pub fn split_points(s: []const u8, separator: u8, target: []u32) ?u32 {
    assert(separator != '"');
    var count: u32 = 0;
    var scan: Depth0 = .{ .s = s };
    while (scan.next()) |i| {
        if (s[i] != separator) continue;
        if (count == target.len) return null;
        target[count] = i;
        count += 1;
    }
    assert(count <= target.len);
    return count;
}

/// Part `index` of `s` cut at `points` (`points.len + 1` parts).
pub fn part(s: []const u8, points: []const u32, index: u32) []const u8 {
    assert(index <= points.len);
    const start: u32 = if (index == 0) 0 else points[index - 1] + 1;
    const end: u32 = if (index == points.len) @intCast(s.len) else points[index];
    assert(start <= end);
    return s[start..end];
}

/// Split on a top-level bare `=`: not part of `==`, not the tail of a comparison or of a compound
/// assignment. Upstream: `split_assign`.
pub fn split_assign(s: []const u8) ?Halves {
    assert(s.len < 1 << 32);
    var scan: Depth0 = .{ .s = s };
    while (scan.next()) |i| {
        if (s[i] != '=') continue;
        if (i + 1 < s.len and s[i + 1] == '=') continue;
        if (i > 0) switch (s[i - 1]) {
            '=', '<', '>', '!', '+', '-', '*', '/', '%' => continue,
            else => {},
        };
        assert(i < s.len);
        return .{ .left = s[0..i], .right = s[i + 1 ..] };
    }
    return null;
}

/// An augmented assignment `lhs OP= rhs`, for OP in `+ - * // %`.
pub const Augmented = struct { left: []const u8, op: []const u8, right: []const u8 };

pub const AugmentedResult = union(enum) {
    none,
    augmented: Augmented,
    /// The spelling exists in Python and not here: the message.
    unsupported: []const u8,
};

/// Upstream: `split_aug`.
pub fn split_aug(s: []const u8) AugmentedResult {
    assert(s.len < 1 << 32);
    var scan: Depth0 = .{ .s = s };
    while (scan.next()) |i| {
        if (s[i] != '=') continue;
        if (i == 0) return .none;
        if (i + 1 < s.len and s[i + 1] == '=') return .none;
        switch (s[i - 1]) {
            '=', '<', '>', '!' => return .none,
            else => {},
        }
        const before_previous: ?u8 = if (i >= 2) s[i - 2] else null;
        const op: []const u8, const length: u32 = switch (s[i - 1]) {
            '+' => .{ "+", 1 },
            '-' => .{ "-", 1 },
            '%' => .{ "%", 1 },
            '*' => if (before_previous == '*')
                return .{ .unsupported = "`**=` is not supported; write `x = x ** k`" }
            else
                .{ "*", 1 },
            '/' => if (before_previous == '/') .{
                "//",
                2,
            } else return .{ .unsupported = "`/=` is not " ++
                "supported; `/` is runtime field division, so write `x = x / y` (or " ++
                "`//=` for the " ++
                "compile-time floor division)" },
            else => return .none,
        };
        assert(i >= length);
        return .{ .augmented = .{
            .left = trim(s[0 .. i - length]),
            .op = op,
            .right = trim(s[i + 1 ..]),
        } };
    }
    return .none;
}

/// The inside of a `name(...)` call spanning the trimmed `line`, or null. Upstream: the part of
/// `call_args` before its `split_top`.
pub fn call_inside(line: []const u8, name: []const u8) ?[]const u8 {
    assert(line.len < 1 << 32);
    assert(name.len < 1 << 32);
    const after_name = strip_prefix(trim(line), name) orelse return null;
    const after_open = strip_prefix(after_name, "(") orelse return null;
    return strip_suffix(after_open, ")");
}

/// The contents of a `"..."` string literal. Upstream: `string_lit`.
pub fn string_literal(s: []const u8) ?[]const u8 {
    assert(s.len < 1 << 32);
    const after = strip_prefix(trim(s), "\"") orelse return null;
    return strip_suffix(after, "\"");
}

/// `raw` without its trailing comment; a `#` inside a string literal is part of it.
/// Upstream: `strip_comment`.
pub fn strip_comment(raw: []const u8) []const u8 {
    var in_string = false;
    for (raw, 0..) |c, i| {
        switch (c) {
            '"' => in_string = !in_string,
            '#' => if (!in_string) return raw[0..i],
            else => {},
        }
    }
    assert(raw.len < 1 << 32);
    return raw;
}

/// First ASCII control character in `raw` other than `\t`, if any.
pub fn ascii_control_char(raw: []const u8) ?u8 {
    assert(raw.len < 1 << 32);
    for (raw) |c| {
        if ((c < 0x20 or c == 0x7F) and c != '\t') return c;
    }
    return null;
}

/// First string syntax on a comment-free line that Python reads otherwise, if any.
/// Upstream: `python_string_mismatch`.
pub fn python_string_mismatch(line: []const u8) ?[]const u8 {
    assert(line.len < 1 << 32);
    var in_str = false;
    for (line, 0..) |c, i| {
        if (c == '\\') return "a backslash, which Python reads as an escape";
        if (in_str) {
            in_str = c != '"';
            continue;
        }
        switch (c) {
            '\'' => return "a `'`, which opens a string in Python",
            '"' => {
                if (ends_with(trim_end(line[0..i]), "\"")) {
                    return "two string literals in a row, which Python reads as one " ++
                        "(`\"\"\"` opens a triple-quoted one)";
                }
                if (i > 0 and (is_alphanumeric(line[i - 1]) or line[i - 1] == '_')) {
                    return "a string prefix, which changes how Python reads the string " ++
                        "(`f\"{e}\"` evaluates `e`)";
                }
                in_str = true;
            },
            else => {},
        }
    }
    return null;
}

/// First non-ASCII UTF-8 character on a comment-free line outside string literals, as a slice.
/// Upstream: `non_ascii_code`.
pub fn non_ascii_code(line: []const u8) ?[]const u8 {
    assert(line.len < 1 << 32);
    var in_str = false;
    var i: u32 = 0;
    while (i < line.len) {
        const b = line[i];
        if (b < 0x80) {
            if (b == '"') in_str = !in_str;
            i += 1;
            continue;
        }
        const seq_len: u32 = std.unicode.utf8ByteSequenceLength(b) catch 1;
        const end: u32 = @min(@as(u32, @intCast(line.len)), i + seq_len);
        if (!in_str) return line[i..end];
        i = end;
    }
    assert(i == line.len);
    return null;
}

/// The first top-level comparison operator in `s`. Upstream: `top_level_cmp`.
pub fn top_level_cmp(s: []const u8) ?[]const u8 {
    assert(s.len < 1 << 32);
    var scan: Depth0 = .{ .s = s };
    while (scan.next()) |i| {
        const eq = i + 1 < s.len and s[i + 1] == '=';
        switch (s[i]) {
            '=' => if (eq) return "==",
            '!' => if (eq) return "!=",
            '<' => return if (eq) "<=" else "<",
            '>' => return if (eq) ">=" else ">",
            else => {},
        }
    }
    return null;
}

/// A plain identifier: starts with a letter or `_`, then letters, digits and `_`.
/// Upstream: `is_ident`.
pub fn is_ident(s: []const u8) bool {
    assert(s.len < 1 << 32);
    if (s.len == 0) return false;
    if (!(std.ascii.isAlphabetic(s[0]) or s[0] == '_')) return false;
    for (s) |c| {
        if (!(is_alphanumeric(c) or c == '_')) return false;
    }
    assert(s.len > 0);
    return true;
}

/// Every byte a letter, a digit or `_` (empty included).
pub fn is_word(s: []const u8) bool {
    for (s) |c| {
        if (!(is_alphanumeric(c) or c == '_')) return false;
    }
    assert(s.len < 1 << 32);
    return true;
}

/// Whether the leading call spans the whole of `s`. Upstream: `whole_call` of `parser.rs`.
pub fn whole_call(s: []const u8) bool {
    assert(s.len < 1 << 32);
    const open = std.mem.indexOfScalar(u8, s, '(') orelse return false;
    const inner = s[open + 1 ..];
    var depth: i32 = 0;
    var in_string = false;
    for (inner, 0..) |c, i| {
        if (in_string) {
            in_string = c != '"';
            continue;
        }
        switch (c) {
            '"' => in_string = true,
            '(', '[' => depth += 1,
            ')', ']' => {
                depth -= 1;
                if (depth < 0) return i + 1 == inner.len;
            },
            else => {},
        }
    }
    assert(depth >= 0);
    return false;
}

/// The inside of a `const(...)` wrapping the whole of `s`. Upstream: `strip_const_wrapper`.
pub fn strip_const_wrapper(s: []const u8) ?[]const u8 {
    assert(s.len < 1 << 32);
    const after = strip_prefix(trim(s), "const(") orelse return null;
    const inner = strip_suffix(after, ")") orelse return null;
    var depth: i32 = 0;
    for (inner) |c| {
        switch (c) {
            '(', '[' => depth += 1,
            ')', ']' => {
                depth -= 1;
                if (depth < 0) return null;
            },
            else => {},
        }
    }
    assert(depth >= 0);
    return inner;
}

/// Rust's `u128::from_str` on what `parse_expr` hands it: decimal digits, an optional leading
/// `+`, no overflow.
pub fn parse_u128(s: []const u8) ?u128 {
    assert(s.len < 1 << 32);
    const digits = if (s.len > 0 and s[0] == '+') s[1..] else s;
    if (digits.len == 0) return null;
    var value: u128 = 0;
    for (digits) |c| {
        if (c < '0' or c > '9') return null;
        value = std.math.mul(u128, value, 10) catch return null;
        value = std.math.add(u128, value, c - '0') catch return null;
    }
    assert(digits.len > 0);
    return value;
}

/// Whether `s` is non-empty and consists solely of ASCII decimal digits.
pub fn is_digits(s: []const u8) bool {
    assert(s.len < 1 << 32);
    if (s.len == 0) return false;
    for (s) |c| {
        if (c < '0' or c > '9') return false;
    }
    return true;
}

/// The word whose bits a decimal integer below `2^192` spells, `c0` its low 64 bits.
/// Upstream: `field::parse_word`.
pub fn parse_word(s: []const u8) ?field.E {
    assert(s.len < 1 << 32);
    if (s.len == 0) return null;
    var limbs = [3]u64{ 0, 0, 0 };
    for (s) |c| {
        if (c < '0' or c > '9') return null;
        var carry: u128 = c - '0';
        for (&limbs) |*limb| {
            const v = @as(u128, limb.*) * 10 + carry;
            limb.* = @truncate(v);
            carry = v >> 64;
        }
        if (carry != 0) return null;
    }
    return .{ .c0 = limbs[0], .c1 = limbs[1], .c2 = limbs[2] };
}

/// The decimal integer whose bits spell a word: the inverse of `parse_word`.
/// Upstream: `field::decimal` / `word_literal`.
pub fn word_decimal(w: field.E, buffer: *[64]u8) []const u8 {
    const chunk_base: u128 = 10_000_000_000_000_000_000;
    var limbs = [3]u64{ w.c2, w.c1, w.c0 };
    var chunks: [4]u128 = undefined;
    var count: u32 = 0;
    for (0..4) |_| {
        var rem: u128 = 0;
        for (&limbs) |*limb| {
            const v = (rem << 64) | @as(u128, limb.*);
            limb.* = @intCast(v / chunk_base);
            rem = v % chunk_base;
        }
        chunks[count] = rem;
        count += 1;
        if (limbs[0] == 0 and limbs[1] == 0 and limbs[2] == 0) break;
    }
    assert(count >= 1 and count <= 4);
    var writer: std.Io.Writer = .fixed(buffer);
    count -= 1;
    writer.print("{d}", .{chunks[count]}) catch unreachable;
    while (count > 0) {
        count -= 1;
        writer.print("{d:0>19}", .{chunks[count]}) catch unreachable;
    }
    assert(writer.end > 0);
    return writer.buffered();
}

test "zkdsl: the line scanners skip brackets and strings" {
    const halves = split_once_top("f(a == b) == \"x==y\" == c", "==").?;
    try std.testing.expectEqualStrings("f(a == b) ", halves.left);
    try std.testing.expectEqualStrings(" \"x==y\" == c", halves.right);
    var points: [4]u32 = undefined;
    const count = split_points("a, f(b, c), \"d,e\"", ',', &points).?;
    try std.testing.expectEqual(2, count);
    try std.testing.expectEqualStrings(" f(b, c)", part("a, f(b, c), \"d,e\"", points[0..2], 1));
    try std.testing.expectEqual(null, split_assign("x != y"));
    try std.testing.expectEqualStrings("x ", split_assign("x = y").?.left);
    try std.testing.expectEqualStrings("//", split_aug("x //= 2").augmented.op);
    try std.testing.expect(split_aug("x /= 2") == .unsupported);
    try std.testing.expectEqualStrings("a ", strip_comment("a # \"b"));
    try std.testing.expect(whole_call("f(\")\")"));
    try std.testing.expect(!whole_call("f(a) * g(b)"));
    try std.testing.expectEqual(null, parse_u128("340282366920938463463374607431768211456"));
    try std.testing.expectEqual(5, parse_u128("+5").?);
    const two_128 = parse_word("340282366920938463463374607431768211456").?;
    try std.testing.expect(two_128.equal(.{ .c0 = 0, .c1 = 0, .c2 = 1 }));
    var buf: [64]u8 = undefined;
    try std.testing.expectEqualStrings(
        "340282366920938463463374607431768211456",
        word_decimal(two_128, &buf),
    );
    const max192: field.E = .{
        .c0 = std.math.maxInt(u64),
        .c1 = std.math.maxInt(u64),
        .c2 = std.math.maxInt(u64),
    };
    try std.testing.expect(parse_word(word_decimal(max192, &buf)).?.equal(max192));
    try std.testing.expectEqual(
        null,
        parse_word("6277101735386680763835789423207666416102355444464034512896"),
    );
}
