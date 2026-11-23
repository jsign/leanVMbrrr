//! Names, interned: every identifier, string literal and generated name the compiler handles is a
//! `Sym`, an index into one table of its text. Two names are equal exactly when their symbols
//! are, so the lowering compares and hashes integers where upstream compares `String`s.

const std = @import("std");
const stdx = @import("../stdx.zig");
const map_file = @import("map.zig");
const stack_file = @import("stack.zig");
const assert = stdx.assert;

pub const Sym = u32;
pub const Error = map_file.Error;

pub const Span = struct { start: u32, len: u32 };
const empty_slot = std.math.maxInt(u32);

pub const Symbols = struct {
    bytes: stack_file.Stack(u8),
    spans: stack_file.Stack(Span),
    /// Open addressing by the text's hash; a slot holds a symbol or `empty_slot`.
    slots: []u32,

    pub fn init(
        target: *Symbols,
        allocator: std.mem.Allocator,
        options: struct { count_max: u32, bytes_max: u32, exhausted: *map_file.Exhausted },
    ) error{OutOfMemory}!void {
        assert(options.count_max > 0);
        assert(options.bytes_max > 0);
        try target.bytes.init(allocator, .{
            .count_max = options.bytes_max,
            .limit = "name_bytes_max",
            .exhausted = options.exhausted,
        });
        try target.spans.init(allocator, .{
            .count_max = options.count_max,
            .limit = "names_max",
            .exhausted = options.exhausted,
        });
        const slots = std.math.ceilPowerOfTwoAssert(u32, options.count_max * 2);
        target.slots = try allocator.alloc(u32, slots);
        @memset(target.slots, empty_slot);
        assert(target.slots.len >= 2 * options.count_max);
        assert(target.spans.count == 0);
    }

    pub fn text(symbols: *const Symbols, sym: Sym) []const u8 {
        assert(sym < symbols.spans.count);
        const span = symbols.spans.items[sym];
        assert(span.start + span.len <= symbols.bytes.count);
        return symbols.bytes.items[span.start..][0..span.len];
    }

    /// The symbol of `name`, interned on first sight.
    pub fn intern(symbols: *Symbols, name: []const u8) Error!Sym {
        const mask: u32 = @intCast(symbols.slots.len - 1);
        var slot: u32 = @intCast(std.hash.Wyhash.hash(0, name) & mask);
        for (0..symbols.slots.len) |_| {
            const sym = symbols.slots[slot];
            if (sym == empty_slot) break;
            if (std.mem.eql(u8, symbols.text(sym), name)) return sym;
            slot = (slot + 1) & mask;
        } else unreachable;
        if (symbols.spans.count == symbols.spans.items.len) {
            return symbols.spans.exhausted.fail(symbols.spans.limit);
        }
        const start = try symbols.bytes.append_slice(name);
        const sym = symbols.spans.count;
        try symbols.spans.push(.{ .start = start, .len = @intCast(name.len) });
        symbols.slots[slot] = sym;
        assert(std.mem.eql(u8, symbols.text(sym), name));
        assert(symbols.spans.count <= symbols.slots.len / 2);
        return sym;
    }

    /// The symbol of `name` if it was ever interned.
    pub fn find(symbols: *const Symbols, name: []const u8) ?Sym {
        assert(symbols.spans.count <= symbols.spans.items.len);
        const mask: u32 = @intCast(symbols.slots.len - 1);
        var slot: u32 = @intCast(std.hash.Wyhash.hash(0, name) & mask);
        for (0..symbols.slots.len) |_| {
            const sym = symbols.slots[slot];
            if (sym == empty_slot) return null;
            if (std.mem.eql(u8, symbols.text(sym), name)) return sym;
            slot = (slot + 1) & mask;
        }
        assert(symbols.spans.count < symbols.slots.len);
        return null;
    }

    /// The symbol of a name `print` formats (`__loop3`, `f__L1_G2`).
    pub fn intern_format(
        symbols: *Symbols,
        comptime format: []const u8,
        arguments: anytype,
    ) Error!Sym {
        var buffer: [512]u8 = undefined;
        const name = std.fmt.bufPrint(&buffer, format, arguments) catch {
            return symbols.spans.exhausted.fail("generated_name_bytes_max");
        };
        assert(name.len <= buffer.len);
        assert(name.len > 0);
        return symbols.intern(name);
    }
};
