//! What every phase of the compiler shares: the node arenas, the names, the message of the error
//! a program raises, and the scratch stacks of the walks that replace upstream's recursion.
//!
//! A program that does not compile is an operating error: `fail` writes upstream's message and
//! returns `error.Failed`. A program too large for the storage is `error.LimitExceeded`, and
//! `exhausted` names the limit.
//!
//! Upstream: the `Result<_, String>` of `crates/zkdsl_compiler/src/parser.rs` and the panics of
//! `lower.rs`'s `fail`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const ast = @import("ast.zig");
const map_file = @import("map.zig");
const symbols_file = @import("symbols.zig");
const assert = stdx.assert;
const Sym = ast.Sym;
const Stack = ast.Stack;

pub const Error = error{ Failed, LimitExceeded };

/// The longest error message kept; a longer one is cut.
pub const message_bytes_max = 8192;

/// The names the compiler looks for, interned once.
pub const Names = struct {
    main: Sym,
    gen: Sym,
    const_: Sym,
    addr: Sym,
    len: Sym,
    range: Sym,
    match_: Sym,
    keccak: Sym,
    keccak_cells: Sym,
    hint_log2_ceil: Sym,
    heap_buf: Sym,
    stack_buf: Sym,
    jump_tables: Sym,
    empty: Sym,
};

pub const Context = struct {
    nodes: ast.Nodes,
    symbols: symbols_file.Symbols,
    exhausted: map_file.Exhausted,
    names: Names,
    message: [message_bytes_max]u8,
    message_len: u32,
    /// The pure walks' stacks: node indexes, and the values they compute.
    walk: Stack(u32),
    walk_values: Stack(?u128),

    pub fn fail(context: *Context, comptime format: []const u8, arguments: anytype) Error {
        var writer: std.Io.Writer = .fixed(&context.message);
        writer.print(format, arguments) catch {};
        context.message_len = @intCast(writer.end);
        assert(context.message_len <= message_bytes_max);
        assert(context.message_len > 0 or format.len == 0);
        return error.Failed;
    }

    /// The message of the last `fail`.
    pub fn message_text(context: *const Context) []const u8 {
        assert(context.message_len <= message_bytes_max);
        assert(context.message.len == message_bytes_max);
        return context.message[0..context.message_len];
    }

    /// Prefix the message with `line N: `, unless it already names a line. Upstream: `locate`.
    pub fn locate(context: *Context, line: u64) void {
        const old = context.message[0..context.message_len];
        if (std.mem.startsWith(u8, old, "line ")) return;
        var prefix_buffer: [32]u8 = undefined;
        const prefix = std.fmt.bufPrint(&prefix_buffer, "line {d}: ", .{line}) catch unreachable;
        const kept = @min(old.len, message_bytes_max - prefix.len);
        std.mem.copyBackwards(u8, context.message[prefix.len..][0..kept], old[0..kept]);
        @memcpy(context.message[0..prefix.len], prefix);
        context.message_len = @intCast(prefix.len + kept);
        assert(std.mem.startsWith(u8, context.message[0..context.message_len], "line "));
        assert(context.message_len <= message_bytes_max);
    }

    pub fn text(context: *const Context, sym: Sym) []const u8 {
        const result = context.symbols.text(sym);
        assert(sym < context.symbols.spans.count);
        assert(result.len < 1 << 32);
        return result;
    }

    pub fn intern(context: *Context, name: []const u8) Error!Sym {
        const result = try context.symbols.intern(name);
        assert(result < context.symbols.spans.count);
        assert(std.mem.eql(u8, context.symbols.text(result), name));
        return result;
    }

    pub fn intern_names(context: *Context) Error!void {
        context.names = .{
            .main = try context.intern("main"),
            .gen = try context.intern("GEN"),
            .const_ = try context.intern("const"),
            .addr = try context.intern("addr"),
            .len = try context.intern("len"),
            .range = try context.intern("range"),
            .match_ = try context.intern("match"),
            .keccak = try context.intern("keccak"),
            .keccak_cells = try context.intern("keccak_cells"),
            .hint_log2_ceil = try context.intern("hint_log2_ceil"),
            .heap_buf = try context.intern("HeapBuf"),
            .stack_buf = try context.intern("StackBuf"),
            .jump_tables = try context.intern("__jump_tables"),
            .empty = try context.intern(" "),
        };
        assert(context.names.main != context.names.gen);
        assert(context.symbols.spans.count >= 14);
    }
};
