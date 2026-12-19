//! What every `lpq_*` function shares: its status, the calling thread's last error, the checks of
//! its arguments, and the handles and buffers it hands out.
//!
//! The C ABI is the one place that allocates at run time: a handle or a buffer is the caller's
//! until it gives it back. All of it comes from `allocator`, here only.
//!
//! An error a caller can cause, such as a null pointer or a wrong length, returns status 1 with a
//! message, as upstream's do. A failed assertion is a bug in this library, and crashes, as Tiger
//! Style wants: nothing here unwinds into the caller.
//!
//! Upstream: `bindings/native/src/lib.rs` (`LpqBuffer`, `LAST_ERROR`, `ffi`, `bytes`, `bytes32`,
//! `records`, `handle`, `put_handle`, `put_buffer`, `destroy`).

const std = @import("std");
const builtin = @import("builtin");
const stdx = @import("../stdx.zig");
const assert = stdx.assert;

pub const status_ok: i32 = 0; // Upstream: LPQ_OK.
pub const status_error: i32 = 1; // Upstream: LPQ_ERROR.
/// Upstream returns it when Rust caught a panic. Here only randomness that the system cannot give
/// returns it, where upstream panics.
pub const status_panic: i32 = 2; // Upstream: LPQ_PANIC.

/// The one allocator of the C ABI for caller-owned handles and buffers. Tests take the testing
/// allocator, so a handle or a buffer a test does not free fails it.
pub const allocator: std.mem.Allocator = if (builtin.is_test)
    std.testing.allocator
else if (builtin.link_libc)
    std.heap.c_allocator
else
    std.heap.smp_allocator;

/// The allocator for process-lifetime singletons, kept outside test leak tracking.
pub const process_allocator: std.mem.Allocator = if (builtin.link_libc)
    std.heap.c_allocator
else
    std.heap.smp_allocator;

/// The `Io` behind the handles' mutexes and the secret keys' randomness. A library called from C
/// has no `main` to choose one, and these use none of its concurrency.
pub fn io() std.Io {
    return std.Io.Threaded.global_single_threaded.io();
}

/// Why an `lpq_*` function failed. The message is already in the thread's last error.
pub const Error = error{
    /// Status 1.
    Failed,
    /// Status 2.
    Panicked,
};

/// The longest message the last error holds. A message too long for it is cut at a character
/// boundary.
pub const last_error_bytes_max = 16 << 10;

threadlocal var last_error_buffer: [last_error_bytes_max]u8 = undefined;
threadlocal var last_error_length: u32 = 0;

/// The calling thread's last error. Upstream: `LAST_ERROR`.
pub fn last_error() []const u8 {
    assert(last_error_length <= last_error_bytes_max);
    return last_error_buffer[0..last_error_length];
}

/// A message being written into the last error.
pub const Message = struct {
    writer: std.Io.Writer,

    pub fn init() Message {
        const message: Message = .{ .writer = .fixed(&last_error_buffer) };
        assert(message.writer.end == 0);
        assert(message.writer.buffer.len == last_error_bytes_max);
        return message;
    }

    pub fn print(message: *Message, comptime format: []const u8, arguments: anytype) void {
        comptime assert(format.len > 0);
        // A message too long for the buffer is cut, which `finish` makes valid UTF-8 again.
        message.writer.print(format, arguments) catch {};
        assert(message.writer.end <= last_error_bytes_max);
    }

    /// Keeps the message as the last error, and fails with it.
    pub fn finish(message: *Message) error{Failed} {
        const written = message.writer.buffered();
        assert(written.len <= last_error_bytes_max);
        last_error_length = @intCast(utf8_prefix(written));
        assert(last_error_length <= written.len);
        return error.Failed;
    }
};

/// Fails with a message. Upstream: `Err(format!(...))` in `ffi`.
pub fn fail(comptime format: []const u8, arguments: anytype) error{Failed} {
    comptime assert(format.len > 0);
    var message: Message = .init();
    message.print(format, arguments);
    const result = message.finish();
    assert(last_error_length > 0);
    return result;
}

/// Makes a message the last error, without failing.
fn set_last_error(comptime format: []const u8, arguments: anytype) void {
    var message: Message = .init();
    message.print(format, arguments);
    message.finish() catch {};
    assert(last_error_length > 0);
}

/// The longest prefix of `bytes`, a valid message cut anywhere, that ends on a whole character.
fn utf8_prefix(text: []const u8) u64 {
    assert(text.len <= last_error_bytes_max);
    if (std.unicode.utf8ValidateSlice(text)) return text.len;
    // A cut leaves at most three bytes of a character behind.
    var end: u64 = text.len;
    for (0..4) |_| {
        if (end == 0) break;
        end -= 1;
        if (std.unicode.utf8ValidateSlice(text[0..@intCast(end)])) return end;
    }
    return 0;
}

/// The status of a call, with its last error: empty on success, as upstream's `ffi` leaves it.
/// Upstream: `ffi`.
pub fn status(result: Error!void) i32 {
    if (result) |_| {
        last_error_length = 0;
        return status_ok;
    } else |err| switch (err) {
        error.Failed => {
            assert(last_error_length <= last_error_bytes_max);
            return status_error;
        },
        error.Panicked => {
            set_last_error("native lean-pq operation panicked", .{});
            return status_panic;
        },
    }
}

/// A buffer the library hands out, which the caller frees with `lpq_buffer_free`. `len` is C's
/// `size_t`, 64 bits on every target this library builds for. Upstream: `LpqBuffer`.
pub const Buffer = extern struct {
    data: ?[*]u8,
    len: u64,
};

comptime {
    assert(@sizeOf(usize) == @sizeOf(u64));
    assert(@sizeOf(Buffer) == 16);
}

/// The data of an empty buffer: never null, never dereferenced, as Rust's dangling pointer of an
/// empty boxed slice.
const empty_data: [*]u8 = @ptrFromInt(1);

/// Fails on an allocation the system refused. Upstream aborts the process there.
pub fn out_of_memory(bytes_count: u64) error{Failed} {
    assert(bytes_count > 0);
    return fail("memory allocation of {d} bytes failed", .{bytes_count});
}

/// A copy of `bytes` as the caller's buffer. Upstream: `put_buffer`.
pub fn put_buffer(out: ?*Buffer, value: []const u8) error{Failed}!void {
    const target = out orelse return fail("buffer output pointer must not be null", .{});
    if (value.len == 0) {
        target.* = .{ .data = empty_data, .len = 0 };
        return;
    }
    const data = allocator.alloc(u8, value.len) catch return out_of_memory(value.len);
    @memcpy(data, value);
    target.* = .{ .data = data.ptr, .len = data.len };
    assert(target.len == value.len);
}

/// A copy of the calling thread's last error as the caller's buffer. Like every function, it
/// leaves the last error empty when it succeeds. Upstream: `lpq_last_error`.
pub fn put_last_error(out: ?*Buffer) error{Failed}!void {
    assert(last_error_length <= last_error_bytes_max);
    try put_buffer(out, last_error());
}

/// Frees a buffer `put_buffer` handed out, zeroing it first (best effort, as it can hold a
/// secret key's seed). Upstream: `lpq_buffer_free`.
pub fn free_buffer(data: ?[*]u8, length: u64) void {
    const pointer = data orelse return;
    if (length == 0) return;
    assert(pointer != empty_data);
    const slice = pointer[0..@intCast(length)];
    std.crypto.secureZero(u8, slice);
    allocator.free(slice);
}

/// Upstream: `bytes`.
pub fn bytes(data: ?[*]const u8, length: u64, comptime name: []const u8) error{Failed}![]const u8 {
    if (length == 0) return &.{};
    const pointer = data orelse {
        return fail("{s} must not be null when its length is non-zero", .{name});
    };
    if (length > std.math.maxInt(isize)) {
        return fail("{s} length overflow", .{name});
    }
    comptime assert(name.len > 0);
    assert(length > 0);
    return pointer[0..@intCast(length)];
}

/// Upstream: `array`.
pub fn array(
    comptime n: u32,
    data: ?[*]const u8,
    length: u64,
    comptime name: []const u8,
) error{Failed}!*const [n]u8 {
    comptime assert(n > 0);
    if (length != n) {
        return fail("{s} must be exactly {d} bytes, got {d}", .{ name, n, length });
    }
    const slice = try bytes(data, length, name);
    assert(slice.len == n);
    return slice[0..n];
}

/// `count` records of `record_bytes` each. Upstream: `records`.
pub fn records(
    data: ?[*]const u8,
    count: u64,
    record_bytes: u64,
    comptime name: []const u8,
) error{Failed}![]const u8 {
    assert(record_bytes > 0);
    const length = std.math.mul(u64, count, record_bytes) catch {
        return fail("{s} length overflow", .{name});
    };
    const result = try bytes(data, length, name);
    assert(result.len == length);
    return result;
}

/// What a handle is, kept in it from `create_handle` to `destroy_handle`. Upstream checks nothing:
/// a handle of another kind, or freed, is undefined behaviour there, and an assertion here.
pub const Kind = enum(u64) {
    xmss_secret_key = 0x6c70_715f_786d_7373,
    sphincs_secret_key = 0x6c70_715f_7370_6878,
    vrf_key = 0x6c70_715f_7672_666b,
    aggregate = 0x6c70_715f_6167_6772,
    /// Written over a handle as it is freed.
    freed = 0xfeee_feee_feee_feee,
};

/// Checks `out` before a constructor builds a slow handle, such as a whole-tree key or an
/// aggregate. Upstream: `handle_slot`.
pub fn handle_slot(
    comptime Handle: type,
    out: ?*?*Handle.Opaque,
    comptime name: []const u8,
) error{Failed}!*?*Handle.Opaque {
    comptime assert(name.len > 0);
    comptime assert(Handle.handle_kind != .freed);
    return out orelse fail("{s} output pointer must not be null", .{name});
}

/// The handle behind an opaque pointer. Every handle type `Handle` declares its opaque C type as
/// `Handle.Opaque`, and its kind as `Handle.handle_kind`. Upstream: `handle`.
pub fn handle(
    comptime Handle: type,
    pointer: ?*Handle.Opaque,
    comptime name: []const u8,
) error{Failed}!*Handle {
    const opaque_pointer = pointer orelse return fail("{s} handle must not be null", .{name});
    const result: *Handle = @ptrCast(@alignCast(opaque_pointer));
    assert(result.kind != .freed);
    assert(result.kind == Handle.handle_kind);
    return result;
}

/// Hands `value` out through `out`. On a failure, the caller still owns `value`.
/// Upstream: `put_handle`.
pub fn put_handle(
    comptime Handle: type,
    out: ?*?*Handle.Opaque,
    value: *Handle,
    comptime name: []const u8,
) error{Failed}!void {
    const target = out orelse return fail("{s} output pointer must not be null", .{name});
    target.* = @ptrCast(value);
    assert(target.* != null);
}

/// A new value from the allocator.
pub fn create(comptime T: type) error{Failed}!*T {
    comptime assert(@sizeOf(T) > 0);
    return allocator.create(T) catch return out_of_memory(@sizeOf(T));
}

/// A new handle from the allocator, its kind set and the rest undefined.
pub fn create_handle(comptime Handle: type) error{Failed}!*Handle {
    comptime assert(Handle.handle_kind != .freed);
    const result = try create(Handle);
    result.kind = Handle.handle_kind;
    assert(result.kind == Handle.handle_kind);
    return result;
}

/// Frees a handle `create_handle` made, marking it freed first.
pub fn destroy_handle(value: anytype) void {
    const Handle = @TypeOf(value.*);
    assert(value.kind == Handle.handle_kind);
    value.kind = .freed;
    allocator.destroy(value);
}

const testing = std.testing;

test "c abi: a message cut short stays valid UTF-8" {
    try testing.expectEqual(3, utf8_prefix("abc"));
    try testing.expectEqual(1, utf8_prefix("a\xe2\x82"));
    try testing.expectEqual(4, utf8_prefix("a\xe2\x82\xac\xf0"));
    var message: Message = .init();
    const filler: [last_error_bytes_max - 1]u8 = @splat('x');
    message.print("{s}€", .{filler});
    try testing.expectEqual(error.Failed, message.finish());
    try testing.expectEqual(last_error_bytes_max - 1, last_error().len);
}
