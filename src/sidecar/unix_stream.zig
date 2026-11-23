//! A Unix stream socket, as the client uses Rust's `UnixStream`: connect, read, write all, a
//! timeout, close. Each call is one system call, and its errno is kept, so the client's errors
//! read as upstream's.
//!
//! A write never raises `SIGPIPE`: on a closed connection it fails with `EPIPE`. Upstream's
//! writes do the same in a process that ignores the signal, as every Rust program does, and a
//! library called from Go or Zig should not kill its host over a sidecar that went away.
//!
//! Upstream: `std::os::unix::net::UnixStream`, as `crates/sidecar/src/client.rs` uses it.

const std = @import("std");
const stdx = @import("../stdx.zig");
const IoError = @import("io_error.zig").IoError;
const assert = stdx.assert;
const linux = std.os.linux;

/// The bytes of `sockaddr_un.sun_path`. A path must be shorter, to leave room for its NUL.
pub const path_bytes_max = @typeInfo(@FieldType(linux.sockaddr.un, "path")).array.len;

comptime {
    assert(path_bytes_max == 108);
    assert(@sizeOf(linux.sockaddr.un) == 110);
}

pub const UnixStream = struct {
    fd: i32,

    /// Connects to the socket at `path`. As Rust's `UnixStream::connect`, the socket is made
    /// first, then the path is checked, then the socket connects.
    pub fn connect(path: []const u8, io_error: *IoError) error{Io}!UnixStream {
        const flags = linux.SOCK.STREAM | linux.SOCK.CLOEXEC;
        const made = linux.socket(linux.AF.UNIX, flags, 0);
        if (failed(linux.errno(made), io_error)) return error.Io;
        const stream: UnixStream = .{ .fd = @intCast(made) };
        errdefer stream.close();
        assert(stream.fd >= 0);

        if (std.mem.indexOfScalar(u8, path, 0) != null) {
            io_error.* = .path_interior_nul;
            return error.Io;
        }
        if (path.len >= path_bytes_max) {
            io_error.* = .path_too_long;
            return error.Io;
        }
        var address: linux.sockaddr.un = .{ .path = @splat(0) };
        @memcpy(address.path[0..path.len], path);
        const address_bytes: u32 = @intCast(@offsetOf(linux.sockaddr.un, "path") + path.len + 1);
        assert(address_bytes <= @sizeOf(linux.sockaddr.un));
        // Rust does not retry an interrupted connect, and neither do we.
        const connected = linux.connect(stream.fd, &address, address_bytes);
        if (failed(linux.errno(connected), io_error)) return error.Io;
        return stream;
    }

    /// Reads what has arrived, at most `buffer.len` bytes, waiting for at least one. Zero means
    /// the peer closed its end. An interrupted read is retried, as upstream's are.
    pub fn read(stream: UnixStream, buffer: []u8, io_error: *IoError) error{Io}!u64 {
        assert(stream.fd >= 0);
        assert(buffer.len > 0);
        for (0..interrupts_max) |_| {
            const received = linux.recvfrom(stream.fd, buffer.ptr, buffer.len, 0, null, null);
            if (linux.errno(received) == .INTR) continue;
            if (failed(linux.errno(received), io_error)) return error.Io;
            assert(received <= buffer.len);
            return received;
        }
        io_error.* = .from_errno(.INTR);
        return error.Io;
    }

    /// Writes every byte. Upstream: `Write::write_all`.
    pub fn write_all(stream: UnixStream, bytes: []const u8, io_error: *IoError) error{Io}!void {
        assert(stream.fd >= 0);
        var rest = bytes;
        // Each send moves at least one byte or fails, so this many rounds always suffice.
        for (0..bytes.len + interrupts_max) |_| {
            if (rest.len == 0) return;
            const sent = linux.sendto(stream.fd, rest.ptr, rest.len, linux.MSG.NOSIGNAL, null, 0);
            if (linux.errno(sent) == .INTR) continue;
            if (failed(linux.errno(sent), io_error)) return error.Io;
            if (sent == 0) {
                io_error.* = .write_zero;
                return error.Io;
            }
            assert(sent <= rest.len);
            rest = rest[sent..];
        }
        assert(rest.len > 0);
        io_error.* = .from_errno(.INTR);
        return error.Io;
    }

    /// How long a read or a write may wait before it fails, null to wait as long as it takes.
    /// Upstream: `Client::set_timeout`, over `set_read_timeout` and `set_write_timeout`.
    pub fn set_timeout(stream: UnixStream, timeout_ns: ?u64, io_error: *IoError) error{Io}!void {
        assert(stream.fd >= 0);
        const ns = timeout_ns orelse 0;
        if (timeout_ns != null and ns == 0) {
            io_error.* = .timeout_zero;
            return error.Io;
        }
        const value: linux.timeval = .{
            .sec = @intCast(ns / std.time.ns_per_s),
            .usec = @intCast(ns % std.time.ns_per_s / std.time.ns_per_us),
        };
        // A timeout below a microsecond would read as none: Rust rounds it up the same way.
        var rounded = value;
        if (timeout_ns != null and value.sec == 0 and value.usec == 0) rounded.usec = 1;
        const bytes = std.mem.asBytes(&rounded);
        inline for (.{ linux.SO.RCVTIMEO, linux.SO.SNDTIMEO }) |option| {
            const set = linux.setsockopt(stream.fd, linux.SOL.SOCKET, option, bytes, bytes.len);
            if (failed(linux.errno(set), io_error)) return error.Io;
        }
    }

    pub fn close(stream: UnixStream) void {
        assert(stream.fd >= 0);
        // A close that fails still releases the descriptor on Linux: nothing to retry.
        _ = linux.close(stream.fd);
    }
};

/// Signals arrive at most this often during one call before we give up retrying.
const interrupts_max = 1 << 16;

/// Whether a raw system call failed, its errno given, and if so, why, in `io_error`.
fn failed(errno: linux.E, io_error: *IoError) bool {
    if (errno == .SUCCESS) return false;
    io_error.* = .from_errno(errno);
    assert(io_error.* == .os);
    return true;
}

const testing = std.testing;

test "sidecar: a socket path is checked as Rust checks it" {
    var io_error: IoError = undefined;
    try testing.expectError(error.Io, UnixStream.connect("a\x00b", &io_error));
    try testing.expectEqual(IoError.path_interior_nul, io_error);
    const long: [path_bytes_max]u8 = @splat('a');
    try testing.expectError(error.Io, UnixStream.connect(&long, &io_error));
    try testing.expectEqual(IoError.path_too_long, io_error);
    try testing.expectError(error.Io, UnixStream.connect("/nonexistent/s.sock", &io_error));
    try testing.expectEqual(IoError{ .os = 2 }, io_error);
}
