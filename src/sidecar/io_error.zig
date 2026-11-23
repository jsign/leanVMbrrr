//! Why a socket, file or process call failed, and its text as Rust's `std::io::Error` displays
//! it, so that our errors read as upstream's: an OS error is glibc's `strerror` text followed by
//! its number, and the few errors Rust makes itself are its own sentences.
//!
//! Upstream: the `std::io::Error` values of `crates/sidecar/src/client.rs` and of
//! `bindings/rust/src/aggregate.rs`, displayed by Rust's `library/core/src/io/error.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const assert = stdx.assert;

/// The largest errno Linux returns.
const errno_max = 4095;

pub const IoError = union(enum) {
    /// An errno the kernel returned. Rust: `Error::from_raw_os_error`.
    os: u16,
    /// A read ended before the bytes it needed. Rust: `ErrorKind::UnexpectedEof`.
    unexpected_eof,
    /// A write made no progress. Rust: `ErrorKind::WriteZero`, from `write_all`.
    write_zero,
    /// A socket path with a NUL byte. Rust: `sockaddr_un`.
    path_interior_nul,
    /// A socket path that does not fit `sun_path`. Rust: `sockaddr_un`.
    path_too_long,
    /// A timeout of zero. Rust: `UnixStream::set_read_timeout`.
    timeout_zero,
    /// The sidecar closed the connection before its hello. Upstream: `Client::connect`.
    closed_before_hello,

    /// The error from a raw system call's return value, which must be an error.
    pub fn from_errno(errno: std.os.linux.E) IoError {
        const code: u16 = @backingInt(errno);
        assert(code > 0);
        assert(code <= errno_max);
        return .{ .os = code };
    }

    pub fn write(io_error: IoError, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        switch (io_error) {
            .os => |code| {
                assert(code > 0);
                if (errno_text(code)) |text| {
                    try writer.print("{s} (os error {d})", .{ text, code });
                } else {
                    try writer.print("Unknown error {d} (os error {d})", .{ code, code });
                }
            },
            .unexpected_eof => try writer.writeAll("unexpected end of file"),
            .write_zero => try writer.writeAll("failed to write whole buffer"),
            .path_interior_nul => try writer.writeAll("paths must not contain interior null bytes"),
            .path_too_long => try writer.writeAll("path must be shorter than SUN_LEN"),
            .timeout_zero => try writer.writeAll("cannot set a 0 duration timeout"),
            .closed_before_hello => try writer.writeAll(
                "closed before its hello: the sidecar serves at most 16 connections at once",
            ),
        }
    }
};

/// glibc's `strerror` text for the errnos a socket, a file or a process can give, null for
/// another. Rust prints the same text: it asks glibc.
pub fn errno_text(code: u16) ?[]const u8 {
    assert(code <= errno_max);
    const text: []const u8 = switch (code) {
        1 => "Operation not permitted",
        2 => "No such file or directory",
        3 => "No such process",
        4 => "Interrupted system call",
        5 => "Input/output error",
        6 => "No such device or address",
        7 => "Argument list too long",
        8 => "Exec format error",
        9 => "Bad file descriptor",
        10 => "No child processes",
        11 => "Resource temporarily unavailable",
        12 => "Cannot allocate memory",
        13 => "Permission denied",
        14 => "Bad address",
        16 => "Device or resource busy",
        17 => "File exists",
        19 => "No such device",
        20 => "Not a directory",
        21 => "Is a directory",
        22 => "Invalid argument",
        23 => "Too many open files in system",
        24 => "Too many open files",
        26 => "Text file busy",
        27 => "File too large",
        28 => "No space left on device",
        30 => "Read-only file system",
        32 => "Broken pipe",
        36 => "File name too long",
        40 => "Too many levels of symbolic links",
        71 => "Protocol error",
        88 => "Socket operation on non-socket",
        91 => "Protocol wrong type for socket",
        93 => "Protocol not supported",
        95 => "Operation not supported",
        97 => "Address family not supported by protocol",
        98 => "Address already in use",
        103 => "Software caused connection abort",
        104 => "Connection reset by peer",
        105 => "No buffer space available",
        107 => "Transport endpoint is not connected",
        108 => "Cannot send after transport endpoint shutdown",
        110 => "Connection timed out",
        111 => "Connection refused",
        122 => "Disk quota exceeded",
        else => return null,
    };
    assert(text.len > 0);
    return text;
}

const testing = std.testing;

fn expect_text(expected: []const u8, io_error: IoError) !void {
    assert(expected.len > 0);
    assert(expected.len <= 256);
    var buffer: [256]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buffer);
    try io_error.write(&writer);
    try testing.expectEqualStrings(expected, writer.buffered());
}

test "sidecar: I/O errors read as Rust's" {
    try expect_text("No such file or directory (os error 2)", .{ .os = 2 });
    try expect_text("Connection refused (os error 111)", .from_errno(.CONNREFUSED));
    try expect_text("Broken pipe (os error 32)", .from_errno(.PIPE));
    try expect_text("Unknown error 1000 (os error 1000)", .{ .os = 1000 });
    try expect_text("unexpected end of file", .unexpected_eof);
    try expect_text("path must be shorter than SUN_LEN", .path_too_long);
    try expect_text(
        "closed before its hello: the sidecar serves at most 16 connections at once",
        .closed_before_hello,
    );
}
