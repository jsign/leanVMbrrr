//! The leanVM sidecar's protocol and its client. A sidecar is a process that proves and verifies
//! for clients on the same machine, over a Unix stream socket, so a client builds no prover.
//! `bins/leanvm-sidecar/README.md` specifies protocol v1, `wire.zig` its bytes, `client.zig` the
//! client's side and `server.zig` the server's, which `src/cli/leanvm_sidecar.zig` runs.
//!
//! Upstream: `crates/sidecar/src/lib.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const assert = stdx.assert;

pub const io_error = @import("io_error.zig");
pub const unix_stream = @import("unix_stream.zig");
pub const wire = @import("wire.zig");
pub const wire_server = @import("wire_server.zig");
pub const client = @import("client.zig");

pub const IoError = io_error.IoError;
pub const UnixStream = unix_stream.UnixStream;
pub const Client = client.Client;

/// Why the sidecar made no proof. Its value is its status in a response. Upstream: `Rejection`.
pub const Rejection = enum(u8) {
    /// `AggregateError::InvalidInput`, or more blobs than one proof takes.
    invalid_input = 1,
    /// `AggregateError::InvalidSignature`.
    invalid_signature = 2,
    /// `AggregateError::InvalidChild`, or a child proof's bytes that do not decode.
    invalid_child = 3,
    /// `AggregateError::ProvingFailed`.
    proving_failed = 4,
    /// The request is not one: its bytes do not decode, or it is longer than the sidecar takes.
    malformed = 5,

    /// Upstream: `Rejection::from_code`.
    pub fn from_code(code: u8) ?Rejection {
        const result = std.enums.fromInt(Rejection, code) orelse return null;
        assert(@backingInt(result) == code);
        assert(code >= 1);
        return result;
    }

    /// The name upstream's `Debug` prints.
    pub fn debug_name(rejection: Rejection) []const u8 {
        const result = switch (rejection) {
            .invalid_input => "InvalidInput",
            .invalid_signature => "InvalidSignature",
            .invalid_child => "InvalidChild",
            .proving_failed => "ProvingFailed",
            .malformed => "Malformed",
        };
        assert(result.len > 0);
        assert(std.ascii.isUpper(result[0]));
        return result;
    }
};

/// Why a `Client` call failed. Views point into the client's storage, so a caller reads them
/// before its next call. Upstream: `SidecarError`.
pub const Failure = union(enum) {
    /// The socket failed, or the sidecar closed it: it stopped, crashed, or already serves its 16
    /// connections. Connect again.
    io: IoError,
    /// The peer is not a leanVM sidecar, speaks another protocol version, or proves for another
    /// verifier.
    incompatible: Incompatible,
    /// The sidecar's bytes are not the protocol. Connect again.
    protocol: Protocol,
    /// The request was refused, by the sidecar or, for one longer than the sidecar takes, by the
    /// client. The connection stays usable.
    rejected: Refused,

    pub const Incompatible = union(enum) {
        not_sidecar,
        /// The version the hello announces.
        version: u32,
        /// The verifier tag the hello announces, a view into the hello.
        verifier: []const u8,
    };

    pub const Protocol = union(enum) {
        hello_undecodable,
        response_undecodable,
        /// The length a response announces.
        response_too_long: u64,
    };

    pub const Refused = struct {
        rejection: Rejection,
        message: Message,

        pub const Message = union(enum) {
            /// The sidecar's message, a view into its response.
            text: []const u8,
            /// The client's own refusal of a request body this long.
            request_too_long: struct { length: u64, max: u64 },
        };

        /// The message alone, as upstream's bindings quote it.
        pub fn write_message(refused: *const Refused, writer: *std.Io.Writer) WriteError!void {
            switch (refused.message) {
                .text => |text| try writer.writeAll(text),
                .request_too_long => |too_long| {
                    assert(too_long.length > too_long.max);
                    try writer.print("a request of {d} bytes, the sidecar takes at most {d}", .{
                        too_long.length, too_long.max,
                    });
                },
            }
        }
    };

    /// The text upstream's `Display` writes.
    pub fn write(failure: *const Failure, writer: *std.Io.Writer) WriteError!void {
        switch (failure.*) {
            .io => |error_io| {
                try writer.writeAll("sidecar connection: ");
                try error_io.write(writer);
            },
            .incompatible => |incompatible| {
                try writer.writeAll("incompatible sidecar: ");
                try write_incompatible(incompatible, writer);
            },
            .protocol => |protocol| switch (protocol) {
                .hello_undecodable => try writer.writeAll(
                    "sidecar protocol: a hello that does not decode",
                ),
                .response_undecodable => try writer.writeAll(
                    "sidecar protocol: a response that does not decode",
                ),
                .response_too_long => |length| try writer.print(
                    "sidecar protocol: a response of {d} bytes, longer than any",
                    .{length},
                ),
            },
            .rejected => |*refused| {
                try writer.print("sidecar refused ({s}): ", .{refused.rejection.debug_name()});
                try refused.write_message(writer);
            },
        }
    }

    fn write_incompatible(incompatible: Incompatible, writer: *std.Io.Writer) WriteError!void {
        switch (incompatible) {
            .not_sidecar => try writer.writeAll("not a leanVM sidecar"),
            .version => |version| {
                assert(version != wire.version);
                try writer.print("protocol version {d}, this client speaks {d}", .{
                    version, wire.version,
                });
            },
            .verifier => |tag| {
                try writer.writeAll("proves for verifier ");
                try write_lossy(tag, writer);
                try writer.writeAll(", this client verifies " ++ client.verifier_tag);
            },
        }
    }
};

const WriteError = std.Io.Writer.Error;

/// Writes `bytes` as UTF-8, each maximal invalid subsequence replaced by U+FFFD, as Rust's
/// `String::from_utf8_lossy` does.
pub fn write_lossy(bytes: []const u8, writer: *std.Io.Writer) WriteError!void {
    var rest = bytes;
    // Each round consumes at least one byte.
    for (0..bytes.len + 1) |_| {
        if (rest.len == 0) return;
        const valid = valid_prefix(rest);
        try writer.writeAll(rest[0..valid]);
        rest = rest[valid..];
        if (rest.len == 0) return;
        const invalid = invalid_prefix(rest);
        assert(invalid >= 1);
        try writer.writeAll("\u{fffd}");
        rest = rest[invalid..];
    }
    assert(rest.len == 0);
}

/// The bytes of the longest prefix that is valid UTF-8.
fn valid_prefix(bytes: []const u8) u64 {
    var offset: u64 = 0;
    for (0..bytes.len) |_| {
        if (offset == bytes.len) break;
        const length = sequence_length(bytes[@intCast(offset)..]);
        if (length == 0) break;
        offset += length;
    }
    assert(offset <= bytes.len);
    assert(std.unicode.utf8ValidateSlice(bytes[0..@intCast(offset)]));
    return offset;
}

/// The bytes of a maximal invalid subsequence at the front of `bytes`, which does not start with
/// a valid sequence: the lead byte and the continuation bytes that still fit it.
fn invalid_prefix(bytes: []const u8) u64 {
    assert(bytes.len > 0);
    assert(sequence_length(bytes) == 0);
    const lead = bytes[0];
    const expected: u32 = switch (lead) {
        0xc2...0xdf => 2,
        0xe0...0xef => 3,
        0xf0...0xf4 => 4,
        else => return 1,
    };
    var length: u32 = 1;
    for (1..expected) |position| {
        if (position >= bytes.len) break;
        if (!continuation_fits(lead, @intCast(position), bytes[position])) break;
        length += 1;
    }
    assert(length < expected);
    return length;
}

/// The length of the valid UTF-8 sequence at the front of `bytes`, 0 if there is none.
fn sequence_length(bytes: []const u8) u32 {
    assert(bytes.len > 0);
    const lead = bytes[0];
    const expected: u32 = switch (lead) {
        0x00...0x7f => return 1,
        0xc2...0xdf => 2,
        0xe0...0xef => 3,
        0xf0...0xf4 => 4,
        else => return 0,
    };
    if (bytes.len < expected) return 0;
    for (1..expected) |position| {
        if (!continuation_fits(lead, @intCast(position), bytes[position])) return 0;
    }
    assert(expected >= 2);
    return expected;
}

/// Whether `byte` may follow `lead` at `position` of its sequence: Unicode's table of well-formed
/// byte sequences, which rules out overlong forms, surrogates and code points past U+10FFFF.
fn continuation_fits(lead: u8, position: u32, byte: u8) bool {
    assert(lead >= 0xc2);
    assert(position >= 1);
    if (position > 1) return byte >= 0x80 and byte <= 0xbf;
    const low: u8, const high: u8 = switch (lead) {
        0xe0 => .{ 0xa0, 0xbf },
        0xed => .{ 0x80, 0x9f },
        0xf0 => .{ 0x90, 0xbf },
        0xf4 => .{ 0x80, 0x8f },
        else => .{ 0x80, 0xbf },
    };
    return byte >= low and byte <= high;
}

const testing = std.testing;

fn expect_lossy(expected: []const u8, bytes: []const u8) !void {
    assert(bytes.len > 0);
    assert(expected.len <= 64);
    var buffer: [64]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buffer);
    try write_lossy(bytes, &writer);
    try testing.expectEqualStrings(expected, writer.buffered());
}

// Rust's `String::from_utf8_lossy` on the same bytes.
test "sidecar: invalid UTF-8 is replaced as Rust replaces it" {
    try expect_lossy("leanvm-v2", "leanvm-v2");
    try expect_lossy("a\u{fffd}b", "a\xffb");
    try expect_lossy("\u{fffd}\u{fffd}", "\xed\xa0");
    try expect_lossy("\u{fffd}", "\xf0\x9f\x98");
    try expect_lossy("\u{fffd}x", "\xe2\x82x");
    try expect_lossy("€\u{fffd}", "\xe2\x82\xac\xc0");
    try expect_lossy("\u{fffd}\u{fffd}\u{fffd}", "\xf4\x90\x80");
}

test "sidecar: a rejection's code is its status" {
    try testing.expectEqual(Rejection.invalid_input, Rejection.from_code(1).?);
    try testing.expectEqual(Rejection.malformed, Rejection.from_code(5).?);
    try testing.expectEqual(null, Rejection.from_code(0));
    try testing.expectEqual(null, Rejection.from_code(6));
}

test {
    _ = io_error;
    _ = unix_stream;
    _ = wire;
    _ = wire_server;
    _ = client;
    _ = @import("fake_server.zig");
    _ = @import("client_test.zig");
}
