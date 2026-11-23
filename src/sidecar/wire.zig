//! The protocol's bytes, as `bins/leanvm-sidecar/README.md` specifies them: frames, the hello,
//! and the client's half, requests out and responses in. The server's half is in
//! `wire_server.zig`. Every integer is little endian, and every variable-length field is a `u64`
//! length, then its bytes.
//!
//! Upstream builds a frame in a vector and patches its length in. Here a frame's length is
//! computed first, the caller sizes the storage it is written into, and decoded fields are views
//! into the bytes they came from: nothing here allocates.
//!
//! Upstream: `crates/sidecar/src/wire.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const schemes = @import("../schemes/schemes.zig");
const da = @import("../verifier/da.zig");
const sidecar = @import("sidecar.zig");
const IoError = @import("io_error.zig").IoError;
const assert = stdx.assert;
const lean_xmss = schemes.lean_xmss;
const lean_sphincs = schemes.lean_sphincs;
const AggregateClaims = schemes.claims.AggregateClaims;
const OutputClaims = schemes.claims.OutputClaims;
const Rejection = sidecar.Rejection;

/// The hello's first bytes. Upstream: `MAGIC`.
pub const magic = "leanvmsc".*;
/// The protocol's version, which the hello announces right after `magic`, where every version
/// keeps it. Upstream: `VERSION`.
pub const version: u32 = 1;

pub const operation_aggregate: u8 = 1; // Upstream: OP_AGGREGATE.
pub const operation_verify: u8 = 2; // Upstream: OP_VERIFY.
/// The status of every response that is not a rejection. Upstream: `OK`.
pub const status_ok: u8 = 0;

/// A frame starts with its body's length.
pub const length_bytes = @sizeOf(u64);
/// A count of records, and the length of a variable-length field.
const count_bytes = @sizeOf(u64);

/// One blob, as `lean_da` takes it: its symbols, each 128 bits. Upstream: `Blob`.
pub const blob_symbols = 1 << da.log_blob_symbols;
pub const Blob = [blob_symbols]u128;
pub const blob_bytes = blob_symbols * @sizeOf(u128);

/// A leanXMSS signature as a request carries it: the pubkey, the message and the signature, each
/// in its encoding. Upstream: `RawLeanXmss`, which `encode_request` encodes so.
pub const RawLeanXmss = extern struct {
    public_key: lean_xmss.PublicKey,
    message: lean_xmss.Message,
    signature: [lean_xmss.signature_bytes]u8,
};

/// Upstream: `RawLeanSphincs`.
pub const RawLeanSphincs = extern struct {
    public_key: lean_sphincs.PublicKey,
    message: lean_sphincs.Message,
    signature: [lean_sphincs.signature_bytes]u8,
};

comptime {
    // The README's record sizes, and records in memory are their encodings at any address.
    assert(@sizeOf(RawLeanXmss) == 32 + 32 + 2404);
    assert(@sizeOf(RawLeanSphincs) == 32 + 32 + 7740);
    assert(@alignOf(RawLeanXmss) == 1);
    assert(@alignOf(RawLeanSphincs) == 1);
    assert(blob_bytes == 8192 * 16);
}

/// Claims, and the bytes of their proof. Upstream: `Proven`.
pub const Proven = struct {
    claims: AggregateClaims,
    proof: []const u8,
};

/// The library's `aggregate`, as a request: its arguments, but for the blobs, which go as they
/// are. Upstream: the arguments of `encode_request`.
pub const AggregateRequest = struct {
    children: []const Proven,
    raw_lean_xmss: []const RawLeanXmss,
    raw_lean_sphincs: []const RawLeanSphincs,
    blobs: []const Blob,
    output: OutputClaims,
    log_inv_rate: u64,
};

/// A frame being written into storage the caller sized for it. Its length is written by
/// `finish`. Upstream: `Frame`.
pub const Frame = struct {
    target: []u8,
    written: u64,

    pub fn init(target: []u8) Frame {
        assert(target.len >= length_bytes);
        const frame: Frame = .{ .target = target, .written = length_bytes };
        assert(frame.written <= frame.target.len);
        return frame;
    }

    /// An integer, little endian: a `u8` or a `u64`. Upstream: `u8`, `u64`.
    pub fn write_int(frame: *Frame, comptime T: type, value: T) void {
        comptime assert(T == u8 or T == u64);
        var bytes: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &bytes, value, .little);
        frame.write_raw(&bytes);
        assert(frame.written >= length_bytes + @sizeOf(T));
    }

    pub fn write_raw(frame: *Frame, bytes: []const u8) void {
        assert(frame.written >= length_bytes);
        assert(frame.written + bytes.len <= frame.target.len);
        @memcpy(frame.target[@intCast(frame.written)..][0..bytes.len], bytes);
        frame.written += bytes.len;
    }

    /// A variable-length field: its length, then its bytes. Upstream: `bytes`.
    pub fn write_bytes(frame: *Frame, bytes: []const u8) void {
        const written = frame.written;
        frame.write_int(u64, bytes.len);
        frame.write_raw(bytes);
        assert(frame.written == written + field_bytes(bytes.len));
        assert(frame.written <= frame.target.len);
    }

    /// Claims as a variable-length field of their encoding.
    pub fn write_claims(frame: *Frame, claims: *const AggregateClaims) void {
        const encoded_bytes = claims.encoded_bytes();
        frame.write_int(u64, encoded_bytes);
        const start: usize = @intCast(frame.written);
        assert(start >= length_bytes + count_bytes);
        const encoded = claims.to_bytes(frame.target[start..]);
        assert(encoded.len == encoded_bytes);
        frame.written += encoded_bytes;
    }

    pub fn finish(frame: *Frame) []u8 {
        assert(frame.written >= length_bytes);
        assert(frame.written <= frame.target.len);
        std.mem.writeInt(u64, frame.target[0..length_bytes], frame.written - length_bytes, .little);
        return frame.target[0..@intCast(frame.written)];
    }
};

/// The bytes of a variable-length field holding `bytes_count` bytes.
pub fn field_bytes(bytes_count: u64) u64 {
    const result = count_bytes + bytes_count;
    assert(result >= count_bytes);
    assert(result - count_bytes == bytes_count);
    return result;
}

/// The bytes of the frame `encode_request` writes, its length included.
pub fn aggregate_request_bytes(request: *const AggregateRequest) u64 {
    // The operation and the rate.
    var total: u64 = length_bytes + 2;
    total += count_bytes;
    for (request.children) |*child| {
        total += field_bytes(child.claims.encoded_bytes()) + field_bytes(child.proof.len);
    }
    // Each child is at least its two lengths, as the server counts them.
    assert(total >= length_bytes + 2 + count_bytes + 2 * count_bytes * request.children.len);
    total += count_bytes + request.raw_lean_xmss.len * @sizeOf(RawLeanXmss);
    total += count_bytes + request.raw_lean_sphincs.len * @sizeOf(RawLeanSphincs);
    total += count_bytes + request.blobs.len * blob_bytes;
    total += 1;
    switch (request.output) {
        .all => {},
        .only => |claims| total += field_bytes(claims.encoded_bytes()),
    }
    assert(total >= length_bytes + 2 + 4 * count_bytes + 1);
    return total;
}

/// Writes an aggregate request's frame into the front of `target`, which has room for
/// `aggregate_request_bytes`. Upstream: `encode_request`.
pub fn encode_request(request: *const AggregateRequest, target: []u8) []u8 {
    const total = aggregate_request_bytes(request);
    assert(target.len >= total);
    var frame: Frame = .init(target[0..@intCast(total)]);
    frame.write_int(u8, operation_aggregate);
    // A rate past a byte is out of range anyway: the server refuses it as it would any other.
    frame.write_int(u8, @intCast(@min(request.log_inv_rate, std.math.maxInt(u8))));
    frame.write_int(u64, request.children.len);
    for (request.children) |*child| {
        frame.write_claims(&child.claims);
        frame.write_bytes(child.proof);
    }
    frame.write_int(u64, request.raw_lean_xmss.len);
    frame.write_raw(std.mem.sliceAsBytes(request.raw_lean_xmss));
    frame.write_int(u64, request.raw_lean_sphincs.len);
    frame.write_raw(std.mem.sliceAsBytes(request.raw_lean_sphincs));
    frame.write_int(u64, request.blobs.len);
    for (request.blobs) |*blob| {
        for (blob) |symbol| {
            var bytes: [@sizeOf(u128)]u8 = undefined;
            std.mem.writeInt(u128, &bytes, symbol, .little);
            frame.write_raw(&bytes);
        }
    }
    switch (request.output) {
        .all => frame.write_int(u8, 0),
        .only => |claims| {
            frame.write_int(u8, 1);
            frame.write_claims(claims);
        },
    }
    const result = frame.finish();
    assert(result.len == total);
    return result;
}

/// The bytes of the frame `encode_verify` writes, its length included.
pub fn verify_request_bytes(claims: *const AggregateClaims, proof: []const u8) u64 {
    const result = length_bytes + 1 + field_bytes(claims.encoded_bytes()) + field_bytes(proof.len);
    assert(result > length_bytes + 1 + 2 * count_bytes);
    assert(result >= proof.len);
    return result;
}

/// Upstream: `encode_verify`.
pub fn encode_verify(claims: *const AggregateClaims, proof: []const u8, target: []u8) []u8 {
    const total = verify_request_bytes(claims, proof);
    assert(target.len >= total);
    var frame: Frame = .init(target[0..@intCast(total)]);
    frame.write_int(u8, operation_verify);
    frame.write_claims(claims);
    frame.write_bytes(proof);
    const result = frame.finish();
    assert(result.len == total);
    return result;
}

/// What `read_frame` read. Upstream: `Incoming`.
pub const Incoming = union(enum) {
    /// The body, in the front of the reader's storage.
    body: []u8,
    /// The stream ended cleanly, between frames.
    end,
    /// A frame longer than the reader takes: its announced length. The body is left unread.
    too_large: u64,
};

/// Reads one frame into the front of `storage`. `reader` has `read(buffer, io_error)`, which
/// returns the bytes it read, zero at the end of the stream. A body longer than `length_max` is
/// left unread. Upstream: `read_frame`.
pub fn read_frame(
    reader: anytype,
    length_max: u64,
    storage: []u8,
    io_error: *IoError,
) error{Io}!Incoming {
    assert(storage.len >= length_max);
    var length_le: [length_bytes]u8 = undefined;
    var got: u64 = 0;
    // Each read moves at least one byte, or ends the loop.
    for (0..length_bytes) |_| {
        if (got == length_bytes) break;
        const count = try reader.read(length_le[@intCast(got)..], io_error);
        if (count == 0) {
            if (got == 0) return .end;
            io_error.* = .unexpected_eof;
            return error.Io;
        }
        got += count;
    }
    assert(got == length_bytes);
    const length = std.mem.readInt(u64, &length_le, .little);
    if (length > length_max) return .{ .too_large = length };
    const body = storage[0..@intCast(length)];
    try read_exact(reader, body, io_error);
    assert(body.len == length);
    return .{ .body = body };
}

/// Fills `target`, or fails with `unexpected_eof` if the stream ends first.
fn read_exact(reader: anytype, target: []u8, io_error: *IoError) error{Io}!void {
    var filled: u64 = 0;
    // Each read moves at least one byte, or ends the loop.
    for (0..target.len + 1) |_| {
        if (filled == target.len) return;
        const count = try reader.read(target[@intCast(filled)..], io_error);
        if (count == 0) break;
        filled += count;
        assert(filled <= target.len);
    }
    assert(filled < target.len);
    io_error.* = .unexpected_eof;
    return error.Io;
}

/// Reads fields off the front of a body. Upstream: `Cursor`.
pub const Cursor = struct {
    rest: []const u8,

    pub fn take(cursor: *Cursor, count: u64) ?[]const u8 {
        if (count > cursor.rest.len) return null;
        const before = cursor.rest.len;
        const head = cursor.rest[0..@intCast(count)];
        cursor.rest = cursor.rest[@intCast(count)..];
        assert(head.len == count);
        assert(cursor.rest.len + count == before);
        return head;
    }

    pub fn array(cursor: *Cursor, comptime count: u32) ?*const [count]u8 {
        comptime assert(count > 0);
        const head = cursor.take(count) orelse return null;
        assert(head.len == count);
        return head[0..count];
    }

    /// An integer, little endian: a `u8`, a `u32` or a `u64`. Upstream: `u8`, `u32`, `u64`.
    pub fn read_int(cursor: *Cursor, comptime T: type) ?T {
        comptime assert(T == u8 or T == u32 or T == u64);
        const head = cursor.array(@sizeOf(T)) orelse return null;
        assert(head.len == @sizeOf(T));
        return std.mem.readInt(T, head, .little);
    }

    /// A variable-length field. Upstream: `bytes`.
    pub fn bytes(cursor: *Cursor) ?[]const u8 {
        const count = cursor.read_int(u64) orelse return null;
        const result = cursor.take(count) orelse return null;
        assert(result.len == count);
        return result;
    }

    /// Claims in a variable-length field, which must hold exactly one encoding.
    pub fn claims(cursor: *Cursor) ?AggregateClaims {
        const field = cursor.bytes() orelse return null;
        const result = AggregateClaims.from_bytes(field) orelse return null;
        assert(result.encoded_bytes() == field.len);
        return result;
    }

    /// A variable-length field of valid UTF-8. Upstream: `string`.
    pub fn string(cursor: *Cursor) ?[]const u8 {
        const before = cursor.rest.len;
        const text = cursor.bytes() orelse return null;
        if (!std.unicode.utf8ValidateSlice(text)) return null;
        assert(text.len + count_bytes <= before);
        return text;
    }

    /// Upstream: `is_empty`.
    pub fn is_empty(cursor: *const Cursor) bool {
        return cursor.rest.len == 0;
    }
};

/// What the server says first on every connection, after `magic` and `version`. The tag and the
/// prover are views into the body. Upstream: `Hello`.
pub const Hello = struct {
    max_request: u64,
    tag: []const u8,
    prover: []const u8,
};

/// The version a hello announces, null unless the body starts with `magic`.
/// Upstream: `hello_version`.
pub fn hello_version(body: []const u8) ?u32 {
    var cursor: Cursor = .{ .rest = body };
    const head = cursor.array(magic.len) orelse return null;
    if (!std.mem.eql(u8, head, &magic)) return null;
    const result = cursor.read_int(u32) orelse return null;
    assert(body.len >= magic.len + 4);
    assert(std.mem.startsWith(u8, body, &magic));
    return result;
}

/// Null unless the body is a whole hello of this version's layout. Upstream: `decode_hello`.
pub fn decode_hello(body: []const u8) ?Hello {
    var cursor: Cursor = .{ .rest = body };
    _ = hello_version(cursor.take(magic.len + 4) orelse return null) orelse return null;
    const hello: Hello = .{
        .max_request = cursor.read_int(u64) orelse return null,
        .tag = cursor.bytes() orelse return null,
        .prover = cursor.string() orelse return null,
    };
    if (!cursor.is_empty()) return null;
    assert(hello.tag.len + hello.prover.len < body.len);
    assert(hello_version(body).? == version);
    return hello;
}

/// A refusal and its message, a view into the body.
pub const Rejected = struct {
    rejection: Rejection,
    message: []const u8,
};

/// A decoded response: what follows status 0, or a rejection. Upstream: `Result<T, (Rejection,
/// String)>`.
pub fn Response(comptime Ok: type) type {
    return union(enum) {
        ok: Ok,
        rejected: Rejected,
    };
}

/// The status every response starts with, and for a rejection, its message.
/// Upstream: the shared part of `decode`.
fn decode_status(cursor: *Cursor) ?Response(void) {
    const status = cursor.read_int(u8) orelse return null;
    if (status == status_ok) return .{ .ok = {} };
    const rejection = Rejection.from_code(status) orelse return null;
    const message = cursor.string() orelse return null;
    assert(@backingInt(rejection) == status);
    assert(status != status_ok);
    return .{ .rejected = .{ .rejection = rejection, .message = message } };
}

/// Null if the body is not a verify request's response. Upstream: `decode_verdict`.
pub fn decode_verdict(body: []const u8) ?Response(bool) {
    var cursor: Cursor = .{ .rest = body };
    const result: Response(bool) = switch (decode_status(&cursor) orelse return null) {
        .ok => .{ .ok = switch (cursor.read_int(u8) orelse return null) {
            0 => false,
            1 => true,
            else => return null,
        } },
        .rejected => |rejected| .{ .rejected = rejected },
    };
    if (!cursor.is_empty()) return null;
    assert(body.len >= 2);
    assert(body[0] == status_ok or result == .rejected);
    return result;
}

/// Null if the body is not an aggregate request's response. The claims and the proof are views
/// into the body. Upstream: `decode_response`.
pub fn decode_response(body: []const u8) ?Response(Proven) {
    var cursor: Cursor = .{ .rest = body };
    const result: Response(Proven) = switch (decode_status(&cursor) orelse return null) {
        .ok => .{ .ok = .{
            .claims = cursor.claims() orelse return null,
            .proof = cursor.bytes() orelse return null,
        } },
        .rejected => |rejected| .{ .rejected = rejected },
    };
    if (!cursor.is_empty()) return null;
    assert(body.len >= 1 + count_bytes);
    assert(body[0] == status_ok or result == .rejected);
    return result;
}

const testing = std.testing;

/// Reads from bytes in memory, `chunk` bytes at a time at most, as a socket may.
pub const TestReader = struct {
    bytes: []const u8,
    chunk: u32,

    pub fn read(reader: *TestReader, buffer: []u8, io_error: *IoError) error{Io}!u64 {
        _ = io_error;
        assert(buffer.len > 0);
        assert(reader.chunk > 0);
        const count = @min(buffer.len, reader.chunk, reader.bytes.len);
        @memcpy(buffer[0..count], reader.bytes[0..count]);
        reader.bytes = reader.bytes[count..];
        return count;
    }
};

test "sidecar: a frame is read whole, however it arrives" {
    var storage: [64]u8 = undefined;
    var io_error: IoError = undefined;
    const frame = [_]u8{ 3, 0, 0, 0, 0, 0, 0, 0, 7, 8, 9 };
    for ([_]u32{ 1, 2, 5, 64 }) |chunk| {
        var reader: TestReader = .{ .bytes = &frame, .chunk = chunk };
        const incoming = try read_frame(&reader, 3, &storage, &io_error);
        try testing.expectEqualSlices(u8, &.{ 7, 8, 9 }, incoming.body);
        try testing.expectEqual(Incoming.end, try read_frame(&reader, 3, &storage, &io_error));
    }
    // Longer than the reader takes: the body stays unread.
    var reader: TestReader = .{ .bytes = &frame, .chunk = 64 };
    const incoming = try read_frame(&reader, 2, &storage, &io_error);
    try testing.expectEqual(Incoming{ .too_large = 3 }, incoming);
    try testing.expectEqual(3, reader.bytes.len);
    // The stream ends inside the length, or inside the body.
    for ([_]u32{ 1, 7, 8, 10 }) |cut| {
        reader = .{ .bytes = frame[0..cut], .chunk = 3 };
        try testing.expectError(error.Io, read_frame(&reader, 3, &storage, &io_error));
        try testing.expectEqual(IoError.unexpected_eof, io_error);
    }
}

test "sidecar: a cursor refuses what is not there" {
    const body = [_]u8{ 2, 0, 0, 0, 0, 0, 0, 0, 0xc3, 0xa9, 1, 0, 0, 0, 0, 0, 0, 0, 0xff };
    var cursor: Cursor = .{ .rest = &body };
    try testing.expectEqualStrings("é", cursor.string().?);
    var invalid = cursor;
    try testing.expectEqual(null, invalid.string());
    try testing.expectEqualSlices(u8, &.{0xff}, cursor.bytes().?);
    try testing.expect(cursor.is_empty());
    try testing.expectEqual(null, cursor.read_int(u8));
    const ones: [8]u8 = @splat(0xff);
    var huge: Cursor = .{ .rest = &ones };
    try testing.expectEqual(null, huge.bytes());
}

test "sidecar: a verify request is the README's layout" {
    const claims: AggregateClaims = .empty;
    var target: [64]u8 = undefined;
    const frame = encode_verify(&claims, &.{ 5, 6 }, &target);
    const no_claims: [17]u8 = @splat(0);
    const expected = [_]u8{ 36, 0, 0, 0, 0, 0, 0, 0, operation_verify } ++
        [_]u8{ 17, 0, 0, 0, 0, 0, 0, 0 } ++ no_claims ++
        [_]u8{ 2, 0, 0, 0, 0, 0, 0, 0, 5, 6 };
    try testing.expectEqualSlices(u8, &expected, frame);
    try testing.expectEqual(frame.len, verify_request_bytes(&claims, &.{ 5, 6 }));
}

test "sidecar: responses decode only whole" {
    try testing.expectEqual(Response(bool){ .ok = true }, decode_verdict(&.{ 0, 1 }).?);
    try testing.expectEqual(Response(bool){ .ok = false }, decode_verdict(&.{ 0, 0 }).?);
    try testing.expectEqual(null, decode_verdict(&.{ 0, 2 }));
    try testing.expectEqual(null, decode_verdict(&.{ 0, 1, 0 }));
    try testing.expectEqual(null, decode_verdict(&.{0}));
    // A rejection, with its message; an unknown status is no response.
    const rejected = decode_verdict(&([_]u8{ 5, 2, 0, 0, 0, 0, 0, 0, 0 } ++ "no".*)).?;
    try testing.expectEqual(Rejection.malformed, rejected.rejected.rejection);
    try testing.expectEqualStrings("no", rejected.rejected.message);
    try testing.expectEqual(null, decode_verdict(&([_]u8{ 6, 2, 0, 0, 0, 0, 0, 0, 0 } ++ "no".*)));
    try testing.expectEqual(null, decode_response(&.{ 42, 0, 0, 0, 0, 0, 0, 0, 0 }));
}
