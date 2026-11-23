//! The server's half of the protocol's bytes: the hello and responses out, requests in. The
//! server (`server.zig`) speaks through it, and so does the fake sidecar in `fake_server.zig`,
//! which checks the client's half: a request decodes to what was encoded, and a response encoded
//! here decodes there.
//!
//! A decoded request is views into its body: the children's claims and proofs, and the records
//! of the signatures and the blobs. Nothing is allocated, and a forged count reads nothing.
//!
//! Upstream: `crates/sidecar/src/server.rs` (`encode_hello`, `decode_request`, `count`,
//! `decode_aggregate`, `encode_response`, `encode_verdict`, and their tests).

const std = @import("std");
const stdx = @import("../stdx.zig");
const schemes = @import("../schemes/schemes.zig");
const sidecar = @import("sidecar.zig");
const wire = @import("wire.zig");
const assert = stdx.assert;
const AggregateClaims = schemes.claims.AggregateClaims;
const Rejection = sidecar.Rejection;
const Cursor = wire.Cursor;
const Frame = wire.Frame;

/// The longest request body taken, in bytes: room for every blob and child a request may have
/// and thousands of signatures, while bounding the memory a connection holds.
/// Upstream: `MAX_REQUEST`.
pub const request_bytes_max: u64 = 64 << 20;
/// The most connections served at once. Upstream: `MAX_CONNECTIONS`.
pub const connections_max = 16;
/// The most children an aggregation recurses over. Upstream: `aggregation::MAX_RECURSIONS`.
pub const recursions_max = 16;
/// The most blobs one proof takes. Upstream: `lean_da::DA_MAX_ROWS`.
pub const da_rows_max = 32;

/// The bytes of the frame `encode_hello` writes.
pub fn hello_bytes(hello: *const wire.Hello) u64 {
    const result = wire.length_bytes + wire.magic.len + 4 + 8 +
        wire.field_bytes(hello.tag.len) + wire.field_bytes(hello.prover.len);
    assert(result >= wire.length_bytes + 36);
    assert(result > hello.tag.len + hello.prover.len);
    return result;
}

/// Upstream: `encode_hello`.
pub fn encode_hello(hello: *const wire.Hello, target: []u8) []u8 {
    const total = hello_bytes(hello);
    assert(target.len >= total);
    var frame: Frame = .init(target[0..@intCast(total)]);
    frame.write_raw(&wire.magic);
    var version: [4]u8 = undefined;
    std.mem.writeInt(u32, &version, wire.version, .little);
    frame.write_raw(&version);
    frame.write_int(u64, hello.max_request);
    frame.write_bytes(hello.tag);
    frame.write_bytes(hello.prover);
    const result = frame.finish();
    assert(result.len == total);
    return result;
}

/// An `aggregate` call as the server decodes it, its children's proofs still bytes. Every field
/// is a view into the body. Upstream: `Request`.
pub const Request = struct {
    log_inv_rate: u8,
    children: [recursions_max]wire.Proven,
    children_count: u32,
    raw_lean_xmss: []const wire.RawLeanXmss,
    raw_lean_sphincs: []const wire.RawLeanSphincs,
    /// Each blob's symbols as their little-endian bytes.
    blobs: []const [wire.blob_bytes]u8,
    /// Null for `OutputClaims.all`.
    output: ?AggregateClaims,
};

/// A request, as the server decodes it. Upstream: `Call`.
pub const Call = union(enum) {
    aggregate: Request,
    /// Claims, and their proof's bytes.
    verify: wire.Proven,
};

/// Why a request was refused, and what upstream's message says. Upstream: the `(Rejection,
/// String)` errors of `decode_request`.
pub const Refusal = union(enum) {
    /// `malformed request: <what>`.
    malformed: Malformed,
    unknown_operation: u8,
    too_many_children,
    too_many_blobs: u64,

    pub const Malformed = union(enum) {
        empty,
        trailing_bytes,
        claims,
        proof,
        no_rate,
        children,
        child_claims: u32,
        child_proof: u32,
        lean_xmss_signatures,
        lean_sphincs_signatures,
        blobs,
        output_claims,
        output,
    };

    pub fn rejection(refusal: Refusal) Rejection {
        const result: Rejection = switch (refusal) {
            .malformed, .unknown_operation => .malformed,
            .too_many_children, .too_many_blobs => .invalid_input,
        };
        assert(result != .invalid_signature);
        assert(result != .proving_failed);
        return result;
    }

    pub fn write(refusal: Refusal, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        switch (refusal) {
            .malformed => |what| {
                try writer.writeAll("malformed request: ");
                try write_malformed(what, writer);
            },
            .unknown_operation => |operation| {
                assert(operation != wire.operation_aggregate);
                try writer.print("unknown operation {d}", .{operation});
            },
            .too_many_children => try writer.writeAll("more than MAX_RECURSIONS children"),
            .too_many_blobs => |blobs| {
                assert(blobs > da_rows_max);
                try writer.print("{d} blobs: expected 1 to {d}", .{ blobs, da_rows_max });
            },
        }
    }

    fn write_malformed(what: Malformed, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        switch (what) {
            .child_claims => |index| {
                assert(index < recursions_max);
                try writer.print("child {d}'s claims", .{index});
            },
            .child_proof => |index| {
                assert(index < recursions_max);
                try writer.print("child {d}'s proof", .{index});
            },
            inline else => |_, tag| try writer.writeAll(comptime malformed_text(tag)),
        }
    }

    fn malformed_text(comptime tag: std.meta.Tag(Malformed)) []const u8 {
        comptime assert(tag != .child_claims);
        comptime assert(tag != .child_proof);
        return switch (tag) {
            .empty => "empty",
            .trailing_bytes => "trailing bytes",
            .claims => "claims",
            .proof => "proof",
            .no_rate => "no rate",
            .children => "children",
            .lean_xmss_signatures => "leanXMSS signatures",
            .lean_sphincs_signatures => "leanSPHINCS signatures",
            .blobs => "blobs",
            .output_claims => "output claims",
            .output => "output",
            .child_claims, .child_proof => unreachable,
        };
    }
};

/// Decodes a request body into `call`, or says why it is refused. Upstream: `decode_request`.
pub fn decode_request(body: []const u8, call: *Call) ?Refusal {
    assert(body.len <= request_bytes_max);
    var cursor: Cursor = .{ .rest = body };
    const operation = cursor.read_int(u8) orelse return .{ .malformed = .empty };
    switch (operation) {
        wire.operation_aggregate => {
            call.* = .{ .aggregate = undefined };
            if (decode_aggregate(&cursor, &call.aggregate)) |refusal| return refusal;
        },
        wire.operation_verify => {
            const claims = cursor.claims() orelse return .{ .malformed = .claims };
            const proof = cursor.bytes() orelse return .{ .malformed = .proof };
            call.* = .{ .verify = .{ .claims = claims, .proof = proof } };
        },
        else => return .{ .unknown_operation = operation },
    }
    if (!cursor.is_empty()) return .{ .malformed = .trailing_bytes };
    assert(body.len >= 1);
    return null;
}

/// A count of records of `size` bytes each, all of which must follow: a forged count reads
/// nothing. Upstream: `count`.
fn count(cursor: *Cursor, size: u64) ?u64 {
    assert(size > 0);
    const result = cursor.read_int(u64) orelse return null;
    const total = std.math.mul(u64, result, size) catch return null;
    if (total > cursor.rest.len) return null;
    assert(result <= cursor.rest.len);
    return result;
}

/// Upstream: `decode_aggregate`.
fn decode_aggregate(cursor: *Cursor, request: *Request) ?Refusal {
    request.log_inv_rate = cursor.read_int(u8) orelse return .{ .malformed = .no_rate };

    // Each child is at least its two lengths.
    const children = count(cursor, 16) orelse return .{ .malformed = .children };
    // `aggregate`'s bound, checked before decoding.
    if (children > recursions_max) return .too_many_children;
    request.children_count = @intCast(children);
    for (request.children[0..request.children_count], 0..) |*child, index| {
        const at: u32 = @intCast(index);
        const claims = cursor.claims() orelse return .{ .malformed = .{ .child_claims = at } };
        const proof = cursor.bytes() orelse return .{ .malformed = .{ .child_proof = at } };
        child.* = .{ .claims = claims, .proof = proof };
    }

    request.raw_lean_xmss = records(wire.RawLeanXmss, cursor) orelse {
        return .{ .malformed = .lean_xmss_signatures };
    };
    request.raw_lean_sphincs = records(wire.RawLeanSphincs, cursor) orelse {
        return .{ .malformed = .lean_sphincs_signatures };
    };
    const blobs = count(cursor, wire.blob_bytes) orelse return .{ .malformed = .blobs };
    // `BlobMatrix::build`'s bound, checked before queueing blobs that will be refused.
    if (blobs > da_rows_max) return .{ .too_many_blobs = blobs };
    const blob_bytes = cursor.take(blobs * wire.blob_bytes).?;
    request.blobs = std.mem.bytesAsSlice([wire.blob_bytes]u8, blob_bytes);
    assert(request.blobs.len == blobs);
    assert(request.children_count <= recursions_max);

    request.output = switch (cursor.read_int(u8) orelse return .{ .malformed = .output }) {
        0 => null,
        1 => cursor.claims() orelse return .{ .malformed = .output_claims },
        else => return .{ .malformed = .output },
    };
    return null;
}

/// A count of fixed-size records, then the records, as a view.
fn records(comptime Record: type, cursor: *Cursor) ?[]const Record {
    comptime assert(@alignOf(Record) == 1);
    const records_count = count(cursor, @sizeOf(Record)) orelse return null;
    const bytes = cursor.take(records_count * @sizeOf(Record)).?;
    const result = std.mem.bytesAsSlice(Record, bytes);
    assert(result.len == records_count);
    return result;
}

/// A request's outcome: claims and a proof, or a refusal and its message. Upstream: `Outcome`.
pub const Outcome = wire.Response(wire.Proven);

/// The bytes of the frame `encode_response` writes.
pub fn response_bytes(outcome: *const Outcome) u64 {
    const result = wire.length_bytes + 1 + switch (outcome.*) {
        .ok => |*proven| wire.field_bytes(proven.claims.encoded_bytes()) +
            wire.field_bytes(proven.proof.len),
        .rejected => |rejected| wire.field_bytes(rejected.message.len),
    };
    assert(result > wire.length_bytes + 1);
    assert(result >= wire.length_bytes + 1 + 8);
    return result;
}

/// Upstream: `encode_response`.
pub fn encode_response(outcome: *const Outcome, target: []u8) []u8 {
    const total = response_bytes(outcome);
    assert(target.len >= total);
    var frame: Frame = .init(target[0..@intCast(total)]);
    switch (outcome.*) {
        .ok => |*proven| {
            frame.write_int(u8, wire.status_ok);
            frame.write_claims(&proven.claims);
            frame.write_bytes(proven.proof);
        },
        .rejected => |rejected| {
            frame.write_int(u8, @backingInt(rejected.rejection));
            frame.write_bytes(rejected.message);
        },
    }
    const result = frame.finish();
    assert(result.len == total);
    return result;
}

/// A verify request's response: whether the proof is valid. Upstream: `encode_verdict`.
pub fn encode_verdict(valid: bool, target: *[wire.length_bytes + 2]u8) []u8 {
    var frame: Frame = .init(target);
    frame.write_int(u8, wire.status_ok);
    frame.write_int(u8, @intFromBool(valid));
    const result = frame.finish();
    assert(result.len == target.len);
    assert(result[wire.length_bytes] == wire.status_ok);
    return result;
}

const testing = std.testing;

/// The body of a frame, after checking its length. Upstream: `body`, in the tests.
fn body_of(frame: []const u8) []const u8 {
    assert(frame.len >= wire.length_bytes);
    const length = std.mem.readInt(u64, frame[0..wire.length_bytes], .little);
    assert(length == frame.len - wire.length_bytes);
    return frame[wire.length_bytes..];
}

test "sidecar: the hello round trips" {
    const hello: wire.Hello = .{
        .max_request = 1 << 30,
        .tag = @import("client.zig").verifier_tag,
        .prover = "stable",
    };
    var target: [128]u8 = undefined;
    const bytes = body_of(encode_hello(&hello, &target));
    try testing.expectEqual(wire.version, wire.hello_version(bytes).?);
    const decoded = wire.decode_hello(bytes).?;
    try testing.expectEqual(hello.max_request, decoded.max_request);
    try testing.expectEqualStrings(hello.tag, decoded.tag);
    try testing.expectEqualStrings(hello.prover, decoded.prover);
    try testing.expectEqual(null, wire.decode_hello(bytes[0 .. bytes.len - 1]));
    var longer: [128]u8 = undefined;
    @memcpy(longer[0..bytes.len], bytes);
    longer[bytes.len] = 0;
    try testing.expectEqual(null, wire.decode_hello(longer[0 .. bytes.len + 1]));
    var other: [128]u8 = undefined;
    @memcpy(other[0..bytes.len], bytes);
    other[0] ^= 1;
    try testing.expectEqual(null, wire.hello_version(other[0..bytes.len]));
}

test "sidecar: responses round trip" {
    var target: [256]u8 = undefined;
    const proven: Outcome = .{ .ok = .{ .claims = .empty, .proof = &.{ 1, 2, 3 } } };
    const decoded = wire.decode_response(body_of(encode_response(&proven, &target))).?;
    try testing.expect(decoded.ok.claims.equal(&AggregateClaims.empty));
    try testing.expectEqualSlices(u8, &.{ 1, 2, 3 }, decoded.ok.proof);

    const rejection: Outcome = .{ .rejected = .{
        .rejection = .invalid_input,
        .message = "log_inv_rate out of range",
    } };
    const refused = wire.decode_response(body_of(encode_response(&rejection, &target))).?;
    try testing.expectEqual(Rejection.invalid_input, refused.rejected.rejection);
    try testing.expectEqualStrings("log_inv_rate out of range", refused.rejected.message);
    try testing.expectEqual(null, wire.decode_response(&.{ 42, 0, 0, 0, 0, 0, 0, 0, 0 }));

    var verdict: [wire.length_bytes + 2]u8 = undefined;
    try testing.expect(wire.decode_verdict(body_of(encode_verdict(true, &verdict))).?.ok);
    try testing.expect(!wire.decode_verdict(body_of(encode_verdict(false, &verdict))).?.ok);
}

/// The inputs of upstream's request test, each byte different from its neighbours.
const TestInputs = struct {
    xmss: wire.RawLeanXmss,
    sphincs: wire.RawLeanSphincs,
    blob: wire.Blob,
    xmss_claim: schemes.claims.LeanXmssClaim,
    sphincs_claim: schemes.claims.LeanSphincsClaim,
    root: [32]u8,

    fn init(inputs: *TestInputs) void {
        inputs.xmss.public_key = .from_bytes(&@as([32]u8, @splat(1)));
        inputs.xmss.message = @splat(2);
        for (&inputs.xmss.signature, 0..) |*byte, i| byte.* = @truncate(i);
        inputs.sphincs.public_key = .from_bytes(&@as([32]u8, @splat(3)));
        inputs.sphincs.message = @splat(4);
        for (&inputs.sphincs.signature, 0..) |*byte, i| byte.* = @truncate(i * 7);
        for (&inputs.blob, 0..) |*symbol, i| symbol.* = (@as(u128, i) << 100) | i;
        inputs.xmss_claim = .{ .public_key = inputs.xmss.public_key, .message = @splat(2) };
        inputs.sphincs_claim = .{ .public_key = inputs.sphincs.public_key, .message = @splat(4) };
        inputs.root = @splat(5);
        assert(inputs.xmss.signature[2403] == @as(u8, @truncate(2403)));
        assert(inputs.blob[1] == (1 << 100) | 1);
    }

    fn only(inputs: *const TestInputs) AggregateClaims {
        assert(inputs.root[0] == 5);
        assert(inputs.xmss_claim.message[0] == 2);
        return .{
            .lean_xmss = (&inputs.xmss_claim)[0..1],
            .lean_sphincs = (&inputs.sphincs_claim)[0..1],
            .da_commitment = &inputs.root,
        };
    }
};

fn expect_request(request: *const Request, inputs: *const TestInputs) !void {
    assert(request.children_count <= recursions_max);
    assert(inputs.blob.len == wire.blob_symbols);
    const only = inputs.only();
    try testing.expectEqual(3, request.log_inv_rate);
    try testing.expectEqual(1, request.children_count);
    try testing.expect(request.children[0].claims.equal(&only));
    try testing.expectEqualSlices(u8, &.{ 6, 7, 8 }, request.children[0].proof);
    try testing.expectEqualSlices(u8, std.mem.asBytes(&inputs.xmss), std.mem.sliceAsBytes(
        request.raw_lean_xmss,
    ));
    try testing.expectEqualSlices(u8, std.mem.asBytes(&inputs.sphincs), std.mem.sliceAsBytes(
        request.raw_lean_sphincs,
    ));
    try testing.expectEqual(1, request.blobs.len);
    for (inputs.blob, 0..) |symbol, i| {
        const bytes = request.blobs[0][i * 16 ..][0..16];
        try testing.expectEqual(symbol, std.mem.readInt(u128, bytes, .little));
    }
    try testing.expect(request.output.?.equal(&only));
}

/// The frame of an aggregate request of `children` empty children and `blobs` zero blobs.
fn encode_empty(gpa: std.mem.Allocator, children: u32, blobs: u32) ![]u8 {
    assert(children <= 2 * recursions_max);
    assert(blobs <= 2 * da_rows_max);
    const proven = try gpa.alloc(wire.Proven, children);
    defer gpa.free(proven);
    @memset(proven, .{ .claims = .empty, .proof = &.{} });
    const blob_list = try gpa.alloc(wire.Blob, blobs);
    defer gpa.free(blob_list);
    @memset(blob_list, @splat(0));
    const request: wire.AggregateRequest = .{
        .children = proven,
        .raw_lean_xmss = &.{},
        .raw_lean_sphincs = &.{},
        .blobs = blob_list,
        .output = .all,
        .log_inv_rate = 1,
    };
    const frame = try gpa.alloc(u8, wire.aggregate_request_bytes(&request));
    _ = wire.encode_request(&request, frame);
    return frame;
}

// A request decodes to what was encoded, and every truncation, and a trailing byte, is refused,
// never a crash. Upstream: `requests_round_trip_and_truncations_are_refused`.
test "sidecar: requests round trip and truncations are refused" {
    const gpa = testing.allocator;
    const inputs = try gpa.create(TestInputs);
    defer gpa.destroy(inputs);
    inputs.init();
    const only = inputs.only();
    const child: wire.Proven = .{ .claims = only, .proof = &.{ 6, 7, 8 } };
    const request: wire.AggregateRequest = .{
        .children = (&child)[0..1],
        .raw_lean_xmss = (&inputs.xmss)[0..1],
        .raw_lean_sphincs = (&inputs.sphincs)[0..1],
        .blobs = @as(*const [1]wire.Blob, &inputs.blob),
        .output = .{ .only = &only },
        .log_inv_rate = 3,
    };
    const frame = try gpa.alloc(u8, wire.aggregate_request_bytes(&request) + 1);
    defer gpa.free(frame);
    const bytes = body_of(wire.encode_request(&request, frame));
    var call: Call = undefined;
    try testing.expectEqual(null, decode_request(bytes, &call));
    try expect_request(&call.aggregate, inputs);
    for (0..bytes.len) |length| {
        try testing.expect(decode_request(bytes[0..length], &call) != null);
    }
    frame[frame.len - 1] = 0;
    const trailing = decode_request(frame[wire.length_bytes..], &call).?;
    try testing.expectEqual(Refusal{ .malformed = .trailing_bytes }, trailing);

    // A count no body could hold.
    const huge = [_]u8{ wire.operation_aggregate, 1 } ++ @as([8]u8, @splat(0xff));
    try testing.expectEqual(Refusal{ .malformed = .children }, decode_request(&huge, &call).?);
    const many = try encode_empty(gpa, recursions_max + 1, 0);
    defer gpa.free(many);
    try testing.expectEqual(Refusal.too_many_children, decode_request(body_of(many), &call).?);
    const many_blobs = try encode_empty(gpa, 0, da_rows_max + 1);
    defer gpa.free(many_blobs);
    const refusal = decode_request(body_of(many_blobs), &call).?;
    try testing.expectEqual(Rejection.invalid_input, refusal.rejection());
    try testing.expectEqual(Refusal{ .too_many_blobs = da_rows_max + 1 }, refusal);
}

fn expect_refusal(expected: []const u8, refusal: Refusal) !void {
    assert(expected.len > 0);
    assert(expected.len <= 128);
    var buffer: [128]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buffer);
    try refusal.write(&writer);
    try testing.expectEqualStrings(expected, writer.buffered());
}

test "sidecar: refusals say what upstream says" {
    var call: Call = undefined;
    try expect_refusal("malformed request: empty", decode_request(&.{}, &call).?);
    try expect_refusal("unknown operation 9", decode_request(&.{9}, &call).?);
    try expect_refusal("malformed request: no rate", decode_request(&.{1}, &call).?);
    try expect_refusal("malformed request: claims", decode_request(&.{2}, &call).?);
    try expect_refusal("malformed request: child 3's proof", .{
        .malformed = .{ .child_proof = 3 },
    });
    try expect_refusal("more than MAX_RECURSIONS children", .too_many_children);
    try expect_refusal("33 blobs: expected 1 to 32", .{ .too_many_blobs = 33 });
    try expect_refusal("malformed request: leanSPHINCS signatures", .{
        .malformed = .lean_sphincs_signatures,
    });
}
