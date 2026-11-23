//! The protocol from the client's side: a connection to a sidecar, for one request at a time.
//! Proofs are their bytes, as the library's `AggregateProof::to_bytes` writes them.
//!
//! The client keeps no memory of its own. Every frame, the request going out and then the
//! response coming in, is written to storage the caller owns, `storage_bytes` long, and what a
//! call returns are views into it, valid until the next call.
//!
//! After a failure other than `rejected`, the connection is in an unknown state: close it and
//! connect again.
//!
//! Upstream: `crates/sidecar/src/client.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const schemes = @import("../schemes/schemes.zig");
const sidecar = @import("sidecar.zig");
const wire = @import("wire.zig");
const assert = stdx.assert;
const AggregateClaims = schemes.claims.AggregateClaims;
const Failure = sidecar.Failure;
const IoError = sidecar.IoError;
const UnixStream = sidecar.UnixStream;

/// The verifier this client verifies for, which the sidecar must prove for. Upstream: `TAG`.
pub const verifier_tag = constants.tag;

/// The longest response read beyond the request's length, which bounds the claims it carries:
/// room for a hello, a verdict or a proof, far more than any takes. Upstream: `ROOM`.
pub const room: u64 = 16 << 20;

/// The longest request body sent: the max request every sidecar announces. Upstream's client
/// takes whatever its sidecar announces. This one holds a sidecar that announces more to this,
/// so that its storage has a fixed size. Upstream: `MAX_REQUEST`, in `server.rs`.
pub const request_bytes_max: u64 = 64 << 20;

/// The storage a client writes its frames to: the longest request frame, and room for a response
/// up to `room` bytes longer.
pub const storage_bytes: u64 = wire.length_bytes + request_bytes_max + room;

pub const Client = struct {
    stream: UnixStream,
    /// The longest request body the sidecar takes, as its hello says, up to `request_bytes_max`.
    max_request: u64,
    /// The caller's, `storage_bytes` long.
    storage: []u8,

    pub const Connected = struct {
        client: Client,
        /// The sidecar's hello, whose fields are views into the client's storage.
        hello: wire.Hello,
    };

    /// Connects to the sidecar listening on `path`, and checks it speaks this protocol version
    /// and proves for this verifier. Upstream: `Client::connect`.
    pub fn connect(path: []const u8, storage: []u8, failure: *Failure) error{Failed}!Connected {
        assert(storage.len == storage_bytes);
        assert(path.len > 0);
        var io_error: IoError = undefined;
        const stream = UnixStream.connect(path, &io_error) catch {
            failure.* = .{ .io = io_error };
            return error.Failed;
        };
        return handshake(stream, storage, failure);
    }

    /// Reads and checks the hello on a connected stream, which the client then owns: a failure
    /// closes it. The second half of `connect`.
    pub fn handshake(
        stream: UnixStream,
        storage: []u8,
        failure: *Failure,
    ) error{Failed}!Connected {
        errdefer stream.close();
        assert(storage.len == storage_bytes);
        var io_error: IoError = undefined;
        const incoming = wire.read_frame(stream, room, storage, &io_error) catch {
            failure.* = .{ .io = io_error };
            return error.Failed;
        };
        const body: []const u8 = switch (incoming) {
            .body => |body| body,
            .end => {
                failure.* = .{ .io = .closed_before_hello };
                return error.Failed;
            },
            // Not a hello, as `hello_version` then says.
            .too_large => &.{},
        };
        const version = wire.hello_version(body) orelse {
            failure.* = .{ .incompatible = .not_sidecar };
            return error.Failed;
        };
        if (version != wire.version) {
            failure.* = .{ .incompatible = .{ .version = version } };
            return error.Failed;
        }
        const hello = wire.decode_hello(body) orelse {
            failure.* = .{ .protocol = .hello_undecodable };
            return error.Failed;
        };
        if (!std.mem.eql(u8, hello.tag, verifier_tag)) {
            failure.* = .{ .incompatible = .{ .verifier = hello.tag } };
            return error.Failed;
        }
        const max_request = @min(hello.max_request, request_bytes_max);
        assert(max_request <= request_bytes_max);
        return .{
            .client = .{ .stream = stream, .max_request = max_request, .storage = storage },
            .hello = hello,
        };
    }

    pub fn close(client: *Client) void {
        assert(client.storage.len == storage_bytes);
        client.stream.close();
        client.* = undefined;
    }

    /// How long a call may wait on the sidecar, reading or writing, before it fails with an I/O
    /// failure, null to wait as long as it takes. After a timeout, close the client.
    /// Upstream: `Client::set_timeout`.
    pub fn set_timeout(client: *Client, timeout_ns: ?u64, failure: *Failure) error{Failed}!void {
        assert(client.storage.len == storage_bytes);
        var io_error: IoError = undefined;
        client.stream.set_timeout(timeout_ns, &io_error) catch {
            failure.* = .{ .io = io_error };
            return error.Failed;
        };
    }

    /// The library's `aggregate`, proven by the sidecar. The claims and the proof are views into
    /// the client's storage. As with the library, children must be valid, or proving fails.
    /// Upstream: `Client::aggregate`.
    pub fn aggregate(
        client: *Client,
        request: *const wire.AggregateRequest,
        failure: *Failure,
    ) error{Failed}!wire.Proven {
        try client.check_length(wire.aggregate_request_bytes(request), failure);
        const frame = wire.encode_request(request, client.storage);
        assert(frame.len == wire.aggregate_request_bytes(request));
        const body = try client.call(frame, failure);
        return answer(wire.Proven, wire.decode_response(body), failure);
    }

    /// The library's `AggregateProof::verify`, run by the sidecar: whether `proof` proves
    /// `claims`. Bytes that do not decode prove nothing. Upstream: `Client::verify`.
    pub fn verify(
        client: *Client,
        claims: *const AggregateClaims,
        proof: []const u8,
        failure: *Failure,
    ) error{Failed}!bool {
        try client.check_length(wire.verify_request_bytes(claims, proof), failure);
        const frame = wire.encode_verify(claims, proof, client.storage);
        assert(frame.len == wire.verify_request_bytes(claims, proof));
        const body = try client.call(frame, failure);
        return answer(bool, wire.decode_verdict(body), failure);
    }

    /// Refuses a request longer than the sidecar takes, before anything is written.
    fn check_length(client: *const Client, frame_bytes: u64, failure: *Failure) error{Failed}!void {
        assert(frame_bytes > wire.length_bytes);
        assert(client.max_request <= request_bytes_max);
        const length = frame_bytes - wire.length_bytes;
        if (length <= client.max_request) return;
        failure.* = .{ .rejected = .{
            .rejection = .malformed,
            .message = .{ .request_too_long = .{ .length = length, .max = client.max_request } },
        } };
        return error.Failed;
    }

    /// Sends a request frame and reads the response's body over it. Upstream: `Client::call`.
    fn call(client: *Client, request: []const u8, failure: *Failure) error{Failed}![]const u8 {
        assert(request.len <= wire.length_bytes + client.max_request);
        var io_error: IoError = undefined;
        client.stream.write_all(request, &io_error) catch {
            failure.* = .{ .io = io_error };
            return error.Failed;
        };
        const length_max = request.len + room;
        assert(length_max <= client.storage.len);
        const storage = client.storage;
        const incoming = wire.read_frame(client.stream, length_max, storage, &io_error) catch {
            failure.* = .{ .io = io_error };
            return error.Failed;
        };
        switch (incoming) {
            .body => |body| return body,
            .end => failure.* = .{ .io = .unexpected_eof },
            .too_large => |length| failure.* = .{ .protocol = .{ .response_too_long = length } },
        }
        return error.Failed;
    }
};

/// A decoded response as the client's result. Upstream: `answer`.
fn answer(
    comptime T: type,
    decoded: ?wire.Response(T),
    failure: *Failure,
) error{Failed}!T {
    const response = decoded orelse {
        failure.* = .{ .protocol = .response_undecodable };
        return error.Failed;
    };
    switch (response) {
        .ok => |value| return value,
        .rejected => |rejected| {
            assert(rejected.message.len <= room);
            failure.* = .{ .rejected = .{
                .rejection = rejected.rejection,
                .message = .{ .text = rejected.message },
            } };
            return error.Failed;
        },
    }
}

comptime {
    assert(storage_bytes == 8 + (64 << 20) + (16 << 20));
    assert(room >= 1 << 20);
}
