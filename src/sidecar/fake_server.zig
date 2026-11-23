//! A scripted sidecar for tests, which speaks the protocol through the server's half of the wire
//! on a Unix socket, in a thread of the test. It proves nothing: a "proof" is a fixed prefix and
//! the claims' encoding, so verifying one is comparing bytes, and a test can drive every path of
//! the client and of the C ABI without upstream's sidecar. The bindings' tests run against
//! upstream's real one.
//!
//! Test-only. Upstream: the behaviour of `connection` and `prove_forever` in
//! `crates/sidecar/src/server.rs`, minus the proving.

const std = @import("std");
const stdx = @import("../stdx.zig");
const schemes = @import("../schemes/schemes.zig");
const sidecar = @import("sidecar.zig");
const wire = @import("wire.zig");
const wire_server = @import("wire_server.zig");
const assert = stdx.assert;
const linux = std.os.linux;
const claims_module = schemes.claims;
const AggregateClaims = claims_module.AggregateClaims;
const IoError = sidecar.IoError;
const UnixStream = sidecar.UnixStream;
// The C ABI's sort, which the fake's claims follow as the library's do.
const sorted_claims = @import("../c_abi/aggregate.zig").sorted_claims;

/// A fake proof starts with these bytes, then the claims' encoding.
pub const proof_prefix = "fake proof of ";
/// The prover the fake's hello names.
pub const prover = "fake";
/// The most claims of one scheme an aggregate of the fake holds.
const claims_max = 64;
/// The most connections and requests the fake serves before it stops on its own.
const connections_max = 64;
const requests_max = 1024;
/// The longest request the fake reads.
const storage_bytes = 1 << 20;

pub const Options = struct {
    /// The hello's body, or null for the standard one.
    hello: ?[]const u8 = null,
    /// Close every connection before its hello.
    close_before_hello: bool = false,
    /// What every response is.
    respond: Respond = .prove,
    /// The max request the standard hello announces.
    max_request: u64 = wire_server.request_bytes_max,
};

pub const Respond = enum {
    /// Fake proofs, checked by comparing bytes.
    prove,
    /// A body that does not decode.
    garbage,
    /// No response: the connection closes.
    hang_up,
    /// A rejection of every request.
    refuse,
    /// No response, and the connection stays open until the client closes it.
    silent,
};

pub const FakeServer = struct {
    listener: i32,
    options: Options,
    storage: []u8,
    response: []u8,
    thread: std.Thread,
    stopping: std.atomic.Value(bool),
    /// The connection being served, -1 for none, which `stop` shuts down.
    connection: std.atomic.Value(i32),
    /// Requests answered so far.
    requests: std.atomic.Value(u32),

    /// Listens on `path` and serves in a thread of its own, until `stop`.
    pub fn start(
        fake: *FakeServer,
        gpa: std.mem.Allocator,
        path: []const u8,
        options: Options,
    ) !void {
        assert(path.len > 0);
        assert(path.len < 108);
        const made = linux.socket(linux.AF.UNIX, linux.SOCK.STREAM | linux.SOCK.CLOEXEC, 0);
        if (linux.errno(made) != .SUCCESS) return error.Socket;
        fake.listener = @intCast(made);
        errdefer _ = linux.close(fake.listener);
        var address: linux.sockaddr.un = .{ .path = @splat(0) };
        @memcpy(address.path[0..path.len], path);
        const bound = linux.bind(fake.listener, @ptrCast(&address), @sizeOf(linux.sockaddr.un));
        if (linux.errno(bound) != .SUCCESS) return error.Bind;
        if (linux.errno(linux.listen(fake.listener, 16)) != .SUCCESS) return error.Listen;

        fake.options = options;
        fake.storage = try gpa.alloc(u8, storage_bytes);
        errdefer gpa.free(fake.storage);
        fake.response = try gpa.alloc(u8, storage_bytes);
        errdefer gpa.free(fake.response);
        fake.stopping = .init(false);
        fake.connection = .init(-1);
        fake.requests = .init(0);
        fake.thread = try std.Thread.spawn(.{}, run, .{fake});
    }

    pub fn stop(fake: *FakeServer, gpa: std.mem.Allocator) void {
        assert(fake.listener >= 0);
        assert(fake.storage.len == storage_bytes);
        fake.stopping.store(true, .seq_cst);
        // Shutting the listener down wakes the thread from `accept`, and shutting the connection
        // down wakes it from a read, as a sidecar that dies closes its connections.
        _ = linux.shutdown(fake.listener, linux.SHUT.RDWR);
        const connection = fake.connection.load(.seq_cst);
        if (connection >= 0) _ = linux.shutdown(connection, linux.SHUT.RDWR);
        fake.thread.join();
        _ = linux.close(fake.listener);
        gpa.free(fake.storage);
        gpa.free(fake.response);
        fake.* = undefined;
    }

    fn run(fake: *FakeServer) void {
        assert(fake.storage.len == storage_bytes);
        assert(fake.listener >= 0);
        for (0..connections_max) |_| {
            const accepted = linux.accept4(fake.listener, null, null, linux.SOCK.CLOEXEC);
            if (linux.errno(accepted) != .SUCCESS) return;
            const stream: UnixStream = .{ .fd = @intCast(accepted) };
            fake.connection.store(stream.fd, .seq_cst);
            defer {
                fake.connection.store(-1, .seq_cst);
                stream.close();
            }
            if (fake.stopping.load(.seq_cst)) return;
            fake.serve(stream) catch {};
        }
    }

    /// One connection: its hello, then each request in turn, until the client closes it.
    /// Upstream: `connection`.
    fn serve(fake: *FakeServer, stream: UnixStream) error{Io}!void {
        assert(stream.fd >= 0);
        if (fake.options.close_before_hello) return;
        assert(fake.response.len == storage_bytes);
        var io_error: IoError = undefined;
        try stream.write_all(fake.hello_frame(), &io_error);
        for (0..requests_max) |_| {
            const incoming = try wire.read_frame(stream, storage_bytes, fake.storage, &io_error);
            const body = switch (incoming) {
                .body => |body| body,
                .end, .too_large => return,
            };
            if (fake.options.respond == .hang_up) return;
            if (fake.options.respond == .silent) continue;
            const response = fake.respond(body);
            _ = fake.requests.fetchAdd(1, .monotonic);
            try stream.write_all(response, &io_error);
        }
    }

    fn hello_frame(fake: *FakeServer) []const u8 {
        assert(!fake.options.close_before_hello);
        assert(fake.response.len == storage_bytes);
        if (fake.options.hello) |body| {
            var frame: wire.Frame = .init(fake.response[0 .. wire.length_bytes + body.len]);
            frame.write_raw(body);
            return frame.finish();
        }
        const hello: wire.Hello = .{
            .max_request = fake.options.max_request,
            .tag = @import("client.zig").verifier_tag,
            .prover = prover,
        };
        return wire_server.encode_hello(&hello, fake.response);
    }

    fn respond(fake: *FakeServer, body: []const u8) []const u8 {
        assert(body.len <= storage_bytes);
        assert(fake.response.len == storage_bytes);
        switch (fake.options.respond) {
            .garbage => {
                var frame: wire.Frame = .init(fake.response[0 .. wire.length_bytes + 1]);
                frame.write_int(u8, 42);
                return frame.finish();
            },
            .refuse => return refuse(.invalid_input, "refused by the fake", fake.response),
            .prove => {},
            .hang_up, .silent => unreachable,
        }
        var call: wire_server.Call = undefined;
        if (wire_server.decode_request(body, &call)) |refusal| {
            var message_buffer: [128]u8 = undefined;
            var writer: std.Io.Writer = .fixed(&message_buffer);
            refusal.write(&writer) catch unreachable;
            return refuse(refusal.rejection(), writer.buffered(), fake.response);
        }
        switch (call) {
            .verify => |*proven| {
                var expected: [storage_bytes / 2]u8 = undefined;
                const valid = std.mem.eql(u8, proven.proof, proof_bytes(&proven.claims, &expected));
                return wire_server.encode_verdict(valid, fake.response[0 .. wire.length_bytes + 2]);
            },
            .aggregate => |*request| return prove(request, fake.response),
        }
    }
};

fn refuse(rejection: sidecar.Rejection, message: []const u8, target: []u8) []const u8 {
    assert(message.len > 0);
    assert(target.len >= wire.length_bytes + 1 + 8 + message.len);
    const outcome: wire_server.Outcome = .{
        .rejected = .{ .rejection = rejection, .message = message },
    };
    return wire_server.encode_response(&outcome, target);
}

/// The fake proof of `claims`, written to `target`.
pub fn proof_bytes(claims: *const AggregateClaims, target: []u8) []const u8 {
    const encoded_bytes = claims.encoded_bytes();
    assert(target.len >= proof_prefix.len + encoded_bytes);
    @memcpy(target[0..proof_prefix.len], proof_prefix);
    const encoded = claims.to_bytes(target[proof_prefix.len..]);
    assert(encoded.len == encoded_bytes);
    return target[0 .. proof_prefix.len + encoded.len];
}

/// Every claim the request covers, sorted and once each, and its fake proof. As the library's
/// `aggregate` with `OutputClaims::All`, but checking nothing: the C ABI checks signatures first.
fn prove(request: *const wire_server.Request, target: []u8) []const u8 {
    var xmss: [claims_max]claims_module.LeanXmssClaim = undefined;
    var sphincs: [claims_max]claims_module.LeanSphincsClaim = undefined;
    var xmss_count: u32 = 0;
    var sphincs_count: u32 = 0;
    for (request.children[0..request.children_count]) |*child| {
        for (child.claims.lean_xmss) |claim| {
            xmss[xmss_count] = claim;
            xmss_count += 1;
        }
        for (child.claims.lean_sphincs) |claim| {
            sphincs[sphincs_count] = claim;
            sphincs_count += 1;
        }
    }
    for (request.raw_lean_xmss) |*raw| {
        xmss[xmss_count] = .{ .public_key = raw.public_key, .message = raw.message };
        xmss_count += 1;
    }
    for (request.raw_lean_sphincs) |*raw| {
        sphincs[sphincs_count] = .{ .public_key = raw.public_key, .message = raw.message };
        sphincs_count += 1;
    }
    assert(xmss_count <= claims_max);
    assert(sphincs_count <= claims_max);
    if (xmss_count + sphincs_count == 0) {
        return refuse(.invalid_input, "nothing to publish", target);
    }
    const claims: AggregateClaims = .{
        .lean_xmss = sorted_claims(
            claims_module.LeanXmssClaim,
            std.mem.sliceAsBytes(xmss[0..xmss_count]),
        ),
        .lean_sphincs = sorted_claims(
            claims_module.LeanSphincsClaim,
            std.mem.sliceAsBytes(sphincs[0..sphincs_count]),
        ),
        .da_commitment = null,
    };
    var proof: [storage_bytes / 2]u8 = undefined;
    const outcome: wire_server.Outcome = .{
        .ok = .{ .claims = claims, .proof = proof_bytes(&claims, &proof) },
    };
    return wire_server.encode_response(&outcome, target);
}

/// A fake sidecar on a socket in a directory of its own under `.zig-cache/tmp`.
pub const TestSidecar = struct {
    tmp: std.testing.TmpDir,
    path_buffer: [108]u8,
    path: []const u8,
    fake: FakeServer,

    pub fn start(test_sidecar: *TestSidecar, options: Options) !void {
        test_sidecar.tmp = std.testing.tmpDir(.{});
        errdefer test_sidecar.tmp.cleanup();
        test_sidecar.path = try std.fmt.bufPrint(
            &test_sidecar.path_buffer,
            ".zig-cache/tmp/{s}/s.sock",
            .{test_sidecar.tmp.sub_path},
        );
        assert(test_sidecar.path.len < 108);
        try test_sidecar.fake.start(std.testing.allocator, test_sidecar.path, options);
    }

    pub fn stop(test_sidecar: *TestSidecar) void {
        assert(test_sidecar.path.len > 0);
        test_sidecar.fake.stop(std.testing.allocator);
        test_sidecar.tmp.cleanup();
        test_sidecar.* = undefined;
    }
};
