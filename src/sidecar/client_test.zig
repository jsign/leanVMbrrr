//! The client against the fake sidecar of `fake_server.zig`: each failure of `SidecarError`, and
//! its text as upstream's `Display` writes it. The bindings' tests run the client against
//! upstream's own sidecar.
//!
//! Test-only. Upstream: `crates/sidecar/src/client.rs`, `crates/sidecar/src/lib.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const schemes = @import("../schemes/schemes.zig");
const sidecar = @import("sidecar.zig");
const wire = @import("wire.zig");
const fake_server = @import("fake_server.zig");
const assert = stdx.assert;
const testing = std.testing;
const claims_module = schemes.claims;
const AggregateClaims = claims_module.AggregateClaims;
const Client = sidecar.Client;
const Failure = sidecar.Failure;
const TestSidecar = fake_server.TestSidecar;
const storage_bytes = sidecar.client.storage_bytes;

fn expect_failure(expected: []const u8, failure: *const Failure) !void {
    assert(expected.len > 0);
    assert(expected.len <= 512);
    var buffer: [512]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buffer);
    try failure.write(&writer);
    try testing.expectEqualStrings(expected, writer.buffered());
}

/// Connects to a fake started with `options`, and returns what connecting says.
fn connect_with(options: fake_server.Options, storage: []u8, failure: *Failure) !void {
    assert(storage.len == storage_bytes);
    var test_sidecar: TestSidecar = undefined;
    try test_sidecar.start(options);
    defer test_sidecar.stop();
    var connected = try Client.connect(test_sidecar.path, storage, failure);
    connected.client.close();
}

test "sidecar: the client proves and verifies through the fake" {
    const storage = try testing.allocator.alloc(u8, storage_bytes);
    defer testing.allocator.free(storage);
    var test_sidecar: TestSidecar = undefined;
    try test_sidecar.start(.{});
    defer test_sidecar.stop();
    var failure: Failure = undefined;
    var connected = try Client.connect(test_sidecar.path, storage, &failure);
    defer connected.client.close();
    try testing.expectEqualStrings(fake_server.prover, connected.hello.prover);
    var client = &connected.client;

    // Two leanXMSS records out of order, one twice: the claims come back sorted, once each.
    var records: [3]wire.RawLeanXmss = undefined;
    for (&records, [_]u8{ 9, 3, 9 }) |*record, fill| {
        record.public_key = .from_bytes(&@as([32]u8, @splat(fill)));
        record.message = @splat(fill +% 1);
        record.signature = @splat(0);
    }
    const request: wire.AggregateRequest = .{
        .children = &.{},
        .raw_lean_xmss = &records,
        .raw_lean_sphincs = &.{},
        .blobs = &.{},
        .output = .all,
        .log_inv_rate = 2,
    };
    const proven = try client.aggregate(&request, &failure);
    try testing.expectEqual(2, proven.claims.lean_xmss.len);
    try testing.expectEqual(3, proven.claims.lean_xmss[0].message[0] - 1);
    try testing.expectEqual(0, proven.claims.lean_sphincs.len);

    // The proof outlives the call only as a copy: the next call writes over the storage.
    var claims_bytes: [256]u8 = undefined;
    const claims = AggregateClaims.from_bytes(proven.claims.to_bytes(&claims_bytes)).?;
    var proof_buffer: [512]u8 = undefined;
    const proof = proof_buffer[0..proven.proof.len];
    @memcpy(proof, proven.proof);
    try testing.expect(try client.verify(&claims, proof, &failure));
    proof[proof.len - 1] ^= 1;
    try testing.expect(!try client.verify(&claims, proof, &failure));
    try testing.expectEqual(3, test_sidecar.fake.requests.load(.monotonic));
}

test "sidecar: a refused request leaves the connection usable" {
    const storage = try testing.allocator.alloc(u8, storage_bytes);
    defer testing.allocator.free(storage);
    var test_sidecar: TestSidecar = undefined;
    try test_sidecar.start(.{ .respond = .refuse, .max_request = 100 });
    defer test_sidecar.stop();
    var failure: Failure = undefined;
    var connected = try Client.connect(test_sidecar.path, storage, &failure);
    defer connected.client.close();
    var client = &connected.client;

    const claims: AggregateClaims = .empty;
    try testing.expectError(error.Failed, client.verify(&claims, &.{0}, &failure));
    try expect_failure("sidecar refused (InvalidInput): refused by the fake", &failure);
    try testing.expectError(error.Failed, client.verify(&claims, &.{0}, &failure));
    try testing.expectEqual(2, test_sidecar.fake.requests.load(.monotonic));

    // Longer than the sidecar takes: refused before it is sent.
    const proof: [100]u8 = @splat(7);
    try testing.expectError(error.Failed, client.verify(&claims, &proof, &failure));
    try expect_failure(
        "sidecar refused (Malformed): a request of 134 bytes, the sidecar takes at most 100",
        &failure,
    );
    try testing.expectEqual(2, test_sidecar.fake.requests.load(.monotonic));
}

test "sidecar: a sidecar's broken answers are failures" {
    const storage = try testing.allocator.alloc(u8, storage_bytes);
    defer testing.allocator.free(storage);
    const claims: AggregateClaims = .empty;
    var failure: Failure = undefined;
    const cases = [_]struct { respond: fake_server.Respond, text: []const u8 }{
        .{ .respond = .garbage, .text = "sidecar protocol: a response that does not decode" },
        .{ .respond = .hang_up, .text = "sidecar connection: unexpected end of file" },
    };
    for (cases) |case| {
        var test_sidecar: TestSidecar = undefined;
        try test_sidecar.start(.{ .respond = case.respond });
        defer test_sidecar.stop();
        var connected = try Client.connect(test_sidecar.path, storage, &failure);
        defer connected.client.close();
        try testing.expectError(error.Failed, connected.client.verify(&claims, &.{}, &failure));
        try expect_failure(case.text, &failure);
    }
}

test "sidecar: a call times out when the sidecar does not answer" {
    const storage = try testing.allocator.alloc(u8, storage_bytes);
    defer testing.allocator.free(storage);
    var test_sidecar: TestSidecar = undefined;
    try test_sidecar.start(.{ .respond = .silent });
    defer test_sidecar.stop();
    var failure: Failure = undefined;
    var connected = try Client.connect(test_sidecar.path, storage, &failure);
    defer connected.client.close();
    try testing.expectError(error.Failed, connected.client.set_timeout(0, &failure));
    try expect_failure("sidecar connection: cannot set a 0 duration timeout", &failure);
    try connected.client.set_timeout(20 * std.time.ns_per_ms, &failure);
    const claims: AggregateClaims = .empty;
    try testing.expectError(error.Failed, connected.client.verify(&claims, &.{}, &failure));
    try expect_failure(
        "sidecar connection: Resource temporarily unavailable (os error 11)",
        &failure,
    );
}

test "sidecar: connecting checks the hello" {
    const storage = try testing.allocator.alloc(u8, storage_bytes);
    defer testing.allocator.free(storage);
    var failure: Failure = undefined;
    const version_2 = "leanvmsc".* ++ [_]u8{ 2, 0, 0, 0 };
    const other_tag = "leanvmsc".* ++ [_]u8{ 1, 0, 0, 0 } ++ @as([8]u8, @splat(0)) ++
        [_]u8{ 10, 0, 0, 0, 0, 0, 0, 0 } ++ "leanvm-v2\xff".* ++
        [_]u8{ 1, 0, 0, 0, 0, 0, 0, 0, 'x' };
    const trailing = other_tag[0..12].* ++ @as([8]u8, @splat(0)) ++
        [_]u8{ 9, 0, 0, 0, 0, 0, 0, 0 } ++ "leanvm-v1".* ++ [_]u8{ 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    const cases = [_]struct { options: fake_server.Options, text: []const u8 }{
        .{ .options = .{ .hello = "leanvmsd\x01\x00\x00\x00" }, .text = "incompatible sidecar: " ++
            "not a leanVM sidecar" },
        .{ .options = .{ .hello = &version_2 }, .text = "incompatible sidecar: " ++
            "protocol version 2, this client speaks 1" },
        .{ .options = .{ .hello = &other_tag }, .text = "incompatible sidecar: " ++
            "proves for verifier leanvm-v2\u{fffd}, this client verifies leanvm-v1" },
        .{ .options = .{ .hello = &trailing }, .text = "sidecar protocol: " ++
            "a hello that does not decode" },
        .{ .options = .{ .close_before_hello = true }, .text = "sidecar connection: " ++
            "closed before its hello: the sidecar serves at most 16 connections at once" },
    };
    for (cases) |case| {
        try testing.expectError(error.Failed, connect_with(case.options, storage, &failure));
        try expect_failure(case.text, &failure);
    }
    try testing.expectError(error.Failed, Client.connect("/nonexistent/s.sock", storage, &failure));
    try expect_failure("sidecar connection: No such file or directory (os error 2)", &failure);
}

test "sidecar: nothing listening on a socket file refuses the connection" {
    const storage = try testing.allocator.alloc(u8, storage_bytes);
    defer testing.allocator.free(storage);
    var test_sidecar: TestSidecar = undefined;
    try test_sidecar.start(.{});
    // The fake stops, and leaves its socket file behind, as a sidecar that died does.
    test_sidecar.fake.stop(testing.allocator);
    defer test_sidecar.tmp.cleanup();
    var failure: Failure = undefined;
    try testing.expectError(error.Failed, Client.connect(test_sidecar.path, storage, &failure));
    try expect_failure("sidecar connection: Connection refused (os error 111)", &failure);
    assert(failure == .io);
}
