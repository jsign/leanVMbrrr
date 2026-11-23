//! The `lpq_*` functions as a binding calls them: each error path gives upstream's status and
//! message, the VRF root every binding pins comes back, the EthLib signing cases come back byte
//! for byte, and the sidecar's paths run against the fake sidecar of `fake_server.zig`.
//! Upstream's own bindings' tests run against upstream's sidecar: `zig build test:binding-zig`
//! and `test:binding-go`.
//!
//! Test-only. Upstream: `bindings/native/src/lib.rs`, `bindings/rust/src/*.rs`, and the tests of
//! `bindings/go/leanpq_test.go` and `bindings/zig/src/lean_pq_test.zig`.

const std = @import("std");
const builtin = @import("builtin");
const stdx = @import("../stdx.zig");
const abi = @import("c_abi.zig");
const boundary = @import("boundary.zig");
const fake_server = @import("../sidecar/fake_server.zig");
const schemes = @import("../schemes/schemes.zig");
const vectors = @import("../testing/vectors.zig");
const yaml = @import("../testing/yaml_subset.zig");
const assert = stdx.assert;
const testing = std.testing;
const linux = std.os.linux;
const Buffer = boundary.Buffer;
const claims_module = schemes.claims;
const AggregateClaims = claims_module.AggregateClaims;

// The exported functions, as a C caller calls them.
const lpq_aggregate_destroy = abi.exported("lpq_aggregate_destroy");
const lpq_aggregate_sphincs_claims = abi.exported("lpq_aggregate_sphincs_claims");
const lpq_aggregate_to_bytes = abi.exported("lpq_aggregate_to_bytes");
const lpq_aggregate_xmss_claims = abi.exported("lpq_aggregate_xmss_claims");
const lpq_buffer_free = abi.exported("lpq_buffer_free");
const lpq_last_error = abi.exported("lpq_last_error");
const lpq_sidecar_aggregate = abi.exported("lpq_sidecar_aggregate");
const lpq_sidecar_close = abi.exported("lpq_sidecar_close");
const lpq_sidecar_connect = abi.exported("lpq_sidecar_connect");
const lpq_sidecar_destroy = abi.exported("lpq_sidecar_destroy");
const lpq_sidecar_prover = abi.exported("lpq_sidecar_prover");
const lpq_sidecar_start = abi.exported("lpq_sidecar_start");
const lpq_sidecar_verify = abi.exported("lpq_sidecar_verify");
const lpq_sphincs_secret_key_destroy = abi.exported("lpq_sphincs_secret_key_destroy");
const lpq_sphincs_secret_key_from_bytes = abi.exported("lpq_sphincs_secret_key_from_bytes");
const lpq_sphincs_secret_key_from_seed = abi.exported("lpq_sphincs_secret_key_from_seed");
const lpq_sphincs_secret_key_public_key = abi.exported("lpq_sphincs_secret_key_public_key");
const lpq_sphincs_secret_key_sign = abi.exported("lpq_sphincs_secret_key_sign");
const lpq_sphincs_verify = abi.exported("lpq_sphincs_verify");
const lpq_vrf_key_cache_to_bytes = abi.exported("lpq_vrf_key_cache_to_bytes");
const lpq_vrf_key_destroy = abi.exported("lpq_vrf_key_destroy");
const lpq_vrf_key_from_cache_bytes = abi.exported("lpq_vrf_key_from_cache_bytes");
const lpq_vrf_key_new = abi.exported("lpq_vrf_key_new");
const lpq_vrf_key_proof = abi.exported("lpq_vrf_key_proof");
const lpq_vrf_key_root = abi.exported("lpq_vrf_key_root");
const lpq_vrf_verify = abi.exported("lpq_vrf_verify");
const lpq_xmss_secret_key_cache_to_bytes = abi.exported("lpq_xmss_secret_key_cache_to_bytes");
const lpq_xmss_secret_key_destroy = abi.exported("lpq_xmss_secret_key_destroy");
const lpq_xmss_secret_key_from_bytes = abi.exported("lpq_xmss_secret_key_from_bytes");
const lpq_xmss_secret_key_from_cache_bytes = abi.exported("lpq_xmss_secret_key_from_cache_bytes");
const lpq_xmss_secret_key_generate = abi.exported("lpq_xmss_secret_key_generate");
const lpq_xmss_secret_key_prepare = abi.exported("lpq_xmss_secret_key_prepare");
const lpq_xmss_secret_key_public_key = abi.exported("lpq_xmss_secret_key_public_key");
const lpq_xmss_secret_key_sign = abi.exported("lpq_xmss_secret_key_sign");
const lpq_xmss_secret_key_to_bytes = abi.exported("lpq_xmss_secret_key_to_bytes");
const lpq_xmss_verify = abi.exported("lpq_xmss_verify");

/// Key generation hashes a tree of `2^16` one-time keys, too slow for every Debug run.
const trees_in_tests = builtin.mode != .debug;

/// Expects status 1 and `message` as the last error.
fn expect_failure(message: []const u8, status: i32) !void {
    assert(message.len > 0);
    assert(message.len < boundary.last_error_bytes_max);
    try testing.expectEqual(boundary.status_error, status);
    try expect_last_error(message);
}

/// Reads the last error as a binding does, through `lpq_last_error`, which clears it.
fn expect_last_error(message: []const u8) !void {
    assert(message.len < boundary.last_error_bytes_max);
    var buffer: Buffer = undefined;
    try testing.expectEqual(0, lpq_last_error(&buffer));
    defer lpq_buffer_free(buffer.data, buffer.len);
    const data = buffer.data orelse return error.NullBuffer;
    try testing.expectEqualStrings(message, data[0..buffer.len]);
}

/// A buffer's bytes, freed.
fn take(buffer: Buffer, target: []u8) ![]u8 {
    assert(target.len > 0);
    defer lpq_buffer_free(buffer.data, buffer.len);
    const data = buffer.data orelse return error.NullBuffer;
    if (buffer.len > target.len) return error.BufferTooLong;
    @memcpy(target[0..buffer.len], data[0..buffer.len]);
    return target[0..buffer.len];
}

test "c abi: the last error is the calling thread's, and reading it clears it" {
    try expect_failure("buffer output pointer must not be null", lpq_last_error(null));
    try expect_last_error("");
    // An empty buffer is never null, as Rust's empty boxed slice, and freeing it does nothing.
    var buffer: Buffer = undefined;
    try testing.expectEqual(0, lpq_last_error(&buffer));
    try testing.expect(buffer.data != null);
    try testing.expectEqual(0, buffer.len);
    lpq_buffer_free(buffer.data, buffer.len);
    lpq_buffer_free(null, 0);

    const Thread = struct {
        fn run(seed_length: u32, failures: *std.atomic.Value(u32)) void {
            assert(seed_length < 32);
            const seed: [64]u8 = @splat(1);
            var message_buffer: [64]u8 = undefined;
            const expected = std.fmt.bufPrint(
                &message_buffer,
                "leanXMSS secret key must be 32 bytes, got {d}",
                .{seed_length},
            ) catch unreachable;
            for (0..200) |_| {
                var key: ?*abi.XmssKey = null;
                _ = lpq_xmss_secret_key_from_bytes(&seed, seed_length, &key);
                expect_last_error(expected) catch {
                    _ = failures.fetchAdd(1, .monotonic);
                };
            }
        }
    };
    var failures: std.atomic.Value(u32) = .init(0);
    var threads: [4]std.Thread = undefined;
    for (&threads, 0..) |*thread, index| {
        thread.* = try std.Thread.spawn(.{}, Thread.run, .{ @as(u32, @intCast(index)), &failures });
    }
    for (threads) |thread| thread.join();
    try testing.expectEqual(0, failures.load(.monotonic));
}

test "c abi: secret key arguments are checked as upstream checks them" {
    const bytes: [64]u8 = @splat(7);
    var xmss: ?*abi.XmssKey = null;
    var sphincs: ?*abi.SphincsKey = null;
    var buffer: Buffer = undefined;
    try expect_failure(
        "secret key must not be null when its length is non-zero",
        lpq_xmss_secret_key_from_bytes(null, 5, &xmss),
    );
    try expect_failure(
        "leanXMSS secret key must be 32 bytes, got 0",
        lpq_xmss_secret_key_from_bytes(null, 0, &xmss),
    );
    try expect_failure(
        "leanXMSS secret key must be 32 bytes, got 1",
        lpq_xmss_secret_key_from_bytes(&bytes, 1, &xmss),
    );
    try expect_failure(
        "secret-key handle must not be null",
        lpq_xmss_secret_key_to_bytes(null, &buffer),
    );
    try expect_failure(
        "secret-key handle must not be null",
        lpq_xmss_secret_key_sign(null, &bytes, 32, 0, &buffer),
    );
    try expect_failure("secret-key handle must not be null", lpq_xmss_secret_key_prepare(null, 0));
    try expect_failure(
        "seed must be exactly 32 bytes, got 31",
        lpq_xmss_secret_key_from_cache_bytes(&bytes, 31, &bytes, 32, &bytes, 1, &xmss),
    );
    try expect_failure(
        "leanXMSS public key must be 32 bytes, got 33",
        lpq_xmss_secret_key_from_cache_bytes(&bytes, 32, &bytes, 33, &bytes, 1, &xmss),
    );
    try expect_failure(
        "cache must not be null when its length is non-zero",
        lpq_xmss_secret_key_from_cache_bytes(&bytes, 32, &bytes, 32, null, 1, &xmss),
    );
    try expect_failure(
        "not this leanXMSS key's tree cache",
        lpq_xmss_secret_key_from_cache_bytes(&bytes, 32, &bytes, 32, &bytes, 1, &xmss),
    );
    try expect_failure(
        "seed must not be null when its length is non-zero",
        lpq_sphincs_secret_key_from_seed(null, 32, &sphincs),
    );
    try expect_failure(
        "leanSPHINCS secret key must be 32 bytes, got 31",
        lpq_sphincs_secret_key_from_bytes(&bytes, 31, &sphincs),
    );
    try expect_failure(
        "secret-key handle must not be null",
        lpq_sphincs_secret_key_public_key(null, &buffer),
    );
    lpq_xmss_secret_key_destroy(null);
    lpq_sphincs_secret_key_destroy(null);
    try testing.expectEqual(null, xmss);
    try testing.expectEqual(null, sphincs);
}

test "c abi: verification arguments are checked as upstream checks them" {
    const bytes: [8000]u8 = @splat(0);
    try expect_failure(
        "leanXMSS public key must be 32 bytes, got 31",
        lpq_xmss_verify(&bytes, 31, &bytes, 32, &bytes, 2404),
    );
    try expect_failure(
        "message must be exactly 32 bytes, got 33",
        lpq_xmss_verify(&bytes, 32, &bytes, 33, &bytes, 2404),
    );
    try expect_failure(
        "leanXMSS signature must be 2404 bytes, got 2403",
        lpq_xmss_verify(&bytes, 32, &bytes, 32, &bytes, 2403),
    );
    var signature: [2404]u8 = @splat(0);
    std.mem.writeInt(u32, signature[0..4], 77, .little);
    try expect_failure(
        "leanXMSS signature at leaf index 77 does not verify",
        lpq_xmss_verify(&bytes, 32, &bytes, 32, &signature, 2404),
    );
    try expect_failure(
        "signature must not be null when its length is non-zero",
        lpq_sphincs_verify(&bytes, 32, &bytes, 32, null, 7740),
    );
    try expect_failure(
        "leanSPHINCS signature must be 7740 bytes, got 0",
        lpq_sphincs_verify(&bytes, 32, &bytes, 32, null, 0),
    );
    try expect_failure(
        "leanSPHINCS signature does not verify",
        lpq_sphincs_verify(&bytes, 32, &bytes, 32, &bytes, 7740),
    );
}

/// The VRF root every upstream binding pins: seed `[9; 32]`, slots 100 to 200.
const vrf_root_hex = "c7e3eaa5a1af5e528e56beb589b4d1c579f5fb8939ddd7f6b1ce2141bc096b45";

test "c abi: the VRF key gives the root every binding pins" {
    const seed: [32]u8 = @splat(9);
    var key: ?*abi.VrfKey = null;
    try testing.expectEqual(0, lpq_vrf_key_new(&seed, 32, 100, 200, &key));
    defer lpq_vrf_key_destroy(key);
    var root_expected: [32]u8 = undefined;
    _ = try vectors.hex_decode(&root_expected, vrf_root_hex);
    var buffer: Buffer = undefined;
    var root: [32]u8 = undefined;
    try testing.expectEqual(0, lpq_vrf_key_root(key, &buffer));
    try testing.expectEqualSlices(u8, &root_expected, try take(buffer, &root));

    var proof: [1024]u8 = undefined;
    try testing.expectEqual(0, lpq_vrf_key_proof(key, 150, &buffer));
    _ = try take(buffer, &proof);
    try testing.expectEqual(0, lpq_vrf_verify(&root, 32, 150, &proof, 1024));
    try expect_failure(
        "VRF proof for slot 151 does not open under the root",
        lpq_vrf_verify(&root, 32, 151, &proof, 1024),
    );
    try expect_failure(
        "proof must be exactly 1024 bytes, got 1023",
        lpq_vrf_verify(&root, 32, 150, &proof, 1023),
    );
    try expect_failure(
        "VRF slot 99 is outside the key's range",
        lpq_vrf_key_proof(key, 99, &buffer),
    );
    try expect_failure(
        "VRF slot 200 is outside the key's range",
        lpq_vrf_key_proof(key, 200, &buffer),
    );
    var other: ?*abi.VrfKey = null;
    try expect_failure(
        "VRF range 5..5 is empty or ends past 2^31",
        lpq_vrf_key_new(&seed, 32, 5, 5, &other),
    );
    try expect_failure(
        "VRF range 0..2147483649 is empty or ends past 2^31",
        lpq_vrf_key_new(&seed, 32, 0, (1 << 31) + 1, &other),
    );
    try expect_failure(
        "VRF key output pointer must not be null",
        lpq_vrf_key_new(&seed, 32, 1, 2, null),
    );
    try expect_failure("VRF key handle must not be null", lpq_vrf_key_root(null, &buffer));
    try testing.expectEqual(null, other);
}

test "c abi: a VRF key loads from its cache" {
    const seed: [32]u8 = @splat(9);
    var key: ?*abi.VrfKey = null;
    try testing.expectEqual(0, lpq_vrf_key_new(&seed, 32, 100, 200, &key));
    defer lpq_vrf_key_destroy(key);
    var buffer: Buffer = undefined;
    var cache_bytes: [1024]u8 = undefined;
    try testing.expectEqual(0, lpq_vrf_key_cache_to_bytes(key, &buffer));
    const cache = try take(buffer, &cache_bytes);
    var root: [32]u8 = undefined;
    _ = try vectors.hex_decode(&root, vrf_root_hex);

    var loaded: ?*abi.VrfKey = null;
    try testing.expectEqual(0, lpq_vrf_key_from_cache_bytes(
        &seed,
        32,
        &root,
        32,
        cache.ptr,
        cache.len,
        &loaded,
    ));
    defer lpq_vrf_key_destroy(loaded);
    var again: [1024]u8 = undefined;
    try testing.expectEqual(0, lpq_vrf_key_cache_to_bytes(loaded, &buffer));
    try testing.expectEqualSlices(u8, cache, try take(buffer, &again));

    var wrong: ?*abi.VrfKey = null;
    const zero: [32]u8 = @splat(0);
    try expect_failure("not this VRF key's cache", lpq_vrf_key_from_cache_bytes(
        &seed,
        32,
        &root,
        32,
        cache.ptr,
        cache.len - 1,
        &wrong,
    ));
    try expect_failure("not this VRF key's cache", lpq_vrf_key_from_cache_bytes(
        &seed,
        32,
        &zero,
        32,
        cache.ptr,
        cache.len,
        &wrong,
    ));
    try expect_failure(
        "root must be exactly 32 bytes, got 0",
        lpq_vrf_key_from_cache_bytes(&seed, 32, null, 0, cache.ptr, cache.len, &wrong),
    );
    try testing.expectEqual(null, wrong);
}

// Upstream: the EthLib leanXMSS `verify` cases, through `lpq_xmss_verify`. A wrong length is
// status 1, as an invalid signature is.
test "c abi: the EthLib verify cases verify through the ABI" {
    const Scheme = struct { path: []const u8, signature_bytes: u32, cases: u32, valid: u32 };
    const schemes_cases = [_]Scheme{
        .{
            .path = "upstream/lean_xmss/ethlib/verify",
            .signature_bytes = 2404,
            .cases = 40,
            .valid = 4,
        },
        .{
            .path = "upstream/lean_sphincs/ethlib/verify",
            .signature_bytes = 7740,
            .cases = 26,
            .valid = 0,
        },
    };
    for (schemes_cases) |scheme| {
        var cases: yaml.Cases = undefined;
        try cases.open(testing.allocator, scheme.path);
        defer cases.close();
        var count: u32 = 0;
        var valid: u32 = 0;
        while (try cases.next()) |named| : (count += 1) {
            errdefer std.debug.print("case {s}\n", .{named.name});
            var public_key: [64]u8 = undefined;
            var message: [64]u8 = undefined;
            var signature: [8000]u8 = undefined;
            const public_key_bytes = try named.case.bytes("public_key", &public_key);
            const message_bytes = try named.case.bytes("message", &message);
            const signature_bytes = try named.case.bytes("signature", &signature);
            const xmss = scheme.signature_bytes == 2404;
            const verify = if (xmss) lpq_xmss_verify else lpq_sphincs_verify;
            const status = verify(
                public_key_bytes.ptr,
                public_key_bytes.len,
                message_bytes.ptr,
                message_bytes.len,
                signature_bytes.ptr,
                signature_bytes.len,
            );
            const expected = named.case.output == .boolean and named.case.output.boolean;
            try testing.expectEqual(@as(i32, if (expected) 0 else 1), status);
            valid += @intFromBool(expected);
        }
        try testing.expectEqual(scheme.cases, count);
        if (scheme.valid > 0) try testing.expectEqual(scheme.valid, valid);
    }
}

// Upstream: the EthLib `sign` cases, which pin the signatures upstream's Rust makes: the ABI's
// signatures are the same bytes, so upstream's `lean_xmss` and `lean_sphincs` verify them.
test "c abi: the EthLib sign cases sign through the ABI" {
    if (!trees_in_tests) return error.SkipZigTest;
    const paths = [_][]const u8{
        "upstream/lean_xmss/ethlib/sign",
        "upstream/lean_sphincs/ethlib/sign",
    };
    for (paths) |path| {
        var cases: yaml.Cases = undefined;
        try cases.open(testing.allocator, path);
        defer cases.close();
        const xmss = std.mem.indexOf(u8, path, "xmss") != null;
        var count: u32 = 0;
        while (try cases.next()) |named| : (count += 1) {
            errdefer std.debug.print("case {s}\n", .{named.name});
            var seed_buffer: [64]u8 = undefined;
            var message_buffer: [64]u8 = undefined;
            const seed = try named.case.bytes("seed", &seed_buffer);
            const message = try named.case.bytes("message", &message_buffer);
            var signature_buffer: [8000]u8 = undefined;
            const signature = if (xmss) sign_xmss(
                seed,
                message,
                @intCast(try named.case.integer("leaf_index")),
                &signature_buffer,
            ) else sign_sphincs(seed, message, &signature_buffer);
            if (named.case.output == .null) {
                try testing.expectError(error.Refused, signature);
            } else {
                try named.case.output.expect_bytes(try signature);
            }
        }
        try testing.expectEqual(@as(u32, if (xmss) 6 else 5), count);
    }
}

fn sign_xmss(seed: []const u8, message: []const u8, leaf_index: u32, target: []u8) ![]u8 {
    assert(target.len >= schemes.lean_xmss.signature_bytes);
    assert(seed.len <= 64);
    var key: ?*abi.XmssKey = null;
    if (lpq_xmss_secret_key_from_bytes(seed.ptr, seed.len, &key) != 0) return error.Refused;
    defer lpq_xmss_secret_key_destroy(key);
    var buffer: Buffer = undefined;
    const status = lpq_xmss_secret_key_sign(key, message.ptr, message.len, leaf_index, &buffer);
    if (status != 0) return error.Refused;
    return take(buffer, target);
}

fn sign_sphincs(seed: []const u8, message: []const u8, target: []u8) ![]u8 {
    assert(target.len >= schemes.lean_sphincs.signature_bytes);
    assert(message.len <= 64);
    var key: ?*abi.SphincsKey = null;
    if (lpq_sphincs_secret_key_from_seed(seed.ptr, seed.len, &key) != 0) return error.Refused;
    defer lpq_sphincs_secret_key_destroy(key);
    var buffer: Buffer = undefined;
    if (lpq_sphincs_secret_key_sign(key, message.ptr, message.len, &buffer) != 0) {
        return error.Refused;
    }
    return take(buffer, target);
}

test "c abi: secret keys round trip, and a leanXMSS key loads from its cache" {
    if (!trees_in_tests) return error.SkipZigTest;
    var key: ?*abi.XmssKey = null;
    try testing.expectEqual(0, lpq_xmss_secret_key_generate(&key));
    defer lpq_xmss_secret_key_destroy(key);
    var buffer: Buffer = undefined;
    var seed: [32]u8 = undefined;
    try testing.expectEqual(0, lpq_xmss_secret_key_to_bytes(key, &buffer));
    _ = try take(buffer, &seed);
    var public_key: [32]u8 = undefined;
    try testing.expectEqual(0, lpq_xmss_secret_key_public_key(key, &buffer));
    _ = try take(buffer, &public_key);
    try testing.expectEqual(0, lpq_xmss_secret_key_prepare(key, 3 << 16));
    const cache = try testing.allocator.alloc(u8, schemes.lean_xmss.cache_bytes_max);
    defer testing.allocator.free(cache);
    try testing.expectEqual(0, lpq_xmss_secret_key_cache_to_bytes(key, &buffer));
    const cache_bytes = try take(buffer, cache);

    var loaded: ?*abi.XmssKey = null;
    try testing.expectEqual(0, lpq_xmss_secret_key_from_cache_bytes(
        &seed,
        32,
        &public_key,
        32,
        cache_bytes.ptr,
        cache_bytes.len,
        &loaded,
    ));
    defer lpq_xmss_secret_key_destroy(loaded);
    const message: [32]u8 = @splat(0x42);
    var signatures: [2][2404]u8 = undefined;
    for ([_]?*abi.XmssKey{ key, loaded }, &signatures) |signer, *signature| {
        try testing.expectEqual(
            0,
            lpq_xmss_secret_key_sign(signer, &message, 32, 3 << 16, &buffer),
        );
        _ = try take(buffer, signature);
    }
    try testing.expectEqualSlices(u8, &signatures[0], &signatures[1]);
    try testing.expectEqual(
        0,
        lpq_xmss_verify(&public_key, 32, &message, 32, &signatures[0], 2404),
    );
    cache_bytes[0] ^= 1;
    var tampered: ?*abi.XmssKey = null;
    try expect_failure("not this leanXMSS key's tree cache", lpq_xmss_secret_key_from_cache_bytes(
        &seed,
        32,
        &public_key,
        32,
        cache_bytes.ptr,
        cache_bytes.len,
        &tampered,
    ));
}

/// Claims records of one scheme: 64 bytes each, every byte of a record its fill.
fn claim_records(comptime count: u32, fills: [count]u8) [count * 64]u8 {
    comptime assert(count > 0);
    comptime assert(count <= 16);
    var result: [count * 64]u8 = undefined;
    for (fills, 0..) |fill, index| @memset(result[index * 64 ..][0..64], fill);
    return result;
}

/// The fake's proof of `xmss` and `sphincs`, which must be sorted and unique.
fn fake_proof(xmss: []const u8, sphincs: []const u8, target: []u8) []const u8 {
    assert(xmss.len % 64 == 0);
    assert(sphincs.len % 64 == 0);
    const claims: AggregateClaims = .{
        .lean_xmss = std.mem.bytesAsSlice(claims_module.LeanXmssClaim, xmss),
        .lean_sphincs = std.mem.bytesAsSlice(claims_module.LeanSphincsClaim, sphincs),
        .da_commitment = null,
    };
    return fake_server.proof_bytes(&claims, target);
}

fn connect(test_sidecar: *const fake_server.TestSidecar, sidecar: *?*abi.Sidecar) !void {
    assert(test_sidecar.path.len > 0);
    assert(sidecar.* == null);
    const path = test_sidecar.path;
    try testing.expectEqual(0, lpq_sidecar_connect(path.ptr, path.len, sidecar));
    try testing.expect(sidecar.* != null);
}

test "c abi: the sidecar verifies and aggregates through the fake" {
    var test_sidecar: fake_server.TestSidecar = undefined;
    try test_sidecar.start(.{});
    defer test_sidecar.stop();
    const path = test_sidecar.path;
    try expect_failure(
        "sidecar output pointer must not be null",
        lpq_sidecar_connect(path.ptr, path.len, null),
    );
    var sidecar: ?*abi.Sidecar = null;
    try connect(&test_sidecar, &sidecar);
    defer lpq_sidecar_destroy(sidecar);
    var buffer: Buffer = undefined;
    var prover: [16]u8 = undefined;
    try testing.expectEqual(0, lpq_sidecar_prover(sidecar, &buffer));
    try testing.expectEqualStrings(fake_server.prover, try take(buffer, &prover));

    // Claims in any order, one twice: the aggregate lists them sorted, once each.
    const xmss = claim_records(3, .{ 9, 3, 9 });
    const sphincs = claim_records(1, .{5});
    const sorted = claim_records(2, .{ 3, 9 });
    var proof_buffer: [512]u8 = undefined;
    const proof = fake_proof(&sorted, &sphincs, &proof_buffer);
    var verified: ?*abi.Aggregate = null;
    try testing.expectEqual(
        0,
        lpq_sidecar_verify(sidecar, proof.ptr, proof.len, &xmss, 3, &sphincs, 1, &verified),
    );
    defer lpq_aggregate_destroy(verified);
    var claims: [256]u8 = undefined;
    try testing.expectEqual(0, lpq_aggregate_xmss_claims(verified, &buffer));
    try testing.expectEqualSlices(u8, &sorted, try take(buffer, &claims));
    try testing.expectEqual(0, lpq_aggregate_sphincs_claims(verified, &buffer));
    try testing.expectEqualSlices(u8, &sphincs, try take(buffer, &claims));
    var bytes: [512]u8 = undefined;
    try testing.expectEqual(0, lpq_aggregate_to_bytes(verified, &buffer));
    try testing.expectEqualSlices(u8, proof, try take(buffer, &bytes));

    var wrong: ?*abi.Aggregate = null;
    try expect_failure(
        "the aggregate does not prove the given claims",
        lpq_sidecar_verify(sidecar, proof.ptr, proof.len, &xmss, 1, &sphincs, 1, &wrong),
    );
    try expect_failure(
        "the aggregate does not prove the given claims",
        lpq_sidecar_verify(sidecar, null, 0, &xmss, 3, &sphincs, 1, &wrong),
    );
    try testing.expectEqual(null, wrong);

    // Children only: their claims, merged.
    const children = [_]?*abi.Aggregate{ verified, verified };
    var root: ?*abi.Aggregate = null;
    try testing.expectEqual(
        0,
        lpq_sidecar_aggregate(sidecar, &children, 2, null, 0, null, 0, &root),
    );
    defer lpq_aggregate_destroy(root);
    try testing.expectEqual(0, lpq_aggregate_to_bytes(root, &buffer));
    try testing.expectEqualSlices(u8, proof, try take(buffer, &bytes));
    try expect_failure(
        "aggregation failed: nothing to publish",
        lpq_sidecar_aggregate(sidecar, null, 0, null, 0, null, 0, &wrong),
    );
    try expect_failure(
        "aggregate output pointer must not be null",
        lpq_sidecar_aggregate(sidecar, &children, 2, null, 0, null, 0, null),
    );

    try testing.expectEqual(0, lpq_sidecar_close(sidecar));
    try testing.expectEqual(0, lpq_sidecar_close(sidecar));
    try expect_failure(
        "the sidecar is closed",
        lpq_sidecar_verify(sidecar, proof.ptr, proof.len, &xmss, 3, &sphincs, 1, &wrong),
    );
}

test "c abi: aggregation arguments are checked as upstream checks them" {
    var test_sidecar: fake_server.TestSidecar = undefined;
    try test_sidecar.start(.{});
    defer test_sidecar.stop();
    var sidecar: ?*abi.Sidecar = null;
    try connect(&test_sidecar, &sidecar);
    defer lpq_sidecar_destroy(sidecar);
    var out: ?*abi.Aggregate = null;
    const records: [7804]u8 = @splat(0);
    try expect_failure(
        "sidecar handle must not be null",
        lpq_sidecar_aggregate(null, null, 0, null, 0, null, 0, &out),
    );
    try expect_failure(
        "children must not be null when the count is non-zero",
        lpq_sidecar_aggregate(sidecar, null, 1, null, 0, null, 0, &out),
    );
    const null_child = [_]?*abi.Aggregate{null};
    try expect_failure(
        "aggregate handle must not be null",
        lpq_sidecar_aggregate(sidecar, &null_child, 1, null, 0, null, 0, &out),
    );
    try expect_failure(
        "leanXMSS records must not be null when its length is non-zero",
        lpq_sidecar_aggregate(sidecar, null, 0, null, 1, null, 0, &out),
    );
    try expect_failure(
        "leanSPHINCS records length overflow",
        lpq_sidecar_aggregate(sidecar, null, 0, null, 0, &records, std.math.maxInt(usize), &out),
    );
    try expect_failure(
        "leanXMSS input 0 (leaf index 0) does not verify",
        lpq_sidecar_aggregate(sidecar, null, 0, &records, 1, null, 0, &out),
    );
    try expect_failure(
        "leanSPHINCS input 0 does not verify",
        lpq_sidecar_aggregate(sidecar, null, 0, null, 0, &records, 1, &out),
    );
    try expect_failure(
        "leanXMSS claims must not be null when its length is non-zero",
        lpq_sidecar_verify(sidecar, null, 0, null, 1, null, 0, &out),
    );
    try expect_failure(
        "aggregate must not be null when its length is non-zero",
        lpq_sidecar_verify(sidecar, null, 1, null, 0, null, 0, &out),
    );
    try expect_failure("aggregate handle must not be null", lpq_aggregate_to_bytes(null, null));
    try expect_failure("sidecar handle must not be null", lpq_sidecar_prover(null, null));
    try expect_failure("sidecar handle must not be null", lpq_sidecar_close(null));
    try testing.expectEqual(null, out);
    lpq_sidecar_destroy(null);
    lpq_aggregate_destroy(null);
}

test "c abi: too many children are refused before anything is sent" {
    var test_sidecar: fake_server.TestSidecar = undefined;
    try test_sidecar.start(.{});
    defer test_sidecar.stop();
    var sidecar: ?*abi.Sidecar = null;
    try connect(&test_sidecar, &sidecar);
    defer lpq_sidecar_destroy(sidecar);
    const xmss = claim_records(1, .{1});
    var proof_buffer: [256]u8 = undefined;
    const proof = fake_proof(&xmss, &.{}, &proof_buffer);
    var child: ?*abi.Aggregate = null;
    try testing.expectEqual(
        0,
        lpq_sidecar_verify(sidecar, proof.ptr, proof.len, &xmss, 1, null, 0, &child),
    );
    defer lpq_aggregate_destroy(child);
    const children: [17]?*abi.Aggregate = @splat(child);
    var out: ?*abi.Aggregate = null;
    try expect_failure(
        "aggregation takes at most 16 children, got 17",
        lpq_sidecar_aggregate(sidecar, &children, 17, null, 0, null, 0, &out),
    );
    try testing.expectEqual(
        0,
        lpq_sidecar_aggregate(sidecar, &children, 16, null, 0, null, 0, &out),
    );
    lpq_aggregate_destroy(out);
    try testing.expectEqual(2, test_sidecar.fake.requests.load(.monotonic));
}

test "c abi: a broken connection is opened again on the next call" {
    var test_sidecar: fake_server.TestSidecar = undefined;
    try test_sidecar.start(.{});
    defer test_sidecar.tmp.cleanup();
    var sidecar: ?*abi.Sidecar = null;
    try connect(&test_sidecar, &sidecar);
    defer lpq_sidecar_destroy(sidecar);
    const xmss = claim_records(1, .{1});
    var proof_buffer: [256]u8 = undefined;
    const proof = fake_proof(&xmss, &.{}, &proof_buffer);
    var out: ?*abi.Aggregate = null;

    // The sidecar dies: the call in flight fails, and the next finds nothing to connect to.
    test_sidecar.fake.stop(testing.allocator);
    const status = lpq_sidecar_verify(sidecar, proof.ptr, proof.len, &xmss, 1, null, 0, &out);
    try testing.expectEqual(boundary.status_error, status);
    try testing.expect(
        std.mem.startsWith(u8, boundary.last_error(), "leanVM sidecar: sidecar connection: "),
    );
    try expect_failure(
        "leanVM sidecar: sidecar connection: Connection refused (os error 111)",
        lpq_sidecar_verify(sidecar, proof.ptr, proof.len, &xmss, 1, null, 0, &out),
    );

    // A new sidecar on the same socket: the next call connects to it.
    var path_buffer: [128]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&path_buffer, "{s}", .{test_sidecar.path}, 0);
    _ = linux.unlinkat(linux.AT.FDCWD, path, 0);
    try test_sidecar.fake.start(testing.allocator, test_sidecar.path, .{});
    defer test_sidecar.fake.stop(testing.allocator);
    try testing.expectEqual(
        0,
        lpq_sidecar_verify(sidecar, proof.ptr, proof.len, &xmss, 1, null, 0, &out),
    );
    lpq_aggregate_destroy(out);
}

test "c abi: connecting fails as upstream's does" {
    var sidecar: ?*abi.Sidecar = null;
    try expect_failure(
        "leanVM sidecar: the socket path is empty",
        lpq_sidecar_connect(null, 0, &sidecar),
    );
    const missing = "/nonexistent/s.sock";
    try expect_failure(
        "leanVM sidecar: sidecar connection: No such file or directory (os error 2)",
        lpq_sidecar_connect(missing, missing.len, &sidecar),
    );
    const long: [200]u8 = @splat('a');
    try expect_failure(
        "leanVM sidecar: sidecar connection: path must be shorter than SUN_LEN",
        lpq_sidecar_connect(&long, long.len, &sidecar),
    );
    var test_sidecar: fake_server.TestSidecar = undefined;
    try test_sidecar.start(.{ .hello = "leanvmsc\x02\x00\x00\x00" });
    defer test_sidecar.stop();
    const path = test_sidecar.path;
    try expect_failure(
        "leanVM sidecar: incompatible sidecar: protocol version 2, this client speaks 1",
        lpq_sidecar_connect(path.ptr, path.len, &sidecar),
    );
    try testing.expectEqual(null, sidecar);
}

/// `lpq_sidecar_start` of `binary` on `socket`, which must fail: its last error.
fn start_failure(binary: []const u8, socket: []const u8) ![]const u8 {
    assert(binary.len < 4096);
    assert(socket.len < 4096);
    var sidecar: ?*abi.Sidecar = null;
    const status = lpq_sidecar_start(binary.ptr, binary.len, socket.ptr, socket.len, 1, &sidecar);
    try testing.expectEqual(boundary.status_error, status);
    try testing.expectEqual(null, sidecar);
    return boundary.last_error();
}

test "c abi: starting a sidecar checks its socket's directory and its binary" {
    try testing.expectEqualStrings(
        "leanVM sidecar: the socket path is empty",
        try start_failure("x", ""),
    );
    try testing.expectEqualStrings(
        "leanVM sidecar: the binary path is empty",
        try start_failure("", "s"),
    );

    var test_sidecar: fake_server.TestSidecar = undefined;
    try test_sidecar.start(.{});
    defer test_sidecar.stop();
    const listening = try start_failure("/bin/false", test_sidecar.path);
    try testing.expect(
        std.mem.startsWith(u8, listening, "leanVM sidecar: a sidecar already listens on /"),
    );
    try testing.expect(std.mem.endsWith(u8, listening, "/s.sock: connect to it instead"));

    // The fake's directory is open to other users.
    var path_buffer: [128]u8 = undefined;
    const directory = test_sidecar.path[0 .. test_sidecar.path.len - "/s.sock".len];
    const directory_z = try std.fmt.bufPrintSentinel(&path_buffer, "{s}", .{directory}, 0);
    try testing.expectEqual(
        .SUCCESS,
        linux.errno(linux.fchmodat(linux.AT.FDCWD, directory_z, 0o755)),
    );
    const open_socket = try std.fmt.bufPrint(&path_buffer, "{s}/other.sock", .{directory});
    const open = try start_failure("/bin/false", open_socket);
    try testing.expect(std.mem.endsWith(u8, open, " is open to other users (mode 755): make it " ++
        "private (chmod 700), or anyone able to write to it could put a fake sidecar there"));

    // A missing private directory is created, and the binary runs there.
    const socket = try std.fmt.bufPrint(&path_buffer, "{s}/private/s.sock", .{directory});
    try testing.expectEqualStrings(
        "leanVM sidecar: cannot run /nonexistent/leanvm-sidecar: " ++
            "No such file or directory (os error 2)",
        try start_failure("/nonexistent/leanvm-sidecar", socket),
    );
    try testing.expectEqualStrings(
        "leanVM sidecar: cannot run no-such-leanvm-sidecar: No such file or directory (os error 2)",
        try start_failure("no-such-leanvm-sidecar", socket),
    );
    try testing.expectEqualStrings(
        "leanVM sidecar: /bin/false exited (exit status: 1) before listening: ",
        try start_failure("/bin/false", socket),
    );
    try testing.expectEqualStrings(
        "leanVM sidecar: false exited (exit status: 1) before listening: ",
        try start_failure("false", socket),
    );
    // The log quotes what the binary wrote to its standard error. `ls` names the option it does
    // not know, in words that depend on which coreutils the machine has.
    const logged = try start_failure("/bin/ls", socket);
    const exited = "leanVM sidecar: /bin/ls exited (exit status: 2) before listening: ";
    try testing.expect(std.mem.startsWith(u8, logged, exited));
    try testing.expect(std.mem.indexOf(u8, logged[exited.len..], "--socket") != null);
}
