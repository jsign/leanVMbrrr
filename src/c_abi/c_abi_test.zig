//! The `lpq_*` functions as a binding calls them: each error path gives upstream's status and
//! message, the VRF root every binding pins comes back, known answers and EthLib signing cases
//! match byte for byte, and in-process aggregation proves and verifies recursively in ReleaseSafe.
//! Upstream's own Zig and Go binding suites run through `zig build test:binding-zig` and
//! `test:binding-go`.
//!
//! Test-only. Upstream: `bindings/native/src/lib.rs`, `bindings/native/tests/abi.rs`,
//! `bindings/go/leanpq_test.go` and `bindings/zig/src/lean_pq_test.zig`.

const std = @import("std");
const builtin = @import("builtin");
const stdx = @import("../stdx.zig");
const aggregation = @import("../aggregation/aggregation.zig");
const schemes = @import("../schemes/schemes.zig");
const vectors = @import("../testing/vectors.zig");
const yaml = @import("../testing/yaml_subset.zig");
const abi = @import("c_abi.zig");
const aggregate = @import("aggregate.zig");
const boundary = @import("boundary.zig");
const assert = stdx.assert;
const testing = std.testing;
const Buffer = boundary.Buffer;

const lpq_aggregate_create = abi.exported("lpq_aggregate_create");
const lpq_aggregate_create_only = abi.exported("lpq_aggregate_create_only");
const lpq_aggregate_destroy = abi.exported("lpq_aggregate_destroy");
const lpq_aggregate_from_bytes = abi.exported("lpq_aggregate_from_bytes");
const lpq_aggregate_sphincs_claims = abi.exported("lpq_aggregate_sphincs_claims");
const lpq_aggregate_to_bytes = abi.exported("lpq_aggregate_to_bytes");
const lpq_aggregate_xmss_claims = abi.exported("lpq_aggregate_xmss_claims");
const lpq_buffer_free = abi.exported("lpq_buffer_free");
const lpq_last_error = abi.exported("lpq_last_error");
const lpq_protocol_version = abi.exported("lpq_protocol_version");
const lpq_set_low_memory = abi.exported("lpq_set_low_memory");
const lpq_setup = abi.exported("lpq_setup");
const lpq_sphincs_secret_key_destroy = abi.exported("lpq_sphincs_secret_key_destroy");
const lpq_sphincs_secret_key_from_bytes = abi.exported("lpq_sphincs_secret_key_from_bytes");
const lpq_sphincs_secret_key_from_seed = abi.exported("lpq_sphincs_secret_key_from_seed");
const lpq_sphincs_secret_key_public_key = abi.exported("lpq_sphincs_secret_key_public_key");
const lpq_sphincs_secret_key_sign = abi.exported("lpq_sphincs_secret_key_sign");
const lpq_sphincs_verify = abi.exported("lpq_sphincs_verify");
const lpq_vrf_key_cache_to_bytes = abi.exported("lpq_vrf_key_cache_to_bytes");
const lpq_vrf_key_destroy = abi.exported("lpq_vrf_key_destroy");
const lpq_vrf_key_from_cache_bytes = abi.exported("lpq_vrf_key_from_cache_bytes");
const lpq_vrf_key_from_seed = abi.exported("lpq_vrf_key_from_seed");
const lpq_vrf_key_from_seed_pruned = abi.exported("lpq_vrf_key_from_seed_pruned");
const lpq_vrf_key_proof = abi.exported("lpq_vrf_key_proof");
const lpq_vrf_key_root = abi.exported("lpq_vrf_key_root");
const lpq_vrf_verify = abi.exported("lpq_vrf_verify");
const lpq_xmss_secret_key_cache_to_bytes = abi.exported("lpq_xmss_secret_key_cache_to_bytes");
const lpq_xmss_secret_key_destroy = abi.exported("lpq_xmss_secret_key_destroy");
const lpq_xmss_secret_key_from_bytes = abi.exported("lpq_xmss_secret_key_from_bytes");
const lpq_xmss_secret_key_from_cache_bytes = abi.exported("lpq_xmss_secret_key_from_cache_bytes");
const lpq_xmss_secret_key_from_seed_pruned = abi.exported("lpq_xmss_secret_key_from_seed_pruned");
const lpq_xmss_secret_key_generate = abi.exported("lpq_xmss_secret_key_generate");
const lpq_xmss_secret_key_leaf_indices = abi.exported("lpq_xmss_secret_key_leaf_indices");
const lpq_xmss_secret_key_public_key = abi.exported("lpq_xmss_secret_key_public_key");
const lpq_xmss_secret_key_sign = abi.exported("lpq_xmss_secret_key_sign");
const lpq_xmss_secret_key_to_bytes = abi.exported("lpq_xmss_secret_key_to_bytes");
const lpq_xmss_verify = abi.exported("lpq_xmss_verify");

const trees_in_tests = builtin.mode != .debug;
const xmss_sig_bytes = schemes.lean_xmss.signature_bytes;
const sphincs_sig_bytes = schemes.lean_sphincs.signature_bytes;
const vrf_root_hex = "c7e3eaa5a1af5e528e56beb589b4d1c579f5fb8939ddd7f6b1ce2141bc096b45";

fn expect_failure(message: []const u8, status: i32) !void {
    assert(message.len > 0);
    assert(message.len < boundary.last_error_bytes_max);
    try testing.expectEqual(boundary.status_error, status);
    try expect_last_error(message);
}

fn expect_last_error(message: []const u8) !void {
    assert(message.len < boundary.last_error_bytes_max);
    var buffer: Buffer = undefined;
    try testing.expectEqual(0, lpq_last_error(&buffer));
    defer lpq_buffer_free(buffer.data, buffer.len);
    const data = buffer.data orelse return error.NullBuffer;
    try testing.expectEqualStrings(message, data[0..buffer.len]);
}

fn take(buffer: Buffer, target: []u8) ![]u8 {
    assert(target.len > 0);
    defer lpq_buffer_free(buffer.data, buffer.len);
    const data = buffer.data orelse return error.NullBuffer;
    if (buffer.len > target.len) return error.BufferTooLong;
    @memcpy(target[0..buffer.len], data[0..buffer.len]);
    return target[0..buffer.len];
}

fn take_alloc(buffer: Buffer) ![]u8 {
    defer lpq_buffer_free(buffer.data, buffer.len);
    const data = buffer.data orelse return error.NullBuffer;
    return testing.allocator.dupe(u8, data[0..buffer.len]);
}

test "c abi: the last error is the calling thread's, and reading it clears it" {
    try expect_failure("buffer output pointer must not be null", lpq_last_error(null));
    try expect_last_error("");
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
            var msg_buf: [64]u8 = undefined;
            const expected = std.fmt.bufPrint(
                &msg_buf,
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

test "c abi: protocol version and thread count validation" {
    try testing.expectEqual(aggregation.protocol_version, lpq_protocol_version());
    lpq_set_low_memory(1);
    lpq_set_low_memory(0);
    try testing.expectEqual(boundary.status_error, lpq_setup(4096));
    var buffer: Buffer = undefined;
    try testing.expectEqual(0, lpq_last_error(&buffer));
    const message = try take_alloc(buffer);
    defer testing.allocator.free(message);
    try testing.expect(std.mem.indexOf(u8, message, "prover threads asked for") != null);
}

test "c abi: secret key arguments are checked as upstream checks them" {
    const bytes: [64]u8 = @splat(7);
    var xmss: ?*abi.XmssKey = null;
    var sphincs: ?*abi.SphincsKey = null;
    var buffer: Buffer = undefined;
    try expect_failure(
        "secret-key output pointer must not be null",
        lpq_xmss_secret_key_generate(null),
    );
    try expect_failure(
        "secret-key output pointer must not be null",
        lpq_xmss_secret_key_from_bytes(&bytes, 32, null),
    );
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
        "leanXMSS leaf-index range from 9 to 4 is empty",
        lpq_xmss_secret_key_from_seed_pruned(&bytes, 32, 9, 4, &xmss),
    );
    try expect_failure(
        "secret-key handle must not be null",
        lpq_xmss_secret_key_to_bytes(null, &buffer),
    );
    try expect_failure(
        "secret-key handle must not be null",
        lpq_xmss_secret_key_sign(null, &bytes, 32, 0, &buffer),
    );
    try expect_failure(
        "secret-key handle must not be null",
        lpq_xmss_secret_key_leaf_indices(null, null, null),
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
    lpq_xmss_secret_key_destroy(null);
    lpq_sphincs_secret_key_destroy(null);
    try testing.expectEqual(null, xmss);
    try testing.expectEqual(null, sphincs);
}

test "c abi: pruned leanXMSS keys sign, load from cache, and reach last leaf" {
    const seed: [32]u8 = @splat(7);
    const message: [32]u8 = @splat(0x42);
    var key: ?*abi.XmssKey = null;
    try testing.expectEqual(0, lpq_xmss_secret_key_from_seed_pruned(&seed, 32, 4, 9, &key));
    defer lpq_xmss_secret_key_destroy(key);

    var first: u32 = 0;
    var last: u32 = 0;
    try expect_failure(
        "leaf-index output pointers must not be null",
        lpq_xmss_secret_key_leaf_indices(key, null, &last),
    );
    try testing.expectEqual(0, lpq_xmss_secret_key_leaf_indices(key, &first, &last));
    try testing.expectEqual(4, first);
    try testing.expectEqual(9, last);

    var buffer: Buffer = undefined;
    var pk: [32]u8 = undefined;
    try testing.expectEqual(0, lpq_xmss_secret_key_public_key(key, &buffer));
    _ = try take(buffer, &pk);
    try expect_failure(
        "leanXMSS leaf index 3 is outside the key's range",
        lpq_xmss_secret_key_sign(key, &message, 32, 3, &buffer),
    );
    try expect_failure(
        "leanXMSS leaf index 10 is outside the key's range",
        lpq_xmss_secret_key_sign(key, &message, 32, 10, &buffer),
    );
    var sig: [xmss_sig_bytes]u8 = undefined;
    try testing.expectEqual(0, lpq_xmss_secret_key_sign(key, &message, 32, 5, &buffer));
    _ = try take(buffer, &sig);
    try testing.expectEqual(0, lpq_xmss_verify(&pk, 32, &message, 32, &sig, xmss_sig_bytes));

    try testing.expectEqual(0, lpq_xmss_secret_key_cache_to_bytes(key, &buffer));
    const cache = try take_alloc(buffer);
    defer testing.allocator.free(cache);
    var loaded: ?*abi.XmssKey = null;
    try testing.expectEqual(0, lpq_xmss_secret_key_from_cache_bytes(
        &seed,
        32,
        &pk,
        32,
        cache.ptr,
        cache.len,
        &loaded,
    ));
    defer lpq_xmss_secret_key_destroy(loaded);
    var loaded_sig: [xmss_sig_bytes]u8 = undefined;
    try testing.expectEqual(0, lpq_xmss_secret_key_sign(loaded, &message, 32, 5, &buffer));
    _ = try take(buffer, &loaded_sig);
    try testing.expectEqualSlices(u8, &sig, &loaded_sig);
    var wrong: ?*abi.XmssKey = null;
    try expect_failure(
        "not this leanXMSS key's tree cache",
        lpq_xmss_secret_key_from_cache_bytes(&seed, 32, &pk, 32, cache.ptr, cache.len - 1, &wrong),
    );

    const end = std.math.maxInt(u32);
    var tail: ?*abi.XmssKey = null;
    try testing.expectEqual(
        0,
        lpq_xmss_secret_key_from_seed_pruned(&seed, 32, end - 1, end, &tail),
    );
    defer lpq_xmss_secret_key_destroy(tail);
    var tail_pk: [32]u8 = undefined;
    try testing.expectEqual(0, lpq_xmss_secret_key_public_key(tail, &buffer));
    _ = try take(buffer, &tail_pk);
    try testing.expectEqual(0, lpq_xmss_secret_key_sign(tail, &message, 32, end, &buffer));
    _ = try take(buffer, &sig);
    try testing.expectEqual(0, lpq_xmss_verify(&tail_pk, 32, &message, 32, &sig, xmss_sig_bytes));
}

test "c abi: verification arguments and leanXMSS known answers check out" {
    const bytes: [8000]u8 = @splat(0);
    try expect_failure(
        "leanXMSS public key must be 32 bytes, got 31",
        lpq_xmss_verify(&bytes, 31, &bytes, 32, &bytes, xmss_sig_bytes),
    );
    try expect_failure(
        "message must be exactly 32 bytes, got 33",
        lpq_xmss_verify(&bytes, 32, &bytes, 33, &bytes, xmss_sig_bytes),
    );
    try expect_failure(
        "leanXMSS signature must be 1556 bytes, got 1555",
        lpq_xmss_verify(&bytes, 32, &bytes, 32, &bytes, xmss_sig_bytes - 1),
    );
    var signature: [xmss_sig_bytes]u8 = @splat(0);
    std.mem.writeInt(u32, signature[0..4], 77, .little);
    try expect_failure(
        "leanXMSS signature at leaf index 77 does not verify",
        lpq_xmss_verify(&bytes, 32, &bytes, 32, &signature, xmss_sig_bytes),
    );
    try expect_failure(
        "leanSPHINCS signature must be 7740 bytes, got 0",
        lpq_sphincs_verify(&bytes, 32, &bytes, 32, null, 0),
    );
    try expect_failure(
        "leanSPHINCS signature does not verify",
        lpq_sphincs_verify(&bytes, 32, &bytes, 32, &bytes, sphincs_sig_bytes),
    );

    const raw = try vectors.read(testing.allocator, "upstream/lean_xmss/known_answer.hex");
    defer testing.allocator.free(raw);
    var lines = std.mem.tokenizeScalar(u8, std.mem.trimEnd(u8, raw, "\r\n"), '\n');
    var pk: [32]u8 = undefined;
    _ = try vectors.hex_decode(&pk, lines.next().?);
    _ = try vectors.hex_decode(&signature, lines.next().?);
    var message: [32]u8 = undefined;
    for (&message, 0..) |*byte, index| byte.* = @truncate(index * 7 + 3);
    try testing.expectEqual(0, lpq_xmss_verify(&pk, 32, &message, 32, &signature, xmss_sig_bytes));
    message[0] ^= 1;
    try testing.expectEqual(1, lpq_xmss_verify(&pk, 32, &message, 32, &signature, xmss_sig_bytes));
}

test "c abi: the VRF key gives the root every binding pins" {
    const seed: [32]u8 = @splat(9);
    var key: ?*abi.VrfKey = null;
    try expect_failure(
        "seed must be exactly 32 bytes, got 31",
        lpq_vrf_key_from_seed(&seed, 31, &key),
    );
    try expect_failure(
        "VRF key output pointer must not be null",
        lpq_vrf_key_from_seed(&seed, 32, null),
    );
    try testing.expectEqual(0, lpq_vrf_key_from_seed_pruned(&seed, 32, 100, 200, &key));
    defer lpq_vrf_key_destroy(key);
    var expected: [32]u8 = undefined;
    _ = try vectors.hex_decode(&expected, vrf_root_hex);
    var buffer: Buffer = undefined;
    var root: [32]u8 = undefined;
    try testing.expectEqual(0, lpq_vrf_key_root(key, &buffer));
    try testing.expectEqualSlices(u8, &expected, try take(buffer, &root));

    var proof: [1024]u8 = undefined;
    try testing.expectEqual(0, lpq_vrf_key_proof(key, 150, &buffer));
    _ = try take(buffer, &proof);
    try testing.expectEqual(0, lpq_vrf_verify(&root, 32, 150, &proof, 1024));
    try expect_failure(
        "VRF proof for slot 151 does not open under the root",
        lpq_vrf_verify(&root, 32, 151, &proof, 1024),
    );
    var other: ?*abi.VrfKey = null;
    try expect_failure(
        "VRF range 5..5 is empty or ends past 2^31",
        lpq_vrf_key_from_seed_pruned(&seed, 32, 5, 5, &other),
    );
    try testing.expectEqual(null, other);
}

test "c abi: a VRF key loads from its cache" {
    const seed: [32]u8 = @splat(9);
    var key: ?*abi.VrfKey = null;
    try testing.expectEqual(0, lpq_vrf_key_from_seed_pruned(&seed, 32, 100, 200, &key));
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
    var wrong: ?*abi.VrfKey = null;
    const zero: [32]u8 = @splat(0);
    try expect_failure(
        "not this VRF key's cache",
        lpq_vrf_key_from_cache_bytes(&seed, 32, &zero, 32, cache.ptr, cache.len, &wrong),
    );
}

test "c abi: the EthLib leanSPHINCS cases verify and sign through the ABI" {
    var verify_cases: yaml.Cases = undefined;
    try verify_cases.open(testing.allocator, "upstream/lean_sphincs/ethlib/verify");
    defer verify_cases.close();
    var count: u32 = 0;
    while (try verify_cases.next()) |named| : (count += 1) {
        var pk: [64]u8 = undefined;
        var msg: [64]u8 = undefined;
        var sig: [8000]u8 = undefined;
        const pk_b = try named.case.bytes("public_key", &pk);
        const msg_b = try named.case.bytes("message", &msg);
        const sig_b = try named.case.bytes("signature", &sig);
        const status = lpq_sphincs_verify(
            pk_b.ptr,
            pk_b.len,
            msg_b.ptr,
            msg_b.len,
            sig_b.ptr,
            sig_b.len,
        );
        const expected = named.case.output == .boolean and named.case.output.boolean;
        try testing.expectEqual(@as(i32, if (expected) 0 else 1), status);
    }
    try testing.expectEqual(26, count);

    if (!trees_in_tests) return error.SkipZigTest;
    var sign_cases: yaml.Cases = undefined;
    try sign_cases.open(testing.allocator, "upstream/lean_sphincs/ethlib/sign");
    defer sign_cases.close();
    count = 0;
    while (try sign_cases.next()) |named| : (count += 1) {
        var seed_buf: [64]u8 = undefined;
        var msg_buf: [64]u8 = undefined;
        var sig_buf: [8000]u8 = undefined;
        const seed = try named.case.bytes("seed", &seed_buf);
        const msg = try named.case.bytes("message", &msg_buf);
        var key: ?*abi.SphincsKey = null;
        const status: i32 = blk: {
            if (lpq_sphincs_secret_key_from_seed(seed.ptr, seed.len, &key) != 0) break :blk 1;
            defer lpq_sphincs_secret_key_destroy(key);
            var buffer: Buffer = undefined;
            if (lpq_sphincs_secret_key_sign(key, msg.ptr, msg.len, &buffer) != 0) break :blk 1;
            const sig = try take(buffer, &sig_buf);
            try named.case.output.expect_bytes(sig);
            break :blk 0;
        };
        if (status != 0) try testing.expectEqual(yaml.Value.null, named.case.output);
    }
    try testing.expectEqual(5, count);
}

test "c abi: aggregation rejects bad arguments before proving" {
    var out: ?*abi.Aggregate = null;
    const raw: [aggregate.sphincs_record_bytes]u8 = @splat(0);
    try expect_failure(
        "aggregate output pointer must not be null",
        lpq_aggregate_create(null, 0, null, 0, null, 0, null),
    );
    try expect_failure(
        "children must not be null when the count is non-zero",
        lpq_aggregate_create(null, 1, null, 0, null, 0, &out),
    );
    const null_child = [_]?*abi.Aggregate{null};
    try expect_failure(
        "aggregate handle must not be null",
        lpq_aggregate_create(&null_child, 1, null, 0, null, 0, &out),
    );
    try expect_failure(
        "leanXMSS records must not be null when its length is non-zero",
        lpq_aggregate_create(null, 0, null, 1, null, 0, &out),
    );
    try expect_failure(
        "leanSPHINCS records length overflow",
        lpq_aggregate_create(null, 0, null, 0, &raw, std.math.maxInt(usize), &out),
    );
    try expect_failure(
        "leanXMSS input 0 (leaf index 0) does not verify",
        lpq_aggregate_create(null, 0, &raw, 1, null, 0, &out),
    );
    try expect_failure(
        "leanSPHINCS input 0 does not verify",
        lpq_aggregate_create(null, 0, null, 0, &raw, 1, &out),
    );
    try expect_failure(
        "leanXMSS claims must not be null when its length is non-zero",
        lpq_aggregate_from_bytes(null, 0, null, 1, null, 0, &out),
    );
    try expect_failure("aggregate handle must not be null", lpq_aggregate_to_bytes(null, null));
    try testing.expectEqual(null, out);
    lpq_aggregate_destroy(null);
}

test "c abi: aggregates recursively and round trips in ReleaseSafe" {
    if (!trees_in_tests) return error.SkipZigTest;
    const m1: [32]u8 = @splat(0x42);
    const m2: [32]u8 = @splat(0x43);
    const xmss_seed: [32]u8 = @splat(3);
    const sphincs_seed: [32]u8 = @splat(4);

    var xmss_key: ?*abi.XmssKey = null;
    try testing.expectEqual(
        0,
        lpq_xmss_secret_key_from_seed_pruned(&xmss_seed, 32, 0, 15, &xmss_key),
    );
    defer lpq_xmss_secret_key_destroy(xmss_key);
    var sphincs_key: ?*abi.SphincsKey = null;
    try testing.expectEqual(0, lpq_sphincs_secret_key_from_seed(&sphincs_seed, 32, &sphincs_key));
    defer lpq_sphincs_secret_key_destroy(sphincs_key);

    var buffer: Buffer = undefined;
    var xmss_rec: [aggregate.xmss_record_bytes]u8 = undefined;
    try testing.expectEqual(0, lpq_xmss_secret_key_public_key(xmss_key, &buffer));
    _ = try take(buffer, xmss_rec[0..32]);
    xmss_rec[32..64].* = m1;
    try testing.expectEqual(0, lpq_xmss_secret_key_sign(xmss_key, &m1, 32, 0, &buffer));
    _ = try take(buffer, xmss_rec[64..]);

    var sphincs_rec: [aggregate.sphincs_record_bytes]u8 = undefined;
    try testing.expectEqual(0, lpq_sphincs_secret_key_public_key(sphincs_key, &buffer));
    _ = try take(buffer, sphincs_rec[0..32]);
    sphincs_rec[32..64].* = m1;
    try testing.expectEqual(0, lpq_sphincs_secret_key_sign(sphincs_key, &m1, 32, &buffer));
    _ = try take(buffer, sphincs_rec[64..]);

    var xmss_leaf: ?*abi.Aggregate = null;
    try testing.expectEqual(0, lpq_aggregate_create(null, 0, &xmss_rec, 1, null, 0, &xmss_leaf));
    defer lpq_aggregate_destroy(xmss_leaf);

    const too_many: [17]?*abi.Aggregate = @splat(xmss_leaf);
    var rejected: ?*abi.Aggregate = null;
    try expect_failure(
        "aggregation takes at most 16 children, got 17",
        lpq_aggregate_create(&too_many, 17, null, 0, null, 0, &rejected),
    );
    try expect_failure(
        "aggregation failed: nothing to publish",
        lpq_aggregate_create(null, 0, null, 0, null, 0, &rejected),
    );

    var root: ?*abi.Aggregate = null;
    try testing.expectEqual(
        0,
        lpq_aggregate_create(&.{xmss_leaf}, 1, null, 0, &sphincs_rec, 1, &root),
    );
    defer lpq_aggregate_destroy(root);

    try testing.expectEqual(0, lpq_setup(0));
    try testing.expectEqual(0, lpq_setup(0));
    try testing.expectEqual(boundary.status_error, lpq_setup(1));

    try testing.expectEqual(0, lpq_aggregate_to_bytes(root, &buffer));
    const encoded = try take_alloc(buffer);
    defer testing.allocator.free(encoded);

    const xmss_claim = xmss_rec[0..64].*;
    const sphincs_claim = sphincs_rec[0..64].*;
    const dup_xmss = xmss_claim ++ xmss_claim;
    var restored: ?*abi.Aggregate = null;
    try testing.expectEqual(0, lpq_aggregate_from_bytes(
        encoded.ptr,
        encoded.len,
        &dup_xmss,
        2,
        &sphincs_claim,
        1,
        &restored,
    ));
    defer lpq_aggregate_destroy(restored);

    var claims_buf: [128]u8 = undefined;
    try testing.expectEqual(0, lpq_aggregate_xmss_claims(restored, &buffer));
    try testing.expectEqualSlices(u8, &xmss_claim, try take(buffer, &claims_buf));
    try testing.expectEqual(0, lpq_aggregate_sphincs_claims(restored, &buffer));
    try testing.expectEqualSlices(u8, &sphincs_claim, try take(buffer, &claims_buf));

    var only: ?*abi.Aggregate = null;
    try testing.expectEqual(0, lpq_aggregate_create_only(
        &.{root},
        1,
        null,
        0,
        null,
        0,
        &xmss_claim,
        1,
        null,
        0,
        &only,
    ));
    defer lpq_aggregate_destroy(only);
    try testing.expectEqual(0, lpq_aggregate_sphincs_claims(only, &buffer));
    try testing.expectEqual(0, (try take(buffer, &claims_buf)).len);

    const uncovered = xmss_claim[0..32].* ++ m2;
    try expect_failure(
        "aggregation failed: a requested claim is not covered by the inputs",
        lpq_aggregate_create_only(&.{root}, 1, null, 0, null, 0, &uncovered, 1, null, 0, &rejected),
    );
    try expect_failure(
        "malformed aggregate: the bytes are not a leanVM aggregate proof",
        lpq_aggregate_from_bytes(&.{0}, 1, null, 0, null, 0, &rejected),
    );
    try expect_failure(
        "the aggregate does not prove the given claims",
        lpq_aggregate_from_bytes(encoded.ptr, encoded.len, &xmss_claim, 1, null, 0, &rejected),
    );
    try testing.expectEqual(null, rejected);
}
