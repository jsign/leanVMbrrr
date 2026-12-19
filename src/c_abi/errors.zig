//! Why a lean-pq operation failed, and its message, written into the calling thread's last error.
//! A binding shows the message to its user, and some bindings' tests compare it, so it is
//! upstream's `Display` word for word.
//!
//! Upstream: `bindings/rust/src/error.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const boundary = @import("boundary.zig");
const assert = stdx.assert;

/// A fixed-length byte encoding, which names the culprit of a length error.
/// Upstream: `Encoding`.
pub const Encoding = enum {
    xmss_public_key,
    xmss_secret_key,
    xmss_signature,
    sphincs_public_key,
    sphincs_secret_key,
    sphincs_signature,
};

/// Upstream: `Error`.
pub const Error = union(enum) {
    /// A byte encoding does not have its fixed length.
    invalid_length: struct { encoding: Encoding, expected: u64, actual: u64 },
    /// A pruned leanXMSS key was asked for over an empty range of leaf indices.
    invalid_xmss_range: struct { first: u32, last: u32 },
    /// Bytes that are not this leanXMSS key's tree cache.
    invalid_xmss_cache,
    /// A leanXMSS signature asked for outside the key's range.
    xmss_leaf_index: u32,
    /// A leanXMSS signature, at this leaf index, does not verify.
    xmss_verify: u32,
    sphincs_verify,
    /// A pruned VRF key was asked for over an empty range of slots.
    invalid_vrf_range: struct { first: u32, last: u32 },
    invalid_vrf_cache,
    /// A VRF proof asked for outside the key's range.
    vrf_slot: u32,
    /// A VRF proof that does not open at this slot.
    vrf_verify: u64,
    /// The prover already runs with another thread count.
    setup_threads: struct { running: u64, threads: u64 },
    /// More threads were asked for than the machine runs in parallel.
    too_many_threads: struct { threads: u64, max: u64 },
    /// A raw leanXMSS signature handed to aggregation does not verify.
    invalid_xmss_input: struct { index: u64, leaf_index: u32 },
    invalid_sphincs_input: u64,
    too_many_children: struct { count: u64, max: u64 },
    /// The prover refused to aggregate, and says why.
    aggregation: []const u8,
    /// `warm_memory` could not reserve the memory.
    warm_memory: u64,
    /// The bytes do not start with an aggregate proof's deferred claim.
    malformed_aggregate,
    /// A proof that does not prove the claims it was checked against.
    aggregate_rejected,
    /// The process was forked while or after its parent started the prover or built its guest.
    forked_after_setup,

    /// Upstream: `Display for Error`.
    pub fn write(err: Error, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        switch (err) {
            .invalid_length => |length| {
                assert(length.expected != length.actual);
                try writer.print("{s} must be {d} bytes, got {d}", .{
                    encoding_text(length.encoding), length.expected, length.actual,
                });
            },
            .invalid_xmss_range => |range| {
                assert(range.first > range.last);
                try writer.print("leanXMSS leaf-index range from {d} to {d} is empty", .{
                    range.first, range.last,
                });
            },
            .invalid_xmss_cache => try writer.writeAll("not this leanXMSS key's tree cache"),
            .xmss_leaf_index => |leaf_index| try writer.print(
                "leanXMSS leaf index {d} is outside the key's range",
                .{leaf_index},
            ),
            .xmss_verify => |leaf_index| try writer.print(
                "leanXMSS signature at leaf index {d} does not verify",
                .{leaf_index},
            ),
            .sphincs_verify => try writer.writeAll("leanSPHINCS signature does not verify"),
            .invalid_vrf_range => |range| {
                assert(range.first > range.last);
                try writer.print("VRF slot range from {d} to {d} is empty", .{
                    range.first, range.last,
                });
            },
            .invalid_vrf_cache => try writer.writeAll("not this VRF key's cache"),
            .vrf_slot => |slot| try writer.print(
                "VRF slot {d} is outside the key's range",
                .{slot},
            ),
            .vrf_verify => |slot| try writer.print(
                "VRF proof for slot {d} does not open under the root",
                .{slot},
            ),
            else => try write_aggregation(err, writer),
        }
    }

    fn write_aggregation(err: Error, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        switch (err) {
            .setup_threads => |threads| {
                assert(threads.running != threads.threads);
                try writer.print(
                    "the prover already started with {d} threads, not {d} " ++
                        "(0: one per physical core)",
                    .{ threads.running, threads.threads },
                );
            },
            .too_many_threads => |threads| {
                assert(threads.threads > threads.max);
                try writer.print(
                    "{d} prover threads asked for, but this machine runs at most {d} in parallel",
                    .{ threads.threads, threads.max },
                );
            },
            .invalid_xmss_input => |input| try writer.print(
                "leanXMSS input {d} (leaf index {d}) does not verify",
                .{ input.index, input.leaf_index },
            ),
            .invalid_sphincs_input => |index| try writer.print(
                "leanSPHINCS input {d} does not verify",
                .{index},
            ),
            .too_many_children => |children| {
                assert(children.count > children.max);
                try writer.print("aggregation takes at most {d} children, got {d}", .{
                    children.max, children.count,
                });
            },
            .aggregation => |reason| {
                assert(reason.len > 0);
                try writer.print("aggregation failed: {s}", .{reason});
            },
            .warm_memory => |bytes| try writer.print(
                "cannot allocate {d} bytes to warm memory",
                .{bytes},
            ),
            .malformed_aggregate => try writer.writeAll(
                "malformed aggregate: the bytes are not a leanVM aggregate proof",
            ),
            .aggregate_rejected => try writer.writeAll(
                "the aggregate does not prove the given claims",
            ),
            .forked_after_setup => try writer.writeAll(
                "this process was forked while or after its parent started the prover or built " ++
                    "its guest: prove in the parent, or in a process started without forking",
            ),
            else => unreachable,
        }
    }
};

/// Upstream: `Display for Encoding`.
fn encoding_text(encoding: Encoding) []const u8 {
    const result: []const u8 = switch (encoding) {
        .xmss_public_key => "leanXMSS public key",
        .xmss_secret_key => "leanXMSS secret key",
        .xmss_signature => "leanXMSS signature",
        .sphincs_public_key => "leanSPHINCS public key",
        .sphincs_secret_key => "leanSPHINCS secret key",
        .sphincs_signature => "leanSPHINCS signature",
    };
    assert(std.mem.startsWith(u8, result, "lean"));
    assert(result.len < 32);
    return result;
}

/// Fails with `err` as the last error.
pub fn fail(err: Error) error{Failed} {
    var message: boundary.Message = .init();
    // A message too long for the last error is cut: `finish` keeps what fits.
    err.write(&message.writer) catch {};
    const result = message.finish();
    // Every error has a message.
    assert(boundary.last_error().len > 0);
    return result;
}

/// Fails unless `bytes` is `expected` bytes long. Upstream: each `from_bytes`'s length check.
pub fn check_length(encoding: Encoding, bytes: []const u8, expected: u64) error{Failed}!void {
    assert(expected > 0);
    if (bytes.len == expected) return;
    return fail(.{ .invalid_length = .{
        .encoding = encoding,
        .expected = expected,
        .actual = bytes.len,
    } });
}

const testing = std.testing;

fn expect_message(expected: []const u8, err: Error) !void {
    assert(expected.len > 0);
    assert(expected.len < boundary.last_error_bytes_max);
    try testing.expectEqual(error.Failed, fail(err));
    try testing.expectEqualStrings(expected, boundary.last_error());
}

test "c abi: errors say what upstream's say" {
    try testing.expectEqual(error.Failed, check_length(.xmss_secret_key, &.{1}, 32));
    try testing.expectEqualStrings(
        "leanXMSS secret key must be 32 bytes, got 1",
        boundary.last_error(),
    );
    try expect_message("aggregation takes at most 16 children, got 17", .{
        .too_many_children = .{ .count = 17, .max = 16 },
    });
    try expect_message("leanXMSS leaf-index range from 9 to 4 is empty", .{
        .invalid_xmss_range = .{ .first = 9, .last = 4 },
    });
    try expect_message("leanXMSS leaf index 16 is outside the key's range", .{
        .xmss_leaf_index = 16,
    });
    try expect_message(
        "malformed aggregate: the bytes are not a leanVM aggregate proof",
        .malformed_aggregate,
    );
    try expect_message("aggregation failed: nothing to publish", .{
        .aggregation = "nothing to publish",
    });
    try expect_message("VRF slot range from 7 to 6 is empty", .{
        .invalid_vrf_range = .{ .first = 7, .last = 6 },
    });
    try expect_message("cannot allocate 4096 bytes to warm memory", .{
        .warm_memory = 4096,
    });
}
