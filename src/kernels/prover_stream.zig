//! Streaming stores for the prover's buffers that are written once and read in a later pass: a
//! copy that does not fetch the lines it overwrites. On the portable tier it is a plain copy.
//!
//! Streaming stores are weakly ordered: a task ends its copies with `fence` before another thread
//! may read them.
//!
//! Upstream: `crates/prover/primitives/src/stream.rs` (`Stream::copy`).

const std = @import("std");
const builtin = @import("builtin");
const stdx = @import("../stdx.zig");
const reference = @import("../field.zig");
const instructions = @import("instructions.zig");
const assert = stdx.assert;
const E = reference.E;
const V4 = instructions.V4;
const tier = instructions.tier;

const line_bytes = 64;
/// Whether stores stream. The self-hosted backend of Debug builds has no assembler for them.
const streaming = tier == .avx2 and builtin.zig_backend == .stage2_llvm;

/// `source` over `target`: whole aligned lines streamed, a ragged head or tail stored normally.
pub fn copy(target: []E, source: []const E) void {
    assert(target.len == source.len);
    copy_bytes(std.mem.sliceAsBytes(target), std.mem.sliceAsBytes(source));
}

pub fn copy_bytes(target: []u8, source: []const u8) void {
    assert(target.len == source.len);
    if (!streaming or target.len < line_bytes) return @memcpy(target, source);
    const address = @intFromPtr(target.ptr);
    const misaligned = address % line_bytes;
    const head: u64 = if (misaligned == 0) 0 else @min(target.len, line_bytes - misaligned);
    @memcpy(target[0..@intCast(head)], source[0..@intCast(head)]);
    const body = (target.len - head) & ~@as(u64, line_bytes - 1);
    {
        @setRuntimeSafety(false);
        var offset: u64 = 0;
        while (offset < body) : (offset += line_bytes) {
            const at: usize = @intCast(head + offset);
            stream_line(@ptrCast(@alignCast(target[at..].ptr)), source[at..][0..line_bytes]);
        }
    }
    const done: usize = @intCast(head + body);
    @memcpy(target[done..], source[done..]);
}

/// One line of 64 bytes, streamed to a line-aligned `target`.
inline fn stream_line(
    target: *align(line_bytes) [line_bytes]u8,
    source: *const [line_bytes]u8,
) void {
    const low: V4 = @bitCast(source[0..32].*);
    const high: V4 = @bitCast(source[32..64].*);
    asm volatile (
        \\vmovntdq %[low], (%[target])
        \\vmovntdq %[high], 32(%[target])
        :
        : [low] "x" (low),
          [high] "x" (high),
          [target] "r" (target),
        : .{ .memory = true });
}

/// Orders every streaming store before it ahead of every store after it.
pub fn fence() void {
    if (!streaming) return;
    asm volatile ("sfence" ::: .{ .memory = true });
}

test "kernels: the streaming copy is a copy, at every alignment and length" {
    var source: [64]E = undefined;
    for (&source, 0..) |*element, i| {
        element.* = .{ .c0 = 3 * i + 1, .c1 = i ^ 0x55, .c2 = 7 * i + 3 };
    }
    var buffer: [80]E align(64) = undefined;
    for (0..8) |offset| {
        for ([_]u32{ 0, 1, 2, 3, 4, 5, 8, 17, 33, 64 }) |length| {
            @memset(&buffer, E.zero);
            copy(buffer[offset..][0..length], source[0..length]);
            fence();
            for (buffer[offset..][0..length], source[0..length]) |got, want| {
                try std.testing.expect(got.equal(want));
            }
            for (buffer[offset + length ..]) |rest| try std.testing.expect(rest.equal(E.zero));
        }
    }
}
