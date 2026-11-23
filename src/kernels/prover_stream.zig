//! Streaming stores for the prover's buffers that are written once and read in a later pass: a
//! copy that does not fetch the lines it overwrites. On the portable tier it is a plain copy.
//!
//! Streaming stores are weakly ordered: a task ends its copies with `fence` before another thread
//! may read them.
//!
//! Upstream: `crates/experimental_prover/primitives/src/stream.rs` (`Stream::copy`).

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
    if (!streaming) return @memcpy(target, source);
    const address = @intFromPtr(target.ptr);
    // Elements to the first line boundary: an element is 16 bytes, aligned to 8.
    const misaligned = address % line_bytes;
    const head: u64 = if (misaligned == 0) 0 else @min(target.len, (line_bytes - misaligned) / 16);
    if (misaligned % 16 != 0) return @memcpy(target, source);
    @memcpy(target[0..@intCast(head)], source[0..@intCast(head)]);
    const lines = (target.len - head) / 4;
    {
        @setRuntimeSafety(false);
        for (0..@intCast(lines)) |line| {
            const at: usize = @intCast(head + 4 * line);
            const words: *const [8]u64 = @ptrCast(source[at..][0..4]);
            stream_line(@ptrCast(@alignCast(target[at..].ptr)), words);
        }
    }
    const done: usize = @intCast(head + 4 * lines);
    @memcpy(target[done..], source[done..]);
}

/// One line of eight words, streamed to a line-aligned `target`.
inline fn stream_line(target: *align(line_bytes) [8]u64, source: *const [8]u64) void {
    const low: V4 = source[0..4].*;
    const high: V4 = source[4..8].*;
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
    for (&source, 0..) |*element, i| element.* = .{ .c0 = 3 * i + 1, .c1 = i ^ 0x55 };
    var buffer: [80]E align(64) = undefined;
    for (0..4) |offset| {
        for ([_]u32{ 0, 1, 3, 4, 5, 8, 17, 33, 64 }) |length| {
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
