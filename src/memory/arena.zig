//! The prover's memory: one mapping made at startup and handed out as a stack, from each end.
//!
//! Nothing is allocated after startup. A stage pushes what it needs and releases it when it is
//! done, last in first out, so stages reuse one region and the peak is the deepest stack of live
//! buffers, known from the memory plan before the first proof. The second stack, from the top of
//! the mapping down, holds buffers whose lifetimes do not nest with the first's: one pushed there
//! can be released while the first stack has grown past where it stood.
//!
//! The mapping is on huge pages and is faulted in once, at startup, by the pool's workers. After
//! that a proof takes no page fault, and the first proof costs what the hundredth does. Upstream
//! gets there by configuring jemalloc to keep freed pages (`crates/allocator`), which holds from
//! the second proof on.

const std = @import("std");
const builtin = @import("builtin");
const stdx = @import("../stdx.zig");
const Pool = @import("../parallel/pool.zig");
const assert = stdx.assert;
const linux = std.os.linux;

const Arena = @This();

pub const page_bytes_huge = 2 * 1024 * 1024;
pub const page_bytes_small = 4096;
/// Every buffer starts on a cache line, so no two workers' buffers share one.
pub const alignment_bytes = 64;
/// What a released region is filled with in safe builds: a use after release reads this.
const poison: u8 = 0xAA;

comptime {
    assert(builtin.os.tag == .linux);
    assert(page_bytes_huge % page_bytes_small == 0);
    assert(page_bytes_small % alignment_bytes == 0);
    assert(std.math.isPowerOfTwo(alignment_bytes));
}

memory: []align(page_bytes_small) u8,
/// Bytes in use: the top of the stack.
used: u64,
/// Bytes in use by the stack from the top of the mapping down.
top: u64,
/// The most bytes ever in use, both stacks, which is what the memory plan has to cover.
used_max: u64,
/// Whether the kernel gave explicit huge pages. Otherwise it was asked for transparent ones.
huge_pages_explicit: bool,

/// A position of the stack to release back to.
pub const Mark = struct { used: u64 };
/// A position of the stack from the top to release back to.
pub const TopMark = struct { top: u64 };

pub const Options = struct {
    /// Rounded up to whole huge pages.
    bytes: u64,
};

pub fn init(arena: *Arena, options: Options) !void {
    assert(options.bytes > 0);
    const bytes = stdx.div_ceil(options.bytes, page_bytes_huge) * page_bytes_huge;
    assert(bytes >= options.bytes);

    var explicit = true;
    var address = map(bytes, .{ .TYPE = .PRIVATE, .ANONYMOUS = true, .HUGETLB = true });
    if (address == null) {
        // No huge pages are reserved on this machine: ask for transparent ones instead.
        explicit = false;
        address = map(bytes, .{ .TYPE = .PRIVATE, .ANONYMOUS = true });
    }
    const pointer = address orelse return error.OutOfMemory;
    if (!explicit) _ = linux.madvise(pointer, @intCast(bytes), linux.MADV.HUGEPAGE);

    arena.* = .{
        .memory = @alignCast(pointer[0..@intCast(bytes)]),
        .used = 0,
        .top = 0,
        .used_max = 0,
        .huge_pages_explicit = explicit,
    };
    assert(@intFromPtr(arena.memory.ptr) % page_bytes_small == 0);
}

fn map(bytes: u64, flags: linux.MAP) ?[*]u8 {
    assert(bytes % page_bytes_huge == 0);
    const protection: linux.PROT = .{ .READ = true, .WRITE = true };
    const result = linux.mmap(null, @intCast(bytes), protection, flags, -1, 0);
    if (linux.errno(result) != .SUCCESS) return null;
    assert(result != 0);
    return @ptrFromInt(result);
}

pub fn deinit(arena: *Arena) void {
    assert(arena.used == 0);
    assert(arena.top == 0);
    assert(arena.memory.len > 0);
    _ = linux.munmap(arena.memory.ptr, arena.memory.len);
    arena.* = undefined;
}

/// Touches every page, split across the pool's workers, so that no proof takes a page fault and
/// each page is first touched by a worker.
pub fn prefault(arena: *Arena, pool: *Pool) void {
    assert(arena.used == 0);
    assert(arena.top == 0);
    assert(arena.memory.len % page_bytes_huge == 0);
    const pages = arena.memory.len / page_bytes_small;
    pool.for_each_range(pages, arena, prefault_range);
}

fn prefault_range(arena: *Arena, worker: u32, range: Pool.Range) void {
    _ = worker;
    assert(range.start < range.end);
    assert(range.end * page_bytes_small <= arena.memory.len);
    // One write per small page faults it, whichever page size backs the mapping.
    for (range.start..range.end) |page| arena.memory[page * page_bytes_small] = 0;
}

pub fn mark(arena: *const Arena) Mark {
    assert(arena.used + arena.top <= arena.memory.len);
    assert(arena.used % alignment_bytes == 0);
    return .{ .used = arena.used };
}

/// Releases everything pushed since `mark`. Releases nest: last pushed, first released.
pub fn release(arena: *Arena, to: Mark) void {
    assert(to.used <= arena.used);
    assert(to.used % alignment_bytes == 0);
    if (builtin.mode == .debug) {
        @memset(arena.memory[@intCast(to.used)..@intCast(arena.used)], poison);
    }
    arena.used = to.used;
}

/// `count` uninitialized values of `T`, on a cache line boundary. Running out is a programmer
/// error: the memory plan sized the arena for the largest statement the prover accepts.
pub fn push(arena: *Arena, comptime T: type, count: u64) []align(alignment_bytes) T {
    const bytes = push_bytes(arena, T, count);
    const start: [*]align(alignment_bytes) u8 = @alignCast(arena.memory.ptr + arena.used);
    arena.used += bytes;
    arena.used_max = @max(arena.used_max, arena.used + arena.top);
    const values: [*]align(alignment_bytes) T = @ptrCast(start);
    return values[0..@intCast(count)];
}

/// `push` on the stack from the top of the mapping down.
pub fn push_top(arena: *Arena, comptime T: type, count: u64) []align(alignment_bytes) T {
    const bytes = push_bytes(arena, T, count);
    arena.top += bytes;
    arena.used_max = @max(arena.used_max, arena.used + arena.top);
    const start: [*]align(alignment_bytes) u8 =
        @alignCast(arena.memory.ptr + (arena.memory.len - arena.top));
    const values: [*]align(alignment_bytes) T = @ptrCast(start);
    return values[0..@intCast(count)];
}

/// The bytes a push of `count` values of `T` takes, which must be free.
fn push_bytes(arena: *const Arena, comptime T: type, count: u64) u64 {
    comptime assert(@alignOf(T) <= alignment_bytes);
    comptime assert(@sizeOf(T) > 0);
    const bytes = stdx.div_ceil(count * @sizeOf(T), alignment_bytes) * alignment_bytes;
    assert(count <= std.math.maxInt(u64) / @sizeOf(T));
    assert(bytes <= arena.memory.len - arena.used - arena.top);
    return bytes;
}

pub fn mark_top(arena: *const Arena) TopMark {
    assert(arena.used + arena.top <= arena.memory.len);
    assert(arena.top % alignment_bytes == 0);
    return .{ .top = arena.top };
}

/// Releases everything pushed on the top stack since `mark_top`, whatever the other stack holds.
pub fn release_top(arena: *Arena, to: TopMark) void {
    assert(to.top <= arena.top);
    assert(to.top % alignment_bytes == 0);
    if (builtin.mode == .debug) {
        const end = arena.memory.len - to.top;
        @memset(arena.memory[@intCast(arena.memory.len - arena.top)..@intCast(end)], poison);
    }
    arena.top = to.top;
}

/// Bytes still free.
pub fn available(arena: *const Arena) u64 {
    assert(arena.used + arena.top <= arena.memory.len);
    return arena.memory.len - arena.used - arena.top;
}

test "arena: a stack of aligned buffers" {
    var arena: Arena = undefined;
    try arena.init(.{ .bytes = 3 * page_bytes_huge - 5 });
    defer arena.deinit();
    try std.testing.expectEqual(3 * page_bytes_huge, arena.memory.len);

    const bottom = arena.mark();
    const words = arena.push(u64, 1000);
    try std.testing.expectEqual(1000, words.len);
    try std.testing.expectEqual(0, @intFromPtr(words.ptr) % alignment_bytes);
    try std.testing.expectEqual(8000, arena.used);
    @memset(words, 7);

    const middle = arena.mark();
    const bytes = arena.push(u8, 3);
    try std.testing.expectEqual(0, @intFromPtr(bytes.ptr) % alignment_bytes);
    try std.testing.expectEqual(8000 + alignment_bytes, arena.used);
    // The buffers do not overlap.
    try std.testing.expect(@intFromPtr(bytes.ptr) >= @intFromPtr(words.ptr) + 8000);

    arena.release(middle);
    try std.testing.expectEqual(8000, arena.used);
    try std.testing.expectEqual(7, words[999]);
    // The same region is handed out again.
    try std.testing.expectEqual(@intFromPtr(bytes.ptr), @intFromPtr(arena.push(u8, 64).ptr));

    arena.release(bottom);
    try std.testing.expectEqual(0, arena.used);
    try std.testing.expectEqual(8000 + alignment_bytes, arena.used_max);
    try std.testing.expectEqual(arena.memory.len, arena.available());
}

test "arena: the stack from the top releases out of the other's order" {
    var arena: Arena = undefined;
    try arena.init(.{ .bytes = page_bytes_huge });
    defer arena.deinit();
    const top_mark = arena.mark_top();
    const high = arena.push_top(u64, 100);
    @memset(high, 9);
    const end = @intFromPtr(arena.memory.ptr) + arena.memory.len;
    try std.testing.expectEqual(end, @intFromPtr(high.ptr) + 832);
    const low = arena.push(u64, 1000);
    @memset(low, 7);
    // The top stack goes back below the bottom one's growth, and leaves it alone.
    arena.release_top(top_mark);
    try std.testing.expectEqual(0, arena.top);
    try std.testing.expectEqual(7, low[999]);
    try std.testing.expectEqual(8000 + 832, arena.used_max);
    try std.testing.expectEqual(arena.memory.len - 8000, arena.available());
    arena.release(.{ .used = 0 });
}

test "arena: workers fault the whole mapping in" {
    var pool: Pool = undefined;
    try pool.init(.{ .worker_count = 4 });
    defer pool.deinit();

    var arena: Arena = undefined;
    try arena.init(.{ .bytes = 16 * page_bytes_huge });
    defer arena.deinit();
    arena.prefault(&pool);

    // The whole arena is usable, to its last byte.
    const all = arena.push(u8, arena.memory.len);
    all[all.len - 1] = 1;
    try std.testing.expectEqual(0, arena.available());
    arena.release(.{ .used = 0 });
}
