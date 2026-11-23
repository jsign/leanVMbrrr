//! A fixed-capacity array the compiler appends to: an arena that only grows (the AST, the code),
//! or a stack a walk pushes and pops (the explicit stacks that replace upstream's recursion, and
//! the scratch lists a lowering step builds). Pushing past its limit is an error naming it.

const std = @import("std");
const stdx = @import("../stdx.zig");
const map = @import("map.zig");
const assert = stdx.assert;

pub const Error = map.Error;
pub const Exhausted = map.Exhausted;

pub fn Stack(comptime T: type) type {
    return struct {
        const Self = @This();

        items: []T,
        count: u32,
        /// The most entries it has held: what sizing its limit needs.
        peak: u32,
        limit: []const u8,
        exhausted: *Exhausted,

        pub fn init(
            target: *Self,
            allocator: std.mem.Allocator,
            options: struct { count_max: u32, limit: []const u8, exhausted: *Exhausted },
        ) error{OutOfMemory}!void {
            target.* = .{
                .items = try allocator.alloc(T, options.count_max),
                .count = 0,
                .peak = 0,
                .limit = options.limit,
                .exhausted = options.exhausted,
            };
            assert(target.items.len == options.count_max);
            assert(target.count == 0);
        }

        pub fn push(stack: *Self, value: T) Error!void {
            if (stack.count == stack.items.len) return stack.exhausted.fail(stack.limit);
            stack.items[stack.count] = value;
            stack.count += 1;
            stack.peak = @max(stack.peak, stack.count);
            assert(stack.count <= stack.items.len);
        }

        /// `count` slots on top, uninitialized, and the index of the first.
        pub fn reserve(stack: *Self, count: u32) Error!u32 {
            if (stack.items.len - stack.count < count) return stack.exhausted.fail(stack.limit);
            const first = stack.count;
            stack.count += count;
            stack.peak = @max(stack.peak, stack.count);
            assert(stack.count <= stack.items.len);
            assert(first + count == stack.count);
            return first;
        }

        pub fn append_slice(stack: *Self, values: []const T) Error!u32 {
            const first = try stack.reserve(@intCast(values.len));
            @memcpy(stack.items[first..][0..values.len], values);
            assert(stack.count == first + values.len);
            return first;
        }

        pub fn pop(stack: *Self) T {
            assert(stack.count > 0);
            stack.count -= 1;
            assert(stack.count < stack.items.len);
            return stack.items[stack.count];
        }

        pub fn top(stack: *Self) *T {
            assert(stack.count > 0);
            assert(stack.count <= stack.items.len);
            return &stack.items[stack.count - 1];
        }

        pub fn truncate(stack: *Self, count: u32) void {
            assert(count <= stack.count);
            stack.count = count;
            assert(stack.count <= stack.items.len);
        }

        pub fn slice(stack: *const Self, first: u32, count: u32) []T {
            assert(first <= stack.count);
            assert(count <= stack.count - first);
            return stack.items[first..][0..count];
        }

        pub fn used(stack: *const Self) []T {
            assert(stack.count <= stack.items.len);
            assert(stack.items.len > 0 or stack.count == 0);
            return stack.items[0..stack.count];
        }
    };
}
