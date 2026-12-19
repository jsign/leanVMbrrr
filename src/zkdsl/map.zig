//! The compiler's hash tables: open addressing with linear probing over a power-of-two slot
//! array the caller sizes, and deletion by backward shift, so a table that churns keeps no
//! tombstones. A table never grows: inserting past its limit is an error naming the limit.
//!
//! `Journaled` adds the undo log a branch scope needs: every write is recorded, and `restore`
//! rolls the table back to a mark. Upstream clones its maps at a branch and restores the clone,
//! which is the same thing.
//!
//! Upstream: the `HashMap`s of `crates/zkdsl_compiler/src/lower.rs`. Nothing here is iterated in
//! an order that reaches the output: lookups only, and the one scan (`entries`) is sorted by its
//! caller.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const assert = stdx.assert;

pub const Error = error{LimitExceeded};

/// Where a full table or stack writes the name of its limit before it fails, so the compiler can
/// say which one was exhausted.
pub const Exhausted = struct {
    limit: ?[]const u8 = null,

    pub fn fail(exhausted: *Exhausted, limit: []const u8) Error {
        assert(limit.len > 0);
        if (exhausted.limit == null) exhausted.limit = limit;
        assert(exhausted.limit != null);
        return error.LimitExceeded;
    }
};

/// A hash of an integer key, the low bits well mixed (splitmix64's finalizer, folded over both
/// halves of a 128-bit key).
pub fn hash_key(key: u128) u64 {
    var x: u64 = @truncate(key ^ (key >> 64));
    x ^= @as(u64, @truncate(key >> 64)) *% 0x9E3779B97F4A7C15;
    x = (x ^ (x >> 30)) *% 0xBF58476D1CE4E5B9;
    x = (x ^ (x >> 27)) *% 0x94D049BB133111EB;
    x ^= x >> 31;
    assert(@TypeOf(x) == u64);
    assert(@bitSizeOf(u128) == 128);
    return x;
}

/// A hash of a map key (`u64`, `u128`, or `field.E`), well mixed.
fn hash_any(comptime Key: type, key: Key) u64 {
    if (Key == field.E) {
        var x: u64 = key.c0 ^ key.c1 ^ key.c2;
        x ^= key.c1 *% 0x9E3779B97F4A7C15;
        x ^= key.c2 *% 0xBF58476D1CE4E5B9;
        x = (x ^ (x >> 30)) *% 0xBF58476D1CE4E5B9;
        x = (x ^ (x >> 27)) *% 0x94D049BB133111EB;
        x ^= x >> 31;
        assert(@TypeOf(x) == u64);
        assert(@sizeOf(field.E) == 24);
        return x;
    }
    return hash_key(key);
}

fn keys_equal(comptime Key: type, a: Key, b: Key) bool {
    if (Key == field.E) return a.equal(b);
    return a == b;
}

/// A map from an integer or field key (`u64`, `u128`, or `field.E`) to `Value`, holding at most
/// `count_max` entries.
pub fn Map(comptime Key: type, comptime Value: type) type {
    comptime assert(Key == u64 or Key == u128 or Key == field.E);
    return struct {
        const Self = @This();

        keys: []Key,
        values: []Value,
        used: []bool,
        count: u32,
        count_max: u32,
        /// The most entries it has held.
        peak: u32,
        /// The limit's name, for the error a full table reports.
        limit: []const u8,
        exhausted: *Exhausted,

        /// The slots `count_max` entries take: at least twice as many, a power of two.
        pub fn slots_for(count_max: u32) u32 {
            assert(count_max > 0);
            const result = std.math.ceilPowerOfTwoAssert(u32, count_max * 2);
            assert(result >= count_max * 2);
            return result;
        }

        pub fn init(
            target: *Self,
            allocator: std.mem.Allocator,
            options: struct { count_max: u32, limit: []const u8, exhausted: *Exhausted },
        ) error{OutOfMemory}!void {
            const slots = slots_for(options.count_max);
            target.* = .{
                .keys = try allocator.alloc(Key, slots),
                .values = try allocator.alloc(Value, slots),
                .used = try allocator.alloc(bool, slots),
                .count = 0,
                .peak = 0,
                .count_max = options.count_max,
                .limit = options.limit,
                .exhausted = options.exhausted,
            };
            @memset(target.used, false);
            assert(target.keys.len == slots);
            assert(std.math.isPowerOfTwo(slots));
        }

        pub fn clear(map: *Self) void {
            assert(map.used.len == map.keys.len);
            if (map.count > 0) @memset(map.used, false);
            map.count = 0;
            assert(map.count == 0);
        }

        fn home(map: *const Self, key: Key) u32 {
            const mask: u64 = map.keys.len - 1;
            const result: u32 = @intCast(hash_any(Key, key) & mask);
            assert(result < map.keys.len);
            assert(mask + 1 == map.keys.len);
            return result;
        }

        /// The slot holding `key`, or the empty slot it would go to.
        fn find(map: *const Self, key: Key) struct { slot: u32, found: bool } {
            assert(map.count < map.keys.len);
            const mask: u32 = @intCast(map.keys.len - 1);
            var slot = map.home(key);
            // At least one slot is empty, so the probe ends within one lap.
            for (0..map.keys.len) |_| {
                if (!map.used[slot]) return .{ .slot = slot, .found = false };
                if (keys_equal(Key, map.keys[slot], key)) return .{ .slot = slot, .found = true };
                slot = (slot + 1) & mask;
            }
            unreachable;
        }

        pub fn get(map: *const Self, key: Key) ?Value {
            const at = map.find(key);
            if (!at.found) return null;
            assert(map.used[at.slot]);
            assert(keys_equal(Key, map.keys[at.slot], key));
            return map.values[at.slot];
        }

        pub fn get_ptr(map: *Self, key: Key) ?*Value {
            const at = map.find(key);
            if (!at.found) return null;
            assert(map.used[at.slot]);
            assert(keys_equal(Key, map.keys[at.slot], key));
            return &map.values[at.slot];
        }

        pub fn contains(map: *const Self, key: Key) bool {
            const result = map.find(key).found;
            assert(!result or map.count > 0);
            assert(map.count <= map.count_max);
            return result;
        }

        /// Insert or overwrite.
        pub fn put(map: *Self, key: Key, value: Value) Error!void {
            const at = map.find(key);
            if (!at.found) {
                if (map.count == map.count_max) return map.exhausted.fail(map.limit);
                map.used[at.slot] = true;
                map.keys[at.slot] = key;
                map.count += 1;
                map.peak = @max(map.peak, map.count);
            }
            map.values[at.slot] = value;
            assert(map.used[at.slot]);
            assert(map.count <= map.count_max);
        }

        pub fn remove(map: *Self, key: Key) ?Value {
            const at = map.find(key);
            if (!at.found) return null;
            const result = map.values[at.slot];
            map.delete_slot(at.slot);
            assert(map.count < map.count_max or map.count_max == 0);
            assert(!map.contains(key));
            return result;
        }

        /// Empty `hole`, then shift back every later entry of its run that may move into it.
        fn delete_slot(map: *Self, hole_first: u32) void {
            assert(map.used[hole_first]);
            const mask: u32 = @intCast(map.keys.len - 1);
            var hole = hole_first;
            var slot = (hole + 1) & mask;
            for (0..map.keys.len) |_| {
                if (!map.used[slot]) break;
                const want = map.home(map.keys[slot]);
                // The entry may move to the hole when the hole lies on its probe path, from its
                // home slot to where it sits.
                const distance_hole = (hole -% want) & mask;
                const distance_slot = (slot -% want) & mask;
                if (distance_hole < distance_slot) {
                    map.keys[hole] = map.keys[slot];
                    map.values[hole] = map.values[slot];
                    hole = slot;
                }
                slot = (slot + 1) & mask;
            }
            map.used[hole] = false;
            map.count -= 1;
            assert(map.count < map.keys.len);
        }

        /// Remove every entry `keep` refuses. The order of removal does not matter.
        pub fn retain(
            map: *Self,
            context: anytype,
            keep: fn (@TypeOf(context), Key, Value) bool,
        ) void {
            assert(map.used.len == map.keys.len);
            var slot: u32 = 0;
            // A deletion shifts a later entry into this slot, so the slot is examined again.
            while (slot < map.keys.len) {
                if (map.used[slot] and !keep(context, map.keys[slot], map.values[slot])) {
                    map.delete_slot(slot);
                } else {
                    slot += 1;
                }
            }
            assert(map.count <= map.count_max);
        }
    };
}

/// A `Map` whose writes can be undone back to a mark, in last-in first-out order.
pub fn Journaled(comptime Key: type, comptime Value: type) type {
    return struct {
        const Self = @This();
        pub const Undo = struct { key: Key, old: ?Value };

        map: Map(Key, Value),
        journal: []Undo,
        journal_count: u32,
        journal_peak: u32,
        journal_limit: []const u8,
        /// Marks taken and not yet restored. With none, nothing can be undone, so nothing is
        /// journaled: the journal holds only the writes inside the outermost open mark.
        active: u32,

        pub fn init(
            target: *Self,
            allocator: std.mem.Allocator,
            options: struct {
                count_max: u32,
                journal_max: u32,
                limit: []const u8,
                journal_limit: []const u8,
                exhausted: *Exhausted,
            },
        ) error{OutOfMemory}!void {
            try target.map.init(allocator, .{
                .count_max = options.count_max,
                .limit = options.limit,
                .exhausted = options.exhausted,
            });
            target.journal_limit = options.journal_limit;
            target.journal = try allocator.alloc(Undo, options.journal_max);
            target.journal_count = 0;
            target.journal_peak = 0;
            target.active = 0;
            assert(target.journal.len == options.journal_max);
            assert(target.map.count == 0);
        }

        pub fn clear(journaled: *Self) void {
            journaled.map.clear();
            journaled.journal_count = 0;
            journaled.active = 0;
            assert(journaled.map.count == 0);
            assert(journaled.journal_count == 0);
        }

        pub fn get(journaled: *const Self, key: Key) ?Value {
            assert(journaled.journal_count <= journaled.journal.len);
            assert(journaled.map.count <= journaled.map.count_max);
            return journaled.map.get(key);
        }

        pub fn put(journaled: *Self, key: Key, value: Value) Error!void {
            if (journaled.active == 0) {
                assert(journaled.journal_count == 0);
                return journaled.map.put(key, value);
            }
            if (journaled.journal_count == journaled.journal.len) {
                return journaled.map.exhausted.fail(journaled.journal_limit);
            }
            const old = journaled.map.get(key);
            try journaled.map.put(key, value);
            journaled.journal[journaled.journal_count] = .{ .key = key, .old = old };
            journaled.journal_count += 1;
            journaled.journal_peak = @max(journaled.journal_peak, journaled.journal_count);
            assert(journaled.map.contains(key));
            assert(journaled.journal_count <= journaled.journal.len);
        }

        /// A point to `restore` to. Every mark is restored, innermost first.
        pub fn mark(journaled: *Self) u32 {
            assert(journaled.journal_count <= journaled.journal.len);
            assert(journaled.active < std.math.maxInt(u32));
            journaled.active += 1;
            return journaled.journal_count;
        }

        /// The journal's length, without taking a mark.
        pub fn position(journaled: *const Self) u32 {
            assert(journaled.journal_count <= journaled.journal.len);
            assert(journaled.active > 0 or journaled.journal_count == 0);
            return journaled.journal_count;
        }

        /// Undo every write since `mark_at`, newest first.
        pub fn restore(journaled: *Self, mark_at: u32) void {
            assert(mark_at <= journaled.journal_count);
            assert(journaled.active > 0);
            journaled.active -= 1;
            while (journaled.journal_count > mark_at) {
                journaled.journal_count -= 1;
                const undo = journaled.journal[journaled.journal_count];
                if (undo.old) |old| {
                    // The key is present, so overwriting cannot fail.
                    journaled.map.put(undo.key, old) catch unreachable;
                } else {
                    _ = journaled.map.remove(undo.key);
                }
            }
            assert(journaled.journal_count == mark_at);
        }
    };
}

test "zkdsl: a map inserts, overwrites, removes and refuses past its limit" {
    var buffer: [1 << 14]u8 = undefined;
    var fixed: std.heap.FixedBufferAllocator = .init(&buffer);
    var exhausted: Exhausted = .{};
    var map: Map(u64, u32) = undefined;
    try map.init(
        fixed.allocator(),
        .{ .count_max = 100, .limit = "test", .exhausted = &exhausted },
    );
    for (0..100) |i| try map.put(i * 7919, @intCast(i));
    try std.testing.expectError(error.LimitExceeded, map.put(1, 1));
    try std.testing.expectEqualStrings("test", exhausted.limit.?);
    try map.put(7919, 42);
    try std.testing.expectEqual(42, map.get(7919).?);
    for (0..50) |i| _ = map.remove(i * 2 * 7919);
    for (0..100) |i| {
        const got = map.get(i * 7919);
        if (i % 2 == 0) try std.testing.expectEqual(
            null,
            got,
        ) else try std.testing.expect(got != null);
    }
    var journaled: Journaled(u128, u32) = undefined;
    try journaled.init(fixed.allocator(), .{
        .count_max = 8,
        .journal_max = 16,
        .limit = "test",
        .journal_limit = "test journal",
        .exhausted = &exhausted,
    });
    try journaled.put(1, 10);
    const mark = journaled.mark();
    try journaled.put(1, 11);
    try journaled.put(2, 20);
    journaled.restore(mark);
    try std.testing.expectEqual(10, journaled.get(1).?);
    try std.testing.expectEqual(null, journaled.get(2));
}
