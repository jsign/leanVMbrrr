//! The g-power table and its reverse index, which the interpreter and its hints grow on demand,
//! and the bounded discrete log.
//!
//! Upstream: `crates/stable_prover/lean_vm_core/src/cpu/hints.rs`. The resolved hints themselves
//! (`RHint`, `BitsDest`) are `src/isa/isa.zig`'s.
//!
//! Upstream indexes the exponents it announces and every 64th one, divides by `g` on a miss, and
//! falls back to a baby-step giant-step search with a table of its own. Here the index holds every
//! exponent the table covers, which is at least the baby steps, so a miss goes straight to the
//! search over the same index. Both answer the same question, the exponent `k < bound` with
//! `g^k = x` if there is one, and `g` has order `2^64 - 1`, so the answers are equal.

const std = @import("std");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const field = @import("../field.zig");
const primitives_field = @import("../primitives/field.zig");
const assert = stdx.assert;
const K = field.K;

/// The cells a provable run can address: a memory of `2^29` cells would overflow the `2^30` stack
/// with its three columns, so no larger one can be committed. Upstream: `MAX_CELLS`.
pub const cells_max: u32 = 1 << (constants.stack_log_max - 2);

/// The exponents the table can cover: an address below `cells_max`, or a `pc` of a bytecode a
/// stack commits. Upstream: `MAX_INDEX`.
pub const index_max: u64 = 1 << constants.bytecode_log_max;

/// `log2` of the baby steps of the bounded discrete log. Upstream: `LOG_BABY`.
pub const baby_log = 17;

comptime {
    assert(cells_max <= index_max);
    assert(baby_log < constants.stack_log_max);
}

/// `g^k` for every `k` below `covered`, and its reverse index `g^k -> k`, grown on demand.
///
/// The table and the index live in storage the caller owns, and survive from one run to the
/// next: what they hold is a function of `g` alone. Upstream: `GPow`.
pub const GPow = struct {
    /// `pow[k] = g^k`, for `k < covered`.
    pow: []u64,
    /// Open addressing with linear probing: a slot holds `k + 1` for the power `g^k` that hashes
    /// there, or zero. Twice as many slots as powers, so a probe is short.
    slots: []u32,
    covered: u32,

    /// The storage of a table of `2^powers_log` powers.
    pub const Storage = struct { pow: []u64, slots: []u32 };

    pub fn storage_counts(powers_log: u32) struct { pow: u64, slots: u64 } {
        assert(powers_log >= baby_log);
        assert(powers_log < 31);
        const pow = @as(u64, 1) << @intCast(powers_log);
        return .{ .pow = pow, .slots = 2 * pow };
    }

    /// Seeded with `g^0 = 1`, and grown to the baby steps of the discrete log.
    pub fn init(target: *GPow, storage: Storage) void {
        assert(std.math.isPowerOfTwo(storage.pow.len));
        assert(storage.slots.len == 2 * storage.pow.len);
        assert(storage.pow.len >= 1 << baby_log);
        target.* = .{ .pow = storage.pow, .slots = storage.slots, .covered = 1 };
        @memset(target.slots, 0);
        target.pow[0] = K.one.word;
        target.insert(0);
        target.grow_to((1 << baby_log) - 1) catch unreachable;
        assert(target.covered == 1 << baby_log);
        assert(target.lookup(K.generator.word).? == 1);
    }

    /// `g^k`, which a `grow_to` covered.
    pub fn power(gpow: *const GPow, k: u64) u64 {
        assert(k < gpow.covered);
        const result = gpow.pow[@intCast(k)];
        assert(result != 0);
        return result;
    }

    /// Extend the table to cover index `upto`, or `error.Capacity` when the storage is too small.
    /// Upstream: `grow_to`, which asserts `upto < MAX_INDEX`.
    pub fn grow_to(gpow: *GPow, upto: u64) error{Capacity}!void {
        assert(gpow.covered >= 1);
        if (upto < gpow.covered) return;
        if (upto >= gpow.pow.len) return error.Capacity;
        assert(upto < index_max);
        var k: u32 = gpow.covered;
        // Multiplying by `g` is a shift and a fold, not a full product.
        while (k <= upto) : (k += 1) {
            gpow.pow[k] = primitives_field.multiply_by_g(.{ .word = gpow.pow[k - 1] }).word;
            gpow.insert(k);
        }
        gpow.covered = k;
        assert(gpow.covered == upto + 1);
    }

    /// Announce that `g^k` may come back for inversion. Every covered power is indexed, so this
    /// only covers `k`. Upstream: `note`.
    pub fn note(gpow: *GPow, k: u64) error{Capacity}!void {
        try gpow.grow_to(k);
        assert(k < gpow.covered);
        assert(gpow.lookup(gpow.pow[@intCast(k)]) != null);
    }

    /// The discrete log of `x`, if it is a g-power below `cells_max`, covering it. Upstream: `log`.
    pub fn log(gpow: *GPow, x: K) error{Capacity}!?u32 {
        const result = try gpow.log_below(x, cells_max);
        if (result) |k| assert(k < cells_max);
        assert(gpow.covered >= 1);
        return result;
    }

    /// The discrete log of `x`, if it is a g-power below `bound`, covering it. Upstream:
    /// `log_below`.
    pub fn log_below(gpow: *GPow, x: K, bound: u64) error{Capacity}!?u32 {
        assert(bound <= index_max);
        assert(bound >= 1);
        if (gpow.lookup(x.word)) |k| return if (k < bound) k else null;
        const k = bounded_dlog(gpow, x, stdx.log2_ceil(bound)) orelse return null;
        if (k >= bound) return null;
        try gpow.note(@intCast(k));
        return @intCast(k);
    }

    /// The exponent `k < covered` with `g^k = x`, if there is one. Upstream: `lookup`.
    pub fn lookup(gpow: *const GPow, x: u64) ?u32 {
        assert(std.math.isPowerOfTwo(gpow.slots.len));
        assert(gpow.covered <= gpow.pow.len);
        const mask = gpow.slots.len - 1;
        var slot = slot_of(x, gpow.slots.len);
        // At most half the slots are full, so a probe meets an empty one.
        for (0..gpow.slots.len) |_| {
            const entry = gpow.slots[@intCast(slot)];
            if (entry == 0) return null;
            if (gpow.pow[entry - 1] == x) return entry - 1;
            slot = (slot + 1) & mask;
        }
        unreachable;
    }

    fn insert(gpow: *GPow, k: u32) void {
        assert(k < gpow.pow.len);
        assert(2 * @as(u64, k) < gpow.slots.len);
        const mask = gpow.slots.len - 1;
        var slot = slot_of(gpow.pow[k], gpow.slots.len);
        // At most half the slots are full, so a probe meets an empty one.
        for (0..gpow.slots.len) |_| {
            if (gpow.slots[@intCast(slot)] == 0) {
                gpow.slots[@intCast(slot)] = k + 1;
                return;
            }
            slot = (slot + 1) & mask;
        }
        unreachable;
    }
};

/// Fibonacci hashing: the high bits of the product with the golden ratio.
fn slot_of(x: u64, slots_count: u64) u64 {
    assert(std.math.isPowerOfTwo(slots_count));
    assert(slots_count < 1 << 32);
    const bits: u6 = @intCast(64 - @ctz(slots_count));
    return (x *% 0x9E37_79B9_7F4A_7C15) >> bits;
}

/// Find `n` with `g^n = x`, below `2^nbits`, or below `2^17` for `nbits` below 17, by baby-step
/// giant-step: the baby steps are the index's, the giant step their count. The search range is
/// upstream's, so a word whose exponent lies past it has none here either. Upstream:
/// `bounded_dlog`.
pub fn bounded_dlog(gpow: *const GPow, x: K, nbits: u32) ?u128 {
    assert(nbits <= 64);
    assert(gpow.covered >= 1 << baby_log);
    if (x.word == 0) return null;
    const range_log: u32 = @max(nbits, baby_log);
    // The largest power of two of covered powers: every exponent below it is a baby step, and
    // the giant step divides by `g` to their count.
    const step_log: u32 = 31 - @clz(gpow.covered);
    const step_count: u64 = @as(u64, 1) << @intCast(step_log);
    assert(step_count <= gpow.covered);
    const giant_count: u64 = if (range_log > step_log)
        @as(u64, 1) << @intCast(range_log - step_log)
    else
        1;
    const step = primitives_field.multiply_by_g(.{ .word = gpow.power(step_count - 1) });
    const giant = step.invert();
    var y = x;
    for (0..giant_count) |a| {
        if (gpow.lookup(y.word)) |j| {
            const n: u128 = (@as(u128, a) << @intCast(step_log)) + j;
            return if (range_log >= 128 or n < @as(u128, 1) << @intCast(range_log)) n else null;
        }
        y = y.multiply(giant);
    }
    return null;
}

const testing_powers_log = 18;

fn testing_gpow(gpa: std.mem.Allocator) !GPow {
    const counts = GPow.storage_counts(testing_powers_log);
    const pow = try gpa.alloc(u64, counts.pow);
    errdefer gpa.free(pow);
    const slots = try gpa.alloc(u32, counts.slots);
    var gpow: GPow = undefined;
    gpow.init(.{ .pow = pow, .slots = slots });
    assert(gpow.covered == 1 << baby_log);
    assert(gpow.pow.len == counts.pow);
    return gpow;
}

test "vm: every covered exponent resolves, and one past the table is found and covered" {
    const gpa = std.testing.allocator;
    var gpow = try testing_gpow(gpa);
    defer gpa.free(gpow.pow);
    defer gpa.free(gpow.slots);
    try gpow.grow_to(140_000);
    for ([_]u64{ 0, 1, 63, 64, 65, 4_095, 139_999, 140_000 }) |k| {
        const x: K = .{ .word = gpow.power(k) };
        try std.testing.expectEqual(@as(?u32, @intCast(k)), try gpow.log(x));
    }
    // Past the covered range, the search finds it and the table grows.
    const past = primitives_field.multiply_by_g(.{ .word = gpow.power(140_000) });
    try std.testing.expectEqual(@as(?u32, 140_001), try gpow.log(past));
    try std.testing.expectEqual(past.word, gpow.power(140_001));
    try std.testing.expectEqual(@as(?u32, null), try gpow.log(K.zero));
    // A power past the storage is a capacity error, not a wrong answer.
    const far = primitives_field.g_pow(1 << 20);
    try std.testing.expectError(error.Capacity, gpow.log(far));
}

test "vm: an exponent at or past the bound is refused, and the search keeps upstream's range" {
    const gpa = std.testing.allocator;
    var gpow = try testing_gpow(gpa);
    defer gpa.free(gpow.pow);
    defer gpa.free(gpow.slots);
    const x: K = .{ .word = gpow.power(100) };
    try std.testing.expectEqual(@as(?u32, null), try gpow.log_below(x, 100));
    try std.testing.expectEqual(@as(?u32, 100), try gpow.log_below(x, 101));
    const past_cells = primitives_field.g_pow(cells_max + 5);
    try std.testing.expectEqual(@as(?u32, null), try gpow.log(past_cells));
    // Below 17 bits the search still covers 2^17 exponents, as upstream's baby table does.
    const k: u64 = (1 << 17) - 3;
    try std.testing.expectEqual(@as(?u128, k), bounded_dlog(&gpow, primitives_field.g_pow(k), 7));
    const big: u64 = (1 << 30) + 12345;
    const big_power = primitives_field.g_pow(big);
    try std.testing.expectEqual(@as(?u128, big), bounded_dlog(&gpow, big_power, 31));
    try std.testing.expectEqual(@as(?u128, null), bounded_dlog(&gpow, big_power, 30));
}
