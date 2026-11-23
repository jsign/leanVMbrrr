//! The coverage table: which slot each raw signature and child claim writes.
//!
//! The table is one contiguous region per scheme, each its declared claims followed by its own
//! duplicate slots:
//!
//! | slots | holds |
//! | --- | --- |
//! | `[0, n_lean_xmss)` | the declared leanXMSS claims |
//! | `[n_lean_xmss, X)` | leanXMSS duplicate slots |
//! | `[X, X + n_lean_sphincs)` | the declared leanSPHINCS claims |
//! | `[X + n_lean_sphincs, n_total)` | leanSPHINCS duplicate slots |
//!
//! A claim the declared set holds takes its slot there, one it does not takes a fresh duplicate
//! slot in the same region, so the walk hits every one of the `n_total` slots exactly once. That
//! bijection, enforced in the guest by write-once memory plus the final count, is what makes
//! every declared claim covered by a real signature or a verified child. Keeping each region
//! contiguous is what binds the scheme: the guest addresses every writer as an offset into one
//! region, bounded by that region's size, so no signature can reach a claim of the other scheme.
//!
//! Upstream: `crates/aggregation/src/coverage.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const Arena = @import("../memory/arena.zig");
const aggregation = @import("aggregation.zig");
const assert = stdx.assert;

const max_recursions = aggregation.max_recursions;
const claims_max = aggregation.claims_max;

/// Why a region has no plan: the message of upstream's `InvalidInput`.
pub const Refusal = enum {
    uncovered,
    too_many_claims,

    pub fn message(refusal: Refusal) []const u8 {
        const result = switch (refusal) {
            .uncovered => "a requested claim is not covered by the inputs",
            .too_many_claims => "more claims of one scheme than claims_max",
        };
        assert(result.len > 0);
        assert(@backingInt(refusal) < 2);
        return result;
    }
};

/// The order of two claims: of their bytes, the pubkey's then the message's, which is the order
/// upstream derives on the pair.
pub fn claim_order(comptime Claim: type, a: *const Claim, b: *const Claim) std.math.Order {
    comptime assert(@sizeOf(Claim) == 64);
    return std.mem.order(u8, std.mem.asBytes(a), std.mem.asBytes(b));
}

fn claim_less(comptime Claim: type) fn (void, Claim, Claim) bool {
    comptime assert(@sizeOf(Claim) == 64);
    return struct {
        fn less(_: void, a: Claim, b: Claim) bool {
            return claim_order(Claim, &a, &b) == .lt;
        }
    }.less;
}

/// Whether the claims are strictly sorted, so that no claim counts twice. Upstream: `is_sorted`.
pub fn strictly_sorted(comptime Claim: type, claims: []const Claim) bool {
    comptime assert(@sizeOf(Claim) == 64);
    if (claims.len < 2) return true;
    for (claims[0 .. claims.len - 1], claims[1..]) |*a, *b| {
        if (claim_order(Claim, a, b) != .lt) return false;
    }
    return true;
}

/// One scheme's region of the coverage table. Upstream: `Region`.
pub fn Region(comptime Claim: type) type {
    comptime assert(@sizeOf(Claim) == 64);
    return struct {
        /// The declared claims, strictly sorted, in the caller's storage.
        signers: []Claim,
        dups: []Claim,
        /// The slot of each raw signature, in the order of the raw claims.
        raw: []u32,
        /// Per child, the slots of its claims: child `i`'s are
        /// `children[children_starts[i]..children_starts[i + 1]]`.
        children: []u32,
        children_starts: [max_recursions + 1]u32,
        children_count: u32,

        pub fn child_slots(region: *const @This(), index: u32) []const u32 {
            assert(index < region.children_count);
            const start = region.children_starts[index];
            const end = region.children_starts[index + 1];
            assert(start <= end);
            return region.children[start..end];
        }
    };
}

/// Every write the walk makes: the raw signatures and the children's claims.
fn writes_count(comptime Claim: type, input: *const Input(Claim)) u64 {
    var result: u64 = input.raw.len;
    for (input.children) |list| result += list.len;
    assert(result >= input.raw.len);
    assert(input.children.len <= max_recursions);
    return result;
}

/// Declares the union of the raw claims and the children's, or exactly `declare`, which they must
/// cover. The declared claims go to `signers_storage`, the rest on the arena. Upstream:
/// `Region::plan`.
pub fn plan(comptime Claim: type, target: *Region(Claim), input: *const Input(Claim)) ?Refusal {
    const writes = writes_count(Claim, input);
    if (writes > claims_max) return .too_many_claims;
    if (input.declare) |declare| {
        if (declare.len > claims_max) return .too_many_claims;
    }
    assert(input.signers_storage.len >= writes);
    var signers = input.signers_storage[0..@intCast(writes)];
    @memcpy(signers[0..input.raw.len], input.raw);
    var count: u64 = input.raw.len;
    for (input.children) |list| {
        @memcpy(signers[@intCast(count)..][0..list.len], list);
        count += list.len;
    }
    signers = sort_unique(Claim, signers);
    if (input.declare) |declare| {
        signers = declared(Claim, signers, declare, input.arena) orelse return .uncovered;
    }
    target.signers = signers;
    walk(Claim, target, input);
    assert(target.signers.len + target.dups.len == writes);
    return null;
}

fn walk(comptime Claim: type, region: *Region(Claim), input: *const Input(Claim)) void {
    const arena = input.arena;
    const claimed = arena.push(bool, region.signers.len);
    @memset(claimed, false);
    const writes = writes_count(Claim, input);
    const dups = arena.push(Claim, writes);
    var slots: Slots(Claim) = .{
        .signers = region.signers,
        .claimed = claimed,
        .dups = dups,
        .dups_count = 0,
    };
    region.raw = arena.push(u32, input.raw.len);
    for (region.raw, input.raw) |*slot, *claim| slot.* = slots.take(claim);
    region.children = arena.push(u32, writes - input.raw.len);
    region.children_count = @intCast(input.children.len);
    var count: u32 = 0;
    for (input.children, 0..) |list, index| {
        region.children_starts[index] = count;
        for (list) |*claim| {
            region.children[count] = slots.take(claim);
            count += 1;
        }
    }
    region.children_starts[input.children.len] = count;
    region.dups = dups[0..slots.dups_count];
    assert(count == region.children.len);
    assert(slots.dups_count <= writes);
}

/// What a region is planned from.
pub fn Input(comptime Claim: type) type {
    comptime assert(@sizeOf(Claim) == 64);
    return struct {
        /// The raw signatures' claims, strictly sorted.
        raw: []const Claim,
        children: []const []const Claim,
        declare: ?[]const Claim,
        /// Where the declared claims go: room for every write.
        signers_storage: []Claim,
        arena: *Arena,
    };
}

/// The claims sorted, each once, in the front of `claims`.
fn sort_unique(comptime Claim: type, claims: []Claim) []Claim {
    std.mem.sortUnstable(Claim, claims, {}, claim_less(Claim));
    if (claims.len == 0) return claims;
    var count: u64 = 1;
    for (claims[1..]) |claim| {
        if (claim_order(Claim, &claim, &claims[@intCast(count - 1)]) == .eq) continue;
        claims[@intCast(count)] = claim;
        count += 1;
    }
    assert(count <= claims.len);
    assert(strictly_sorted(Claim, claims[0..@intCast(count)]));
    return claims[0..@intCast(count)];
}

/// The signers `declare` names, in the front of `signers`, or null if it names a claim that is
/// not one of them. Upstream: the `retain` over a set of the declared claims.
fn declared(
    comptime Claim: type,
    signers: []Claim,
    declare: []const Claim,
    arena: *Arena,
) ?[]Claim {
    const wanted = sort_unique(Claim, copy: {
        const copy = arena.push(Claim, declare.len);
        @memcpy(copy, declare);
        break :copy copy;
    });
    var kept: u64 = 0;
    var next: u64 = 0;
    for (signers) |claim| {
        if (next == wanted.len) break;
        const order = claim_order(Claim, &claim, &wanted[@intCast(next)]);
        if (order == .gt) return null;
        if (order == .lt) continue;
        signers[@intCast(kept)] = claim;
        kept += 1;
        next += 1;
    }
    if (next != wanted.len) return null;
    assert(kept == wanted.len);
    assert(wanted.len <= declare.len);
    return signers[0..@intCast(kept)];
}

/// The slots a walk hands out.
fn Slots(comptime Claim: type) type {
    comptime assert(@sizeOf(Claim) == 64);
    return struct {
        signers: []const Claim,
        claimed: []bool,
        dups: []Claim,
        dups_count: u32,

        /// A claim takes its declared slot once; later or undeclared occurrences take fresh slots
        /// outside the hashed prefix. Upstream: `take_slot`.
        fn take(slots: *@This(), claim: *const Claim) u32 {
            if (find(Claim, slots.signers, claim)) |position| {
                if (!slots.claimed[position]) {
                    slots.claimed[position] = true;
                    return position;
                }
            }
            assert(slots.dups_count < slots.dups.len);
            slots.dups[slots.dups_count] = claim.*;
            slots.dups_count += 1;
            const slot = slots.signers.len + slots.dups_count - 1;
            assert(slot >= slots.signers.len);
            return @intCast(slot);
        }
    };
}

/// Where `claim` is in the strictly sorted `claims`, by bisection. Upstream: `binary_search`.
fn find(comptime Claim: type, claims: []const Claim, claim: *const Claim) ?u32 {
    assert(claims.len <= claims_max);
    var low: u64 = 0;
    var high: u64 = claims.len;
    // Each step halves the range.
    for (0..64) |_| {
        if (low >= high) return null;
        const middle = low + (high - low) / 2;
        switch (claim_order(Claim, &claims[@intCast(middle)], claim)) {
            .eq => return @intCast(middle),
            .lt => low = middle + 1,
            .gt => high = middle,
        }
    }
    unreachable;
}

const testing = std.testing;
const TestClaim = aggregation.LeanXmssClaim;

fn test_claim(tag: u8) TestClaim {
    var bytes: [64]u8 = @splat(0);
    bytes[0] = tag;
    bytes[63] = tag ^ 0x5a;
    assert(bytes[63] != bytes[0]);
    return std.mem.bytesToValue(TestClaim, &bytes);
}

test "aggregation: the coverage walk hits every slot once, duplicates past the declared ones" {
    var arena: Arena = undefined;
    try arena.init(.{ .bytes = 1 << 20 });
    defer arena.deinit();
    defer arena.release(.{ .used = 0 });
    const raw = [_]TestClaim{ test_claim(1), test_claim(4) };
    const left = [_]TestClaim{ test_claim(2), test_claim(4) };
    const right = [_]TestClaim{ test_claim(9), test_claim(1), test_claim(2) };
    var storage: [8]TestClaim = undefined;
    var region: Region(TestClaim) = undefined;
    const input: Input(TestClaim) = .{
        .raw = &raw,
        .children = &.{ &left, &right },
        .declare = null,
        .signers_storage = &storage,
        .arena = &arena,
    };
    try testing.expectEqual(null, plan(TestClaim, &region, &input));
    try testing.expectEqual(4, region.signers.len);
    try testing.expectEqualSlices(u32, &.{ 0, 2 }, region.raw);
    try testing.expectEqualSlices(u32, &.{ 1, 4 }, region.child_slots(0));
    try testing.expectEqualSlices(u32, &.{ 3, 5, 6 }, region.child_slots(1));
    try testing.expectEqual(3, region.dups.len);

    // Declaring one claim leaves every other write a duplicate, and a claim nobody signed has
    // no plan.
    var narrowed = input;
    narrowed.declare = &.{test_claim(2)};
    try testing.expectEqual(null, plan(TestClaim, &region, &narrowed));
    try testing.expectEqual(1, region.signers.len);
    try testing.expectEqualSlices(u32, &.{ 1, 2 }, region.raw);
    try testing.expectEqualSlices(u32, &.{ 0, 3 }, region.child_slots(0));
    narrowed.declare = &.{ test_claim(2), test_claim(3) };
    try testing.expectEqual(Refusal.uncovered, plan(TestClaim, &region, &narrowed).?);
}
