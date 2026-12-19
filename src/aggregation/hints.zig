//! The hint streams of a node's run: each a name and its entries, in the order the guest pops
//! them, the streams in the order a name first appears.
//!
//! A node's hints are written entry by entry in the order upstream pushes them, which interleaves
//! the streams, while the prover reads each stream's values in one piece. So `Hints` logs the
//! entries as they come, and `finish` lays each stream out whole.
//!
//! Upstream: `Hints` of `crates/aggregation/src/hints.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const isa = @import("../isa/isa.zig");
const assert = stdx.assert;
const E = field.E;

/// Every stream a node's run reads, by the name the guest's `hint_witness` calls give it.
pub const Name = enum(u8) {
    meta,
    fiat_shamir_iv,
    signers_split,
    claims,
    dup_claims,
    raw_index,
    lx_claim,
    lx_rand,
    lx_stream_edge,
    lx_index,
    lx_windows,
    lx_digits,
    wots_chain,
    lx_stream,
    lx_sibs,
    lx_q,
    sp_raw_index,
    sp_claim,
    sp_rand,
    sp_junk,
    sp_edges,
    sp_index,
    sp_index_windows,
    sp_fors_windows,
    sp_roots,
    sp_fors,
    sp_fors_sibs,
    sp_fors_q,
    sp_sibs,
    sp_ctr,
    sp_stream,
    sp_digits,
    sp_top_q,
    child_meta,
    child_mono,
    child_claim_gap,
    child_claim_index,
    child_defer,
    child_da,
    stream,
    zc_tau_max,
    table_logs,
    col_group_order,
    block_group_order,
    merkle_slots,
    merkle_leaf_rows,
    merkle_children,
    merkle_caps,
    merkle_cap_active,
    leaf_defer,
    bc_sumcheck_msgs,
    bc_star_hint,
    da_challenge,
    da_n_blobs,
    da_symbols,
    da_pick,
};

pub const names_count = @typeInfo(Name).@"enum".field_names.len;

comptime {
    assert(names_count == 56);
    assert(names_count <= std.math.maxInt(u8));
}

/// How much a node's hints hold at most: what sizes their log and their streams.
pub const Bound = struct {
    entries: u64,
    values: u64,

    pub fn add(bound: *Bound, more: Bound) void {
        bound.entries += more.entries;
        bound.values += more.values;
        assert(bound.entries <= std.math.maxInt(u32));
        assert(bound.values <= std.math.maxInt(u32));
    }
};

/// The log of a node's hints: every entry in the order it was pushed, with its stream, in memory
/// the caller owns. Upstream: `Hints`, which appends to each stream in place.
pub const Hints = struct {
    values: []E,
    values_count: u64,
    /// Entry `i` is `values[entry_ends[i - 1]..entry_ends[i]]`, the first from zero.
    entry_names: []Name,
    entry_ends: []u64,
    entries_count: u64,
    /// The streams in the order their names first appear.
    order: [names_count]Name,
    order_count: u32,
    seen: [names_count]bool,

    pub fn init(target: *Hints, storage: struct { values: []E, names: []Name, ends: []u64 }) void {
        assert(storage.names.len == storage.ends.len);
        assert(storage.values.len <= std.math.maxInt(u32));
        target.* = .{
            .values = storage.values,
            .values_count = 0,
            .entry_names = storage.names,
            .entry_ends = storage.ends,
            .entries_count = 0,
            .order = undefined,
            .order_count = 0,
            .seen = @splat(false),
        };
    }

    /// A new entry of `length` values in stream `name`, for the caller to fill. Upstream: `push`.
    pub fn reserve(hints: *Hints, name: Name, length: u64) []E {
        // The log is sized from a bound on the node's hints: running out is a programmer error.
        assert(hints.entries_count < hints.entry_names.len);
        assert(length <= hints.values.len - hints.values_count);
        const index = @backingInt(name);
        if (!hints.seen[index]) {
            hints.seen[index] = true;
            hints.order[hints.order_count] = name;
            hints.order_count += 1;
        }
        const start = hints.values_count;
        hints.values_count += length;
        hints.entry_names[@intCast(hints.entries_count)] = name;
        hints.entry_ends[@intCast(hints.entries_count)] = hints.values_count;
        hints.entries_count += 1;
        return hints.values[@intCast(start)..@intCast(hints.values_count)];
    }

    pub fn push(hints: *Hints, name: Name, entry: []const E) void {
        const slot = hints.reserve(name, entry.len);
        @memcpy(slot, entry);
        assert(slot.len == entry.len);
        assert(hints.entries_count <= hints.entry_names.len);
    }

    pub fn push_one(hints: *Hints, name: Name, value: E) void {
        const slot = hints.reserve(name, 1);
        slot[0] = value;
        assert(slot.len == 1);
        assert(hints.entries_count <= hints.entry_names.len);
    }

    fn entry_start(hints: *const Hints, entry: u64) u64 {
        assert(entry < hints.entries_count);
        const result = if (entry == 0) 0 else hints.entry_ends[@intCast(entry - 1)];
        assert(result <= hints.entry_ends[@intCast(entry)]);
        return result;
    }

    /// Each stream laid out whole, in `storage`, which holds as many values and entries as the
    /// log: the streams the prover takes. Upstream: `witness`.
    pub fn finish(hints: *const Hints, storage: *const Streams) []isa.Stream {
        assert(storage.values.len >= hints.values_count);
        assert(storage.entry_ends.len >= hints.entries_count);
        var values_starts: [names_count]u64 = @splat(0);
        var entries_starts: [names_count]u64 = @splat(0);
        hints.stream_starts(.{ .values = &values_starts, .entries = &entries_starts });
        var values_next = values_starts;
        var entries_next = entries_starts;
        for (0..@intCast(hints.entries_count)) |entry| {
            const index = @backingInt(hints.entry_names[entry]);
            const start = hints.entry_start(entry);
            const end = hints.entry_ends[entry];
            const target = storage.values[@intCast(values_next[index])..][0..@intCast(end - start)];
            @memcpy(target, hints.values[@intCast(start)..@intCast(end)]);
            values_next[index] += end - start;
            const stream_values = values_next[index] - values_starts[index];
            storage.entry_ends[@intCast(entries_next[index])] = @intCast(stream_values);
            entries_next[index] += 1;
        }
        const order = hints.order[0..hints.order_count];
        for (order, storage.streams[0..hints.order_count]) |name, *stream| {
            const index = @backingInt(name);
            const entries_start: usize = @intCast(entries_starts[index]);
            const values_start: usize = @intCast(values_starts[index]);
            stream.* = .{
                .name = @tagName(name),
                .entry_ends = storage.entry_ends[entries_start..@intCast(entries_next[index])],
                .values = storage.values[values_start..@intCast(values_next[index])],
            };
        }
        return storage.streams[0..hints.order_count];
    }

    /// Where each stream starts in the laid-out values and entries, in the order of `order`.
    fn stream_starts(hints: *const Hints, starts: struct {
        values: *[names_count]u64,
        entries: *[names_count]u64,
    }) void {
        var values_count: [names_count]u64 = @splat(0);
        var entries_count: [names_count]u64 = @splat(0);
        for (0..@intCast(hints.entries_count)) |entry| {
            const index = @backingInt(hints.entry_names[entry]);
            values_count[index] += hints.entry_ends[entry] - hints.entry_start(entry);
            entries_count[index] += 1;
        }
        var values_total: u64 = 0;
        var entries_total: u64 = 0;
        for (hints.order[0..hints.order_count]) |name| {
            const index = @backingInt(name);
            starts.values[index] = values_total;
            starts.entries[index] = entries_total;
            values_total += values_count[index];
            entries_total += entries_count[index];
        }
        assert(values_total == hints.values_count);
        assert(entries_total == hints.entries_count);
    }
};

/// Where `finish` lays the streams out.
pub const Streams = struct {
    streams: *[names_count]isa.Stream,
    values: []E,
    entry_ends: []u32,
};

/// Entry `index` of stream `name` of laid-out streams, for a test to forge: the memory is the
/// caller's. Upstream: `entry_mut`.
pub fn entry_mut(streams: []const isa.Stream, name: Name, index: u32) ?[]E {
    for (streams) |*stream| {
        if (!std.mem.eql(u8, stream.name, @tagName(name))) continue;
        if (index >= stream.entry_ends.len) return null;
        const values = stream.entry(index);
        assert(values.len <= stream.values.len);
        return @constCast(values);
    }
    return null;
}

test "aggregation: hints lay each stream out whole, in the order its name first appears" {
    var values: [16]E = undefined;
    var names: [8]Name = undefined;
    var ends: [8]u64 = undefined;
    var hints: Hints = undefined;
    hints.init(.{ .values = &values, .names = &names, .ends = &ends });
    const one: E = .{ .c0 = 1, .c1 = 0, .c2 = 0 };
    const two: E = .{ .c0 = 2, .c1 = 0, .c2 = 0 };
    hints.push(.claims, &.{ one, two });
    hints.push_one(.meta, two);
    hints.push(.claims, &.{one});
    hints.push(.claims, &.{});
    var streams: [names_count]isa.Stream = undefined;
    var out_values: [16]E = undefined;
    var out_ends: [8]u32 = undefined;
    const laid = hints.finish(&.{
        .streams = &streams,
        .values = &out_values,
        .entry_ends = &out_ends,
    });
    try std.testing.expectEqual(2, laid.len);
    try std.testing.expectEqualStrings("claims", laid[0].name);
    try std.testing.expectEqualSlices(u32, &.{ 2, 3, 3 }, laid[0].entry_ends);
    try std.testing.expect(laid[0].entry(1)[0].equal(one));
    try std.testing.expectEqualStrings("meta", laid[1].name);
    try std.testing.expect(laid[1].entry(0)[0].equal(two));
    const forged = entry_mut(laid, .claims, 0).?;
    forged[1] = one;
    try std.testing.expect(laid[0].entry(0)[1].equal(one));
    try std.testing.expect(entry_mut(laid, .lx_digits, 0) == null);
}
