//! The program a proof is about, prepared once so that verifying many proofs of it hashes its
//! bytecode once.
//!
//! Upstream: `crates/verifier/src/bytecode.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const layout = @import("layout.zig");
const multilinear = @import("multilinear.zig");
const verifier = @import("verifier.zig");
const assert = stdx.assert;
const E = field.E;
const K = field.K;
const Digest = keccak.Digest;
const Error = verifier.Error;

const bus_bits = constants.bus_bits;

/// How many low coordinates one block of `Bytecode.evaluate` spans: their eq table stays in
/// cache. Upstream: BLOCK_LOG.
pub const block_log = 14;
pub const block_words = 1 << block_log;

comptime {
    // A position within a block is a `u16`, and so is how many positions hold one value.
    assert(block_log <= @bitSizeOf(u16));
    assert(block_words <= std.math.maxInt(u16) + 1);
    assert(@alignOf(K) == 8);
}

/// The stacked bytecode multilinear, prepared to be evaluated, and the Fiat-Shamir IV it gives
/// every transcript.
///
/// The multilinear is fixed while the points vary, so its values on the hypercube are grouped
/// once: they are cut into blocks of `block_words` consecutive ones, a block's index being the
/// high coordinates and a position within it the low ones. For each block, every distinct nonzero
/// value, with the positions where it occurs. Zeros are left out.
///
/// The groups live in storage the caller owns, sized by `storage_size`.
pub const Bytecode = struct {
    length: u64,
    /// The Fiat-Shamir IV every transcript of this program starts from.
    fiat_shamir_iv: Digest,
    /// How many groups each block has.
    block_groups: []const u32,
    /// Each group's value, and how many positions hold it. Block after block, and within a
    /// block the fewest positions first.
    group_words: []const K,
    group_counts: []const u16,
    /// Each group's positions within its block, group after group.
    positions: []const u16,

    /// The scratch of `evaluate`: the eq tables of the low coordinates, which weigh the values
    /// of a block, and of the high ones, which weigh the blocks.
    pub const Scratch = struct { low_weights: []E, high_weights: []E };

    /// The bytes of storage a stacked bytecode of `words_count` words takes: at most a group
    /// and a position per word, a group count per block, and the scratch that sorts a block.
    pub fn storage_size(words_count: u64) u64 {
        assert(words_count <= @as(u64, 1) << (constants.bytecode_log_max + bus_bits));
        const blocks = stdx.div_ceil(words_count, block_words);
        const sorted: u64 = @min(words_count, block_words);
        const groups = words_count * (@sizeOf(K) + @sizeOf(u16) + @sizeOf(u16));
        const result = groups + blocks * @sizeOf(u32) + sorted * @sizeOf(SortEntry);
        assert(result >= words_count * @sizeOf(K));
        return result;
    }

    /// From the multilinear's values on the hypercube, LSB-first: the stacked bytecode table.
    /// Rejects a bytecode that is not the encoding of a program, and one that `storage` is too
    /// small for.
    /// Upstream: `Bytecode::new`.
    pub fn init(
        target: *Bytecode,
        storage: []align(8) u8,
        stacked_bytecode: []const u64,
    ) Error!void {
        const words_count: u64 = stacked_bytecode.len;
        if (words_count > @as(u64, 1) << (constants.bytecode_log_max + bus_bits)) {
            return error.BytecodeShape;
        }
        if (storage.len < storage_size(words_count)) return error.LimitExceeded;
        if (!is_valid_encoding_of_a_leanisa_program(stacked_bytecode)) return error.BytecodeShape;

        var hasher: keccak.Hasher = undefined;
        hasher.init();
        hasher.update(constants.tag);
        hasher.update(std.mem.sliceAsBytes(stacked_bytecode));

        // The widest alignment first: the group words, the sort's scratch, the group counts of
        // the blocks, then the two arrays of `u16`.
        const blocks = stdx.div_ceil(words_count, block_words);
        const sorted: u64 = @min(words_count, block_words);
        const words_end = words_count * @sizeOf(K);
        const sort_end = words_end + sorted * @sizeOf(SortEntry);
        const blocks_end = sort_end + blocks * @sizeOf(u32);
        const counts_end = blocks_end + words_count * @sizeOf(u16);
        const group_words = carve(K, storage, .{ .offset = 0, .count = words_count });
        const sort_entries = carve(SortEntry, storage, .{ .offset = words_end, .count = sorted });
        const block_groups = carve(u32, storage, .{ .offset = sort_end, .count = blocks });
        const group_counts = carve(u16, storage, .{ .offset = blocks_end, .count = words_count });
        const positions = carve(u16, storage, .{ .offset = counts_end, .count = words_count });

        var groups_count: u64 = 0;
        var positions_count: u64 = 0;
        for (block_groups, 0..) |*block_group_count, block| {
            const words = stacked_bytecode[block * block_words ..];
            const made = block_prepare(words[0..@min(words.len, block_words)], sort_entries, .{
                .group_words = group_words[@intCast(groups_count)..],
                .group_counts = group_counts[@intCast(groups_count)..],
                .positions = positions[@intCast(positions_count)..],
            });
            block_group_count.* = made.groups;
            groups_count += made.groups;
            positions_count += made.positions;
        }
        assert(groups_count <= positions_count);
        assert(positions_count <= words_count);
        target.* = .{
            .length = words_count,
            .fiat_shamir_iv = hasher.finalize(),
            .block_groups = block_groups,
            .group_words = group_words[0..@intCast(groups_count)],
            .group_counts = group_counts[0..@intCast(groups_count)],
            .positions = positions[0..@intCast(positions_count)],
        };
    }

    pub fn len(bytecode: *const Bytecode) u64 {
        assert(bytecode.length >= constants.bus_slots);
        assert(@popCount(bytecode.length) == 1);
        return bytecode.length;
    }

    /// The multilinear at an LSB-first `point`, equal to `multilinear_eval` of its values.
    ///
    /// The low coordinates' eq table weighs the values of a block, and the high coordinates'
    /// weighs the blocks. Within a block, the weights of a value's positions are summed before
    /// it multiplies them, once per distinct value.
    pub fn evaluate(bytecode: *const Bytecode, point: []const E, scratch: Scratch) Error!E {
        if (point.len >= 64) return error.MultilinearSize;
        if (bytecode.length != @as(u64, 1) << @intCast(point.len)) return error.MultilinearSize;
        const low = point[0..@min(point.len, block_log)];
        const high = point[low.len..];
        assert(scratch.low_weights.len >= @as(u64, 1) << @intCast(low.len));
        assert(scratch.high_weights.len >= @as(u64, 1) << @intCast(high.len));
        const low_weights = scratch.low_weights[0 .. @as(u64, 1) << @intCast(low.len)];
        const high_weights = scratch.high_weights[0 .. @as(u64, 1) << @intCast(high.len)];
        multilinear.eq_kernel(low, low_weights);
        multilinear.eq_kernel(high, high_weights);
        assert(bytecode.block_groups.len == high_weights.len);

        var result = E.zero;
        var group: u64 = 0;
        var position: u64 = 0;
        for (bytecode.block_groups, high_weights) |groups, weight| {
            var block_value = E.zero;
            for (group..group + groups) |index| {
                const count = bytecode.group_counts[index];
                const at = bytecode.positions[position..][0..count];
                const word = bytecode.group_words[index];
                block_value = block_value.add(weights_sum(low_weights, at).multiply_k(word));
                position += count;
            }
            group += groups;
            result = result.add(weight.multiply(block_value));
        }
        assert(group == bytecode.group_words.len);
        assert(position == bytecode.positions.len);
        return result;
    }
};

/// A nonzero word of the block being prepared, and where it sits.
const SortEntry = struct { word: u64, position: u16, group_size: u16 };

comptime {
    assert(@sizeOf(SortEntry) == 16);
}

/// A view of `count` values of `T` in the storage, `offset` bytes in.
fn carve(
    comptime T: type,
    storage: []align(8) u8,
    range: struct { offset: u64, count: u64 },
) []T {
    assert(range.offset % @alignOf(T) == 0);
    assert(range.offset + range.count * @sizeOf(T) <= storage.len);
    const bytes = storage[@intCast(range.offset)..][0..@intCast(range.count * @sizeOf(T))];
    const result: []T = @alignCast(std.mem.bytesAsSlice(T, bytes));
    assert(result.len == range.count);
    return result;
}

/// The sum of the weights at a value's positions.
fn weights_sum(low_weights: []const E, at: []const u16) E {
    assert(at.len > 0);
    assert(at.len <= low_weights.len);
    var result = E.zero;
    for (at) |position| result = result.add(low_weights[position]);
    return result;
}

/// Groups one block: every distinct nonzero word with its positions, the fewest positions first
/// so that the sum over a value's positions runs one length many times over and its loop exit
/// is predicted. Returns how many groups and positions it wrote.
fn block_prepare(
    words: []const u64,
    sort_entries: []SortEntry,
    target: struct { group_words: []K, group_counts: []u16, positions: []u16 },
) struct { groups: u32, positions: u32 } {
    assert(words.len > 0);
    assert(words.len <= block_words);
    assert(sort_entries.len >= words.len);
    var count: u32 = 0;
    for (words, 0..) |word, position| {
        if (word == 0) continue;
        sort_entries[count] = .{ .word = word, .position = @intCast(position), .group_size = 0 };
        count += 1;
    }
    const entries = sort_entries[0..count];
    // By word, and the sort is stable, so a word's positions stay ascending.
    std.mem.sort(SortEntry, entries, {}, struct {
        fn less_than(_: void, a: SortEntry, b: SortEntry) bool {
            return a.word < b.word;
        }
    }.less_than);

    // Every entry learns the size of its group, then the groups are ordered by it. The sort is
    // stable again, so a group stays together, and groups of one size stay in word order.
    var start: u32 = 0;
    for (0..count) |index| {
        const last = index + 1 == count or entries[index + 1].word != entries[index].word;
        if (!last) continue;
        const size: u32 = @as(u32, @intCast(index)) + 1 - start;
        for (entries[start .. index + 1]) |*entry| entry.group_size = @intCast(size - 1);
        start = @intCast(index + 1);
    }
    std.mem.sort(SortEntry, entries, {}, struct {
        fn less_than(_: void, a: SortEntry, b: SortEntry) bool {
            return a.group_size < b.group_size;
        }
    }.less_than);

    var groups: u32 = 0;
    for (entries, 0..) |entry, index| {
        target.positions[index] = entry.position;
        if (index > 0 and entries[index - 1].word == entry.word) continue;
        target.group_words[groups] = .{ .word = entry.word };
        target.group_counts[groups] = entry.group_size + 1;
        groups += 1;
    }
    assert(groups <= count);
    return .{ .groups = groups, .positions = count };
}

fn is_valid_encoding_of_a_leanisa_program(stacked_bytecode: []const u64) bool {
    const n: u64 = stacked_bytecode.len >> bus_bits;
    if (@popCount(n) != 1) return false;
    if (stacked_bytecode.len != n << bus_bits) return false;
    if (n > 1 << constants.bytecode_log_max) return false;
    for (0..n) |pc| {
        if (!instruction_is_valid(stacked_bytecode, pc)) return false;
    }
    assert(stacked_bytecode.len >= constants.bus_slots);
    return true;
}

/// The bytecode slot of a `KECCAK`'s flag word: after the opcode and the ten offsets.
/// Upstream: KECCAK_BYTECODE_FLAG_SLOT.
pub const keccak_bytecode_flag_slot: u32 = 14;

/// A `KECCAK`'s flag operand, bit `k` its flag `k` (`g = x`): no bit from `keccak_flags` on;
/// exactly one write mode, the state, its first two cells or a placed write; the odd output
/// layout only for the state; the value slots read on an even row.
/// Upstream: `keccak_flags_are_valid`.
pub fn keccak_flags_are_valid(word: u64) bool {
    const in_odd = (word >> layout.keccak_flag_in_odd) & 1 == 1;
    const out_odd = (word >> layout.keccak_flag_out_odd) & 1 == 1;
    const val = (word >> layout.keccak_flag_val) & 1 == 1;
    const state = (word >> layout.keccak_flag_state) & 1 == 1;
    const two = (word >> layout.keccak_flag_two) & 1 == 1;
    const place_bits: u64 = word >> layout.keccak_flag_place;
    const modes: u32 = @popCount(place_bits) + @intFromBool(state) + @intFromBool(two);
    if (word >> layout.keccak_flags != 0) return false;
    if (modes != 1) return false;
    if (out_odd and !state) return false;
    if (val and in_odd) return false;
    assert(modes == 1);
    assert(word < @as(u64, 1) << layout.keccak_flags);
    return true;
}

/// Whether the slots of the instruction at `pc` are an instruction's: three zero slots, a
/// one-hot opcode, and operands of the opcode's shape.
fn instruction_is_valid(stacked_bytecode: []const u64, pc: u64) bool {
    const n: u64 = stacked_bytecode.len >> bus_bits;
    assert(pc < n);
    assert(stacked_bytecode.len == n << bus_bits);
    var slots: [constants.bus_slots]u64 = undefined;
    for (&slots, 0..) |*slot, s| slot.* = stacked_bytecode[s * n + pc];

    if (slots[0] != 0 or slots[1] != 0 or slots[2] != 0) return false;
    var opcode: ?u32 = null;
    for (0..layout.tables_count) |candidate| {
        if (opcode == null and slots[3] == @as(u64, 1) << @intCast(candidate)) {
            opcode = @intCast(candidate);
        }
    }
    const zero_from: u32 = switch (opcode orelse return false) {
        layout.op_deref => zero_from: {
            const flags = [2]u64{ slots[7], slots[8] };
            const none = flags[0] == 0 and flags[1] == 0;
            const first = flags[0] == 1 and flags[1] == 0;
            const second = flags[0] == 0 and flags[1] == 1;
            if (!(none or first or second)) return false;
            break :zero_from 9;
        },
        layout.op_keccak => zero_from: {
            if (!keccak_flags_are_valid(slots[keccak_bytecode_flag_slot])) return false;
            break :zero_from keccak_bytecode_flag_slot + 1;
        },
        layout.op_set => 8,
        else => 7,
    };
    for (slots[zero_from..]) |slot| {
        if (slot != 0) return false;
    }
    return true;
}

test "verifier: evaluate matches the fold" {
    // Programs of XORs with random operands: distinct words, a repeated one (the opcode), zero
    // slots, at the largest size zero blocks (slots 7 to 15), and points on both sides of the
    // block split.
    const gpa = std.testing.allocator;
    var state: u64 = 0x9E37_79B9_7F4A_7C15;
    const variables_max = block_log + 2;
    const stacked_bytecode = try gpa.alloc(u64, 1 << variables_max);
    defer gpa.free(stacked_bytecode);
    const storage = try gpa.alignedAlloc(u8, .@"8", Bytecode.storage_size(1 << variables_max));
    defer gpa.free(storage);
    const scratch = try gpa.alloc(E, 3 << variables_max);
    defer gpa.free(scratch);

    for ([_]u32{ bus_bits, bus_bits + 3, block_log, variables_max }) |variables| {
        const n = @as(u64, 1) << @intCast(variables - bus_bits);
        const words = stacked_bytecode[0 .. @as(u64, 1) << @intCast(variables)];
        @memset(words, 0);
        @memset(words[3 * n .. 4 * n], 1 << layout.op_xor);
        for (words[4 * n .. 7 * n]) |*word| word.* = xorshift(&state);
        var point: [variables_max]E = undefined;
        for (point[0..variables]) |*coordinate| {
            const c0 = xorshift(&state);
            const c1 = xorshift(&state);
            coordinate.* = .{ .c0 = c0, .c1 = c1, .c2 = xorshift(&state) };
        }

        var bytecode: Bytecode = undefined;
        try bytecode.init(storage, words);
        const value = try bytecode.evaluate(point[0..variables], .{
            .low_weights = scratch[0..block_words],
            .high_weights = scratch[block_words..][0..4],
        });
        const fold = try multilinear.multilinear_eval(K, .{
            .mle = @ptrCast(words),
            .point = point[0..variables],
            .scratch = scratch[1 << variables_max ..],
        });
        try std.testing.expect(value.equal(fold));
        const shorter = bytecode.evaluate(point[0 .. variables - 1], .{
            .low_weights = scratch[0..block_words],
            .high_weights = scratch[block_words..][0..4],
        });
        try std.testing.expectError(error.MultilinearSize, shorter);
    }
}

fn xorshift(state: *u64) u64 {
    assert(state.* != 0);
    state.* ^= state.* << 13;
    state.* ^= state.* >> 7;
    state.* ^= state.* << 17;
    assert(state.* != 0);
    return state.*;
}

test "verifier: a bytecode is the encoding of a program, or it is refused" {
    const gpa = std.testing.allocator;
    const storage = try gpa.alignedAlloc(u8, .@"8", Bytecode.storage_size(64));
    defer gpa.free(storage);
    var bytecode: Bytecode = undefined;

    // Two instructions, slot `s` of instruction `pc` at `2 s + pc`: a SET, and a KECCAK that
    // writes two cells.
    var words: [32]u64 = @splat(0);
    words[2 * 3 + 0] = 1 << layout.op_set;
    words[2 * 5 + 0] = 0xDEAD;
    words[2 * 3 + 1] = 1 << layout.op_keccak;
    words[2 * 11 + 1] = 77;
    words[2 * keccak_bytecode_flag_slot + 1] = 1 << layout.keccak_flag_two;
    try bytecode.init(storage, &words);
    try std.testing.expectEqual(32, bytecode.len());
    try std.testing.expectEqual(1, bytecode.block_groups.len);
    try std.testing.expectEqual(5, bytecode.positions.len);

    // The IV is the hash of the tag and the words.
    var preimage: [constants.tag.len + 32 * 8]u8 = undefined;
    @memcpy(preimage[0..constants.tag.len], constants.tag);
    @memcpy(preimage[constants.tag.len..], std.mem.sliceAsBytes(&words));
    try std.testing.expect(bytecode.fiat_shamir_iv.equal(&keccak.keccak256(&preimage)));

    const two: u64 = 1 << layout.keccak_flag_two;
    const refused = [_]struct { index: u32, value: u64 }{
        .{ .index = 2 * 0 + 0, .value = 1 }, // A slot below the opcode.
        .{ .index = 2 * 3 + 0, .value = 3 }, // An opcode that is not one-hot.
        .{ .index = 2 * 3 + 0, .value = 1 << 6 }, // An opcode past the last.
        .{ .index = 2 * 8 + 0, .value = 1 }, // An operand SET does not have.
        .{ .index = 2 * 14 + 1, .value = 0 }, // KECCAK with no write mode.
        .{ .index = 2 * 14 + 1, .value = two | (1 << layout.keccak_flag_state) },
        .{ .index = 2 * 14 + 1, .value = two | (1 << layout.keccak_flag_out_odd) },
        .{
            .index = 2 * 14 + 1,
            .value = two | (1 << layout.keccak_flag_val) | (1 << layout.keccak_flag_in_odd),
        },
        .{ .index = 2 * 15 + 1, .value = 1 }, // Nonzero slot past KECCAK flag word.
    };
    for (refused) |change| {
        var changed = words;
        changed[change.index] = change.value;
        try std.testing.expectError(error.BytecodeShape, bytecode.init(storage, &changed));
    }
    try std.testing.expectError(error.BytecodeShape, bytecode.init(storage, words[0..24]));
    try std.testing.expectError(error.BytecodeShape, bytecode.init(storage, words[0..0]));
    try std.testing.expectError(error.LimitExceeded, bytecode.init(storage[0..64], &words));
}
