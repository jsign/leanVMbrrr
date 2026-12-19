//! `KECCAK` on memory words, shared by the executor and the witness builder: the cells a row
//! reads, the state they give, and the cells it writes.
//!
//! Upstream: `crates/isa/src/keccak.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const keccak = @import("../keccak.zig");
const verifier_keccak = @import("../verifier/keccak_gkr.zig");
const verifier_layout = @import("../verifier/layout.zig");
const isa = @import("isa.zig");
const assert = stdx.assert;
const Op = isa.Op;
const KeccakFlags = isa.KeccakFlags;

const state_lanes = keccak.state_lanes;
const value_at = verifier_keccak.value_at;
const value_bytes = verifier_keccak.value_bytes;
const rate_cells = verifier_layout.keccak_reads;
const state_cells = verifier_layout.keccak_state_cells;
const read_cells = verifier_layout.keccak_read_cells;

/// A `KECCAK` cell as its two low limbs, low first: its top limb is zero. Upstream: `Limbs`.
pub const Limbs = [2]u64;

/// Operand index and step past it for one read cell.
pub const CellRef = struct { operand: u32, step: u32 };

/// Per cell a `KECCAK` reads: the nine message cells, the four capacity cells, then the two value
/// slots' four cells. Upstream: `CELLS`.
const cells = [read_cells]CellRef{
    .{ .operand = 0, .step = 0 }, .{ .operand = 1, .step = 0 },
    .{ .operand = 2, .step = 0 }, .{ .operand = 3, .step = 0 },
    .{ .operand = 4, .step = 0 }, .{ .operand = 4, .step = 1 },
    .{ .operand = 4, .step = 2 }, .{ .operand = 4, .step = 3 },
    .{ .operand = 5, .step = 0 }, .{ .operand = 6, .step = 0 },
    .{ .operand = 6, .step = 1 }, .{ .operand = 6, .step = 2 },
    .{ .operand = 6, .step = 3 }, .{ .operand = 8, .step = 0 },
    .{ .operand = 8, .step = 1 }, .{ .operand = 9, .step = 0 },
    .{ .operand = 9, .step = 1 },
};

/// The offset operand of the output run, an index into `KeccakOp.offsets`.
/// Upstream: `KECCAK_OPERAND_OUT`.
pub const keccak_operand_out: u32 = 7;

/// Read `c`'s operand index and step past it. Upstream: `keccak_cell`.
pub fn keccak_cell(c: u32) CellRef {
    assert(c < read_cells);
    const result = cells[c];
    assert(result.operand < 10);
    return result;
}

/// A `KECCAK` instruction: its ten offsets (the four `m`, `tail`, `b8`, `cap`, `out`, the two `x`)
/// in bytecode slot order, and its flags. Upstream: `KeccakOp`.
pub const KeccakOp = struct {
    offsets: [10]u32,
    flags: KeccakFlags,

    pub fn from_op(op: *const Op) KeccakOp {
        assert(std.meta.activeTag(op.*) == .keccak);
        const k = op.keccak;
        assert(k.flags.word() != null);
        return .{
            .offsets = .{
                k.m[0], k.m[1], k.m[2], k.m[3],
                k.tail, k.b8,   k.cap,  k.out,
                k.x[0], k.x[1],
            },
            .flags = k.flags,
        };
    }

    /// Read `c` of a row at frame `fp` is cell `fp + offset + step`. Upstream: `cell_parts`.
    pub fn cell_parts(op: *const KeccakOp, c: u32) struct { offset: u32, step: u32 } {
        assert(c < read_cells);
        const ref = keccak_cell(c);
        assert(ref.operand < op.offsets.len);
        return .{ .offset = op.offsets[ref.operand], .step = ref.step };
    }

    pub fn out(op: *const KeccakOp) u32 {
        assert(keccak_operand_out < op.offsets.len);
        return op.offsets[keccak_operand_out];
    }
};

/// The lanes a state's thirteen cells hold, its rate in a layout (`keccak_cell_lanes`).
/// Upstream: `state_of_cells`.
pub fn state_of_cells(odd: bool, state_words: *const [state_cells]Limbs) [state_lanes]u64 {
    const layout = if (odd)
        comptime verifier_layout.keccak_cell_lanes(true)
    else
        comptime verifier_layout.keccak_cell_lanes(false);
    var state: [state_lanes]u64 = @splat(0);
    for (layout, state_words) |lanes, word| {
        if (lanes.low) |l| state[l] = word[0];
        if (lanes.high) |h| state[h] = word[1];
    }
    assert(state_words.len == state_cells);
    assert(layout.len == state_cells);
    return state;
}

/// The thirteen cells a state takes in memory, its rate in a layout, a limb with no lane zero.
/// Upstream: `cells_of_state`.
pub fn cells_of_state(odd: bool, lanes: *const [state_lanes]u64) [state_cells]Limbs {
    const layout = if (odd)
        comptime verifier_layout.keccak_cell_lanes(true)
    else
        comptime verifier_layout.keccak_cell_lanes(false);
    var result: [state_cells]Limbs = undefined;
    for (&result, layout) |*cell, spec| {
        cell.* = .{
            if (spec.low) |l| lanes[l] else 0,
            if (spec.high) |h| lanes[h] else 0,
        };
    }
    assert(result.len == state_cells);
    assert(lanes.len == state_lanes);
    return result;
}

/// Result of `keccak_input`: either the state to permute and the unused rate limb `fill`, or
/// the read cell index `bad_read` that holds forbidden nonzero bits.
pub const InputResult = union(enum) {
    ok: struct { state: [state_lanes]u64, fill: u64 },
    bad_read: u32,
};

/// The state a `KECCAK` of flags `flags` permutes and `fill`, the read limb holding no lane,
/// from the words it reads in `KeccakOp.cell_parts` order. Upstream: `keccak_input`.
pub fn keccak_input(flags: KeccakFlags, reads: *const [read_cells]Limbs) InputResult {
    assert(flags.word() != null);
    assert(reads.len == read_cells);
    const fill = if (flags.in_odd) reads[0][0] else reads[rate_cells - 1][1];
    const lanes = state_of_cells(flags.in_odd, reads[0..state_cells]);
    const slots = reads[state_cells..];
    if (!flags.val) {
        for (slots, 0..) |slot_word, k| {
            if (slot_word[0] != 0 or slot_word[1] != 0) {
                return .{ .bad_read = state_cells + @as(u32, @intCast(k)) };
            }
        }
        return .{ .ok = .{ .state = lanes, .fill = fill } };
    }
    var input: [8 * state_lanes]u8 = undefined;
    for (lanes, 0..) |word, l| std.mem.writeInt(u64, input[8 * l ..][0..8], word, .little);
    // `val` is on even rows, where message cell `c` holds input bytes `16 c .. 16 c + 16`.
    for (value_at[0]..value_at[1] + value_bytes) |b| {
        if (input[b] != 0) return .{ .bad_read = @intCast(b / 16) };
    }
    for (0..2) |s| {
        var bytes: [32]u8 = undefined;
        for (0..2) |cell| {
            const limbs = slots[2 * s + cell];
            std.mem.writeInt(u64, bytes[16 * cell ..][0..8], limbs[0], .little);
            std.mem.writeInt(u64, bytes[16 * cell + 8 ..][0..8], limbs[1], .little);
        }
        for (value_bytes..32) |b| {
            if (bytes[b] != 0) {
                return .{ .bad_read = state_cells + @as(u32, @intCast(2 * s + b / 16)) };
            }
        }
        @memcpy(input[value_at[s]..][0..value_bytes], bytes[0..value_bytes]);
    }
    var out: [state_lanes]u64 = undefined;
    for (&out, 0..) |*word, l| word.* = std.mem.readInt(u64, input[8 * l ..][0..8], .little);
    return .{ .ok = .{ .state = out, .fill = fill } };
}

/// Output of `place_value`: `count` cells (`2` or `3`) and `[fill_b, part_b, part_a, fill_a]`.
pub const PlacedWrite = struct {
    cells: [3]Limbs,
    count: u32,
    fills: [4]u64,
};

fn byte_range_mask(from: u32, to: u32) u64 {
    assert(from <= to);
    assert(to <= 8);
    var mask: u64 = 0;
    for (from..to) |j| mask |= @as(u64, 0xff) << @intCast(8 * j);
    return mask;
}

/// A placed write at byte `o` of the `placed_cells(o)` cells holding `prior`: the cells with the
/// output's first `value_bytes` bytes at byte `o`, their other bytes preserved, plus the fills
/// `[fill_b, part_b, part_a, fill_a]`. Upstream: `place_value`.
pub fn place_value(prior: []const Limbs, output: *const [state_lanes]u64, o: u32) PlacedWrite {
    const n = verifier_layout.placed_cells(o);
    assert(prior.len == n);
    assert(n <= 3);
    var bytes: [3 * 16]u8 = @splat(0);
    for (prior, 0..) |cell, c| {
        std.mem.writeInt(u64, bytes[16 * c ..][0..8], cell[0], .little);
        std.mem.writeInt(u64, bytes[16 * c + 8 ..][0..8], cell[1], .little);
    }
    const end = o + value_bytes;
    var fills: [4]u64 = @splat(0);
    for (0..2 * n) |k| {
        const from: u32 = @intCast(8 * k);
        const to = from + 8;
        const own = std.mem.readInt(u64, bytes[8 * k ..][0..8], .little);
        if (to <= o) {
            fills[0] = own;
        } else if (from >= end) {
            fills[3] = own;
        } else if (from < o) {
            fills[1] = own & byte_range_mask(0, o - from);
        } else if (to > end) {
            fills[2] = own & byte_range_mask(end - from, 8);
        }
    }
    var value: [24]u8 = undefined;
    for (0..3) |l| std.mem.writeInt(u64, value[8 * l ..][0..8], output[l], .little);
    @memcpy(bytes[o..end], value[0..value_bytes]);
    var result_cells: [3]Limbs = @splat(.{ 0, 0 });
    for (0..n) |c| {
        result_cells[c] = .{
            std.mem.readInt(u64, bytes[16 * c ..][0..8], .little),
            std.mem.readInt(u64, bytes[16 * c + 8 ..][0..8], .little),
        };
    }
    return .{ .cells = result_cells, .count = n, .fills = fills };
}
