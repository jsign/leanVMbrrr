//! Keccak, by GKR over its rounds: a claim on the permutation's output, `depth` layers down to
//! one opening of the committed states.
//!
//! The claim on the output weighs its bits. The VM's weighs its words (`output_words_of`): the
//! 25 lanes, the piece of its bytes 16 to 19, then the value windows a placed write writes.
//!
//! A claim is a weighted sum of the bits of one state per segment: the weight of bit `j` of
//! instance `i` of pack `y` in segment `m` is `eq(point, (y, m)) * weights[j] * mu[i]`. A pack
//! is sixteen consecutive steps.
//!
//! Upstream: `crates/verifier/src/keccak.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const layout = @import("layout.zig");
const multilinear = @import("multilinear.zig");
const transcript_file = @import("transcript.zig");
const verifier = @import("verifier.zig");
const assert = stdx.assert;
const E = field.E;
const K = field.K;
const Transcript = transcript_file.Transcript;
const sumcheck = transcript_file.sumcheck;
const Error = verifier.Error;

const state_lanes = keccak.state_lanes;
const rounds = keccak.rounds;
const k_bits = constants.k_bits;

/// The variables of an instance's index within its pack. Upstream: PACK_BITS.
pub const pack_bits = 4;
pub const pack = 1 << pack_bits;
pub const embed_bits = 24;
pub const product_bits = 2 * embed_bits - 1;
/// The state's bit positions: `j = z + 64 * (x + 5 * y)` is bit `z` of lane `x + 5 * y`.
pub const bits = 64 * state_lanes;
/// The variables of the cube a bit position embeds in, `z` low, then the lane.
pub const local_bits = 11;
/// The variables of a lane's index.
pub const lane_bits = 5;
/// The variables of a bit's index within its lane.
const z_bits = local_bits - lane_bits;

/// The lane holding the value's bytes 16 to 19, the piece: its low 32 bits. Upstream: PIECE_LANE.
const piece_lane: u32 = 2;
/// A value's bytes: the output's first 20, lanes 0 and 1 then the piece. Upstream: VALUE_BYTES.
pub const value_bytes: u32 = 20;
/// Bits of the piece, the value's bytes past its first two limbs. Upstream: PIECE_BITS.
const piece_bits: u32 = 8 * (value_bytes - 16);
/// Under `val`, value slot `x_s` gives input bytes `value_at[s]..value_at[s] + value_bytes`.
/// Upstream: VALUE_AT.
pub const value_at = [2]u32{ 42, 42 + value_bytes };

/// A word's run of bits: `len` bits of `slot` from bit `from`, placed at bit `to` of the word.
/// Upstream: `Window`.
pub const Window = struct {
    slot: u32,
    from: u32,
    len: u32,
    to: u32,
};

fn byte_windows(from: u32, to: u32, at: u32) [2]?Window {
    var out = [2]?Window{ null, null };
    var k: u32 = 0;
    var b: u32 = from;
    while (b < to) {
        const lane_end = (b / 8 + 1) * 8;
        const end = @min(lane_end, to);
        assert(k < 2);
        out[k] = .{
            .slot = b / 8,
            .from = 8 * (b % 8),
            .len = 8 * (end - b),
            .to = 8 * (at + b - from),
        };
        k += 1;
        b = end;
    }
    return out;
}

fn value_windows(s: i32) [2]?Window {
    const from: u32 = @intCast(@max(s, 0));
    const to: u32 = @intCast(@min(s + 8, @as(i32, value_bytes)));
    const at: u32 = @intCast(@as(i32, @intCast(from)) - s);
    return byte_windows(from, to, at);
}

/// Output words' value windows past the piece, by byte offset `s`. Upstream: WINDOW_OFFSETS.
pub const window_offsets = [10]i32{ -6, -4, -2, 2, 4, 6, 10, 12, 14, 18 };
/// Words a claim on the output weighs: 25 lanes, piece, then 10 value windows.
/// Upstream: OUTPUT_WORDS.
pub const output_words: u32 = state_lanes + 1 + window_offsets.len;

/// Output word of value window `s`: `W_0` is lane 0, `W_8` lane 1, `W_16` the piece.
/// Upstream: `window_word`.
pub fn window_word(s: i32) u32 {
    if (s == 0) return 0;
    if (s == 8) return 1;
    if (s == 16) return state_lanes;
    for (window_offsets, 0..) |offset, k| {
        if (offset == s) return state_lanes + 1 + @as(u32, @intCast(k));
    }
    unreachable;
}

fn WordWindows(comptime n: u32) type {
    return struct {
        windows: [n][2]Window,
        len: [n]u32,

        fn init_empty() @This() {
            return .{
                .windows = @splat(@splat(.{ .slot = 0, .from = 0, .len = 0, .to = 0 })),
                .len = @splat(0),
            };
        }

        fn push(self: *@This(), w: u32, win: Window) void {
            assert(self.len[w] < 2);
            self.windows[w][self.len[w]] = win;
            self.len[w] += 1;
        }

        fn push_all(self: *@This(), w: u32, wins: [2]?Window) void {
            for (wins) |maybe| {
                if (maybe) |win| self.push(w, win);
            }
        }

        fn get(self: *const @This(), w: u32) []const Window {
            assert(w < n);
            assert(self.len[w] <= 2);
            return self.windows[w][0..self.len[w]];
        }
    };
}

const output_windows_table: WordWindows(output_words) = blk: {
    @setEvalBranchQuota(100_000);
    var t = WordWindows(output_words).init_empty();
    for (0..output_words) |w_usize| {
        const w: u32 = @intCast(w_usize);
        if (w < state_lanes) {
            t.push(w, .{ .slot = w, .from = 0, .len = 64, .to = 0 });
        } else if (w == state_lanes) {
            t.push(w, .{ .slot = piece_lane, .from = 0, .len = piece_bits, .to = 0 });
        } else {
            t.push_all(w, value_windows(window_offsets[w - state_lanes - 1]));
        }
    }
    break :blk t;
};

/// Output word `w`'s windows over the output's lanes. Upstream: `output_word_windows`.
pub fn output_word_windows(w: u32) []const Window {
    assert(w < output_words);
    return output_windows_table.get(w);
}

/// Value of a word of windows over `slots`. Upstream: `word_of`.
pub fn word_of(windows: []const Window, slots: []const u64) u64 {
    assert(windows.len <= 2);
    var acc: u64 = 0;
    for (windows) |w| {
        assert(w.slot < slots.len);
        assert(w.len >= 1 and w.len <= 64);
        var part = slots[w.slot] >> @intCast(w.from);
        if (w.len < 64) part &= (@as(u64, 1) << @intCast(w.len)) - 1;
        acc ^= part << @intCast(w.to);
    }
    return acc;
}

/// A step's output words, as field words. Upstream: `output_words`.
pub fn output_words_of(output: *const [state_lanes]u64) [output_words]u64 {
    var out: [output_words]u64 = undefined;
    for (&out, 0..) |*word, w| {
        word.* = word_of(output_word_windows(@intCast(w)), output);
    }
    assert(out[0] == output[0]);
    assert(out[state_lanes] == (output[piece_lane] & 0xFFFF_FFFF));
    return out;
}

/// q_keccak's slots holding the KECCAK flag word `F` and placed write partial fills.
pub const flag_slot: u32 = layout.qkeccak_slots + layout.keccak_flag_col;
pub const part_b_slot: u32 = layout.qkeccak_slots + layout.keccak_part_b_col;
pub const part_a_slot: u32 = layout.qkeccak_slots + layout.keccak_part_a_col;

const ValueWordSpec = struct { from: u32, to: u32, at: u32 };
const value_word_specs = blk: {
    const x0 = value_at[0];
    const x1 = value_at[1];
    const end = x1 + value_bytes;
    break :blk [8]ValueWordSpec{
        .{ .from = x0, .to = (x0 / 8) * 8 + 8, .at = x0 % 8 },
        .{ .from = (end / 8) * 8, .to = end, .at = 0 },
        .{ .from = x0, .to = x0 + 8, .at = 0 },
        .{ .from = x0 + 8, .to = x0 + 16, .at = 0 },
        .{ .from = x0 + 16, .to = x1, .at = 0 },
        .{ .from = x1, .to = x1 + 8, .at = 0 },
        .{ .from = x1 + 8, .to = x1 + 16, .at = 0 },
        .{ .from = x1 + 16, .to = end, .at = 0 },
    };
};

/// `lo_(16 b)(part_b)` at `iw_part_lo + b - 1`, then `part_a`'s at `iw_part_lo + 2 + b`.
/// Upstream: IW_PART_LO.
pub const iw_part_lo: u32 = layout.keccak_flags + value_word_specs.len;
/// Input words: flags, value words, then `lo16/32/48` of `part_b` and `part_a`.
/// Upstream: INPUT_WORDS.
pub const input_words: u32 = iw_part_lo + 6;

/// Input word holding input bytes `[from, to)` from its byte `at`. Upstream: `value_word`.
pub fn value_word(from: u32, to: u32, at: u32) u32 {
    for (value_word_specs, 0..) |spec, k| {
        if (spec.from == from and spec.to == to and spec.at == at) {
            return layout.keccak_flags + @as(u32, @intCast(k));
        }
    }
    unreachable;
}

const input_windows_table: WordWindows(input_words) = blk: {
    @setEvalBranchQuota(100_000);
    var t = WordWindows(input_words).init_empty();
    for (0..input_words) |v_usize| {
        const v: u32 = @intCast(v_usize);
        if (v < layout.keccak_flags) {
            t.push(v, .{ .slot = flag_slot, .from = v, .len = 1, .to = 0 });
        } else if (v < iw_part_lo) {
            const spec = value_word_specs[v - layout.keccak_flags];
            t.push_all(v, byte_windows(spec.from, spec.to, spec.at));
        } else {
            const is_b = v < iw_part_lo + 3;
            const slot: u32 = if (is_b) part_b_slot else part_a_slot;
            const b: u32 = if (is_b) v - iw_part_lo + 1 else v - iw_part_lo - 2;
            t.push(v, .{ .slot = slot, .from = 0, .len = 16 * b, .to = 0 });
        }
    }
    break :blk t;
};

/// Input word `v`'s windows over q_keccak's slots. Upstream: `input_word_windows`.
pub fn input_word_windows(v: u32) []const Window {
    assert(v < input_words);
    return input_windows_table.get(v);
}

/// A row's input words, from its input lanes, flag word, `part_b`, and `part_a`.
/// Upstream: `input_words`.
pub fn input_words_of(
    lanes: *const [state_lanes]u64,
    flags: u64,
    part_b: u64,
    part_a: u64,
) [input_words]u64 {
    var slots: [layout.qkeccak_slots + layout.qkeccak_spare]u64 = @splat(0);
    @memcpy(slots[0..state_lanes], lanes);
    slots[flag_slot] = flags;
    slots[part_b_slot] = part_b;
    slots[part_a_slot] = part_a;
    var out: [input_words]u64 = undefined;
    for (&out, 0..) |*word, v| {
        word.* = word_of(input_word_windows(@intCast(v)), &slots);
    }
    assert(out[0] == (flags & 1));
    return out;
}

/// Bit weights of a claim combining output words by `words`. Upstream: `output_weights`.
pub fn output_weights(words: []const E, target: *[bits]E) void {
    assert(words.len <= output_words);
    target.* = @splat(E.zero);
    for (words, 0..) |weight, w| {
        for (output_word_windows(@intCast(w))) |win| {
            for (0..win.len) |z| {
                const bit = 64 * win.slot + win.from + @as(u32, @intCast(z));
                const scale: K = .{ .word = @as(u64, 1) << @intCast(win.to + z) };
                target[bit] = target[bit].add(weight.multiply_k(scale));
            }
        }
    }
    assert(target.len == bits);
}

const total_qkeccak_slots = layout.qkeccak_slots + layout.qkeccak_spare;

/// Weights per `(slot, bit)` of a claim combining input words by `rho`. Upstream: `input_weights`.
pub fn input_weights(rho: []const E, target: *[64 * total_qkeccak_slots]E) void {
    assert(rho.len <= input_words);
    target.* = @splat(E.zero);
    for (rho, 0..) |weight, v| {
        for (input_word_windows(@intCast(v))) |win| {
            for (0..win.len) |z| {
                const bit = 64 * win.slot + win.from + @as(u32, @intCast(z));
                const scale: K = .{ .word = @as(u64, 1) << @intCast(win.to + z) };
                target[bit] = target[bit].add(weight.multiply_k(scale));
            }
        }
    }
    assert(target.len == 64 * total_qkeccak_slots);
}

/// Weight a claim combining input words by `rho` puts on each slice at `slots`.
/// Upstream: `input_slice_weights`.
pub fn input_slice_weights(rho: []const E, slots: []const E, target: *[k_bits]E) void {
    assert(rho.len <= input_words);
    assert(slots.len >= total_qkeccak_slots or rho.len == 0);
    target.* = @splat(E.zero);
    for (rho, 0..) |weight, v| {
        for (input_word_windows(@intCast(v))) |win| {
            const scale = weight.multiply(slots[win.slot]);
            for (0..win.len) |z| {
                const bit = win.from + @as(u32, @intCast(z));
                const xpow: K = .{ .word = @as(u64, 1) << @intCast(win.to + z) };
                target[bit] = target[bit].add(scale.multiply_k(xpow));
            }
        }
    }
}

/// The most segments a batch has, at a depth of one round, and the variables of their index.
const segments_max = rounds;
const segment_bits_max = stdx.log2_ceil(segments_max);
/// The most variables a slot of q_keccak has: a lane of the state each segment starts from.
pub const slot_bits_max = stdx.log2_ceil(state_lanes * segments_max);
/// The most variables a claim's point has: a pack index, then a segment index.
const claim_point_max = constants.table_log_max - pack_bits + segment_bits_max;
/// The most variables an opening's point has: a step, then a slot.
pub const opening_point_max = constants.table_log_max + slot_bits_max;

comptime {
    assert(pack == 16);
    assert(product_bits == 47);
    assert(bits == 1600);
    assert(output_words == 36);
    assert(input_words == 27);
    assert(1 << lane_bits >= state_lanes);
    assert(1 << z_bits == k_bits);
    assert(1 << local_bits >= bits);
    assert(segment_bits_max == 5);
    assert(slot_bits_max == 10);
    assert(constants.keccak_steps_log_min >= pack_bits);
    assert(product_bits <= @bitSizeOf(u64));
}

/// Sixteen bits embed in a binary polynomial of degree at most 23, and a product of two
/// embeddings projects to the AND of what they embed.
pub const rmfe_embed = [pack]u32{
    0x40c50b, 0x7f79f2, 0x4b4e0a, 0x72740c, 0x5357da, 0x1d1c9e, 0x04be6e, 0x785246,
    0x097cdc, 0x109e7e, 0x1f1454, 0x213cfc, 0x4cfcc8, 0x775770, 0x187386, 0x818a16,
};
pub const rmfe_project = [pack]u64{
    0x1,            0x7fffffffffff, 0x274e9d3a74e9, 0x1d3a74e9d3a7,
    0x65cb972e5cb9, 0x5cb972e5cb97, 0x6690aec7cd21, 0x5d8f9a42bb1f,
    0x73485763e690, 0x3750967c6ea1, 0x12cf8dd4259f, 0x1ba84b3e3750,
    0x0ad0c9f715a1, 0x064fb8ad0c9f, 0x456864fb8ad0, 0x400000000000,
};

/// `x^61`, the first power of `x` of absolute trace one. Upstream: POINT_OFFSET.
pub const point_offset: E = .{ .c0 = 1 << 61, .c1 = 0, .c2 = 0 };
/// `1 / y = 1 + y^2`. Upstream: Y_INV.
pub const y_inv: E = .{ .c0 = 1, .c1 = 0, .c2 = 1 };

/// A layer's point `s = (t^2 + t + point_offset) / y` from its challenge `t`, generating `E`.
/// Upstream: `layer_point`.
pub fn layer_point(t: E) E {
    const s = t.square().add(t).add(point_offset).multiply(y_inv);
    assert(!s.equal(E.zero));
    assert(!s.equal(E.one));
    return s;
}

comptime {
    for (rmfe_embed) |embedding| assert(embedding >> embed_bits == 0);
    for (rmfe_project) |projection| assert(projection >> product_bits == 0);
    assert((E{ .c0 = 0, .c1 = 1, .c2 = 0 }).multiply(y_inv).equal(E.one));
}

/// A batch: `2^log_steps` permutations, a state committed every `depth` rounds.
pub const KeccakShape = struct {
    log_steps: u32,
    depth: u32,

    pub fn segments(shape: KeccakShape) u32 {
        assert(shape.depth > 0);
        assert(rounds % shape.depth == 0);
        return rounds / shape.depth;
    }

    fn pack_index_bits(shape: KeccakShape) u32 {
        assert(shape.log_steps >= pack_bits);
        assert(shape.log_steps <= constants.table_log_max);
        return shape.log_steps - pack_bits;
    }

    pub fn slot_bits(shape: KeccakShape) u32 {
        const result = stdx.log2_ceil(state_lanes * shape.segments());
        assert(result >= lane_bits);
        assert(result <= slot_bits_max);
        return result;
    }
};

/// Scalars read by the reduction of a batch of this shape.
pub fn stream_scalars(shape: KeccakShape) u32 {
    const sumcheck_scalars = transcript_file.sumcheck_scalars;
    const segment_bits = stdx.log2_ceil(shape.segments());
    assert(segment_bits <= segment_bits_max);
    const layer = product_bits +
        sumcheck_scalars(.{ .rounds = shape.pack_index_bits() + segment_bits, .count = 3 }) +
        sumcheck_scalars(.{ .rounds = local_bits, .count = 4 }) + 3;
    const opening_rounds = shape.log_steps + shape.slot_bits();
    const opening = sumcheck_scalars(.{ .rounds = opening_rounds, .count = 3 }) + k_bits;
    const result = 1 + shape.depth * layer + opening;
    assert(result > shape.depth * product_bits);
    return result;
}

const Claim = struct {
    value: E,
    mu: [pack]E,
    point: [claim_point_max]E,
    point_count: u32,
    weights: [bits]E,

    fn point_slice(claim: *const Claim) []const E {
        assert(claim.point_count <= claim_point_max);
        return claim.point[0..claim.point_count];
    }
};

/// What the reduction works in, and where it leaves its opening.
pub const Memory = struct {
    claims: [3]Claim,
    weights: [bits]E,
    slots: [1 << slot_bits_max]E,
    opening_point: [opening_point_max]E,
    slices: [k_bits]E,
};

/// The position `k` columns along from `j`, in the same row and slice.
pub fn along(j: u32, k: u32) u32 {
    assert(j < bits);
    assert(k < 5);
    const lane = j / 64;
    const z = j % 64;
    return 64 * ((lane % 5 + k) % 5 + 5 * (lane / 5)) + z;
}

const transpose_sources: [bits]u16 = blk: {
    @setEvalBranchQuota(100_000);
    var sources: [bits]u16 = undefined;
    for (0..state_lanes) |lane| {
        for (0..64) |z| {
            sources[64 * lane + z] = 64 * @as(u16, keccak.pi_lanes[lane]) +
                (z + keccak.rho_offsets[lane]) % 64;
        }
    }
    break :blk sources;
};

/// The transpose of theta, rho, pi on weight vectors: `<w, L(a)> = <L^T(w), a>`.
pub fn linear_transpose(comptime T: type, weights: *const [bits]T, target: *[bits]T) void {
    assert(@intFromPtr(weights) != @intFromPtr(target));
    var columns: [5 * 64]T = @splat(T.zero);
    for (transpose_sources, 0..) |source, j| {
        const slot = &columns[64 * (j / 64 % 5) + j % 64];
        slot.* = slot.add(weights[source]);
    }
    for (target, transpose_sources, 0..) |*slot, source, j| {
        const x = j / 64 % 5;
        const z = j % 64;
        slot.* = weights[source]
            .add(columns[64 * ((x + 1) % 5) + z])
            .add(columns[64 * ((x + 4) % 5) + (z + 1) % 64]);
    }
}

fn instance_weights(s: E, target: *[pack]E) void {
    var powers: [embed_bits]E = undefined;
    field.powers(s, &powers);
    for (target, rmfe_embed) |*weight, embedding| {
        var sum = E.zero;
        for (powers, 0..) |power, bit| {
            if ((embedding >> @intCast(bit)) & 1 == 1) sum = sum.add(power);
        }
        weight.* = sum;
    }
    assert(powers[0].equal(E.one));
}

fn product_carries(
    shape: KeccakShape,
    step: u32,
    claim: *const Claim,
    product: *const [product_bits]E,
) bool {
    assert(step < shape.depth);
    assert(claim.point_count >= shape.pack_index_bits());
    var projected = E.zero;
    for (product, 0..) |coefficient, c| {
        var functional = E.zero;
        for (rmfe_project, claim.mu) |projection, weight| {
            if ((projection >> @intCast(c)) & 1 == 1) functional = functional.add(weight);
        }
        projected = projected.add(functional.multiply(coefficient));
    }

    var segments: [1 << segment_bits_max]E = undefined;
    const segment_point = claim.point_slice()[shape.pack_index_bits()..];
    const segment_weights = segments[0 .. @as(u64, 1) << @intCast(segment_point.len)];
    multilinear.eq_kernel(segment_point, segment_weights);
    var iota = E.zero;
    for (segment_weights[0..shape.segments()], 0..) |weight, segment| {
        const constant = keccak.round_constants[shape.depth * (segment + 1) - step - 1];
        var flipped = E.zero;
        for (claim.weights[0..64], 0..) |position_weight, z| {
            if ((constant >> @intCast(z)) & 1 == 1) flipped = flipped.add(position_weight);
        }
        iota = iota.add(weight.multiply(flipped));
    }
    return projected.add(iota.multiply(field.sum(&claim.mu))).equal(claim.value);
}

fn weights_at_local(
    weights: *const [bits]E,
    eq_z: *const [k_bits]E,
    eq_lane: *const [1 << lane_bits]E,
) E {
    var result = E.zero;
    for (eq_lane[0..state_lanes], 0..) |lane_weight, lane| {
        const lane_weights = weights[64 * lane ..][0..64];
        result = result.add(lane_weight.multiply(multilinear.dot(eq_z, lane_weights)));
    }
    assert(state_lanes * 64 == bits);
    return result;
}

fn chi_weights(
    target: *[bits]E,
    eq_z: *const [k_bits]E,
    eq_lane: *const [1 << lane_bits]E,
    beta: E,
) void {
    var lane_weights: [state_lanes]E = undefined;
    for (&lane_weights, 0..) |*weight, lane| {
        const position: u32 = @intCast(64 * lane);
        const shifted_4 = eq_lane[along(position, 4) / 64];
        const shifted_3 = eq_lane[along(position, 3) / 64];
        weight.* = eq_lane[lane].add(beta.multiply(shifted_4.add(beta.multiply(shifted_3))));
    }
    for (target, 0..) |*slot, j| slot.* = lane_weights[j / 64].multiply(eq_z[j % 64]);
    assert(along(0, 4) == 64 * 4);
    assert(along(64 * 4, 3) == 64 * 2);
}

fn verify_layer(
    memory: *Memory,
    transcript: *Transcript,
    options: struct { shape: KeccakShape, step: u32, claim: *const Claim, next: *Claim },
) Error!void {
    const claim = options.claim;
    const next = options.next;
    assert(claim != @as(*const Claim, next));
    assert(options.step < options.shape.depth);
    var product: [product_bits]E = undefined;
    try transcript.next_scalars(&product);
    if (transcript.checked) {
        if (!product_carries(options.shape, options.step, claim, &product)) {
            return error.KeccakProduct;
        }
    }

    const s = layer_point(transcript.sample());
    instance_weights(s, &next.mu);
    const kappa = field.sum(&next.mu);
    var value = multilinear.poly_eval(&product, s);

    next.point_count = claim.point_count;
    value = try sumcheck(
        transcript,
        .{ .claim = value, .count = 3, .equalities = claim.point_slice() },
        next.point[0..claim.point_count],
    );

    var local: [local_bits]E = undefined;
    value = try sumcheck(transcript, .{ .claim = value, .count = 4, .equalities = null }, &local);
    var t: [3]E = undefined;
    try transcript.next_scalars(&t);
    var eq_z: [k_bits]E = undefined;
    var eq_lane: [1 << lane_bits]E = undefined;
    multilinear.eq_kernel(local[0..z_bits], &eq_z);
    multilinear.eq_kernel(local[z_bits..], &eq_lane);
    if (transcript.checked) {
        const at_local = weights_at_local(&claim.weights, &eq_z, &eq_lane);
        const chi = kappa.multiply(t[0]).add(kappa.add(t[1]).multiply(t[2]));
        if (!at_local.multiply(chi).equal(value)) return error.KeccakLayer;
    }

    const beta = transcript.sample();
    chi_weights(&memory.weights, &eq_z, &eq_lane, beta);
    next.value = t[0].add(beta.multiply(t[1].add(beta.multiply(t[2]))));
    linear_transpose(E, &memory.weights, &next.weights);
}

fn slot_row(
    shape: KeccakShape,
    claim: *const Claim,
    range: struct { first: u32, count: u32 },
    slots: []const E,
    row: *[k_bits]E,
) void {
    assert(range.first + range.count <= shape.segments());
    var segments: [1 << segment_bits_max]E = undefined;
    const segment_point = claim.point_slice()[shape.pack_index_bits()..];
    const segment_weights = segments[0 .. @as(u64, 1) << @intCast(segment_point.len)];
    multilinear.eq_kernel(segment_point, segment_weights);
    row.* = @splat(E.zero);
    for (segment_weights[0..range.count], 0..) |segment_weight, segment| {
        for (0..state_lanes) |lane| {
            const slot = slots[state_lanes * (range.first + segment) + lane];
            const scale = segment_weight.multiply(slot);
            const lane_weights = claim.weights[64 * lane ..][0..64];
            for (row, lane_weights) |*out, w| out.* = out.add(scale.multiply(w));
        }
    }
}

/// What the reduction leaves: the opening's point and its 64 slices on `q_keccak`.
pub const Opening = struct {
    point: []const E,
    slices: *const [k_bits]E,
};

/// What the reduction verifies: the output bit weights + value, and input word weights + value.
pub const Claimed = struct {
    instance: []const E,
    output: *const [bits]E,
    output_value: E,
    inputs: []const E,
    input_value: E,
};

fn check_opening(
    memory: *Memory,
    shape: KeccakShape,
    claimed: *const Claimed,
    first: *const Claim,
    final: *const Claim,
    opening: struct { at: []const E, gamma: E, value: E },
) Error!void {
    const step = opening.at[0..shape.log_steps];
    const slot = opening.at[shape.log_steps..];
    const slots = memory.slots[0 .. @as(u64, 1) << @intCast(slot.len)];
    multilinear.eq_kernel(slot, slots);

    var scratch: [pack]E = undefined;
    const mu_at_low = try multilinear.multilinear_eval(
        E,
        .{ .mle = &final.mu, .point = step[0..pack_bits], .scratch = &scratch },
    );
    const on_inputs = mu_at_low.multiply(
        multilinear.eq_eval(final.point[0..shape.pack_index_bits()], step[pack_bits..]),
    );
    const on_instance = multilinear.eq_eval(claimed.instance, step);

    var inputs_row: [k_bits]E = undefined;
    var committed_row: [k_bits]E = undefined;
    var words_row: [k_bits]E = undefined;
    slot_row(shape, final, .{ .first = 0, .count = shape.segments() }, slots, &inputs_row);
    slot_row(shape, first, .{ .first = 1, .count = shape.segments() - 1 }, slots, &committed_row);
    input_slice_weights(claimed.inputs, slots, &words_row);

    var weights: [k_bits]E = undefined;
    for (&weights, inputs_row, committed_row, words_row) |*w, in_r, com_r, word_r| {
        const inner = com_r.add(opening.gamma.multiply(word_r));
        w.* = on_inputs.multiply(in_r).add(on_instance.multiply(opening.gamma).multiply(inner));
    }
    if (!multilinear.dot(&weights, &memory.slices).equal(opening.value)) {
        return error.KeccakOpening;
    }
}

/// The reduction: a claim on every segment's output at `instance`, `depth` layers down to the
/// committed states, then one opening of them. Upstream: `verify_keccak`.
pub fn verify_keccak(
    memory: *Memory,
    transcript: *Transcript,
    shape: KeccakShape,
    claimed: Claimed,
) Error!Opening {
    if (claimed.instance.len != shape.log_steps) return error.AnnouncedTableSizes;
    if (claimed.inputs.len > input_words) return error.AnnouncedTableSizes;
    if (shape.log_steps < pack_bits) return error.AnnouncedTableSizes;
    assert(shape.log_steps <= constants.table_log_max);

    const segment_bits = stdx.log2_ceil(shape.segments());
    var segment_buf: [segment_bits_max]E = undefined;
    const segment = segment_buf[0..segment_bits];
    transcript.samples(segment);

    const first = &memory.claims[0];
    const pack_index_bits = shape.pack_index_bits();
    @memcpy(first.point[0..pack_index_bits], claimed.instance[pack_bits..]);
    @memcpy(first.point[pack_index_bits..][0..segment_bits], segment);
    first.point_count = pack_index_bits + segment_bits;

    const committed = try transcript.next_scalar();
    var seg_weights_buf: [1 << segment_bits_max]E = undefined;
    const seg_weights = seg_weights_buf[0 .. @as(u64, 1) << @intCast(segment_bits)];
    multilinear.eq_kernel(segment, seg_weights);
    first.value = committed.add(seg_weights[shape.segments() - 1].multiply(claimed.output_value));
    multilinear.eq_kernel(claimed.instance[0..pack_bits], &first.mu);
    first.weights = claimed.output.*;

    var claim: *const Claim = first;
    for (0..shape.depth) |step| {
        const next = &memory.claims[1 + step % 2];
        try verify_layer(memory, transcript, .{
            .shape = shape,
            .step = @intCast(step),
            .claim = claim,
            .next = next,
        });
        claim = next;
    }

    const gamma = transcript.sample();
    const nested = committed.add(gamma.multiply(claimed.input_value));
    const combined = claim.value.add(gamma.multiply(nested));
    const at = memory.opening_point[0 .. shape.log_steps + shape.slot_bits()];
    const value = try sumcheck(
        transcript,
        .{ .claim = combined, .count = 3, .equalities = null },
        at,
    );
    try transcript.next_scalars(&memory.slices);
    if (transcript.checked) {
        try check_opening(memory, shape, &claimed, first, claim, .{
            .at = at,
            .gamma = gamma,
            .value = value,
        });
    }
    return .{ .point = at, .slices = &memory.slices };
}

fn test_carryless(a: u64, b: u64) u64 {
    var result: u64 = 0;
    for (0..64) |i| {
        if ((b >> @intCast(i)) & 1 == 1) result ^= a << @intCast(i);
    }
    return result;
}

test "verifier: the embedding projects products to AND" {
    var x: u64 = 0x9E37_79B9_7F4A_7C15;
    for (0..1000) |_| {
        x = x *% 6364136223846793005 +% 1442695040888963407;
        const operands = [2]u16{ @truncate(x >> 16), @truncate(x >> 40) };
        var embedded: [2]u64 = .{ 0, 0 };
        for (&embedded, operands) |*embedding, operand| {
            for (rmfe_embed, 0..) |unit, i| {
                if ((operand >> @intCast(i)) & 1 == 1) embedding.* ^= unit;
            }
        }
        const product = test_carryless(embedded[0], embedded[1]);
        var projected: u16 = 0;
        for (rmfe_project, 0..) |projection, i| {
            const parity: u16 = @intCast(@popCount(product & projection) & 1);
            projected |= parity << @intCast(i);
        }
        try std.testing.expectEqual(operands[0] & operands[1], projected);
    }
}

test "verifier: layer_point constants have their traces and generate E" {
    var trace = E.zero;
    var cur = point_offset;
    for (0..192) |_| {
        trace = trace.add(cur);
        cur = cur.square();
    }
    try std.testing.expect(trace.equal(E.one));

    const y: E = .{ .c0 = 0, .c1 = 1, .c2 = 0 };
    try std.testing.expect(y.multiply(y_inv).equal(E.one));
    // Verify layer_point(0) generates a full-rank 192-element power basis over GF(2).
    var rows: [192]?[3]u64 = @splat(null);
    const s = layer_point(E.zero);
    var p = E.one;
    var rank: u32 = 0;
    for (0..192) |_| {
        var v = [3]u64{ p.c0, p.c1, p.c2 };
        var bit: u32 = 192;
        while (bit > 0) {
            bit -= 1;
            if ((v[bit / 64] >> @intCast(bit % 64)) & 1 == 1) {
                if (rows[bit]) |row| {
                    v[0] ^= row[0];
                    v[1] ^= row[1];
                    v[2] ^= row[2];
                } else {
                    rows[bit] = v;
                    rank += 1;
                    break;
                }
            }
        }
        p = p.multiply(s);
    }
    try std.testing.expectEqual(192, rank);
}

test "verifier: linear_transpose is the adjoint of theta, rho and pi" {
    var x: u64 = 0x2545_F491_4F6C_DD1D;
    var state: [state_lanes]u64 = undefined;
    for (&state) |*lane| {
        x = x *% 6364136223846793005 +% 1442695040888963407;
        lane.* = x;
    }
    var weights: [bits]K = undefined;
    for (&weights) |*weight| {
        x = x *% 6364136223846793005 +% 1442695040888963407;
        weight.* = .{ .word = x };
    }
    var c: [5]u64 = undefined;
    for (&c, 0..) |*column, i| {
        column.* = state[i] ^ state[i + 5] ^ state[i + 10] ^ state[i + 15] ^ state[i + 20];
    }
    var theta = state;
    for (&theta, 0..) |*lane, i| {
        lane.* ^= c[(i % 5 + 4) % 5] ^ std.math.rotl(u64, c[(i % 5 + 1) % 5], 1);
    }
    var image: [state_lanes]u64 = undefined;
    for (theta, 0..) |lane, i| {
        image[keccak.pi_lanes[i]] = std.math.rotl(u64, lane, keccak.rho_offsets[i]);
    }

    var transposed: [bits]K = undefined;
    linear_transpose(K, &weights, &transposed);
    var left = K.zero;
    var right = K.zero;
    for (0..bits) |j| {
        if ((image[j / 64] >> @intCast(j % 64)) & 1 == 1) left = left.add(weights[j]);
        if ((state[j / 64] >> @intCast(j % 64)) & 1 == 1) right = right.add(transposed[j]);
    }
    try std.testing.expectEqual(left.word, right.word);
    try std.testing.expect(left.word != 0);
}

test "verifier: a Keccak shape's slots hold a state per segment" {
    const shape: KeccakShape = .{ .log_steps = 9, .depth = constants.keccak_depth };
    try std.testing.expectEqual(2, shape.segments());
    try std.testing.expectEqual(6, shape.slot_bits());
    try std.testing.expectEqual(5, shape.pack_index_bits());
    const whole: KeccakShape = .{ .log_steps = 20, .depth = 1 };
    try std.testing.expectEqual(slot_bits_max, whole.slot_bits());
    try std.testing.expectEqual(64 * 3 + 7, along(64 * 1 + 7, 2));
    try std.testing.expectEqual(64 * 5 + 7, along(64 * 9 + 7, 1));
}
