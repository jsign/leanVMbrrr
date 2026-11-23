//! The bit-level kernels of the Keccak reduction's layer prover, over one block position at a
//! time: the 32 packs of one bit position of a block of 512 instances, sixteen to a pack.
//!
//! - `embed` sends each pack's sixteen bits to its embedding, a binary polynomial of degree at
//!   most 23. On AVX2 a linear map of a byte is the sum of its nibbles' images, so a byte of the
//!   embeddings of 16 packs is four `vpshufb` lookups.
//! - `products` takes the unprojected chi of 32 packs, `ones * (a + c) + b * c`, two packs to a
//!   PCLMULQDQ.
//! - `transpose64` transposes a 64 by 64 bit matrix, on AVX2 as sixteen registers.
//!
//! Each has its scalar twin, which the tests compare it with.
//!
//! Upstream: `crates/experimental_prover/keccak_gkr/src/kernels.rs` (`embed`, `NIBBLES`,
//! `products_clmul`), `rmfe.rs` (the byte tables) and `witness.rs` (`transpose64`).

const std = @import("std");
const builtin = @import("builtin");
const stdx = @import("../stdx.zig");
const reference = @import("../field.zig");
const verifier_keccak = @import("../verifier/keccak_gkr.zig");
const instructions = @import("instructions.zig");
const generator = @import("generator.zig");
const assert = stdx.assert;
const V2 = instructions.V2;
const V4 = instructions.V4;
const Bytes32 = instructions.Bytes32;
const tier = instructions.tier;
const carryless_multiply = instructions.carryless_multiply;

/// Packs in a block position, and the words a block position takes. Upstream: `PACKS`,
/// `BLOCK_WORDS`.
pub const packs = 32;
pub const block_words = 8;
const pack = verifier_keccak.pack;
const rmfe_embed = verifier_keccak.rmfe_embed;
/// The embedding of each unit vector. Upstream: `RMFE.emb`.
pub const unit_embeddings = rmfe_embed;

comptime {
    assert(packs * pack == 64 * block_words);
    assert(pack == 16);
}

/// The embedding of each value of a pack's low byte, and of its high byte. Upstream: `emb_lo`,
/// `emb_hi`.
pub const embed_low: [256]u32 = byte_table(0);
pub const embed_high: [256]u32 = byte_table(8);
/// The embedding of all ones: its product with an embedding projects to what that embeds.
/// Upstream: `RMFE.ones`.
pub const ones: u32 = embed_low[255] ^ embed_high[255];

fn byte_table(comptime shift: u32) [256]u32 {
    @setEvalBranchQuota(10_000);
    var table: [256]u32 = undefined;
    for (&table, 0..) |*entry, byte| {
        var sum: u32 = 0;
        for (0..8) |t| {
            if ((byte >> t) & 1 == 1) sum ^= rmfe_embed[shift + t];
        }
        entry.* = sum;
    }
    return table;
}

/// Byte `k` of the embedding of each value of nibble `n` of a pack, at `nibbles[4 k + n]`, each
/// table twice for the two halves of a YMM register. Upstream: `NIBBLES`.
const nibbles: [12]Bytes32 = blk: {
    @setEvalBranchQuota(10_000);
    var tables: [12]Bytes32 = undefined;
    for (0..12) |i| {
        const k = i / 4;
        const n = i % 4;
        var table: [32]u8 = undefined;
        for (0..32) |index| {
            const value = index % 16;
            var embedding: u32 = 0;
            for (0..4) |t| {
                if ((value >> t) & 1 == 1) embedding ^= rmfe_embed[4 * n + t];
            }
            table[index] = @truncate(embedding >> (8 * k));
        }
        tables[i] = table;
    }
    break :blk tables;
};

/// The 32 packs of a block position, embedded: pack `q` is bits `16 (q % 4) ..` of word `q / 4`.
/// Upstream: `embed`.
pub inline fn embed(words: *const [block_words]u64) [packs]u32 {
    if (tier == .portable) return embed_portable(words);
    var out: [packs]u32 = undefined;
    inline for (0..2) |half| {
        out[16 * half ..][0..16].* = embed_half(@bitCast(words[4 * half ..][0..4].*));
    }
    return out;
}

/// The embeddings of the 16 packs of 32 bytes: a pack's low byte holds its nibbles 0 and 1, its
/// high byte nibbles 2 and 3. Upstream: `avx2::embed_vectors`.
inline fn embed_half(bytes: Bytes32) @Vector(16, u32) {
    const U16 = @Vector(16, u16);
    const mask: Bytes32 = @splat(0x0f);
    const low_nibbles = bytes & mask;
    const high_nibbles = (bytes >> @splat(4)) & mask;
    // Byte `k` of the embedding of each byte, read as a pack's low byte or as its high one.
    const look = struct {
        inline fn look(index: [2]Bytes32, k: u32, high: u32) U16 {
            const first = instructions.shuffle_bytes_256(nibbles[4 * k + 2 * high], index[0]);
            const second = instructions.shuffle_bytes_256(nibbles[4 * k + 2 * high + 1], index[1]);
            return @bitCast(first ^ second);
        }
    }.look;
    const index = [2]Bytes32{ low_nibbles, high_nibbles };
    const low_byte: U16 = @splat(0x00ff);
    const high_byte: U16 = @splat(0xff00);
    const shift: @Vector(16, u4) = @splat(8);
    const byte0 = (look(index, 0, 0) ^ (look(index, 0, 1) >> shift)) & low_byte;
    const byte1 = ((look(index, 1, 0) << shift) ^ look(index, 1, 1)) & high_byte;
    const byte2 = (look(index, 2, 0) ^ (look(index, 2, 1) >> shift)) & low_byte;
    const low: @Vector(16, u32) = byte0 | byte1;
    const high: @Vector(16, u32) = byte2;
    return low | (high << @splat(16));
}

pub fn embed_portable(words: *const [block_words]u64) [packs]u32 {
    var out: [packs]u32 = undefined;
    for (&out, 0..) |*embedding, q| {
        const bits: u16 = @truncate(words[q / 4] >> @intCast(16 * (q % 4)));
        embedding.* = embed_low[bits & 0xff] ^ embed_high[bits >> 8];
    }
    return out;
}

/// The unprojected chi of 32 packs, `ones * (a + c) + b * c` on their embeddings: products of
/// degree at most 46. Upstream: `products_clmul`.
pub inline fn products(
    a: *const [packs]u32,
    b: *const [packs]u32,
    c: *const [packs]u32,
) [packs]u64 {
    if (tier == .portable) return products_portable(a, b, c);
    const ones_pair: V2 = @splat(ones);
    var out: [packs]u64 = undefined;
    inline for (0..packs / 2) |i| {
        const q = 2 * i;
        const za: V2 = .{ a[q], a[q + 1] };
        const zb: V2 = .{ b[q], b[q + 1] };
        const zc: V2 = .{ c[q], c[q + 1] };
        const linear = za ^ zc;
        const even = carryless_multiply(zb, zc, 0x00) ^ carryless_multiply(linear, ones_pair, 0x00);
        const odd = carryless_multiply(zb, zc, 0x11) ^ carryless_multiply(linear, ones_pair, 0x11);
        out[q] = even[0];
        out[q + 1] = odd[0];
    }
    return out;
}

/// `ones` times the embedding of each value of a pack's low byte, and of its high byte: the
/// embedding is linear, so the linear part of a product, `ones * (embed(a) + embed(c))`, is two
/// lookups on the bytes of `a + c`.
const ones_low: [256]u64 = ones_table(embed_low);
const ones_high: [256]u64 = ones_table(embed_high);

fn ones_table(comptime embeddings: [256]u32) [256]u64 {
    @setEvalBranchQuota(1_000_000);
    var table: [256]u64 = undefined;
    for (&table, embeddings) |*entry, embedding| {
        entry.* = @truncate(reference.carryless_multiply_portable(ones, embedding));
    }
    return table;
}

/// `products` from the packs' raw bits as well, `a + c` of a position's words: the linear part
/// by lookups, the quadratic one by PCLMULQDQ, two packs to an instruction.
pub fn products_raw_into(
    linear_words: *const [block_words]u64,
    b: *const [packs]u32,
    c: *const [packs]u32,
    out: *[packs]u64,
) void {
    @setRuntimeSafety(false);
    if (tier == .portable) {
        const embedded = embed_portable(linear_words);
        const zero: [packs]u32 = @splat(0);
        out.* = products_portable(&embedded, &zero, &zero);
        for (out, b, c) |*product, y, z| {
            product.* ^= @truncate(reference.carryless_multiply_portable(y, z));
        }
        return;
    }
    const bytes: *const [2 * packs]u8 = @ptrCast(linear_words);
    inline for (0..packs / 2) |i| {
        const q = 2 * i;
        const zb: V2 = .{ b[q], b[q + 1] };
        const zc: V2 = .{ c[q], c[q + 1] };
        const even = carryless_multiply(zb, zc, 0x00);
        const odd = carryless_multiply(zb, zc, 0x11);
        const linear_even = ones_low[bytes[2 * q]] ^ ones_high[bytes[2 * q + 1]];
        const linear_odd = ones_low[bytes[2 * q + 2]] ^ ones_high[bytes[2 * q + 3]];
        out[q..][0..2].* = .{ even[0] ^ linear_even, odd[0] ^ linear_odd };
    }
}

/// `products` into `out`, a loop over pairs of packs the compiler keeps rolled.
pub fn products_into(
    a: *const [packs]u32,
    b: *const [packs]u32,
    c: *const [packs]u32,
    out: *[packs]u64,
) void {
    @setRuntimeSafety(false);
    if (tier == .portable) {
        out.* = products_portable(a, b, c);
        return;
    }
    const ones_pair: V2 = @splat(ones);
    for (0..packs / 2) |i| {
        const q = 2 * i;
        const za: V2 = .{ a[q], a[q + 1] };
        const zb: V2 = .{ b[q], b[q + 1] };
        const zc: V2 = .{ c[q], c[q + 1] };
        const linear = za ^ zc;
        const even = carryless_multiply(zb, zc, 0x00) ^ carryless_multiply(linear, ones_pair, 0x00);
        const odd = carryless_multiply(zb, zc, 0x11) ^ carryless_multiply(linear, ones_pair, 0x11);
        out[q..][0..2].* = .{ even[0], odd[0] };
    }
}

pub fn products_portable(
    a: *const [packs]u32,
    b: *const [packs]u32,
    c: *const [packs]u32,
) [packs]u64 {
    var out: [packs]u64 = undefined;
    for (&out, a, b, c) |*product, x, y, z| {
        const linear = reference.carryless_multiply_portable(ones, x ^ z);
        const quadratic = reference.carryless_multiply_portable(y, z);
        product.* = @truncate(linear ^ quadratic);
    }
    return out;
}

/// A 4 by 4 transpose of words: word `i` of result `j` is word `j` of `rows[i]`.
inline fn transpose4(rows: [4]V4) [4]V4 {
    const ab0 = @shuffle(u64, rows[0], rows[1], [4]i32{ 0, -1, 2, -3 });
    const ab1 = @shuffle(u64, rows[0], rows[1], [4]i32{ 1, -2, 3, -4 });
    const cd0 = @shuffle(u64, rows[2], rows[3], [4]i32{ 0, -1, 2, -3 });
    const cd1 = @shuffle(u64, rows[2], rows[3], [4]i32{ 1, -2, 3, -4 });
    return .{
        @shuffle(u64, ab0, cd0, [4]i32{ 0, 1, -1, -2 }),
        @shuffle(u64, ab1, cd1, [4]i32{ 0, 1, -1, -2 }),
        @shuffle(u64, ab0, cd0, [4]i32{ 2, 3, -3, -4 }),
        @shuffle(u64, ab1, cd1, [4]i32{ 2, 3, -3, -4 }),
    };
}

/// Transpose a 64 by 64 bit matrix: bit `c` of row `r` becomes bit `r` of row `c`.
///
/// On AVX2 the portable form's swaps, which commute, with rows `i + 16 l` in lane `l` of
/// register `i`: those of distance below 16 are across registers, a masked swap by shifts, and
/// those of 16 and 32 within one, a permutation of its 16- and 32-bit fields. Upstream:
/// `avx2::transpose64`.
pub inline fn transpose64(a: *[64]u64) void {
    if (tier == .portable) return transpose64_portable(a);
    var r: [16]V4 = undefined;
    inline for (0..4) |m| {
        var rows: [4]V4 = undefined;
        inline for (0..4) |l| rows[l] = a[4 * m + 16 * l ..][0..4].*;
        r[4 * m ..][0..4].* = transpose4(rows);
    }
    inline for (.{ 8, 4, 2, 1 }, .{
        0x00ff_00ff_00ff_00ff, 0x0f0f_0f0f_0f0f_0f0f, 0x3333_3333_3333_3333, 0x5555_5555_5555_5555,
    }) |j, mask_word| {
        const mask: V4 = @splat(mask_word);
        const shift: @Vector(4, u6) = @splat(j);
        inline for (0..16) |i| {
            if (i & j == 0) {
                const t = ((r[i] >> shift) ^ r[i + j]) & mask;
                r[i + j] ^= t;
                r[i] ^= t << shift;
            }
        }
    }
    // Rows `k` and `k + 32` trade the high half of the one for the low half of the other, and
    // rows `k` and `k + 16` the same of each 32-bit field.
    inline for (&r) |*x| {
        const dwords: @Vector(8, u32) = @bitCast(x.*);
        const halves = @shuffle(u32, dwords, undefined, [8]i32{ 0, 4, 2, 6, 1, 5, 3, 7 });
        const fields: @Vector(16, u16) = @bitCast(halves);
        x.* = @bitCast(@shuffle(u16, fields, undefined, [16]i32{
            0, 4, 2, 6, 1, 5, 3, 7, 8, 12, 10, 14, 9, 13, 11, 15,
        }));
    }
    inline for (0..4) |m| {
        const rows = transpose4(r[4 * m ..][0..4].*);
        inline for (0..4) |l| a[4 * m + 16 * l ..][0..4].* = rows[l];
    }
}

pub fn transpose64_portable(a: *[64]u64) void {
    var j: u32 = 32;
    var mask: u64 = 0x0000_0000_ffff_ffff;
    while (j != 0) {
        for (0..64) |k| {
            if (k & j != 0) continue;
            const t = ((a[k] >> @intCast(j)) ^ a[k + j]) & mask;
            a[k + j] ^= t;
            a[k] ^= t << @intCast(j);
        }
        j >>= 1;
        mask ^= mask << @intCast(j);
    }
}

/// Whether `stream_copy` streams: the self-hosted backend of Debug builds does not assemble the
/// instruction.
const streaming = tier == .avx2 and builtin.zig_backend == .stage2_llvm;

/// Copy `source` over `target` without fetching `target` first, a cache line at a time, for a
/// buffer written once and read in a later pass: a plain store would read each line before it
/// writes it. `target` starts on a cache line, and both hold whole lines. Streaming stores are
/// weakly ordered, so a task that streams ends with `stream_fence` before another thread reads.
/// Upstream: `primitives::stream::Stream::copy`.
pub fn stream_copy(target: []u64, source: []const u64) void {
    assert(target.len == source.len);
    assert(source.len % 8 == 0);
    assert(@intFromPtr(target.ptr) % 64 == 0);
    @setRuntimeSafety(false);
    if (!streaming) return @memcpy(target, source);
    var line: u64 = 0;
    while (line < source.len) : (line += 8) {
        const low: V4 = source[line..][0..4].*;
        const high: V4 = source[line + 4 ..][0..4].*;
        asm volatile (
            \\vmovntdq %[low], (%[dst])
            \\vmovntdq %[high], 32(%[dst])
            :
            : [low] "x" (low),
              [high] "x" (high),
              [dst] "r" (target[line..].ptr),
            : .{ .memory = true });
    }
}

/// Orders every streaming store before it ahead of every store after it.
pub fn stream_fence() void {
    if (!streaming) return;
    asm volatile ("sfence" ::: .{ .memory = true });
}

test "kernels: keccak gkr embeddings, products and transposes match their twins" {
    var random = generator.SplitMix64.init(0x6b_67_6b_72);
    for (0..64) |iteration| {
        var words: [3][block_words]u64 = undefined;
        for (&words) |*word| random.fill(word);
        if (iteration == 0) words[0] = @splat(std.math.maxInt(u64));
        if (iteration == 1) words[1] = @splat(0);
        const e = embed(&words[0]);
        try std.testing.expectEqualSlices(u32, &embed_portable(&words[0]), &e);
        const f = embed(&words[1]);
        const g = embed(&words[2]);
        const fast = products(&e, &f, &g);
        try std.testing.expectEqualSlices(u64, &products_portable(&e, &f, &g), &fast);
        var linear_words: [block_words]u64 = undefined;
        for (&linear_words, words[0], words[2]) |*word, x, z| word.* = x ^ z;
        var raw: [packs]u64 = undefined;
        products_raw_into(&linear_words, &f, &g, &raw);
        try std.testing.expectEqualSlices(u64, &products_portable(&e, &f, &g), &raw);
        for (fast) |product| try std.testing.expect(product >> verifier_keccak.product_bits == 0);

        var matrix: [64]u64 = undefined;
        random.fill(&matrix);
        var transposed = matrix;
        var twin = matrix;
        transpose64(&transposed);
        transpose64_portable(&twin);
        try std.testing.expectEqualSlices(u64, &twin, &transposed);
        for (0..64) |row| {
            for (0..64) |column| {
                const bit = (matrix[row] >> @intCast(column)) & 1;
                try std.testing.expectEqual(bit, (transposed[column] >> @intCast(row)) & 1);
            }
        }
    }
    var source: [64]u64 align(64) = undefined;
    var target: [64]u64 align(64) = undefined;
    random.fill(&source);
    stream_copy(&target, &source);
    stream_fence();
    try std.testing.expectEqualSlices(u64, &source, &target);
    // A pack's embedding is the sum of its bits' embeddings.
    var unit: [block_words]u64 = @splat(0);
    unit[1] = 1 << 37;
    try std.testing.expectEqual(rmfe_embed[5], embed(&unit)[6]);
}
