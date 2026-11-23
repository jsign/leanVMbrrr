//! The twiddles of the PCS's encodes: the additive NTT's rows of normalized subspace polynomials,
//! and per row the subset sums of its values over each byte of a block index, so that the twiddle
//! of a block below `2^24` is three loads and two XORs.
//!
//! Upstream: `crates/experimental_prover/pcs/src/ntt/twiddles.rs`. Its `evals` rows start with
//! the one every normalized row has, which `AdditiveNtt.rows` leaves out.

const std = @import("std");
const stdx = @import("../../stdx.zig");
const constants = @import("../../constants.zig");
const ntt = @import("../ntt.zig");
const assert = stdx.assert;
const AdditiveNtt = ntt.AdditiveNtt;

/// The largest domain an encode runs on, as a log: a Merkle tree's height.
pub const dimension_max = constants.height_max;
/// The bytes of a block index the tables cover. Upstream: the `3` of `tables`.
const table_bytes = 3;
const table_blocks_max = 1 << (8 * table_bytes);

comptime {
    assert(dimension_max <= ntt.dimension_max);
    assert(table_blocks_max == 1 << 24);
}

/// Upstream: `AdditiveNttF64`, its tables.
pub const Twiddles = struct {
    ntt: AdditiveNtt,
    /// `tables[layer][k][x]` is the subset sum over the bits of `x` of the row of `layer`'s
    /// values `8k..8k + 8`.
    tables: [dimension_max][table_bytes][256]u64,

    /// The twiddles of a transform on domains of up to `2^dimension` points.
    /// Upstream: `AdditiveNttF64::standard`.
    pub fn init(target: *Twiddles, log_domain: u32) void {
        assert(log_domain <= dimension_max);
        target.ntt.standard(log_domain);
        for (0..log_domain) |layer| {
            for (0..table_bytes) |k| {
                const table = &target.tables[layer][k];
                table[0] = 0;
                for (1..256) |x| {
                    const bit = @ctz(x) + 8 * k;
                    var value: u64 = 0;
                    if (bit < layer) value = target.basis(@intCast(layer), @intCast(bit));
                    table[x] = table[x & (x - 1)] ^ value;
                }
            }
        }
        assert(target.ntt.dimension == log_domain);
    }

    pub fn dimension(twiddles: *const Twiddles) u32 {
        assert(twiddles.ntt.dimension <= dimension_max);
        return twiddles.ntt.dimension;
    }

    /// The value the twiddles of `layer` add for bit `bit` of a block index: entry `bit` of row
    /// `dimension - layer - 1`.
    fn basis(twiddles: *const Twiddles, layer: u32, bit: u32) u64 {
        const dim: u64 = twiddles.ntt.dimension;
        assert(layer < dim);
        assert(bit < layer);
        const i = dim - layer - 1;
        const start = i * dim - i * (i + 1) / 2;
        return twiddles.ntt.rows[@intCast(start + bit)].word;
    }

    /// The twiddle of block `block` at `layer`. Upstream: `twiddle`.
    pub fn twiddle(twiddles: *const Twiddles, layer: u32, block: u64) u64 {
        assert(layer < twiddles.ntt.dimension);
        if (block >= table_blocks_max) return twiddles.ntt.twiddle(layer, block).word;
        const table = &twiddles.tables[layer];
        const index: usize = @intCast(block);
        return table[0][index & 255] ^ table[1][(index >> 8) & 255] ^ table[2][index >> 16];
    }

    /// The seven twiddles of a radix-8 sweep of block `block` at `layer`, breadth-first. The
    /// twiddles are F_2-linear in the block index, so a deeper layer's are its first child's plus
    /// a fixed value per child. Upstream: `radix8`.
    pub fn radix8(twiddles: *const Twiddles, layer: u32, block: u64) [7]u64 {
        assert(layer + 3 <= twiddles.ntt.dimension);
        const a = twiddles.twiddle(layer + 1, 2 * block);
        const c = twiddles.twiddle(layer + 2, 4 * block);
        const d = twiddles.basis(layer + 1, 0);
        const e0 = twiddles.basis(layer + 2, 0);
        const e1 = twiddles.basis(layer + 2, 1);
        const t = twiddles.twiddle(layer, block);
        const result = [7]u64{ t, a, a ^ d, c, c ^ e0, c ^ e1, c ^ e0 ^ e1 };
        const odd = 2 * block + 1;
        assert(block >= table_blocks_max or result[2] == twiddles.twiddle(layer + 1, odd));
        return result;
    }

    /// The three twiddles of a radix-4 sweep of block `block` at `layer`, breadth-first.
    pub fn radix4(twiddles: *const Twiddles, layer: u32, block: u64) [3]u64 {
        assert(layer + 2 <= twiddles.ntt.dimension);
        const a = twiddles.twiddle(layer + 1, 2 * block);
        const d = twiddles.basis(layer + 1, 0);
        const result = [3]u64{ twiddles.twiddle(layer, block), a, a ^ d };
        assert(result[1] == twiddles.twiddle(layer + 1, 2 * block));
        return result;
    }
};

test "pcs: the twiddle tables give the subset sums" {
    const gpa = std.testing.allocator;
    const twiddles = try gpa.create(Twiddles);
    defer gpa.destroy(twiddles);
    for ([_]u32{ 1, 5, 12, 26 }) |dimension| {
        twiddles.init(dimension);
        var state: u64 = 0x7477;
        for (0..dimension) |layer| {
            for (0..64) |_| {
                state = state *% 6364136223846793005 +% 1442695040888963407;
                const block = (state >> 20) & ((@as(u64, 1) << @intCast(layer)) - 1);
                const want = twiddles.ntt.twiddle(@intCast(layer), block).word;
                try std.testing.expectEqual(want, twiddles.twiddle(@intCast(layer), block));
                if (layer + 3 <= dimension) {
                    const eight = twiddles.radix8(@intCast(layer), block);
                    for (0..4) |c| {
                        const at = twiddles.ntt.twiddle(@intCast(layer + 2), 4 * block + c).word;
                        try std.testing.expectEqual(at, eight[3 + c]);
                    }
                }
            }
        }
    }
}
