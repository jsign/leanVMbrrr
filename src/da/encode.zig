//! Systematic Reed-Solomon encoding at rate one half, by the additive NTT (Annex D).
//!
//! Upstream: `crates/lean_da/src/encode.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const ntt_file = @import("../pcs/ntt.zig");
const da = @import("da.zig");
const assert = stdx.assert;
const K = field.K;
const AdditiveNtt = ntt_file.AdditiveNtt;
const Blob = da.Blob;
const Codeword = da.Codeword;
const Symbol = da.Symbol;

const blob_symbols = da.blob_symbols;
const codeword_symbols = da.codeword_symbols;

/// The two transforms of an encoding: the payload's domain, which it is interpolated on, and the
/// domain twice its size, which it is evaluated on. Upstream builds them per call.
pub const Encoder = struct {
    interpolation: AdditiveNtt,
    ntt: AdditiveNtt,

    pub fn init(target: *Encoder) void {
        target.interpolation.standard(da.log_blob_symbols);
        target.ntt.standard(da.log_codeword_symbols);
        assert(target.interpolation.dimension == da.log_blob_symbols);
        assert(target.ntt.dimension == da.log_codeword_symbols);
    }

    /// A blob's codeword, the blob unchanged in its first half: its novel-basis coefficients,
    /// interpolated on the payload's domain, evaluated on the domain twice its size. A symbol's
    /// words in memory are its limbs, low first, so its two limbs are the transforms' two lanes.
    /// Upstream: one row of `encode_rows`.
    pub fn encode_row(encoder: *const Encoder, blob: *const Blob, codeword: *Codeword) void {
        codeword[0..blob_symbols].* = blob.*;
        const words = codeword_words(codeword);
        encoder.interpolation.inverse_transform(words[0 .. 2 * blob_symbols], 2);
        encoder.ntt.encode_interleaved_in_place(words, .{ .lanes = 2, .log_inv_rate = 1 });
        assert(words.len == 2 * codeword_symbols);
        // The encoding is systematic.
        assert(codeword[0] == blob[0]);
    }
};

/// A codeword's symbols as the words of `K` they are in memory: each symbol's low limb, then its
/// high one.
pub fn codeword_words(codeword: *Codeword) []K {
    const words = std.mem.bytesAsSlice(K, std.mem.asBytes(codeword));
    assert(words.len == 2 * codeword_symbols);
    assert(words[0].word == @as(u64, @truncate(codeword[0])));
    return @alignCast(words);
}

/// The test payloads: symbols from a splitmix64 stream, which stands in for upstream's `StdRng`.
pub fn test_symbols(target: []Symbol, seed: u64) void {
    assert(target.len > 0);
    var state = seed;
    for (target) |*symbol| {
        const low = splitmix64(&state);
        const high = splitmix64(&state);
        symbol.* = @as(u128, high) << 64 | low;
    }
    assert(state != seed);
}

fn splitmix64(state: *u64) u64 {
    state.* +%= 0x9E37_79B9_7F4A_7C15;
    var z = state.*;
    z = (z ^ (z >> 30)) *% 0xBF58_476D_1CE4_E5B9;
    z = (z ^ (z >> 27)) *% 0x94D0_49BB_1331_11EB;
    return z ^ (z >> 31);
}

// Upstream: `encoding_preserves_payload_and_degree_bound`, `encode.rs:28`. The payload is the
// codeword's first half, and each limb is a codeword of its own: its novel-basis coefficients
// vanish from `blob_symbols` on.
test "da: the encoding preserves the payload and the degree bound" {
    const gpa = std.testing.allocator;
    const encoder = try gpa.create(Encoder);
    defer gpa.destroy(encoder);
    encoder.init();
    const blob = try gpa.create(Blob);
    defer gpa.destroy(blob);
    const multiplier: u128 = 0x9E37_79B9_7F4A_7C15_F39C_C060_5CED_C835;
    for (blob, 0..) |*symbol, i| symbol.* = multiplier *% (@as(u128, i) + 1);
    const codeword = try gpa.create(Codeword);
    defer gpa.destroy(codeword);
    encoder.encode_row(blob, codeword);
    try std.testing.expectEqualSlices(Symbol, blob, codeword[0..blob_symbols]);
    const words = codeword_words(codeword);
    encoder.ntt.inverse_transform(words, 2);
    for (words[2 * blob_symbols ..]) |word| try std.testing.expectEqual(0, word.word);
}
