//! Keccak-256 (Ethereum's), the permutation the VM's KECCAK applies, and digests.
//!
//! This is the reference permutation. The multi-way kernels are tested against it.
//!
//! Upstream: `crates/verifier/src/hash.rs`, and the streaming `Hasher` of
//! `crates/keccak256/src/lib.rs`.

const std = @import("std");
const builtin = @import("builtin");
const stdx = @import("stdx.zig");
const field = @import("field.zig");
const vectors = @import("testing/vectors.zig");
const assert = stdx.assert;
const E = field.E;

pub const state_lanes = 25;
pub const rounds = 24;
/// The sponge rate of Keccak-256, in bytes.
pub const rate_bytes = 136;
pub const digest_bytes = 32;

comptime {
    assert(rate_bytes == state_lanes * 8 - 2 * digest_bytes);
    assert(rate_bytes % 8 == 0);
}

pub const round_constants = [rounds]u64{
    0x0000000000000001, 0x0000000000008082, 0x800000000000808A, 0x8000000080008000,
    0x000000000000808B, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009,
    0x000000000000008A, 0x0000000000000088, 0x0000000080008009, 0x000000008000000A,
    0x000000008000808B, 0x800000000000008B, 0x8000000000008089, 0x8000000000008003,
    0x8000000000008002, 0x8000000000000080, 0x000000000000800A, 0x800000008000000A,
    0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008,
};

/// How far rho rotates lane `x + 5y`.
pub const rho_offsets = [state_lanes]u6{
    0,  1,  62, 28, 27,
    36, 44, 6,  55, 20,
    3,  10, 43, 25, 39,
    41, 45, 15, 21, 8,
    18, 2,  61, 56, 14,
};

/// Where pi sends lane `x + 5y`.
pub const pi_lanes: [state_lanes]u8 = blk: {
    var lanes: [state_lanes]u8 = undefined;
    for (0..state_lanes) |i| lanes[i] = i / 5 + 5 * ((2 * (i % 5) + 3 * (i / 5)) % 5);
    break :blk lanes;
};

comptime {
    // Pi is a permutation of the lanes, and it fixes lane 0.
    var seen: [state_lanes]bool = @splat(false);
    for (pi_lanes) |lane| {
        assert(!seen[lane]);
        seen[lane] = true;
    }
    assert(pi_lanes[0] == 0);
    assert(rho_offsets[0] == 0);
}

/// Keccak-f[1600].
pub fn keccak_f(state: *[state_lanes]u64) void {
    for (round_constants) |round_constant| {
        var c: [5]u64 = undefined;
        inline for (0..5) |x| {
            c[x] = state[x] ^ state[x + 5] ^ state[x + 10] ^ state[x + 15] ^ state[x + 20];
        }
        var d: [5]u64 = undefined;
        inline for (0..5) |x| d[x] = c[(x + 4) % 5] ^ std.math.rotl(u64, c[(x + 1) % 5], 1);
        inline for (0..state_lanes) |i| state[i] ^= d[i % 5];

        var b: [state_lanes]u64 = undefined;
        inline for (0..state_lanes) |i| {
            b[pi_lanes[i]] = std.math.rotl(u64, state[i], rho_offsets[i]);
        }
        inline for (0..5) |y| {
            inline for (0..5) |x| {
                const row = 5 * y;
                state[row + x] = b[row + x] ^ (~b[row + (x + 1) % 5] & b[row + (x + 2) % 5]);
            }
        }
        state[0] ^= round_constant;
    }
}

fn xor_block(state: *[state_lanes]u64, block: *const [rate_bytes]u8) void {
    inline for (0..rate_bytes / 8) |lane| {
        state[lane] ^= std.mem.readInt(u64, block[lane * 8 ..][0..8], .little);
    }
}

/// Keccak-256 of `data`: 136-byte blocks, the last holding the remaining 0 to 135 bytes and the
/// padding `0x01 || 0^* || 0x80`.
pub fn keccak256(data: []const u8) Digest {
    var state: [state_lanes]u64 = @splat(0);
    var offset: u64 = 0;
    while (data.len - offset >= rate_bytes) : (offset += rate_bytes) {
        xor_block(&state, data[@intCast(offset)..][0..rate_bytes]);
        keccak_f(&state);
    }
    const tail = data[@intCast(offset)..];
    assert(tail.len < rate_bytes);
    assert(offset % rate_bytes == 0);

    var block: [rate_bytes]u8 = @splat(0);
    @memcpy(block[0..tail.len], tail);
    block[tail.len] ^= 0x01;
    block[rate_bytes - 1] ^= 0x80;
    xor_block(&state, &block);
    keccak_f(&state);

    var digest: Digest = undefined;
    inline for (0..digest_bytes / 8) |lane| {
        std.mem.writeInt(u64, digest.bytes[lane * 8 ..][0..8], state[lane], .little);
    }
    return digest;
}

/// 256 bits.
pub const Digest = extern struct {
    bytes: [digest_bytes]u8,

    pub const zero: Digest = .{ .bytes = @splat(0) };

    /// Its four 64-bit words, the form a seed takes in the sponge's lanes.
    pub fn words(digest: *const Digest) [4]u64 {
        var result: [4]u64 = undefined;
        inline for (0..4) |i| {
            result[i] = std.mem.readInt(u64, digest.bytes[i * 8 ..][0..8], .little);
        }
        return result;
    }

    /// Its two 128-bit halves, each a scalar with a zero top limb: the form the transcript
    /// observes it in.
    pub fn halves(digest: *const Digest) [2]E {
        const w = digest.words();
        return .{
            .{ .c0 = w[0], .c1 = w[1], .c2 = 0 },
            .{ .c0 = w[2], .c1 = w[3], .c2 = 0 },
        };
    }

    pub fn from_halves(parts: [2]E) Digest {
        assert(parts[0].c2 == 0);
        assert(parts[1].c2 == 0);
        var digest: Digest = undefined;
        const w = [4]u64{ parts[0].c0, parts[0].c1, parts[1].c0, parts[1].c1 };
        inline for (0..4) |i| std.mem.writeInt(u64, digest.bytes[i * 8 ..][0..8], w[i], .little);
        assert(digest.halves()[0].equal(parts[0]));
        assert(digest.halves()[1].equal(parts[1]));
        return digest;
    }

    pub fn equal(a: *const Digest, b: *const Digest) bool {
        return std.mem.eql(u8, &a.bytes, &b.bytes);
    }
};

comptime {
    assert(@sizeOf(Digest) == digest_bytes);
    assert(@alignOf(Digest) == 1);
}

// Keccak-256 over a stream of updates, and the state its last permutation takes. The schemes hash
// a prefix and then several parts, share one prefix between many hashes, and grind a value that
// sits in the last block, so they need the stream and the state before the last permutation.
// Upstream: `crates/keccak256/src/lib.rs` (`Hasher`, `final_state`, `permutations`, `digest_of`).

pub const State = [state_lanes]u64;

/// The first bit of Keccak's `10*1` padding, as the byte after the message. Upstream: `PAD_FIRST`.
pub const pad_first: u8 = 0x01;
/// The first byte of SHAKE256's `111110*1` domain-separated padding. Upstream: `SHAKE_PAD_FIRST`.
pub const shake_pad_first: u8 = 0x1F;
/// The last bit of the padding, in the rate's last byte. Upstream: `PAD_LAST`.
pub const pad_last: u8 = 0x80;

/// Bytes of FIPS 205's compressed address `ADRSc`. Upstream: `ADRS_LEN`.
pub const adrs_len = 22;
pub const Adrs = [adrs_len]u8;
pub const adrs_chain: u8 = 0;
pub const adrs_wots_pk: u8 = 1;
pub const adrs_tree: u8 = 2;
pub const adrs_wots_prf: u8 = 5;
pub const adrs_keys: u8 = 9;

/// `ADRSc = layer (1) | tree (8) | type (1) | keypair (4) | word2 (4) | word3 (4)`, big endian.
/// Upstream: `adrs` of `crates/keccak256/src/lib.rs`.
pub fn adrs(options: struct {
    layer: u8,
    tree: u64,
    typ: u8,
    keypair: u32,
    word2: u32,
    word3: u32,
}) Adrs {
    var out: Adrs = @splat(0);
    out[0] = options.layer;
    std.mem.writeInt(u64, out[1..9], options.tree, .big);
    out[9] = options.typ;
    std.mem.writeInt(u32, out[10..14], options.keypair, .big);
    std.mem.writeInt(u32, out[14..18], options.word2, .big);
    std.mem.writeInt(u32, out[18..22], options.word3, .big);
    return out;
}

/// FIPS 205's pure framing of `context`: `0 | len(context) | context`. Upstream: `frame`.
pub fn frame(comptime context: []const u8) [context.len + 2]u8 {
    comptime assert(context.len < 256);
    var out: [context.len + 2]u8 = @splat(0);
    out[1] = @intCast(context.len);
    @memcpy(out[2..], context);
    return out;
}

/// SHAKE256 (FIPS 202) of `parts` concatenated, squeezed into `out`. Upstream: `shake256`.
pub fn shake256(parts: []const []const u8, out: []u8) void {
    var hasher: Hasher = undefined;
    hasher.init();
    for (parts) |part| hasher.update(part);
    var state = hasher.state;
    const state_bytes = std.mem.asBytes(&state);
    state_bytes[hasher.offset] ^= shake_pad_first;
    state_bytes[rate_bytes - 1] ^= pad_last;
    keccak_f(&state);
    var offset: u64 = 0;
    const blocks_max = out.len / rate_bytes + 1;
    for (0..blocks_max) |_| {
        if (offset >= out.len) break;
        const take = @min(rate_bytes, out.len - offset);
        @memcpy(out[@intCast(offset)..][0..take], std.mem.asBytes(&state)[0..take]);
        offset += take;
        if (offset < out.len) keccak_f(&state);
    }
    std.crypto.secureZero(u64, &hasher.state);
    std.crypto.secureZero(u64, &state);
}

comptime {
    // A message byte is XORed into the state at its own offset, which reads the lanes as bytes.
    assert(builtin.cpu.arch.endian() == .little);
    assert(@sizeOf(State) == state_lanes * 8);
    assert(rate_bytes < @sizeOf(State));
    assert(digest_bytes <= rate_bytes);
}

/// Permutations Keccak-256 spends on `length` bytes: one per block, the last holding the padding.
/// Upstream: `permutations`.
pub fn permutations(length: u64) u64 {
    const result = length / rate_bytes + 1;
    assert(result >= 1);
    assert(result * rate_bytes > length);
    return result;
}

/// Keccak-256 of the updates so far, one after the other.
pub const Hasher = struct {
    state: State,
    /// Bytes absorbed since the last permutation, below the rate.
    offset: u32,

    pub fn init(target: *Hasher) void {
        target.* = .{ .state = @splat(0), .offset = 0 };
    }

    pub fn update(hasher: *Hasher, data: []const u8) void {
        assert(hasher.offset < rate_bytes);
        const bytes = std.mem.asBytes(&hasher.state);
        var rest = data;
        // Every pass but the last fills the rate and permutes.
        const passes_max = data.len / rate_bytes + 2;
        for (0..passes_max) |_| {
            if (rest.len == 0) break;
            const count = @min(rate_bytes - hasher.offset, rest.len);
            for (bytes[hasher.offset..][0..count], rest[0..count]) |*target, source| {
                target.* ^= source;
            }
            hasher.offset += @intCast(count);
            rest = rest[count..];
            if (hasher.offset == rate_bytes) {
                keccak_f(&hasher.state);
                hasher.offset = 0;
            }
        }
        assert(rest.len == 0);
        assert(hasher.offset < rate_bytes);
    }

    /// The state the hash permutes last: every whole block absorbed and the padded last block
    /// XORed in, not yet permuted. Inputs that differ only in a few lanes of their last block
    /// share it. Upstream: `final_state`.
    pub fn final_state(hasher: *const Hasher, target: *State) void {
        assert(hasher.offset < rate_bytes);
        target.* = hasher.state;
        const bytes = std.mem.asBytes(target);
        bytes[hasher.offset] ^= pad_first;
        bytes[rate_bytes - 1] ^= pad_last;
    }

    /// The digest. The hasher is left as it was, so a shared prefix is absorbed once.
    pub fn finalize(hasher: *const Hasher) Digest {
        var state: State = undefined;
        hasher.final_state(&state);
        keccak_f(&state);
        return digest_of(&state);
    }
};

/// The digest: the first bytes of a permuted state. Upstream: `digest_of`.
pub fn digest_of(state: *const State) Digest {
    const result: Digest = .{
        .bytes = std.mem.asBytes(state)[0..digest_bytes].*,
    };
    assert(std.mem.readInt(u64, result.bytes[0..8], .little) == state[0]);
    assert(std.mem.readInt(u64, result.bytes[24..32], .little) == state[3]);
    return result;
}

/// Upstream's `pattern`, the input of its Keccak tests.
fn test_pattern(target: []u8) void {
    assert(target.len <= 1 << 16);
    for (target, 0..) |*byte, i| byte.* = @truncate(i * 7 + 3);
    if (target.len > 0) assert(target[0] == 3);
}

// Upstream: `crates/keccak256/src/lib.rs`, `matches_ethereum_keccak256`, with `keccak256` in
// place of the `sha3` crate.
test "keccak: the streaming hasher matches keccak256 at every length and split" {
    var input: [4096]u8 = undefined;
    test_pattern(&input);
    const lengths_extra = [_]u32{ 1023, 1024, 1025, 4096 };
    for (0..700 + lengths_extra.len) |case| {
        const length: u32 = if (case < 700) @intCast(case) else lengths_extra[case - 700];
        const expected = keccak256(input[0..length]);
        for ([_]u32{ 1, 37, 136, 137 }) |split| {
            var hasher: Hasher = undefined;
            hasher.init();
            var offset: u32 = 0;
            while (offset < length) : (offset += split) {
                hasher.update(input[offset..@min(offset + split, length)]);
            }
            try std.testing.expectEqualSlices(u8, &expected.bytes, &hasher.finalize().bytes);
            // Finalizing does not disturb the hasher.
            try std.testing.expectEqualSlices(u8, &expected.bytes, &hasher.finalize().bytes);
        }
    }
    try std.testing.expectEqual(1, permutations(135));
    try std.testing.expectEqual(2, permutations(136));
}

/// Keccak-256 of the bytes `00 01 ..` (mod 256), from upstream, on each side of a block boundary.
const known_answers = [_]struct { length: u32, hex: *const [64]u8 }{
    .{ .length = 0, .hex = "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470" },
    .{ .length = 1, .hex = "bc36789e7a1e281436464229828f817d6612f7b477d66591ff96a9e064bcc98a" },
    .{ .length = 127, .hex = "c52f0bd08793b9e8601b29753539e1bf47f8e483eed0a901e8761982449c9b4c" },
    .{ .length = 128, .hex = "ed4c9adc183fb8cb025b1500ec3eeae1b45517314441a187605de1bb8a64726e" },
    .{ .length = 135, .hex = "cbdfd9dee5faad3818d6b06f95a219fd290b0e1706f6a82e5a595b9ce9faca62" },
    .{ .length = 136, .hex = "7ce759f1ab7f9ce437719970c26b0a66ff11fe3e38e17df89cf5d29c7d7f807e" },
    .{ .length = 137, .hex = "ac73d4fae68b8453f764007c1a20ce95994187861f0c3227a3a8e99a73a3b1db" },
    .{ .length = 200, .hex = "bfb0aa97863e797943cf7c33bb7e880bb4543f3d2703c0923c6901c2af57b890" },
    .{ .length = 271, .hex = "7c974895b2a88303ff2dc6b58f438ceb0b298cac91099ac0539cc0f477506191" },
    .{ .length = 272, .hex = "fdf2ec49e749960d3c8521a0219af8d03e30e2b3bf19bd16150ee0eaf133d66e" },
    .{ .length = 512, .hex = "f55ba327291604f0e5be6651752398b7be2331aad65f5763ce067df95cc13be1" },
};

test "keccak: keccak256 matches the reference vectors" {
    var input: [512]u8 = undefined;
    for (&input, 0..) |*byte, i| byte.* = @truncate(i);
    for (known_answers) |vector| {
        var expected: [digest_bytes]u8 = undefined;
        _ = try std.fmt.hexToBytes(&expected, vector.hex);
        const digest = keccak256(input[0..vector.length]);
        try std.testing.expectEqualSlices(u8, &expected, &digest.bytes);
    }
}

test "keccak: keccak256 matches the standard library at every length around the block boundaries" {
    var input: [3 * rate_bytes + 5]u8 = undefined;
    var prng: std.Random.DefaultPrng = .init(0x6c65616e766d);
    prng.random().bytes(&input);
    for (0..input.len + 1) |length| {
        var expected: [digest_bytes]u8 = undefined;
        std.crypto.hash.sha3.Keccak256.hash(input[0..length], &expected, .{});
        const digest = keccak256(input[0..length]);
        try std.testing.expectEqualSlices(u8, &expected, &digest.bytes);
    }
}

test "keccak: digest halves round trip" {
    const digest = keccak256("leanvm");
    const parts = digest.halves();
    try std.testing.expect(Digest.from_halves(parts).equal(&digest));
    try std.testing.expectEqual(digest.words()[2], parts[1].c0);
    try std.testing.expect(!digest.equal(&Digest.zero));
}

test "keccak: the permutation matches upstream on the bulk vectors" {
    const gpa = std.testing.allocator;
    const bytes = try vectors.read(gpa, "generated/primitives/keccak/permutations.bin");
    defer gpa.free(bytes);

    // Records of two states: the input of Keccak-f and its output.
    const record_bytes = 2 * state_lanes * 8;
    try std.testing.expectEqual(256 * record_bytes, bytes.len);
    for (0..256) |record| {
        var state: [state_lanes]u64 = undefined;
        var expected: [state_lanes]u64 = undefined;
        const input = bytes[record * record_bytes ..][0 .. state_lanes * 8];
        const output = bytes[record * record_bytes + state_lanes * 8 ..][0 .. state_lanes * 8];
        for (0..state_lanes) |lane| {
            state[lane] = std.mem.readInt(u64, input[lane * 8 ..][0..8], .little);
            expected[lane] = std.mem.readInt(u64, output[lane * 8 ..][0..8], .little);
        }
        keccak_f(&state);
        try std.testing.expectEqualSlices(u64, &expected, &state);
    }
}

test "keccak: keccak256 matches upstream on every prefix of the stream" {
    const gpa = std.testing.allocator;
    const stream = try vectors.read(gpa, "generated/primitives/keccak/stream.bin");
    defer gpa.free(stream);
    const hashes = try vectors.read(gpa, "generated/primitives/keccak/hashes.bin");
    defer gpa.free(hashes);

    try std.testing.expectEqual(700, stream.len);
    try std.testing.expectEqual((stream.len + 1) * digest_bytes, hashes.len);
    for (0..stream.len + 1) |length| {
        const digest = keccak256(stream[0..length]);
        const expected = hashes[length * digest_bytes ..][0..digest_bytes];
        try std.testing.expectEqualSlices(u8, expected, &digest.bytes);
    }
}
