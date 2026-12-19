//! The one-time signature of leanSPHINCS: `v` hash chains of `w - 1` steps, and the target-sum
//! code that replaces the Winternitz checksum (WOTS+C), hashed as FIPS 205's WOTS+ is (section 5).
//!
//! Upstream: `crates/lean_sphincs/src/wots.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const keccak = @import("../keccak.zig");
const hash = @import("lean_sphincs_hash.zig");
const sphincs = @import("lean_sphincs.zig");
const assert = stdx.assert;
const Hasher = keccak.Hasher;
const Adrs = hash.Adrs;
const Digest = hash.Digest;
const PkSeed = hash.PkSeed;
const ExpandedKey = sphincs.ExpandedKey;

const chains = sphincs.chains;
const chain_length = sphincs.chain_length;
const digit_bits = sphincs.digit_bits;
const hash_bytes = hash.hash_bytes;

/// Bytes of the encoding's input `P | ADRSc(layer, tree, ENCODING, leaf) | M | counter`.
/// Upstream: `ENCODING_INPUT_LEN`.
pub const encoding_input_bytes = hash.prefix_bytes + hash_bytes + sphincs.counter_bytes;

comptime {
    assert(digit_bits == 4);
    assert(2 * hash_bytes == chains);
    assert(digit_bits * chains == 8 * hash_bytes);
    assert(sphincs.target_sum < chains * (chain_length - 1));
    assert(sphincs.max_attempts == 1 << 32);
    assert(encoding_input_bytes == 66);
    assert(encoding_input_bytes < keccak.rate_bytes);
}

/// A one-time key of the hypertree: its layer, counted from the bottom, its tree on that layer,
/// and its leaf in that tree. Upstream: `OtsKey`.
pub const OtsKey = struct {
    layer: u32,
    tree: u64,
    leaf: u32,

    /// The key of `layer` on the way from bottom leaf `index` up: the bits below the layer
    /// dropped, the rest split into a tree and a leaf. Upstream: `OtsKey::of_index`.
    pub fn of_index(layer: u32, index: u64) OtsKey {
        assert(layer < sphincs.layers);
        assert(index < 1 << sphincs.height_total);
        var bits_below: u32 = 0;
        for (sphincs.layer_heights[0..layer]) |height| bits_below += height;
        assert(bits_below < sphincs.height_total);
        const height = sphincs.layer_heights[layer];
        const rest = index >> @intCast(bits_below);
        const leaf: u32 = @intCast(rest & ((@as(u64, 1) << @intCast(height)) - 1));
        const result: OtsKey = .{ .layer = layer, .tree = rest >> @intCast(height), .leaf = leaf };
        if (layer == sphincs.layers - 1) assert(result.tree == 0);
        return result;
    }

    /// `ADRSc(layer, tree, typ, leaf, word2, word3)`. Upstream: `OtsKey::adrs`.
    pub fn adrs(key: OtsKey, fields: struct { typ: u8, word2: u32 = 0, word3: u32 = 0 }) Adrs {
        assert(key.layer < sphincs.layers);
        assert(key.leaf < @as(u32, 1) << @intCast(sphincs.layer_heights[key.layer]));
        return keccak.adrs(.{
            .layer = @intCast(key.layer),
            .tree = key.tree,
            .typ = fields.typ,
            .keypair = key.leaf,
            .word2 = fields.word2,
            .word3 = fields.word3,
        });
    }
};

/// The starts of the `v` chains of a one-time key, into `out`. Upstream: `wots_secrets`.
fn wots_secrets(secret_key: *const ExpandedKey, key: OtsKey, out: *[chains]Digest) void {
    const a = key.adrs(.{ .typ = hash.adrs_wots_prf });
    hash.secrets(&secret_key.pk_seed, &secret_key.sk_seed, &a, out);
    assert(out.len == chains);
    assert(a[9] == hash.adrs_wots_prf);
}

/// Where a walk on a chain starts and how far it goes.
pub const ChainWalk = struct {
    /// The chain. Upstream: `i`.
    chain: u32,
    start: u32,
    steps: u32,
};

/// One step of chain `chain_index`, from `position` to `position + 1`. Upstream: `chain_step`.
pub fn chain_step(
    pk_seed: *const PkSeed,
    key: OtsKey,
    chain_index: u32,
    position: u32,
    value: *const Digest,
) Digest {
    assert(chain_index < chains);
    assert(position < chain_length - 1);
    const a = key.adrs(.{ .typ = hash.adrs_chain, .word2 = chain_index, .word3 = position });
    return hash.th(pk_seed, &a, value);
}

/// `walk.steps` steps of chain `walk.chain` from `walk.start`. Upstream: `chain`.
pub fn chain(pk_seed: *const PkSeed, key: OtsKey, walk: ChainWalk, value: Digest) Digest {
    assert(walk.chain < chains);
    assert(walk.start + walk.steps < chain_length);
    var current = value;
    for (walk.start..walk.start + walk.steps) |from| {
        current = chain_step(pk_seed, key, walk.chain, @intCast(from), &current);
    }
    return current;
}

/// The one-time public key, the Merkle leaf: `Th` over its chain ends. Upstream: `wots_pk`.
pub fn wots_pk(pk_seed: *const PkSeed, key: OtsKey, ends: *const [chains]Digest) Digest {
    const a = key.adrs(.{ .typ = hash.adrs_wots_pk });
    const payload = std.mem.sliceAsBytes(ends);
    assert(payload.len == chains * hash_bytes);
    return hash.th(pk_seed, &a, payload);
}

/// The encoding's input, the counter big endian. Upstream: `encoding_input`.
pub fn encoding_input(
    pk_seed: *const PkSeed,
    key: OtsKey,
    message: *const Digest,
    counter: u32,
) [encoding_input_bytes]u8 {
    var out: [encoding_input_bytes]u8 = undefined;
    out[0..hash_bytes].* = pk_seed.*;
    out[hash_bytes..hash.prefix_bytes].* = key.adrs(.{ .typ = hash.adrs_encoding });
    out[hash.prefix_bytes..][0..hash_bytes].* = message.*;
    std.mem.writeInt(u32, out[hash.prefix_bytes + hash_bytes ..][0..4], counter, .big);
    assert(out[0] == pk_seed[0]);
    assert(out.len == encoding_input_bytes);
    return out;
}

/// The encoding, `Keccak-256` of `encoding_input`, all 32 bytes. Upstream: `encoding`.
pub fn encoding(
    pk_seed: *const PkSeed,
    key: OtsKey,
    message: *const Digest,
    counter: u32,
) keccak.Digest {
    const input = encoding_input(pk_seed, key, message, counter);
    assert(input.len == encoding_input_bytes);
    return keccak.keccak256(&input);
}

/// The `v` digits of the first `n` bytes, codeword or not, most significant first:
/// digit `2 b + k` is `(byte_b >> (4 - 4 k)) & 15`. Upstream: `digits`.
pub fn digits(digest: *const keccak.Digest) [chains]u8 {
    var result: [chains]u8 = undefined;
    for (&result, 0..) |*digit, i| {
        const shift: u3 = @intCast(4 - 4 * (i % 2));
        digit.* = (digest.bytes[i / 2] >> shift) & 15;
    }
    assert(result.len == chains);
    assert(result[0] == digest.bytes[0] >> 4);
    return result;
}

/// The digits, if they sum to `target_sum`. Upstream: `codeword`.
pub fn codeword(digest: *const keccak.Digest) ?[chains]u8 {
    const x = digits(digest);
    var sum: u32 = 0;
    for (x) |d| sum += d;
    assert(sum <= chains * (chain_length - 1));
    if (sum != sphincs.target_sum) return null;
    return x;
}

/// Sum of all 16 nibbles in `word`.
fn nibble_sum_u64(word: u64) u32 {
    const mask: u64 = 0x0F0F_0F0F_0F0F_0F0F;
    const per_byte = (word & mask) + ((word >> 4) & mask);
    const total: u32 = @intCast((per_byte *% 0x0101_0101_0101_0101) >> 56);
    assert(total <= 16 * 15);
    assert(total >= @as(u32, @truncate(word & 0x0F)));
    return total;
}

/// Whether the first 20 bytes of `state` have 40 4-bit digits summing to `target_sum`.
fn is_codeword_state(state: *const keccak.State) bool {
    const sum = nibble_sum_u64(state[0]) + nibble_sum_u64(state[1]) +
        nibble_sum_u64(state[2] & 0xFFFF_FFFF);
    assert(sum <= chains * (chain_length - 1));
    return sum == sphincs.target_sum;
}

/// The least counter below `max_attempts` whose encoding is a codeword.
fn least_counter(
    pk_seed: *const PkSeed,
    key: OtsKey,
    message: *const Digest,
) ?u32 {
    const input = encoding_input(pk_seed, key, message, 0);
    var stream: Hasher = undefined;
    stream.init();
    stream.update(&input);
    var template: keccak.State = undefined;
    stream.final_state(&template);
    // Counter bytes sit at offsets 62..66: high 2 bytes of lane 7, low 2 bytes of lane 8.
    assert(hash.prefix_bytes + hash_bytes == 62);
    var counter: u64 = 0;
    while (counter < sphincs.max_attempts) : (counter += 1) {
        const c: u32 = @intCast(counter);
        const be = std.mem.nativeToBig(u32, c);
        const b: [4]u8 = @bitCast(be);
        var state = template;
        state[7] ^= (@as(u64, b[0]) << 48) | (@as(u64, b[1]) << 56);
        state[8] ^= @as(u64, b[2]) | (@as(u64, b[3]) << 8);
        keccak.keccak_f(&state);
        if (is_codeword_state(&state)) return c;
    }
    assert(counter == sphincs.max_attempts);
    return null;
}

/// The value of each chain at its digit's position. Upstream: `wots_open`.
pub fn wots_open(
    secret_key: *const ExpandedKey,
    key: OtsKey,
    x: *const [chains]u8,
    values: *[chains]Digest,
) void {
    var starts: [chains]Digest = undefined;
    wots_secrets(secret_key, key, &starts);
    for (values, &starts, x, 0..) |*value, start, digit, i| {
        assert(digit < chain_length);
        const walk: ChainWalk = .{ .chain = @intCast(i), .start = 0, .steps = digit };
        value.* = chain(&secret_key.pk_seed, key, walk, start);
    }
    std.crypto.secureZero(u8, std.mem.sliceAsBytes(&starts));
}

/// Each chain's end, from the value at its digit's position. Upstream: `chain_ends`.
pub fn chain_ends(
    pk_seed: *const PkSeed,
    key: OtsKey,
    x: *const [chains]u8,
    values: *const [chains]Digest,
    ends: *[chains]Digest,
) void {
    for (ends, values, x, 0..) |*end, value, digit, i| {
        assert(digit < chain_length);
        const walk: ChainWalk = .{
            .chain = @intCast(i),
            .start = digit,
            .steps = chain_length - 1 - digit,
        };
        end.* = chain(pk_seed, key, walk, value);
    }
    assert(ends.len == chains);
}

/// `Wots.sign`: the least admissible counter and the chain value each digit opens.
/// Upstream: `wots_sign`.
pub fn wots_sign(
    secret_key: *const ExpandedKey,
    key: OtsKey,
    message: *const Digest,
    signature: *sphincs.LayerSignature,
) void {
    const pk_seed = &secret_key.pk_seed;
    const counter = least_counter(pk_seed, key, message);
    assert(counter != null);
    signature.counter = counter.?;
    const d = encoding(pk_seed, key, message, signature.counter);
    const x = codeword(&d);
    assert(x != null);
    wots_open(secret_key, key, &x.?, &signature.wots);
}

/// `Wots.leaf`: the one-time public key a claimed signature recovers, and its codeword in `x_out`,
/// or null if its counter is not admissible for the message. Upstream: `wots_leaf`.
pub fn wots_leaf(
    pk_seed: *const PkSeed,
    key: OtsKey,
    message: *const Digest,
    signature: *const sphincs.LayerSignature,
    x_out: *[chains]u8,
) ?Digest {
    assert(key.layer < sphincs.layers);
    const d = encoding(pk_seed, key, message, signature.counter);
    x_out.* = codeword(&d) orelse return null;
    var ends: [chains]Digest = undefined;
    chain_ends(pk_seed, key, x_out, &signature.wots, &ends);
    return wots_pk(pk_seed, key, &ends);
}

/// `wots_pkGen`: the leaf of a one-time key, from the secret key. Upstream: `wots_public_leaves`.
pub fn wots_public_leaf(secret_key: *const ExpandedKey, key: OtsKey) Digest {
    assert(key.layer < sphincs.layers);
    var ends: [chains]Digest = undefined;
    wots_secrets(secret_key, key, &ends);
    for (&ends, 0..) |*end, i| {
        const walk: ChainWalk = .{ .chain = @intCast(i), .start = 0, .steps = chain_length - 1 };
        end.* = chain(&secret_key.pk_seed, key, walk, end.*);
    }
    const leaf = wots_pk(&secret_key.pk_seed, key, &ends);
    std.crypto.secureZero(u8, std.mem.sliceAsBytes(&ends));
    return leaf;
}
