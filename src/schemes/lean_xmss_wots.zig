//! The one-time signature of leanXMSS, WOTS+C: `v` hash chains of `w - 1` steps, and a
//! target-sum code in place of the Winternitz checksum.
//!
//! The message digest of key `e` is `Keccak-256(R | P | root | FRAME | M | BE32(e))`, its first
//! `n` bytes read as `v` digits of `log2 w` bits, most significant first within a byte. It is a
//! codeword when they sum to `T`. The signer grinds the randomizer `R` until it is, one
//! permutation a trial.
//!
//! Upstream: `crates/lean_xmss/src/wots.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const keccak = @import("../keccak.zig");
const hash = @import("lean_xmss_hash.zig");
const xmss = @import("lean_xmss.zig");
const assert = stdx.assert;
const Hasher = keccak.Hasher;
const Digest = hash.Digest;
const PublicParam = hash.PublicParam;
const SecretKey = hash.SecretKey;
const SkPrf = hash.SkPrf;
const Randomizer = xmss.Randomizer;
const LeafIndex = xmss.LeafIndex;

const chains = xmss.chains;
const chain_length = xmss.chain_length;
const digit_bits = xmss.digit_bits;
const hash_bytes = hash.hash_bytes;

/// The signed context: `leanXMSS:160-v1`, then 3 zero bytes, as long as leanSPHINCS's.
/// Upstream: `CONTEXT`.
pub const context: *const [18]u8 = "leanXMSS:160-v1\x00\x00\x00";
/// FIPS 205's pure framing, `0 | len(CONTEXT) | CONTEXT`. Upstream: `FRAME`.
pub const frame = keccak.frame(context);
/// Bytes of the message digest's input `R | P | root | FRAME | M | BE32(e)`: one block.
/// Upstream: `DIGEST_INPUT_LEN`.
pub const digest_input_bytes = xmss.randomizer_bytes + hash.public_param_bytes + hash_bytes +
    frame.len + xmss.message_bytes + 4;

const low_bits_u64: u64 = 0x5555_5555_5555_5555;
const low_bits_u32: u64 = 0x0000_0000_5555_5555;
const high_bits_u32: u64 = 0x0000_0000_AAAA_AAAA;

comptime {
    assert(digit_bits == 2);
    assert(digit_bits * chains == 8 * hash_bytes);
    assert(xmss.target_sum < chains * (chain_length - 1));
    assert(digest_input_bytes == 124);
    assert(digest_input_bytes < keccak.rate_bytes);
    assert(xmss.randomizer_bytes == 20);
    assert(@popCount(low_bits_u64) == 32);
    assert(@popCount(low_bits_u32) == 16);
}

/// The starts of the `v` chains of key `e`. Upstream: `wots_secrets`.
pub fn wots_secrets(
    public_parameter: *const PublicParam,
    seed: *const SecretKey,
    leaf_index: LeafIndex,
    out: *[chains]Digest,
) void {
    const a = hash.adrs(.{ .typ = hash.adrs_wots_prf, .keypair = leaf_index });
    hash.secrets(public_parameter, seed, &a, out);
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

/// The address of the step of chain `chain_index` of key `leaf_index` from `position`.
/// Upstream: `chain_adrs`.
pub fn chain_adrs(leaf_index: LeafIndex, chain_index: u32, position: u32) hash.Adrs {
    assert(chain_index < chains);
    assert(position < chain_length - 1);
    return hash.adrs(.{
        .typ = hash.adrs_chain,
        .keypair = leaf_index,
        .word2 = chain_index,
        .word3 = position,
    });
}

/// The address of key `leaf_index`'s one-time public key. Upstream: `wots_pk_adrs`.
pub fn wots_pk_adrs(leaf_index: LeafIndex) hash.Adrs {
    const a = hash.adrs(.{ .typ = hash.adrs_wots_pk, .keypair = leaf_index });
    assert(a[9] == hash.adrs_wots_pk);
    assert(std.mem.readInt(u32, a[10..14], .big) == leaf_index);
    return a;
}

/// One step of chain `chain_index` of key `leaf_index`, from `position` to `position + 1`.
/// Upstream: `chain_step`.
pub fn chain_step(
    public_parameter: *const PublicParam,
    leaf_index: LeafIndex,
    chain_index: u32,
    position: u32,
    value: *const Digest,
) Digest {
    const a = chain_adrs(leaf_index, chain_index, position);
    return hash.th(public_parameter, &a, value);
}

/// `walk.steps` steps of chain `walk.chain` of key `leaf_index` from `walk.start`.
/// Upstream: `chain`.
pub fn chain(
    public_parameter: *const PublicParam,
    leaf_index: LeafIndex,
    walk: ChainWalk,
    value: Digest,
) Digest {
    assert(walk.chain < chains);
    assert(walk.start + walk.steps < chain_length);
    var current = value;
    for (walk.start..walk.start + walk.steps) |from| {
        current = chain_step(public_parameter, leaf_index, walk.chain, @intCast(from), &current);
    }
    return current;
}

/// The Merkle leaf of key `leaf_index`, its one-time public key: `Th` over its `v` chain ends.
/// Upstream: `wots_pk`.
pub fn wots_pk(
    public_parameter: *const PublicParam,
    leaf_index: LeafIndex,
    ends: *const [chains]Digest,
) Digest {
    const a = wots_pk_adrs(leaf_index);
    const payload = std.mem.sliceAsBytes(ends);
    assert(payload.len == chains * hash_bytes);
    return hash.th(public_parameter, &a, payload);
}

/// Inputs to `digest_input` and `message_digest`.
pub const DigestInputs = struct {
    randomizer: *const Randomizer,
    public_param: *const PublicParam,
    root: *const Digest,
    leaf_index: LeafIndex,
    message: *const xmss.Message,
};

/// The digest's input of key `e`, `R | P | root | FRAME | M | BE32(e)`.
/// Upstream: `digest_input`.
pub fn digest_input(inputs: DigestInputs) [digest_input_bytes]u8 {
    var out: [digest_input_bytes]u8 = undefined;
    var at: u32 = 0;
    const parts = [_][]const u8{
        inputs.randomizer,
        inputs.public_param,
        inputs.root,
        &frame,
        inputs.message,
    };
    for (parts) |part| {
        @memcpy(out[at..][0..part.len], part);
        at += @intCast(part.len);
    }
    std.mem.writeInt(u32, out[at..][0..4], inputs.leaf_index, .big);
    at += 4;
    assert(at == digest_input_bytes);
    assert(out[0] == inputs.randomizer[0]);
    return out;
}

/// The message digest of key `e`, `Keccak-256(R | P | root | FRAME | M | BE32(e))`, all 32 bytes.
/// Upstream: `message_digest`.
pub fn message_digest(inputs: DigestInputs) keccak.Digest {
    const input = digest_input(inputs);
    assert(input.len == digest_input_bytes);
    return keccak.keccak256(&input);
}

/// The randomizer `base + trial`, both big endian, modulo `2^(8 * 20)`.
/// Upstream: `randomizer_plus`.
pub fn randomizer_plus(base: *const Randomizer, trial: u64) Randomizer {
    const high_base = std.mem.readInt(u32, base[0..4], .big);
    const low_base = std.mem.readInt(u128, base[4..20], .big);
    const added = @addWithOverflow(low_base, @as(u128, trial));
    const high = high_base +% @as(u32, added[1]);
    var out: Randomizer = undefined;
    std.mem.writeInt(u32, out[0..4], high, .big);
    std.mem.writeInt(u128, out[4..20], added[0], .big);
    if (trial == 0) assert(std.mem.eql(u8, &out, base));
    return out;
}

/// The `v` digits of the digest's first `n` bytes, codeword or not, most significant first:
/// digit `4 b + k` is `(byte_b >> (6 - 2 k)) & 3`. Upstream: `digits`.
pub fn digits(digest: *const keccak.Digest) [chains]u8 {
    var result: [chains]u8 = undefined;
    for (&result, 0..) |*digit, i| {
        const shift: u3 = @intCast(6 - 2 * (i % 4));
        digit.* = (digest.bytes[i / 4] >> shift) & 3;
    }
    assert(result.len == chains);
    assert(result[0] == digest.bytes[0] >> 6);
    return result;
}

/// The digest's `v` digits, if they sum to `T`. Upstream: `codeword`.
pub fn codeword(digest: *const keccak.Digest) ?[chains]u8 {
    const result = digits(digest);
    var sum: u32 = 0;
    for (result) |digit| sum += digit;
    assert(sum <= chains * (chain_length - 1));
    if (sum != xmss.target_sum) return null;
    return result;
}

/// Whether the first 20 bytes of `state` form a codeword: their 2-bit digits sum to `target_sum`.
fn is_codeword_state(state: *const keccak.State) bool {
    const s0 = state[0];
    const s1 = state[1];
    const s2 = state[2];
    const low: u32 = @popCount(s0 & low_bits_u64) + @popCount(s1 & low_bits_u64) +
        @popCount(s2 & low_bits_u32);
    const high: u32 = @popCount(s0 & ~low_bits_u64) + @popCount(s1 & ~low_bits_u64) +
        @popCount(s2 & high_bits_u32);
    assert(low <= chains);
    assert(high <= chains);
    return low + 2 * high == xmss.target_sum;
}

/// The least `trial` below `randomizer_trials_max` whose randomizer `base + trial`, at the front
/// of `template` (the padded input state with `R = 0`), makes the digest a codeword.
/// Upstream: `least_trial`.
fn least_trial(template: *const keccak.State, base: *const Randomizer) ?u64 {
    assert(template[0] == 0);
    assert(template[1] == 0);
    var trial: u64 = 0;
    while (trial < xmss.randomizer_trials_max) : (trial += 1) {
        const r = randomizer_plus(base, trial);
        var state = template.*;
        state[0] ^= std.mem.readInt(u64, r[0..8], .little);
        state[1] ^= std.mem.readInt(u64, r[8..16], .little);
        state[2] ^= std.mem.readInt(u32, r[16..20], .little);
        keccak.keccak_f(&state);
        if (is_codeword_state(&state)) return trial;
    }
    assert(trial == xmss.randomizer_trials_max);
    return null;
}

/// The value of each chain of key `leaf_index` at its digit's position. Upstream: `wots_open`.
pub fn wots_open(
    public_parameter: *const PublicParam,
    seed: *const SecretKey,
    leaf_index: LeafIndex,
    codeword_digits: *const [chains]u8,
    values: *[chains]Digest,
) void {
    var start_values: [chains]Digest = undefined;
    wots_secrets(public_parameter, seed, leaf_index, &start_values);
    for (values, &start_values, codeword_digits, 0..) |*value, start, digit, i| {
        assert(digit < chain_length);
        const walk: ChainWalk = .{ .chain = @intCast(i), .start = 0, .steps = digit };
        value.* = chain(public_parameter, leaf_index, walk, start);
    }
    std.crypto.secureZero(u8, std.mem.sliceAsBytes(&start_values));
}

/// Each chain's end, from the value at its digit's position. Upstream: `chain_ends`.
pub fn chain_ends(
    public_parameter: *const PublicParam,
    leaf_index: LeafIndex,
    codeword_digits: *const [chains]u8,
    values: *const [chains]Digest,
    ends: *[chains]Digest,
) void {
    for (ends, values, codeword_digits, 0..) |*end, value, digit, i| {
        assert(digit < chain_length);
        const walk: ChainWalk = .{
            .chain = @intCast(i),
            .start = digit,
            .steps = chain_length - 1 - digit,
        };
        end.* = chain(public_parameter, leaf_index, walk, value);
    }
    assert(ends.len == chains);
}

/// What `wots_sign` signs, and under which key.
pub const SignInputs = struct {
    public_param: *const PublicParam,
    root: *const Digest,
    seed: *const SecretKey,
    sk_prf: *const SkPrf,
    leaf_index: LeafIndex,
    message: *const xmss.Message,
};

/// `Ots.sign`: the randomizer of the least admissible trial `R_0 + c`, `R_0` the
/// `first_randomizer`, and the chain value each digit opens. Upstream: `wots_sign`.
pub fn wots_sign(inputs: SignInputs, signature: *xmss.Signature) void {
    const base = hash.first_randomizer(
        inputs.sk_prf,
        inputs.public_param,
        inputs.leaf_index,
        inputs.message,
    );
    const zero_r: Randomizer = @splat(0);
    const input = digest_input(.{
        .randomizer = &zero_r,
        .public_param = inputs.public_param,
        .root = inputs.root,
        .leaf_index = inputs.leaf_index,
        .message = inputs.message,
    });
    var stream: Hasher = undefined;
    stream.init();
    stream.update(&input);
    var template: keccak.State = undefined;
    stream.final_state(&template);
    const trial = least_trial(&template, &base);
    assert(trial != null);
    signature.randomizer = randomizer_plus(&base, trial.?);

    const digest = message_digest(.{
        .randomizer = &signature.randomizer,
        .public_param = inputs.public_param,
        .root = inputs.root,
        .leaf_index = inputs.leaf_index,
        .message = inputs.message,
    });
    const codeword_digits = codeword(&digest);
    assert(codeword_digits != null);
    wots_open(
        inputs.public_param,
        inputs.seed,
        inputs.leaf_index,
        &codeword_digits.?,
        &signature.chain_values,
    );
}

/// `Ots.leaf`: the leaf a claimed signature recovers, or null if the digest is not a codeword.
/// Upstream: `wots_leaf`.
pub fn wots_leaf(
    inputs: DigestInputs,
    values: *const [chains]Digest,
) ?Digest {
    const digest = message_digest(inputs);
    const codeword_digits = codeword(&digest) orelse return null;
    var ends: [chains]Digest = undefined;
    chain_ends(inputs.public_param, inputs.leaf_index, &codeword_digits, values, &ends);
    return wots_pk(inputs.public_param, inputs.leaf_index, &ends);
}

/// The leaf of `leaf_index`, from the seed: what key generation spends its hashes on.
/// Upstream: `one_key_leaf`, `wots_public_leaves`.
pub fn wots_public_leaf(
    public_parameter: *const PublicParam,
    seed: *const SecretKey,
    leaf_index: LeafIndex,
) Digest {
    var ends: [chains]Digest = undefined;
    wots_secrets(public_parameter, seed, leaf_index, &ends);
    for (&ends, 0..) |*end, i| {
        const walk: ChainWalk = .{ .chain = @intCast(i), .start = 0, .steps = chain_length - 1 };
        end.* = chain(public_parameter, leaf_index, walk, end.*);
    }
    const leaf = wots_pk(public_parameter, leaf_index, &ends);
    std.crypto.secureZero(u8, std.mem.sliceAsBytes(&ends));
    return leaf;
}

// Upstream: `crates/lean_xmss/src/wots.rs:256`, `sign_takes_the_least_trial`.
test "xmss: sign takes the least trial and randomizer_plus carries" {
    const seed: SecretKey = @splat(7);
    const kv = hash.key_values(&seed, xmss.LeafRange.all);
    const root: Digest = @splat(0x5a);
    const e: LeafIndex = 5;
    var message: xmss.Message = @splat(0);
    std.mem.writeInt(u32, message[0..4], 1716, .little);
    const base = hash.first_randomizer(&kv.sk_prf, &kv.public_param, e, &message);

    var least: ?u64 = null;
    var batch_hits: u32 = 0;
    var trial: u64 = 0;
    while (least == null or trial < (least.? / 64 + 1) * 64) : (trial += 1) {
        const r = randomizer_plus(&base, trial);
        const d = message_digest(.{
            .randomizer = &r,
            .public_param = &kv.public_param,
            .root = &root,
            .leaf_index = e,
            .message = &message,
        });
        if (codeword(&d) != null) {
            if (least == null) least = trial;
            batch_hits += 1;
        }
    }
    try std.testing.expect(batch_hits >= 2);
    const expected = randomizer_plus(&base, least.?);
    var signature: xmss.Signature = undefined;
    wots_sign(.{
        .public_param = &kv.public_param,
        .root = &root,
        .seed = &seed,
        .sk_prf = &kv.sk_prf,
        .leaf_index = e,
        .message = &message,
    }, &signature);
    try std.testing.expectEqualSlices(u8, &expected, &signature.randomizer);

    // First randomizer binds the leaf index.
    const msg0: xmss.Message = @splat(0);
    try std.testing.expect(!std.mem.eql(
        u8,
        &hash.first_randomizer(&kv.sk_prf, &kv.public_param, e, &msg0),
        &hash.first_randomizer(&kv.sk_prf, &kv.public_param, e + 1, &msg0),
    ));

    // `randomizer_plus` carries across its 128-bit word and wraps at 2^160.
    var all_ff: Randomizer = @splat(0xff);
    var one: Randomizer = @splat(0);
    one[xmss.randomizer_bytes - 1] = 1;
    try std.testing.expectEqualSlices(u8, &one, &randomizer_plus(&all_ff, 2));
    all_ff[0..4].* = .{ 0, 0, 0, 7 };
    var carried: Randomizer = @splat(0);
    carried[3] = 8;
    try std.testing.expectEqualSlices(u8, &carried, &randomizer_plus(&all_ff, 1));
}
