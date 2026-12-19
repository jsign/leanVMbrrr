//! leanXMSS over Keccak-256: one XMSS tree of height 32 over WOTS+C keys, as specified in
//! <https://github.com/ethereum/lean-xmss>, so a key signs at `2^32` leaf indices. A public key
//! is 40 bytes, `P | root`. A signature is 2264 bytes: its 4-byte big-endian leaf index, the
//! randomizer, the chain values and the path. A verification is 114 Keccak-256 calls, 126
//! permutations.
//!
//! `key_gen` builds the specification's key, hashing every one of its `2^32` one-time keys.
//! `ExpandedSecretKey.init_pruned` builds a key over a `LeafRange` only, for testnets and custom
//! setups: its public key is not the specification's.
//!
//! Nothing here allocates: the caller owns the `ExpandedSecretKey` and the `tree` storage sized by
//! `tree.storage_nodes(leaves)`.
//!
//! Upstream: `crates/lean_xmss/src/lib.rs`, `crates/lean_xmss/src/scheme.rs`,
//! `crates/lean_xmss/src/reference.rs`.

const std = @import("std");
const builtin = @import("builtin");
const stdx = @import("../stdx.zig");
const keccak = @import("../keccak.zig");
const assert = stdx.assert;

pub const hash = @import("lean_xmss_hash.zig");
pub const wots = @import("lean_xmss_wots.zig");
pub const tree = @import("lean_xmss_tree.zig");

pub const Digest = hash.Digest;
pub const PublicParam = hash.PublicParam;
pub const SecretKey = hash.SecretKey;
pub const SkPrf = hash.SkPrf;
pub const secret_key_bytes = hash.secret_key_bytes;
const hash_bytes = hash.hash_bytes;

/// How many bytes in a `Message`. Upstream: `MESSAGE_LEN`.
pub const message_bytes = 40;
/// The message to be signed.
pub const Message = [message_bytes]u8;

/// The tree holds `2^32` one-time keys, and a leaf index names one.
pub const LeafIndex = u32;

/// An inclusive range of leaf indices. Upstream: `RangeInclusive<LeafIndex>`.
pub const LeafRange = struct {
    first: LeafIndex,
    last: LeafIndex,

    pub const all: LeafRange = .{ .first = 0, .last = std.math.maxInt(LeafIndex) };

    pub fn valid(range: LeafRange) bool {
        return range.first <= range.last;
    }

    pub fn contains(range: LeafRange, leaf_index: LeafIndex) bool {
        return range.first <= leaf_index and leaf_index <= range.last;
    }
};

/// The randomizer a message digest is computed under. Upstream: `RANDOMIZER_LEN`.
pub const randomizer_bytes = hash_bytes;
pub const Randomizer = [randomizer_bytes]u8;

/// `w`: the size of a digit, in bits. Upstream: `W`.
pub const digit_bits = 2;
/// `2^w`: one more than the steps of a hash chain. Upstream: `CHAIN_LEN`.
pub const chain_length = 1 << digit_bits;
/// `v`: the chains of a one-time key, one per digit of the digest's first `n` bytes.
/// Upstream: `V`.
pub const chains = 8 * hash_bytes / digit_bits;
/// `T`: the sum of the `v` digits of every codeword. Above the mean, so verification walks fewer
/// chain steps. Upstream: `TARGET_SUM`.
pub const target_sum = 160;
/// Chain steps one verification walks. Upstream: `CHAIN_HASHES`.
pub const chain_hashes = chains * (chain_length - 1) - target_sum;
/// Randomizers tried per signature. Upstream: `MAX_RANDOMIZER_TRIALS`.
pub const randomizer_trials_max: u64 = 1 << 32;

/// log2 of how many leaf indices a key holds: the tree's height. Upstream: `LOG_LIFETIME`.
pub const lifetime_log = 32;

/// How many bytes in a `PublicKey`: `P | root`. Upstream: `PUB_KEY_SIZE`.
pub const public_key_bytes = hash.public_param_bytes + hash_bytes;
const leaf_index_bytes = @sizeOf(LeafIndex);
/// The leaf index (big endian), the randomizer, the chain values, then the path.
/// Upstream: `SIG_SIZE`.
pub const signature_bytes =
    leaf_index_bytes + randomizer_bytes + (chains + lifetime_log) * hash_bytes;

/// Keccak-256 calls of one verification. Upstream: `VERIFY_CALLS`.
pub const verify_calls = 1 + chain_hashes + 1 + lifetime_log;

/// Permutations of one verification: the message digest, the chains, the one-time leaf and the
/// path. Upstream: `VERIFY_PERMUTATIONS`.
pub const verify_permutations = keccak.permutations(wots.digest_input_bytes) +
    chain_hashes * hash.blocks(hash_bytes) + hash.blocks(chains * hash_bytes) +
    lifetime_log * hash.blocks(2 * hash_bytes);

comptime {
    assert(chains == 80);
    assert(target_sum < chains * (chain_length - 1));
    assert(public_key_bytes == 40);
    assert(signature_bytes == 2264);
    assert(verify_calls == 114);
    assert(verify_permutations == 126);
    // A leaf index is a leaf of the tree.
    assert(lifetime_log == 8 * leaf_index_bytes);
    // The public key in memory is its wire encoding `P | root`, ordered as its bytes.
    assert(@sizeOf(PublicKey) == public_key_bytes);
    assert(@alignOf(PublicKey) == 1);
    assert(@offsetOf(PublicKey, "public_param") == 0);
    assert(@offsetOf(PublicKey, "merkle_root") == hash.public_param_bytes);
}

/// A leanXMSS public key: a public parameter and a Merkle root, ordered as its bytes `P | root`.
/// Upstream: `LeanXmssPublicKey`.
pub const PublicKey = extern struct {
    public_param: PublicParam,
    merkle_root: Digest,

    pub fn to_bytes(public_key: *const PublicKey) [public_key_bytes]u8 {
        const result: [public_key_bytes]u8 = std.mem.asBytes(public_key).*;
        assert(std.mem.eql(u8, result[0..hash_bytes], &public_key.public_param));
        assert(std.mem.eql(u8, result[hash_bytes..], &public_key.merkle_root));
        return result;
    }

    pub fn from_bytes(bytes: *const [public_key_bytes]u8) PublicKey {
        const result: PublicKey = .{
            .public_param = bytes[0..hash_bytes].*,
            .merkle_root = bytes[hash_bytes..].*,
        };
        assert(std.mem.eql(u8, &result.to_bytes(), bytes));
        return result;
    }

    pub fn equal(a: *const PublicKey, b: *const PublicKey) bool {
        return a.order(b) == .eq;
    }

    /// The order of the encodings: by `P`, then by the root.
    pub fn order(a: *const PublicKey, b: *const PublicKey) std.math.Order {
        const result = std.mem.order(u8, std.mem.asBytes(a), std.mem.asBytes(b));
        const params_equal = std.mem.eql(u8, &a.public_param, &b.public_param);
        const roots_equal = std.mem.eql(u8, &a.merkle_root, &b.merkle_root);
        assert((result == .eq) == (params_equal and roots_equal));
        return result;
    }
};

/// A leanXMSS signature, at one leaf index. Upstream: `LeanXmssSignature`.
pub const Signature = struct {
    leaf_index: LeafIndex,
    randomizer: Randomizer,
    chain_values: [chains]Digest,
    path: [lifetime_log]Digest,

    pub fn to_bytes(signature: *const Signature, target: *[signature_bytes]u8) void {
        std.mem.writeInt(LeafIndex, target[0..leaf_index_bytes], signature.leaf_index, .big);
        var at: u32 = leaf_index_bytes;
        target[at..][0..randomizer_bytes].* = signature.randomizer;
        at += randomizer_bytes;
        const chains_len = chains * hash_bytes;
        @memcpy(target[at..][0..chains_len], std.mem.sliceAsBytes(&signature.chain_values));
        at += chains_len;
        const path_len = lifetime_log * hash_bytes;
        @memcpy(target[at..][0..path_len], std.mem.sliceAsBytes(&signature.path));
        at += path_len;
        assert(at == signature_bytes);
        assert(std.mem.readInt(LeafIndex, target[0..4], .big) == signature.leaf_index);
    }

    /// Every string of `signature_bytes` bytes decodes, and encodes back to itself.
    pub fn from_bytes(target: *Signature, bytes: *const [signature_bytes]u8) void {
        target.leaf_index = std.mem.readInt(LeafIndex, bytes[0..leaf_index_bytes], .big);
        var at: u32 = leaf_index_bytes;
        target.randomizer = bytes[at..][0..randomizer_bytes].*;
        at += randomizer_bytes;
        const chains_len = chains * hash_bytes;
        @memcpy(std.mem.sliceAsBytes(&target.chain_values), bytes[at..][0..chains_len]);
        at += chains_len;
        const path_len = lifetime_log * hash_bytes;
        @memcpy(std.mem.sliceAsBytes(&target.path), bytes[at..][0..path_len]);
        at += path_len;
        assert(at == signature_bytes);
        assert(target.path[lifetime_log - 1][hash_bytes - 1] == bytes[signature_bytes - 1]);
    }

    pub fn equal(a: *const Signature, b: *const Signature) bool {
        if (a.leaf_index != b.leaf_index) return false;
        if (!std.mem.eql(u8, &a.randomizer, &b.randomizer)) return false;
        const a_chains = std.mem.sliceAsBytes(&a.chain_values);
        if (!std.mem.eql(u8, a_chains, std.mem.sliceAsBytes(&b.chain_values))) return false;
        return std.mem.eql(u8, std.mem.sliceAsBytes(&a.path), std.mem.sliceAsBytes(&b.path));
    }
};

/// A `SecretKey` with its `SK.prf` and upper tree cached in caller-owned storage.
/// Upstream: `LeanXmssExpandedSecretKey`.
pub const ExpandedSecretKey = struct {
    key_seed: SecretKey,
    sk_prf: SkPrf,
    public_key: PublicKey,
    tree: tree.Tree,

    /// Builds a key over `leaves` into `storage` (`storage.len >= tree.storage_nodes(leaves).?`).
    /// Upstream: `LeanXmssExpandedSecretKey::pruned`.
    pub fn init_pruned(
        target: *ExpandedSecretKey,
        key_seed: *const SecretKey,
        leaves: LeafRange,
        storage: []Digest,
    ) error{RangeInvalid}!void {
        if (!leaves.valid()) return error.RangeInvalid;
        const kv = hash.key_values(key_seed, leaves);
        target.key_seed = key_seed.*;
        target.sk_prf = kv.sk_prf;
        target.tree.build(&kv.public_param, key_seed, leaves, storage);
        target.public_key = .{
            .public_param = kv.public_param,
            .merkle_root = target.tree.root(),
        };
        assert(target.tree.leaves.valid());
    }

    /// Builds the specification's key over all `2^32` leaves.
    pub fn init_full(
        target: *ExpandedSecretKey,
        key_seed: *const SecretKey,
        storage: []Digest,
    ) void {
        target.init_pruned(key_seed, LeafRange.all, storage) catch unreachable;
        assert(target.tree.leaves.first == 0);
        assert(target.tree.leaves.last == std.math.maxInt(LeafIndex));
    }

    /// Wipes the seed and `SK.prf`.
    pub fn wipe(secret_key: *ExpandedSecretKey) void {
        std.crypto.secureZero(u8, &secret_key.key_seed);
        std.crypto.secureZero(u8, &secret_key.sk_prf);
        assert(std.mem.allEqual(u8, &secret_key.key_seed, 0));
        assert(std.mem.allEqual(u8, &secret_key.sk_prf, 0));
    }

    fn init_from_cached(
        target: *ExpandedSecretKey,
        key_seed: *const SecretKey,
        public_key: *const PublicKey,
        leaves: LeafRange,
        cached_bytes: []const u8,
        storage: []Digest,
    ) error{CacheInvalid}!void {
        if (!leaves.valid()) return error.CacheInvalid;
        var kv = hash.key_values(key_seed, leaves);
        errdefer std.crypto.secureZero(u8, &kv.sk_prf);
        // The public parameter first: another seed or range is refused before the level hashes.
        if (!std.mem.eql(u8, &public_key.public_param, &kv.public_param)) {
            return error.CacheInvalid;
        }
        try target.tree.load(&kv.public_param, key_seed, leaves, cached_bytes, storage);
        target.key_seed = key_seed.*;
        target.sk_prf = kv.sk_prf;
        target.public_key = .{
            .public_param = kv.public_param,
            .merkle_root = target.tree.root(),
        };
        assert(std.mem.eql(u8, &target.public_key.public_param, &kv.public_param));
    }

    /// Loads a key from its seed, its public key and `cache_to_bytes`, into caller-owned
    /// `storage` (`storage.len >= tree.cache_storage_nodes(bytes).?`).
    /// Upstream: `LeanXmssExpandedSecretKey::from_cache_bytes`.
    pub fn from_cache_bytes(
        target: *ExpandedSecretKey,
        key_seed: *const SecretKey,
        public_key: *const PublicKey,
        bytes: []const u8,
        storage: []Digest,
    ) error{CacheInvalid}!void {
        if (bytes.len < 8) return error.CacheInvalid;
        const leaves: LeafRange = .{
            .first = std.mem.readInt(u32, bytes[0..4], .little),
            .last = std.mem.readInt(u32, bytes[4..8], .little),
        };
        try init_from_cached(target, key_seed, public_key, leaves, bytes[8..], storage);
        if (!target.public_key.equal(public_key)) {
            target.wipe();
            return error.CacheInvalid;
        }
        assert(target.tree.leaves.contains(leaves.first));
    }

    /// How many bytes `cache_to_bytes` writes for this key.
    pub fn cache_bytes(secret_key: *const ExpandedSecretKey) u64 {
        const nodes = secret_key.tree.cached();
        assert(nodes.len >= 1);
        assert(nodes.len <= tree.cached_nodes_max);
        return 8 + @as(u64, nodes.len) * hash_bytes;
    }

    /// Encodes the range and the stored level at `cached_level`. Holds no secret.
    /// Upstream: `LeanXmssExpandedSecretKey::cache_to_bytes`.
    pub fn cache_to_bytes(secret_key: *const ExpandedSecretKey, target: []u8) []const u8 {
        const total = secret_key.cache_bytes();
        assert(target.len >= total);
        std.mem.writeInt(u32, target[0..4], secret_key.tree.leaves.first, .little);
        std.mem.writeInt(u32, target[4..8], secret_key.tree.leaves.last, .little);
        const nodes = std.mem.sliceAsBytes(secret_key.tree.cached());
        @memcpy(target[8..][0..nodes.len], nodes);
        return target[0..@intCast(total)];
    }

    /// The leaf indices this key signs at. Upstream: `LeanXmssExpandedSecretKey::leaf_indices`.
    pub fn leaf_indices(secret_key: *const ExpandedSecretKey) LeafRange {
        assert(secret_key.tree.leaves.valid());
        assert(secret_key.tree.cached().len >= 1);
        return secret_key.tree.leaves;
    }
};

/// Hashes all `2^32` one-time keys into `secret_key` (`storage` sized by
/// `tree.storage_nodes(LeafRange.all).?`). Upstream: `key_gen`.
pub fn key_gen(
    key_seed: *const SecretKey,
    secret_key: *ExpandedSecretKey,
    storage: []Digest,
) void {
    secret_key.init_full(key_seed, storage);
    assert(secret_key.leaf_indices().first == 0);
    assert(secret_key.leaf_indices().last == std.math.maxInt(LeafIndex));
}

/// Signs `message` at `leaf_index`. Never use the same key and leaf index to sign two different
/// messages. Signing is deterministic. Upstream: `sign`.
pub fn sign(
    secret_key: *const ExpandedSecretKey,
    message: *const Message,
    leaf_index: LeafIndex,
    signature: *Signature,
) void {
    assert(secret_key.tree.leaves.contains(leaf_index));
    const pp = &secret_key.public_key.public_param;
    const root = &secret_key.public_key.merkle_root;
    signature.leaf_index = leaf_index;
    wots.wots_sign(.{
        .public_param = pp,
        .root = root,
        .seed = &secret_key.key_seed,
        .sk_prf = &secret_key.sk_prf,
        .leaf_index = leaf_index,
        .message = message,
    }, signature);
    secret_key.tree.path(pp, &secret_key.key_seed, leaf_index, &signature.path);
    assert(signature.leaf_index == leaf_index);
}

/// Whether `signature` signs `message` under `public_key`. Upstream: `verify`.
pub fn verify(
    public_key: *const PublicKey,
    message: *const Message,
    signature: *const Signature,
) bool {
    const pp = &public_key.public_param;
    const root = &public_key.merkle_root;
    const e = signature.leaf_index;
    const leaf = wots.wots_leaf(.{
        .randomizer = &signature.randomizer,
        .public_param = pp,
        .root = root,
        .leaf_index = e,
        .message = message,
    }, &signature.chain_values) orelse return false;
    const reached = tree.tree_fold(pp, e, leaf, &signature.path);
    return std.mem.eql(u8, &reached, root);
}

const testing = std.testing;
const vectors = @import("../testing/vectors.zig");

fn test_message() Message {
    var message: Message = undefined;
    for (&message, 0..) |*byte, i| byte.* = @truncate(i * 3 + 7);
    assert(message[0] == 7);
    assert(message[message_bytes - 1] == 124);
    return message;
}

fn known_answer_values(gpa: std.mem.Allocator) !struct {
    seed: SecretKey,
    message: Message,
    public_key: PublicKey,
    signature: Signature,
} {
    const raw = try vectors.read(gpa, "upstream/lean_xmss/known_answer.hex");
    defer gpa.free(raw);
    var lines = std.mem.tokenizeScalar(u8, std.mem.trimEnd(u8, raw, "\r\n"), '\n');
    const pk_hex = lines.next().?;
    const sig_hex = lines.next().?;
    assert(lines.next() == null);
    var pk_bytes: [public_key_bytes]u8 = undefined;
    _ = try vectors.hex_decode(&pk_bytes, pk_hex);
    var sig_bytes: [signature_bytes]u8 = undefined;
    _ = try vectors.hex_decode(&sig_bytes, sig_hex);
    var signature: Signature = undefined;
    signature.from_bytes(&sig_bytes);
    try testing.expectEqual(0xA5C3_7E19, signature.leaf_index);
    var seed: SecretKey = undefined;
    for (&seed, 0..) |*byte, i| byte.* = @truncate(i * 37 + 11);
    var message: Message = undefined;
    for (&message, 0..) |*byte, i| byte.* = @truncate(i * 7 + 3);
    return .{
        .seed = seed,
        .message = message,
        .public_key = PublicKey.from_bytes(&pk_bytes),
        .signature = signature,
    };
}

fn pruned_init(
    gpa: std.mem.Allocator,
    key_seed: *const SecretKey,
    leaves: LeafRange,
) !struct { key: *ExpandedSecretKey, storage: []Digest } {
    assert(leaves.valid());
    const storage = try gpa.alloc(Digest, tree.storage_nodes(leaves).?);
    errdefer gpa.free(storage);
    const key = try gpa.create(ExpandedSecretKey);
    try key.init_pruned(key_seed, leaves, storage);
    return .{ .key = key, .storage = storage };
}

fn pruned_deinit(gpa: std.mem.Allocator, key: *ExpandedSecretKey, storage: []Digest) void {
    assert(storage.len >= tree.storage_nodes(key.leaf_indices()).?);
    gpa.free(storage);
    gpa.destroy(key);
}

fn root_of_any_sum(
    public_key: *const PublicKey,
    message: *const Message,
    signature: *const Signature,
) struct { digits: [chains]u8, root: Digest } {
    const e = signature.leaf_index;
    const digest = wots.message_digest(.{
        .randomizer = &signature.randomizer,
        .public_param = &public_key.public_param,
        .root = &public_key.merkle_root,
        .leaf_index = e,
        .message = message,
    });
    const x = wots.digits(&digest);
    var ends: [chains]Digest = undefined;
    wots.chain_ends(&public_key.public_param, e, &x, &signature.chain_values, &ends);
    const leaf = wots.wots_pk(&public_key.public_param, e, &ends);
    const root = tree.tree_fold(&public_key.public_param, e, leaf, &signature.path);
    return .{ .digits = x, .root = root };
}

// Upstream: `crates/lean_xmss/src/scheme.rs:285`, `known_answer_verifies`.
test "xmss: known answer verifies" {
    const gpa = testing.allocator;
    const ka = try known_answer_values(gpa);
    try testing.expect(verify(&ka.public_key, &ka.message, &ka.signature));
    const kv = hash.key_values(&ka.seed, LeafRange.all);
    try testing.expectEqualSlices(u8, &kv.public_param, &ka.public_key.public_param);
    var resigned: Signature = undefined;
    wots.wots_sign(.{
        .public_param = &kv.public_param,
        .root = &ka.public_key.merkle_root,
        .seed = &ka.seed,
        .sk_prf = &kv.sk_prf,
        .leaf_index = ka.signature.leaf_index,
        .message = &ka.message,
    }, &resigned);
    try testing.expectEqualSlices(u8, &ka.signature.randomizer, &resigned.randomizer);
    try testing.expectEqualSlices(
        u8,
        std.mem.sliceAsBytes(&ka.signature.chain_values),
        std.mem.sliceAsBytes(&resigned.chain_values),
    );
}

// Upstream: `crates/lean_xmss/src/scheme.rs:334`, `known_answer_rejects`.
test "xmss: known answer rejects" {
    const gpa = testing.allocator;
    const ka = try known_answer_values(gpa);
    var known: [public_key_bytes + message_bytes + signature_bytes]u8 = undefined;
    known[0..public_key_bytes].* = ka.public_key.to_bytes();
    known[public_key_bytes..][0..message_bytes].* = ka.message;
    ka.signature.to_bytes(known[public_key_bytes + message_bytes ..][0..signature_bytes]);

    const raw = try vectors.read(gpa, "upstream/lean_xmss/known_answer_rejects.hex");
    defer gpa.free(raw);
    const hex_buf = try gpa.alloc(u8, 2 * known.len);
    defer gpa.free(hex_buf);
    const case_buf = try gpa.alloc(u8, known.len);
    defer gpa.free(case_buf);

    var lines = std.mem.tokenizeScalar(u8, std.mem.trimEnd(u8, raw, "\r\n"), '\n');
    var count: u32 = 0;
    var off_sums: [2]u32 = undefined;
    var off_count: u32 = 0;
    while (lines.next()) |line| : (count += 1) {
        const space = std.mem.indexOfScalar(u8, line, ' ').?;
        const name = line[0..space];
        var hex_len: u32 = 0;
        for (line[space + 1 ..]) |c| {
            if (c == ' ') continue;
            hex_buf[hex_len] = c;
            hex_len += 1;
        }
        try testing.expectEqual(2 * known.len, hex_len);
        _ = try vectors.hex_decode(case_buf, hex_buf[0..hex_len]);
        const case_pk = PublicKey.from_bytes(case_buf[0..public_key_bytes]);
        const case_msg = case_buf[public_key_bytes..][0..message_bytes];
        var case_sig: Signature = undefined;
        case_sig.from_bytes(case_buf[public_key_bytes + message_bytes ..][0..signature_bytes]);
        try testing.expect(!verify(&case_pk, case_msg, &case_sig));
        if (std.mem.startsWith(u8, name, "digit_sum")) {
            const any = root_of_any_sum(&ka.public_key, &ka.message, &case_sig);
            try testing.expect(case_pk.equal(&ka.public_key));
            try testing.expectEqualSlices(u8, &ka.message, case_msg);
            try testing.expectEqualSlices(u8, &ka.public_key.merkle_root, &any.root);
            var sum: u32 = 0;
            for (any.digits) |d| sum += d;
            off_sums[off_count] = sum;
            off_count += 1;
        } else {
            var diffs: u32 = 0;
            for (known, case_buf) |a, b| diffs += @intFromBool(a != b);
            try testing.expectEqual(1, diffs);
        }
    }
    try testing.expectEqual(11, count);
    try testing.expectEqual(2, off_count);
    try testing.expectEqualSlices(u32, &.{ target_sum - 1, target_sum + 1 }, &off_sums);
}

// Upstream: `crates/lean_xmss/src/scheme.rs:255`, `verify_binds_the_leaf_index`.
test "xmss: verify binds the leaf index" {
    const gpa = testing.allocator;
    const seed: SecretKey = @splat(3);
    const message: Message = @splat(9);
    const built = try pruned_init(gpa, &seed, .{ .first = 5, .last = 6 });
    defer pruned_deinit(gpa, built.key, built.storage);
    const pk = built.key.public_key;
    var signed: Signature = undefined;
    sign(built.key, &message, 5, &signed);
    const d = wots.message_digest(.{
        .randomizer = &signed.randomizer,
        .public_param = &pk.public_param,
        .root = &pk.merkle_root,
        .leaf_index = 5,
        .message = &message,
    });
    const x = wots.codeword(&d).?;
    var moved: Signature = .{
        .leaf_index = 6,
        .randomizer = signed.randomizer,
        .chain_values = undefined,
        .path = undefined,
    };
    wots.wots_open(&pk.public_param, &seed, 6, &x, &moved.chain_values);
    built.key.tree.path(&pk.public_param, &seed, 6, &moved.path);
    var ends: [chains]Digest = undefined;
    wots.chain_ends(&pk.public_param, 6, &x, &moved.chain_values, &ends);
    const leaf = wots.wots_pk(&pk.public_param, 6, &ends);
    try testing.expectEqualSlices(
        u8,
        &pk.merkle_root,
        &tree.tree_fold(&pk.public_param, 6, leaf, &moved.path),
    );
    try testing.expect(verify(&pk, &message, &signed));
    try testing.expect(!verify(&pk, &message, &moved));
}

// Upstream: `crates/lean_xmss/src/scheme.rs:301`, `full_tree_over_a_made_up_level`.
test "xmss: full tree over a made-up level" {
    if (builtin.mode == .debug) return error.SkipZigTest;
    const gpa = testing.allocator;
    const ka = try known_answer_values(gpa);
    const pp = &ka.public_key.public_param;
    const e = ka.signature.leaf_index;
    const cached_count = tree.cached_nodes(LeafRange.all).?;
    const level = try gpa.alloc(Digest, cached_count);
    defer gpa.free(level);
    for (level, 0..) |*slot, j| {
        slot.* = @splat(0);
        std.mem.writeInt(u32, slot[0..4], @intCast(j), .little);
    }
    const leaf = wots.wots_leaf(.{
        .randomizer = &ka.signature.randomizer,
        .public_param = pp,
        .root = &ka.public_key.merkle_root,
        .leaf_index = e,
        .message = &ka.message,
    }, &ka.signature.chain_values).?;
    level[tree.above(e, tree.cached_level)] = tree.tree_fold(
        pp,
        e,
        leaf,
        ka.signature.path[0..tree.cached_level],
    );

    const storage = try gpa.alloc(Digest, tree.storage_nodes(LeafRange.all).?);
    defer gpa.free(storage);
    const key = try gpa.create(ExpandedSecretKey);
    defer gpa.destroy(key);
    try key.init_from_cached(
        &ka.seed,
        &ka.public_key,
        LeafRange.all,
        std.mem.sliceAsBytes(level),
        storage,
    );
    var signed: Signature = undefined;
    sign(key, &ka.message, e, &signed);
    try testing.expect(verify(&key.public_key, &ka.message, &signed));
    var got_bytes: [signature_bytes]u8 = undefined;
    var ka_bytes: [signature_bytes]u8 = undefined;
    signed.to_bytes(&got_bytes);
    ka.signature.to_bytes(&ka_bytes);
    const below = signature_bytes - (lifetime_log - tree.cached_level) * hash_bytes;
    try testing.expectEqualSlices(u8, ka_bytes[0..below], got_bytes[0..below]);
}

const ReferenceCase = struct {
    name: []const u8,
    accept: bool,
    pk: [public_key_bytes]u8,
    message: [message_bytes]u8,
    signature: [signature_bytes]u8,
};

fn apply_hex_patch(target: []u8, patch: []const u8) !void {
    assert(patch.len > 0);
    if (std.mem.eql(u8, patch, "-")) return;
    var runs = std.mem.splitScalar(u8, patch, ',');
    while (runs.next()) |run| {
        const colon = std.mem.indexOfScalar(u8, run, ':').?;
        const offset = try std.fmt.parseInt(u32, run[0..colon], 16);
        const hex = run[colon + 1 ..];
        assert(hex.len % 2 == 0);
        const decoded = try vectors.hex_decode(target[offset..][0 .. hex.len / 2], hex);
        assert(decoded.len == hex.len / 2);
    }
}

fn load_reference_cases(gpa: std.mem.Allocator, raw: []const u8) ![]ReferenceCase {
    var list: std.ArrayList(ReferenceCase) = .empty;
    errdefer list.deinit(gpa);
    var lines = std.mem.tokenizeScalar(u8, raw, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        if (line.len == 0 or line[0] == '#') continue;
        var parts = std.mem.splitScalar(u8, line, ' ');
        const name = parts.next().?;
        const verdict = parts.next().?;
        const field0 = parts.next().?;
        var entry: ReferenceCase = .{
            .name = name,
            .accept = std.mem.eql(u8, verdict, "accept"),
            .pk = undefined,
            .message = undefined,
            .signature = undefined,
        };
        if (field0[0] == '@') {
            const base_name = field0[1..];
            var found = false;
            for (list.items) |*prev| {
                if (std.mem.eql(u8, prev.name, base_name)) {
                    entry.pk = prev.pk;
                    entry.message = prev.message;
                    entry.signature = prev.signature;
                    found = true;
                    break;
                }
            }
            assert(found);
            try apply_hex_patch(&entry.pk, parts.next().?);
            try apply_hex_patch(&entry.message, parts.next().?);
            try apply_hex_patch(&entry.signature, parts.next().?);
        } else {
            _ = try vectors.hex_decode(&entry.pk, field0);
            _ = try vectors.hex_decode(&entry.message, parts.next().?);
            _ = try vectors.hex_decode(&entry.signature, parts.next().?);
        }
        try list.append(gpa, entry);
    }
    return list.toOwnedSlice(gpa);
}

// Upstream: `crates/lean_xmss/src/reference.rs`, `reference_verdicts` and
// `reference_keys_and_signatures`.
test "xmss: reference verdicts and pruned keys match upstream" {
    const gpa = testing.allocator;
    const raw = try vectors.read(gpa, "upstream/lean_xmss/reference.hex");
    defer gpa.free(raw);
    const cases = try load_reference_cases(gpa, raw);
    defer gpa.free(cases);

    var accepted: u32 = 0;
    for (cases) |*c| {
        const pk = PublicKey.from_bytes(&c.pk);
        var sig: Signature = undefined;
        sig.from_bytes(&c.signature);
        try testing.expectEqual(c.accept, verify(&pk, &c.message, &sig));
        try testing.expectEqualSlices(u8, &c.pk, &pk.to_bytes());
        var round_trip: [signature_bytes]u8 = undefined;
        sig.to_bytes(&round_trip);
        try testing.expectEqualSlices(u8, &c.signature, &round_trip);
        accepted += @intFromBool(c.accept);
    }
    try testing.expectEqual(33, cases.len);
    try testing.expectEqual(6, accepted);

    if (builtin.mode == .debug) return;
    const max = std.math.maxInt(LeafIndex);
    const specs = [_]struct { byte: u8, range: LeafRange, names: []const []const u8 }{
        .{
            .byte = 9,
            .range = .{ .first = 0, .last = 1023 },
            .names = &.{ "python_key0_0", "python_key0_1" },
        },
        .{
            .byte = 7,
            .range = .{ .first = max - 1023, .last = max },
            .names = &.{ "python_key1_2", "python_key1_3" },
        },
        .{
            .byte = 5,
            .range = .{ .first = 0x0403_0000, .last = 0x0403_03ff },
            .names = &.{"python_key2_4"},
        },
    };
    for (specs) |spec| {
        const seed: SecretKey = @splat(spec.byte);
        const built = try pruned_init(gpa, &seed, spec.range);
        defer pruned_deinit(gpa, built.key, built.storage);
        for (spec.names) |name| {
            const ref = for (cases) |*c| {
                if (std.mem.eql(u8, c.name, name)) break c;
            } else unreachable;
            try testing.expectEqualSlices(u8, &ref.pk, &built.key.public_key.to_bytes());
            var ref_sig: Signature = undefined;
            ref_sig.from_bytes(&ref.signature);
            var got_sig: Signature = undefined;
            sign(built.key, &ref.message, ref_sig.leaf_index, &got_sig);
            var got_bytes: [signature_bytes]u8 = undefined;
            got_sig.to_bytes(&got_bytes);
            try testing.expectEqualSlices(u8, &ref.signature, &got_bytes);
        }
    }
}

// Upstream: `crates/lean_xmss/tests/lean_xmss/scheme.rs:19`.
test "xmss: pruned key signs and verifies in its range" {
    const gpa = testing.allocator;
    const message = test_message();
    const max = std.math.maxInt(LeafIndex);
    const ranges = [_]LeafRange{
        .{ .first = 7, .last = 7 },
        .{ .first = 0, .last = 2 },
        .{ .first = 1018, .last = 1022 },
        .{ .first = 0x1_03f0, .last = 0x1_0810 },
        .{ .first = max - 300, .last = max },
    };
    for (ranges, 0..) |leaves, k| {
        const seed: SecretKey = @splat(@intCast(k));
        const built = try pruned_init(gpa, &seed, leaves);
        defer pruned_deinit(gpa, built.key, built.storage);
        const pk = built.key.public_key;
        try testing.expectEqual(leaves, built.key.leaf_indices());
        const mid = leaves.first + (leaves.last - leaves.first) / 2;
        for ([_]LeafIndex{ leaves.first, mid, leaves.last }) |leaf_index| {
            var sig: Signature = undefined;
            sign(built.key, &message, leaf_index, &sig);
            try testing.expect(verify(&pk, &message, &sig));
            var again: Signature = undefined;
            sign(built.key, &message, leaf_index, &again);
            try testing.expect(again.equal(&sig));
            try check_tampered_signature(&pk, &message, &sig);
        }
    }
    var empty_storage: [1]Digest = undefined;
    var empty_key: ExpandedSecretKey = undefined;
    const empty_range: LeafRange = .{ .first = 5, .last = 4 };
    try testing.expectError(
        error.RangeInvalid,
        empty_key.init_pruned(&@as(SecretKey, @splat(0)), empty_range, &empty_storage),
    );
}

fn check_tampered_signature(
    pk: *const PublicKey,
    message: *const Message,
    signature: *const Signature,
) !void {
    assert(verify(pk, message, signature));
    var bytes: [signature_bytes]u8 = undefined;
    signature.to_bytes(&bytes);
    var decoded: Signature = undefined;
    decoded.from_bytes(&bytes);
    try testing.expect(decoded.equal(signature));

    std.mem.writeInt(u32, bytes[0..4], signature.leaf_index ^ 1, .big);
    decoded.from_bytes(&bytes);
    try testing.expect(!verify(pk, message, &decoded));

    var other_message = message.*;
    other_message[0] ^= 1;
    try testing.expect(!verify(pk, &other_message, signature));

    const chains_at = 4 + randomizer_bytes;
    const path_at = signature_bytes - lifetime_log * hash_bytes;
    const flip_offsets = [_]u32{
        4, chains_at - 1, chains_at, path_at - 1, path_at, signature_bytes - 1,
    };
    for (flip_offsets) |at| {
        signature.to_bytes(&bytes);
        bytes[at] ^= 1;
        decoded.from_bytes(&bytes);
        try testing.expect(!verify(pk, message, &decoded));
    }
    for ([_]u32{ 0, hash_bytes, public_key_bytes - 1 }) |at| {
        var pk_bytes = pk.to_bytes();
        pk_bytes[at] ^= 1;
        try testing.expect(!verify(&PublicKey.from_bytes(&pk_bytes), message, signature));
    }
}

// Upstream: `crates/lean_xmss/tests/lean_xmss/scheme.rs:95`, `pruned_public_keys_are_pinned`.
test "xmss: pruned public keys match the specification" {
    const gpa = testing.allocator;
    const max = std.math.maxInt(LeafIndex);
    const ranges = [_]LeafRange{
        .{ .first = 7, .last = 7 },
        .{ .first = 0, .last = 2 },
        .{ .first = 1020, .last = 1030 },
        .{ .first = max - 2, .last = max },
    };
    const expected = [_][]const u8{
        "e077f0fb6b50d82478e52eb65557077379d41c8ba8a8164029a65b6b2a277dcb41826914e4153709",
        "759263eb242695d39f49223722d55669ecb8d0eee67bfa1be001ebb8a853531842c2d0623f11c080",
        "56f6061df4b27a7e77175d22869e082d720fac32aa8c1740a128259bd31393dcbf6d160700cc29d3",
        "d596bb428b64c308bc2646d43d3799927530d739d922b715dfdab85b5cfc05de667411a3c557a71e",
    };
    for (ranges, expected, 0..) |leaves, want_hex, k| {
        const seed: SecretKey = @splat(@intCast(k));
        const built = try pruned_init(gpa, &seed, leaves);
        defer pruned_deinit(gpa, built.key, built.storage);
        var want_bytes: [public_key_bytes]u8 = undefined;
        _ = try vectors.hex_decode(&want_bytes, want_hex);
        try testing.expectEqualSlices(u8, &want_bytes, &built.key.public_key.to_bytes());
    }
}

// Upstream: `crates/lean_xmss/tests/lean_xmss/scheme.rs:124`, `cache_round_trip`.
test "xmss: cache round trip" {
    const gpa = testing.allocator;
    const seed: SecretKey = @splat(2);
    const leaves: LeafRange = .{ .first = 1000, .last = 3100 };
    const built = try pruned_init(gpa, &seed, leaves);
    defer pruned_deinit(gpa, built.key, built.storage);
    const pk = built.key.public_key;

    const cache_buf = try gpa.alloc(u8, @intCast(built.key.cache_bytes() + hash_bytes));
    defer gpa.free(cache_buf);
    const bytes = built.key.cache_to_bytes(cache_buf);
    try testing.expectEqual(8 + 4 * hash_bytes, bytes.len);

    const load_storage = try gpa.alloc(Digest, tree.cache_storage_nodes(bytes).?);
    defer gpa.free(load_storage);
    const loaded = try gpa.create(ExpandedSecretKey);
    defer gpa.destroy(loaded);
    try loaded.from_cache_bytes(&seed, &pk, bytes, load_storage);
    try testing.expect(loaded.public_key.equal(&pk));
    try testing.expectEqual(leaves, loaded.leaf_indices());
    var cache_again: [8 + 4 * hash_bytes]u8 = undefined;
    try testing.expectEqualSlices(u8, bytes, loaded.cache_to_bytes(&cache_again));
    const message = test_message();
    for ([_]LeafIndex{ 1000, 2047, 3100 }) |leaf_index| {
        var sig_loaded: Signature = undefined;
        var sig_built: Signature = undefined;
        sign(loaded, &message, leaf_index, &sig_loaded);
        sign(built.key, &message, leaf_index, &sig_built);
        try testing.expect(sig_loaded.equal(&sig_built));
    }
    try check_invalid_caches(gpa, &seed, &pk, bytes);
}

fn check_invalid_caches(
    gpa: std.mem.Allocator,
    seed: *const SecretKey,
    pk: *const PublicKey,
    bytes: []const u8,
) !void {
    assert(bytes.len == 8 + 4 * hash_bytes);
    const storage = try gpa.alloc(Digest, tree.cache_storage_nodes(bytes).?);
    defer gpa.free(storage);
    const key = try gpa.create(ExpandedSecretKey);
    defer gpa.destroy(key);
    const err = error.CacheInvalid;
    for ([_][]const u8{
        bytes[1..],
        bytes[8..],
        bytes[0 .. bytes.len - 1],
        bytes[0..7],
        &.{},
    }) |cut| {
        try testing.expectError(err, key.from_cache_bytes(seed, pk, cut, storage));
    }
    var longer: [8 + 5 * hash_bytes]u8 = @splat(0);
    @memcpy(longer[0..bytes.len], bytes);
    try testing.expectError(err, key.from_cache_bytes(seed, pk, &longer, storage));

    var tampered: [8 + 4 * hash_bytes]u8 = undefined;
    const flips = [_]u32{
        0, 1, 4, 5, 8, 8 + hash_bytes, 8 + 2 * hash_bytes, @intCast(bytes.len - 1),
    };
    for (flips) |at| {
        @memcpy(&tampered, bytes);
        tampered[at] ^= 1;
        try testing.expectError(err, key.from_cache_bytes(seed, pk, &tampered, storage));
    }
    @memcpy(tampered[0..4], bytes[4..8]);
    @memcpy(tampered[4..8], bytes[0..4]);
    @memcpy(tampered[8..], bytes[8..]);
    try testing.expectError(err, key.from_cache_bytes(seed, pk, &tampered, storage));
}
