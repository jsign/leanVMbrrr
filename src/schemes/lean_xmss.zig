//! leanXMSS over Keccak-256: two layers of XMSS of height 16 over WOTS+C keys. Each leaf of the
//! top tree signs the root of one bottom tree, whose `2^16` leaves sign messages, so a key signs
//! at `2^32` leaf indices. A public key is 32 bytes, a signature 2404, and a verification 186
//! permutations.
//!
//! The secret key holds the top tree and builds a bottom tree, with the top layer's signature of
//! its root, the first time it signs in it or prepares it, keeping the
//! `bottom_trees_cached_max` it used last. It stores one level of each tree and hashes the rest
//! again for each path.
//!
//! Nothing here allocates: the caller owns the key, which holds its trees and its scratch space.
//! Upstream guards the cache of bottom trees with a mutex. Here a key is used by one thread at a
//! time, and signing takes it by a mutable pointer.
//!
//! Upstream: `crates/lean_xmss/src/lib.rs`, `crates/lean_xmss/src/scheme.rs`.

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
pub const secret_key_bytes = hash.secret_key_bytes;
pub const OneTimeKey = wots.OneTimeKey;
const hash_bytes = hash.hash_bytes;

/// How many bytes in a `Message`. Upstream: `MESSAGE_LEN`.
pub const message_bytes = 32;
/// The message to be signed.
pub const Message = [message_bytes]u8;

/// The double layer holds `2^32` one-time keys, and a leaf index names one.
pub const LeafIndex = u32;

/// The randomizer a layer's message digest is computed under. Upstream: `RANDOMIZER_LEN`.
pub const randomizer_bytes = 16;
pub const Randomizer = [randomizer_bytes]u8;

/// `w`: the size of a digit, in bits. Upstream: `W`.
pub const digit_bits = 2;
/// `2^w`: one more than the steps of a hash chain. Upstream: `CHAIN_LEN`.
pub const chain_length = 1 << digit_bits;
/// The digits of a digest: 128 bits in base `2^w`. Upstream: `DIGITS`.
pub const digits = 8 * hash_bytes / digit_bits;
/// The last digits, which the signer grinds to zero, so they have no chain.
/// Upstream: `ZERO_DIGITS`.
pub const zero_digits = 6;
/// `v`: the chains of a one-time key. Upstream: `V`.
pub const chains = digits - zero_digits;
/// `T`: the sum of the `v` digits of every codeword. Above the mean, so verification walks fewer
/// chain steps. Upstream: `TARGET_SUM`.
pub const target_sum = 106;
/// Chain steps one verification walks per layer. Upstream: `CHAIN_HASHES`.
pub const chain_hashes = chains * (chain_length - 1) - target_sum;
/// Randomizers tried per layer signature. Upstream: `MAX_RANDOMIZER_TRIALS`.
pub const randomizer_trials_max: u64 = 1 << 32;

/// The height of each layer's tree. Upstream: `LAYER_HEIGHT`.
pub const layer_height = 16;
/// log2 of how many signatures a key signs. Upstream: `LOG_LIFETIME`.
pub const lifetime_log = 2 * layer_height;

/// How many bytes in a `PublicKey`. Upstream: `PUB_KEY_SIZE`.
pub const public_key_bytes = hash_bytes + hash.public_param_bytes;
const leaf_index_bytes = @sizeOf(LeafIndex);
/// One layer's signature: the randomizer, the chain values and the path.
/// Upstream: `LAYER_SIG_SIZE`.
pub const layer_signature_bytes = randomizer_bytes + (chains + layer_height) * hash_bytes;
/// The leaf index, then the bottom layer's signature, then the top one's. Upstream: `SIG_SIZE`.
pub const signature_bytes = leaf_index_bytes + 2 * layer_signature_bytes;

/// How many bottom trees a secret key keeps. Upstream: `MAX_CACHED_BOTTOM_TREES`.
pub const bottom_trees_cached_max = 4;
/// A cached bottom tree, in bytes: its index, the top layer's signature of its root, and its
/// stored level. Upstream: `CACHED_BOTTOM_SIZE`.
const cached_bottom_bytes = @sizeOf(u32) + layer_signature_bytes + tree.cached_tree_bytes;
/// The most bytes `cache_to_bytes` writes.
pub const cache_bytes_max = tree.cached_tree_bytes + bottom_trees_cached_max * cached_bottom_bytes;

/// Permutations of one verification: the two message digests, then per layer the chains, the
/// one-time leaf and the path. Upstream: `VERIFY_PERMUTATIONS`.
pub const verify_permutations = hash.blocks(randomizer_bytes + message_bytes) +
    hash.blocks(randomizer_bytes + hash_bytes) +
    2 * (chain_hashes * hash.blocks(2 * hash_bytes) + hash.blocks(chains * hash_bytes) +
        layer_height * hash.blocks(2 * hash_bytes));

comptime {
    assert(chains == 58);
    assert(target_sum < chains * (chain_length - 1));
    assert(public_key_bytes == 32);
    assert(layer_signature_bytes == 1200);
    assert(signature_bytes == 2404);
    assert(verify_permutations == 186);
    // A leaf index is the two layers' indices side by side.
    assert(lifetime_log == 8 * leaf_index_bytes);
    assert(cached_bottom_bytes == 5300);
    assert(cache_bytes_max == 25296);
    // These structures are their own encodings.
    assert(@sizeOf(PublicKey) == public_key_bytes);
    assert(@alignOf(PublicKey) == 1);
    assert(@sizeOf(LayerSignature) == layer_signature_bytes);
    assert(@alignOf(LayerSignature) == 1);
    assert(@offsetOf(LayerSignature, "chain_values") == randomizer_bytes);
    assert(@offsetOf(LayerSignature, "path") == randomizer_bytes + chains * hash_bytes);
}

/// A leanXMSS public key: a Merkle root and a public parameter. Upstream: `LeanXmssPublicKey`.
pub const PublicKey = extern struct {
    merkle_root: Digest,
    public_param: PublicParam,

    pub fn to_bytes(public_key: *const PublicKey) [public_key_bytes]u8 {
        const result: [public_key_bytes]u8 = std.mem.asBytes(public_key).*;
        assert(std.mem.eql(u8, result[0..hash_bytes], &public_key.merkle_root));
        assert(std.mem.eql(u8, result[hash_bytes..], &public_key.public_param));
        return result;
    }

    pub fn from_bytes(bytes: *const [public_key_bytes]u8) PublicKey {
        const result: PublicKey = .{
            .merkle_root = bytes[0..hash_bytes].*,
            .public_param = bytes[hash_bytes..].*,
        };
        assert(std.mem.eql(u8, &result.to_bytes(), bytes));
        return result;
    }

    pub fn equal(a: *const PublicKey, b: *const PublicKey) bool {
        return a.order(b) == .eq;
    }

    /// The order of the encodings, which is the order upstream derives.
    pub fn order(a: *const PublicKey, b: *const PublicKey) std.math.Order {
        const result = std.mem.order(u8, std.mem.asBytes(a), std.mem.asBytes(b));
        const roots_equal = std.mem.eql(u8, &a.merkle_root, &b.merkle_root);
        const params_equal = std.mem.eql(u8, &a.public_param, &b.public_param);
        assert((result == .eq) == (roots_equal and params_equal));
        return result;
    }
};

/// One layer's signature. Its bytes in memory are its encoding. Upstream: `LayerSignature`.
pub const LayerSignature = extern struct {
    randomizer: Randomizer,
    chain_values: [chains]Digest,
    path: [layer_height]Digest,

    fn to_bytes(signature: *const LayerSignature) *const [layer_signature_bytes]u8 {
        return std.mem.asBytes(signature);
    }

    fn from_bytes(bytes: *const [layer_signature_bytes]u8) *const LayerSignature {
        return std.mem.bytesAsValue(LayerSignature, bytes);
    }
};

/// A leanXMSS signature, at one leaf index. Upstream: `LeanXmssSignature`.
pub const Signature = struct {
    leaf_index: LeafIndex,
    bottom: LayerSignature,
    top: LayerSignature,

    pub fn to_bytes(signature: *const Signature, target: *[signature_bytes]u8) void {
        std.mem.writeInt(LeafIndex, target[0..leaf_index_bytes], signature.leaf_index, .little);
        const layers = target[leaf_index_bytes..];
        assert(layers.len == 2 * layer_signature_bytes);
        layers[0..layer_signature_bytes].* = signature.bottom.to_bytes().*;
        layers[layer_signature_bytes..].* = signature.top.to_bytes().*;
        assert(std.mem.readInt(LeafIndex, target[0..4], .little) == signature.leaf_index);
    }

    /// Every string of `signature_bytes` bytes decodes, and encodes back to itself.
    pub fn from_bytes(target: *Signature, bytes: *const [signature_bytes]u8) void {
        const layers = bytes[leaf_index_bytes..];
        assert(layers.len == 2 * layer_signature_bytes);
        target.* = .{
            .leaf_index = std.mem.readInt(LeafIndex, bytes[0..leaf_index_bytes], .little),
            .bottom = LayerSignature.from_bytes(layers[0..layer_signature_bytes]).*,
            .top = LayerSignature.from_bytes(layers[layer_signature_bytes..]).*,
        };
        assert(target.top.path[layer_height - 1][hash_bytes - 1] == bytes[signature_bytes - 1]);
    }

    pub fn equal(a: *const Signature, b: *const Signature) bool {
        if (a.leaf_index != b.leaf_index) return false;
        if (!std.mem.eql(u8, a.bottom.to_bytes(), b.bottom.to_bytes())) return false;
        return std.mem.eql(u8, a.top.to_bytes(), b.top.to_bytes());
    }
};

/// A bottom tree, with the top layer's signature of its root. Upstream: `BottomTree`.
const BottomTree = struct {
    tree: tree.LayerTree,
    top_signature: LayerSignature,
};

/// A `SecretKey` with the trees that make signing fast. Upstream: `LeanXmssExpandedSecretKey`.
pub const ExpandedSecretKey = struct {
    key_seed: SecretKey,
    public_key: PublicKey,
    top: tree.LayerTree,
    /// The bottom trees the key used last, the least recently used first.
    bottoms: [bottom_trees_cached_max]BottomTree,
    bottoms_count: u32,
    /// Where the levels of a tree are hashed.
    scratch: tree.Scratch,

    /// Takes the seed and the top tree, which the caller has put in `secret_key.top`.
    /// Upstream: `LeanXmssExpandedSecretKey::new`.
    fn init(secret_key: *ExpandedSecretKey, key_seed: *const SecretKey) void {
        assert(secret_key.top.place.layer == 1);
        assert(secret_key.top.place.index == 0);
        const public_parameter = hash.public_param(&hash.scheme_seed(key_seed));
        secret_key.key_seed = key_seed.*;
        secret_key.public_key = .{
            .merkle_root = secret_key.top.root(&public_parameter, &secret_key.scratch),
            .public_param = public_parameter,
        };
        secret_key.bottoms_count = 0;
    }

    /// Loads a key from its seed, its public key and the bytes of `cache_to_bytes`. An error if
    /// the length is wrong or the bytes do not match the key, and `target` is then undefined.
    ///
    /// Each tree's stored level is checked: the top tree's must hash to the public key's root,
    /// and each bottom tree's to a root its top-layer signature signs under the public key. The
    /// levels below are hashed from the seed, so a loaded key signs as a built one.
    ///
    /// As upstream, the bytes may hold more bottom trees than the key keeps, and the same tree
    /// twice: they are cached in order, as if each had just been used.
    pub fn from_cache_bytes(
        target: *ExpandedSecretKey,
        key_seed: *const SecretKey,
        public_key: *const PublicKey,
        bytes: []const u8,
    ) error{CacheInvalid}!void {
        if (bytes.len < tree.cached_tree_bytes) return error.CacheInvalid;
        const bottoms = bytes[tree.cached_tree_bytes..];
        if (bottoms.len % cached_bottom_bytes != 0) return error.CacheInvalid;

        target.top.from_bytes(.{ .layer = 1, .index = 0 }, bytes[0..tree.cached_tree_bytes]);
        target.init(key_seed);
        if (!target.public_key.equal(public_key)) return error.CacheInvalid;

        const bottoms_count = bottoms.len / cached_bottom_bytes;
        for (0..bottoms_count) |i| {
            const bottom = bottoms[i * cached_bottom_bytes ..][0..cached_bottom_bytes];
            try target.cache_bottom(bottom);
        }
        assert(target.bottoms_count <= bottoms_count);
        assert(target.bottoms_count <= bottom_trees_cached_max);
    }

    /// Checks one bottom tree of a cache against the public key, and caches it.
    fn cache_bottom(
        secret_key: *ExpandedSecretKey,
        bytes: *const [cached_bottom_bytes]u8,
    ) error{CacheInvalid}!void {
        const index = std.mem.readInt(u32, bytes[0..4], .little);
        const top_signature = LayerSignature.from_bytes(bytes[4..][0..layer_signature_bytes]);
        const nodes = bytes[4 + layer_signature_bytes ..];
        assert(nodes.len == tree.cached_tree_bytes);
        if (index >> layer_height != 0) return error.CacheInvalid;

        const public_key = &secret_key.public_key;
        const place: tree.Place = .{ .layer = 0, .index = index };
        const bottom_root = tree.stored_root(
            &public_key.public_param,
            place,
            std.mem.bytesAsValue([tree.cached_nodes]Digest, nodes),
            &secret_key.scratch,
        );
        const top_key: OneTimeKey = .{ .layer = 1, .index = index };
        const root = layer_root(
            &public_key.public_param,
            top_key,
            &bottom_root,
            top_signature,
            null,
        ) orelse return error.CacheInvalid;
        if (!std.mem.eql(u8, &root, &public_key.merkle_root)) return error.CacheInvalid;

        // A tree that is already cached stays, and counts as used.
        if (secret_key.use_cached(index) != null) return;
        if (secret_key.bottoms_count == bottom_trees_cached_max) secret_key.evict();
        const cached = &secret_key.bottoms[secret_key.bottoms_count];
        cached.tree.from_bytes(place, nodes);
        cached.top_signature = top_signature.*;
        secret_key.bottoms_count += 1;
    }

    /// The cached trees, which hold no secret: the top tree's stored level, then each bottom
    /// tree's index, top-layer signature and stored level, the least recently used first.
    /// Returns the bytes written. Upstream: `cache_to_bytes`.
    pub fn cache_to_bytes(
        secret_key: *const ExpandedSecretKey,
        target: *[cache_bytes_max]u8,
    ) []const u8 {
        assert(secret_key.bottoms_count <= bottom_trees_cached_max);
        target[0..tree.cached_tree_bytes].* = std.mem.asBytes(&secret_key.top.nodes).*;
        var offset: u32 = tree.cached_tree_bytes;
        for (secret_key.bottoms[0..secret_key.bottoms_count]) |*bottom| {
            const bytes = target[offset..][0..cached_bottom_bytes];
            std.mem.writeInt(u32, bytes[0..4], bottom.tree.place.index, .little);
            bytes[4..][0..layer_signature_bytes].* = bottom.top_signature.to_bytes().*;
            bytes[4 + layer_signature_bytes ..].* = std.mem.asBytes(&bottom.tree.nodes).*;
            offset += cached_bottom_bytes;
        }
        assert(offset == tree.cached_tree_bytes + secret_key.bottoms_count * cached_bottom_bytes);
        return target[0..offset];
    }

    /// Makes signing at `leaf_index` faster later, by building and caching its bottom tree now.
    /// Upstream: `prepare`.
    pub fn prepare(secret_key: *ExpandedSecretKey, leaf_index: LeafIndex) void {
        const bottom = secret_key.bottom_tree(leaf_index);
        assert(bottom.tree.place.index == leaf_index >> layer_height);
        assert(secret_key.bottoms_count >= 1);
    }

    /// The bottom tree `leaf_index` is in, with the top layer's signature of its root: the
    /// cached one, or built and cached. Upstream: `bottom_tree` and `cache`.
    fn bottom_tree(secret_key: *ExpandedSecretKey, leaf_index: LeafIndex) *const BottomTree {
        const top_key = OneTimeKey.top(leaf_index);
        if (secret_key.use_cached(top_key.index)) |cached| return cached;

        const public_parameter = &secret_key.public_key.public_param;
        const seed = hash.scheme_seed(&secret_key.key_seed);
        const scratch = &secret_key.scratch;
        if (secret_key.bottoms_count == bottom_trees_cached_max) secret_key.evict();
        const bottom = &secret_key.bottoms[secret_key.bottoms_count];
        const place: tree.Place = .{ .layer = 0, .index = top_key.index };
        bottom.tree.build(public_parameter, &seed, place, scratch);
        const bottom_root = bottom.tree.root(public_parameter, scratch);
        wots.wots_sign(public_parameter, &seed, top_key, &bottom_root, &bottom.top_signature);
        const top_root = secret_key.top.path(
            public_parameter,
            &seed,
            top_key.index,
            scratch,
            &bottom.top_signature.path,
        );
        // The public key's root is the top tree's, whatever the seed gives below its stored level.
        assert(std.mem.eql(u8, &top_root, &secret_key.public_key.merkle_root));
        secret_key.bottoms_count += 1;
        assert(secret_key.bottoms_count <= bottom_trees_cached_max);
        return bottom;
    }

    /// Bottom tree `index` if cached, moved to the most recently used end.
    /// Upstream: `use_cached`.
    fn use_cached(secret_key: *ExpandedSecretKey, index: u32) ?*const BottomTree {
        assert(index < 1 << layer_height);
        assert(secret_key.bottoms_count <= bottom_trees_cached_max);
        const cached = secret_key.bottoms[0..secret_key.bottoms_count];
        for (cached, 0..) |*bottom, at| {
            if (bottom.tree.place.index != index) continue;
            std.mem.rotate(BottomTree, cached[at..], 1);
            const last = &cached[cached.len - 1];
            assert(last.tree.place.index == index);
            return last;
        }
        return null;
    }

    /// Drops the least recently used bottom tree of a full cache.
    fn evict(secret_key: *ExpandedSecretKey) void {
        assert(secret_key.bottoms_count == bottom_trees_cached_max);
        const second = secret_key.bottoms[1].tree.place.index;
        std.mem.rotate(BottomTree, &secret_key.bottoms, 1);
        secret_key.bottoms_count -= 1;
        assert(secret_key.bottoms[0].tree.place.index == second);
    }
};

/// Hashes the top tree of the key of `key_seed` into `secret_key`, whose `public_key` is then
/// the public key. Upstream: `key_gen`.
pub fn key_gen(key_seed: *const SecretKey, secret_key: *ExpandedSecretKey) void {
    const seed = hash.scheme_seed(key_seed);
    const public_parameter = hash.public_param(&seed);
    const top: tree.Place = .{ .layer = 1, .index = 0 };
    secret_key.top.build(&public_parameter, &seed, top, &secret_key.scratch);
    secret_key.init(key_seed);
    assert(secret_key.bottoms_count == 0);
    assert(std.mem.eql(u8, &secret_key.public_key.public_param, &public_parameter));
}

/// Signs `message` at `leaf_index`. Never use the same key and leaf index to sign two different
/// messages. Signing is deterministic. The first signature in a bottom tree builds that tree.
///
/// Panics when none of a layer's `2^32` randomizer trials gives a codeword, with probability
/// below `2^-2954`: impossible in practice. Upstream: `sign`.
pub fn sign(
    secret_key: *ExpandedSecretKey,
    message: *const Message,
    leaf_index: LeafIndex,
    signature: *Signature,
) void {
    const bottom = secret_key.bottom_tree(leaf_index);
    assert(bottom.tree.place.index == leaf_index >> layer_height);
    const public_parameter = &secret_key.public_key.public_param;
    const seed = hash.scheme_seed(&secret_key.key_seed);
    const bottom_key = OneTimeKey.bottom(leaf_index);

    signature.leaf_index = leaf_index;
    signature.top = bottom.top_signature;
    wots.wots_sign(public_parameter, &seed, bottom_key, message, &signature.bottom);
    _ = bottom.tree.path(
        public_parameter,
        &seed,
        leaf_index,
        &secret_key.scratch,
        &signature.bottom.path,
    );
    assert(signature.leaf_index == leaf_index);
}

/// Whether `signature` signs `message` under `public_key`. Upstream: `verify`.
pub fn verify(
    public_key: *const PublicKey,
    message: *const Message,
    signature: *const Signature,
) bool {
    const public_parameter = &public_key.public_param;
    const bottom_key = OneTimeKey.bottom(signature.leaf_index);
    const top_key = OneTimeKey.top(signature.leaf_index);
    assert(bottom_key.index == signature.leaf_index);
    assert(top_key.index == signature.leaf_index >> layer_height);

    const bottom_root = layer_root(
        public_parameter,
        bottom_key,
        message,
        &signature.bottom,
        null,
    ) orelse return false;
    const root = layer_root(
        public_parameter,
        top_key,
        &bottom_root,
        &signature.top,
        null,
    ) orelse return false;
    return std.mem.eql(u8, &root, &public_key.merkle_root);
}

/// What a layer's signature opens on the way to its root: its codeword, and the two children of
/// each node on its path, from the leaf up. Upstream's `layer_root` returns the first and shows
/// the second to a closure.
pub const LayerOpening = struct {
    codeword: [chains]u8,
    children: [layer_height][2]Digest,
};

/// The root a layer's signature by `key` reaches, or null if its digest is not a codeword.
/// `opening`, if given, takes what the signature opens on the way. Upstream: `layer_root`, over
/// `keccak256::path_fold`.
pub fn layer_root(
    public_parameter: *const PublicParam,
    key: OneTimeKey,
    message: []const u8,
    signature: *const LayerSignature,
    opening: ?*LayerOpening,
) ?Digest {
    // A layer signs the message at the bottom and the bottom tree's root at the top, but a
    // message of any length has a digest, as upstream's does.
    assert(key.layer <= 1);
    var codeword: [chains]u8 = undefined;
    const leaf = wots.wots_leaf(public_parameter, key, message, signature, &codeword) orelse {
        return null;
    };
    if (opening) |opened| opened.codeword = codeword;

    var current = leaf;
    for (&signature.path, 0..) |*sibling, level_below| {
        // Bit `level_below` of the index says whether the node is the right child.
        const right = (key.index >> @intCast(level_below)) & 1 == 1;
        const pair: [2]Digest = if (right) .{ sibling.*, current } else .{ current, sibling.* };
        if (opening) |opened| opened.children[level_below] = pair;
        const position: tree.NodePosition = .{
            .layer = key.layer,
            .level = @intCast(level_below + 1),
            .index = @intCast(@as(u64, key.index) >> @intCast(level_below + 1)),
        };
        current = tree.node(public_parameter, position, &pair);
    }
    return current;
}

const testing = std.testing;
const vectors = @import("../testing/vectors.zig");
const yaml = @import("../testing/yaml_subset.zig");

/// How many EthLib cases each handler has: 58 in all.
const ethlib_cases = struct {
    const key_gen = 4;
    const sign = 6;
    const signature_index = 8;
    const verify = 40;
};

comptime {
    assert(ethlib_cases.key_gen + ethlib_cases.sign == 10);
    assert(ethlib_cases.signature_index + ethlib_cases.verify + 10 == 58);
}

/// A tree is `2^16` one-time keys, which a Debug build hashes too slowly to do in every test run.
const trees_in_tests = builtin.mode != .debug;

/// Upstream: `test_message` in `crates/lean_xmss/tests/lean_xmss/scheme.rs`.
fn test_message() Message {
    var message: Message = undefined;
    for (&message, 0..) |*byte, i| byte.* = @intCast(i * 3 + 7);
    assert(message[0] == 7);
    assert(message[message_bytes - 1] == 100);
    return message;
}

/// The bottom tree indices a cache holds, the least recently used first.
fn test_cached(secret_key: *const ExpandedSecretKey, target: *[4]u32) []const u32 {
    assert(secret_key.bottoms_count <= bottom_trees_cached_max);
    var cache: [cache_bytes_max]u8 = undefined;
    const bytes = secret_key.cache_to_bytes(&cache);
    const bottoms = bytes[tree.cached_tree_bytes..];
    assert(bottoms.len == secret_key.bottoms_count * cached_bottom_bytes);
    for (target[0..secret_key.bottoms_count], 0..) |*index, i| {
        index.* = std.mem.readInt(u32, bottoms[i * cached_bottom_bytes ..][0..4], .little);
    }
    return target[0..secret_key.bottoms_count];
}

test "xmss: ethlib key_gen" {
    const gpa = testing.allocator;
    const secret_key = try gpa.create(ExpandedSecretKey);
    defer gpa.destroy(secret_key);

    var cases: yaml.Cases = undefined;
    try cases.open(gpa, "upstream/lean_xmss/ethlib/key_gen");
    defer cases.close();
    var count: u32 = 0;
    var skipped: u32 = 0;
    while (try cases.next()) |named| : (count += 1) {
        errdefer std.debug.print("case {s}\n", .{named.name});
        var seed_buffer: [secret_key_bytes + 16]u8 = undefined;
        const seed = try named.case.bytes("seed", &seed_buffer);
        if (seed.len != secret_key_bytes) {
            // A seed of any other length is rejected.
            try testing.expect(named.case.output == .null);
        } else if (!trees_in_tests) {
            skipped += 1;
        } else {
            key_gen(seed[0..secret_key_bytes], secret_key);
            try named.case.output.expect_bytes(&secret_key.public_key.to_bytes());
        }
    }
    try testing.expectEqual(ethlib_cases.key_gen, count);
    if (skipped > 0) return error.SkipZigTest;
}

test "xmss: ethlib sign" {
    const gpa = testing.allocator;
    const secret_key = try gpa.create(ExpandedSecretKey);
    defer gpa.destroy(secret_key);
    // A key is generated once per seed: generation builds the whole top tree.
    var secret_key_seed: ?SecretKey = null;

    var cases: yaml.Cases = undefined;
    try cases.open(gpa, "upstream/lean_xmss/ethlib/sign");
    defer cases.close();
    var count: u32 = 0;
    var skipped: u32 = 0;
    while (try cases.next()) |named| : (count += 1) {
        errdefer std.debug.print("case {s}\n", .{named.name});
        var seed_buffer: [secret_key_bytes + 16]u8 = undefined;
        var message_buffer: [message_bytes + 16]u8 = undefined;
        const seed = try named.case.bytes("seed", &seed_buffer);
        const message = try named.case.bytes("message", &message_buffer);
        const leaf_index = std.math.cast(LeafIndex, try named.case.integer("leaf_index")) orelse {
            return error.LeafIndexTooLarge;
        };
        if (seed.len != secret_key_bytes or message.len != message_bytes) {
            try testing.expect(named.case.output == .null);
            continue;
        }
        if (!trees_in_tests) {
            skipped += 1;
            continue;
        }
        if (secret_key_seed == null or !std.mem.eql(u8, &secret_key_seed.?, seed)) {
            key_gen(seed[0..secret_key_bytes], secret_key);
            secret_key_seed = seed[0..secret_key_bytes].*;
        }
        var signature: Signature = undefined;
        sign(secret_key, message[0..message_bytes], leaf_index, &signature);
        var signature_encoded: [signature_bytes]u8 = undefined;
        signature.to_bytes(&signature_encoded);
        try named.case.output.expect_bytes(&signature_encoded);
    }
    try testing.expectEqual(ethlib_cases.sign, count);
    if (skipped > 0) return error.SkipZigTest;
}

test "xmss: ethlib signature_index" {
    var cases: yaml.Cases = undefined;
    try cases.open(testing.allocator, "upstream/lean_xmss/ethlib/signature_index");
    defer cases.close();
    var count: u32 = 0;
    while (try cases.next()) |named| : (count += 1) {
        errdefer std.debug.print("case {s}\n", .{named.name});
        var signature_buffer: [signature_bytes + 16]u8 = undefined;
        const signature_encoded = try named.case.bytes("signature", &signature_buffer);
        if (signature_encoded.len != signature_bytes) {
            try testing.expect(named.case.output == .null);
            continue;
        }
        var signature: Signature = undefined;
        signature.from_bytes(signature_encoded[0..signature_bytes]);
        try testing.expect(named.case.output == .integer);
        try testing.expectEqual(named.case.output.integer, signature.leaf_index);
    }
    try testing.expectEqual(ethlib_cases.signature_index, count);
}

test "xmss: ethlib verify" {
    var cases: yaml.Cases = undefined;
    try cases.open(testing.allocator, "upstream/lean_xmss/ethlib/verify");
    defer cases.close();
    var count: u32 = 0;
    var accepted: u32 = 0;
    while (try cases.next()) |named| : (count += 1) {
        errdefer std.debug.print("case {s}\n", .{named.name});
        var public_key_buffer: [public_key_bytes + 16]u8 = undefined;
        var message_buffer: [message_bytes + 16]u8 = undefined;
        var signature_buffer: [signature_bytes + 16]u8 = undefined;
        const public_key_encoded = try named.case.bytes("public_key", &public_key_buffer);
        const message = try named.case.bytes("message", &message_buffer);
        const signature_encoded = try named.case.bytes("signature", &signature_buffer);
        if (public_key_encoded.len != public_key_bytes or message.len != message_bytes or
            signature_encoded.len != signature_bytes)
        {
            try testing.expect(named.case.output == .null);
            continue;
        }
        const public_key = PublicKey.from_bytes(public_key_encoded[0..public_key_bytes]);
        var signature: Signature = undefined;
        signature.from_bytes(signature_encoded[0..signature_bytes]);
        const valid = verify(&public_key, message[0..message_bytes], &signature);
        try testing.expect(named.case.output == .boolean);
        try testing.expectEqual(named.case.output.boolean, valid);
        accepted += @intFromBool(valid);

        // Every signature and key encodes back to the bytes it came from.
        var signature_again: [signature_bytes]u8 = undefined;
        signature.to_bytes(&signature_again);
        try testing.expectEqualSlices(u8, signature_encoded, &signature_again);
        try testing.expectEqualSlices(u8, public_key_encoded, &public_key.to_bytes());
    }
    try testing.expectEqual(ethlib_cases.verify, count);
    // The four cases named `valid`.
    try testing.expectEqual(4, accepted);
}

// Upstream: `crates/lean_xmss/tests/lean_xmss/scheme.rs:75`, `known_answer`. It pins a full
// key's public key and one signature's bytes, so that a change to the seed derivation, the
// addresses, the hash inputs or the serialization cannot pass unnoticed.
test "xmss: known answer" {
    if (!trees_in_tests) return error.SkipZigTest;
    const gpa = testing.allocator;
    const secret_key = try gpa.create(ExpandedSecretKey);
    defer gpa.destroy(secret_key);

    var seed: SecretKey = undefined;
    for (&seed, 0..) |*byte, i| byte.* = @truncate(i * 37 + 11);
    var message: Message = undefined;
    for (&message, 0..) |*byte, i| byte.* = @truncate(i * 7 + 3);
    key_gen(&seed, secret_key);
    var signature: Signature = undefined;
    sign(secret_key, &message, 0xA5C3_7E19, &signature);

    var expected: [32]u8 = undefined;
    _ = try vectors.hex_decode(
        &expected,
        "4066673001949b6ff8b9299fd4ea17d28787ad501aafe4b64e2488107b5e3ec3",
    );
    try testing.expectEqualSlices(u8, &expected, &secret_key.public_key.to_bytes());

    var signature_encoded: [signature_bytes]u8 = undefined;
    signature.to_bytes(&signature_encoded);
    _ = try vectors.hex_decode(
        &expected,
        "f10d62beec95e64e1477028252c2c8683695eab9d8787ad8fa722f47b5fd5234",
    );
    try testing.expectEqualSlices(u8, &expected, &keccak.keccak256(&signature_encoded).bytes);
    try testing.expect(verify(&secret_key.public_key, &message, &signature));
}

// Upstream: `crates/lean_xmss/tests/lean_xmss/scheme.rs:14`, `full_key_signs_and_verifies`,
// which prepares the two bottom trees on two threads. A key here is used by one thread.
test "xmss: a full key signs and verifies" {
    if (!trees_in_tests) return error.SkipZigTest;
    const gpa = testing.allocator;
    const secret_key = try gpa.create(ExpandedSecretKey);
    defer gpa.destroy(secret_key);

    const seed: SecretKey = @splat(1);
    key_gen(&seed, secret_key);
    const public_key = secret_key.public_key;
    const message = test_message();
    const other: LeafIndex = (7 << layer_height) + 3;
    secret_key.prepare(other);
    secret_key.prepare(5);

    var first: Signature = undefined;
    sign(secret_key, &message, 5, &first);
    try testing.expect(verify(&public_key, &message, &first));
    var other_tree: Signature = undefined;
    sign(secret_key, &message, other, &other_tree);
    try testing.expect(verify(&public_key, &message, &other_tree));
    try testing.expect(!std.mem.eql(u8, first.top.to_bytes(), other_tree.top.to_bytes()));

    // Signing is deterministic.
    var again: Signature = undefined;
    sign(secret_key, &message, 5, &again);
    try testing.expect(again.equal(&first));

    // The leaf index rides the signature, so the verifier hashes at it: moved to a neighbour, or
    // the message changed, the signature no longer verifies.
    var bytes: [signature_bytes]u8 = undefined;
    first.to_bytes(&bytes);
    std.mem.writeInt(u32, bytes[0..4], 4, .little);
    var moved: Signature = undefined;
    moved.from_bytes(&bytes);
    try testing.expect(!verify(&public_key, &message, &moved));
    var other_message = message;
    other_message[0] ^= 1;
    try testing.expect(!verify(&public_key, &other_message, &first));
}

// Upstream: `crates/lean_xmss/tests/lean_xmss/scheme.rs:40`, `cache_round_trip`.
test "xmss: a key loaded from its cache signs as the original" {
    if (!trees_in_tests) return error.SkipZigTest;
    const gpa = testing.allocator;
    const secret_key = try gpa.create(ExpandedSecretKey);
    defer gpa.destroy(secret_key);
    const loaded = try gpa.create(ExpandedSecretKey);
    defer gpa.destroy(loaded);

    const seed: SecretKey = @splat(2);
    key_gen(&seed, secret_key);
    const public_key = secret_key.public_key;
    const first: LeafIndex = (3 << layer_height) + 77;
    const other: LeafIndex = (9 << layer_height) + 65535;
    secret_key.prepare(first);
    secret_key.prepare(other);
    var cache: [cache_bytes_max]u8 = undefined;
    const bytes = secret_key.cache_to_bytes(&cache);
    try testing.expectEqual(tree.cached_tree_bytes + 2 * cached_bottom_bytes, bytes.len);

    try loaded.from_cache_bytes(&seed, &public_key, bytes);
    try testing.expect(loaded.public_key.equal(&public_key));
    var cache_loaded: [cache_bytes_max]u8 = undefined;
    try testing.expectEqualSlices(u8, bytes, loaded.cache_to_bytes(&cache_loaded));
    const message = test_message();
    for ([_]LeafIndex{ first, other }) |leaf_index| {
        var signature: Signature = undefined;
        var signature_loaded: Signature = undefined;
        sign(secret_key, &message, leaf_index, &signature);
        sign(loaded, &message, leaf_index, &signature_loaded);
        try testing.expect(signature.equal(&signature_loaded));
        try testing.expect(verify(&public_key, &message, &signature));
    }
    const invalid = error.CacheInvalid;
    try testing.expectError(invalid, loaded.from_cache_bytes(&seed, &public_key, bytes[1..]));

    // Tampered bytes are refused: a top node, a bottom tree's index, a bottom node, its signature.
    const top_bytes = 1 << 12;
    const bottom_bytes = (bytes.len - top_bytes) / 2;
    for ([_]u64{ 0, top_bytes, top_bytes + bottom_bytes - 1, top_bytes + 4 }) |at| {
        var tampered = cache;
        tampered[@intCast(at)] ^= 1;
        const result = loaded.from_cache_bytes(&seed, &public_key, tampered[0..bytes.len]);
        try testing.expectError(invalid, result);
    }

    // A bottom tree given twice is cached once, as the one used last.
    var repeated: [tree.cached_tree_bytes + 3 * cached_bottom_bytes]u8 = undefined;
    @memcpy(repeated[0..bytes.len], bytes);
    @memcpy(repeated[bytes.len..], bytes[top_bytes..][0..cached_bottom_bytes]);
    try loaded.from_cache_bytes(&seed, &public_key, &repeated);
    var indices: [4]u32 = undefined;
    try testing.expectEqualSlices(u32, &.{ 9, 3 }, test_cached(loaded, &indices));

    // So is another key's cache.
    const other_seed: SecretKey = @splat(9);
    key_gen(&other_seed, loaded);
    const other_public_key = loaded.public_key;
    try testing.expect(!other_public_key.equal(&public_key));
    try testing.expectError(invalid, loaded.from_cache_bytes(&seed, &other_public_key, bytes));
}

// The cache's order shows in `cache_to_bytes`, and upstream keeps it in a deque: a tree that is
// used moves to the back, and a fifth tree drops the front. This checks the same moves on the
// array, with trees that are only their index.
test "xmss: the cache keeps the bottom trees used last, least recent first" {
    const gpa = testing.allocator;
    const secret_key = try gpa.create(ExpandedSecretKey);
    defer gpa.destroy(secret_key);
    @memset(std.mem.asBytes(secret_key), 0);
    for (&secret_key.bottoms, 10..) |*bottom, index| {
        bottom.tree.place = .{ .layer = 0, .index = @intCast(index) };
        bottom.top_signature.randomizer[0] = @intCast(index);
    }
    secret_key.bottoms_count = bottom_trees_cached_max;

    var buffer: [4]u32 = undefined;
    try testing.expectEqualSlices(u32, &.{ 10, 11, 12, 13 }, test_cached(secret_key, &buffer));
    try testing.expectEqual(11, secret_key.use_cached(11).?.tree.place.index);
    try testing.expectEqualSlices(u32, &.{ 10, 12, 13, 11 }, test_cached(secret_key, &buffer));
    try testing.expectEqual(11, secret_key.use_cached(11).?.top_signature.randomizer[0]);
    try testing.expectEqual(10, secret_key.use_cached(10).?.top_signature.randomizer[0]);
    try testing.expectEqualSlices(u32, &.{ 12, 13, 11, 10 }, test_cached(secret_key, &buffer));
    try testing.expect(secret_key.use_cached(14) == null);
    try testing.expectEqualSlices(u32, &.{ 12, 13, 11, 10 }, test_cached(secret_key, &buffer));

    secret_key.evict();
    try testing.expectEqualSlices(u32, &.{ 13, 11, 10 }, test_cached(secret_key, &buffer));
    try testing.expect(secret_key.use_cached(12) == null);
    try testing.expectEqual(13, secret_key.bottoms[0].top_signature.randomizer[0]);
}

// The opening is what the aggregation's prover reads off a signature. Its children are checked
// here from the leaf to the root of a valid vector, which the public key pins.
test "xmss: a layer's opening is its codeword and the children along its path" {
    const gpa = testing.allocator;
    const path = "upstream/lean_xmss/ethlib/verify/verify_valid_known_answer/data.yaml";
    const text = try vectors.read(gpa, path);
    defer gpa.free(text);
    var case: yaml.Case = undefined;
    try case.parse(text);
    var public_key_buffer: [public_key_bytes]u8 = undefined;
    var message_buffer: [message_bytes]u8 = undefined;
    var signature_buffer: [signature_bytes]u8 = undefined;
    const public_key_encoded = try case.bytes("public_key", &public_key_buffer);
    const message = try case.bytes("message", &message_buffer);
    const signature_encoded = try case.bytes("signature", &signature_buffer);
    const public_key = PublicKey.from_bytes(public_key_encoded[0..public_key_bytes]);
    var signature: Signature = undefined;
    signature.from_bytes(signature_encoded[0..signature_bytes]);
    try testing.expectEqual(0xA5C3_7E19, signature.leaf_index);

    const public_parameter = &public_key.public_param;
    const keys = [2]OneTimeKey{
        OneTimeKey.bottom(signature.leaf_index),
        OneTimeKey.top(signature.leaf_index),
    };
    const layer_signatures = [2]*const LayerSignature{ &signature.bottom, &signature.top };
    // Each layer signs what the one below gives: the message, then the bottom tree's root.
    var signed: []const u8 = message;
    var roots: [2]Digest = undefined;
    for (keys, layer_signatures, &roots) |key, layer_signature, *layer_root_reached| {
        var opening: LayerOpening = undefined;
        const root = layer_root(public_parameter, key, signed, layer_signature, &opening).?;
        const plain = layer_root(public_parameter, key, signed, layer_signature, null).?;
        try testing.expectEqualSlices(u8, &plain, &root);

        var sum: u32 = 0;
        for (opening.codeword) |digit| sum += digit;
        try testing.expectEqual(target_sum, sum);
        for (&opening.children, 0..) |*children, level_below| {
            const side = (key.index >> @intCast(level_below)) & 1;
            const sibling = &layer_signature.path[level_below];
            try testing.expectEqualSlices(u8, sibling, &children[side ^ 1]);
            const parent = tree.node(public_parameter, .{
                .layer = key.layer,
                .level = @intCast(level_below + 1),
                .index = key.index >> @intCast(level_below + 1),
            }, children);
            const above = if (level_below + 1 == layer_height) root else above: {
                const side_above = (key.index >> @intCast(level_below + 1)) & 1;
                break :above opening.children[level_below + 1][side_above];
            };
            try testing.expectEqualSlices(u8, &above, &parent);
        }
        layer_root_reached.* = root;
        signed = layer_root_reached;
    }
    try testing.expectEqualSlices(u8, &public_key.merkle_root, &roots[1]);
}
