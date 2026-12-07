//! The VRF tree of the consensus `pq` feature, pruned to a range of slots.
//!
//! The tree is a Keccak-256 Merkle tree of depth 31, one leaf per slot (`i` and `j` as 8
//! little-endian bytes, `h` as 1 byte):
//!
//!     secret i     Keccak-256("VRF_SECRET" | seed | i), for i in the range
//!     leaf i       Keccak-256("VRF_LEAF" | secret i | i)
//!     node         Keccak-256(left | right)
//!     surrogate    Keccak-256("VRF_SURROGATE" | seed | j | h), for a subtree at height h,
//!                  index j, with no slot of the range; nobody can open it
//!
//! A proof of slot `i` reveals secret `i`. Its branch holds only leaves and nodes, which reveal
//! no other secret.
//!
//! A `VrfKey` caches one layer of about `sqrt(R)` nodes for a range of `R` slots: building it
//! hashes the range once, and a proof then costs about `3 sqrt(R)` hashes. The cached layer lives
//! in storage the caller owns, `cache_nodes_max` nodes at most.
//!
//! Upstream recurses down the tree. Here a subtree is hashed by a loop over two stacks, each as
//! deep as the tree at most.
//!
//! Upstream: `crates/lean_vrf/src/lib.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const keccak = @import("../keccak.zig");
const assert = stdx.assert;
const Hasher = keccak.Hasher;

pub const Digest = keccak.Digest;

/// Depth of the tree: `2^31` slots. Upstream: `VRF_TREE_DEPTH`.
pub const vrf_tree_depth = 31;
/// One past the last slot of the tree.
pub const slots_max: u64 = 1 << vrf_tree_depth;

pub const seed_bytes = 32;
pub const Seed = [seed_bytes]u8;

/// A slot's secret, then its leaf's 31 siblings: the specifications' `VRFProof`. Its bytes in
/// memory are its encoding. Upstream: `VrfProof`.
pub const VrfProof = [vrf_tree_depth + 1]Digest;
pub const proof_bytes = (vrf_tree_depth + 1) * keccak.digest_bytes;

const secret_domain = "VRF_SECRET";
const leaf_domain = "VRF_LEAF";
const surrogate_domain = "VRF_SURROGATE";

/// The cached layer of the widest range is half the tree up, and one more node when the range
/// does not start on a node's boundary.
pub const cache_nodes_max = (1 << (vrf_tree_depth / 2)) + 1;
/// The range of a cache, as its start and its end.
const cache_header_bytes = 8;
/// The most bytes `cache_to_bytes` writes.
pub const cache_bytes_max = cache_header_bytes + cache_nodes_max * keccak.digest_bytes;

comptime {
    assert(proof_bytes == 1024);
    assert(@sizeOf(VrfProof) == proof_bytes);
    assert(@alignOf(VrfProof) == 1);
    assert(cache_nodes_max == 32769);
    assert(slots_max <= std.math.maxInt(u32) + 1);
}

/// The slots `start` to `end - 1`. Upstream: `Range<u32>`.
pub const SlotRange = struct {
    start: u32,
    end: u32,

    pub const all: SlotRange = .{ .start = 0, .end = slots_max };

    pub fn contains(slots: SlotRange, slot: u32) bool {
        return slots.start <= slot and slot < slots.end;
    }
};

/// The cached layer of a range: its height, and its first and last node index.
const Layer = struct {
    level: u32,
    first: u32,
    last: u32,

    fn nodes_count(layer_cached: Layer) u32 {
        assert(layer_cached.first <= layer_cached.last);
        const count = layer_cached.last - layer_cached.first + 1;
        assert(count <= cache_nodes_max);
        return count;
    }
};

/// The cached layer's height and its first and last node index. Null if the range is empty or
/// ends past `2^31`. The height is half that of the range's subtree. Upstream: `layer`.
fn layer(slots: SlotRange) ?Layer {
    if (slots.start >= slots.end) return null;
    if (slots.end > slots_max) return null;
    const subtree_height = stdx.log2_ceil(slots.end - slots.start);
    const level: u32 = @intCast(stdx.div_ceil(subtree_height, 2));
    assert(subtree_height <= vrf_tree_depth);
    assert(level <= (vrf_tree_depth + 1) / 2);
    return .{
        .level = level,
        .first = slots.start >> @intCast(level),
        .last = (slots.end - 1) >> @intCast(level),
    };
}

/// How many nodes the cached layer of `slots` has, which is how much storage its key needs. Null
/// if the range is empty or ends past `2^31`.
pub fn cache_nodes(slots: SlotRange) ?u32 {
    const layer_cached = layer(slots) orelse return null;
    return layer_cached.nodes_count();
}

/// A node of the tree: its height, 0 the leaves, and its index at that height.
const Node = struct {
    level: u32,
    index: u64,
};

/// A seed and its range of slots, with one layer of the tree if it is cached: what the hash of a
/// subtree depends on. Upstream: `VrfKey`, `uncached` being the one without a layer.
const Tree = struct {
    seed: *const Seed,
    slots: SlotRange,
    /// Height of the cached layer, if any.
    level: ?u32,
    /// The layer's nodes that hold a slot of the range, left to right.
    cache: []const Digest,

    /// Upstream: `VrfKey::secret`.
    fn secret(tree: *const Tree, index: u64) Digest {
        assert(index < slots_max);
        var stream: Hasher = undefined;
        stream.init();
        stream.update(secret_domain);
        stream.update(tree.seed);
        stream.update(&std.mem.toBytes(std.mem.nativeToLittle(u64, index)));
        assert(stream.offset == secret_domain.len + seed_bytes + 8);
        return stream.finalize();
    }

    /// Upstream: `VrfKey::surrogate`.
    fn surrogate(tree: *const Tree, node: Node) Digest {
        assert(node.level <= vrf_tree_depth);
        var stream: Hasher = undefined;
        stream.init();
        stream.update(surrogate_domain);
        stream.update(tree.seed);
        stream.update(&std.mem.toBytes(std.mem.nativeToLittle(u64, node.index)));
        stream.update(&.{@as(u8, @intCast(node.level))});
        assert(stream.offset == surrogate_domain.len + seed_bytes + 9);
        return stream.finalize();
    }

    /// The hash of `node` if it takes no hash of its children: a subtree with no slot of the
    /// range, a cached node, or a leaf. Upstream: the first three cases of `VrfKey::node`.
    fn terminal(tree: *const Tree, node: Node) ?Digest {
        assert(node.level <= vrf_tree_depth);
        assert(node.index < slots_max >> @intCast(node.level));
        const first = node.index << @intCast(node.level);
        const end = (node.index + 1) << @intCast(node.level);
        if (end <= tree.slots.start or first >= tree.slots.end) return tree.surrogate(node);
        if (tree.level != null and tree.level.? == node.level) {
            const position = node.index - (tree.slots.start >> @intCast(node.level));
            assert(position < tree.cache.len);
            return tree.cache[@intCast(position)];
        }
        if (node.level == 0) return leaf(&tree.secret(node.index), node.index);
        return null;
    }

    /// The hash of `root`, from the leaves or the cached layer up. Upstream: `VrfKey::node`,
    /// which recurses. Here `pending` holds the nodes still to hash, a node's left child above
    /// its right one, and `done` the hashes of left children whose right sibling is not hashed
    /// yet, the lowest on top.
    fn node_hash(tree: *const Tree, root: Node) Digest {
        assert(root.level <= vrf_tree_depth);
        var pending: [vrf_tree_depth + 1]Node = undefined;
        var pending_count: u32 = 1;
        var done: [vrf_tree_depth + 1]Done = undefined;
        var done_count: u32 = 0;
        pending[0] = root;

        // Every node of the subtree is visited once at most.
        const visits_max = (@as(u64, 2) << @intCast(root.level)) - 1;
        for (0..visits_max) |_| {
            if (pending_count == 0) break;
            pending_count -= 1;
            const node = pending[pending_count];
            if (tree.terminal(node)) |hash| {
                done_count = done_push(&done, done_count, &.{ .level = node.level, .hash = hash });
            } else {
                assert(node.level > 0);
                assert(pending_count + 2 <= pending.len);
                pending[pending_count] = .{ .level = node.level - 1, .index = 2 * node.index + 1 };
                pending[pending_count + 1] = .{ .level = node.level - 1, .index = 2 * node.index };
                pending_count += 2;
            }
        }
        assert(pending_count == 0);
        assert(done_count == 1);
        assert(done[0].level == root.level);
        return done[0].hash;
    }
};

/// The hash of a subtree at `level`.
const Done = struct {
    level: u32,
    hash: Digest,
};

/// Adds a hashed subtree to `done`, and returns the new count. While the subtree on top is at
/// the same height, it is the left sibling: the two become their parent.
fn done_push(done: *[vrf_tree_depth + 1]Done, done_count: u32, subtree: *const Done) u32 {
    assert(done_count <= done.len);
    var count = done_count;
    var merged = subtree.*;
    for (0..vrf_tree_depth) |_| {
        if (count == 0) break;
        if (done[count - 1].level != merged.level) break;
        count -= 1;
        const parent = hash_pair(&.{ done[count].hash, merged.hash });
        merged.level += 1;
        merged.hash = parent;
    }
    // Below a waiting left sibling, only lower subtrees are hashed.
    if (count > 0) assert(done[count - 1].level > merged.level);
    assert(merged.level <= vrf_tree_depth);
    done[count] = merged;
    return count + 1;
}

/// A binary Merkle tree's node: the hash of its two children's digests, left then right.
/// Upstream: `keccak256::hash_pair`.
fn hash_pair(children: *const [2]Digest) Digest {
    const pair = std.mem.asBytes(children);
    assert(pair.len == 2 * keccak.digest_bytes);
    assert(pair[pair.len - 1] == children[1].bytes[keccak.digest_bytes - 1]);
    return keccak.keccak256(pair);
}

/// The leaf of `index`, which commits to `secret`: the specifications' `compute_vrf_leaf`.
/// Upstream: `leaf`.
fn leaf(secret: *const Digest, index: u64) Digest {
    var stream: Hasher = undefined;
    stream.init();
    stream.update(leaf_domain);
    stream.update(&secret.bytes);
    stream.update(&std.mem.toBytes(std.mem.nativeToLittle(u64, index)));
    assert(stream.offset == leaf_domain.len + keccak.digest_bytes + 8);
    return stream.finalize();
}

/// A seed, its range of slots, and one cached layer of its tree. Upstream: `VrfKey`.
pub const VrfKey = struct {
    seed: Seed,
    slots: SlotRange,
    /// Height of the cached layer.
    level: u32,
    /// The layer's nodes that hold a slot of the range, left to right, in the caller's storage.
    cache: []const Digest,
    root: Digest,

    /// The specification's key, over the whole tree (`0..2^31`). `storage` must hold at least
    /// `cache_nodes(SlotRange.all).?` digests. Upstream: `VrfKey::new`.
    pub fn init_full(target: *VrfKey, seed: *const Seed, storage: []Digest) void {
        target.init(seed, SlotRange.all, storage) catch unreachable;
        assert(target.slots.end == slots_max);
        assert(target.cache.len == cache_nodes(SlotRange.all).?);
    }

    /// Builds the key, hashing every slot of the range. An error if the range is empty or ends
    /// past `2^31`. `storage` holds the cached layer for as long as the key is used, and must
    /// have room for `cache_nodes(slots)` nodes. Upstream: `VrfKey::pruned`.
    pub fn init(
        target: *VrfKey,
        seed: *const Seed,
        slots: SlotRange,
        storage: []Digest,
    ) error{RangeInvalid}!void {
        const layer_cached = layer(slots) orelse return error.RangeInvalid;
        const count = layer_cached.nodes_count();
        assert(storage.len >= count);
        const uncached: Tree = .{ .seed = seed, .slots = slots, .level = null, .cache = &.{} };
        for (storage[0..count], layer_cached.first..) |*cached, index| {
            cached.* = uncached.node_hash(.{ .level = layer_cached.level, .index = index });
        }
        target.with_cache(seed, slots, layer_cached, storage[0..count]);
    }

    /// Takes the cached layer and hashes the root from it. Upstream: `VrfKey::with_cache`.
    fn with_cache(
        target: *VrfKey,
        seed: *const Seed,
        slots: SlotRange,
        layer_cached: Layer,
        cache: []const Digest,
    ) void {
        assert(cache.len == layer_cached.nodes_count());
        assert(slots.start < slots.end);
        target.* = .{
            .seed = seed.*,
            .slots = slots,
            .level = layer_cached.level,
            .cache = cache,
            .root = undefined,
        };
        target.root = target.tree().node_hash(.{ .level = vrf_tree_depth, .index = 0 });
    }

    fn tree(key: *const VrfKey) Tree {
        assert(key.slots.start < key.slots.end);
        assert(key.cache.len >= 1);
        return .{ .seed = &key.seed, .slots = key.slots, .level = key.level, .cache = key.cache };
    }

    /// Rebuilds a key from its seed, its root and a cache from `cache_to_bytes`, without hashing
    /// the range. An error if the cache is malformed or does not lead to `root`, and `target` is
    /// then undefined. `storage` holds the cached layer for as long as the key is used, and must
    /// have room for the nodes in `bytes`, or for `cache_nodes_max` if that is fewer.
    /// Upstream: `VrfKey::from_cache_bytes`.
    pub fn from_cache_bytes(
        target: *VrfKey,
        seed: *const Seed,
        root: *const Digest,
        bytes: []const u8,
        storage: []Digest,
    ) error{CacheInvalid}!void {
        assert(storage.len >= @min(cache_nodes_max, bytes.len / keccak.digest_bytes));
        if (bytes.len < cache_header_bytes) return error.CacheInvalid;
        const slots: SlotRange = .{
            .start = std.mem.readInt(u32, bytes[0..4], .little),
            .end = std.mem.readInt(u32, bytes[4..8], .little),
        };
        const layer_cached = layer(slots) orelse return error.CacheInvalid;
        const nodes_bytes = bytes[cache_header_bytes..];
        if (nodes_bytes.len % keccak.digest_bytes != 0) return error.CacheInvalid;
        const count = layer_cached.nodes_count();
        if (nodes_bytes.len / keccak.digest_bytes != count) return error.CacheInvalid;
        assert(count <= storage.len);

        @memcpy(std.mem.sliceAsBytes(storage[0..count]), nodes_bytes);
        target.with_cache(seed, slots, layer_cached, storage[0..count]);
        // The root pins the cached nodes, not where the range ends inside the first and last:
        // any other range treats a subtree beside one of its end slots wrongly, so that slot
        // fails.
        if (!target.root.equal(root)) return error.CacheInvalid;
        if (!target.opens(slots.start)) return error.CacheInvalid;
        if (!target.opens(slots.end - 1)) return error.CacheInvalid;
    }

    /// Whether the key's proof of `slot` opens under the key's root.
    fn opens(key: *const VrfKey, slot: u32) bool {
        assert(key.slots.contains(slot));
        var slot_proof: VrfProof = undefined;
        key.proof(slot, &slot_proof) catch return false;
        return verify_vrf_proof(&key.root, slot, &slot_proof);
    }

    /// Encodes the cache: `start` and `end` (4 little-endian bytes each), then the cached layer.
    /// It holds no secret. Returns the bytes written. Upstream: `VrfKey::cache_to_bytes`.
    pub fn cache_to_bytes(key: *const VrfKey, target: []u8) []const u8 {
        const nodes = std.mem.sliceAsBytes(key.cache);
        assert(key.cache.len <= cache_nodes_max);
        assert(target.len >= cache_header_bytes + nodes.len);
        std.mem.writeInt(u32, target[0..4], key.slots.start, .little);
        std.mem.writeInt(u32, target[4..8], key.slots.end, .little);
        @memcpy(target[cache_header_bytes..][0..nodes.len], nodes);
        return target[0 .. cache_header_bytes + nodes.len];
    }

    /// How many bytes `cache_to_bytes` writes for this key.
    pub fn cache_bytes(key: *const VrfKey) u32 {
        assert(key.cache.len >= 1);
        assert(key.cache.len <= cache_nodes_max);
        return @intCast(cache_header_bytes + key.cache.len * keccak.digest_bytes);
    }

    /// The proof of `slot`. An error outside the range. Upstream: `VrfKey::proof`.
    pub fn proof(key: *const VrfKey, slot: u32, target: *VrfProof) error{SlotNotInRange}!void {
        if (!key.slots.contains(slot)) return error.SlotNotInRange;
        assert(slot < slots_max);
        const key_tree = key.tree();
        target[0] = key_tree.secret(slot);
        for (target[1..], 0..) |*sibling, level| {
            const index = @as(u64, slot >> @intCast(level)) ^ 1;
            sibling.* = key_tree.node_hash(.{ .level = @intCast(level), .index = index });
        }
    }
};

/// Whether `proof` reveals the secret of `slot` under `root`, as the specifications'
/// `is_valid_vrf_proof`: the leaf commits to all of `slot`, and its 31 low bits choose the path.
/// Upstream: `verify_vrf_proof`, over `keccak256::path_fold`.
pub fn verify_vrf_proof(root: *const Digest, slot: u64, proof: *const VrfProof) bool {
    var current = leaf(&proof[0], slot);
    for (proof[1..], 0..) |*sibling, level| {
        assert(level < vrf_tree_depth);
        // Bit `level` of the slot says whether the node is the right child.
        const right = (slot >> @intCast(level)) & 1 == 1;
        const pair: [2]Digest = if (right) .{ sibling.*, current } else .{ current, sibling.* };
        current = hash_pair(&pair);
    }
    return current.equal(root);
}

/// The encoding of a proof: its 32 hashes, one after the other.
pub fn proof_to_bytes(proof: *const VrfProof) *const [proof_bytes]u8 {
    const result = std.mem.asBytes(proof);
    assert(result[0] == proof[0].bytes[0]);
    assert(result[proof_bytes - 1] == proof[vrf_tree_depth].bytes[keccak.digest_bytes - 1]);
    return result;
}

/// Every string of `proof_bytes` bytes is the encoding of one proof.
pub fn proof_from_bytes(bytes: *const [proof_bytes]u8) *const VrfProof {
    const result = std.mem.bytesAsValue(VrfProof, bytes);
    assert(result[0].bytes[0] == bytes[0]);
    assert(result[vrf_tree_depth].bytes[keccak.digest_bytes - 1] == bytes[proof_bytes - 1]);
    return result;
}

const testing = std.testing;
const vectors = @import("../testing/vectors.zig");

/// Upstream: `seed` in `crates/lean_vrf/tests/lean_vrf.rs`.
fn test_seed() Seed {
    const result = keccak.keccak256("leanxmss vrf test").bytes;
    assert(result.len == seed_bytes);
    assert(!std.mem.allEqual(u8, &result, 0));
    return result;
}

/// Upstream: `HIGH` in `crates/lean_vrf/tests/lean_vrf.rs`.
const test_high: u32 = (1 << 31) - 3000;

/// Ranges that do and do not start at zero or end at a power of two, low and high in the tree,
/// each with the root of its tree. Upstream: `RANGES` and `ROOTS`,
/// `crates/lean_vrf/tests/lean_vrf.rs:16`.
const test_ranges = [_]struct { slots: SlotRange, root: *const [64]u8 }{
    .{
        .slots = .{ .start = 0, .end = 1 },
        .root = "a642d9ee60c7f8f63e57df2c93caf0a7644e611311e534f800254039c0a324c2",
    },
    .{
        .slots = .{ .start = 0, .end = 1024 },
        .root = "74f00d092cb667bd3ebc3ca8d1c32f902bdef39eb0bbaff2bc07e119142aedc1",
    },
    .{
        .slots = .{ .start = 5, .end = 6 },
        .root = "d2b0026ddf95eebe4a37660ccd1f7d089b573dbe4e348b6addf08bde1bc886f6",
    },
    .{
        .slots = .{ .start = 3, .end = 1000 },
        .root = "6fd3d4c73573774044def0e5399b7c4340d43175a600f578a3042d17448100c0",
    },
    .{
        .slots = .{ .start = 700, .end = 1701 },
        .root = "e870a61f65ce148b9c46ed0694fee8c5c042a27b0e3d7234bfcca3ec5198142f",
    },
    .{
        .slots = .{ .start = 1023, .end = 1025 },
        .root = "232652ab99dc9a5ab82bb1d8d36c0840d033c84b198f3725e01023e7dda1aee6",
    },
    .{
        .slots = .{ .start = test_high, .end = test_high + 2000 },
        .root = "de9cb110436d10e78d34af89ab3e3bec5133e62f9104ab35746ff926d5254be9",
    },
    .{
        .slots = .{ .start = (1 << 31) - 5, .end = 1 << 31 },
        .root = "40b1326b90b44a5d63b0117a81025f1bdcc6cade43ad1af3adba58867b6f2ab7",
    },
};

comptime {
    assert(test_ranges.len == 8);
}

fn test_root(hex: *const [64]u8) !Digest {
    var root: Digest = undefined;
    const decoded = try vectors.hex_decode(&root.bytes, hex);
    assert(decoded.len == keccak.digest_bytes);
    return root;
}

// Upstream: `crates/lean_vrf/tests/lean_vrf.rs:28`, `vrf_ranges`.
test "vrf: every slot of a range opens under its known root, and no slot outside it" {
    const gpa = testing.allocator;
    const seed = test_seed();
    for (test_ranges) |range| {
        const slots = range.slots;
        const storage = try gpa.alloc(Digest, cache_nodes(slots).?);
        defer gpa.free(storage);
        var key: VrfKey = undefined;
        try key.init(&seed, slots, storage);
        try testing.expectEqualSlices(u8, &(try test_root(range.root)).bytes, &key.root.bytes);

        var proof: VrfProof = undefined;
        for (slots.start..slots.end) |slot| {
            try key.proof(@intCast(slot), &proof);
            try testing.expect(verify_vrf_proof(&key.root, slot, &proof));
        }
        try testing.expectError(error.SlotNotInRange, key.proof(slots.start -% 1, &proof));
        try testing.expectError(error.SlotNotInRange, key.proof(slots.end, &proof));
    }
}

// Upstream: `crates/lean_vrf/tests/lean_vrf.rs:45`, `vrf_bounds`.
test "vrf: a range is not empty and ends in the tree, and a proof opens its own slot only" {
    const seed = test_seed();
    var storage: [8]Digest = undefined;
    var key: VrfKey = undefined;
    const past: SlotRange = .{ .start = 0, .end = (1 << 31) + 1 };
    try testing.expectError(error.RangeInvalid, key.init(&seed, past, &storage));
    const empty: SlotRange = .{ .start = 5, .end = 5 };
    try testing.expectError(error.RangeInvalid, key.init(&seed, empty, &storage));
    try testing.expectEqual(null, cache_nodes(past));
    try testing.expectEqual(4, cache_nodes(.{ .start = 0, .end = 16 }).?);
    try testing.expectEqual(1 << 15, cache_nodes(.{ .start = 0, .end = 1 << 31 }).?);
    // The widest layer: a range of `2^30` slots that starts off a node's boundary.
    try testing.expectEqual(cache_nodes_max, cache_nodes(.{ .start = 1, .end = (1 << 30) + 1 }).?);
    try testing.expectEqual(1 << 15, cache_nodes(.{ .start = 1, .end = 1 << 31 }).?);

    try key.init(&seed, .{ .start = 0, .end = 16 }, &storage);
    var proof: VrfProof = undefined;
    try key.proof(9, &proof);
    try testing.expect(verify_vrf_proof(&key.root, 9, &proof));
    try testing.expect(!verify_vrf_proof(&key.root, 10, &proof));
    // The leaf commits to the whole slot, not only to the 31 bits that choose its path.
    try testing.expect(!verify_vrf_proof(&key.root, 9 + (1 << 31), &proof));

    // A proof is its 32 hashes, one after the other.
    const bytes = proof_to_bytes(&proof);
    try testing.expectEqualSlices(u8, &proof[0].bytes, bytes[0..32]);
    try testing.expectEqualSlices(u8, &proof[31].bytes, bytes[992..]);
    try testing.expect(verify_vrf_proof(&key.root, 9, proof_from_bytes(bytes)));
}

// Upstream: `crates/lean_vrf/tests/lean_vrf.rs:58`, `vrf_cache_bytes`: a key rebuilt from its
// cache has the same root, cache and proofs. A malformed cache, a wrong root and a wrong seed
// are refused, and no cache holds a secret.
test "vrf: a key rebuilt from its cache is the same key, and a wrong cache is refused" {
    const gpa = testing.allocator;
    const seed = test_seed();
    const zero: [32]u8 = @splat(0);
    const invalid = error.CacheInvalid;
    for (test_ranges) |range| {
        const slots = range.slots;
        const nodes = cache_nodes(slots).?;
        const storage_built = try gpa.alloc(Digest, nodes);
        defer gpa.free(storage_built);
        const storage = try gpa.alloc(Digest, nodes + 2);
        defer gpa.free(storage);
        const buffers = try gpa.alloc(u8, 2 * (cache_header_bytes + (nodes + 1) * 32));
        defer gpa.free(buffers);

        var built: VrfKey = undefined;
        try built.init(&seed, slots, storage_built);
        const cache = built.cache_to_bytes(buffers[0 .. buffers.len / 2]);
        try testing.expectEqual(built.cache_bytes(), cache.len);
        var proof_built: VrfProof = undefined;
        try built.proof(slots.start, &proof_built);
        // No cache holds a secret.
        try testing.expectEqual(null, std.mem.find(u8, cache, &proof_built[0].bytes));

        var key: VrfKey = undefined;
        try key.from_cache_bytes(&seed, &built.root, cache, storage);
        try testing.expectEqualSlices(u8, &(try test_root(range.root)).bytes, &key.root.bytes);
        const other = buffers[buffers.len / 2 ..];
        try testing.expectEqualSlices(u8, cache, key.cache_to_bytes(other));
        var proof: VrfProof = undefined;
        try key.proof(slots.start, &proof);
        try testing.expectEqualSlices(u8, proof_to_bytes(&proof_built), proof_to_bytes(&proof));

        const root = built.root;
        const zero_root: Digest = .{ .bytes = zero };
        try testing.expectError(invalid, key.from_cache_bytes(&seed, &zero_root, cache, storage));
        try testing.expectError(invalid, key.from_cache_bytes(&zero, &root, cache, storage));
        const short = cache[0 .. cache.len - 1];
        try testing.expectError(invalid, key.from_cache_bytes(&seed, &root, short, storage));
        @memcpy(other[0..cache.len], cache);
        @memset(other[cache.len..][0..32], 0);
        const long = other[0 .. cache.len + 32];
        try testing.expectError(invalid, key.from_cache_bytes(&seed, &root, long, storage));

        // Ranges with as many cached nodes, which the root alone does not tell apart.
        const wrong_ranges = [_]SlotRange{
            .{ .start = slots.start -% 1, .end = slots.end },
            .{ .start = slots.start + 1, .end = slots.end },
            .{ .start = slots.start, .end = slots.end - 1 },
            .{ .start = slots.start, .end = slots.end + 1 },
        };
        for (wrong_ranges) |wrong| {
            const wrong_cache = other[0..cache.len];
            std.mem.writeInt(u32, wrong_cache[0..4], wrong.start, .little);
            std.mem.writeInt(u32, wrong_cache[4..8], wrong.end, .little);
            const result = key.from_cache_bytes(&seed, &root, wrong_cache, storage);
            try testing.expectError(invalid, result);
        }
    }
}

// Upstream: `crates/lean_vrf/tests/lean_vrf.rs:41`, `vrf_many_cached_nodes`.
test "vrf: many cached nodes" {
    if (@import("builtin").mode == .debug) return error.SkipZigTest;
    const gpa = testing.allocator;
    const seed = test_seed();
    const slots: SlotRange = .{ .start = 12_345, .end = 162_345 };
    const storage = try gpa.alloc(Digest, cache_nodes(slots).?);
    defer gpa.free(storage);
    var key: VrfKey = undefined;
    try key.init(&seed, slots, storage);
    const expected = "b2a20b8e5d0a0b5ef079f5d0a73e64a46ce8c8970d8de1c06bfcd80dd6e73b55";
    try testing.expectEqualSlices(u8, &(try test_root(expected)).bytes, &key.root.bytes);
    var proof: VrfProof = undefined;
    for ([_]u32{ slots.start, 12_799, 12_800, 51_199, 51_200, slots.end - 1 }) |slot| {
        try key.proof(slot, &proof);
        try testing.expect(verify_vrf_proof(&key.root, slot, &proof));
    }
}

// Upstream: `bindings/rust/tests/vrf.rs`, `shared_vector`: the root every binding's tests pin.
test "vrf: the root the bindings pin" {
    const seed: Seed = @splat(9);
    const slots: SlotRange = .{ .start = 100, .end = 200 };
    var storage: [16]Digest = undefined;
    var key: VrfKey = undefined;
    try key.init(&seed, slots, storage[0..cache_nodes(slots).?]);
    const expected = "c7e3eaa5a1af5e528e56beb589b4d1c579f5fb8939ddd7f6b1ce2141bc096b45";
    try testing.expectEqualSlices(u8, &(try test_root(expected)).bytes, &key.root.bytes);
}
