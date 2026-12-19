//! leanVRF, a Merkle tree of depth 32 over SHAKE256 with one leaf per slot, specified in
//! `doc/lean_vrf/main.tex`.
//!
//! Every value is a `VrfValue` of 40 bytes, and `SHAKE256_40` is the first 40 bytes of SHAKE256
//! (`i`, `b` and `j` as 8 little-endian bytes, `h` as 1 byte):
//!
//!     secret batch b   SHAKE256("VRF_SECRET" | seed | b) read to 1024 * 40 bytes
//!     secret i         the 40 bytes at 40 (i mod 1024) of secret batch floor(i / 1024)
//!     leaf i           SHAKE256_40("VRF_LEAF" | secret i | i)
//!     node             SHAKE256_40(left | right)
//!     surrogate        SHAKE256_40("VRF_SURROGATE" | seed | j | h), for a subtree at height h,
//!                      index j, with no slot of the range; nobody can open it
//!
//! A `VrfKey` caches one layer of about `sqrt(R)` nodes for a range of `R` slots in storage the
//! caller owns, `cache_nodes_max` nodes at most.
//!
//! Upstream: `crates/lean_vrf/src/lib.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const keccak = @import("../keccak.zig");
const assert = stdx.assert;

/// Depth of the tree: `2^32` slots, every `u32`. Upstream: `VRF_TREE_DEPTH`.
pub const vrf_tree_depth = 32;
/// One past the last slot of the tree.
pub const slots_max: u64 = 1 << vrf_tree_depth;

/// Byte length of a `VrfValue`. Upstream: `VRF_VALUE_LEN`.
pub const vrf_value_bytes = 40;
/// A secret, a leaf, a node or a surrogate of the tree. Upstream: `VrfValue`.
pub const VrfValue = [vrf_value_bytes]u8;

pub const seed_bytes = 32;
pub const Seed = [seed_bytes]u8;

/// A slot's secret, then its leaf's 32 siblings. Its bytes in memory are its encoding.
/// Upstream: `VrfProof`.
pub const VrfProof = [vrf_tree_depth + 1]VrfValue;
pub const proof_bytes = (vrf_tree_depth + 1) * vrf_value_bytes;

const secret_domain = "VRF_SECRET";
const leaf_domain = "VRF_LEAF";
const surrogate_domain = "VRF_SURROGATE";

/// Height of the subtree one secret batch covers: `2^secret_batch_log` secrets.
/// Upstream: `SECRET_BATCH_LOG`.
const secret_batch_log = 10;
const secret_batch_slots = 1 << secret_batch_log;

/// The cached layer of the widest range is half the tree up: `2^16` nodes for the whole tree.
pub const cache_nodes_max = 1 << (vrf_tree_depth / 2);
/// The range of a cache, as its first and last slot (inclusive).
const cache_header_bytes = 8;
/// The most bytes `cache_to_bytes` writes.
pub const cache_bytes_max = cache_header_bytes + cache_nodes_max * vrf_value_bytes;

comptime {
    assert(proof_bytes == 1320);
    assert(@sizeOf(VrfProof) == proof_bytes);
    assert(@alignOf(VrfProof) == 1);
    assert(cache_nodes_max == 65536);
    assert(secret_domain.len + seed_bytes + 8 == 50);
    assert(surrogate_domain.len + seed_bytes + 8 + 1 == 54);
    assert(leaf_domain.len + vrf_value_bytes + 8 == 56);
    assert(2 * vrf_value_bytes == 80);
}

/// An inclusive range of slots `first..=last`. Upstream: `RangeInclusive<u32>`.
pub const SlotRange = struct {
    first: u32,
    last: u32,

    pub const all: SlotRange = .{ .first = 0, .last = std.math.maxInt(u32) };

    pub fn valid(slots: SlotRange) bool {
        return slots.first <= slots.last;
    }

    pub fn contains(slots: SlotRange, slot: u32) bool {
        return slots.first <= slot and slot <= slots.last;
    }

    /// Exclusive upper bound in `u64`.
    pub fn end_exclusive(slots: SlotRange) u64 {
        assert(slots.valid());
        const end = @as(u64, slots.last) + 1;
        assert(end <= slots_max);
        return end;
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

/// The cached layer's height and its first and last node index. Null if empty.
/// Upstream: `layer`.
fn layer(slots: SlotRange) ?Layer {
    if (!slots.valid()) return null;
    const span = slots.end_exclusive() - slots.first;
    const subtree_height = stdx.log2_ceil(span);
    const level: u32 = @intCast(stdx.div_ceil(subtree_height, 2));
    assert(subtree_height <= vrf_tree_depth);
    assert(level <= vrf_tree_depth / 2);
    return .{
        .level = level,
        .first = slots.first >> @intCast(level),
        .last = slots.last >> @intCast(level),
    };
}

/// How many nodes the cached layer of `slots` has, which is how much storage its key needs.
/// Null if the range is empty.
pub fn cache_nodes(slots: SlotRange) ?u32 {
    const layer_cached = layer(slots) orelse return null;
    return layer_cached.nodes_count();
}

/// `SHAKE256_40` of `parts` concatenated. Upstream: `shake40`.
fn shake40(parts: []const []const u8) VrfValue {
    assert(parts.len >= 1);
    var out: VrfValue = undefined;
    keccak.shake256(parts, &out);
    assert(out.len == vrf_value_bytes);
    return out;
}

/// A binary Merkle tree's node: `SHAKE256_40(left | right)`.
fn hash_pair(children: *const [2]VrfValue) VrfValue {
    return shake40(&.{ &children[0], &children[1] });
}

/// The leaf of `index`, which commits to `secret`.
fn leaf_hash(secret: *const VrfValue, index: u64) VrfValue {
    var index_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &index_le, index, .little);
    return shake40(&.{ leaf_domain, secret, &index_le });
}

fn surrogate_hash(seed: *const Seed, level: u32, index: u64) VrfValue {
    assert(level <= vrf_tree_depth);
    var index_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &index_le, index, .little);
    const height_byte = [1]u8{@intCast(level)};
    return shake40(&.{ surrogate_domain, seed, &index_le, &height_byte });
}

/// One squeezed 1024-slot secret batch, reused across adjacent leaves.
const SecretBatch = struct {
    batch_id: u64,
    count: u32,
    values: [secret_batch_slots]VrfValue,

    fn init(target: *SecretBatch) void {
        target.batch_id = std.math.maxInt(u64);
        target.count = 0;
        assert(target.count == 0);
        assert(target.batch_id == std.math.maxInt(u64));
    }

    fn wipe(batch: *SecretBatch) void {
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(&batch.values));
        batch.batch_id = std.math.maxInt(u64);
        batch.count = 0;
        assert(batch.count == 0);
    }

    fn secret(batch: *SecretBatch, seed: *const Seed, slot: u64, slots_end: u64) VrfValue {
        assert(slot < slots_end);
        const id = slot >> secret_batch_log;
        const pos: u32 = @intCast(slot & (secret_batch_slots - 1));
        if (batch.batch_id != id or pos >= batch.count) {
            const batch_start = id << secret_batch_log;
            const count: u32 = @intCast(@min(secret_batch_slots, slots_end - batch_start));
            var id_le: [8]u8 = undefined;
            std.mem.writeInt(u64, &id_le, id, .little);
            const bytes = std.mem.sliceAsBytes(batch.values[0..count]);
            keccak.shake256(&.{ secret_domain, seed, &id_le }, bytes);
            batch.batch_id = id;
            batch.count = count;
        }
        assert(pos < batch.count);
        return batch.values[pos];
    }
};

/// A node of the tree: its height, 0 the leaves, and its index at that height.
const Node = struct {
    level: u32,
    index: u64,
};

const Done = struct {
    level: u32,
    value: VrfValue,
};

fn done_push(done: *[vrf_tree_depth + 1]Done, done_count: u32, subtree: *const Done) u32 {
    assert(done_count <= done.len);
    var count = done_count;
    var merged = subtree.*;
    for (0..vrf_tree_depth) |_| {
        if (count == 0) break;
        if (done[count - 1].level != merged.level) break;
        count -= 1;
        const parent = hash_pair(&.{ done[count].value, merged.value });
        merged.level += 1;
        merged.value = parent;
    }
    if (count > 0) assert(done[count - 1].level > merged.level);
    assert(merged.level <= vrf_tree_depth);
    done[count] = merged;
    return count + 1;
}

/// A seed and its range of slots, with one layer of the tree if cached.
const Tree = struct {
    seed: *const Seed,
    slots: SlotRange,
    level: ?u32,
    cache: []const VrfValue,

    fn terminal(tree: *const Tree, node: Node, batch: *SecretBatch) ?VrfValue {
        assert(node.level <= vrf_tree_depth);
        assert(node.index < slots_max >> @intCast(node.level));
        const first = node.index << @intCast(node.level);
        const end = (node.index + 1) << @intCast(node.level);
        if (end <= tree.slots.first or first >= tree.slots.end_exclusive()) {
            return surrogate_hash(tree.seed, node.level, node.index);
        }
        if (tree.level != null and tree.level.? == node.level) {
            const position = node.index - (tree.slots.first >> @intCast(node.level));
            assert(position < tree.cache.len);
            return tree.cache[@intCast(position)];
        }
        if (node.level == 0) {
            const s = batch.secret(tree.seed, node.index, tree.slots.end_exclusive());
            return leaf_hash(&s, node.index);
        }
        return null;
    }

    fn node_hash(tree: *const Tree, root: Node, batch: *SecretBatch) VrfValue {
        assert(root.level <= vrf_tree_depth);
        var pending: [vrf_tree_depth + 1]Node = undefined;
        var pending_count: u32 = 1;
        var done: [vrf_tree_depth + 1]Done = undefined;
        var done_count: u32 = 0;
        pending[0] = root;

        const visits_max = (@as(u64, 2) << @intCast(root.level)) - 1;
        for (0..visits_max) |_| {
            if (pending_count == 0) break;
            pending_count -= 1;
            const node = pending[pending_count];
            if (tree.terminal(node, batch)) |val| {
                done_count = done_push(&done, done_count, &.{ .level = node.level, .value = val });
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
        return done[0].value;
    }
};

/// A seed, its range of slots, and one cached layer of its tree. Upstream: `VrfKey`.
pub const VrfKey = struct {
    seed: Seed,
    slots: SlotRange,
    level: u32,
    cache: []const VrfValue,
    root: VrfValue,

    /// The specification's key, over the whole tree (`0..=2^32 - 1`). Upstream: `VrfKey::new`.
    pub fn init_full(target: *VrfKey, seed: *const Seed, storage: []VrfValue) void {
        target.init(seed, SlotRange.all, storage) catch unreachable;
        assert(target.slots.first == 0);
        assert(target.slots.last == std.math.maxInt(u32));
    }

    /// Builds the key over `slots`, hashing every slot once. An error if empty.
    /// Upstream: `VrfKey::pruned`.
    pub fn init(
        target: *VrfKey,
        seed: *const Seed,
        slots: SlotRange,
        storage: []VrfValue,
    ) error{RangeInvalid}!void {
        const layer_cached = layer(slots) orelse return error.RangeInvalid;
        const count = layer_cached.nodes_count();
        assert(storage.len >= count);
        var batch: SecretBatch = undefined;
        batch.init();
        defer batch.wipe();
        const uncached: Tree = .{ .seed = seed, .slots = slots, .level = null, .cache = &.{} };
        for (storage[0..count], 0..) |*cached, offset| {
            const index = @as(u64, layer_cached.first) + offset;
            cached.* = uncached.node_hash(.{ .level = layer_cached.level, .index = index }, &batch);
        }
        target.with_cache(seed, slots, layer_cached, storage[0..count]);
    }

    fn with_cache(
        target: *VrfKey,
        seed: *const Seed,
        slots: SlotRange,
        layer_cached: Layer,
        cache: []const VrfValue,
    ) void {
        assert(cache.len == layer_cached.nodes_count());
        assert(slots.valid());
        target.* = .{
            .seed = seed.*,
            .slots = slots,
            .level = layer_cached.level,
            .cache = cache,
            .root = undefined,
        };
        var batch: SecretBatch = undefined;
        batch.init();
        target.root = target.tree().node_hash(.{ .level = vrf_tree_depth, .index = 0 }, &batch);
    }

    fn tree(key: *const VrfKey) Tree {
        assert(key.slots.valid());
        assert(key.cache.len >= 1);
        return .{ .seed = &key.seed, .slots = key.slots, .level = key.level, .cache = key.cache };
    }

    /// Rebuilds a key from its seed, root, and cache bytes without hashing the range.
    /// Upstream: `VrfKey::from_cache_bytes`.
    pub fn from_cache_bytes(
        target: *VrfKey,
        seed: *const Seed,
        root: *const VrfValue,
        bytes: []const u8,
        storage: []VrfValue,
    ) error{CacheInvalid}!void {
        assert(storage.len >= @min(cache_nodes_max, bytes.len / vrf_value_bytes));
        if (bytes.len < cache_header_bytes) return error.CacheInvalid;
        const slots: SlotRange = .{
            .first = std.mem.readInt(u32, bytes[0..4], .little),
            .last = std.mem.readInt(u32, bytes[4..8], .little),
        };
        const layer_cached = layer(slots) orelse return error.CacheInvalid;
        const nodes_bytes = bytes[cache_header_bytes..];
        if (nodes_bytes.len % vrf_value_bytes != 0) return error.CacheInvalid;
        const count = layer_cached.nodes_count();
        if (nodes_bytes.len / vrf_value_bytes != count) return error.CacheInvalid;
        assert(count <= storage.len);

        @memcpy(std.mem.sliceAsBytes(storage[0..count]), nodes_bytes);
        target.with_cache(seed, slots, layer_cached, storage[0..count]);
        if (!std.mem.eql(u8, &target.root, root)) return error.CacheInvalid;
        if (!target.opens(slots.first)) return error.CacheInvalid;
        if (!target.opens(slots.last)) return error.CacheInvalid;
    }

    fn opens(key: *const VrfKey, slot: u32) bool {
        assert(key.slots.contains(slot));
        var slot_proof: VrfProof = undefined;
        key.proof(slot, &slot_proof) catch return false;
        return verify_vrf_proof(&key.root, slot, &slot_proof);
    }

    /// Encodes the cache: `first` and `last` (4 little-endian bytes each), then the cached layer.
    /// Upstream: `VrfKey::cache_to_bytes`.
    pub fn cache_to_bytes(key: *const VrfKey, target: []u8) []const u8 {
        const nodes = std.mem.sliceAsBytes(key.cache);
        assert(key.cache.len <= cache_nodes_max);
        assert(target.len >= cache_header_bytes + nodes.len);
        std.mem.writeInt(u32, target[0..4], key.slots.first, .little);
        std.mem.writeInt(u32, target[4..8], key.slots.last, .little);
        @memcpy(target[cache_header_bytes..][0..nodes.len], nodes);
        return target[0 .. cache_header_bytes + nodes.len];
    }

    pub fn cache_bytes(key: *const VrfKey) u32 {
        assert(key.cache.len >= 1);
        assert(key.cache.len <= cache_nodes_max);
        return @intCast(cache_header_bytes + key.cache.len * vrf_value_bytes);
    }

    /// The proof of `slot`. An error outside the range. Upstream: `VrfKey::proof`.
    pub fn proof(key: *const VrfKey, slot: u32, target: *VrfProof) error{SlotNotInRange}!void {
        if (!key.slots.contains(slot)) return error.SlotNotInRange;
        var batch: SecretBatch = undefined;
        batch.init();
        defer batch.wipe();
        const key_tree = key.tree();
        target[0] = batch.secret(&key.seed, slot, key.slots.end_exclusive());
        for (target[1..], 0..) |*sibling, lvl| {
            const index = (@as(u64, slot) >> @intCast(lvl)) ^ 1;
            sibling.* = key_tree.node_hash(.{ .level = @intCast(lvl), .index = index }, &batch);
        }
        assert(key.slots.contains(slot));
    }
};

/// Whether `proof` reveals the secret of `slot` under `root`. Upstream: `verify_vrf_proof`.
pub fn verify_vrf_proof(root: *const VrfValue, slot: u64, proof: *const VrfProof) bool {
    var current = leaf_hash(&proof[0], slot);
    for (proof[1..], 0..) |*sibling, lvl| {
        assert(lvl < vrf_tree_depth);
        const right = (slot >> @intCast(lvl)) & 1 == 1;
        const pair: [2]VrfValue = if (right) .{ sibling.*, current } else .{ current, sibling.* };
        current = hash_pair(&pair);
    }
    return std.mem.eql(u8, &current, root);
}

/// The encoding of a proof: its 33 values, one after the other.
pub fn proof_to_bytes(proof: *const VrfProof) *const [proof_bytes]u8 {
    const result = std.mem.asBytes(proof);
    assert(result[0] == proof[0][0]);
    assert(result[proof_bytes - 1] == proof[vrf_tree_depth][vrf_value_bytes - 1]);
    return result;
}

/// Every string of `proof_bytes` bytes is the encoding of one proof.
pub fn proof_from_bytes(bytes: *const [proof_bytes]u8) *const VrfProof {
    const result = std.mem.bytesAsValue(VrfProof, bytes);
    assert(result[0][0] == bytes[0]);
    assert(result[vrf_tree_depth][vrf_value_bytes - 1] == bytes[proof_bytes - 1]);
    return result;
}

const testing = std.testing;
const vectors = @import("../testing/vectors.zig");

fn test_seed() Seed {
    const result = keccak.keccak256("leanxmss vrf test").bytes;
    assert(result.len == seed_bytes);
    assert(!std.mem.allEqual(u8, &result, 0));
    return result;
}

const test_high: u32 = std.math.maxInt(u32) - 2999;

// Upstream: `RANGES` and `ROOTS`, `crates/lean_vrf/tests/lean_vrf.rs:18`.
const test_ranges = [_]struct { slots: SlotRange, root: *const [80]u8 }{
    .{
        .slots = .{ .first = 0, .last = 0 },
        .root = "b21394cc8ae2c395cfbb6a4e95b0797eff67b7f9bf9cfb400690aae48cbd52c1584aae4ae3b0e691",
    },
    .{
        .slots = .{ .first = 0, .last = 1023 },
        .root = "c1ca81441b463b03d6f9ab54e692637c18279265b9bc3ce03f40a63e4c63d347c1db9b425108149f",
    },
    .{
        .slots = .{ .first = 5, .last = 5 },
        .root = "ac5340712811b71e34e47adf17e4a65706451bccfd2a52efd5a6d91933b773b68ae3e9dbdc39cf54",
    },
    .{
        .slots = .{ .first = 3, .last = 999 },
        .root = "609a86e82fa32c4359b418c3d510a9c514e56efe3c0ec4b4c633985d838e5851f6f71f9f26202b38",
    },
    .{
        .slots = .{ .first = 700, .last = 1700 },
        .root = "a15bca7202a459294a7bd73941849ff98b6535bcd60c9432a396ecb760ce13babea6b0c0f38a1eef",
    },
    .{
        .slots = .{ .first = 1023, .last = 1024 },
        .root = "2ee5c79df70d71f385d5d79a3736420c02d2dcb26b8f2724806d3837ddc4df028726d0db25c03f4b",
    },
    .{
        .slots = .{ .first = (1 << 31) - 3, .last = (1 << 31) + 2 },
        .root = "6405e59729dec5164b0e05beff7045899cf075a9b11331203621f67cb19f77964edea0bd16dc9d75",
    },
    .{
        .slots = .{ .first = test_high, .last = test_high + 1999 },
        .root = "b7b1e30a1687181181e8439646d1c5abcfd85d1e9cb0e34c7eff9238d1bc859bcc8c4abcc8b4c60f",
    },
    .{
        .slots = .{ .first = std.math.maxInt(u32) - 4, .last = std.math.maxInt(u32) },
        .root = "295413220c0280a4d38e9e5ce22a6ca0ab81bb3c3d4aea5350194657fdadd68b3ee5a7c405698b1a",
    },
};

comptime {
    assert(test_ranges.len == 9);
}

fn test_root(hex: *const [80]u8) !VrfValue {
    var root: VrfValue = undefined;
    const decoded = try vectors.hex_decode(&root, hex);
    assert(decoded.len == vrf_value_bytes);
    return root;
}

// Upstream: `crates/lean_vrf/tests/lean_vrf.rs:108`, `vrf_ranges`.
test "vrf: every slot of a range opens under its known root, and no slot outside it" {
    const gpa = testing.allocator;
    const seed = test_seed();
    for (test_ranges) |range| {
        const slots = range.slots;
        const storage = try gpa.alloc(VrfValue, cache_nodes(slots).?);
        defer gpa.free(storage);
        var key: VrfKey = undefined;
        try key.init(&seed, slots, storage);
        try testing.expectEqualSlices(u8, &(try test_root(range.root)), &key.root);

        var proof: VrfProof = undefined;
        var slot: u64 = slots.first;
        while (slot <= slots.last) : (slot += 1) {
            try key.proof(@intCast(slot), &proof);
            try testing.expect(verify_vrf_proof(&key.root, slot, &proof));
        }
        try testing.expectError(error.SlotNotInRange, key.proof(slots.first -% 1, &proof));
        try testing.expectError(error.SlotNotInRange, key.proof(slots.last +% 1, &proof));
    }
}

// Upstream: `crates/lean_vrf/tests/lean_vrf.rs:125`, `vrf_bounds`.
test "vrf: a range is not empty and a proof opens its own slot only" {
    const seed = test_seed();
    var storage: [8]VrfValue = undefined;
    var key: VrfKey = undefined;
    const empty: SlotRange = .{ .first = 5, .last = 4 };
    try testing.expectError(error.RangeInvalid, key.init(&seed, empty, &storage));
    try testing.expectEqual(null, cache_nodes(empty));
    try testing.expectEqual(4, cache_nodes(.{ .first = 0, .last = 15 }).?);
    try testing.expectEqual(cache_nodes_max, cache_nodes(SlotRange.all).?);
    // An off-boundary range of `2^30` slots uses `level = 15` and spans one extra node.
    try testing.expectEqual((1 << 15) + 1, cache_nodes(.{ .first = 1, .last = 1 << 30 }).?);

    try key.init(&seed, .{ .first = 0, .last = 15 }, &storage);
    var proof: VrfProof = undefined;
    try key.proof(9, &proof);
    try testing.expect(verify_vrf_proof(&key.root, 9, &proof));
    try testing.expect(!verify_vrf_proof(&key.root, 10, &proof));
    try testing.expect(!verify_vrf_proof(&key.root, 9 + (@as(u64, 1) << 32), &proof));

    const bytes = proof_to_bytes(&proof);
    try testing.expectEqualSlices(u8, &proof[0], bytes[0..vrf_value_bytes]);
    const tail = bytes[proof_bytes - vrf_value_bytes ..];
    try testing.expectEqualSlices(u8, &proof[vrf_tree_depth], tail);
    try testing.expect(verify_vrf_proof(&key.root, 9, proof_from_bytes(bytes)));
}

// Upstream: `crates/lean_vrf/tests/lean_vrf.rs:141`, `vrf_cache_bytes`.
test "vrf: a key rebuilt from its cache is the same key, and a wrong cache is refused" {
    const gpa = testing.allocator;
    const seed = test_seed();
    const zero_seed: Seed = @splat(0);
    const zero_root: VrfValue = @splat(0);
    const invalid = error.CacheInvalid;
    for (test_ranges) |range| {
        const slots = range.slots;
        const nodes = cache_nodes(slots).?;
        const storage_built = try gpa.alloc(VrfValue, nodes);
        defer gpa.free(storage_built);
        const storage = try gpa.alloc(VrfValue, nodes + 2);
        defer gpa.free(storage);
        const buffers = try gpa.alloc(u8, 2 * (cache_header_bytes + (nodes + 1) * vrf_value_bytes));
        defer gpa.free(buffers);

        var built: VrfKey = undefined;
        try built.init(&seed, slots, storage_built);
        const cache = built.cache_to_bytes(buffers[0 .. buffers.len / 2]);
        try testing.expectEqual(built.cache_bytes(), cache.len);
        var proof_built: VrfProof = undefined;
        try built.proof(slots.first, &proof_built);
        try testing.expectEqual(null, std.mem.find(u8, cache, &proof_built[0]));

        var key: VrfKey = undefined;
        try key.from_cache_bytes(&seed, &built.root, cache, storage);
        try testing.expectEqualSlices(u8, &(try test_root(range.root)), &key.root);
        const other = buffers[buffers.len / 2 ..];
        try testing.expectEqualSlices(u8, cache, key.cache_to_bytes(other));
        var proof: VrfProof = undefined;
        try key.proof(slots.first, &proof);
        try testing.expectEqualSlices(u8, proof_to_bytes(&proof_built), proof_to_bytes(&proof));

        const root = built.root;
        try testing.expectError(invalid, key.from_cache_bytes(&seed, &zero_root, cache, storage));
        try testing.expectError(invalid, key.from_cache_bytes(&zero_seed, &root, cache, storage));
        const short = cache[0 .. cache.len - 1];
        try testing.expectError(invalid, key.from_cache_bytes(&seed, &root, short, storage));
        @memcpy(other[0..cache.len], cache);
        @memset(other[cache.len..][0..vrf_value_bytes], 0);
        const long = other[0 .. cache.len + vrf_value_bytes];
        try testing.expectError(invalid, key.from_cache_bytes(&seed, &root, long, storage));

        const wrong_ranges = [_]SlotRange{
            .{ .first = slots.first -% 1, .last = slots.last },
            .{ .first = slots.first +% 1, .last = slots.last },
            .{ .first = slots.first, .last = slots.last -% 1 },
            .{ .first = slots.first, .last = slots.last +% 1 },
        };
        for (wrong_ranges) |wrong| {
            const wrong_cache = other[0..cache.len];
            std.mem.writeInt(u32, wrong_cache[0..4], wrong.first, .little);
            std.mem.writeInt(u32, wrong_cache[4..8], wrong.last, .little);
            const result = key.from_cache_bytes(&seed, &root, wrong_cache, storage);
            try testing.expectError(invalid, result);
        }
    }
}

// Upstream: `crates/lean_vrf/tests/lean_vrf.rs:47`, `vrf_many_cached_nodes`.
test "vrf: many cached nodes" {
    if (@import("builtin").mode == .debug) return error.SkipZigTest;
    const gpa = testing.allocator;
    const seed = test_seed();
    const slots: SlotRange = .{ .first = 12_345, .last = 162_344 };
    const storage = try gpa.alloc(VrfValue, cache_nodes(slots).?);
    defer gpa.free(storage);
    var key: VrfKey = undefined;
    try key.init(&seed, slots, storage);
    const expected = "9903f6b6ccc6a0bde4c068f56648f1c5e390f359" ++
        "3248315f64c3e06a6204db800382b1d0a950d3d6";
    try testing.expectEqualSlices(u8, &(try test_root(expected)), &key.root);
    var proof: VrfProof = undefined;
    for ([_]u32{ slots.first, 12_799, 12_800, 51_199, 51_200, slots.last }) |slot| {
        try key.proof(slot, &proof);
        try testing.expect(verify_vrf_proof(&key.root, slot, &proof));
    }
}

// Upstream: `bindings/rust/tests/vrf.rs:25`, `shared_vector`: the root every binding's tests pin.
test "vrf: the root the bindings pin" {
    const seed: Seed = @splat(9);
    const slots: SlotRange = .{ .first = 100, .last = 199 };
    var storage: [16]VrfValue = undefined;
    var key: VrfKey = undefined;
    try key.init(&seed, slots, storage[0..cache_nodes(slots).?]);
    const expected = "7ceb04e3aeec914e9a1b97242e35cd77040a0585" ++
        "a85e44e87aaf217fe81494d340caab218024afca";
    try testing.expectEqualSlices(u8, &(try test_root(expected)), &key.root);
}
