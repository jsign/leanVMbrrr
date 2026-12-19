//! One Merkle tree over the `2^32` one-time keys (`cached_level` up in `Tree`, the levels
//! below hashed again per path). A pruned key has a range of its leaves: node `j` of a level
//! is real when a leaf of the range is under it, the hash of its two children, and otherwise a
//! surrogate node, derived from the seed via SHAKE256 in place of its subtree.
//!
//! Nothing here allocates: the caller owns the storage holding `upper`, sized by
//! `storage_nodes(leaves)`.
//!
//! Upstream: `crates/lean_xmss/src/tree.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const hash = @import("lean_xmss_hash.zig");
const wots = @import("lean_xmss_wots.zig");
const xmss = @import("lean_xmss.zig");
const assert = stdx.assert;
const Digest = hash.Digest;
const PublicParam = hash.PublicParam;
const SecretKey = hash.SecretKey;
const LeafIndex = xmss.LeafIndex;
const LeafRange = xmss.LeafRange;

pub const tree_height = xmss.lifetime_log;
/// The lowest level a `Tree` stores, whose nodes each cover up to `2^10` leaves.
/// Upstream: `CACHED_LEVEL`.
pub const cached_level: u32 = 10;
const subtree_leaves: u32 = 1 << cached_level;
/// Levels `cached_level..=tree_height` stored in `Tree`.
pub const upper_levels_count: u32 = tree_height - cached_level + 1;
/// The most nodes at `cached_level`, for the whole tree of `2^32` leaves.
pub const cached_nodes_max: u32 = 1 << (tree_height - cached_level);
/// The most nodes across `upper` for any range.
pub const storage_nodes_max: u32 = (@as(u32, 1) << (tree_height - cached_level + 1)) - 1;
const cache_header_bytes = 8;

/// Scratch buffers for hashing one subtree below `cached_level`.
const Scratch = struct {
    current: [subtree_leaves]Digest,
    next: [subtree_leaves / 2]Digest,
};

comptime {
    assert(tree_height == 32);
    assert(cached_level < tree_height);
    assert(subtree_leaves == 1024);
    assert(upper_levels_count == 23);
    assert(cached_nodes_max == 4_194_304);
    assert(storage_nodes_max == 8_388_607);
}

/// A node of the tree: its level, 0 the leaves, and its index on that level.
pub const NodePosition = struct {
    level: u32,
    index: u32,
};

/// The address of node `position.index` at `position.level`. Upstream: `node_adrs`.
pub fn node_adrs(position: NodePosition) hash.Adrs {
    assert(position.level >= 1);
    assert(position.level <= tree_height);
    return hash.adrs(.{
        .typ = hash.adrs_tree,
        .word2 = position.level,
        .word3 = position.index,
    });
}

/// The Merkle parent at `position`. Upstream: `node`.
pub fn node(
    public_parameter: *const PublicParam,
    position: NodePosition,
    children: *const [2]Digest,
) Digest {
    const a = node_adrs(position);
    return hash.th(public_parameter, &a, std.mem.sliceAsBytes(children));
}

/// The root that `leaf`, at leaf index `leaf_index`, and its `path` reach.
/// Upstream: `tree_fold`.
pub fn tree_fold(
    public_parameter: *const PublicParam,
    leaf_index: LeafIndex,
    leaf: Digest,
    path: []const Digest,
) Digest {
    assert(path.len <= tree_height);
    var current = leaf;
    for (path, 0..) |*sibling, level_below| {
        const right = (leaf_index >> @intCast(level_below)) & 1 == 1;
        const pair: [2]Digest = if (right) .{ sibling.*, current } else .{ current, sibling.* };
        const level: u32 = @intCast(level_below + 1);
        const position: NodePosition = .{ .level = level, .index = above(leaf_index, level) };
        current = node(public_parameter, position, &pair);
    }
    return current;
}

/// The index of the node of `level` above `leaf`. Upstream: `above`.
pub fn above(leaf: LeafIndex, level: u32) u32 {
    assert(level <= tree_height);
    // Shift in `u64` because `level` may be `tree_height` (32).
    const result: u32 = @intCast(@as(u64, leaf) >> @intCast(level));
    assert(@as(u64, result) < (@as(u64, 1) << @intCast(tree_height - level)));
    return result;
}

/// How many nodes `leaves` holds at `cached_level`. Null if `leaves` is empty.
pub fn cached_nodes(leaves: LeafRange) ?u32 {
    if (!leaves.valid()) return null;
    const count = above(leaves.last, cached_level) - above(leaves.first, cached_level) + 1;
    assert(count >= 1);
    assert(count <= cached_nodes_max);
    return count;
}

/// Total nodes across levels `cached_level..=tree_height` needed for `leaves`.
/// Null if `leaves` is empty.
pub fn storage_nodes(leaves: LeafRange) ?u32 {
    if (!leaves.valid()) return null;
    var total: u32 = 0;
    for (cached_level..tree_height + 1) |level_index| {
        const level: u32 = @intCast(level_index);
        total += above(leaves.last, level) - above(leaves.first, level) + 1;
    }
    assert(total >= cached_nodes(leaves).?);
    assert(total <= storage_nodes_max);
    return total;
}

/// Storage nodes needed to load a cache encoding, or null if the encoding is malformed.
pub fn cache_storage_nodes(bytes: []const u8) ?u32 {
    if (bytes.len < cache_header_bytes) return null;
    const leaves: LeafRange = .{
        .first = std.mem.readInt(u32, bytes[0..4], .little),
        .last = std.mem.readInt(u32, bytes[4..8], .little),
    };
    const count = cached_nodes(leaves) orelse return null;
    if (bytes.len - cache_header_bytes != @as(u64, count) * hash.hash_bytes) return null;
    return storage_nodes(leaves);
}

/// The surrogate node `j` of `level`: the first `n` bytes of SHAKE256 of
/// `P | ADRSc(SURROGATE, 0, level, j) | S`. Upstream: `surrogate`.
fn surrogate(
    public_parameter: *const PublicParam,
    seed: *const SecretKey,
    level: u32,
    j: u32,
) Digest {
    assert(level <= tree_height);
    const a = hash.adrs(.{ .typ = hash.adrs_surrogate, .word2 = level, .word3 = j });
    var out: [1]Digest = undefined;
    hash.secrets(public_parameter, seed, &a, &out);
    assert(a[9] == hash.adrs_surrogate);
    return out[0];
}

/// Node `j` of `level`: of `nodes` (starting above `first`), or a surrogate.
/// Upstream: `node_or_surrogate`.
fn node_or_surrogate(
    public_parameter: *const PublicParam,
    seed: *const SecretKey,
    nodes: []const Digest,
    first: LeafIndex,
    level: u32,
    j: u32,
) Digest {
    assert(level <= tree_height);
    const base = above(first, level);
    if (j >= base and j - base < nodes.len) {
        assert(@as(u64, j - base) < nodes.len);
        return nodes[j - base];
    }
    return surrogate(public_parameter, seed, level, j);
}

/// The leaves of `leaves` under the node of `cached_level` above `leaf`.
/// Upstream: `subtree_leaves`.
fn subtree_leaves_of(leaves: LeafRange, leaf: LeafIndex) LeafRange {
    assert(leaves.valid());
    const mask: u32 = (@as(u32, 1) << cached_level) - 1;
    const result: LeafRange = .{
        .first = @max(leaf & ~mask, leaves.first),
        .last = @min(leaf | mask, leaves.last),
    };
    assert(result.valid());
    return result;
}

/// Hashes `under` (within one `cached_level` subtree) up to its root at `cached_level`.
/// With `path_out`, fills `path_out[0..cached_level]` for `leaf`. Upstream: `subtree`.
fn subtree(
    public_parameter: *const PublicParam,
    seed: *const SecretKey,
    under: LeafRange,
    scratch: *Scratch,
    path_out: ?*[tree_height]Digest,
    leaf: LeafIndex,
) Digest {
    assert(under.valid());
    assert(above(under.first, cached_level) == above(under.last, cached_level));
    const leaf_count: u32 = under.last - under.first + 1;
    assert(leaf_count <= subtree_leaves);
    for (0..leaf_count) |k| {
        scratch.current[k] = wots.wots_public_leaf(
            public_parameter,
            seed,
            under.first + @as(u32, @intCast(k)),
        );
    }
    var count = leaf_count;
    for (0..cached_level) |level_below_index| {
        const level_below: u32 = @intCast(level_below_index);
        const level = level_below + 1;
        const current = scratch.current[0..count];
        if (path_out) |siblings| {
            const sib_idx = above(leaf, level_below) ^ 1;
            siblings[level_below] = node_or_surrogate(
                public_parameter,
                seed,
                current,
                under.first,
                level_below,
                sib_idx,
            );
        }
        const first_j = above(under.first, level);
        const last_j = above(under.last, level);
        const next_count = last_j - first_j + 1;
        assert(next_count <= scratch.next.len);
        for (0..next_count) |k| {
            const j = first_j + @as(u32, @intCast(k));
            const left = node_or_surrogate(
                public_parameter,
                seed,
                current,
                under.first,
                level_below,
                2 * j,
            );
            const right = node_or_surrogate(
                public_parameter,
                seed,
                current,
                under.first,
                level_below,
                2 * j + 1,
            );
            scratch.next[k] = node(
                public_parameter,
                .{ .level = level, .index = j },
                &.{ left, right },
            );
        }
        @memcpy(scratch.current[0..next_count], scratch.next[0..next_count]);
        count = next_count;
    }
    assert(count == 1);
    return scratch.current[0];
}

fn compute_offsets(leaves: LeafRange, offsets: *[upper_levels_count + 1]u32) u32 {
    assert(leaves.valid());
    offsets[0] = 0;
    for (cached_level..tree_height + 1, 0..) |level_index, slot| {
        const level: u32 = @intCast(level_index);
        const count = above(leaves.last, level) - above(leaves.first, level) + 1;
        offsets[slot + 1] = offsets[slot] + count;
    }
    const total = offsets[upper_levels_count];
    assert(total <= storage_nodes_max);
    return total;
}

/// A key's tree over `leaves`: its real nodes from `cached_level` to `tree_height` in `storage`.
/// Upstream: `Tree`.
pub const Tree = struct {
    leaves: LeafRange,
    upper: []const Digest,
    offsets: [upper_levels_count + 1]u32,

    /// Builds `leaves` into caller-owned `storage` (`storage.len >= storage_nodes(leaves).?`).
    /// Upstream: `Tree::build`.
    pub fn build(
        target: *Tree,
        public_parameter: *const PublicParam,
        seed: *const SecretKey,
        leaves: LeafRange,
        storage: []Digest,
    ) void {
        assert(leaves.valid());
        target.leaves = leaves;
        const total = compute_offsets(leaves, &target.offsets);
        assert(storage.len >= total);
        const first_j = above(leaves.first, cached_level);
        const last_j = above(leaves.last, cached_level);
        const count: u32 = last_j - first_j + 1;
        assert(count == target.offsets[1]);
        var scratch: Scratch = undefined;
        for (0..count) |k| {
            const j = first_j + @as(u32, @intCast(k));
            const under = subtree_leaves_of(leaves, j << @intCast(cached_level));
            storage[k] = subtree(public_parameter, seed, under, &scratch, null, under.first);
        }
        build_upper(target, public_parameter, seed, storage[0..total]);
    }

    /// Loads `cached_bytes` (level `cached_level`) and computes levels above it into `storage`.
    /// Upstream: `Tree::load`.
    pub fn load(
        target: *Tree,
        public_parameter: *const PublicParam,
        seed: *const SecretKey,
        leaves: LeafRange,
        cached_bytes: []const u8,
        storage: []Digest,
    ) error{CacheInvalid}!void {
        if (!leaves.valid()) return error.CacheInvalid;
        if (cached_bytes.len % hash.hash_bytes != 0) return error.CacheInvalid;
        target.leaves = leaves;
        const total = compute_offsets(leaves, &target.offsets);
        const count = target.offsets[1];
        if (cached_bytes.len / hash.hash_bytes != count) return error.CacheInvalid;
        assert(storage.len >= total);
        @memcpy(std.mem.sliceAsBytes(storage[0..count]), cached_bytes);
        build_upper(target, public_parameter, seed, storage[0..total]);
    }

    fn build_upper(
        tree: *Tree,
        public_parameter: *const PublicParam,
        seed: *const SecretKey,
        storage: []Digest,
    ) void {
        assert(storage.len == tree.offsets[upper_levels_count]);
        for (cached_level + 1..tree_height + 1, 1..) |level_index, slot| {
            const level: u32 = @intCast(level_index);
            const below = storage[tree.offsets[slot - 1]..tree.offsets[slot]];
            const out = storage[tree.offsets[slot]..tree.offsets[slot + 1]];
            const first_j = above(tree.leaves.first, level);
            assert(out.len == above(tree.leaves.last, level) - first_j + 1);
            for (out, 0..) |*dst, k| {
                const j = first_j + @as(u32, @intCast(k));
                const left = node_or_surrogate(
                    public_parameter,
                    seed,
                    below,
                    tree.leaves.first,
                    level - 1,
                    2 * j,
                );
                const right = node_or_surrogate(
                    public_parameter,
                    seed,
                    below,
                    tree.leaves.first,
                    level - 1,
                    2 * j + 1,
                );
                dst.* = node(public_parameter, .{ .level = level, .index = j }, &.{ left, right });
            }
        }
        tree.upper = storage;
    }

    /// The stored nodes at `cached_level`. Upstream: `Tree::cached`.
    pub fn cached(tree: *const Tree) []const Digest {
        assert(tree.leaves.valid());
        assert(tree.offsets[1] > 0);
        return tree.upper[tree.offsets[0]..tree.offsets[1]];
    }

    /// The tree's Merkle root. Upstream: `Tree::root`.
    pub fn root(tree: *const Tree) Digest {
        const last_slot = upper_levels_count - 1;
        assert(tree.offsets[last_slot + 1] - tree.offsets[last_slot] == 1);
        assert(tree.upper.len == tree.offsets[upper_levels_count]);
        return tree.upper[tree.offsets[last_slot]];
    }

    /// The path of `leaf`, a leaf in `tree.leaves`. Upstream: `Tree::path`.
    pub fn path(
        tree: *const Tree,
        public_parameter: *const PublicParam,
        seed: *const SecretKey,
        leaf: LeafIndex,
        target: *[tree_height]Digest,
    ) void {
        assert(tree.leaves.contains(leaf));
        var scratch: Scratch = undefined;
        const under = subtree_leaves_of(tree.leaves, leaf);
        _ = subtree(public_parameter, seed, under, &scratch, target, leaf);
        for (cached_level..tree_height, 0..) |level_index, slot| {
            const level: u32 = @intCast(level_index);
            const level_nodes = tree.upper[tree.offsets[slot]..tree.offsets[slot + 1]];
            target[level] = node_or_surrogate(
                public_parameter,
                seed,
                level_nodes,
                tree.leaves.first,
                level,
                above(leaf, level) ^ 1,
            );
        }
    }
};

const RulePending = struct { level: u32, j: u32 };
const RuleDone = struct { level: u32, j: u32, digest: Digest };

fn rule_done_push(
    public_parameter: *const PublicParam,
    done: *[tree_height + 1]RuleDone,
    done_count: u32,
    entry: RuleDone,
) u32 {
    assert(done_count <= done.len);
    assert(entry.level <= tree_height);
    var count = done_count;
    var merged = entry;
    for (0..tree_height) |_| {
        if (count == 0 or done[count - 1].level != merged.level) break;
        count -= 1;
        assert(done[count].j + 1 == merged.j);
        assert(done[count].j & 1 == 0);
        const parent_level = merged.level + 1;
        const parent_j = merged.j >> 1;
        merged = .{
            .level = parent_level,
            .j = parent_j,
            .digest = node(
                public_parameter,
                .{ .level = parent_level, .index = parent_j },
                &.{ done[count].digest, merged.digest },
            ),
        };
    }
    done[count] = merged;
    return count + 1;
}

fn by_the_rule(
    public_parameter: *const PublicParam,
    seed: *const SecretKey,
    leaves: LeafRange,
) Digest {
    assert(leaves.valid());
    var pending: [tree_height + 1]RulePending = undefined;
    var pending_count: u32 = 1;
    var done: [tree_height + 1]RuleDone = undefined;
    var done_count: u32 = 0;
    pending[0] = .{ .level = tree_height, .j = 0 };

    for (0..200_000) |_| {
        if (pending_count == 0) break;
        pending_count -= 1;
        const item = pending[pending_count];
        const first_j = above(leaves.first, item.level);
        const last_j = above(leaves.last, item.level);
        if (item.j < first_j or item.j > last_j) {
            const surr = surrogate(public_parameter, seed, item.level, item.j);
            done_count = rule_done_push(public_parameter, &done, done_count, .{
                .level = item.level,
                .j = item.j,
                .digest = surr,
            });
        } else if (item.level == 0) {
            const leaf = wots.wots_public_leaf(public_parameter, seed, item.j);
            done_count = rule_done_push(public_parameter, &done, done_count, .{
                .level = 0,
                .j = item.j,
                .digest = leaf,
            });
        } else {
            assert(pending_count + 2 <= pending.len);
            pending[pending_count] = .{ .level = item.level - 1, .j = 2 * item.j + 1 };
            pending[pending_count + 1] = .{ .level = item.level - 1, .j = 2 * item.j };
            pending_count += 2;
        }
    }
    assert(pending_count == 0);
    assert(done_count == 1);
    assert(done[0].level == tree_height);
    return done[0].digest;
}

// Upstream: `crates/lean_xmss/src/tree.rs:175`, `root_follows_the_rule`.
test "xmss: a pruned key's root follows the rule" {
    const gpa = std.testing.allocator;
    const seed: SecretKey = @splat(5);
    const max = std.math.maxInt(LeafIndex);
    const ranges = [_]LeafRange{
        .{ .first = 7, .last = 7 },
        .{ .first = 0, .last = 2 },
        .{ .first = 1020, .last = 1030 },
        .{ .first = 0x1_03f0, .last = 0x1_0810 },
        .{ .first = max - 300, .last = max },
    };
    for (ranges) |leaves| {
        const kv = hash.key_values(&seed, leaves);
        const storage = try gpa.alloc(Digest, storage_nodes(leaves).?);
        defer gpa.free(storage);
        var built: Tree = undefined;
        built.build(&kv.public_param, &seed, leaves, storage);
        try std.testing.expectEqualSlices(
            u8,
            &by_the_rule(&kv.public_param, &seed, leaves),
            &built.root(),
        );
    }
}
