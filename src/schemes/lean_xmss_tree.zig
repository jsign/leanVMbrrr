//! One layer's Merkle tree over `2^16` leaves. Nodes are indexed on the layer, as their addresses
//! are: a bottom tree's leaves by their leaf indices.
//!
//! A tree stores one level, `cached_level`, and hashes the rest again for each path. Upstream
//! builds every level of a subtree in vectors. Here a level is hashed in place over the one
//! below it, in scratch space the caller owns, and a path takes its sibling from each level
//! before the next one overwrites it.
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
const SchemeSeed = hash.SchemeSeed;

const layer_height = xmss.layer_height;

/// The level a `LayerTree` stores. Upstream: `CACHED_LEVEL`.
pub const cached_level = layer_height - 8;
/// The nodes of that level. Upstream: `CACHED_NODES`.
pub const cached_nodes = 1 << (layer_height - cached_level);
/// The leaves under one node of that level.
const subtree_leaves = 1 << cached_level;
/// A tree's nodes, in bytes. Upstream: `CACHED_TREE_SIZE`.
pub const cached_tree_bytes = cached_nodes * hash.hash_bytes;

/// Where a level is hashed: the leaves under a cached node, or the cached nodes.
pub const Scratch = [@max(subtree_leaves, cached_nodes)]Digest;

comptime {
    assert(cached_level < layer_height);
    assert(cached_nodes == 256);
    assert(subtree_leaves == 256);
    assert(cached_tree_bytes == 4096);
    assert(@sizeOf(Scratch) == 4096);
}

/// A node of a layer: its level, 0 the leaves, and its index on that level.
pub const NodePosition = struct {
    layer: u32,
    level: u32,
    index: u32,
};

/// The Merkle parent at `position`. Upstream: `node`.
pub fn node(
    public_parameter: *const PublicParam,
    position: NodePosition,
    children: *const [2]Digest,
) Digest {
    assert(position.level >= 1);
    assert(position.level <= layer_height);
    const tweak: hash.Tweak = .{
        .type = .node,
        .layer = position.layer,
        .field = position.level,
        .lo = position.index,
    };
    return hash.th(public_parameter, tweak, std.mem.sliceAsBytes(children));
}

/// The levels `fold` hashes, and the leaf whose path it keeps.
const Fold = struct {
    layer: u32,
    /// The leaf the lowest level starts at.
    leaf_first: u32,
    level_from: u32,
    level_to: u32,
    /// The leaf whose siblings go to `path`.
    leaf: u32,
};

/// Hashes level `fold.level_from`, whole in `nodes`, up to its one node at level `fold.level_to`,
/// in place. With a `path`, the sibling of `fold.leaf`'s ancestor at each level hashed goes to
/// `path[level]`. Upstream: `levels`, and the indexing of `LayerTree::path`.
fn fold_levels(
    public_parameter: *const PublicParam,
    fold: Fold,
    nodes: []Digest,
    path: ?*[layer_height]Digest,
) Digest {
    assert(fold.level_from < fold.level_to);
    assert(fold.level_to <= layer_height);
    assert(nodes.len == @as(u32, 1) << @intCast(fold.level_to - fold.level_from));
    // A level starts at a multiple of its length.
    assert((fold.leaf_first >> @intCast(fold.level_from)) % nodes.len == 0);

    var count: u32 = @intCast(nodes.len);
    for (fold.level_from..fold.level_to) |level_below| {
        if (path) |siblings| {
            const position = ((fold.leaf >> @intCast(level_below)) ^ 1) % count;
            siblings[level_below] = nodes[position];
        }
        const level: u32 = @intCast(level_below + 1);
        const index_first = fold.leaf_first >> @intCast(level);
        count /= 2;
        for (0..count) |k| {
            const position: NodePosition = .{
                .layer = fold.layer,
                .level = level,
                .index = index_first + @as(u32, @intCast(k)),
            };
            // The parent overwrites its left child when `k` is zero, so it is whole first.
            const parent = node(public_parameter, position, nodes[2 * k ..][0..2]);
            nodes[k] = parent;
        }
    }
    assert(count == 1);
    return nodes[0];
}

/// The node at `cached_level` and index `index` of `layer`, from the seed. With a `path`, the
/// siblings of `leaf` below that level. Upstream: `subtree`.
fn subtree_root(
    public_parameter: *const PublicParam,
    seed: *const SchemeSeed,
    position: NodePosition,
    scratch: *Scratch,
    path: ?*[layer_height]Digest,
    leaf: u32,
) Digest {
    assert(position.level == cached_level);
    assert(position.index < 1 << (32 - cached_level));
    const leaf_first = position.index << cached_level;
    if (path != null) assert(leaf >> cached_level == position.index);

    const leaves = scratch[0..subtree_leaves];
    for (leaves, 0..) |*leaf_hash, k| {
        const key: wots.OneTimeKey = .{
            .layer = position.layer,
            .index = leaf_first | @as(u32, @intCast(k)),
        };
        leaf_hash.* = wots.wots_public_leaf(public_parameter, seed, key);
    }
    return fold_levels(public_parameter, .{
        .layer = position.layer,
        .leaf_first = leaf_first,
        .level_from = 0,
        .level_to = cached_level,
        .leaf = leaf,
    }, leaves, path);
}

/// Which tree of which layer.
pub const Place = struct { layer: u32, index: u32 };

/// Levels `cached_level` to `layer_height` over the stored level `nodes` of the tree at `place`,
/// and with a `path` the siblings of `leaf` on them. Upstream: `LayerTree::upper`.
fn upper(
    public_parameter: *const PublicParam,
    place: Place,
    nodes: *const [cached_nodes]Digest,
    scratch: *Scratch,
    path: ?*[layer_height]Digest,
    leaf: u32,
) Digest {
    assert(place.layer <= 1);
    assert(place.index < 1 << layer_height);
    const level = scratch[0..cached_nodes];
    level.* = nodes.*;
    return fold_levels(public_parameter, .{
        .layer = place.layer,
        .leaf_first = place.index << layer_height,
        .level_from = cached_level,
        .level_to = layer_height,
        .leaf = leaf,
    }, level, path);
}

/// The root of the tree at `place` whose stored level is `nodes`. Upstream: `LayerTree::root`.
pub fn stored_root(
    public_parameter: *const PublicParam,
    place: Place,
    nodes: *const [cached_nodes]Digest,
    scratch: *Scratch,
) Digest {
    if (place.layer == 1) assert(place.index == 0);
    return upper(public_parameter, place, nodes, scratch, null, 0);
}

/// Tree `index` of `layer`: its nodes at `cached_level`. Upstream: `LayerTree`.
pub const LayerTree = struct {
    place: Place,
    nodes: [cached_nodes]Digest,

    /// Hashes the whole tree from the seed. Upstream: `LayerTree::build`.
    pub fn build(
        tree: *LayerTree,
        public_parameter: *const PublicParam,
        seed: *const SchemeSeed,
        place: Place,
        scratch: *Scratch,
    ) void {
        assert(place.layer <= 1);
        assert(place.index < 1 << layer_height);
        if (place.layer == 1) assert(place.index == 0);
        tree.place = place;
        const index_first = place.index << (layer_height - cached_level);
        for (&tree.nodes, 0..) |*cached, k| {
            const position: NodePosition = .{
                .layer = place.layer,
                .level = cached_level,
                .index = index_first + @as(u32, @intCast(k)),
            };
            cached.* = subtree_root(public_parameter, seed, position, scratch, null, 0);
        }
    }

    /// Takes the stored level from its bytes, unchecked. Upstream: `LayerTree::from_bytes`.
    pub fn from_bytes(tree: *LayerTree, place: Place, bytes: *const [cached_tree_bytes]u8) void {
        assert(place.layer <= 1);
        assert(place.index < 1 << layer_height);
        tree.place = place;
        std.mem.asBytes(&tree.nodes).* = bytes.*;
    }

    /// Upstream: `LayerTree::root`.
    pub fn root(
        tree: *const LayerTree,
        public_parameter: *const PublicParam,
        scratch: *Scratch,
    ) Digest {
        return stored_root(public_parameter, tree.place, &tree.nodes, scratch);
    }

    /// The path of `leaf`, a leaf of this tree, and the root it leads to.
    /// Upstream: `LayerTree::path`.
    pub fn path(
        tree: *const LayerTree,
        public_parameter: *const PublicParam,
        seed: *const SchemeSeed,
        leaf: u32,
        scratch: *Scratch,
        target: *[layer_height]Digest,
    ) Digest {
        // A bottom tree's index is its leaves' high bits, and the top tree's leaves are the
        // bottom trees.
        assert(tree.place.layer <= 1);
        assert(leaf >> layer_height == tree.place.index);
        const position: NodePosition = .{
            .layer = tree.place.layer,
            .level = cached_level,
            .index = leaf >> cached_level,
        };
        // The stored level of a key loaded from a cache is only as good as the public key it was
        // loaded with, so the node the seed gives here is not compared with the stored one.
        _ = subtree_root(public_parameter, seed, position, scratch, target, leaf);
        return upper(public_parameter, tree.place, &tree.nodes, scratch, target, leaf);
    }
};
