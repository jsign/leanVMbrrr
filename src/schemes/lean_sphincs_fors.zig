//! The few-time signature of leanSPHINCS: FORS (FIPS 205 section 8).
//!
//! The instance of bottom leaf `index` has `fors_trees` trees of height `fors_height`, whose
//! leaves hash secrets derived from `SK.seed`. The message digest picks a leaf in every tree, and
//! the signature reveals its secret and its path. The FORS public key is `T_k` over the trees'
//! roots, which the bottom one-time key signs.
//!
//! Upstream: `crates/lean_sphincs/src/fors.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const hash = @import("lean_sphincs_hash.zig");
const wots = @import("lean_sphincs_wots.zig");
const sphincs = @import("lean_sphincs.zig");
const assert = stdx.assert;
const Adrs = hash.Adrs;
const Digest = hash.Digest;
const PkSeed = hash.PkSeed;

const fors_trees = sphincs.fors_trees;
const fors_height = sphincs.fors_height;
/// The leaves of one FORS tree.
pub const fors_leaves = 1 << fors_height;

/// One FORS tree's opening: the picked leaf's secret, and its path from the leaf up. Its bytes
/// in memory are its encoding. Upstream: `ForsTreeOpening`.
pub const ForsTreeOpening = extern struct {
    secret: Digest,
    path: [fors_height]Digest,
};

/// Upstream: `ForsOpening`.
pub const ForsOpening = [fors_trees]ForsTreeOpening;

/// The leaf the message digest picks in each tree.
pub const ForsLeaves = [fors_trees]u16;

comptime {
    assert(@sizeOf(ForsTreeOpening) == sphincs.fors_opening_bytes);
    assert(@alignOf(ForsTreeOpening) == 1);
    assert(@sizeOf(ForsOpening) == fors_trees * sphincs.fors_opening_bytes);
    // A node's tree index counts across the trees, in one word of the address.
    assert(fors_trees * fors_leaves <= std.math.maxInt(u32));
    assert(fors_leaves <= std.math.maxInt(u16) + 1);
}

/// Instance `index`'s address of type `adrs_type`: the bottom key's tree, and its leaf as the key
/// pair. Upstream: `fors_adrs`.
fn fors_adrs(index: u64, adrs_type: hash.AdrsType) Adrs {
    assert(index < 1 << sphincs.height_total);
    assert(adrs_type == .fors_tree or adrs_type == .fors_roots or adrs_type == .fors_prf);
    return wots.OtsKey.of_index(0, index).adrs(adrs_type);
}

/// Tree `tree` of instance `index`, as the hashes of its nodes see it: node `j` at height `z` has
/// tree index `(tree << (fors_height - z)) + j`. Upstream: `fors_node_adrs`.
pub fn fors_tree(index: u64, tree: u32) sphincs.MerkleTree {
    assert(tree < fors_trees);
    return .{ .adrs = fors_adrs(index, .fors_tree), .index_base = tree << fors_height };
}

/// A leaf of a FORS instance: its tree, and its place in that tree.
const ForsLeaf = struct { tree: u32, leaf: u32 };

/// `fors_skGen`: the secret of a leaf of instance `index`. Upstream: `fors_secret`.
fn fors_secret(secret_key: *const sphincs.ExpandedKey, index: u64, place: ForsLeaf) Digest {
    assert(place.tree < fors_trees);
    assert(place.leaf < fors_leaves);
    const tree_index = (place.tree << fors_height) + place.leaf;
    const adrs = fors_adrs(index, .fors_prf).with(.tree_index, tree_index);
    return hash.prf(&secret_key.pk_seed, &secret_key.sk_seed, &adrs);
}

/// Leaf `leaf` of a tree: `F` of its secret. Upstream: `fors_leaf`.
fn fors_leaf(
    pk_seed: *const PkSeed,
    tree: *const sphincs.MerkleTree,
    leaf: u32,
    secret: Digest,
) Digest {
    assert(leaf < fors_leaves);
    assert(tree.index_base % fors_leaves == 0);
    const adrs = tree.node_adrs(.{ .height = 0, .index = leaf });
    return hash.th(pk_seed, &adrs, &secret);
}

/// `T_k` over the roots: the FORS public key. Upstream: `fors_key`.
fn fors_key(pk_seed: *const PkSeed, index: u64, roots: *const [fors_trees]Digest) Digest {
    const adrs = fors_adrs(index, .fors_roots);
    const payload = std.mem.sliceAsBytes(roots);
    assert(payload.len == fors_trees * hash.hash_bytes);
    return hash.th(pk_seed, &adrs, payload);
}

/// `fors_sign` and the public key it opens, each tree being built once in `nodes`: the key of
/// instance `index`, and its opening at `leaves`. Upstream: `fors_open`.
pub fn fors_open(
    secret_key: *const sphincs.ExpandedKey,
    index: u64,
    leaves: *const ForsLeaves,
    nodes: *[fors_leaves]Digest,
    opening: *ForsOpening,
) Digest {
    const pk_seed = &secret_key.pk_seed;
    var roots: [fors_trees]Digest = undefined;
    for (&roots, opening, leaves, 0..) |*root, *tree_opening, picked, tree_index| {
        assert(picked < fors_leaves);
        const tree = fors_tree(index, @intCast(tree_index));
        for (nodes, 0..) |*leaf, leaf_index| {
            const place: ForsLeaf = .{ .tree = @intCast(tree_index), .leaf = @intCast(leaf_index) };
            const secret = fors_secret(secret_key, index, place);
            if (leaf_index == picked) tree_opening.secret = secret;
            leaf.* = fors_leaf(pk_seed, &tree, place.leaf, secret);
        }
        root.* = tree.fold(pk_seed, nodes, picked, &tree_opening.path);
    }
    return fors_key(pk_seed, index, &roots);
}

/// `fors_pkFromSig`: the FORS public key an opening reaches at `leaves`. `children`, if given,
/// takes the two children of every node on the way up, which upstream shows to a closure.
/// Upstream: `fors_recover`.
pub fn fors_recover(
    pk_seed: *const PkSeed,
    index: u64,
    leaves: *const ForsLeaves,
    opening: *const ForsOpening,
    children: ?*[fors_trees][fors_height][2]Digest,
) Digest {
    var roots: [fors_trees]Digest = undefined;
    for (&roots, opening, leaves, 0..) |*root, *tree_opening, picked, tree_index| {
        assert(picked < fors_leaves);
        const tree = fors_tree(index, @intCast(tree_index));
        const leaf = fors_leaf(pk_seed, &tree, picked, tree_opening.secret);
        const pairs: ?[][2]Digest = if (children) |target| &target[tree_index] else null;
        root.* = tree.path_fold(pk_seed, picked, leaf, &tree_opening.path, pairs);
    }
    return fors_key(pk_seed, index, &roots);
}
