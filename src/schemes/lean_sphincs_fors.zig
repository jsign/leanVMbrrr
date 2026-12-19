//! The few-time signature of leanSPHINCS: FORS (FIPS 205 section 8).
//!
//! The instance under bottom key `K` (layer 0, its tree and leaf) has `fors_trees` trees of height
//! `fors_height`, whose leaves hash secrets derived via SHAKE256 from `SK.seed`. The message
//! digest picks a leaf in every tree, and the signature reveals its secret and its path. The FORS
//! public key is `T_k` over the trees' roots, which `K` signs.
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
const OtsKey = wots.OtsKey;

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
    assert(fors_trees * fors_leaves <= std.math.maxInt(u32));
    assert(fors_leaves <= std.math.maxInt(u16) + 1);
}

/// A position inside a FORS tree.
pub const ForsPosition = struct {
    tree: u32,
    height: u32,
    index: u32,
};

/// The address of node `pos.index` at height `pos.height` of tree `pos.tree`, height 0 the leaves:
/// `ADRSc(0, tree, FORS_TREE, leaf, z, c 2^(a - z) + i)`. Upstream: `fors_adrs`.
pub fn fors_adrs(key: OtsKey, pos: ForsPosition) Adrs {
    assert(key.layer == 0);
    assert(pos.tree < fors_trees);
    assert(pos.height <= fors_height);
    assert(pos.index < @as(u32, 1) << @intCast(fors_height - pos.height));
    const tree_index = (pos.tree << @intCast(fors_height - pos.height)) | pos.index;
    return key.adrs(.{ .typ = hash.adrs_fors_tree, .word2 = pos.height, .word3 = tree_index });
}

/// The `2^a` leaf secrets of tree `c`: SHAKE256 of `P | ADRSc(0, tree, FORS_PRF, leaf, 0, c 2^a) |
/// SK.seed`, read to `2^a n` bytes. Upstream: `fors_secrets`.
fn fors_secrets(
    secret_key: *const sphincs.ExpandedKey,
    key: OtsKey,
    tree_index: u32,
    out: *[fors_leaves]Digest,
) void {
    assert(key.layer == 0);
    assert(tree_index < fors_trees);
    const a = key.adrs(.{ .typ = hash.adrs_fors_prf, .word3 = tree_index << fors_height });
    hash.secrets(&secret_key.pk_seed, &secret_key.sk_seed, &a, out);
}

/// Leaf `leaf_index` of tree `tree_index`: `Th` of its secret. Upstream: `fors_leaf`.
pub fn fors_leaf(
    pk_seed: *const PkSeed,
    key: OtsKey,
    tree_index: u32,
    leaf_index: u32,
    secret: *const Digest,
) Digest {
    const a = fors_adrs(key, .{ .tree = tree_index, .height = 0, .index = leaf_index });
    return hash.th(pk_seed, &a, secret);
}

/// Node `pos.index` at height `pos.height` of tree `pos.tree`, from its two children.
/// Upstream: `fors_node`.
pub fn fors_node(
    pk_seed: *const PkSeed,
    key: OtsKey,
    pos: ForsPosition,
    children: *const [2]Digest,
) Digest {
    assert(pos.height >= 1);
    const a = fors_adrs(key, pos);
    return hash.th(pk_seed, &a, std.mem.sliceAsBytes(children));
}

/// The FORS public key: `Th(P, ADRSc(0, tree, FORS_ROOTS, leaf), r_0 | ... | r_{k-1})`.
/// Upstream: `fors_pk`.
pub fn fors_pk(
    pk_seed: *const PkSeed,
    key: OtsKey,
    roots: *const [fors_trees]Digest,
) Digest {
    assert(key.layer == 0);
    const a = key.adrs(.{ .typ = hash.adrs_fors_roots });
    const payload = std.mem.sliceAsBytes(roots);
    assert(payload.len == fors_trees * hash.hash_bytes);
    return hash.th(pk_seed, &a, payload);
}

/// Scratch buffers for opening a FORS instance without allocation.
pub const OpenScratch = struct {
    secrets: [fors_leaves]Digest,
    nodes: [fors_leaves]Digest,
};

/// `fors_sign` and the public key it opens, each tree built once in `scratch`.
/// Upstream: `fors_open`.
pub fn fors_open(
    secret_key: *const sphincs.ExpandedKey,
    key: OtsKey,
    leaves: *const ForsLeaves,
    scratch: *OpenScratch,
    opening: *ForsOpening,
) Digest {
    assert(key.layer == 0);
    const pk_seed = &secret_key.pk_seed;
    var roots: [fors_trees]Digest = undefined;
    for (&roots, opening, leaves, 0..) |*root, *tree_opening, picked, c| {
        const tree_idx: u32 = @intCast(c);
        assert(picked < fors_leaves);
        fors_secrets(secret_key, key, tree_idx, &scratch.secrets);
        tree_opening.secret = scratch.secrets[picked];
        for (&scratch.nodes, &scratch.secrets, 0..) |*leaf_out, *secret, i| {
            leaf_out.* = fors_leaf(pk_seed, key, tree_idx, @intCast(i), secret);
        }
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(&scratch.secrets));
        root.* = fold_fors_tree(pk_seed, key, tree_idx, &scratch.nodes, picked, &tree_opening.path);
    }
    return fors_pk(pk_seed, key, &roots);
}

fn fold_fors_tree(
    pk_seed: *const PkSeed,
    key: OtsKey,
    tree_index: u32,
    nodes: *[fors_leaves]Digest,
    picked: u32,
    path: *[fors_height]Digest,
) Digest {
    assert(picked < fors_leaves);
    var count: u32 = fors_leaves;
    for (0..fors_height) |z| {
        path[z] = nodes[(picked >> @intCast(z)) ^ 1];
        count /= 2;
        for (0..count) |i| {
            const pos: ForsPosition = .{
                .tree = tree_index,
                .height = @intCast(z + 1),
                .index = @intCast(i),
            };
            const parent = fors_node(pk_seed, key, pos, nodes[2 * i ..][0..2]);
            nodes[i] = parent;
        }
    }
    assert(count == 1);
    return nodes[0];
}

/// The roots of the trees an opening reaches at `leaves`. Upstream: `fors_roots`.
pub fn fors_roots(
    pk_seed: *const PkSeed,
    key: OtsKey,
    leaves: *const ForsLeaves,
    opening: *const ForsOpening,
    roots_out: *[fors_trees]Digest,
) void {
    assert(key.layer == 0);
    for (roots_out, opening, leaves, 0..) |*root, *tree_opening, picked, c| {
        const tree_idx: u32 = @intCast(c);
        assert(picked < fors_leaves);
        var current = fors_leaf(pk_seed, key, tree_idx, picked, &tree_opening.secret);
        for (&tree_opening.path, 0..) |*sibling, z| {
            const right = (picked >> @intCast(z)) & 1 == 1;
            const pair: [2]Digest = if (right) .{ sibling.*, current } else .{ current, sibling.* };
            const pos: ForsPosition = .{
                .tree = tree_idx,
                .height = @intCast(z + 1),
                .index = picked >> @intCast(z + 1),
            };
            current = fors_node(pk_seed, key, pos, &pair);
        }
        root.* = current;
    }
}

/// `fors_pkFromSig`: the FORS public key an opening reaches at `leaves`.
/// Upstream: `fors_recover`.
pub fn fors_recover(
    pk_seed: *const PkSeed,
    key: OtsKey,
    leaves: *const ForsLeaves,
    opening: *const ForsOpening,
) Digest {
    var roots: [fors_trees]Digest = undefined;
    fors_roots(pk_seed, key, leaves, opening, &roots);
    return fors_pk(pk_seed, key, &roots);
}
