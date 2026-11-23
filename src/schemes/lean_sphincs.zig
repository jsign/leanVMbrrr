//! leanSPHINCS over Keccak-256: the stateless scheme, SLH-DSA (FIPS 205) with WOTS+C as its
//! one-time signature and a hypertree of layers of different heights. A message digest picks a
//! FORS instance, and one leaf in each of its 24 trees. The FORS signature signs the message, and
//! a hypertree of three layers of WOTS+C keys, of heights 8, 8 and 10 from the bottom, signs the
//! FORS public key up to the public key. A public key is 32 bytes, a signature 7740, and a
//! verification 515 permutations.
//!
//! The message digest picks a bottom leaf, and so a FORS instance and the one-time key on every
//! layer above it. Nothing is reserved and nothing is spent, which is what makes the scheme
//! stateless. The bottom key signs the FORS public key, the middle key the bottom tree's root,
//! the top key the middle tree's root, and the top tree's root is `PK.root`.
//!
//! The secret key is `SK.seed`, 32 bytes and the only secret: two hashes of it under the scheme's
//! tag give `PK.seed` and a 32-byte `SK.prf`. Key generation builds the top tree, and signing
//! builds it again for `PK.root`, then the FORS instance and the two trees below it.
//!
//! Nothing here allocates. Upstream builds every level of a tree in vectors. Here a tree's
//! leaves are hashed into scratch space the caller owns, each level over the one below, and a
//! path takes its sibling from each level before the next one overwrites it.
//!
//! Upstream: `crates/lean_sphincs/src/lib.rs`, `crates/lean_sphincs/src/scheme.rs`.

const std = @import("std");
const builtin = @import("builtin");
const stdx = @import("../stdx.zig");
const keccak = @import("../keccak.zig");
const assert = stdx.assert;

pub const hash = @import("lean_sphincs_hash.zig");
pub const wots = @import("lean_sphincs_wots.zig");
pub const fors = @import("lean_sphincs_fors.zig");

pub const Digest = hash.Digest;
pub const PkSeed = hash.PkSeed;
pub const SecretKey = hash.SecretKey;
pub const Message = hash.Message;
pub const secret_key_bytes = hash.secret_key_bytes;
pub const message_bytes = hash.message_bytes;
pub const OtsKey = wots.OtsKey;
pub const ForsOpening = fors.ForsOpening;
pub const ForsLeaves = fors.ForsLeaves;
const hash_bytes = hash.hash_bytes;

/// A key should sign no more than `2^lifetime_log` messages, to keep 127 bits of security.
/// Upstream: `LOG_LIFETIME`.
pub const lifetime_log = 30;

/// `C_max`: encoding counters tried per one-time signature. Upstream: `MAX_ENCODING_ATTEMPTS`.
pub const encoding_attempts_max: u64 = 1 << 32;
/// The serialized width of an encoding counter. Upstream: `COUNTER_LEN`.
pub const counter_bytes = 4;

/// `w`: the size of a chunk, in bits. Upstream: `W`.
pub const digit_bits = 2;
/// `2^w`: one more than the steps of a hash chain. Upstream: `CHAIN_LEN`.
pub const chain_length = 1 << digit_bits;
/// `v`: the code length, one hash chain per chunk. Upstream: `V`.
pub const chains = 64;
/// `T`: the sum every codeword has. Above the mean, so verification walks fewer chain steps and
/// the signer grinds a counter for it. Upstream: `TARGET_SUM`.
pub const target_sum = 128;

/// `d`: the layers of the hypertree. Upstream: `LAYERS`.
pub const layers = 3;
/// The height of each layer's trees, bottom first. Upstream: `LAYER_HEIGHTS`.
pub const layer_heights = [layers]u32{ 8, 8, 10 };
/// `h`: the bits of an index, which names a bottom leaf and its FORS instance. Upstream: `H`.
pub const height_total = layer_heights[0] + layer_heights[1] + layer_heights[2];

/// `k`: the trees of a FORS instance. Upstream: `FORS_TREES`.
pub const fors_trees = 24;
/// `a`: the height of a FORS tree. Upstream: `FORS_HEIGHT`.
pub const fors_height = 10;

/// The digest's parts, in bytes (FIPS 205 Algorithm 19): the FORS message `md`, then the tree
/// index, then the bottom leaf index. Upstream: `MD_BYTES`, `TREE_INDEX_BYTES`, `LEAF_INDEX_BYTES`.
pub const md_bytes = (fors_trees * fors_height + 7) / 8;
pub const tree_index_bytes = (height_total - layer_heights[0] + 7) / 8;
pub const leaf_index_bytes = (layer_heights[0] + 7) / 8;
/// `m`: the bytes `H_msg` outputs. Upstream: `DIGEST_BYTES`.
pub const digest_bytes = md_bytes + tree_index_bytes + leaf_index_bytes;
/// The `H_msg` calls that give them. Upstream: `DIGEST_CALLS`.
pub const digest_calls = (digest_bytes + keccak.digest_bytes - 1) / keccak.digest_bytes;

/// One FORS tree's opening: the secret, then the path. Upstream: `FORS_OPENING_SIZE`.
pub const fors_opening_bytes = hash_bytes + fors_height * hash_bytes;

/// One layer's signature on trees of height `height`: the counter, the chain values and the
/// path. Upstream: `layer_sig_size`.
pub fn layer_signature_bytes(height: u32) u32 {
    assert(height > 0);
    assert(height <= height_total);
    return counter_bytes + chains * hash_bytes + height * hash_bytes;
}

/// `PK.seed | PK.root`. Upstream: `PUB_KEY_SIZE`.
pub const public_key_bytes = 2 * hash_bytes;
/// How many bytes in a signature. Upstream: `SIG_SIZE`.
pub const signature_bytes = hash_bytes + fors_trees * fors_opening_bytes +
    layer_signature_bytes(layer_heights[0]) + layer_signature_bytes(layer_heights[1]) +
    layer_signature_bytes(layer_heights[2]);

/// The height of the tallest tree, of the hypertree or of a FORS instance.
const tree_height_max = @max(fors_height, layer_heights[0], layer_heights[1], layer_heights[2]);
/// The most leaves a tree has.
const tree_leaves_max = 1 << tree_height_max;
const top_leaves = 1 << layer_heights[layers - 1];

/// Permutations of one verification: `H_msg`, the FORS leaves and nodes, the FORS key, the
/// encodings, the chains, the one-time keys and the paths. Upstream: `VERIFY_PERMUTATIONS`.
pub const verify_permutations =
    digest_calls * keccak.permutations(3 * hash_bytes + message_bytes + 4) +
    fors_trees * (keccak.permutations(hash.prefix_bytes + hash_bytes) +
        fors_height * keccak.permutations(hash.prefix_bytes + 2 * hash_bytes)) +
    keccak.permutations(hash.prefix_bytes + fors_trees * hash_bytes) +
    layers * keccak.permutations(hash.prefix_bytes + hash_bytes + counter_bytes) +
    layers * (chains * (chain_length - 1) - target_sum +
        keccak.permutations(hash.prefix_bytes + chains * hash_bytes)) +
    height_total * keccak.permutations(hash.prefix_bytes + 2 * hash_bytes);

comptime {
    assert(digit_bits * chains == 8 * hash_bytes);
    assert(target_sum < chains * (chain_length - 1));
    assert(height_total == 26);
    assert(digest_bytes == 34);
    assert(digest_calls == 2);
    assert(public_key_bytes == 32);
    assert(signature_bytes == 7740);
    assert(verify_permutations == 515);
    assert(tree_leaves_max == 1024);
    // These structures are their own encodings.
    assert(@sizeOf(PublicKey) == public_key_bytes);
    assert(@alignOf(PublicKey) == 1);
    assert(@offsetOf(PublicKey, "root") == hash_bytes);
}

/// A leanSPHINCS public key: `PK.seed` and `PK.root`. Upstream: `LeanSphincsPublicKey`.
pub const PublicKey = extern struct {
    pk_seed: PkSeed,
    root: Digest,

    /// `PK.seed | PK.root`.
    pub fn to_bytes(public_key: *const PublicKey) [public_key_bytes]u8 {
        const result: [public_key_bytes]u8 = std.mem.asBytes(public_key).*;
        assert(std.mem.eql(u8, result[0..hash_bytes], &public_key.pk_seed));
        assert(std.mem.eql(u8, result[hash_bytes..], &public_key.root));
        return result;
    }

    pub fn from_bytes(bytes: *const [public_key_bytes]u8) PublicKey {
        const result: PublicKey = .{
            .pk_seed = bytes[0..hash_bytes].*,
            .root = bytes[hash_bytes..].*,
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
        const seeds_equal = std.mem.eql(u8, &a.pk_seed, &b.pk_seed);
        const roots_equal = std.mem.eql(u8, &a.root, &b.root);
        assert((result == .eq) == (seeds_equal and roots_equal));
        return result;
    }
};

/// A `SecretKey` with what `slh_keygen_internal` derives from it, derived again by each call:
/// `PK.seed = Trunc_n(H(tag | SK.seed | 0))` and `SK.prf = H(tag | SK.seed | 1)`, 32 bytes.
/// Upstream: `ExpandedKey`.
pub const ExpandedKey = struct {
    sk_seed: SecretKey,
    sk_prf: [keccak.digest_bytes]u8,
    pk_seed: PkSeed,

    pub fn init(target: *ExpandedKey, sk_seed: *const SecretKey) void {
        var prefix: keccak.Hasher = undefined;
        prefix.init();
        prefix.update(hash.seed_tag);
        prefix.update(sk_seed);
        assert(prefix.offset == hash.seed_tag.len + secret_key_bytes);

        var derived: [2]keccak.Digest = undefined;
        for (&derived, 0..) |*output, domain| {
            var stream = prefix;
            stream.update(&.{@as(u8, @intCast(domain))});
            output.* = stream.finalize();
        }
        target.* = .{
            .sk_seed = sk_seed.*,
            .sk_prf = derived[1].bytes,
            .pk_seed = hash.truncate(&derived[0]),
        };
        assert(!std.mem.eql(u8, &derived[0].bytes, &derived[1].bytes));
    }
};

/// What a signature carries for one layer: the one-time signature of what the layer below
/// gives. Its key's path is `Signature.path`. Upstream: `LayerSignature`.
pub const LayerSignature = struct {
    counter: u32,
    wots: [chains]Digest,
};

/// Where a layer's path sits among a signature's path nodes.
const PathRange = struct { start: u32, end: u32 };

/// Where layer `layer`'s path sits: after every layer below it. Upstream: `path_range`.
fn path_range(layer: u32) PathRange {
    assert(layer < layers);
    var start: u32 = 0;
    for (layer_heights[0..layer]) |height| start += height;
    const result: PathRange = .{ .start = start, .end = start + layer_heights[layer] };
    assert(result.end <= height_total);
    return result;
}

/// A leanSPHINCS signature: a randomizer, a FORS opening and one signature per layer.
/// Upstream: `LeanSphincsSignature`.
pub const Signature = struct {
    randomizer: Digest,
    fors: ForsOpening,
    /// Bottom first.
    layers: [layers]LayerSignature,
    /// The layers' paths one after the other, bottom first.
    paths: [height_total]Digest,

    /// Layer `layer`'s path in its tree, from the leaf up. Upstream: `sig_path`.
    pub fn path(signature: *const Signature, layer: u32) []const Digest {
        const range = path_range(layer);
        assert(range.end - range.start == layer_heights[layer]);
        return signature.paths[range.start..range.end];
    }

    /// The specification's serialization, exactly `signature_bytes` bytes: the randomizer, the
    /// FORS openings, then each layer from the bottom up, its counter (big endian), chain values
    /// and path.
    pub fn to_bytes(signature: *const Signature, target: *[signature_bytes]u8) void {
        target[0..hash_bytes].* = signature.randomizer;
        var offset: u32 = hash_bytes;
        target[offset..][0..@sizeOf(ForsOpening)].* = std.mem.asBytes(&signature.fors).*;
        offset += @sizeOf(ForsOpening);
        for (&signature.layers, 0..) |*signed, layer| {
            std.mem.writeInt(u32, target[offset..][0..counter_bytes], signed.counter, .big);
            offset += counter_bytes;
            target[offset..][0 .. chains * hash_bytes].* = std.mem.asBytes(&signed.wots).*;
            offset += chains * hash_bytes;
            const nodes = std.mem.sliceAsBytes(signature.path(@intCast(layer)));
            @memcpy(target[offset..][0..nodes.len], nodes);
            offset += @intCast(nodes.len);
        }
        assert(offset == signature_bytes);
    }

    /// Every string of `signature_bytes` bytes decodes, and encodes back to itself.
    pub fn from_bytes(target: *Signature, bytes: *const [signature_bytes]u8) void {
        target.randomizer = bytes[0..hash_bytes].*;
        var offset: u32 = hash_bytes;
        std.mem.asBytes(&target.fors).* = bytes[offset..][0..@sizeOf(ForsOpening)].*;
        offset += @sizeOf(ForsOpening);
        for (&target.layers, 0..) |*signed, layer| {
            signed.counter = std.mem.readInt(u32, bytes[offset..][0..counter_bytes], .big);
            offset += counter_bytes;
            std.mem.asBytes(&signed.wots).* = bytes[offset..][0 .. chains * hash_bytes].*;
            offset += chains * hash_bytes;
            const range = path_range(@intCast(layer));
            const nodes = std.mem.sliceAsBytes(target.paths[range.start..range.end]);
            @memcpy(nodes, bytes[offset..][0..nodes.len]);
            offset += @intCast(nodes.len);
        }
        assert(offset == signature_bytes);
    }

    pub fn equal(a: *const Signature, b: *const Signature) bool {
        if (!std.mem.eql(u8, &a.randomizer, &b.randomizer)) return false;
        if (!std.mem.eql(u8, std.mem.asBytes(&a.fors), std.mem.asBytes(&b.fors))) return false;
        for (&a.layers, &b.layers) |*a_layer, *b_layer| {
            if (a_layer.counter != b_layer.counter) return false;
            const a_wots = std.mem.asBytes(&a_layer.wots);
            if (!std.mem.eql(u8, a_wots, std.mem.asBytes(&b_layer.wots))) return false;
        }
        return std.mem.eql(u8, std.mem.asBytes(&a.paths), std.mem.asBytes(&b.paths));
    }
};

/// What a message digest spells: the index of a bottom leaf, and a leaf in each FORS tree.
pub const DigestFields = struct {
    index: u64,
    leaves: ForsLeaves,
};

/// A big-endian integer cut to its low `bits` bits.
fn integer_low_bits(bytes: []const u8, bits: u32) u64 {
    assert(bytes.len <= 8);
    assert(bits <= 8 * bytes.len);
    assert(bits < 64);
    var value: u64 = 0;
    for (bytes) |byte| value = value << 8 | byte;
    return value & ((@as(u64, 1) << @intCast(bits)) - 1);
}

/// The index and the FORS leaves a digest spells (FIPS 205 Algorithm 19): the first `md_bytes`
/// give each tree's leaf, `fors_height` bits a tree, most significant first (`base_2b`), the next
/// `tree_index_bytes` the tree, and the last `leaf_index_bytes` its leaf, each a big-endian
/// integer cut to its bits. The index is the tree then the leaf. Upstream: `digest_fields`.
pub fn digest_fields(digest: *const [keccak.digest_bytes * digest_calls]u8) DigestFields {
    var result: DigestFields = undefined;
    for (&result.leaves, 0..) |*leaf, tree| {
        var value: u16 = 0;
        for (0..fors_height) |bit_index| {
            const position = fors_height * tree + bit_index;
            const bit: u1 = @truncate(digest[position / 8] >> @intCast(7 - position % 8));
            value = value << 1 | bit;
        }
        assert(value < 1 << fors_height);
        leaf.* = value;
    }
    const tree_bits = height_total - layer_heights[0];
    const tree = integer_low_bits(digest[md_bytes..][0..tree_index_bytes], tree_bits);
    const leaf = integer_low_bits(
        digest[md_bytes + tree_index_bytes .. digest_bytes],
        layer_heights[0],
    );
    result.index = tree << layer_heights[0] | leaf;
    assert(result.index < 1 << height_total);
    return result;
}

/// The message digest read as the index and the FORS leaves. Upstream: `message_digest`.
fn message_digest(
    public_key: *const PublicKey,
    randomizer: *const Digest,
    message: *const Message,
) DigestFields {
    var digest: [keccak.digest_bytes * digest_calls]u8 = undefined;
    hash.h_msg(randomizer, public_key, message, &digest);
    return digest_fields(&digest);
}

/// A node of a tree: its height, 0 the leaves, and its index at that height.
pub const NodePosition = struct { height: u32, index: u32 };

/// A Merkle tree as the hashes of its nodes see it: its address, of type `tree` or `fors_tree`,
/// and the tree index of its first leaf, which is zero in the hypertree and counts across the
/// trees of a FORS instance.
pub const MerkleTree = struct {
    adrs: hash.Adrs,
    index_base: u32,

    /// The tree holding the hypertree key `key`.
    pub fn of_key(key: OtsKey) MerkleTree {
        assert(key.layer < layers);
        return .{ .adrs = key.tree_adrs().with_type(.tree), .index_base = 0 };
    }

    pub fn node_adrs(tree: *const MerkleTree, position: NodePosition) hash.Adrs {
        assert(position.height <= tree_height_max);
        assert(position.index < @as(u32, tree_leaves_max) >> @intCast(position.height));
        const index = (tree.index_base >> @intCast(position.height)) + position.index;
        return tree.adrs.with(.tree_height, position.height).with(.tree_index, index);
    }

    /// The node at `position`, from its two children. Upstream: `node`, `fors_node`.
    fn node(
        tree: *const MerkleTree,
        pk_seed: *const PkSeed,
        position: NodePosition,
        children: *const [2]Digest,
    ) Digest {
        assert(position.height >= 1);
        const adrs = tree.node_adrs(position);
        return hash.th(pk_seed, &adrs, std.mem.sliceAsBytes(children));
    }

    /// Hashes the leaves in `nodes` up to the root, each level over the one below. With a
    /// `path`, the sibling of `leaf`'s ancestor at each height goes to it, from the leaf up.
    /// Upstream: `merkle_levels`, and the paths `fors_open` and `sign` read off its levels.
    pub fn fold(
        tree: *const MerkleTree,
        pk_seed: *const PkSeed,
        nodes: []Digest,
        leaf: u32,
        path: ?[]Digest,
    ) Digest {
        const height = stdx.log2_exact(nodes.len);
        assert(height != null);
        assert(height.? <= tree_height_max);
        assert(leaf < nodes.len);
        if (path) |siblings| assert(siblings.len == height.?);

        var count: u32 = @intCast(nodes.len);
        for (0..height.?) |height_below| {
            if (path) |siblings| {
                siblings[height_below] = nodes[(leaf >> @intCast(height_below)) ^ 1];
            }
            count /= 2;
            for (0..count) |index| {
                const position: NodePosition = .{
                    .height = @intCast(height_below + 1),
                    .index = @intCast(index),
                };
                // The parent overwrites its left child when the index is zero, so it is whole
                // first.
                const parent = tree.node(pk_seed, position, nodes[2 * index ..][0..2]);
                nodes[index] = parent;
            }
        }
        assert(count == 1);
        return nodes[0];
    }

    /// The root that `leaf`, at index `leaf_index`, and its authentication `path` reach.
    /// `children`, if given, takes the two children of every node on the way up, which upstream
    /// shows to a closure. Upstream: `keccak256::path_fold`.
    pub fn path_fold(
        tree: *const MerkleTree,
        pk_seed: *const PkSeed,
        leaf_index: u32,
        leaf: Digest,
        path: []const Digest,
        children: ?[][2]Digest,
    ) Digest {
        assert(path.len <= tree_height_max);
        assert(leaf_index < @as(u32, 1) << @intCast(path.len));
        if (children) |pairs| assert(pairs.len == path.len);

        var current = leaf;
        for (path, 0..) |*sibling, height_below| {
            // Bit `height_below` of the index says whether the node is the right child.
            const right = (leaf_index >> @intCast(height_below)) & 1 == 1;
            const pair: [2]Digest = if (right) .{ sibling.*, current } else .{ current, sibling.* };
            if (children) |pairs| pairs[height_below] = pair;
            const position: NodePosition = .{
                .height = @intCast(height_below + 1),
                .index = leaf_index >> @intCast(height_below + 1),
            };
            current = tree.node(pk_seed, position, &pair);
        }
        return current;
    }
};

/// The scratch space of key generation and signing, which the caller owns.
pub const Scratch = struct {
    /// The top tree's leaves, which signing hashes once, for `PK.root` and for the top path.
    top_leaves: [top_leaves]Digest,
    /// Where a tree's levels are hashed.
    nodes: [tree_leaves_max]Digest,
};

/// The leaves of the tree holding `key`: its one-time keys. Upstream: the leaves of `tree_levels`.
fn tree_leaves(secret_key: *const ExpandedKey, key: OtsKey, leaves: []Digest) void {
    assert(key.layer < layers);
    assert(leaves.len == @as(u32, 1) << @intCast(layer_heights[key.layer]));
    for (leaves, 0..) |*leaf, index| {
        const leaf_key: OtsKey = .{ .layer = key.layer, .tree = key.tree, .leaf = @intCast(index) };
        leaf.* = wots.wots_public_leaf(secret_key, leaf_key);
    }
}

/// The public key of `secret_key`. Upstream: `key_gen`.
pub fn key_gen(secret_key: *const SecretKey, scratch: *Scratch) PublicKey {
    var expanded: ExpandedKey = undefined;
    expanded.init(secret_key);
    const public_key = keygen(&expanded, scratch);
    assert(std.mem.eql(u8, &public_key.pk_seed, &expanded.pk_seed));
    return public_key;
}

/// `slh_keygen_internal`: the public key, `PK.seed` and the top tree's root. The top tree's
/// leaves stay in `scratch.top_leaves`, which signing reuses. Upstream: `keygen`.
fn keygen(secret_key: *const ExpandedKey, scratch: *Scratch) PublicKey {
    const top_key = OtsKey.of_index(layers - 1, 0);
    assert(top_key.tree == 0);
    assert(top_key.leaf == 0);
    tree_leaves(secret_key, top_key, &scratch.top_leaves);
    const nodes = scratch.nodes[0..top_leaves];
    nodes.* = scratch.top_leaves;
    const root = MerkleTree.of_key(top_key).fold(&secret_key.pk_seed, nodes, 0, null);
    return .{ .pk_seed = secret_key.pk_seed, .root = root };
}

/// What `sign` signs, and with which key. Both are 32 bytes, so they are named.
pub const Signing = struct {
    secret_key: *const SecretKey,
    message: *const Message,
};

/// `Sign`. Deterministic and stateless. A key signs at most `2^lifetime_log` messages.
///
/// Panics where the specification's `Sign` fails: when all `C_max` encoding counters of a layer
/// miss a codeword, which happens with probability below `2^-378193`: impossible in practice.
///
/// `slh_sign_internal`, deterministic (`opt_rand = PK.seed`): it builds the top tree for
/// `PK.root` and the top path, then the FORS instance and the two trees below. Upstream: `sign`.
pub fn sign(signing: Signing, scratch: *Scratch, signature: *Signature) void {
    const message = signing.message;
    var expanded: ExpandedKey = undefined;
    expanded.init(signing.secret_key);
    const pk_seed = &expanded.pk_seed;
    const public_key = keygen(&expanded, scratch);
    signature.randomizer = hash.prf_msg(.{
        .sk_prf = &expanded.sk_prf,
        .opt_rand = pk_seed,
        .message = message,
    });
    const fields = message_digest(&public_key, &signature.randomizer, message);

    const nodes = scratch.nodes[0..fors.fors_leaves];
    var signed = fors.fors_open(&expanded, fields.index, &fields.leaves, nodes, &signature.fors);
    for (&signature.layers, 0..) |*layer_signature, layer| {
        const key = OtsKey.of_index(@intCast(layer), fields.index);
        wots.wots_sign(&expanded, key, signed, layer_signature);
        const range = path_range(@intCast(layer));
        // The top tree's leaves are already hashed, and nothing needs them after its path.
        const leaves: []Digest = if (layer == layers - 1) &scratch.top_leaves else built: {
            const tree_nodes = scratch.nodes[0 .. @as(u32, 1) << @intCast(layer_heights[layer])];
            tree_leaves(&expanded, key, tree_nodes);
            break :built tree_nodes;
        };
        const path = signature.paths[range.start..range.end];
        signed = MerkleTree.of_key(key).fold(pk_seed, leaves, key.leaf, path);
    }
    assert(std.mem.eql(u8, &signed, &public_key.root));
    assert(verify(&public_key, message, signature));
}

/// `Tree.fold`: the root a key's leaf and its path reach. `children`, if given, takes the two
/// children of every node on the way up. Upstream: `tree_fold`.
pub fn tree_fold(
    pk_seed: *const PkSeed,
    key: OtsKey,
    leaf: Digest,
    path: []const Digest,
    children: ?[][2]Digest,
) Digest {
    assert(key.layer < layers);
    assert(path.len == layer_heights[key.layer]);
    return MerkleTree.of_key(key).path_fold(pk_seed, key.leaf, leaf, path, children);
}

/// Whether `signature` signs `message` under `public_key`. Upstream: `verify`.
pub fn verify(
    public_key: *const PublicKey,
    message: *const Message,
    signature: *const Signature,
) bool {
    const pk_seed = &public_key.pk_seed;
    const fields = message_digest(public_key, &signature.randomizer, message);
    assert(fields.index < 1 << height_total);
    var signed = fors.fors_recover(pk_seed, fields.index, &fields.leaves, &signature.fors, null);
    for (&signature.layers, 0..) |*layer_signature, layer| {
        const key = OtsKey.of_index(@intCast(layer), fields.index);
        var digits: [chains]u8 = undefined;
        const leaf = wots.wots_leaf(pk_seed, key, signed, layer_signature, &digits) orelse {
            return false;
        };
        signed = tree_fold(pk_seed, key, leaf, signature.path(@intCast(layer)), null);
    }
    return std.mem.eql(u8, &signed, &public_key.root);
}

const testing = std.testing;
const vectors = @import("../testing/vectors.zig");
const yaml = @import("../testing/yaml_subset.zig");

/// How many EthLib cases each handler has: 35 in all.
const ethlib_cases = struct {
    const key_gen = 4;
    const sign = 5;
    const verify = 26;
};

comptime {
    assert(ethlib_cases.key_gen + ethlib_cases.sign + ethlib_cases.verify == 35);
}

/// Key generation hashes a tree of `2^10` one-time keys, and signing that tree and more, which a
/// Debug build is too slow to do in every test run.
const trees_in_tests = builtin.mode != .debug;

/// A public key and a signature, one line of hex each, as upstream's known answers are stored.
const KnownAnswer = struct {
    public_key: PublicKey,
    signature: Signature,

    fn read(target: *KnownAnswer, path: []const u8) !void {
        assert(path.len > 0);
        const gpa = testing.allocator;
        const text = try vectors.read(gpa, path);
        defer gpa.free(text);
        var lines = std.mem.splitScalar(u8, text, '\n');
        var public_key_bytes_read: [public_key_bytes]u8 = undefined;
        var signature_bytes_read: [signature_bytes]u8 = undefined;
        const public_key_line = lines.next() orelse return error.InvalidKnownAnswer;
        const signature_line = lines.next() orelse return error.InvalidKnownAnswer;
        if (lines.rest().len != 0) return error.InvalidKnownAnswer;
        const key_read = try vectors.hex_decode(&public_key_bytes_read, public_key_line);
        const signature_read = try vectors.hex_decode(&signature_bytes_read, signature_line);
        if (key_read.len != public_key_bytes) return error.InvalidKnownAnswer;
        if (signature_read.len != signature_bytes) return error.InvalidKnownAnswer;
        target.public_key = PublicKey.from_bytes(&public_key_bytes_read);
        target.signature.from_bytes(&signature_bytes_read);
        assert(target.signature.randomizer[0] == signature_bytes_read[0]);
    }
};

/// The known answer's `SK.seed`, `S[i] = 37 i + 11`.
fn known_answer_seed() SecretKey {
    var seed: SecretKey = undefined;
    for (&seed, 0..) |*byte, i| byte.* = @truncate(37 * i + 11);
    assert(seed[0] == 11);
    assert(seed[1] == 48);
    return seed;
}

/// The known answer's message, `m[i] = 7 i + 3`.
fn known_answer_message() Message {
    var message: Message = undefined;
    for (&message, 0..) |*byte, i| byte.* = @truncate(7 * i + 3);
    assert(message[0] == 3);
    assert(message[1] == 10);
    return message;
}

test "sphincs: ethlib key_gen" {
    const gpa = testing.allocator;
    const scratch = try gpa.create(Scratch);
    defer gpa.destroy(scratch);

    var cases: yaml.Cases = undefined;
    try cases.open(gpa, "upstream/lean_sphincs/ethlib/key_gen");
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
            const public_key = key_gen(seed[0..secret_key_bytes], scratch);
            try named.case.output.expect_bytes(&public_key.to_bytes());
        }
    }
    try testing.expectEqual(ethlib_cases.key_gen, count);
    if (skipped > 0) return error.SkipZigTest;
}

test "sphincs: ethlib sign" {
    const gpa = testing.allocator;
    const scratch = try gpa.create(Scratch);
    defer gpa.destroy(scratch);

    var cases: yaml.Cases = undefined;
    try cases.open(gpa, "upstream/lean_sphincs/ethlib/sign");
    defer cases.close();
    var count: u32 = 0;
    var skipped: u32 = 0;
    while (try cases.next()) |named| : (count += 1) {
        errdefer std.debug.print("case {s}\n", .{named.name});
        var seed_buffer: [secret_key_bytes + 16]u8 = undefined;
        var message_buffer: [message_bytes + 16]u8 = undefined;
        const seed = try named.case.bytes("seed", &seed_buffer);
        const message = try named.case.bytes("message", &message_buffer);
        if (seed.len != secret_key_bytes or message.len != message_bytes) {
            try testing.expect(named.case.output == .null);
        } else if (!trees_in_tests) {
            skipped += 1;
        } else {
            var signature: Signature = undefined;
            sign(.{
                .secret_key = seed[0..secret_key_bytes],
                .message = message[0..message_bytes],
            }, scratch, &signature);
            var signature_encoded: [signature_bytes]u8 = undefined;
            signature.to_bytes(&signature_encoded);
            try named.case.output.expect_bytes(&signature_encoded);
        }
    }
    try testing.expectEqual(ethlib_cases.sign, count);
    if (skipped > 0) return error.SkipZigTest;
}

test "sphincs: ethlib verify" {
    var cases: yaml.Cases = undefined;
    try cases.open(testing.allocator, "upstream/lean_sphincs/ethlib/verify");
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
    // The three cases named `valid`.
    try testing.expectEqual(3, accepted);
}

// Upstream: `crates/lean_sphincs/tests/lean_sphincs/scheme.rs:47`, `known_answer`. The verifying
// half needs no tree, so it runs in every build.
test "sphincs: the known answer verifies" {
    const gpa = testing.allocator;
    const known = try gpa.create(KnownAnswer);
    defer gpa.destroy(known);
    try known.read("upstream/lean_sphincs/known_answer.hex");
    const message = known_answer_message();
    try testing.expect(verify(&known.public_key, &message, &known.signature));

    // Upstream: `bindings/rust/tests/sphincs_known_answer.rs:77`,
    // `rejects_a_key_with_its_halves_swapped`: `PK.root | PK.seed`, the previous order.
    const swapped: PublicKey = .{
        .pk_seed = known.public_key.root,
        .root = known.public_key.pk_seed,
    };
    try testing.expect(!verify(&swapped, &message, &known.signature));
}

// Upstream: `crates/lean_sphincs/tests/lean_sphincs/scheme.rs:47`, `known_answer`: the key whose
// `SK.seed` is `S[i] = 37 i + 11` and its signature of `m[i] = 7 i + 3`, byte for byte.
test "sphincs: known answer" {
    if (!trees_in_tests) return error.SkipZigTest;
    const gpa = testing.allocator;
    const known = try gpa.create(KnownAnswer);
    defer gpa.destroy(known);
    try known.read("upstream/lean_sphincs/known_answer.hex");
    const scratch = try gpa.create(Scratch);
    defer gpa.destroy(scratch);

    const seed = known_answer_seed();
    const message = known_answer_message();
    const public_key = key_gen(&seed, scratch);
    try testing.expectEqualSlices(u8, &known.public_key.to_bytes(), &public_key.to_bytes());
    var signature: Signature = undefined;
    sign(.{ .secret_key = &seed, .message = &message }, scratch, &signature);
    try testing.expect(signature.equal(&known.signature));
    try testing.expect(verify(&public_key, &message, &signature));
}

// Upstream: `bindings/rust/tests/sphincs_known_answer.rs:60`, `rejects_the_previous_layout`: the
// same seed and message in the layout before FIPS 205, `root | public parameter`.
test "sphincs: the layout before FIPS 205 is rejected" {
    const gpa = testing.allocator;
    const previous = try gpa.create(KnownAnswer);
    defer gpa.destroy(previous);
    try previous.read("upstream/lean_sphincs/lean_sphincs_pre_fips205.hex");
    const known = try gpa.create(KnownAnswer);
    defer gpa.destroy(known);
    try known.read("upstream/lean_sphincs/known_answer.hex");

    // Its signature no longer verifies.
    const message = known_answer_message();
    try testing.expect(!verify(&previous.public_key, &message, &previous.signature));
    try testing.expect(!verify(&known.public_key, &message, &previous.signature));
    try testing.expect(!verify(&previous.public_key, &message, &known.signature));

    // The previous layout grew another public key from the same seed.
    try testing.expect(!previous.public_key.equal(&known.public_key));
    if (!trees_in_tests) return error.SkipZigTest;
    const scratch = try gpa.create(Scratch);
    defer gpa.destroy(scratch);
    const public_key = key_gen(&known_answer_seed(), scratch);
    try testing.expect(!public_key.equal(&previous.public_key));
}

// Upstream: `crates/lean_sphincs/tests/lean_sphincs/scheme.rs:8`,
// `signatures_verify_and_tampered_ones_do_not`.
test "sphincs: signatures verify and tampered ones do not" {
    if (!trees_in_tests) return error.SkipZigTest;
    const gpa = testing.allocator;
    const scratch = try gpa.create(Scratch);
    defer gpa.destroy(scratch);

    // Upstream's `seed(3)`.
    var seed: SecretKey = undefined;
    for (&seed, 0..) |*byte, i| byte.* = @truncate(3 * 31 + i);
    const public_key = key_gen(&seed, scratch);
    // The seed is `SK.seed`, and `PK.seed = H("leanSPHINCS" | SK.seed | 0)` cut to `n` bytes.
    const derive_input = "leanSPHINCS".* ++ seed ++ [1]u8{0};
    try testing.expectEqualSlices(
        u8,
        keccak.keccak256(&derive_input).bytes[0..hash_bytes],
        &public_key.pk_seed,
    );
    var message: Message = undefined;
    for (&message, 0..) |*byte, i| byte.* = @intCast(3 + i);
    var signature: Signature = undefined;
    sign(.{ .secret_key = &seed, .message = &message }, scratch, &signature);
    try testing.expect(verify(&public_key, &message, &signature));
    var bytes: [signature_bytes]u8 = undefined;
    signature.to_bytes(&bytes);
    var decoded: Signature = undefined;
    decoded.from_bytes(&bytes);
    try testing.expect(decoded.equal(&signature));

    var other = message;
    other[0] ^= 1;
    try testing.expect(!verify(&public_key, &other, &signature));
    var key_bytes = public_key.to_bytes();
    key_bytes[0] ^= 1;
    try testing.expect(!verify(&PublicKey.from_bytes(&key_bytes), &message, &signature));

    // Every value of the signature is bound: a flipped bit in any of them, or in a counter, is
    // refused.
    var values_checked: u32 = 0;
    var at: u32 = 0;
    while (at < hash_bytes + fors_trees * fors_opening_bytes) : (at += hash_bytes) {
        try expect_tampered_refused(&public_key, &message, &bytes, at);
        values_checked += 1;
    }
    for (layer_heights) |height| {
        for (at..at + counter_bytes) |counter_at| {
            try expect_tampered_refused(&public_key, &message, &bytes, @intCast(counter_at));
        }
        var value_at = at + counter_bytes;
        while (value_at < at + layer_signature_bytes(height)) : (value_at += hash_bytes) {
            try expect_tampered_refused(&public_key, &message, &bytes, value_at);
            values_checked += 1;
        }
        at += layer_signature_bytes(height);
    }
    try testing.expectEqual(signature_bytes, at);
    const values = 1 + fors_trees * (1 + fors_height) + layers * chains + height_total;
    try testing.expectEqual(values, values_checked);
}

/// A signature with the low bit of byte `at` flipped does not verify.
fn expect_tampered_refused(
    public_key: *const PublicKey,
    message: *const Message,
    bytes: *const [signature_bytes]u8,
    at: u32,
) !void {
    assert(at < signature_bytes);
    var tampered = bytes.*;
    tampered[at] ^= 1;
    var signature: Signature = undefined;
    signature.from_bytes(&tampered);
    assert(signature.randomizer[0] == tampered[0]);
    if (verify(public_key, message, &signature)) {
        std.debug.print("byte {d}\n", .{at});
        return error.TestUnexpectedResult;
    }
}

// The children are what the aggregation's prover reads off a signature. They are checked here
// from every leaf to the root of the known answer, which its public key pins.
test "sphincs: a signature's paths show the children of every node" {
    const gpa = testing.allocator;
    const known = try gpa.create(KnownAnswer);
    defer gpa.destroy(known);
    try known.read("upstream/lean_sphincs/known_answer.hex");
    const message = known_answer_message();
    const public_key = &known.public_key;
    const signature = &known.signature;
    const pk_seed = &public_key.pk_seed;
    const fields = message_digest(public_key, &signature.randomizer, &message);

    // Each FORS tree: the pairs lead from the picked leaf's level to the tree's root.
    var fors_children: [fors_trees][fors_height][2]Digest = undefined;
    const fors_key = fors.fors_recover(
        pk_seed,
        fields.index,
        &fields.leaves,
        &signature.fors,
        &fors_children,
    );
    const leaves = &fields.leaves;
    const fors_key_plain = fors.fors_recover(pk_seed, fields.index, leaves, &signature.fors, null);
    try testing.expectEqualSlices(u8, &fors_key_plain, &fors_key);
    for (&fors_children, &signature.fors, leaves, 0..) |*pairs, *opening, picked, tree_index| {
        const merkle = fors.fors_tree(fields.index, @intCast(tree_index));
        try expect_children_chain(&merkle, pk_seed, picked, pairs, &opening.path);
    }

    // Each layer: the pairs lead from the one-time key to the root of its tree.
    var signed = fors_key;
    for (&signature.layers, 0..) |*layer_signature, layer| {
        const key = OtsKey.of_index(@intCast(layer), fields.index);
        var digits: [chains]u8 = undefined;
        const leaf = wots.wots_leaf(pk_seed, key, signed, layer_signature, &digits).?;
        var sum: u32 = 0;
        for (digits) |digit| sum += digit;
        try testing.expectEqual(target_sum, sum);

        var children_buffer: [tree_height_max][2]Digest = undefined;
        const children = children_buffer[0..layer_heights[layer]];
        const path = signature.path(@intCast(layer));
        signed = tree_fold(pk_seed, key, leaf, path, children);
        const merkle = MerkleTree.of_key(key);
        try expect_children_chain(&merkle, pk_seed, key.leaf, children, path);
        const last = merkle.node(
            pk_seed,
            .{ .height = @intCast(children.len), .index = 0 },
            &children[children.len - 1],
        );
        try testing.expectEqualSlices(u8, &signed, &last);
    }
    try testing.expectEqualSlices(u8, &public_key.root, &signed);
}

/// The pairs of a path hold its siblings, and each pair hashes to a child of the next.
fn expect_children_chain(
    merkle: *const MerkleTree,
    pk_seed: *const PkSeed,
    leaf_index: u32,
    children: []const [2]Digest,
    path: []const Digest,
) !void {
    assert(children.len == path.len);
    assert(children.len > 0);
    for (children, path, 0..) |*pair, *sibling, height_below| {
        const side = (leaf_index >> @intCast(height_below)) & 1;
        try testing.expectEqualSlices(u8, sibling, &pair[side ^ 1]);
        if (height_below + 1 == children.len) break;
        const parent = merkle.node(pk_seed, .{
            .height = @intCast(height_below + 1),
            .index = leaf_index >> @intCast(height_below + 1),
        }, pair);
        const side_above = (leaf_index >> @intCast(height_below + 1)) & 1;
        try testing.expectEqualSlices(u8, &children[height_below + 1][side_above], &parent);
    }
}
