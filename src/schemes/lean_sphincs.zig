//! leanSPHINCS over Keccak-256: the stateless scheme specified in
//! <https://github.com/ethereum/lean-sphincs>, SLH-DSA (FIPS 205) with WOTS+C as its one-time
//! signature and a hypertree of three layers (heights 5, 5 and 20). A public key is 40 bytes, a
//! signature 6772, and a verification 900 Keccak-256 calls, 920 permutations.
//!
//! A key keeps the first `2^10` leaves of the top tree (`kept_height`), and the nodes above them
//! are surrogates derived from the seed. `ExpandedSecretKey` builds the kept part once and reuses
//! it across signatures. Nothing here allocates.
//!
//! Upstream: `crates/lean_sphincs/src/lib.rs`, `crates/lean_sphincs/src/scheme.rs`,
//! `crates/lean_sphincs/src/reference.rs`.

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

/// `b`: the height of the subtree of the top tree a key keeps, its first `2^b` leaves.
/// Upstream: `KEPT_HEIGHT`.
pub const kept_height = 10;

/// The most signing requests a key may take. Upstream: `SIGNATURE_LIMIT`.
pub const signature_limit: u64 = 130_687;

/// Attempts of each search of the signer (randomizer and encoding counter).
/// Upstream: `MAX_ATTEMPTS`.
pub const max_attempts: u64 = 1 << 32;

/// Serialized width of an encoding counter. Upstream: `COUNTER_LEN`.
pub const counter_bytes = 4;

/// `w`: bits of a digit. Upstream: `W`.
pub const digit_bits = 4;
/// `2^w`: positions of a hash chain. Upstream: `CHAIN_LEN`.
pub const chain_length = 1 << digit_bits;
/// `v`: code length, one hash chain per digit. Upstream: `V`.
pub const chains = 40;
/// `T`: the sum every codeword has. Upstream: `TARGET_SUM`.
pub const target_sum = 375;

/// `d`: layers of the hypertree. Upstream: `LAYERS`.
pub const layers = 3;
/// Height of each layer's trees, bottom first. Upstream: `LAYER_HEIGHTS`.
pub const layer_heights = [layers]u32{ 5, 5, 20 };
/// `h`: bits of an index. Upstream: `H`.
pub const height_total = layer_heights[0] + layer_heights[1] + layer_heights[2];

/// `k`: trees of a FORS instance. Upstream: `FORS_TREES`.
pub const fors_trees = 17;
/// `a`: height of a FORS tree. Upstream: `FORS_HEIGHT`.
pub const fors_height = 10;

/// Digest bytes that hold the FORS leaves. Upstream: `MD_BYTES`.
pub const md_bytes = (fors_trees * fors_height + 7) / 8;

/// One FORS tree's opening: secret, then path. Upstream: `FORS_OPENING_SIZE`.
pub const fors_opening_bytes = hash_bytes + fors_height * hash_bytes;

/// One layer's signature on trees of height `height`. Upstream: `layer_sig_size`.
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

const kept_leaves = 1 << kept_height;
const kept_tree_nodes = 2 * kept_leaves - 1;
const top_surrogates_count = layer_heights[layers - 1] - kept_height;
const lower_leaves_max = 1 << @max(layer_heights[0], layer_heights[1]);

/// Keccak-256 calls of one verification. Upstream: `VERIFY_CALLS`.
pub const verify_calls = 1 + fors_trees * (1 + fors_height) + 1 +
    layers * (1 + chains * (chain_length - 1) - target_sum + 1) + height_total;

/// Permutations of one verification. Upstream: `VERIFY_PERMUTATIONS`.
pub const verify_permutations =
    keccak.permutations(hash.digest_input_bytes) +
    fors_trees * (keccak.permutations(hash.prefix_bytes + hash_bytes) +
        fors_height * keccak.permutations(hash.prefix_bytes + 2 * hash_bytes)) +
    keccak.permutations(hash.prefix_bytes + fors_trees * hash_bytes) +
    layers * keccak.permutations(wots.encoding_input_bytes) +
    layers * (chains * (chain_length - 1) - target_sum +
        keccak.permutations(hash.prefix_bytes + chains * hash_bytes)) +
    height_total * keccak.permutations(hash.prefix_bytes + 2 * hash_bytes);

comptime {
    assert(digit_bits * chains == 8 * hash_bytes);
    assert(8 % digit_bits == 0);
    assert(target_sum < chains * (chain_length - 1));
    assert(height_total == 30);
    assert(md_bytes == 22);
    assert(message_bytes == 40);
    assert(kept_height < layer_heights[layers - 1]);
    assert(public_key_bytes == 40);
    assert(signature_bytes == 6772);
    assert(verify_calls == 900);
    assert(verify_permutations == 920);
    assert(@sizeOf(PublicKey) == public_key_bytes);
    assert(@alignOf(PublicKey) == 1);
    assert(@offsetOf(PublicKey, "root") == hash_bytes);
}

/// A leanSPHINCS public key: `PK.seed` and `PK.root`. Upstream: `LeanSphincsPublicKey`.
pub const PublicKey = extern struct {
    pk_seed: PkSeed,
    root: Digest,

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

    pub fn order(a: *const PublicKey, b: *const PublicKey) std.math.Order {
        const result = std.mem.order(u8, std.mem.asBytes(a), std.mem.asBytes(b));
        const seeds_equal = std.mem.eql(u8, &a.pk_seed, &b.pk_seed);
        const roots_equal = std.mem.eql(u8, &a.root, &b.root);
        assert((result == .eq) == (seeds_equal and roots_equal));
        return result;
    }
};

/// A `SecretKey` with what key derivation gives:
/// `PK.seed | SK.prf = SHAKE256(KEYS_PREFIX | ADRSc(KEYS) | SK.seed)`. Upstream: `ExpandedKey`.
pub const ExpandedKey = struct {
    sk_seed: SecretKey,
    sk_prf: [keccak.digest_bytes]u8,
    pk_seed: PkSeed,

    pub fn init(target: *ExpandedKey, sk_seed: *const SecretKey) void {
        const keys_adrs = keccak.adrs(.{
            .layer = 0,
            .tree = 0,
            .typ = hash.adrs_keys,
            .keypair = 0,
            .word2 = 0,
            .word3 = 0,
        });
        var out: [hash_bytes + keccak.digest_bytes]u8 = undefined;
        keccak.shake256(&.{ &hash.keys_prefix, &keys_adrs, sk_seed }, &out);
        target.* = .{
            .sk_seed = sk_seed.*,
            .pk_seed = out[0..hash_bytes].*,
            .sk_prf = out[hash_bytes..].*,
        };
        std.crypto.secureZero(u8, &out);
        assert(keys_adrs[9] == hash.adrs_keys);
        assert(std.mem.eql(u8, &target.sk_seed, sk_seed));
    }

    pub fn wipe(key: *ExpandedKey) void {
        std.crypto.secureZero(u8, &key.sk_seed);
        std.crypto.secureZero(u8, &key.sk_prf);
        assert(std.mem.allEqual(u8, &key.sk_seed, 0));
        assert(std.mem.allEqual(u8, &key.sk_prf, 0));
    }
};

/// What a signature carries for one layer: counter and WOTS+C chain values.
/// Upstream: `LayerSignature`.
pub const LayerSignature = struct {
    counter: u32,
    wots: [chains]Digest,
};

const PathRange = struct { start: u32, end: u32 };

fn path_range(layer: u32) PathRange {
    assert(layer < layers);
    var start: u32 = 0;
    for (layer_heights[0..layer]) |height| start += height;
    const result: PathRange = .{ .start = start, .end = start + layer_heights[layer] };
    assert(result.end <= height_total);
    return result;
}

/// A leanSPHINCS signature: randomizer, FORS opening and one signature per layer.
/// Upstream: `LeanSphincsSignature`.
pub const Signature = struct {
    randomizer: Digest,
    fors: ForsOpening,
    layers: [layers]LayerSignature,
    paths: [height_total]Digest,

    pub fn path(signature: *const Signature, layer: u32) []const Digest {
        const range = path_range(layer);
        assert(range.end - range.start == layer_heights[layer]);
        return signature.paths[range.start..range.end];
    }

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
            const a_wots = std.mem.sliceAsBytes(&a_layer.wots);
            if (!std.mem.eql(u8, a_wots, std.mem.sliceAsBytes(&b_layer.wots))) return false;
        }
        return std.mem.eql(u8, std.mem.sliceAsBytes(&a.paths), std.mem.sliceAsBytes(&b.paths));
    }
};

/// What a message digest spells: the index of a bottom leaf, and a leaf in each FORS tree.
pub const DigestFields = struct {
    index: u64,
    leaves: ForsLeaves,
};

/// The index and FORS leaves a digest spells (FIPS 205 Algorithm 19). Upstream: `digest_fields`.
pub fn digest_fields(digest: *const keccak.Digest) DigestFields {
    var result: DigestFields = undefined;
    for (&result.leaves, 0..) |*leaf, c| {
        var value: u16 = 0;
        for (0..fors_height) |j| {
            const p = fors_height * c + j;
            const bit: u1 = @truncate(digest.bytes[p / 8] >> @intCast(7 - p % 8));
            value = value << 1 | bit;
        }
        assert(value < 1 << fors_height);
        leaf.* = value;
    }
    const tree_bits = height_total - layer_heights[0];
    const raw_tree = std.mem.readInt(u32, digest.bytes[md_bytes..][0..4], .big);
    const tree: u64 = raw_tree & ((@as(u64, 1) << tree_bits) - 1);
    const leaf: u64 = digest.bytes[md_bytes + 4] & ((@as(u64, 1) << layer_heights[0]) - 1);
    result.index = (tree << layer_heights[0]) | leaf;
    assert(result.index < 1 << height_total);
    return result;
}

fn index_and_leaves(
    public_key: *const PublicKey,
    randomizer: *const Digest,
    message: *const Message,
) DigestFields {
    const d = hash.message_digest(randomizer, public_key, message);
    return digest_fields(&d);
}

/// Position of a node in a hypertree tree.
pub const NodePosition = struct { height: u32, index: u32 };

/// Address of node `pos.index` at height `pos.height` of the tree holding `key`.
/// Upstream: `tree_adrs`.
pub fn tree_adrs(key: OtsKey, pos: NodePosition) hash.Adrs {
    assert(key.layer < layers);
    assert(pos.height <= layer_heights[key.layer]);
    return keccak.adrs(.{
        .layer = @intCast(key.layer),
        .tree = key.tree,
        .typ = hash.adrs_tree,
        .keypair = 0,
        .word2 = pos.height,
        .word3 = pos.index,
    });
}

/// Node `pos.index` at height `pos.height` of the tree holding `key`. Upstream: `tree_node`.
pub fn tree_node(
    pk_seed: *const PkSeed,
    key: OtsKey,
    pos: NodePosition,
    children: *const [2]Digest,
) Digest {
    assert(pos.height >= 1);
    const a = tree_adrs(key, pos);
    return hash.th(pk_seed, &a, std.mem.sliceAsBytes(children));
}

/// `Tree.fold`: the root a key's leaf and its path reach. Upstream: `tree_fold`.
pub fn tree_fold(
    pk_seed: *const PkSeed,
    key: OtsKey,
    leaf: Digest,
    path: []const Digest,
) Digest {
    assert(key.layer < layers);
    assert(path.len == layer_heights[key.layer]);
    var current = leaf;
    for (path, 0..) |*sibling, z| {
        const right = (key.leaf >> @intCast(z)) & 1 == 1;
        const pair: [2]Digest = if (right) .{ sibling.*, current } else .{ current, sibling.* };
        const pos: NodePosition = .{
            .height = @intCast(z + 1),
            .index = key.leaf >> @intCast(z + 1),
        };
        current = tree_node(pk_seed, key, pos, &pair);
    }
    return current;
}

/// Offset of level `z` inside a flat kept tree of height `kept_height`.
fn kept_level_offset(z: u32) u32 {
    assert(z <= kept_height);
    const remaining = (@as(u32, 1) << @intCast(kept_height + 1 - z)) - 1;
    const offset = kept_tree_nodes - remaining;
    assert(offset < kept_tree_nodes);
    return offset;
}

/// The top tree as a key keeps it: the levels of its first `2^b` leaves' subtree, the surrogates
/// above them and `PK.root`. Upstream: `TopTree`.
pub const TopTree = struct {
    /// Flat levels `0..=kept_height`: leaves first, kept subtree root last.
    kept: [kept_tree_nodes]Digest,
    /// Surrogates from height `kept_height` up.
    surrogates: [top_surrogates_count]Digest,
    root: Digest,

    pub fn build(target: *TopTree, secret_key: *const ExpandedKey) void {
        const top = OtsKey.of_index(layers - 1, 0);
        assert(top.tree == 0);
        for (target.kept[0..kept_leaves], 0..) |*leaf, i| {
            const k: OtsKey = .{ .layer = top.layer, .tree = 0, .leaf = @intCast(i) };
            leaf.* = wots.wots_public_leaf(secret_key, k);
        }
        for (0..kept_height) |z_idx| {
            const z: u32 = @intCast(z_idx);
            const src_off = kept_level_offset(z);
            const dst_off = kept_level_offset(z + 1);
            const count = @as(u32, 1) << @intCast(kept_height - 1 - z);
            for (0..count) |i| {
                const pos: NodePosition = .{ .height = z + 1, .index = @intCast(i) };
                const pair = target.kept[src_off + 2 * i ..][0..2];
                target.kept[dst_off + i] = tree_node(&secret_key.pk_seed, top, pos, pair);
            }
        }
        const surr_adrs = top.adrs(.{ .typ = hash.adrs_surrogate });
        hash.secrets(&secret_key.pk_seed, &secret_key.sk_seed, &surr_adrs, &target.surrogates);
        var root = target.kept[kept_tree_nodes - 1];
        for (&target.surrogates, 0..) |*surr, k| {
            const height = kept_height + 1 + @as(u32, @intCast(k));
            const pos: NodePosition = .{ .height = height, .index = 0 };
            root = tree_node(&secret_key.pk_seed, top, pos, &.{ root, surr.* });
        }
        target.root = root;
        assert(kept_level_offset(kept_height) == kept_tree_nodes - 1);
    }

    pub fn path(top: *const TopTree, leaf: u32, target: []Digest) void {
        assert(leaf >> kept_height == 0);
        assert(target.len == layer_heights[layers - 1]);
        for (0..kept_height) |z_idx| {
            const z: u32 = @intCast(z_idx);
            const off = kept_level_offset(z);
            target[z] = top.kept[off + ((leaf >> @intCast(z)) ^ 1)];
        }
        @memcpy(target[kept_height..], &top.surrogates);
    }
};

/// `R + 1` modulo `2^(8 n)`, `R` read big endian. Upstream: `next_randomizer`.
pub fn next_randomizer(r: Digest) Digest {
    var out = r;
    var i: u32 = hash_bytes;
    while (i > 0) {
        i -= 1;
        const added = @addWithOverflow(out[i], 1);
        out[i] = added[0];
        if (added[1] == 0) break;
    }
    assert(out.len == hash_bytes);
    assert(!std.mem.eql(u8, &out, &r));
    return out;
}

/// Scratch space for signing (FORS + lower hypertree layers).
pub const SignScratch = struct {
    fors: fors.OpenScratch,
    lower_nodes: [lower_leaves_max]Digest,
};

/// A key that signs: what key derivation gives, and the kept part of the top tree.
/// Upstream: `LeanSphincsExpandedSecretKey`.
pub const ExpandedSecretKey = struct {
    key: ExpandedKey,
    top: TopTree,

    pub fn init(target: *ExpandedSecretKey, secret_key: *const SecretKey) void {
        target.key.init(secret_key);
        target.top.build(&target.key);
        assert(std.mem.eql(u8, &target.key.sk_seed, secret_key));
    }

    pub fn wipe(expanded: *ExpandedSecretKey) void {
        expanded.key.wipe();
        assert(std.mem.allEqual(u8, &expanded.key.sk_seed, 0));
    }

    pub fn public_key(expanded: *const ExpandedSecretKey) PublicKey {
        const pk: PublicKey = .{ .pk_seed = expanded.key.pk_seed, .root = expanded.top.root };
        assert(std.mem.eql(u8, &pk.pk_seed, &expanded.key.pk_seed));
        assert(std.mem.eql(u8, &pk.root, &expanded.top.root));
        return pk;
    }

    /// `sign`. Deterministic and stateless. Upstream: `LeanSphincsExpandedSecretKey::sign`.
    pub fn sign(
        expanded: *const ExpandedSecretKey,
        message: *const Message,
        scratch: *SignScratch,
        signature: *Signature,
    ) void {
        const key = &expanded.key;
        const pk = expanded.public_key();
        var r = hash.prf_msg(.{
            .sk_prf = &key.sk_prf,
            .opt_rand = &key.pk_seed,
            .message = message,
        });
        var fields: DigestFields = undefined;
        var attempts: u64 = 1;
        while (true) {
            fields = index_and_leaves(&pk, &r, message);
            if (OtsKey.of_index(layers - 1, fields.index).leaf >> kept_height == 0) break;
            assert(attempts < max_attempts);
            attempts += 1;
            r = next_randomizer(r);
        }
        signature.randomizer = r;
        var signed = fors.fors_open(
            key,
            OtsKey.of_index(0, fields.index),
            &fields.leaves,
            &scratch.fors,
            &signature.fors,
        );
        for (&signature.layers, 0..) |*layer_sig, layer_idx| {
            const layer: u32 = @intCast(layer_idx);
            const ots = OtsKey.of_index(layer, fields.index);
            wots.wots_sign(key, ots, &signed, layer_sig);
            const range = path_range(layer);
            const path_out = signature.paths[range.start..range.end];
            if (layer + 1 < layers) {
                signed = build_lower_tree(key, ots, &scratch.lower_nodes, path_out);
            } else {
                expanded.top.path(ots.leaf, path_out);
                signed = expanded.top.root;
            }
        }
        assert(std.mem.eql(u8, &signed, &pk.root));
        assert(verify(&pk, message, signature));
    }
};

fn build_lower_tree(
    secret_key: *const ExpandedKey,
    ots: OtsKey,
    nodes: *[lower_leaves_max]Digest,
    path_out: []Digest,
) Digest {
    const height = layer_heights[ots.layer];
    const n: u32 = @as(u32, 1) << @intCast(height);
    assert(path_out.len == height);
    assert(n <= lower_leaves_max);
    for (nodes[0..n], 0..) |*leaf, i| {
        const k: OtsKey = .{ .layer = ots.layer, .tree = ots.tree, .leaf = @intCast(i) };
        leaf.* = wots.wots_public_leaf(secret_key, k);
    }
    var count = n;
    for (0..height) |z| {
        path_out[z] = nodes[(ots.leaf >> @intCast(z)) ^ 1];
        count /= 2;
        for (0..count) |i| {
            const pos: NodePosition = .{ .height = @intCast(z + 1), .index = @intCast(i) };
            const parent = tree_node(&secret_key.pk_seed, ots, pos, nodes[2 * i ..][0..2]);
            nodes[i] = parent;
        }
    }
    assert(count == 1);
    return nodes[0];
}

/// The public key of `secret_key`. Upstream: `key_gen`.
pub fn key_gen(secret_key: *const SecretKey, expanded_scratch: *ExpandedSecretKey) PublicKey {
    expanded_scratch.init(secret_key);
    defer expanded_scratch.wipe();
    const pk = expanded_scratch.public_key();
    assert(std.mem.eql(u8, &pk.root, &expanded_scratch.top.root));
    return pk;
}

/// What `sign` signs, and with which key.
pub const Signing = struct {
    secret_key: *const SecretKey,
    message: *const Message,
};

/// `sign` from the seed (rebuilds the top tree). Upstream: `sign`.
pub fn sign(
    signing: Signing,
    expanded_scratch: *ExpandedSecretKey,
    sign_scratch: *SignScratch,
    signature: *Signature,
) void {
    expanded_scratch.init(signing.secret_key);
    defer expanded_scratch.wipe();
    expanded_scratch.sign(signing.message, sign_scratch, signature);
    assert(verify(&expanded_scratch.public_key(), signing.message, signature));
}

/// Whether `signature` signs `message` under `public_key`. Upstream: `verify`.
pub fn verify(
    public_key: *const PublicKey,
    message: *const Message,
    signature: *const Signature,
) bool {
    const pk_seed = &public_key.pk_seed;
    const fields = index_and_leaves(public_key, &signature.randomizer, message);
    assert(fields.index < 1 << height_total);
    var signed = fors.fors_recover(
        pk_seed,
        OtsKey.of_index(0, fields.index),
        &fields.leaves,
        &signature.fors,
    );
    for (&signature.layers, 0..) |*layer_sig, layer_idx| {
        const layer: u32 = @intCast(layer_idx);
        const key = OtsKey.of_index(layer, fields.index);
        var x: [chains]u8 = undefined;
        const leaf = wots.wots_leaf(pk_seed, key, &signed, layer_sig, &x) orelse return false;
        signed = tree_fold(pk_seed, key, leaf, signature.path(layer));
    }
    return std.mem.eql(u8, &signed, &public_key.root);
}

const testing = std.testing;
const vectors = @import("../testing/vectors.zig");

const trees_in_tests = builtin.mode != .debug;

fn known_answer_seed() SecretKey {
    var seed: SecretKey = undefined;
    for (&seed, 0..) |*byte, i| byte.* = @truncate(37 * i + 11);
    assert(seed[0] == 11);
    assert(seed[1] == 48);
    return seed;
}

fn known_answer_message() Message {
    var message: Message = undefined;
    for (&message, 0..) |*byte, i| byte.* = @truncate(7 * i + 3);
    assert(message[0] == 3);
    assert(message[1] == 10);
    return message;
}

fn load_known_answer(gpa: std.mem.Allocator) !struct { pk: PublicKey, sig: Signature } {
    const raw = try vectors.read(gpa, "upstream/lean_sphincs/known_answer.hex");
    defer gpa.free(raw);
    var lines = std.mem.tokenizeScalar(u8, std.mem.trimEnd(u8, raw, "\r\n"), '\n');
    var pk_bytes: [public_key_bytes]u8 = undefined;
    var sig_bytes: [signature_bytes]u8 = undefined;
    _ = try vectors.hex_decode(&pk_bytes, lines.next().?);
    _ = try vectors.hex_decode(&sig_bytes, lines.next().?);
    assert(lines.next() == null);
    var sig: Signature = undefined;
    sig.from_bytes(&sig_bytes);
    return .{ .pk = PublicKey.from_bytes(&pk_bytes), .sig = sig };
}

fn root_of_any_sum(
    pk: *const PublicKey,
    message: *const Message,
    signature: *const Signature,
) struct { sums: [layers]u32, root: Digest } {
    const fields = index_and_leaves(pk, &signature.randomizer, message);
    var signed = fors.fors_recover(
        &pk.pk_seed,
        OtsKey.of_index(0, fields.index),
        &fields.leaves,
        &signature.fors,
    );
    var sums: [layers]u32 = undefined;
    for (&signature.layers, &sums, 0..) |*layer_sig, *sum_out, layer_idx| {
        const layer: u32 = @intCast(layer_idx);
        const key = OtsKey.of_index(layer, fields.index);
        const x = wots.digits(&wots.encoding(&pk.pk_seed, key, &signed, layer_sig.counter));
        var ends: [chains]Digest = undefined;
        wots.chain_ends(&pk.pk_seed, key, &x, &layer_sig.wots, &ends);
        const leaf = wots.wots_pk(&pk.pk_seed, key, &ends);
        var sum: u32 = 0;
        for (x) |d| sum += d;
        sum_out.* = sum;
        signed = tree_fold(&pk.pk_seed, key, leaf, signature.path(layer));
    }
    return .{ .sums = sums, .root = signed };
}

// Upstream: `crates/lean_sphincs/src/scheme.rs:480`, `known_answer_rejects`.
test "sphincs: known answer verifies and rejects every reject case" {
    const gpa = testing.allocator;
    const ka = try load_known_answer(gpa);
    const message = known_answer_message();
    try testing.expect(verify(&ka.pk, &message, &ka.sig));

    const swapped: PublicKey = .{ .pk_seed = ka.pk.root, .root = ka.pk.pk_seed };
    try testing.expect(!verify(&swapped, &message, &ka.sig));

    var known: [public_key_bytes + message_bytes + signature_bytes]u8 = undefined;
    known[0..public_key_bytes].* = ka.pk.to_bytes();
    known[public_key_bytes..][0..message_bytes].* = message;
    ka.sig.to_bytes(known[public_key_bytes + message_bytes ..][0..signature_bytes]);

    const raw = try vectors.read(gpa, "upstream/lean_sphincs/known_answer_rejects.hex");
    defer gpa.free(raw);
    const hex_buf = try gpa.alloc(u8, 2 * known.len);
    defer gpa.free(hex_buf);
    const case_buf = try gpa.alloc(u8, known.len);
    defer gpa.free(case_buf);

    var lines = std.mem.tokenizeScalar(u8, std.mem.trimEnd(u8, raw, "\r\n"), '\n');
    var count: u32 = 0;
    var off_sums: [6][layers]u32 = undefined;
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
            const any = root_of_any_sum(&ka.pk, &message, &case_sig);
            try testing.expect(case_pk.equal(&ka.pk));
            try testing.expectEqualSlices(u8, &message, case_msg);
            try testing.expectEqualSlices(u8, &ka.pk.root, &any.root);
            off_sums[off_count] = any.sums;
            off_count += 1;
        } else {
            var diffs: u32 = 0;
            for (known, case_buf) |a, b| {
                if (a != b) {
                    try testing.expectEqual(1, a ^ b);
                    diffs += 1;
                }
            }
            try testing.expectEqual(1, diffs);
        }
    }
    try testing.expectEqual(21, count);
    try testing.expectEqual(6, off_count);
    const t = target_sum;
    const want = [6][layers]u32{
        .{ t - 1, t, t }, .{ t + 1, t, t },
        .{ t, t - 1, t }, .{ t, t + 1, t },
        .{ t, t, t - 1 }, .{ t, t, t + 1 },
    };
    try testing.expectEqual(want, off_sums);
}

test "sphincs: known answer key_gen and sign" {
    if (!trees_in_tests) return error.SkipZigTest;
    const gpa = testing.allocator;
    const ka = try load_known_answer(gpa);
    const expanded = try gpa.create(ExpandedSecretKey);
    defer gpa.destroy(expanded);
    const sign_scratch = try gpa.create(SignScratch);
    defer gpa.destroy(sign_scratch);
    const seed = known_answer_seed();
    const message = known_answer_message();
    expanded.init(&seed);
    defer expanded.wipe();
    try testing.expectEqualSlices(u8, &ka.pk.to_bytes(), &expanded.public_key().to_bytes());
    var sig: Signature = undefined;
    expanded.sign(&message, sign_scratch, &sig);
    try testing.expect(sig.equal(&ka.sig));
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
        _ = try vectors.hex_decode(target[offset..][0 .. hex.len / 2], hex);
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

// Upstream: `crates/lean_sphincs/src/reference.rs`, `reference_verdicts` and
// `reference_keys_and_signatures`.
test "sphincs: reference verdicts and keys match upstream" {
    const gpa = testing.allocator;
    const raw = try vectors.read(gpa, "upstream/lean_sphincs/reference.hex");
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
    try testing.expectEqual(37, cases.len);
    try testing.expectEqual(10, accepted);

    if (!trees_in_tests) return;
    const expanded = try gpa.create(ExpandedSecretKey);
    defer gpa.destroy(expanded);
    const sign_scratch = try gpa.create(SignScratch);
    defer gpa.destroy(sign_scratch);
    const specs = [_]struct { byte: u8, names: [2][]const u8 }{
        .{ .byte = 9, .names = .{ "python_key0_0", "python_key0_1" } },
        .{ .byte = 7, .names = .{ "python_key1_2", "python_key1_3" } },
    };
    for (specs) |spec| {
        const seed: SecretKey = @splat(spec.byte);
        expanded.init(&seed);
        defer expanded.wipe();
        for (spec.names) |name| {
            const ref = for (cases) |*c| {
                if (std.mem.eql(u8, c.name, name)) break c;
            } else unreachable;
            try testing.expectEqualSlices(u8, &ref.pk, &expanded.public_key().to_bytes());
            var got_sig: Signature = undefined;
            expanded.sign(&ref.message, sign_scratch, &got_sig);
            var got_bytes: [signature_bytes]u8 = undefined;
            got_sig.to_bytes(&got_bytes);
            try testing.expectEqualSlices(u8, &ref.signature, &got_bytes);
        }
    }
}

// Upstream: `crates/lean_sphincs/src/scheme.rs:519`, `next_randomizer_carries`.
test "sphincs: next_randomizer carries across bytes and wraps at 2^160" {
    var a: Digest = @splat(0xff);
    a[0..3].* = .{ 1, 2, 3 };
    var want_a: Digest = @splat(0);
    want_a[0..3].* = .{ 1, 2, 4 };
    try testing.expectEqualSlices(u8, &want_a, &next_randomizer(a));

    a[0..3].* = .{ 1, 2, 0xff };
    want_a[0..3].* = .{ 1, 3, 0 };
    try testing.expectEqualSlices(u8, &want_a, &next_randomizer(a));

    const all_ff: Digest = @splat(0xff);
    const zero: Digest = @splat(0);
    try testing.expectEqualSlices(u8, &zero, &next_randomizer(all_ff));
    var one: Digest = @splat(0);
    one[hash_bytes - 1] = 1;
    try testing.expectEqualSlices(u8, &one, &next_randomizer(zero));
}
