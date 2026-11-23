//! The raw signatures' witnesses: what the guest is handed to verify one leanXMSS or one
//! leanSPHINCS signature, read off the signature by verifying it natively.
//!
//! Both schemes' one-time keys go through the guest's one WOTS+C walk: the same chain length and
//! digits dispatched a group at a time. leanSPHINCS groups `digit_group` digits, the last chain
//! alone; leanXMSS `lx_digit_group`, then the rest.
//!
//! A signature's witness has the same shape whatever the signature, so it is a fixed struct,
//! which a worker fills and the node then pushes, entry by entry, in upstream's order.
//!
//! Upstream: `lean_xmss_hints` and `lean_sphincs_hints` of `crates/aggregation/src/hints.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const lean_xmss = @import("../schemes/lean_xmss.zig");
const lean_sphincs = @import("../schemes/lean_sphincs.zig");
const aggregation = @import("aggregation.zig");
const cells = @import("cells.zig");
const hints_file = @import("hints.zig");
const assert = stdx.assert;
const E = field.E;
const Hints = hints_file.Hints;

/// Upstream: `DIGIT_GROUP`.
pub const digit_group = 3;
/// The guest's `LX_DIGIT_GROUP`. Upstream: `LX_DIGIT_GROUP`.
pub const lx_digit_group = 4;
/// The guest's `LX_WINDOW`: index bits a path dispatch covers. Upstream: `LX_WINDOW`.
pub const lx_window = 8;
/// The end of `H_msg`'s second call's low lane: its bytes past the digest are the guest's
/// `SP_UNUSED_BYTES`, `8 - (digest_bytes - 32)`. Upstream: `SP_LANE_END`.
const sp_lane_end = 32 + 8;

const lx_windows_count = lean_xmss.lifetime_log / lx_window;
const lx_digits_count = stdx.div_ceil(lean_xmss.chains, lx_digit_group);
const sp_digits_count = stdx.div_ceil(lean_sphincs.chains, digit_group);
const sp_unused_count = sp_lane_end - lean_sphincs.digest_bytes;
const sp_height_max = @max(
    lean_sphincs.layer_heights[0],
    lean_sphincs.layer_heights[1],
    lean_sphincs.layer_heights[2],
);

comptime {
    assert(lean_sphincs.digit_bits * lean_sphincs.chains == 128);
    assert(lean_sphincs.chains % digit_group == 1);
    assert(lean_xmss.digit_bits == lean_sphincs.digit_bits);
    assert(lean_xmss.chains % lx_digit_group != 0);
    // A leaf index is the two layers' indices, which the guest dispatches on a window at a time.
    assert(lean_xmss.lifetime_log == 32);
    assert(lean_xmss.layer_height % lx_window == 0);
    // The guest reads the leanSPHINCS digest as this shape lays it out: the FORS leaves fill
    // the first call's first 30 bytes, each byte in at most two of them, the tree index's three
    // bytes follow, the last in the second call, then the bottom leaf.
    assert(lean_sphincs.layer_heights[0] == 8);
    assert(lean_sphincs.layer_heights[1] == 8);
    assert(lean_sphincs.layer_heights[2] == 10);
    assert(lean_sphincs.layers == 3);
    assert(lean_sphincs.md_bytes == 30);
    assert(lean_sphincs.fors_trees * lean_sphincs.fors_height == 240);
    assert(lean_sphincs.fors_height == 10);
    assert(lean_sphincs.fors_trees << lean_sphincs.fors_height <= 1 << 16);
    assert(lean_sphincs.tree_index_bytes == 3);
    assert(lean_sphincs.leaf_index_bytes == 1);
    assert(lean_sphincs.digest_calls == 2);
    assert(8 % lean_sphincs.digit_bits == 0);
    assert(lean_sphincs.digest_bytes > 32);
    assert(lean_sphincs.digest_bytes <= sp_lane_end);
    assert(lean_xmss.hash.hash_bytes == 16);
    assert(lean_sphincs.hash.hash_bytes == 16);
}

/// The digits of a WOTS+C codeword as the guest dispatches on them: `size` at a time, then the
/// rest, each group's index little endian in base `chain_length`, in the exponent. Upstream:
/// `digit_hints`.
fn digit_hints(codeword: []const u8, size: u32, target: []E) void {
    assert(target.len == stdx.div_ceil(codeword.len, size));
    assert(lean_xmss.chain_length == lean_sphincs.chain_length);
    for (target, 0..) |*cell, group| {
        const digits = codeword[group * size .. @min(codeword.len, (group + 1) * size)];
        var index: u64 = 0;
        var position = digits.len;
        while (position > 0) {
            position -= 1;
            index = index * lean_xmss.chain_length + digits[position];
        }
        cell.* = cells.count(index);
    }
}

/// One leanXMSS layer's witness.
pub const LeanXmssLayer = struct {
    path: [lean_xmss.layer_height]E,
    randomizer: E,
    digits: [lx_digits_count]E,
    chain_starts: [lean_xmss.chains]E,
};

/// One leanXMSS signature's witness: its leaf index shifted by each multiple of `lx_window` and
/// those windows in the exponent, then per layer, bottom first, the sibling of every node on the
/// path, the randomizer, the codeword's digits, and the chain values they start from.
pub const LeanXmssWitness = struct {
    index: [lx_windows_count]E,
    windows: [lx_windows_count]E,
    layers: [2]LeanXmssLayer,

    /// False if the signature's digest is not a codeword at a layer: an invalid signature.
    /// Upstream: `lean_xmss_hints`.
    pub fn init(target: *LeanXmssWitness, raw: *const aggregation.RawLeanXmss) bool {
        const index: u64 = raw.signature.leaf_index;
        for (&target.index, &target.windows, 0..) |*shifted, *window, w| {
            const value = index >> @intCast(w * lx_window);
            shifted.* = .{ .c0 = value, .c1 = 0 };
            window.* = cells.count(value % (1 << lx_window));
        }
        var root: [lean_xmss.message_bytes]u8 = raw.message;
        var root_length: u32 = lean_xmss.message_bytes;
        const keys = [2]lean_xmss.OneTimeKey{
            .bottom(raw.signature.leaf_index),
            .top(raw.signature.leaf_index),
        };
        const signed = [2]*const lean_xmss.LayerSignature{
            &raw.signature.bottom,
            &raw.signature.top,
        };
        for (&target.layers, keys, signed, 0..) |*layer, key, layer_signature, layer_index| {
            var opening: lean_xmss.LayerOpening = undefined;
            const reached = lean_xmss.layer_root(
                &raw.public_key.public_param,
                key,
                root[0..root_length],
                layer_signature,
                &opening,
            ) orelse return false;
            layer_init(layer, .{ .index = index, .layer = @intCast(layer_index) }, &opening);
            layer.randomizer = cells.pack_16_bytes(&layer_signature.randomizer);
            for (&layer.chain_starts, &layer_signature.chain_values) |*cell, *value| {
                cell.* = cells.pack_16_bytes(value);
            }
            root[0..reached.len].* = reached;
            root_length = reached.len;
        }
        assert(root_length == lean_xmss.hash.hash_bytes);
        return true;
    }

    fn layer_init(
        layer: *LeanXmssLayer,
        position: struct { index: u64, layer: u32 },
        opening: *const lean_xmss.LayerOpening,
    ) void {
        assert(position.layer < 2);
        for (&layer.path, &opening.children, 0..) |*cell, *pair, level| {
            const height = position.layer * lean_xmss.layer_height + level;
            // The sibling: the node's pair holds it on the side its bit does not name.
            const right = (position.index >> @intCast(height)) & 1 == 1;
            cell.* = cells.pack_16_bytes(&pair[if (right) 0 else 1]);
        }
        digit_hints(&opening.codeword, lx_digit_group, &layer.digits);
        assert(layer.digits.len == lx_digits_count);
    }

    /// The witness's entries, in upstream's order.
    pub fn push(witness: *const LeanXmssWitness, hints: *Hints) void {
        hints.push(.lx_index, &witness.index);
        hints.push(.lx_windows, &witness.windows);
        for (&witness.layers) |*layer| {
            for (layer.path) |cell| hints.push_one(.lx_path, cell);
            hints.push_one(.randomizer, layer.randomizer);
            hints.push(.lx_digits, &layer.digits);
            for (layer.chain_starts) |cell| hints.push_one(.chain_starts, cell);
        }
        assert(witness.layers.len == 2);
        assert(hints.entries_count >= entries_xmss);
    }
};

/// The entries and values a leanXMSS witness pushes.
pub const entries_xmss = 2 + 2 * (lean_xmss.layer_height + 2 + lean_xmss.chains);
pub const values_xmss = 2 * lx_windows_count +
    2 * (lean_xmss.layer_height + 1 + lx_digits_count + lean_xmss.chains);

/// One leanSPHINCS layer's witness.
pub const LeanSphincsLayer = struct {
    counter: [lean_sphincs.counter_bytes]E,
    digits: [sp_digits_count]E,
    chain_starts: [lean_sphincs.chains]E,
    /// The two children of every node on the key's path, in order.
    siblings: [sp_height_max][2]E,
};

/// One leanSPHINCS signature's witness: the randomizer, the bytes of `H_msg`'s second call's low
/// lane past the digest, each FORS tree's secret and the ordered children of every node on its
/// climb, then per layer, bottom first, the encoding counter's bytes, the codeword digits (three
/// at a time, in the exponent), the chain values they start from, and the ordered children of
/// every node on the key's path.
///
/// The guest derives the index and every FORS leaf from the digest itself, so nothing here
/// carries them. The signer's message is not hinted either: it rides its slot in the coverage
/// table.
pub const LeanSphincsWitness = struct {
    randomizer: E,
    unused: [sp_unused_count]E,
    fors_secrets: [lean_sphincs.fors_trees]E,
    fors_nodes: [lean_sphincs.fors_trees][lean_sphincs.fors_height][2]E,
    layers: [lean_sphincs.layers]LeanSphincsLayer,

    /// False if a layer's counter does not encode: an invalid signature. Upstream:
    /// `lean_sphincs_hints`.
    pub fn init(target: *LeanSphincsWitness, raw: *const aggregation.RawLeanSphincs) bool {
        const signature = &raw.signature;
        const pk_seed = &raw.public_key.pk_seed;
        target.randomizer = cells.pack_16_bytes(&signature.randomizer);
        var digest: [keccak.digest_bytes * lean_sphincs.digest_calls]u8 = undefined;
        lean_sphincs.hash.h_msg(&signature.randomizer, &raw.public_key, &raw.message, &digest);
        const fields = lean_sphincs.digest_fields(&digest);
        cells.exponent_bytes(digest[lean_sphincs.digest_bytes..sp_lane_end], &target.unused);
        for (&target.fors_secrets, &signature.fors) |*cell, *tree| {
            cell.* = cells.pack_16_bytes(&tree.secret);
        }
        // On every path the guest does not order a node and its sibling: it is handed the two
        // children in order and checks that the node it holds is the one its bit names.
        var children: [lean_sphincs.fors_trees][lean_sphincs.fors_height][2]lean_sphincs.Digest =
            undefined;
        var signed = lean_sphincs.fors.fors_recover(
            pk_seed,
            fields.index,
            &fields.leaves,
            &signature.fors,
            &children,
        );
        for (&target.fors_nodes, &children) |*tree_cells, *tree_children| {
            for (tree_cells, tree_children) |*pair_cells, *pair| pair_cells.* = ordered(pair);
        }
        for (&target.layers, &signature.layers, 0..) |*layer, *layer_signature, layer_index| {
            const key = lean_sphincs.OtsKey.of_index(@intCast(layer_index), fields.index);
            var codeword: [lean_sphincs.chains]u8 = undefined;
            const leaf = lean_sphincs.wots.wots_leaf(
                pk_seed,
                key,
                signed,
                layer_signature,
                &codeword,
            ) orelse return false;
            signed = layer_init(layer, .{ .pk_seed = pk_seed, .key = key, .leaf = leaf }, .{
                .codeword = &codeword,
                .layer_signature = layer_signature,
                .path = signature.path(@intCast(layer_index)),
            });
        }
        return true;
    }

    fn layer_init(layer: *LeanSphincsLayer, at: struct {
        pk_seed: *const lean_sphincs.PkSeed,
        key: lean_sphincs.OtsKey,
        leaf: lean_sphincs.Digest,
    }, opened: struct {
        codeword: *const [lean_sphincs.chains]u8,
        layer_signature: *const lean_sphincs.LayerSignature,
        path: []const lean_sphincs.Digest,
    }) lean_sphincs.Digest {
        assert(opened.path.len <= sp_height_max);
        var counter: [lean_sphincs.counter_bytes]u8 = undefined;
        std.mem.writeInt(u32, &counter, opened.layer_signature.counter, .big);
        cells.exponent_bytes(&counter, &layer.counter);
        digit_hints(opened.codeword, digit_group, &layer.digits);
        for (&layer.chain_starts, &opened.layer_signature.wots) |*cell, *value| {
            cell.* = cells.pack_16_bytes(value);
        }
        var pairs: [sp_height_max][2]lean_sphincs.Digest = undefined;
        const height = opened.path.len;
        const children = pairs[0..height];
        const root = lean_sphincs.tree_fold(at.pk_seed, at.key, at.leaf, opened.path, children);
        for (layer.siblings[0..height], pairs[0..height]) |*pair_cells, *pair| {
            pair_cells.* = ordered(pair);
        }
        assert(height == lean_sphincs.layer_heights[at.key.layer]);
        return root;
    }

    fn ordered(pair: *const [2]lean_sphincs.Digest) [2]E {
        return .{ cells.pack_16_bytes(&pair[0]), cells.pack_16_bytes(&pair[1]) };
    }

    /// The witness's entries, in upstream's order.
    pub fn push(witness: *const LeanSphincsWitness, hints: *Hints) void {
        hints.push_one(.sp_rand, witness.randomizer);
        hints.push(.sp_unused, &witness.unused);
        for (witness.fors_secrets) |cell| hints.push_one(.sp_fors_secrets, cell);
        for (&witness.fors_nodes) |*tree| {
            for (tree) |*pair| hints.push(.sp_fors_nodes, pair);
        }
        for (&witness.layers, lean_sphincs.layer_heights) |*layer, height| {
            hints.push(.sp_counter, &layer.counter);
            for (layer.digits) |cell| hints.push_one(.digits, cell);
            for (layer.chain_starts) |cell| hints.push_one(.chain_starts, cell);
            for (layer.siblings[0..height]) |*pair| hints.push(.siblings, pair);
        }
        assert(witness.layers.len == lean_sphincs.layers);
        assert(hints.entries_count >= entries_sphincs);
    }
};

const sp_heights_total = lean_sphincs.height_total;
/// The entries and values a leanSPHINCS witness pushes.
pub const entries_sphincs = 2 + lean_sphincs.fors_trees * (1 + lean_sphincs.fors_height) +
    lean_sphincs.layers * (1 + sp_digits_count + lean_sphincs.chains) + sp_heights_total;
pub const values_sphincs = 1 + sp_unused_count +
    lean_sphincs.fors_trees * (1 + 2 * lean_sphincs.fors_height) +
    lean_sphincs.layers * (lean_sphincs.counter_bytes + sp_digits_count + lean_sphincs.chains) +
    2 * sp_heights_total;

comptime {
    assert(entries_xmss == 154);
    assert(values_xmss == 188);
    assert(entries_sphincs == 553);
    assert(values_sphincs == 833);
}

/// A leanXMSS address as the cell the guest holds it in.
fn test_address_cell(tweak: lean_xmss.hash.Tweak) E {
    const address = lean_xmss.hash.address(tweak);
    assert(address.len == 16);
    assert(address[7] & 31 == @backingInt(tweak.type));
    return cells.pack_16_bytes(&address);
}

// Upstream: `guest_addresses_are_the_native_ones`, `tests.rs:137`. The guest builds a leanXMSS
// address as its type's cell plus `lo`, `hi * 2^32` and `step * 2^61` in the low lane, and the
// top layer's flag, which must be the native address's bytes.
test "aggregation: the guest's leanXMSS addresses are the native ones" {
    const top = test_address_cell(.{ .type = .prf, .layer = 1, .lo = 0 });
    const tags = [_]lean_xmss.hash.TweakType{ .chain, .leaf, .node, .message };
    const cases = [_][3]u32{
        .{ 0, 0, 0 },
        .{ 5, 0x1234_5678, 2 },
        .{ 16, std.math.maxInt(u32), 0 },
    };
    for (tags) |tag| {
        for (0..2) |layer| {
            for (cases) |case| {
                const hi, const lo, const step = case;
                const native = test_address_cell(.{
                    .type = tag,
                    .step = @intCast(step),
                    .layer = @intCast(layer),
                    .field = hi,
                    .lo = lo,
                });
                const low: E = .{ .c0 = lo | @as(u64, hi) << 32 | @as(u64, step) << 61, .c1 = 0 };
                var guest = test_address_cell(.{ .type = tag, .layer = 0, .lo = 0 }).add(low);
                if (layer == 1) guest = guest.add(top);
                try std.testing.expect(guest.equal(native));
            }
        }
    }
}
