//! The raw signatures' witnesses: what the guest is handed to verify one leanXMSS or one
//! leanSPHINCS signature, read off the signature by verifying it natively.
//!
//! A signature's witness has the same shape whatever the signature, so it is a fixed struct,
//! which a worker fills and the node then pushes, entry by entry, in upstream's order.
//!
//! Upstream: `crates/aggregation/src/hints.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const lean_xmss = @import("../schemes/lean_xmss.zig");
const lean_sphincs = @import("../schemes/lean_sphincs.zig");
const aggregation = @import("aggregation.zig");
const cells = @import("cells.zig");
const hints_file = @import("hints.zig");
const statement = @import("statement.zig");
const assert = stdx.assert;
const E = field.E;
const Hints = hints_file.Hints;

/// leanXMSS's digits are dispatched `digit_group` at a time, a byte of the digest.
/// Upstream: `DIGIT_GROUP`.
pub const digit_group = 4;
/// The guest's `LX_WINDOW`: index bits a path dispatch covers. Upstream: `LX_WINDOW`.
pub const lx_window = 8;
/// The first cell of a key's stream the guest hints: block 0 reads the first two values from
/// slots. Upstream: `GRID0`.
pub const grid0 = 5;

const prefix_bytes = lean_xmss.hash.prefix_bytes;
const hash_bytes = lean_xmss.hash.hash_bytes;

/// The last cell of a key's stream of `values_bytes` bytes of values. Upstream: `stream_last`.
pub fn stream_last(values_bytes: u32) u32 {
    assert(values_bytes > 0);
    const result = (prefix_bytes + values_bytes - 1) / 16;
    assert(result >= grid0);
    return result;
}

const lx_ends_bytes = lean_xmss.chains * hash_bytes;
/// leanXMSS's one-time public key's input: its last stream cell and its blocks, the last even.
/// Upstream: `LX_LAST`, `WOTS_BLOCKS`.
pub const lx_last = stream_last(lx_ends_bytes);
pub const wots_blocks: u32 = @intCast(keccak.permutations(prefix_bytes + lx_ends_bytes));

const sp_ends_bytes = lean_sphincs.chains * hash_bytes;
const sp_fors_roots_bytes = lean_sphincs.fors_trees * hash_bytes;
/// leanSPHINCS's one-time public key's input and the FORS key's: their last stream cells and
/// blocks. Upstream: `SP_LAST`, `SP_WOTS_BLOCKS`, `SP_ROOTS_LAST`.
pub const sp_last = stream_last(sp_ends_bytes);
pub const sp_wots_blocks: u32 = @intCast(keccak.permutations(prefix_bytes + sp_ends_bytes));
pub const sp_roots_last = stream_last(sp_fors_roots_bytes);

const lx_windows_count = lean_xmss.lifetime_log / lx_window;
const lx_digits_count = lean_xmss.chains / digit_group;
const lx_stream_len = lx_last - grid0;
const lx_q_count = 8 + 16 + 24;

const sp_roots_len = sp_roots_last - grid0;
const sp_stream_len = sp_last - grid0;
const sp_fors_q_len = lean_sphincs.fors_height / 2 + 1;
const sp_top_windows = [3][2]u32{ .{ 0, 7 }, .{ 7, 7 }, .{ 14, 6 } };
const sp_top_q_len = 7 + 14;
const sp_height_max: u32 = @max(
    lean_sphincs.layer_heights[0],
    lean_sphincs.layer_heights[1],
    lean_sphincs.layer_heights[2],
);

comptime {
    assert(lean_xmss.digit_bits * digit_group == 8);
    assert(lean_xmss.chains % digit_group == 0);
    assert(lean_xmss.lifetime_log == 32 and lx_window == 8);
    assert(prefix_bytes == lean_sphincs.hash.prefix_bytes and prefix_bytes == 42);
    assert(hash_bytes == 20 and lean_sphincs.hash.hash_bytes == 20);
    assert(grid0 == (prefix_bytes + 2 * hash_bytes) / 16 and grid0 - 1 == 4);
    assert(wots_blocks % 2 == 1 and (prefix_bytes + lx_ends_bytes) % 16 == 10);
    assert(sp_wots_blocks % 2 == 1 and (prefix_bytes + sp_ends_bytes) % 16 == 10);
    assert(keccak.permutations(prefix_bytes + sp_fors_roots_bytes) == 3);
    assert((prefix_bytes + sp_fors_roots_bytes) % 16 == 14);
    assert(lean_sphincs.layers == 3);
    assert(lean_sphincs.layer_heights[0] == 5);
    assert(lean_sphincs.layer_heights[1] == 5);
    assert(lean_sphincs.layer_heights[2] == 20);
    assert(lean_sphincs.fors_height == 10 and lean_sphincs.fors_trees == 17);
    assert(lean_sphincs.md_bytes == 22);
    assert(lean_sphincs.digit_bits == 4 and lean_sphincs.chains == 40);
    assert(lean_sphincs.chain_length == 16 and lean_sphincs.counter_bytes == 4);
    assert(lean_sphincs.wots.encoding_input_bytes == 66);
}

/// The digits of a WOTS+C codeword as the guest dispatches on them, `group` at a time, each
/// group's index in base `base`, most significant first, in the exponent. Upstream: `digit_hints`.
fn digit_hints(
    codeword: []const u8,
    params: struct { group: u32, base: u32 },
    target: []E,
) void {
    assert(codeword.len % params.group == 0);
    assert(target.len == codeword.len / params.group);
    for (target, 0..) |*cell, chunk| {
        const digits = codeword[chunk * params.group ..][0..params.group];
        var index: u64 = 0;
        for (digits) |d| {
            assert(d < params.base);
            index = index * params.base + d;
        }
        cell.* = cells.count(index);
    }
}

/// A 20-byte value as a slot: two cells holding its bytes, zero past them.
/// Upstream: `value_slot`.
fn value_slot(value: *const [hash_bytes]u8) [2]E {
    const result = [2]E{ cells.pack_16_bytes(value[0..16]), cells.low_limb(value[16..20]) };
    assert(result[0].c2 == 0 and result[1].c1 == 0 and result[1].c2 == 0);
    return result;
}

/// Slots in order: chain starts or a path's siblings from the leaf's level up.
/// Upstream: `value_slots`.
fn value_slots(values: []const [hash_bytes]u8, target: []E) void {
    assert(target.len == 2 * values.len);
    for (values, 0..) |*value, i| {
        const slot = value_slot(value);
        target[2 * i] = slot[0];
        target[2 * i + 1] = slot[1];
    }
    if (values.len > 0) assert(target[0].c2 == 0);
}

/// `BE32(v)` where an address's `w3` sits in its cell 2: its first two bytes at bits 48 to 64,
/// its last two at 64 to 80. Upstream: `index_word`.
fn index_word(v: u64) E {
    var b: [4]u8 = undefined;
    std.mem.writeInt(u32, &b, @truncate(v), .big);
    const result: E = .{
        .c0 = (@as(u64, b[0]) << 48) | (@as(u64, b[1]) << 56),
        .c1 = @as(u64, b[2]) | (@as(u64, b[3]) << 8),
        .c2 = 0,
    };
    assert(result.c2 == 0);
    assert(result.c1 >> 16 == 0);
    return result;
}

/// `BE32(v)` where a hash's cell 1 holds a tree's last four bytes: bits 8 to 40 of its high limb,
/// as a low limb. Upstream: `tree_word`.
fn tree_word(v: u64) E {
    var b: [4]u8 = undefined;
    std.mem.writeInt(u32, &b, @truncate(v), .big);
    const result: E = .{
        .c0 = (@as(u64, b[0]) << 8) | (@as(u64, b[1]) << 16) |
            (@as(u64, b[2]) << 24) | (@as(u64, b[3]) << 32),
        .c1 = 0,
        .c2 = 0,
    };
    assert(result.c1 == 0 and result.c2 == 0);
    return result;
}

/// A key's stream as the guest hints it, the padded input `P | ADRSc | values` 16 bytes a cell:
/// cells from `grid0` to before `last`, the bytes of the first two values zero; returns the edge
/// (the last cell's low limb and the bytes of its high limb before padding).
/// Upstream: `key_stream`.
fn key_stream(values: []const u8, grid_out: []E) [2]E {
    assert(values.len <= lx_ends_bytes);
    assert(values.len >= 2 * hash_bytes);
    var input: [prefix_bytes + lx_ends_bytes + 16]u8 = @splat(0);
    const end: u32 = prefix_bytes + @as(u32, @intCast(values.len));
    @memcpy(input[prefix_bytes + 2 * hash_bytes .. end], values[2 * hash_bytes ..]);
    const last = (end - 1) / 16;
    assert(end - 16 * last > 8);
    assert(grid_out.len == last - grid0);
    for (grid0..last, grid_out) |k, *cell| {
        cell.* = cells.pack_16_bytes(input[16 * k ..][0..16]);
    }
    return .{
        cells.low_limb(input[16 * last ..][0..8]),
        cells.low_limb(input[16 * last + 8 .. end]),
    };
}

/// Each leanXMSS path window `u` above the first's part of the address words of the nodes `z`
/// below it. Upstream: `lean_xmss_q`.
fn lean_xmss_q(index: u64, out: *[lx_q_count]E) void {
    var at: u32 = 0;
    for (1..lx_windows_count) |u_usize| {
        const u: u32 = @intCast(u_usize);
        const bits = index & (@as(u64, 255) << @intCast(lx_window * u));
        for (1..lx_window * u + 1) |z| {
            out[at] = index_word(bits >> @intCast(z));
            at += 1;
        }
    }
    assert(at == lx_q_count);
    assert(out[0].c2 == 0);
}

/// One leanXMSS signature's witness. Upstream: `lean_xmss_hints`.
pub const LeanXmssWitness = struct {
    claim: [statement.claim_hint_len]E,
    rand: [2]E,
    stream_edge: [2]E,
    index: [lx_windows_count]E,
    windows: [lx_windows_count]E,
    digits: [lx_digits_count]E,
    wots_chain: [2 * lean_xmss.chains]E,
    stream: [lx_stream_len]E,
    sibs: [2 * lean_xmss.lifetime_log]E,
    q: [lx_q_count]E,

    /// False if the signature's digest is not a codeword or the path does not reach `pk.root`.
    /// Upstream: `lean_xmss_hints`.
    pub fn init(target: *LeanXmssWitness, raw: *const aggregation.RawLeanXmss) bool {
        const pp = &raw.public_key.public_param;
        const pk_root = &raw.public_key.merkle_root;
        const e = raw.signature.leaf_index;
        const index: u64 = e;
        const digest = lean_xmss.wots.message_digest(.{
            .randomizer = &raw.signature.randomizer,
            .public_param = pp,
            .root = pk_root,
            .leaf_index = e,
            .message = &raw.message,
        });
        const x = lean_xmss.wots.codeword(&digest) orelse return false;
        var ends: [lean_xmss.chains]lean_xmss.Digest = undefined;
        lean_xmss.wots.chain_ends(pp, e, &x, &raw.signature.chain_values, &ends);
        const leaf = lean_xmss.wots.wots_pk(pp, e, &ends);
        const root = lean_xmss.tree.tree_fold(pp, e, leaf, &raw.signature.path);
        if (!std.mem.eql(u8, &root, pk_root)) return false;

        const claim = raw.claim();
        target.claim = statement.lean_xmss_claim_hint(&claim);
        target.rand = value_slot(&raw.signature.randomizer);
        target.stream_edge = key_stream(std.mem.sliceAsBytes(&ends), &target.stream);
        for (&target.index, &target.windows, 0..) |*shifted, *window, w| {
            const value = index >> @intCast(w * lx_window);
            shifted.* = .{ .c0 = value, .c1 = 0, .c2 = 0 };
            window.* = cells.count(value % (1 << lx_window));
        }
        digit_hints(&x, .{ .group = digit_group, .base = lean_xmss.chain_length }, &target.digits);
        value_slots(&raw.signature.chain_values, &target.wots_chain);
        value_slots(&raw.signature.path, &target.sibs);
        lean_xmss_q(index, &target.q);
        assert(target.digits.len == lx_digits_count);
        assert(target.stream.len == lx_stream_len);
        return true;
    }

    /// The witness's entries, in upstream's order.
    pub fn push(witness: *const LeanXmssWitness, hints: *Hints) void {
        hints.push(.lx_claim, &witness.claim);
        hints.push(.lx_rand, &witness.rand);
        hints.push(.lx_stream_edge, &witness.stream_edge);
        hints.push(.lx_index, &witness.index);
        hints.push(.lx_windows, &witness.windows);
        hints.push(.lx_digits, &witness.digits);
        hints.push(.wots_chain, &witness.wots_chain);
        hints.push(.lx_stream, &witness.stream);
        hints.push(.lx_sibs, &witness.sibs);
        hints.push(.lx_q, &witness.q);
        assert(witness.sibs.len == 2 * lean_xmss.lifetime_log);
        assert(hints.entries_count >= entries_xmss);
    }
};

/// The entries and values a leanXMSS witness pushes.
pub const entries_xmss = 10;
pub const values_xmss = statement.claim_hint_len + 2 + 2 + 2 * lx_windows_count +
    lx_digits_count + 2 * lean_xmss.chains + lx_stream_len +
    2 * lean_xmss.lifetime_log + lx_q_count;

/// One leanSPHINCS layer's witness.
pub const LeanSphincsLayer = struct {
    sibs: [2 * sp_height_max]E,
    ctr: [lean_sphincs.counter_bytes]E,
    stream: [sp_stream_len]E,
    digits: [lean_sphincs.chains]E,
    wots_chain: [2 * lean_sphincs.chains]E,
};

/// One leanSPHINCS signature's witness. Upstream: `lean_sphincs_hints`.
pub const LeanSphincsWitness = struct {
    claim: [statement.claim_hint_len]E,
    rand: [2]E,
    junk: [5]E,
    edges: [2 * (1 + lean_sphincs.layers)]E,
    index: [2 + 4 * sp_top_windows.len]E,
    index_windows: [2 + sp_top_windows.len]E,
    fors_windows: [2 * lean_sphincs.fors_trees]E,
    roots: [sp_roots_len]E,
    fors_secrets: [lean_sphincs.fors_trees][2]E,
    fors_sibs: [lean_sphincs.fors_trees][2 * lean_sphincs.fors_height]E,
    fors_q: [lean_sphincs.fors_trees][sp_fors_q_len]E,
    layers: [lean_sphincs.layers]LeanSphincsLayer,
    top_q: [sp_top_q_len]E,

    /// False if a layer's counter does not encode or the hypertree does not reach `pk.root`.
    /// Upstream: `lean_sphincs_hints`.
    pub fn init(target: *LeanSphincsWitness, raw: *const aggregation.RawLeanSphincs) bool {
        const digest = lean_sphincs.hash.message_digest(
            &raw.signature.randomizer,
            &raw.public_key,
            &raw.message,
        );
        const fields = lean_sphincs.digest_fields(&digest);
        return target.init_at(raw, &digest, fields);
    }

    /// Witness at `(fields.index, fields.leaves)`, and whether the signature verifies there.
    /// Upstream: `lean_sphincs_hints_at`.
    pub fn init_at(
        target: *LeanSphincsWitness,
        raw: *const aggregation.RawLeanSphincs,
        digest: *const keccak.Digest,
        fields: lean_sphincs.DigestFields,
    ) bool {
        const claim = raw.claim();
        target.claim = statement.lean_sphincs_claim_hint(&claim);
        target.rand = value_slot(&raw.signature.randomizer);
        fill_sphincs_header(target, digest, fields.index);
        var signed = fill_sphincs_fors(target, raw, fields);
        var valid = true;
        for (&target.layers, &raw.signature.layers, 0..) |*layer, *layer_sig, layer_index| {
            const layer_u32: u32 = @intCast(layer_index);
            const result = fill_sphincs_layer(layer, .{
                .pk_seed = &raw.public_key.pk_seed,
                .key = lean_sphincs.OtsKey.of_index(layer_u32, fields.index),
                .signed = &signed,
                .layer_sig = layer_sig,
                .path = raw.signature.path(layer_u32),
            });
            valid = valid and result.valid;
            signed = result.next_root;
            target.edges[2 * (1 + layer_index) ..][0..2].* = result.edge;
        }
        assert(target.top_q.len == sp_top_q_len);
        return valid and std.mem.eql(u8, &signed, &raw.public_key.root);
    }

    /// The witness's entries, in upstream's order.
    pub fn push(witness: *const LeanSphincsWitness, hints: *Hints) void {
        hints.push(.sp_claim, &witness.claim);
        hints.push(.sp_rand, &witness.rand);
        hints.push(.sp_junk, &witness.junk);
        hints.push(.sp_edges, &witness.edges);
        hints.push(.sp_index, &witness.index);
        hints.push(.sp_index_windows, &witness.index_windows);
        hints.push(.sp_fors_windows, &witness.fors_windows);
        hints.push(.sp_roots, &witness.roots);
        for (0..lean_sphincs.fors_trees) |c| {
            hints.push(.sp_fors, &witness.fors_secrets[c]);
            hints.push(.sp_fors_sibs, &witness.fors_sibs[c]);
            hints.push(.sp_fors_q, &witness.fors_q[c]);
        }
        for (&witness.layers, lean_sphincs.layer_heights) |*layer, height| {
            hints.push(.sp_sibs, layer.sibs[0 .. 2 * height]);
            hints.push(.sp_ctr, &layer.ctr);
            hints.push(.sp_stream, &layer.stream);
            hints.push(.sp_digits, &layer.digits);
            hints.push(.wots_chain, &layer.wots_chain);
        }
        hints.push(.sp_top_q, &witness.top_q);
        assert(witness.layers.len == lean_sphincs.layers);
        assert(hints.entries_count >= entries_sphincs);
    }
};

fn fill_sphincs_header(target: *LeanSphincsWitness, digest: *const keccak.Digest, idx: u64) void {
    const d = &digest.bytes;
    target.junk = .{
        cells.low_limb(d[27..31]),
        cells.count(d[31]),
        cells.count(d[21] & 63),
        cells.count(d[22] >> 1),
        cells.count(d[26] >> 5),
    };
    const l0 = idx % 32;
    const l1 = (idx >> 5) % 32;
    const top = idx >> 10;
    target.index[0] = .{ .c0 = l0, .c1 = 0, .c2 = 0 };
    target.index[1] = .{ .c0 = l1, .c1 = 0, .c2 = 0 };
    target.index_windows[0] = cells.count(l0);
    target.index_windows[1] = cells.count(l1);
    for (sp_top_windows, 0..) |win, w| {
        const lo = win[0];
        const n = win[1];
        const v = top & (((@as(u64, 1) << @intCast(n)) - 1) << @intCast(lo));
        var kp: [4]u8 = undefined;
        std.mem.writeInt(u32, &kp, @truncate(v), .big);
        target.index[2 + 4 * w + 0] = tree_word(v << 5);
        target.index[2 + 4 * w + 1] = tree_word(v);
        target.index[2 + 4 * w + 2] = .{ .c0 = @as(u64, kp[1]) << 56, .c1 = 0, .c2 = 0 };
        target.index[2 + 4 * w + 3] = .{
            .c0 = @as(u64, kp[2]) | (@as(u64, kp[3]) << 8),
            .c1 = 0,
            .c2 = 0,
        };
        target.index_windows[2 + w] = cells.count(v >> @intCast(lo));
    }
    var at: u32 = 0;
    for (sp_top_windows[1..]) |win| {
        const lo = win[0];
        const n = win[1];
        const v = top & (((@as(u64, 1) << @intCast(n)) - 1) << @intCast(lo));
        for (1..lo + 1) |z| {
            target.top_q[at] = index_word(v >> @intCast(z));
            at += 1;
        }
    }
    assert(at == sp_top_q_len);
    assert(idx < 1 << lean_sphincs.height_total);
}

fn fill_sphincs_fors(
    target: *LeanSphincsWitness,
    raw: *const aggregation.RawLeanSphincs,
    fields: lean_sphincs.DigestFields,
) lean_sphincs.Digest {
    const half: u32 = 1 << (lean_sphincs.fors_height / 2);
    const key = lean_sphincs.OtsKey.of_index(0, fields.index);
    var roots: [lean_sphincs.fors_trees]lean_sphincs.Digest = undefined;
    lean_sphincs.fors.fors_roots(
        &raw.public_key.pk_seed,
        key,
        &fields.leaves,
        &raw.signature.fors,
        &roots,
    );
    target.edges[0..2].* = key_stream(std.mem.sliceAsBytes(&roots), &target.roots);
    for (fields.leaves, &raw.signature.fors, 0..) |s, *tree, c| {
        target.fors_windows[2 * c] = cells.count(s % half);
        target.fors_windows[2 * c + 1] = cells.count(s / half);
        target.fors_secrets[c] = value_slot(&tree.secret);
        value_slots(&tree.path, &target.fors_sibs[c]);
        const high: u64 = (@as(u32, s) / half) * half;
        for (0..sp_fors_q_len) |z| target.fors_q[c][z] = index_word(high >> @intCast(z));
    }
    assert(target.roots.len == sp_roots_len);
    assert(target.fors_windows.len == 2 * lean_sphincs.fors_trees);
    return lean_sphincs.fors.fors_pk(&raw.public_key.pk_seed, key, &roots);
}

fn fill_sphincs_layer(layer: *LeanSphincsLayer, input: struct {
    pk_seed: *const lean_sphincs.PkSeed,
    key: lean_sphincs.OtsKey,
    signed: *const lean_sphincs.Digest,
    layer_sig: *const lean_sphincs.LayerSignature,
    path: []const lean_sphincs.Digest,
}) struct { valid: bool, next_root: lean_sphincs.Digest, edge: [2]E } {
    assert(input.path.len == lean_sphincs.layer_heights[input.key.layer]);
    const enc = lean_sphincs.wots.encoding(
        input.pk_seed,
        input.key,
        input.signed,
        input.layer_sig.counter,
    );
    const valid = lean_sphincs.wots.codeword(&enc) != null;
    const x = lean_sphincs.wots.digits(&enc);
    var ends: [lean_sphincs.chains]lean_sphincs.Digest = undefined;
    lean_sphincs.wots.chain_ends(input.pk_seed, input.key, &x, &input.layer_sig.wots, &ends);
    const leaf = lean_sphincs.wots.wots_pk(input.pk_seed, input.key, &ends);
    const next_root = lean_sphincs.tree_fold(input.pk_seed, input.key, leaf, input.path);
    const edge = key_stream(std.mem.sliceAsBytes(&ends), &layer.stream);
    value_slots(input.path, layer.sibs[0 .. 2 * input.path.len]);
    var ctr_bytes: [4]u8 = undefined;
    std.mem.writeInt(u32, &ctr_bytes, input.layer_sig.counter, .big);
    for (ctr_bytes, &layer.ctr) |byte, *cell| cell.* = cells.count(byte);
    digit_hints(&x, .{ .group = 1, .base = lean_sphincs.chain_length }, &layer.digits);
    value_slots(&input.layer_sig.wots, &layer.wots_chain);
    assert(layer.digits.len == lean_sphincs.chains);
    return .{ .valid = valid, .next_root = next_root, .edge = edge };
}

/// The entries and values a leanSPHINCS witness pushes.
pub const entries_sphincs = 8 + 3 * lean_sphincs.fors_trees + 5 * lean_sphincs.layers + 1;
pub const values_sphincs = statement.claim_hint_len + 2 + 5 + 2 * (1 + lean_sphincs.layers) +
    (2 + 4 * sp_top_windows.len) + (2 + sp_top_windows.len) + 2 * lean_sphincs.fors_trees +
    sp_roots_len +
    lean_sphincs.fors_trees * (2 + 2 * lean_sphincs.fors_height + sp_fors_q_len) +
    2 * lean_sphincs.height_total +
    lean_sphincs.layers * (lean_sphincs.counter_bytes + sp_stream_len +
        lean_sphincs.chains + 2 * lean_sphincs.chains) +
    sp_top_q_len;

comptime {
    assert(entries_xmss == 10);
    assert(values_xmss == 414);
    assert(entries_sphincs == 75);
    assert(values_sphincs == 1169);
}
