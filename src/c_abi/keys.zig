//! The secret keys of leanXMSS and leanSPHINCS behind the C ABI, and verification.
//!
//! A leanXMSS handle owns its expanded tree in storage sized from its range. Signing reads the
//! tree without changing it, so keys serve several threads at once.
//!
//! A leanSPHINCS handle owns its `ExpandedSecretKey` (seed, derived keys, and the kept part of
//! the top tree). Signing allocates its per-call `SignScratch`, so a key signs from several
//! threads at once.
//!
//! Upstream: `bindings/rust/src/xmss.rs`, `bindings/rust/src/sphincs.rs`, and their functions in
//! `bindings/native/src/lib.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const schemes = @import("../schemes/schemes.zig");
const boundary = @import("boundary.zig");
const errors = @import("errors.zig");
const assert = stdx.assert;
const lean_xmss = schemes.lean_xmss;
const lean_sphincs = schemes.lean_sphincs;
const Buffer = boundary.Buffer;
const Error = boundary.Error;

/// Upstream: `SEED_LEN` and `SECRET_KEY_LEN`, which are the same in both schemes.
pub const seed_bytes = 32;
/// Upstream: `MESSAGE_LEN`.
pub const message_bytes = 40;
/// Upstream: `PUBLIC_KEY_LEN`.
pub const public_key_bytes = 40;

comptime {
    assert(lean_xmss.secret_key_bytes == seed_bytes);
    assert(lean_sphincs.secret_key_bytes == seed_bytes);
    assert(lean_xmss.public_key_bytes == public_key_bytes);
    assert(lean_sphincs.public_key_bytes == public_key_bytes);
    assert(lean_xmss.message_bytes == message_bytes);
    assert(lean_sphincs.message_bytes == message_bytes);
}

/// A fresh seed from the operating system's randomness. Upstream panics when there is none,
/// which its C ABI reports as status 2, and so does this one. Upstream: `random_seed`.
fn random_seed() error{Panicked}![seed_bytes]u8 {
    var seed: [seed_bytes]u8 = undefined;
    boundary.io().randomSecure(&seed) catch return error.Panicked;
    assert(seed.len == seed_bytes);
    return seed;
}

/// A leanXMSS key owns its expanded tree in storage sized from its range. Signing reads the tree
/// without changing it, so keys serve several threads at once.
/// Upstream: `XmssSecretKeyHandle`, over `xmss::SecretKey`.
pub const XmssSecretKey = struct {
    pub const Opaque = opaque {};
    pub const handle_kind: boundary.Kind = .xmss_secret_key;

    kind: boundary.Kind,
    expanded: lean_xmss.ExpandedSecretKey,
    storage: []lean_xmss.Digest,

    fn create(nodes: u32) error{Failed}!*XmssSecretKey {
        assert(nodes >= 1);
        assert(nodes <= lean_xmss.tree.storage_nodes_max);
        const key = try boundary.create_handle(XmssSecretKey);
        errdefer boundary.destroy_handle(key);
        key.storage = boundary.allocator.alloc(lean_xmss.Digest, nodes) catch {
            return boundary.out_of_memory(@as(u64, nodes) * @sizeOf(lean_xmss.Digest));
        };
        assert(key.storage.len == nodes);
        return key;
    }

    fn destroy(key: *XmssSecretKey) void {
        assert(key.kind == handle_kind);
        assert(key.storage.len <= lean_xmss.tree.storage_nodes_max);
        key.expanded.wipe();
        boundary.allocator.free(key.storage);
        boundary.destroy_handle(key);
    }
};

pub fn xmss_generate(out: ?*?*XmssSecretKey.Opaque) Error!void {
    const slot = try boundary.handle_slot(XmssSecretKey, out, "secret-key");
    const seed = try random_seed();
    const nodes = lean_xmss.tree.storage_nodes(lean_xmss.LeafRange.all).?;
    const key = try XmssSecretKey.create(nodes);
    lean_xmss.key_gen(&seed, &key.expanded, key.storage);
    assert(std.mem.eql(u8, &key.expanded.key_seed, &seed));
    assert(key.expanded.leaf_indices().first == 0);
    slot.* = @ptrCast(key);
}

pub fn xmss_from_bytes(
    data: ?[*]const u8,
    length: u64,
    out: ?*?*XmssSecretKey.Opaque,
) Error!void {
    const slot = try boundary.handle_slot(XmssSecretKey, out, "secret-key");
    const bytes = try boundary.bytes(data, length, "secret key");
    try errors.check_length(.xmss_secret_key, bytes, seed_bytes);
    assert(bytes.len == seed_bytes);
    const nodes = lean_xmss.tree.storage_nodes(lean_xmss.LeafRange.all).?;
    const key = try XmssSecretKey.create(nodes);
    lean_xmss.key_gen(bytes[0..seed_bytes], &key.expanded, key.storage);
    assert(std.mem.eql(u8, &key.expanded.key_seed, bytes));
    slot.* = @ptrCast(key);
}

pub fn xmss_from_seed_pruned(
    seed_data: ?[*]const u8,
    seed_length: u64,
    first: u32,
    last: u32,
    out: ?*?*XmssSecretKey.Opaque,
) Error!void {
    const slot = try boundary.handle_slot(XmssSecretKey, out, "secret-key");
    const seed = try boundary.array(seed_bytes, seed_data, seed_length, "seed");
    const leaves: lean_xmss.LeafRange = .{ .first = first, .last = last };
    const nodes = lean_xmss.tree.storage_nodes(leaves) orelse {
        return errors.fail(.{ .invalid_xmss_range = .{ .first = first, .last = last } });
    };
    const key = try XmssSecretKey.create(nodes);
    key.expanded.init_pruned(seed, leaves, key.storage) catch unreachable;
    assert(key.expanded.leaf_indices().first == first);
    assert(key.expanded.leaf_indices().last == last);
    slot.* = @ptrCast(key);
}

pub fn xmss_to_bytes(key_opaque: ?*XmssSecretKey.Opaque, out: ?*Buffer) Error!void {
    const key = try boundary.handle(XmssSecretKey, key_opaque, "secret-key");
    try boundary.put_buffer(out, &key.expanded.key_seed);
    assert(out.?.len == seed_bytes);
    assert(out.?.data.?[0] == key.expanded.key_seed[0]);
}

/// The key's range and cached tree level, without any secret. Upstream: `cache_to_bytes`.
pub fn xmss_cache_to_bytes(key_opaque: ?*XmssSecretKey.Opaque, out: ?*Buffer) Error!void {
    const key = try boundary.handle(XmssSecretKey, key_opaque, "secret-key");
    const total = key.expanded.cache_bytes();
    assert(total <= 8 +
        @as(u64, lean_xmss.tree.cached_nodes_max) * lean_xmss.hash.hash_bytes);
    const cache = boundary.allocator.alloc(u8, @intCast(total)) catch {
        return boundary.out_of_memory(total);
    };
    defer boundary.allocator.free(cache);
    const bytes = key.expanded.cache_to_bytes(cache);
    assert(bytes.len == total);
    try boundary.put_buffer(out, bytes);
}

/// A key loaded from its seed, its public key and its cache, building no tree.
/// Upstream: `SecretKey::from_cache_bytes`.
pub fn xmss_from_cache_bytes(
    seed_data: ?[*]const u8,
    seed_length: u64,
    public_key_data: ?[*]const u8,
    public_key_length: u64,
    cache_data: ?[*]const u8,
    cache_length: u64,
    out: ?*?*XmssSecretKey.Opaque,
) Error!void {
    const slot = try boundary.handle_slot(XmssSecretKey, out, "secret-key");
    const seed = try boundary.array(seed_bytes, seed_data, seed_length, "seed");
    const pk_bytes = try boundary.bytes(public_key_data, public_key_length, "public key");
    try errors.check_length(.xmss_public_key, pk_bytes, public_key_bytes);
    const public_key: lean_xmss.PublicKey = .from_bytes(pk_bytes[0..public_key_bytes]);
    const cache = try boundary.bytes(cache_data, cache_length, "cache");
    const nodes = lean_xmss.tree.cache_storage_nodes(cache) orelse {
        return errors.fail(.invalid_xmss_cache);
    };
    const key = try XmssSecretKey.create(nodes);
    errdefer key.destroy();
    key.expanded.from_cache_bytes(seed, &public_key, cache, key.storage) catch {
        return errors.fail(.invalid_xmss_cache);
    };
    assert(key.expanded.public_key.equal(&public_key));
    slot.* = @ptrCast(key);
}

pub fn xmss_public_key(key_opaque: ?*XmssSecretKey.Opaque, out: ?*Buffer) Error!void {
    const key = try boundary.handle(XmssSecretKey, key_opaque, "secret-key");
    const public_key = key.expanded.public_key.to_bytes();
    assert(std.mem.eql(u8, public_key[0..20], &key.expanded.public_key.public_param));
    try boundary.put_buffer(out, &public_key);
    assert(out.?.len == public_key_bytes);
}

/// The leaf indices the key signs at, both ends included.
/// Upstream: `lpq_xmss_secret_key_leaf_indices`.
pub fn xmss_leaf_indices(
    key_opaque: ?*XmssSecretKey.Opaque,
    first_out: ?*u32,
    last_out: ?*u32,
) Error!void {
    const key = try boundary.handle(XmssSecretKey, key_opaque, "secret-key");
    const msg = "leaf-index output pointers must not be null";
    const first = first_out orelse return boundary.fail(msg, .{});
    const last = last_out orelse return boundary.fail(msg, .{});
    const range = key.expanded.leaf_indices();
    assert(range.valid());
    first.* = range.first;
    last.* = range.last;
}

pub fn xmss_sign(
    key_opaque: ?*XmssSecretKey.Opaque,
    message_data: ?[*]const u8,
    message_length: u64,
    leaf_index: u32,
    out: ?*Buffer,
) Error!void {
    const key = try boundary.handle(XmssSecretKey, key_opaque, "secret-key");
    const message = try boundary.array(message_bytes, message_data, message_length, "message");
    if (!key.expanded.leaf_indices().contains(leaf_index)) {
        return errors.fail(.{ .xmss_leaf_index = leaf_index });
    }
    var signature: lean_xmss.Signature = undefined;
    lean_xmss.sign(&key.expanded, message, leaf_index, &signature);
    assert(signature.leaf_index == leaf_index);
    var encoded: [lean_xmss.signature_bytes]u8 = undefined;
    signature.to_bytes(&encoded);
    assert(std.mem.readInt(u32, encoded[0..4], .big) == leaf_index);
    try boundary.put_buffer(out, &encoded);
}

pub fn xmss_destroy(key_opaque: ?*XmssSecretKey.Opaque) void {
    const key = boundary.handle(XmssSecretKey, key_opaque, "secret-key") catch return;
    assert(key.kind == XmssSecretKey.handle_kind);
    key.destroy();
}

/// Upstream: `lpq_xmss_verify`.
pub fn xmss_verify(
    public_key_data: ?[*]const u8,
    public_key_length: u64,
    message_data: ?[*]const u8,
    message_length: u64,
    signature_data: ?[*]const u8,
    signature_length: u64,
) Error!void {
    const pk_bytes = try boundary.bytes(public_key_data, public_key_length, "public key");
    try errors.check_length(.xmss_public_key, pk_bytes, public_key_bytes);
    const public_key: lean_xmss.PublicKey = .from_bytes(pk_bytes[0..public_key_bytes]);
    const message = try boundary.array(message_bytes, message_data, message_length, "message");
    const sig_bytes = try boundary.bytes(signature_data, signature_length, "signature");
    try errors.check_length(.xmss_signature, sig_bytes, lean_xmss.signature_bytes);
    assert(sig_bytes.len == lean_xmss.signature_bytes);
    var signature: lean_xmss.Signature = undefined;
    signature.from_bytes(sig_bytes[0..lean_xmss.signature_bytes]);
    assert(signature.leaf_index == std.mem.readInt(u32, sig_bytes[0..4], .big));
    if (!lean_xmss.verify(&public_key, message, &signature)) {
        return errors.fail(.{ .xmss_verify = signature.leaf_index });
    }
}

/// Upstream: `SphincsSecretKeyHandle`, over `sphincs::SecretKey`.
pub const SphincsSecretKey = struct {
    pub const Opaque = opaque {};
    pub const handle_kind: boundary.Kind = .sphincs_secret_key;

    kind: boundary.Kind,
    expanded: lean_sphincs.ExpandedSecretKey,

    /// Upstream: `SecretKey::from_seed`.
    fn from_seed(seed: *const [seed_bytes]u8) error{Failed}!*SphincsSecretKey {
        const key = try boundary.create_handle(SphincsSecretKey);
        key.expanded.init(seed);
        assert(std.mem.eql(u8, &key.expanded.key.sk_seed, seed));
        assert(key.kind == handle_kind);
        return key;
    }
};

pub fn sphincs_generate(out: ?*?*SphincsSecretKey.Opaque) Error!void {
    const slot = try boundary.handle_slot(SphincsSecretKey, out, "secret-key");
    const seed = try random_seed();
    const key = try SphincsSecretKey.from_seed(&seed);
    assert(std.mem.eql(u8, &key.expanded.key.sk_seed, &seed));
    assert(key.kind == SphincsSecretKey.handle_kind);
    slot.* = @ptrCast(key);
}

pub fn sphincs_from_seed(
    seed_data: ?[*]const u8,
    seed_length: u64,
    out: ?*?*SphincsSecretKey.Opaque,
) Error!void {
    const slot = try boundary.handle_slot(SphincsSecretKey, out, "secret-key");
    const seed = try boundary.array(seed_bytes, seed_data, seed_length, "seed");
    const key = try SphincsSecretKey.from_seed(seed);
    assert(std.mem.eql(u8, &key.expanded.key.sk_seed, seed));
    assert(seed.len == seed_bytes);
    slot.* = @ptrCast(key);
}

pub fn sphincs_from_bytes(
    data: ?[*]const u8,
    length: u64,
    out: ?*?*SphincsSecretKey.Opaque,
) Error!void {
    const slot = try boundary.handle_slot(SphincsSecretKey, out, "secret-key");
    const bytes = try boundary.bytes(data, length, "secret key");
    try errors.check_length(.sphincs_secret_key, bytes, seed_bytes);
    assert(bytes.len == seed_bytes);
    const key = try SphincsSecretKey.from_seed(bytes[0..seed_bytes]);
    assert(std.mem.eql(u8, &key.expanded.key.sk_seed, bytes));
    slot.* = @ptrCast(key);
}

pub fn sphincs_to_bytes(key_opaque: ?*SphincsSecretKey.Opaque, out: ?*Buffer) Error!void {
    const key = try boundary.handle(SphincsSecretKey, key_opaque, "secret-key");
    try boundary.put_buffer(out, &key.expanded.key.sk_seed);
    assert(out.?.len == seed_bytes);
    assert(out.?.data.?[0] == key.expanded.key.sk_seed[0]);
}

pub fn sphincs_public_key(key_opaque: ?*SphincsSecretKey.Opaque, out: ?*Buffer) Error!void {
    const key = try boundary.handle(SphincsSecretKey, key_opaque, "secret-key");
    const public_key = key.expanded.public_key().to_bytes();
    assert(std.mem.eql(u8, public_key[0..20], &key.expanded.key.pk_seed));
    try boundary.put_buffer(out, &public_key);
    assert(out.?.len == public_key_bytes);
}

pub fn sphincs_sign(
    key_opaque: ?*SphincsSecretKey.Opaque,
    message_data: ?[*]const u8,
    message_length: u64,
    out: ?*Buffer,
) Error!void {
    const key = try boundary.handle(SphincsSecretKey, key_opaque, "secret-key");
    const message = try boundary.array(message_bytes, message_data, message_length, "message");
    const scratch = try boundary.create(lean_sphincs.SignScratch);
    defer boundary.allocator.destroy(scratch);
    var signature: lean_sphincs.Signature = undefined;
    key.expanded.sign(message, scratch, &signature);
    var encoded: [lean_sphincs.signature_bytes]u8 = undefined;
    signature.to_bytes(&encoded);
    assert(std.mem.eql(u8, encoded[0..20], &signature.randomizer));
    try boundary.put_buffer(out, &encoded);
    assert(out.?.len == lean_sphincs.signature_bytes);
}

pub fn sphincs_destroy(key_opaque: ?*SphincsSecretKey.Opaque) void {
    const key = boundary.handle(SphincsSecretKey, key_opaque, "secret-key") catch return;
    assert(key.kind == SphincsSecretKey.handle_kind);
    key.expanded.wipe();
    boundary.destroy_handle(key);
}

/// Upstream: `lpq_sphincs_verify`.
pub fn sphincs_verify(
    public_key_data: ?[*]const u8,
    public_key_length: u64,
    message_data: ?[*]const u8,
    message_length: u64,
    signature_data: ?[*]const u8,
    signature_length: u64,
) Error!void {
    const pk_bytes = try boundary.bytes(public_key_data, public_key_length, "public key");
    try errors.check_length(.sphincs_public_key, pk_bytes, public_key_bytes);
    assert(pk_bytes.len == public_key_bytes);
    const public_key: lean_sphincs.PublicKey = .from_bytes(pk_bytes[0..public_key_bytes]);
    const message = try boundary.array(message_bytes, message_data, message_length, "message");
    const sig_bytes = try boundary.bytes(signature_data, signature_length, "signature");
    try errors.check_length(.sphincs_signature, sig_bytes, lean_sphincs.signature_bytes);
    var signature: lean_sphincs.Signature = undefined;
    assert(sig_bytes.len == lean_sphincs.signature_bytes);
    signature.from_bytes(sig_bytes[0..lean_sphincs.signature_bytes]);
    if (!lean_sphincs.verify(&public_key, message, &signature)) return errors.fail(.sphincs_verify);
}
