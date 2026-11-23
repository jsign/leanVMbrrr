//! The secret keys of leanXMSS and leanSPHINCS behind the C ABI, and verification.
//!
//! A leanXMSS handle owns its expanded key: the seed, the public key, the top tree and the bottom
//! trees it used last, and the scratch space their paths are hashed in. Signing and preparing
//! change the cached trees, so they hold the handle's mutex, as upstream's key holds its own:
//! a key may sign from several threads.
//!
//! A leanSPHINCS handle owns its seed and its public key. Key generation and signing build trees
//! in scratch space taken for the call, so a key signs from several threads at once.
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

comptime {
    assert(lean_xmss.secret_key_bytes == seed_bytes);
    assert(lean_sphincs.secret_key_bytes == seed_bytes);
    assert(lean_xmss.public_key_bytes == 32);
    assert(lean_sphincs.public_key_bytes == 32);
}

/// A fresh seed from the operating system's randomness. Upstream panics when there is none,
/// which its C ABI reports as status 2, and so does this one. Upstream: `random_seed`.
fn random_seed() error{Panicked}![seed_bytes]u8 {
    var seed: [seed_bytes]u8 = undefined;
    boundary.io().randomSecure(&seed) catch return error.Panicked;
    assert(seed.len == seed_bytes);
    return seed;
}

/// Upstream: `XmssSecretKeyHandle`, over `xmss::SecretKey`.
pub const XmssSecretKey = struct {
    pub const Opaque = opaque {};

    pub const handle_kind: boundary.Kind = .xmss_secret_key;

    kind: boundary.Kind,
    /// Held by everything that reads or changes the cached bottom trees.
    mutex: std.Io.Mutex,
    expanded: lean_xmss.ExpandedSecretKey,

    /// A key derived from its seed: its top tree is built. Upstream: `SecretKey::from_seed`.
    fn from_seed(seed: *const [seed_bytes]u8) error{Failed}!*XmssSecretKey {
        const key = try boundary.create_handle(XmssSecretKey);
        key.mutex = .init;
        lean_xmss.key_gen(seed, &key.expanded);
        assert(std.mem.eql(u8, &key.expanded.key_seed, seed));
        assert(key.expanded.bottoms_count == 0);
        return key;
    }

    fn destroy(key: *XmssSecretKey) void {
        assert(key.expanded.bottoms_count <= lean_xmss.bottom_trees_cached_max);
        assert(key.mutex.tryLock());
        boundary.destroy_handle(key);
    }

    /// Hands the key out, or destroys it.
    fn put(key: *XmssSecretKey, out: ?*?*Opaque) error{Failed}!void {
        assert(key.kind == handle_kind);
        errdefer key.destroy();
        try boundary.put_handle(XmssSecretKey, out, key, "secret-key");
        assert(out.?.* == @as(*Opaque, @ptrCast(key)));
    }
};

pub fn xmss_generate(out: ?*?*XmssSecretKey.Opaque) Error!void {
    const seed = try random_seed();
    const key = try XmssSecretKey.from_seed(&seed);
    assert(std.mem.eql(u8, &key.expanded.key_seed, &seed));
    assert(key.expanded.bottoms_count == 0);
    try key.put(out);
}

pub fn xmss_from_bytes(data: ?[*]const u8, length: u64, out: ?*?*XmssSecretKey.Opaque) Error!void {
    const bytes = try boundary.bytes(data, length, "secret key");
    try errors.check_length(.xmss_secret_key, bytes, seed_bytes);
    assert(bytes.len == seed_bytes);
    const key = try XmssSecretKey.from_seed(bytes[0..seed_bytes]);
    assert(std.mem.eql(u8, &key.expanded.key_seed, bytes));
    try key.put(out);
}

pub fn xmss_to_bytes(key_opaque: ?*XmssSecretKey.Opaque, out: ?*Buffer) Error!void {
    const key = try boundary.handle(XmssSecretKey, key_opaque, "secret-key");
    try boundary.put_buffer(out, &key.expanded.key_seed);
    assert(out.?.len == seed_bytes);
    assert(out.?.data.?[0] == key.expanded.key_seed[0]);
}

/// The key's trees, without any secret. Upstream: `cache_to_bytes`.
pub fn xmss_cache_to_bytes(key_opaque: ?*XmssSecretKey.Opaque, out: ?*Buffer) Error!void {
    const key = try boundary.handle(XmssSecretKey, key_opaque, "secret-key");
    var cache: [lean_xmss.cache_bytes_max]u8 = undefined;
    key.mutex.lockUncancelable(boundary.io());
    const bytes = key.expanded.cache_to_bytes(&cache);
    key.mutex.unlock(boundary.io());
    assert(bytes.len >= lean_xmss.tree.cached_tree_bytes);
    assert(bytes.len <= lean_xmss.cache_bytes_max);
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
    const seed = try boundary.bytes32(seed_data, seed_length, "seed");
    const public_key_bytes = try boundary.bytes(public_key_data, public_key_length, "public key");
    try errors.check_length(.xmss_public_key, public_key_bytes, lean_xmss.public_key_bytes);
    const public_key: lean_xmss.PublicKey = .from_bytes(public_key_bytes[0..32]);
    const cache = try boundary.bytes(cache_data, cache_length, "cache");
    const key = try boundary.create_handle(XmssSecretKey);
    key.mutex = .init;
    key.expanded.from_cache_bytes(seed, &public_key, cache) catch {
        key.expanded.bottoms_count = 0;
        key.destroy();
        return errors.fail(.invalid_xmss_cache);
    };
    assert(key.expanded.public_key.equal(&public_key));
    assert(key.expanded.bottoms_count <= lean_xmss.bottom_trees_cached_max);
    try key.put(out);
}

pub fn xmss_public_key(key_opaque: ?*XmssSecretKey.Opaque, out: ?*Buffer) Error!void {
    const key = try boundary.handle(XmssSecretKey, key_opaque, "secret-key");
    const public_key = key.expanded.public_key.to_bytes();
    assert(std.mem.eql(u8, public_key[0..16], &key.expanded.public_key.merkle_root));
    try boundary.put_buffer(out, &public_key);
    assert(out.?.len == lean_xmss.public_key_bytes);
}

/// Builds the bottom tree holding a leaf index, ahead of signing there. Upstream: `prepare`.
pub fn xmss_prepare(key_opaque: ?*XmssSecretKey.Opaque, leaf_index: u32) Error!void {
    const key = try boundary.handle(XmssSecretKey, key_opaque, "secret-key");
    key.mutex.lockUncancelable(boundary.io());
    defer key.mutex.unlock(boundary.io());
    key.expanded.prepare(leaf_index);
    assert(key.expanded.bottoms_count >= 1);
    // The tree just prepared is the most recently used.
    const last = &key.expanded.bottoms[key.expanded.bottoms_count - 1];
    assert(last.tree.place.index == leaf_index >> lean_xmss.layer_height);
}

pub fn xmss_sign(
    key_opaque: ?*XmssSecretKey.Opaque,
    message_data: ?[*]const u8,
    message_length: u64,
    leaf_index: u32,
    out: ?*Buffer,
) Error!void {
    const key = try boundary.handle(XmssSecretKey, key_opaque, "secret-key");
    const message = try boundary.bytes32(message_data, message_length, "message");
    var signature: lean_xmss.Signature = undefined;
    key.mutex.lockUncancelable(boundary.io());
    lean_xmss.sign(&key.expanded, message, leaf_index, &signature);
    key.mutex.unlock(boundary.io());
    assert(signature.leaf_index == leaf_index);
    var encoded: [lean_xmss.signature_bytes]u8 = undefined;
    signature.to_bytes(&encoded);
    assert(std.mem.readInt(u32, encoded[0..4], .little) == leaf_index);
    try boundary.put_buffer(out, &encoded);
}

pub fn xmss_destroy(key_opaque: ?*XmssSecretKey.Opaque) void {
    const key = boundary.handle(XmssSecretKey, key_opaque, "secret-key") catch return;
    assert(key.kind == XmssSecretKey.handle_kind);
    key.destroy();
}

/// Upstream: `PublicKey::verify` behind `lpq_xmss_verify`.
pub fn xmss_verify(
    public_key_data: ?[*]const u8,
    public_key_length: u64,
    message_data: ?[*]const u8,
    message_length: u64,
    signature_data: ?[*]const u8,
    signature_length: u64,
) Error!void {
    const public_key_bytes = try boundary.bytes(public_key_data, public_key_length, "public key");
    try errors.check_length(.xmss_public_key, public_key_bytes, lean_xmss.public_key_bytes);
    const public_key: lean_xmss.PublicKey = .from_bytes(public_key_bytes[0..32]);
    const message = try boundary.bytes32(message_data, message_length, "message");
    const signature_bytes = try boundary.bytes(signature_data, signature_length, "signature");
    try errors.check_length(.xmss_signature, signature_bytes, lean_xmss.signature_bytes);
    assert(signature_bytes.len == lean_xmss.signature_bytes);
    var signature: lean_xmss.Signature = undefined;
    signature.from_bytes(signature_bytes[0..lean_xmss.signature_bytes]);
    assert(signature.leaf_index == std.mem.readInt(u32, signature_bytes[0..4], .little));
    if (!lean_xmss.verify(&public_key, message, &signature)) {
        return errors.fail(.{ .xmss_verify = signature.leaf_index });
    }
}

/// Upstream: `SphincsSecretKeyHandle`, over `sphincs::SecretKey`.
pub const SphincsSecretKey = struct {
    pub const Opaque = opaque {};

    pub const handle_kind: boundary.Kind = .sphincs_secret_key;

    kind: boundary.Kind,
    seed: lean_sphincs.SecretKey,
    /// Kept, because building it again builds the whole top tree.
    public_key: lean_sphincs.PublicKey,

    /// Upstream: `SecretKey::from_seed`.
    fn from_seed(seed: *const [seed_bytes]u8) error{Failed}!*SphincsSecretKey {
        const scratch = try boundary.create(lean_sphincs.Scratch);
        defer boundary.allocator.destroy(scratch);
        const key = try boundary.create_handle(SphincsSecretKey);
        key.seed = seed.*;
        key.public_key = lean_sphincs.key_gen(seed, scratch);
        assert(std.mem.eql(u8, &key.seed, seed));
        assert(key.kind == handle_kind);
        return key;
    }

    /// Hands the key out, or destroys it.
    fn put(key: *SphincsSecretKey, out: ?*?*Opaque) error{Failed}!void {
        assert(key.kind == handle_kind);
        errdefer boundary.destroy_handle(key);
        try boundary.put_handle(SphincsSecretKey, out, key, "secret-key");
        assert(out.?.* == @as(*Opaque, @ptrCast(key)));
    }
};

pub fn sphincs_generate(out: ?*?*SphincsSecretKey.Opaque) Error!void {
    const seed = try random_seed();
    const key = try SphincsSecretKey.from_seed(&seed);
    assert(std.mem.eql(u8, &key.seed, &seed));
    assert(key.kind == SphincsSecretKey.handle_kind);
    try key.put(out);
}

pub fn sphincs_from_seed(
    seed_data: ?[*]const u8,
    seed_length: u64,
    out: ?*?*SphincsSecretKey.Opaque,
) Error!void {
    const seed = try boundary.bytes32(seed_data, seed_length, "seed");
    const key = try SphincsSecretKey.from_seed(seed);
    assert(std.mem.eql(u8, &key.seed, seed));
    assert(seed.len == seed_bytes);
    try key.put(out);
}

pub fn sphincs_from_bytes(
    data: ?[*]const u8,
    length: u64,
    out: ?*?*SphincsSecretKey.Opaque,
) Error!void {
    const bytes = try boundary.bytes(data, length, "secret key");
    try errors.check_length(.sphincs_secret_key, bytes, seed_bytes);
    assert(bytes.len == seed_bytes);
    const key = try SphincsSecretKey.from_seed(bytes[0..seed_bytes]);
    assert(std.mem.eql(u8, &key.seed, bytes));
    try key.put(out);
}

pub fn sphincs_to_bytes(key_opaque: ?*SphincsSecretKey.Opaque, out: ?*Buffer) Error!void {
    const key = try boundary.handle(SphincsSecretKey, key_opaque, "secret-key");
    try boundary.put_buffer(out, &key.seed);
    assert(out.?.len == seed_bytes);
    assert(out.?.data.?[0] == key.seed[0]);
}

pub fn sphincs_public_key(key_opaque: ?*SphincsSecretKey.Opaque, out: ?*Buffer) Error!void {
    const key = try boundary.handle(SphincsSecretKey, key_opaque, "secret-key");
    const public_key = key.public_key.to_bytes();
    assert(std.mem.eql(u8, public_key[0..16], &key.public_key.pk_seed));
    try boundary.put_buffer(out, &public_key);
    assert(out.?.len == lean_sphincs.public_key_bytes);
}

pub fn sphincs_sign(
    key_opaque: ?*SphincsSecretKey.Opaque,
    message_data: ?[*]const u8,
    message_length: u64,
    out: ?*Buffer,
) Error!void {
    const key = try boundary.handle(SphincsSecretKey, key_opaque, "secret-key");
    const message = try boundary.bytes32(message_data, message_length, "message");
    const scratch = try boundary.create(lean_sphincs.Scratch);
    defer boundary.allocator.destroy(scratch);
    var signature: lean_sphincs.Signature = undefined;
    // Signing checks its own signature against the public key it builds.
    lean_sphincs.sign(.{ .secret_key = &key.seed, .message = message }, scratch, &signature);
    var encoded: [lean_sphincs.signature_bytes]u8 = undefined;
    signature.to_bytes(&encoded);
    assert(std.mem.eql(u8, encoded[0..16], &signature.randomizer));
    try boundary.put_buffer(out, &encoded);
    assert(out.?.len == lean_sphincs.signature_bytes);
}

pub fn sphincs_destroy(key_opaque: ?*SphincsSecretKey.Opaque) void {
    const key = boundary.handle(SphincsSecretKey, key_opaque, "secret-key") catch return;
    assert(key.seed.len == seed_bytes);
    assert(key.kind == SphincsSecretKey.handle_kind);
    boundary.destroy_handle(key);
}

/// Upstream: `PublicKey::verify` behind `lpq_sphincs_verify`.
pub fn sphincs_verify(
    public_key_data: ?[*]const u8,
    public_key_length: u64,
    message_data: ?[*]const u8,
    message_length: u64,
    signature_data: ?[*]const u8,
    signature_length: u64,
) Error!void {
    const public_key_bytes = try boundary.bytes(public_key_data, public_key_length, "public key");
    try errors.check_length(.sphincs_public_key, public_key_bytes, lean_sphincs.public_key_bytes);
    assert(public_key_bytes.len == lean_sphincs.public_key_bytes);
    const public_key: lean_sphincs.PublicKey = .from_bytes(public_key_bytes[0..32]);
    const message = try boundary.bytes32(message_data, message_length, "message");
    const signature_bytes = try boundary.bytes(signature_data, signature_length, "signature");
    try errors.check_length(.sphincs_signature, signature_bytes, lean_sphincs.signature_bytes);
    var signature: lean_sphincs.Signature = undefined;
    assert(signature_bytes.len == lean_sphincs.signature_bytes);
    signature.from_bytes(signature_bytes[0..lean_sphincs.signature_bytes]);
    if (!lean_sphincs.verify(&public_key, message, &signature)) return errors.fail(.sphincs_verify);
}
