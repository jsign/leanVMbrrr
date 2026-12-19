//! The VRF tree behind the C ABI. A handle owns its key and the storage of its cached layer,
//! about `sqrt(R)` nodes for a range of `R` slots. A key does not change once built, so it serves
//! proofs to several threads at once.
//!
//! Upstream: `bindings/rust/src/vrf.rs`, and its functions in `bindings/native/src/lib.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const schemes = @import("../schemes/schemes.zig");
const boundary = @import("boundary.zig");
const errors = @import("errors.zig");
const assert = stdx.assert;
const lean_vrf = schemes.lean_vrf;
const Buffer = boundary.Buffer;
const VrfValue = lean_vrf.VrfValue;
const Error = boundary.Error;

/// Upstream: `VALUE_LEN`.
pub const value_bytes = lean_vrf.vrf_value_bytes;
/// Upstream: `PROOF_LEN`.
pub const proof_bytes = lean_vrf.proof_bytes;

comptime {
    assert(value_bytes == 40);
    assert(proof_bytes == value_bytes * (lean_vrf.vrf_tree_depth + 1));
    assert(@sizeOf(VrfValue) == value_bytes);
}

/// Upstream: `VrfKeyHandle`, over `vrf::Key`.
pub const VrfKey = struct {
    pub const Opaque = opaque {};
    pub const handle_kind: boundary.Kind = .vrf_key;

    kind: boundary.Kind,
    key: lean_vrf.VrfKey,
    /// The cached layer the key points into.
    storage: []VrfValue,

    fn create(storage_nodes: u64) error{Failed}!*VrfKey {
        assert(storage_nodes <= lean_vrf.cache_nodes_max);
        const key = try boundary.create_handle(VrfKey);
        errdefer boundary.destroy_handle(key);
        key.storage = boundary.allocator.alloc(VrfValue, @intCast(storage_nodes)) catch {
            return boundary.out_of_memory(storage_nodes * @sizeOf(VrfValue));
        };
        assert(key.storage.len == storage_nodes);
        return key;
    }

    fn destroy(key: *VrfKey) void {
        assert(key.storage.len <= lean_vrf.cache_nodes_max);
        boundary.allocator.free(key.storage);
        boundary.destroy_handle(key);
    }
};

/// Builds the specification's key over the whole tree (`0..=2^32 - 1`). Upstream: `Key::new`.
pub fn key_from_seed(
    seed_data: ?[*]const u8,
    seed_length: u64,
    out: ?*?*VrfKey.Opaque,
) Error!void {
    const slot = try boundary.handle_slot(VrfKey, out, "VRF key");
    const seed = try boundary.array(lean_vrf.seed_bytes, seed_data, seed_length, "seed");
    const nodes = lean_vrf.cache_nodes(lean_vrf.SlotRange.all).?;
    const key = try VrfKey.create(nodes);
    key.key.init_full(seed, key.storage);
    assert(key.key.cache.len == nodes);
    assert(key.key.slots.last == std.math.maxInt(u32));
    slot.* = @ptrCast(key);
}

/// Builds a pruned key over `first..=last`. Upstream: `Key::pruned`.
pub fn key_from_seed_pruned(
    seed_data: ?[*]const u8,
    seed_length: u64,
    first: u32,
    last: u32,
    out: ?*?*VrfKey.Opaque,
) Error!void {
    const slot = try boundary.handle_slot(VrfKey, out, "VRF key");
    const seed = try boundary.array(lean_vrf.seed_bytes, seed_data, seed_length, "seed");
    const slots: lean_vrf.SlotRange = .{ .first = first, .last = last };
    const nodes = lean_vrf.cache_nodes(slots) orelse {
        return errors.fail(.{ .invalid_vrf_range = .{ .first = first, .last = last } });
    };
    const key = try VrfKey.create(nodes);
    key.key.init(seed, slots, key.storage) catch unreachable;
    assert(key.key.cache.len == nodes);
    slot.* = @ptrCast(key);
}

/// Rebuilds a key from its seed, its root and a cache, without hashing the range.
/// Upstream: `Key::from_cache_bytes`.
pub fn key_from_cache_bytes(
    seed_data: ?[*]const u8,
    seed_length: u64,
    root_data: ?[*]const u8,
    root_length: u64,
    cache_data: ?[*]const u8,
    cache_length: u64,
    out: ?*?*VrfKey.Opaque,
) Error!void {
    const slot = try boundary.handle_slot(VrfKey, out, "VRF key");
    const seed = try boundary.array(lean_vrf.seed_bytes, seed_data, seed_length, "seed");
    const root = try boundary.array(value_bytes, root_data, root_length, "root");
    const cache = try boundary.bytes(cache_data, cache_length, "cache");
    const nodes = @min(lean_vrf.cache_nodes_max, cache.len / @sizeOf(VrfValue));
    const key = try VrfKey.create(nodes);
    errdefer key.destroy();
    key.key.from_cache_bytes(seed, root, cache, key.storage) catch {
        return errors.fail(.invalid_vrf_cache);
    };
    assert(std.mem.eql(u8, &key.key.root, root));
    slot.* = @ptrCast(key);
}

/// The cache: the range, then the cached layer. Upstream: `Key::cache_to_bytes`.
pub fn key_cache_to_bytes(key_opaque: ?*VrfKey.Opaque, out: ?*Buffer) Error!void {
    const key = try boundary.handle(VrfKey, key_opaque, "VRF key");
    const bytes_count = key.key.cache_bytes();
    const cache = boundary.allocator.alloc(u8, bytes_count) catch {
        return boundary.out_of_memory(bytes_count);
    };
    defer boundary.allocator.free(cache);
    const written = key.key.cache_to_bytes(cache);
    assert(written.len == bytes_count);
    try boundary.put_buffer(out, written);
}

pub fn key_root(key_opaque: ?*VrfKey.Opaque, out: ?*Buffer) Error!void {
    const key = try boundary.handle(VrfKey, key_opaque, "VRF key");
    try boundary.put_buffer(out, &key.key.root);
    assert(out.?.len == value_bytes);
}

/// Upstream: `Key::proof`.
pub fn key_proof(key_opaque: ?*VrfKey.Opaque, slot: u32, out: ?*Buffer) Error!void {
    const key = try boundary.handle(VrfKey, key_opaque, "VRF key");
    var proof: lean_vrf.VrfProof = undefined;
    key.key.proof(slot, &proof) catch return errors.fail(.{ .vrf_slot = slot });
    assert(key.key.slots.contains(slot));
    try boundary.put_buffer(out, lean_vrf.proof_to_bytes(&proof));
    assert(out.?.len == proof_bytes);
}

pub fn key_destroy(key_opaque: ?*VrfKey.Opaque) void {
    const key = boundary.handle(VrfKey, key_opaque, "VRF key") catch return;
    assert(key.key.cache.len <= key.storage.len);
    key.destroy();
}

/// Upstream: `vrf::verify` behind `lpq_vrf_verify`.
pub fn verify(
    root_data: ?[*]const u8,
    root_length: u64,
    slot: u64,
    proof_data: ?[*]const u8,
    proof_length: u64,
) Error!void {
    const root = try boundary.array(value_bytes, root_data, root_length, "root");
    const proof = try boundary.bytes(proof_data, proof_length, "proof");
    if (proof.len != proof_bytes) {
        return boundary.fail("proof must be exactly {d} bytes, got {d}", .{
            proof_bytes, proof_length,
        });
    }
    assert(proof.len == proof_bytes);
    const nodes = lean_vrf.proof_from_bytes(proof[0..proof_bytes]);
    if (!lean_vrf.verify_vrf_proof(root, slot, nodes)) return errors.fail(.{ .vrf_verify = slot });
}
