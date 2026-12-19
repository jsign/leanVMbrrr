//! Aggregation behind the C ABI: proves child aggregates and raw signatures in-process,
//! verifies serialized aggregate proofs against expected claims, and manages opaque `Aggregate`
//! handles.
//!
//! An aggregate handle owns one allocation: its claims' encoding, then its proof. It does not
//! change once made, so several threads read it at once.
//!
//! Upstream: `bindings/rust/src/aggregate.rs` (`Aggregate`), and its functions in
//! `bindings/native/src/lib.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const schemes = @import("../schemes/schemes.zig");
const aggregation = @import("../aggregation/aggregation.zig");
const boundary = @import("boundary.zig");
const errors = @import("errors.zig");
const runtime = @import("runtime.zig");
const assert = stdx.assert;
const claims_module = schemes.claims;
const lean_xmss = schemes.lean_xmss;
const lean_sphincs = schemes.lean_sphincs;
const AggregateClaims = claims_module.AggregateClaims;
const Buffer = boundary.Buffer;
const Error = boundary.Error;

/// The most children one aggregation recurses over. Upstream: `MAX_CHILDREN`.
pub const max_children = aggregation.max_recursions;

/// A raw leanXMSS signature record as passed across the C ABI.
pub const RawXmssRecord = extern struct {
    public_key: [lean_xmss.public_key_bytes]u8,
    message: [lean_xmss.message_bytes]u8,
    signature: [lean_xmss.signature_bytes]u8,
};

/// A raw leanSPHINCS signature record as passed across the C ABI.
pub const RawSphincsRecord = extern struct {
    public_key: [lean_sphincs.public_key_bytes]u8,
    message: [lean_sphincs.message_bytes]u8,
    signature: [lean_sphincs.signature_bytes]u8,
};

/// Upstream: `XMSS_RECORD_LEN`.
pub const xmss_record_bytes = @sizeOf(RawXmssRecord);
/// Upstream: `SPHINCS_RECORD_LEN`.
pub const sphincs_record_bytes = @sizeOf(RawSphincsRecord);
/// Upstream: `CLAIM_RECORD_LEN`.
pub const claim_record_bytes = claims_module.claim_bytes;

comptime {
    assert(max_children == 16);
    assert(claim_record_bytes == 80);
    assert(@alignOf(RawXmssRecord) == 1);
    assert(@alignOf(RawSphincsRecord) == 1);
    assert(xmss_record_bytes == 2344);
    assert(sphincs_record_bytes == 6852);
}

/// A verified recursive proof that each listed public key signed its message.
/// Upstream: `AggregateHandle`, over `Aggregate`.
pub const Aggregate = struct {
    pub const Opaque = opaque {};
    pub const handle_kind: boundary.Kind = .aggregate;

    kind: boundary.Kind,
    /// The claims' encoding, then the proof.
    storage: []u8,
    claims_bytes: u64,

    /// An aggregate of copies of `claims` and `proof`.
    pub fn create(
        source_claims: *const AggregateClaims,
        source_proof: []const u8,
    ) error{Failed}!*Aggregate {
        const claims_bytes = source_claims.encoded_bytes();
        const total = claims_bytes + source_proof.len;
        const held = try boundary.create_handle(Aggregate);
        errdefer boundary.destroy_handle(held);
        held.storage = boundary.allocator.alloc(u8, @intCast(total)) catch {
            return boundary.out_of_memory(total);
        };
        held.claims_bytes = claims_bytes;
        const written = source_claims.to_bytes(held.storage);
        assert(written.len == claims_bytes);
        @memcpy(held.storage[@intCast(claims_bytes)..], source_proof);
        assert(held.claims_view().equal(source_claims));
        return held;
    }

    pub fn destroy(held: *Aggregate) void {
        assert(held.kind == handle_kind);
        assert(held.claims_bytes <= held.storage.len);
        assert(held.claims_bytes >= 2 * 8 + 1);
        boundary.allocator.free(held.storage);
        boundary.destroy_handle(held);
    }

    /// The claims, views into the aggregate.
    pub fn claims_view(held: *const Aggregate) AggregateClaims {
        assert(held.kind == handle_kind);
        const bytes = held.storage[0..@intCast(held.claims_bytes)];
        const result = AggregateClaims.from_bytes(bytes).?;
        assert(result.encoded_bytes() == held.claims_bytes);
        return result;
    }

    pub fn proof_bytes(held: *const Aggregate) []const u8 {
        assert(held.claims_bytes <= held.storage.len);
        assert(held.kind == handle_kind);
        return held.storage[@intCast(held.claims_bytes)..];
    }
};

const ParsedInputs = struct {
    children: []align(1) const ?*Aggregate.Opaque,
    xmss: []const RawXmssRecord,
    sphincs: []const RawSphincsRecord,
};

const ClaimSlices = struct {
    xmss: []const u8,
    sphincs: []const u8,
};

const SortedClaims = struct {
    claims: AggregateClaims,
    buffer: []u8,
};

fn parse_inputs(
    children_data: ?[*]align(1) const ?*Aggregate.Opaque,
    children_count: u64,
    xmss_data: ?[*]const u8,
    xmss_count: u64,
    sphincs_data: ?[*]const u8,
    sphincs_count: u64,
) error{Failed}!ParsedInputs {
    var children: []align(1) const ?*Aggregate.Opaque = &.{};
    if (children_count != 0) {
        const pointer = children_data orelse {
            return boundary.fail("children must not be null when the count is non-zero", .{});
        };
        if (children_count > max_children) {
            return errors.fail(.{ .too_many_children = .{
                .count = children_count,
                .max = max_children,
            } });
        }
        children = pointer[0..@intCast(children_count)];
        for (children) |child| _ = try boundary.handle(Aggregate, child, "aggregate");
    }
    const xmss_bytes = try boundary.records(
        xmss_data,
        xmss_count,
        xmss_record_bytes,
        "leanXMSS records",
    );
    const sphincs_bytes = try boundary.records(
        sphincs_data,
        sphincs_count,
        sphincs_record_bytes,
        "leanSPHINCS records",
    );
    assert(xmss_bytes.len == xmss_count * xmss_record_bytes);
    assert(sphincs_bytes.len == sphincs_count * sphincs_record_bytes);
    return .{
        .children = children,
        .xmss = std.mem.bytesAsSlice(RawXmssRecord, xmss_bytes),
        .sphincs = std.mem.bytesAsSlice(RawSphincsRecord, sphincs_bytes),
    };
}

fn parse_claim_lists(
    xmss_data: ?[*]const u8,
    xmss_count: u64,
    sphincs_data: ?[*]const u8,
    sphincs_count: u64,
) error{Failed}!ClaimSlices {
    const xmss = try boundary.records(xmss_data, xmss_count, claim_record_bytes, "leanXMSS claims");
    const sphincs = try boundary.records(
        sphincs_data,
        sphincs_count,
        claim_record_bytes,
        "leanSPHINCS claims",
    );
    assert(xmss.len == xmss_count * claim_record_bytes);
    assert(sphincs.len == sphincs_count * claim_record_bytes);
    return .{ .xmss = xmss, .sphincs = sphincs };
}

fn sort_claim_lists(xmss_bytes: []const u8, sphincs_bytes: []const u8) error{Failed}!SortedClaims {
    assert(xmss_bytes.len % claim_record_bytes == 0);
    assert(sphincs_bytes.len % claim_record_bytes == 0);
    const total = xmss_bytes.len + sphincs_bytes.len;
    const buffer = boundary.allocator.alloc(u8, total) catch {
        return boundary.out_of_memory(total);
    };
    @memcpy(buffer[0..xmss_bytes.len], xmss_bytes);
    @memcpy(buffer[xmss_bytes.len..], sphincs_bytes);
    return .{
        .buffer = buffer,
        .claims = .{
            .lean_xmss = sorted_claims(claims_module.LeanXmssClaim, buffer[0..xmss_bytes.len]),
            .lean_sphincs = sorted_claims(claims_module.LeanSphincsClaim, buffer[xmss_bytes.len..]),
            .da_commitment = null,
        },
    };
}

/// Proves raw signatures and child aggregates together as one aggregate.
/// Upstream: `lpq_aggregate_create`.
pub fn aggregate_create(
    children_data: ?[*]align(1) const ?*Aggregate.Opaque,
    children_count: u64,
    xmss_data: ?[*]const u8,
    xmss_count: u64,
    sphincs_data: ?[*]const u8,
    sphincs_count: u64,
    out: ?*?*Aggregate.Opaque,
) Error!void {
    const slot = try boundary.handle_slot(Aggregate, out, "aggregate");
    const parsed = try parse_inputs(
        children_data,
        children_count,
        xmss_data,
        xmss_count,
        sphincs_data,
        sphincs_count,
    );
    const held = try prove_inputs(&parsed, null);
    assert(held.kind == Aggregate.handle_kind);
    slot.* = @ptrCast(held);
}

/// `aggregate_create`, but the result proves exactly `xmss_claims` and `sphincs_claims`.
/// Upstream: `lpq_aggregate_create_only`.
pub fn aggregate_create_only(
    children_data: ?[*]align(1) const ?*Aggregate.Opaque,
    children_count: u64,
    xmss_data: ?[*]const u8,
    xmss_count: u64,
    sphincs_data: ?[*]const u8,
    sphincs_count: u64,
    xmss_claims_data: ?[*]const u8,
    xmss_claims_count: u64,
    sphincs_claims_data: ?[*]const u8,
    sphincs_claims_count: u64,
    out: ?*?*Aggregate.Opaque,
) Error!void {
    const slot = try boundary.handle_slot(Aggregate, out, "aggregate");
    const parsed = try parse_inputs(
        children_data,
        children_count,
        xmss_data,
        xmss_count,
        sphincs_data,
        sphincs_count,
    );
    const claim_slices = try parse_claim_lists(
        xmss_claims_data,
        xmss_claims_count,
        sphincs_claims_data,
        sphincs_claims_count,
    );
    const only = try sort_claim_lists(claim_slices.xmss, claim_slices.sphincs);
    defer boundary.allocator.free(only.buffer);
    const held = try prove_inputs(&parsed, &only.claims);
    assert(held.kind == Aggregate.handle_kind);
    slot.* = @ptrCast(held);
}

fn prove_inputs(
    parsed: *const ParsedInputs,
    only: ?*const AggregateClaims,
) error{Failed}!*Aggregate {
    if (parsed.children.len > max_children) {
        return errors.fail(.{ .too_many_children = .{
            .count = parsed.children.len,
            .max = max_children,
        } });
    }
    try runtime.check_not_forked();
    try verify_inputs(parsed.xmss, parsed.sphincs);

    const raw_xmss = boundary.allocator.alloc(aggregation.RawLeanXmss, parsed.xmss.len) catch {
        return boundary.out_of_memory(parsed.xmss.len * @sizeOf(aggregation.RawLeanXmss));
    };
    defer boundary.allocator.free(raw_xmss);
    const raw_sphincs = boundary.allocator.alloc(
        aggregation.RawLeanSphincs,
        parsed.sphincs.len,
    ) catch {
        return boundary.out_of_memory(parsed.sphincs.len * @sizeOf(aggregation.RawLeanSphincs));
    };
    defer boundary.allocator.free(raw_sphincs);
    decode_raw_inputs(parsed.xmss, raw_xmss, parsed.sphincs, raw_sphincs);

    var child_claims: [max_children]AggregateClaims = undefined;
    var child_proofs: [max_children][]const u8 = undefined;
    for (parsed.children, 0..) |opaque_child, index| {
        const child = boundary.handle(Aggregate, opaque_child, "aggregate") catch unreachable;
        child_claims[index] = child.claims_view();
        child_proofs[index] = child.proof_bytes();
    }
    const output: aggregation.OutputClaims = if (only) |claims| .{ .only = claims } else .all;
    const children: runtime.Children = .{
        .claims = child_claims[0..parsed.children.len],
        .proofs = child_proofs[0..parsed.children.len],
    };
    return runtime.prove_aggregate(&children, raw_xmss, raw_sphincs, output);
}

fn decode_raw_inputs(
    xmss_records: []const RawXmssRecord,
    raw_xmss: []aggregation.RawLeanXmss,
    sphincs_records: []const RawSphincsRecord,
    raw_sphincs: []aggregation.RawLeanSphincs,
) void {
    assert(xmss_records.len == raw_xmss.len);
    assert(sphincs_records.len == raw_sphincs.len);
    for (raw_xmss, xmss_records) |*raw, *record| {
        raw.public_key = .from_bytes(&record.public_key);
        raw.message = record.message;
        raw.signature.from_bytes(&record.signature);
    }
    for (raw_sphincs, sphincs_records) |*raw, *record| {
        raw.public_key = .from_bytes(&record.public_key);
        raw.message = record.message;
        raw.signature.from_bytes(&record.signature);
    }
}

/// Checks each raw signature, as an invalid one would otherwise surface as a failed proof.
/// Upstream: `prove`'s verification loops.
fn verify_inputs(
    xmss: []const RawXmssRecord,
    sphincs: []const RawSphincsRecord,
) error{Failed}!void {
    for (xmss, 0..) |*record, index| {
        const public_key: lean_xmss.PublicKey = .from_bytes(&record.public_key);
        var signature: lean_xmss.Signature = undefined;
        signature.from_bytes(&record.signature);
        if (!lean_xmss.verify(&public_key, &record.message, &signature)) {
            return errors.fail(.{ .invalid_xmss_input = .{
                .index = index,
                .leaf_index = signature.leaf_index,
            } });
        }
    }
    for (sphincs, 0..) |*record, index| {
        const public_key: lean_sphincs.PublicKey = .from_bytes(&record.public_key);
        var signature: lean_sphincs.Signature = undefined;
        signature.from_bytes(&record.signature);
        if (!lean_sphincs.verify(&public_key, &record.message, &signature)) {
            return errors.fail(.{ .invalid_sphincs_input = index });
        }
    }
    assert(xmss.len + sphincs.len >= xmss.len);
}

/// Verifies that a proof proves exactly these claims, and returns it as an aggregate.
/// Upstream: `lpq_aggregate_from_bytes`, over `Aggregate::from_bytes`.
pub fn aggregate_from_bytes(
    data: ?[*]const u8,
    length: u64,
    xmss_data: ?[*]const u8,
    xmss_count: u64,
    sphincs_data: ?[*]const u8,
    sphincs_count: u64,
    out: ?*?*Aggregate.Opaque,
) Error!void {
    const slot = try boundary.handle_slot(Aggregate, out, "aggregate");
    const claim_slices = try parse_claim_lists(xmss_data, xmss_count, sphincs_data, sphincs_count);
    const proof = try boundary.bytes(data, length, "aggregate");
    const sorted = try sort_claim_lists(claim_slices.xmss, claim_slices.sphincs);
    defer boundary.allocator.free(sorted.buffer);
    assert(sorted.claims.lean_xmss.len <= xmss_count);
    assert(sorted.claims.lean_sphincs.len <= sphincs_count);
    try runtime.verify_proof(&sorted.claims, proof);
    const held = try Aggregate.create(&sorted.claims, proof);
    slot.* = @ptrCast(held);
}

/// Claims strictly sorted, the order a proof's statement lists them in, each once.
/// Upstream: `sorted_claims`.
pub fn sorted_claims(comptime Claim: type, bytes: []u8) []const Claim {
    comptime assert(@sizeOf(Claim) == claim_record_bytes);
    assert(bytes.len % claim_record_bytes == 0);
    const records = std.mem.bytesAsSlice([claim_record_bytes]u8, bytes);
    std.mem.sortUnstable([claim_record_bytes]u8, records, {}, record_less_than);
    var unique: u64 = 0;
    for (0..records.len) |index| {
        if (unique > 0 and std.mem.eql(u8, &records[@intCast(unique - 1)], &records[index])) {
            continue;
        }
        records[@intCast(unique)] = records[index];
        unique += 1;
    }
    assert(unique <= records.len);
    return std.mem.bytesAsSlice(Claim, bytes[0..@intCast(unique * claim_record_bytes)]);
}

fn record_less_than(_: void, a: [claim_record_bytes]u8, b: [claim_record_bytes]u8) bool {
    return std.mem.order(u8, &a, &b) == .lt;
}

/// The proof alone, without its claims. Upstream: `Aggregate::to_bytes`.
pub fn aggregate_to_bytes(aggregate_opaque: ?*Aggregate.Opaque, out: ?*Buffer) Error!void {
    const held = try boundary.handle(Aggregate, aggregate_opaque, "aggregate");
    try boundary.put_buffer(out, held.proof_bytes());
    assert(out.?.len == held.proof_bytes().len);
}

/// The leanXMSS claims, strictly sorted, as 80-byte records. Upstream: `Aggregate::xmss_claims`.
pub fn aggregate_xmss_claims(aggregate_opaque: ?*Aggregate.Opaque, out: ?*Buffer) Error!void {
    const held = try boundary.handle(Aggregate, aggregate_opaque, "aggregate");
    try boundary.put_buffer(out, std.mem.sliceAsBytes(held.claims_view().lean_xmss));
    assert(out.?.len % claim_record_bytes == 0);
}

/// Upstream: `Aggregate::sphincs_claims`.
pub fn aggregate_sphincs_claims(aggregate_opaque: ?*Aggregate.Opaque, out: ?*Buffer) Error!void {
    const held = try boundary.handle(Aggregate, aggregate_opaque, "aggregate");
    try boundary.put_buffer(out, std.mem.sliceAsBytes(held.claims_view().lean_sphincs));
    assert(out.?.len % claim_record_bytes == 0);
}

pub fn aggregate_destroy(aggregate_opaque: ?*Aggregate.Opaque) void {
    const held = boundary.handle(Aggregate, aggregate_opaque, "aggregate") catch return;
    assert(held.claims_bytes <= held.storage.len);
    held.destroy();
}
