//! Aggregation behind the C ABI: a connection to a sidecar, which proves and verifies aggregates,
//! and the aggregates themselves.
//!
//! A sidecar handle owns the absolute socket path, the prover the sidecar named, the client's
//! storage (`client.storage_bytes`, taken once, on the first connection) and, for one that
//! `lpq_sidecar_start` launched, the process. Calls run one at a time under the connection's
//! mutex. After the sidecar stops or the connection breaks, the next call connects again; so does
//! the first call in a forked child, which never shares its parent's connection.
//!
//! An aggregate handle owns one allocation: its claims' encoding, then its proof. It does not
//! change once made, so several threads read it at once.
//!
//! Upstream: `bindings/rust/src/aggregate.rs` (`Sidecar`, `Aggregate`), and their functions in
//! `bindings/native/src/lib.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const schemes = @import("../schemes/schemes.zig");
const sidecar = @import("../sidecar/sidecar.zig");
const boundary = @import("boundary.zig");
const errors = @import("errors.zig");
const launch = @import("launch.zig");
const assert = stdx.assert;
const linux = std.os.linux;
const claims_module = schemes.claims;
const lean_xmss = schemes.lean_xmss;
const lean_sphincs = schemes.lean_sphincs;
const wire = sidecar.wire;
const AggregateClaims = claims_module.AggregateClaims;
const Buffer = boundary.Buffer;
const Client = sidecar.Client;
const Error = boundary.Error;
const Failure = sidecar.Failure;

/// The most children one aggregation recurses over. Upstream: `MAX_CHILDREN`.
pub const max_children = 16;
/// The exponent of the proof's code rate, `rho = 2^-2 = 1/4`. Upstream: `LOG_INV_RATE`.
pub const log_inv_rate = 2;

comptime {
    assert(max_children == sidecar.wire_server.recursions_max);
    assert(claims_module.claim_bytes == 64);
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

    /// Hands the aggregate out, or destroys it.
    fn put(held: *Aggregate, out: ?*?*Opaque) error{Failed}!void {
        assert(held.kind == handle_kind);
        errdefer held.destroy();
        try boundary.put_handle(Aggregate, out, held, "aggregate");
        assert(out.?.* == @as(*Opaque, @ptrCast(held)));
    }
};

/// A connection to a leanVM sidecar. Upstream: `SidecarHandle`, over `Sidecar`.
pub const Sidecar = struct {
    pub const Opaque = opaque {};
    pub const handle_kind: boundary.Kind = .sidecar;

    kind: boundary.Kind,
    /// The absolute socket path.
    socket: []u8,
    /// The prover the sidecar runs, as it said on connecting.
    prover: []u8,
    /// The client's storage.
    storage: []u8,

    connection_mutex: std.Io.Mutex,
    /// The current connection.
    client: ?Client,
    /// The process that opened the connection: a forked child must not share it.
    connection_pid: i32,

    process_mutex: std.Io.Mutex,
    /// The sidecar `launch` started, stopped by `close`.
    process: ?launch.Process,
    closed: std.atomic.Value(bool),

    /// A handle for the sidecar on `socket`, with no connection yet. It owns `socket` from here
    /// on, even when it fails.
    pub fn create(socket: []u8) error{Failed}!*Sidecar {
        assert(socket.len > 0);
        assert(socket[0] == '/');
        errdefer boundary.allocator.free(socket);
        const handle = try boundary.create_handle(Sidecar);
        errdefer boundary.destroy_handle(handle);
        const storage_bytes = sidecar.client.storage_bytes;
        handle.* = .{
            .kind = Sidecar.handle_kind,
            .socket = socket,
            .prover = &.{},
            .storage = boundary.allocator.alloc(u8, storage_bytes) catch {
                return boundary.out_of_memory(storage_bytes);
            },
            .connection_mutex = .init,
            .client = null,
            .connection_pid = linux.getpid(),
            .process_mutex = .init,
            .process = null,
            .closed = .init(false),
        };
        return handle;
    }

    /// Closes, then frees the handle, the socket path included. Upstream: `Drop for Sidecar`.
    pub fn destroy(handle: *Sidecar) void {
        handle.close();
        assert(handle.client == null);
        assert(handle.process == null);
        boundary.allocator.free(handle.socket);
        boundary.allocator.free(handle.prover);
        // Freed without writing over it first: most of it was never touched, nor mapped.
        boundary.allocator.rawFree(handle.storage, .of(u8), @returnAddress());
        boundary.destroy_handle(handle);
    }

    /// Takes a client and the prover its hello names.
    pub fn connected(handle: *Sidecar, connection: *const Client.Connected) error{Failed}!void {
        assert(handle.client == null);
        assert(handle.prover.len == 0);
        const hello_prover = connection.hello.prover;
        handle.prover = boundary.allocator.dupe(u8, hello_prover) catch {
            return boundary.out_of_memory(hello_prover.len);
        };
        handle.client = connection.client;
        assert(handle.prover.len == hello_prover.len);
    }

    /// Stops the sidecar `lpq_sidecar_start` launched, which fails a call in progress, then
    /// closes the connection, waiting for a call in progress on a sidecar this handle did not
    /// launch. Later calls fail. Closing twice does nothing. Upstream: `Sidecar::close`.
    pub fn close(handle: *Sidecar) void {
        handle.closed.store(true, .release);
        handle.process_mutex.lockUncancelable(boundary.io());
        if (handle.process) |*process| {
            if (process.owner == linux.getpid()) process.stop();
            process.release();
            handle.process = null;
        }
        handle.process_mutex.unlock(boundary.io());

        handle.connection_mutex.lockUncancelable(boundary.io());
        if (handle.client) |*client| client.close();
        handle.client = null;
        handle.connection_mutex.unlock(boundary.io());
        assert(handle.closed.load(.acquire));
        assert(handle.process == null);
    }

    /// Runs one request, connecting first if the connection broke, or was opened by another
    /// process (this one was forked from it). Upstream: `Sidecar::call`.
    fn call(handle: *Sidecar, request: Request) error{Failed}!Reply {
        assert(handle.storage.len == sidecar.client.storage_bytes);
        handle.connection_mutex.lockUncancelable(boundary.io());
        defer handle.connection_mutex.unlock(boundary.io());
        if (handle.closed.load(.acquire)) return errors.fail(.sidecar_closed);
        const pid = linux.getpid();
        if (handle.connection_pid != pid) {
            // Closing it closes only this process's copy of the parent's socket.
            if (handle.client) |*client| client.close();
            handle.client = null;
            handle.connection_pid = pid;
        }
        var failure: Failure = undefined;
        if (handle.client == null) {
            const connection = Client.connect(handle.socket, handle.storage, &failure) catch {
                return errors.fail(.{ .sidecar = &failure });
            };
            handle.client = connection.client;
        }
        assert(handle.connection_pid == pid);
        const client = &handle.client.?;
        if (request.run(client, &failure)) |reply| return reply else |err| switch (err) {
            error.OutOfMemory => return error.Failed,
            error.Failed => {},
        }
        // A refused request leaves the connection usable.
        if (failure == .rejected) return request.rejected(&failure.rejected);
        client.close();
        handle.client = null;
        if (handle.closed.load(.acquire)) return errors.fail(.sidecar_closed);
        return errors.fail(.{ .sidecar = &failure });
    }
};

/// One request through `Sidecar.call`, and what it is refused as.
const Request = union(enum) {
    aggregate: *const wire.AggregateRequest,
    verify: struct { claims: *const AggregateClaims, proof: []const u8 },

    /// Runs the request. `error.OutOfMemory` means the last error is already set.
    fn run(
        request: Request,
        client: *Client,
        failure: *Failure,
    ) error{ Failed, OutOfMemory }!Reply {
        assert(client.storage.len == sidecar.client.storage_bytes);
        switch (request) {
            .aggregate => |aggregate_request| {
                const proven = try client.aggregate(aggregate_request, failure);
                // Copied before the next call writes over the client's storage.
                const result = Aggregate.create(&proven.claims, proven.proof) catch {
                    return error.OutOfMemory;
                };
                return .{ .aggregate = result };
            },
            .verify => |verify_request| {
                const valid = try client.verify(
                    verify_request.claims,
                    verify_request.proof,
                    failure,
                );
                return .{ .verify = valid };
            },
        }
    }

    /// Upstream: the `rejected` argument of `call`.
    fn rejected(request: Request, refused: *const Failure.Refused) error{Failed} {
        assert(@backingInt(refused.rejection) >= 1);
        return switch (request) {
            .aggregate => errors.fail(.{ .aggregation = refused }),
            // A refused verify request, such as one too long, proves nothing.
            .verify => errors.fail(.aggregate_rejected),
        };
    }
};

const Reply = union(enum) {
    aggregate: *Aggregate,
    verify: bool,
};

/// Connects to the sidecar listening on the socket at `path`. Upstream: `Sidecar::connect`.
pub fn sidecar_connect(
    path_data: ?[*]const u8,
    path_length: u64,
    out: ?*?*Sidecar.Opaque,
) Error!void {
    const path = try boundary.bytes(path_data, path_length, "path");
    const socket = try launch.absolute(path, "socket");
    assert(socket[0] == '/');
    var failure: Failure = undefined;
    var io_error: sidecar.IoError = undefined;
    // The socket connects before the handle and its storage are taken.
    const stream = sidecar.UnixStream.connect(socket, &io_error) catch {
        boundary.allocator.free(socket);
        failure = .{ .io = io_error };
        return errors.fail(.{ .sidecar = &failure });
    };
    const handle = Sidecar.create(socket) catch |err| {
        stream.close();
        return err;
    };
    errdefer handle.destroy();
    var connection = Client.handshake(stream, handle.storage, &failure) catch {
        return errors.fail(.{ .sidecar = &failure });
    };
    handle.connected(&connection) catch |err| {
        connection.client.close();
        return err;
    };
    assert(handle.client != null);
    try boundary.put_handle(Sidecar, out, handle, "sidecar");
}

pub fn sidecar_prover(handle_opaque: ?*Sidecar.Opaque, out: ?*Buffer) Error!void {
    const handle = try boundary.handle(Sidecar, handle_opaque, "sidecar");
    try boundary.put_buffer(out, handle.prover);
    assert(out.?.len == handle.prover.len);
}

pub fn sidecar_close(handle_opaque: ?*Sidecar.Opaque) Error!void {
    const handle = try boundary.handle(Sidecar, handle_opaque, "sidecar");
    handle.close();
    assert(handle.closed.load(.acquire));
}

pub fn sidecar_destroy(handle_opaque: ?*Sidecar.Opaque) void {
    const handle = boundary.handle(Sidecar, handle_opaque, "sidecar") catch return;
    assert(handle.storage.len == sidecar.client.storage_bytes);
    handle.destroy();
}

/// The record of a raw leanXMSS signature: public key, message, signature. Upstream:
/// `XMSS_RECORD_LEN`.
pub const xmss_record_bytes = @sizeOf(wire.RawLeanXmss);
/// Upstream: `SPHINCS_RECORD_LEN`.
pub const sphincs_record_bytes = @sizeOf(wire.RawLeanSphincs);
/// The record of a claim: public key, message. Upstream: `CLAIM_RECORD_LEN`.
pub const claim_record_bytes = claims_module.claim_bytes;

/// Proves raw signatures and child aggregates together as one aggregate. The raw signatures are
/// verified first, so a bad one is named by its index. Upstream: `lpq_sidecar_aggregate`, over
/// `Sidecar::aggregate` and `Sidecar::prove`.
pub fn sidecar_aggregate(
    handle_opaque: ?*Sidecar.Opaque,
    children_data: ?[*]const ?*Aggregate.Opaque,
    children_count: u64,
    xmss_data: ?[*]const u8,
    xmss_count: u64,
    sphincs_data: ?[*]const u8,
    sphincs_count: u64,
    out: ?*?*Aggregate.Opaque,
) Error!void {
    const handle = try boundary.handle(Sidecar, handle_opaque, "sidecar");
    var children: []const ?*Aggregate.Opaque = &.{};
    if (children_count != 0) {
        const pointer = children_data orelse {
            return boundary.fail("children must not be null when the count is non-zero", .{});
        };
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
    const xmss = std.mem.bytesAsSlice(wire.RawLeanXmss, xmss_bytes);
    const sphincs = std.mem.bytesAsSlice(wire.RawLeanSphincs, sphincs_bytes);
    if (children.len > max_children) {
        return errors.fail(.{ .too_many_children = .{
            .count = children.len,
            .max = max_children,
        } });
    }
    try verify_inputs(xmss, sphincs);

    assert(children.len <= max_children);
    assert(xmss.len == xmss_count);
    var proven: [max_children]wire.Proven = undefined;
    for (children, proven[0..children.len]) |child, *child_proven| {
        const child_aggregate = boundary.handle(Aggregate, child, "aggregate") catch unreachable;
        child_proven.* = .{
            .claims = child_aggregate.claims_view(),
            .proof = child_aggregate.proof_bytes(),
        };
    }
    // No DA blobs, and every claim the inputs cover.
    const request: wire.AggregateRequest = .{
        .children = proven[0..children.len],
        .raw_lean_xmss = xmss,
        .raw_lean_sphincs = sphincs,
        .blobs = &.{},
        .output = .all,
        .log_inv_rate = log_inv_rate,
    };
    const reply = try handle.call(.{ .aggregate = &request });
    try reply.aggregate.put(out);
}

/// Checks each raw signature, as an invalid one would otherwise surface as a failed proof.
/// Upstream: the loops of `Sidecar::aggregate`.
fn verify_inputs(
    xmss: []const wire.RawLeanXmss,
    sphincs: []const wire.RawLeanSphincs,
) error{Failed}!void {
    for (xmss, 0..) |*record, index| {
        var signature: lean_xmss.Signature = undefined;
        signature.from_bytes(&record.signature);
        if (!lean_xmss.verify(&record.public_key, &record.message, &signature)) {
            return errors.fail(.{ .invalid_xmss_input = .{
                .index = index,
                .leaf_index = signature.leaf_index,
            } });
        }
    }
    for (sphincs, 0..) |*record, index| {
        var signature: lean_sphincs.Signature = undefined;
        signature.from_bytes(&record.signature);
        if (!lean_sphincs.verify(&record.public_key, &record.message, &signature)) {
            return errors.fail(.{ .invalid_sphincs_input = index });
        }
    }
    assert(xmss.len + sphincs.len >= xmss.len);
}

/// Verifies that a proof proves exactly these claims, in any order and a repeated one counting
/// once, and returns it as an aggregate. Upstream: `lpq_sidecar_verify`, over `Sidecar::verify`.
pub fn sidecar_verify(
    handle_opaque: ?*Sidecar.Opaque,
    proof_data: ?[*]const u8,
    proof_length: u64,
    xmss_data: ?[*]const u8,
    xmss_count: u64,
    sphincs_data: ?[*]const u8,
    sphincs_count: u64,
    out: ?*?*Aggregate.Opaque,
) Error!void {
    const handle = try boundary.handle(Sidecar, handle_opaque, "sidecar");
    const xmss_bytes = try boundary.records(
        xmss_data,
        xmss_count,
        claim_record_bytes,
        "leanXMSS claims",
    );
    const sphincs_bytes = try boundary.records(
        sphincs_data,
        sphincs_count,
        claim_record_bytes,
        "leanSPHINCS claims",
    );
    const proof = try boundary.bytes(proof_data, proof_length, "aggregate");

    const total = xmss_bytes.len + sphincs_bytes.len;
    const sorted = boundary.allocator.alloc(u8, total) catch return boundary.out_of_memory(total);
    defer boundary.allocator.free(sorted);
    @memcpy(sorted[0..xmss_bytes.len], xmss_bytes);
    @memcpy(sorted[xmss_bytes.len..], sphincs_bytes);
    // These bindings neither make nor accept leanDA blob commitments.
    const claims: AggregateClaims = .{
        .lean_xmss = sorted_claims(claims_module.LeanXmssClaim, sorted[0..xmss_bytes.len]),
        .lean_sphincs = sorted_claims(claims_module.LeanSphincsClaim, sorted[xmss_bytes.len..]),
        .da_commitment = null,
    };
    assert(claims.lean_xmss.len <= xmss_count);
    assert(claims.lean_sphincs.len <= sphincs_count);
    const reply = try handle.call(.{ .verify = .{ .claims = &claims, .proof = proof } });
    if (!reply.verify) return errors.fail(.aggregate_rejected);
    const result = try Aggregate.create(&claims, proof);
    try result.put(out);
}

/// Claims strictly sorted, the order a proof's statement lists them in, each once.
/// Upstream: `sorted_claims`.
pub fn sorted_claims(comptime Claim: type, bytes: []u8) []const Claim {
    comptime assert(@sizeOf(Claim) == claim_record_bytes);
    assert(bytes.len % claim_record_bytes == 0);
    // A claim's order is its bytes' order: Rust derives it field by field, the pubkey's bytes,
    // then the message's.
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
    const handle = try boundary.handle(Aggregate, aggregate_opaque, "aggregate");
    try boundary.put_buffer(out, handle.proof_bytes());
    assert(out.?.len == handle.proof_bytes().len);
}

/// The leanXMSS claims, strictly sorted, as 64-byte records. Upstream: `Aggregate::xmss_claims`.
pub fn aggregate_xmss_claims(aggregate_opaque: ?*Aggregate.Opaque, out: ?*Buffer) Error!void {
    const handle = try boundary.handle(Aggregate, aggregate_opaque, "aggregate");
    try boundary.put_buffer(out, std.mem.sliceAsBytes(handle.claims_view().lean_xmss));
    assert(out.?.len % claim_record_bytes == 0);
}

/// Upstream: `Aggregate::sphincs_claims`.
pub fn aggregate_sphincs_claims(aggregate_opaque: ?*Aggregate.Opaque, out: ?*Buffer) Error!void {
    const handle = try boundary.handle(Aggregate, aggregate_opaque, "aggregate");
    try boundary.put_buffer(out, std.mem.sliceAsBytes(handle.claims_view().lean_sphincs));
    assert(out.?.len % claim_record_bytes == 0);
}

pub fn aggregate_destroy(aggregate_opaque: ?*Aggregate.Opaque) void {
    const handle = boundary.handle(Aggregate, aggregate_opaque, "aggregate") catch return;
    assert(handle.claims_bytes <= handle.storage.len);
    handle.destroy();
}
