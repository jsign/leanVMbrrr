//! The `lpq_*` C ABI: the 41 functions of `include/lean_pq_native.h`, through which upstream's Go,
//! Java, Nim, .NET and Zig bindings reach leanXMSS, leanSPHINCS, the VRF tree and in-process
//! aggregation. Each fallible function returns 0 on success, or 1 with a message in the calling
//! thread's last error, as upstream's do. `zig build lib:native` builds them into
//! `liblean_pq_native.a`.
//!
//! `implementations` lists every function in the header's order with the Zig function behind it,
//! whose parameters are the header's, `size_t` as `u64`. Each is exported under its name with C's
//! calling convention, its error turned into a status. A test checks the list against the header.
//!
//! Handles are opaque pointers to memory this library allocated, freed by their `destroy`
//! function. Buffers are freed by `lpq_buffer_free`. See `boundary.zig` for what they share.
//!
//! Upstream: `bindings/native/src/lib.rs`, over `bindings/rust/src/lib.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const boundary = @import("boundary.zig");
const keys = @import("keys.zig");
const vrf = @import("vrf.zig");
const aggregate = @import("aggregate.zig");
const runtime = @import("runtime.zig");
const assert = stdx.assert;

pub const Buffer = boundary.Buffer;
pub const XmssKey = keys.XmssSecretKey.Opaque;
pub const SphincsKey = keys.SphincsSecretKey.Opaque;
pub const VrfKey = vrf.VrfKey.Opaque;
pub const Aggregate = aggregate.Aggregate.Opaque;

/// The byte length of a message, the 40-byte message both schemes sign. Upstream: `MESSAGE_LEN`.
pub const message_bytes = 40;
/// The byte length of a public key in both schemes. Upstream: `PUBLIC_KEY_LEN`.
pub const public_key_bytes = 40;

/// Every function of the header, in its order, and what implements it.
const implementations = struct {
    pub const lpq_abi_4 = runtime.abi_4;

    pub const lpq_last_error = boundary.put_last_error;
    pub const lpq_buffer_free = boundary.free_buffer;

    pub const lpq_setup = runtime.setup;
    pub const lpq_set_low_memory = runtime.set_low_memory;
    pub const lpq_warm_memory = runtime.warm_memory;
    pub const lpq_protocol_version = runtime.protocol_version;

    pub const lpq_xmss_secret_key_generate = keys.xmss_generate;
    pub const lpq_xmss_secret_key_from_bytes = keys.xmss_from_bytes;
    pub const lpq_xmss_secret_key_from_seed_pruned = keys.xmss_from_seed_pruned;
    pub const lpq_xmss_secret_key_to_bytes = keys.xmss_to_bytes;
    pub const lpq_xmss_secret_key_cache_to_bytes = keys.xmss_cache_to_bytes;
    pub const lpq_xmss_secret_key_from_cache_bytes = keys.xmss_from_cache_bytes;
    pub const lpq_xmss_secret_key_public_key = keys.xmss_public_key;
    pub const lpq_xmss_secret_key_leaf_indices = keys.xmss_leaf_indices;
    pub const lpq_xmss_secret_key_sign = keys.xmss_sign;
    pub const lpq_xmss_secret_key_destroy = keys.xmss_destroy;
    pub const lpq_xmss_verify = keys.xmss_verify;

    pub const lpq_sphincs_secret_key_generate = keys.sphincs_generate;
    pub const lpq_sphincs_secret_key_from_seed = keys.sphincs_from_seed;
    pub const lpq_sphincs_secret_key_from_bytes = keys.sphincs_from_bytes;
    pub const lpq_sphincs_secret_key_to_bytes = keys.sphincs_to_bytes;
    pub const lpq_sphincs_secret_key_public_key = keys.sphincs_public_key;
    pub const lpq_sphincs_secret_key_sign = keys.sphincs_sign;
    pub const lpq_sphincs_secret_key_destroy = keys.sphincs_destroy;
    pub const lpq_sphincs_verify = keys.sphincs_verify;

    pub const lpq_aggregate_create = aggregate.aggregate_create;
    pub const lpq_aggregate_create_only = aggregate.aggregate_create_only;
    pub const lpq_aggregate_from_bytes = aggregate.aggregate_from_bytes;
    pub const lpq_aggregate_to_bytes = aggregate.aggregate_to_bytes;
    pub const lpq_aggregate_xmss_claims = aggregate.aggregate_xmss_claims;
    pub const lpq_aggregate_sphincs_claims = aggregate.aggregate_sphincs_claims;
    pub const lpq_aggregate_destroy = aggregate.aggregate_destroy;

    pub const lpq_vrf_key_from_seed = vrf.key_from_seed;
    pub const lpq_vrf_key_from_seed_pruned = vrf.key_from_seed_pruned;
    pub const lpq_vrf_key_from_cache_bytes = vrf.key_from_cache_bytes;
    pub const lpq_vrf_key_cache_to_bytes = vrf.key_cache_to_bytes;
    pub const lpq_vrf_key_root = vrf.key_root;
    pub const lpq_vrf_key_proof = vrf.key_proof;
    pub const lpq_vrf_key_destroy = vrf.key_destroy;
    pub const lpq_vrf_verify = vrf.verify;
};

const names = @typeInfo(implementations).@"struct".decl_names;

comptime {
    assert(names.len == 41);
    assert(aggregate.xmss_record_bytes == 2344);
    assert(aggregate.sphincs_record_bytes == 6852);
    assert(aggregate.claim_record_bytes == public_key_bytes + message_bytes);
    for (names) |name| @export(&Entry(@field(implementations, name)).call, .{ .name = name });
}

/// The function exported as `name`, as a C caller calls it. For tests.
pub fn exported(
    comptime name: []const u8,
) *const @TypeOf(Entry(@field(implementations, name)).call) {
    return &Entry(@field(implementations, name)).call;
}

fn CallReturn(comptime R: type) type {
    return if (R == void) void else if (@typeInfo(R) == .error_union) i32 else R;
}

/// The C entry point of `implementation`: its parameters, C's calling convention, and its error
/// turned into a status with the last error. Upstream: `ffi`, around each function's body.
fn Entry(comptime implementation: anytype) type {
    const function = @typeInfo(@TypeOf(implementation)).@"fn";
    const P = function.param_types;
    const Result = CallReturn(function.return_type.?);
    comptime assert(P.len <= 11);
    return switch (P.len) {
        0 => struct {
            pub fn call() callconv(.c) Result {
                return finish(implementation());
            }
        },
        1 => struct {
            pub fn call(a: P[0].?) callconv(.c) Result {
                return finish(implementation(a));
            }
        },
        2 => struct {
            pub fn call(a: P[0].?, b: P[1].?) callconv(.c) Result {
                return finish(implementation(a, b));
            }
        },
        3 => struct {
            pub fn call(a: P[0].?, b: P[1].?, c: P[2].?) callconv(.c) Result {
                return finish(implementation(a, b, c));
            }
        },
        4 => struct {
            pub fn call(a: P[0].?, b: P[1].?, c: P[2].?, d: P[3].?) callconv(.c) Result {
                return finish(implementation(a, b, c, d));
            }
        },
        else => EntryWide(implementation),
    };
}

/// `Entry` for five parameters or more.
fn EntryWide(comptime implementation: anytype) type {
    const function = @typeInfo(@TypeOf(implementation)).@"fn";
    const P = function.param_types;
    const Result = CallReturn(function.return_type.?);
    comptime assert(P.len >= 5);
    comptime assert(P.len <= 11);
    return switch (P.len) {
        5 => struct {
            pub fn call(
                a: P[0].?,
                b: P[1].?,
                c: P[2].?,
                d: P[3].?,
                e: P[4].?,
            ) callconv(.c) Result {
                return finish(implementation(a, b, c, d, e));
            }
        },
        6 => struct {
            pub fn call(
                a: P[0].?,
                b: P[1].?,
                c: P[2].?,
                d: P[3].?,
                e: P[4].?,
                f: P[5].?,
            ) callconv(.c) Result {
                return finish(implementation(a, b, c, d, e, f));
            }
        },
        7 => struct {
            pub fn call(
                a: P[0].?,
                b: P[1].?,
                c: P[2].?,
                d: P[3].?,
                e: P[4].?,
                f: P[5].?,
                g: P[6].?,
            ) callconv(.c) Result {
                return finish(implementation(a, b, c, d, e, f, g));
            }
        },
        11 => struct {
            pub fn call(
                a: P[0].?,
                b: P[1].?,
                c: P[2].?,
                d: P[3].?,
                e: P[4].?,
                f: P[5].?,
                g: P[6].?,
                h: P[7].?,
                i: P[8].?,
                j: P[9].?,
                k: P[10].?,
            ) callconv(.c) Result {
                return finish(implementation(a, b, c, d, e, f, g, h, i, j, k));
            }
        },
        else => unreachable,
    };
}

/// The status or plain return value of an implementation.
inline fn finish(result: anytype) CallReturn(@TypeOf(result)) {
    const T = @TypeOf(result);
    if (T == void) return {};
    if (@typeInfo(T) == .error_union) return boundary.status(result);
    return result;
}

const testing = std.testing;

// Every function of the header is exported, under its name, in its order, with as many
// parameters and the matching return type.
test "c abi: the exports are the header's functions" {
    const header = try std.Io.Dir.cwd().readFileAlloc(
        testing.io,
        "include/lean_pq_native.h",
        testing.allocator,
        .limited(1 << 16),
    );
    defer testing.allocator.free(header);
    var index: u32 = 0;
    var lines = std.mem.splitScalar(u8, header, '\n');
    while (lines.next()) |line| {
        const start = std.mem.indexOf(u8, line, " lpq_") orelse continue;
        const open = std.mem.indexOfScalarPos(u8, line, start, '(') orelse continue;
        try testing.expect(index < names.len);
        try testing.expectEqualStrings(line[start + 1 .. open], names[index]);
        const parameters = if (std.mem.startsWith(u8, line[open..], "(void)"))
            0
        else
            std.mem.count(u8, line[open..], ",") + 1;
        const returns_i32 = std.mem.startsWith(u8, line, "int32_t ");
        const returns_u32 = std.mem.startsWith(u8, line, "uint32_t ");
        const returns_void = std.mem.startsWith(u8, line, "void ");
        try testing.expect(returns_i32 or returns_u32 or returns_void);
        inline for (names, 0..) |name, name_index| {
            if (name_index == index) {
                const function = @typeInfo(@TypeOf(@field(implementations, name))).@"fn";
                const ret = function.return_type.?;
                try testing.expectEqual(parameters, function.param_types.len);
                if (returns_i32) try testing.expect(@typeInfo(ret) == .error_union);
                if (returns_u32) try testing.expectEqual(u32, ret);
                if (returns_void) try testing.expectEqual(void, ret);
            }
        }
        index += 1;
    }
    try testing.expectEqual(names.len, index);
}

test {
    _ = boundary;
    _ = @import("errors.zig");
    _ = keys;
    _ = vrf;
    _ = aggregate;
    _ = runtime;
    _ = @import("binding_shim.zig");
    _ = @import("c_abi_test.zig");
}
