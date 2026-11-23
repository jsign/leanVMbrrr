//! The `lpq_*` C ABI: the 38 functions of `include/lean_pq_native.h`, through which upstream's Go,
//! Java, Nim and Zig bindings reach leanXMSS, leanSPHINCS, the VRF tree and the sidecar. Each
//! function returns 0 on success, or 1 with a message in the calling thread's last error, as
//! upstream's do. `zig build lib:native` builds them into `liblean_pq_native.a`.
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
const launch = @import("launch.zig");
const assert = stdx.assert;

pub const Buffer = boundary.Buffer;
pub const XmssKey = keys.XmssSecretKey.Opaque;
pub const SphincsKey = keys.SphincsSecretKey.Opaque;
pub const VrfKey = vrf.VrfKey.Opaque;
pub const Sidecar = aggregate.Sidecar.Opaque;
pub const Aggregate = aggregate.Aggregate.Opaque;

/// The byte length of a message, the 256-bit digest both schemes sign. Upstream: `MESSAGE_LEN`.
pub const message_bytes = 32;
/// The byte length of a public key in both schemes. Upstream: `PUBLIC_KEY_LEN`.
pub const public_key_bytes = 32;

/// Every function of the header, in its order, and what implements it.
const implementations = struct {
    pub const lpq_last_error = boundary.put_last_error;
    pub const lpq_buffer_free = boundary.free_buffer;

    pub const lpq_xmss_secret_key_generate = keys.xmss_generate;
    pub const lpq_xmss_secret_key_from_bytes = keys.xmss_from_bytes;
    pub const lpq_xmss_secret_key_to_bytes = keys.xmss_to_bytes;
    pub const lpq_xmss_secret_key_cache_to_bytes = keys.xmss_cache_to_bytes;
    pub const lpq_xmss_secret_key_from_cache_bytes = keys.xmss_from_cache_bytes;
    pub const lpq_xmss_secret_key_public_key = keys.xmss_public_key;
    pub const lpq_xmss_secret_key_prepare = keys.xmss_prepare;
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

    pub const lpq_sidecar_connect = aggregate.sidecar_connect;
    pub const lpq_sidecar_start = launch.start;
    pub const lpq_sidecar_prover = aggregate.sidecar_prover;
    pub const lpq_sidecar_close = aggregate.sidecar_close;
    pub const lpq_sidecar_destroy = aggregate.sidecar_destroy;
    pub const lpq_sidecar_aggregate = aggregate.sidecar_aggregate;
    pub const lpq_sidecar_verify = aggregate.sidecar_verify;
    pub const lpq_aggregate_to_bytes = aggregate.aggregate_to_bytes;
    pub const lpq_aggregate_xmss_claims = aggregate.aggregate_xmss_claims;
    pub const lpq_aggregate_sphincs_claims = aggregate.aggregate_sphincs_claims;
    pub const lpq_aggregate_destroy = aggregate.aggregate_destroy;

    pub const lpq_vrf_key_new = vrf.key_new;
    pub const lpq_vrf_key_from_cache_bytes = vrf.key_from_cache_bytes;
    pub const lpq_vrf_key_cache_to_bytes = vrf.key_cache_to_bytes;
    pub const lpq_vrf_key_root = vrf.key_root;
    pub const lpq_vrf_key_proof = vrf.key_proof;
    pub const lpq_vrf_key_destroy = vrf.key_destroy;
    pub const lpq_vrf_verify = vrf.verify;
};

const names = @typeInfo(implementations).@"struct".decl_names;

comptime {
    assert(names.len == 38);
    assert(aggregate.xmss_record_bytes == 2468);
    assert(aggregate.sphincs_record_bytes == 7804);
    assert(aggregate.claim_record_bytes == public_key_bytes + message_bytes);
    for (names) |name| @export(&Entry(@field(implementations, name)).call, .{ .name = name });
}

/// The function exported as `name`, as a C caller calls it. For tests.
pub fn exported(
    comptime name: []const u8,
) *const @TypeOf(Entry(@field(implementations, name)).call) {
    return &Entry(@field(implementations, name)).call;
}

/// The C entry point of `implementation`: its parameters, C's calling convention, and its error
/// turned into a status with the last error. Upstream: `ffi`, around each function's body.
fn Entry(comptime implementation: anytype) type {
    const function = @typeInfo(@TypeOf(implementation)).@"fn";
    const P = function.param_types;
    const Result = if (function.return_type.? == void) void else i32;
    comptime assert(P.len >= 1);
    comptime assert(P.len <= 8);
    return switch (P.len) {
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
    const Result = if (function.return_type.? == void) void else i32;
    comptime assert(P.len >= 5);
    comptime assert(P.len <= 8);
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
        8 => struct {
            pub fn call(
                a: P[0].?,
                b: P[1].?,
                c: P[2].?,
                d: P[3].?,
                e: P[4].?,
                f: P[5].?,
                g: P[6].?,
                h: P[7].?,
            ) callconv(.c) Result {
                return finish(implementation(a, b, c, d, e, f, g, h));
            }
        },
        else => unreachable,
    };
}

/// The status of an implementation's result. A function that cannot fail returns nothing.
inline fn finish(result: anytype) if (@TypeOf(result) == void) void else i32 {
    return if (@TypeOf(result) == void) {} else boundary.status(result);
}

const testing = std.testing;

// Every function of the header is exported, under its name, in its order, with as many
// parameters, and returns a status unless it returns `void`.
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
        const parameters = std.mem.count(u8, line[open..], ",") + 1;
        const returns = std.mem.startsWith(u8, line, "int32_t ");
        try testing.expect(returns or std.mem.startsWith(u8, line, "void "));
        inline for (names, 0..) |name, name_index| {
            if (name_index == index) {
                const function = @typeInfo(@TypeOf(@field(implementations, name))).@"fn";
                try testing.expectEqual(parameters, function.param_types.len);
                try testing.expectEqual(returns, function.return_type.? != void);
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
    _ = launch;
    _ = @import("binding_shim.zig");
    _ = @import("c_abi_test.zig");
}
