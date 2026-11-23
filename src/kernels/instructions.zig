//! The instructions the kernels need and Zig has no builtin for: PCLMULQDQ, PSHUFB and PDEP.
//!
//! Each is one instruction of inline assembly on registers, as `std.crypto` does for PCLMULQDQ.
//! The compiler allocates the registers and sees the instruction as opaque: it preserves the
//! flags, and no load is ever folded into one of its operands.
//!
//! Upstream: the `core::arch::x86_64` intrinsics named on each function.

const std = @import("std");
const builtin = @import("builtin");

pub const V2 = @Vector(2, u64);
pub const V4 = @Vector(4, u64);
pub const Bytes16 = @Vector(16, u8);
pub const Bytes32 = @Vector(32, u8);

/// The kernel tiers: a kernel is its scalar twin on `portable`.
pub const Tier = enum { portable, avx2 };

/// The tier this build runs, chosen from the target's features as upstream does with
/// `target-cpu=native`. AVX2 machines also have PCLMULQDQ and BMI2: the `haswell` level.
pub const tier: Tier = blk: {
    if (builtin.cpu.arch != .x86_64) break :blk .portable;
    const required = .{ .avx2, .pclmul, .bmi2, .ssse3 };
    if (!std.Target.x86.featureSetHasAll(builtin.cpu.features, required)) break :blk .portable;
    break :blk .avx2;
};

/// The carry-less product of one qword of `a` and one of `b`. Bit 0 of `selector` picks the
/// qword of `a` and bit 4 the qword of `b`.
///
/// Upstream: `_mm_clmulepi64_si128`.
pub inline fn carryless_multiply(a: V2, b: V2, comptime selector: u8) V2 {
    const template = comptime switch (selector) {
        0x00 => "vpclmulqdq $0x00, %[b], %[a], %[out]",
        0x01 => "vpclmulqdq $0x01, %[b], %[a], %[out]",
        0x10 => "vpclmulqdq $0x10, %[b], %[a], %[out]",
        0x11 => "vpclmulqdq $0x11, %[b], %[a], %[out]",
        else => @compileError("a selector picks one qword of each operand"),
    };
    return asm (template
        : [out] "=x" (-> V2),
        : [a] "x" (a),
          [b] "x" (b),
    );
}

/// Byte `i` of the result is `table[index[i] & 15]`, or zero where bit 7 of `index[i]` is set.
///
/// Upstream: `_mm_shuffle_epi8`.
pub inline fn shuffle_bytes(table: Bytes16, index: Bytes16) Bytes16 {
    return asm ("vpshufb %[index], %[table], %[out]"
        : [out] "=x" (-> Bytes16),
        : [table] "x" (table),
          [index] "x" (index),
    );
}

/// `shuffle_bytes` in each 128-bit half of a YMM register.
///
/// Upstream: `_mm256_shuffle_epi8`.
pub inline fn shuffle_bytes_256(table: Bytes32, index: Bytes32) Bytes32 {
    return asm ("vpshufb %[index], %[table], %[out]"
        : [out] "=x" (-> Bytes32),
        : [table] "x" (table),
          [index] "x" (index),
    );
}

/// The low bits of `source` deposited at the set bits of `mask`, low to high.
///
/// Upstream: `_pdep_u64`.
pub inline fn deposit_bits(source: u64, mask: u64) u64 {
    return asm ("pdepq %[mask], %[source], %[out]"
        : [out] "=r" (-> u64),
        : [source] "r" (source),
          [mask] "r" (mask),
    );
}

/// The carry-less product by plain shifts and XORs, for the tests of this file.
fn carryless_multiply_reference(a: u64, b: u64) u128 {
    var product: u128 = 0;
    for (0..64) |bit| {
        if ((a >> @intCast(bit)) & 1 == 1) product ^= @as(u128, b) << @intCast(bit);
    }
    return product;
}

test "kernels: instructions match their definitions" {
    if (tier != .avx2) return error.SkipZigTest;
    var random: std.Random.DefaultPrng = .init(0x1257);
    for (0..1000) |_| {
        const a: V2 = .{ random.random().int(u64), random.random().int(u64) };
        const b: V2 = .{ random.random().int(u64), random.random().int(u64) };
        inline for (.{ 0x00, 0x01, 0x10, 0x11 }) |selector| {
            const want = carryless_multiply_reference(a[selector & 1], b[selector >> 4]);
            const got: u128 = @bitCast(carryless_multiply(a, b, selector));
            try std.testing.expectEqual(want, got);
        }

        var table: [32]u8 = undefined;
        var index: [32]u8 = undefined;
        random.random().bytes(&table);
        random.random().bytes(&index);
        const got: [32]u8 = shuffle_bytes_256(table, index);
        const got_low: [16]u8 = shuffle_bytes(table[0..16].*, index[0..16].*);
        for (0..32) |i| {
            const base = i & 16;
            const want = if (index[i] & 0x80 != 0) 0 else table[base + (index[i] & 15)];
            try std.testing.expectEqual(want, got[i]);
            if (i < 16) try std.testing.expectEqual(want, got_low[i]);
        }

        var want_deposit: u64 = 0;
        var source_bit: u6 = 0;
        for (0..64) |bit| {
            if ((b[0] >> @intCast(bit)) & 1 == 0) continue;
            want_deposit |= ((a[0] >> source_bit) & 1) << @intCast(bit);
            source_bit +%= 1;
        }
        try std.testing.expectEqual(want_deposit, deposit_bits(a[0], b[0]));
    }
}
