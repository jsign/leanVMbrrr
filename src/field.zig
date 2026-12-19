//! The two fields of leanVM, on plain integers:
//!
//!     K = GF(2)[x] / (x^64 + x^4 + x^3 + x + 1)
//!     E = K[y] / (y^3 + y + 1)
//!
//! This is the reference arithmetic: what the verifier runs, and what every optimized kernel is
//! tested against. A machine word of the VM is one element of E.
//!
//! Upstream: `crates/verifier/src/field.rs`.

const std = @import("std");
const builtin = @import("builtin");
const stdx = @import("stdx.zig");
const vectors = @import("testing/vectors.zig");
const assert = stdx.assert;

/// The modulus of K below x^64: x^4 + x^3 + x + 1.
const modulus_tail: u64 = 0x1B;

/// Bytes of one `E` element: three 64-bit limbs.
pub const e_bytes = 24;

comptime {
    // Elements travel as little-endian words, and a slice of E is read as a slice of K.
    assert(builtin.cpu.arch.endian() == .little);
    assert(@sizeOf(K) == 8);
    assert(@sizeOf(E) == e_bytes);
    assert(@alignOf(E) == 8);
    assert(@offsetOf(E, "c0") == 0);
    assert(@offsetOf(E, "c1") == 8);
    assert(@offsetOf(E, "c2") == 16);
}

/// An element of GF(2^64): bit `i` of `word` is the coefficient of x^i.
pub const K = extern struct {
    word: u64,

    pub const zero: K = .{ .word = 0 };
    pub const one: K = .{ .word = 1 };
    /// x, which generates the multiplicative group.
    pub const generator: K = .{ .word = 2 };

    pub fn add(a: K, b: K) K {
        return .{ .word = a.word ^ b.word };
    }

    pub fn multiply(a: K, b: K) K {
        return .{ .word = reduce(carryless_multiply(a.word, b.word)) };
    }

    pub fn square(a: K) K {
        return .{ .word = reduce(carryless_square(a.word)) };
    }

    /// `a * g` with `g = x`: a shift and fold of bit 63.
    pub fn multiply_by_g(a: K) K {
        return .{ .word = times_x(a.word) };
    }

    /// `a / g` with `g = x`, the inverse of `multiply_by_g`.
    pub fn divide_by_g(a: K) K {
        const word = if (a.word & 1 == 1)
            ((a.word ^ modulus_tail) >> 1) | (@as(u64, 1) << 63)
        else
            a.word >> 1;
        return .{ .word = word };
    }

    /// `a^(2^64 - 2)` by Itoh-Tsujii, each `t_k = a^(2^k - 1)`. Zero maps to zero.
    pub fn invert(a: K) K {
        const t1 = a;
        const t2 = t1.square_times(1).multiply(t1);
        const t3 = t2.square_times(1).multiply(t1);
        const t6 = t3.square_times(3).multiply(t3);
        const t12 = t6.square_times(6).multiply(t6);
        const t24 = t12.square_times(12).multiply(t12);
        const t48 = t24.square_times(24).multiply(t24);
        const t60 = t48.square_times(12).multiply(t12);
        const t63 = t60.square_times(3).multiply(t3);
        const result = t63.square_times(1);
        if (a.word == 0) assert(result.word == 0);
        if (a.word != 0) assert(a.multiply(result).word == 1);
        return result;
    }

    fn square_times(a: K, count: u32) K {
        assert(count > 0);
        assert(count < 64);
        var result = a;
        for (0..count) |_| result = result.square();
        return result;
    }

    /// The transport image: one little-endian word.
    pub fn to_bytes(a: K) [8]u8 {
        var bytes: [8]u8 = undefined;
        std.mem.writeInt(u64, &bytes, a.word, .little);
        return bytes;
    }

    pub fn from_bytes(bytes: *const [8]u8) K {
        return .{ .word = std.mem.readInt(u64, bytes, .little) };
    }
};

/// An element of GF(2^192): `c0 + c1*y + c2*y^2`, with y^3 = y + 1.
pub const E = extern struct {
    c0: u64,
    c1: u64,
    c2: u64,

    pub const zero: E = .{ .c0 = 0, .c1 = 0, .c2 = 0 };
    pub const one: E = .{ .c0 = 1, .c1 = 0, .c2 = 0 };
    /// The tower root `y`, satisfying y^3 = y + 1.
    pub const y: E = .{ .c0 = 0, .c1 = 1, .c2 = 0 };
    /// x, embedded from K.
    pub const generator: E = .{ .c0 = 2, .c1 = 0, .c2 = 0 };

    pub fn from_k(a: K) E {
        return .{ .c0 = a.word, .c1 = 0, .c2 = 0 };
    }

    pub fn equal(a: E, b: E) bool {
        return a.c0 == b.c0 and a.c1 == b.c1 and a.c2 == b.c2;
    }

    pub fn add(a: E, b: E) E {
        return .{ .c0 = a.c0 ^ b.c0, .c1 = a.c1 ^ b.c1, .c2 = a.c2 ^ b.c2 };
    }

    /// Karatsuba: six base products into the coefficients of y^0..y^4, then y^3 = y + 1 folds
    /// them back into three limbs.
    pub fn multiply(a: E, b: E) E {
        const p0 = carryless_multiply(a.c0, b.c0);
        const p1 = carryless_multiply(a.c1, b.c1);
        const p2 = carryless_multiply(a.c2, b.c2);
        const e1 = carryless_multiply(a.c0 ^ a.c1, b.c0 ^ b.c1) ^ p0 ^ p1;
        const e2 = carryless_multiply(a.c0 ^ a.c2, b.c0 ^ b.c2) ^ p0 ^ p2 ^ p1;
        const e3 = carryless_multiply(a.c1 ^ a.c2, b.c1 ^ b.c2) ^ p1 ^ p2;
        return .{
            .c0 = reduce(p0 ^ e3),
            .c1 = reduce(e1 ^ e3 ^ p2),
            .c2 = reduce(e2 ^ p2),
        };
    }

    pub fn multiply_k(a: E, b: K) E {
        return .{
            .c0 = reduce(carryless_multiply(a.c0, b.word)),
            .c1 = reduce(carryless_multiply(a.c1, b.word)),
            .c2 = reduce(carryless_multiply(a.c2, b.word)),
        };
    }

    /// Cross terms vanish in characteristic 2, and y^4 = y^2 + y.
    pub fn square(a: E) E {
        const s0 = carryless_square(a.c0);
        const s1 = carryless_square(a.c1);
        const s2 = carryless_square(a.c2);
        return .{
            .c0 = reduce(s0),
            .c1 = reduce(s2),
            .c2 = reduce(s1 ^ s2),
        };
    }

    /// `a^(2^64)`: K is fixed, and y maps to y^2.
    pub fn frobenius(a: E) E {
        return .{ .c0 = a.c0, .c1 = a.c2, .c2 = a.c1 ^ a.c2 };
    }

    pub fn power(base: E, exponent: u64) E {
        var square_current = base;
        var result = E.one;
        var remaining = exponent;
        for (0..64) |_| {
            if (remaining == 0) break;
            if (remaining & 1 == 1) result = result.multiply(square_current);
            square_current = square_current.square();
            remaining >>= 1;
        }
        assert(remaining == 0);
        return result;
    }

    /// `a^(2^192 - 2)` through the norm to K: with `m` the product of the two conjugates, `a * m`
    /// lies in K. Zero maps to zero.
    pub fn invert(a: E) E {
        const conjugate = a.frobenius();
        const product_conjugates = conjugate.multiply(conjugate.frobenius());
        const norm = a.multiply(product_conjugates);
        assert(norm.c1 == 0);
        assert(norm.c2 == 0);
        const norm_inverse: K = (K{ .word = norm.c0 }).invert();
        const result = product_conjugates.multiply_k(norm_inverse);
        if (a.equal(E.zero)) assert(result.equal(E.zero));
        return result;
    }

    /// The transport image: `c0`, `c1`, `c2`, each a little-endian word.
    pub fn to_bytes(a: E) [e_bytes]u8 {
        var bytes: [e_bytes]u8 = undefined;
        std.mem.writeInt(u64, bytes[0..8], a.c0, .little);
        std.mem.writeInt(u64, bytes[8..16], a.c1, .little);
        std.mem.writeInt(u64, bytes[16..24], a.c2, .little);
        return bytes;
    }

    pub fn from_bytes(bytes: *const [e_bytes]u8) E {
        return .{
            .c0 = std.mem.readInt(u64, bytes[0..8], .little),
            .c1 = std.mem.readInt(u64, bytes[8..16], .little),
            .c2 = std.mem.readInt(u64, bytes[16..24], .little),
        };
    }

    pub fn to_limbs(a: E) [3]u64 {
        return .{ a.c0, a.c1, a.c2 };
    }

    pub fn from_limbs(limbs: [3]u64) E {
        return .{ .c0 = limbs[0], .c1 = limbs[1], .c2 = limbs[2] };
    }
};

/// How many bits of the other operand one `Scaled` lookup consumes.
const window_bits = 6;
const windows_per_limb = 11;
const window_entries = 1 << window_bits;

comptime {
    assert(windows_per_limb == stdx.div_ceil(64, window_bits));
}

/// Multiplication by one fixed `r`, which is linear over GF(2): `r * x^(6j) * y^t * n` is
/// tabulated for every window value `n`, so a product is the sum of one entry per window of the
/// other operand, with nothing left to reduce. It pays where `r` multiplies many values.
pub const Scaled = struct {
    tables: [3 * windows_per_limb * window_entries]E,

    pub fn init(target: *Scaled, r: E) void {
        @memset(&target.tables, E.zero);
        // r * y^t, t ascending.
        var monomial = r;
        for (0..3) |limb| {
            // r * y^t * x^k, k ascending: each step multiplies every limb by x.
            var monomial_power = monomial;
            for (0..windows_per_limb) |window| {
                const base = (limb * windows_per_limb + window) * window_entries;
                const table = target.tables[base..][0..window_entries];
                for (0..window_bits) |bit| {
                    const half = @as(u32, 1) << @intCast(bit);
                    for (0..half) |low| table[half | low] = table[low].add(monomial_power);
                    monomial_power = times_x_all(monomial_power);
                }
            }
            monomial = times_y(monomial);
        }
        assert(target.tables[0].equal(E.zero));
        assert(target.tables[1].equal(r));
    }

    pub fn multiply(scaled: *const Scaled, a: E) E {
        var product = E.zero;
        var table: u32 = 0;
        for ([3]u64{ a.c0, a.c1, a.c2 }) |limb| {
            for (0..windows_per_limb) |window| {
                const shifted = limb >> @intCast(window_bits * window);
                const digit: u32 = @intCast(shifted % window_entries);
                product = product.add(scaled.tables[table * window_entries + digit]);
                table += 1;
            }
        }
        assert(table == 3 * windows_per_limb);
        return product;
    }
};

/// `target[i] = base^i`.
pub fn powers(base: E, target: []E) void {
    var current = E.one;
    for (target) |*slot| {
        slot.* = current;
        current = current.multiply(base);
    }
    if (target.len > 0) assert(target[0].equal(E.one));
    if (target.len > 1) assert(target[1].equal(base));
}

pub fn sum(values: []const E) E {
    var result = E.zero;
    for (values) |value| result = result.add(value);
    return result;
}

/// The low 64 bits of a 64x64 carry-less product, by integer multiplication.
fn carryless_multiply_low(a: u64, b: u64) u64 {
    const m0: u64 = 0x1111_1111_1111_1111;
    const m1: u64 = m0 << 1;
    const m2: u64 = m0 << 2;
    const m3: u64 = m0 << 3;
    const x0 = a & m0;
    const x1 = a & m1;
    const x2 = a & m2;
    const x3 = a & m3;
    const y0 = b & m0;
    const y1 = b & m1;
    const y2 = b & m2;
    const y3 = b & m3;
    const z0 = (x0 *% y0) ^ (x1 *% y3) ^ (x2 *% y2) ^ (x3 *% y1);
    const z1 = (x0 *% y1) ^ (x1 *% y0) ^ (x2 *% y3) ^ (x3 *% y2);
    const z2 = (x0 *% y2) ^ (x1 *% y1) ^ (x2 *% y0) ^ (x3 *% y3);
    const z3 = (x0 *% y3) ^ (x1 *% y2) ^ (x2 *% y1) ^ (x3 *% y0);
    return (z0 & m0) | (z1 & m1) | (z2 & m2) | (z3 & m3);
}

/// Whether this build multiplies with PCLMULQDQ. Every product comes out the same either way:
/// only the speed differs, which is why it is chosen at compile time from the target.
pub const carryless_instruction = builtin.cpu.arch == .x86_64 and
    std.Target.x86.featureSetHas(builtin.cpu.features, .pclmul) and
    std.Target.x86.featureSetHas(builtin.cpu.features, .avx);

/// The 64x64 carry-less product: one PCLMULQDQ where the target has it, the integer-multiply
/// form otherwise and at comptime, where inline assembly cannot run.
fn carryless_multiply(a: u64, b: u64) u128 {
    if (carryless_instruction and !@inComptime()) return carryless_multiply_instruction(a, b);
    return carryless_multiply_portable(a, b);
}

/// The 64x64 carry-less product by integer multiplication. The high half is the low half of the
/// product of the bit-reversed operands, reversed back.
pub fn carryless_multiply_portable(a: u64, b: u64) u128 {
    const low = carryless_multiply_low(a, b);
    const high = @bitReverse(carryless_multiply_low(@bitReverse(a), @bitReverse(b))) >> 1;
    return (@as(u128, high) << 64) | low;
}

/// One PCLMULQDQ on the low qwords.
fn carryless_multiply_instruction(a: u64, b: u64) u128 {
    const V2 = @Vector(2, u64);
    const product = asm ("vpclmulqdq $0x00, %[b], %[a], %[out]"
        : [out] "=x" (-> V2),
        : [a] "x" (V2{ a, 0 }),
          [b] "x" (V2{ b, 0 }),
    );
    return (@as(u128, product[1]) << 64) | product[0];
}

/// The carry-less square. With PCLMULQDQ it is the product with itself: on Zen 2 that beats both
/// spreading the bits and PDEP, which upstream uses.
fn carryless_square(a: u64) u128 {
    if (carryless_instruction and !@inComptime()) return carryless_multiply_instruction(a, a);
    return carryless_square_portable(a);
}

/// The carry-less square: the bits of `a` spread to the even positions.
fn carryless_square_portable(a: u64) u128 {
    var x: u128 = a;
    x = (x | x << 32) & 0x0000_0000_FFFF_FFFF_0000_0000_FFFF_FFFF;
    x = (x | x << 16) & 0x0000_FFFF_0000_FFFF_0000_FFFF_0000_FFFF;
    x = (x | x << 8) & 0x00FF_00FF_00FF_00FF_00FF_00FF_00FF_00FF;
    x = (x | x << 4) & 0x0F0F_0F0F_0F0F_0F0F_0F0F_0F0F_0F0F_0F0F;
    x = (x | x << 2) & 0x3333_3333_3333_3333_3333_3333_3333_3333;
    x = (x | x << 1) & 0x5555_5555_5555_5555_5555_5555_5555_5555;
    return x;
}

/// A 128-bit carry-less product modulo x^64 + x^4 + x^3 + x + 1.
fn reduce(product: u128) u64 {
    const low: u64 = @truncate(product);
    const high: u64 = @truncate(product >> 64);
    const spill = (high >> 63) ^ (high >> 61) ^ (high >> 60);
    const folded = high ^ spill;
    return low ^ folded ^ (folded << 1) ^ (folded << 3) ^ (folded << 4);
}

/// The 64x64 carry-less product every field product is built from, for the prover's sums of
/// products that reduce once at the end. Upstream: `mul_wide`.
pub fn multiply_wide(a: u64, b: u64) u128 {
    return carryless_multiply(a, b);
}

/// What ends such a sum: a 128-bit carry-less polynomial modulo the modulus of K.
pub fn reduce_wide(product: u128) u64 {
    return reduce(product);
}

/// `x * value` in K.
fn times_x(value: u64) u64 {
    return (value << 1) ^ ((0 -% (value >> 63)) & modulus_tail);
}

/// `x * value` in E: x lies in K, so it scales every limb.
fn times_x_all(value: E) E {
    const c0 = value.c0;
    const c1 = value.c1;
    const c2 = value.c2;
    return .{ .c0 = times_x(c0), .c1 = times_x(c1), .c2 = times_x(c2) };
}

/// `y * value` in E, with y^3 = y + 1: `(c0 + c1*y + c2*y^2) * y = c2 + (c0 + c2)*y + c1*y^2`.
fn times_y(value: E) E {
    const c0 = value.c0;
    const c1 = value.c1;
    const c2 = value.c2;
    return .{ .c0 = c2, .c1 = c0 ^ c2, .c2 = c1 };
}

comptime {
    // The design is checked before the program runs: x^64 = x^4 + x^3 + x + 1, and y^3 = y + 1.
    @setEvalBranchQuota(100_000);
    assert(times_x(1 << 63) == modulus_tail);
    assert(reduce(@as(u128, 1) << 64) == modulus_tail);
    const y2 = E.y.multiply(E.y);
    assert(y2.equal(.{ .c0 = 0, .c1 = 0, .c2 = 1 }));
    assert(E.y.square().equal(y2));
    assert(y2.multiply(E.y).equal(E.y.add(E.one)));
    assert(E.y.frobenius().equal(y2));
    assert(K.generator.multiply(K.generator).word == 4);
    assert(times_y(E.one).equal(E.y));
    assert(times_y(E.y).equal(y2));
    assert(times_y(y2).equal(E.y.add(E.one)));
    assert(times_x_all(E.y).equal(E.y.multiply(E.generator)));
}

// Independent reference vectors from upstream: (a, b, a * b).
const k_vectors = [_][3]u64{
    .{ 0x01090913877ed8ed, 0x66ab35ac2768468f, 0x50c4519dc383744a },
    .{ 0xa7715ae18f12a3b5, 0x05743059f43fa4f5, 0xeb64cd9cd9cda6df },
    .{ 0xbd3efb4705e79ddd, 0x3aff618604de4ae0, 0xc3d7a95fa9cb59bb },
};

// Independent reference vectors from upstream: (a, b, a * b, a * a).
const e_vectors = [_][4][3]u64{
    .{
        .{ 0x950e87d7f5606615, 0x2c61275c9e6b6cf8, 0x1f00bca0042db923 },
        .{ 0x6dbca290a9eab706, 0x4c10a4fe30cffdda, 0xf26fff4cc4fd394d },
        .{ 0x888a0fc35abaf5f6, 0x68a84cbc132b0649, 0x9fdeaf613003cabe },
        .{ 0x8fba131ad5d46b8c, 0x1c170457f537a805, 0x3632cc098ca15135 },
    },
    .{
        .{ 0x6814a2bc786a6d2d, 0xa26b351e6c8042c5, 0x54760e7fbc051c6c },
        .{ 0xd4c08880a5a4666d, 0x29610ae0eed8f1e7, 0xc34bd8e2fe5213e5 },
        .{ 0x2ad322ebf2f9043b, 0x8ac800aa67154c80, 0x6d0f76651d3c4d0c },
        .{ 0xcf800ef2b83bb43a, 0xefe1c6cd064dd44c, 0x57dc5c7a60e2981b },
    },
    .{
        .{ 0x6c50afb6e9fb123d, 0x6f28d015a2aa0b9d, 0x4e385994ebac94af },
        .{ 0x194f9545adba52ce, 0xc675ce05588f882f, 0x57de8c051d4b7ef2 },
        .{ 0xea6b9f9d23d4a1ff, 0xd82aa6058c431457, 0x5fd4d8fda2f1e74a },
        .{ 0x8f30fe43aa05b396, 0xe3593591eccd9efe, 0x7c5a1b128788c51f },
    },
    .{
        .{ 0xd998efd82733e933, 0x6df216c33f8f3201, 0x11dc6f3fcb57d5d8 },
        .{ 0x8860a84722025e05, 0x33176469aa6ef630, 0x607507ebc5b864d7 },
        .{ 0xfa3a0d66cdfbc1b3, 0xbd47bd3343aad307, 0xdaf50186477f6a77 },
        .{ 0x69c8d8c24f416884, 0x4b597d648a162147, 0x95603a5d95c9512a },
    },
};

/// Operands that drive the reduction's spill: the top bits, all bits, and the modulus tail.
const corners = [_]u64{ 1, std.math.maxInt(u64), 1 << 63, 0xF000_0000_0000_0000, 0x1B };

/// Schoolbook multiply, then bit-by-bit long division by the modulus.
fn reference_multiply(a: u64, b: u64) u64 {
    var product: u128 = 0;
    for (0..64) |bit| {
        if ((a >> @intCast(bit)) & 1 != 0) product ^= @as(u128, b) << @intCast(bit);
    }
    var bit: u32 = 127;
    while (bit >= 64) : (bit -= 1) {
        if ((product >> @intCast(bit)) & 1 != 0) {
            product ^= ((@as(u128, 1) << 64) | modulus_tail) << @intCast(bit - 64);
        }
    }
    return @truncate(product);
}

fn e_from(limbs: [3]u64) E {
    return .{ .c0 = limbs[0], .c1 = limbs[1], .c2 = limbs[2] };
}

test "field: PCLMULQDQ gives the integer-multiply product and square" {
    if (!carryless_instruction) return error.SkipZigTest;
    var state: u64 = 0x2545_F491_4F6C_DD1D;
    for (0..10_000) |_| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        const a = state;
        const b = state *% 0x9E37_79B9_7F4A_7C15;
        try std.testing.expectEqual(carryless_multiply_portable(a, b), carryless_multiply(a, b));
        try std.testing.expectEqual(carryless_square_portable(a), carryless_square(a));
    }
    for (corners) |a| {
        for (corners) |b| {
            const expected = carryless_multiply_portable(a, b);
            try std.testing.expectEqual(expected, carryless_multiply(a, b));
        }
        try std.testing.expectEqual(carryless_square_portable(a), carryless_square(a));
    }
}

test "field: K matches the reference vectors and the schoolbook product" {
    for (k_vectors) |vector| {
        const product = (K{ .word = vector[0] }).multiply(.{ .word = vector[1] });
        try std.testing.expectEqual(vector[2], product.word);
    }

    var operands: [3 * k_vectors.len + corners.len + 40]u64 = undefined;
    var count: u32 = 0;
    for (k_vectors) |vector| {
        for (vector) |word| {
            operands[count] = word;
            count += 1;
        }
    }
    for (corners) |word| {
        operands[count] = word;
        count += 1;
    }
    var state: u64 = 0x9E37_79B9_7F4A_7C15;
    while (count < operands.len) : (count += 1) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        operands[count] = state;
    }

    for (operands) |a| {
        for (operands) |b| {
            const product = (K{ .word = a }).multiply(.{ .word = b });
            try std.testing.expectEqual(reference_multiply(a, b), product.word);
        }
        const a_field: K = .{ .word = a };
        try std.testing.expectEqual(1, a_field.multiply(a_field.invert()).word);
        try std.testing.expectEqual(reference_multiply(a, a), a_field.square().word);
        try std.testing.expectEqual(
            a_field.multiply(K.generator).word,
            a_field.multiply_by_g().word,
        );
        try std.testing.expectEqual(a_field.word, a_field.multiply_by_g().divide_by_g().word);
    }
    try std.testing.expectEqual(0, K.zero.invert().word);
}

test "field: E matches the reference vectors" {
    for (e_vectors) |vector| {
        const a = e_from(vector[0]);
        const b = e_from(vector[1]);
        const c = e_from(vector[2]);
        try std.testing.expect(a.multiply(b).equal(c));
        try std.testing.expect(a.square().equal(e_from(vector[3])));

        const low: E = .{ .c0 = vector[0][0], .c1 = 0, .c2 = 0 };
        const high: E = .{ .c0 = 0, .c1 = 0, .c2 = vector[1][2] };
        const values = [_]E{ a, b, c, low, high };
        for (values) |value| {
            try std.testing.expect(value.multiply(value.invert()).equal(E.one));
            var squared = value;
            for (0..64) |_| squared = squared.square();
            try std.testing.expect(value.frobenius().equal(squared));
            try std.testing.expect(value.multiply(value).equal(value.square()));
        }
        try std.testing.expect(a.power(5).equal(a.square().square().multiply(a)));
        try std.testing.expect(a.power(0).equal(E.one));
        try std.testing.expect(a.multiply_k(.{ .word = vector[1][0] }).equal(
            a.multiply(.{ .c0 = vector[1][0], .c1 = 0, .c2 = 0 }),
        ));
    }
    try std.testing.expect(E.zero.invert().equal(E.zero));
}

test "field: Scaled agrees with the plain product" {
    var scaled: Scaled = undefined;
    for (e_vectors) |vector| {
        const a = e_from(vector[0]);
        scaled.init(a);
        const all: E = .{
            .c0 = std.math.maxInt(u64),
            .c1 = std.math.maxInt(u64),
            .c2 = std.math.maxInt(u64),
        };
        for ([_]E{ e_from(vector[1]), E.y, E.one, E.zero, all }) |value| {
            try std.testing.expect(scaled.multiply(value).equal(a.multiply(value)));
        }
    }
}

test "field: the wide product and its reduction give the product of K" {
    var wide_sum: u128 = 0;
    var reduced_sum: u64 = 0;
    for (k_vectors) |vector| {
        const wide = multiply_wide(vector[0], vector[1]);
        try std.testing.expectEqual(vector[2], reduce_wide(wide));
        wide_sum ^= wide;
        reduced_sum ^= vector[2];
    }
    try std.testing.expectEqual(reduced_sum, reduce_wide(wide_sum));
    for (corners) |a| {
        for (corners) |b| {
            const product = (K{ .word = a }).multiply(.{ .word = b });
            try std.testing.expectEqual(product.word, reduce_wide(multiply_wide(a, b)));
        }
    }
    try std.testing.expectEqual(@as(u128, 1) << 126, multiply_wide(1 << 63, 1 << 63));
}

test "field: powers and sum" {
    var target: [5]E = undefined;
    const base = e_from(e_vectors[0][0]);
    powers(base, &target);
    try std.testing.expect(target[4].equal(base.power(4)));
    try std.testing.expect(sum(target[0..2]).equal(E.one.add(base)));
    try std.testing.expect(sum(target[0..0]).equal(E.zero));
}

test "field: bytes round trip" {
    const a = e_from(e_vectors[1][0]);
    const bytes = a.to_bytes();
    try std.testing.expectEqual(@as(u8, 0x2d), bytes[0]);
    try std.testing.expect(E.from_bytes(&bytes).equal(a));
    const k: K = .{ .word = 0x0102030405060708 };
    try std.testing.expectEqual([8]u8{ 8, 7, 6, 5, 4, 3, 2, 1 }, k.to_bytes());
    try std.testing.expectEqual(k.word, K.from_bytes(&k.to_bytes()).word);
}

fn read_word(bytes: []const u8, index: u64) u64 {
    return std.mem.readInt(u64, bytes[@intCast(index * 8)..][0..8], .little);
}

fn read_element(bytes: []const u8, index: u64) E {
    return .{
        .c0 = read_word(bytes, 3 * index),
        .c1 = read_word(bytes, 3 * index + 1),
        .c2 = read_word(bytes, 3 * index + 2),
    };
}

test "field: K matches upstream on the bulk vectors" {
    const gpa = std.testing.allocator;
    const bytes = try vectors.read(gpa, "generated/primitives/field/k.bin");
    defer gpa.free(bytes);

    const record_words = 5;
    try std.testing.expectEqual(0, bytes.len % (record_words * 8));
    const records = bytes.len / (record_words * 8);
    try std.testing.expectEqual(8 * 8 + 4096, records);
    for (0..records) |record| {
        const a: K = .{ .word = read_word(bytes, record * record_words) };
        const b: K = .{ .word = read_word(bytes, record * record_words + 1) };
        const base = record * record_words;
        try std.testing.expectEqual(read_word(bytes, base + 2), a.multiply(b).word);
        try std.testing.expectEqual(read_word(bytes, base + 3), a.square().word);
        try std.testing.expectEqual(read_word(bytes, base + 4), a.invert().word);
    }
}

test "field: E matches upstream on the bulk vectors" {
    const gpa = std.testing.allocator;
    const bytes = try vectors.read(gpa, "generated/primitives/field/e.bin");
    defer gpa.free(bytes);

    // Records of seven elements: a, b, a * b, a * a, a^-1, a * K(b.c0), a^(b.c1).
    const record_elements = 7;
    try std.testing.expectEqual(0, bytes.len % (record_elements * e_bytes));
    const records = bytes.len / (record_elements * e_bytes);
    try std.testing.expectEqual(2 * 8 * 8 + 4096, records);
    var scaled: Scaled = undefined;
    for (0..records) |record| {
        const base = record * record_elements;
        const a = read_element(bytes, base);
        const b = read_element(bytes, base + 1);
        const product = read_element(bytes, base + 2);
        try std.testing.expect(a.multiply(b).equal(product));
        try std.testing.expect(b.multiply(a).equal(product));
        try std.testing.expect(a.square().equal(read_element(bytes, base + 3)));
        try std.testing.expect(a.invert().equal(read_element(bytes, base + 4)));
        const scaled_by_k = a.multiply_k(.{ .word = b.c0 });
        try std.testing.expect(scaled_by_k.equal(read_element(bytes, base + 5)));
        try std.testing.expect(a.power(b.c1).equal(read_element(bytes, base + 6)));
        if (record % 64 == 0) {
            scaled.init(a);
            try std.testing.expect(scaled.multiply(b).equal(product));
        }
    }
}
