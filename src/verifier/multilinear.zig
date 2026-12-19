//! Multilinear and stacking helpers.
//!
//! Upstream: `crates/verifier/src/multilinear.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const verifier = @import("verifier.zig");
const assert = stdx.assert;
const E = field.E;
const K = field.K;
const Scaled = field.Scaled;
const Error = verifier.Error;

/// A multiplier goes through `Scaled` once it multiplies this many values, which repays the
/// table. Upstream: the bound of `Scaler::new`.
const scaled_uses_min = 256;

/// A block of the stack spans fewer than `2^size_classes` words.
const size_classes = 48;

/// `eq(i, point)` for every index `i`, LSB-first, at one product per entry:
/// `v * (1 + r) = v + v * r`.
pub fn eq_kernel(point: []const E, target: []E) void {
    assert(point.len < 32);
    assert(target.len == @as(u64, 1) << @intCast(point.len));
    target[0] = E.one;
    for (point, 0..) |r, k| {
        const half = @as(u64, 1) << @intCast(k);
        const values = target[0..@intCast(2 * half)];
        if (half >= scaled_uses_min) {
            eq_kernel_step_scaled(values, r);
        } else {
            eq_kernel_step_plain(values, r);
        }
    }
}

/// The low half holds the kernel of the coordinates before `r`, and the high half takes it
/// times `r`.
fn eq_kernel_step_plain(values: []E, r: E) void {
    assert(values.len >= 2);
    assert(values.len % 2 == 0);
    const half = values.len / 2;
    for (values[0..half], values[half..]) |*low, *high| {
        high.* = low.multiply(r);
        low.* = low.add(high.*);
    }
}

fn eq_kernel_step_scaled(values: []E, r: E) void {
    assert(values.len >= 2 * scaled_uses_min);
    assert(values.len % 2 == 0);
    var scaled: Scaled = undefined;
    scaled.init(r);
    const half = values.len / 2;
    for (values[0..half], values[half..]) |*low, *high| {
        high.* = scaled.multiply(low.*);
        low.* = low.add(high.*);
    }
}

/// The multilinear of the values `mle` at an LSB-first `point`. `scratch` holds as many
/// elements as `mle`.
pub fn multilinear_eval(
    comptime T: type,
    options: struct { mle: []const T, point: []const E, scratch: []E },
) Error!E {
    comptime assert(T == E or T == K);
    const mle = options.mle;
    const point = options.point;
    if (point.len >= 64) return error.MultilinearSize;
    if (mle.len != @as(u64, 1) << @intCast(point.len)) return error.MultilinearSize;
    assert(options.scratch.len >= mle.len);

    const current = options.scratch[0..mle.len];
    for (current, mle) |*slot, value| slot.* = if (T == E) value else E.from_k(value);
    var length: u64 = mle.len;
    for (point) |r| {
        const values = current[0..@intCast(length)];
        if (length / 2 >= scaled_uses_min) fold_scaled(values, r) else fold_plain(values, r);
        length /= 2;
    }
    assert(length == 1);
    return current[0];
}

/// `values[i] = values[2i] + r * (values[2i] + values[2i + 1])`, over the first half.
fn fold_plain(values: []E, r: E) void {
    assert(values.len >= 2);
    assert(values.len % 2 == 0);
    for (0..values.len / 2) |i| {
        const even = values[2 * i];
        values[i] = even.add(even.add(values[2 * i + 1]).multiply(r));
    }
}

fn fold_scaled(values: []E, r: E) void {
    assert(values.len >= 2 * scaled_uses_min);
    assert(values.len % 2 == 0);
    var scaled: Scaled = undefined;
    scaled.init(r);
    for (0..values.len / 2) |i| {
        const even = values[2 * i];
        values[i] = even.add(scaled.multiply(even.add(values[2 * i + 1])));
    }
}

pub fn log2_ceil(value: u64) u32 {
    const result = stdx.log2_ceil(value);
    assert(result <= 64);
    return result;
}

pub fn log2_strict(value: u64) Error!u32 {
    const result = stdx.log2_exact(value) orelse return error.NotPowerOfTwo;
    assert(result < 64);
    return result;
}

/// `eq(left, right)`, which is symmetric.
pub fn eq_eval(left: []const E, right: []const E) E {
    assert(left.len == right.len);
    var result = E.one;
    for (left, right) |x, y| result = result.multiply(E.one.add(x).add(y));
    return result;
}

/// The inner product, which is symmetric.
pub fn dot(left: []const E, right: []const E) E {
    assert(left.len == right.len);
    var result = E.zero;
    for (left, right) |x, y| result = result.add(x.multiply(y));
    return result;
}

/// `pad_n(point)`, the multilinear extension of `[z >= n]`, `n <= 2^len(point)`.
pub fn padding_weight(point: []const E, n: u64) E {
    assert(point.len < 64);
    assert(n <= @as(u64, 1) << @intCast(point.len));
    var low = E.one;
    for (point, 0..) |r, k| {
        // `1 + bit(k)`, with the bit of `n` in K.
        const flipped = bit_of(n, @intCast(k)).add(E.one);
        low = flipped.multiply(r).add(flipped.add(r).multiply(low));
    }
    return bit_of(n, @intCast(point.len)).add(E.one).multiply(low);
}

fn bit_of(value: u64, bit: u32) E {
    assert(bit < 64);
    const result: E = .{ .c0 = (value >> @intCast(bit)) & 1, .c1 = 0, .c2 = 0 };
    assert(result.c0 <= 1);
    return result;
}

/// The multilinear of `[1, g, g^2, ...]` at an LSB-first point.
pub fn index_mle(point: []const E) E {
    assert(point.len < 64);
    var result = E.one;
    var generator_power = E.generator;
    for (point) |challenge| {
        result = result.multiply(E.one.add(challenge.multiply(E.one.add(generator_power))));
        generator_power = generator_power.square();
    }
    return result;
}

/// A polynomial at `point`, by Horner over its coefficients, constant first.
pub fn poly_eval(coefficients: []const E, point: E) E {
    var result = E.zero;
    var index = coefficients.len;
    while (index > 0) {
        index -= 1;
        result = result.multiply(point).add(coefficients[index]);
    }
    assert(index == 0);
    if (coefficients.len == 1) assert(result.equal(coefficients[0]));
    return result;
}

/// Where something sits in the stacked cube: a claim's point fills the low `variables`
/// coordinates, the bits of `index` fixing the rest.
pub const Placement = struct {
    variables: u32,
    index: u64,

    /// The point of the whole stack: `point`, then the bits of the index above the window.
    pub fn stack_point(placement: Placement, point: []const E, target: []E) void {
        assert(placement.variables < 64);
        assert(point.len == placement.variables);
        assert(target.len >= point.len);
        @memcpy(target[0..point.len], point);
        selector_point(placement.index >> @intCast(placement.variables), target[point.len..]);
    }

    /// The eq weight of the coordinates above the window.
    pub fn eq_above(placement: Placement, point: []const E) E {
        assert(placement.variables < 64);
        assert(point.len >= placement.variables);
        assert(point.len - placement.variables < 64);
        const selector = placement.index >> @intCast(placement.variables);
        var result = E.one;
        for (point[placement.variables..], 0..) |y, bit| {
            result = result.multiply(E.one.add(bit_of(selector, @intCast(bit))).add(y));
        }
        return result;
    }
};

/// Blocks of `2^size` laid end to end, largest first, ties by index: their offsets, and the
/// total's `log2`, rounded up.
pub fn stack_offsets(sizes: []const u32, offsets: []u64) u32 {
    assert(sizes.len == offsets.len);
    assert(sizes.len < 1 << 15);
    // The blocks of one size are laid in index order, so each size class is one run: count the
    // classes, lay the runs out largest first, then hand each block the next place of its run.
    var runs: [size_classes]u64 = @splat(0);
    for (sizes) |size| {
        assert(size < size_classes);
        runs[size] += 1;
    }
    var total: u64 = 0;
    for (0..size_classes) |step| {
        const size = size_classes - 1 - step;
        const count = runs[size];
        runs[size] = total;
        total += count << @intCast(size);
    }
    for (sizes, offsets) |size, *offset| {
        offset.* = runs[size];
        runs[size] += @as(u64, 1) << @intCast(size);
    }
    assert(total < 1 << 63);
    return log2_ceil(total);
}

/// The bits of `selector`, low first, as a point.
pub fn selector_point(selector: u64, target: []E) void {
    assert(target.len < 64);
    for (target, 0..) |*slot, bit| slot.* = bit_of(selector, @intCast(bit));
    if (target.len > 0) assert(target[0].c0 == selector & 1);
}

fn test_element(state: *u64) E {
    var limbs: [3]u64 = undefined;
    for (&limbs) |*limb| {
        state.* ^= state.* << 13;
        state.* ^= state.* >> 7;
        state.* ^= state.* << 17;
        limb.* = state.*;
    }
    return .{ .c0 = limbs[0], .c1 = limbs[1], .c2 = limbs[2] };
}

test "verifier: the eq kernel is eq at every index, on both sides of the table switch" {
    const gpa = std.testing.allocator;
    var state: u64 = 0x9E37_79B9_7F4A_7C15;
    var point: [10]E = undefined;
    for (&point) |*coordinate| coordinate.* = test_element(&state);
    const kernel = try gpa.alloc(E, 1 << point.len);
    defer gpa.free(kernel);
    eq_kernel(&point, kernel);

    var bits: [point.len]E = undefined;
    for ([_]u64{ 0, 1, 2, 255, 256, 257, 700, 1023 }) |index| {
        selector_point(index, &bits);
        try std.testing.expect(kernel[index].equal(eq_eval(&bits, &point)));
    }
    try std.testing.expect(field.sum(kernel).equal(E.one));

    // The multilinear of the kernel's own table at the point is the sum of its squares, and
    // a table of one value is that value.
    const scratch = try gpa.alloc(E, kernel.len);
    defer gpa.free(scratch);
    const folded = try multilinear_eval(E, .{ .mle = kernel, .point = &point, .scratch = scratch });
    try std.testing.expect(folded.equal(dot(kernel, kernel)));
    const single = [_]K{.{ .word = 7 }};
    const value = try multilinear_eval(K, .{ .mle = &single, .point = &.{}, .scratch = scratch });
    try std.testing.expect(value.equal(.{ .c0 = 7, .c1 = 0, .c2 = 0 }));
    try std.testing.expectError(
        error.MultilinearSize,
        multilinear_eval(E, .{ .mle = kernel[0..3], .point = point[0..2], .scratch = scratch }),
    );
}

test "verifier: stack_offsets lays blocks largest first, ties by index" {
    const sizes = [_]u32{ 2, 5, 0, 5, 3, 0 };
    var offsets: [sizes.len]u64 = undefined;
    const total_log = stack_offsets(&sizes, &offsets);
    try std.testing.expectEqualSlices(u64, &.{ 72, 0, 76, 32, 64, 77 }, &offsets);
    try std.testing.expectEqual(7, total_log);
    try std.testing.expectEqual(0, stack_offsets(&.{}, &.{}));
    try std.testing.expectEqual(error.NotPowerOfTwo, log2_strict(12));
    try std.testing.expectEqual(5, try log2_strict(32));
}

test "verifier: a placed point is the point, then the selector above it" {
    var state: u64 = 0x2545_F491_4F6C_DD1D;
    var x: [9]E = undefined;
    for (&x) |*coordinate| coordinate.* = test_element(&state);
    const placement: Placement = .{ .variables = 4, .index = 0b10110 << 4 };
    var stacked: [x.len]E = undefined;
    placement.stack_point(x[2..6], &stacked);
    try std.testing.expect(stacked[4].equal(E.zero));
    try std.testing.expect(stacked[5].equal(E.one));
    const split = eq_eval(x[2..6], x[0..4]).multiply(placement.eq_above(&x));
    try std.testing.expect(eq_eval(&stacked, &x).equal(split));
}

test "verifier: padding_weight is the indicator of the rows past n on the cube" {
    var bits: [3]E = undefined;
    for (0..9) |n| {
        for (0..8) |z| {
            selector_point(z, &bits);
            const expected = if (z >= n) E.one else E.zero;
            try std.testing.expect(padding_weight(&bits, n).equal(expected));
        }
    }
    // `index_mle` on the cube is the power of the generator, and `poly_eval` is Horner.
    selector_point(5, &bits);
    try std.testing.expect(index_mle(&bits).equal(E.generator.power(5)));
    const coefficients = [_]E{ E.one, E.zero, E.generator };
    const y: E = .{ .c0 = 0, .c1 = 1, .c2 = 0 };
    const expected = E.one.add(E.generator.multiply(y.square()));
    try std.testing.expect(poly_eval(&coefficients, y).equal(expected));
}
