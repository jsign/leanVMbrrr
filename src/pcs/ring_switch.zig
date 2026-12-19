//! Ring switching (Annex A): a claim on the bits of the packed witness, at an E point, becomes a
//! claim on the packed K words against a transparent E-valued weight.
//!
//! A claim on `q_keccak`, `2^n` words of 64 bits each, is its 64 bit slices at a suffix point
//! `r`, `s_hat_v[i] = sum_y eq(r, y) bit_i(q[y])`, which the caller has sent and checked. Their
//! tensor-algebra transpose is 192 K elements `t_w` (`transpose_s_hat`). After the challenges of
//! an F_2-linear map `Phi: E -> E` (`coordinate_weights`), the claim is
//!
//!     sum_y Phi(eq(r, y)) q[y] = sum_w Phi(b_w) t_w
//!
//! over the coordinate basis `b_w` of E: a weighted claim on the packed words, which the stacked
//! opening proves. A nonzero error in the slices survives with probability at most `2 / |E|`.
//!
//! Upstream: `crates/prover/pcs/src/ring_switch.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const Arena = @import("../memory/arena.zig");
const primitives_field = @import("../primitives/field.zig");
const bit_fold = @import("../primitives/bit_fold.zig");
const multilinear = @import("../primitives/multilinear.zig");
const assert = stdx.assert;
const K = field.K;
const E = field.E;
const BitFold = bit_fold.BitFold;

/// The degree of E over F_2. Upstream: `DEGREE_E`.
pub const degree_e = 192;
/// The challenges of the batching map: `f_0..f_7`, then `g_0..g_7`. Upstream: `MAP_CHALLENGES`.
pub const map_challenges = 16;
/// Each stage of the map takes half of the challenges.
const stage_challenges = map_challenges / 2;
/// The fewest variables the low table of a `RingFold` takes. Upstream: the `max(4)` of `new`.
const fold_low_variables_min = 4;

comptime {
    assert(degree_e == 8 * @sizeOf(E));
    assert(stage_challenges * stage_challenges == 64);
}

/// The coordinate basis element `b_w = x^i y^j`, `w = 64 j + i`.
fn basis_element(w: u32) E {
    assert(w < degree_e);
    const result = primitives_field.basis_element(w);
    assert(@popCount(result.c0) + @popCount(result.c1) + @popCount(result.c2) == 1);
    return result;
}

/// `Phi(b_w)` for every coordinate basis element `b_w = x^i y^j` of E, `w = 64 j + i` (the order
/// of `transpose_s_hat`), where
///
///     Psi(v) = sum_(b<8) g_b v^(2^b),    Phi(v) = sum_(p<8) f_p Psi(v)^(2^(8p)).
///
/// `Phi` is F_2-linear, so `sum_w Phi(b_w) t_w = sum_j x^j Phi(y_j)` for the row view `y` and the
/// column view `t` of the same tensor-algebra element. Upstream: `coordinate_weights`.
pub fn coordinate_weights(challenges: *const [map_challenges]E, target: *[degree_e]E) void {
    for (target, 0..) |*weight, w| weight.* = apply_map(basis_element(@intCast(w)), challenges);
    // The map is F_2-linear.
    const sum = basis_element(0).add(basis_element(degree_e - 1));
    assert(apply_map(sum, challenges).equal(target[0].add(target[degree_e - 1])));
    assert(apply_map(E.zero, challenges).equal(E.zero));
}

/// `Phi(value)` of `coordinate_weights`, stage by stage. Upstream: `apply_map`.
fn apply_map(value: E, challenges: *const [map_challenges]E) E {
    const f = challenges[0..stage_challenges];
    const g = challenges[stage_challenges..];
    var frobenius = value;
    var psi = E.zero;
    for (g) |g_b| {
        psi = psi.add(g_b.multiply(frobenius));
        frobenius = frobenius.square();
    }
    var phi = E.zero;
    for (f) |f_p| {
        phi = phi.add(f_p.multiply(psi));
        for (0..stage_challenges) |_| psi = psi.square();
    }
    if (value.equal(E.zero)) assert(phi.equal(E.zero));
    return phi;
}

/// The rectangular tensor-algebra transpose: the row view `s_hat_v` of a `K (x) E` element, 64 E
/// elements, to its column view, 192 K elements: bit `i` of `s_hat_u[w]` is bit `w` of
/// `s_hat_v[i]`. Upstream: `transpose_s_hat`.
pub fn transpose_s_hat(s_hat_v: *const [64]E) [degree_e]K {
    var s_hat_u: [degree_e]K = @splat(K.zero);
    var ones: u32 = 0;
    for (s_hat_v, 0..) |element, i| {
        const limbs = primitives_field.to_limbs(element);
        for (limbs, 0..) |word, limb| {
            var bits = word;
            ones += @popCount(bits);
            while (bits != 0) : (bits &= bits - 1) {
                s_hat_u[64 * limb + @ctz(bits)].word |= @as(u64, 1) << @intCast(i);
            }
        }
    }
    var ones_after: u32 = 0;
    for (s_hat_u) |word| ones_after += @popCount(word.word);
    assert(ones_after == ones);
    assert(s_hat_u[0].word & 1 == s_hat_v[0].c0 & 1);
    return s_hat_u;
}

/// A ring claim's weight `Phi(eq(point, y))` over its suffix domain, `Phi` an F_2-linear map
/// given by its images of the coordinate basis, the claim's batching scalar included.
/// Upstream: `RingWeight`.
pub const RingWeight = struct {
    phi: [degree_e]E,
    point: []const E,

    /// `Phi(value)`.
    pub fn apply(weight: *const RingWeight, value: E) E {
        assert(weight.point.len <= multilinear.variables_max);
        var result = E.zero;
        for (primitives_field.to_limbs(value), 0..) |word, limb| {
            var bits = word;
            while (bits != 0) : (bits &= bits - 1) {
                result = result.add(weight.phi[64 * limb + @ctz(bits)]);
            }
        }
        if (value.equal(E.one)) assert(result.equal(weight.phi[0]));
        return result;
    }
};

/// `Phi(eq(point, y))` ready to be written out: `eq` as a low and a high table, `Phi` as a bit
/// fold of the products. The low table, along which `add_chunk` runs, takes half the point's
/// variables, and at least four. Upstream: `RingFold`.
pub const RingFold = struct {
    eq_low: []const E,
    eq_high: []const E,
    fold: BitFold,

    /// What a fold over `variables` reads, in memory the caller pushes.
    pub const Memory = struct {
        eq_low: []E,
        eq_high: []E,
        tables: []bit_fold.Table,

        pub fn push(arena: *Arena, variables: u32) Memory {
            assert(variables <= multilinear.variables_max);
            const low = low_variables(variables);
            const result: Memory = .{
                .eq_low = arena.push(E, @as(u64, 1) << @intCast(low)),
                .eq_high = arena.push(E, @as(u64, 1) << @intCast(variables - low)),
                .tables = arena.push(bit_fold.Table, degree_e / 8),
            };
            assert(result.eq_low.len * result.eq_high.len == @as(u64, 1) << @intCast(variables));
            return result;
        }

        /// The bytes `push` pushes.
        pub fn bytes(variables: u32) u64 {
            assert(variables <= multilinear.variables_max);
            const low = low_variables(variables);
            const align_bytes = Arena.alignment_bytes;
            const element: u64 = @sizeOf(E);
            const result = std.mem.alignForward(u64, element << @intCast(low), align_bytes) +
                std.mem.alignForward(u64, element << @intCast(variables - low), align_bytes) +
                std.mem.alignForward(u64, @sizeOf(bit_fold.Table) * (degree_e / 8), align_bytes);
            assert(result > 0);
            return result;
        }
    };

    fn low_variables(variables: u32) u32 {
        const result = @min(@max(variables / 2, fold_low_variables_min), variables);
        assert(result <= variables);
        assert(result >= @min(variables, fold_low_variables_min));
        return result;
    }

    pub fn init(
        target: *RingFold,
        memory: *const Memory,
        phi: *const [degree_e]E,
        point: []const E,
    ) void {
        const low = low_variables(@intCast(point.len));
        assert(memory.eq_low.len == @as(u64, 1) << @intCast(low));
        assert(memory.eq_high.len == @as(u64, 1) << @intCast(point.len - low));
        multilinear.eq_table_serial(point[0..low], memory.eq_low);
        multilinear.eq_table_serial(point[low..], memory.eq_high);
        target.eq_low = memory.eq_low;
        target.eq_high = memory.eq_high;
        target.fold.init(memory.tables, phi);
    }

    /// `out[j] += Phi(eq(point, start + j))`.
    pub fn add_chunk(fold: *const RingFold, start: u64, out: []E) void {
        const block_len = fold.eq_low.len;
        assert(start + out.len <= block_len * fold.eq_high.len);
        var done: u64 = 0;
        while (done < out.len) {
            const index = start + done;
            const low = index % block_len;
            const length = @min(block_len - low, out.len - done);
            const e_high = fold.eq_high[@intCast(index / block_len)];
            const targets = out[@intCast(done)..][0..@intCast(length)];
            for (targets, fold.eq_low[@intCast(low)..][0..@intCast(length)]) |*slot, e_low| {
                slot.* = slot.add(fold.fold.fold_row(&e_low.multiply(e_high).to_bytes()));
            }
            done += length;
        }
        assert(done == out.len);
    }
};

const testing = @import("../primitives/testing.zig");

// Upstream: `rect_transpose_bit_relation`.
test "pcs: the rectangular transpose moves bit (i, w) to (w, i)" {
    var state: u64 = 1;
    var s_hat_v: [64]E = undefined;
    for (&s_hat_v) |*value| value.* = testing.next_element(&state);
    const s_hat_u = transpose_s_hat(&s_hat_v);
    for (0..64) |i| {
        for (0..degree_e) |w| {
            const bit = primitives_field.bit_at(s_hat_v[i], @intCast(w));
            try std.testing.expectEqual(@as(u64, bit), (s_hat_u[w].word >> @intCast(i)) & 1);
        }
    }
}

// Upstream: `ring_fold_writes_phi_of_eq`. The written-out ring weight is `Phi` applied to every
// `eq` entry, at any start.
test "pcs: a ring fold writes Phi of the eq table" {
    const gpa = std.testing.allocator;
    var arena: Arena = undefined;
    try arena.init(.{ .bytes = testing.arena_bytes });
    defer arena.deinit();
    var state: u64 = 0xdec0_de01_2345_6789;
    for ([_]u32{ 0, 3, 10 }) |variables| {
        const mark = arena.mark();
        defer arena.release(mark);
        var weight: RingWeight = undefined;
        for (&weight.phi) |*value| value.* = testing.next_element(&state);
        const point = arena.push(E, variables);
        for (point) |*value| value.* = testing.next_element(&state);
        weight.point = point;
        const want = try gpa.alloc(E, @as(u64, 1) << @intCast(variables));
        defer gpa.free(want);
        multilinear.eq_table_serial(point, want);
        for (want) |*value| value.* = weight.apply(value.*);

        var fold: RingFold = undefined;
        const memory = RingFold.Memory.push(&arena, variables);
        fold.init(&memory, &weight.phi, point);
        for ([_]u64{ 0, want.len / 3 }) |start| {
            const got = arena.push(E, want.len - start);
            @memset(got, E.zero);
            fold.add_chunk(start, got);
            try testing.expect_elements(want[@intCast(start)..], got);
        }
    }
}

// Upstream: `column_weights_match_the_row_side_linearized_map`. Weighting the column view by
// `coordinate_weights` equals applying `Phi` to the row view and combining with `x^j`.
test "pcs: the column weights match the row-side linearized map" {
    var state: u64 = 0xF00D_BEEF_1234_5678;
    for (0..4) |_| {
        var challenges: [map_challenges]E = undefined;
        for (&challenges) |*value| value.* = testing.next_element(&state);
        var s_hat_v: [64]E = undefined;
        for (&s_hat_v) |*value| value.* = testing.next_element(&state);
        var weights: [degree_e]E = undefined;
        coordinate_weights(&challenges, &weights);
        var left = E.zero;
        for (transpose_s_hat(&s_hat_v), weights) |t, weight| left = left.add(weight.multiply_k(t));
        var right = E.zero;
        var x_power = E.one;
        for (s_hat_v) |y| {
            right = right.add(x_power.multiply(apply_map(y, &challenges)));
            x_power = x_power.multiply(E.generator);
        }
        try std.testing.expect(left.equal(right));
    }
}

// Upstream: `map_expands_to_its_coefficients`. The two-stage evaluation against the expanded
// form `sum_k C_k v^(2^k)` with `C_(8p+b) = f_p g_b^(2^(8p))`.
test "pcs: the map expands to its Frobenius coefficients" {
    var state: u64 = 0x1234_5678_9abc_def0;
    for (0..4) |_| {
        var challenges: [map_challenges]E = undefined;
        for (&challenges) |*value| value.* = testing.next_element(&state);
        const value = testing.next_element(&state);
        var expanded = E.zero;
        var frobenius = value;
        for (0..64) |k| {
            var g_b = challenges[stage_challenges + k % 8];
            for (0..8 * (k / 8)) |_| g_b = g_b.square();
            expanded = expanded.add(challenges[k / 8].multiply(g_b).multiply(frobenius));
            frobenius = frobenius.square();
        }
        try std.testing.expect(apply_map(value, &challenges).equal(expanded));
    }
}
