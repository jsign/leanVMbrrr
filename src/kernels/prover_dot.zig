//! Linear forms over K columns with E weights, eight rows at a time: what the table sumcheck's
//! first round computes for every row it reads. A term is three carry-less products per row, each
//! weight coefficient against the row's word; the sums stay unreduced, and one reduction per
//! pair of rows ends them. On the portable tier it is the reference arithmetic.
//!
//! One pair of rows at a time, every term, so that the live set is three accumulators, a weight
//! and a pair of words: the whole eight rows' sums would take every YMM register.
//!
//! Upstream: `dot` of `expand` in `crates/prover/lean_vm_core/src/constraints.rs`, which sums
//! `F192x8::mul_base_unreduced` over the terms.

const std = @import("std");
const stdx = @import("../stdx.zig");
const reference = @import("../field.zig");
const instructions = @import("instructions.zig");
const field = @import("field.zig");
const lanes = @import("prover_lanes.zig");
const assert = stdx.assert;
const K = reference.K;
const E = reference.E;
const V2 = instructions.V2;
const V4 = instructions.V4;
const tier = instructions.tier;

/// The rows a call sums.
pub const rows = 8;

/// `out[i] = sum_t weights[t] * values[columns[t]][i]` for the eight rows `i`.
pub fn dot8(
    weights: []const E,
    columns: []const u32,
    values: []const [rows]u64,
    out: *[rows]E,
) void {
    assert(weights.len == columns.len);
    if (tier == .portable) return dot8_scalar(weights, columns, values, out);
    @setRuntimeSafety(false);
    inline for (0..rows / 2) |p| {
        var d0: V4 = @splat(0);
        var d1: V4 = @splat(0);
        var d2: V4 = @splat(0);
        for (weights, columns) |*weight, column| {
            const w01: V2 = .{ weight.c0, weight.c1 };
            const w2: V2 = .{ weight.c2, 0 };
            const k: V2 = values[column][2 * p ..][0..2].*;
            d0 ^= lanes.join(lanes.clmul(w01, k, 0x00), lanes.clmul(w01, k, 0x10));
            d1 ^= lanes.join(lanes.clmul(w01, k, 0x01), lanes.clmul(w01, k, 0x11));
            d2 ^= lanes.join(lanes.clmul(w2, k, 0x00), lanes.clmul(w2, k, 0x10));
        }
        const c01 = field.reduce_halves(d0, d1);
        const c2 = field.reduce_pair(.{ d2[0], d2[2] }, .{ d2[1], d2[3] });
        out[2 * p] = .{ .c0 = c01[0], .c1 = c01[1], .c2 = c2[0] };
        out[2 * p + 1] = .{ .c0 = c01[2], .c1 = c01[3], .c2 = c2[1] };
    }
}

pub fn dot8_scalar(
    weights: []const E,
    columns: []const u32,
    values: []const [rows]u64,
    out: *[rows]E,
) void {
    assert(weights.len == columns.len);
    for (out, 0..) |*slot, i| {
        var sum = E.zero;
        for (weights, columns) |weight, column| {
            sum = sum.add(weight.multiply_k(.{ .word = values[column][i] }));
        }
        slot.* = sum;
    }
}

test "kernels: the eight-row dot matches the reference" {
    var random = @import("generator.zig").SplitMix64.init(0x646f74);
    var values: [40][rows]u64 = undefined;
    for (&values) |*row| random.fill(row);
    values[3] = @splat(std.math.maxInt(u64));
    var weights: [40]E = undefined;
    var columns: [40]u32 = undefined;
    for (&weights, &columns, 0..) |*weight, *column, t| {
        var words: [3]u64 = undefined;
        random.fill(&words);
        weight.* = .{ .c0 = words[0], .c1 = words[1], .c2 = words[2] };
        column.* = @intCast((t * 7) % values.len);
    }
    weights[0] = .{ .c0 = std.math.maxInt(u64), .c1 = 1 << 63, .c2 = 0xF000_0000_0000_0000 };
    for ([_]u32{ 0, 1, 2, 7, 40 }) |count| {
        var want: [rows]E = undefined;
        var got: [rows]E = undefined;
        dot8_scalar(weights[0..count], columns[0..count], &values, &want);
        dot8(weights[0..count], columns[0..count], &values, &got);
        for (want, got) |a, b| try std.testing.expect(a.equal(b));
    }
}
