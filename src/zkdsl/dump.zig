//! A `CompiledProgram` as the bytes `oracle/src/bin/vm.rs` writes (`program.bin`), the format
//! `isa/dump.zig` loads: what the compiler's tests compare with upstream's programs.
//!
//! Upstream: `program_bytes` of `oracle/src/dump.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const isa = @import("../isa/isa.zig");
const assert = stdx.assert;

const record_words = 12;

fn put(writer: *std.Io.Writer, value: u32) std.Io.Writer.Error!void {
    assert(@sizeOf(@TypeOf(value)) == 4);
    assert(writer.end <= writer.buffer.len);
    try writer.writeInt(u32, value, .little);
}

/// The bytes `program_bytes` writes for `compiled`.
pub fn write_program(
    writer: *std.Io.Writer,
    compiled: *const isa.CompiledProgram,
) std.Io.Writer.Error!void {
    assert(writer.end <= writer.buffer.len);
    try put(writer, @intCast(compiled.prog.len));
    try put(writer, compiled.main_frame);
    try put(writer, @intCast(compiled.hints.len));
    try put(writer, @intCast(compiled.names.len));
    for (compiled.names) |name| {
        try put(writer, @intCast(name.len));
        try writer.writeAll(name);
    }
    for (compiled.prog) |*op| {
        for (op_record(op)) |word| try put(writer, word);
    }
    // The arm sizes follow the hints, each `alloc_arm`'s in pc order.
    var arm_sizes: u32 = 0;
    for (0..compiled.prog.len) |pc| {
        for (compiled.hints_at(@intCast(pc))) |*hint| {
            for (hint_record(@intCast(pc), hint, arm_sizes)) |word| try put(writer, word);
            if (hint.* == .alloc_arm) arm_sizes += @intCast(hint.alloc_arm.sizes.len);
        }
    }
    try put(writer, arm_sizes);
    for (compiled.hints) |*hint| {
        if (hint.* != .alloc_arm) continue;
        for (hint.alloc_arm.sizes) |size| try put(writer, size);
    }
    assert(compiled.hint_starts.len == compiled.prog.len + 1);
}

/// The sizes of the `alloc_arm` hints' arms.
fn arm_sizes_count(compiled: *const isa.CompiledProgram) u64 {
    var result: u64 = 0;
    for (compiled.hints) |*hint| {
        if (hint.* == .alloc_arm) result += hint.alloc_arm.sizes.len;
    }
    assert(result <= std.math.maxInt(u32));
    return result;
}

/// The size of `write_program`'s output.
pub fn program_bytes_count(compiled: *const isa.CompiledProgram) u64 {
    assert(compiled.hint_starts.len == compiled.prog.len + 1);
    var result: u64 = 16 + 4 * record_words * (@as(u64, compiled.prog.len) + compiled.hints.len);
    for (compiled.names) |name| result += 4 + name.len;
    result += 4 + 4 * arm_sizes_count(compiled);
    assert(result >= 16);
    return result;
}

fn op_record(op: *const isa.Op) [record_words]u32 {
    assert(@backingInt(std.meta.activeTag(op.*)) <= 5);
    var r: [record_words]u32 = @splat(0);
    switch (op.*) {
        .xor => |t| r[0..4].* = .{ 0, t.a, t.b, t.c },
        .mul => |t| r[0..4].* = .{ 1, t.a, t.b, t.c },
        .set => |s| r[0..6].* = .{ 2, s.o, low(s.k.c0), high(s.k.c0), low(s.k.c1), high(s.k.c1) },
        .deref => |d| r[0..5].* = .{ 3, d.o1, d.o2, d.o3, @backingInt(d.mode) },
        .jump => |j| r[0..4].* = .{ 4, j.oc, j.od, j.of },
        .keccak => |k| {
            r[0..9].* = .{ 5, k.m[0], k.m[1], k.m[2], k.m[3], k.tail, k.b8, k.cap, k.out };
            r[9..11].* = .{ @intFromBool(k.in_odd), @intFromBool(k.out_odd) };
            r[11] = @backingInt(k.out_cells);
        },
    }
    assert(r[0] <= 5);
    return r;
}

fn low(value: u64) u32 {
    assert(@as(u64, @as(u32, @truncate(value))) == value & 0xFFFF_FFFF);
    assert(value <= std.math.maxInt(u64));
    return @truncate(value);
}

fn high(value: u64) u32 {
    assert(@as(u64, @as(u32, @truncate(value >> 32))) == value >> 32);
    assert(value <= std.math.maxInt(u64));
    return @truncate(value >> 32);
}

fn bits(dest: isa.BitsDest) [2]u32 {
    assert(dest == .stack or dest == .heap);
    assert(@backingInt(std.meta.activeTag(dest)) <= 1);
    return switch (dest) {
        .stack => |offset| .{ 0, offset },
        .heap => |offset| .{ 1, offset },
    };
}

/// A hint's record: its pc, its kind (its tag, in upstream's `RHint` order), its fields. An
/// `alloc_arm` names its sizes by count and by the index of the first, `arm_sizes` here.
fn hint_record(pc: u32, hint: *const isa.RHint, arm_sizes: u32) [record_words]u32 {
    const kind: u32 = @backingInt(std.meta.activeTag(hint.*));
    assert(kind <= 15);
    var r: [record_words]u32 = @splat(0);
    r[0] = pc;
    r[1] = kind;
    const f = r[2..];
    switch (hint.*) {
        .frame_address => |h| f[0] = h.offset,
        .alloc_frames => |h| f[0..6].* = .{
            h.ptr, h.size, h.end, low(h.start_inverse.word), high(h.start_inverse.word), h.tail,
        },
        .alloc => |h| f[0..2].* = .{ h.ptr, h.size },
        .alloc_dyn => |h| f[0..2].* = .{ h.ptr, h.size },
        .alloc_arm => |h| f[0..4].* = .{ h.ptr, h.sel, @intCast(h.sizes.len), arm_sizes },
        .cell_address => |h| f[0..2].* = .{ h.ptr, h.cell },
        .witness_stack => |h| f[0..3].* = .{ h.name, h.base, h.len },
        .witness_heap => |h| f[0..4].* = .{ h.name, h.ptr, h.lo, h.len },
        .log2_ceil => |h| f[0..5].* = .{
            bits(h.bits)[0], bits(h.bits)[1], h.dst, h.nbits, h.floor,
        },
        .bit_decompose => |h| f[0..4].* = .{ h.value, bits(h.bits)[0], bits(h.bits)[1], h.nbits },
        .bit_decompose_exp => |h| f[0..4].* = .{
            h.value, bits(h.bits)[0], bits(h.bits)[1], h.nbits,
        },
        .digit_decompose_exp => |h| {
            f[0..3].* = .{ h.value, bits(h.dst)[0], bits(h.dst)[1] };
            f[3..7].* = .{ h.nbits, h.ndigits, h.digit_bits, h.start };
            f[7..9].* = .{ @intFromBool(h.start_cell != null), h.start_cell orelse 0 };
        },
        .windows_exp => |h| f[0..7].* = .{
            h.value, bits(h.dest)[0], bits(h.dest)[1], h.at, h.start, h.width, h.count,
        },
        .field_limbs => |h| f[0..3].* = .{ h.value, h.base, h.len },
        .inverse => |h| f[0..2].* = .{ h.value, h.dst },
        .print => |h| f[0..2].* = .{ h.label, h.cell },
    }
    assert(r[1] == kind);
    return r;
}
