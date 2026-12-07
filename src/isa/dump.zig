//! A `CompiledProgram` and its witness streams read from the bytes `oracle/src/bin/vm.rs` writes,
//! into storage the caller owns. Until the compiler is ported, programs reach the prover this way.
//!
//! A dump is input from outside, so every field is checked: a malformed one is an error. A hint
//! field outside what upstream's compiler emits (`crates/zkdsl_compiler/src/lower/builtins.rs`) is
//! refused here, where upstream's interpreter would panic or run for hours.
//!
//! Upstream: the `CompiledProgram` of `crates/isa/src/lib.rs`, as the exporter writes it.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const isa = @import("isa.zig");
const assert = stdx.assert;
const E = field.E;
const K = field.K;
const Op = isa.Op;
const RHint = isa.RHint;
const BitsDest = isa.BitsDest;
const Stream = isa.Stream;
const CompiledProgram = isa.CompiledProgram;

/// The longest name a hint carries.
pub const name_bytes_max = 256;
/// The most bits a hinted exponent has. Upstream: `MAX_EXPONENT_BITS` of the compiler.
pub const exponent_bits_max = 40;
/// The most arm sizes a program's `alloc_arm` hints hold: the compiler's bound too.
pub const arm_sizes_max = 1 << 15;
/// The words of one instruction's record, and of one hint's.
const record_words = 12;

pub const Error = error{ ProgramDump, StreamsDump, LimitExceeded };

const Reader = struct {
    bytes: []const u8,
    at: u64 = 0,

    fn take(reader: *Reader, count: u64) Error![]const u8 {
        assert(reader.at <= reader.bytes.len);
        if (reader.bytes.len - reader.at < count) return error.ProgramDump;
        const result = reader.bytes[@intCast(reader.at)..][0..@intCast(count)];
        reader.at += count;
        assert(result.len == count);
        return result;
    }

    fn word(reader: *Reader) Error!u32 {
        const bytes = try reader.take(4);
        assert(bytes.len == 4);
        assert(reader.at >= 4);
        return std.mem.readInt(u32, bytes[0..4], .little);
    }

    fn element(reader: *Reader) Error!E {
        const bytes = try reader.take(16);
        assert(bytes.len == 16);
        assert(reader.at >= 16);
        return E.from_bytes(bytes[0..16]);
    }

    fn done(reader: *const Reader) bool {
        assert(reader.at <= reader.bytes.len);
        assert(reader.bytes.len < 1 << 40);
        return reader.at == reader.bytes.len;
    }
};

/// Where a loaded program lives.
pub const ProgramStorage = struct {
    /// The instructions: at least the program's count.
    ops: []Op,
    hints: []RHint,
    /// One more than `ops`.
    hint_starts: []u32,
    names: [][]const u8,
    name_bytes: []u8,
    /// The frame sizes of the `alloc_arm` hints' arms.
    arm_sizes: []u32,
};

/// The program in `bytes`, its slices in `storage`.
pub fn load_program(
    target: *CompiledProgram,
    storage: *const ProgramStorage,
    bytes: []const u8,
) Error!void {
    var reader: Reader = .{ .bytes = bytes };
    const prog_count = try reader.word();
    const main_frame = try reader.word();
    const hint_count = try reader.word();
    const name_count = try reader.word();
    if (!std.math.isPowerOfTwo(prog_count)) return error.ProgramDump;
    if (prog_count > storage.ops.len) return error.LimitExceeded;
    if (prog_count + 1 > storage.hint_starts.len) return error.LimitExceeded;
    if (hint_count > storage.hints.len) return error.LimitExceeded;
    if (name_count > storage.names.len) return error.LimitExceeded;

    var name_bytes_used: u64 = 0;
    for (storage.names[0..name_count]) |*name| {
        const length = try reader.word();
        if (length > name_bytes_max) return error.ProgramDump;
        if (storage.name_bytes.len - name_bytes_used < length) return error.LimitExceeded;
        const copy = storage.name_bytes[@intCast(name_bytes_used)..][0..length];
        @memcpy(copy, try reader.take(length));
        name.* = copy;
        name_bytes_used += length;
    }
    const ops = storage.ops[0..prog_count];
    for (ops) |*op| op.* = try op_decode(try record(&reader));
    const hints = storage.hints[0..hint_count];
    const starts = storage.hint_starts[0 .. prog_count + 1];
    try hints_decode(&reader, .{
        .hints = hints,
        .starts = starts,
        .name_count = name_count,
        .arm_sizes = storage.arm_sizes,
    });
    const arm_sizes_count = try reader.word();
    if (arm_sizes_count > storage.arm_sizes.len) return error.LimitExceeded;
    for (storage.arm_sizes[0..arm_sizes_count]) |*size| size.* = try reader.word();
    for (hints) |*hint| try arm_sizes_check(hint, storage.arm_sizes[0..arm_sizes_count]);
    if (!reader.done()) return error.ProgramDump;
    target.* = .{
        .prog = ops,
        .main_frame = main_frame,
        .hints = hints,
        .hint_starts = starts,
        .names = storage.names[0..name_count],
    };
    assert(target.hint_starts[prog_count] == hint_count);
    assert(target.prog.len == prog_count);
}

fn record(reader: *Reader) Error![record_words]u32 {
    var result: [record_words]u32 = undefined;
    for (&result) |*slot| slot.* = try reader.word();
    assert(result.len == record_words);
    assert(reader.at >= 4 * record_words);
    return result;
}

/// The hints, each a pc then its fields, by pc: `starts[p]` is the first hint at or past pc `p`.
fn hints_decode(reader: *Reader, options: struct {
    hints: []RHint,
    starts: []u32,
    name_count: u32,
    arm_sizes: []const u32,
}) Error!void {
    const prog_count: u32 = @intCast(options.starts.len - 1);
    assert(prog_count >= 1);
    var pc_next: u32 = 0;
    for (options.hints, 0..) |*hint, index| {
        const fields = try record(reader);
        const pc = fields[0];
        if (pc >= prog_count) return error.ProgramDump;
        if (pc + 1 < pc_next) return error.ProgramDump;
        while (pc_next <= pc) : (pc_next += 1) options.starts[pc_next] = @intCast(index);
        hint.* = try hint_decode(fields[1..].*, .{
            .name_count = options.name_count,
            .arm_sizes = options.arm_sizes,
        });
    }
    while (pc_next <= prog_count) : (pc_next += 1) {
        options.starts[pc_next] = @intCast(options.hints.len);
    }
    assert(options.starts[0] == 0 or options.hints.len > 0);
    assert(options.starts[prog_count] == options.hints.len);
}

fn flag(value: u32) Error!bool {
    if (value > 1) return error.ProgramDump;
    const result = value == 1;
    assert(@intFromBool(result) == value);
    assert(value <= 1);
    return result;
}

/// The fields past `used` are zero.
fn rest_zero(fields: []const u32, used: u32) Error!void {
    assert(used <= fields.len);
    assert(fields.len == record_words - 1 or fields.len == record_words - 2);
    for (fields[used..]) |value| {
        if (value != 0) return error.ProgramDump;
    }
}

fn op_decode(fields: [record_words]u32) Error!Op {
    const f = fields[1..];
    const result: Op, const used: u32 = switch (fields[0]) {
        0 => .{ .{ .xor = .{ .a = f[0], .b = f[1], .c = f[2] } }, 3 },
        1 => .{ .{ .mul = .{ .a = f[0], .b = f[1], .c = f[2] } }, 3 },
        2 => .{ .{ .set = .{ .o = f[0], .k = .{
            .c0 = @as(u64, f[2]) << 32 | f[1],
            .c1 = @as(u64, f[4]) << 32 | f[3],
        } } }, 5 },
        3 => .{ .{ .deref = .{ .o1 = f[0], .o2 = f[1], .o3 = f[2], .mode = switch (f[3]) {
            0 => .cell,
            1 => .pc,
            2 => .fp,
            else => return error.ProgramDump,
        } } }, 4 },
        4 => .{ .{ .jump = .{ .oc = f[0], .od = f[1], .of = f[2] } }, 3 },
        5 => .{ .{ .keccak = .{
            .m = f[0..4].*,
            .tail = f[4],
            .b8 = f[5],
            .cap = f[6],
            .out = f[7],
            .in_odd = try flag(f[8]),
            .out_odd = try flag(f[9]),
            .out_cells = switch (f[10]) {
                0 => .one,
                1 => .two,
                2 => .all,
                else => return error.ProgramDump,
            },
        } }, 11 },
        else => return error.ProgramDump,
    };
    try rest_zero(f, used);
    assert(@backingInt(std.meta.activeTag(result)) == fields[0]);
    assert(used <= record_words - 1);
    return result;
}

fn bits_dest(kind: u32, offset: u32) Error!BitsDest {
    const result: BitsDest = switch (kind) {
        0 => .{ .stack = offset },
        1 => .{ .heap = offset },
        else => return error.ProgramDump,
    };
    assert(@backingInt(std.meta.activeTag(result)) == kind);
    assert(kind <= 1);
    return result;
}

/// A hint's fields. An `alloc_arm`'s sizes are a slice of `arm_sizes`, which the dump fills after
/// the hints: `arm_sizes_check` checks it then.
fn hint_decode(fields: [record_words - 1]u32, context: struct {
    name_count: u32,
    arm_sizes: []const u32,
}) Error!RHint {
    const f = fields[1..];
    const result: RHint, const used: u32 = switch (fields[0]) {
        0 => .{ .{ .frame_address = .{ .offset = f[0] } }, 1 },
        1 => .{ .{ .alloc_frames = .{
            .ptr = f[0],
            .size = f[1],
            .end = f[2],
            .start_inverse = .{ .word = @as(u64, f[4]) << 32 | f[3] },
            .tail = f[5],
        } }, 6 },
        2 => .{ .{ .alloc = .{ .ptr = f[0], .size = f[1] } }, 2 },
        3 => .{ .{ .alloc_dyn = .{ .ptr = f[0], .size = f[1] } }, 2 },
        4 => .{ .{ .alloc_arm = .{
            .ptr = f[0],
            .sel = f[1],
            .sizes = try arm_sizes_of(context.arm_sizes, .{ .count = f[2], .first = f[3] }),
        } }, 4 },
        5 => .{ .{ .cell_address = .{ .ptr = f[0], .cell = f[1] } }, 2 },
        6 => .{ .{ .witness_stack = .{ .name = f[0], .base = f[1], .len = f[2] } }, 3 },
        7 => .{ .{ .witness_heap = .{ .name = f[0], .ptr = f[1], .lo = f[2], .len = f[3] } }, 4 },
        8 => .{ .{ .log2_ceil = .{
            .bits = try bits_dest(f[0], f[1]),
            .dst = f[2],
            .nbits = f[3],
            .floor = f[4],
        } }, 5 },
        9 => .{ .{ .bit_decompose = .{
            .value = f[0],
            .bits = try bits_dest(f[1], f[2]),
            .nbits = f[3],
        } }, 4 },
        10 => .{ .{ .bit_decompose_exp = .{
            .value = f[0],
            .bits = try bits_dest(f[1], f[2]),
            .nbits = f[3],
        } }, 4 },
        11 => .{ try digits_decode(f), 9 },
        12 => .{ .{ .windows_exp = .{
            .value = f[0],
            .dest = try bits_dest(f[1], f[2]),
            .at = f[3],
            .start = f[4],
            .width = f[5],
            .count = f[6],
        } }, 7 },
        13 => .{ .{ .field_limbs = .{ .value = f[0], .base = f[1], .len = f[2] } }, 3 },
        14 => .{ .{ .inverse = .{ .value = f[0], .dst = f[1] } }, 2 },
        15 => .{ .{ .print = .{ .label = f[0], .cell = f[1] } }, 2 },
        else => return error.ProgramDump,
    };
    try rest_zero(f, used);
    try hint_check(&result, context.name_count);
    assert(@backingInt(std.meta.activeTag(result)) == fields[0]);
    assert(used <= record_words - 2);
    return result;
}

/// An `alloc_arm`'s sizes, `count` of them from `first`: a slice of the storage, which the dump
/// fills after the hints.
fn arm_sizes_of(arm_sizes: []const u32, run: struct { count: u32, first: u32 }) Error![]const u32 {
    // Upstream's compiler dispatches over one arm at least.
    if (run.count == 0) return error.ProgramDump;
    const end = @as(u64, run.first) + run.count;
    if (end > arm_sizes.len) return error.LimitExceeded;
    const result = arm_sizes[run.first..@intCast(end)];
    assert(result.len == run.count);
    assert(result.len >= 1);
    return result;
}

/// An `alloc_arm`'s sizes lie among the sizes the dump holds.
fn arm_sizes_check(hint: *const RHint, arm_sizes: []const u32) Error!void {
    const arm = switch (hint.*) {
        .alloc_arm => |arm| arm,
        else => return,
    };
    assert(arm.sizes.len >= 1);
    const first = @intFromPtr(arm.sizes.ptr) - @intFromPtr(arm_sizes.ptr);
    assert(first % @sizeOf(u32) == 0);
    if (first / @sizeOf(u32) + arm.sizes.len > arm_sizes.len) return error.ProgramDump;
}

fn digits_decode(f: []const u32) Error!RHint {
    assert(f.len >= 9);
    const given = try flag(f[7]);
    if (!given and f[8] != 0) return error.ProgramDump;
    const result: RHint = .{ .digit_decompose_exp = .{
        .value = f[0],
        .dst = try bits_dest(f[1], f[2]),
        .nbits = f[3],
        .ndigits = f[4],
        .digit_bits = f[5],
        .start = f[6],
        .start_cell = if (given) f[8] else null,
    } };
    assert(result == .digit_decompose_exp);
    return result;
}

/// The bounds upstream's compiler puts on a hint's fields, and its interpreter asserts.
fn hint_check(hint: *const RHint, name_count: u32) Error!void {
    const ok = switch (hint.*) {
        .witness_stack => |h| h.name < name_count,
        .witness_heap => |h| h.name < name_count,
        .print => |h| h.label < name_count,
        .log2_ceil => |h| h.nbits <= 128,
        .bit_decompose => |h| h.nbits <= 128,
        .bit_decompose_exp => |h| h.nbits <= exponent_bits_max,
        .digit_decompose_exp => |h| h.nbits <= exponent_bits_max and
            h.digit_bits >= 1 and h.digit_bits <= 16,
        .windows_exp => |h| h.width >= 1 and h.width <= 16 and
            @as(u64, h.start) + @as(u64, h.width) * h.count <= 128,
        .field_limbs => |h| h.len >= 1 and h.len <= 2,
        else => true,
    };
    if (!ok) return error.ProgramDump;
    assert(exponent_bits_max < 64);
    assert(name_count <= std.math.maxInt(u32));
}

/// Where loaded witness streams live.
pub const StreamsStorage = struct {
    streams: []Stream,
    entry_ends: []u32,
    values: []E,
    name_bytes: []u8,
};

/// The witness streams in `bytes`, their slices in `storage`.
pub fn load_streams(storage: *const StreamsStorage, bytes: []const u8) Error![]const Stream {
    var reader: Reader = .{ .bytes = bytes };
    const count = reader.word() catch return error.StreamsDump;
    if (count > storage.streams.len) return error.LimitExceeded;
    var used: struct { entries: u64 = 0, values: u64 = 0, name_bytes: u64 = 0 } = .{};
    for (storage.streams[0..count]) |*stream| {
        const name_length = reader.word() catch return error.StreamsDump;
        if (name_length > name_bytes_max) return error.StreamsDump;
        if (storage.name_bytes.len - used.name_bytes < name_length) return error.LimitExceeded;
        const name = storage.name_bytes[@intCast(used.name_bytes)..][0..name_length];
        @memcpy(name, reader.take(name_length) catch return error.StreamsDump);
        used.name_bytes += name_length;
        const entries = reader.word() catch return error.StreamsDump;
        if (storage.entry_ends.len - used.entries < entries) return error.LimitExceeded;
        const ends = storage.entry_ends[@intCast(used.entries)..][0..entries];
        const values_first = used.values;
        for (ends) |*end| {
            const length = reader.word() catch return error.StreamsDump;
            if (storage.values.len - used.values < length) return error.LimitExceeded;
            for (storage.values[@intCast(used.values)..][0..length]) |*value| {
                value.* = reader.element() catch return error.StreamsDump;
            }
            used.values += length;
            end.* = @intCast(used.values - values_first);
        }
        used.entries += entries;
        const values = storage.values[@intCast(values_first)..@intCast(used.values)];
        stream.* = .{ .name = name, .entry_ends = ends, .values = values };
    }
    if (!reader.done()) return error.StreamsDump;
    assert(used.entries <= storage.entry_ends.len);
    assert(used.values <= storage.values.len);
    return storage.streams[0..count];
}

/// The bytes of a dump of two instructions, `SET 2, 7` and the halt slot, and of `hints`, each a
/// pc then its eleven fields, with one name.
fn test_dump(target: []u8, hints: []const [record_words]u32, arm_sizes: []const u32) []u8 {
    assert(target.len >= 256 + (hints.len * record_words + arm_sizes.len) * 4);
    var writer: std.Io.Writer = .fixed(target);
    const words = [_]u32{ 2, 8, @intCast(hints.len), 1, 1 };
    for (words) |w| writer.writeInt(u32, w, .little) catch unreachable;
    writer.writeAll("w") catch unreachable;
    const ops = [2][record_words]u32{
        .{ 2, 2, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
        .{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
    };
    for (ops) |op| {
        for (op) |w| writer.writeInt(u32, w, .little) catch unreachable;
    }
    for (hints) |hint| {
        for (hint) |w| writer.writeInt(u32, w, .little) catch unreachable;
    }
    writer.writeInt(u32, @intCast(arm_sizes.len), .little) catch unreachable;
    for (arm_sizes) |size| writer.writeInt(u32, size, .little) catch unreachable;
    assert(writer.end > 0);
    return writer.buffered();
}

test "isa: a dump loads, and a malformed one is refused" {
    var ops: [4]Op = undefined;
    var hints: [4]RHint = undefined;
    var hint_starts: [5]u32 = undefined;
    var names: [2][]const u8 = undefined;
    var name_bytes: [16]u8 = undefined;
    var arm_sizes: [4]u32 = undefined;
    const storage: ProgramStorage = .{
        .ops = &ops,
        .hints = &hints,
        .hint_starts = &hint_starts,
        .names = &names,
        .name_bytes = &name_bytes,
        .arm_sizes = &arm_sizes,
    };
    var buffer: [512]u8 = undefined;
    var compiled: CompiledProgram = undefined;
    // A witness pop at pc 1, and an inverse and a dispatched frame at pc 0, in pc order.
    const pop = [record_words]u32{ 1, 6, 0, 4, 2, 0, 0, 0, 0, 0, 0, 0 };
    const inverse = [record_words]u32{ 0, 14, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0 };
    const arm = [record_words]u32{ 0, 4, 5, 3, 2, 1, 0, 0, 0, 0, 0, 0 };
    const loaded = test_dump(&buffer, &.{ inverse, arm, pop }, &.{ 4, 9, 6 });
    try load_program(&compiled, &storage, loaded);
    try std.testing.expectEqual(2, compiled.prog.len);
    try std.testing.expectEqual(8, compiled.main_frame);
    try std.testing.expect(compiled.prog[0].set.k.equal(.{ .c0 = 7, .c1 = 0 }));
    try std.testing.expectEqual(2, compiled.hints_at(0).len);
    try std.testing.expectEqualSlices(u32, &.{ 9, 6 }, compiled.hints_at(0)[1].alloc_arm.sizes);
    const popped = compiled.hints_at(1)[0].witness_stack;
    try std.testing.expectEqualStrings("w", compiled.name(popped.name));

    const refused = [_][]const [record_words]u32{
        &.{ pop, inverse },
        &.{.{ 0, 13, 2, 3, 3, 0, 0, 0, 0, 0, 0, 0 }},
        &.{.{ 0, 6, 1, 4, 2, 0, 0, 0, 0, 0, 0, 0 }},
        &.{.{ 0, 16, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }},
        &.{.{ 0, 10, 2, 0, 0, exponent_bits_max + 1, 0, 0, 0, 0, 0, 0 }},
        &.{.{ 2, 14, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0 }},
        // A dispatch over no arm, and one past the sizes the dump holds.
        &.{.{ 0, 4, 5, 3, 0, 0, 0, 0, 0, 0, 0, 0 }},
        &.{.{ 0, 4, 5, 3, 2, 2, 0, 0, 0, 0, 0, 0 }},
    };
    for (refused) |bad| {
        const bytes = test_dump(&buffer, bad, &.{ 4, 9, 6 });
        try std.testing.expectError(error.ProgramDump, load_program(&compiled, &storage, bytes));
    }
    const whole = test_dump(&buffer, &.{inverse}, &.{});
    const short = whole[0 .. whole.len - 1];
    try std.testing.expectError(error.ProgramDump, load_program(&compiled, &storage, short));
    const small: ProgramStorage = .{
        .ops = ops[0..1],
        .hints = &hints,
        .hint_starts = &hint_starts,
        .names = &names,
        .name_bytes = &name_bytes,
        .arm_sizes = &arm_sizes,
    };
    try std.testing.expectError(error.LimitExceeded, load_program(&compiled, &small, whole));
}
