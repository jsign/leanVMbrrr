//! The Zig half of the kernel benchmark: micro-benchmarks of `src/kernels/`.
//! `oracle/src/bin/bench_kernels.rs` is the Rust half, with the same input generator, sizes, pass
//! counts and lines.
//!
//!     zig build bench:kernels -- [check] [filter]
//!
//! One line per kernel and size: its name, the element count, the timed passes, the nanoseconds
//! per element, and a checksum of the output. `check` runs every kernel once at a small odd size
//! and times nothing: its checksums are the ones the kernel tests hold. `filter` keeps the kernels
//! whose name contains it.
//!
//! Every kernel runs one warm-up pass and then its timed passes, so an in-place kernel has been
//! applied `passes + 1` times when its output is hashed.

const std = @import("std");
const stdx = @import("../stdx.zig");
const kernels = @import("../kernels/kernels.zig");
const field_reference = @import("../field.zig");
const assert = stdx.assert;
const Io = std.Io;
const E = field_reference.E;
const State = kernels.keccak.State;
const SquareMethod = kernels.field.SquareMethod;
const SplitMix64 = kernels.generator.SplitMix64;
const checksum = kernels.generator.checksum;

/// Every input is drawn from this seed, the operands one after the other.
const seed = 1;
/// The elements a timed measurement covers, whatever the size of one pass.
const field_elements_total = 1 << 26;
const deposit_elements_total = 1 << 23;
const keccak_states_total = 1 << 21;
/// One size that stays in L1 or L2 and one that does not.
const field_elements = [_]u64{ 1 << 12, 1 << 22 };
const keccak_states = [_]u64{ 1 << 10, 1 << 18 };
/// The lanes of a row of a level-0 WHIR leaf: 2^6 elements of E.
const whir_lanes = 128;
/// The rows of one slab of a radix-8 block. A slab of 4 rows is 4 KiB, so the eight rows of a
/// group fall in the same L1 sets, and the block is the size of L1. Slabs of 3 rows do not line
/// up, slabs of 32 rows make an L2 block, and slabs of 4096 rows leave the cache.
const radix8_slab_rows = [_]u32{ 3, 1 << 2, 1 << 5, 1 << 12 };
const cache_line_words = 8;
/// The largest benchmark holds three arrays of 2^22 elements of E.
const words_max = 3 * 3 * (1 << 22);
const name_bytes_max = 64;

comptime {
    assert(field_elements[1] * 3 * 3 == words_max);
    assert(keccak_states[1] * kernels.keccak.state_lanes <= words_max);
    assert(field_elements_total % field_elements[1] == 0);
    assert(keccak_states_total % keccak_states[1] == 0);
    assert(kernels.ntt.radix8_slabs * radix8_slab_rows[3] * whir_lanes == field_elements[1]);
}

const Words = []align(64) u64;

const Context = struct {
    io: Io,
    writer: *Io.Writer,
    check: bool,
    filter: []const u8,
    /// Every buffer of every benchmark is cut from these words, on cache-line boundaries.
    words: Words,

    fn wants(context: *const Context, name: []const u8) bool {
        assert(name.len > 0);
        assert(name.len <= name_bytes_max);
        return std.mem.indexOf(u8, name, context.filter) != null;
    }

    /// The timed passes that cover `total` elements, or none when checking.
    fn passes(context: *const Context, total: u64, elements: u64) u64 {
        assert(elements > 0);
        assert(total >= elements);
        return if (context.check) 0 else total / elements;
    }

    fn buffers(context: *const Context, comptime count: u32, length: u64) [count]Words {
        const stride = std.mem.alignForward(u64, length, cache_line_words);
        assert(stride >= length);
        assert(count * stride <= context.words.len);
        var result: [count]Words = undefined;
        for (&result, 0..) |*buffer, index| {
            buffer.* = @alignCast(context.words[@intCast(index * stride)..][0..@intCast(length)]);
        }
        return result;
    }

    /// One warm-up pass, then the timed ones: the nanoseconds the timed passes took. The
    /// arguments are hidden from the compiler, so the kernel is compiled for any of them.
    fn time(
        context: *const Context,
        pass_count: u64,
        comptime function: anytype,
        arguments: anytype,
    ) u64 {
        assert(pass_count <= field_elements_total);
        var hidden = arguments;
        std.mem.doNotOptimizeAway(&hidden);
        @call(.never_inline, function, hidden);
        const start = Io.Clock.awake.now(context.io);
        for (0..pass_count) |_| @call(.never_inline, function, hidden);
        const elapsed = start.durationTo(Io.Clock.awake.now(context.io));
        assert(elapsed.nanoseconds >= 0);
        return @intCast(elapsed.nanoseconds);
    }

    fn report(context: *const Context, name: []const u8, measurement: struct {
        elements: u64,
        pass_count: u64,
        nanoseconds: u64,
        checksum: u64,
    }) !void {
        assert(name.len > 0);
        assert(measurement.elements > 0);
        const visits: f64 = @floatFromInt(measurement.pass_count * measurement.elements);
        const nanoseconds: f64 = @floatFromInt(measurement.nanoseconds);
        const per_element = if (measurement.pass_count == 0) 0.0 else nanoseconds / visits;
        try context.writer.print("{s}\t{d}\t{d}\t{d:.4}\t{x:0>16}\n", .{
            name,        measurement.elements, measurement.pass_count,
            per_element, measurement.checksum,
        });
        try context.writer.flush();
    }
};

fn elements_of(words: []u64) []E {
    assert(words.len % 3 == 0);
    const elements: []E = @ptrCast(words);
    assert(elements.len * 3 == words.len);
    return elements;
}

fn states_of(words: []u64) []State {
    assert(words.len % kernels.keccak.state_lanes == 0);
    const states: []State = @ptrCast(words);
    assert(states.len * kernels.keccak.state_lanes == words.len);
    return states;
}

fn inner_product_pass(sum: *E, a: []const E, b: []const E) void {
    assert(a.len == b.len);
    sum.* = kernels.field.inner_product_e(a, b);
    assert(a.len > 0 or sum.equal(E.zero));
}

fn square_chain_pass(value: *u64, count: u64, comptime method: SquareMethod) void {
    assert(count > 0);
    const before = value.*;
    value.* = kernels.field.square_k_times(before, count, method);
    assert(before != 0 or value.* == 0);
}

fn keccak_each(states: []State) void {
    assert(states.len > 0);
    assert(states.len <= keccak_states[1]);
    for (states) |*state| kernels.keccak.keccak_f(state);
}

fn bench_field(context: *const Context, elements: u64) !void {
    assert(elements > 0);
    assert(elements <= field_elements[1]);
    const pass_count = context.passes(field_elements_total, elements);
    if (context.wants("k_mul")) {
        const buffer = context.buffers(3, elements);
        var random = SplitMix64.init(seed);
        random.fill(buffer[0]);
        random.fill(buffer[1]);
        const arguments = .{ @as([]u64, buffer[2]), @as([]const u64, buffer[0]), buffer[1] };
        const nanoseconds = context.time(pass_count, kernels.field.multiply_k, arguments);
        try context.report("k_mul", .{
            .elements = elements,
            .pass_count = pass_count,
            .nanoseconds = nanoseconds,
            .checksum = checksum(buffer[2]),
        });
    }
    const buffer = context.buffers(3, 3 * elements);
    var random = SplitMix64.init(seed);
    random.fill(buffer[0]);
    random.fill(buffer[1]);
    const a: []const E = elements_of(buffer[0]);
    const b: []const E = elements_of(buffer[1]);
    if (context.wants("e_mul")) {
        const arguments = .{ elements_of(buffer[2]), a, b };
        const nanoseconds = context.time(pass_count, kernels.field.multiply_e, arguments);
        try context.report("e_mul", .{
            .elements = elements,
            .pass_count = pass_count,
            .nanoseconds = nanoseconds,
            .checksum = checksum(buffer[2]),
        });
    }
    // As on the Rust side, only whole groups of four.
    if (context.wants("e_mul4") and elements % 4 == 0) {
        const arguments = .{ elements_of(buffer[2]), a, b };
        const nanoseconds = context.time(pass_count, kernels.field.multiply_e_4, arguments);
        try context.report("e_mul4", .{
            .elements = elements,
            .pass_count = pass_count,
            .nanoseconds = nanoseconds,
            .checksum = checksum(buffer[2]),
        });
    }
    if (context.wants("e_dot")) {
        var sum = E.zero;
        const nanoseconds = context.time(pass_count, inner_product_pass, .{ &sum, a, b });
        try context.report("e_dot", .{
            .elements = elements,
            .pass_count = pass_count,
            .nanoseconds = nanoseconds,
            .checksum = checksum(&.{ sum.c0, sum.c1, sum.c2 }),
        });
    }
}

fn bench_squares(context: *const Context, elements: u64) !void {
    assert(elements > 0);
    assert(elements <= field_elements[1]);
    const buffer = context.buffers(2, elements);
    var random = SplitMix64.init(seed);
    random.fill(buffer[0]);
    inline for (comptime std.enums.values(SquareMethod)) |method| {
        // PDEP is microcoded on Zen 2, so it gets fewer passes: the same on both sides.
        const total = if (method == .deposit) deposit_elements_total else field_elements_total;
        const pass_count = context.passes(total, elements);
        const name = "k_square_" ++ @tagName(method);
        if (context.wants(name)) {
            const arguments = .{ @as([]u64, buffer[1]), @as([]const u64, buffer[0]), method };
            const nanoseconds = context.time(pass_count, kernels.field.square_k, arguments);
            try context.report(name, .{
                .elements = elements,
                .pass_count = pass_count,
                .nanoseconds = nanoseconds,
                .checksum = checksum(buffer[1]),
            });
        }
        const chain_name = "k_square_chain_" ++ @tagName(method);
        if (context.wants(chain_name)) {
            var value = buffer[0][0];
            const arguments = .{ &value, elements, method };
            const nanoseconds = context.time(pass_count, square_chain_pass, arguments);
            try context.report(chain_name, .{
                .elements = elements,
                .pass_count = pass_count,
                .nanoseconds = nanoseconds,
                .checksum = checksum(&.{value}),
            });
        }
    }
}

fn bench_keccak(context: *const Context, states: u64) !void {
    assert(states > 0);
    assert(states <= keccak_states[1]);
    const pass_count = context.passes(keccak_states_total, states);
    const permutations = .{
        .{ "keccak_4", kernels.keccak.keccak_f_many },
        .{ "keccak_1", keccak_each },
        .{ "keccak_reference", kernels.keccak.keccak_f_many_scalar },
    };
    inline for (permutations) |permutation| {
        if (context.wants(permutation[0])) {
            const buffer = context.buffers(1, states * kernels.keccak.state_lanes);
            var random = SplitMix64.init(seed);
            random.fill(buffer[0]);
            const arguments = .{states_of(buffer[0])};
            const nanoseconds = context.time(pass_count, permutation[1], arguments);
            try context.report(permutation[0], .{
                .elements = states,
                .pass_count = pass_count,
                .nanoseconds = nanoseconds,
                .checksum = checksum(buffer[0]),
            });
        }
    }
}

const NttShape = struct {
    /// The rows of one slab of the single layer's block, which has two slabs.
    layer_slab_rows: u32,
    /// The rows of one slab of the radix-8 block, which has eight.
    radix8_slab_rows: u32,
    lanes: u32,
    /// Whether the twiddles that a layer's block 0 has at zero are cleared: the kernels then
    /// skip the product.
    zero: bool,
};

fn bench_ntt_layer(context: *const Context, shape: NttShape) !void {
    assert(shape.layer_slab_rows > 0);
    assert(shape.lanes > 0);
    const name: []const u8 = if (shape.zero) "ntt_layer_zero" else "ntt_layer";
    if (!context.wants(name)) return;
    const elements = @as(u64, 2) * shape.layer_slab_rows * shape.lanes;
    const pass_count = context.passes(field_elements_total, elements);
    const buffer = context.buffers(1, elements);
    var random = SplitMix64.init(seed);
    random.fill(buffer[0]);
    const twiddle = if (shape.zero) 0 else random.next();
    const block_shape: kernels.ntt.BlockShape = .{
        .slab_rows = shape.layer_slab_rows,
        .lanes = shape.lanes,
    };
    const arguments = .{ @as([]u64, buffer[0]), twiddle, block_shape };
    const nanoseconds = context.time(pass_count, kernels.ntt.butterfly_block, arguments);
    try context.report(name, .{
        .elements = elements,
        .pass_count = pass_count,
        .nanoseconds = nanoseconds,
        .checksum = checksum(buffer[0]),
    });
}

fn bench_ntt_radix8(context: *const Context, shape: NttShape) !void {
    assert(shape.radix8_slab_rows > 0);
    assert(shape.lanes > 0);
    const sweeps = .{
        .{ "ntt_radix8_rows", kernels.ntt.fused_radix8_rows },
        .{ "ntt_radix8_registers", kernels.ntt.fused_radix8_registers },
    };
    inline for (sweeps) |sweep| {
        const name: []const u8 = if (shape.zero) sweep[0] ++ "_zero" else sweep[0];
        if (context.wants(name)) {
            const rows = @as(u64, kernels.ntt.radix8_slabs) * shape.radix8_slab_rows;
            const elements = rows * shape.lanes;
            const pass_count = context.passes(field_elements_total, elements);
            const buffer = context.buffers(1, elements);
            var random = SplitMix64.init(seed);
            random.fill(buffer[0]);
            var twiddles: [kernels.ntt.radix8_twiddles]u64 = undefined;
            random.fill(&twiddles);
            if (shape.zero) twiddles[0] = 0;
            if (shape.zero) twiddles[1] = 0;
            if (shape.zero) twiddles[3] = 0;
            const block_shape: kernels.ntt.BlockShape = .{
                .slab_rows = shape.radix8_slab_rows,
                .lanes = shape.lanes,
            };
            const arguments = .{ @as([]u64, buffer[0]), &twiddles, block_shape };
            const nanoseconds = context.time(pass_count, sweep[1], arguments);
            try context.report(name, .{
                .elements = elements,
                .pass_count = pass_count,
                .nanoseconds = nanoseconds,
                .checksum = checksum(buffer[0]),
            });
        }
    }
}

fn bench_ntt(context: *const Context, shape: NttShape) !void {
    assert(shape.lanes <= whir_lanes);
    assert(@as(u64, kernels.ntt.radix8_slabs) * shape.radix8_slab_rows * shape.lanes <= words_max);
    try bench_ntt_layer(context, shape);
    try bench_ntt_radix8(context, shape);
}

/// Odd sizes, so that every tail runs: a lone state, a short vector, a short chunk.
fn run_check(context: *const Context) !void {
    assert(context.check);
    assert(context.words.len == words_max);
    try bench_field(context, 1003);
    try bench_squares(context, 1003);
    try bench_keccak(context, 7);
    for ([_]bool{ false, true }) |zero| {
        try bench_ntt(context, .{
            .layer_slab_rows = 5,
            .radix8_slab_rows = 3,
            .lanes = 13,
            .zero = zero,
        });
        try bench_ntt(context, .{
            .layer_slab_rows = 2,
            .radix8_slab_rows = 1,
            .lanes = whir_lanes,
            .zero = zero,
        });
    }
}

fn run_benchmarks(context: *const Context) !void {
    assert(!context.check);
    assert(context.words.len == words_max);
    for (field_elements) |elements| {
        try bench_field(context, elements);
        try bench_squares(context, elements);
    }
    for (keccak_states) |states| try bench_keccak(context, states);
    for (radix8_slab_rows) |slab_rows| {
        try bench_ntt(context, .{
            .layer_slab_rows = 4 * slab_rows,
            .radix8_slab_rows = slab_rows,
            .lanes = whir_lanes,
            .zero = false,
        });
    }
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const arguments = try init.minimal.args.toSlice(arena);
    assert(arguments.len >= 1);
    assert(arguments.len <= 3);
    var check = false;
    var filter: []const u8 = "";
    for (arguments[1..]) |argument| {
        if (std.mem.eql(u8, argument, "check")) check = true else filter = argument;
    }

    var stdout_buffer: [4096]u8 = undefined;
    var stdout = Io.File.stdout().writer(init.io, &stdout_buffer);
    const context: Context = .{
        .io = init.io,
        .writer = &stdout.interface,
        .check = check,
        .filter = filter,
        .words = try arena.alignedAlloc(u64, .@"64", words_max),
    };
    if (check) try run_check(&context) else try run_benchmarks(&context);
    try stdout.interface.flush();
}
