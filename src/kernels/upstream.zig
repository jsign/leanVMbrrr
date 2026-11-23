//! The kernels against upstream's, on the same inputs.
//!
//! `oracle/src/bin/bench_kernels.rs` runs upstream's kernels on the words of `SplitMix64` at one
//! seed and prints a checksum of each output. Every test here runs our kernel on the same words
//! and holds the checksum upstream's printed. The sizes are small and odd, so that every tail
//! runs. To print them again:
//!
//!     cd oracle && cargo run --release --bin bench_kernels -- check
//!
//! Upstream: `F64` and `F128` products, `F128Unreduced`, `F64::square`, `keccak256::keccak_f` and
//! `keccak_f_many`, and the butterflies of `crates/experimental_prover/pcs/src/ntt/kernels.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const reference = @import("../field.zig");
const field = @import("field.zig");
const keccak = @import("keccak.zig");
const ntt = @import("ntt.zig");
const generator = @import("generator.zig");
const assert = stdx.assert;
const E = reference.E;
const SplitMix64 = generator.SplitMix64;
const checksum = generator.checksum;

/// Upstream: `SEED` of `bench_kernels.rs`.
const seed = 1;
const field_elements = 1003;
const keccak_states = 7;

fn elements_of(words: []u64) []E {
    assert(words.len % 2 == 0);
    return @ptrCast(words);
}

test "kernels: field products give upstream's checksums" {
    var random = SplitMix64.init(seed);
    var a: [field_elements]u64 = undefined;
    var b: [field_elements]u64 = undefined;
    var products: [field_elements]u64 = undefined;
    random.fill(&a);
    random.fill(&b);
    field.multiply_k(&products, &a, &b);
    try std.testing.expectEqual(0xf744f6ee1d01f1fe, checksum(&products));

    random = SplitMix64.init(seed);
    var a_words: [2 * field_elements]u64 = undefined;
    var b_words: [2 * field_elements]u64 = undefined;
    var product_words: [2 * field_elements]u64 = undefined;
    random.fill(&a_words);
    random.fill(&b_words);
    field.multiply_e(elements_of(&product_words), elements_of(&a_words), elements_of(&b_words));
    try std.testing.expectEqual(0xd33ffdc6dc559163, checksum(&product_words));
    // Upstream's `mul4` gives the same products: its checksum is that of `F128` products.
    @memset(&product_words, 0);
    field.multiply_e_4(elements_of(&product_words), elements_of(&a_words), elements_of(&b_words));
    try std.testing.expectEqual(0xd33ffdc6dc559163, checksum(&product_words));

    const sum = field.inner_product_e(elements_of(&a_words), elements_of(&b_words));
    try std.testing.expectEqual(0x692dd03489aee9e8, checksum(&.{ sum.c0, sum.c1 }));
}

test "kernels: squares give upstream's checksums" {
    var random = SplitMix64.init(seed);
    var values: [field_elements]u64 = undefined;
    var squares: [field_elements]u64 = undefined;
    random.fill(&values);
    inline for (comptime std.enums.values(field.SquareMethod)) |method| {
        field.square_k(&squares, &values, method);
        try std.testing.expectEqual(0x644e9e949e2a782f, checksum(&squares));
        const chain = field.square_k_times(values[0], field_elements, method);
        try std.testing.expectEqual(0x7caa7546d9b880db, checksum(&.{chain}));
    }
}

test "kernels: Keccak-f gives upstream's checksums" {
    var words: [keccak_states * keccak.state_lanes]u64 = undefined;
    const states: *[keccak_states]keccak.State = @ptrCast(&words);
    inline for (.{ "many", "one", "reference" }) |form| {
        var random = SplitMix64.init(seed);
        random.fill(&words);
        if (comptime std.mem.eql(u8, form, "many")) keccak.keccak_f_many(states);
        if (comptime std.mem.eql(u8, form, "one")) for (states) |*state| keccak.keccak_f(state);
        if (comptime std.mem.eql(u8, form, "reference")) keccak.keccak_f_many_scalar(states);
        try std.testing.expectEqual(0xc40c6150c41e5082, checksum(&words));
    }
}

const NttCase = struct {
    layer_slab_rows: u32,
    radix8_slab_rows: u32,
    lanes: u32,
    /// Whether the twiddles that a layer's block 0 has at zero are cleared.
    zero: bool,
    layer_checksum: u64,
    radix8_checksum: u64,
};

const ntt_cases = [_]NttCase{
    .{
        .layer_slab_rows = 5,
        .radix8_slab_rows = 3,
        .lanes = 13,
        .zero = false,
        .layer_checksum = 0x93331f97c3e71690,
        .radix8_checksum = 0xf549fa3cc085b849,
    },
    .{
        .layer_slab_rows = 2,
        .radix8_slab_rows = 1,
        .lanes = 128,
        .zero = false,
        .layer_checksum = 0xf76048a4e0c8d5bb,
        .radix8_checksum = 0x934e8d2dd91ae0b3,
    },
    .{
        .layer_slab_rows = 5,
        .radix8_slab_rows = 3,
        .lanes = 13,
        .zero = true,
        .layer_checksum = 0x480751efb08ebcc0,
        .radix8_checksum = 0x13f918c166c6db04,
    },
    .{
        .layer_slab_rows = 2,
        .radix8_slab_rows = 1,
        .lanes = 128,
        .zero = true,
        .layer_checksum = 0x8bbfea1fbad8f3a6,
        .radix8_checksum = 0x301ef72bc500968f,
    },
};

const ntt_words_max = ntt.radix8_slabs * 128;

test "kernels: the butterflies give upstream's checksums" {
    var block: [ntt_words_max]u64 = undefined;
    for (ntt_cases) |case| {
        const layer_words = 2 * case.layer_slab_rows * case.lanes;
        var random = SplitMix64.init(seed);
        random.fill(block[0..layer_words]);
        const twiddle = if (case.zero) 0 else random.next();
        ntt.butterfly_block(block[0..layer_words], twiddle, .{
            .slab_rows = case.layer_slab_rows,
            .lanes = case.lanes,
        });
        try std.testing.expectEqual(case.layer_checksum, checksum(block[0..layer_words]));

        const words = ntt.radix8_slabs * case.radix8_slab_rows * case.lanes;
        const shape: ntt.BlockShape = .{ .slab_rows = case.radix8_slab_rows, .lanes = case.lanes };
        inline for (.{ ntt.fused_radix8_rows, ntt.fused_radix8_registers }) |sweep| {
            random = SplitMix64.init(seed);
            random.fill(block[0..words]);
            var twiddles: [ntt.radix8_twiddles]u64 = undefined;
            random.fill(&twiddles);
            if (case.zero) twiddles[0] = 0;
            if (case.zero) twiddles[1] = 0;
            if (case.zero) twiddles[3] = 0;
            sweep(block[0..words], &twiddles, shape);
            try std.testing.expectEqual(case.radix8_checksum, checksum(block[0..words]));
        }
    }
}
