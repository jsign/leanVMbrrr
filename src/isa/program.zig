//! A compiled program with its stacked bytecode, the form the prover proves it in.
//!
//! Upstream: `crates/isa/src/program.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const constants = @import("../constants.zig");
const primitives_field = @import("../primitives/field.zig");
const verifier_bytecode = @import("../verifier/bytecode.zig");
const isa = @import("isa.zig");
const assert = stdx.assert;
const K = field.K;
const Op = isa.Op;
const CompiledProgram = isa.CompiledProgram;
const Bytecode = verifier_bytecode.Bytecode;

const bus_bits = constants.bus_bits;

/// Operand slots of a bytecode tuple, after the opcode. Upstream: `BYTECODE_OPERANDS`.
pub const bytecode_operands = 12;
/// The bus tuple coordinate of the opcode: a bytecode tuple leads with its tag, pc and read
/// count. Upstream: `OPCODE_SLOT`.
pub const opcode_slot = 3;

comptime {
    assert(opcode_slot + 1 + bytecode_operands <= 1 << bus_bits);
}

/// Why a compiled program has no stacked bytecode. Upstream panics.
pub const Error = error{
    /// Not a power of two long, or longer than `2^bytecode_log_max`.
    BytecodeShape,
    /// The storage is smaller than the program needs.
    LimitExceeded,
};

/// `g^e` for every `e` below `2^32`, from two tables of `2^16` powers: `e = hi * 2^16 + lo`
/// is one load, or two and a product. Upstream builds them once per process, behind `g_pow`.
pub const GPowTables = struct {
    low: [half]u64,
    high: [half]u64,

    const half = 1 << 16;

    pub fn init(target: *GPowTables) void {
        var power = K.one;
        for (&target.low) |*slot| {
            slot.* = power.word;
            power = primitives_field.multiply_by_g(power);
        }
        // `power` is now `g^(2^16)`, the step of the high table.
        const step = power;
        power = K.one;
        for (&target.high) |*slot| {
            slot.* = power.word;
            power = power.multiply(step);
        }
        assert(target.low[1] == K.generator.word);
        assert(target.high[1] == step.word);
    }
};

/// `g^e`, the word of `K`. Upstream: `g_pow`.
pub fn g_pow(tables: *const GPowTables, e: u32) u64 {
    const high = e >> 16;
    const low = e & 0xFFFF;
    if (high == 0) return tables.low[low];
    const result = (K{ .word = tables.low[low] }).multiply(.{ .word = tables.high[high] });
    assert(result.word != 0);
    assert(high < GPowTables.half);
    return result.word;
}

/// An instruction's bytecode tuple after its pc: the opcode `g^op`, then the operand slots,
/// offsets as g-powers, a `SET` immediate as its two limbs and the flags as 0 or 1. Unused slots
/// are zero. Upstream: `encode`.
pub fn encode(tables: *const GPowTables, op: *const Op) [1 + bytecode_operands]u64 {
    var tuple: [1 + bytecode_operands]u64 = @splat(0);
    const opcode: u32 = @backingInt(std.meta.activeTag(op.*));
    var offsets: [8]u32 = undefined;
    var offsets_count: u32 = 0;
    var words: [4]u64 = undefined;
    var words_count: u32 = 0;
    switch (op.*) {
        .xor, .mul => |ternary| {
            offsets[0..3].* = .{ ternary.a, ternary.b, ternary.c };
            offsets_count = 3;
        },
        .set => |set| {
            offsets[0] = set.o;
            offsets_count = 1;
            words[0..2].* = .{ set.k.c0, set.k.c1 };
            words_count = 2;
        },
        .deref => |deref| {
            offsets[0..3].* = .{ deref.o1, deref.o2, deref.o3 };
            offsets_count = 3;
            words[0..2].* = .{ @intFromBool(deref.mode.f_pc()), @intFromBool(deref.mode.f_fp()) };
            words_count = 2;
        },
        .jump => |jump| {
            offsets[0..3].* = .{ jump.oc, jump.od, jump.of };
            offsets_count = 3;
        },
        .keccak => |keccak| {
            offsets = .{
                keccak.m[0], keccak.m[1], keccak.m[2], keccak.m[3],
                keccak.tail, keccak.b8,   keccak.cap,  keccak.out,
            };
            offsets_count = 8;
            const flags = keccak.out_cells.flags();
            words = .{
                @intFromBool(keccak.in_odd), @intFromBool(keccak.out_odd),
                @intFromBool(flags.two),     @intFromBool(flags.all),
            };
            words_count = 4;
        },
    }
    assert(1 + offsets_count + words_count <= tuple.len);
    tuple[0] = g_pow(tables, opcode);
    for (offsets[0..offsets_count], 1..) |offset, slot| tuple[slot] = g_pow(tables, offset);
    for (words[0..words_count], 1 + offsets_count..) |word, slot| tuple[slot] = word;
    assert(tuple[0] == @as(u64, 1) << @intCast(opcode));
    return tuple;
}

/// A compiled program and its stacked bytecode. Upstream: `Program`, which owns the compiled
/// program. Here the caller does, and owns the storage the bytecode is in.
pub const Program = struct {
    compiled: *const CompiledProgram,
    /// Bus coordinate `s` of every instruction at `s * prog.len`, for `s < 2^bus_bits`.
    stacked_bytecode: []const u64,
    /// `stacked_bytecode` prepared for the verifier, with its Fiat-Shamir IV.
    bytecode: Bytecode,

    /// The words of the stacked bytecode of a program of `prog_count` instructions.
    pub fn stacked_words(prog_count: u64) u64 {
        assert(prog_count > 0);
        assert(prog_count <= @as(u64, 1) << constants.bytecode_log_max);
        return prog_count << bus_bits;
    }

    /// Upstream: `From<CompiledProgram> for Program`.
    pub fn init(target: *Program, options: struct {
        compiled: *const CompiledProgram,
        tables: *const GPowTables,
        /// At least `stacked_words(prog.len)` words.
        stacked_bytecode: []u64,
        /// At least `Bytecode.storage_size(stacked_words(prog.len))` bytes.
        bytecode_storage: []align(8) u8,
    }) Error!void {
        const prog = options.compiled.prog;
        if (!std.math.isPowerOfTwo(prog.len)) return error.BytecodeShape;
        if (prog.len > @as(u64, 1) << constants.bytecode_log_max) return error.BytecodeShape;
        const words_count = stacked_words(prog.len);
        if (options.stacked_bytecode.len < words_count) return error.LimitExceeded;
        const stacked = options.stacked_bytecode[0..@intCast(words_count)];
        @memset(stacked, 0);
        for (prog, 0..) |*op, pc| {
            const tuple = encode(options.tables, op);
            for (tuple, 0..) |word, i| stacked[(opcode_slot + i) * prog.len + pc] = word;
        }
        target.compiled = options.compiled;
        target.stacked_bytecode = stacked;
        target.bytecode.init(options.bytecode_storage, stacked) catch |err| switch (err) {
            error.LimitExceeded => return error.LimitExceeded,
            // `encode` gives the encoding of a program, which upstream asserts.
            else => return error.BytecodeShape,
        };
        assert(target.bytecode.len() == words_count);
        assert(target.stacked_bytecode.len == words_count);
    }
};

test "isa: g_pow matches square and multiply on both sides of the 2^16 boundary" {
    const tables = try std.testing.allocator.create(GPowTables);
    defer std.testing.allocator.destroy(tables);
    tables.init();
    const exponents = [_]u32{
        0, 1, 63, 64, (1 << 16) - 1, 1 << 16, (1 << 16) + 1, 1 << 28, std.math.maxInt(u32),
    };
    for (exponents) |e| {
        try std.testing.expectEqual(primitives_field.g_pow(e).word, g_pow(tables, e));
    }
}
