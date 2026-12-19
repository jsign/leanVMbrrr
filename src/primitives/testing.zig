//! What the tests of the primitives share: a cursor over a vector file, the worker counts a test
//! of parallel code runs at, and a generator for the tests ported from upstream's unit tests.
//!
//! A file of `vectors/generated/prover_primitives/` is a sequence of little-endian `u64` words.
//! `oracle/src/bin/prover_primitives.rs` documents what each file holds.

const std = @import("std");
const stdx = @import("../stdx.zig");
const root_field = @import("../field.zig");
const vectors = @import("../testing/vectors.zig");
const assert = stdx.assert;
const K = root_field.K;
const E = root_field.E;

/// One worker, then several: the results must be the same bytes at each.
pub const worker_counts = [_]u32{ 1, 2, 3, 8 };
/// What the arena of a test holds: the largest table a vector asks for, with its scratch.
pub const arena_bytes = 64 * 1024 * 1024;
/// No vector holds a list longer than this.
const count_max = 1 << 24;

pub const Reader = struct {
    words: []const u64,
    position: u64,

    /// Reads `vectors/<path>` into words, so that a list in it is a slice of K or of E.
    pub fn open(gpa: std.mem.Allocator, path: []const u8) !Reader {
        assert(std.mem.endsWith(u8, path, ".bin"));
        const file = try vectors.read(gpa, path);
        defer gpa.free(file);
        if (file.len % 8 != 0) return error.VectorNotWords;

        const words = try gpa.alloc(u64, file.len / 8);
        @memcpy(std.mem.sliceAsBytes(words), file);
        assert(words.len * 8 == file.len);
        return .{ .words = words, .position = 0 };
    }

    pub fn close(reader: *Reader, gpa: std.mem.Allocator) void {
        assert(reader.position <= reader.words.len);
        gpa.free(reader.words);
        reader.* = undefined;
    }

    pub fn word(reader: *Reader) u64 {
        assert(reader.position < reader.words.len);
        const result = reader.words[@intCast(reader.position)];
        reader.position += 1;
        return result;
    }

    /// A word that counts what follows it.
    pub fn count(reader: *Reader) u64 {
        const result = reader.word();
        assert(result <= count_max);
        assert(result <= reader.words.len);
        return result;
    }

    pub fn words_slice(reader: *Reader, length: u64) []const u64 {
        assert(reader.position <= reader.words.len);
        assert(length <= reader.words.len - reader.position);
        const result = reader.words[@intCast(reader.position)..][0..@intCast(length)];
        reader.position += length;
        return result;
    }

    pub fn element(reader: *Reader) E {
        const c0 = reader.word();
        const c1 = reader.word();
        const c2 = reader.word();
        return .{ .c0 = c0, .c1 = c1, .c2 = c2 };
    }

    pub fn elements(reader: *Reader, length: u64) []const E {
        assert(length <= count_max);
        const result: []const E = @ptrCast(reader.words_slice(3 * length));
        assert(result.len == length);
        return result;
    }

    pub fn elements_k(reader: *Reader, length: u64) []const K {
        assert(length <= count_max);
        const result: []const K = @ptrCast(reader.words_slice(length));
        assert(result.len == length);
        return result;
    }

    /// `length` bytes, which the file pads with zeros to whole words.
    pub fn bytes(reader: *Reader, length: u64) []const u8 {
        const padded = reader.words_slice(stdx.div_ceil(length, 8));
        const result = std.mem.sliceAsBytes(padded)[0..@intCast(length)];
        assert(result.len == length);
        for (std.mem.sliceAsBytes(padded)[@intCast(length)..]) |byte| assert(byte == 0);
        return result;
    }

    /// A test reads its whole file: what it leaves unread, it does not check.
    pub fn expect_end(reader: *const Reader) !void {
        assert(reader.position <= reader.words.len);
        try std.testing.expectEqual(reader.words.len, reader.position);
    }
};

/// Two lists of E, compared as words so that a failure prints the limbs that differ.
pub fn expect_elements(expected: []const E, actual: []const E) !void {
    const expected_words: []const u64 = @ptrCast(expected);
    const actual_words: []const u64 = @ptrCast(actual);
    assert(expected_words.len == 3 * expected.len);
    assert(actual_words.len == 3 * actual.len);
    try std.testing.expectEqualSlices(u64, expected_words, actual_words);
}

/// SplitMix64, for the tests that draw their own inputs: the ones ported from upstream's unit
/// tests, which compare two of our own results, so the inputs need not be upstream's.
pub fn next_word(state: *u64) u64 {
    state.* +%= 0x9E37_79B9_7F4A_7C15;
    var z = state.*;
    z = (z ^ (z >> 30)) *% 0xBF58_476D_1CE4_E5B9;
    z = (z ^ (z >> 27)) *% 0x94D0_49BB_1331_11EB;
    return z ^ (z >> 31);
}

pub fn next_element(state: *u64) E {
    const c0 = next_word(state);
    const c1 = next_word(state);
    const c2 = next_word(state);
    return .{ .c0 = c0, .c1 = c1, .c2 = c2 };
}

test "primitives: the test generator is SplitMix64" {
    // The first outputs from the seed 0, as its reference implementation gives them.
    var state: u64 = 0;
    try std.testing.expectEqual(0xE220A8397B1DCDAF, next_word(&state));
    try std.testing.expectEqual(0x6E789E6AA1B965F4, next_word(&state));
    const element = next_element(&state);
    try std.testing.expectEqual(0x06C45D188009454F, element.c0);
}
