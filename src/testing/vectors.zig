//! Reads the files under `vectors/` in tests. `vectors/manifest.zon` pins each one by SHA-256.

const std = @import("std");
const build_options = @import("build_options");
const stdx = @import("../stdx.zig");
const assert = stdx.assert;

/// No vector is larger than this. GitHub rejects files over 100 MB.
pub const file_bytes_max = 100 * 1000 * 1000;

/// The whole file `vectors/<path>`. The caller frees it.
pub fn read(gpa: std.mem.Allocator, path: []const u8) ![]u8 {
    assert(path.len > 0);
    assert(path[0] != '/');
    const io = std.testing.io;
    var dir = try std.Io.Dir.cwd().openDir(io, build_options.vectors_path, .{});
    defer dir.close(io);

    return dir.readFileAlloc(io, path, gpa, .limited(file_bytes_max));
}

/// Decodes `0x`-prefixed or bare hex into `target`, and returns the bytes written.
pub fn hex_decode(target: []u8, text: []const u8) ![]u8 {
    const digits = if (std.mem.startsWith(u8, text, "0x")) text[2..] else text;
    assert(digits.len <= text.len);
    if (digits.len % 2 != 0) return error.InvalidHex;
    if (digits.len / 2 > target.len) return error.NoSpaceLeft;
    const result = try std.fmt.hexToBytes(target, digits);
    assert(result.len == digits.len / 2);
    return result;
}

test "vectors: the upstream files are readable" {
    const gpa = std.testing.allocator;
    const commit = try read(gpa, "upstream/lean_sphincs/ethlib/COMMIT");
    defer gpa.free(commit);
    try std.testing.expectEqualStrings("c4474ed422d83b6b735ef802ee43960abe1b788f\n", commit);
    const known_answer = try read(gpa, "upstream/lean_xmss/known_answer.hex");
    defer gpa.free(known_answer);
    try std.testing.expect(known_answer.len > 0);

    var buffer: [4]u8 = undefined;
    try std.testing.expectEqualSlices(u8, &.{ 0xde, 0xad }, try hex_decode(&buffer, "0xdead"));
    try std.testing.expectError(error.InvalidHex, hex_decode(&buffer, "0xabc"));
    try std.testing.expectError(error.NoSpaceLeft, hex_decode(&buffer, "0x0102030405"));
}
