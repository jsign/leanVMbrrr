//! Merkle openings: one full path per query.
//!
//! Upstream: `crates/verifier/src/merkle.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const assert = stdx.assert;
const K = field.K;
const Digest = keccak.Digest;

pub const Node = [keccak.digest_bytes]u8;

pub const Pair = struct { left: *const Node, right: *const Node };

pub fn hash_pair(pair: Pair) Digest {
    var bytes: [2 * keccak.digest_bytes]u8 = undefined;
    bytes[0..keccak.digest_bytes].* = pair.left.*;
    bytes[keccak.digest_bytes..].* = pair.right.*;
    return keccak.keccak256(&bytes);
}

/// The hash of a leaf image: its words, little-endian, end to end.
pub fn hash_leaf(image: []const K) Digest {
    // A slice of K is its transport image already: `field.zig` asserts the layout.
    const bytes = std.mem.sliceAsBytes(image);
    assert(bytes.len == image.len * @sizeOf(K));
    return keccak.keccak256(bytes);
}

/// One query's own opening, the form the verifier reads.
pub const MerklePath = struct {
    leaf_index: u64,
    /// The whole leaf image, its zero prefix included.
    leaf: []const K,
    /// Bottom level first.
    siblings: []const Node,

    pub fn root(path: *const MerklePath) Digest {
        // A level's bit of the position is a shift below the word's width.
        assert(path.siblings.len < 64);
        // The position is a leaf of a tree of this height.
        assert(path.leaf_index >> @intCast(path.siblings.len) == 0);
        var node = hash_leaf(path.leaf);
        for (path.siblings, 0..) |*sibling, level| {
            const right_child = (path.leaf_index >> @intCast(level)) & 1 == 1;
            node = if (right_child)
                hash_pair(.{ .left = sibling, .right = &node.bytes })
            else
                hash_pair(.{ .left = &node.bytes, .right = sibling });
        }
        return node;
    }

    pub fn equal(a: *const MerklePath, b: *const MerklePath) bool {
        if (a.leaf_index != b.leaf_index) return false;
        if (a.leaf.len != b.leaf.len) return false;
        if (a.siblings.len != b.siblings.len) return false;
        for (a.leaf, b.leaf) |word_a, word_b| {
            if (word_a.word != word_b.word) return false;
        }
        for (a.siblings, b.siblings) |*sibling_a, *sibling_b| {
            if (!std.mem.eql(u8, sibling_a, sibling_b)) return false;
        }
        return true;
    }
};

test "verifier: a Merkle path climbs to the root of its tree" {
    const rows = [4][2]K{
        .{ .{ .word = 1 }, .{ .word = 2 } },
        .{ .{ .word = 3 }, .{ .word = 4 } },
        .{ .{ .word = 5 }, .{ .word = 6 } },
        .{ .{ .word = 7 }, .{ .word = 8 } },
    };
    var leaves: [4]Node = undefined;
    for (&leaves, &rows) |*leaf, *row| leaf.* = hash_leaf(row).bytes;
    // The leaf image is the words' little-endian bytes.
    var image: [16]u8 = @splat(0);
    image[0] = 1;
    image[8] = 2;
    try std.testing.expectEqualSlices(u8, &keccak.keccak256(&image).bytes, &leaves[0]);

    const parents = [2]Node{
        hash_pair(.{ .left = &leaves[0], .right = &leaves[1] }).bytes,
        hash_pair(.{ .left = &leaves[2], .right = &leaves[3] }).bytes,
    };
    const top = hash_pair(.{ .left = &parents[0], .right = &parents[1] });
    for (0..4) |query| {
        const siblings = [2]Node{ leaves[query ^ 1], parents[(query / 2) ^ 1] };
        const path: MerklePath = .{
            .leaf_index = query,
            .leaf = &rows[query],
            .siblings = &siblings,
        };
        try std.testing.expect(path.root().equal(&top));
        try std.testing.expect(path.equal(&path));
        const moved: MerklePath = .{
            .leaf_index = query ^ 1,
            .leaf = &rows[query],
            .siblings = &siblings,
        };
        try std.testing.expect(!moved.root().equal(&top));
        try std.testing.expect(!moved.equal(&path));
    }
}
