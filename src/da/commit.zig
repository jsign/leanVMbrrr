//! The cell and blob commitments: each blob's Merkle tree over its cells' digests, the tree over
//! the blob roots padded to `da_max_rows`, the commitment that binds its root to the blob count,
//! and the cells' openings.
//!
//! Upstream: `crates/lean_da/src/commit.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const keccak = @import("../keccak.zig");
const merkle = @import("../verifier/merkle.zig");
const da = @import("da.zig");
const encode = @import("encode.zig");
const assert = stdx.assert;
const Blob = da.Blob;
const Cell = da.Cell;
const Codeword = da.Codeword;
const Symbol = da.Symbol;
const Encoder = encode.Encoder;

const cells_per_row = da.cells_per_row;
const cell_symbols = da.cell_symbols;
const da_max_rows = da.da_max_rows;

/// A digest: a cell's, or a node's of a tree. Upstream: `Hash`.
pub const Node = [keccak.digest_bytes]u8;

/// Nodes in one blob's flat Merkle tree. Upstream: `BLOB_MERKLE_NODES`.
pub const blob_tree_nodes = 2 * cells_per_row - 1;
/// Nodes in the flat Merkle tree over the blob roots.
pub const root_tree_nodes = 2 * da_max_rows - 1;
/// Length of a Merkle path to authenticate a cell. Upstream: `MERKLE_PATH_LEN`.
pub const merkle_path_len = std.math.log2_int(u32, cells_per_row) +
    std.math.log2_int(u32, da_max_rows);
/// The bytes of a cell, which its digest hashes.
const cell_bytes = cell_symbols * @sizeOf(Symbol);

comptime {
    assert(merkle_path_len == 12);
    assert(std.math.isPowerOfTwo(cells_per_row));
    assert(da_max_rows <= std.math.maxInt(u8));
}

/// The number of blobs is not 1 to `da_max_rows`. Upstream: `BlobCountError`.
pub const Error = error{BlobCount};

/// The encoded blobs and their Merkle trees: what a builder keeps to answer samples and to
/// aggregate the blobs with leanVM. Upstream: `BlobMatrix`.
pub const BlobMatrix = struct {
    /// One codeword per blob; the zero padding rows are not stored.
    codewords: [da_max_rows]Codeword,
    /// Each blob's flat Merkle tree: its cell digests, then each level, its root last.
    blob_trees: [da_max_rows][blob_tree_nodes]Node,
    /// The flat Merkle tree over the blob roots, padded to `da_max_rows`, its root last.
    root_tree: [root_tree_nodes]Node,
    count: u32,
    /// The transforms the encoding runs.
    encoder: Encoder,

    /// Encode the blobs and commit to them: 1 to `da_max_rows` of them. Upstream: `build`.
    pub fn init(target: *BlobMatrix, blobs: []const Blob) Error!void {
        if (blobs.len < 1 or blobs.len > da_max_rows) return error.BlobCount;
        target.count = @intCast(blobs.len);
        target.encoder.init();
        for (blobs, target.codewords[0..blobs.len]) |*blob, *codeword| {
            target.encoder.encode_row(blob, codeword);
        }
        const padding = root_of_padding_blob();
        for (target.root_tree[0..da_max_rows], 0..) |*leaf, index| {
            if (index < blobs.len) {
                blob_tree(&target.codewords[index], &target.blob_trees[index]);
                leaf.* = target.blob_trees[index][blob_tree_nodes - 1];
            } else {
                leaf.* = padding;
            }
        }
        fill_levels(&target.root_tree);
        assert(target.count >= 1);
        assert(target.count <= da_max_rows);
    }

    /// The number of blobs, without padding. Upstream: `n_blobs`.
    pub fn blobs_count(matrix: *const BlobMatrix) u32 {
        assert(matrix.count >= 1);
        assert(matrix.count <= da_max_rows);
        return matrix.count;
    }

    /// Blob `blob`, encoded (null out of range). The encoding is systematic: the first
    /// `blob_symbols` symbols are the blob, and any `blob_symbols` of them recover it.
    /// Upstream: `row`.
    pub fn row(matrix: *const BlobMatrix, blob: u32) ?*const Codeword {
        assert(matrix.count <= da_max_rows);
        if (blob >= matrix.count) return null;
        return &matrix.codewords[blob];
    }

    /// Cell `column` of blob `blob` (null out of range). Upstream: `cell`. Its `column`, the cell
    /// of every blob at one index, is this over the blobs.
    pub fn cell(matrix: *const BlobMatrix, blob: u32, column: u32) ?*const Cell {
        const codeword = matrix.row(blob) orelse return null;
        if (column >= cells_per_row) return null;
        const result = codeword[column * cell_symbols ..][0..cell_symbols];
        assert(result.len == cell_symbols);
        return result;
    }

    /// The commitment: the root of the tree over the blob roots, hashed with the blob count.
    /// Upstream: `commitment`.
    pub fn commitment(matrix: *const BlobMatrix) Node {
        const count = matrix.blobs_count();
        assert(count >= 1);
        return mix_in_count(&matrix.root_tree[root_tree_nodes - 1], count);
    }

    /// The Merkle path of cell `column` of blob `blob`, which `verify_cell` checks, into
    /// `target`: false out of range. Upstream: `merkle_path_for_cell`.
    pub fn merkle_path_for_cell(
        matrix: *const BlobMatrix,
        position: struct { blob: u32, column: u32 },
        target: *[merkle_path_len]Node,
    ) bool {
        if (position.blob >= matrix.count) return false;
        if (position.column >= cells_per_row) return false;
        const below = siblings(&matrix.blob_trees[position.blob], position.column, target);
        const above = siblings(&matrix.root_tree, position.blob, target[below..]);
        assert(below + above == merkle_path_len);
        return true;
    }
};

/// The siblings of `leaf` in a flat tree, from the leaves up, into the front of `target`; returns
/// how many. Upstream: `siblings`.
fn siblings(tree: []const Node, leaf: u32, target: []Node) u32 {
    assert(tree.len % 2 == 1);
    var base: u64 = 0;
    var width: u64 = (tree.len + 1) / 2;
    var index: u64 = leaf;
    var count: u32 = 0;
    // A level a step: at most as many as the tree's height.
    for (0..64) |_| {
        if (width <= 1) break;
        target[count] = tree[@intCast(base + (index ^ 1))];
        count += 1;
        base += width;
        width /= 2;
        index /= 2;
    }
    assert(width == 1);
    assert(base + 1 == tree.len);
    return count;
}

/// What a cell's opening claims: that `cell` is cell `column` of blob `blob` under the commitment
/// `root` to `blobs_count` blobs.
pub const Opening = struct {
    root: *const Node,
    blobs_count: u32,
    blob: u32,
    column: u32,
};

/// Whether `path` proves the opening's cell. Upstream: `verify_cell`.
pub fn verify_cell(opening: Opening, cell: *const Cell, path: *const [merkle_path_len]Node) bool {
    if (opening.blobs_count > da_max_rows) return false;
    if (opening.blob >= opening.blobs_count) return false;
    if (opening.column >= cells_per_row) return false;
    var position: u64 = @as(u64, cells_per_row) * opening.blob + opening.column;
    var node = cell_digest(cell);
    for (path) |*sibling| {
        node = if (position % 2 == 0)
            merkle.hash_pair(.{ .left = &node, .right = sibling }).bytes
        else
            merkle.hash_pair(.{ .left = sibling, .right = &node }).bytes;
        position /= 2;
    }
    assert(position == 0);
    const reached = mix_in_count(&node, opening.blobs_count);
    return std.mem.eql(u8, &reached, opening.root);
}

/// `H(tree_root || blobs_count)`, the count a 32-byte little-endian word. Upstream:
/// `mix_in_count`.
fn mix_in_count(tree_root: *const Node, blobs_count: u32) Node {
    assert(blobs_count <= da_max_rows);
    var count: Node = @splat(0);
    count[0] = @intCast(blobs_count);
    return merkle.hash_pair(.{ .left = tree_root, .right = &count }).bytes;
}

/// A cell's digest: its symbols as the bytes a digest takes, each little-endian.
fn cell_digest(cell: *const Cell) Node {
    const bytes = std.mem.asBytes(cell);
    assert(bytes.len == cell_bytes);
    assert(bytes[0] == @as(u8, @truncate(cell[0])));
    return keccak.keccak256(bytes).bytes;
}

/// The root of a padding blob, the zero codeword. Its cells are all alike, and so is each level
/// of its tree. Upstream: `root_of_padding_blob`, which hashes the zero codeword's whole tree.
pub fn root_of_padding_blob() Node {
    const zeros: [cell_bytes]u8 = @splat(0);
    var node = keccak.keccak256(&zeros).bytes;
    var width: u32 = cells_per_row;
    for (0..std.math.log2_int(u32, cells_per_row)) |_| {
        node = merkle.hash_pair(.{ .left = &node, .right = &node }).bytes;
        width /= 2;
    }
    assert(width == 1);
    assert(!std.mem.allEqual(u8, &node, 0));
    return node;
}

/// A blob's flat Merkle tree, its leaves the cell digests. Upstream: `blob_merkle_nodes`.
fn blob_tree(codeword: *const Codeword, tree: *[blob_tree_nodes]Node) void {
    for (tree[0..cells_per_row], 0..) |*leaf, index| {
        leaf.* = cell_digest(codeword[index * cell_symbols ..][0..cell_symbols]);
    }
    fill_levels(tree);
    assert(tree.len == blob_tree_nodes);
    assert(cells_per_row * cell_symbols == codeword.len);
}

/// Fills each level of a flat tree from its leaves, the first half, up to its root, last. Unlike
/// a commitment's tree, the leaves are digests already and are not hashed again. Upstream:
/// `fill_levels`.
fn fill_levels(tree: []Node) void {
    assert(tree.len % 2 == 1);
    var base: u64 = 0;
    var width: u64 = (tree.len + 1) / 2;
    assert(std.math.isPowerOfTwo(width));
    for (0..64) |_| {
        if (width <= 1) break;
        const next = base + width;
        for (0..width / 2) |pair| {
            const left = &tree[@intCast(base + 2 * pair)];
            const right = &tree[@intCast(base + 2 * pair + 1)];
            tree[@intCast(next + pair)] = merkle.hash_pair(.{ .left = left, .right = right }).bytes;
        }
        base = next;
        width /= 2;
    }
    assert(base + 1 == tree.len);
}

const testing = std.testing;

/// Fills the blobs with `encode.test_symbols(seed)`, which stands in for upstream's `payload`.
fn test_blobs(blobs: []Blob, seed: u64) void {
    assert(blobs.len > 0);
    const symbols: [*]Symbol = @ptrCast(blobs.ptr);
    encode.test_symbols(symbols[0 .. blobs.len * da.blob_symbols], seed);
}

/// The root of a flat list of digests, pair by pair, as upstream's tests compute it.
fn test_root(level: []Node) Node {
    assert(std.math.isPowerOfTwo(level.len));
    var width = level.len;
    while (width > 1) : (width /= 2) {
        for (0..width / 2) |pair| {
            level[pair] = merkle.hash_pair(.{
                .left = &level[2 * pair],
                .right = &level[2 * pair + 1],
            }).bytes;
        }
    }
    assert(width == 1);
    return level[0];
}

// Upstream: `known_answer`, `commit.rs:225`. The commitment to fixed blobs, against a value
// computed once: the guest's tables come from the same NTT.
test "da: the commitment to fixed blobs is upstream's known answer" {
    const gpa = testing.allocator;
    const blobs = try gpa.alloc(Blob, 3);
    defer gpa.free(blobs);
    const symbols: [*]Symbol = @ptrCast(blobs.ptr);
    const multiplier: u128 = 0x9E37_79B9_7F4A_7C15_F39C_C060_5CED_C835;
    for (symbols[0 .. 3 * da.blob_symbols], 0..) |*symbol, i| {
        symbol.* = multiplier *% (@as(u128, i) + 1);
    }
    const matrix = try gpa.create(BlobMatrix);
    defer gpa.destroy(matrix);
    try matrix.init(blobs);
    var expected: Node = undefined;
    _ = try std.fmt.hexToBytes(
        &expected,
        "ffd0a16698606ff2ce06149af0eb9fbcf06166abb7ffd23ba50b2b618ed231fd",
    );
    try testing.expectEqualSlices(u8, &expected, &matrix.commitment());
}

// Upstream: `commitment_is_the_tree_of_blob_trees`, `commit.rs:236`. Each blob root is the root
// over its cells, and the commitment the root over the blob roots, padded to `da_max_rows` with
// the zero codeword's, then hashed with the blob count.
test "da: the commitment is the tree of the blob trees" {
    const gpa = testing.allocator;
    const rows = 5;
    const blobs = try gpa.alloc(Blob, rows);
    defer gpa.free(blobs);
    test_blobs(blobs, 1);
    const matrix = try gpa.create(BlobMatrix);
    defer gpa.destroy(matrix);
    try matrix.init(blobs);
    const zero = try gpa.create(Codeword);
    defer gpa.destroy(zero);
    @memset(zero, 0);

    var blob_roots: [da_max_rows]Node = undefined;
    var cells: [cells_per_row]Node = undefined;
    for (&blob_roots, 0..) |*root, i| {
        const codeword = if (i < rows) matrix.row(@intCast(i)).? else zero;
        for (&cells, 0..) |*digest, j| {
            digest.* = keccak.keccak256(std.mem.sliceAsBytes(
                codeword[j * cell_symbols ..][0..cell_symbols],
            )).bytes;
        }
        if (i < rows) {
            const tree = &matrix.blob_trees[i];
            try testing.expectEqualSlices(Node, &cells, tree[0..cells_per_row]);
        }
        root.* = test_root(&cells);
        if (i < rows) try testing.expectEqual(root.*, matrix.blob_trees[i][blob_tree_nodes - 1]);
    }
    for (blobs, 0..) |*blob, i| {
        const row = matrix.row(@intCast(i)).?;
        try testing.expectEqualSlices(Symbol, blob, row[0..da.blob_symbols]);
    }
    try testing.expect(matrix.row(rows) == null);
    for ([_]u32{ 0, cells_per_row - 1 }) |j| {
        for (0..rows) |i| {
            const row = matrix.row(@intCast(i)).?;
            const expected = row[j * cell_symbols ..][0..cell_symbols];
            try testing.expectEqualSlices(Symbol, expected, matrix.cell(@intCast(i), j).?);
        }
    }
    try testing.expect(matrix.cell(0, cells_per_row) == null);
    try testing.expectEqual(mix_in_count(&test_root(&blob_roots), rows), matrix.commitment());
    try testing.expectEqual(blob_roots[da_max_rows - 1], root_of_padding_blob());
}

// Upstream: `encoding_is_linear`, `commit.rs:282`. Encoding commutes with XOR of payloads.
test "da: the encoding is linear" {
    const gpa = testing.allocator;
    const blobs = try gpa.alloc(Blob, 6);
    defer gpa.free(blobs);
    test_blobs(blobs[0..2], 1);
    test_blobs(blobs[2..4], 7);
    for (blobs[4..6], blobs[0..2], blobs[2..4]) |*sum, *a, *b| {
        for (sum, a, b) |*z, x, y| z.* = x ^ y;
    }
    const matrices = try gpa.alloc(BlobMatrix, 3);
    defer gpa.free(matrices);
    for (matrices, 0..) |*matrix, k| try matrix.init(blobs[2 * k ..][0..2]);
    for (0..2) |i| {
        const a = matrices[0].row(@intCast(i)).?;
        const b = matrices[1].row(@intCast(i)).?;
        const sum = matrices[2].row(@intCast(i)).?;
        for (a, b, sum) |x, y, z| try testing.expectEqual(z, x ^ y);
    }
}

// Upstream: `commitment_binds_the_blob_count`, `commit.rs:294`. A trailing zero blob changes the
// commitment.
test "da: the commitment binds the blob count" {
    const gpa = testing.allocator;
    const blobs = try gpa.alloc(Blob, 4);
    defer gpa.free(blobs);
    test_blobs(blobs[0..3], 3);
    @memset(&blobs[3], 0);
    const matrices = try gpa.alloc(BlobMatrix, 2);
    defer gpa.free(matrices);
    try matrices[0].init(blobs[0..3]);
    try matrices[1].init(blobs);
    try testing.expect(!std.mem.eql(u8, &matrices[0].commitment(), &matrices[1].commitment()));
    try testing.expectError(error.BlobCount, matrices[0].init(blobs[0..0]));
}

// Upstream: `openings_verify`, `commit.rs:304`. A path proves its cell, and not another cell,
// position or blob count.
test "da: a cell's path proves it, and nothing else" {
    const gpa = testing.allocator;
    const blobs = try gpa.alloc(Blob, 3);
    defer gpa.free(blobs);
    test_blobs(blobs, 5);
    const matrix = try gpa.create(BlobMatrix);
    defer gpa.destroy(matrix);
    try matrix.init(blobs);
    const root = matrix.commitment();
    const positions = [_][2]u32{ .{ 0, 0 }, .{ 1, 77 }, .{ 2, cells_per_row - 1 } };
    for (positions) |position| {
        const blob, const column = position;
        const cell_opened = matrix.cell(blob, column).?;
        var path: [merkle_path_len]Node = undefined;
        try testing.expect(matrix.merkle_path_for_cell(.{ .blob = blob, .column = column }, &path));
        const opening: Opening = .{
            .root = &root,
            .blobs_count = 3,
            .blob = blob,
            .column = column,
        };
        try testing.expect(verify_cell(opening, cell_opened, &path));
        var other = cell_opened.*;
        other[0] ^= 1;
        try testing.expect(!verify_cell(opening, &other, &path));
        var moved = opening;
        moved.column = (column + 1) % cells_per_row;
        try testing.expect(!verify_cell(moved, cell_opened, &path));
        var recounted = opening;
        recounted.blobs_count = 4;
        try testing.expect(!verify_cell(recounted, cell_opened, &path));
    }
    var path: [merkle_path_len]Node = undefined;
    try testing.expect(!matrix.merkle_path_for_cell(.{ .blob = 3, .column = 0 }, &path));
}
