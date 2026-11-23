//! The proof's one encoding, `to_bytes`, and its decoding, which unprunes each Merkle phase.
//!
//! Every count and size is a little-endian `u32`, every word a little-endian `u64`.
//!
//! - The stream: its length, then each element as its two words.
//! - The number of phases, then each phase pruned: its queries' count and positions, in the order
//!   the verifier samples them; the tree's height, the leaf width, and the row width; the leaf at
//!   each distinct position, ascending, as its last row-width words, the ones before being zero
//!   in every leaf of the phase; then the siblings no other path's node gives, bottom level first
//!   and left to right within a level.
//!
//! The row width is the least that drops only zeros, and the sibling count follows from the
//! positions.
//!
//! Upstream: `crates/verifier/src/wire.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const field = @import("../field.zig");
const merkle = @import("merkle.zig");
const transcript = @import("transcript.zig");
const vectors = @import("../testing/vectors.zig");
const assert = stdx.assert;
const E = field.E;
const K = field.K;
const MerklePath = merkle.MerklePath;
const Node = merkle.Node;
const Proof = transcript.Proof;

const phases_max = constants.phases_max;
const queries_max = constants.queries_max;
const leaf_words_max = constants.leaf_words_max;
const height_max = constants.height_max;
const paths_max = phases_max * queries_max;

comptime {
    // A path's index within its phase travels through the scratch as a `u16`.
    assert(queries_max <= std.math.maxInt(u16));
    assert(@sizeOf(Node) == 32);
    assert(@sizeOf(E) == 16);
}

/// Where `from_bytes` unprunes a proof's Merkle phases: every path whole, at the wire format's
/// bounds, so that no proof asks for more. Two queries of one position share a leaf and its
/// siblings.
pub const Storage = struct {
    openings: [phases_max][]const MerklePath,
    paths: [paths_max]MerklePath,
    leaves: [paths_max * leaf_words_max]K,
    siblings: [paths_max * height_max]Node,
    scratch: Scratch,

    fn leaf(storage: *Storage, path: u32) *[leaf_words_max]K {
        assert(path < paths_max);
        return storage.leaves[@as(u64, path) * leaf_words_max ..][0..leaf_words_max];
    }

    fn path_siblings(storage: *Storage, path: u32) *[height_max]Node {
        assert(path < paths_max);
        return storage.siblings[@as(u64, path) * height_max ..][0..height_max];
    }
};

/// The phase being unpruned.
const Scratch = struct {
    queries: [queries_max]u32,
    /// The distinct positions, ascending.
    positions: [queries_max]u32,
    /// Where each distinct path's ancestor sits among the nodes of the level being climbed.
    path_nodes: [queries_max]u16,
    /// The nodes of that level, and their parents.
    levels: [2]Level,
    /// Each node's sibling, and where its parent sits among the parents.
    siblings: [queries_max]Node,
    parents: [queries_max]u16,
};

/// The nodes the paths climb through at one level, ascending.
const Level = struct {
    indexes: [queries_max]u64,
    hashes: [queries_max]Node,
    count: u32,
};

/// A phase's sizes, as its header gives them.
const Shape = struct {
    phase: u32,
    distinct: u32,
    height: u32,
    leaf_words: u32,
    row_words: u32,
};

/// At most what `to_bytes` writes for `proof`: every path whole.
pub fn bytes_max(proof: *const Proof) u64 {
    var result: u64 = 4 + @as(u64, proof.stream.len) * @sizeOf(E) + 4;
    for (proof.merkle_openings) |paths| {
        result += 4 * 4;
        for (paths) |*path| {
            result += 4 + path.leaf.len * @sizeOf(K) + path.siblings.len * @sizeOf(Node);
        }
    }
    assert(result >= 8);
    return result;
}

/// The one encoding of `proof`, written at the start of `target` and returned.
///
/// A proof no prover makes is a programmer error: one with an empty phase, with paths of two
/// shapes in a phase, or with more phases, queries, leaf words or tree levels than decoding
/// accepts.
pub fn to_bytes(proof: *const Proof, target: []u8) []u8 {
    assert(proof.merkle_openings.len <= phases_max);
    assert(target.len >= bytes_max(proof));
    var out: Writer = .{ .target = target, .length = 0 };
    out.u32_le(proof.stream.len);
    out.bytes(std.mem.sliceAsBytes(proof.stream));
    out.u32_le(proof.merkle_openings.len);
    for (proof.merkle_openings) |paths| write_phase(&out, paths);
    assert(out.length <= bytes_max(proof));
    return target[0..@intCast(out.length)];
}

/// The proof `bytes` encode, or null unless they are exactly one proof's encoding. Nothing is
/// verified. The proof reads its stream out of `bytes` and its openings out of `storage`, and
/// lives as long as both.
pub fn from_bytes(storage: *Storage, bytes: []const u8) ?Proof {
    var input: Reader = .{ .bytes = bytes };
    const length = input.u32_le() orelse return null;
    const stream_bytes = input.take(@as(u64, length) * @sizeOf(E)) orelse return null;
    const stream = std.mem.bytesAsSlice(E, stream_bytes);
    const phases = input.u32_le() orelse return null;
    if (phases > phases_max) return null;
    for (0..phases) |phase| {
        storage.openings[phase] = read_phase(storage, @intCast(phase), &input) orelse return null;
    }
    if (input.bytes.len != 0) return null;
    assert(stream.len == length);
    assert(phases <= phases_max);
    return .{ .stream = stream, .merkle_openings = storage.openings[0..phases] };
}

/// Prune a phase into its octopus: the fewest siblings that authenticate all its paths together,
/// a sibling being left out where another path's node gives it. No hashing.
fn write_phase(out: *Writer, paths: []const MerklePath) void {
    // A Merkle phase opens at least one path.
    assert(paths.len > 0);
    assert(paths.len <= queries_max);
    const height = paths[0].siblings.len;
    const leaf_words = paths[0].leaf.len;
    assert(leaf_words <= leaf_words_max);
    assert(height <= height_max);
    for (paths) |*path| {
        assert(path.leaf.len == leaf_words);
        assert(path.siblings.len == height);
    }

    var order: [queries_max]u16 = undefined;
    const distinct = distinct_paths(paths, &order);
    var zeros: u64 = leaf_words;
    for (distinct) |path| {
        const leaf = paths[path].leaf;
        var leading: u64 = 0;
        while (leading < leaf.len and leaf[leading].word == 0) leading += 1;
        zeros = @min(zeros, leading);
    }

    out.u32_le(paths.len);
    for (paths) |*path| out.u32_le(path.leaf_index);
    out.u32_le(height);
    out.u32_le(leaf_words);
    out.u32_le(leaf_words - zeros);
    for (distinct) |path| out.bytes(std.mem.sliceAsBytes(paths[path].leaf[@intCast(zeros)..]));
    for (0..height) |level| {
        write_level(out, paths, .{ .distinct = distinct, .level = @intCast(level) });
    }
}

/// The paths at distinct positions, ascending, the first of each position: their indexes.
fn distinct_paths(paths: []const MerklePath, order: *[queries_max]u16) []const u16 {
    assert(paths.len > 0);
    assert(paths.len <= queries_max);
    for (order[0..paths.len], 0..) |*slot, index| slot.* = @intCast(index);
    // The sort is stable, so the first path of a position stays first.
    std.sort.insertion(u16, order[0..paths.len], paths, struct {
        fn less_than(context: []const MerklePath, a: u16, b: u16) bool {
            return context[a].leaf_index < context[b].leaf_index;
        }
    }.less_than);
    var count: u32 = 1;
    for (order[1..paths.len]) |path| {
        if (paths[path].leaf_index == paths[order[count - 1]].leaf_index) continue;
        order[count] = path;
        count += 1;
    }
    assert(count <= paths.len);
    return order[0..count];
}

/// One level's siblings: each distinct node's, unless the node beside it is another path's.
fn write_level(
    out: *Writer,
    paths: []const MerklePath,
    options: struct { distinct: []const u16, level: u32 },
) void {
    assert(options.distinct.len > 0);
    assert(options.distinct.len <= queries_max);
    assert(options.level < height_max);
    var nodes: [queries_max]u64 = undefined;
    var firsts: [queries_max]u16 = undefined;
    var count: u32 = 0;
    for (options.distinct) |path| {
        const node = paths[path].leaf_index >> @intCast(options.level);
        if (count > 0 and nodes[count - 1] == node) continue;
        nodes[count] = node;
        firsts[count] = path;
        count += 1;
    }
    for (nodes[0..count], firsts[0..count], 0..) |node, path, index| {
        // The nodes ascend, so the node beside this one is a neighbor in the list or absent.
        const before = index > 0 and nodes[index - 1] == node ^ 1;
        const after = index + 1 < count and nodes[index + 1] == node ^ 1;
        if (!before and !after) out.bytes(&paths[path].siblings[options.level]);
    }
}

/// Unprune a phase's octopus back into its paths, hashing the nodes they share. Nothing is
/// authenticated here, the verifier checks every path; what is refused is anything but the one
/// encoding of a phase within the bounds.
fn read_phase(storage: *Storage, phase: u32, input: *Reader) ?[]const MerklePath {
    assert(phase < phases_max);
    const scratch = &storage.scratch;
    const count = input.u32_le() orelse return null;
    if (count > queries_max) return null;
    const queries = scratch.queries[0..count];
    for (queries) |*query| query.* = input.u32_le() orelse return null;
    const height = input.u32_le() orelse return null;
    const leaf_words = input.u32_le() orelse return null;
    const row_words = input.u32_le() orelse return null;

    const positions = distinct_positions(queries, &scratch.positions);
    if (height > height_max) return null;
    if (leaf_words > leaf_words_max) return null;
    if (row_words > leaf_words) return null;
    if (positions.len == 0) return null;
    if (@as(u64, positions[positions.len - 1]) >> @intCast(height) != 0) return null;

    const shape: Shape = .{
        .phase = phase,
        .distinct = @intCast(positions.len),
        .height = height,
        .leaf_words = leaf_words,
        .row_words = row_words,
    };
    read_leaves(storage, &shape, input) orelse return null;
    read_siblings(storage, &shape, input) orelse return null;

    const base = phase * queries_max;
    const paths = storage.paths[base..][0..count];
    assert(paths.len >= positions.len);
    for (paths, queries) |*path, query| {
        const distinct = base + position_find(positions, query);
        path.* = .{
            .leaf_index = query,
            .leaf = storage.leaf(distinct)[0..leaf_words],
            .siblings = storage.path_siblings(distinct)[0..height],
        };
    }
    return paths;
}

/// The queries' distinct positions, ascending, in `positions`.
fn distinct_positions(queries: []const u32, positions: *[queries_max]u32) []const u32 {
    assert(queries.len <= queries_max);
    if (queries.len == 0) return positions[0..0];
    @memcpy(positions[0..queries.len], queries);
    std.sort.insertion(u32, positions[0..queries.len], {}, std.sort.asc(u32));
    var count: u32 = 1;
    for (positions[1..queries.len]) |position| {
        if (position == positions[count - 1]) continue;
        positions[count] = position;
        count += 1;
    }
    assert(count <= queries.len);
    return positions[0..count];
}

/// Where `query` sits among the distinct positions. A query is a position.
fn position_find(positions: []const u32, query: u32) u32 {
    assert(positions.len > 0);
    assert(positions.len <= queries_max);
    var low: u32 = 0;
    var high: u32 = @intCast(positions.len);
    // The range halves each step.
    for (0..stdx.log2_ceil(queries_max) + 1) |_| {
        if (high - low <= 1) break;
        const middle = low + (high - low) / 2;
        if (positions[middle] <= query) low = middle else high = middle;
    }
    assert(positions[low] == query);
    return low;
}

/// The leaf at each distinct position: the zero words every leaf of the phase starts with, then
/// its row.
fn read_leaves(storage: *Storage, shape: *const Shape, input: *Reader) ?void {
    assert(shape.distinct > 0);
    assert(shape.row_words <= shape.leaf_words);
    const zeros = shape.leaf_words - shape.row_words;
    var first_word_nonzero = false;
    for (0..shape.distinct) |distinct| {
        const leaf = storage.leaf(shape.phase * queries_max + @as(u32, @intCast(distinct)));
        @memset(leaf[0..zeros], K.zero);
        input.words(leaf[zeros..shape.leaf_words]) orelse return null;
        if (shape.row_words > 0 and leaf[zeros].word != 0) first_word_nonzero = true;
    }
    // The rows start where the zero words every leaf starts with end.
    if (shape.row_words > 0 and !first_word_nonzero) return null;
}

/// Level by level, the nodes the paths climb through, and each path's sibling there.
fn read_siblings(storage: *Storage, shape: *const Shape, input: *Reader) ?void {
    assert(shape.distinct > 0);
    assert(shape.distinct <= queries_max);
    assert(shape.height <= height_max);
    const scratch = &storage.scratch;
    const base = shape.phase * queries_max;
    const leaves = &scratch.levels[0];
    for (0..shape.distinct) |distinct| {
        const path = base + @as(u32, @intCast(distinct));
        leaves.indexes[distinct] = scratch.positions[distinct];
        leaves.hashes[distinct] = merkle.hash_leaf(storage.leaf(path)[0..shape.leaf_words]).bytes;
        scratch.path_nodes[distinct] = @intCast(distinct);
    }
    leaves.count = shape.distinct;

    for (0..shape.height) |level| {
        climb(scratch, @intCast(level % 2), input) orelse return null;
        for (0..shape.distinct) |distinct| {
            const node = scratch.path_nodes[distinct];
            const path = base + @as(u32, @intCast(distinct));
            storage.path_siblings(path)[level] = scratch.siblings[node];
            scratch.path_nodes[distinct] = scratch.parents[node];
        }
    }
}

/// One level up, from `levels[from]` to the other: each node's sibling, which is the node beside
/// it or the next hash of the input, and the parents, each hashed once.
fn climb(scratch: *Scratch, from: u1, input: *Reader) ?void {
    const nodes = &scratch.levels[from];
    const parents = &scratch.levels[from ^ 1];
    assert(nodes.count > 0);
    assert(nodes.count <= queries_max);
    parents.count = 0;
    for (0..nodes.count) |index| {
        const position = nodes.indexes[index];
        const node = &nodes.hashes[index];
        const left_child = position & 1 == 0;
        const sibling: *const Node = sibling: {
            if (left_child) {
                const beside = index + 1 < nodes.count and nodes.indexes[index + 1] == position + 1;
                if (beside) break :sibling &nodes.hashes[index + 1];
            } else {
                const beside = index > 0 and nodes.indexes[index - 1] == position - 1;
                if (beside) break :sibling &nodes.hashes[index - 1];
            }
            break :sibling input.hash() orelse return null;
        };
        scratch.siblings[index] = sibling.*;

        // Two children of one parent are neighbors, and the left one has made the parent.
        const made = parents.count > 0 and parents.indexes[parents.count - 1] == position >> 1;
        if (!made) {
            const pair: merkle.Pair = if (left_child)
                .{ .left = node, .right = sibling }
            else
                .{ .left = sibling, .right = node };
            parents.indexes[parents.count] = position >> 1;
            parents.hashes[parents.count] = merkle.hash_pair(pair).bytes;
            parents.count += 1;
        }
        scratch.parents[index] = @intCast(parents.count - 1);
    }
    assert(parents.count <= nodes.count);
}

const Writer = struct {
    target: []u8,
    length: u64,

    fn bytes(writer: *Writer, source: []const u8) void {
        assert(writer.length <= writer.target.len);
        assert(source.len <= writer.target.len - writer.length);
        @memcpy(writer.target[@intCast(writer.length)..][0..source.len], source);
        writer.length += source.len;
    }

    fn u32_le(writer: *Writer, value: u64) void {
        assert(value <= std.math.maxInt(u32));
        var image: [4]u8 = undefined;
        std.mem.writeInt(u32, &image, @intCast(value), .little);
        writer.bytes(&image);
    }
};

/// Bytes being decoded, each read refused past their end.
const Reader = struct {
    bytes: []const u8,

    fn take(reader: *Reader, length: u64) ?[]const u8 {
        if (length > reader.bytes.len) return null;
        const head = reader.bytes[0..@intCast(length)];
        reader.bytes = reader.bytes[@intCast(length)..];
        assert(head.len == length);
        return head;
    }

    fn u32_le(reader: *Reader) ?u32 {
        const image = reader.take(4) orelse return null;
        return std.mem.readInt(u32, image[0..4], .little);
    }

    fn hash(reader: *Reader) ?*const Node {
        const image = reader.take(@sizeOf(Node)) orelse return null;
        return image[0..@sizeOf(Node)];
    }

    fn words(reader: *Reader, target: []K) ?void {
        assert(target.len <= leaf_words_max);
        const image = reader.take(target.len * @sizeOf(K)) orelse return null;
        // A slice of K is its transport image: `field.zig` asserts the layout.
        @memcpy(std.mem.sliceAsBytes(target), image);
    }
};

/// The proof of upstream's round-trip test, built by hand: four leaves of three words, opened at
/// 3, 1 and 3 again.
const TestProof = struct {
    rows: [4][3]K,
    siblings: [4][2]Node,
    paths: [3]MerklePath,
    phases: [1][]const MerklePath,
    stream: [1]E,

    fn init(target: *TestProof) Proof {
        const words = [4][3]u64{ .{ 0, 0, 1 }, .{ 0, 2, 3 }, .{ 0, 0, 4 }, .{ 0, 5, 0 } };
        var leaves: [4]Node = undefined;
        for (&target.rows, &leaves, words) |*row, *leaf, row_words| {
            for (row, row_words) |*word, value| word.* = .{ .word = value };
            leaf.* = merkle.hash_leaf(row).bytes;
        }
        const parents = [2]Node{
            merkle.hash_pair(.{ .left = &leaves[0], .right = &leaves[1] }).bytes,
            merkle.hash_pair(.{ .left = &leaves[2], .right = &leaves[3] }).bytes,
        };
        for (&target.siblings, 0..) |*siblings, query| {
            siblings.* = .{ leaves[query ^ 1], parents[(query / 2) ^ 1] };
        }
        for (&target.paths, [_]u32{ 3, 1, 3 }) |*path, query| {
            path.* = .{
                .leaf_index = query,
                .leaf = &target.rows[query],
                .siblings = &target.siblings[query],
            };
        }
        target.phases = .{&target.paths};
        target.stream = .{.{ .c0 = 1, .c1 = 2 }};
        assert(target.paths[0].root().equal(&target.paths[1].root()));
        return .{ .stream = &target.stream, .merkle_openings = &target.phases };
    }
};

test "verifier: a proof round trips through its one encoding, upstream's vector" {
    const gpa = std.testing.allocator;
    const vector = try vectors.read(gpa, "upstream/wire/round-trip-vector.bin");
    defer gpa.free(vector);
    const storage = try gpa.create(Storage);
    defer gpa.destroy(storage);

    var built: TestProof = undefined;
    const proof = built.init();
    // The stream, then the phase: its queries, three sizes, two rows of two words, and two
    // siblings.
    const vector_bytes = (4 + 16) + 4 + (4 + 3 * 4) + 3 * 4 + 2 * 2 * 8 + 2 * 32;
    try std.testing.expectEqual(vector_bytes, vector.len);

    var buffer: [512]u8 = undefined;
    try std.testing.expect(proof.bytes_max() <= buffer.len);
    try std.testing.expectEqualSlices(u8, vector, proof.to_bytes(&buffer));

    const decoded = Proof.from_bytes(storage, vector) orelse return error.TestUnexpectedResult;
    try std.testing.expect(decoded.equal(&proof));
    try std.testing.expectEqualSlices(u8, vector, decoded.to_bytes(&buffer));
    // The two queries of position 3 share their leaf and siblings.
    const queries = decoded.merkle_openings[0];
    try std.testing.expectEqual(queries[0].leaf.ptr, queries[2].leaf.ptr);

    // Nothing else decodes: not with a byte more, and not with any byte less.
    const longer = try gpa.alloc(u8, vector.len + 1);
    defer gpa.free(longer);
    @memcpy(longer[0..vector.len], vector);
    longer[vector.len] = 0;
    try std.testing.expect(Proof.from_bytes(storage, longer) == null);
    for (0..vector.len) |length| {
        try std.testing.expect(Proof.from_bytes(storage, vector[0..length]) == null);
    }
}

test "verifier: whatever decodes is the one encoding of what it decodes to" {
    const gpa = std.testing.allocator;
    const vector = try vectors.read(gpa, "upstream/wire/round-trip-vector.bin");
    defer gpa.free(vector);
    const storage = try gpa.create(Storage);
    defer gpa.destroy(storage);

    // A flipped leaf width still decodes, to wider leaves.
    var buffer: [4096]u8 = undefined;
    var decoded_count: u32 = 0;
    for (0..vector.len * 8) |bit| {
        vector[bit / 8] ^= @as(u8, 1) << @intCast(bit % 8);
        defer vector[bit / 8] ^= @as(u8, 1) << @intCast(bit % 8);
        const proof = Proof.from_bytes(storage, vector) orelse continue;
        try std.testing.expect(proof.bytes_max() <= buffer.len);
        try std.testing.expectEqualSlices(u8, vector, proof.to_bytes(&buffer));
        decoded_count += 1;
    }
    // A flip in the stream or in a sibling still decodes, and one in a count or a size does not.
    try std.testing.expect(decoded_count >= (16 + 2 * 32) * 8);
    try std.testing.expect(decoded_count < vector.len * 8);

    // The empty proof, and the refusals of the header: a phase with no query, and a phase too
    // many.
    const empty: [8]u8 = @splat(0);
    const none = Proof.from_bytes(storage, &empty) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(0, none.stream.len);
    try std.testing.expectEqual(0, none.merkle_openings.len);
    var no_query: [24]u8 = @splat(0);
    no_query[4] = 1;
    try std.testing.expect(Proof.from_bytes(storage, &no_query) == null);
    var phases: [8]u8 = @splat(0);
    phases[4] = phases_max + 1;
    try std.testing.expect(Proof.from_bytes(storage, &phases) == null);
}
