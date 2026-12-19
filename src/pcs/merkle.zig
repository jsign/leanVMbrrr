//! Binary Merkle tree with Keccak-256: the committer's half, and the openings a proof carries,
//! prover side.
//!
//! Upstream: `crates/experimental_prover/pcs/src/merkle.rs`, and the prover's helpers of
//! `crates/fiat_shamir_prover/src/merkle.rs` (`hash_to_scalars`, `hash_words`, `open`). What the
//! verifier reads, `MerklePath`, is `src/verifier/merkle.zig`.

const std = @import("std");
const builtin = @import("builtin");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const hash = @import("../primitives/hash.zig");
const verifier_merkle = @import("../verifier/merkle.zig");
const kernels_hash = @import("../kernels/pcs_hash.zig");
const verifier_transcript = @import("../verifier/transcript.zig");
const assert = stdx.assert;
const K = field.K;
const E = field.E;
const Digest = keccak.Digest;

pub const Node = verifier_merkle.Node;
pub const MerklePath = verifier_merkle.MerklePath;

const leaf_bytes_max = constants.leaf_words_max * @sizeOf(K);
/// The most paths a proof carries, and so the most an `Openings` holds.
pub const paths_max = constants.phases_max * constants.queries_max;

comptime {
    // Merkle leaves are words as their bytes, which are the little-endian ones the verifier
    // hashes.
    assert(builtin.cpu.arch.endian() == .little);
    assert(@sizeOf(Digest) == @sizeOf(Node));
    assert(leaf_bytes_max % 8 == 0);
}

/// A digest as the two scalars it travels in: its halves. Upstream: `hash_to_scalars`.
pub fn hash_to_scalars(digest: *const Digest) [2]E {
    const halves = digest.halves();
    assert(Digest.from_halves(halves).equal(digest));
    return halves;
}

/// The hash of one leaf given as its words, little-endian. Upstream: `hash_words`.
pub fn hash_words(words: []const u64) Digest {
    const bytes = std.mem.sliceAsBytes(words);
    assert(bytes.len == 8 * words.len);
    return keccak.keccak256(bytes);
}

/// Hashes rows into leaf digests, a leaf being `zeros(leaf_words - row_words) ++ row`, where only
/// the last `data_words` of each row may be nonzero, four at a time.
///
/// The leaves' whole blocks of leading zeros (up to `leaf_words - data_words` words) are one
/// sponge state, absorbed once for every leaf. Past it, remaining leading zeros or skipped row
/// padding are handled directly in `hash_many_padded` with no staging copy.
/// Upstream: `LeafHasher`.
pub const LeafHasher = struct {
    state: hash.State,
    row_bytes: u32,
    /// Leading zero bytes of each row already covered by the shared prefix blocks.
    row_skip_bytes: u32,
    /// Remaining leading zero bytes prepended to each row past the shared prefix blocks.
    zero_prefix_bytes: u32,

    pub const Shape = struct { row_words: u32, data_words: u32, leaf_words: u32 };

    pub fn init(target: *LeafHasher, shape: Shape) void {
        assert(shape.data_words > 0);
        assert(shape.data_words <= shape.row_words);
        assert(shape.row_words <= shape.leaf_words);
        assert(shape.leaf_words <= constants.leaf_words_max);
        const row_bytes = 8 * shape.row_words;
        const data_bytes = 8 * shape.data_words;
        const leaf_bytes = 8 * shape.leaf_words;
        const zero_blocks: u32 = @intCast((leaf_bytes - data_bytes) / hash.rate_bytes);
        hash.zero_prefix_state(&target.state, zero_blocks);
        const image_bytes = leaf_bytes - zero_blocks * hash.rate_bytes;
        assert(image_bytes >= data_bytes);
        target.row_bytes = row_bytes;
        target.row_skip_bytes = row_bytes -| image_bytes;
        target.zero_prefix_bytes = image_bytes -| row_bytes;
        assert(target.row_skip_bytes <= row_bytes - data_bytes);
        assert(target.zero_prefix_bytes < hash.rate_bytes);
    }

    /// The leaf digests of `rows`, one per row, into `out`.
    pub fn hash_rows(hasher: *const LeafHasher, rows: []const u64, out: []Digest) void {
        const bytes = std.mem.sliceAsBytes(rows);
        assert(bytes.len == out.len * hasher.row_bytes);
        assert(hasher.row_skip_bytes == 0 or hasher.zero_prefix_bytes == 0);
        kernels_hash.hash_many_padded(.{
            .data = bytes,
            .row_bytes = hasher.row_bytes,
            .row_skip_bytes = hasher.row_skip_bytes,
            .zero_prefix_bytes = hasher.zero_prefix_bytes,
            .state = &hasher.state,
            .target = out,
        });
    }
};

/// Levels below which a large tree keeps nothing: a group of `2^cut` leaves is hashed again from
/// its rows when opened. Upstream: `CUT`.
pub const cut_levels = 4;
/// Trees of this many leaves or more are cut. Upstream: `CUT_FROM`.
const cut_leaves_min = 1 << 12;
/// Leaves a block hashes and climbs to the cut at a time, in a scratch that stays in L1.
/// Upstream: `SCRATCH_LEAVES`.
const scratch_leaves = 256;

comptime {
    assert(scratch_leaves >= 1 << cut_levels);
}

/// A finished tree that keeps only the levels from `cut` up, in the flat layout of the full
/// tree: the level of `2^height` leaves first, the root last. Upstream: `CutTree`.
/// Nodes of one level of a tree: `count` of them from node `first`.
const Nodes = struct { level: u32, first: u64, count: u64 };

pub const CutTree = struct {
    nodes: []Digest,
    cut: u32,
    height: u32,

    /// The levels a tree of `2^height` leaves leaves out.
    pub fn cut_of(height: u32) u32 {
        assert(height <= constants.height_max);
        return if (@as(u64, 1) << @intCast(height) >= cut_leaves_min) cut_levels else 0;
    }

    /// The nodes a tree of `2^height` leaves keeps.
    pub fn nodes_count(height: u32) u64 {
        const leaves = @as(u64, 1) << @intCast(height);
        const result = ((2 * leaves) >> @intCast(cut_of(height))) - 1;
        assert(result % 2 == 1);
        return result;
    }

    /// Index of `level`'s first node in the flat tree of `leaves` leaves.
    fn start(leaves: u64, index: u32) u64 {
        assert(std.math.isPowerOfTwo(leaves));
        assert(@as(u64, 1) << @intCast(index) <= leaves);
        return 2 * leaves - ((2 * leaves) >> @intCast(index));
    }

    fn leaves_count(tree: *const CutTree) u64 {
        assert(tree.height <= constants.height_max);
        assert(tree.cut <= tree.height);
        return @as(u64, 1) << @intCast(tree.height);
    }

    /// The nodes of `level`, at least the cut.
    pub fn level(tree: *const CutTree, index: u32) []Digest {
        assert(index >= tree.cut);
        assert(index <= tree.height);
        const leaves = tree.leaves_count();
        const offset = start(leaves, index) - start(leaves, tree.cut);
        return tree.nodes[@intCast(offset)..][0..@intCast(leaves >> @intCast(index))];
    }

    pub fn root(tree: *const CutTree) Digest {
        assert(tree.nodes.len == nodes_count(tree.height));
        assert(tree.cut == cut_of(tree.height));
        return tree.nodes[tree.nodes.len - 1];
    }

    /// Hash `count` nodes of `level` from node `first`, `levels` levels up.
    fn climb(tree: *const CutTree, at: Nodes, levels: u32) void {
        assert(at.level + levels <= tree.height);
        assert(at.count >> @intCast(levels) >= 1);
        var first = at.first;
        var count = at.count;
        for (at.level..at.level + levels) |j| {
            const children = tree.level(@intCast(j))[@intCast(first)..][0..@intCast(count)];
            const above = tree.level(@intCast(j + 1));
            const parents = above[@intCast(first / 2)..][0..@intCast(count / 2)];
            kernels_hash.hash_many(std.mem.sliceAsBytes(children), 2 * hash.digest_bytes, parents);
            first /= 2;
            count /= 2;
        }
    }
};

/// A cut tree filled one aligned block of rows at a time, from any worker: each block's leaves
/// are hashed and its subtree climbed while they are in cache, and `finish` climbs the levels
/// above the blocks. The blocks all have one power-of-two size and together cover every leaf
/// once. Upstream: `MerkleBuilder`.
pub const Builder = struct {
    tree: CutTree,
    hasher: LeafHasher,
    row_words: u32,
    /// The log of the blocks' rows, set by the first block to arrive.
    block_log: std.atomic.Value(u32),
    leaves_done: std.atomic.Value(u64),

    const block_log_unset = std.math.maxInt(u32);

    pub const Shape = struct { height: u32, row_words: u32, data_words: u32, leaf_words: u32 };

    pub fn init(target: *Builder, nodes: []Digest, shape: Shape) void {
        assert(nodes.len == CutTree.nodes_count(shape.height));
        target.* = .{
            .tree = .{
                .nodes = nodes,
                .cut = CutTree.cut_of(shape.height),
                .height = shape.height,
            },
            .hasher = undefined,
            .row_words = shape.row_words,
            .block_log = .init(block_log_unset),
            .leaves_done = .init(0),
        };
        target.hasher.init(.{
            .row_words = shape.row_words,
            .data_words = shape.data_words,
            .leaf_words = shape.leaf_words,
        });
        assert(target.tree.cut <= target.tree.height);
    }

    /// Hash the leaves of `rows` from `first_leaf` on, and climb their subtree to its root.
    /// Upstream: `absorb`.
    pub fn absorb(builder: *Builder, first_leaf: u64, rows: []const u64) void {
        const count = rows.len / builder.row_words;
        assert(rows.len == count * builder.row_words);
        assert(std.math.isPowerOfTwo(count));
        assert(first_leaf % count == 0);
        assert(first_leaf + count <= builder.tree.leaves_count());
        const log: u32 = @intCast(@ctz(count));
        const previous = builder.block_log.cmpxchgStrong(block_log_unset, log, .acq_rel, .acquire);
        assert(previous == null or previous.? == log);
        const tree = &builder.tree;
        if (tree.cut == 0) {
            const leaves = tree.level(0)[@intCast(first_leaf)..][0..@intCast(count)];
            builder.hasher.hash_rows(rows, leaves);
            tree.climb(.{ .level = 0, .first = first_leaf, .count = count }, log);
        } else {
            // A block holds whole leaf groups.
            assert(log >= tree.cut);
            builder.leaf_groups(first_leaf, rows);
            const first = first_leaf >> @intCast(tree.cut);
            const tops = count >> @intCast(tree.cut);
            tree.climb(.{ .level = tree.cut, .first = first, .count = tops }, log - tree.cut);
        }
        _ = builder.leaves_done.fetchAdd(count, .acq_rel);
    }

    /// The groups of the block's leaves climbed to the cut in a scratch, a chunk of leaves at a
    /// time, and only their tops kept.
    fn leaf_groups(builder: *const Builder, first_leaf: u64, rows: []const u64) void {
        const tree = &builder.tree;
        const count = rows.len / builder.row_words;
        const chunk = @min(count, scratch_leaves);
        assert(tree.cut > 0);
        assert(chunk >> @intCast(tree.cut) >= 1);
        assert(count % chunk == 0);
        var scratch: [2][scratch_leaves]Digest = undefined;
        for (0..count / chunk) |k| {
            const chunk_words = chunk * builder.row_words;
            const chunk_rows = rows[@intCast(k * chunk_words)..][0..@intCast(chunk_words)];
            builder.hasher.hash_rows(chunk_rows, scratch[0][0..@intCast(chunk)]);
            var width = chunk;
            for (0..tree.cut) |j| {
                const children = scratch[j % 2][0..@intCast(width)];
                const parents = scratch[(j + 1) % 2][0..@intCast(width / 2)];
                const bytes = std.mem.sliceAsBytes(children);
                kernels_hash.hash_many(bytes, 2 * hash.digest_bytes, parents);
                width /= 2;
            }
            const first = (first_leaf >> @intCast(tree.cut)) + k * width;
            const target = tree.level(tree.cut)[@intCast(first)..][0..@intCast(width)];
            @memcpy(target, scratch[tree.cut % 2][0..@intCast(width)]);
        }
    }

    /// The finished tree: the levels above the blocks climbed. Upstream: `finish`.
    pub fn finish(builder: *Builder) CutTree {
        const tree = builder.tree;
        assert(builder.leaves_done.load(.acquire) == tree.leaves_count());
        const log = builder.block_log.load(.acquire);
        assert(log <= tree.height);
        const level = @max(log, tree.cut);
        if (level < tree.height) {
            const count = tree.leaves_count() >> @intCast(level);
            tree.climb(.{ .level = level, .first = 0, .count = count }, tree.height - level);
        }
        return tree;
    }
};

/// The leaves of the distinct groups of `2^cut` leaves that `positions` fall in, ascending, each
/// group whole, into `target`: the rows `CutOpening` takes. Upstream: `group_positions`.
pub fn group_positions(cut: u32, positions: []const u64, target: []u64) []u64 {
    assert(positions.len <= constants.queries_max);
    var groups: [constants.queries_max]u64 = undefined;
    for (groups[0..positions.len], positions) |*group, q| group.* = q >> @intCast(cut);
    std.mem.sort(u64, groups[0..positions.len], {}, std.sort.asc(u64));
    var count: u64 = 0;
    for (groups[0..positions.len], 0..) |group, i| {
        if (i > 0 and group == groups[i - 1]) continue;
        for (0..@as(u64, 1) << @intCast(cut)) |leaf| {
            target[@intCast(count)] = group << @intCast(cut) | leaf;
            count += 1;
        }
    }
    assert(count <= target.len);
    return target[0..@intCast(count)];
}

/// The opening of a cut tree at some positions: the rows of their whole leaf groups, hashed
/// again up to the cut. Upstream: `CutTree::open`.
pub const CutOpening = struct {
    tree: *const CutTree,
    /// The rows of `group_positions`, `row_words` each, back to back.
    groups: []const u64,
    rows: []const u64,
    row_words: u32,
    /// A leaf is `leaf_words` words: zeros, then the last `image_words` of its row.
    image_words: u32,
    leaf_words: u32,
    /// The groups' leaves and their levels up to the cut, in the flat layout of a tree over them.
    local: []Digest,

    /// The local nodes a read of `groups_count` leaves needs.
    pub fn local_count(leaves: u64, cut: u32) u64 {
        assert(cut == 0 or cut == cut_levels);
        assert(leaves <= constants.queries_max << cut_levels);
        return if (cut == 0) 0 else local_start(leaves, cut);
    }

    /// Index of `level`'s first node among the local nodes of `leaves` leaves, whole groups.
    fn local_start(leaves: u64, level: u32) u64 {
        assert(level <= cut_levels);
        assert(leaves % (@as(u64, 1) << @intCast(level)) == 0);
        return 2 * leaves - ((2 * leaves) >> @intCast(level));
    }

    /// Hash the groups' leaves and climb them to the cut.
    pub fn init(opening: *const CutOpening) void {
        const n = opening.groups.len;
        const cut = opening.tree.cut;
        assert(opening.rows.len == n * opening.row_words);
        assert(opening.local.len == local_count(n, cut));
        if (cut == 0 or n == 0) return;
        var hasher: LeafHasher = undefined;
        hasher.init(.{
            .row_words = opening.row_words,
            .data_words = opening.image_words,
            .leaf_words = opening.leaf_words,
        });
        hasher.hash_rows(opening.rows, opening.local[0..n]);
        // The levels below the cut: the tree keeps the cut's own.
        for (0..cut - 1) |j| {
            const below = local_start(n, @intCast(j));
            const above = local_start(n, @intCast(j + 1));
            const children = opening.local[@intCast(below)..][0 .. n >> @intCast(j)];
            const parents = opening.local[@intCast(above)..][0 .. n >> @intCast(j + 1)];
            kernels_hash.hash_many(std.mem.sliceAsBytes(children), 2 * hash.digest_bytes, parents);
        }
    }

    /// The index of `q` among the opened rows.
    fn place(opening: *const CutOpening, q: u64) u64 {
        assert(opening.groups.len > 0);
        const index = std.sort.binarySearch(u64, opening.groups, q, order);
        assert(index != null);
        return index.?;
    }

    fn order(q: u64, item: u64) std.math.Order {
        return std.math.order(q, item);
    }

    pub fn node(opening: *const CutOpening, level: u32, index: u64) Node {
        const tree = opening.tree;
        assert(level <= tree.height);
        assert(index < tree.leaves_count() >> @intCast(level));
        if (level >= tree.cut) return tree.level(level)[@intCast(index)].bytes;
        const width = @as(u64, 1) << @intCast(tree.cut - level);
        // The group's first leaf, among the opened rows.
        const k = opening.place((index / width) << @intCast(tree.cut)) >> @intCast(tree.cut);
        const n = opening.groups.len;
        const at = local_start(n, level) + k * width + index % width;
        return opening.local[@intCast(at)].bytes;
    }

    pub fn row(opening: *const CutOpening, q: u64, target: []K) void {
        assert(target.len == opening.image_words);
        assert(opening.image_words <= opening.row_words);
        const k = opening.place(q);
        const words = opening.rows[@intCast(k * opening.row_words)..][0..opening.row_words];
        const image = words[opening.row_words - opening.image_words ..];
        @memcpy(target, @as([]const K, @ptrCast(image)));
    }

    /// The pruned opening of `positions`, into `openings`.
    pub fn open(
        opening: *const CutOpening,
        positions: []const u64,
        openings: *Openings,
    ) []const u8 {
        assert(opening.image_words <= opening.row_words);
        assert(opening.rows.len == opening.groups.len * opening.row_words);
        return merkle_open(opening, .{
            .leaf_count = opening.tree.leaves_count(),
            .row_words = opening.image_words,
        }, positions, openings);
    }
};

/// Where the pruned openings of a proof live: they must outlive it, so the caller owns this,
/// and it holds as many bytes as a proof may carry.
pub const Openings = struct {
    pub const bytes_max = constants.phases_max * constants.queries_max *
        (constants.leaf_words_max * @sizeOf(K) + constants.height_max * keccak.digest_bytes);

    bytes: [bytes_max]u8,
    used: u32,

    pub fn init(target: *Openings) void {
        assert(@intFromPtr(target) % @alignOf(Openings) == 0);
        assert(bytes_max <= std.math.maxInt(u32));
        target.used = 0;
    }
};

const merkle_open = open;

pub const OpenShape = struct {
    leaf_count: u64,
    row_words: u32,
};

fn sort_unique_positions(positions: []const u64, target: *[constants.queries_max]u64) u32 {
    assert(positions.len > 0);
    assert(positions.len <= constants.queries_max);
    @memcpy(target[0..positions.len], positions);
    std.sort.insertion(u64, target[0..positions.len], {}, std.sort.asc(u64));
    var count: u32 = 1;
    for (target[1..positions.len]) |pos| {
        if (pos == target[count - 1]) continue;
        target[count] = pos;
        count += 1;
    }
    assert(count <= positions.len);
    return count;
}

fn has_sibling_present(nodes: []const u64, index: u32) bool {
    assert(index < nodes.len);
    const node = nodes[index];
    if (node & 1 == 0) return index + 1 < nodes.len and nodes[index + 1] == node + 1;
    return index > 0 and nodes[index - 1] == node - 1;
}

fn ascend_nodes(nodes: []u64) u32 {
    assert(nodes.len > 0);
    var count: u32 = 0;
    for (nodes) |node| {
        const parent = node >> 1;
        if (count == 0 or nodes[count - 1] != parent) {
            nodes[count] = parent;
            count += 1;
        }
    }
    assert(count <= nodes.len);
    return count;
}

fn count_open_siblings(initial: []const u64, height: u32) u32 {
    assert(initial.len > 0);
    assert(initial.len <= constants.queries_max);
    var nodes: [constants.queries_max]u64 = undefined;
    @memcpy(nodes[0..initial.len], initial);
    var count: u32 = @intCast(initial.len);
    var siblings: u32 = 0;
    for (0..height) |_| {
        for (0..count) |idx| {
            if (!has_sibling_present(nodes[0..count], @intCast(idx))) siblings += 1;
        }
        count = ascend_nodes(nodes[0..count]);
    }
    return siblings;
}

/// Prover side: the pruned opening of `positions` in a tree of `leaf_count` leaves, written into
/// `openings`. The verifier's transcript reads it from the back, rows then missing siblings,
/// bottom level first, left to right, so the last token read comes first.
/// Upstream: `fiat_shamir_prover::merkle::open`.
pub fn open(
    source: anytype,
    shape: OpenShape,
    positions: []const u64,
    openings: *Openings,
) []const u8 {
    assert(std.math.isPowerOfTwo(shape.leaf_count));
    assert(shape.row_words <= constants.leaf_words_max);
    const height: u32 = @intCast(@ctz(shape.leaf_count));
    assert(height <= constants.height_max);
    if (positions.len == 0) return openings.bytes[openings.used..][0..0];

    var nodes: [constants.queries_max]u64 = undefined;
    const distinct = sort_unique_positions(positions, &nodes);
    assert(height == 64 or nodes[distinct - 1] < shape.leaf_count);
    const siblings = count_open_siblings(nodes[0..distinct], height);
    const row_bytes: u64 = @as(u64, shape.row_words) * @sizeOf(K);
    const total: u64 = distinct * row_bytes + @as(u64, siblings) * keccak.digest_bytes;
    assert(openings.used + total <= Openings.bytes_max);

    const out = openings.bytes[openings.used..][0..@intCast(total)];
    var cursor: u64 = total;
    var row_buf: [constants.leaf_words_max]K = undefined;
    for (nodes[0..distinct]) |q| {
        cursor -= row_bytes;
        source.row(q, row_buf[0..shape.row_words]);
        const raw = std.mem.sliceAsBytes(row_buf[0..shape.row_words]);
        @memcpy(out[@intCast(cursor)..][0..@intCast(row_bytes)], raw);
    }
    var count = distinct;
    for (0..height) |level| {
        for (nodes[0..count], 0..) |node, idx| {
            if (has_sibling_present(nodes[0..count], @intCast(idx))) continue;
            cursor -= keccak.digest_bytes;
            const digest = source.node(@intCast(level), node ^ 1);
            out[@intCast(cursor)..][0..keccak.digest_bytes].* = digest;
        }
        count = ascend_nodes(nodes[0..count]);
    }
    assert(cursor == 0);
    openings.used += @intCast(total);
    return out;
}

const testing = @import("../primitives/testing.zig");

/// The tree `merkle.bin` opens: node `i` of level `l` is `hash_words([l, i, "node"])`, and word
/// `j` of row `q` is `q << 32 | j << 8 | 0x5a`.
const TestSource = struct {
    pub fn node(source: *const TestSource, level: u32, index: u64) Node {
        _ = source;
        assert(level < 64);
        return hash_words(&.{ level, index, 0x6e6f_6465 }).bytes;
    }

    pub fn row(source: *const TestSource, q: u64, target: []K) void {
        _ = source;
        assert(q >> 32 == 0);
        assert(target.len <= constants.leaf_words_max);
        for (target, 0..) |*word, j| word.* = .{ .word = q << 32 | j << 8 | 0x5a };
    }
};

test "pcs: hash_words and the opened paths match upstream" {
    const gpa = std.testing.allocator;
    var reader = try testing.Reader.open(gpa, "generated/pcs/merkle.bin");
    defer reader.close(gpa);
    const openings = try gpa.create(Openings);
    defer gpa.destroy(openings);

    const hashes = reader.count();
    try std.testing.expect(hashes >= 10);
    for (0..hashes) |_| {
        const words = reader.words_slice(reader.count());
        try std.testing.expectEqualSlices(u8, reader.bytes(32), &hash_words(words).bytes);
    }

    const cases = reader.count();
    try std.testing.expect(cases >= 6);
    for (0..cases) |_| {
        const shape: OpenShape = .{
            .leaf_count = reader.word(),
            .row_words = @intCast(reader.word()),
        };
        const positions = reader.words_slice(reader.count());
        const expected_len = reader.word();
        const expected = reader.bytes(expected_len);
        openings.init();
        const source: TestSource = .{};
        const opening = open(&source, shape, positions, openings);
        try std.testing.expectEqualSlices(u8, expected, opening);
    }
    try reader.expect_end();
}

/// The full tree over `rows`, every level, hashed one leaf and one pair at a time.
fn test_full_tree(gpa: std.mem.Allocator, rows: []const u64, shape: Builder.Shape) ![]Digest {
    const leaves = @as(u64, 1) << @intCast(shape.height);
    assert(shape.leaf_words <= constants.leaf_words_max);
    assert(rows.len == leaves * shape.row_words);
    const nodes = try gpa.alloc(Digest, 2 * leaves - 1);
    var image: [constants.leaf_words_max]K = undefined;
    for (0..leaves) |q| {
        const zeros = shape.leaf_words - shape.row_words;
        @memset(image[0..zeros], K.zero);
        const row = rows[q * shape.row_words ..][0..shape.row_words];
        @memcpy(image[zeros..shape.leaf_words], @as([]const K, @ptrCast(row)));
        nodes[q] = verifier_merkle.hash_leaf(image[0..shape.leaf_words]);
    }
    var at: u64 = 0;
    var width = leaves;
    while (width > 1) : (width /= 2) {
        for (0..width / 2) |i| {
            const left = &nodes[at + 2 * i].bytes;
            const right = &nodes[at + 2 * i + 1].bytes;
            nodes[at + width + i] = hash.hash_pair(.{ .left = left, .right = right });
        }
        at += width;
    }
    return nodes;
}

// Upstream: `padded_rows_tree_matches_full_width`, `blocks_of_any_size_build_one_tree` and
// `cut_tree_opens_like_the_full_tree`. Whether the leaf's zeros fill whole blocks, a block and a
// part, or less than a block, and whatever the block size, the builder's tree is the full tree
// without its lowest levels, and its paths are the full tree's.
test "pcs: the cut tree matches the tree hashed one node at a time" {
    const gpa = std.testing.allocator;
    const openings = try gpa.create(Openings);
    defer gpa.destroy(openings);
    const shapes = [_][5]u32{
        .{ 0, 4, 4, 4, 0 },     .{ 3, 64, 64, 64, 1 }, .{ 11, 37, 37, 64, 5 },
        .{ 8, 30, 30, 64, 8 },  .{ 6, 1, 1, 64, 0 },   .{ 5, 5, 5, 8, 2 },
        .{ 4, 3, 3, 5, 4 },     .{ 12, 6, 6, 6, 4 },   .{ 13, 48, 48, 64, 9 },
        .{ 13, 48, 46, 64, 9 }, .{ 12, 8, 8, 8, 12 },
    };
    for (shapes) |values| {
        const shape: Builder.Shape = .{
            .height = values[0],
            .row_words = values[1],
            .data_words = values[2],
            .leaf_words = values[3],
        };
        const leaves = @as(u64, 1) << @intCast(shape.height);
        const rows = try gpa.alloc(u64, shape.row_words * leaves);
        defer gpa.free(rows);
        const pad = shape.row_words - shape.data_words;
        for (0..leaves) |q| {
            const row = rows[q * shape.row_words ..][0..shape.row_words];
            @memset(row[0..pad], 0);
            for (row[pad..], 0..) |*word, j| {
                word.* = (q * shape.row_words + pad + j) *% 0x9E37_79B9_7F4A_7C15 | 1;
            }
        }
        const full = try test_full_tree(gpa, rows, shape);
        defer gpa.free(full);
        const nodes = try gpa.alloc(Digest, CutTree.nodes_count(shape.height));
        defer gpa.free(nodes);
        var builder: Builder = undefined;
        builder.init(nodes, shape);
        // Blocks arrive out of order, as the encode's tasks finish.
        const log_block = @max(@min(values[4], shape.height), builder.tree.cut);
        const block_rows = @as(u64, 1) << @intCast(log_block);
        var b = leaves / block_rows;
        while (b > 0) {
            b -= 1;
            const block_words = block_rows * shape.row_words;
            builder.absorb(b * block_rows, rows[b * block_words ..][0..block_words]);
        }
        const tree = builder.finish();
        const cut_start = CutTree.start(leaves, tree.cut);
        for (tree.nodes, full[cut_start..]) |*got, *want| try std.testing.expect(got.equal(want));
        try test_cut_paths(gpa, &tree, rows, shape, openings);
    }
}

fn test_cut_paths(
    gpa: std.mem.Allocator,
    tree: *const CutTree,
    rows: []const u64,
    shape: Builder.Shape,
    openings: *Openings,
) !void {
    const leaves = @as(u64, 1) << @intCast(shape.height);
    assert(rows.len == leaves * shape.row_words);
    assert(tree.height == shape.height);
    const positions = [_]u64{ 0, leaves / 3, leaves - 1, 0, leaves / 2 };
    var group_buffer: [5 << cut_levels]u64 = undefined;
    const groups = group_positions(tree.cut, &positions, &group_buffer);
    const group_rows = try gpa.alloc(u64, groups.len * shape.row_words);
    defer gpa.free(group_rows);
    for (groups, 0..) |q, i| {
        const row = rows[q * shape.row_words ..][0..shape.row_words];
        @memcpy(group_rows[i * shape.row_words ..][0..shape.row_words], row);
    }
    const local = try gpa.alloc(Digest, CutOpening.local_count(groups.len, tree.cut));
    defer gpa.free(local);
    const opening: CutOpening = .{
        .tree = tree,
        .groups = groups,
        .rows = group_rows,
        .row_words = shape.row_words,
        .image_words = shape.data_words,
        .leaf_words = shape.leaf_words,
        .local = local,
    };
    opening.init();
    openings.init();
    const opened = opening.open(&positions, openings);
    const read_storage = try gpa.create(verifier_transcript.ReadStorage);
    defer gpa.destroy(read_storage);
    var transcript: verifier_transcript.Transcript = undefined;
    transcript.init(opened, &.{
        .fiat_shamir_iv = Digest.zero,
        .public_input = Digest.zero,
        .checked = true,
        .storage = read_storage,
    });
    const root = tree.root();
    const paths = try transcript.merkle(.{
        .root = &root,
        .height = shape.height,
        .queries = &positions,
        .row_words = shape.data_words,
        .leaf_words = shape.leaf_words,
    });
    _ = try transcript.finish();
    for (paths, positions) |*path, q| {
        try std.testing.expectEqual(q, path.leaf_index);
        try std.testing.expect(path.root().equal(&root));
    }
}
