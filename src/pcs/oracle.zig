//! A committed WHIR oracle: the encode of a message, what it kept of its codeword, and the cut
//! Merkle tree over its rows, whose leaves were hashed as the encode finished each block.
//!
//! Level 0 commits the stack's lane-major K words, at most `2^folding_factor_initial` lanes, a
//! row padded with zero lanes in front to whole vectors. A deeper level commits its folded E
//! lanes as three K words each. An opening reads the rows of the queries' whole leaf groups back,
//! from the codeword kept before its deep layers or rebuilt from the message, and hashes them up
//! to the tree's cut.
//!
//! Upstream: `crates/experimental_prover/pcs/src/whir.rs` (`commit`, `ProverData`,
//! `LigeroWitness`, `ligero_commit_ext`, `KEEP_CODEWORD_MAX_BYTES`, and the level-0 rows of
//! `recursive_prover_with_prepared_basis`).

const std = @import("std");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const Pool = @import("../parallel/pool.zig");
const Arena = @import("../memory/arena.zig");
const merkle = @import("merkle.zig");
const Twiddles = @import("ntt/twiddles.zig").Twiddles;
const plan_file = @import("ntt/plan.zig");
const passes = @import("ntt/passes.zig");
const encode_file = @import("ntt/encode.zig");
const rows_file = @import("ntt/rows.zig");
const assert = stdx.assert;
const K = field.K;
const E = field.E;
const Digest = keccak.Digest;
const Plan = plan_file.Plan;
const Keep = encode_file.Keep;
const Codeword = encode_file.Codeword;
const Encoder = passes.Encoder;
const CutTree = merkle.CutTree;
const Openings = merkle.Openings;

const folding_factor_initial = constants.folding_factor_initial;
/// The largest level-0 codeword a commitment keeps, in bytes. Up to it, the commitment keeps the
/// codeword before its deep layers, which saves the opening a rebuild from the stack. Above it,
/// the codeword dominates the peak, and when the plan allows the commitment keeps none and
/// encodes half of the cosets at a time. Upstream: `KEEP_CODEWORD_MAX_BYTES`.
pub const keep_codeword_bytes_max: u64 = 1 << 32;
pub const keep_codeword_bytes_low_memory: u64 = keep_codeword_bytes_max / 4;

/// The pool, and the arena scratch comes from.
pub const Resources = struct { pool: *Pool, arena: *Arena };

/// A committed oracle. Upstream: `ProverData` and `LigeroWitness`.
pub const ProverData = struct {
    codeword: Codeword,
    /// The message a codeword kept as nothing is rebuilt from.
    message: []const u64,
    /// The log of the domain: the tree's height and the twiddles' dimension.
    log_domain: u32,
    /// Words of a codeword row, and its last `image_words`, which the leaf holds after its zeros.
    row_words: u32,
    image_words: u32,
    leaf_words: u32,
    tree: CutTree,

    pub fn root(data: *const ProverData) Digest {
        assert(data.image_words <= data.row_words);
        assert(data.tree.height == data.log_domain);
        return data.tree.root();
    }

    pub fn block_len(data: *const ProverData) u64 {
        assert(data.row_words <= data.leaf_words);
        assert(data.log_domain <= constants.height_max);
        return @as(u64, 1) << @intCast(data.log_domain);
    }

    /// The rows at the sorted `positions`, back to back into `target`, read with memory pushed
    /// on the arena and released.
    pub fn rows(
        data: *const ProverData,
        resources: Resources,
        positions: []const u64,
        target: []u64,
    ) void {
        assert(target.len == positions.len * data.row_words);
        assert(positions.len <= rows_file.positions_max);
        const arena = resources.arena;
        const mark = arena.mark();
        defer arena.release(mark);
        const encoder = push_encoder(resources, data.log_domain, &data.codeword.plan);
        const subs = rows_file.subs_count(&data.codeword.plan, positions);
        const buffer = arena.push(u64, rows_file.rebuild_words(&data.codeword, subs));
        rows_file.rows(&encoder, &data.codeword, .{
            .message = data.message,
            .positions = positions,
            .buffer = buffer,
        }, target);
    }

    /// The pruned Merkle opening of the rows at `queries`, into `openings`. Upstream: the opening
    /// of `recursive_prover_with_prepared_basis` and `LigeroWitness::open`.
    pub fn open(
        data: *const ProverData,
        resources: Resources,
        queries: []const u64,
        openings: *Openings,
    ) []const u8 {
        assert(data.image_words <= data.row_words);
        assert(queries.len <= constants.queries_max);
        const arena = resources.arena;
        const mark = arena.mark();
        defer arena.release(mark);
        const groups_buffer = arena.push(u64, queries.len << @intCast(data.tree.cut));
        const groups = merkle.group_positions(data.tree.cut, queries, groups_buffer);
        const group_rows = arena.push(u64, groups.len * data.row_words);
        data.rows(resources, groups, group_rows);
        const opening: merkle.CutOpening = .{
            .tree = &data.tree,
            .groups = groups,
            .rows = group_rows,
            .row_words = data.row_words,
            .image_words = data.image_words,
            .leaf_words = data.leaf_words,
            .local = arena.push(Digest, merkle.CutOpening.local_count(groups.len, data.tree.cut)),
        };
        opening.init();
        return opening.open(queries, openings);
    }
};

/// The twiddles and the workers' scratch of an encode of `plan`, on the arena.
fn push_encoder(resources: Resources, log_domain: u32, plan: *const Plan) Encoder {
    assert(plan.log_d <= log_domain);
    const twiddles = &resources.arena.push(Twiddles, 1)[0];
    twiddles.init(log_domain);
    const words = encode_file.scratch_words(plan);
    assert(words % 8 == 0);
    return .{
        .twiddles = twiddles,
        .pool = resources.pool,
        .scratch = resources.arena.push(u64, words * resources.pool.worker_count),
        .scratch_words = words,
    };
}

/// The bytes `push_encoder` pushes.
pub fn encoder_bytes(plan: *const Plan, worker_count: u32) u64 {
    assert(worker_count >= 1);
    assert(plan.lanes > 0);
    const twiddles = std.mem.alignForward(u64, @sizeOf(Twiddles), Arena.alignment_bytes);
    return twiddles + 8 * encode_file.scratch_words(plan) * worker_count;
}

/// The shape of a level-0 commitment: the committed lanes of a `2^log_n`-word stack at a rate.
pub const Shape = struct {
    log_n: u32,
    log_inv_rate: u32,
    lanes_count: u32,
    worker_count: u32,
    low_memory: bool = false,

    fn log_rows(shape: *const Shape) u32 {
        assert(shape.log_n <= constants.stack_log_max);
        assert(shape.log_n > folding_factor_initial);
        return shape.log_n - folding_factor_initial;
    }

    pub fn log_domain(shape: *const Shape) u32 {
        assert(shape.log_inv_rate >= constants.log_inv_rate_min);
        assert(shape.log_inv_rate <= constants.log_inv_rate_max);
        return shape.log_rows() + shape.log_inv_rate;
    }

    /// A row's words: the lanes, padded in front to whole vectors.
    pub fn row_words(shape: *const Shape) u32 {
        assert(shape.lanes_count >= 1);
        assert(shape.lanes_count <= 1 << folding_factor_initial);
        return @min(std.mem.alignForward(u32, shape.lanes_count, 8), 1 << folding_factor_initial);
    }

    pub fn plan(shape: *const Shape) Plan {
        assert(shape.worker_count >= 1);
        assert(shape.lanes_count >= 1);
        return encode_file.lane_major_plan(.{
            .log_rows = shape.log_rows(),
            .row_words = shape.row_words(),
            .log_inv_rate = shape.log_inv_rate,
        }, shape.worker_count);
    }

    pub fn keep(shape: *const Shape) Keep {
        assert(shape.lanes_count >= 1);
        assert(shape.lanes_count <= 1 << folding_factor_initial);
        const bytes = 8 * (@as(u64, shape.row_words()) << @intCast(shape.log_domain()));
        const max_keep = if (shape.low_memory)
            keep_codeword_bytes_low_memory
        else
            keep_codeword_bytes_max;
        return if (bytes > max_keep) .nothing else .before_deep;
    }

    /// The words of the encode's buffer, and whether the codeword keeps it.
    pub fn buffer(shape: *const Shape) struct { words: u64, kept: bool } {
        assert(shape.worker_count >= 1);
        assert(shape.log_domain() <= constants.height_max);
        const encode_plan = shape.plan();
        const keep_ = shape.keep();
        return .{
            .words = encode_file.lane_major_buffer_words(&encode_plan, keep_),
            .kept = !encode_file.by_halves(&encode_plan, keep_),
        };
    }
};

/// What a level-0 commitment keeps, which the caller pushes before it and keeps until the
/// opening has read its rows: the codeword's buffer, if it keeps one, and the cut tree.
pub const CommitMemory = struct {
    codeword: []u64,
    nodes: []Digest,

    pub fn push(arena: *Arena, shape: *const Shape) CommitMemory {
        assert(shape.worker_count >= 1);
        assert(arena.available() > 0);
        const buffer = shape.buffer();
        return .{
            .codeword = arena.push(u64, if (buffer.kept) buffer.words else 0),
            .nodes = arena.push(Digest, CutTree.nodes_count(shape.log_domain())),
        };
    }

    /// The bytes `push` pushes.
    pub fn bytes(shape: *const Shape) u64 {
        assert(shape.worker_count >= 1);
        assert(shape.lanes_count >= 1);
        const buffer = shape.buffer();
        const codeword = if (buffer.kept) buffer.words else 0;
        const nodes = CutTree.nodes_count(shape.log_domain());
        return arena_bytes(u64, codeword) + arena_bytes(Digest, nodes);
    }
};

/// What `count` values of `T` take on the arena.
pub fn arena_bytes(comptime T: type, count: u64) u64 {
    assert(@sizeOf(T) > 0);
    assert(count <= std.math.maxInt(u64) / 64);
    return std.mem.alignForward(u64, count * @sizeOf(T), Arena.alignment_bytes);
}

/// The most a level-0 commitment pushes above its memory: the encoder, and the buffer of an
/// encode by halves.
pub fn commit_transient_bytes(shape: *const Shape) u64 {
    assert(shape.worker_count >= 1);
    assert(shape.lanes_count >= 1);
    const encode_plan = shape.plan();
    const buffer = shape.buffer();
    const transient = if (buffer.kept) 0 else arena_bytes(u64, buffer.words);
    return encoder_bytes(&encode_plan, shape.worker_count) + transient;
}

/// Commit to the stack's lane-major message: its `lanes_count` lane blocks of
/// `2^(log_n - folding_factor_initial)` words, zero past them, one codeword per lane, and a
/// Merkle leaf per domain point across the `2^folding_factor_initial` lanes.
///
/// Only the lanes that carry data are encoded. The others' codewords are zero, and lane `t` of a
/// row past the padding is message block `row_words - 1 - t`, so the absent lanes' zeros lead the
/// leaf, where their whole blocks of zeros are one sponge state every leaf shares.
/// Upstream: `commit`.
pub fn commit(
    target: *ProverData,
    resources: Resources,
    message: []const K,
    shape: *const Shape,
    memory: *const CommitMemory,
) void {
    assert(shape.log_inv_rate >= constants.log_inv_rate_min);
    assert(shape.worker_count == resources.pool.worker_count);
    assert(message.len == @as(u64, shape.lanes_count) << @intCast(shape.log_rows()));
    const arena = resources.arena;
    const mark = arena.mark();
    defer arena.release(mark);
    const encode_plan = shape.plan();
    const encoder = push_encoder(resources, shape.log_domain(), &encode_plan);
    const buffer_shape = shape.buffer();
    const buffer = if (buffer_shape.kept) memory.codeword else arena.push(u64, buffer_shape.words);
    assert(buffer.len == buffer_shape.words);
    var builder: merkle.Builder = undefined;
    builder.init(memory.nodes, .{
        .height = shape.log_domain(),
        .row_words = shape.row_words(),
        .data_words = shape.lanes_count,
        .leaf_words = 1 << folding_factor_initial,
    });
    const words: []const u64 = @ptrCast(message);
    const codeword = encode_file.encode_lane_major(&encoder, &.{
        .message = words,
        .lanes_count = shape.lanes_count,
        .row_words = shape.row_words(),
        .log_inv_rate = shape.log_inv_rate,
        .keep = shape.keep(),
    }, buffer, &builder);
    assert(codeword.kind != .whole);
    target.* = .{
        .codeword = codeword,
        .message = words,
        .log_domain = shape.log_domain(),
        .row_words = shape.row_words(),
        .image_words = shape.lanes_count,
        .leaf_words = 1 << folding_factor_initial,
        .tree = builder.finish(),
    };
}

/// The shape of a deeper level's commitment: `2^log_lanes` E lanes of `2^log_message_columns`
/// coefficients, interleaved, at a rate.
pub const ExtShape = struct {
    log_message_columns: u32,
    log_lanes: u32,
    log_inv_rate: u32,

    pub fn log_domain(shape: *const ExtShape) u32 {
        assert(shape.log_inv_rate >= 1);
        assert(shape.log_message_columns + shape.log_inv_rate <= constants.height_max);
        return shape.log_message_columns + shape.log_inv_rate;
    }

    pub fn row_words(shape: *const ExtShape) u32 {
        assert(shape.log_lanes >= 1);
        assert(shape.log_lanes <= folding_factor_initial);
        return @as(u32, 3) << @intCast(shape.log_lanes);
    }

    fn encode(shape: *const ExtShape, message: []const u64) encode_file.RowMajor {
        assert(message.len == @as(u64, shape.row_words()) << @intCast(shape.log_message_columns));
        assert(shape.log_inv_rate >= 1);
        return .{
            .message = message,
            .lanes = shape.row_words(),
            .log_inv_rate = shape.log_inv_rate,
            .defer_deep = true,
        };
    }

    pub fn plan(shape: *const ExtShape, worker_count: u32) Plan {
        assert(worker_count >= 1);
        assert(shape.log_lanes >= 1);
        const message_words = @as(u64, shape.row_words()) << @intCast(shape.log_message_columns);
        return Plan.init(.{
            .log_d = std.math.log2_int(u64, message_words / shape.row_words()) + shape.log_inv_rate,
            .lanes = shape.row_words(),
            .start = shape.log_inv_rate,
        }, worker_count);
    }
};

/// What a deeper level's commitment keeps: the codeword's buffer, empty when the message is all
/// it keeps, and the cut tree.
pub fn ext_memory(arena: *Arena, shape: *const ExtShape, worker_count: u32) CommitMemory {
    assert(worker_count >= 1);
    assert(shape.log_lanes >= 1);
    const encode_plan = shape.plan(worker_count);
    return .{
        .codeword = arena.push(u64, encode_file.rows_buffer_words(&encode_plan, true)),
        .nodes = arena.push(Digest, CutTree.nodes_count(shape.log_domain())),
    };
}

/// Two buffers the deeper levels' oracles take in turn: level `k`'s oracle dies with level `k`'s
/// queries, before level `k + 2`'s is committed, so the odd levels share one and the even levels
/// the other.
pub const Slots = struct {
    codewords: [2][]u64,
    nodes: [2][]Digest,

    /// The most words and nodes the oracles of each parity take.
    pub fn sizes(shapes: []const ExtShape, worker_count: u32) [2][2]u64 {
        assert(shapes.len >= 1);
        assert(worker_count >= 1);
        var result: [2][2]u64 = .{ .{ 0, 0 }, .{ 0, 0 } };
        for (shapes, 0..) |*shape, k| {
            const encode_plan = shape.plan(worker_count);
            const words = encode_file.rows_buffer_words(&encode_plan, true);
            const nodes = CutTree.nodes_count(shape.log_domain());
            result[k % 2][0] = @max(result[k % 2][0], words);
            result[k % 2][1] = @max(result[k % 2][1], nodes);
        }
        return result;
    }

    /// The slots of the oracles of `shapes`, level 1's first, on the arena's top stack.
    pub fn push_top(arena: *Arena, shapes: []const ExtShape, worker_count: u32) Slots {
        assert(shapes.len >= 1);
        assert(arena.available() > 0);
        const counts = sizes(shapes, worker_count);
        var result: Slots = undefined;
        for (0..2) |k| {
            result.codewords[k] = arena.push_top(u64, counts[k][0]);
            result.nodes[k] = arena.push_top(Digest, counts[k][1]);
        }
        return result;
    }

    /// The bytes `push_top` pushes.
    pub fn bytes(shapes: []const ExtShape, worker_count: u32) u64 {
        assert(shapes.len >= 1);
        assert(worker_count >= 1);
        const counts = sizes(shapes, worker_count);
        var result: u64 = 0;
        for (counts) |count| result += arena_bytes(u64, count[0]) + arena_bytes(Digest, count[1]);
        return result;
    }

    /// The memory of the `index`-th deeper oracle, level `index + 1`.
    pub fn memory(
        slots: *const Slots,
        shape: *const ExtShape,
        index: u32,
        worker_count: u32,
    ) CommitMemory {
        const encode_plan = shape.plan(worker_count);
        const words = encode_file.rows_buffer_words(&encode_plan, true);
        const nodes = CutTree.nodes_count(shape.log_domain());
        const slot = index % 2;
        assert(words <= slots.codewords[slot].len);
        assert(nodes <= slots.nodes[slot].len);
        return .{
            .codeword = slots.codewords[slot][0..@intCast(words)],
            .nodes = slots.nodes[slot][0..@intCast(nodes)],
        };
    }
};

/// The bytes `ext_memory` pushes.
pub fn ext_memory_bytes(shape: *const ExtShape, worker_count: u32) u64 {
    assert(worker_count >= 1);
    assert(shape.log_lanes >= 1);
    const encode_plan = shape.plan(worker_count);
    const codeword = encode_file.rows_buffer_words(&encode_plan, true);
    const nodes = CutTree.nodes_count(shape.log_domain());
    return arena_bytes(u64, codeword) + arena_bytes(Digest, nodes);
}

/// Commit to a deeper level's E message: each lane RS-encoded with the K twiddles, a leaf per
/// row. The message must outlive the oracle: a codeword kept before its deep layers may be the
/// message itself. Upstream: `ligero_commit_ext`.
pub fn commit_ext(
    target: *ProverData,
    resources: Resources,
    message: []const E,
    shape: *const ExtShape,
    memory: *const CommitMemory,
) void {
    assert(memory.nodes.len == CutTree.nodes_count(shape.log_domain()));
    assert(message.len == @as(u64, 1) << @intCast(shape.log_message_columns + shape.log_lanes));
    const arena = resources.arena;
    const mark = arena.mark();
    defer arena.release(mark);
    const words: []const u64 = @ptrCast(message);
    const encode = shape.encode(words);
    const encode_plan = encode_file.rows_plan(&encode, resources.pool.worker_count);
    const encoder = push_encoder(resources, shape.log_domain(), &encode_plan);
    var builder: merkle.Builder = undefined;
    builder.init(memory.nodes, .{
        .height = shape.log_domain(),
        .row_words = shape.row_words(),
        .data_words = shape.row_words(),
        .leaf_words = shape.row_words(),
    });
    const codeword = encode_file.encode_rows(&encoder, &encode, memory.codeword, &builder);
    target.* = .{
        .codeword = codeword,
        .message = words,
        .log_domain = shape.log_domain(),
        .row_words = shape.row_words(),
        .image_words = shape.row_words(),
        .leaf_words = shape.row_words(),
        .tree = builder.finish(),
    };
}

/// The most a deeper level's commitment pushes above its memory: the encoder.
pub fn ext_transient_bytes(shape: *const ExtShape, worker_count: u32) u64 {
    assert(worker_count >= 1);
    assert(shape.log_lanes >= 1);
    const encode_plan = shape.plan(worker_count);
    return encoder_bytes(&encode_plan, worker_count);
}

/// The most an opening of `queries` pushes: the groups' positions and rows, the rebuilt
/// sub-blocks, the local nodes, and the encoder.
pub fn open_bytes(
    data: struct { plan: *const Plan, kind: Keep, cut: u32 },
    queries: u64,
    worker_count: u32,
) u64 {
    assert(queries <= constants.queries_max);
    assert(data.cut <= merkle.cut_levels);
    const groups = queries << @intCast(data.cut);
    const rebuild = if (data.kind == .nothing) queries * data.plan.sub_words() else 0;
    const local = merkle.CutOpening.local_count(groups, data.cut);
    const result = arena_bytes(u64, groups) + arena_bytes(u64, groups * data.plan.lanes) +
        arena_bytes(u64, rebuild) + arena_bytes(Digest, local);
    return result + encoder_bytes(data.plan, worker_count);
}
