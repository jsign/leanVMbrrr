//! The witness: every round's state before chi, sliced by bit position.
//!
//! A word holds one position of 64 instances, and a block is 512 instances: eight such words per
//! position, laid out position after position. Only every `depth`-th state is committed, as
//! lanes.
//!
//! A block's rounds are built in cache and streamed out: the layers read them long after.
//!
//! Upstream: `crates/prover/keccak_gkr/src/witness.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const positions = @import("../primitives/positions.zig");
const verifier_keccak = @import("../verifier/keccak_gkr.zig");
const verifier_layout = @import("../verifier/layout.zig");
const Pool = @import("../parallel/pool.zig");
const Arena = @import("../memory/arena.zig");
const reduction = @import("keccak_gkr.zig");
const bits_kernels = @import("../kernels/keccak_gkr_bits.zig");
const assert = stdx.assert;
const K = field.K;

const bits = verifier_keccak.bits;
const rounds = keccak.rounds;
const state_lanes = keccak.state_lanes;
const along = verifier_keccak.along;

/// Instances a block holds. Upstream: `BLOCK`.
pub const block = 512;
/// Words one position of a block takes. Upstream: `BLOCK_WORDS`.
pub const block_words = 8;
/// Words one block of one state takes. Upstream: `BLOCK_LEN`.
pub const block_len = bits * block_words;
/// Words one block of the witness takes: its input state, then the state each round applies chi
/// to.
pub const block_witness_words = (rounds + 1) * block_len;
/// The most segments a batch has, at a depth of one round.
pub const segments_max = rounds;

/// A state, lane by lane. Upstream: `[u64; STATE_LANES]`.
pub const State = keccak.State;
/// One position of a block. Upstream: `Word`.
pub const Word = [block_words]u64;

comptime {
    assert(block == 64 * block_words);
    assert(block_len == 12_800);
    assert(@sizeOf(Word) == 64);
    assert(@sizeOf(State) == 8 * state_lanes);
}

/// A batch's sizes. Built only by `init`, which bounds them.
pub const Shape = struct {
    /// `log2` of the number of instances, at least 9.
    n_log: u32,
    /// Rounds between two committed states. Divides 24.
    depth: u32,

    /// The shape of `instances` permutations, padded to a power of two and at least a block.
    /// Upstream: `Shape::new`, which bounds the committed block by the width of a `usize`. Here
    /// the bound is the verifier's: a table of at most `2^table_log_max` rows.
    pub fn init(instances: u64, depth: u32) Shape {
        assert(depth > 0);
        assert(rounds % depth == 0);
        const n_log = stdx.log2_ceil(@max(instances, block));
        assert(n_log >= constants.keccak_steps_log_min);
        assert(n_log <= constants.table_log_max);
        const shape: Shape = .{ .n_log = n_log, .depth = depth };
        assert(shape.stack_log() < 64);
        return shape;
    }

    pub fn n(shape: Shape) u64 {
        assert(shape.n_log >= constants.keccak_steps_log_min);
        assert(shape.n_log <= constants.table_log_max);
        return @as(u64, 1) << @intCast(shape.n_log);
    }

    pub fn n_blocks(shape: Shape) u64 {
        const result = shape.n() / block;
        assert(result >= 1);
        assert(result * block == shape.n());
        return result;
    }

    pub fn segments(shape: Shape) u32 {
        assert(shape.depth > 0);
        assert(rounds % shape.depth == 0);
        return rounds / shape.depth;
    }

    /// Upstream: `seg_log`.
    pub fn segment_log(shape: Shape) u32 {
        const result = stdx.log2_ceil(shape.segments());
        assert(result <= stdx.log2_ceil(segments_max));
        return result;
    }

    /// Variables of a pack index: the instance index without its low four bits.
    pub fn pack_vars(shape: Shape) u32 {
        assert(shape.n_log >= verifier_keccak.pack_bits);
        return shape.n_log - verifier_keccak.pack_bits;
    }

    /// Committed lanes per instance: the state each segment starts from.
    pub fn slots(shape: Shape) u32 {
        const result = state_lanes * shape.segments();
        assert(result >= state_lanes);
        assert(result <= state_lanes * segments_max);
        return result;
    }

    pub fn slot_log(shape: Shape) u32 {
        const result = stdx.log2_ceil(shape.slots());
        assert(result >= verifier_keccak.lane_bits);
        assert(result <= verifier_keccak.slot_bits_max);
        return result;
    }

    /// `log2` of the committed stack, in words.
    pub fn stack_log(shape: Shape) u32 {
        return shape.n_log + shape.slot_log();
    }

    /// The words a batch proved alone commits: its states, rounded up to a whole lane of the
    /// stack, as `verifier.verify_keccak_batch` reads them.
    pub fn committed_len(shape: Shape) u64 {
        const states = @as(u64, shape.slots()) * shape.n();
        const stack = shape.stack_log();
        assert(stack >= constants.folding_factor_initial);
        const lanes_count = verifier_layout.committed_lanes(states, stack);
        const result = lanes_count << @intCast(stack - constants.folding_factor_initial);
        assert(result >= states);
        assert(result <= @as(u64, 1) << @intCast(stack));
        return result;
    }

    /// The round whose output segment `segment` claims after `step` layers.
    pub fn round(shape: Shape, segment: u32, step: u32) u32 {
        assert(segment < shape.segments());
        assert(step < shape.depth);
        return shape.depth * (segment + 1) - step;
    }

    /// The same shape as the verifier reads it.
    pub fn keccak_shape(shape: Shape) verifier_keccak.KeccakShape {
        const result: verifier_keccak.KeccakShape = .{
            .log_steps = shape.n_log,
            .depth = shape.depth,
        };
        assert(result.segments() == shape.segments());
        assert(result.slot_bits() == shape.slot_log());
        return result;
    }
};

/// Every round's state before chi, sliced, block by block.
pub const Witness = struct {
    shape: Shape,
    /// The blocks holding inputs, then the padding block if any block follows them, which every
    /// later one equals: per block, every round's sliced state, round `r` at `r * block_len`, the
    /// input state being round 0. The memory is the caller's.
    blocks: []const u64,
    /// The blocks holding inputs: every later one is the padding block, each instance of which is
    /// the all-zero input.
    written: u32,

    /// The reduction: see `keccak_gkr.zig`.
    pub const prove = reduction.prove;

    /// The most `generate` and `from_committed` push on the arena: each worker's state and
    /// linear map output.
    pub fn arena_bytes(worker_count: u32) u64 {
        assert(worker_count >= 1);
        assert(worker_count <= Pool.workers_max);
        return @as(u64, worker_count) * 2 * bits * @sizeOf(Word);
    }

    /// The words `blocks` takes for a witness of the first `instances` instances.
    pub fn blocks_words(shape: Shape, instances: u64) u64 {
        assert(instances <= shape.n());
        const written = stdx.div_ceil(instances, block);
        const held_count = written + @intFromBool(written < shape.n_blocks());
        assert(held_count >= 1);
        assert(held_count <= shape.n_blocks());
        return held_count * block_witness_words;
    }

    /// `commit_states` over the first `slots * n` words of `committed`, then the witness rebuilt
    /// from them into `blocks`, which holds `blocks_words(shape, inputs.len)` words.
    pub fn generate(target: *Witness, pool: *Pool, arena: *Arena, options: struct {
        shape: Shape,
        inputs: []const State,
        committed: []K,
        blocks: []u64,
    }) void {
        const shape = options.shape;
        assert(options.committed.len >= shape.slots() * shape.n());
        const states = options.committed[0 .. shape.slots() * shape.n()];
        commit_states(pool, arena, shape, options.inputs, states);
        target.from_committed(pool, arena, .{
            .shape = shape,
            .instances = options.inputs.len,
            .committed = states,
            .blocks = options.blocks,
        });
        assert(target.written == stdx.div_ceil(options.inputs.len, block));
    }

    /// The witness of the first `instances` instances, rebuilt from their committed inputs into
    /// `blocks`, which holds `blocks_words(shape, instances)` words.
    ///
    /// - `committed` is laid out as `commit_states` writes it.
    /// - The blocks past the last input are the padding block.
    pub fn from_committed(target: *Witness, pool: *Pool, arena: *Arena, options: struct {
        shape: Shape,
        instances: u64,
        committed: []const K,
        blocks: []u64,
    }) void {
        const shape = options.shape;
        assert(options.instances <= shape.n());
        assert(options.committed.len >= state_lanes * shape.n());
        assert(options.blocks.len == blocks_words(shape, options.instances));
        const written: u32 = @intCast(stdx.div_ceil(options.instances, block));
        const held_count = options.blocks.len / block_witness_words;

        const mark = arena.mark();
        defer arena.release(mark);
        const job: RunJob = .{
            .depth = shape.depth,
            .n = shape.n(),
            .written = written,
            .source = .{ .committed = options.committed },
            .lanes = null,
            .blocks = options.blocks,
            .scratch = arena.push(Word, @as(u64, pool.worker_count) * 2 * bits),
        };
        pool.for_each_range(held_count, &job, RunJob.run);
        target.* = .{ .shape = shape, .blocks = options.blocks, .written = written };
        assert(target.held() == held_count);
    }

    /// The blocks held: those written, then the padding block if any block follows them.
    pub fn held(witness: *const Witness) u64 {
        const result = witness.blocks.len / block_witness_words;
        assert(result * block_witness_words == witness.blocks.len);
        const padded = witness.written < witness.shape.n_blocks();
        assert(result == witness.written + @intFromBool(padded));
        return result;
    }

    /// Block `g` of the state round `round` applies chi to, rounds counted from 1, or of the input
    /// state for `round` 0, sliced.
    pub fn layer(witness: *const Witness, round: u32, g: u64) *const [block_len]u64 {
        assert(round <= rounds);
        assert(g < witness.shape.n_blocks());
        const index = @min(g, witness.written);
        const offset = index * block_witness_words + @as(u64, round) * block_len;
        return witness.blocks[@intCast(offset)..][0..block_len];
    }
};

/// Transpose a 64 by 64 bit matrix: bit `c` of row `r` becomes bit `r` of row `c`.
pub fn transpose64(a: *[64]u64) void {
    // Swap the off-diagonal `j` by `j` blocks of every `2j` by `2j` block, `j` halving: rows `i`
    // and `i + j` of a block.
    const masks = [6]u64{
        0x0000_0000_ffff_ffff,
        0x0000_ffff_0000_ffff,
        0x00ff_00ff_00ff_00ff,
        0x0f0f_0f0f_0f0f_0f0f,
        0x3333_3333_3333_3333,
        0x5555_5555_5555_5555,
    };
    const ones_before = count_ones(a);
    inline for (masks, 0..) |mask, level| {
        const j = 32 >> level;
        var start: u32 = 0;
        while (start < 64) : (start += 2 * j) {
            for (start..start + j) |i| {
                const t = ((a[i] >> j) ^ a[i + j]) & mask;
                a[i + j] ^= t;
                a[i] ^= t << j;
            }
        }
    }
    // A transposition moves bits and loses none.
    assert(count_ones(a) == ones_before);
}

fn count_ones(a: *const [64]u64) u32 {
    var total: u32 = 0;
    for (a) |row| total += @popCount(row);
    assert(total <= 64 * 64);
    return total;
}

/// Where a block's inputs come from.
const Source = union(enum) {
    /// States instance after instance: block `g`'s are `states[g * block ..]`, the instances past
    /// the last being the all-zero input.
    states: []const State,
    /// The committed lanes: lane `l` of instance `i` at `l * n + i`.
    committed: []const K,
};

/// Runs blocks of instances on the pool: task `g` is block `g`, task `written` the padding block.
const RunJob = struct {
    depth: u32,
    n: u64,
    written: u32,
    source: Source,
    /// Where the committed lanes go, laid out as `commit_states` writes them, or nowhere.
    lanes: ?[]K,
    /// Where every round's state goes, block after block, or nowhere.
    blocks: ?[]u64,
    /// Per worker, the state and the linear map's output: `2 * bits` positions each.
    scratch: []Word,

    fn run(job: *const RunJob, worker: u32, range: Pool.Range) void {
        assert(range.end <= @as(u64, job.written) + 1);
        assert((@as(u64, worker) + 1) * 2 * bits <= job.scratch.len);
        const scratch = job.scratch[worker * 2 * bits ..][0 .. 2 * bits];
        for (range.start..range.end) |g| {
            var lanes: ?BlockLanes = null;
            if (job.lanes) |words| lanes = .{ .words = words[g * block ..], .stride = job.n };
            var kept: ?[]u64 = null;
            if (job.blocks) |blocks| {
                kept = blocks[g * block_witness_words ..][0..block_witness_words];
            }
            const block_input: BlockInput = if (g == job.written) .zero else job.input(g);
            run_block(.{
                .depth = job.depth,
                .input = &block_input,
                .lanes = lanes,
                .rounds = kept,
            }, scratch[0..bits], scratch[bits..][0..bits]);
        }
        bits_kernels.stream_fence();
    }

    fn input(job: *const RunJob, g: u64) BlockInput {
        assert(g < job.written);
        assert(job.n % block == 0);
        switch (job.source) {
            .states => |states| {
                const end = @min((g + 1) * block, states.len);
                return .{ .states = states[@intCast(g * block)..@intCast(end)] };
            },
            .committed => |committed| {
                const words = committed[@intCast(g * block)..];
                return .{ .lanes = .{ .words = words, .stride = job.n } };
            },
        }
    }
};

/// One block's inputs.
const BlockInput = union(enum) {
    /// The all-zero input, for every instance.
    zero,
    /// At most a block of states, the instances past the last being the all-zero input.
    states: []const State,
    /// Lane `l` of instance `i` at `words[l * stride + i]`, for a whole block.
    lanes: struct { words: []const K, stride: u64 },
};

/// The committed lanes of a block: slot `s` of its instances at `words[s * stride ..][0..block]`.
const BlockLanes = struct { words: []K, stride: u64 };

/// Run one block of instances. With `lanes`, writes its committed lanes, slot `s` being lane
/// `s % 25` of the state after `depth * (s / 25)` rounds: every state a segment starts from, the
/// output not being committed. With `rounds`, writes its input state and the state each round
/// applies chi to, all sliced, round after round; without, the run ends at the last committed
/// state. Upstream: `run_block`, whose `keep` is `rounds` here.
fn run_block(options: struct {
    depth: u32,
    input: *const BlockInput,
    lanes: ?BlockLanes,
    rounds: ?[]u64,
}, state: []Word, scratch: []Word) void {
    assert(state.len == bits);
    assert(scratch.len == bits);
    assert(options.lanes != null or options.rounds != null);
    load_input(options.input, state);
    // A round's state is next read by the layer that proves it, long after this pass: it is
    // built in cache and streamed out.
    if (options.rounds) |kept| {
        assert(kept.len == block_witness_words);
        bits_kernels.stream_copy(kept[0..block_len], words_of(state));
    }
    if (options.lanes) |lanes| commit(&lanes, 0, state);
    const last = if (options.rounds != null) rounds else rounds - options.depth;
    for (1..last + 1) |round_index| {
        const round: u32 = @intCast(round_index);
        const u = scratch;
        positions.linear(Word, state, u, xor_words);
        if (options.rounds) |kept| {
            bits_kernels.stream_copy(kept[round * block_len ..][0..block_len], words_of(u));
        }
        chi(state, u);
        for (0..64) |z| {
            if (positions.iota_bit(round, @intCast(z))) {
                for (&state[z]) |*word| word.* = ~word.*;
            }
        }
        if (round % options.depth == 0 and round < rounds) {
            if (options.lanes) |lanes| commit(&lanes, round / options.depth, state);
        }
    }
}

/// A block's positions as its words.
fn words_of(positions_words: []const Word) *const [block_len]u64 {
    assert(positions_words.len == bits);
    const result: *const [block_len]u64 = @ptrCast(positions_words.ptr);
    assert(@intFromPtr(result) == @intFromPtr(positions_words.ptr));
    return result;
}

fn xor_words(a: Word, b: Word) Word {
    var result: Word = undefined;
    for (&result, a, b) |*slot, x, y| slot.* = x ^ y;
    return result;
}

/// The input state, sliced: position `64 * lane + z` holds bit `z` of lane `lane` of every
/// instance, word `w` instances `64 w ..`.
fn load_input(input: *const BlockInput, state: []Word) void {
    assert(state.len == bits);
    var rows: [64]u64 = undefined;
    for (0..state_lanes) |lane| {
        for (0..block_words) |w| {
            for (&rows, 0..) |*row, i| {
                const instance = 64 * w + i;
                row.* = switch (input.*) {
                    .zero => 0,
                    .states => |states| if (instance < states.len) states[instance][lane] else 0,
                    .lanes => |lanes| lanes.words[@intCast(lane * lanes.stride + instance)].word,
                };
            }
            transpose64(&rows);
            for (rows, 0..) |row, z| state[64 * lane + z][w] = row;
        }
    }
    if (input.* == .states) assert(input.states.len <= block);
}

/// Chi over the linear map's output `u`, into `state`. A lane's 64 positions are 512 consecutive
/// words in each table: chi word by word over them.
fn chi(state: []Word, u: []const Word) void {
    assert(state.len == bits);
    assert(u.len == bits);
    for (0..state_lanes) |lane| {
        const a: u32 = @intCast(64 * lane);
        const b = along(a, 1);
        const c = along(a, 2);
        for (state[a..][0..64], u[a..][0..64], u[b..][0..64], u[c..][0..64]) |*s, ua, ub, uc| {
            for (s, ua, ub, uc) |*word, x, y, z| word.* = x ^ (~y & z);
        }
    }
}

/// The lanes of state `m` of a block, transposed back to a word per instance.
fn commit(lanes: *const BlockLanes, m: u32, state: []const Word) void {
    assert(state.len == bits);
    assert(lanes.stride % block == 0);
    var rows: [64]u64 = undefined;
    for (0..state_lanes) |lane| {
        const slot = state_lanes * m + lane;
        for (0..block_words) |w| {
            for (&rows, 0..) |*row, z| row.* = state[64 * lane + z][w];
            transpose64(&rows);
            const target = lanes.words[@intCast(slot * lanes.stride + 64 * w)..][0..64];
            for (target, rows) |*word, row| word.* = .{ .word = row };
        }
    }
}

/// Run every instance of `inputs`, padding the batch with all-zero inputs, and write the
/// committed states into `states`, the first `slots * n` words of the committed block: lane `l` of
/// the state after `depth * m` rounds, for `m` below the segment count, is slot `25 * m + l`, one
/// word per instance. The slots past them are the caller's: in the VM other columns ride them
/// (`lean_vm_core::cpu::keccak_value`). The blocks after the last input are run once, as the
/// padding block, and copied.
pub fn commit_states(
    pool: *Pool,
    arena: *Arena,
    shape: Shape,
    inputs: []const State,
    states: []K,
) void {
    const n = shape.n();
    assert(inputs.len <= n);
    assert(states.len == shape.slots() * n);
    const written: u32 = @intCast(stdx.div_ceil(inputs.len, block));
    const padded = written < shape.n_blocks();

    const mark = arena.mark();
    defer arena.release(mark);
    const job: RunJob = .{
        .depth = shape.depth,
        .n = n,
        .written = written,
        .source = .{ .states = inputs },
        .lanes = states,
        .blocks = null,
        .scratch = arena.push(Word, @as(u64, pool.worker_count) * 2 * bits),
    };
    pool.for_each_range(written + @intFromBool(padded), &job, RunJob.run);
    if (padded) {
        const copy: CopyJob = .{ .states = states, .n = n, .padding = written };
        pool.for_each_range(shape.slots(), &copy, CopyJob.run);
    }
}

/// Copies the padding block's lanes to every block after it, a slot per task.
const CopyJob = struct {
    states: []K,
    n: u64,
    padding: u64,

    fn run(job: *const CopyJob, worker: u32, range: Pool.Range) void {
        assert(worker < Pool.workers_max);
        assert(range.end * job.n <= job.states.len);
        for (range.start..range.end) |slot| {
            const column = job.states[slot * job.n ..][0..job.n];
            const source = column[job.padding * block ..][0..block];
            var g = job.padding + 1;
            while (g < job.n / block) : (g += 1) @memcpy(column[g * block ..][0..block], source);
        }
    }
};
