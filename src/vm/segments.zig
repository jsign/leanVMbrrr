//! Parallel execution of a loop's iterations, as segments whose merged result is the serial run's,
//! row for row and cell for cell.
//!
//! A loop is found by its witness: a stream one hint pops, long enough, is taken to be popped once
//! per iteration at the iteration's first instruction. The run goes serially to iteration 2,
//! predicts every later iteration's start (frame, `next_free`, stream cursors, and arguments
//! written into its frame) as linear in its index, verifies iterations `3..first_parallel`
//! serially, runs iterations `first_parallel..n-1` in parallel on the pool, merges them in serial
//! order, and finishes serially from `n-1`. Any failed check, fault, capacity hit, or touch of
//! another segment's cells returns `false` so the caller reruns serially from scratch.
//!
//! Upstream: `crates/prover/lean_vm_core/src/cpu/segments.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const isa = @import("../isa/isa.zig");
const Pool = @import("../parallel/pool.zig");
const Arena = @import("../memory/arena.zig");
const hints_file = @import("hints.zig");
const trace_file = @import("trace.zig");
const execute_file = @import("execute.zig");
const assert = stdx.assert;
const K = field.K;
const E = field.E;
const Cell = execute_file.Cell;
const CellState = execute_file.CellState;
const Link = execute_file.Link;
const Machine = execute_file.Machine;
const RunState = execute_file.RunState;
const Failure = execute_file.Failure;
const Fault = execute_file.Fault;
const What = execute_file.What;
const Access = execute_file.Access;
const GPow = hints_file.GPow;
const Xrow = trace_file.Xrow;
const Srow = trace_file.Srow;
const Drow = trace_file.Drow;
const Jrow = trace_file.Jrow;
const Krow = trace_file.Krow;

const tables_count = trace_file.tables_count;
const row_cells = trace_file.row_cells;
const cells_max = execute_file.cells_max;
const steps_max = execute_file.steps_max;
const not_a_stream = execute_file.not_a_stream;

/// Cells a range check of a bound up to 2^16 reaches, which no segment owns. Upstream: `LOW`.
pub const low_cell: u32 = 1 << 16;
/// Fewest iterations per segment: fewer cost more to merge than they save.
/// Upstream: `MIN_ITERATIONS`.
const min_iterations: u32 = 8;
/// First iteration a segment runs after serial verification of iterations 3..=first_parallel.
/// Upstream: `FIRST`.
const first_parallel: u32 = 5;
/// Skip parallel dispatch on short loops whose serial execution is already sub-millisecond.
const min_loop_steps: u64 = 16_384;
/// Most witness streams a parallel loop snapshot tracks.
const streams_cap: u32 = 256;
/// Fixed hash table capacities per segment (power of two). `OverlayMap` stores 4-byte slot
/// indexes into a dense `Over` pool so initialization touches only `overlay_slots_cap * 4` bytes.
const overlay_max: u32 = 1 << 17;
const overlay_slots_cap: u32 = 1 << 18;
const g_cache_cap: u32 = 1 << 12;
const events_cap_max: u32 = 1 << 20;
const fixups_cap_max: u32 = 1 << 20;
const links_cap_max: u32 = 1 << 17;
const bytecode_chunk: u32 = 1 << 12;

comptime {
    assert(std.math.isPowerOfTwo(overlay_slots_cap));
    assert(overlay_slots_cap >= 2 * overlay_max);
    assert(std.math.isPowerOfTwo(g_cache_cap));
    assert(first_parallel >= 3);
}

/// Whether a stream of `entries` may be a loop's that runs as segments. Upstream: `may_be_loop`.
pub fn may_be_loop(entries: u64) bool {
    assert(entries <= std.math.maxInt(u32));
    assert(min_iterations >= 2);
    return entries > first_parallel + 2 * min_iterations;
}

/// An iteration's start at the loop's pc. Upstream: `Start`.
const Start = struct {
    fp: u32,
    next_free: u32,
    streams_count: u32,
    cursors: [streams_cap]u32,

    fn of(machine: *const Machine, fp: u32) Start {
        const count: u32 = @intCast(machine.witness.len);
        assert(count <= streams_cap);
        assert(fp < cells_max);
        var result: Start = .{
            .fp = fp,
            .next_free = machine.next_free,
            .streams_count = count,
            .cursors = undefined,
        };
        @memcpy(result.cursors[0..count], machine.stream_next[0..count]);
        return result;
    }

    fn equal(a: *const Start, b: *const Start) bool {
        assert(a.streams_count == b.streams_count);
        assert(a.streams_count <= streams_cap);
        if (a.fp != b.fp or a.next_free != b.next_free) return false;
        return std.mem.eql(u32, a.cursors[0..a.streams_count], b.cursors[0..b.streams_count]);
    }
};

const CellRange = struct {
    start: u32,
    end: u32,

    inline fn contains(range: CellRange, cell: u32) bool {
        return cell >= range.start and cell < range.end;
    }
};

/// One frame argument cell written before the iteration starts.
const Arg = struct {
    offset: u32,
    cell: Cell,
    ratio: K,
};

/// A predicted argument cell below `low_cell` seeded into a segment's overlay.
const Seed = struct {
    cell: u32,
    value: Cell,
};

/// The loop at `pc`, which pops `stream`: linear prediction from iterations 1 and 2.
/// Upstream: `Prediction`.
const Prediction = struct {
    pc: u32,
    stream: u32,
    at2: Start,
    stride: u32,
    dnf: u32,
    dcur: [streams_cap]u32,
    args: []const Arg,

    fn start(pred: *const Prediction, k: u32) Start {
        assert(k >= 2);
        const j: u32 = k - 2;
        const count = pred.at2.streams_count;
        assert(count <= streams_cap);
        var result: Start = .{
            .fp = pred.at2.fp + j * pred.stride,
            .next_free = pred.at2.next_free + j * pred.dnf,
            .streams_count = count,
            .cursors = undefined,
        };
        for (0..count) |i| result.cursors[i] = pred.at2.cursors[i] + j * pred.dcur[i];
        return result;
    }

    fn arg_cell(arg: *const Arg, k: u32) Cell {
        assert(k >= 2);
        assert(arg.cell.state() == .written);
        const scale = k_pow(arg.ratio, k - 2);
        return .{
            .word = arg.cell.word.multiply_k(scale),
            .count = arg.cell.count,
            .meta = @backingInt(CellState.written),
        };
    }

    fn own(pred: *const Prediction, a: u32, b: u32) [2]CellRange {
        assert(a < b);
        const s = pred.start(a);
        const e = pred.start(b);
        return .{
            .{ .start = @max(s.fp, low_cell), .end = @max(e.fp, low_cell) },
            .{ .start = @max(s.next_free, low_cell), .end = @max(e.next_free, low_cell) },
        };
    }

    fn stop(pred: *const Prediction, pops: u32) execute_file.Stop {
        assert(pops >= 1);
        assert(pred.stream < streams_cap);
        return .{ .at = .{ .pc = pred.pc, .stream = pred.stream, .pops = pops } };
    }
};

fn k_pow(base: K, exp: u32) K {
    assert(base.word != 0 or exp == 0);
    if (base.word == K.one.word or exp == 0) return K.one;
    var result = K.one;
    var factor = base;
    var e = exp;
    while (e > 0) : (e >>= 1) {
        if (e & 1 == 1) result = result.multiply(factor);
        factor = factor.square();
    }
    assert(result.word != 0);
    return result;
}

fn cell_clean(cell: Cell) Cell {
    assert(cell.state() == .written or cell.word.equal(E.zero));
    return .{ .word = cell.word, .count = cell.count, .meta = cell.meta & 3 };
}

fn cell_eq(a: Cell, b: Cell) bool {
    assert(a.state() == .written or a.word.equal(E.zero));
    assert(b.state() == .written or b.word.equal(E.zero));
    return a.word.equal(b.word) and a.count == b.count and a.state() == b.state();
}

fn touched(cell: Cell) bool {
    assert(cell.state() == .written or cell.word.equal(E.zero));
    return cell.state() != .unwritten or cell.count != 0;
}

/// Build per-pc marks: `marks[pc] = stream_index + 1` for pcs whose hints pop a unique
/// long-enough stream, or null if no loop qualifies or the program prints. Upstream: `Plan::new`.
fn build_marks(machine: *const Machine, arena: *Arena) ?[]const u16 {
    const prog = machine.program;
    const witness = machine.witness;
    assert(prog.hint_starts.len == prog.prog.len + 1);
    if (witness.len == 0 or witness.len > streams_cap) return null;
    var pops: [streams_cap]u32 = @splat(0);
    for (prog.hints) |*hint| {
        switch (hint.*) {
            .print => return null,
            .witness_stack => |h| {
                const s = machine.name_streams[h.name];
                if (s != not_a_stream) pops[s] += 1;
            },
            .witness_heap => |h| {
                const s = machine.name_streams[h.name];
                if (s != not_a_stream) pops[s] += 1;
            },
            else => {},
        }
    }
    var any = false;
    for (witness, 0..) |*stream, s| {
        if (pops[s] == 1 and may_be_loop(stream.entry_ends.len)) any = true;
    }
    if (!any) return null;
    assert(witness.len <= streams_cap);
    const needed = std.mem.alignForward(u64, prog.prog.len * @sizeOf(u16), Arena.alignment_bytes);
    if (needed > arena.available()) return null;
    const marks = arena.push(u16, prog.prog.len);
    @memset(marks, 0);
    for (0..prog.prog.len) |pc| {
        if (prog.hint_starts[pc] == prog.hint_starts[pc + 1]) continue;
        for (prog.hints_at(@intCast(pc))) |*hint| {
            const name: ?u32 = switch (hint.*) {
                .witness_stack => |h| h.name,
                .witness_heap => |h| h.name,
                else => null,
            };
            if (name) |n| {
                const s = machine.name_streams[n];
                if (s != not_a_stream and pops[s] == 1 and
                    may_be_loop(witness[s].entry_ends.len))
                {
                    marks[pc] = @intCast(s + 1);
                    break;
                }
            }
        }
    }
    assert(marks.len == prog.prog.len);
    return marks;
}

/// Predict the loop at `pc` popping `stream` from iterations 1 and 2. Upstream: `predict`.
fn predict(
    machine: *const Machine,
    arena: *Arena,
    input: struct {
        pc: u32,
        stream: u32,
        at1: *const Start,
        frame1: []const Cell,
        at2: *const Start,
    },
) ?Prediction {
    if (input.at2.fp <= input.at1.fp) return null;
    const stride = input.at2.fp - input.at1.fp;
    assert(stride > 0);
    if (input.at2.next_free < input.at1.next_free) return null;
    const dnf = input.at2.next_free - input.at1.next_free;
    const count = input.at2.streams_count;
    assert(count == input.at1.streams_count);
    var dcur: [streams_cap]u32 = undefined;
    for (0..count) |i| {
        if (input.at2.cursors[i] < input.at1.cursors[i]) return null;
        dcur[i] = input.at2.cursors[i] - input.at1.cursors[i];
    }
    if (dcur[input.stream] != 1 or stride != input.frame1.len) return null;
    const args_buf = arena.push(Arg, stride);
    var args_count: u32 = 0;
    for (0..stride) |o_usize| {
        const o: u32 = @intCast(o_usize);
        const c1 = input.frame1[o];
        const c2 = machine.cell_read(input.at2.fp + o);
        const is_arg = c1.state() == .written and c2.state() == .written and c1.count == c2.count;
        if (input.at1.fp + o < low_cell) {
            if (!is_arg) continue;
        } else if (touched(c1) != touched(c2) or (touched(c2) and !is_arg)) {
            return null;
        } else if (!touched(c2)) {
            continue;
        }
        const ratio: K = if (c1.word.equal(c2.word))
            K.one
        else if (c1.word.equal(E.zero))
            return null
        else blk: {
            const q = c2.word.multiply(c1.word.invert());
            if (q.c1 != 0 or q.c2 != 0) return null;
            break :blk .{ .word = q.c0 };
        };
        args_buf[args_count] = .{ .offset = o, .cell = cell_clean(c2), .ratio = ratio };
        args_count += 1;
    }
    assert(args_count <= stride);
    return .{
        .pc = input.pc,
        .stream = input.stream,
        .at2 = input.at2.*,
        .stride = stride,
        .dnf = dnf,
        .dcur = dcur,
        .args = args_buf[0..args_count],
    };
}

/// Whether memory has no existing links in the segments' own cells and nothing touched in any
/// later segment's first frame. Upstream: `unseen_is_empty`.
fn unseen_is_empty(machine: *const Machine, pred: *const Prediction, bounds: []const u32) bool {
    assert(bounds.len >= 3);
    const own = pred.own(bounds[0], bounds[bounds.len - 1]);
    for (own) |r| {
        const end = @min(r.end, machine.used);
        var c = r.start;
        while (c < end) : (c += 1) {
            if (machine.cells[c].link_head() != 0) return false;
        }
    }
    for (bounds[1 .. bounds.len - 1]) |b| {
        const fp = pred.start(b).fp;
        const start_c = @max(fp, low_cell);
        var c = start_c;
        while (c < fp + pred.stride) : (c += 1) {
            if (touched(machine.cell_read(c))) return false;
        }
    }
    assert(own[0].start >= low_cell or own[0].start == own[0].end);
    return true;
}

/// Run the program to completion, executing qualifying loops as parallel segments. Returns `false`
/// if a segment's check failed and the caller must rerun serially from scratch. Upstream: `run`.
pub fn run(
    machine: *Machine,
    pool: *Pool,
    arena: *Arena,
    state: *RunState,
) Failure!bool {
    assert(pool.worker_count >= 2);
    const mark = arena.mark();
    defer arena.release(mark);
    const marks = build_marks(machine, arena) orelse {
        _ = try execute_file.walk(machine, state, .never, &.{});
        return true;
    };
    while (try execute_file.walk(machine, state, .first, marks)) {
        const loop_mark = arena.mark();
        defer arena.release(loop_mark);
        const outcome = try try_loop(machine, pool, arena, state, marks);
        switch (outcome) {
            .done => break,
            .next => continue,
            .fallback => return false,
        }
    }
    assert(state.steps <= machine.storage.limits.steps);
    return true;
}

const LoopOutcome = enum { done, next, fallback };

fn try_loop(
    machine: *Machine,
    pool: *Pool,
    arena: *Arena,
    state: *RunState,
    marks: []const u16,
) Failure!LoopOutcome {
    const pc = state.pc;
    const s: u32 = marks[pc] - 1;
    assert(s < machine.witness.len);
    assert(pc < machine.program.prog.len);
    const n: u32 = @intCast(machine.witness[s].entry_ends.len);
    const fp0 = state.fp;
    const nf0 = machine.next_free;
    const stop1: execute_file.Stop = .{ .at = .{ .pc = pc, .stream = s, .pops = 1 } };
    if (!try execute_file.walk(machine, state, stop1, marks)) return .done;
    const at1 = Start.of(machine, state.fp);
    if (at1.fp <= fp0 or at1.fp - fp0 > low_cell or at1.next_free < nf0) return .next;
    const heap0 = at1.next_free - nf0;
    const stride = at1.fp - fp0;
    if (stride * @sizeOf(Cell) * 2 > arena.available()) return .next;
    const frame1 = arena.push(Cell, stride);
    for (frame1, 0..) |*slot, o| slot.* = machine.cell_read(at1.fp + @as(u32, @intCast(o)));
    const stop2: execute_file.Stop = .{ .at = .{ .pc = pc, .stream = s, .pops = 2 } };
    if (!try execute_file.walk(machine, state, stop2, marks)) return .done;
    const at2 = Start.of(machine, state.fp);
    const pred = predict(machine, arena, .{
        .pc = pc,
        .stream = s,
        .at1 = &at1,
        .frame1 = frame1,
        .at2 = &at2,
    }) orelse return .next;
    return try verify_and_dispatch(machine, pool, arena, state, .{
        .marks = marks,
        .pred = &pred,
        .n = n,
        .nf0 = nf0,
        .heap0 = heap0,
    });
}

const VerifyContext = struct {
    marks: []const u16,
    pred: *const Prediction,
    n: u32,
    nf0: u32,
    heap0: u32,
};

fn verify_and_dispatch(
    machine: *Machine,
    pool: *Pool,
    arena: *Arena,
    state: *RunState,
    ctx: VerifyContext,
) Failure!LoopOutcome {
    const pred = ctx.pred;
    const n = ctx.n;
    assert(n > first_parallel + 2 * min_iterations);
    assert(pred.stride > 0);
    const segments: u32 = @min((n - 1 - first_parallel) / min_iterations, pool.worker_count);
    const j: u64 = n - 3;
    const reserved = @as(u64, pred.at2.fp) + (j + 1) * pred.stride <= ctx.nf0;
    const reach = @as(u64, pred.at2.next_free) + j * pred.dnf;
    if (segments < 2 or !reserved or pred.dnf != ctx.heap0 or reach >= cells_max or
        reach > machine.cells.len or reach >= machine.gpow.pow.len)
    {
        return .next;
    }
    const steps_at_2 = state.steps;
    const rows_at_2 = machine.rows;
    var k: u32 = 3;
    while (k <= first_parallel) : (k += 1) {
        if (!try execute_file.walk(machine, state, pred.stop(k), ctx.marks)) return .done;
        const cur = Start.of(machine, state.fp);
        const expected = pred.start(k);
        if (!cur.equal(&expected)) return .next;
        for (pred.args) |*arg| {
            const want = Prediction.arg_cell(arg, k);
            if (!cell_eq(machine.cell_read(expected.fp + arg.offset), want)) return .next;
        }
    }
    const steps_3 = state.steps - steps_at_2;
    var rows_3: [tables_count]u32 = undefined;
    for (&rows_3, machine.rows, rows_at_2) |*d, now, prev| d.* = now - prev;
    if (steps_3 * (n - 1 - first_parallel) / 3 < min_loop_steps) return .next;
    var bounds: [Pool.workers_max + 1]u32 = undefined;
    for (0..segments + 1) |c| {
        bounds[c] = first_parallel + @as(u32, @intCast(c * (n - 1 - first_parallel) / segments));
    }
    if (!unseen_is_empty(machine, pred, bounds[0 .. segments + 1])) return .next;
    try machine.reserve(pool, @intCast(reach));
    try machine.grow(reach);
    assert(machine.cleared >= reach);
    assert(machine.gpow.covered > reach);
    const merged = dispatch(machine, pool, arena, state, .{
        .pred = pred,
        .bounds = bounds[0 .. segments + 1],
        .steps_3 = steps_3,
        .rows_3 = rows_3,
    });
    return if (merged) .next else .fallback;
}

// ---- Segment data structures -------------------------------------------------------------------

const Over = struct {
    key: u32,
    cell: Cell,
    init: u32,
    delta: u32,
};

/// Open-addressed index `cell -> Over` backed by arena slices. `slots` holds 1-based indexes into
/// the dense `overs` pool (zero = empty), so parallel segment init zeroes only `slots` (`1 MiB`)
/// and merge iterates `overs[0..used]` linearly.
const OverlayMap = struct {
    slots: []u32,
    overs: []Over,
    used: u32,

    fn alloc(arena: *Arena) OverlayMap {
        assert(std.math.isPowerOfTwo(overlay_slots_cap));
        assert(overlay_slots_cap >= 2 * overlay_max);
        return .{
            .slots = arena.push(u32, overlay_slots_cap),
            .overs = arena.push(Over, overlay_max),
            .used = 0,
        };
    }

    fn reset(map: *OverlayMap) void {
        assert(map.slots.len == overlay_slots_cap);
        assert(map.overs.len == overlay_max);
        @memset(map.slots, 0);
        map.used = 0;
    }

    fn slot_index(map: *const OverlayMap, key: u32) u32 {
        assert(std.math.isPowerOfTwo(map.slots.len));
        assert(key < cells_max);
        const mask: u32 = @intCast(map.slots.len - 1);
        const shift: u5 = @intCast(32 - @ctz(map.slots.len));
        return ((key *% 0x9E37_79B9) >> shift) & mask;
    }

    fn get(map: *OverlayMap, key: u32) ?*Over {
        assert(key < cells_max);
        assert(map.used <= map.overs.len);
        const mask = map.slots.len - 1;
        var idx: usize = map.slot_index(key);
        for (0..map.slots.len) |_| {
            const entry = map.slots[idx];
            if (entry == 0) return null;
            const over = &map.overs[entry - 1];
            if (over.key == key) return over;
            idx = (idx + 1) & mask;
        }
        unreachable;
    }

    fn get_or_insert(map: *OverlayMap, key: u32, init_cell: Cell) ?*Over {
        assert(key < cells_max);
        assert(map.used <= map.overs.len);
        const mask = map.slots.len - 1;
        var idx: usize = map.slot_index(key);
        for (0..map.slots.len) |_| {
            const entry = map.slots[idx];
            if (entry == 0) {
                if (map.used >= map.overs.len) return null;
                const pos = map.used;
                map.overs[pos] = .{
                    .key = key,
                    .cell = init_cell,
                    .init = init_cell.count,
                    .delta = 0,
                };
                map.slots[idx] = pos + 1;
                map.used = pos + 1;
                return &map.overs[pos];
            }
            const over = &map.overs[entry - 1];
            if (over.key == key) return over;
            idx = (idx + 1) & mask;
        }
        unreachable;
    }
};

const GCacheEntry = struct { word: u64, exp: u32 };

const GCache = struct {
    entries: []GCacheEntry,
    used: u32,

    fn alloc(arena: *Arena, capacity: u32) GCache {
        assert(std.math.isPowerOfTwo(capacity));
        assert(capacity >= 16);
        return .{ .entries = arena.push(GCacheEntry, capacity), .used = 0 };
    }

    fn reset(cache: *GCache) void {
        assert(std.math.isPowerOfTwo(cache.entries.len));
        for (cache.entries) |*entry| entry.word = 0;
        cache.used = 0;
        assert(cache.used == 0);
    }

    fn get(cache: *const GCache, word: u64) ?u32 {
        assert(std.math.isPowerOfTwo(cache.entries.len));
        assert(cache.used <= cache.entries.len);
        if (word == 0) return null;
        const mask = cache.entries.len - 1;
        const shift: u6 = @intCast(64 - @ctz(cache.entries.len));
        var idx: usize = @intCast(((word *% 0x9E37_79B9_7F4A_7C15) >> shift) & mask);
        for (0..cache.entries.len) |_| {
            const w = cache.entries[idx].word;
            if (w == word) return cache.entries[idx].exp;
            if (w == 0) return null;
            idx = (idx + 1) & mask;
        }
        unreachable;
    }

    fn put(cache: *GCache, word: u64, exp: u32) void {
        assert(word != 0);
        assert(std.math.isPowerOfTwo(cache.entries.len));
        if (cache.used * 2 >= cache.entries.len) return;
        const mask = cache.entries.len - 1;
        const shift: u6 = @intCast(64 - @ctz(cache.entries.len));
        var idx: usize = @intCast(((word *% 0x9E37_79B9_7F4A_7C15) >> shift) & mask);
        for (0..cache.entries.len) |_| {
            const w = cache.entries[idx].word;
            if (w == word) return;
            if (w == 0) {
                cache.entries[idx] = .{ .word = word, .exp = exp };
                cache.used += 1;
                return;
            }
            idx = (idx + 1) & mask;
        }
        unreachable;
    }
};

const EventKind = enum(u8) { put, link, unwritten };

const Event = struct {
    kind: EventKind,
    a: u32,
    b: u32,
    value: E,
};

const Fixup = struct {
    table: u8,
    field: u8,
    row: u32,
    cell: u32,
};

const Pending = struct {
    field: u8,
    cell: u32,
};

const RowBuffers = struct {
    xor: []Xrow,
    mul: []Xrow,
    set: []Srow,
    deref: []Drow,
    jump: []Jrow,
    keccak: []Krow,
};

/// A segment's machine: its own cells written in place, every other cell in its overlay.
/// Upstream: `Segment`.
pub const Segment = struct {
    program: *const isa.CompiledProgram,
    witness: []const isa.Stream,
    name_streams: []const u32,
    stream_next: [streams_cap]u32,
    bytecode_count: []u32,
    cells: []Cell,
    base_used: u32,
    own_ranges: [2]CellRange,
    next: CellRange,
    par_lo: u32,
    seeds: []const Seed,
    overlay: OverlayMap,
    links: []Link,
    link_stack: []u32,
    linked_own: []u32,
    linked_own_count: u32,
    links_free: u32,
    links_fresh: u32,
    links_live: u32,
    events: []Event,
    events_count: u32,
    fixups: []Fixup,
    fixups_count: u32,
    pending: [row_cells]Pending,
    pending_count: u8,
    nbump: u8,
    rows_buf: RowBuffers,
    rows: [tables_count]u32,
    used: u32,
    counts: u32,
    next_free: u32,
    pc: u32,
    fault: Fault,
    abandoned_flag: bool,
    stopped: bool,
    end_fp: u32,
    steps: u64,
    gpow: *const GPow,
    g_cache: GCache,
    dummy_cell: Cell,

    pub inline fn abandoned(seg: *const Segment) bool {
        return seg.abandoned_flag;
    }

    pub inline fn on_hint_conflict(_: *Segment, _: isa.RHint.Kind) void {}

    pub fn step_limit_max(_: *const Segment) u64 {
        assert(steps_max > 0);
        assert(cells_max > 0);
        return steps_max;
    }

    pub fn fail(seg: *Segment, fault: Fault) Failure {
        assert(seg.base_used >= 2);
        assert(seg.base_used <= seg.cells.len);
        seg.fault = fault;
        seg.abandoned_flag = true;
        return error.Fault;
    }

    inline fn own(seg: *const Segment, cell: u32) bool {
        return seg.own_ranges[0].contains(cell) or seg.own_ranges[1].contains(cell);
    }

    fn seed_of(seg: *const Segment, cell: u32) ?Cell {
        assert(seg.base_used >= 2);
        assert(seg.seeds.len <= low_cell);
        for (seg.seeds) |seed| {
            if (seed.cell == cell) return seed.value;
        }
        return null;
    }

    inline fn slot(seg: *Segment, cell: u32) *Cell {
        if (seg.own(cell)) return &seg.cells[cell];
        return seg.over(cell);
    }

    fn over(seg: *Segment, cell: u32) *Cell {
        assert(!seg.own(cell));
        const is_next = seg.next.contains(cell);
        const foreign = !is_next and cell >= low_cell and cell >= seg.par_lo;
        if (foreign) seg.abandoned_flag = true;
        if (seg.overlay.get(cell)) |entry| return &entry.cell;
        const init_cell: Cell = if (seg.seed_of(cell)) |seed|
            seed
        else if (is_next or foreign or cell >= seg.base_used)
            Cell.unwritten
        else
            cell_clean(seg.cells[cell]);
        const inserted = seg.overlay.get_or_insert(cell, init_cell) orelse {
            seg.abandoned_flag = true;
            return &seg.dummy_cell;
        };
        assert(inserted.cell.link_head() == 0);
        return &inserted.cell;
    }

    fn push_event(seg: *Segment, event: Event) void {
        assert(seg.events.len > 0);
        assert(seg.events_count <= seg.events.len);
        if (seg.events_count >= seg.events.len) {
            seg.abandoned_flag = true;
            return;
        }
        seg.events[seg.events_count] = event;
        seg.events_count += 1;
        assert(seg.events_count <= seg.events.len);
    }

    inline fn observe(seg: *Segment, cell: u32) Cell {
        const is_own = seg.own(cell);
        const c = seg.slot(cell).*;
        const st = c.state_unchecked();
        if (st == .written or (st == .unwritten and is_own)) return c;
        if (st == .linked and (is_own or seg.next.contains(cell))) {
            seg.abandoned_flag = true;
        } else if (!is_own) {
            seg.push_event(.{ .kind = .unwritten, .a = cell, .b = 0, .value = E.zero });
        }
        return c;
    }

    pub inline fn cell_at(seg: *Segment, base: u32, offset: u32) Failure!u32 {
        const result = @as(u64, base) + offset;
        if (result >= cells_max) return seg.fail(.out_of_memory);
        return @intCast(result);
    }

    pub fn run_at(seg: *Segment, span: struct { base: u32, offset: u32, len: u32 }) Failure!u32 {
        const first = @as(u64, span.base) + span.offset;
        if (first + span.len > cells_max) return seg.fail(.out_of_memory);
        assert(first < cells_max or span.len == 0);
        assert(first <= std.math.maxInt(u32));
        return @intCast(first);
    }

    pub inline fn ensure(seg: *Segment, index: u32) Failure!void {
        if (index + 1 > seg.used) seg.used = index + 1;
    }

    pub inline fn written(seg: *Segment, index: u32) bool {
        return seg.observe(index).state_unchecked() == .written;
    }

    pub inline fn get(seg: *Segment, index: u32) E {
        return seg.observe(index).word;
    }

    pub inline fn read(seg: *Segment, index: u32) Failure!Access {
        try seg.ensure(index);
        const c = seg.slot(index).*;
        if (c.state_unchecked() != .written) seg.abandoned_flag = true;
        return .{ .word = c.word, .count = try seg.bump_access_count(index) };
    }

    inline fn store(seg: *Segment, index: u32, value: E) bool {
        const is_own = seg.own(index);
        const c = seg.slot(index);
        const st = c.state_unchecked();
        if (st == .written) {
            if (!c.word.equal(value)) seg.abandoned_flag = true;
            return false;
        }
        c.word = value;
        c.written_set();
        if (!is_own) seg.push_event(.{ .kind = .put, .a = index, .b = 0, .value = value });
        return st == .linked;
    }

    fn spread(seg: *Segment, index: u32, value: E) void {
        @branchHint(.unlikely);
        assert(seg.link_stack.len > 0);
        assert(seg.links.len >= 2);
        seg.link_stack[0] = index;
        var top: u32 = 1;
        while (top > 0) {
            top -= 1;
            const cur = seg.link_stack[top];
            const c = seg.slot(cur);
            var node = c.link_head();
            c.link_head_set(0);
            while (node != 0) {
                const next = seg.links[node].next;
                const other = seg.links[node].cell;
                seg.links[node].next = seg.links_free;
                seg.links_free = node;
                seg.links_live -= 1;
                if (seg.store(other, value)) {
                    if (top >= seg.link_stack.len) {
                        seg.abandoned_flag = true;
                        return;
                    }
                    seg.link_stack[top] = other;
                    top += 1;
                }
                node = next;
            }
        }
        assert(top == 0);
        assert(seg.links_live <= seg.links.len);
    }

    pub inline fn put(seg: *Segment, index: u32, value: E) Failure!void {
        try seg.ensure(index);
        if (seg.store(index, value)) seg.spread(index, value);
    }

    pub inline fn put_counted(seg: *Segment, index: u32, value: E) Failure!u32 {
        try seg.put(index, value);
        return seg.bump_access_count(index);
    }

    pub inline fn bump_access_count(seg: *Segment, index: u32) Failure!u32 {
        try seg.ensure(index);
        const is_own = seg.own(index);
        const c = seg.slot(index);
        const count = c.count;
        c.count = count + 1;
        if (is_own) {
            seg.counts = @max(seg.counts, count + 1);
        } else {
            seg.pending[seg.pending_count] = .{ .field = seg.nbump, .cell = index };
            seg.pending_count += 1;
        }
        seg.nbump += 1;
        return count;
    }

    fn link_half(seg: *Segment, from: u32, to: u32) void {
        assert(seg.links.len >= 2);
        assert(seg.linked_own_count <= seg.linked_own.len);
        seg.ensure(from) catch {};
        const is_own = seg.own(from);
        const c = seg.slot(from);
        if (c.state_unchecked() == .unwritten) c.state_set(.linked);
        const node = if (seg.links_free != 0) blk: {
            const free = seg.links_free;
            seg.links_free = seg.links[free].next;
            break :blk free;
        } else blk: {
            if (seg.links_fresh >= seg.links.len) {
                seg.abandoned_flag = true;
                return;
            }
            const fresh = seg.links_fresh;
            seg.links_fresh += 1;
            break :blk fresh;
        };
        seg.links_live += 1;
        seg.links[node] = .{ .cell = to, .next = 0, .last = node };
        const head = c.link_head();
        if (head == 0) {
            if (is_own) {
                if (seg.linked_own_count >= seg.linked_own.len) {
                    seg.abandoned_flag = true;
                    return;
                }
                seg.linked_own[seg.linked_own_count] = from;
                seg.linked_own_count += 1;
            }
            c.link_head_set(node);
        } else {
            seg.links[seg.links[head].last].next = node;
            seg.links[head].last = node;
        }
        assert(node != 0);
        assert(node < seg.links.len);
    }

    pub inline fn deref_cell(seg: *Segment, a2: u32, a3: u32) Failure!void {
        if (!seg.own(a2) or !seg.own(a3)) {
            seg.push_event(.{ .kind = .link, .a = a2, .b = a3, .value = E.zero });
        }
        const c2 = seg.slot(a2).*;
        const c3 = seg.slot(a3).*;
        if (c2.state_unchecked() == .written) {
            try seg.put(a3, c2.word);
        } else if (c3.state_unchecked() == .written) {
            try seg.put(a2, c3.word);
        } else {
            seg.link_half(a2, a3);
            seg.link_half(a3, a2);
        }
    }

    pub inline fn grow(seg: *Segment, upto: u64) Failure!void {
        if (upto >= seg.gpow.covered) return seg.fail(.{ .limit = .powers });
    }

    pub inline fn note(seg: *Segment, k: u64) Failure!void {
        if (k >= seg.gpow.covered) return seg.fail(.{ .limit = .powers });
    }

    pub fn log(seg: *Segment, x: K) Failure!?u32 {
        assert(seg.gpow.covered > 0);
        const result = try seg.log_below(x, cells_max);
        if (result) |k| assert(k < cells_max);
        return result;
    }

    pub fn log_below(seg: *Segment, x: K, bound: u64) Failure!?u32 {
        assert(bound >= 1);
        if (seg.gpow.lookup(x.word)) |k| return if (k < bound) k else null;
        if (seg.g_cache.get(x.word)) |k| return if (k < bound) k else null;
        const bits = stdx.log2_ceil(bound);
        const found = hints_file.bounded_dlog(seg.gpow, x, bits) orelse return null;
        if (found >= bound) return null;
        const k: u32 = @intCast(found);
        seg.g_cache.put(x.word, k);
        assert(k < bound);
        return k;
    }

    pub inline fn power(seg: *Segment, k: u32) E {
        if (k >= seg.gpow.covered) {
            seg.abandoned_flag = true;
            return E.one;
        }
        return E.from_k(.{ .word = seg.gpow.power(k) });
    }

    pub fn in_k(seg: *Segment, what: What, value: E) Failure!K {
        if (value.c1 != 0 or value.c2 != 0) {
            return seg.fail(.{ .not_in_k = .{ .what = what, .value = value } });
        }
        assert(value.c1 == 0 and value.c2 == 0);
        assert(@backingInt(what) < @typeInfo(What).@"enum".field_names.len);
        return .{ .word = value.c0 };
    }

    pub fn row_push(seg: *Segment, comptime table: isa.Opcode, row: anytype) Failure!void {
        const index = @backingInt(table);
        comptime assert(index < tables_count);
        const slice = @field(seg.rows_buf, @tagName(table));
        const row_idx = seg.rows[index];
        if (row_idx >= slice.len) return seg.fail(.{ .limit = .rows });
        slice[row_idx] = row;
        seg.rows[index] = row_idx + 1;
        const count = seg.pending_count;
        if (seg.fixups_count + count > seg.fixups.len) {
            seg.abandoned_flag = true;
            return error.Fault;
        }
        for (seg.pending[0..count]) |p| {
            seg.fixups[seg.fixups_count] = .{
                .table = index,
                .field = p.field,
                .row = row_idx,
                .cell = p.cell,
            };
            seg.fixups_count += 1;
        }
        seg.pending_count = 0;
        seg.nbump = 0;
        assert(seg.rows[index] <= slice.len);
    }

    fn count_field_ptr(seg: *Segment, table: u8, row: u32, field_idx: u8) *u32 {
        assert(table < tables_count);
        assert(row < seg.rows[table]);
        return switch (@as(isa.Opcode, @fromBackingInt(table))) {
            .xor => switch (field_idx) {
                0 => &seg.rows_buf.xor[row].ra,
                1 => &seg.rows_buf.xor[row].rb,
                2 => &seg.rows_buf.xor[row].rc,
                else => unreachable,
            },
            .mul => switch (field_idx) {
                0 => &seg.rows_buf.mul[row].ra,
                1 => &seg.rows_buf.mul[row].rb,
                2 => &seg.rows_buf.mul[row].rc,
                else => unreachable,
            },
            .set => blk: {
                assert(field_idx == 0);
                break :blk &seg.rows_buf.set[row].r;
            },
            .deref => switch (field_idx) {
                0 => &seg.rows_buf.deref[row].r1,
                1 => &seg.rows_buf.deref[row].r2,
                2 => &seg.rows_buf.deref[row].r3,
                else => unreachable,
            },
            .jump => switch (field_idx) {
                0 => &seg.rows_buf.jump[row].rc,
                1 => &seg.rows_buf.jump[row].rd,
                2 => &seg.rows_buf.jump[row].rf,
                else => unreachable,
            },
            .keccak => &seg.rows_buf.keccak[row].r[field_idx],
        };
    }
};

// ---- Dispatch, merge, and finish ---------------------------------------------------------------

const DispatchInput = struct {
    pred: *const Prediction,
    bounds: []const u32,
    steps_3: u64,
    rows_3: [tables_count]u32,
};

const SegmentShape = struct {
    rows_cap: [tables_count]u32,
    events_cap: u32,
    fixups_cap: u32,
    links_cap: u32,
    prog_len: u32,
    seeds_cap: u32,

    fn init(
        machine: *const Machine,
        input: *const DispatchInput,
        iters: u32,
    ) SegmentShape {
        assert(iters >= min_iterations);
        assert(input.bounds.len >= 3);
        const steps_est = @max(input.steps_3 * iters / 3, 256);
        const storage = machine.storage;
        const max_rows = [tables_count]u64{
            storage.xor.len - machine.rows[0],
            storage.mul.len - machine.rows[1],
            storage.set.len - machine.rows[2],
            storage.deref.len - machine.rows[3],
            storage.jump.len - machine.rows[4],
            storage.keccak.len - machine.rows[5],
        };
        var rows_cap: [tables_count]u32 = undefined;
        for (&rows_cap, input.rows_3, max_rows) |*cap, r3, rem| {
            const est = @as(u64, r3) * iters / 3;
            cap.* = @intCast(@min(rem, @max(est * 2 + 256, 256)));
        }
        return .{
            .rows_cap = rows_cap,
            .events_cap = @intCast(@max(@min(steps_est * 2, events_cap_max), 4096)),
            .fixups_cap = @intCast(@max(@min(steps_est * 3, fixups_cap_max), 8192)),
            .links_cap = @intCast(@max(@min(steps_est / 2 + 1024, links_cap_max), 4096)),
            .prog_len = @intCast(machine.program.prog.len),
            .seeds_cap = @intCast(input.pred.args.len),
        };
    }

    fn bytes(shape: *const SegmentShape) u64 {
        assert(shape.prog_len > 0);
        assert(shape.events_cap >= 4096);
        const al = Arena.alignment_bytes;
        const b = struct {
            fn of(comptime T: type, count: u64) u64 {
                assert(@sizeOf(T) > 0);
                assert(count <= std.math.maxInt(u64) / 64);
                return std.mem.alignForward(u64, count * @sizeOf(T), al);
            }
        }.of;
        const total = b(u32, shape.prog_len) + b(Seed, shape.seeds_cap) +
            b(u32, overlay_slots_cap) + b(Over, overlay_max) +
            b(GCacheEntry, g_cache_cap) + b(Link, @as(u64, shape.links_cap) + 1) +
            b(u32, @as(u64, shape.links_cap) + 1) + b(u32, shape.links_cap) +
            b(Event, shape.events_cap) + b(Fixup, shape.fixups_cap) +
            b(Xrow, shape.rows_cap[0]) + b(Xrow, shape.rows_cap[1]) +
            b(Srow, shape.rows_cap[2]) + b(Drow, shape.rows_cap[3]) +
            b(Jrow, shape.rows_cap[4]) + b(Krow, shape.rows_cap[5]);
        assert(total % al == 0);
        assert(total > 0);
        return total;
    }
};

fn init_row_buffers(arena: *Arena, rows_cap: [tables_count]u32) RowBuffers {
    assert(rows_cap.len == tables_count);
    assert(rows_cap[0] <= steps_max);
    const result: RowBuffers = .{
        .xor = arena.push(Xrow, rows_cap[0]),
        .mul = arena.push(Xrow, rows_cap[1]),
        .set = arena.push(Srow, rows_cap[2]),
        .deref = arena.push(Drow, rows_cap[3]),
        .jump = arena.push(Jrow, rows_cap[4]),
        .keccak = arena.push(Krow, rows_cap[5]),
    };
    assert(result.xor.len == rows_cap[0]);
    return result;
}

fn seed_segment(
    arena: *Arena,
    machine: *const Machine,
    pred: *const Prediction,
    a: u32,
    index: u32,
) []const Seed {
    const start_s = pred.start(a);
    assert(a >= first_parallel);
    assert(pred.args.len <= pred.stride);
    const seeds_buf = arena.push(Seed, pred.args.len);
    var seeds_count: u32 = 0;
    for (pred.args) |*arg| {
        const cell = start_s.fp + arg.offset;
        const val = Prediction.arg_cell(arg, a);
        if (cell >= low_cell) {
            if (index != 0) machine.cells[cell] = val;
        } else {
            seeds_buf[seeds_count] = .{ .cell = cell, .value = val };
            seeds_count += 1;
        }
    }
    assert(seeds_count <= seeds_buf.len);
    return seeds_buf[0..seeds_count];
}

fn init_segment(
    target: *Segment,
    arena: *Arena,
    machine: *const Machine,
    input: struct {
        pred: *const Prediction,
        shape: *const SegmentShape,
        a: u32,
        b: u32,
        index: u32,
        par_lo: u32,
    },
) void {
    const pred = input.pred;
    const shape = input.shape;
    const start_s = pred.start(input.a);
    const end_s = pred.start(input.b);
    const seeds = seed_segment(arena, machine, pred, input.a, input.index);
    const bc = arena.push(u32, shape.prog_len);
    target.* = .{
        .program = machine.program,
        .witness = machine.witness,
        .name_streams = machine.name_streams,
        .stream_next = start_s.cursors,
        .bytecode_count = bc,
        .cells = machine.cells,
        .base_used = machine.used,
        .own_ranges = pred.own(input.a, input.b),
        .next = .{ .start = @max(end_s.fp, low_cell), .end = end_s.fp + pred.stride },
        .par_lo = input.par_lo,
        .seeds = seeds,
        .overlay = OverlayMap.alloc(arena),
        .links = arena.push(Link, @as(u64, shape.links_cap) + 1),
        .link_stack = arena.push(u32, @as(u64, shape.links_cap) + 1),
        .linked_own = arena.push(u32, shape.links_cap),
        .linked_own_count = 0,
        .links_free = 0,
        .links_fresh = 1,
        .links_live = 0,
        .events = arena.push(Event, shape.events_cap),
        .events_count = 0,
        .fixups = arena.push(Fixup, shape.fixups_cap),
        .fixups_count = 0,
        .pending = undefined,
        .pending_count = 0,
        .nbump = 0,
        .rows_buf = init_row_buffers(arena, shape.rows_cap),
        .rows = @splat(0),
        .used = machine.used,
        .counts = 0,
        .next_free = start_s.next_free,
        .pc = pred.pc,
        .fault = .step_limit,
        .abandoned_flag = false,
        .stopped = false,
        .end_fp = start_s.fp,
        .steps = 0,
        .gpow = machine.gpow,
        .g_cache = GCache.alloc(arena, g_cache_cap),
        .dummy_cell = Cell.unwritten,
    };
    assert(target.links.len == @as(u64, shape.links_cap) + 1);
    assert(target.seeds.len <= shape.seeds_cap);
    assert(target.base_used >= 2);
}

fn dispatch(
    machine: *Machine,
    pool: *Pool,
    arena: *Arena,
    state: *RunState,
    input: DispatchInput,
) bool {
    const seg_count: u32 = @intCast(input.bounds.len - 1);
    assert(seg_count >= 2 and seg_count <= Pool.workers_max);
    assert(machine.used <= machine.cleared);
    const mark = arena.mark();
    defer arena.release(mark);
    var shapes: [Pool.workers_max]SegmentShape = undefined;
    var total_bytes: u64 = std.mem.alignForward(
        u64,
        @as(u64, seg_count) * @sizeOf(Segment),
        Arena.alignment_bytes,
    );
    for (0..seg_count) |c| {
        shapes[c] = SegmentShape.init(machine, &input, input.bounds[c + 1] - input.bounds[c]);
        total_bytes += shapes[c].bytes();
    }
    const expected_steps = input.steps_3 *
        (input.bounds[seg_count] - input.bounds[0]) / 3;
    if (total_bytes > arena.available() or total_bytes > expected_steps * 320) return false;
    const all_own = input.pred.own(input.bounds[0], input.bounds[seg_count]);
    var par_lo: u32 = std.math.maxInt(u32);
    for (all_own) |r| {
        if (r.start < r.end) par_lo = @min(par_lo, r.start);
    }
    const segs = arena.push(Segment, seg_count);
    for (0..seg_count) |c| {
        init_segment(&segs[c], arena, machine, .{
            .pred = input.pred,
            .shape = &shapes[c],
            .a = input.bounds[c],
            .b = input.bounds[c + 1],
            .index = @intCast(c),
            .par_lo = par_lo,
        });
    }
    const run_job: RunSegmentsJob = .{
        .segs = segs,
        .pred = input.pred,
        .bounds = input.bounds,
    };
    pool.for_each_range(seg_count, &run_job, RunSegmentsJob.run);
    for (segs, 0..) |*seg, c| {
        const last = c + 1 == seg_count;
        if (!merge(machine, state, seg, input.pred, .{
            .b = input.bounds[c + 1],
            .last = last,
        })) return false;
    }
    assert(state.pc == input.pred.pc);
    return finish_segments(machine, pool, segs);
}

const RunSegmentsJob = struct {
    segs: []Segment,
    pred: *const Prediction,
    bounds: []const u32,

    fn run(job: *const RunSegmentsJob, worker: u32, range: Pool.Range) void {
        assert(worker < Pool.workers_max);
        assert(range.end <= job.segs.len);
        assert(job.bounds.len == job.segs.len + 1);
        for (range.start..range.end) |c| {
            const seg = &job.segs[c];
            @memset(seg.bytecode_count, 0);
            seg.overlay.reset();
            seg.g_cache.reset();
            var seg_state: RunState = .{ .pc = seg.pc, .fp = seg.end_fp, .steps = 0 };
            const stop = job.pred.stop(job.bounds[c + 1]);
            const stopped = execute_file.walk(seg, &seg_state, stop, &.{}) catch {
                seg.abandoned_flag = true;
                continue;
            };
            seg.stopped = stopped;
            seg.pc = seg_state.pc;
            seg.end_fp = seg_state.fp;
            seg.steps = seg_state.steps;
        }
    }
};

/// Merge one segment into `machine` in serial order, or return `false` if any check fails.
/// Upstream: `merge`.
fn merge(
    machine: *Machine,
    state: *RunState,
    seg: *Segment,
    pred: *const Prediction,
    info: struct { b: u32, last: bool },
) bool {
    assert(info.b > first_parallel);
    assert(machine.used <= machine.cleared);
    if (seg.abandoned_flag or !seg.stopped) return false;
    const end = pred.start(info.b);
    if (state.steps + seg.steps > machine.storage.limits.steps) return false;
    const seg_end: Start = .{
        .fp = seg.end_fp,
        .next_free = seg.next_free,
        .streams_count = end.streams_count,
        .cursors = seg.stream_next,
    };
    if (seg.pc != pred.pc or !seg_end.equal(&end)) return false;
    for (seg.seeds) |seed| {
        if (!cell_eq(machine.cell_read(seed.cell), seed.value)) return false;
    }
    const held: CellRange = if (info.last) .{ .start = 0, .end = 0 } else seg.next;
    if (!info.last and !check_next_frame(seg, pred, info.b, held)) return false;
    for (seg.overlay.overs[0..seg.overlay.used]) |*o| {
        if (held.contains(o.key)) continue;
        const cur = machine.cell_read(o.key).count;
        if (cur < o.init) return false;
        o.delta = cur - o.init;
    }
    if (seg.used > machine.used) {
        machine.ensure(seg.used - 1) catch return false;
    }
    if (!transfer_own_links(machine, seg)) return false;
    if (!replay_events(machine, seg, held)) return false;
    for (seg.overlay.overs[0..seg.overlay.used]) |*o| {
        if (held.contains(o.key)) continue;
        if (o.cell.count != o.init) {
            const dst = machine.at(o.key) catch return false;
            dst.count = o.cell.count + o.delta;
            machine.counts = @max(machine.counts, dst.count);
        }
    }
    machine.counts = @max(machine.counts, seg.counts);
    state.steps += seg.steps;
    state.fp = end.fp;
    state.pc = pred.pc;
    machine.next_free = end.next_free;
    @memcpy(machine.stream_next[0..end.streams_count], end.cursors[0..end.streams_count]);
    assert(state.fp == end.fp);
    assert(machine.next_free == end.next_free);
    return true;
}

fn check_next_frame(seg: *Segment, pred: *const Prediction, b: u32, held: CellRange) bool {
    const end_fp = pred.start(b).fp;
    assert(held.start <= held.end);
    assert(pred.stride > 0);
    var c = held.start;
    while (c < held.end) : (c += 1) {
        const got = if (seg.overlay.get(c)) |o| o.cell else Cell.unwritten;
        var want = Cell.unwritten;
        for (pred.args) |*arg| {
            if (end_fp + arg.offset == c) {
                want = Prediction.arg_cell(arg, b);
                break;
            }
        }
        if (!cell_eq(got, want)) return false;
    }
    return true;
}

fn transfer_own_links(machine: *Machine, seg: *Segment) bool {
    assert(seg.linked_own_count <= seg.linked_own.len);
    for (seg.linked_own[0..seg.linked_own_count]) |cell| {
        var node = machine.cells[cell].link_head();
        if (node == 0) continue;
        machine.cells[cell].link_head_set(0);
        while (node != 0) {
            const next = seg.links[node].next;
            machine.link_half(cell, seg.links[node].cell) catch return false;
            node = next;
        }
    }
    assert(machine.links_live <= machine.storage.limits.links);
    return true;
}

fn replay_events(machine: *Machine, seg: *const Segment, held: CellRange) bool {
    assert(seg.events_count <= seg.events.len);
    for (seg.events[0..seg.events_count]) |event| {
        switch (event.kind) {
            .put => {
                if (!held.contains(event.a)) {
                    machine.put(event.a, event.value) catch return false;
                }
            },
            .link => {
                const s2 = held.contains(event.a);
                const s3 = held.contains(event.b);
                if (!s2 and !s3) {
                    machine.deref_cell(event.a, event.b) catch return false;
                } else if (s2 and s3) {
                    return false;
                } else {
                    if (!machine.written(event.a) or !machine.written(event.b)) return false;
                    if (!machine.get(event.a).equal(machine.get(event.b))) return false;
                }
            },
            .unwritten => {
                if (!held.contains(event.a) and machine.written(event.a)) return false;
            },
        }
    }
    assert(machine.used <= machine.cleared);
    return true;
}

/// Apply overlay count fixups, prefix-sum bytecode counts, and copy segment rows into storage.
/// Upstream: `finish`.
fn finish_segments(machine: *Machine, pool: *Pool, segs: []Segment) bool {
    const storage = machine.storage;
    const capacities = [tables_count]u64{
        storage.xor.len,   storage.mul.len,  storage.set.len,
        storage.deref.len, storage.jump.len, storage.keccak.len,
    };
    var offsets: [Pool.workers_max][tables_count]u32 = undefined;
    var totals = machine.rows;
    for (segs, 0..) |*seg, c| {
        offsets[c] = totals;
        for (&totals, seg.rows, capacities) |*total, count, cap| {
            if (@as(u64, total.*) + count > cap) return false;
            total.* += count;
        }
    }
    const fixup_job: FixupJob = .{ .segs = segs };
    pool.for_each_range(segs.len, &fixup_job, FixupJob.run);
    const prog_len = machine.program.prog.len;
    const bc_job: BytecodePrefixJob = .{
        .total = machine.bytecode_count[0..prog_len],
        .segs = segs,
    };
    pool.for_each_range(stdx.div_ceil(prog_len, bytecode_chunk), &bc_job, BytecodePrefixJob.run);
    const copy_job: CopyRowsJob = .{
        .storage = storage,
        .segs = segs,
        .offsets = offsets[0..segs.len],
    };
    pool.for_each_range(segs.len, &copy_job, CopyRowsJob.run);
    machine.rows = totals;
    assert(machine.rows[0] <= storage.xor.len);
    assert(segs.len >= 2);
    return true;
}

const FixupJob = struct {
    segs: []Segment,

    fn run(job: *const FixupJob, worker: u32, range: Pool.Range) void {
        assert(worker < Pool.workers_max);
        assert(range.end <= job.segs.len);
        for (range.start..range.end) |c| {
            const seg = &job.segs[c];
            assert(seg.fixups_count <= seg.fixups.len);
            for (seg.fixups[0..seg.fixups_count]) |f| {
                const delta = seg.overlay.get(f.cell).?.delta;
                seg.count_field_ptr(f.table, f.row, f.field).* += delta;
            }
        }
    }
};

const BytecodePrefixJob = struct {
    total: []u32,
    segs: []Segment,

    fn run(job: *const BytecodePrefixJob, worker: u32, range: Pool.Range) void {
        assert(worker < Pool.workers_max);
        assert(range.start <= range.end);
        assert(job.segs.len >= 2);
        for (range.start..range.end) |chunk| {
            const start = chunk * bytecode_chunk;
            const end = @min(start + bytecode_chunk, job.total.len);
            for (start..end) |pc| {
                var running = job.total[pc];
                for (job.segs) |*seg| {
                    const count = seg.bytecode_count[pc];
                    seg.bytecode_count[pc] = running;
                    running += count;
                }
                job.total[pc] = running;
            }
        }
    }
};

const CopyRowsJob = struct {
    storage: *execute_file.Storage,
    segs: []const Segment,
    offsets: []const [tables_count]u32,

    fn run(job: *const CopyRowsJob, worker: u32, range: Pool.Range) void {
        assert(worker < Pool.workers_max);
        assert(range.end <= job.segs.len);
        assert(job.offsets.len == job.segs.len);
        for (range.start..range.end) |c| {
            const seg = &job.segs[c];
            const bc = seg.bytecode_count;
            const o = job.offsets[c];
            copy_table(Xrow, job.storage.xor, seg.rows_buf.xor[0..seg.rows[0]], o[0], bc);
            copy_table(Xrow, job.storage.mul, seg.rows_buf.mul[0..seg.rows[1]], o[1], bc);
            copy_table(Srow, job.storage.set, seg.rows_buf.set[0..seg.rows[2]], o[2], bc);
            copy_table(Drow, job.storage.deref, seg.rows_buf.deref[0..seg.rows[3]], o[3], bc);
            copy_table(Jrow, job.storage.jump, seg.rows_buf.jump[0..seg.rows[4]], o[4], bc);
            copy_table(Krow, job.storage.keccak, seg.rows_buf.keccak[0..seg.rows[5]], o[5], bc);
        }
    }
};

fn copy_table(
    comptime Row: type,
    dst: []Row,
    src: []const Row,
    offset: u32,
    bc_offsets: []const u32,
) void {
    assert(offset + src.len <= dst.len);
    assert(bc_offsets.len > 0);
    const out = dst[offset..][0..src.len];
    for (out, src) |*target, row| {
        var adjusted = row;
        adjusted.bytecode_read += bc_offsets[row.pc];
        target.* = adjusted;
    }
}
