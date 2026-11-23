//! The public structure of a run, which the verifier rebuilds from the program and the announced
//! sizes: the bus blocks, the stack's placements over the verifier's column numbering, the
//! tables' heights, and the prover's witness (`build`).
//!
//! Upstream: `crates/stable_prover/lean_vm_core/src/cpu/layout.rs`. A table's bus blocks flush
//! the verifier's tuples (`tables` of `src/verifier/layout.zig`), which are upstream's flushes
//! over the table's monomials, so they are not written twice.

const std = @import("std");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const field = @import("../field.zig");
const primitives_field = @import("../primitives/field.zig");
const verifier_layout = @import("../verifier/layout.zig");
const isa = @import("../isa/isa.zig");
const Pool = @import("../parallel/pool.zig");
const Arena = @import("../memory/arena.zig");
const execute_file = @import("execute.zig");
const tables = @import("tables.zig");
const vm_keccak = @import("keccak.zig");
const witness = @import("witness.zig");
const assert = stdx.assert;
const K = field.K;
const Execution = execute_file.Execution;
const CompiledProgram = isa.CompiledProgram;
const Placement = witness.Placement;
const StackShape = witness.StackShape;

pub const tables_count = verifier_layout.tables_count;
/// The Keccak reduction's committed states `q_keccak`, `2^(slot_log + tau)` words for `2^tau`
/// steps: the one copy of the `KECCAK` input lanes, whose columns are virtual. Upstream: `QKECCAK`.
pub const qkeccak = verifier_layout.qkeccak;
/// Every column, the shared ones then each table's. Upstream: `N_COLUMNS`.
pub const columns_count = verifier_layout.columns_count;
const global_column_bases = verifier_layout.global_column_bases;
const table_widths = verifier_layout.table_widths;
const op_keccak = verifier_layout.op_keccak;
const state_lanes = vm_keccak.state_lanes;

/// A `KECCAK` column that `q_keccak` carries. Both kinds are virtual, with no placement of their
/// own. Upstream: `KeccakLane`.
pub const KeccakLane = union(enum) {
    /// A column whose words are `q_keccak`'s slot: an input lane (slot = lane), or one of the
    /// columns riding the spare slots.
    slot: u32,
    /// Output lane `l`, whose claim is the Keccak reduction's claim on the permutation's output.
    output: u32,
};

/// What `q_keccak` holds for the global column `column`, if it holds anything. Upstream:
/// `keccak_value`.
pub fn keccak_value(column: u32) ?KeccakLane {
    assert(column < columns_count);
    if (verifier_layout.qkeccak_slot(column)) |slot| return .{ .slot = slot };
    const outputs = global_column_bases[op_keccak] + tables.keccakt.v_out;
    if (column < outputs) return null;
    const lane = column - outputs;
    if (lane >= state_lanes) return null;
    assert(lane < state_lanes);
    return .{ .output = lane };
}

comptime {
    // `q_keccak`'s slots as the verifier counts them: the committed states', then a spare one
    // per riding column.
    assert(vm_keccak.slots == verifier_layout.qkeccak_slots);
    const slots_whole = verifier_layout.qkeccak_slots + verifier_layout.qkeccak_spare;
    assert(1 << vm_keccak.slot_log == slots_whole);
    assert(columns_count == global_column_bases[tables_count - 1] + table_widths[tables_count - 1]);
}

/// A column's log size as `value(source) + adjustment`: source 0 is the constant 0, source 1 is
/// `log_mem`, and source `2 + t` is table `t`'s log height.
pub const KappaSource = struct { source: u32, adjustment: u32 };

/// The committed columns' kappa sources, for the recursion guest's in-circuit certification of
/// the stacked size. Null marks a virtual column, never committed. Upstream: `col_kappa_sources`.
pub fn col_kappa_sources(log_bytecode: u32) [columns_count]?KappaSource {
    var sources: [columns_count]?KappaSource = @splat(KappaSource{ .source = 0, .adjustment = 0 });
    sources[verifier_layout.memory_0] = .{ .source = 1, .adjustment = 0 };
    sources[verifier_layout.memory_1] = .{ .source = 1, .adjustment = 0 };
    sources[verifier_layout.memory_final_counters] = .{ .source = 1, .adjustment = 0 };
    sources[verifier_layout.bytecode_final_counters] = .{ .source = 0, .adjustment = log_bytecode };
    // `q_keccak` is `2^(slot_log + tau)` words, and the KECCAK table is `2^tau` rows.
    sources[qkeccak] = .{ .source = 2 + op_keccak, .adjustment = vm_keccak.slot_log };
    for (global_column_bases, table_widths, 0..) |base, width, table| {
        const source: KappaSource = .{ .source = @intCast(2 + table), .adjustment = 0 };
        @memset(sources[base..][0..width], source);
    }
    // The columns `q_keccak` carries are virtual: it holds the input lanes and the KECCAK columns
    // riding its spare slots, and the output lanes are the reduction's to prove.
    for (&sources, 0..) |*source, column| {
        if (keccak_value(@intCast(column)) != null) source.* = null;
    }
    assert(sources[qkeccak] != null);
    assert(sources[global_column_bases[op_keccak] + tables.keccakt.v_in] == null);
    return sources;
}

/// The most bus blocks: the three framework blocks of each of the two sides, and the tables'.
pub const blocks_max = 6 + 2 * verifier_layout.push_blocks_count +
    verifier_layout.count_blocks_count;

/// The bus blocks' kappa sources, as `col_kappa_sources` numbers them, in side order (push, pull,
/// count) as the layout builds the blocks. Upstream: `block_kappa_sources`.
pub fn block_kappa_sources(log_bytecode: u32, target: *[blocks_max]KappaSource) void {
    const framework = [3]KappaSource{
        .{ .source = 0, .adjustment = 0 },
        .{ .source = 1, .adjustment = 0 },
        .{ .source = 0, .adjustment = log_bytecode },
    };
    var count: u32 = 0;
    for (0..3) |side| {
        if (side < 2) {
            target[count..][0..3].* = framework;
            count += 3;
        }
        for (&verifier_layout.tables, 0..) |*table, index| {
            const blocks = if (side == 2) table.counts.len else table.push.len;
            const source: KappaSource = .{ .source = @intCast(2 + index), .adjustment = 0 };
            @memset(target[count..][0..blocks], source);
            count += @intCast(blocks);
        }
    }
    assert(count == blocks_max);
    assert(target[0].source == 0);
}

/// Each column's log size at the announced sizes, null for a virtual column. Upstream:
/// `col_kappas`.
fn col_kappas(sizes: struct {
    log_mem: u32,
    log_bytecode: u32,
    taus: [tables_count]u32,
}) [columns_count]?u32 {
    var values: [2 + tables_count]u32 = undefined;
    values[0] = 0;
    values[1] = sizes.log_mem;
    values[2..].* = sizes.taus;
    var kappas: [columns_count]?u32 = undefined;
    for (col_kappa_sources(sizes.log_bytecode), &kappas) |source, *kappa| {
        kappa.* = if (source) |s| values[s.source] + s.adjustment else null;
    }
    assert(kappas[verifier_layout.memory_0].? == sizes.log_mem);
    assert(kappas[qkeccak].? == sizes.taus[op_keccak] + vm_keccak.slot_log);
    return kappas;
}

/// One coordinate of a boundary block's tuple: public, or a single committed column. Upstream:
/// the variants of `Coord` a boundary block takes.
pub const Coordinate = union(enum) {
    /// A domain separator, an opcode, the seed count one. Upstream: `Const`.
    constant: K,
    /// A committed column, by its global index. Upstream: `Col`.
    column: u32,
    /// The index column `g^z`, free through its factored MLE. Upstream: `Index`.
    index,
    /// Column `s` of the stacked bytecode, public. Upstream: `Public`.
    public: u32,
};

/// The tuple of a block no table owns: the boundary state, the memory, the bytecode.
pub const Boundary = struct {
    coordinates: [bus_slots]Coordinate,
    count: u32,

    pub fn slice(boundary: *const Boundary) []const Coordinate {
        assert(boundary.count >= 1);
        assert(boundary.count <= bus_slots);
        return boundary.coordinates[0..boundary.count];
    }
};

/// A table's flush: the table, and the tuple it flushes, over its monomials and local columns.
pub const Flush = struct { owner: u32, tuple: verifier_layout.Tuple };

/// A flushing rule: `2^kappa` rows, each a tuple. The first `rows` flush; the rest are a table's
/// padding rows, whose leaves are one. Upstream: `Block`, whose `padding` the prover never reads.
pub const Block = struct {
    kappa: u32,
    rows: u64,
    tuple: union(enum) { boundary: Boundary, flush: Flush },

    /// A boundary block, every row of which flushes. Upstream: `Block::full`.
    fn full(kappa: u32, coordinates: []const Coordinate) Block {
        assert(coordinates.len <= bus_slots);
        assert(kappa < 64);
        var boundary: Boundary = .{ .coordinates = undefined, .count = @intCast(coordinates.len) };
        @memcpy(boundary.coordinates[0..coordinates.len], coordinates);
        return .{ .kappa = kappa, .rows = @as(u64, 1) << @intCast(kappa), .tuple = .{
            .boundary = boundary,
        } };
    }
};

const bus_slots = constants.bus_slots;
/// The blocks no table owns, which lead the push and the pull side.
pub const boundary_blocks_count = 3;
/// The blocks of the push side, which the pull side has as many of.
pub const side_blocks_count = boundary_blocks_count + verifier_layout.push_blocks_count;
pub const count_blocks_count = verifier_layout.count_blocks_count;

comptime {
    // `block_kappa_sources` counts the blocks the layout builds.
    assert(blocks_max == 2 * side_blocks_count + count_blocks_count);
}

/// The public structure: everything the verifier reconstructs from the program and the announced
/// sizes, with no witness values. Upstream: `Layout`.
pub const Layout = struct {
    push: [side_blocks_count]Block,
    pull: [side_blocks_count]Block,
    /// The count channel: the read-count columns, whose product must be nonzero.
    count: [count_blocks_count]Block,
    /// Per-column placement in the stacked witness, from the columns' log sizes alone.
    placements: [columns_count]Placement,
    /// The stacked witness's shape: its announced `2^mu` size, and the lane blocks of it the
    /// prover commits.
    shape: StackShape,
    taus: [tables_count]u32,
    /// Rows per table the program executed, at most `2^taus[t]`: the rest are padding rows.
    rows: [tables_count]u64,

    /// Words of the committed columns, before the stack's pad to a power of two. Upstream:
    /// `committed_size`.
    pub fn committed_size(layout: *const Layout) u64 {
        var total: u64 = 0;
        for (&layout.placements) |*placement| {
            if (!placement.is_virtual()) total += @as(u64, 1) << @intCast(placement.n_vars);
        }
        assert(total <= layout.shape.committed_len());
        assert(total > 0);
        return total;
    }
};

/// The public `Layout` of a run of a `2^log_bytecode`-instruction program with `2^log_mem` cells
/// of memory and `rows` rows in each table. Upstream: `layout_of`.
pub fn layout_of(target: *Layout, sizes: struct {
    log_bytecode: u32,
    log_mem: u32,
    rows: [tables_count]u64,
}) void {
    target.taus = table_logs(sizes.rows);
    target.rows = sizes.rows;
    const kappas = col_kappas(.{
        .log_mem = sizes.log_mem,
        .log_bytecode = sizes.log_bytecode,
        .taus = target.taus,
    });
    target.shape = witness.placements_of(&kappas, &target.placements);
    boundary_blocks(target, .{ .log_bytecode = sizes.log_bytecode, .log_mem = sizes.log_mem });
    table_blocks(target);
    assert(!target.placements[qkeccak].is_virtual());
    assert(target.shape.mu >= target.placements[qkeccak].n_vars);
}

/// The blocks no table owns, the same on both sides but for the count each array is seeded and
/// finalized at. The run starts at `(pc, fp) = (g^0, g^0)` and ends at the bytecode's last
/// instruction, `fp` back at `g^0`; a memory cell is seeded with its two limbs at count one; the
/// bytecode's tuples are its public columns, every one of them flushed, so a padding instruction
/// cancels at count one.
fn boundary_blocks(target: *Layout, sizes: struct { log_bytecode: u32, log_mem: u32 }) void {
    const one = K.one;
    const final_pc = (@as(u64, 1) << @intCast(sizes.log_bytecode)) - 1;
    const state: K = .{ .word = verifier_layout.sep_state.c0 };
    const memory: K = .{ .word = verifier_layout.sep_mem.c0 };
    const bytecode: K = .{ .word = verifier_layout.sep_bytecode.c0 };
    target.push[0] = .full(0, &.{
        .{ .constant = state },
        .{ .constant = one },
        .{ .constant = one },
    });
    target.pull[0] = .full(0, &.{
        .{ .constant = state },
        .{ .constant = primitives_field.g_pow(final_pc) },
        .{ .constant = one },
    });
    // A cell's two limbs, seeded at count one and finalized at its final count.
    var cells: [5]Coordinate = .{
        .{ .constant = memory },
        .index,
        .{ .constant = one },
        .{ .column = verifier_layout.memory_0 },
        .{ .column = verifier_layout.memory_1 },
    };
    target.push[1] = .full(sizes.log_mem, &cells);
    cells[2] = .{ .column = verifier_layout.memory_final_counters };
    target.pull[1] = .full(sizes.log_mem, &cells);
    // Each later slot is the stacked bytecode's column of that slot.
    var coordinates: [bus_slots]Coordinate = undefined;
    coordinates[0..3].* = .{ .{ .constant = bytecode }, .index, .{ .constant = one } };
    for (coordinates[3..], 3..) |*coordinate, slot| coordinate.* = .{ .public = @intCast(slot) };
    target.push[2] = .full(sizes.log_bytecode, &coordinates);
    coordinates[2] = .{ .column = verifier_layout.bytecode_final_counters };
    target.pull[2] = .full(sizes.log_bytecode, &coordinates);
    assert(target.push[2].tuple.boundary.count == bus_slots);
    assert(target.pull[1].kappa == sizes.log_mem);
}

/// Each table's flushes, a block of the table's height on each side, then its read counts, a
/// block each on the count side.
fn table_blocks(target: *Layout) void {
    var side: u32 = boundary_blocks_count;
    var count: u32 = 0;
    for (&verifier_layout.tables, target.taus, target.rows, 0..) |*table, tau, rows, owner| {
        for (table.push, table.pull) |push, pull| {
            const block: Block = .{ .kappa = tau, .rows = rows, .tuple = .{ .flush = .{
                .owner = @intCast(owner),
                .tuple = push,
            } } };
            target.push[side] = block;
            target.pull[side] = block;
            target.pull[side].tuple.flush.tuple = pull;
            side += 1;
        }
        for (table.counts) |tuple| {
            target.count[count] = .{ .kappa = tau, .rows = rows, .tuple = .{ .flush = .{
                .owner = @intCast(owner),
                .tuple = tuple,
            } } };
            count += 1;
        }
    }
    assert(side == side_blocks_count);
    assert(count == count_blocks_count);
}

/// Every table's log height: the least that holds its rows, at least its floor. Upstream:
/// `table_logs`.
pub fn table_logs(rows: [tables_count]u64) [tables_count]u32 {
    var taus: [tables_count]u32 = undefined;
    for (&taus, rows, verifier_layout.table_log_floors) |*tau, count, floor| {
        tau.* = @max(stdx.log2_ceil(count), floor);
    }
    // The KECCAK table is the Keccak reduction's batch.
    assert(taus[op_keccak] == vm_keccak.n_steps_log(rows[op_keccak]));
    assert(taus[0] >= verifier_layout.table_log_floors[0]);
    return taus;
}

/// The prover's witness: the stack `q`, which holds every committed column at its placed offset,
/// and the `KECCAK` output lanes, which the bus reads but nothing commits. Upstream: `Witness`.
pub const Witness = struct {
    q: []K,
    /// The output lanes, lane `l` at `l * 2^tau`, `tau` the KECCAK table's log height.
    virt: []K,
    layout: *const Layout,
    /// What the Keccak reduction needs beside `q`, which holds the states it rebuilds its
    /// witness from.
    keccak_reduction: vm_keccak.Reduction,

    /// One read-only view per column, in global column order: the window into the stack for a
    /// committed column or a column `q_keccak` carries, the lane's buffer for an output lane.
    /// Upstream: `columns`.
    pub fn columns(witness_built: *const Witness, target: *[columns_count][]const K) void {
        const layout = witness_built.layout;
        const steps = @as(u64, 1) << @intCast(layout.taus[op_keccak]);
        const states = layout.placements[qkeccak].offset;
        for (&layout.placements, target, 0..) |*placement, *column, index| {
            column.* = if (keccak_value(@intCast(index))) |lane| switch (lane) {
                .slot => |slot| view(witness_built.q, states + slot * steps, steps),
                .output => |l| view(witness_built.virt, l * steps, steps),
            } else if (placement.is_virtual())
                &.{}
            else
                view(witness_built.q, placement.offset, @as(u64, 1) << @intCast(placement.n_vars));
        }
        assert(witness_built.virt.len == state_lanes * steps);
        assert(target[qkeccak].len == steps << vm_keccak.slot_log);
    }
};

fn view(words: []const K, start: u64, count: u64) []const K {
    assert(start + count <= words.len);
    assert(count > 0);
    return words[@intCast(start)..][0..@intCast(count)];
}

/// What `build` takes. The caller pushes the outputs, `q` and `virt`, on the arena first.
pub const BuildOptions = struct {
    program: *const CompiledProgram,
    execution: *const Execution,
    layout: *const Layout,
    pool: *Pool,
    arena: *Arena,
    /// `layout.shape.committed_len()` words.
    q: []K,
    /// `state_lanes * 2^tau` words, `tau` the KECCAK table's log height.
    virt: []K,
};

/// The witness of a run: every committed column written straight into its window of the stack,
/// at the heights the layout fixes. Upstream: `build`.
pub fn build(target: *Witness, options: *const BuildOptions) void {
    const layout = options.layout;
    const execution = options.execution;
    assert(options.q.len == layout.shape.committed_len());
    const steps = @as(u64, 1) << @intCast(layout.taus[op_keccak]);
    assert(options.virt.len == state_lanes * steps);
    const arena = options.arena;
    const mark = arena.mark();
    defer arena.release(mark);
    // Every pc, frame base, operand and access count a fill writes is a g-power below this.
    const powers_count = @max(execution.mem_used, options.program.prog.len, execution.trace.counts);
    const gpow = arena.push(K, powers_count);
    primitives_field.g_powers(options.pool, gpow);

    var windows: [columns_count][]K = undefined;
    witness.split_stack(options.q, &layout.placements, &windows);
    // The padding past the placed columns. Every placed word is written below.
    @memset(options.q[@intCast(layout.committed_size())..], K.zero);
    const keccak_windows = keccak_windows_split(&windows, options.virt, steps);
    const context: tables.FillContext = .{
        .trace = &execution.trace,
        .memory = &execution.mem,
        .gpow = gpow,
        .prog = options.program.prog,
    };
    inline for (0..tables_count) |table| {
        const opcode: isa.Opcode = @fromBackingInt(@intCast(table));
        const base = global_column_bases[table];
        const width = table_widths[table];
        const own = if (opcode == .keccak) &keccak_windows else windows[base..][0..width];
        tables.fill(opcode, .{
            .context = &context,
            .windows = own,
            .height = @as(u64, 1) << @intCast(layout.taus[table]),
            .pool = options.pool,
        });
    }
    fill_shared(&windows, execution, gpow, options.pool);
    target.* = .{
        .q = options.q,
        .virt = options.virt,
        .layout = layout,
        .keccak_reduction = .{
            .log_steps = layout.taus[op_keccak],
            .steps = layout.rows[op_keccak],
        },
    };
    assert(target.keccak_reduction.steps <= steps);
}

/// The windows of the KECCAK table's fill: its columns, each output lane the lane's buffer, each
/// input lane its slot of `q_keccak`, then the slots of the state after `depth` rounds. The
/// columns riding the spare slots get their slots.
fn keccak_windows_split(
    windows: *[columns_count][]K,
    virt: []K,
    steps: u64,
) [table_widths[op_keccak] + state_lanes][]K {
    const base = global_column_bases[op_keccak];
    const q_keccak = windows[qkeccak];
    assert(q_keccak.len == steps << vm_keccak.slot_log);
    const slot = struct {
        fn slot(words: []K, index: u64, count: u64) []K {
            assert(count > 0);
            assert((index + 1) * count <= words.len);
            return words[@intCast(index * count)..][0..@intCast(count)];
        }
    }.slot;
    for (0..verifier_layout.qkeccak_spare) |k| {
        const window = slot(q_keccak, vm_keccak.slots + k, steps);
        windows[base + verifier_layout.spare_local(@intCast(k))] = window;
    }
    var result: [table_widths[op_keccak] + state_lanes][]K = undefined;
    @memcpy(result[0..table_widths[op_keccak]], windows[base..][0..table_widths[op_keccak]]);
    for (0..state_lanes) |lane| {
        result[tables.keccakt.v_in + lane] = slot(q_keccak, lane, steps);
        result[tables.keccakt.v_out + lane] = slot(virt, lane, steps);
        result[table_widths[op_keccak] + lane] = slot(q_keccak, state_lanes + lane, steps);
    }
    for (result) |window| assert(window.len == steps);
    return result;
}

/// The shared columns, from one pass over the image: each cell's two limbs and final count
/// `g^count`, then each pc's final count.
fn fill_shared(
    windows: *const [columns_count][]K,
    execution: *const Execution,
    gpow: []const K,
    pool: *Pool,
) void {
    comptime assert(verifier_layout.global_columns_count == 5);
    const Job = struct {
        low: []K,
        high: []K,
        count: []K,
        memory: *const execute_file.Memory,
        gpow: []const K,

        fn run(job: *const @This(), worker: u32, range: Pool.Range) void {
            assert(worker < Pool.workers_max);
            assert(range.end <= job.low.len);
            for (range.start..range.end) |index| {
                const cell = job.memory.cell(index);
                job.low[index] = .{ .word = cell.word.c0 };
                job.high[index] = .{ .word = cell.word.c1 };
                job.count[index] = job.gpow[cell.count];
            }
        }
    };
    const job: Job = .{
        .low = windows[verifier_layout.memory_0],
        .high = windows[verifier_layout.memory_1],
        .count = windows[verifier_layout.memory_final_counters],
        .memory = &execution.mem,
        .gpow = gpow,
    };
    // A memory column spans the image.
    assert(job.low.len == execution.mem.len());
    assert(job.count.len == execution.mem.len());
    pool.for_each_range(job.low.len, &job, Job.run);
    const counters = windows[verifier_layout.bytecode_final_counters];
    assert(counters.len == execution.trace.bytecode_count.len);
    for (counters, execution.trace.bytecode_count) |*counter, count| counter.* = gpow[count];
}
