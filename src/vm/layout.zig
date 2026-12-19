//! The public structure of a run, which the verifier rebuilds from the program and the announced
//! sizes: the bus blocks, the stack's placements over the verifier's column numbering, the
//! tables' heights, and the prover's witness (`build`).
//!
//! Upstream: `crates/prover/lean_vm_core/src/cpu/layout.rs`. A table's bus blocks flush the
//! verifier's tuples (`tables` of `src/verifier/layout.zig`), which are upstream's flushes over
//! the table's monomials, so they are not written twice.

const std = @import("std");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const primitives_field = @import("../primitives/field.zig");
const verifier_keccak = @import("../verifier/keccak_gkr.zig");
const verifier_layout = @import("../verifier/layout.zig");
const kernels_keccak = @import("../kernels/keccak.zig");
const kernels_ntt = @import("../kernels/pcs_ntt.zig");
const isa = @import("../isa/isa.zig");
const Pool = @import("../parallel/pool.zig");
const Arena = @import("../memory/arena.zig");
const execute_file = @import("execute.zig");
const trace_file = @import("trace.zig");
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
/// The Keccak reduction's committed states `q_keccak`. Upstream: `QKECCAK`.
pub const qkeccak = verifier_layout.qkeccak;
/// Every column, the shared ones then each table's. Upstream: `N_COLUMNS`.
pub const columns_count = verifier_layout.columns_count;
/// Virtual columns the KECCAK table keeps outside `q`: output words then input words.
pub const virtual_columns = verifier_keccak.output_words + verifier_keccak.input_words;
const global_column_bases = verifier_layout.global_column_bases;
const table_widths = verifier_layout.table_widths;
const op_keccak = verifier_layout.op_keccak;
const state_lanes = vm_keccak.state_lanes;

pub const KeccakColumn = verifier_layout.KeccakColumn;
pub const keccak_column = verifier_layout.keccak_column;

comptime {
    assert(vm_keccak.slots == verifier_layout.qkeccak_slots);
    const slots_whole = verifier_layout.qkeccak_slots + verifier_layout.qkeccak_spare;
    assert(1 << vm_keccak.slot_log == slots_whole);
    assert(columns_count == global_column_bases[tables_count - 1] + table_widths[tables_count - 1]);
}

/// A column's log size as `value(source) + adjustment`.
pub const KappaSource = verifier_layout.KappaSource;

/// The committed columns' kappa sources. Upstream: `column_kappa_sources`.
pub const col_kappa_sources = verifier_layout.column_kappa_sources;

/// The most bus blocks: the three framework blocks of each of the two sides, and the tables'.
pub const blocks_max = verifier_layout.total_bus_blocks_count;

/// The bus blocks' kappa sources, in side order (push, pull, count).
pub fn block_kappa_sources(log_bytecode: u32, target: *[blocks_max]KappaSource) void {
    target.* = verifier_layout.block_kappa_sources(log_bytecode);
    assert(target.len == blocks_max);
    assert(target[0].source == 0);
}

/// Each column's log size at the announced sizes, null for a virtual column.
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
        kappa.* = if (source) |s| values[s.source] + s.adj else null;
    }
    assert(kappas[verifier_layout.memory_0].? == sizes.log_mem);
    assert(kappas[qkeccak].? == sizes.taus[op_keccak] + vm_keccak.slot_log);
    return kappas;
}

/// One coordinate of a boundary block's tuple: public, or a single committed column.
pub const Coordinate = union(enum) {
    constant: K,
    column: u32,
    index,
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

/// A flushing rule: `2^kappa` rows, each a tuple.
pub const Block = struct {
    kappa: u32,
    rows: u64,
    tuple: union(enum) { boundary: Boundary, flush: Flush },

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
    assert(blocks_max == 2 * side_blocks_count + count_blocks_count);
}

/// The public structure: everything the verifier reconstructs from the program and the announced
/// sizes, with no witness values. Upstream: `Layout`.
pub const Layout = struct {
    push: [side_blocks_count]Block,
    pull: [side_blocks_count]Block,
    count: [count_blocks_count]Block,
    placements: [columns_count]Placement,
    shape: StackShape,
    taus: [tables_count]u32,
    rows: [tables_count]u64,

    /// Words of the committed columns, before the stack's pad to a power of two.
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

/// The public `Layout` of a run. Upstream: `layout_of`.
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

/// The blocks no table owns: boundary state, memory (three limbs), and bytecode.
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
    var cells: [6]Coordinate = .{
        .{ .constant = memory },
        .index,
        .{ .constant = one },
        .{ .column = verifier_layout.memory_0 },
        .{ .column = verifier_layout.memory_1 },
        .{ .column = verifier_layout.memory_2 },
    };
    target.push[1] = .full(sizes.log_mem, &cells);
    cells[2] = .{ .column = verifier_layout.memory_final_counters };
    target.pull[1] = .full(sizes.log_mem, &cells);
    var coordinates: [bus_slots]Coordinate = undefined;
    coordinates[0..3].* = .{ .{ .constant = bytecode }, .index, .{ .constant = one } };
    for (coordinates[3..], 3..) |*coordinate, slot| coordinate.* = .{ .public = @intCast(slot) };
    target.push[2] = .full(sizes.log_bytecode, &coordinates);
    coordinates[2] = .{ .column = verifier_layout.bytecode_final_counters };
    target.pull[2] = .full(sizes.log_bytecode, &coordinates);
    assert(target.push[2].tuple.boundary.count == bus_slots);
    assert(target.pull[1].kappa == sizes.log_mem);
}

/// Each table's flushes and read counts.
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

/// Every table's log height: the least that holds its rows, at least its floor.
pub fn table_logs(rows: [tables_count]u64) [tables_count]u32 {
    var taus: [tables_count]u32 = undefined;
    for (&taus, rows, verifier_layout.table_log_floors) |*tau, count, floor| {
        tau.* = @max(stdx.log2_ceil(count), floor);
    }
    assert(taus[op_keccak] == vm_keccak.n_steps_log(rows[op_keccak]));
    assert(taus[0] >= verifier_layout.table_log_floors[0]);
    return taus;
}

/// The prover's witness: the stack `q`, and the `KECCAK` output and input word columns.
pub const Witness = struct {
    q: []K,
    /// Output words (`output_words * 2^tau`) followed by input words (`input_words * 2^tau`).
    virt: []K,
    layout: *const Layout,
    keccak_reduction: vm_keccak.Reduction,

    /// One read-only view per column, in global column order. Upstream: `columns`.
    pub fn columns(witness_built: *const Witness, target: *[columns_count][]const K) void {
        const layout = witness_built.layout;
        const steps = @as(u64, 1) << @intCast(layout.taus[op_keccak]);
        const states = layout.placements[qkeccak].offset;
        for (&layout.placements, target, 0..) |*placement, *column, index| {
            column.* = if (keccak_column(@intCast(index))) |kind| switch (kind) {
                .slot => |slot| view(witness_built.q, states + slot * steps, steps),
                .virtual => blk: {
                    const local = @as(u32, @intCast(index)) - global_column_bases[op_keccak];
                    const offset = (local - verifier_layout.keccak_out) * steps;
                    break :blk view(witness_built.virt, offset, steps);
                },
            } else if (placement.is_virtual())
                &.{}
            else
                view(witness_built.q, placement.offset, @as(u64, 1) << @intCast(placement.n_vars));
        }
        assert(witness_built.virt.len == virtual_columns * steps);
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
    /// `virtual_columns * 2^tau` words, `tau` the KECCAK table's log height.
    virt: []K,
};

/// The witness of a run: every committed column written straight into its window of the stack,
/// at the heights the layout fixes. Upstream: `build`.
pub fn build(target: *Witness, options: *const BuildOptions) void {
    const layout = options.layout;
    const execution = options.execution;
    assert(options.q.len == layout.shape.committed_len());
    const steps = @as(u64, 1) << @intCast(layout.taus[op_keccak]);
    assert(options.virt.len == virtual_columns * steps);
    const arena = options.arena;
    const mark = arena.mark();
    defer arena.release(mark);

    const powers_count = @max(execution.mem_used, options.program.prog.len, execution.trace.counts);
    const gpow = arena.push(K, powers_count);
    primitives_field.g_powers(options.pool, gpow);

    var windows: [columns_count][]K = undefined;
    witness.split_stack(options.q, &layout.placements, &windows);
    zero_tail(options.pool, options.q[@intCast(layout.committed_size())..]);

    const q_keccak = windows[qkeccak];
    assert(q_keccak.len == steps << vm_keccak.slot_log);
    const states = q_keccak[0..@intCast(vm_keccak.slots * steps)];
    build_keccak_columns(options.pool, options.program, execution, .{
        .states = states,
        .virt = options.virt,
        .steps = steps,
    });
    assign_keccak_windows(&windows, q_keccak, steps);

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
        tables.fill(opcode, .{
            .context = &context,
            .windows = windows[base..][0..width],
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

/// Zeroes the stack's pad tail in parallel, streaming when large.
fn zero_tail(pool: *Pool, tail: []K) void {
    assert(@sizeOf(K) == @sizeOf(u64));
    if (tail.len < 1 << 14) {
        @memset(tail, K.zero);
        return;
    }
    const chunk_words = 1 << 10;
    const Job = struct {
        words: []u64,
        fn run(job: *const @This(), worker: u32, range: Pool.Range) void {
            assert(worker < Pool.workers_max);
            assert(range.start <= range.end);
            const zeros: [64]u64 align(64) = @splat(0);
            for (range.start..range.end) |b| {
                const start = b * chunk_words;
                const end = @min(start + chunk_words, job.words.len);
                var at = start;
                while (at < end) : (at += 64) {
                    const take = @min(64, end - at);
                    const dst = job.words[@intCast(at)..][0..@intCast(take)];
                    kernels_ntt.stream_copy(dst, zeros[0..@intCast(take)]);
                }
            }
            kernels_ntt.stream_fence();
        }
    };
    const job: Job = .{ .words = @ptrCast(tail) };
    pool.for_each_range(stdx.div_ceil(tail.len, chunk_words), &job, Job.run);
    assert(tail[tail.len - 1].word == 0);
}

const KeccakTargets = struct { states: []K, virt: []K, steps: u64 };

/// Reconstructs each executed `KECCAK` row's input state from memory and computes its committed
/// segment states (`states`: round 0 and round 12), output words (`v_out`), and input words
/// (`v_inw`) in one four-way AVX2 pass, streaming directly into `q_keccak` and `virt`.
fn build_keccak_columns(
    pool: *Pool,
    program: *const CompiledProgram,
    execution: *const Execution,
    targets: KeccakTargets,
) void {
    comptime {
        assert(vm_keccak.depth == 12);
        assert(vm_keccak.segments == 2);
        assert(keccak_run % kernels_keccak.states_at_once == 0);
        assert(vm_keccak.steps_min % keccak_run == 0);
    }
    const steps = targets.steps;
    assert(steps % keccak_run == 0);
    assert(targets.states.len == vm_keccak.slots * steps);
    assert(targets.virt.len == virtual_columns * steps);
    var zero_states: [4]keccak.State = @splat(@splat(0));
    var zero_mid: [4]keccak.State = undefined;
    kernels_keccak.keccak_f_4_split(vm_keccak.depth, &zero_states, &zero_mid);
    const job: KeccakColumnsJob = .{
        .rows = execution.trace.keccak,
        .prog = program.prog,
        .memory = &execution.mem,
        .states = @ptrCast(targets.states),
        .virt = @ptrCast(targets.virt),
        .steps = steps,
        .stream = steps >= 1 << 12,
        .pad_mid = zero_mid[0],
        .pad_out = verifier_keccak.output_words_of(&zero_states[0]),
    };
    pool.for_each_range(steps / keccak_run, &job, KeccakColumnsJob.run);
}

const keccak_run = 32;

const KeccakColumnsJob = struct {
    rows: []const trace_file.Krow,
    prog: []const isa.Op,
    memory: *const execute_file.Memory,
    states: []u64,
    virt: []u64,
    steps: u64,
    stream: bool,
    pad_mid: keccak.State,
    pad_out: [verifier_keccak.output_words]u64,

    fn run(job: *const KeccakColumnsJob, worker: u32, range: Pool.Range) void {
        assert(worker < Pool.workers_max);
        assert(range.end * keccak_run <= job.steps);
        const zero_run: [keccak_run]u64 align(64) = @splat(0);
        for (range.start..range.end) |block| {
            const start = block * keccak_run;
            if (start >= job.rows.len) {
                job.write_padding(start, &zero_run);
            } else {
                job.write_active(start);
            }
        }
        if (job.stream) kernels_ntt.stream_fence();
    }

    fn write_padding(job: *const KeccakColumnsJob, start: u64, zeros: *const [keccak_run]u64) void {
        assert(start + keccak_run <= job.steps);
        assert(start >= job.rows.len);
        const steps = job.steps;
        var run_buf: [keccak_run]u64 align(64) = undefined;
        for (0..state_lanes) |l| {
            job.store(job.states[@intCast(l * steps + start)..][0..keccak_run], zeros);
            run_buf = @splat(job.pad_mid[l]);
            job.store(
                job.states[@intCast((state_lanes + l) * steps + start)..][0..keccak_run],
                &run_buf,
            );
        }
        for (0..verifier_keccak.output_words) |w| {
            run_buf = @splat(job.pad_out[w]);
            job.store(job.virt[@intCast(w * steps + start)..][0..keccak_run], &run_buf);
        }
        for (0..verifier_keccak.input_words) |v| {
            const col = verifier_keccak.output_words + v;
            job.store(job.virt[@intCast(col * steps + start)..][0..keccak_run], zeros);
        }
    }

    fn write_active(job: *const KeccakColumnsJob, start: u64) void {
        const active: u32 = @intCast(@min(keccak_run, job.rows.len - start));
        assert(active > 0 and active <= keccak_run);
        assert(start + keccak_run <= job.steps);
        var in_buf: [state_lanes][keccak_run]u64 align(64) = undefined;
        var mid_buf: [state_lanes][keccak_run]u64 align(64) = undefined;
        var out_buf: [verifier_keccak.output_words][keccak_run]u64 align(64) = undefined;
        var inw_buf: [verifier_keccak.input_words][keccak_run]u64 align(64) = undefined;
        for (0..keccak_run / 4) |g| {
            var four_states: [4]keccak.State = @splat(@splat(0));
            for (0..4) |k| {
                const j = 4 * g + k;
                if (j < active) {
                    const row = &job.rows[@intCast(start + j)];
                    const op = isa.KeccakOp.from_op(&job.prog[row.pc]);
                    four_states[k] = read_keccak_state(job.memory, row, &op);
                    const flag_word = op.flags.word().?;
                    const inw = verifier_keccak.input_words_of(
                        &four_states[k],
                        flag_word,
                        row.placed[1],
                        row.placed[2],
                    );
                    for (inw, 0..) |word, v| inw_buf[v][j] = word;
                } else {
                    for (0..verifier_keccak.input_words) |v| inw_buf[v][j] = 0;
                }
                for (0..state_lanes) |l| in_buf[l][j] = four_states[k][l];
            }
            var four_mid: [4]keccak.State = undefined;
            kernels_keccak.keccak_f_4_split(vm_keccak.depth, &four_states, &four_mid);
            for (0..4) |k| {
                const j = 4 * g + k;
                for (0..state_lanes) |l| mid_buf[l][j] = four_mid[k][l];
                const outw = verifier_keccak.output_words_of(&four_states[k]);
                for (outw, 0..) |word, w| out_buf[w][j] = word;
            }
        }
        const steps = job.steps;
        for (0..state_lanes) |l| {
            job.store(job.states[@intCast(l * steps + start)..][0..keccak_run], &in_buf[l]);
            job.store(
                job.states[@intCast((state_lanes + l) * steps + start)..][0..keccak_run],
                &mid_buf[l],
            );
        }
        for (0..verifier_keccak.output_words) |w| {
            job.store(job.virt[@intCast(w * steps + start)..][0..keccak_run], &out_buf[w]);
        }
        for (0..verifier_keccak.input_words) |v| {
            const col = verifier_keccak.output_words + v;
            job.store(job.virt[@intCast(col * steps + start)..][0..keccak_run], &inw_buf[v]);
        }
    }

    inline fn store(job: *const KeccakColumnsJob, dst: []u64, src: *const [keccak_run]u64) void {
        if (job.stream) kernels_ntt.stream_copy(dst, src) else @memcpy(dst, src);
    }
};

fn read_keccak_state(
    memory: *const execute_file.Memory,
    row: *const trace_file.Krow,
    op: *const isa.KeccakOp,
) keccak.State {
    const read_cells = verifier_layout.keccak_read_cells;
    var reads: [read_cells]isa.Limbs = undefined;
    for (&reads, 0..) |*read_limbs, c| {
        const parts = op.cell_parts(@intCast(c));
        const word = memory.word(@as(u64, row.fp) + parts.offset + parts.step);
        assert(word.c2 == 0);
        read_limbs.* = .{ word.c0, word.c1 };
    }
    const res = isa.keccak.keccak_input(op.flags, &reads);
    assert(res == .ok);
    return res.ok.state;
}

/// Assigns the KECCAK table's spare windows from `q_keccak`. `v_in`, `v_out` and `v_inw` stay
/// empty because `build_keccak_columns` already wrote them.
fn assign_keccak_windows(windows: *[columns_count][]K, q_keccak: []K, steps: u64) void {
    const base = global_column_bases[op_keccak];
    assert(q_keccak.len == steps << vm_keccak.slot_log);
    assert(steps >= vm_keccak.steps_min);
    for (0..verifier_layout.qkeccak_spare) |k| {
        const start = (vm_keccak.slots + k) * steps;
        windows[base + verifier_layout.spare_local(@intCast(k))] =
            q_keccak[@intCast(start)..][0..@intCast(steps)];
    }
}

/// The shared columns: each cell's three limbs and final count, then each pc's final count.
fn fill_shared(
    windows: *const [columns_count][]K,
    execution: *const Execution,
    gpow: []const K,
    pool: *Pool,
) void {
    comptime assert(verifier_layout.global_columns_count == 6);
    const shared_block = 64;
    const Job = struct {
        limb0: []u64,
        limb1: []u64,
        limb2: []u64,
        count: []u64,
        memory: *const execute_file.Memory,
        gpow: []const K,
        stream: bool,

        fn run(job: *const @This(), worker: u32, range: Pool.Range) void {
            assert(worker < Pool.workers_max);
            assert(range.start <= range.end);
            var buf: [4][8]u64 align(64) = undefined;
            for (range.start..range.end) |b| {
                const start = b * shared_block;
                const end = @min(start + shared_block, job.limb0.len);
                var at = start;
                while (at < end) : (at += 8) {
                    const take: usize = @intCast(@min(8, end - at));
                    for (0..take) |j| {
                        const cell = job.memory.cell(at + j);
                        buf[0][j] = cell.word.c0;
                        buf[1][j] = cell.word.c1;
                        buf[2][j] = cell.word.c2;
                        buf[3][j] = job.gpow[cell.count].word;
                    }
                    const dsts = [4][]u64{
                        job.limb0[@intCast(at)..][0..take],
                        job.limb1[@intCast(at)..][0..take],
                        job.limb2[@intCast(at)..][0..take],
                        job.count[@intCast(at)..][0..take],
                    };
                    inline for (0..4) |c| {
                        if (job.stream) {
                            kernels_ntt.stream_copy(dsts[c], buf[c][0..take]);
                        } else {
                            @memcpy(dsts[c], buf[c][0..take]);
                        }
                    }
                }
            }
            if (job.stream) kernels_ntt.stream_fence();
        }
    };
    const cells = execution.mem.len();
    const job: Job = .{
        .limb0 = @ptrCast(windows[verifier_layout.memory_0]),
        .limb1 = @ptrCast(windows[verifier_layout.memory_1]),
        .limb2 = @ptrCast(windows[verifier_layout.memory_2]),
        .count = @ptrCast(windows[verifier_layout.memory_final_counters]),
        .memory = &execution.mem,
        .gpow = gpow,
        .stream = cells >= 1 << 12,
    };
    assert(job.limb0.len == cells);
    assert(job.count.len == cells);
    pool.for_each_range(stdx.div_ceil(cells, shared_block), &job, Job.run);
    const counters = windows[verifier_layout.bytecode_final_counters];
    assert(counters.len == execution.trace.bytecode_count.len);
    for (counters, execution.trace.bytecode_count) |*counter, count| counter.* = gpow[count];
}
