//! The write-once interpreter: run the program, with its hints, to the final memory image and the
//! per-opcode `Trace`.
//!
//! Upstream: `crates/stable_prover/lean_vm_core/src/cpu/execute.rs`. An access advances its cell's
//! count as it reads or writes it, as the experimental tree's `walk` does
//! (`crates/experimental_prover/lean_vm_core/src/cpu/execute.rs`), in the same order as the
//! stable tree's bumps after the step.
//!
//! Upstream grows its memory a page of `2^16` cells at a time, and its rows in vectors. Here the
//! cells, the rows and the hints' state live in a `Storage` the caller sizes from `Limits`, and a
//! run that needs more fails with `Fault.limit`, which is no fault of the program's. The cells
//! past the ones a run touched are cleared a chunk ahead of the run, so storage is reused from one
//! run to the next without a pass over all of it. What upstream computes is computed here in the
//! same order, so the image, the rows and the first fault are upstream's.
//!
//! Upstream's `print` hint writes to stderr, and its `DBG_PROF` profile counts steps per function.
//! Neither changes a run, and neither is here: a `print` hint only checks its cell's address.

const std = @import("std");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const kernels_keccak = @import("../kernels/keccak.zig");
const primitives_field = @import("../primitives/field.zig");
const verifier_layout = @import("../verifier/layout.zig");
const isa = @import("../isa/isa.zig");
const Pool = @import("../parallel/pool.zig");
const Arena = @import("../memory/arena.zig");
const hints_file = @import("hints.zig");
const trace_file = @import("trace.zig");
const vm_keccak = @import("keccak.zig");
const tables = @import("tables.zig");
const segments = @import("segments.zig");
const assert = stdx.assert;
const E = field.E;
const K = field.K;
const Op = isa.Op;
const RHint = isa.RHint;
const BitsDest = isa.BitsDest;
const Stream = isa.Stream;
const CompiledProgram = isa.CompiledProgram;
const GPow = hints_file.GPow;
const Trace = trace_file.Trace;
const Xrow = trace_file.Xrow;
const Srow = trace_file.Srow;
const Drow = trace_file.Drow;
const Jrow = trace_file.Jrow;
const Krow = trace_file.Krow;

pub const cells_max = hints_file.cells_max;
const tables_count = trace_file.tables_count;
const row_cells = trace_file.row_cells;
const state_cells = isa.state_cells;

/// The longest run the interpreter executes, the longest a stack can commit: every step is a row
/// of at least `min_committed_columns` committed columns. Upstream: `MAX_STEPS`.
pub const steps_max: u64 = (1 << constants.stack_log_max) / tables.min_committed_columns;

comptime {
    // A row touches at most a `KECCAK` row's cells, so every access count fits a `u32`.
    assert(row_cells * steps_max < std.math.maxInt(u32));
    assert(cells_max <= 1 << 30);
}

/// A cell's write state. A cell not `written` holds zero; a `DEREF` between two unwritten cells
/// links them, and a write to either reaches the other at once. Upstream: `State`.
pub const CellState = enum(u2) { unwritten = 0, linked = 1, written = 2 };

/// One cell: its word, its access count as an exponent (the column holds `g^count`), and in
/// `meta` its write state (the low two bits) and the first link of the cells a `DEREF` linked it
/// to (above them, an index into the link pool, zero for none). Upstream: `Cell`, whose links are
/// a map beside the cells.
pub const Cell = extern struct {
    word: E,
    count: u32,
    meta: u32,

    pub const unwritten: Cell = .{ .word = E.zero, .count = 0, .meta = 0 };

    pub fn state(cell: *const Cell) CellState {
        const bits: u2 = @truncate(cell.meta);
        assert(bits <= 2);
        const result: CellState = @fromBackingInt(@intCast(bits));
        // An unwritten or a linked cell holds zero.
        assert(result == .written or cell.word.equal(E.zero));
        return result;
    }

    pub fn state_set(cell: *Cell, state_new: CellState) void {
        // No cell goes back to unwritten.
        assert(state_new != .unwritten);
        cell.meta = (cell.meta & ~@as(u32, 3)) | @backingInt(state_new);
        assert(cell.state() == state_new);
    }

    /// The write state, as the step loop reads it on every access: without `state`'s checks,
    /// which the cell's other readers make.
    pub inline fn state_unchecked(cell: *const Cell) CellState {
        return @fromBackingInt(@as(u2, @truncate(cell.meta)));
    }

    /// `state_set(.written)`, as the step loop makes it on every write.
    pub inline fn written_set(cell: *Cell) void {
        cell.meta = (cell.meta & ~@as(u32, 3)) | @backingInt(CellState.written);
    }

    pub fn link_head(cell: *const Cell) u32 {
        const head = cell.meta >> 2;
        assert(head < 1 << 30);
        // Linking a cell takes it out of the unwritten state.
        assert(head == 0 or cell.state() != .unwritten);
        return head;
    }

    pub fn link_head_set(cell: *Cell, head: u32) void {
        assert(head < 1 << 30);
        cell.meta = (cell.meta & 3) | (head << 2);
        assert(cell.link_head() == head);
    }
};

comptime {
    assert(@sizeOf(Cell) == 32);
}

/// The write-once data memory: `len` cells, a power of two. Cells past the ones the run touched
/// are unwritten and never accessed. Upstream: `Memory`.
pub const Memory = struct {
    cells: []const Cell,

    pub fn len(memory: *const Memory) u64 {
        assert(std.math.isPowerOfTwo(memory.cells.len));
        assert(memory.cells.len <= cells_max);
        return memory.cells.len;
    }

    pub fn word(memory: *const Memory, index: u64) E {
        assert(index < memory.cells.len);
        const result = memory.cells[@intCast(index)].word;
        assert(memory.cells[@intCast(index)].state() != .unwritten or result.equal(E.zero));
        return result;
    }

    pub fn cell(memory: *const Memory, index: u64) Cell {
        assert(index < memory.cells.len);
        const result = memory.cells[@intCast(index)];
        assert(result.state() != .unwritten or result.word.equal(E.zero));
        return result;
    }
};

/// What a fault names: upstream's `what`, the role of the word it could not use.
pub const What = enum {
    jump_condition,
    jump_target,
    jump_fp,
    heap_buf_size,
    loop_bound,
    witness_heap_pointer,
    log2_ceil_pointer,
    decompose_pointer,
    bits_exponent_value,
    bits_exponent_pointer,
    windows_pointer,
    digits_exponent_value,
    digits_exponent_start,
    digits_exponent_pointer,
    dispatch_selector,

    /// Upstream's text for it.
    pub fn text(what: What) []const u8 {
        const texts = [_][]const u8{
            "JUMP condition",
            "JUMP target",
            "JUMP fp",
            "HeapBuf size",
            "loop bound",
            "hint_witness heap pointer",
            "log2_ceil pointer",
            "decompose pointer",
            "hint_decompose_bits_exponent value",
            "hint_decompose_bits_exponent pointer",
            "windows pointer",
            "hint_decompose_digits_exponent value",
            "hint_decompose_digits_exponent start",
            "hint_decompose_digits_exponent pointer",
            "dispatch selector",
        };
        comptime assert(texts.len == @typeInfo(What).@"enum".field_names.len);
        assert(@backingInt(what) < texts.len);
        return texts[@backingInt(what)];
    }
};

/// The advice does not fit the program: a witness stream is missing, given twice or exhausted,
/// or an entry has the wrong length.
pub const WitnessFault = struct {
    problem: enum { missing, given_twice, exhausted, length },
    name: []const u8,
    /// `exhausted`: the entry needed, counted from one. `length`: the entry, from zero.
    entry: u64 = 0,
    /// `exhausted`: the entries the stream has. `length`: the values the entry holds.
    has: u64 = 0,
    /// `length`: the destination's cells.
    len: u32 = 0,

    /// Upstream's message, `Fault::Witness`'s string.
    pub fn message(fault: *const WitnessFault, buffer: []u8) []const u8 {
        assert(buffer.len >= 2 * isa.dump.name_bytes_max);
        assert(fault.name.len <= isa.dump.name_bytes_max);
        const result = switch (fault.problem) {
            .missing => std.fmt.bufPrint(buffer, "no witness stream `{s}`", .{fault.name}),
            .given_twice => std.fmt.bufPrint(
                buffer,
                "witness stream `{s}` given twice",
                .{fault.name},
            ),
            .exhausted => std.fmt.bufPrint(
                buffer,
                "witness stream `{s}` exhausted (needs entry {d}, has {d})",
                .{ fault.name, fault.entry, fault.has },
            ),
            .length => std.fmt.bufPrint(
                buffer,
                "witness `{s}` entry {d} holds {d} values, the destination {d}",
                .{ fault.name, fault.entry, fault.has, fault.len },
            ),
        };
        return result catch unreachable;
    }
};

/// The storage a run outgrew. Not upstream's: upstream grows until the protocol's own bounds.
pub const Limit = enum { cells, powers, steps, rows, links, streams, names };

/// What the run asked for that the machine cannot do. Upstream: `Fault`, whose variants these are,
/// in its order, and `limit`, which is ours.
pub const Fault = union(enum) {
    /// A second value for a written cell: a failed `assert`, two writes that disagree, or a write
    /// to a cell an instruction already read, unwritten, as zero. `hint` names the hint that
    /// wrote it, if one did.
    conflict: struct { cell: u32, had: E, new: E, hint: ?RHint.Kind },
    /// A `DEREF` whose address, the pointer times `g^o2`, is no g-power below `cells_max`.
    wild_pointer: struct { value: E },
    /// A word that has to be in K is not: a `JUMP` operand, or one a hint reads.
    not_in_k: struct { what: What, value: E },
    /// A word that has to be an address or a count is not a g-power in its range.
    not_a_g_power: struct { what: What, value: K },
    /// A `MUL` asked to solve `a * x = c` for `x` with `a = 0`.
    back_solve_through_zero,
    witness: WitnessFault,
    /// The program allocates or accesses a cell past `cells_max`.
    out_of_memory,
    /// The halt `pc` reached in a frame other than `main`'s.
    halt_outside_main: struct { fp: u32 },
    /// More than `steps_max` instructions: runaway recursion, or a loop that never ends.
    step_limit,
    /// A `KECCAK` input cell has a nonzero top limb or forbidden bytes under `val`.
    keccak_input: struct { cell: u32 },
    /// The run needs more of something than its storage holds.
    limit: Limit,
};

/// Why a run has no execution the interpreter can find. Upstream: `ExecError`, whose `site`, a
/// function and source line, needs the debug data the dump leaves out.
pub const ExecError = struct {
    /// The instruction the run failed at, or whose hints it failed in.
    pc: u32,
    fault: Fault,
};

/// What a run's storage holds at most.
pub const Limits = struct {
    /// `log2` of the cells of memory, a power of two at most `cells_max`.
    cells_log: u32,
    /// The longest run, at most `steps_max`.
    steps: u64,
    /// The most rows of each table, in table order.
    rows: [tables_count]u64,
    /// The largest bytecode, as a log of its instructions.
    bytecode_log: u32,
    /// The most links between unwritten cells that `DEREF`s keep at once, each pair two.
    links: u32,
    /// The cells read unwritten that a run keeps. It counts all of them.
    unconstrained_reads: u32,
    /// The most witness streams a run takes, and the most names a program's hints carry.
    streams: u32,
    names: u32,
    /// `log2` of the g-powers the `GPow` holds (`GPow.storage_counts`), which outlives a run:
    /// more than the cells, and than the bytecode's return targets.
    powers_log: u32,

    /// The test vectors' programs: the corpus's largest run is `chain5000`, 175,051 cycles over
    /// `2^18` cells.
    pub const tests: Limits = .{
        .cells_log = 18,
        .steps = 1 << 18,
        .rows = .{ 1 << 18, 1 << 18, 1 << 18, 1 << 18, 1 << 18, 1 << 12 },
        .bytecode_log = 12,
        .links = 1 << 16,
        .unconstrained_reads = 1 << 10,
        .streams = 64,
        .names = 256,
        .powers_log = 20,
    };

    /// The benchmark workloads: at most 3,545,890 cycles (recursion16), a memory of `2^23` cells
    /// (sphincs500 and recursion16), tables of at most `2^21` rows (MUL of fibonacci2m), `2^19`
    /// KECCAK rows (sphincs500), and an aggregation bytecode of `2^19` instructions.
    pub const workloads: Limits = .{
        .cells_log = 23,
        .steps = 1 << 22,
        .rows = .{ 1 << 21, 1 << 21, 1 << 20, 1 << 20, 1 << 18, 1 << 19 },
        .bytecode_log = 19,
        .links = 1 << 20,
        .unconstrained_reads = 1 << 10,
        .streams = 256,
        .names = 1024,
        .powers_log = 24,
    };

    /// The benchmarks: same as `workloads`.
    pub const benchmarks: Limits = workloads;

    fn check(limits: *const Limits) void {
        assert(@as(u64, 1) << @intCast(limits.cells_log) <= cells_max);
        assert(limits.steps <= steps_max);
        assert(limits.bytecode_log <= constants.bytecode_log_max);
        assert(limits.links < 1 << 30);
        assert(limits.powers_log > limits.cells_log);
        assert(limits.powers_log > limits.bytecode_log);
    }
};

/// A link between two unwritten cells: the cell at the other end, and the next link of the list
/// it is on. A list's first link also knows its last, so a link appends in order.
pub const Link = extern struct { cell: u32, next: u32, last: u32 };

/// Where a run lives: every buffer sized from `Limits`, carved from one block of bytes.
pub const Storage = struct {
    limits: Limits,
    cells: []Cell,
    xor: []Xrow,
    mul: []Xrow,
    set: []Srow,
    deref: []Drow,
    jump: []Jrow,
    keccak: []Krow,
    bytecode_count: []u32,
    /// The link pool, its first entry unused, so that zero is no link.
    links: []Link,
    /// The cells a write reaches through links, still to visit.
    link_stack: []u32,
    unconstrained_reads: []u32,
    stream_next: []u32,
    name_streams: []u32,

    const alignment = 64;

    /// How many of each buffer's entries `limits` asks for.
    const Counts = struct {
        cells: u64,
        xor: u64,
        mul: u64,
        set: u64,
        deref: u64,
        jump: u64,
        keccak: u64,
        bytecode_count: u64,
        links: u64,
        link_stack: u64,
        unconstrained_reads: u64,
        stream_next: u64,
        name_streams: u64,
    };

    fn counts(limits: *const Limits) Counts {
        limits.check();
        const result: Counts = .{
            .cells = @as(u64, 1) << @intCast(limits.cells_log),
            .xor = limits.rows[0],
            .mul = limits.rows[1],
            .set = limits.rows[2],
            .deref = limits.rows[3],
            .jump = limits.rows[4],
            .keccak = limits.rows[5],
            .bytecode_count = @as(u64, 1) << @intCast(limits.bytecode_log),
            .links = @as(u64, limits.links) + 1,
            .link_stack = @as(u64, limits.links) + 1,
            .unconstrained_reads = limits.unconstrained_reads,
            .stream_next = limits.streams,
            .name_streams = limits.names,
        };
        assert(result.cells <= cells_max);
        assert(result.links >= 1);
        return result;
    }

    fn Element(comptime name: []const u8) type {
        comptime assert(@hasField(Storage, name));
        comptime assert(@typeInfo(@FieldType(Storage, name)).pointer.size == .slice);
        return @typeInfo(@FieldType(Storage, name)).pointer.child;
    }

    /// The bytes of a storage for `limits`.
    pub fn bytes(limits: *const Limits) u64 {
        const count = counts(limits);
        var total: u64 = 0;
        inline for (@typeInfo(Counts).@"struct".field_names) |name| {
            const size = @field(count, name) * @sizeOf(Element(name));
            total += std.mem.alignForward(u64, size, alignment);
        }
        assert(total % alignment == 0);
        assert(total > 0);
        return total;
    }

    /// Slices `memory`, `bytes(limits)` of it, into the buffers.
    pub fn init(target: *Storage, memory: []align(alignment) u8, limits: *const Limits) void {
        const count = counts(limits);
        assert(memory.len >= bytes(limits));
        var offset: u64 = 0;
        inline for (@typeInfo(Counts).@"struct".field_names) |name| {
            const T = Element(name);
            const entries = @field(count, name);
            const part_bytes = memory[@intCast(offset)..][0..@intCast(entries * @sizeOf(T))];
            const pointer: [*]T = @ptrCast(@alignCast(part_bytes.ptr));
            @field(target, name) = pointer[0..@intCast(entries)];
            offset += std.mem.alignForward(u64, entries * @sizeOf(T), alignment);
        }
        target.limits = limits.*;
        assert(offset <= memory.len);
        assert(target.cells.len == count.cells);
    }
};

/// A run of a program. Upstream: `Execution`. Its slices are views into the `Storage`.
pub const Execution = struct {
    /// The final memory image, a power of two cells.
    mem: Memory,
    /// Instructions executed.
    cycles: u64,
    /// Cells the run touched, before the pad of `mem`.
    mem_used: u64,
    /// Cells an instruction read before anything wrote them, so the value it read was zero here
    /// and prover-chosen in a proof: the first `Limits.unconstrained_reads` of them, in order.
    unconstrained_reads: []const u32,
    /// All of them.
    unconstrained_reads_count: u64,
    trace: Trace,
    /// The most links the run held at once, which `Limits.links` has to cover.
    links_peak: u32,
    /// Why the run failed, when `execute` returns `error.Fault`.
    fault: ExecError,

    /// Rows per table: the instructions of each opcode the run executed. Upstream: `rows`.
    pub fn rows(execution: *const Execution) [tables_count]u64 {
        const result = execution.trace.row_counts();
        var total: u64 = 0;
        for (result) |count| total += count;
        assert(total == execution.cycles);
        assert(execution.mem_used <= execution.mem.len());
        return result;
    }
};

pub const Failure = error{Fault};

pub const not_a_stream = std.math.maxInt(u32);

/// The cells a run clears at once, ahead of the cells it covers, so that a run that covers one
/// new cell a step, as Fibonacci's does, does not clear them one at a time.
const cells_cleared_ahead = 1 << 12;

/// An instruction's access of a cell: the word it holds, and the cell's access count before the
/// access, which the access advances.
pub const Access = struct { word: E, count: u32 };

/// Registers carried across `walk` stops.
pub const RunState = struct {
    pc: u32 = 0,
    fp: u32 = 0,
    steps: u64 = 0,
};

/// Where `walk` stops early, before the hints of a pc. Upstream: `Stop`.
pub const Stop = union(enum) {
    never,
    first,
    at: struct { pc: u32, stream: u32, pops: u32 },
};

/// The machine while it runs: the memory, the hints' state and the rows. Upstream keeps these in
/// `Mem` and `Advice`, and the rows in the locals of `execute`.
///
/// The memory's accessors run several times a step, so they check only what an operand can
/// break. A cell's own invariants are checked where the run is read back (`Memory`), and by
/// the cold paths: a link, a conflict, a cell covered for the first time.
pub const Machine = struct {
    program: *const CompiledProgram,
    witness: []const Stream,
    storage: *Storage,
    /// `storage.cells`, which every access reads.
    cells: []Cell,
    name_streams: []const u32,
    stream_next: []u32,
    bytecode_count: []u32,
    gpow: *GPow,
    /// One past the highest cell accessed or reserved.
    used: u32,
    /// The cells below it are covered or clear. Above it they hold whatever the last run left.
    cleared: u32,
    /// The highest access count any cell reached.
    counts: u32,
    /// The next cell an allocation hands out. Upstream: `Advice::next_free`.
    next_free: u32,
    links_free: u32,
    links_fresh: u32,
    links_live: u32,
    links_peak: u32,
    unconstrained_reads: u64,
    rows: [tables_count]u32,
    /// The instruction running, or zero before the first: where a fault is reported.
    pc: u32,
    fault: Fault,

    pub fn fail(machine: *Machine, fault: Fault) Failure {
        assert(machine.used >= 2 or machine.used == 0);
        assert(machine.links_live <= machine.storage.limits.links);
        machine.fault = fault;
        return error.Fault;
    }

    pub inline fn abandoned(_: *const Machine) bool {
        return false;
    }

    pub inline fn on_hint_conflict(machine: *Machine, kind: RHint.Kind) void {
        if (machine.fault == .conflict) machine.fault.conflict.hint = kind;
    }

    pub fn step_limit_max(machine: *const Machine) u64 {
        assert(machine.storage.limits.steps <= steps_max);
        assert(machine.cells.len <= cells_max);
        return machine.storage.limits.steps;
    }

    // The address space.

    /// The cell `base + offset`, if it lies in the address space: `run_at` of one cell.
    /// Upstream: `cell_at`.
    pub inline fn cell_at(machine: *Machine, base: u32, offset: u32) Failure!u32 {
        const result = @as(u64, base) + offset;
        if (result >= cells_max) return machine.fail(.out_of_memory);
        return @intCast(result);
    }

    /// The first of the `len` cells from `base + offset`, if they lie in the address space.
    /// Upstream: `run_at`.
    pub fn run_at(
        machine: *Machine,
        span: struct { base: u32, offset: u32, len: u32 },
    ) Failure!u32 {
        const first = @as(u64, span.base) + span.offset;
        if (first + span.len > cells_max) return machine.fail(.out_of_memory);
        assert(first < cells_max or span.len == 0);
        assert(first <= std.math.maxInt(u32));
        return @intCast(first);
    }

    // The memory. Upstream: `Mem`.

    /// Clear cells up to `count` without advancing `used`: segments write own cells in place.
    pub fn reserve(machine: *Machine, pool: *Pool, count: u32) Failure!void {
        assert(machine.used <= machine.cleared);
        if (count > machine.cells.len) return machine.fail(.{ .limit = .cells });
        if (count <= machine.cleared) return;
        const slice = machine.cells[machine.cleared..count];
        const chunk_cells = 1 << 12;
        if (slice.len < chunk_cells * 2) {
            @memset(slice, Cell.unwritten);
        } else {
            const Job = struct {
                cells: []Cell,
                fn run(job: *const @This(), worker: u32, range: Pool.Range) void {
                    assert(worker < Pool.workers_max);
                    assert(range.start <= range.end);
                    for (range.start..range.end) |b| {
                        const lo = b * chunk_cells;
                        const hi = @min(lo + chunk_cells, job.cells.len);
                        @memset(job.cells[@intCast(lo)..@intCast(hi)], Cell.unwritten);
                    }
                }
            };
            const job: Job = .{ .cells = slice };
            pool.for_each_range(stdx.div_ceil(slice.len, chunk_cells), &job, Job.run);
        }
        machine.cleared = count;
        assert(machine.used <= machine.cleared);
    }

    /// Cover cell `index`. Upstream: `ensure`.
    pub inline fn ensure(machine: *Machine, index: u32) Failure!void {
        if (index < machine.used) return;
        if (index < machine.cleared) {
            machine.used = index + 1;
            return;
        }
        return machine.cover(index);
    }

    /// `ensure` past the cells cleared: clear the cells up to `index`, and a chunk more.
    fn cover(machine: *Machine, index: u32) Failure!void {
        assert(index >= machine.cleared);
        assert(machine.used <= machine.cleared);
        if (index >= machine.cells.len) return machine.fail(.{ .limit = .cells });
        const ahead = @as(u64, machine.cleared) + cells_cleared_ahead;
        const end: u32 = @intCast(@min(machine.cells.len, @max(index + 1, ahead)));
        @memset(machine.cells[machine.cleared..end], Cell.unwritten);
        machine.cleared = end;
        machine.used = index + 1;
        assert(machine.used <= machine.cleared);
        assert(machine.cells[index].meta == 0);
    }

    /// Cell `index`, covered. Upstream: `at`.
    pub inline fn at(machine: *Machine, index: u32) Failure!*Cell {
        try machine.ensure(index);
        return &machine.cells[index];
    }

    /// Cell `index`, unwritten if past `used`.
    pub fn cell_read(machine: *const Machine, index: u32) Cell {
        assert(machine.used <= machine.cells.len);
        if (index >= machine.used) return Cell.unwritten;
        const result = machine.cells[index];
        assert(result.state() == .written or result.word.equal(E.zero));
        return result;
    }

    pub inline fn written(machine: *const Machine, index: u32) bool {
        if (index >= machine.used) return false;
        return machine.cells[index].state_unchecked() == .written;
    }

    /// A hint's read, which writes nothing: what a hint computes is advice the instructions go on
    /// to check. Upstream: `get`.
    pub fn get(machine: *const Machine, index: u32) E {
        if (index >= machine.used) return E.zero;
        const cell = &machine.cells[index];
        assert(cell.state() == .written or cell.word.equal(E.zero));
        return cell.word;
    }

    /// An instruction's read: the word, and the access count, which it advances. An unwritten
    /// cell reads as zero, which is then written there: the row is filled from the final image,
    /// which has to agree. Upstream: experimental's `read`.
    pub inline fn read(machine: *Machine, index: u32) Failure!Access {
        const cell = try machine.at(index);
        const result: Access = .{ .word = cell.word, .count = cell.count };
        if (cell.state_unchecked() != .written) machine.read_unwritten(index);
        cell.count = result.count + 1;
        machine.counts = @max(machine.counts, cell.count);
        return result;
    }

    /// A read of a cell nothing wrote, which the program left unconstrained.
    fn read_unwritten(machine: *Machine, index: u32) void {
        @branchHint(.cold);
        const cell = &machine.cells[index];
        assert(index < machine.used);
        // An unwritten or a linked cell holds zero.
        assert(cell.word.equal(E.zero));
        cell.state_set(.written);
        const kept = machine.storage.unconstrained_reads;
        if (machine.unconstrained_reads < kept.len) {
            kept[@intCast(machine.unconstrained_reads)] = index;
        }
        machine.unconstrained_reads += 1;
    }

    /// Write-once store, carried to every cell linked to this one. Upstream: `put`.
    pub inline fn put(machine: *Machine, index: u32, value: E) Failure!void {
        if (try machine.store(index, value)) try machine.spread(index, value);
    }

    /// An instruction's write: `put`, then the access count, which it advances. Upstream:
    /// experimental's `put_counted`.
    pub inline fn put_counted(machine: *Machine, index: u32, value: E) Failure!u32 {
        try machine.put(index, value);
        return machine.bump_access_count(index);
    }

    /// Carry a written side to the other, or link two unwritten sides. Upstream: `deref_cell`.
    pub inline fn deref_cell(machine: *Machine, a2: u32, a3: u32) Failure!void {
        if (machine.written(a2)) {
            try machine.put(a3, machine.get(a2));
        } else if (machine.written(a3)) {
            try machine.put(a2, machine.get(a3));
        } else {
            try machine.link(a2, a3);
        }
    }

    /// The rest of a `put` to a linked cell: the store, carried to every cell linked to it.
    /// Upstream: `put`.
    fn spread(machine: *Machine, index: u32, value: E) Failure!void {
        @branchHint(.unlikely);
        assert(machine.written(index));
        const stack = machine.storage.link_stack;
        stack[0] = index;
        var top: u64 = 1;
        // Each cell is pushed once, when its store finds it linked, and it still holds a link.
        while (top > 0) {
            assert(top <= machine.links_live + 1);
            top -= 1;
            const cell = &machine.cells[stack[@intCast(top)]];
            var node = cell.link_head();
            cell.link_head_set(0);
            while (node != 0) {
                const next = machine.storage.links[node].next;
                const other = machine.storage.links[node].cell;
                machine.link_release(node);
                if (try machine.store(other, value)) {
                    stack[@intCast(top)] = other;
                    top += 1;
                }
                node = next;
            }
        }
        assert(machine.written(index));
        assert(machine.get(index).equal(value));
    }

    /// `put` on one cell: whether it was linked. Upstream: `store`.
    inline fn store(machine: *Machine, index: u32, value: E) Failure!bool {
        const cell = try machine.at(index);
        const state = cell.state_unchecked();
        if (state == .written) {
            if (!cell.word.equal(value)) return machine.conflict(index, value);
            return false;
        }
        cell.word = value;
        cell.written_set();
        return state == .linked;
    }

    /// A second value for a written cell.
    fn conflict(machine: *Machine, index: u32, value: E) Failure {
        @branchHint(.cold);
        const cell = &machine.cells[index];
        assert(cell.state() == .written);
        assert(!cell.word.equal(value));
        return machine.fail(.{ .conflict = .{
            .cell = index,
            .had = cell.word,
            .new = value,
            .hint = null,
        } });
    }

    /// Append one directed link `from -> to` in `machine`'s link pool.
    pub fn link_half(machine: *Machine, from: u32, to: u32) Failure!void {
        const cell = try machine.at(from);
        if (cell.state() == .unwritten) cell.state_set(.linked);
        const node = try machine.link_take();
        const links = machine.storage.links;
        links[node] = .{ .cell = to, .next = 0, .last = node };
        const head = cell.link_head();
        if (head == 0) {
            cell.link_head_set(node);
        } else {
            links[links[head].last].next = node;
            links[head].last = node;
        }
        assert(machine.links_live >= 1);
        assert(cell.state() != .unwritten);
    }

    /// Upstream: `link`.
    fn link(machine: *Machine, a: u32, b: u32) Failure!void {
        try machine.link_half(a, b);
        try machine.link_half(b, a);
        assert(machine.links_live >= 2);
        assert(machine.storage.cells[a].state() != .unwritten);
    }

    fn link_take(machine: *Machine) Failure!u32 {
        const links = machine.storage.links;
        const node = if (machine.links_free != 0) node: {
            const free = machine.links_free;
            machine.links_free = links[free].next;
            break :node free;
        } else node: {
            if (machine.links_fresh >= links.len) return machine.fail(.{ .limit = .links });
            machine.links_fresh += 1;
            break :node machine.links_fresh - 1;
        };
        machine.links_live += 1;
        machine.links_peak = @max(machine.links_peak, machine.links_live);
        assert(node != 0);
        assert(node < links.len);
        return node;
    }

    fn link_release(machine: *Machine, node: u32) void {
        assert(node != 0);
        assert(machine.links_live > 0);
        machine.storage.links[node].next = machine.links_free;
        machine.links_free = node;
        machine.links_live -= 1;
    }

    /// Read the running access count and advance it: the column's `* g`, on the exponent.
    /// Upstream: `bump_access_count`.
    pub inline fn bump_access_count(machine: *Machine, index: u32) Failure!u32 {
        const cell = try machine.at(index);
        const count = cell.count;
        cell.count = count + 1;
        machine.counts = @max(machine.counts, count + 1);
        return count;
    }

    // The g-powers, whose storage is a limit of its own.

    pub inline fn grow(machine: *Machine, upto: u64) Failure!void {
        if (upto < machine.gpow.covered) return;
        machine.gpow.grow_to(upto) catch return machine.fail(.{ .limit = .powers });
        assert(upto < machine.gpow.covered);
    }

    pub fn note(machine: *Machine, k: u64) Failure!void {
        machine.gpow.note(k) catch return machine.fail(.{ .limit = .powers });
        assert(k < machine.gpow.covered);
        assert(machine.gpow.covered <= machine.gpow.pow.len);
    }

    pub fn log(machine: *Machine, x: K) Failure!?u32 {
        const result = machine.gpow.log(x) catch return machine.fail(.{ .limit = .powers });
        if (result) |k| assert(k < cells_max);
        if (result) |k| assert(machine.gpow.power(k) == x.word);
        return result;
    }

    pub fn log_below(machine: *Machine, x: K, bound: u64) Failure!?u32 {
        const result = machine.gpow.log_below(x, bound) catch {
            return machine.fail(.{ .limit = .powers });
        };
        if (result) |k| assert(k < bound);
        if (result) |k| assert(machine.gpow.power(k) == x.word);
        return result;
    }

    pub fn power(machine: *const Machine, k: u32) E {
        const result = E.from_k(.{ .word = machine.gpow.power(k) });
        assert(result.c1 == 0 and result.c2 == 0);
        assert(result.c0 != 0);
        return result;
    }

    /// A memory word that has to lie in K, or why it does not. Upstream: `in_k`.
    pub fn in_k(machine: *Machine, what: What, value: E) Failure!K {
        if (value.c1 != 0 or value.c2 != 0) {
            return machine.fail(.{ .not_in_k = .{ .what = what, .value = value } });
        }
        assert(value.c1 == 0 and value.c2 == 0);
        assert(@backingInt(what) < @typeInfo(What).@"enum".field_names.len);
        return .{ .word = value.c0 };
    }

    pub fn row_push(machine: *Machine, comptime table: isa.Opcode, row: anytype) Failure!void {
        const index = @backingInt(table);
        comptime assert(index < tables_count);
        const rows = @field(machine.storage, @tagName(table));
        if (machine.rows[index] >= rows.len) return machine.fail(.{ .limit = .rows });
        rows[machine.rows[index]] = row;
        machine.rows[index] += 1;
        assert(machine.rows[index] <= rows.len);
    }
};

/// Reserve `size` fresh cells, the last below `cells_max`, for the region whose pointer is `cell`:
/// write the region's base `g^next_free` there, once, a second value being a conflict.
/// Upstream: `alloc`.
fn alloc(machine: anytype, cell: u32, size: u32) Failure!void {
    const base = machine.next_free;
    machine.next_free = try machine.run_at(.{ .base = base, .offset = size, .len = 0 });
    try machine.grow(machine.next_free);
    // The base is about to become a pointer in memory.
    try machine.note(base);
    if (machine.next_free > base) try machine.ensure(machine.next_free - 1);
    try machine.put(cell, machine.power(base));
    assert(machine.next_free >= base);
    assert(machine.abandoned() or machine.written(cell));
}

/// The cell a heap run starts at: the pointer in `cell`, inverted. Upstream: `heap_base`.
fn heap_base(machine: anytype, cell: u32, what: What) Failure!u32 {
    const pointer = try machine.in_k(what, machine.get(cell));
    const result = try machine.log(pointer) orelse {
        return machine.fail(.{ .not_a_g_power = .{ .what = what, .value = pointer } });
    };
    assert(result < cells_max);
    assert(machine.gpow.covered > 0);
    return result;
}

/// Where a computed-advice bit buffer of `len` cells starts: a frame run needs no lookup at all.
/// Upstream: `bits_base`.
fn bits_base(machine: anytype, fp: u32, dest: BitsDest, buffer: struct {
    len: u32,
    what: What,
}) Failure!u32 {
    const result = switch (dest) {
        .stack => |base| try machine.run_at(.{ .base = fp, .offset = base, .len = buffer.len }),
        .heap => |pointer| try machine.run_at(.{
            .base = try heap_base(machine, try machine.cell_at(fp, pointer), buffer.what),
            .offset = 0,
            .len = buffer.len,
        }),
    };
    assert(@as(u64, result) + buffer.len <= cells_max);
    assert(fp < cells_max);
    return result;
}

/// The inputs of a run. Upstream: the arguments of `execute`.
pub const Options = struct {
    program: *const CompiledProgram,
    /// The streams of the program's `hint_witness` calls, each with one entry per call, in the
    /// order they are popped, and no two with one name.
    witness: []const Stream,
    /// Seeds the first two memory cells.
    public_input: [2]E,
    storage: *Storage,
    gpow: *GPow,
    /// Optional thread pool and arena for parallel loop segment execution.
    pool: ?*Pool = null,
    arena: ?*Arena = null,
};

fn init_machine(options: *const Options) Machine {
    const storage = options.storage;
    assert(std.math.isPowerOfTwo(options.program.prog.len));
    assert(options.program.prog.len <= storage.bytecode_count.len);
    return .{
        .program = options.program,
        .witness = options.witness,
        .storage = storage,
        .cells = storage.cells,
        .name_streams = storage.name_streams,
        .stream_next = storage.stream_next,
        .bytecode_count = storage.bytecode_count,
        .gpow = options.gpow,
        .used = 0,
        .cleared = 0,
        .counts = 0,
        .next_free = options.program.main_frame,
        .links_free = 0,
        .links_fresh = 1,
        .links_live = 0,
        .links_peak = 0,
        .unconstrained_reads = 0,
        .rows = @splat(0),
        .pc = 0,
        .fault = .step_limit,
    };
}

/// Run the program in write-once fill mode to produce its `Execution`: the final memory image and
/// the trace, or `error.Fault`, and why the run has none in `target.fault`. The public input
/// seeds the first two memory cells. Upstream: `execute`.
pub fn execute(target: *Execution, options: *const Options) Failure!void {
    if (options.pool) |pool| {
        if (pool.worker_count >= 2) {
            if (options.arena) |arena| {
                var machine = init_machine(options);
                start(&machine, &options.public_input) catch |err| {
                    return fault_report(target, &machine, err);
                };
                var state: RunState = .{};
                const ok = segments.run(&machine, pool, arena, &state) catch |err| {
                    return fault_report(target, &machine, err);
                };
                if (ok) {
                    finish(target, &machine, state.steps);
                    return;
                }
            }
        }
    }
    var machine = init_machine(options);
    var state: RunState = .{};
    start(&machine, &options.public_input) catch |err| return fault_report(target, &machine, err);
    _ = walk(&machine, &state, .never, &.{}) catch |err| {
        return fault_report(target, &machine, err);
    };
    finish(target, &machine, state.steps);
}

fn fault_report(target: *Execution, machine: *const Machine, err: Failure) Failure {
    assert(err == error.Fault);
    assert(machine.pc < machine.program.prog.len);
    target.fault = .{ .pc = machine.pc, .fault = machine.fault };
    return err;
}

/// Everything before the first instruction: the main frame, the witness streams, and the public
/// input in cells 0 and 1.
fn start(machine: *Machine, public_input: *const [2]E) Failure!void {
    const program = machine.program;
    assert(machine.pc == 0);
    if (program.main_frame >= cells_max) return machine.fail(.out_of_memory);
    try streams_resolve(machine);
    try machine.grow(@max(program.prog.len + 2, program.main_frame));
    try machine.ensure(@max(program.main_frame, 2) - 1);
    try machine.put(0, public_input[0]);
    try machine.put(1, public_input[1]);
    @memset(machine.storage.bytecode_count[0..program.prog.len], 0);
    assert(machine.used >= 2);
}

/// Refuse a stream given twice, then find each hint name's stream, once for the run: upstream
/// finds a stream by its name the first time a hint pops it.
fn streams_resolve(machine: *Machine) Failure!void {
    const witness = machine.witness;
    const storage = machine.storage;
    if (witness.len > storage.stream_next.len) return machine.fail(.{ .limit = .streams });
    for (witness, 0..) |*stream, index| {
        for (witness[0..index]) |*earlier| {
            if (!std.mem.eql(u8, earlier.name, stream.name)) continue;
            return machine.fail(.{ .witness = .{ .problem = .given_twice, .name = stream.name } });
        }
    }
    const names = machine.program.names;
    if (names.len > storage.name_streams.len) return machine.fail(.{ .limit = .names });
    for (names, storage.name_streams[0..names.len]) |name, *found| {
        found.* = not_a_stream;
        for (witness, 0..) |*stream, index| {
            if (std.mem.eql(u8, name, stream.name)) found.* = @intCast(index);
        }
    }
    @memset(storage.stream_next[0..witness.len], 0);
    assert(witness.len <= not_a_stream);
    assert(names.len <= storage.name_streams.len);
}

/// The loop: one instruction a step, until the final state, `stop`, or a fault. Returns `true` if
/// stopped at `stop`, `false` if halted normally. Upstream: `walk`.
pub fn walk(machine: anytype, state: *RunState, stop: Stop, marks: []const u16) Failure!bool {
    const prog = machine.program.prog;
    const hint_starts = machine.program.hint_starts;
    const bytecode_count = machine.bytecode_count;
    const ending_pc: u32 = @intCast(prog.len - 1);
    const steps_limit = machine.step_limit_max();
    assert(steps_limit <= steps_max);
    assert(hint_starts.len == prog.len + 1);
    assert(bytecode_count.len >= prog.len);
    var at: Step = .{ .pc = state.pc, .fp = state.fp, .bytecode_read = 0 };
    var steps: u64 = state.steps;
    while (true) : (steps += 1) {
        // The machine halts in the final state `(g^(B-1), g^0)`, the one the state bus pulls.
        if (at.pc >= ending_pc) {
            if (at.pc == ending_pc and at.fp == 0) break;
            if (at.pc > ending_pc) {
                machine.pc = ending_pc;
                return machine.fail(.{ .halt_outside_main = .{ .fp = at.fp } });
            }
        }
        const has_hints = hint_starts[at.pc] != hint_starts[at.pc + 1];
        if (has_hints and stop != .never) {
            const reached = switch (stop) {
                .never => false,
                .first => blk: {
                    const mark = marks[at.pc];
                    break :blk mark != 0 and machine.stream_next[mark - 1] == 0;
                },
                .at => |target| at.pc == target.pc and
                    machine.stream_next[target.stream] == target.pops,
            };
            if (reached) {
                state.* = .{ .pc = at.pc, .fp = at.fp, .steps = steps };
                return true;
            }
        }
        machine.pc = at.pc;
        if (steps >= steps_limit or machine.abandoned()) {
            if (steps_limit == steps_max) return machine.fail(.step_limit);
            return machine.fail(.{ .limit = .steps });
        }
        if (has_hints) try hints_apply(machine, at.fp);
        // Cover the g-powers this step may index: the return target `g^(pc + 2)`, and `g^fp`.
        try machine.grow(@max(@as(u64, at.pc) + 2, at.fp));
        at.bytecode_read = bytecode_count[at.pc];
        bytecode_count[at.pc] = at.bytecode_read + 1;
        const next = try step(machine, &at);
        at.pc = next.pc;
        at.fp = next.fp;
    }
    assert(steps <= steps_limit);
    state.* = .{ .pc = at.pc, .fp = at.fp, .steps = steps };
    return false;
}

/// The hints scheduled before the instruction at `machine.pc`, which has some.
fn hints_apply(machine: anytype, fp: u32) Failure!void {
    const hints = machine.program.hints_at(machine.pc);
    assert(hints.len > 0);
    for (hints) |*hint| {
        hint_apply(machine, hint, fp) catch |err| {
            const kind = std.meta.activeTag(hint.*);
            machine.on_hint_conflict(kind);
            return err;
        };
    }
    assert(machine.abandoned() or machine.used >= 2);
}

const Step = struct { pc: u32, fp: u32, bytecode_read: u32 };
const Next = struct { pc: u32, fp: u32 };

fn step(machine: anytype, at: *const Step) Failure!Next {
    switch (machine.program.prog[at.pc]) {
        .xor => |ternary| try step_arith(machine, at, .{ .operands = ternary, .xor = true }),
        .mul => |ternary| try step_arith(machine, at, .{ .operands = ternary, .xor = false }),
        .set => |set| try step_set(machine, at, set),
        .deref => |deref| try step_deref(machine, at, deref),
        .jump => |jump| return step_jump(machine, at, jump),
        .keccak => |*keccak_op| try step_keccak(machine, at, keccak_op),
    }
    assert(at.pc + 1 > at.pc);
    assert(machine.abandoned() or machine.used >= 2);
    return .{ .pc = at.pc + 1, .fp = at.fp };
}

/// `m[c] = m[a] op m[b]` over write-once memory. A `MUL` whose result is written and exactly one
/// of whose operands is not back-solves that operand: the range check's complement and the
/// quotient `a / b`, with no hint. An `XOR` does not, as one into a written cell is how
/// `assert a == b` is spelled.
fn step_arith(machine: anytype, at: *const Step, arith: struct {
    operands: Op.Ternary,
    xor: bool,
}) Failure!void {
    const a = try machine.cell_at(at.fp, arith.operands.a);
    const b = try machine.cell_at(at.fp, arith.operands.b);
    const c = try machine.cell_at(at.fp, arith.operands.c);
    if (!arith.xor and machine.written(c)) {
        const a_written = machine.written(a);
        const b_written = machine.written(b);
        if (a_written != b_written) {
            const known = machine.get(if (a_written) a else b);
            if (known.equal(E.zero)) return machine.fail(.back_solve_through_zero);
            const solved = machine.get(c).multiply(known.invert());
            try machine.put(if (a_written) b else a, solved);
        }
    }
    // Each access advances its cell's count, in flush order, so a cell two operands alias pairs
    // each access with its own count.
    const va = try machine.read(a);
    const vb = try machine.read(b);
    const vc = if (arith.xor) va.word.add(vb.word) else va.word.multiply(vb.word);
    const row: Xrow = .{
        .pc = at.pc,
        .fp = at.fp,
        .ra = va.count,
        .rb = vb.count,
        .rc = try machine.put_counted(c, vc),
        .bytecode_read = at.bytecode_read,
    };
    if (arith.xor) try machine.row_push(.xor, row) else try machine.row_push(.mul, row);
    assert(machine.abandoned() or machine.written(a));
    assert(machine.abandoned() or machine.written(c));
}

fn step_set(machine: anytype, at: *const Step, set: Op.Set) Failure!void {
    const cell = try machine.cell_at(at.fp, set.o);
    const r = try machine.put_counted(cell, set.k);
    try machine.row_push(.set, Srow{
        .pc = at.pc,
        .fp = at.fp,
        .r = r,
        .bytecode_read = at.bytecode_read,
    });
    assert(machine.abandoned() or machine.written(cell));
    assert(machine.abandoned() or machine.get(cell).equal(set.k));
}

fn step_deref(machine: anytype, at: *const Step, deref: Op.Deref) Failure!void {
    const a1 = try machine.cell_at(at.fp, deref.o1);
    const read = try machine.read(a1);
    const pointer = read.word;
    if (pointer.c1 != 0 or pointer.c2 != 0) {
        return machine.fail(.{ .wild_pointer = .{ .value = pointer } });
    }
    const a2 = try deref_address(machine, .{ .word = pointer.c0 }, deref.o2) orelse {
        return machine.fail(.{ .wild_pointer = .{ .value = pointer } });
    };
    const a3 = try machine.cell_at(at.fp, deref.o3);
    switch (deref.mode) {
        .cell => try machine.deref_cell(a2, a3),
        // The return target and the frame base are stored as addresses, which JUMP reads back.
        .pc => {
            try machine.note(@as(u64, at.pc) + 2);
            try machine.put(a2, machine.power(at.pc + 2));
        },
        .fp => {
            try machine.note(at.fp);
            try machine.put(a2, machine.power(at.fp));
        },
    }
    try machine.row_push(.deref, Drow{
        .pc = at.pc,
        .fp = at.fp,
        .r1 = read.count,
        .r2 = try machine.bump_access_count(a2),
        .r3 = try machine.bump_access_count(a3),
        .bytecode_read = at.bytecode_read,
    });
    assert(machine.abandoned() or a1 < machine.used);
    assert(machine.abandoned() or a2 < machine.used);
}

/// The cell a `DEREF` reads at offset `o2` from `pointer`. The AIR reads the cell at the product
/// `pointer * g^o2`, so the pointer need be no address: the pointer's log plus `o2` when it has a
/// log and the sum is in the address space (an allocation notes it), else the product's log.
fn deref_address(machine: anytype, pointer: K, o2: u32) Failure!?u32 {
    if (try machine.log(pointer)) |base| {
        const cell = @as(u64, base) + o2;
        if (cell < cells_max) return @intCast(cell);
    }
    const result = try machine.log(pointer.multiply(primitives_field.g_pow(o2)));
    if (result) |cell| assert(cell < cells_max);
    return result;
}

/// The three cells are K-valued on every row, taken or not: the table commits one limb of each,
/// and their memory flushes carry zeros above it. A guest branches on g-powers.
fn step_jump(machine: anytype, at: *const Step, jump: Op.Jump) Failure!Next {
    const ac = try machine.cell_at(at.fp, jump.oc);
    const ad = try machine.cell_at(at.fp, jump.od);
    const af = try machine.cell_at(at.fp, jump.of);
    const read_c = try machine.read(ac);
    const condition = try machine.in_k(.jump_condition, read_c.word);
    const read_d = try machine.read(ad);
    const target = try machine.in_k(.jump_target, read_d.word);
    const read_f = try machine.read(af);
    const frame = try machine.in_k(.jump_fp, read_f.word);
    try machine.row_push(.jump, Jrow{
        .pc = at.pc,
        .fp = at.fp,
        .rc = read_c.count,
        .rd = read_d.count,
        .rf = read_f.count,
        .bytecode_read = at.bytecode_read,
    });
    if (condition.word == 0) return .{ .pc = at.pc + 1, .fp = at.fp };
    const prog_count = machine.program.prog.len;
    const pc = try machine.log_below(target, prog_count) orelse {
        return machine.fail(.{ .not_a_g_power = .{ .what = .jump_target, .value = target } });
    };
    const fp = try machine.log(frame) orelse {
        return machine.fail(.{ .not_a_g_power = .{ .what = .jump_fp, .value = frame } });
    };
    assert(pc < prog_count);
    assert(fp < cells_max);
    return .{ .pc = pc, .fp = fp };
}

/// The permutation of the cells read into the cells written. The Keccak reduction proves the
/// output: the run computes it for the later reads.
fn step_keccak(machine: anytype, at: *const Step, keccak_op: *const Op.Keccak) Failure!void {
    const read_cells = verifier_layout.keccak_read_cells;
    const op = isa.KeccakOp.from_op(&.{ .keccak = keccak_op.* });
    var cells: [read_cells]u32 = undefined;
    for (&cells, 0..) |*cell, c| {
        const parts = op.cell_parts(@intCast(c));
        cell.* = try machine.cell_at(try machine.cell_at(at.fp, parts.offset), parts.step);
    }
    var row: Krow = .{
        .pc = at.pc,
        .fp = at.fp,
        .r = @splat(0),
        .bytecode_read = at.bytecode_read,
        .fill = 0,
        .placed = @splat(0),
    };
    var reads: [read_cells]isa.Limbs = undefined;
    for (&reads, cells, 0..) |*read_limbs, cell, c| {
        const access = try machine.read(cell);
        if (access.word.c2 != 0) return machine.fail(.{ .keccak_input = .{ .cell = cell } });
        read_limbs.* = .{ access.word.c0, access.word.c1 };
        row.r[c] = access.count;
    }
    var lanes: keccak.State = undefined;
    switch (isa.keccak.keccak_input(op.flags, &reads)) {
        .ok => |ok| {
            lanes = ok.state;
            row.fill = ok.fill;
        },
        .bad_read => |c| return machine.fail(.{ .keccak_input = .{ .cell = cells[c] } }),
    }
    kernels_keccak.keccak_f(&lanes);
    try keccak_write_outputs(machine, at.fp, &op, &lanes, &row);
    try machine.row_push(.keccak, row);
    assert(op.flags.written() >= 2);
}

fn keccak_write_outputs(
    machine: anytype,
    fp: u32,
    op: *const isa.KeccakOp,
    lanes: *const keccak.State,
    row: *Krow,
) Failure!void {
    const writes = verifier_layout.keccak_read_cells;
    const base = try machine.cell_at(fp, op.out());
    const count = op.flags.written();
    assert(writes + count <= row_cells);
    if (op.flags.place) |o| {
        var out_cells: [3]u32 = undefined;
        var prior: [3]isa.Limbs = undefined;
        for (0..count) |c| {
            out_cells[c] = try machine.cell_at(base, @intCast(c));
            const word = machine.get(out_cells[c]);
            prior[c] = .{ word.c0, word.c1 };
        }
        const placed = isa.keccak.place_value(prior[0..count], lanes, o);
        for (0..count) |j| {
            const word: E = .{ .c0 = placed.cells[j][0], .c1 = placed.cells[j][1], .c2 = 0 };
            row.r[writes + j] = try machine.put_counted(out_cells[j], word);
        }
        row.placed = placed.fills;
    } else {
        const state_words = isa.keccak.cells_of_state(op.flags.out_odd, lanes);
        for (0..count) |j| {
            const cell = try machine.cell_at(base, @intCast(j));
            const word: E = .{ .c0 = state_words[j][0], .c1 = state_words[j][1], .c2 = 0 };
            row.r[writes + j] = try machine.put_counted(cell, word);
        }
    }
}

fn finish(target: *Execution, machine: *const Machine, cycles: u64) void {
    const storage = machine.storage;
    const prog_count = machine.program.prog.len;
    var counts: u32 = machine.counts;
    for (storage.bytecode_count[0..prog_count]) |count| counts = @max(counts, count);
    const used: u64 = machine.used;
    // The memory announced: the least power of two covering every cell the run touched.
    const len = std.math.ceilPowerOfTwoAssert(u64, used);
    assert(len <= storage.cells.len);
    // The memory's pad, unwritten: the cells up to `cleared` are clear already.
    const pad_first = @max(used, machine.cleared);
    if (pad_first < len) @memset(storage.cells[@intCast(pad_first)..@intCast(len)], Cell.unwritten);
    assert(machine.used <= machine.cleared);
    const kept = @min(machine.unconstrained_reads, storage.unconstrained_reads.len);
    const rows = machine.rows;
    target.* = .{
        .mem = .{ .cells = storage.cells[0..@intCast(len)] },
        .cycles = cycles,
        .mem_used = used,
        .unconstrained_reads = storage.unconstrained_reads[0..@intCast(kept)],
        .unconstrained_reads_count = machine.unconstrained_reads,
        .trace = .{
            .xor = storage.xor[0..rows[0]],
            .mul = storage.mul[0..rows[1]],
            .set = storage.set[0..rows[2]],
            .deref = storage.deref[0..rows[3]],
            .jump = storage.jump[0..rows[4]],
            .keccak = storage.keccak[0..rows[5]],
            .bytecode_count = storage.bytecode_count[0..prog_count],
            .counts = @as(u64, counts) + 1,
        },
        .links_peak = machine.links_peak,
        .fault = .{ .pc = 0, .fault = .step_limit },
    };
    assert(target.rows()[0] == rows[0]);
}

// The hints.

fn Payload(comptime kind: RHint.Kind) type {
    comptime assert(@hasField(RHint, @tagName(kind)));
    comptime assert(@typeInfo(@FieldType(RHint, @tagName(kind))) == .@"struct");
    return @FieldType(RHint, @tagName(kind));
}

/// Apply a hint scheduled before an instruction at frame `fp`. Upstream: `apply_hint`.
fn hint_apply(machine: anytype, hint: *const RHint, fp: u32) Failure!void {
    assert(fp < cells_max);
    assert(machine.abandoned() or machine.used >= 2);
    switch (hint.*) {
        .frame_address => |h| try machine.note(try machine.cell_at(fp, h.offset)),
        // A fresh region: write its base `g^next_free` into the pointer cell, once, and reserve
        // `size` cells.
        .alloc => |h| try alloc(machine, try machine.cell_at(fp, h.ptr), h.size),
        .alloc_dyn => |h| try hint_alloc_dyn(machine, fp, h),
        .alloc_frames => |h| try hint_alloc_frames(machine, fp, h),
        .alloc_arm => |h| try hint_alloc_arm(machine, fp, h),
        .cell_address => |h| {
            const cell = try machine.cell_at(fp, h.cell);
            try machine.grow(cell);
            try machine.put(try machine.cell_at(fp, h.ptr), machine.power(cell));
        },
        // Upstream prints the cell to stderr, which changes nothing.
        .print => |h| _ = try machine.cell_at(fp, h.cell),
        .witness_stack => |h| try hint_witness_stack(machine, fp, h),
        .witness_heap => |h| try hint_witness_heap(machine, fp, h),
        .log2_ceil => |h| try hint_log2_ceil(machine, fp, h),
        .bit_decompose => |h| try hint_bit_decompose(machine, fp, h),
        .bit_decompose_exp => |h| try hint_bit_decompose_exp(machine, fp, h),
        .windows_exp => |h| try hint_windows_exp(machine, fp, h),
        .digit_decompose_exp => |h| try hint_digit_decompose_exp(machine, fp, &h),
        .field_limbs => |h| try hint_field_limbs(machine, fp, h),
        .inverse => |h| {
            const value = machine.get(try machine.cell_at(fp, h.value));
            const dst = try machine.cell_at(fp, h.dst);
            try machine.put(dst, if (value.equal(E.zero)) E.zero else value.invert());
        },
    }
}

/// A run-time size is carried in the exponent: the cell holds `g^k`, allocate `k` cells.
fn hint_alloc_dyn(machine: anytype, fp: u32, h: Payload(.alloc_dyn)) Failure!void {
    const size = try machine.in_k(.heap_buf_size, machine.get(try machine.cell_at(fp, h.size)));
    const cells = try machine.log(size) orelse {
        return machine.fail(.{ .not_a_g_power = .{ .what = .heap_buf_size, .value = size } });
    };
    try alloc(machine, try machine.cell_at(fp, h.ptr), cells);
    assert(cells < cells_max);
    assert(machine.next_free >= cells);
}

fn hint_alloc_frames(machine: anytype, fp: u32, h: Payload(.alloc_frames)) Failure!void {
    const end = try machine.in_k(.loop_bound, machine.get(try machine.cell_at(fp, h.end)));
    const span = end.multiply(h.start_inverse);
    const frames = (if (span.word == 0) null else try machine.log(span)) orelse {
        return machine.fail(.{ .not_a_g_power = .{ .what = .loop_bound, .value = span } });
    };
    const count = std.math.mul(u32, h.size, frames) catch return machine.fail(.out_of_memory);
    const cells = std.math.add(u32, count, h.tail) catch return machine.fail(.out_of_memory);
    try alloc(machine, try machine.cell_at(fp, h.ptr), cells);
    assert(frames < cells_max);
}

/// A dispatched call's frame, sized by the arm `m[fp + sel] = g^k` selects.
fn hint_alloc_arm(machine: anytype, fp: u32, h: Payload(.alloc_arm)) Failure!void {
    assert(h.sizes.len >= 1);
    const what: What = .dispatch_selector;
    const selector = try machine.in_k(what, machine.get(try machine.cell_at(fp, h.sel)));
    const arm = try machine.log(selector) orelse {
        return machine.fail(.{ .not_a_g_power = .{ .what = what, .value = selector } });
    };
    if (arm >= h.sizes.len) {
        return machine.fail(.{ .not_a_g_power = .{ .what = what, .value = selector } });
    }
    try alloc(machine, try machine.cell_at(fp, h.ptr), h.sizes[arm]);
    assert(arm < h.sizes.len);
}

/// Stream `name`'s next entry, of `len` values. Upstream: `Stream::pop`.
fn pop(machine: anytype, name: u32, len: u32) Failure![]const E {
    const stream_index = machine.name_streams[name];
    const text = machine.program.name(name);
    if (stream_index == not_a_stream) {
        return machine.fail(.{ .witness = .{ .problem = .missing, .name = text } });
    }
    const stream = &machine.witness[stream_index];
    const next = machine.stream_next[stream_index];
    if (next >= stream.entry_ends.len) return machine.fail(.{ .witness = .{
        .problem = .exhausted,
        .name = text,
        .entry = @as(u64, next) + 1,
        .has = stream.entry_ends.len,
    } });
    const entry = stream.entry(next);
    if (entry.len != len) return machine.fail(.{ .witness = .{
        .problem = .length,
        .name = text,
        .entry = next,
        .has = entry.len,
        .len = len,
    } });
    machine.stream_next[stream_index] = next + 1;
    assert(std.mem.eql(u8, stream.name, text));
    assert(entry.len == len);
    return entry;
}

fn hint_witness_stack(machine: anytype, fp: u32, h: Payload(.witness_stack)) Failure!void {
    const base = try machine.run_at(.{ .base = fp, .offset = h.base, .len = h.len });
    const entry = try pop(machine, h.name, h.len);
    assert(entry.len == h.len);
    for (entry, 0..) |value, k| try machine.put(base + @as(u32, @intCast(k)), value);
    assert(base + h.len <= cells_max);
}

fn hint_witness_heap(machine: anytype, fp: u32, h: Payload(.witness_heap)) Failure!void {
    const pointer = try machine.cell_at(fp, h.ptr);
    const heap = try heap_base(machine, pointer, .witness_heap_pointer);
    const base = try machine.run_at(.{ .base = heap, .offset = h.lo, .len = h.len });
    const entry = try pop(machine, h.name, h.len);
    assert(entry.len == h.len);
    for (entry, 0..) |value, k| try machine.put(base + @as(u32, @intCast(k)), value);
    assert(base + h.len <= cells_max);
}

fn hint_log2_ceil(machine: anytype, fp: u32, h: Payload(.log2_ceil)) Failure!void {
    assert(h.nbits <= 128);
    const base = try bits_base(machine, fp, h.bits, .{
        .len = h.nbits,
        .what = .log2_ceil_pointer,
    });
    var word: u128 = 0;
    for (0..h.nbits) |j| {
        const bit = !machine.get(base + @as(u32, @intCast(j))).equal(E.zero);
        word |= @as(u128, @intFromBool(bit)) << @intCast(j);
    }
    const log: u32 = if (word <= 1) 0 else 128 - @as(u32, @clz(word - 1));
    const dst = try machine.cell_at(fp, h.dst);
    try machine.put(dst, E.from_k(primitives_field.g_pow(@max(log, h.floor))));
    assert(log <= 128);
}

fn hint_bit_decompose(machine: anytype, fp: u32, h: Payload(.bit_decompose)) Failure!void {
    assert(h.nbits <= 192);
    const value = machine.get(try machine.cell_at(fp, h.value));
    const base = try bits_base(machine, fp, h.bits, .{
        .len = h.nbits,
        .what = .decompose_pointer,
    });
    for (0..h.nbits) |j| {
        const bit: u64 = primitives_field.bit_at(value, @intCast(j));
        try machine.put(base + @as(u32, @intCast(j)), .{ .c0 = bit, .c1 = 0, .c2 = 0 });
    }
    assert(base + h.nbits <= cells_max);
}

fn hint_bit_decompose_exp(machine: anytype, fp: u32, h: Payload(.bit_decompose_exp)) Failure!void {
    assert(h.nbits <= isa.dump.exponent_bits_max);
    const what: What = .bits_exponent_value;
    const x = try machine.in_k(what, machine.get(try machine.cell_at(fp, h.value)));
    const n = hints_file.bounded_dlog(machine.gpow, x, h.nbits) orelse {
        return machine.fail(.{ .not_a_g_power = .{ .what = what, .value = x } });
    };
    const base = try bits_base(machine, fp, h.bits, .{
        .len = h.nbits,
        .what = .bits_exponent_pointer,
    });
    for (0..h.nbits) |j| {
        const bit: u64 = @intCast((n >> @intCast(j)) & 1);
        try machine.put(base + @as(u32, @intCast(j)), .{ .c0 = bit, .c1 = 0, .c2 = 0 });
    }
    assert(n < @as(u128, 1) << 64);
}

fn hint_windows_exp(machine: anytype, fp: u32, h: Payload(.windows_exp)) Failure!void {
    assert(@as(u64, h.start) + @as(u64, h.width) * h.count <= 192);
    assert(h.width <= 16);
    const value = machine.get(try machine.cell_at(fp, h.value));
    const base = try bits_base(machine, fp, h.dest, .{
        .len = h.at +| h.count,
        .what = .windows_pointer,
    });
    for (0..h.count) |i| {
        var window: u64 = 0;
        for (0..h.width) |j| {
            const bit: u64 = primitives_field.bit_at(value, @intCast(h.start + i * h.width + j));
            window |= bit << @intCast(j);
        }
        const cell = base + h.at + @as(u32, @intCast(i));
        try machine.put(cell, E.from_k(primitives_field.g_pow(window)));
    }
}

fn hint_digit_decompose_exp(
    machine: anytype,
    fp: u32,
    h: *const Payload(.digit_decompose_exp),
) Failure!void {
    assert(h.digit_bits >= 1);
    assert(h.digit_bits <= 16);
    const value = machine.get(try machine.cell_at(fp, h.value));
    const x = try machine.in_k(.digits_exponent_value, value);
    const n = hints_file.bounded_dlog(machine.gpow, x, h.nbits) orelse return machine.fail(.{
        .not_a_g_power = .{ .what = .digits_exponent_value, .value = x },
    });
    const start_digit: u64 = if (h.start_cell) |cell| start: {
        const what: What = .digits_exponent_start;
        const y = try machine.in_k(what, machine.get(try machine.cell_at(fp, cell)));
        const s = hints_file.bounded_dlog(machine.gpow, y, 7) orelse {
            return machine.fail(.{ .not_a_g_power = .{ .what = what, .value = y } });
        };
        break :start @intCast(s);
    } else h.start;
    const base = try bits_base(machine, fp, h.dst, .{
        .len = h.ndigits,
        .what = .digits_exponent_pointer,
    });
    const mask: u128 = (@as(u128, 1) << @intCast(h.digit_bits)) - 1;
    for (0..h.ndigits) |j| {
        const at = start_digit + @as(u64, h.digit_bits) * j;
        const digit: u64 = if (at >= 128) 0 else @intCast((n >> @intCast(at)) & mask);
        try machine.put(base + @as(u32, @intCast(j)), E.from_k(primitives_field.g_pow(digit)));
    }
}

fn hint_field_limbs(machine: anytype, fp: u32, h: Payload(.field_limbs)) Failure!void {
    assert(h.len >= 1);
    assert(h.len <= 3);
    const value = machine.get(try machine.cell_at(fp, h.value));
    const limbs = [3]u64{ value.c0, value.c1, value.c2 };
    const base = try machine.run_at(.{ .base = fp, .offset = h.base, .len = h.len });
    for (limbs[0..h.len], 0..) |limb, j| {
        try machine.put(base + @as(u32, @intCast(j)), .{ .c0 = limb, .c1 = 0, .c2 = 0 });
    }
}
