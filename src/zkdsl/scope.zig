//! What a name means here, and the cells the lowering has already set: the state a runtime
//! branch may not have run, which reverts at the join. Upstream clones the scope at a branch and
//! restores the clone; here every write is journaled and `restore` undoes the writes since a
//! mark, which is the same thing.
//!
//! An `@inline` body sees only its own names. Upstream takes the name map and puts it back after;
//! here names are keyed by the inline depth too, and the body's are undone at its end.
//!
//! Upstream: `Scope`, `Binding`, `Bound` and `GAddr` of `crates/zkdsl_compiler/src/lower.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const field = @import("../field.zig");
const ast = @import("ast.zig");
const ir = @import("ir.zig");
const map_file = @import("map.zig");
const assert = stdx.assert;
const E = field.E;
const Sym = ast.Sym;
const Off = ir.Off;

/// A run of frame cells `addr(sb)` named: its first cell and its length.
pub const Run = struct { start: Off, len: u32 };

/// `pointer(base) * g^exp`, or the constant `g^exp` without a base. Upstream: `GAddr`.
pub const GAddr = struct {
    base: ?Off,
    exp: u128,
    run: ?Run,
};

/// What a name is bound to. Upstream: `Binding`.
pub const Binding = union(enum) {
    scalar: Off,
    stack: struct { base: Off, size: u32 },
    gaddr: GAddr,
    fconst: E,
};

/// A binding with its optional compile-time integer reading. Upstream: `Bound`.
pub const Bound = struct {
    value: Binding,
    int: ?u128,
};

/// The two pure operations worth interning. Upstream: `PureOp`.
pub const PureOp = enum(u1) { xor, mul };

pub const MatEntry = struct { exp: u128, cell: Off, previous: u32 };
const no_entry = std.math.maxInt(u32);

/// A point to restore the scope to.
pub const Mark = struct {
    names: u32,
    pure: u32,
    loads: u32,
    consts: u32,
    mats: u32,
    mat_entries: u32,
    self_fp_off: ?Off,
    keccak_pad: ?Off,
};

/// The sizes of a scope.
pub const Limits = struct {
    entries_max: u32,
    journal_max: u32,
};

pub const Scope = struct {
    names: map_file.Journaled(u64, Bound),
    pure_cells: map_file.Journaled(u128, Off),
    load_cells: map_file.Journaled(u64, Off),
    const_cells: map_file.Journaled(u128, Off),
    /// A shifted pointer's base cell to the newest of its materialized steps, which chain back.
    mat_heads: map_file.Journaled(u64, u32),
    mat_entries: ast.Stack(MatEntry),
    self_fp_off: ?Off,
    keccak_pad: ?Off,
    /// The depth of `@inline` expansion: the names of depth `depth` are the visible ones.
    depth: u32,

    pub fn init(
        target: *Scope,
        allocator: std.mem.Allocator,
        limits: Limits,
        exhausted: *map_file.Exhausted,
    ) error{OutOfMemory}!void {
        assert(@intFromPtr(target) != 0);
        inline for (.{
            .{ "names", "scope_names_max" },
            .{ "pure_cells", "scope_cells_max" },
            .{ "load_cells", "scope_cells_max" },
            .{ "const_cells", "scope_cells_max" },
            .{ "mat_heads", "scope_cells_max" },
        }) |entry| {
            try @field(target, entry[0]).init(allocator, .{
                .count_max = limits.entries_max,
                .journal_max = limits.journal_max,
                .limit = entry[1],
                .journal_limit = "scope_journal_max",
                .exhausted = exhausted,
            });
        }
        try target.mat_entries.init(allocator, .{
            .count_max = limits.journal_max,
            .limit = "scope_journal_max",
            .exhausted = exhausted,
        });
        target.clear();
        assert(target.depth == 0);
    }

    pub fn clear(scope: *Scope) void {
        assert(scope.mat_entries.count <= scope.mat_entries.items.len);
        inline for (.{ "names", "pure_cells", "load_cells", "const_cells", "mat_heads" }) |name| {
            @field(scope, name).clear();
        }
        scope.mat_entries.truncate(0);
        scope.self_fp_off = null;
        scope.keccak_pad = null;
        scope.depth = 0;
        assert(scope.names.map.count == 0);
    }

    pub fn mark(scope: *Scope) Mark {
        assert(scope.mat_entries.count <= scope.mat_entries.items.len);
        assert(scope.depth < 1 << 16);
        return .{
            .names = scope.names.mark(),
            .pure = scope.pure_cells.mark(),
            .loads = scope.load_cells.mark(),
            .consts = scope.const_cells.mark(),
            .mats = scope.mat_heads.mark(),
            .mat_entries = scope.mat_entries.count,
            .self_fp_off = scope.self_fp_off,
            .keccak_pad = scope.keccak_pad,
        };
    }

    /// Upstream: `self.scope = saved_scope`.
    pub fn restore(scope: *Scope, at: Mark) void {
        scope.names.restore(at.names);
        scope.pure_cells.restore(at.pure);
        scope.load_cells.restore(at.loads);
        scope.const_cells.restore(at.consts);
        scope.mat_heads.restore(at.mats);
        scope.mat_entries.truncate(at.mat_entries);
        scope.self_fp_off = at.self_fp_off;
        scope.keccak_pad = at.keccak_pad;
        assert(scope.names.position() == at.names);
        assert(scope.const_cells.position() == at.consts);
    }

    fn name_key(scope: *const Scope, name: Sym) u64 {
        assert(scope.depth < 1 << 31);
        assert(@bitSizeOf(Sym) == 32);
        return @as(u64, scope.depth) << 32 | name;
    }

    pub fn bound(scope: *const Scope, name: Sym) ?Bound {
        assert(scope.mat_entries.count <= scope.mat_entries.items.len);
        const result = scope.names.get(scope.name_key(name));
        assert(scope.names.map.count <= scope.names.map.count_max);
        return result;
    }

    pub fn put_name(scope: *Scope, name: Sym, value: Bound) map_file.Error!void {
        try scope.names.put(scope.name_key(name), value);
        assert(scope.bound(name) != null);
        assert(scope.names.map.count > 0);
    }

    /// Upstream: `Scope::stack`.
    pub fn stack(scope: *const Scope, name: Sym) ?Binding {
        assert(scope.mat_entries.count <= scope.mat_entries.items.len);
        const b = scope.bound(name) orelse return null;
        if (b.value != .stack) return null;
        assert(b.value == .stack);
        return b.value;
    }

    /// Upstream: `Scope::int`.
    pub fn int(scope: *const Scope, name: Sym) ?u128 {
        assert(scope.mat_entries.count <= scope.mat_entries.items.len);
        const b = scope.bound(name) orelse return null;
        assert(scope.depth < 1 << 31);
        return b.int;
    }

    pub fn pure_key(op: PureOp, a: Off, b: Off) u128 {
        const low = @min(a, b);
        const high = @max(a, b);
        assert(low <= high);
        return @as(u128, @backingInt(op)) << 64 | @as(u128, low) << 32 | high;
    }

    pub fn const_key(value: E) u128 {
        const result = @as(u128, value.c1) << 64 | value.c0;
        assert(@as(u64, @truncate(result)) == value.c0);
        return result;
    }

    pub fn load_key(o1: Off, o2: u32) u64 {
        const result = @as(u64, o1) << 32 | o2;
        assert(@as(u32, @truncate(result)) == o2);
        return result;
    }

    /// Upstream: `mat_cells.entry(c).or_default().push((exp, o))`.
    pub fn push_mat(scope: *Scope, base: Off, exp: u128, cell: Off) map_file.Error!void {
        assert(scope.mat_entries.count <= scope.mat_entries.items.len);
        const previous = scope.mat_heads.get(base) orelse no_entry;
        const index = scope.mat_entries.count;
        try scope.mat_entries.push(.{ .exp = exp, .cell = cell, .previous = previous });
        try scope.mat_heads.put(base, index);
        assert(scope.mat_heads.get(base).? == index);
    }

    /// The materialized steps of `base`, newest first, through `next_mat`.
    pub fn first_mat(scope: *const Scope, base: Off) ?u32 {
        assert(scope.mat_entries.count <= scope.mat_entries.items.len);
        const head = scope.mat_heads.get(base) orelse return null;
        assert(head < scope.mat_entries.count);
        return head;
    }

    pub fn next_mat(scope: *const Scope, index: u32) ?u32 {
        assert(scope.mat_entries.count <= scope.mat_entries.items.len);
        const previous = scope.mat_entries.items[index].previous;
        if (previous == no_entry) return null;
        assert(previous < index);
        return previous;
    }

    pub fn mat(scope: *const Scope, index: u32) MatEntry {
        assert(index < scope.mat_entries.count);
        assert(scope.mat_entries.count <= scope.mat_entries.items.len);
        return scope.mat_entries.items[index];
    }

    pub fn find_mat(scope: *const Scope, base: Off, exp: u128) ?Off {
        assert(scope.mat_entries.count <= scope.mat_entries.items.len);
        var cursor = scope.first_mat(base);
        while (cursor) |index| : (cursor = scope.next_mat(index)) {
            const entry = scope.mat(index);
            if (entry.exp == exp) return entry.cell;
        }
        return null;
    }
};
