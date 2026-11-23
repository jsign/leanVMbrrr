//! The guest's claim pool and its coordinate terms, over the bus blocks' coordinates.
//!
//! The guest's bus arrays follow the stable prover's coordinates term by term. The verifier's
//! tables (`src/verifier/layout.zig`) hold the same tuples only as forms over their monomials,
//! which merge two terms of one monomial and do not tell a sum of one term from the term. So the
//! tables' flushes are written here again, each coordinate as upstream builds it, and a test holds
//! them to the verifier's forms.
//!
//! Upstream: `crates/aggregation/src/claim_pool.rs`. The coordinates: `Coord`, `Block` and
//! `coord_at` of `crates/stable_prover/lean_vm_core/src/leaf.rs`, and `FlushBuilder`, the tables'
//! `flushes`, `arith_result`, `deref_store`, `layout_limb` and `KECCAK_CELLS` of
//! `crates/stable_prover/lean_vm_core/src/tables.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const field = @import("../field.zig");
const primitives_field = @import("../primitives/field.zig");
const verifier_layout = @import("../verifier/layout.zig");
const vm_layout = @import("../vm/layout.zig");
const leaf = @import("../prover/leaf.zig");
const cells = @import("cells.zig");
const assert = stdx.assert;
const K = field.K;
const E = field.E;
const KappaSource = vm_layout.KappaSource;

const bus_slots = constants.bus_slots;
const tables_count = verifier_layout.tables_count;
const global_column_bases = verifier_layout.global_column_bases;
const table_widths = verifier_layout.table_widths;
const keccak_cells = verifier_layout.keccak_cells;

/// The most atoms a sum has: DEREF's stored low limb.
pub const sum_atoms_max = 5;
/// The bus blocks: the three sides' (push, pull, count).
pub const blocks_max = vm_layout.blocks_max;
/// The most coordinates every bus block has together.
pub const coords_max = 768;
/// The framework claims the boundary blocks raise at most, one per committed column they name.
pub const framework_claims_max = leaf.claims_max;
/// The pool: the framework claims, every table column, and the two memory limbs.
pub const pool_max = framework_claims_max + verifier_layout.table_columns_count + 2;
/// The most terms a coordinate's difference from another has: a constant, then a term per atom.
pub const difference_terms_max = 1 + 2 * sum_atoms_max;

/// The guest's `COORD_KIND_*` code of a coordinate (`guests/lean_ethereum.py`), shared by its
/// `COORD_TYPE` and `TERM_TYPE` arrays. Upstream: `coord_kind`, over `Coord`'s variants.
pub const Kind = enum(u32) {
    constant = 0, // Upstream: Const.
    column = 1, // Upstream: Col.
    column_scaled = 2, // Upstream: GCol.
    index = 3,
    public = 4,
    product = 5, // Upstream: Prod.
    sum = 6,
};

/// A coordinate that is not a sum. Upstream: the variants of `Coord` but `Sum`.
pub const Atom = union(enum) {
    /// A domain separator, an opcode, the seed count one. Upstream: `Const`.
    constant: K,
    /// A committed column, `col[z]`. Upstream: `Col`.
    column: u32,
    /// `g^exponent col[z]`: a count's increment, the fall-through pc. Upstream: `GCol`.
    column_scaled: Scaled,
    /// `g^exponent col_a[z] col_b[z]`: an address `fp g^o`. Upstream: `Prod`.
    product: Product,
    /// The index column `g^z`. Upstream: `Index`.
    index,
    /// Column `slot` of the stacked bytecode. Upstream: `Public`.
    public: u32,

    pub const Scaled = struct { column: u32, exponent: u32 };
    pub const Product = struct { a: u32, b: u32, exponent: u32 };
};

/// One coordinate of a bus tuple: an atom, or a sum of atoms, which is a sum even of one atom.
/// Upstream: `Coord`, whose `Sum` holds only atoms.
pub const Coord = struct {
    atoms: [sum_atoms_max]Atom,
    count: u32,
    sum: bool,

    pub fn of(atom: Atom) Coord {
        var result: Coord = .{ .atoms = undefined, .count = 1, .sum = false };
        result.atoms[0] = atom;
        assert(result.count == 1);
        assert(!result.sum);
        return result;
    }

    pub fn sum_of(atoms: []const Atom) Coord {
        assert(atoms.len >= 1);
        assert(atoms.len <= sum_atoms_max);
        var result: Coord = .{ .atoms = undefined, .count = @intCast(atoms.len), .sum = true };
        @memcpy(result.atoms[0..atoms.len], atoms);
        return result;
    }

    pub fn slice(coord: *const Coord) []const Atom {
        assert(coord.count >= 1);
        assert(coord.count <= sum_atoms_max);
        if (!coord.sum) assert(coord.count == 1);
        return coord.atoms[0..coord.count];
    }
};

fn atom_kind(atom: Atom) Kind {
    return switch (atom) {
        .constant => .constant,
        .column => .column,
        .column_scaled => .column_scaled,
        .product => .product,
        .index => .index,
        .public => .public,
    };
}

/// Upstream: `coord_kind`.
pub fn coord_kind(coord: *const Coord) Kind {
    const atoms = coord.slice();
    assert(atoms.len >= 1);
    if (coord.sum) return .sum;
    const result = atom_kind(atoms[0]);
    assert(result != .sum);
    return result;
}

/// The scalar an atom carries beside its columns: the constant itself, or the `g^k` a scaled
/// column or a product takes. Zero for every other kind.
fn atom_scale(atom: Atom) E {
    return switch (atom) {
        .constant => |value| E.from_k(value),
        .column_scaled => |scaled| cells.count(scaled.exponent),
        .product => |product| cells.count(product.exponent),
        .column, .index, .public => E.zero,
    };
}

/// The scalar a coordinate carries beside its columns, zero for a sum. Upstream: `coord_scale`.
pub fn coord_scale(coord: *const Coord) E {
    const atoms = coord.slice();
    assert(atoms.len >= 1);
    if (coord.sum) return E.zero;
    const result = atom_scale(atoms[0]);
    if (atoms[0] == .column) assert(result.equal(E.zero));
    return result;
}

/// One term of the guest's `TERM_*` arrays: its kind, its constant, and its columns local to its
/// table. Upstream: `Term`.
pub const Term = struct { kind: Kind, constant: u128, column_a: u32, column_b: u32 };

/// One table-block coordinate flattened into the guest's terms, in local column indices: a sum's
/// atoms are its terms, and every other kind is one term. Returns how many it wrote. Upstream:
/// `push_coord_terms`.
pub fn coord_terms(coord: *const Coord, base: u32, target: []Term) u32 {
    const atoms = coord.slice();
    assert(target.len >= atoms.len);
    for (atoms, target[0..atoms.len]) |atom, *term| {
        // A table's bus block carries no virtual coordinate.
        assert(atom != .index);
        assert(atom != .public);
        const columns: [2]u32 = switch (atom) {
            .constant => .{ 0, 0 },
            .column => |column| .{ column - base, 0 },
            .column_scaled => |scaled| .{ scaled.column - base, 0 },
            .product => |product| .{ product.a - base, product.b - base },
            .index, .public => unreachable,
        };
        term.* = .{
            .kind = atom_kind(atom),
            .constant = primitives_field.to_u128(atom_scale(atom)),
            .column_a = columns[0],
            .column_b = columns[1],
        };
    }
    return @intCast(atoms.len);
}

/// A term of a merged difference, keyed as upstream's map orders it: by kind, then columns.
const Merged = struct { kind: Kind, column_a: u32, column_b: u32, constant: u128 };

fn merged_less(_: void, a: Merged, b: Merged) bool {
    assert(a.kind != .sum);
    assert(b.kind != .sum);
    if (a.kind != b.kind) return @backingInt(a.kind) < @backingInt(b.kind);
    if (a.column_a != b.column_a) return a.column_a < b.column_a;
    return a.column_b < b.column_b;
}

/// The terms of `a + b` (characteristic 2), merged: constants summed, the scales of one column or
/// one column product summed, and whatever sums to zero dropped. Returns how many it wrote.
/// Upstream: `coord_difference`.
pub fn coord_difference(terms: struct { a: []const Term, b: []const Term }, target: []Term) u32 {
    assert(terms.a.len + terms.b.len <= 2 * sum_atoms_max);
    assert(target.len >= difference_terms_max);
    const one = primitives_field.to_u128(E.one);
    var constant: u128 = 0;
    var scaled: [2 * sum_atoms_max]Merged = undefined;
    var scaled_count: u32 = 0;
    for ([2][]const Term{ terms.a, terms.b }) |side| {
        for (side) |term| {
            const key: Merged = switch (term.kind) {
                .constant => {
                    constant ^= term.constant;
                    continue;
                },
                .column => .{
                    .kind = .column_scaled,
                    .column_a = term.column_a,
                    .column_b = 0,
                    .constant = one,
                },
                .column_scaled => .{
                    .kind = .column_scaled,
                    .column_a = term.column_a,
                    .column_b = 0,
                    .constant = term.constant,
                },
                else => .{
                    .kind = term.kind,
                    .column_a = @min(term.column_a, term.column_b),
                    .column_b = @max(term.column_a, term.column_b),
                    .constant = term.constant,
                },
            };
            scaled_count = scaled_add(&scaled, scaled_count, key);
        }
    }
    std.mem.sort(Merged, scaled[0..scaled_count], {}, merged_less);
    var count: u32 = 0;
    if (constant != 0) {
        target[0] = .{ .kind = .constant, .constant = constant, .column_a = 0, .column_b = 0 };
        count = 1;
    }
    for (scaled[0..scaled_count]) |entry| {
        if (entry.constant == 0) continue;
        const merged_one = entry.kind == .column_scaled and entry.constant == one;
        target[count] = .{
            .kind = if (merged_one) .column else entry.kind,
            .constant = entry.constant,
            .column_a = entry.column_a,
            .column_b = entry.column_b,
        };
        count += 1;
    }
    assert(count <= difference_terms_max);
    return count;
}

/// `key`'s constant added to the entry of its key, or `key` as a new entry.
fn scaled_add(scaled: *[2 * sum_atoms_max]Merged, count: u32, key: Merged) u32 {
    assert(count <= scaled.len);
    for (scaled[0..count]) |*entry| {
        if (entry.kind != key.kind) continue;
        if (entry.column_a != key.column_a or entry.column_b != key.column_b) continue;
        entry.constant ^= key.constant;
        return count;
    }
    assert(count < scaled.len);
    scaled[count] = key;
    return count + 1;
}

/// A bus block: `2^kappa` rows, each a tuple of coordinates. Upstream: `Block`.
pub const Block = struct {
    kappa: u32,
    /// The table whose flush this is, null for a boundary block. Upstream: `owner`.
    owner: ?u32,
    coords_start: u32,
    coords_count: u32,
};

/// The bus blocks with upstream's coordinates, side after side (push, pull, count), as
/// `layout_of` builds them. Upstream: the `Block`s of `Layout`'s `push`, `pull` and `count`.
pub const Blocks = struct {
    blocks: [blocks_max]Block,
    blocks_count: u32,
    coords: [coords_max]Coord,
    /// Each coordinate's value on its table's padding row, which the guest's padding term reads.
    /// A boundary block has none. Upstream: `Block::padding`.
    padding: [coords_max]u64,
    coords_count: u32,

    /// The blocks of `layout`, whose kappas they take: a table's flushes as `tables.rs` writes
    /// them, the boundary blocks as the layout has them.
    pub fn init(target: *Blocks, layout: *const vm_layout.Layout) void {
        target.blocks_count = 0;
        target.coords_count = 0;
        target.side_append(layout, .push);
        target.side_append(layout, .pull);
        for (&verifier_layout.tables, 0..) |*table, owner| {
            for (table.count_columns) |local| {
                target.table_append(@intCast(owner), &.{.of(.{ .column = local })});
            }
        }
        assert(target.blocks_count == blocks_max);
        const sides = [3][]const vm_layout.Block{ &layout.push, &layout.pull, &layout.count };
        var index: u32 = 0;
        for (sides) |side| {
            for (side) |*block| {
                target.blocks[index].kappa = block.kappa;
                target.check(index, block);
                index += 1;
            }
        }
        assert(index == blocks_max);
    }

    pub fn slice(blocks: *const Blocks) []const Block {
        assert(blocks.blocks_count <= blocks_max);
        assert(blocks.coords_count <= coords_max);
        return blocks.blocks[0..blocks.blocks_count];
    }

    pub fn coords_of(blocks: *const Blocks, block: *const Block) []const Coord {
        assert(block.coords_start + block.coords_count <= blocks.coords_count);
        assert(block.coords_count <= bus_slots);
        return blocks.coords[block.coords_start..][0..block.coords_count];
    }

    /// A block's padding tuple: empty for a boundary block. Upstream: `Block::padding`.
    pub fn padding_of(blocks: *const Blocks, block: *const Block) []const u64 {
        assert(block.coords_start + block.coords_count <= blocks.coords_count);
        if (block.owner == null) return &.{};
        assert(block.coords_count >= 1);
        return blocks.padding[block.coords_start..][0..block.coords_count];
    }

    /// A side's boundary blocks, as the layout has them, then every table's flushes.
    fn side_append(target: *Blocks, layout: *const vm_layout.Layout, side: Side) void {
        const blocks = if (side == .push) &layout.push else &layout.pull;
        for (blocks[0..vm_layout.boundary_blocks_count]) |*block| {
            target.boundary_append(block.tuple.boundary.slice());
        }
        const first = target.blocks_count;
        for (0..tables_count) |owner| {
            const builder: FlushBuilder = .{
                .blocks = target,
                .side = side,
                .owner = @intCast(owner),
            };
            builder.flushes();
        }
        assert(target.blocks_count - first == verifier_layout.push_blocks_count);
        assert(target.blocks_count % vm_layout.side_blocks_count == 0);
    }

    fn boundary_append(target: *Blocks, coordinates: []const vm_layout.Coordinate) void {
        assert(coordinates.len <= bus_slots);
        assert(target.coords_count + coordinates.len <= coords_max);
        const start = target.coords_count;
        for (coordinates) |coordinate| {
            const atom: Atom = switch (coordinate) {
                .constant => |value| .{ .constant = value },
                .column => |column| .{ .column = column },
                .index => .index,
                .public => |slot| .{ .public = slot },
            };
            target.coords[target.coords_count] = .of(atom);
            target.padding[target.coords_count] = 0;
            target.coords_count += 1;
        }
        target.block_append(.{
            .kappa = 0,
            .owner = null,
            .coords_start = start,
            .coords_count = @intCast(coordinates.len),
        });
    }

    /// A table's block, from its coordinates over the table's local columns: each coordinate at
    /// the table's padding row, then offset to the global columns. Upstream: `table_block`.
    fn table_append(target: *Blocks, owner: u32, coords: []const Coord) void {
        assert(owner < tables_count);
        assert(coords.len <= bus_slots);
        assert(target.coords_count + coords.len <= coords_max);
        const start = target.coords_count;
        const row = verifier_layout.tables[owner].padding;
        for (coords) |*coord| {
            target.padding[target.coords_count] = coord_at(coord, row).word;
            target.coords[target.coords_count] = offset_coord(coord, global_column_bases[owner]);
            target.coords_count += 1;
        }
        target.block_append(.{
            .kappa = 0,
            .owner = owner,
            .coords_start = start,
            .coords_count = @intCast(coords.len),
        });
    }

    fn block_append(target: *Blocks, block: Block) void {
        assert(target.blocks_count < blocks_max);
        assert(block.coords_start + block.coords_count == target.coords_count);
        target.blocks[target.blocks_count] = block;
        target.blocks_count += 1;
    }

    /// The block is the layout's: the same owner, and as many coordinates.
    fn check(blocks: *const Blocks, index: u32, block: *const vm_layout.Block) void {
        const own = &blocks.blocks[index];
        switch (block.tuple) {
            .boundary => |*boundary| {
                assert(own.owner == null);
                assert(own.coords_count == boundary.count);
            },
            .flush => |flush| {
                assert(own.owner.? == flush.owner);
                assert(own.coords_count == flush.tuple.len);
            },
        }
    }
};

/// A table coordinate's value on a row whose local columns are `row`. Upstream: `coord_at`.
fn coord_at(coord: *const Coord, row: []const E) K {
    assert(row.len >= 1);
    assert(row.len <= verifier_layout.table_width_max);
    var result = K.zero;
    for (coord.slice()) |atom| {
        const value: K = switch (atom) {
            .constant => |value| value,
            .column => |column| row_value(row, column),
            .column_scaled => |scaled| primitives_field.g_pow(scaled.exponent)
                .multiply(row_value(row, scaled.column)),
            .product => |product| primitives_field.g_pow(product.exponent)
                .multiply(row_value(row, product.a)).multiply(row_value(row, product.b)),
            .index, .public => unreachable,
        };
        result = result.add(value);
    }
    return result;
}

fn row_value(row: []const E, column: u32) K {
    assert(column < row.len);
    // A padding row lies in K.
    assert(row[column].c1 == 0);
    return .{ .word = row[column].c0 };
}

/// A table's coordinate over its local columns, offset to the global ones. Upstream:
/// `offset_coord`.
fn offset_coord(coord: *const Coord, base: u32) Coord {
    assert(base >= verifier_layout.global_columns_count);
    var result = coord.*;
    for (result.atoms[0..result.count]) |*atom| {
        switch (atom.*) {
            .column => |*column| column.* += base,
            .column_scaled => |*scaled| scaled.column += base,
            .product => |*product| {
                product.a += base;
                product.b += base;
            },
            .constant, .index, .public => {},
        }
    }
    assert(result.count == coord.count);
    return result;
}

const Side = enum { push, pull };

fn constant_coord(word: u64) Coord {
    const result: Coord = .of(.{ .constant = .{ .word = word } });
    assert(result.atoms[0].constant.word == word);
    return result;
}

fn column_coord(column: u32) Coord {
    assert(column < verifier_layout.table_width_max);
    return .of(.{ .column = column });
}

fn scaled_coord(scaled: Atom.Scaled) Coord {
    assert(scaled.column < verifier_layout.table_width_max);
    return .of(.{ .column_scaled = scaled });
}

fn product_coord(product: Atom.Product) Coord {
    assert(product.a < verifier_layout.table_width_max);
    assert(product.b < verifier_layout.table_width_max);
    return .of(.{ .product = product });
}

/// One side of a table's bus flushes, in the table's local columns, appended to `blocks`. The
/// push and pull of a memory-checked entry differ only by the count: the push carries `g count`.
/// Upstream: `FlushBuilder`, which collects both sides at once.
const FlushBuilder = struct {
    blocks: *Blocks,
    side: Side,
    owner: u32,

    fn flushes(builder: *const FlushBuilder) void {
        assert(builder.owner < tables_count);
        const first = builder.blocks.blocks_count;
        switch (builder.owner) {
            verifier_layout.op_xor => flushes_arith(builder, true),
            verifier_layout.op_mul => flushes_arith(builder, false),
            verifier_layout.op_set => flushes_set(builder),
            verifier_layout.op_deref => flushes_deref(builder),
            verifier_layout.op_jump => flushes_jump(builder),
            verifier_layout.op_keccak => flushes_keccak(builder),
            else => unreachable,
        }
        const count = builder.blocks.blocks_count - first;
        assert(count == verifier_layout.tables[builder.owner].push.len);
    }

    fn pair(builder: *const FlushBuilder, tuples: struct {
        push: []const Coord,
        pull: []const Coord,
    }) void {
        assert(tuples.push.len == tuples.pull.len);
        assert(tuples.push.len <= bus_slots);
        const tuple = if (builder.side == .push) tuples.push else tuples.pull;
        builder.blocks.table_append(builder.owner, tuple);
    }

    /// Fall-through state step: the next pc is `g pc`, fp unchanged. Upstream: `state_step`.
    fn state_step(builder: *const FlushBuilder, state: struct { pc: u32, fp: u32 }) void {
        assert(state.pc != state.fp);
        assert(state.fp < verifier_layout.table_width_max);
        builder.state_derived(.{
            .pc = state.pc,
            .fp = state.fp,
            .next_pc = scaled_coord(.{ .column = state.pc, .exponent = 1 }),
            .next_fp = column_coord(state.fp),
        });
    }

    /// A state transition the row derives: push the next state, pull `(pc, fp)`. Upstream:
    /// `state_derived`.
    fn state_derived(builder: *const FlushBuilder, state: struct {
        pc: u32,
        fp: u32,
        next_pc: Coord,
        next_fp: Coord,
    }) void {
        assert(state.pc != state.fp);
        const separator = constant_coord(verifier_layout.sep_state.c0);
        assert(verifier_layout.sep_state.c1 == 0);
        builder.pair(.{
            .push = &.{ separator, state.next_pc, state.next_fp },
            .pull = &.{ separator, column_coord(state.pc), column_coord(state.fp) },
        });
    }

    /// A bytecode read at `pc`: the program tuple, the execution count advanced by `g` on the push
    /// side. Upstream: `bytecode`.
    fn bytecode(builder: *const FlushBuilder, read: struct {
        pc: u32,
        count: u32,
        opcode: u32,
        operands: []const Coord,
    }) void {
        assert(read.operands.len <= bus_slots - 4);
        assert(read.opcode < tables_count);
        var push: [bus_slots]Coord = undefined;
        var pull: [bus_slots]Coord = undefined;
        push[0..4].* = .{
            constant_coord(verifier_layout.sep_bytecode.c0),
            column_coord(read.pc),
            scaled_coord(.{ .column = read.count, .exponent = 1 }),
            constant_coord(primitives_field.g_pow(read.opcode).word),
        };
        pull[0..4].* = push[0..4].*;
        pull[2] = column_coord(read.count);
        @memcpy(push[4..][0..read.operands.len], read.operands);
        @memcpy(pull[4..][0..read.operands.len], read.operands);
        const length = 4 + read.operands.len;
        builder.pair(.{ .push = push[0..length], .pull = pull[0..length] });
    }

    /// The word at `address`, two value coordinates, the cell's count advanced by `g` on the
    /// push side. Upstream: `memory_coords`.
    fn memory_coords(builder: *const FlushBuilder, access: struct {
        address: Coord,
        count: u32,
        values: [2]Coord,
    }) void {
        assert(access.count < verifier_layout.table_width_max);
        assert(access.address.count == 1);
        builder.memory_pushing(.{
            .counter = scaled_coord(.{ .column = access.count, .exponent = 1 }),
            .address = access.address,
            .count = access.count,
            .values = access.values,
        });
    }

    /// `memory_coords` when the column `flag` is 1: the push's counter is
    /// `count (1 + flag (g + 1))`. Upstream: `memory_coords_if`.
    fn memory_coords_if(builder: *const FlushBuilder, access: struct {
        flag: u32,
        address: Coord,
        count: u32,
        values: [2]Coord,
    }) void {
        assert(access.flag != access.count);
        assert(access.address.count == 1);
        const counter = Coord.sum_of(&.{
            .{ .column = access.count },
            .{ .product = .{ .a = access.flag, .b = access.count, .exponent = 1 } },
            .{ .product = .{ .a = access.flag, .b = access.count, .exponent = 0 } },
        });
        builder.memory_pushing(.{
            .counter = counter,
            .address = access.address,
            .count = access.count,
            .values = access.values,
        });
    }

    /// Upstream: `memory_pushing`.
    fn memory_pushing(builder: *const FlushBuilder, access: struct {
        counter: Coord,
        address: Coord,
        count: u32,
        values: [2]Coord,
    }) void {
        assert(access.count < verifier_layout.table_width_max);
        const separator = constant_coord(verifier_layout.sep_mem.c0);
        assert(verifier_layout.sep_mem.c1 == 0);
        const values = access.values;
        builder.pair(.{
            .push = &.{ separator, access.address, access.counter, values[0], values[1] },
            .pull = &.{
                separator,
                access.address,
                column_coord(access.count),
                values[0],
                values[1],
            },
        });
    }

    /// The two-limb word at `address`. Upstream: `memory`.
    fn memory(builder: *const FlushBuilder, access: struct {
        address: Coord,
        count: u32,
        low: u32,
        high: u32,
    }) void {
        assert(access.low != access.high);
        assert(access.low != access.count);
        builder.memory_coords(.{
            .address = access.address,
            .count = access.count,
            .values = .{ column_coord(access.low), column_coord(access.high) },
        });
    }

    /// A word a single K column carries: its high limb is zero. Upstream: `memory_k`.
    fn memory_k(builder: *const FlushBuilder, access: struct {
        address: Coord,
        count: u32,
        value: u32,
    }) void {
        assert(access.value != access.count);
        assert(access.address.count == 1);
        builder.memory_coords(.{
            .address = access.address,
            .count = access.count,
            .values = .{ column_coord(access.value), constant_coord(0) },
        });
    }
};

/// The local columns of `XOR` and `MUL`. Upstream: `mod arith`.
const arith = struct {
    const pc = 0;
    const fp = 1;
    const oa = 2;
    const ob = 3;
    const oc = 4;
    const va_lo = 5;
    const va_hi = 6;
    const vb_lo = 7;
    const vb_hi = 8;
    const ra = 9;
    const rb = 10;
    const rc = 11;
    const rbc = 12;
    const n = 13;
};

/// The tower product in `E`, lane `i` the sum of `g^e x_j y_k` over `(j, k, e)` in
/// `tower_lanes[i]`. Upstream: `TOWER_LANES`.
const tower_lanes = [2][]const [3]u32{
    &.{ .{ 0, 0, 0 }, .{ 1, 1, 0 } },
    &.{ .{ 0, 1, 0 }, .{ 1, 0, 0 }, .{ 1, 1, 1 } },
};

/// The result an `XOR` or `MUL` row writes, as the forms that carry it. Upstream: `arith_result`.
fn arith_result(is_xor: bool) [2]Coord {
    if (is_xor) return .{
        Coord.sum_of(&.{ .{ .column = arith.va_lo }, .{ .column = arith.vb_lo } }),
        Coord.sum_of(&.{ .{ .column = arith.va_hi }, .{ .column = arith.vb_hi } }),
    };
    const x = [2]u32{ arith.va_lo, arith.va_hi };
    const y = [2]u32{ arith.vb_lo, arith.vb_hi };
    var lanes: [2]Coord = undefined;
    for (&lanes, tower_lanes) |*lane, terms| {
        var atoms: [3]Atom = undefined;
        for (atoms[0..terms.len], terms) |*atom, term| {
            atom.* = .{ .product = .{ .a = x[term[0]], .b = y[term[1]], .exponent = term[2] } };
        }
        lane.* = Coord.sum_of(atoms[0..terms.len]);
    }
    assert(lanes[0].count == 2);
    assert(lanes[1].count == 3);
    return lanes;
}

fn flushes_arith(builder: *const FlushBuilder, is_xor: bool) void {
    const a = arith;
    assert(a.n == table_widths[verifier_layout.op_xor]);
    assert(a.n == table_widths[verifier_layout.op_mul]);
    const zero = constant_coord(0);
    builder.state_step(.{ .pc = a.pc, .fp = a.fp });
    builder.bytecode(.{
        .pc = a.pc,
        .count = a.rbc,
        .opcode = if (is_xor) verifier_layout.op_xor else verifier_layout.op_mul,
        .operands = &.{ column_coord(a.oa), column_coord(a.ob), column_coord(a.oc), zero, zero },
    });
    builder.memory(.{
        .address = product_coord(.{ .a = a.fp, .b = a.oa, .exponent = 0 }),
        .count = a.ra,
        .low = a.va_lo,
        .high = a.va_hi,
    });
    builder.memory(.{
        .address = product_coord(.{ .a = a.fp, .b = a.ob, .exponent = 0 }),
        .count = a.rb,
        .low = a.vb_lo,
        .high = a.vb_hi,
    });
    builder.memory_coords(.{
        .address = product_coord(.{ .a = a.fp, .b = a.oc, .exponent = 0 }),
        .count = a.rc,
        .values = arith_result(is_xor),
    });
}

/// The local columns of `SET`. Upstream: `mod set`.
const set = struct {
    const pc = 0;
    const fp = 1;
    const o = 2;
    const k_lo = 3;
    const k_hi = 4;
    const r = 5;
    const rbc = 6;
    const n = 7;
};

fn flushes_set(builder: *const FlushBuilder) void {
    const s = set;
    assert(s.n == table_widths[verifier_layout.op_set]);
    assert(builder.owner == verifier_layout.op_set);
    const zero = constant_coord(0);
    builder.state_step(.{ .pc = s.pc, .fp = s.fp });
    builder.bytecode(.{
        .pc = s.pc,
        .count = s.rbc,
        .opcode = verifier_layout.op_set,
        .operands = &.{ column_coord(s.o), column_coord(s.k_lo), column_coord(s.k_hi), zero, zero },
    });
    builder.memory(.{
        .address = product_coord(.{ .a = s.fp, .b = s.o, .exponent = 0 }),
        .count = s.r,
        .low = s.k_lo,
        .high = s.k_hi,
    });
}

/// The local columns of `DEREF`. Upstream: `mod deref`.
const deref = struct {
    const pc = 0;
    const fp = 1;
    const o1 = 2;
    const o2 = 3;
    const o3 = 4;
    const fpc = 5;
    const ffp = 6;
    const p = 7;
    const v3_lo = 8;
    const v3_hi = 9;
    const r1 = 10;
    const r2 = 11;
    const r3 = 12;
    const rbc = 13;
    const n = 14;
};

/// The word `DEREF` stores, `(1 + f_pc + f_fp) v3 + f_pc g^2 pc + f_fp fp` lane by lane: only the
/// low lane takes the two K-valued sources. Upstream: `deref_store`.
fn deref_store() [2]Coord {
    const d = deref;
    var lanes: [2]Coord = undefined;
    for (&lanes, [2]u32{ d.v3_lo, d.v3_hi }) |*lane, value| {
        lane.* = Coord.sum_of(&.{
            .{ .column = value },
            .{ .product = .{ .a = d.fpc, .b = value, .exponent = 0 } },
            .{ .product = .{ .a = d.ffp, .b = value, .exponent = 0 } },
        });
    }
    lanes[0].atoms[3] = .{ .product = .{ .a = d.fpc, .b = d.pc, .exponent = 2 } };
    lanes[0].atoms[4] = .{ .product = .{ .a = d.ffp, .b = d.fp, .exponent = 0 } };
    lanes[0].count = 5;
    assert(lanes[0].count == sum_atoms_max);
    assert(lanes[1].count == 3);
    return lanes;
}

fn flushes_deref(builder: *const FlushBuilder) void {
    const d = deref;
    assert(d.n == table_widths[verifier_layout.op_deref]);
    assert(builder.owner == verifier_layout.op_deref);
    builder.state_step(.{ .pc = d.pc, .fp = d.fp });
    builder.bytecode(.{
        .pc = d.pc,
        .count = d.rbc,
        .opcode = verifier_layout.op_deref,
        .operands = &.{
            column_coord(d.o1),  column_coord(d.o2),  column_coord(d.o3),
            column_coord(d.fpc), column_coord(d.ffp),
        },
    });
    builder.memory_k(.{
        .address = product_coord(.{ .a = d.fp, .b = d.o1, .exponent = 0 }),
        .count = d.r1,
        .value = d.p,
    });
    builder.memory_coords(.{
        .address = product_coord(.{ .a = d.p, .b = d.o2, .exponent = 0 }),
        .count = d.r2,
        .values = deref_store(),
    });
    builder.memory(.{
        .address = product_coord(.{ .a = d.fp, .b = d.o3, .exponent = 0 }),
        .count = d.r3,
        .low = d.v3_lo,
        .high = d.v3_hi,
    });
}

/// The local columns of `JUMP`. Upstream: `mod jump`.
const jump = struct {
    const pc = 0;
    const fp = 1;
    const oc = 2;
    const od = 3;
    const of = 4;
    const v_cond = 5;
    const v_pc = 6;
    const v_fp = 7;
    const rc = 8;
    const rd = 9;
    const rf = 10;
    const rbc = 11;
    const w = 12;
    const b = 13;
    const n = 14;
};

fn flushes_jump(builder: *const FlushBuilder) void {
    const j = jump;
    assert(j.n == table_widths[verifier_layout.op_jump]);
    assert(builder.owner == verifier_layout.op_jump);
    const zero = constant_coord(0);
    builder.state_derived(.{
        .pc = j.pc,
        .fp = j.fp,
        .next_pc = Coord.sum_of(&.{
            .{ .product = .{ .a = j.b, .b = j.v_pc, .exponent = 0 } },
            .{ .product = .{ .a = j.b, .b = j.pc, .exponent = 1 } },
            .{ .column_scaled = .{ .column = j.pc, .exponent = 1 } },
        }),
        .next_fp = Coord.sum_of(&.{
            .{ .product = .{ .a = j.b, .b = j.v_fp, .exponent = 0 } },
            .{ .product = .{ .a = j.b, .b = j.fp, .exponent = 0 } },
            .{ .column = j.fp },
        }),
    });
    builder.bytecode(.{
        .pc = j.pc,
        .count = j.rbc,
        .opcode = verifier_layout.op_jump,
        .operands = &.{ column_coord(j.oc), column_coord(j.od), column_coord(j.of), zero, zero },
    });
    const reads = [3][3]u32{
        .{ j.oc, j.rc, j.v_cond },
        .{ j.od, j.rd, j.v_pc },
        .{ j.of, j.rf, j.v_fp },
    };
    for (reads) |read| {
        builder.memory_k(.{
            .address = product_coord(.{ .a = j.fp, .b = read[0], .exponent = 0 }),
            .count = read[1],
            .value = read[2],
        });
    }
}

/// The local columns of `KECCAK`. Upstream: `mod keccakt`.
const keccakt = struct {
    const pc = 0;
    const fp = 1;
    /// The g-powers of the eight offset operands, as `KeccakOp` orders them.
    const o_m0 = 2;
    const in_odd = o_m0 + 8;
    const out_odd = in_odd + 1;
    const out_two = out_odd + 1;
    const out_all = out_two + 1;
    const free = out_all + 1;
    const v_in = free + 1;
    const v_out = v_in + verifier_layout.keccak_out - verifier_layout.keccak_in;
    const r0 = v_out + verifier_layout.keccak_cnt - verifier_layout.keccak_out;
    const rbc = r0 + 2 * keccak_cells;
    const n = rbc + 1;
};

comptime {
    assert(keccakt.v_in == verifier_layout.keccak_in);
    assert(keccakt.v_out == verifier_layout.keccak_out);
    assert(keccakt.r0 == verifier_layout.keccak_cnt);
    assert(keccakt.n == table_widths[verifier_layout.op_keccak]);
}

/// What a cell a `KECCAK` row touches is addressed by, in flush order (the four `m` cells, the
/// four `tail` cells, `b8`, the four `cap` cells, then the thirteen output cells): the offset
/// operand it follows and how far. Upstream: `KECCAK_CELLS`.
fn keccak_cell(cell: u32) struct { operand: u32, step: u32 } {
    assert(cell < 2 * keccak_cells);
    assert(keccak_cells == 13);
    if (cell < 4) return .{ .operand = cell, .step = 0 };
    if (cell < 8) return .{ .operand = 4, .step = cell - 4 };
    if (cell == 8) return .{ .operand = 5, .step = 0 };
    if (cell < 13) return .{ .operand = 6, .step = cell - 9 };
    return .{ .operand = 7, .step = cell - 13 };
}

/// A cell limb holding lane `even` in the even layout and `odd` in the odd one, as `flag`
/// selects: `a + flag (a + b)`, a missing lane being the column `missing`, or zero. Upstream:
/// `layout_limb`.
fn layout_limb(limb: struct {
    even: ?u32,
    odd: ?u32,
    values: u32,
    flag: u32,
    missing: ?u32,
}) Coord {
    assert(limb.flag < limb.values);
    const a: ?u32 = if (limb.even) |lane| limb.values + lane else limb.missing;
    const b: ?u32 = if (limb.odd) |lane| limb.values + lane else limb.missing;
    const same = if (a) |x| (if (b) |y| x == y else false) else b == null;
    if (same) return if (a) |column| column_coord(column) else constant_coord(0);
    var atoms: [3]Atom = undefined;
    var count: u32 = 0;
    if (a) |column| {
        atoms[0] = .{ .column = column };
        atoms[1] = .{ .product = .{ .a = limb.flag, .b = column, .exponent = 0 } };
        count = 2;
    }
    if (b) |column| {
        atoms[count] = .{ .product = .{ .a = limb.flag, .b = column, .exponent = 0 } };
        count += 1;
    }
    assert(count >= 1);
    return Coord.sum_of(atoms[0..count]);
}

fn flushes_keccak(builder: *const FlushBuilder) void {
    const k = keccakt;
    assert(builder.owner == verifier_layout.op_keccak);
    assert(k.n == table_widths[verifier_layout.op_keccak]);
    builder.state_step(.{ .pc = k.pc, .fp = k.fp });
    var operands: [k.out_all + 1 - k.o_m0]Coord = undefined;
    for (&operands, k.o_m0..) |*operand, column| operand.* = column_coord(@intCast(column));
    builder.bytecode(.{
        .pc = k.pc,
        .count = k.rbc,
        .opcode = verifier_layout.op_keccak,
        .operands = &operands,
    });
    const even = verifier_layout.keccak_cell_lanes(false);
    const odd = verifier_layout.keccak_cell_lanes(true);
    for (0..2 * keccak_cells) |cell_index| {
        const cell: u32 = @intCast(cell_index);
        const read = cell < keccak_cells;
        const s = if (read) cell else cell - keccak_cells;
        const values: u32 = if (read) k.v_in else k.v_out;
        const flag: u32 = if (read) k.in_odd else k.out_odd;
        const missing: ?u32 = if (read) k.free else null;
        var limbs: [2]Coord = undefined;
        for (&limbs, [2]?u32{ even[s].low, even[s].high }, [2]?u32{ odd[s].low, odd[s].high }) |
            *limb,
            lane_even,
            lane_odd,
        | {
            limb.* = layout_limb(.{
                .even = lane_even,
                .odd = lane_odd,
                .values = values,
                .flag = flag,
                .missing = missing,
            });
        }
        const at = keccak_cell(cell);
        const address = product_coord(.{
            .a = k.fp,
            .b = k.o_m0 + at.operand,
            .exponent = at.step,
        });
        if (cell <= keccak_cells) {
            builder.memory_coords(.{ .address = address, .count = k.r0 + cell, .values = limbs });
        } else {
            builder.memory_coords_if(.{
                .flag = if (cell == keccak_cells + 1) k.out_two else k.out_all,
                .address = address,
                .count = k.r0 + cell,
                .values = limbs,
            });
        }
    }
}

/// One entry of the guest's claim pool. Upstream: `ClaimSite`.
pub const ClaimSite = union(enum) {
    /// A committed column a boundary block reads, of kappa source `source`. Upstream:
    /// `Framework`.
    framework: struct { column: u32, source: KappaSource },
    /// A table column, a KECCAK value lane's included. Upstream: `TableColumn`.
    table_column: struct { column: u32, table: u32 },
    /// One of the two memory limbs of the public input, by its column. Upstream: `MemoryLimb`.
    memory_limb: u32,
};

/// A coordinate's framework claim: whether it raises the claim first, and the claim's slot in the
/// pool; zero for a coordinate that raises none.
pub const CoordClaim = struct { fresh: u32, slot: u32 };

/// The claim pool in the order the guest indexes it, and every coordinate's framework claim.
pub const Pool = struct {
    sites: [pool_max]ClaimSite,
    sites_count: u32,
    coords: [coords_max]CoordClaim,
    coords_count: u32,

    pub fn sites_slice(pool: *const Pool) []const ClaimSite {
        assert(pool.sites_count <= pool_max);
        assert(pool.sites_count > 0);
        return pool.sites[0..pool.sites_count];
    }

    pub fn coords_slice(pool: *const Pool) []const CoordClaim {
        assert(pool.coords_count <= coords_max);
        assert(pool.coords_count > 0);
        return pool.coords[0..pool.coords_count];
    }

    fn site_append(pool: *Pool, site: ClaimSite) void {
        assert(pool.sites_count < pool_max);
        pool.sites[pool.sites_count] = site;
        pool.sites_count += 1;
        assert(pool.sites_count <= pool_max);
    }
};

/// The framework claims raised so far, by `(column, kappa)`, as `leaf.rs` pools them.
const FrameworkKeys = struct {
    columns: [framework_claims_max]u32 = undefined,
    kappas: [framework_claims_max]u32 = undefined,
    slots: [framework_claims_max]u32 = undefined,
    count: u32 = 0,

    fn find(keys: *const FrameworkKeys, key: struct { column: u32, kappa: u32 }) ?u32 {
        assert(keys.count <= framework_claims_max);
        assert(key.column < verifier_layout.columns_count);
        for (keys.columns[0..keys.count], keys.kappas[0..keys.count], 0..) |column, kappa, index| {
            if (column == key.column and kappa == key.kappa) return keys.slots[index];
        }
        return null;
    }
};

/// The claim pool in the exact order the guest indexes it: the framework bus claims (deduped by
/// `(column, kappa)`, as `leaf.rs` pools them), then every table's committed columns, then the
/// public input's memory limbs. With it, for every coordinate of every block in order, its
/// framework claim. Upstream: `claim_pool`.
pub fn claim_pool(target: *Pool, blocks: *const Blocks, log_bytecode: u32) void {
    var sources: [blocks_max]KappaSource = undefined;
    vm_layout.block_kappa_sources(log_bytecode, &sources);
    assert(blocks.blocks_count == blocks_max);
    target.sites_count = 0;
    target.coords_count = 0;
    var keys: FrameworkKeys = .{};
    for (blocks.slice(), sources) |*block, source| {
        for (blocks.coords_of(block)) |*coord| {
            target.coords[target.coords_count] = framework_claim(target, &keys, .{
                .coord = coord,
                .source = source,
                .kappa = block.kappa,
            });
            target.coords_count += 1;
        }
    }
    assert(target.coords_count == blocks.coords_count);
    for (global_column_bases, table_widths, 0..) |base, width, table| {
        for (base..base + width) |column| {
            target.site_append(.{ .table_column = .{
                .column = @intCast(column),
                .table = @intCast(table),
            } });
        }
    }
    target.site_append(.{ .memory_limb = verifier_layout.memory_0 });
    target.site_append(.{ .memory_limb = verifier_layout.memory_1 });
    assert(target.sites_count == keys.count + verifier_layout.table_columns_count + 2);
}

/// Only the framework blocks raise claims: a table's coordinates are settled inside the table
/// sumcheck.
fn framework_claim(pool: *Pool, keys: *FrameworkKeys, at: struct {
    coord: *const Coord,
    source: KappaSource,
    kappa: u32,
}) CoordClaim {
    const atoms = at.coord.slice();
    if (at.coord.sum or at.source.source >= 2) return .{ .fresh = 0, .slot = 0 };
    const column = switch (atoms[0]) {
        .column => |column| column,
        .column_scaled => |scaled| scaled.column,
        else => return .{ .fresh = 0, .slot = 0 },
    };
    if (keys.find(.{ .column = column, .kappa = at.kappa })) |slot| {
        return .{ .fresh = 0, .slot = slot };
    }
    // Why the guest reads every `q_keccak` slot claim's instance point off `chi`: a virtual value
    // column is referenced only by its own table's bus blocks, which the table sumcheck settles.
    assert(vm_layout.keccak_value(column) == null);
    assert(keys.count < framework_claims_max);
    const slot = pool.sites_count;
    keys.columns[keys.count] = column;
    keys.kappas[keys.count] = at.kappa;
    keys.slots[keys.count] = slot;
    keys.count += 1;
    pool.site_append(.{ .framework = .{ .column = column, .source = at.source } });
    return .{ .fresh = 1, .slot = slot };
}

/// A table's tuple slot as the verifier's tables hold it, at a row: the sum of each term's
/// coefficient times its monomial.
fn form_at(
    table: *const verifier_layout.Table,
    terms: []const verifier_layout.Term,
    row: []const K,
) K {
    assert(terms.len >= 1);
    assert(row.len == table.columns.len);
    var result = K.zero;
    for (terms) |term| {
        const monomial = table.monomials[term.monomial];
        assert(term.coefficient.c1 == 0);
        var value: K = .{ .word = term.coefficient.c0 };
        if (monomial.a != verifier_layout.Monomial.none) value = value.multiply(row[monomial.a]);
        if (monomial.b != verifier_layout.Monomial.none) value = value.multiply(row[monomial.b]);
        result = result.add(value);
    }
    return result;
}

test "zkdsl: placeholders' coordinates are the verifier's tuples" {
    const gpa = std.testing.allocator;
    const layout = try gpa.create(vm_layout.Layout);
    defer gpa.destroy(layout);
    vm_layout.layout_of(layout, .{ .log_bytecode = 19, .log_mem = 20, .rows = @splat(1 << 10) });
    const blocks = try gpa.create(Blocks);
    defer gpa.destroy(blocks);
    blocks.init(layout);
    // Every coordinate a table's block has, at a row of arbitrary values, is the verifier's form
    // for that slot of the tuple there.
    var prng = std.Random.DefaultPrng.init(0x5eed);
    const sides = [3][]const vm_layout.Block{ &layout.push, &layout.pull, &layout.count };
    var index: u32 = 0;
    for (sides) |side| {
        for (side) |*block| {
            defer index += 1;
            const flush = switch (block.tuple) {
                .flush => |flush| flush,
                .boundary => continue,
            };
            const table = &verifier_layout.tables[flush.owner];
            var row: [verifier_layout.table_width_max]K = undefined;
            var row_e: [verifier_layout.table_width_max]E = undefined;
            for (&row, &row_e) |*value, *value_e| {
                value.* = .{ .word = prng.random().int(u64) };
                value_e.* = E.from_k(value.*);
            }
            const width = table.columns.len;
            const own = &blocks.blocks[index];
            for (blocks.coords_of(own), flush.tuple) |*coord, terms| {
                const local = local_coord(coord, global_column_bases[flush.owner]);
                const expected = form_at(table, terms, row[0..width]);
                try std.testing.expectEqual(expected.word, coord_at(&local, row_e[0..width]).word);
            }
        }
    }
    try std.testing.expectEqual(blocks_max, index);
}

/// A coordinate over the global columns, back over its table's local ones.
fn local_coord(coord: *const Coord, base: u32) Coord {
    assert(base >= verifier_layout.global_columns_count);
    var result = coord.*;
    for (result.atoms[0..result.count]) |*atom| {
        switch (atom.*) {
            .column => |*column| column.* -= base,
            .column_scaled => |*scaled| scaled.column -= base,
            .product => |*product| {
                product.a -= base;
                product.b -= base;
            },
            .constant, .index, .public => {},
        }
    }
    assert(result.count == coord.count);
    return result;
}
