//! The guest's claim pool and its coordinate terms, over the bus blocks' coordinates.
//!
//! Each table's push and pull tuples come straight from `src/verifier/layout.zig`'s tables,
//! turned into `Coord`s over local columns in monomial order.
//!
//! Upstream: `crates/aggregation/src/claim_pool.rs`, `Coord` and `Block` of
//! `crates/prover/lean_vm_core/src/leaf.rs`, and `flushes` of
//! `crates/prover/lean_vm_core/src/tables.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const field = @import("../field.zig");
const verifier_layout = @import("../verifier/layout.zig");
const vm_layout = @import("../vm/layout.zig");
const leaf = @import("../prover/leaf.zig");
const assert = stdx.assert;
const K = field.K;
const E = field.E;
const KappaSource = vm_layout.KappaSource;

const bus_slots = constants.bus_slots;
const tables_count = verifier_layout.tables_count;
const global_column_bases = verifier_layout.global_column_bases;
const table_widths = verifier_layout.table_widths;

/// The most atoms a sum has: a KECCAK placed write limb combines up to 8 modes (25 terms).
pub const sum_atoms_max = 32;
/// The bus blocks: the three sides' (push, pull, count).
pub const blocks_max = vm_layout.blocks_max;
/// The most coordinates every bus block has together.
pub const coords_max = 1024;
/// The framework claims the boundary blocks raise at most, one per committed column they name.
pub const framework_claims_max = leaf.claims_max;
/// The pool: the framework claims, every table column, and the three memory limbs.
pub const pool_max = framework_claims_max + verifier_layout.table_columns_count + 3;
/// The most terms a coordinate's difference from another has: a constant, then a term per atom.
pub const difference_terms_max = 1 + 2 * sum_atoms_max;

/// The guest's `COORD_KIND_*` code of a coordinate (`guests/lean_ethereum.py`), shared by its
/// `COORD_TYPE` and `TERM_TYPE` arrays. Upstream: `coord_kind`, over `Coord`'s variants.
pub const Kind = enum(u32) {
    constant = 0, // Upstream: Const.
    column = 1, // Upstream: Col.
    column_scaled = 2, // Upstream: Scaled.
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
    /// `scale * col[z]`: a count's increment, the fall-through pc. Upstream: `Scaled`.
    column_scaled: Scaled,
    /// `scale * col_a[z] * col_b[z]`: an address `fp * g^o`. Upstream: `Prod`.
    product: Product,
    /// The index column `g^z`. Upstream: `Index`.
    index,
    /// Column `slot` of the stacked bytecode. Upstream: `Public`.
    public: u32,

    pub const Scaled = struct { column: u32, scale: K };
    pub const Product = struct { a: u32, b: u32, scale: K };
};

/// One coordinate of a bus tuple: an atom, or a sum of atoms (including the empty sum, zero).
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
        assert(atoms.len <= sum_atoms_max);
        var result: Coord = .{ .atoms = undefined, .count = @intCast(atoms.len), .sum = true };
        @memcpy(result.atoms[0..atoms.len], atoms);
        assert(result.sum);
        return result;
    }

    pub fn slice(coord: *const Coord) []const Atom {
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
    if (coord.sum) return .sum;
    const atoms = coord.slice();
    assert(atoms.len == 1);
    const result = atom_kind(atoms[0]);
    assert(result != .sum);
    return result;
}

/// The `K` scalar an atom carries beside its columns: the constant itself, or the scale a
/// `Scaled`/`Prod` carries. Zero for every other kind.
fn atom_scale(atom: Atom) u64 {
    return switch (atom) {
        .constant => |value| value.word,
        .column_scaled => |scaled| scaled.scale.word,
        .product => |product| product.scale.word,
        .column, .index, .public => 0,
    };
}

/// The `K` scalar a coordinate carries beside its columns, zero for a sum.
/// Upstream: `coord_scale`.
pub fn coord_scale(coord: *const Coord) u64 {
    if (coord.sum) return 0;
    const atoms = coord.slice();
    assert(atoms.len == 1);
    const result = atom_scale(atoms[0]);
    if (atoms[0] == .column) assert(result == 0);
    return result;
}

/// One term of the guest's `TERM_*` arrays: its kind, its constant, and its columns local to its
/// table. Upstream: `Term`.
pub const Term = struct { kind: Kind, constant: u64, column_a: u32, column_b: u32 };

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
            .constant = atom_scale(atom),
            .column_a = columns[0],
            .column_b = columns[1],
        };
    }
    return @intCast(atoms.len);
}

/// A term of a merged difference, keyed as upstream's map orders it: by kind, then columns.
const Merged = struct { kind: Kind, column_a: u32, column_b: u32, constant: u64 };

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
    var constant: u64 = 0;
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
                    .constant = 1,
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
        const merged_one = entry.kind == .column_scaled and entry.constant == 1;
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

    /// The blocks of `layout`, whose kappas they take: each table's flushes from the verifier's
    /// tables, the boundary blocks as the layout has them.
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
        for (&verifier_layout.tables, 0..) |*table, owner| {
            const tuples = if (side == .push) table.push else table.pull;
            for (tuples) |tuple| {
                assert(tuple.len <= bus_slots);
                var coords: [bus_slots]Coord = undefined;
                for (tuple, coords[0..tuple.len]) |terms, *coord| {
                    coord.* = coord_from_form(table.monomials, terms);
                }
                target.table_append(@intCast(owner), coords[0..tuple.len]);
            }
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

const Side = enum { push, pull };

fn term_monomial_less(_: void, a: verifier_layout.Term, b: verifier_layout.Term) bool {
    return a.monomial < b.monomial;
}

/// A form of degree at most two with coefficients in `K` as a coordinate, its nonzero terms in
/// monomial order (the verifier's `MonomialIndex` orders monomials lexicographically, matching
/// upstream's `BTreeMap<Vec<usize>, E>`). Upstream: `coord` of `tables.rs`.
fn coord_from_form(
    monomials: []const verifier_layout.Monomial,
    terms: []const verifier_layout.Term,
) Coord {
    var nonzero: [sum_atoms_max]verifier_layout.Term = undefined;
    var count: u32 = 0;
    for (terms) |term| {
        if (term.coefficient.equal(E.zero)) continue;
        // A flush's coefficients lie in K.
        assert(term.coefficient.c1 == 0 and term.coefficient.c2 == 0);
        assert(count < sum_atoms_max);
        nonzero[count] = term;
        count += 1;
    }
    std.mem.sort(verifier_layout.Term, nonzero[0..count], {}, term_monomial_less);
    var atoms: [sum_atoms_max]Atom = undefined;
    for (nonzero[0..count], atoms[0..count], 0..) |term, *atom, index| {
        if (index > 0) assert(nonzero[index - 1].monomial < term.monomial);
        const monomial = monomials[term.monomial];
        const scale: K = .{ .word = term.coefficient.c0 };
        atom.* = if (monomial.a == verifier_layout.Monomial.none)
            .{ .constant = scale }
        else if (monomial.b == verifier_layout.Monomial.none and scale.word == 1)
            .{ .column = monomial.a }
        else if (monomial.b == verifier_layout.Monomial.none)
            .{ .column_scaled = .{ .column = monomial.a, .scale = scale } }
        else
            .{ .product = .{ .a = monomial.a, .b = monomial.b, .scale = scale } };
    }
    return if (count == 1) Coord.of(atoms[0]) else Coord.sum_of(atoms[0..count]);
}

/// A table coordinate's value on a row whose local columns are `row`. Upstream: `Coord::value`.
fn coord_at(coord: *const Coord, row: []const E) K {
    assert(row.len >= 1);
    assert(row.len <= verifier_layout.table_width_max);
    var result = K.zero;
    for (coord.slice()) |atom| {
        const value: K = switch (atom) {
            .constant => |value| value,
            .column => |column| row_value(row, column),
            .column_scaled => |scaled| scaled.scale.multiply(row_value(row, scaled.column)),
            .product => |product| product.scale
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
    assert(row[column].c1 == 0 and row[column].c2 == 0);
    return .{ .word = row[column].c0 };
}

/// A table's coordinate over its local columns, offset to the global ones.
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

/// One entry of the guest's claim pool. Upstream: `ClaimSite`.
pub const ClaimSite = union(enum) {
    /// A committed column a boundary block reads, of kappa source `source`. Upstream:
    /// `Framework`.
    framework: struct { column: u32, source: KappaSource },
    /// A table column, a KECCAK value lane's included. Upstream: `TableColumn`.
    table_column: struct { column: u32, table: u32 },
    /// One of the three memory limbs of the public input, by its column. Upstream: `MemoryLimb`.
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
/// `(column, kappa)`, as `leaf.rs` pools them), then every table's columns, virtual ones
/// included, then the public input's three memory limbs. Upstream: `claim_pool`.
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
    target.site_append(.{ .memory_limb = verifier_layout.memory_2 });
    assert(target.sites_count == keys.count + verifier_layout.table_columns_count + 3);
}

/// Only the framework blocks raise claims: a table's coordinates are settled inside the table
/// sumcheck.
fn framework_claim(pool: *Pool, keys: *FrameworkKeys, at: struct {
    coord: *const Coord,
    source: KappaSource,
    kappa: u32,
}) CoordClaim {
    if (at.coord.sum or at.source.source >= 2) return .{ .fresh = 0, .slot = 0 };
    const atoms = at.coord.slice();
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
    assert(verifier_layout.keccak_column(column) == null);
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
        assert(term.coefficient.c1 == 0 and term.coefficient.c2 == 0);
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
