//! The constants baked into the aggregation guest, `*_PLACEHOLDER` by name.
//!
//! The guest (`guests/lean_ethereum.py`) is compiled with each placeholder replaced by its value,
//! a zkDSL literal: an integer in decimal, a field element as the integer its limbs spell
//! (`c0 | c1 << 64 | c2 << 128`), a list as `[a, b, c]`. The values derive from the protocol's
//! structure and the bytecode's size alone, so one compiled guest serves every proof layout.
//!
//! Nothing here allocates: the map, its values and the scratch it is worked out in are the
//! caller's `Storage`.
//!
//! Upstream: `crates/aggregation/src/placeholders.rs`.

const std = @import("std");
const stdx = @import("../stdx.zig");
const constants = @import("../constants.zig");
const field = @import("../field.zig");
const keccak = @import("../keccak.zig");
const sponge = @import("../sponge.zig");
const isa = @import("../isa/isa.zig");
const primitives_field = @import("../primitives/field.zig");
const positions = @import("../primitives/positions.zig");
const verifier = @import("../verifier/verifier.zig");
const verifier_layout = @import("../verifier/layout.zig");
const verifier_keccak = @import("../verifier/keccak_gkr.zig");
const vm_layout = @import("../vm/layout.zig");
const vm_keccak = @import("../vm/keccak.zig");
const keccak_gkr = @import("../keccak_gkr/keccak_gkr.zig");
const ntt_file = @import("../pcs/ntt.zig");
const constraints = @import("../prover/constraints.zig");
const prove = @import("../prover/prove.zig");
const da = @import("../da/da.zig");
const lean_xmss = @import("../schemes/lean_xmss.zig");
const lean_sphincs = @import("../schemes/lean_sphincs.zig");
const aggregation = @import("aggregation.zig");
const cells = @import("cells.zig");
const child = @import("child.zig");
const deferred = @import("deferred.zig");
const signatures = @import("signatures.zig");
const statement = @import("statement.zig");
const claim_pool = @import("claim_pool.zig");
const assert = stdx.assert;
const K = field.K;
const E = field.E;
const KappaSource = vm_layout.KappaSource;
const Blocks = claim_pool.Blocks;
const Term = claim_pool.Term;

const tables_count = verifier_layout.tables_count;
const blocks_max = vm_layout.blocks_max;
const coords_max = claim_pool.coords_max;
const side_blocks_count = vm_layout.side_blocks_count;

/// One placeholder: its name, `_PLACEHOLDER` included, and its literal.
pub const Placeholder = struct { name: []const u8, value: []const u8 };

/// The most placeholders, at any bytecode size.
pub const entries_max = 256;
/// The most bytes the values take together, at any bytecode size. The names are constants.
pub const value_bytes_max = 128 * 1024;
/// The scratch the map is worked out in.
pub const scratch_bytes_max = @sizeOf(Scratch) + @alignOf(Scratch);

/// Which of the caller's buffers ran out.
pub const Error = error{ EntriesMax, ValueBytesMax, ScratchBytesMax };

/// The memory `placeholder_map` works in, which the caller owns. The map it returns lives in it.
pub const Storage = struct {
    /// At least `entries_max` entries.
    entries: []Placeholder,
    /// At least `value_bytes_max` bytes: every value, back to back.
    values: []u8,
    /// At least `scratch_bytes_max` bytes, of any alignment.
    scratch: []u8,

    pub const Needs = struct { entries: u32, value_bytes: u64, scratch_bytes: u64 };

    /// How many entries and bytes each part needs, at every bytecode size.
    pub fn needs() Needs {
        comptime assert(scratch_bytes_max > @sizeOf(Scratch));
        comptime assert(value_bytes_max > 0);
        return .{
            .entries = entries_max,
            .value_bytes = value_bytes_max,
            .scratch_bytes = scratch_bytes_max,
        };
    }
};

/// The opening candidates: every stacked size at every rate.
const shapes_max = (constants.log_inv_rate_max - constants.log_inv_rate_min + 1) *
    (constants.stack_log_max - constants.stack_log_min + 1);
/// The most terms of every coordinate together, their differences included.
const terms_max = 2048;
/// The most subspace values `VANISH_BY_COLS` lists: block `n` has `n + 1`, for `n` up to the most
/// message columns a level keeps.
const vanish_max = (constants.whir_message_log_max + 1) * (constants.whir_message_log_max + 2) / 2;

const Scratch = struct {
    layout: vm_layout.Layout,
    blocks: Blocks,
    pool: claim_pool.Pool,
    terms: Terms,
    shapes: [shapes_max]OpeningShape,
    factored: Factored,
    line: StraightLine,
    ntt: ntt_file.AdditiveNtt,
    vanish: [vanish_max]K,
};

/// The map for a guest of `2^log_bytecode` instructions, sorted by name byte-wise (upstream's
/// `BTreeMap<String, String>` order). Upstream: `placeholder_map`.
pub fn placeholder_map(storage: *const Storage, log_bytecode: u32) Error![]const Placeholder {
    assert(log_bytecode <= constants.bytecode_log_max);
    var scratch_allocator = std.heap.FixedBufferAllocator.init(storage.scratch);
    const scratch = scratch_allocator.allocator().create(Scratch) catch {
        return error.ScratchBytesMax;
    };
    var map: Map = .{ .entries = storage.entries, .values = storage.values };
    // The least push depth's layout first: the bus blocks' layout then takes its place.
    try bus_min_mu_placeholder(&map, &scratch.layout, log_bytecode);
    // Only block and coordinate structure is used here: stand-in sizes let us derive it before
    // the guest's bytecode exists.
    vm_layout.layout_of(&scratch.layout, .{
        .log_bytecode = log_bytecode,
        .log_mem = 20,
        .rows = @splat(1 << 10),
    });
    scratch.blocks.init(&scratch.layout);
    try constants_placeholders(&map);
    claim_pool.claim_pool(&scratch.pool, &scratch.blocks, log_bytecode);
    assert(scratch.pool.coords_count == scratch.blocks.coords_count);
    try bus_placeholders(&map, scratch, log_bytecode);
    try claim_placeholders(&map, &scratch.pool, log_bytecode);
    try keccak_placeholders(&map, scratch);
    try field_placeholders(&map);
    try opening_placeholders(&map, scratch, log_bytecode);
    try bytecode_placeholders(&map, &scratch.blocks, log_bytecode);
    try da_placeholders(&map, &scratch.ntt);
    try signature_placeholders(&map);
    const result = map.sorted();
    assert(result.len == map.entries_count);
    assert(result.len <= entries_max);
    return result;
}

const suffix = "_PLACEHOLDER";

/// The map being built, `NAME_PLACEHOLDER` to its literal, the values written back to back.
/// Upstream: `Placeholders`, and `Literal`.
const Map = struct {
    entries: []Placeholder,
    entries_count: u32 = 0,
    values: []u8,
    values_used: u64 = 0,
    /// The value being written: where it starts, and its list items so far.
    value_start: u64 = 0,
    items: u32 = 0,
    open: bool = false,

    fn scalar(map: *Map, comptime name: []const u8, value: u192) Error!void {
        comptime assert(name.len > 0);
        try map.begin(name ++ suffix);
        try map.decimal(value);
        map.end();
        assert(!map.open);
    }

    fn list_begin(map: *Map, comptime name: []const u8) Error!void {
        comptime assert(name.len > 0);
        try map.begin(name ++ suffix);
        try map.append("[");
        assert(map.items == 0);
    }

    fn item(map: *Map, value: u192) Error!void {
        assert(map.open);
        if (map.items > 0) try map.append(", ");
        try map.decimal(value);
        map.items += 1;
        assert(map.items > 0);
    }

    fn list_end(map: *Map) Error!void {
        assert(map.open);
        try map.append("]");
        map.end();
        assert(!map.open);
    }

    fn list(map: *Map, comptime name: []const u8, values: []const u32) Error!void {
        try map.list_begin(name);
        for (values) |value| try map.item(value);
        assert(map.items == values.len);
        try map.list_end();
        assert(map.entries_count >= 1);
    }

    /// Each row's offset into the flat list of the rows' entries, then the end.
    fn starts(map: *Map, comptime name: []const u8, lengths: []const u32) Error!void {
        try map.list_begin(name);
        var offset: u32 = 0;
        for (lengths) |length| {
            try map.item(offset);
            offset += length;
        }
        try map.item(offset);
        assert(map.items == lengths.len + 1);
        try map.list_end();
    }

    fn begin(map: *Map, name: []const u8) Error!void {
        assert(!map.open);
        assert(std.mem.endsWith(u8, name, suffix));
        if (map.entries_count >= map.entries.len) return error.EntriesMax;
        map.entries[map.entries_count] = .{ .name = name, .value = &.{} };
        map.value_start = map.values_used;
        map.items = 0;
        map.open = true;
    }

    fn end(map: *Map) void {
        assert(map.open);
        assert(map.values_used > map.value_start);
        const value = map.values[@intCast(map.value_start)..@intCast(map.values_used)];
        map.entries[map.entries_count].value = value;
        map.entries_count += 1;
        map.open = false;
    }

    fn append(map: *Map, bytes: []const u8) Error!void {
        assert(map.open);
        assert(map.values_used <= map.values.len);
        if (bytes.len > map.values.len - map.values_used) return error.ValueBytesMax;
        @memcpy(map.values[@intCast(map.values_used)..][0..bytes.len], bytes);
        map.values_used += bytes.len;
    }

    fn decimal(map: *Map, value: u192) Error!void {
        var digits: [std.math.log10_int(@as(u192, std.math.maxInt(u192))) + 1]u8 = undefined;
        const length = std.fmt.printInt(&digits, value, 10, .lower, .{});
        assert(length >= 1);
        assert(length <= digits.len);
        try map.append(digits[0..length]);
    }

    /// The map in name order, byte by byte. A name is set once.
    fn sorted(map: *const Map) []const Placeholder {
        assert(!map.open);
        assert(map.entries_count >= 1);
        const entries = map.entries[0..map.entries_count];
        std.mem.sort(Placeholder, entries, {}, name_less);
        for (entries[0 .. entries.len - 1], entries[1..]) |previous, entry| {
            assert(name_less({}, previous, entry));
        }
        return entries;
    }
};

fn name_less(_: void, a: Placeholder, b: Placeholder) bool {
    assert(a.name.len > suffix.len);
    assert(b.name.len > suffix.len);
    return std.mem.lessThan(u8, a.name, b.name);
}

/// A field element as the integer its limbs spell (`c0 | c1 << 64 | c2 << 128`).
/// Upstream: `Literal for F192`.
fn literal(value: E) u192 {
    const result: u192 = @as(u192, value.c0) |
        (@as(u192, value.c1) << 64) |
        (@as(u192, value.c2) << 128);
    assert(@as(u64, @truncate(result)) == value.c0);
    assert(@as(u64, @truncate(result >> 128)) == value.c2);
    return result;
}

fn literal_k(value: K) u192 {
    const result = literal(E.from_k(value));
    assert(result >> 64 == 0);
    assert(result == value.word);
    return result;
}

/// The bus's least push depth over every execution of this bytecode: the least memory, every
/// table at its floor. The GKR's root-most layer is never its last.
fn bus_min_mu_placeholder(map: *Map, layout: *vm_layout.Layout, log_bytecode: u32) Error!void {
    vm_layout.layout_of(layout, .{
        .log_bytecode = log_bytecode,
        .log_mem = constants.memory_log_min,
        .rows = @splat(0),
    });
    var kappas: [side_blocks_count]u32 = undefined;
    var offsets: [side_blocks_count]u64 = undefined;
    for (&layout.push, &kappas) |*block, *kappa| kappa.* = block.kappa;
    const mu = verifier.stack_offsets(&kappas, &offsets);
    assert(mu > 2);
    try map.scalar("BUS_MIN_MU", mu);
}

/// The placeholders that do not depend on the bytecode: copies of the protocol's, the schemes'
/// and this crate's constants. Upstream: `constants`.
fn constants_placeholders(map: *Map) Error!void {
    assert(map.entries_count >= 1);
    try caps_placeholders(map);
    try tables_placeholders(map);
    try keccak_constants(map);
    try scheme_constants(map);
    assert(!map.open);
}

/// Buffer caps and memory bounds, the field's tower, the query grind, and the stacked opening's
/// and the statement's sizes.
fn caps_placeholders(map: *Map) Error!void {
    try map.scalar("STREAM_CAP", child.stream_cap);
    try map.scalar("QW", child.query_window_bits);
    try map.scalar("MU_CAP", child.mu_cap);
    try map.scalar("MIN_LOG_MEM", constants.memory_log_min);
    try map.scalar("MAX_LOG_MEM", constants.memory_log_max);
    // The F192 tower F64[Y]/(Y^3 + Y + 1): Y_TOWER and Y_SQ embed Y and Y^2 for reassembling a
    // word from its limbs; Y_INV = Y^2 + 1 splits a word into its limbs.
    const y_tower: E = .{ .c0 = 0, .c1 = 1, .c2 = 0 };
    const y_sq = y_tower.multiply(y_tower);
    const y_inverse = y_tower.invert();
    assert(y_inverse.multiply(y_tower).equal(E.one));
    const generator_inverse = K.generator.invert();
    assert(generator_inverse.multiply(K.generator).word == K.one.word);
    try map.scalar("INV_GEN", literal_k(generator_inverse));
    try map.scalar("Y_TOWER", literal(y_tower));
    try map.scalar("Y_SQ", literal(y_sq));
    try map.scalar("Y_INV", literal(y_inverse));
    // The one grind, before each WHIR level's queries.
    try map.scalar("QUERY_GRIND_BITS", constants.query_grinding_bits);
    // The stacked opening and the statement.
    try map.scalar("N_COLUMN_LOGS", constants.stack_log_max + 1);
    try map.scalar("PCS_MIN_MU", constants.stack_log_min);
    try map.scalar("LANES_0", @as(u32, 1) << constants.folding_factor_initial);
    try map.scalar("LIG_N_RATES", constants.log_inv_rate_max - constants.log_inv_rate_min + 1);
    try map.scalar("LOG2_BYTECODE_COLS", constants.bus_bits);
    try map.scalar("STMT_HEADER", statement.statement_header);
}

/// The tables, and the table sumcheck's xi layout from the native verifier's own numbers.
fn tables_placeholders(map: *Map) Error!void {
    var identities: [tables_count]u32 = undefined;
    for (&identities, &verifier_layout.tables) |*count, *table| count.* = table.n_constraints();
    const widths = verifier_layout.table_widths;
    var width_sum: u32 = 0;
    var width_max: u32 = 0;
    for (widths) |width| {
        width_sum += width;
        width_max = @max(width_max, width);
    }
    assert(width_sum == verifier_layout.table_columns_count);
    assert(prove.n_xi_powers == prove.xi_form_base + constants.bus_trees_count);
    try map.scalar("N_TABLES", tables_count);
    try map.scalar("NO_TABLE", tables_count);
    try map.list("FLOORS", &verifier_layout.table_log_floors);
    try map.list("ETA_OFFSET", &constraints.xi_offsets(identities));
    try map.scalar("ETA_FORM_BASE", prove.xi_form_base);
    try map.scalar("N_ETA_POWS", prove.n_xi_powers);
    try map.list("TABLE_WIDTHS", &widths);
    try map.list("TABLE_COL_BASE", &constraints.xi_offsets(widths));
    try map.scalar("N_COL_EVALS", width_sum);
    try map.scalar("TABLE_COLS_CAP", width_max + 1);
}

/// The Keccak reduction's shape at its fewest steps. Upstream: `keccak::MIN_SHAPE`.
fn keccak_shape_min() keccak_gkr.Shape {
    const shape = keccak_gkr.Shape.init(0, vm_keccak.depth);
    assert(shape.n_log == constants.keccak_steps_log_min);
    assert(shape.slot_log() == vm_keccak.slot_log);
    return shape;
}

/// The Keccak reduction (`keccak_gkr`), and the permutation's own tables.
fn keccak_constants(map: *Map) Error!void {
    const shape = keccak_shape_min();
    assert(shape.depth == constants.keccak_depth);
    assert(isa.state_cells == verifier_layout.keccak_state_cells);
    try map.scalar("KECCAK_DEPTH", shape.depth);
    try map.scalar("KECCAK_SEGMENTS", shape.segments());
    try map.scalar("KECCAK_SEG_LOG", shape.segment_log());
    try map.scalar("KECCAK_PACK", verifier_keccak.pack);
    try map.scalar("KECCAK_EMBED_BITS", verifier_keccak.embed_bits);
    try map.scalar("KECCAK_PROD_BITS", verifier_keccak.product_bits);
    try map.scalar("KECCAK_POINT_OFFSET", literal(verifier_keccak.point_offset));
    try map.list_begin("KECCAK_PI");
    for (keccak.pi_lanes) |lane| try map.item(lane);
    try map.list_end();
    try map.list_begin("KECCAK_RHO");
    for (keccak.rho_offsets) |offset| try map.item(offset);
    try map.list_end();
    try map.scalar("KECCAK_STATE", isa.state_cells);
    try map.scalar("KECCAK_OUT_WORDS", verifier_keccak.output_words);
    try map.scalar("KECCAK_IN_WORDS", verifier_keccak.input_words);
    try map.scalar("KECCAK_N_FLAGS", verifier_layout.keccak_flags);
    try map.scalar("KECCAK_FLAG_SLOT", verifier_keccak.flag_slot);
    try map.scalar("KECCAK_WORD_BITS", constants.keccak_word_bits);
    try map.scalar("KECCAK_INPUT_BASE", constants.keccak_input_base);
    try map.scalar("QKECCAK_SLOT_LOG", vm_keccak.slot_log);
}

/// LeanDA, both signature schemes, and the coverage caps.
fn scheme_constants(map: *Map) Error!void {
    const da_log_max_rows = std.math.log2_int(u32, da.da_max_rows);
    assert(@as(u32, 1) << da_log_max_rows == da.da_max_rows);
    assert(lean_sphincs.chain_length > 1);
    try map.scalar("LOG_BLOB_SYMBOLS", da.log_blob_symbols);
    try map.scalar("LOG_CELL_SYMBOLS", da.log_cell_symbols);
    try map.scalar("DA_MAX_ROWS", da.da_max_rows);
    try map.scalar("DA_LOG_MAX_ROWS", da_log_max_rows);
    try map.scalar("W", lean_xmss.digit_bits);
    try map.scalar("DIGIT_GROUP", signatures.digit_group);
    try map.scalar("V", lean_xmss.chains);
    try map.scalar("CLAIM_HINT", statement.claim_hint_len);
    try map.scalar("GRID0", signatures.grid0);
    try map.scalar("LX_LAST", signatures.lx_last);
    try map.scalar("WOTS_BLOCKS", signatures.wots_blocks);
    try map.scalar("LX_TARGET_SUM", lean_xmss.target_sum);
    try map.scalar("LX_HEIGHT", lean_xmss.lifetime_log);
    try map.scalar("LX_WINDOW", signatures.lx_window);
    try map.scalar("CLAIM_GROUP", statement.claim_group);
    try map.scalar("CLAIM_CELLS", statement.claim_cells_count);
    try map.scalar("BIG_GROUPS", statement.big_groups);
    try map.scalar("MAX_RECURSIONS", aggregation.max_recursions);
    try map.scalar("SP_TARGET_SUM", lean_sphincs.target_sum);
    try map.scalar("SP_V", lean_sphincs.chains);
    try map.scalar("SP_CHAIN_STEPS", lean_sphincs.chain_length - 1);
    try map.scalar("SP_LAST", signatures.sp_last);
    try map.scalar("SP_WOTS_BLOCKS", signatures.sp_wots_blocks);
    try map.scalar("SP_FORS_TREES", lean_sphincs.fors_trees);
    try map.scalar("SP_FORS_HEIGHT", lean_sphincs.fors_height);
    try map.scalar("SP_ROOTS_LAST", signatures.sp_roots_last);
}

/// Where each side's blocks start, then the end. Upstream: `sblk`.
const side_starts = [4]u32{ 0, side_blocks_count, 2 * side_blocks_count, blocks_max };

comptime {
    assert(blocks_max == 2 * side_blocks_count + vm_layout.count_blocks_count);
    assert(terms_max >= coords_max);
}

/// The bus coordinates' terms: every table coordinate's own, then each pull coordinate's
/// difference from its push twin's.
const Terms = struct {
    terms: [terms_max]Term,
    count: u32,
    start: [coords_max]u32,
    length: [coords_max]u32,
    difference_start: [coords_max]u32,
    difference_length: [coords_max]u32,

    fn own(terms: *const Terms, coord: u32) []const Term {
        assert(terms.start[coord] + terms.length[coord] <= terms.count);
        assert(terms.length[coord] <= claim_pool.sum_atoms_max);
        return terms.terms[terms.start[coord]..][0..terms.length[coord]];
    }

    fn slice(terms: *const Terms) []const Term {
        assert(terms.count <= terms_max);
        assert(terms.count > 0);
        return terms.terms[0..terms.count];
    }
};

/// The bus blocks and their coordinates and terms. Upstream: `bus_placeholders`.
fn bus_placeholders(map: *Map, scratch: *Scratch, log_bytecode: u32) Error!void {
    var sources: [blocks_max]KappaSource = undefined;
    vm_layout.block_kappa_sources(log_bytecode, &sources);
    const blocks = &scratch.blocks;
    assert(blocks.blocks_count == side_starts[3]);
    const push_sources = sources[side_starts[0]..side_starts[1]];
    const pull_sources = sources[side_starts[1]..side_starts[2]];
    for (push_sources, pull_sources) |push, pull| {
        assert(push.source == pull.source);
        assert(push.adj == pull.adj);
    }
    for (0..side_blocks_count) |block| {
        const push = blocks.padding_of(&blocks.blocks[block]);
        const pull = blocks.padding_of(&blocks.blocks[side_blocks_count + block]);
        assert(std.mem.eql(u64, push, pull));
    }
    terms_build(&scratch.terms, blocks, &sources);
    try block_placeholders(map, blocks, &sources);
    try coord_placeholders(map, scratch);
    try term_placeholders(map, &scratch.terms);
    // 1 + g^(2^i).
    try map.list_begin("INDEX_MLE_FACTORS");
    var square = E.generator;
    for (0..34) |_| {
        try map.item(literal(E.one.add(square)));
        square = square.square();
    }
    try map.list_end();
}

/// A table block's coordinates, flattened into terms.
fn terms_build(terms: *Terms, blocks: *const Blocks, sources: *const [blocks_max]KappaSource) void {
    terms.count = 0;
    for (blocks.slice(), sources) |*block, source| {
        for (0..block.coords_count) |index| {
            const coord = block.coords_start + @as(u32, @intCast(index));
            terms.start[coord] = terms.count;
            terms.length[coord] = 0;
            terms.difference_start[coord] = 0;
            terms.difference_length[coord] = 0;
            if (source.source < 2) continue;
            assert(source.source - 2 == block.owner.?);
            assert(terms.count + claim_pool.sum_atoms_max <= terms_max);
            const base = verifier_layout.global_column_bases[source.source - 2];
            const written = claim_pool.coord_terms(
                &blocks.coords[coord],
                base,
                terms.terms[terms.count..],
            );
            terms.length[coord] = written;
            terms.count += written;
        }
    }
    differences_build(terms, blocks, sources);
}

/// A pull block coordinate's difference from its push twin's, as merged terms appended after
/// every coordinate's own.
fn differences_build(
    terms: *Terms,
    blocks: *const Blocks,
    sources: *const [blocks_max]KappaSource,
) void {
    for (side_starts[1]..side_starts[2]) |pull_index| {
        const pull = &blocks.blocks[pull_index];
        const push = &blocks.blocks[pull_index - side_starts[1]];
        assert(std.meta.eql(sources[pull_index], sources[pull_index - side_starts[1]]));
        assert(pull.coords_count == push.coords_count);
        for (0..pull.coords_count) |index| {
            const p = pull.coords_start + @as(u32, @intCast(index));
            const q = push.coords_start + @as(u32, @intCast(index));
            assert((claim_pool.coord_kind(&blocks.coords[p]) == .index) ==
                (claim_pool.coord_kind(&blocks.coords[q]) == .index));
            var merged: [claim_pool.difference_terms_max]Term = undefined;
            const count = claim_pool.coord_difference(.{
                .a = terms.own(p),
                .b = terms.own(q),
            }, &merged);
            assert(terms.count + count <= terms_max);
            terms.difference_start[p] = terms.count;
            terms.difference_length[p] = count;
            @memcpy(terms.terms[terms.count..][0..count], merged[0..count]);
            terms.count += count;
        }
    }
}

/// The first block of each block group.
fn block_groups(sources: *const [blocks_max]KappaSource, target: *[blocks_max]u32) []const u32 {
    var count: u32 = 0;
    for (sources, 0..) |source, block| {
        const side_start = std.mem.indexOfScalar(u32, &side_starts, @intCast(block)) != null;
        if (!side_start and std.meta.eql(source, sources[block - 1])) continue;
        target[count] = @intCast(block);
        count += 1;
    }
    assert(count >= side_starts.len - 1);
    assert(target[0] == 0);
    return target[0..count];
}

fn block_placeholders(
    map: *Map,
    blocks: *const Blocks,
    sources: *const [blocks_max]KappaSource,
) Error!void {
    var groups_buffer: [blocks_max]u32 = undefined;
    const groups = block_groups(sources, &groups_buffer);
    assert(groups.len <= blocks_max);
    assert(blocks.blocks_count == blocks_max);
    try map.list("SIDE_BLOCK_START", &side_starts);
    try map.scalar("N_BLOCKS", side_starts[3]);
    try map.scalar("N_COORDS", blocks.coords_count);
    try map.scalar("N_BLOCK_GROUPS", groups.len);
    try map.list_begin("BLOCK_GROUP_START");
    for (groups) |start| try map.item(start);
    try map.item(blocks_max);
    try map.list_end();
    try map.list_begin("SIDE_GROUP_START");
    for (side_starts) |side_start| {
        var below: u32 = 0;
        for (groups) |start| below += @intFromBool(start < side_start);
        try map.item(below);
    }
    try map.list_end();
    try map.list_begin("BLOCK_KAPPA_SRC");
    for (sources) |source| try map.item(source.source);
    try map.list_end();
    try map.list_begin("BLOCK_KAPPA_ADJ");
    for (sources) |source| try map.item(source.adj);
    try map.list_end();
    try map.list_begin("BLOCK_TABLE");
    for (sources) |source| {
        const table = if (source.source >= 2) source.source - 2 else tables_count;
        try map.item(table);
    }
    try map.list_end();
    try map.list_begin("BLOCK_SIDE");
    for (0..blocks_max) |block| {
        var side: u32 = 0;
        while (block >= side_starts[side + 1]) side += 1;
        try map.item(side);
    }
    try map.list_end();
    try map.list_begin("BLOCK_COORD_OFF");
    for (blocks.slice()) |*block| try map.item(block.coords_start);
    try map.list_end();
    try map.list_begin("BLOCK_COORD_COUNT");
    for (blocks.slice()) |*block| try map.item(block.coords_count);
    try map.list_end();
}

fn coord_placeholders(map: *Map, scratch: *const Scratch) Error!void {
    const blocks = &scratch.blocks;
    const terms = &scratch.terms;
    const coords = blocks.coords[0..blocks.coords_count];
    const claims = scratch.pool.coords_slice();
    assert(claims.len == coords.len);
    try map.list_begin("COORD_TYPE");
    for (coords) |*coord| try map.item(@backingInt(claim_pool.coord_kind(coord)));
    try map.list_end();
    try map.list_begin("COORD_CONST");
    for (coords) |*coord| try map.item(claim_pool.coord_scale(coord));
    try map.list_end();
    try map.list_begin("COORD_PADDING");
    for (blocks.padding[0..coords.len]) |padding| try map.item(padding);
    try map.list_end();
    try map.list("COORD_TERM_OFF", terms.start[0..coords.len]);
    try map.list("COORD_TERM_COUNT", terms.length[0..coords.len]);
    try map.list_begin("COORD_FRESH");
    for (claims) |claim| try map.item(claim.fresh);
    try map.list_end();
    var fresh_count: u32 = 0;
    try map.list_begin("COORD_FRESH_POS");
    for (claims) |claim| {
        assert(claim.fresh <= 1);
        try map.item(fresh_count);
        fresh_count += claim.fresh;
    }
    try map.list_end();
    try map.scalar("N_FRESH", fresh_count);
    try map.scalar("N_BUS_CLAIMS", fresh_count);
    try map.list_begin("COORD_CLAIM_SLOT");
    for (claims) |claim| try map.item(claim.slot);
    try map.list_end();
    try map.list("COORD_DIFF_OFF", terms.difference_start[0..coords.len]);
    try map.list("COORD_DIFF_COUNT", terms.difference_length[0..coords.len]);
}

fn term_placeholders(map: *Map, terms: *const Terms) Error!void {
    const all = terms.slice();
    assert(all.len <= terms_max);
    try map.list_begin("TERM_TYPE");
    for (all) |term| try map.item(@backingInt(term.kind));
    try map.list_end();
    try map.list_begin("TERM_CONST");
    for (all) |term| try map.item(term.constant);
    try map.list_end();
    try map.list_begin("TERM_COL_A");
    for (all) |term| try map.item(term.column_a);
    try map.list_end();
    try map.list_begin("TERM_COL_B");
    for (all) |term| try map.item(term.column_b);
    try map.list_end();
    assert(map.entries_count >= 4);
}

const PointBuffer = enum(u32) { zeta = 0, rho = 1, pi = 2, qkeccak_rho = 3, keccak_out = 4 };

const ClaimDescriptor = struct {
    buffer: PointBuffer,
    column: u32,
    qkeccak_slot: u32,
    source: KappaSource,
};

const Compact = [vm_layout.columns_count]?u32;

fn compact_column(compact: *const Compact, column: u32) u32 {
    assert(column < compact.len);
    assert(compact[column] != null);
    return compact[column].?;
}

fn claim_descriptor(site: claim_pool.ClaimSite, compact: *const Compact) ClaimDescriptor {
    const qkeccak = compact_column(compact, vm_layout.qkeccak);
    const result: ClaimDescriptor = switch (site) {
        .framework => |framework| .{
            .buffer = .zeta,
            .column = compact_column(compact, framework.column),
            .qkeccak_slot = 0,
            .source = framework.source,
        },
        .table_column => |table_column| blk: {
            const source: KappaSource = .{ .source = 2 + table_column.table, .adj = 0 };
            const lane = verifier_layout.keccak_column(table_column.column) orelse break :blk .{
                .buffer = .rho,
                .column = compact_column(compact, table_column.column),
                .qkeccak_slot = 0,
                .source = source,
            };
            break :blk switch (lane) {
                .slot => |slot| .{
                    .buffer = .qkeccak_rho,
                    .column = qkeccak,
                    .qkeccak_slot = slot,
                    .source = source,
                },
                .virtual => .{
                    .buffer = .keccak_out,
                    .column = qkeccak,
                    .qkeccak_slot = 0,
                    .source = source,
                },
            };
        },
        .memory_limb => |column| .{
            .buffer = .pi,
            .column = compact_column(compact, column),
            .qkeccak_slot = 0,
            .source = .{ .source = 1, .adj = 0 },
        },
    };
    assert(result.source.source < 2 + tables_count);
    if (result.buffer == .qkeccak_rho) assert(result.column == qkeccak);
    return result;
}

/// The claim pool's descriptors. Upstream: `claim_placeholders`.
fn claim_placeholders(map: *Map, pool: *const claim_pool.Pool, log_bytecode: u32) Error!void {
    var compact: Compact = undefined;
    var committed: u32 = 0;
    for (vm_layout.col_kappa_sources(log_bytecode), &compact) |source, *index| {
        index.* = if (source != null) committed else null;
        committed += @intFromBool(source != null);
    }
    const sites = pool.sites_slice();
    var claims: [claim_pool.pool_max]ClaimDescriptor = undefined;
    for (sites, claims[0..sites.len]) |site, *claim| claim.* = claim_descriptor(site, &compact);
    const all = claims[0..sites.len];
    try map.scalar("N_CLAIMS", all.len);
    try map.list_begin("CLAIM_POINT_BUF");
    for (all) |claim| try map.item(@backingInt(claim.buffer));
    try map.list_end();
    try map.list_begin("CLAIM_COMMITTED_COL");
    for (all) |claim| try map.item(claim.column);
    try map.list_end();
    try map.list_begin("CLAIM_KAPPA_SRC");
    for (all) |claim| try map.item(claim.source.source);
    try map.list_end();
    try map.list_begin("CLAIM_KAPPA_ADJ");
    for (all) |claim| try map.item(claim.source.adj);
    try map.list_end();
    try map.list_begin("CLAIM_QKECCAK_SLOT_BITS");
    for (all) |claim| {
        for (0..vm_keccak.slot_log) |bit| try map.item(claim.qkeccak_slot >> @intCast(bit) & 1);
    }
    try map.list_end();
    // The output words' claims, then the input words', consecutive in the pool.
    var out_pool: u32 = 0;
    while (all[out_pool].buffer != .keccak_out) out_pool += 1;
    const virtual_words = verifier_layout.keccak_cnt - verifier_layout.keccak_out;
    comptime {
        assert(verifier_layout.keccak_inw ==
            verifier_layout.keccak_out + verifier_keccak.output_words);
        assert(verifier_layout.keccak_inw + verifier_keccak.input_words ==
            verifier_layout.keccak_cnt);
    }
    for (all, 0..) |claim, index| {
        const is_virtual = index >= out_pool and index < out_pool + virtual_words;
        assert((claim.buffer == .keccak_out) == is_virtual);
    }
    try map.scalar("KECCAK_OUT_POOL", out_pool);
    const stacked = 1 + (all.len - virtual_words) + 1;
    assert(stacked <= constants.stacked_claims_max);
    try map.scalar("QKECCAK_COMMITTED_COL", compact_column(&compact, vm_layout.qkeccak));
}

const factors_row_max = verifier_keccak.embed_bits;
const factors_max = verifier_keccak.pack * factors_row_max;

const Factored = struct {
    rows: [verifier_keccak.pack][factors_row_max]u64,
    lengths: [verifier_keccak.pack]u32,
    factors: [factors_max]u64,
    factors_count: u32,

    fn factors_slice(factored: *const Factored) []const u64 {
        assert(factored.factors_count <= factors_max);
        assert(factored.factors_count > 0);
        return factored.factors[0..factored.factors_count];
    }
};

/// The Keccak reduction's RMFE projection and embedding, iota, linear layer, and word windows.
/// Upstream: `keccak_placeholders`.
fn keccak_placeholders(map: *Map, scratch: *Scratch) Error!void {
    const shape = keccak_shape_min();
    assert(shape.segments() > 1);
    factored_build(&scratch.factored);
    try factor_placeholders(map, &scratch.factored);
    try iota_placeholders(map, shape);
    try projection_placeholders(map, &scratch.line);
    try embedding_placeholders(map, &scratch.line, &scratch.factored);
    var used: [64]u32 = @splat(0);
    for (keccak.rho_offsets) |rotation| {
        used[rotation] = 1;
        used[(@as(u32, rotation) + 1) % 64] = 1;
    }
    assert(used[0] == 1);
    try map.list("KECCAK_SHIFT_USED", &used);
    try keccak_window_placeholders(map, shape.segments());
}

fn window_scale(w: verifier_keccak.Window) u192 {
    const num = primitives_field.g_pow(w.to);
    const den = primitives_field.g_pow(w.from).invert();
    assert(den.multiply(primitives_field.g_pow(w.from)).word == K.one.word);
    return literal_k(num.multiply(den));
}

const InputWindowEntry = struct {
    from: u32,
    len: u32,
    to: u32,
    word: u32,
    slot: u32,
    order: u32,
};

fn input_window_less(_: void, a: InputWindowEntry, b: InputWindowEntry) bool {
    if (a.from != b.from) return a.from < b.from;
    if (a.len != b.len) return a.len < b.len;
    if (a.to != b.to) return a.to < b.to;
    return a.order < b.order;
}

/// The output and input words as runs of bits. Upstream: `keccak_window_placeholders`.
fn keccak_window_placeholders(map: *Map, segments: u32) Error!void {
    try keccak_output_windows(map);
    try keccak_input_windows(map, segments);
    assert(segments >= 2);
}

fn keccak_output_windows(map: *Map) Error!void {
    for (0..keccak.state_lanes) |w_usize| {
        const w: u32 = @intCast(w_usize);
        const wins = verifier_keccak.output_word_windows(w);
        assert(wins.len == 1 and wins[0].slot == w and wins[0].from == 0);
        assert(wins[0].len == 64 and wins[0].to == 0);
    }
    const max_wins = 2 * (verifier_keccak.output_words - keccak.state_lanes);
    var words: [max_wins]u32 = undefined;
    var wins: [max_wins]verifier_keccak.Window = undefined;
    var count: u32 = 0;
    for (keccak.state_lanes..verifier_keccak.output_words) |w_usize| {
        const w: u32 = @intCast(w_usize);
        for (verifier_keccak.output_word_windows(w)) |win| {
            assert(win.from % 16 == 0 and win.len % 16 == 0);
            words[count] = w;
            wins[count] = win;
            count += 1;
        }
    }
    try map.list("KECCAK_OWIN_WORD", words[0..count]);
    try map.list_begin("KECCAK_OWIN_LANE");
    for (wins[0..count]) |win| try map.item(win.slot);
    try map.list_end();
    try map.list_begin("KECCAK_OWIN_FROM");
    for (wins[0..count]) |win| try map.item(win.from);
    try map.list_end();
    try map.list_begin("KECCAK_OWIN_END");
    for (wins[0..count]) |win| try map.item(win.from + win.len);
    try map.list_end();
    try map.list_begin("KECCAK_OWIN_SCALE");
    for (wins[0..count]) |win| try map.item(window_scale(win));
    try map.list_end();
}

fn keccak_input_windows(map: *Map, segments: u32) Error!void {
    for (0..verifier_layout.keccak_flags) |v_usize| {
        const v: u32 = @intCast(v_usize);
        const wins = verifier_keccak.input_word_windows(v);
        assert(wins.len == 1 and wins[0].slot == verifier_keccak.flag_slot);
        assert(wins[0].from == v and wins[0].len == 1 and wins[0].to == 0);
    }
    const max_entries = 2 * (verifier_keccak.input_words - verifier_layout.keccak_flags);
    var entries: [max_entries]InputWindowEntry = undefined;
    var count: u32 = 0;
    var slot_max: u32 = @max(verifier_keccak.flag_slot, keccak.state_lanes * segments - 1);
    for (verifier_layout.keccak_flags..verifier_keccak.input_words) |v_usize| {
        const v: u32 = @intCast(v_usize);
        for (verifier_keccak.input_word_windows(v)) |win| {
            assert(win.from % 8 == 0 and win.len % 8 == 0);
            entries[count] = .{
                .from = win.from,
                .len = win.len,
                .to = win.to,
                .word = v,
                .slot = win.slot,
                .order = count,
            };
            slot_max = @max(slot_max, win.slot);
            count += 1;
        }
    }
    const all = entries[0..count];
    std.mem.sort(InputWindowEntry, all, {}, input_window_less);
    try emit_input_window_groups(map, all, slot_max);
}

fn emit_input_window_groups(
    map: *Map,
    all: []const InputWindowEntry,
    slot_max: u32,
) Error!void {
    const max_groups = 32;
    var lengths: [max_groups]u32 = undefined;
    var keys: [max_groups]InputWindowEntry = undefined;
    var groups: u32 = 0;
    for (all, 0..) |entry, i| {
        const same = i > 0 and entry.from == all[i - 1].from and
            entry.len == all[i - 1].len and entry.to == all[i - 1].to;
        if (same) {
            lengths[groups - 1] += 1;
        } else {
            assert(groups < max_groups);
            keys[groups] = entry;
            lengths[groups] = 1;
            groups += 1;
        }
    }
    try map.starts("KECCAK_IWIN_START", lengths[0..groups]);
    try map.list_begin("KECCAK_IWIN_FROM");
    for (keys[0..groups]) |key| try map.item(key.from);
    try map.list_end();
    try map.list_begin("KECCAK_IWIN_END");
    for (keys[0..groups]) |key| try map.item(key.from + key.len);
    try map.list_end();
    try map.list_begin("KECCAK_IWIN_SCALE");
    for (keys[0..groups]) |key| {
        try map.item(window_scale(.{ .slot = 0, .from = key.from, .len = key.len, .to = key.to }));
    }
    try map.list_end();
    try map.list_begin("KECCAK_IWIN_WORD");
    for (all) |entry| try map.item(entry.word);
    try map.list_end();
    try map.list_begin("KECCAK_IWIN_SLOT");
    for (all) |entry| try map.item(entry.slot);
    try map.list_end();
    const used = slot_max + 1;
    const total_slots = @as(u32, 1) << vm_keccak.slot_log;
    assert(2 * used > total_slots);
    assert(used <= total_slots);
    try map.scalar("KECCAK_SLOTS_USED", used);
}

fn factored_build(factored: *Factored) void {
    var count: u32 = 0;
    for (verifier_keccak.rmfe_embed, &factored.rows, &factored.lengths) |embed, *row, *length| {
        length.* = poly_factors(embed, row);
        var product: u64 = 1;
        for (row[0..length.*]) |factor| product = carryless_multiply(product, factor);
        assert(product == embed);
        @memcpy(factored.factors[count..][0..length.*], row[0..length.*]);
        count += length.*;
    }
    std.mem.sort(u64, factored.factors[0..count], {}, std.sort.asc(u64));
    var distinct: u32 = 0;
    for (factored.factors[0..count], 0..) |factor, index| {
        if (index > 0 and factor == factored.factors[index - 1]) continue;
        factored.factors[distinct] = factor;
        distinct += 1;
    }
    assert(distinct >= 1);
    factored.factors_count = distinct;
}

fn carryless_multiply(a: u64, b: u64) u64 {
    assert(@clz(a) + @clz(b) >= 64);
    var result: u64 = 0;
    for (0..64) |bit| {
        if (b >> @intCast(bit) & 1 == 1) result ^= a << @intCast(bit);
    }
    if (b == 1) assert(result == a);
    return result;
}

fn poly_divmod(a: u64, m: u64) struct { quotient: u64, remainder: u64 } {
    assert(m != 0);
    const degree = std.math.log2_int(u64, m);
    var quotient: u64 = 0;
    var remainder = a;
    for (0..64) |_| {
        if (remainder == 0 or std.math.log2_int(u64, remainder) < degree) break;
        const shift = std.math.log2_int(u64, remainder) - degree;
        quotient |= @as(u64, 1) << shift;
        remainder ^= m << shift;
    }
    assert(remainder == 0 or std.math.log2_int(u64, remainder) < degree);
    return .{ .quotient = quotient, .remainder = remainder };
}

const trial_divisors_max = 1 << 16;

fn poly_factors(p: u64, target: *[factors_row_max]u64) u32 {
    assert(p != 0);
    var remaining = p;
    var divisor: u64 = 2;
    var count: u32 = 0;
    for (0..trial_divisors_max) |_| {
        if (remaining <= 1) break;
        if (64 - @clz(divisor) > 64 - @clz(remaining)) break;
        const division = poly_divmod(remaining, divisor);
        if (division.remainder == 0) {
            assert(count < factors_row_max);
            target[count] = divisor;
            count += 1;
            remaining = division.quotient;
        } else {
            divisor += 1;
        }
    } else unreachable;
    assert(remaining == 1);
    return count;
}

fn bit_count(word: u64) u32 {
    const result: u32 = 64 - @clz(word);
    assert(result <= 64);
    if (result > 0) assert(word >> @intCast(result - 1) == 1);
    return result;
}

fn factor_placeholders(map: *Map, factored: *const Factored) Error!void {
    const factors = factored.factors_slice();
    assert(factors.len <= factors_max);
    var lengths: [factors_max]u32 = undefined;
    for (factors, lengths[0..factors.len]) |factor, *length| length.* = @popCount(factor);
    try map.starts("KECCAK_FAC_START", lengths[0..factors.len]);
    try map.list_begin("KECCAK_FAC_IDX");
    for (factors) |factor| {
        assert(bit_count(factor) <= verifier_keccak.embed_bits);
        for (0..verifier_keccak.embed_bits) |bit| {
            if (factor >> @intCast(bit) & 1 == 1) try map.item(bit);
        }
    }
    try map.list_end();
}

fn iota_placeholders(map: *Map, shape: keccak_gkr.Shape) Error!void {
    assert(shape.depth == constants.keccak_depth);
    const layers_count = shape.depth * shape.segments();
    assert(layers_count == keccak.rounds);
    var lengths: [keccak.rounds]u32 = undefined;
    for (&lengths, 0..) |*length, at| {
        length.* = 0;
        const round = iota_round(shape, @intCast(at));
        for (0..7) |i| length.* += @intFromBool(iota_flips(round, @intCast(i)));
    }
    try map.starts("KECCAK_IOTA_START", &lengths);
    try map.list_begin("KECCAK_IOTA_IDX");
    for (0..layers_count) |at| {
        const round = iota_round(shape, @intCast(at));
        for (0..7) |i| {
            if (iota_flips(round, @intCast(i))) try map.item(i);
        }
    }
    try map.list_end();
}

fn iota_round(shape: keccak_gkr.Shape, at: u32) u32 {
    const segments = shape.segments();
    assert(at < shape.depth * segments);
    const result = shape.round(at % segments, at / segments);
    assert(result >= 1);
    assert(result <= keccak.rounds);
    return result;
}

fn iota_flips(round: u32, i: u32) bool {
    assert(i < 7);
    assert(round >= 1);
    return positions.iota_bit(round, (@as(u32, 1) << @intCast(i)) - 1);
}

fn projection_placeholders(map: *Map, line: *StraightLine) Error!void {
    const pack = verifier_keccak.pack;
    line.rows_count = verifier_keccak.product_bits;
    line.inputs = pack;
    for (0..verifier_keccak.product_bits) |coefficient| {
        var length: u32 = 0;
        for (verifier_keccak.rmfe_project, 0..) |projection, instance| {
            if (projection >> @intCast(coefficient) & 1 == 0) continue;
            line.rows[coefficient][length] = @intCast(instance);
            length += 1;
        }
        assert(length >= 1);
        line.lengths[coefficient] = length;
    }
    line.run();
    assert(line.ops_count >= 1);
    try line_placeholders(map, line, .{
        .a = "KECCAK_PROJ_A",
        .b = "KECCAK_PROJ_B",
        .out = "KECCAK_PROJ_OUT",
    });
    try map.scalar("KECCAK_PROJ_CELLS", pack + line.ops_count);
}

fn embedding_placeholders(map: *Map, line: *StraightLine, factored: *const Factored) Error!void {
    const factors = factored.factors_slice();
    var bits_max: u32 = 0;
    for (factors) |factor| bits_max = @max(bits_max, bit_count(factor));
    try map.scalar("KECCAK_FAC_DEG", bits_max);
    line.rows_count = verifier_keccak.pack;
    line.inputs = @intCast(factors.len);
    for (factored.rows, factored.lengths, 0..) |row, length, index| {
        for (row[0..length], line.rows[index][0..length]) |factor, *entry| {
            const found = std.sort.binarySearch(u64, factors, factor, order_u64);
            assert(found != null);
            entry.* = @intCast(found.?);
        }
        assert(length >= 1);
        line.lengths[index] = length;
    }
    line.run();
    try line_placeholders(map, line, .{
        .a = "KECCAK_EMB_A",
        .b = "KECCAK_EMB_B",
        .out = "KECCAK_EMB_OUT",
    });
    try map.scalar("KECCAK_FAC_N", factors.len);
    try map.scalar("KECCAK_EMB_CELLS", factors.len + line.ops_count);
}

fn order_u64(key: u64, item: u64) std.math.Order {
    return std.math.order(key, item);
}

fn line_placeholders(
    map: *Map,
    line: *const StraightLine,
    comptime names: struct { a: []const u8, b: []const u8, out: []const u8 },
) Error!void {
    assert(line.ops_count >= 1);
    assert(line.rows_count >= 1);
    try map.list_begin(names.a);
    for (line.ops[0..line.ops_count]) |op| try map.item(op[0]);
    try map.list_end();
    try map.list_begin(names.b);
    for (line.ops[0..line.ops_count]) |op| try map.item(op[1]);
    try map.list_end();
    try map.list_begin(names.out);
    for (0..line.rows_count) |row| try map.item(line.output(@intCast(row)));
    try map.list_end();
}

const straight_rows_max = @max(verifier_keccak.product_bits, verifier_keccak.pack);
const straight_row_max = @max(verifier_keccak.pack, factors_row_max);
const straight_values_max = 128;

const StraightLine = struct {
    rows: [straight_rows_max][straight_row_max]u32,
    lengths: [straight_rows_max]u32,
    rows_count: u32,
    inputs: u32,
    ops: [straight_values_max][2]u32,
    ops_count: u32,
    counts: [straight_values_max * straight_values_max]u16,

    fn run(line: *StraightLine) void {
        assert(line.rows_count <= straight_rows_max);
        assert(line.inputs < straight_values_max);
        line.ops_count = 0;
        for (0..straight_values_max) |_| {
            const pair = line.most_shared() orelse break;
            assert(line.inputs + line.ops_count < straight_values_max);
            const value = line.inputs + line.ops_count;
            line.ops[line.ops_count] = pair;
            line.ops_count += 1;
            for (0..line.rows_count) |row| {
                line.apply(@intCast(row), .{ .pair = pair, .value = value });
            }
        } else unreachable;
    }

    fn most_shared(line: *StraightLine) ?[2]u32 {
        const values = line.inputs + line.ops_count;
        assert(values <= straight_values_max);
        for (0..values) |a| @memset(line.counts[a * straight_values_max ..][0..values], 0);
        for (0..line.rows_count) |row| line.pairs_count(@intCast(row));
        var best: ?[2]u32 = null;
        var best_count: u16 = 0;
        for (0..values) |a| {
            for (a..values) |b| {
                const count = line.counts[a * straight_values_max + b];
                if (count <= best_count) continue;
                best = .{ @intCast(a), @intCast(b) };
                best_count = count;
            }
        }
        if (best) |pair| assert(pair[0] <= pair[1]);
        return best;
    }

    fn pairs_count(line: *StraightLine, row: u32) void {
        assert(row < line.rows_count);
        const length = line.lengths[row];
        assert(length <= straight_row_max);
        var sorted: [straight_row_max]u32 = undefined;
        @memcpy(sorted[0..length], line.rows[row][0..length]);
        std.mem.sort(u32, sorted[0..length], {}, std.sort.asc(u32));
        for (0..length) |i| {
            if (i > 0 and sorted[i] == sorted[i - 1]) continue;
            const a = sorted[i];
            if (i + 1 < length and sorted[i + 1] == a) {
                line.counts[a * straight_values_max + a] += 1;
            }
            for (i + 1..length) |j| {
                if (sorted[j] == a or sorted[j] == sorted[j - 1] and j > i + 1) continue;
                line.counts[a * straight_values_max + sorted[j]] += 1;
            }
        }
    }

    fn apply(line: *StraightLine, row: u32, op: struct { pair: [2]u32, value: u32 }) void {
        assert(row < line.rows_count);
        const entries = &line.rows[row];
        const length = &line.lengths[row];
        assert(length.* <= straight_row_max);
        const a = std.mem.indexOfScalar(u32, entries[0..length.*], op.pair[0]) orelse return;
        std.mem.copyForwards(u32, entries[a .. length.* - 1], entries[a + 1 .. length.*]);
        length.* -= 1;
        if (std.mem.indexOfScalar(u32, entries[0..length.*], op.pair[1])) |b| {
            std.mem.copyForwards(u32, entries[b .. length.* - 1], entries[b + 1 .. length.*]);
            entries[length.* - 1] = op.value;
        } else {
            std.mem.copyBackwards(u32, entries[a + 1 .. length.* + 1], entries[a..length.*]);
            entries[a] = op.pair[0];
            length.* += 1;
        }
        assert(length.* >= 1);
    }

    fn output(line: *const StraightLine, row: u32) u32 {
        assert(row < line.rows_count);
        assert(line.lengths[row] == 1);
        return line.rows[row][0];
    }
};

/// The F192 coordinate basis and the ring switch's points. Upstream: `field_placeholders`.
fn field_placeholders(map: *Map) Error!void {
    try map.list_begin("COORD_BASIS");
    for (0..192) |i| {
        const bit = @as(u64, 1) << @intCast(i % 64);
        const basis: E = .{
            .c0 = if (i < 64) bit else 0,
            .c1 = if (i >= 64 and i < 128) bit else 0,
            .c2 = if (i >= 128) bit else 0,
        };
        try map.item(literal(basis));
    }
    try map.list_end();
    // The ring-switch target's Horner points, inverted: w_p = 1 / z_p, z_p = x^(2^(64 - 8p)) in K.
    try map.list_begin("RING_W");
    for (0..8) |p| {
        var z: E = .{ .c0 = 2, .c1 = 0, .c2 = 0 };
        for (0..(64 - 8 * p) % 64) |_| z = z.square();
        const w = z.invert();
        assert(w.multiply(z).equal(E.one));
        try map.item(literal(w));
    }
    try map.list_end();
    assert(map.entries_count >= 2);
}

/// One candidate of the stacked opening: the WHIR ladder of one size at one rate.
/// Upstream: `OpeningShape`.
const OpeningShape = struct {
    whir: child.WhirLevels,

    fn init(target: *OpeningShape, shape: struct { mu: u32, log_inv_rate: u32 }) void {
        const exists = target.whir.init(.{ .mu = shape.mu, .log_inv_rate = shape.log_inv_rate });
        assert(exists);
        for (0..target.levels()) |level| {
            const words = target.row_words(@intCast(level));
            const bytes = if (level == 0) 8 * words else 24 * words;
            assert(bytes <= 1024);
            assert(words % 4 == 0);
        }
    }

    fn levels(shape: *const OpeningShape) u32 {
        assert(shape.whir.config.levels >= 1);
        assert(shape.whir.config.levels <= constants.whir_levels_max);
        return shape.whir.config.levels;
    }

    fn yr_log_len(shape: *const OpeningShape) u32 {
        const result = shape.whir.log_message_columns[shape.levels() - 1];
        assert(result <= constants.residual_log_max);
        assert(result <= shape.whir.log_message_columns[0]);
        return result;
    }

    fn folds(shape: *const OpeningShape, level: u32) u32 {
        assert(level < shape.levels());
        const result = shape.whir.config.folds[level];
        assert(result <= constants.folding_factor_initial);
        return result;
    }

    fn row_words(shape: *const OpeningShape, level: u32) u32 {
        const result = @as(u32, 1) << @intCast(shape.folds(level));
        assert(result >= 1);
        assert(result <= constants.leaf_words_max);
        return result;
    }

    fn queries(shape: *const OpeningShape, level: u32) u32 {
        assert(level < shape.levels());
        const result = shape.whir.config.queries[level];
        assert(result <= constants.queries_max);
        return result;
    }

    fn tree_depth(shape: *const OpeningShape, level: u32) u32 {
        assert(level < shape.levels());
        const result = shape.whir.depth[level];
        assert(result <= constants.height_max);
        return result;
    }

    fn cap_depth(shape: *const OpeningShape, level: u32) u32 {
        const depth = shape.tree_depth(level);
        const result = child.merkle_cap_depth(.{ .queries = shape.queries(level), .depth = depth });
        assert(result <= depth);
        assert(result <= child.cap_depth_max);
        return result;
    }

    /// The query positions one squeezed word carries.
    fn positions(shape: *const OpeningShape, level: u32) u32 {
        const depth = shape.tree_depth(level);
        assert(depth >= 1);
        const result = 192 / depth;
        assert(result >= 1);
        return result;
    }

    fn squeezes(shape: *const OpeningShape, level: u32) u32 {
        const result: u32 = @intCast(stdx.div_ceil(shape.queries(level), shape.positions(level)));
        assert(result >= 1);
        assert(result * shape.positions(level) >= shape.queries(level));
        return result;
    }

    fn folds_before(shape: *const OpeningShape, level: u32) u32 {
        assert(level <= shape.levels());
        var result: u32 = 0;
        for (shape.whir.config.folds[0..level]) |fold| result += fold;
        assert(result <= constants.stack_log_max);
        return result;
    }

    fn positions_before(shape: *const OpeningShape, level: u32) u32 {
        assert(level <= shape.levels());
        var result: u32 = 0;
        for (0..level) |lv| {
            const index: u32 = @intCast(lv);
            result += shape.squeezes(index) * shape.positions(index);
        }
        return result;
    }

    fn positions_total(shape: *const OpeningShape) u32 {
        return shape.positions_before(shape.levels());
    }
};

const CandidateTable = enum {
    n_levels,
    yr_level,
    yr_log_len,
    yr_len,
    total_folds,
    positions_total,
};

fn candidate_value(shape: *const OpeningShape, table: CandidateTable) u32 {
    assert(shape.levels() >= 1);
    assert(shape.yr_log_len() < 32);
    return switch (table) {
        .n_levels => shape.levels(),
        .yr_level => shape.levels() - 1,
        .yr_log_len => shape.yr_log_len(),
        .yr_len => @as(u32, 1) << @intCast(shape.yr_log_len()),
        .total_folds => shape.folds_before(shape.levels()),
        .positions_total => shape.positions_total(),
    };
}

const LevelTable = enum {
    queries,
    folds,
    leaf_cells,
    tree_depth,
    cap_depth,
    squeezes,
    log_message_columns,
    residual_fold_offset,
    residual_prefix_length,
    folds_offset,
    positions_offset,
};

fn level_value(shape: *const OpeningShape, table: LevelTable, level: u32) u32 {
    assert(level < constants.whir_levels_max);
    if (level >= shape.levels()) return 0;
    assert(shape.levels() <= constants.whir_levels_max);
    return switch (table) {
        .queries => shape.queries(level),
        .folds => shape.folds(level),
        // 16-byte cells per leaf row: level 0 is F64 (two lanes a cell), deeper levels are F192
        // (three cells for every two lanes).
        .leaf_cells => if (level == 0)
            shape.row_words(level) / 2
        else
            3 * shape.row_words(level) / 2,
        .tree_depth => shape.tree_depth(level),
        .cap_depth => shape.cap_depth(level),
        .squeezes => shape.squeezes(level),
        .log_message_columns => shape.whir.log_message_columns[level],
        .residual_fold_offset => shape.folds_before(level + 1),
        .residual_prefix_length => shape.whir.log_message_columns[level] - shape.yr_log_len(),
        .folds_offset => shape.folds_before(level),
        .positions_offset => shape.positions_before(level),
    };
}

const Candidates = struct {
    shapes: []const OpeningShape,
    sizes: u32,
    levels_max: u32,
};

/// The stacked opening's candidate tables. Upstream: `opening_placeholders`.
fn opening_placeholders(map: *Map, scratch: *Scratch, log_bytecode: u32) Error!void {
    const size_min = verifier.min_execution_stacked_log(log_bytecode);
    const size_max = constants.stack_log_max;
    assert(size_min <= size_max);
    assert(size_min > constants.stack_log_min);
    try map.scalar("ZERO_LANES_CAP", (@as(u32, 1) << constants.folding_factor_initial) / 2);
    const sizes = size_max - size_min + 1;
    comptime assert(constants.log_inv_rate_min == 1);
    var count: u32 = 0;
    var levels_max: u32 = 0;
    for (constants.log_inv_rate_min..constants.log_inv_rate_max + 1) |rate| {
        for (size_min..size_max + 1) |size| {
            const shape = &scratch.shapes[count];
            shape.init(.{ .mu = @intCast(size), .log_inv_rate = @intCast(rate) });
            levels_max = @max(levels_max, shape.levels());
            count += 1;
        }
    }
    assert(count == sizes * (constants.log_inv_rate_max - constants.log_inv_rate_min + 1));
    const candidates: Candidates = .{
        .shapes = scratch.shapes[0..count],
        .sizes = sizes,
        .levels_max = levels_max,
    };
    try candidate_tables(map, &candidates);
    try opening_caps(map, &candidates);
    try map.scalar("LIG_MIN_LOG_SIZE", size_min);
    try map.scalar("LIG_N_LOG_SIZES", sizes);
    try map.scalar("LIG_MIN_SHIFT_INV", literal_k(primitives_field.g_pow(size_min).invert()));
    try committed_column_placeholders(map, log_bytecode);
    try vanish_placeholders(map, &scratch.vanish, opening_most(&candidates, .message_columns));
}

fn candidate_tables(map: *Map, candidates: *const Candidates) Error!void {
    assert(candidates.shapes.len >= candidates.sizes);
    assert(candidates.shapes.len % candidates.sizes == 0);
    try candidate_table(map, "LIG_N_LEVELS", .n_levels, candidates, true);
    try candidate_table(map, "LIG_YR_LEVEL", .yr_level, candidates, true);
    try candidate_table(map, "LIG_YR_LOG_LEN", .yr_log_len, candidates, true);
    try candidate_table(map, "LIG_YR_LEN", .yr_len, candidates, false);
    try candidate_table(map, "LIG_TOTAL_FOLDS", .total_folds, candidates, false);
    try candidate_table(map, "LIG_POS_TOTAL", .positions_total, candidates, false);
    try level_table(map, "LIG_QUERIES", .queries, candidates, false);
    try level_table(map, "LIG_FOLDS", .folds, candidates, true);
    try level_table(map, "LIG_LEAF_CELLS", .leaf_cells, candidates, true);
    try level_table(map, "LIG_TREE_DEPTH", .tree_depth, candidates, false);
    try level_table(map, "LIG_CAP_DEPTH", .cap_depth, candidates, false);
    try level_table(map, "LIG_SQUEEZES", .squeezes, candidates, false);
    try level_table(map, "LIG_LOG_MSG_COLS", .log_message_columns, candidates, true);
    try level_table(map, "LIG_RESIDUAL_FOLD_OFF", .residual_fold_offset, candidates, true);
    try level_table(map, "LIG_RESIDUAL_PREFIX_LEN", .residual_prefix_length, candidates, false);
    try level_table(map, "LIG_FOLDS_OFF", .folds_offset, candidates, true);
    try level_table(map, "LIG_POS_OFF", .positions_offset, candidates, false);
}

fn candidate_table(
    map: *Map,
    comptime name: []const u8,
    comptime table: CandidateTable,
    candidates: *const Candidates,
    size_only: bool,
) Error!void {
    const shapes = candidates.shapes;
    assert(shapes.len >= 1);
    try map.list_begin(name);
    for (shapes, 0..) |*shape, index| {
        const value = candidate_value(shape, table);
        if (size_only) assert(value == candidate_value(&shapes[index % candidates.sizes], table));
        try map.item(value);
    }
    try map.list_end();
}

fn level_table(
    map: *Map,
    comptime name: []const u8,
    comptime table: LevelTable,
    candidates: *const Candidates,
    size_only: bool,
) Error!void {
    const shapes = candidates.shapes;
    assert(shapes.len >= 1);
    try map.list_begin(name);
    for (shapes, 0..) |*shape, index| {
        const first = &shapes[index % candidates.sizes];
        for (0..candidates.levels_max) |level| {
            const value = level_value(shape, table, @intCast(level));
            if (size_only) assert(value == level_value(first, table, @intCast(level)));
            try map.item(value);
        }
    }
    try map.list_end();
}

const Measure = enum {
    windows,
    message_columns,
    yr_log_len,
    row_words,
    positions_total,
};

fn opening_most(candidates: *const Candidates, measure: Measure) u32 {
    assert(candidates.shapes.len >= 1);
    var result: u32 = 0;
    for (candidates.shapes) |*shape| {
        for (0..shape.levels()) |level_index| {
            const level: u32 = @intCast(level_index);
            const value = switch (measure) {
                .windows => opening_windows(shape, level),
                .message_columns => shape.whir.log_message_columns[level],
                .yr_log_len => shape.yr_log_len(),
                .row_words => if (level == 0) 0 else shape.row_words(level),
                .positions_total => shape.positions_total(),
            };
            result = @max(result, value);
        }
    }
    assert(result > 0);
    return result;
}

fn opening_windows(shape: *const OpeningShape, level: u32) u32 {
    const depth = shape.tree_depth(level);
    const cap = shape.cap_depth(level);
    assert(cap >= 2 and cap <= 8);
    const path = depth - cap;
    assert(path % child.query_window_bits == 0);
    const chunks = path / child.query_window_bits;
    assert(chunks >= 1 and chunks <= 4);
    return shape.positions(level) * (chunks + 1);
}

fn opening_caps(map: *Map, candidates: *const Candidates) Error!void {
    for (candidates.shapes) |*shape| {
        assert(shape.yr_log_len() <= shape.folds(0));
        assert(shape.folds(0) == constants.folding_factor_initial);
        assert(shape.levels() > 1);
    }
    try map.scalar("QUERY_WINDOWS_CAP", opening_most(candidates, .windows));
    try map.scalar("LIG_POS_CAP", opening_most(candidates, .positions_total));
    try map.scalar("LIG_LOG_MSG_COLS_CAP", opening_most(candidates, .message_columns));
    try map.scalar("YR_LOG_CAP", opening_most(candidates, .yr_log_len));
    try map.scalar("LIG_ROW_CAP", opening_most(candidates, .row_words));
    try map.scalar("LIG_MAX_LEVELS", candidates.levels_max);
}

fn col_groups(sources: []const KappaSource, target: []u32) []const u32 {
    assert(target.len >= sources.len);
    var count: u32 = 0;
    for (sources, 0..) |source, column| {
        if (column > 0 and std.meta.eql(source, sources[column - 1])) continue;
        target[count] = @intCast(column);
        count += 1;
    }
    if (sources.len > 0) assert(target[0] == 0);
    return target[0..count];
}

fn committed_column_placeholders(map: *Map, log_bytecode: u32) Error!void {
    var committed: [vm_layout.columns_count]KappaSource = undefined;
    var count: u32 = 0;
    for (vm_layout.col_kappa_sources(log_bytecode)) |source| {
        committed[count] = source orelse continue;
        count += 1;
    }
    assert(count >= 1);
    const sources = committed[0..count];
    var groups_buffer: [vm_layout.columns_count]u32 = undefined;
    const groups = col_groups(sources, &groups_buffer);
    assert(groups.len <= count);
    try map.scalar("N_COMMITTED_COLS", count);
    try map.list_begin("COL_KAPPA_SRC");
    for (sources) |source| try map.item(source.source);
    try map.list_end();
    try map.list_begin("COL_KAPPA_ADJ");
    for (sources) |source| try map.item(source.adj);
    try map.list_end();
    try map.scalar("N_COL_GROUPS", groups.len);
    try map.list_begin("COL_GROUP_START");
    for (groups) |start| try map.item(start);
    try map.item(count);
    try map.list_end();
}

fn vanish_placeholders(map: *Map, vanish: *[vanish_max]K, columns_max: u32) Error!void {
    assert(columns_max <= constants.whir_message_log_max);
    var count: u32 = 0;
    for (0..columns_max + 1) |columns| {
        const values = vanish[count..][0 .. columns + 1];
        verifier.subspace_roots(values);
        count += @intCast(values.len);
    }
    assert(count == (columns_max + 1) * (columns_max + 2) / 2);
    try map.list_begin("VANISH_BY_COLS");
    for (vanish[0..count]) |value| try map.item(literal_k(value));
    try map.list_end();
    try map.list_begin("VANISH_INVS_BY_COLS");
    for (vanish[0..count]) |value| {
        assert(value.word != 0);
        try map.item(literal_k(value.invert()));
    }
    try map.list_end();
}

/// The stacked bytecode's claim, the batch's label, and the statement's layout.
/// Upstream: `bytecode_placeholders`.
fn bytecode_placeholders(map: *Map, blocks: *const Blocks, log_bytecode: u32) Error!void {
    try map.scalar("BYTECODE_LOG", log_bytecode);
    var public: u32 = 0;
    for (blocks.coords[0..blocks.coords_count]) |*coord| {
        public += @intFromBool(!coord.sum and coord.atoms[0] == .public);
    }
    assert(public % 2 == 0);
    try map.scalar("BYTECODE_COLS", public / 2);
    const defer_size = log_bytecode + constants.bus_bits + 1;
    try map.scalar("DEFER_SIZE", defer_size);
    try map.scalar("BYTECODE_VARS", log_bytecode + constants.bus_bits);
    const label = keccak.keccak256(deferred.recursion_aggregation_label).halves();
    try map.scalar("AGG_LABEL_0", literal(label[0]));
    try map.scalar("AGG_LABEL_1", literal(label[1]));
    const child_words = 2 + 2 * defer_size;
    const rate = sponge.rate_scalars;
    const padded = stdx.div_ceil(child_words, rate) * rate;
    assert(padded >= child_words);
    try map.scalar("AGG_CHILD_PAD", padded - child_words);
}

/// LeanDA. Upstream: `da_placeholders`.
fn da_placeholders(map: *Map, ntt: *ntt_file.AdditiveNtt) Error!void {
    const root: keccak.Digest = .{ .bytes = da.root_of_padding_blob() };
    const pad = cells.hash_to_scalars(&root);
    try map.scalar("DA_PAD_BLOB_0", literal(pad[0]));
    try map.scalar("DA_PAD_BLOB_1", literal(pad[1]));
    ntt.standard(da.log_codeword_symbols);
    assert(ntt.dimension == da.log_blob_symbols + 1);
    const cell_bits = std.math.log2_int(u32, da.cells_per_row);
    assert(@as(u32, 1) << cell_bits == da.cells_per_row);
    try map.list_begin("DA_VHAT");
    try vhat_tree(map, ntt, .{ .top = da.log_blob_symbols, .depth = cell_bits });
    try vhat_tree(map, ntt, .{ .top = da.log_cell_symbols - 1, .depth = da.log_cell_symbols });
    try map.list_end();
    try map.list_begin("DA_VHAT_COLUMN");
    for (0..cell_bits) |b| {
        for (0..da.log_cell_symbols) |j| {
            const y = @as(u64, 1) << @intCast(da.log_cell_symbols - 1 - j + b);
            try map.item(vhat(ntt, .{ .j = @intCast(j), .y = y }).word);
        }
    }
    try map.list_end();
}

fn vhat(ntt: *const ntt_file.AdditiveNtt, at: struct { j: u32, y: u64 }) K {
    assert(at.j <= da.log_blob_symbols);
    assert(at.y >> @intCast(da.log_blob_symbols - at.j) == 0);
    return ntt.twiddle(da.log_blob_symbols - at.j, at.y);
}

fn vhat_tree(
    map: *Map,
    ntt: *const ntt_file.AdditiveNtt,
    tree: struct { top: u32, depth: u32 },
) Error!void {
    assert(tree.depth < 64);
    assert(tree.depth <= tree.top + 1);
    for (0..@as(u64, 1) << @intCast(tree.depth)) |node| {
        if (node == 0) {
            try map.item(0);
            continue;
        }
        const d = std.math.log2_int(u64, node);
        const y = node - (@as(u64, 1) << d);
        try map.item(vhat(ntt, .{ .j = tree.top - d, .y = y }).word);
    }
}

/// Each address type where a hash's cell 1 holds it, byte 13: its high limb's bit 40.
fn type_cell(typ: u8) u192 {
    const value: E = .{ .c0 = 0, .c1 = @as(u64, typ) << 40, .c2 = 0 };
    assert(value.c0 == 0 and value.c2 == 0);
    return literal(value);
}

/// Both signature schemes' addresses and dispatch tables. Upstream: `signature_placeholders`.
fn signature_placeholders(map: *Map) Error!void {
    const chain_length = lean_xmss.chain_length;
    const group = signatures.digit_group;
    assert(chain_length == 4 and group == 4);
    try map.list_begin("DIGIT_SUMS");
    for (0..std.math.pow(u32, chain_length, group)) |k| {
        var sum: u32 = 0;
        var rest: u32 = @intCast(k);
        for (0..group) |_| {
            sum += rest % chain_length;
            rest /= chain_length;
        }
        assert(rest == 0);
        try map.item(sum);
    }
    try map.list_end();
    const lx_frame = statement.frame_parts(&lean_xmss.wots.frame);
    try map.scalar("LX_FRAME0", literal(lx_frame.first));
    try map.scalar("LX_FRAME", literal(lx_frame.rest));
    const sp_frame = statement.frame_parts(&lean_sphincs.hash.frame);
    try map.scalar("SP_FRAME0", literal(sp_frame.first));
    try map.scalar("SP_FRAME", literal(sp_frame.rest));
    try map.scalar("LX_LEAF_TYPE", type_cell(lean_xmss.hash.adrs_wots_pk));
    try map.scalar("LX_NODE_TYPE", type_cell(lean_xmss.hash.adrs_tree));
    try map.scalar("SP_PK_TYPE", type_cell(lean_sphincs.hash.adrs_wots_pk));
    try map.scalar("SP_TREE_TYPE", type_cell(lean_sphincs.hash.adrs_tree));
    try map.scalar("SP_FORS_TYPE", type_cell(lean_sphincs.hash.adrs_fors_tree));
    try map.scalar("SP_ROOTS_TYPE", type_cell(lean_sphincs.hash.adrs_fors_roots));
    try map.scalar("SP_ENC_TYPE", type_cell(lean_sphincs.hash.adrs_encoding));
}

test {
    _ = @import("claim_pool.zig");
}

const TestStorage = struct {
    storage: Storage,

    fn init(target: *TestStorage, gpa: std.mem.Allocator) !void {
        const needs = Storage.needs();
        target.storage = .{
            .entries = try gpa.alloc(Placeholder, needs.entries),
            .values = try gpa.alloc(u8, needs.value_bytes),
            .scratch = try gpa.alloc(u8, needs.scratch_bytes),
        };
        assert(target.storage.entries.len == entries_max);
        assert(target.storage.scratch.len == scratch_bytes_max);
    }

    fn deinit(test_storage: *TestStorage, gpa: std.mem.Allocator) void {
        assert(test_storage.storage.values.len == value_bytes_max);
        assert(test_storage.storage.entries.len == entries_max);
        gpa.free(test_storage.storage.entries);
        gpa.free(test_storage.storage.values);
        gpa.free(test_storage.storage.scratch);
    }
};

fn test_log_bytecode(gpa: std.mem.Allocator) !u32 {
    const vectors = @import("../testing/vectors.zig");
    const text = try vectors.read(gpa, "generated/zkdsl/guest/log_bytecode.txt");
    defer gpa.free(text);
    assert(text.len >= 1);
    const result = try std.fmt.parseInt(u32, std.mem.trim(u8, text, " \n"), 10);
    assert(result <= constants.bytecode_log_max);
    return result;
}

test "zkdsl: the guest's placeholders are upstream's" {
    const gpa = std.testing.allocator;
    const vectors = @import("../testing/vectors.zig");
    var storage: TestStorage = undefined;
    try storage.init(gpa);
    defer storage.deinit(gpa);
    const log_bytecode = try test_log_bytecode(gpa);
    try std.testing.expectEqual(19, log_bytecode);
    const map = try placeholder_map(&storage.storage, log_bytecode);
    const text = try vectors.read(gpa, "generated/zkdsl/guest/placeholders.txt");
    defer gpa.free(text);
    var lines = std.mem.splitScalar(u8, text, '\n');
    var count: u32 = 0;
    var mismatches: u32 = 0;
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        defer count += 1;
        const separator = std.mem.indexOf(u8, line, " = ") orelse return error.TestUnexpectedResult;
        const name = line[0..separator];
        const value = line[separator + 3 ..];
        if (count >= map.len) {
            std.debug.print("{s}: missing here, upstream {s}\n", .{ name, value });
            mismatches += 1;
            continue;
        }
        const entry = map[count];
        if (std.mem.eql(u8, name, entry.name) and std.mem.eql(u8, value, entry.value)) continue;
        std.debug.print("{s}: upstream {s}\n", .{ name, value });
        std.debug.print("{s}: here {s}\n", .{ entry.name, entry.value });
        mismatches += 1;
    }
    try std.testing.expectEqual(0, mismatches);
    try std.testing.expectEqual(map.len, count);
}

fn test_value(map: []const Placeholder, name: []const u8) []const u8 {
    assert(map.len >= 1);
    assert(std.mem.endsWith(u8, name, suffix));
    for (map) |entry| {
        if (std.mem.eql(u8, entry.name, name)) return entry.value;
    }
    @panic("no such placeholder");
}

fn test_expect_number(map: []const Placeholder, name: []const u8, expected: u64) !void {
    assert(map.len >= 1);
    assert(name.len > suffix.len);
    var buffer: [20]u8 = undefined;
    const text = try std.fmt.bufPrint(&buffer, "{d}", .{expected});
    try std.testing.expectEqualStrings(text, test_value(map, name));
}

fn test_items(value: []const u8) u32 {
    assert(value.len >= 2);
    assert(value[0] == '[');
    if (value.len == 2) return 0;
    return @intCast(std.mem.count(u8, value, ", ") + 1);
}

test "zkdsl: placeholders at another bytecode size keep their shape" {
    const gpa = std.testing.allocator;
    var storage: TestStorage = undefined;
    try storage.init(gpa);
    defer storage.deinit(gpa);
    const log_bytecode = try test_log_bytecode(gpa);
    var names: [entries_max][]const u8 = undefined;
    const guest = try placeholder_map(&storage.storage, log_bytecode);
    for (guest, names[0..guest.len]) |entry, *name| name.* = entry.name;
    const coords = try std.fmt.parseInt(u32, test_value(guest, "N_COORDS_PLACEHOLDER"), 10);
    for ([_]u32{ log_bytecode - 1, log_bytecode + 1 }) |other| {
        const map = try placeholder_map(&storage.storage, other);
        try std.testing.expectEqual(guest.len, map.len);
        for (map, names[0..guest.len]) |entry, name| {
            try std.testing.expectEqualStrings(name, entry.name);
        }
        const size_min = verifier.min_execution_stacked_log(other);
        try test_expect_number(map, "BYTECODE_LOG_PLACEHOLDER", other);
        try test_expect_number(map, "DEFER_SIZE_PLACEHOLDER", other + constants.bus_bits + 1);
        try test_expect_number(map, "LIG_MIN_LOG_SIZE_PLACEHOLDER", size_min);
        const sizes = constants.stack_log_max - size_min + 1;
        const levels = test_value(map, "LIG_N_LEVELS_PLACEHOLDER");
        try std.testing.expectEqual(4 * sizes, test_items(levels));
        const value = test_value(map, "COORD_TYPE_PLACEHOLDER");
        try std.testing.expectEqual(coords, test_items(value));
    }
}
