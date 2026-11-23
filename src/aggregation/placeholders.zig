//! The constants baked into the aggregation guest, `*_PLACEHOLDER` by name.
//!
//! The guest (`guests/lean_ethereum.py`) is compiled with each placeholder replaced by its value,
//! a zkDSL literal: an integer in decimal, a field element as the integer its limbs spell
//! (`c0 | c1 << 64`), a list as `[a, b, c]`. The values derive from the protocol's structure and
//! the bytecode's size alone, so one compiled guest serves every proof layout.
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
const gkr = @import("../prover/gkr.zig");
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
const terms_max = 1024;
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
/// `BTreeMap<String, String>` order). The recursion program's placeholder map depends on table
/// structure and bytecode size, so one compiled guest serves every proof layout. Upstream:
/// `placeholder_map`.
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

    fn scalar(map: *Map, comptime name: []const u8, value: u128) Error!void {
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

    fn item(map: *Map, value: u128) Error!void {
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

    fn decimal(map: *Map, value: u128) Error!void {
        var digits: [std.math.log10_int(@as(u128, std.math.maxInt(u128))) + 1]u8 = undefined;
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

/// A field element as the integer its limbs spell. Upstream: `f128_literal`.
fn literal(value: E) u128 {
    const result = primitives_field.to_u128(value);
    assert(result >> 64 == value.c1);
    assert(@as(u64, @truncate(result)) == value.c0);
    return result;
}

fn literal_k(value: K) u128 {
    const result = literal(E.from_k(value));
    assert(result >> 64 == 0);
    assert(result == value.word);
    return result;
}

/// The bus's least push depth over every execution of this bytecode: the least memory, every
/// table at its floor. The bus grind sends a nonce at every depth the guest admits, which it
/// absorbs with the OOD sample's value, and the root-most layer is binary and never the last.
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
    assert(verifier.bus_grinding_bits(mu) > 0);
    assert(mu > 2);
    try map.scalar("BUS_MIN_MU", mu);
}

/// The placeholders that do not depend on the bytecode: copies of the protocol's, the schemes'
/// and this crate's constants, and the grinds. Upstream: `constants`.
fn constants_placeholders(map: *Map) Error!void {
    assert(map.entries_count >= 1);
    try caps_placeholders(map);
    try tables_placeholders(map);
    try grind_placeholders(map);
    try keccak_constants(map);
    try scheme_constants(map);
    assert(!map.open);
}

/// Buffer caps and memory bounds, the field's tower, and the stacked opening's and the
/// statement's sizes.
fn caps_placeholders(map: *Map) Error!void {
    const mu_cap: u128 = child.mu_cap;
    try map.scalar("STREAM_CAP", child.stream_cap);
    try map.scalar("QW", child.query_window_bits);
    try map.scalar("QUERY_WINDOWS_CAP", child.query_windows_cap);
    try map.scalar("MU_CAP", mu_cap);
    try map.scalar("GKR_ROUNDS_CAP", mu_cap * (mu_cap + 1) / 2 + mu_cap + 2);
    try map.scalar("GKR_POINTS_CAP", (mu_cap + 1) * mu_cap);
    try map.scalar("MIN_LOG_MEM", constants.memory_log_min);
    try map.scalar("MAX_LOG_MEM", constants.memory_log_max);
    // The F128 tower F64[Y]/(Y^2 + xY + 1): Y_TOWER embeds Y for AIR lane reassembly, and
    // Y_INV = Y + x splits a word into its two K limbs.
    const y_tower: E = .{ .c0 = 0, .c1 = 1 };
    const y_inverse = y_tower.invert();
    assert(y_inverse.multiply(y_tower).equal(E.one));
    const generator_inverse = K.generator.invert();
    assert(generator_inverse.multiply(K.generator).word == K.one.word);
    try map.scalar("INV_GEN", literal_k(generator_inverse));
    try map.scalar("Y_TOWER", literal(y_tower));
    try map.scalar("Y_INV", literal(y_inverse));
    // The stacked opening and the statement.
    try map.scalar("N_COLUMN_LOGS", constants.stack_log_max + 1);
    try map.scalar("PCS_MIN_MU", constants.stack_log_min);
    try map.scalar("LIG_N_RATES", constants.log_inv_rate_max - constants.log_inv_rate_min + 1);
    try map.scalar("LOG2_BYTECODE_COLS", constants.bus_bits);
    try map.scalar("STMT_HEADER", statement.statement_header);
}

/// The tables, and the table sumcheck's xi layout from the native verifier's own numbers: a
/// disjoint range of identities per table, then one power per bus tree, shared by every table.
/// Sharing is what lets the target be derived from the trees' leaf claims instead of trusted.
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
    try map.list("N_TABLE_COLS", &widths);
    try map.list("TABLE_COL_BASE", &constraints.xi_offsets(widths));
    try map.scalar("N_COL_EVALS", width_sum);
    try map.scalar("TABLE_COLS_CAP", width_max + 1);
}

/// The grinds, each `grinding_bits` of its challenge's numerator as the prover takes it (zero
/// bits is no nonce): the bus's by the push depth, a sumcheck round of degree `d`, eq factor
/// included, then each other challenge the guest grinds for.
fn grind_placeholders(map: *Map) Error!void {
    const grinding_bits = sponge.grinding_bits;
    const shape = keccak_shape_min();
    try map.list_begin("BUS_GRIND_BITS");
    for (0..64) |mu| try map.item(verifier.bus_grinding_bits(@intCast(mu)));
    try map.list_end();
    try map.scalar("ROUND2_GRIND_BITS", grinding_bits(2));
    try map.scalar("ROUND3_GRIND_BITS", grinding_bits(3));
    try map.scalar("ROUND5_GRIND_BITS", gkr.round_grind);
    try map.scalar("GKR_COMBINER_GRIND_BITS", grinding_bits(constants.bus_trees_count - 1));
    // y: a binary layer's (only ever the root-most, never the last), a radix-four one's, the
    // last layer's doubled.
    try map.scalar("GKR_Y1_GRIND_BITS", gkr.y_grind(1, false));
    try map.scalar("GKR_Y_GRIND_BITS", gkr.y_grind(2, false));
    try map.scalar("GKR_Y_LAST_GRIND_BITS", gkr.y_grind(2, true));
    try map.scalar("XI_GRIND_BITS", grinding_bits(prove.n_xi_powers - 1));
    // The Keccak segment then the lane, 25 lanes in five coordinates.
    try map.scalar("KECCAK_SEG_GRIND_BITS", grinding_bits(shape.segment_log() + 5));
    try map.scalar("KECCAK_S_GRIND_BITS", grinding_bits(verifier_keccak.product_bits - 1));
    try map.scalar("KECCAK_BETA_GRIND_BITS", grinding_bits(2));
    try map.scalar("BATCH_LAM_GRIND_BITS", deferred.batch_lambda_grind_bits);
    try map.scalar("FOLD_GRIND_BITS", constants.fold_grinding_bits);
    try map.scalar("OOD_GRIND_BITS", constants.ood_grinding_bits);
    try map.scalar("QUERY_GRIND_BITS", constants.query_grinding_bits);
    try map.scalar("BATCH_GRIND_BITS", constants.batch_grinding_bits);
    // The batching hints: the challenge's nonce, if it grinds, then per round (g1, g_inf) and
    // its nonce, if any.
    const lambda_nonces: u32 = @intFromBool(deferred.batch_lambda_grind_bits > 0);
    const round_nonces: u32 = @intFromBool(grinding_bits(2) > 0);
    assert(lambda_nonces <= 1);
    assert(round_nonces <= 1);
    try map.scalar("BC_LAM_WORDS", lambda_nonces);
    try map.scalar("BC_ROUND_WORDS", 2 + round_nonces);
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
    assert(isa.state_cells == verifier_layout.keccak_cells);
    try map.scalar("KECCAK_DEPTH", shape.depth);
    try map.scalar("KECCAK_SEGMENTS", shape.segments());
    try map.scalar("KECCAK_SEG_LOG", shape.segment_log());
    try map.scalar("KECCAK_PACK", verifier_keccak.pack);
    try map.scalar("KECCAK_EMBED_BITS", verifier_keccak.embed_bits);
    try map.scalar("KECCAK_PROD_BITS", verifier_keccak.product_bits);
    try map.list_begin("KECCAK_PI");
    for (keccak.pi_lanes) |lane| try map.item(lane);
    try map.list_end();
    try map.list_begin("KECCAK_RHO");
    for (keccak.rho_offsets) |offset| try map.item(offset);
    try map.list_end();
    try map.scalar("KECCAK_STATE", isa.state_cells);
    try map.scalar("QKECCAK_SLOT_LOG", vm_keccak.slot_log);
    try map.scalar("QKECCAK_VARS_CAP", 33 + vm_keccak.slot_log);
}

/// LeanDA (`doc/leanvm` sec:leanda), both signature schemes (WOTS+C's chain length is both's),
/// and the coverage caps.
fn scheme_constants(map: *Map) Error!void {
    assert(lean_xmss.digit_bits == lean_sphincs.digit_bits);
    const da_log_max_rows = std.math.log2_int(u32, da.da_max_rows);
    assert(@as(u32, 1) << da_log_max_rows == da.da_max_rows);
    try map.scalar("LOG_BLOB_SYMBOLS", da.log_blob_symbols);
    try map.scalar("LOG_CELL_SYMBOLS", da.log_cell_symbols);
    try map.scalar("DA_MAX_ROWS", da.da_max_rows);
    try map.scalar("DA_LOG_MAX_ROWS", da_log_max_rows);
    try map.scalar("W", lean_xmss.digit_bits);
    try map.scalar("DIGIT_GROUP", signatures.digit_group);
    try map.scalar("LX_V", lean_xmss.chains);
    try map.scalar("LX_TARGET_SUM", lean_xmss.target_sum);
    try map.scalar("LX_HEIGHT", lean_xmss.layer_height);
    try map.scalar("LX_WINDOW", signatures.lx_window);
    try map.scalar("LX_DIGIT_GROUP", signatures.lx_digit_group);
    try map.scalar("CLAIM_GROUP", statement.claim_group);
    try map.scalar("BIG_GROUPS", statement.big_groups);
    try map.scalar("MAX_RECURSIONS", aggregation.max_recursions);
    try map.scalar("SP_V", lean_sphincs.chains);
    try map.scalar("SP_TARGET_SUM", lean_sphincs.target_sum);
    try map.scalar("SP_FORS_TREES", lean_sphincs.fors_trees);
    try map.scalar("SP_FORS_HEIGHT", lean_sphincs.fors_height);
    try map.scalar("SP_DIGEST_BYTES", lean_sphincs.digest_bytes);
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
    /// Per coordinate, its own terms and its difference's.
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

/// The bus blocks and their coordinates and terms, given each coordinate's framework claim in the
/// claim pool. Upstream: `bus_placeholders`.
fn bus_placeholders(map: *Map, scratch: *Scratch, log_bytecode: u32) Error!void {
    var sources: [blocks_max]KappaSource = undefined;
    vm_layout.block_kappa_sources(log_bytecode, &sources);
    const blocks = &scratch.blocks;
    assert(blocks.blocks_count == side_starts[3]);
    // Push and pull emit bus blocks in matched pairs, so their baked kappa-source segments are
    // identical: the guest computes only push's side total and aliases pull's mu to push's.
    const push_sources = sources[side_starts[0]..side_starts[1]];
    const pull_sources = sources[side_starts[1]..side_starts[2]];
    for (push_sources, pull_sources) |push, pull| {
        assert(push.source == pull.source);
        assert(push.adjustment == pull.adjustment);
    }
    // The guest also reuses push's padding term for pull, which needs the same padding tuples (a
    // padding row's counts are zero, so a count's `g` changes nothing).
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

/// A table block's coordinates, flattened into terms: the guest rebuilds each as a sum of
/// terms, so a derived value (an XOR or MUL result, a DEREF store, a JUMP successor) costs terms
/// rather than columns. A framework coordinate has none: it decomposes into pooled claims.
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
/// every coordinate's own: the guest counts a pull block's form as push's plus these, the two
/// blocks sharing eq_hi.
fn differences_build(
    terms: *Terms,
    blocks: *const Blocks,
    sources: *const [blocks_max]KappaSource,
) void {
    for (side_starts[1]..side_starts[2]) |pull_index| {
        const pull = &blocks.blocks[pull_index];
        const push = &blocks.blocks[pull_index - side_starts[1]];
        // A pull block mirrors its push twin.
        assert(std.meta.eql(sources[pull_index], sources[pull_index - side_starts[1]]));
        assert(pull.coords_count == push.coords_count);
        for (0..pull.coords_count) |index| {
            const p = pull.coords_start + @as(u32, @intCast(index));
            const q = push.coords_start + @as(u32, @intCast(index));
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

/// The first block of each block group: a maximal run of blocks of one kappa source, a group
/// never crossing the start of a side, since a side's blocks tile its own cube. Upstream:
/// `block_groups` of `crates/aggregation/src/child.rs`, which `src/aggregation/child.zig` keeps
/// inside its `block_group_order`.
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

/// The blocks: each side's first block and group, the groups, and per block its kappa source,
/// table, side and coordinates.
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
    for (sources) |source| try map.item(source.adjustment);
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

/// Per coordinate: its kind, its constant, its value on its table's padding row (zero for a
/// framework coordinate), its terms, its framework claim and its difference's terms.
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
    for (coords) |*coord| try map.item(literal(claim_pool.coord_scale(coord)));
    try map.list_end();
    try map.list_begin("COORD_PADDING");
    for (blocks.padding[0..coords.len]) |padding| try map.item(padding);
    try map.list_end();
    try map.list("COORD_TERM_OFF", terms.start[0..coords.len]);
    try map.list("COORD_TERM_COUNT", terms.length[0..coords.len]);
    try map.list_begin("COORD_FRESH");
    for (claims) |claim| try map.item(claim.fresh);
    try map.list_end();
    // A fresh coordinate's place in the run of words the decomposition absorbs, which decides
    // where it waits in the Fiat-Shamir sponge.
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

/// The guest's `POINT_BUF_*`, the point a pooled claim is made at: the bus's `zeta`, the table
/// sumcheck's point, the public input's, that point on a slot of `q_keccak`, and none for an
/// output lane's, which the Keccak reduction takes as its claim on the permutation's output and
/// the opening never sees. Upstream: `POINT_BUF_ZETA` and the rest.
const PointBuffer = enum(u32) { zeta = 0, rho = 1, pi = 2, qkeccak_rho = 3, keccak_out = 4 };

/// Upstream: `ClaimDescriptor`.
const ClaimDescriptor = struct {
    buffer: PointBuffer,
    column: u32,
    qkeccak_slot: u32,
    /// The kappa source of the claim's low dimension.
    source: KappaSource,
};

/// Each column's index among the committed ones, null for a virtual column.
const Compact = [vm_layout.columns_count]?u32;

fn compact_column(compact: *const Compact, column: u32) u32 {
    // A claim targets a committed column.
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
        // A table column's claim is at its table's chi[..tau].
        .table_column => |table_column| blk: {
            const source: KappaSource = .{ .source = 2 + table_column.table, .adjustment = 0 };
            const lane = vm_layout.keccak_value(table_column.column) orelse break :blk .{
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
                .output => .{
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
            .source = .{ .source = 1, .adjustment = 0 },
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
    for (all) |claim| try map.item(claim.source.adjustment);
    try map.list_end();
    try map.list_begin("CLAIM_QKECCAK_SLOT_BITS");
    for (all) |claim| {
        for (0..vm_keccak.slot_log) |bit| try map.item(claim.qkeccak_slot >> @intCast(bit) & 1);
    }
    try map.list_end();
    // The output lanes' claims, consecutive in the pool: the reduction's claim on the output.
    var out_pool: u32 = 0;
    while (all[out_pool].buffer != .keccak_out) out_pool += 1;
    for (all, 0..) |claim, index| {
        const output = index >= out_pool and index < out_pool + keccak.state_lanes;
        assert((claim.buffer == .keccak_out) == output);
    }
    try map.scalar("KECCAK_OUT_POOL", out_pool);
    // The stacked opening batches the ring-switched claim, the pool's on-stack claims and the
    // Keccak reduction's claim on its output word and level 0's OOD claim: the batching is
    // accounted for up to a cap.
    const stacked = 2 + all.len - keccak.state_lanes + 1;
    assert(stacked <= constants.stacked_claims_max);
    try map.scalar("QKECCAK_COMMITTED_COL", compact_column(&compact, vm_layout.qkeccak));
}

/// A polynomial of degree below `embed_bits` has at most that many irreducible factors.
const factors_row_max = verifier_keccak.embed_bits;
const factors_max = verifier_keccak.pack * factors_row_max;

/// Each RMFE embedding of a unit vector as its irreducible factors, with multiplicity, and every
/// distinct factor, smallest first.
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

/// The Keccak reduction's RMFE projection and embedding as straight-line programs, and its iota
/// and linear layer, as index lists the guest unrolls. Upstream: `keccak_placeholders`.
fn keccak_placeholders(map: *Map, scratch: *Scratch) Error!void {
    const shape = keccak_shape_min();
    // The guest opens a committed segment output.
    assert(shape.segments() > 1);
    factored_build(&scratch.factored);
    try factor_placeholders(map, &scratch.factored);
    try iota_placeholders(map, shape);
    try projection_placeholders(map, &scratch.line);
    try embedding_placeholders(map, &scratch.line, &scratch.factored);
    // The rotations the linear layer's transpose reads a slice table at.
    var used: [64]u32 = @splat(0);
    for (keccak.rho_offsets) |rotation| {
        used[rotation] = 1;
        used[(@as(u32, rotation) + 1) % 64] = 1;
    }
    assert(used[0] == 1);
    try map.list("KECCAK_SHIFT_USED", &used);
}

/// Each unit vector's embedding is a product of small irreducible factors (the modulus's, by the
/// CRT): the factors, then the distinct ones.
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

/// Binary polynomials: the quotient and the remainder of `a` by `m`. Upstream: `poly_divmod`.
fn poly_divmod(a: u64, m: u64) struct { quotient: u64, remainder: u64 } {
    assert(m != 0);
    const degree = std.math.log2_int(u64, m);
    var quotient: u64 = 0;
    var remainder = a;
    // Each step lowers the remainder's degree.
    for (0..64) |_| {
        if (remainder == 0 or std.math.log2_int(u64, remainder) < degree) break;
        const shift = std.math.log2_int(u64, remainder) - degree;
        quotient |= @as(u64, 1) << shift;
        remainder ^= m << shift;
    }
    assert(remainder == 0 or std.math.log2_int(u64, remainder) < degree);
    return .{ .quotient = quotient, .remainder = remainder };
}

/// The most trial divisors `poly_factors` tries: every polynomial of degree below an embedding's
/// largest factor's.
const trial_divisors_max = 1 << 16;

/// `p`'s irreducible factors, with multiplicity, smallest first. Upstream: `poly_factors`.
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

/// Each factor's monomials, then the round iota flips each position of.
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

/// The positions iota flips are `2^i - 1`: per (layer, segment), which `i`.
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

/// Each product coefficient's reader, the sum of the instance weights whose projection reads it,
/// as a straight line of sums over the `pack` weights.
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
        // A straight-line row is nonempty.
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

/// The factors' degree bound, and each embedding as a straight line of products over them.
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
/// The most values a straight line holds, its inputs and its ops.
const straight_values_max = 128;

/// A greedy (Paar) straight-line program computing each row's sum, or product where a row repeats
/// an input: value `inputs + k` is op `k`, the sum or product of two earlier values, the pair
/// most rows share first. Upstream: `straight_line`.
const StraightLine = struct {
    rows: [straight_rows_max][straight_row_max]u32,
    lengths: [straight_rows_max]u32,
    rows_count: u32,
    inputs: u32,
    ops: [straight_values_max][2]u32,
    ops_count: u32,
    /// How many rows hold each pair `(a, b)`, `a <= b`, at `a * straight_values_max + b`.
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

    /// The most shared pair, the first of them; once none is shared, any pair left.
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

    /// Counts each distinct pair of the row once.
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
            // The pair of a value with itself, where the row repeats it.
            if (i + 1 < length and sorted[i + 1] == a) {
                line.counts[a * straight_values_max + a] += 1;
            }
            for (i + 1..length) |j| {
                if (sorted[j] == a or sorted[j] == sorted[j - 1] and j > i + 1) continue;
                line.counts[a * straight_values_max + sorted[j]] += 1;
            }
        }
    }

    /// A row holding the pair's two values holds the op's value in their place, at its end.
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

    /// The value holding a row: a straight-line row is nonempty.
    fn output(line: *const StraightLine, row: u32) u32 {
        assert(row < line.rows_count);
        assert(line.lengths[row] == 1);
        return line.rows[row][0];
    }
};

/// The F128 coordinate basis and the ring switch's points. Upstream: `field_placeholders`.
fn field_placeholders(map: *Map) Error!void {
    // Coordinate basis e_i of F128 over F2: the 64 binary basis vectors in each of the two tower
    // limbs, which the guest rebuilds a word from its 128 coordinate bits with.
    try map.list_begin("COORD_BASIS");
    for (0..128) |i| {
        const basis: E = if (i < 64)
            .{ .c0 = @as(u64, 1) << @intCast(i), .c1 = 0 }
        else
            .{ .c0 = 0, .c1 = @as(u64, 1) << @intCast(i - 64) };
        try map.item(literal(basis));
    }
    try map.list_end();
    // The ring-switch target's Horner points, inverted: w_p = 1 / z_p, z_p = x^(2^(64 - 8p)) in
    // K.
    try map.list_begin("RING_W");
    for (0..8) |p| {
        var z: E = .{ .c0 = 2, .c1 = 0 };
        for (0..(64 - 8 * p) % 64) |_| z = z.square();
        const w = z.invert();
        assert(w.multiply(z).equal(E.one));
        try map.item(literal(w));
    }
    try map.list_end();
    assert(map.entries_count >= 2);
}

/// One candidate of the stacked opening: the WHIR ladder of one size at one rate. Upstream:
/// `OpeningShape`.
const OpeningShape = struct {
    whir: child.WhirLevels,

    fn init(target: *OpeningShape, shape: struct { mu: u32, log_inv_rate: u32 }) void {
        const exists = target.whir.init(.{ .mu = shape.mu, .log_inv_rate = shape.log_inv_rate });
        // Every candidate stack has a WHIR configuration.
        assert(exists);
        // The recursive WHIR guest supports Merkle rows of at most 1024 bytes, packed four words
        // to two cells.
        for (0..target.levels()) |level| {
            const words = target.row_words(@intCast(level));
            const bytes = if (level == 0) 8 * words else 16 * words;
            assert(bytes <= 1024);
            assert(words % 4 == 0);
        }
    }

    /// Every level is committed and queried, the yr level last.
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

    /// A Merkle row's words, one a lane.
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
        const result = 128 / depth;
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
};

/// A value of an opening candidate. Upstream: the `Scalar`s of `opening_placeholders`.
const CandidateTable = enum { n_levels, yr_level, yr_log_len, yr_len, total_folds };

fn candidate_value(shape: *const OpeningShape, table: CandidateTable) u32 {
    assert(shape.levels() >= 1);
    assert(shape.yr_log_len() < 32);
    return switch (table) {
        .n_levels => shape.levels(),
        .yr_level => shape.levels() - 1,
        .yr_log_len => shape.yr_log_len(),
        .yr_len => @as(u32, 1) << @intCast(shape.yr_log_len()),
        .total_folds => shape.folds_before(shape.levels()),
    };
}

/// A per-level value of an opening candidate. Upstream: the `Level`s of `opening_placeholders`.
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
    high_bits,
    folds_offset,
};

/// A level's value, zero past the candidate's levels.
fn level_value(shape: *const OpeningShape, table: LevelTable, level: u32) u32 {
    assert(level < constants.whir_levels_max);
    if (level >= shape.levels()) return 0;
    assert(shape.levels() <= constants.whir_levels_max);
    return switch (table) {
        .queries => shape.queries(level),
        .folds => shape.folds(level),
        // 128-bit cells per leaf row: level 0's committed rows are base-field F64 (8 bytes a
        // lane, two lanes a cell), deeper levels are native F128, one word a cell.
        .leaf_cells => if (level == 0) shape.row_words(level) / 2 else shape.row_words(level),
        .tree_depth => shape.tree_depth(level),
        .cap_depth => shape.cap_depth(level),
        .squeezes => shape.squeezes(level),
        .log_message_columns => shape.whir.log_message_columns[level],
        .residual_fold_offset => shape.folds_before(level + 1),
        .residual_prefix_length => shape.whir.log_message_columns[level] - shape.yr_log_len(),
        .high_bits => stdx.log2_ceil(shape.folds(level)),
        .folds_offset => shape.folds_before(level),
    };
}

/// The stacked opening's candidates: every size the native verifier accepts of an execution of
/// the guest's bytecode, at every rate, rates outer and sizes inner.
const Candidates = struct {
    shapes: []const OpeningShape,
    /// The sizes at one rate: `open_stacked` has one arm per size and reads a size-only table at
    /// the size's first-rate row.
    sizes: u32,
    levels_max: u32,
};

/// The stacked opening's candidate tables, one per committed size and rate: every size the
/// native verifier accepts of an execution of the guest's bytecode,
/// `min_execution_stacked_log(log_bytecode)..=MAX_STACKED_LOG`. Upstream: `opening_placeholders`.
fn opening_placeholders(map: *Map, scratch: *Scratch, log_bytecode: u32) Error!void {
    const size_min = verifier.min_execution_stacked_log(log_bytecode);
    const size_max = constants.stack_log_max;
    // The bytecode leaves room for a stack within the PCS's window.
    assert(size_min <= size_max);
    const sizes = size_max - size_min + 1;
    // The guest's rate selector is `g^rate / g`.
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
    // The size-only tables: a rate changes none of them.
    try candidate_table(map, "LIG_N_LEVELS", .n_levels, candidates, true);
    try candidate_table(map, "LIG_YR_LEVEL", .yr_level, candidates, true);
    try candidate_table(map, "LIG_YR_LOG_LEN", .yr_log_len, candidates, true);
    try candidate_table(map, "LIG_YR_LEN", .yr_len, candidates, false);
    try candidate_table(map, "LIG_TOTAL_FOLDS", .total_folds, candidates, false);
    try level_table(map, "LIG_QUERIES", .queries, candidates, false);
    try level_table(map, "LIG_FOLDS", .folds, candidates, true);
    try level_table(map, "LIG_LEAF_CELLS", .leaf_cells, candidates, true);
    try level_table(map, "LIG_TREE_DEPTH", .tree_depth, candidates, false);
    try level_table(map, "LIG_CAP_DEPTH", .cap_depth, candidates, false);
    try level_table(map, "LIG_SQUEEZES", .squeezes, candidates, false);
    try level_table(map, "LIG_LOG_MSG_COLS", .log_message_columns, candidates, true);
    try level_table(map, "LIG_RESIDUAL_FOLD_OFF", .residual_fold_offset, candidates, true);
    try level_table(map, "LIG_RESIDUAL_PREFIX_LEN", .residual_prefix_length, candidates, false);
    try level_table(map, "LIG_HIGH_BITS", .high_bits, candidates, false);
    try level_table(map, "LIG_FOLDS_OFF", .folds_offset, candidates, true);
}

/// One value per candidate.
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
        // The size-only opening table varies by rate otherwise.
        if (size_only) assert(value == candidate_value(&shapes[index % candidates.sizes], table));
        try map.item(value);
    }
    try map.list_end();
}

/// One row per candidate, its levels' values padded to the most levels with zeros.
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

/// A per-level value's most over every candidate.
const Measure = enum {
    windows,
    message_columns,
    yr_log_len,
    row_words,
    packed_row_words,
    path,
    level_positions,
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
                .row_words => shape.row_words(level),
                .packed_row_words => shape.row_words(0) / 2,
                .path => 4 * (shape.tree_depth(level) - shape.cap_depth(level)),
                .level_positions => shape.squeezes(level) * shape.positions(level),
            };
            result = @max(result, value);
        }
    }
    assert(result > 0);
    return result;
}

/// `decode_query_windows`: a squeezed word's positions, each its path bits `QW` at a time, then
/// the cap child bit and the cap index, read back through `win_tabs`' 128 bit patterns.
fn opening_windows(shape: *const OpeningShape, level: u32) u32 {
    const depth = shape.tree_depth(level);
    const cap = shape.cap_depth(level);
    assert(cap >= 2);
    assert(cap <= 8);
    const windows = stdx.div_ceil(depth - cap, child.query_window_bits) + 2;
    return shape.positions(level) * @as(u32, @intCast(windows));
}

fn opening_caps(map: *Map, candidates: *const Candidates) Error!void {
    // The guest rotates the terminal point by the lane-fold count to index it by witness
    // coordinate, and the residual segment is what it rotates the last lane challenges past, so
    // the residual may never be longer than that fold.
    for (candidates.shapes) |*shape| assert(shape.yr_log_len() <= shape.folds(0));
    // A high part's index bits: the guest's `HIGH_BITS_CAP` is 3.
    for (candidates.shapes) |*shape| {
        for (0..shape.levels()) |level| assert(shape.folds(@intCast(level)) <= 8);
    }
    const windows = opening_most(candidates, .windows);
    assert(windows <= child.query_windows_cap);
    try map.scalar("LIG_LOG_MSG_COLS_CAP", opening_most(candidates, .message_columns));
    try map.scalar("YR_LOG_CAP", opening_most(candidates, .yr_log_len));
    // A row is its hinted words, one a lane: K at level 0, packed two to a cell, E deeper.
    try map.scalar("LIG_ROW_CAP", opening_most(candidates, .row_words));
    try map.scalar("LIG_PACKED_ROW_CAP", opening_most(candidates, .packed_row_words));
    try map.scalar("LIG_PATH_CAP", opening_most(candidates, .path));
    try map.scalar("LIG_LEVEL_POSITIONS_CAP", opening_most(candidates, .level_positions));
    try map.scalar("LIG_MAX_LEVELS", candidates.levels_max);
}

/// The first column of each column group: a maximal run of committed columns, in compact order,
/// sharing one kappa source. Upstream: `col_groups` of `crates/aggregation/src/child.rs`, private
/// in `src/aggregation/child.zig`.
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

/// The committed columns' kappa sources and their groups.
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
    for (sources) |source| try map.item(source.adjustment);
    try map.list_end();
    try map.scalar("N_COL_GROUPS", groups.len);
    try map.list_begin("COL_GROUP_START");
    for (groups) |start| try map.item(start);
    try map.item(count);
    try map.list_end();
}

/// The subspace-vanishing values of a level's message columns and their inverses, by the column
/// count: block `n` at `n(n+1)/2`.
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

/// The stacked bytecode's claim, the batch's seed, and the statement's layout. Upstream:
/// `bytecode_placeholders`.
fn bytecode_placeholders(map: *Map, blocks: *const Blocks, log_bytecode: u32) Error!void {
    try map.scalar("BYTECODE_LOG", log_bytecode);
    // The stacked bytecode: an encoding column per side for each two public coordinates, aligned
    // with the bus tuple, so their slots span the fingerprint's own bits.
    var public: u32 = 0;
    for (blocks.coords[0..blocks.coords_count]) |*coord| {
        public += @intFromBool(!coord.sum and coord.atoms[0] == .public);
    }
    assert(public % 2 == 0);
    try map.scalar("BYTECODE_COLS", public / 2);
    // The defer region is the claim's point (row, then slot) and its value.
    const defer_size = log_bytecode + constants.bus_bits + 1;
    try map.scalar("DEFER_SIZE", defer_size);
    try map.scalar("BYTECODE_VARS", log_bytecode + constants.bus_bits);
    const seed = aggregation_seed();
    inline for (seed, 0..) |cell, index| {
        try map.scalar(std.fmt.comptimePrint("AGG_SEED_{d}", .{index}), literal(cell));
    }
    // A child's words: its statement's two, its fresh claim, and its carried claim's cells.
    const child_words = 2 + 2 * defer_size;
    const rate = sponge.rate_scalars;
    const padded = stdx.div_ceil(child_words, rate) * rate;
    assert(padded >= child_words);
    try map.scalar("AGG_CHILD_PAD", padded - child_words);
}

/// The capacity of the batch transcript's state, seeded from its label, as the five VM cells a
/// permutation reads it from: lane 16 alone, then lanes 17 to 24 two to a cell. Upstream:
/// `FiatShamirState::from_label(RECURSION_AGG_LABEL).capacity_cells()`, which no Zig file has:
/// the sponge's state is read here.
fn aggregation_seed() [5]E {
    var state: sponge.Sponge = undefined;
    state.init(.{
        .fiat_shamir_iv = keccak.keccak256(deferred.recursion_aggregation_label),
        .public_input = keccak.Digest.zero,
    });
    // Nothing waits: the capacity is the whole state.
    assert(state.pending_count == 0);
    const lanes = state.state;
    var result: [5]E = undefined;
    result[0] = .{ .c0 = lanes[16], .c1 = 0 };
    for (result[1..], 1..) |*cell, index| {
        cell.* = .{ .c0 = lanes[15 + 2 * index], .c1 = lanes[16 + 2 * index] };
    }
    assert(16 + 2 * (result.len - 1) == keccak.state_lanes - 1);
    return result;
}

/// LeanDA (`doc/leanvm` sec:leanda). Upstream: `da_placeholders`.
fn da_placeholders(map: *Map, ntt: *ntt_file.AdditiveNtt) Error!void {
    const root: keccak.Digest = .{ .bytes = da.root_of_padding_blob() };
    const pad = cells.hash_to_scalars(&root);
    try map.scalar("DA_PAD_BLOB_0", literal(pad[0]));
    try map.scalar("DA_PAD_BLOB_1", literal(pad[1]));
    // `Vhat_j` at the domain point whose bits above `j` are `y`'s, `sum_l bit_l(y) beta_(j+1+l)`:
    // the NTT's twiddles. `Vhat_j(beta_j) = 1` and the bits below `j` vanish, so `Vhat_j` at point
    // `i` is `bit_j(i)` plus this at `i >> (j + 1)`: the factors the guest builds `L` from.
    ntt.standard(da.log_codeword_symbols);
    assert(ntt.dimension == da.log_blob_symbols + 1);
    const cell_bits = std.math.log2_int(u32, da.cells_per_row);
    assert(@as(u32, 1) << cell_bits == da.cells_per_row);
    try map.list_begin("DA_VHAT");
    try vhat_tree(map, ntt, .{ .top = da.log_blob_symbols, .depth = cell_bits });
    try vhat_tree(map, ntt, .{ .top = da.log_cell_symbols - 1, .depth = da.log_cell_symbols });
    try map.list_end();
    // `Vhat_j(beta_(log_cell_symbols + b))` for each factor `j` inside a cell and bit `b` of the
    // cell index.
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
    // Bits above `j` only.
    assert(at.j <= da.log_blob_symbols);
    assert(at.y >> @intCast(da.log_blob_symbols - at.j) == 0);
    return ntt.twiddle(da.log_blob_symbols - at.j, at.y);
}

/// `Vhat_j` at each parent node `n` of a product tree over bits `top, top - 1, ...`, in heap
/// order: `j` the bit `n` splits, the point its path's bits make.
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

comptime {
    // A leanSPHINCS chain step's address is WOTS_HASH's, the type the guest leaves zero.
    assert(@backingInt(lean_sphincs.hash.AdrsType.wots_hash) == 0);
}

/// Both signature schemes' addresses and dispatch tables. Upstream: `signature_placeholders`.
fn signature_placeholders(map: *Map) Error!void {
    // Both schemes' WOTS+C: the digit sums of a dispatched group.
    const widest = @max(signatures.lx_digit_group, signatures.digit_group);
    const chain_length = lean_xmss.chain_length;
    assert(chain_length == lean_sphincs.chain_length);
    try map.list_begin("DIGIT_SUMS");
    for (0..std.math.pow(u32, chain_length, widest)) |k| {
        var sum: u32 = 0;
        var rest: u32 = @intCast(k);
        for (0..widest) |_| {
            sum += rest % chain_length;
            rest /= chain_length;
        }
        assert(rest == 0);
        try map.item(sum);
    }
    try map.list_end();
    try xmss_placeholders(map);
    try sphincs_placeholders(map);
}

fn xmss_address(tweak: lean_xmss.hash.Tweak) u128 {
    const bytes = lean_xmss.hash.address(tweak);
    assert(bytes.len == 16);
    // The address's last eight bytes are zero, so it is one cell.
    assert(std.mem.allEqual(u8, bytes[8..], 0));
    return literal(cells.pack_16_bytes(&bytes));
}

/// leanXMSS: its hash types as its address lane holds them. Its addresses are derived per
/// signature from the leaf index the signature carries.
fn xmss_placeholders(map: *Map) Error!void {
    const Tweak = lean_xmss.hash.Tweak;
    try map.scalar("TW_CHAIN", xmss_address(Tweak{ .type = .chain, .layer = 0, .lo = 0 }));
    try map.scalar("TW_LEAF", xmss_address(Tweak{ .type = .leaf, .layer = 0, .lo = 0 }));
    try map.scalar("TW_NODE", xmss_address(Tweak{ .type = .node, .layer = 0, .lo = 0 }));
    try map.scalar("TW_MSG", xmss_address(Tweak{ .type = .message, .layer = 0, .lo = 0 }));
    // Upstream's `tweak(0, TOP, 0)`: the top layer's flag in `hi`.
    try map.scalar("LX_TOP", xmss_address(Tweak{ .type = .prf, .layer = 1, .lo = 0 }));
    const group = signatures.lx_digit_group;
    const chains = lean_xmss.chains;
    assert(group <= chains);
    try map.list_begin("LX_GROUP_SIZES");
    for (0..stdx.div_ceil(chains, group)) |p| try map.item(@min(group, chains - group * p));
    try map.list_end();
    // A chain index: zero and the powers of two are cells the guest has, the others a slot of
    // the tags it carries.
    var tags: u32 = 0;
    try map.list_begin("LX_TAG_SLOT");
    for (0..chains) |i| {
        const carried = i != 0 and !std.math.isPowerOfTwo(i);
        tags += @intFromBool(carried);
        try map.item(if (carried) tags else 0);
    }
    try map.list_end();
    try map.list_begin("LX_TAG_LOG");
    for (0..chains) |i| try map.item(if (i == 0) 0 else std.math.log2_int(u64, i));
    try map.list_end();
    assert(tags < chains);
    try map.scalar("LX_N_TAGS", tags);
}

/// An address's cell `half`: the first or the second sixteen bytes.
fn sphincs_cell(adrs: lean_sphincs.hash.Adrs, half: u32) u128 {
    assert(half < 2);
    assert(adrs.bytes.len == 32);
    return literal(cells.pack_16_bytes(adrs.bytes[16 * half ..][0..16]));
}

/// The leanSPHINCS instance: each address type as A1, the address's second cell, holds it, and
/// the cell bit each address field's low bytes start at. The guest derives the rest of every
/// address from the digest.
fn sphincs_placeholders(map: *Map) Error!void {
    const Adrs = lean_sphincs.hash.Adrs;
    const at = Adrs.init(0, 0);
    assert(std.mem.allEqual(u8, &at.bytes, 0));
    assert(lean_sphincs.layer_heights.len == lean_sphincs.layers);
    try map.scalar("SP_LAYER_MUL", sphincs_cell(Adrs.init(1, 0), 0));
    try map.scalar("SP_TREE_MUL_0", sphincs_cell(Adrs.init(0, 1), 0));
    try map.scalar("SP_TREE_MUL_1", sphincs_cell(Adrs.init(0, 1 << 8), 0));
    try map.scalar("SP_TREE_MUL_2", sphincs_cell(Adrs.init(0, 1 << 16), 0));
    try map.scalar("SP_KEY_MUL_0", sphincs_cell(at.with(.key_pair, 1), 1));
    try map.scalar("SP_KEY_MUL_1", sphincs_cell(at.with(.key_pair, 1 << 8), 1));
    try map.scalar("SP_WORD2_MUL", sphincs_cell(at.with(.chain, 1), 1));
    try map.scalar("SP_WORD3_MUL_0", sphincs_cell(at.with(.tree_index, 1), 1));
    try map.scalar("SP_WORD3_MUL_1", sphincs_cell(at.with(.tree_index, 1 << 8), 1));
    inline for (lean_sphincs.layer_heights, 0..) |height, layer| {
        try map.scalar(std.fmt.comptimePrint("SP_HEIGHT_{d}", .{layer}), height);
    }
    try map.scalar("SP_WOTS_PK", sphincs_cell(at.with_type(.wots_pk), 1));
    try map.scalar("SP_TREE", sphincs_cell(at.with_type(.tree), 1));
    try map.scalar("SP_FORS_TREE", sphincs_cell(at.with_type(.fors_tree), 1));
    try map.scalar("SP_FORS_ROOTS", sphincs_cell(at.with_type(.fors_roots), 1));
    try map.scalar("SP_WOTS_ENC", sphincs_cell(at.with_type(.wots_enc), 1));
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
    // The names are constants, which outlive the storage's next map.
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
        // A row per stacked size at every rate.
        const sizes = constants.stack_log_max - size_min + 1;
        const levels = test_value(map, "LIG_N_LEVELS_PLACEHOLDER");
        try std.testing.expectEqual(4 * sizes, test_items(levels));
        const value = test_value(map, "COORD_TYPE_PLACEHOLDER");
        try std.testing.expectEqual(coords, test_items(value));
    }
}
