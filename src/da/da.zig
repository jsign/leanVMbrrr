//! LeanDA over `E = GF(2^128)` with Keccak-256, following
//! <https://ethresear.ch/t/leanda-design-and-benchmark/25642>.
//!
//! Each payload row contains `k` symbols of `E`, a VM word each, systematically encoded to
//! `m = 2k` evaluations on an additive domain inside `K = GF(2^64)`. Each encoded row, a blob,
//! has a Merkle root over its cell digests, and the commitment hashes the Merkle root over the
//! blob roots with the blob count. A row belongs to the code iff it is orthogonal to a membership
//! vector the root's challenge determines, with high probability over that challenge. The
//! aggregation guest proves this check together with the commitment.
//!
//! The matrix always has `da_max_rows` rows: zero rows pad the blobs, so every cell's Merkle path
//! has `merkle_path_len` siblings.
//!
//! Upstream: `crates/lean_da/src/lib.rs`.

const std = @import("std");
const builtin = @import("builtin");
const stdx = @import("../stdx.zig");
const verifier_da = @import("../verifier/da.zig");
const assert = stdx.assert;

pub const encode = @import("encode.zig");
pub const commit = @import("commit.zig");

pub const Encoder = encode.Encoder;
pub const BlobMatrix = commit.BlobMatrix;
pub const Node = commit.Node;
pub const verify_cell = commit.verify_cell;
pub const root_of_padding_blob = commit.root_of_padding_blob;
pub const merkle_path_len = commit.merkle_path_len;

/// Symbols in one blob, as a logarithm: a blob is 128 KiB. Upstream: `LOG_BLOB_SYMBOLS`.
pub const log_blob_symbols = verifier_da.log_blob_symbols;
/// Symbols in one cell, as a logarithm: a cell is 2 KiB. Upstream: `LOG_CELL_SYMBOLS`.
pub const log_cell_symbols = 7;
/// The matrix's height: at most this many blobs, padded to it with zero rows.
/// Upstream: `DA_MAX_ROWS`.
pub const da_max_rows = 32;

/// Symbols in one blob. Upstream: `BLOB_SYMBOLS`.
pub const blob_symbols = 1 << log_blob_symbols;
/// Symbols in one encoded blob: rate one half. Upstream: `CODEWORD_SYMBOLS`.
pub const codeword_symbols = 2 * blob_symbols;
/// Symbols in one cell. Upstream: `CELL_SYMBOLS`.
pub const cell_symbols = 1 << log_cell_symbols;
/// Cells in one encoded blob. Upstream: `CELLS_PER_ROW`.
pub const cells_per_row = codeword_symbols / cell_symbols;
/// Symbols in one encoded blob, as a logarithm. Upstream: `LOG_CODEWORD_SYMBOLS`.
pub const log_codeword_symbols = log_blob_symbols + 1;

/// One element of `E`, as its 128 bits: the low limb is the low half. Upstream: `Symbol`.
pub const Symbol = u128;
/// One blob: `blob_symbols` symbols. Upstream: `Blob`.
pub const Blob = [blob_symbols]Symbol;
/// A `Blob` encoded at rate one half: `codeword_symbols` symbols. Upstream: `Codeword`.
pub const Codeword = [codeword_symbols]Symbol;
/// One cell of a codeword.
pub const Cell = [cell_symbols]Symbol;

comptime {
    assert(std.math.isPowerOfTwo(da_max_rows));
    // A symbol's bytes in memory are its little-endian encoding, and its two limbs, low first,
    // are the two lanes of the transforms.
    assert(builtin.cpu.arch.endian() == .little);
    assert(@sizeOf(Symbol) == 16);
    assert(cells_per_row == 128);
    assert(codeword_symbols % cell_symbols == 0);
}

test {
    _ = encode;
    _ = commit;
}
