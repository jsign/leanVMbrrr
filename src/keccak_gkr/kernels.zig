//! What the layer's passes share about a block of the witness (`witness.zig`): its positions
//! hold 32 packs of sixteen instances each. The passes' kernels are in `src/kernels/`, a file
//! each: `keccak_gkr_bits.zig` (embeddings, products, transposes), `keccak_gkr_product.zig`,
//! `keccak_gkr_skip.zig`, `keccak_gkr_rows.zig`, `keccak_gkr_power.zig`, `keccak_gkr_local.zig`
//! and `keccak_gkr_slices.zig`.
//!
//! Upstream: `crates/experimental_prover/keccak_gkr/src/kernels.rs` (`PACKS`).

const stdx = @import("../stdx.zig");
const verifier_keccak = @import("../verifier/keccak_gkr.zig");
const bits_kernels = @import("../kernels/keccak_gkr_bits.zig");
const witness = @import("witness.zig");
const assert = stdx.assert;

/// Packs in a block position, its 512 instances sixteen to a pack, and the low variables of a
/// pack index, which index them. Upstream: `PACKS`, `PACKS_LOG`.
pub const packs = bits_kernels.packs;
pub const packs_log = 5;

comptime {
    assert(packs * verifier_keccak.pack == witness.block);
    assert(1 << packs_log == packs);
    assert(bits_kernels.block_words == witness.block_words);
}
