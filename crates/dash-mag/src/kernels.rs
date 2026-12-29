//! What a caller that sums what a run holds of the device's memory asks of the operations' kernels.
//!
//! Whether attention runs a kernel on the device in use, or its definition, which holds every
//! score, in f32, where the kernels hold none; and how far the kernels split their work, which is
//! what they hold beside their outputs.
//!
//! On Burn the operations themselves ask the same: dash-ops' kernels go by the dtype, the shape
//! and what the device has, and Flex runs the definitions alone. Asking fixes the device, as
//! [`device_memory`](crate::device_memory) does: choose it first. On an RDNA4 card the first
//! question runs a kernel of a few bytes, which reads how its matrix products lay out registers. On
//! MLX, whose own kernels these are not, the answer is by dtype and shape: what dash-ops' kernels
//! are written for.
//!
//! The splits are the same whatever the device, and asking for them fixes none, but for a packed
//! product's ([`packed_runs`]), which the device is asked for. On Burn they are
//! dash-ops', by which its kernels allocate; Flex runs none of those. On MLX the gated delta rule's
//! chunk is dash-mlx's own; the others are the same figures written out again, which nothing holds
//! to dash-ops', so that a sum comes to the same there: what MLX holds was not measured.

use crate::DType;
use crate::arm::{Arm, Selected};

/// Whether [`attention`](crate::ops::attention) over inputs of `dtype` and dimensions
/// `[B, Tq, Tk, Hq, Hkv, D]` runs a kernel, whatever the mask. False past the sizes a kernel
/// counts to.
pub fn attention(dtype: DType, dims: [usize; 6]) -> bool {
    Selected::attention_runs_a_kernel(dtype, dims)
}

/// Whether [`attention_decode`](crate::ops::attention_decode) over inputs of `dtype` and
/// dimensions `[B, S, Hq, Hkv, D]` does. A device can have a kernel for these and none for
/// [`attention`].
pub fn attention_decode(dtype: DType, dims: [usize; 5]) -> bool {
    Selected::decoding_runs_a_kernel(dtype, dims)
}

/// The runs a product with a packed weight ([`quantized_linear`](crate::ops::quantized_linear)) is
/// added up in, for inputs of `dtype` and dimensions `[rows, in, out]` and groups of `group`: each
/// run's sums are held beside the output, f32 `[runs, rows, out]`, 0 where there are none. `None`
/// where the weight is unpacked first instead. On an RDNA4 card more than 8 rows of bf16 or f16
/// are read packed too, in more runs the more compute units it has.
pub fn packed_runs(dtype: DType, dims: [usize; 3], group: usize) -> Option<usize> {
    Selected::packed_runs(dtype, dims, group)
}

/// The tokens of a chunk of the gated delta rule
/// ([`chunk_gated_delta_rule`](crate::ops::chunk_gated_delta_rule)).
pub const CHUNK: usize = <Selected as Arm>::CHUNK;

/// The most chunks `sequences` over `tokens` tokens in all take, end to end, each chunked on its
/// own. For each head the rule holds the state every chunk starts from, f32 `[Dk, Dv]`, and for
/// each of a chunk's [`CHUNK`] tokens the rows of its matrices `W` and `U`, the decayed keys and
/// the values it adds, whole however few tokens the last has.
pub fn chunks(tokens: usize, sequences: usize) -> usize {
    Selected::chunks(tokens, sequences)
}

/// The keys that the transposed copy of the values has room for, of `keys`: the copy
/// [`attention`](crate::ops::attention) makes, in the inputs' dtype, where the device's matrix
/// products ask for one, as RDNA4's do.
pub fn blocked_keys(keys: usize) -> usize {
    Selected::blocked_keys(keys)
}

/// The most splits a decoding step ([`attention_decode`](crate::ops::attention_decode)) reads a
/// cache of `keys` keys in, for `batch` sequences and `kv_heads` key-value heads: each split's
/// sums, f32 `[batch, query heads, splits, D]`, and their log-sum-exps, f32
/// `[batch, query heads, splits]`, are held beside the output. A device of fewer multiprocessors
/// than the largest makes fewer.
pub fn decode_splits(batch: usize, keys: usize, kv_heads: usize) -> usize {
    Selected::decode_splits(batch, keys, kv_heads)
}
