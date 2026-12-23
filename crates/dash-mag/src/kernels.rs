//! Whether attention runs a kernel on the device in use, or its definition: for a caller that sums
//! what a run holds of the device's memory, as the definition holds every score, in f32, and the
//! kernels none.
//!
//! On Burn the operations themselves ask the same: dash-ops' kernels go by the dtype, the shape
//! and what the device has, and Flex runs the definitions alone. Asking fixes the device, as
//! [`device_memory`](crate::device_memory) does: choose it first. On an RDNA4 card the first
//! question runs a kernel of a few bytes, which reads how its matrix products lay out registers. On
//! MLX, whose own kernels these are not, the answer is by dtype and shape: what dash-ops' kernels
//! are written for.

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
