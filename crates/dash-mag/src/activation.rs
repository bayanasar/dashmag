//! The piecewise activations of the convolutional family, written once over [`Tensor`] from its
//! comparisons, `select` and arithmetic: the same source on every side.
//!
//! ```text
//! relu(x)         = x where x > 0, else 0
//! hard_sigmoid(x) = min(max(x · (1/6) + 1/2, 0), 1)
//! hard_swish(x)   = x · hard_sigmoid(x)
//! ```
//!
//! # As Burn rounds them
//!
//! `hard_sigmoid` is computed as Burn's is, `x` times 1/6 rounded to f32, plus 1/2, each rounded,
//! and then held to `[0, 1]`; torchvision's `relu6(x + 3) / 6` is the same function but rounds
//! differently. Burn's form is the one the MobileNetV3 records were made with, so on Flex these
//! give Burn's `relu`, `hard_sigmoid` and `hard_swish` bit for bit (`tests/activation.rs`). The
//! arithmetic is in f32 and the output is rounded once to `x`'s dtype, so 1/6 is not rounded to
//! bf16 or f16 first.
//!
//! # Gradients
//!
//! Through [`crate::vjp`], as the composition: each piece is `select` between the line it is on,
//! so a gradient takes the derivative of that line. On the boundaries (0 for `relu`; for
//! `hard_sigmoid` where `x · (1/6) + 1/2`, as rounded, reaches 0 or 1, which is at ±3 and also at
//! the f32 just below 3) it is that of the constant piece, 0, as torch's `relu` and `hardsigmoid`
//! give it at 0 and ±3; `hard_swish` then gives 0 at -3 and 1 at 3, the derivatives of the pieces
//! outside the ramp, as torch 2.13's `hardswish` does.
//! `maximum` and `minimum` would not do: on a tie each side passes the gradient to an operand of
//! its own choosing (Burn's `max_pair` to the first), so `relu` written as `maximum(x, 0)` would
//! have a gradient of 1 at 0 on Burn.
//!
//! A NaN goes through each of them as a NaN, as it does through Burn's and torch's.
//!
//! Global average pooling is not here: it is [`Tensor::mean_axis`] over the spatial axes,
//! flattened into one.

use crate::tensor::Tensor;
use crate::{DType, Result, refuse};

fn floating(op: &str, x: &Tensor) -> Result<()> {
    if !x.dtype().is_floating() {
        return refuse(format!("{op}: {:?} is not floating", x.dtype()));
    }
    Ok(())
}

/// `x` where it is above 0, else 0, in `x`'s dtype.
pub fn relu(x: &Tensor) -> Result<Tensor> {
    floating("relu", x)?;
    let zero = Tensor::scalar(0.0, x.dtype())?;
    x.le(&zero)?.select(&zero, x)
}

/// `x · (1/6) + 1/2` held to `[0, 1]`, in f32 and rounded once to `x`'s dtype.
pub fn hard_sigmoid(x: &Tensor) -> Result<Tensor> {
    floating("hard_sigmoid", x)?;
    ramp(&x.as_dtype(DType::F32)?)?.as_dtype(x.dtype())
}

/// `x · hard_sigmoid(x)`, in f32 and rounded once to `x`'s dtype.
pub fn hard_swish(x: &Tensor) -> Result<Tensor> {
    floating("hard_swish", x)?;
    let xf = x.as_dtype(DType::F32)?;
    xf.mul(&ramp(&xf)?)?.as_dtype(x.dtype())
}

/// [`hard_sigmoid`] of an f32 tensor.
fn ramp(x: &Tensor) -> Result<Tensor> {
    let t = x.mul_scalar(1.0 / 6.0)?.add_scalar(0.5)?;
    let zero = Tensor::scalar(0.0, DType::F32)?;
    let one = Tensor::scalar(1.0, DType::F32)?;
    let below_one = t.ge(&one)?.select(&one, &t)?;
    t.le(&zero)?.select(&zero, &below_one)
}
