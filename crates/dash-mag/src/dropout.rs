//! Dropout from a mask drawn on the host, written once over [`Tensor`]: the same source, and with
//! the same mask the same values, on every side.
//!
//! ```text
//! dropout(x, keep, p) = x · keep · (1 / (1 - p))
//! ```
//!
//! `keep` holds 1 where an element is kept and 0 where it is dropped, as
//! [`Rng::bernoulli_keep`](crate::random::Rng::bernoulli_keep) draws it from a seed, so a seed
//! gives the same mask on every side. In training a model draws a mask per call and passes it;
//! at inference it does not call this, which is the identity there.
//!
//! The arithmetic is Burn's `Dropout`'s, in its order: `x` times the mask, then times `1 / (1 - p)`
//! rounded to `x`'s dtype. torch multiplies by the mask already scaled, which rounds alike: a kept
//! element is `x` times the one scale either way. The gradient, through [`crate::vjp`], is the mask
//! times the same scale; the mask is a constant.

use crate::tensor::Tensor;
use crate::{Result, refuse};

/// `x` with the elements where `keep` is 0 set to 0 and the rest scaled by `1 / (1 - p)`. `keep` is
/// `x`'s shape, of 0 and 1; `p`, the probability it was drawn with, is in `[0, 1)`.
pub fn dropout(x: &Tensor, keep: &Tensor, p: f64) -> Result<Tensor> {
    if !x.dtype().is_floating() {
        return refuse(format!("dropout: {:?} is not floating", x.dtype()));
    }
    if keep.shape() != x.shape() {
        return refuse(format!(
            "dropout: a mask of {:?} for x of {:?}",
            keep.shape(),
            x.shape()
        ));
    }
    if !(0.0..1.0).contains(&p) {
        return refuse(format!("dropout: p {p} is in [0, 1)"));
    }
    x.mul(&keep.as_dtype(x.dtype())?)?
        .mul_scalar(1.0 / (1.0 - p))
}
