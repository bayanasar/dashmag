//! The losses of heads that output continuous values, as [`dash_contract::regression`] defines
//! them: elementwise regression, L1, MSE and Huber, and binned regression, a cross-entropy over
//! bins plus a regression term on the softmax's expectation, each masked per head and frame.
//!
//! A head's targets are host values, read once per batch, as the class heads' are: one entry per
//! frame, its `dim` values or `None` where the head has no target on that frame. The frames with
//! a target are taken from the predictions or logits by index, so a masked frame's outputs enter
//! no arithmetic: whatever they hold, its gradient is 0. A head with no target in the batch gives
//! `None`, which [`super::mean_over_heads`] leaves out, beside class heads' losses or alone.
//!
//! ```
//! use dash_mag::loss::regression::{
//!     BinValue, BinnedOptions, Bins, RegressionOptions, binned_loss, regression_loss,
//! };
//! use dash_mag::loss::mean_over_heads;
//! use dash_mag::{DType, Tensor};
//!
//! // A gaze head of two values per frame in radians, the second frame unlabelled.
//! let gaze = Tensor::from_f32(&[0.1, -0.2, 0.3, 0.0], &[2, 2])?;
//! let targets = [Some([0.0f32, -0.25]), None];
//! let l2 = regression_loss(&gaze, &targets, &RegressionOptions::default())?;
//!
//! // The same head binned: 4 bins of 0.5 from -1, each standing for its lower edge.
//! let bins = Bins::uniform(-1.0, 0.5, 4).with_value(BinValue::LowerEdge);
//! let logits = Tensor::zeros(&[2, 2, 4], DType::F32)?;
//! let binned = binned_loss(&logits, &targets, &BinnedOptions::new(bins))?;
//!
//! let total = mean_over_heads(&[l2, binned])?;
//! assert_eq!(total.rank(), 0);
//! # Ok::<(), dash_mag::Error>(())
//! ```

pub use dash_contract::regression::{
    BinValue, BinnedOptions, Bins, Edges, Elementwise, MAX_BINS, Reduction, RegressionOptions,
    bin_among,
};

use crate::tensor::{DType, Tensor};
use crate::{Result, refuse};

/// The frames of a batch with a target: their indices, and their values row by row.
struct Present {
    rows: Vec<i32>,
    values: Vec<f32>,
}

fn present<T: AsRef<[f32]>>(op: &str, targets: &[Option<T>], dim: usize) -> Result<Present> {
    let mut rows = Vec::new();
    let mut values = Vec::new();
    for (i, target) in targets.iter().enumerate() {
        let Some(target) = target else {
            continue;
        };
        let target = target.as_ref();
        if target.len() != dim {
            return refuse(format!(
                "{op}: frame {i}'s target of {} values, for a head of {dim}",
                target.len()
            ));
        }
        if let Some(v) = target.iter().find(|v| !v.is_finite()) {
            return refuse(format!("{op}: frame {i}'s target holds {v}"));
        }
        rows.push(i as i32);
        values.extend_from_slice(target);
    }
    Ok(Present { rows, values })
}

/// The dtype the arithmetic is in: f64 for f64, f32 for the rest.
fn working(dtype: DType) -> DType {
    if dtype == DType::F64 {
        DType::F64
    } else {
        DType::F32
    }
}

/// Host values as a tensor of `dtype`, rounded once from f64.
fn host(values: &[f64], shape: &[usize], dtype: DType) -> Result<Tensor> {
    if dtype == DType::F64 {
        return Tensor::from_f64(values, shape);
    }
    let rounded: Vec<f32> = values.iter().map(|&v| v as f32).collect();
    Tensor::from_f32(&rounded, shape)?.as_dtype(dtype)
}

/// Each element's loss of `d`, as torch computes it: Huber as `0.5 * z * z` below `delta` and
/// `delta * (z - 0.5 * delta)` from it, `z = |d|`.
fn elementwise(d: &Tensor, loss: Elementwise) -> Result<Tensor> {
    match loss {
        Elementwise::L1 => d.abs(),
        Elementwise::Mse => d.square(),
        Elementwise::Huber { delta } => {
            let z = d.abs()?;
            let quadratic = d.square()?.mul_scalar(0.5)?;
            let linear = z.add_scalar(-0.5 * delta)?.mul_scalar(delta)?;
            z.lt(&Tensor::scalar(delta, z.dtype())?)?
                .select(&quadratic, &linear)
        }
    }
}

/// The losses of the frames with a target, `[m, dim]` for `rows`, reduced: their mean or their
/// sum, a scalar, or each frame's of `n`, `[n, dim]`, a masked frame's 0.
fn reduced(each: Tensor, rows: &[i32], n: usize, reduction: Reduction) -> Result<Tensor> {
    match reduction {
        Reduction::Mean => each.mean(),
        Reduction::Sum => each.sum(),
        Reduction::None => {
            // Each frame's row, a masked frame's the row of zeros after the last.
            let mut zero = each.shape();
            let m = zero[0];
            zero[0] = 1;
            let zeros = Tensor::zeros(&zero, each.dtype())?;
            let mut slot = vec![m as i32; n];
            for (j, &i) in rows.iter().enumerate() {
                slot[i as usize] = j as i32;
            }
            Tensor::concat(&[&each, &zeros], 0)?.take(&Tensor::from_i32(&slot, &[n])?, 0)
        }
    }
}

/// One regression head's loss: `pred` `[n, dim]` floating, `targets` `n` entries of `dim` finite
/// values or `None`. `None` when no frame has a target; else the elements' loss reduced as
/// `options` say, a scalar or `[n, dim]`, in f32 (f64 from f64). Predictions or targets that do
/// not fit, a target that is not finite and a Huber `delta` not above 0 are refused.
pub fn regression_loss<T: AsRef<[f32]>>(
    pred: &Tensor,
    targets: &[Option<T>],
    options: &RegressionOptions,
) -> Result<Option<Tensor>> {
    let op = "regression_loss";
    let shape = pred.shape();
    if shape.len() != 2 || shape[1] == 0 || !pred.dtype().is_floating() {
        return refuse(format!(
            "{op}: predictions of {:?} {shape:?}, not [n, dim] floating",
            pred.dtype()
        ));
    }
    let (n, dim) = (shape[0], shape[1]);
    if targets.len() != n {
        return refuse(format!(
            "{op}: {} targets for predictions {shape:?}",
            targets.len()
        ));
    }
    if let Err(e) = options.loss.check() {
        return refuse(format!("{op}: {e}"));
    }
    let present = present(op, targets, dim)?;
    let m = present.rows.len();
    if m == 0 {
        return Ok(None);
    }
    let dtype = working(pred.dtype());
    let picked = pred
        .take(&Tensor::from_i32(&present.rows, &[m])?, 0)?
        .as_dtype(dtype)?;
    let target = Tensor::from_f32(&present.values, &[m, dim])?.as_dtype(dtype)?;
    let each = elementwise(&picked.sub(&target)?, options.loss)?;
    reduced(each, &present.rows, n, options.reduction).map(Some)
}

/// `sum_k p_k v_k` along the last axis, from the log-probabilities `p`'s logarithms.
fn expected(log_probs: &Tensor, values: &[f64]) -> Result<Tensor> {
    let values = host(values, &[values.len()], log_probs.dtype())?;
    log_probs.exp()?.mul(&values)?.sum_axis(-1, false)
}

/// What a binned head's logits `[..., K]` stand for: the expectation over the bins of their
/// softmax, `sum_k p_k v_k`, `[...]`, in f32 (f64 from f64), with its gradient. The value a
/// binned head predicts. Logits that are not floating, or whose last axis is not `bins`' count,
/// and bins outside the contract are refused.
pub fn expectation(logits: &Tensor, bins: &Bins) -> Result<Tensor> {
    let shape = logits.shape();
    if let Err(e) = bins.check() {
        return refuse(format!("expectation: {e}"));
    }
    if shape.last() != Some(&bins.count()) || !logits.dtype().is_floating() {
        return refuse(format!(
            "expectation: logits of {:?} {shape:?}, for {} bins",
            logits.dtype(),
            bins.count()
        ));
    }
    let x = logits.as_dtype(working(logits.dtype()))?;
    expected(&x.sub(&x.logsumexp_axis(-1, true)?)?, &bins.values())
}

/// One binned regression head's loss: `logits` `[n, dim, K]` floating, `K` the bins' count,
/// `targets` `n` entries of `dim` finite values or `None`. `None` when no frame has a target;
/// else each row's cross-entropy on its target's bin plus `lambda` times the regression term on
/// the expectation, reduced as `options` say, a scalar or `[n, dim]`, in f32 (f64 from f64).
/// Logits or targets that do not fit, a target that is not finite and options outside the
/// contract are refused.
pub fn binned_loss<T: AsRef<[f32]>>(
    logits: &Tensor,
    targets: &[Option<T>],
    options: &BinnedOptions,
) -> Result<Option<Tensor>> {
    let op = "binned_loss";
    if let Err(e) = options.check() {
        return refuse(format!("{op}: {e}"));
    }
    let shape = logits.shape();
    let k = options.bins.count();
    if shape.len() != 3 || shape[1] == 0 || shape[2] != k || !logits.dtype().is_floating() {
        return refuse(format!(
            "{op}: logits of {:?} {shape:?}, not [n, dim, {k}] floating",
            logits.dtype()
        ));
    }
    let (n, dim) = (shape[0], shape[1]);
    if targets.len() != n {
        return refuse(format!(
            "{op}: {} targets for logits {shape:?}",
            targets.len()
        ));
    }
    if n * dim * k > i32::MAX as usize {
        return refuse(format!("{op}: logits {shape:?} past i32's indices"));
    }
    let present = present(op, targets, dim)?;
    let m = present.rows.len();
    if m == 0 {
        return Ok(None);
    }
    let dtype = working(logits.dtype());
    let picked = logits
        .take(&Tensor::from_i32(&present.rows, &[m])?, 0)?
        .as_dtype(dtype)?;
    let log_probs = picked.sub(&picked.logsumexp_axis(-1, true)?)?;
    // Each row's target bin, as its place among the flattened log-probabilities.
    let edges = options.bins.edges();
    let index: Vec<i32> = present
        .values
        .iter()
        .enumerate()
        .map(|(row, &y)| (row * k + bin_among(&edges, f64::from(y))) as i32)
        .collect();
    let rows = [m as isize, dim as isize];
    let cross_entropy = log_probs
        .reshape(&[-1])?
        .take(&Tensor::from_i32(&index, &[index.len()])?, 0)?
        .neg()?
        .reshape(&rows)?;
    let target = Tensor::from_f32(&present.values, &[m, dim])?.as_dtype(dtype)?;
    let error = expected(&log_probs, &options.bins.values())?.sub(&target)?;
    let regression = elementwise(&error, options.regression)?.mul_scalar(options.lambda)?;
    let each = cross_entropy.add(&regression)?;
    reduced(each, &present.rows, n, options.reduction).map(Some)
}
