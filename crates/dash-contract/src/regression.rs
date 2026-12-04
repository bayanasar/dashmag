//! The losses of heads that output continuous values, as a gaze direction, a head pose, a
//! keypoint's coordinates or a depth are: elementwise regression, L1, MSE and Huber, as torch's
//! `nn.L1Loss`, `nn.MSELoss` and `nn.HuberLoss` compute them; and binned regression, a
//! cross-entropy over bins of the target's range plus a regression term on the softmax's
//! expectation over them, of which L2CS-Net's and Hopenet's losses are instances. A training
//! module, as [`crate::clip`] is: dash-mag implements it once, over its tensor, on every side.
//!
//! # A head and its targets
//!
//! A head outputs `dim` values per frame. On a batch of `n` frames each frame has a target of
//! `dim` values, or none: the head is masked on that frame, as a class head's target is
//! `ignore_index`. A masked frame takes no part in any sum or count, receives no gradient, and
//! its output under [`Reduction::None`] is 0. A head with no target in the batch has no loss at
//! all: the implementation says so rather than returning `0 / 0`, and a loss over several heads
//! leaves it out, as the multi-head cross-entropy leaves out a head whose targets are all masked,
//! so that it contributes 0 and no NaN. Targets are finite.
//!
//! # Elementwise
//!
//! Predictions `[n, dim]`, floating. With `d = prediction - target`, each element's loss is
//!
//! ```text
//! L1     |d|
//! MSE    d^2
//! Huber  d^2 / 2                   where |d| < delta
//!        delta (|d| - delta / 2)   elsewhere
//! ```
//!
//! torch's three, Huber with its `delta` (torch's default 1; smooth L1 with `beta = delta` is
//! Huber over `delta`). [`Reduction::Mean`] is the mean over the elements of the frames with a
//! target, `count * dim` of them, which is torch's mean over those frames alone; `Sum` their sum;
//! `None` each element's, `[n, dim]`. Their gradient is torch's: `sign(d)` (0 where `d` is 0),
//! `2 d`, and `d` held to `[-delta, delta]`, each over the mean's count.
//!
//! # Binned
//!
//! [`Bins`] cut the target's range at edges `e_0 < e_1 < ... < e_K` into `K` bins, bin `k` the
//! values in `[e_k, e_k+1)`; a target below `e_0` is in bin 0 and one at or above `e_K` in bin
//! `K - 1`, the end bins open. Each bin stands for a value `v_k`, its centre by default
//! ([`BinValue`]). The head outputs `K` logits per value, `[n, dim, K]`, and with `p` their
//! softmax over the bins, the target `y` and its bin `b`, each of the `n * dim` rows has the loss
//!
//! ```text
//! E    = sum_k p_k v_k                          (the expectation over the bins)
//! loss = -log p_b + lambda l(E - y)
//! ```
//!
//! `l` one of the elementwise losses. [`Reduction`] reduces the rows as above: `Mean` over the
//! `count * dim` rows with a target, which is the mean cross-entropy plus `lambda` times the mean
//! regression term, `None` each row's, `[n, dim]`. The regression term's gradient passes through
//! the softmax: `E` is not detached, as L2CS-Net's and Hopenet's published training code computes
//! it. Its gradient with respect to the logit of bin `k` is, before the mean's count,
//!
//! ```text
//! p_k - [k = b] + lambda l'(E - y) p_k (v_k - E)
//! ```
//!
//! L2CS-Net on Gaze360 is the instance with 90 bins of 4° from -180° per angle, `lambda` 1, MSE
//! and the bins' lower edges as their values (its code takes `4 i - 180`), each angle a head of
//! its own and the two heads' losses summed, where [`Reduction::Mean`] over one head of two
//! values averages them; Hopenet's is 66 bins of 3° from -99° per angle, `lambda` 0.001, the
//! same otherwise. Nothing here is fixed to either.
//!
//! # Dtypes
//!
//! Predictions and logits are f32, bf16, f16 or f64; targets are given as f32. The arithmetic is
//! in f32, f64 for f64 inputs, and the loss is f32 (f64); the gradient comes back in the input's
//! dtype. The bins' edges and values are f64, and enter the arithmetic rounded to its dtype.

pub use crate::loss::Reduction;

/// One element's loss, of `d = prediction - target`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Elementwise {
    /// `|d|`, torch's `nn.L1Loss`.
    L1,
    /// `d^2`, torch's `nn.MSELoss`.
    #[default]
    Mse,
    /// `d^2 / 2` where `|d| < delta`, else `delta (|d| - delta / 2)`: torch's
    /// `nn.HuberLoss(delta)`. `delta` is finite and above 0; torch's default is 1.
    Huber { delta: f64 },
}

impl Elementwise {
    /// Why this loss is outside the contract, if it is: a Huber `delta` that is not finite and
    /// above 0.
    pub fn check(&self) -> Result<(), String> {
        match *self {
            Elementwise::Huber { delta } if !(delta.is_finite() && delta > 0.0) => {
                Err(format!("Huber's delta {delta} is not finite and above 0"))
            }
            _ => Ok(()),
        }
    }
}

/// The options of elementwise regression: which loss, and how the elements are reduced. The
/// defaults are torch's `nn.MSELoss()`'s.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RegressionOptions {
    pub loss: Elementwise,
    pub reduction: Reduction,
}

/// Where bins' edges are.
#[derive(Clone, Debug, PartialEq)]
pub enum Edges {
    /// `count` bins of `width` from `start`: edge `k` is `start + k * width`, evaluated in f64
    /// as written, for `k` from 0 to `count`.
    Uniform {
        start: f64,
        width: f64,
        count: usize,
    },
    /// The edges themselves, strictly increasing, one more than the bins.
    Explicit(Vec<f64>),
}

/// The most bins a head has: they are its logits' width, and their edges are listed on the host
/// for every batch, so a description asking for more is taken as a mistake before it is a
/// request for that many gigabytes.
pub const MAX_BINS: usize = 1 << 20;

/// The bin `y` is in, among bins between `edges`: the `k` with `edges[k] <= y < edges[k + 1]`, 0
/// below the first edge and the last bin at or above the last, as the end bins are open. `edges`
/// are at least two, strictly increasing, as [`Bins::edges`] gives them.
pub fn bin_among(edges: &[f64], y: f64) -> usize {
    let last = edges.len().saturating_sub(2);
    // The edges at or below `y`, less one: the bin whose lower edge is the last of them.
    edges
        .partition_point(|&e| e <= y)
        .saturating_sub(1)
        .min(last)
}

/// The value a bin stands for in the expectation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BinValue {
    /// `(e_k + e_k+1) / 2`.
    #[default]
    Centre,
    /// `e_k`, as L2CS-Net's and Hopenet's code take the expectation (`idx * width + start`).
    LowerEdge,
}

/// The bins of a binned regression head: where they are and what each stands for. The same data
/// describes a binned head to whatever reads the model's outputs.
#[derive(Clone, Debug, PartialEq)]
pub struct Bins {
    pub edges: Edges,
    pub value: BinValue,
}

impl Bins {
    /// `count` bins of `width` from `start`, each standing for its centre.
    pub fn uniform(start: f64, width: f64, count: usize) -> Self {
        Bins {
            edges: Edges::Uniform {
                start,
                width,
                count,
            },
            value: BinValue::Centre,
        }
    }

    /// Bins between the edges given, each standing for its centre.
    pub fn explicit(edges: Vec<f64>) -> Self {
        Bins {
            edges: Edges::Explicit(edges),
            value: BinValue::Centre,
        }
    }

    /// These bins, each standing for `value`.
    pub fn with_value(self, value: BinValue) -> Self {
        Bins { value, ..self }
    }

    /// How many bins there are, `K`.
    pub fn count(&self) -> usize {
        match &self.edges {
            Edges::Uniform { count, .. } => *count,
            Edges::Explicit(edges) => edges.len().saturating_sub(1),
        }
    }

    /// The `K + 1` edges.
    pub fn edges(&self) -> Vec<f64> {
        match &self.edges {
            Edges::Uniform {
                start,
                width,
                count,
            } => (0..=*count).map(|k| start + k as f64 * width).collect(),
            Edges::Explicit(edges) => edges.clone(),
        }
    }

    /// The `K` values the bins stand for.
    pub fn values(&self) -> Vec<f64> {
        let edges = self.edges();
        edges
            .windows(2)
            .map(|e| match self.value {
                BinValue::Centre => (e[0] + e[1]) / 2.0,
                BinValue::LowerEdge => e[0],
            })
            .collect()
    }

    /// The bin `y` is in: [`bin_among`] these bins' edges.
    pub fn bin_of(&self, y: f64) -> usize {
        bin_among(&self.edges(), y)
    }

    /// What one value's logits over these bins stand for, on the host: the expectation over the
    /// bins of their softmax, `sum_k p_k v_k`, evaluated in f64, as a reader of a binned head's
    /// outputs computes it. `logits` are `K`; a different count is the caller's to avoid, and
    /// gives NaN.
    pub fn expectation(&self, logits: &[f32]) -> f64 {
        let values = self.values();
        if logits.len() != values.len() {
            return f64::NAN;
        }
        let top = logits
            .iter()
            .fold(f64::NEG_INFINITY, |m, &z| m.max(f64::from(z)));
        let weights: Vec<f64> = logits.iter().map(|&z| (f64::from(z) - top).exp()).collect();
        let total: f64 = weights.iter().sum();
        weights.iter().zip(&values).map(|(w, v)| w * v).sum::<f64>() / total
    }

    /// Why these bins are outside the contract, if they are: fewer than two bins or more than
    /// [`MAX_BINS`], or edges that are not finite or not strictly increasing (a width not finite
    /// and above 0, or so small beside `start` that two edges round to one).
    pub fn check(&self) -> Result<(), String> {
        if let Edges::Uniform { start, width, .. } = self.edges
            && !(start.is_finite() && width.is_finite() && width > 0.0)
        {
            return Err(format!(
                "bins from {start} of width {width}: the start is not finite, or the width not \
                 finite and above 0"
            ));
        }
        if !(2..=MAX_BINS).contains(&self.count()) {
            return Err(format!(
                "{} bins: a binned head has from 2 to {MAX_BINS}",
                self.count()
            ));
        }
        let edges = self.edges();
        if let Some(e) = edges.iter().find(|e| !e.is_finite()) {
            return Err(format!("a bin edge of {e}, not finite"));
        }
        if let Some(i) = edges.windows(2).position(|e| e[0] >= e[1]) {
            return Err(format!(
                "bin edges {} and {} do not increase",
                edges[i],
                edges[i + 1]
            ));
        }
        Ok(())
    }
}

/// The options of binned regression: the bins, `lambda`, the regression term's loss and the
/// reduction. [`BinnedOptions::new`] takes the bins and gives the rest L2CS-Net's: `lambda` 1,
/// MSE, the mean.
#[derive(Clone, Debug, PartialEq)]
pub struct BinnedOptions {
    pub bins: Bins,
    /// The regression term's weight, finite and at least 0.
    pub lambda: f64,
    /// The regression term's loss.
    pub regression: Elementwise,
    pub reduction: Reduction,
}

impl BinnedOptions {
    pub fn new(bins: Bins) -> Self {
        BinnedOptions {
            bins,
            lambda: 1.0,
            regression: Elementwise::Mse,
            reduction: Reduction::Mean,
        }
    }

    /// Why these options are outside the contract, if they are: the bins', the regression
    /// term's, or a `lambda` that is not finite and at least 0.
    pub fn check(&self) -> Result<(), String> {
        self.bins.check()?;
        self.regression.check()?;
        if !(self.lambda.is_finite() && self.lambda >= 0.0) {
            return Err(format!(
                "lambda {} is not finite and at least 0",
                self.lambda
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_bins_and_their_values() {
        let bins = Bins::uniform(-180.0, 4.0, 90);
        assert_eq!(bins.count(), 90);
        let edges = bins.edges();
        assert_eq!((edges[0], edges[1], edges[90]), (-180.0, -176.0, 180.0));
        assert_eq!(bins.values()[0], -178.0);
        let lower = bins.clone().with_value(BinValue::LowerEdge);
        assert_eq!(lower.values()[1], -176.0);
        assert!(bins.check().is_ok());
    }

    #[test]
    fn the_expectation_is_the_softmax_mean_of_the_values() {
        // Centres -0.5 and 0.5, the second bin `e` times as likely as the first.
        let bins = Bins::uniform(-1.0, 1.0, 2);
        let e = 1f64.exp();
        let want = (-0.5 + 0.5 * e) / (1.0 + e);
        let got = bins.expectation(&[0.0, 1.0]);
        assert!(
            (got - want).abs() <= 4.0 * f64::EPSILON * want.abs(),
            "{got} {want}"
        );
        assert_eq!(bins.expectation(&[100.0, 101.0]), got, "shifted by 100");
        // Large logits do not overflow: all the weight on the first bin.
        assert_eq!(bins.expectation(&[1000.0, 0.0]), -0.5);
        assert_eq!(
            bins.with_value(BinValue::LowerEdge)
                .expectation(&[0.0, 0.0]),
            -0.5
        );
        assert!(Bins::uniform(0.0, 1.0, 3).expectation(&[0.0, 0.0]).is_nan());
    }

    /// A target on an edge is in the bin it opens; past either end, in the end bin.
    #[test]
    fn a_target_is_in_the_bin_whose_lower_edge_it_reaches() {
        let bins = Bins::explicit(vec![-1.0, 0.0, 0.5, 2.0]);
        let at = |y: f64| bins.bin_of(y);
        assert_eq!(
            [at(-1.0), at(-0.5), at(0.0), at(0.49), at(0.5)],
            [0, 0, 1, 1, 2]
        );
        assert_eq!([at(1.99), at(2.0), at(9.0), at(-9.0)], [2, 2, 2, 0]);
        assert_eq!(bins.values(), [-0.5, 0.25, 1.25]);
    }

    #[test]
    fn what_is_outside_the_contract_is_said() {
        assert!(Bins::uniform(0.0, 1.0, 1).check().is_err());
        assert!(Bins::uniform(0.0, 1.0, MAX_BINS).check().is_ok());
        assert!(Bins::uniform(0.0, 1.0, MAX_BINS + 1).check().is_err());
        assert!(Bins::uniform(0.0, 1.0, usize::MAX).check().is_err());
        assert!(Bins::uniform(0.0, 0.0, 4).check().is_err());
        assert!(Bins::uniform(0.0, -1.0, 4).check().is_err());
        assert!(Bins::uniform(f64::NAN, 1.0, 4).check().is_err());
        assert!(Bins::uniform(1e20, 1.0, 4).check().is_err());
        assert!(Bins::explicit(vec![0.0, 1.0]).check().is_err());
        assert!(Bins::explicit(vec![0.0, 1.0, 1.0]).check().is_err());
        assert!(
            Bins::explicit(vec![0.0, f64::INFINITY, 2.0])
                .check()
                .is_err()
        );
        assert!(Bins::explicit(vec![0.0, 1.0, 3.0]).check().is_ok());
        for delta in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(Elementwise::Huber { delta }.check().is_err());
        }
        assert!(Elementwise::Huber { delta: 0.5 }.check().is_ok());
        let mut options = BinnedOptions::new(Bins::uniform(0.0, 1.0, 4));
        assert!(options.check().is_ok());
        options.lambda = -0.5;
        assert!(options.check().is_err());
        options.lambda = 0.0;
        options.regression = Elementwise::Huber { delta: 0.0 };
        assert!(options.check().is_err());
    }
}
