//! The regression heads' losses against torch 2.13, on every side: L1, MSE and Huber as
//! `nn.L1Loss`, `nn.MSELoss` and `nn.HuberLoss` compute them, and binned regression as the
//! reference written in torch computes it, each with every reduction, masked frames and the
//! gradient through [`vjp`], from `tests/fixtures/regression_torch.json`
//! (`tools/record_regression_losses.py`, torch's values evaluated in float64 from float32 inputs);
//! the bins and each target's bin as recorded; the expectation's gradient through the softmax,
//! told from a detached one; and what a head with no target, a masked frame and a call outside
//! the contract do.
//!
//! Each element is held to a count of roundings: its error over `2^-24` times its magnitude,
//! which the recording keeps beside each value, first-order bounds on what its operations can
//! cost. With `N` the rows with a target (frames times `dim`) and `w` each row's weight in the
//! gradient (`1 / N` under the mean, 1 under the sum, the cotangent's element under `none`):
//!
//! - Elementwise, `d = prediction - target` is rounded once, relative to itself, and each element's
//!   loss `l` within 5 roundings of itself (Huber's linear branch: `z - delta / 2` within 3 of
//!   itself, as `z >= delta`, and its product); `l'(d) d <= 2 l` for all three. The mean or sum
//!   has the magnitude of its own value, the terms being at least 0, and is allowed `N + 8`, `N`
//!   for the sum in any order; under `none` each element 8. The gradient's magnitude is
//!   `w |l'(d)|`, allowed 8: `1 / N` rounded, `d`'s rounding, a product or two. Where `d` is 0 the
//!   magnitude is 0 and the gradient is held to torch's 0 exactly; a masked frame's too.
//! - Binned, per row with logits `z` over `K` bins, log-sum-exp `L`, softmax `p`, values `v`,
//!   expectation `E`, `D = E - y`, `l = l(D)`, cross-entropy `c`: let `s = 1 + |L| + 2 max |z|`
//!   (every log-softmax term's scale), `A = sum p_k |v_k|`, `g = |l'(D)|`, `c'` the Lipschitz
//!   constant of `l'` (0, 2 and 1 for L1, MSE and Huber) and `e = s A + |D|`. In roundings of
//!   those scales, `L` is within `K + 8` of `s` (the sum of `K` terms, and 8 for `exp`, `log` and
//!   the arithmetic), each log-probability `K + 9` of `s`, each `p_k` `K + 11` of `s` relatively,
//!   `E` `2K + 12` of `s A` (with `v`'s rounding, the products and the sum), `D` that and one of
//!   `|D|`, so within `2K + 12` of `e`, and `l` within `g` times that and 3 of `l`. The gradient
//!   with respect to `z_k`, `w (p_k - [k = b] + lambda l'(D) p_k (v_k - E))`, is computed as the
//!   cross-entropy's and the regression term's contributions to each log-probability `G_k`, then
//!   `G_k - p_k sum_j G_j`, with `l'(D)` off by `c'` times `D`'s error and `p` by its own. The
//!   magnitudes, which cover those errors:
//!
//!   ```text
//!   a row's loss          s + c + lambda (g e + l)
//!   the mean, the sum     the rows', over N for the mean
//!   the gradient of z_k   w ([k = b] + p_k (s (1 + lambda g A) + lambda (|v_k| + A) (g s + c' e)))
//!   ```
//!
//!   allowed `2K + 16` for a row, `N + 2K + 16` for the mean or the sum and `4K + 40` for the
//!   gradient. An L1 row's `|D|` is checked by the recording to be far above its error, so that
//!   its gradient's sign is sure.
//!
//!   cargo test --release -p dash-mag --test regression -- --nocapture

use dash_mag::loss::regression::{
    BinValue, BinnedOptions, Bins, Elementwise, Reduction, RegressionOptions, binned_loss,
    expectation, regression_loss,
};
use dash_mag::loss::{IGNORE, head_loss, mean_over_heads};
use dash_mag::{DType, Tensor, vjp};
use serde_json::Value;
use std::collections::BTreeMap;

/// f32's unit roundoff.
const UNIT: f64 = 1.0 / (1u64 << 24) as f64;

fn fixture() -> Value {
    let path = format!(
        "{}/tests/fixtures/regression_torch.json",
        env!("CARGO_MANIFEST_DIR")
    );
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .expect("an array")
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

/// Recorded f32 values, kept exactly in the recording's f64.
fn f32s(v: &Value) -> Vec<f32> {
    floats(v).into_iter().map(|x| x as f32).collect()
}

fn elementwise(name: &str, delta: &Value) -> Elementwise {
    match name {
        "l1" => Elementwise::L1,
        "mse" => Elementwise::Mse,
        "huber" => Elementwise::Huber {
            delta: delta.as_f64().unwrap(),
        },
        other => panic!("loss {other}"),
    }
}

/// One recorded case.
struct Case {
    name: String,
    value: Value,
    shape: Vec<usize>,
}

impl Case {
    fn all() -> Vec<Case> {
        let cases: BTreeMap<String, Value> =
            serde_json::from_value(fixture()["cases"].clone()).unwrap();
        cases
            .into_iter()
            .map(|(name, value)| Case {
                shape: value["shape"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|d| d.as_u64().unwrap() as usize)
                    .collect(),
                name,
                value,
            })
            .collect()
    }

    fn binned(&self) -> bool {
        self.value["kind"] == "binned"
    }

    fn reduction(&self) -> Reduction {
        match self.value["reduction"].as_str().unwrap() {
            "mean" => Reduction::Mean,
            "sum" => Reduction::Sum,
            "none" => Reduction::None,
            other => panic!("reduction {other}"),
        }
    }

    fn loss(&self) -> Elementwise {
        elementwise(self.value["loss"].as_str().unwrap(), &self.value["delta"])
    }

    fn options(&self) -> RegressionOptions {
        RegressionOptions {
            loss: self.loss(),
            reduction: self.reduction(),
        }
    }

    /// The bins, from their recorded bits.
    fn bins(&self) -> Bins {
        let b = &self.value["bins_bits"];
        let float = |v: &Value| f64::from_bits(v.as_u64().unwrap());
        let bins = match b.get("edges") {
            Some(edges) => Bins::explicit(edges.as_array().unwrap().iter().map(float).collect()),
            None => Bins::uniform(
                float(&b["start"]),
                float(&b["width"]),
                self.value["bins"]["count"].as_u64().unwrap() as usize,
            ),
        };
        bins.with_value(match self.value["value"].as_str().unwrap() {
            "centre" => BinValue::Centre,
            "lower_edge" => BinValue::LowerEdge,
            other => panic!("value {other}"),
        })
    }

    fn binned_options(&self) -> BinnedOptions {
        BinnedOptions {
            lambda: self.value["lambda"].as_f64().unwrap(),
            regression: self.loss(),
            reduction: self.reduction(),
            ..BinnedOptions::new(self.bins())
        }
    }

    /// The predictions or the logits.
    fn input(&self) -> Tensor {
        let key = if self.binned() { "logits" } else { "pred" };
        Tensor::from_f32(&f32s(&self.value[key]), &self.shape).unwrap()
    }

    fn targets(&self) -> Vec<Option<Vec<f32>>> {
        self.value["targets"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| (!t.is_null()).then(|| f32s(t)))
            .collect()
    }

    fn d_out(&self) -> Tensor {
        let d = f32s(&self.value["d_out"]);
        match self.reduction() {
            Reduction::None => Tensor::from_f32(&d, &self.shape[..2]).unwrap(),
            _ => Tensor::scalar(f64::from(d[0]), DType::F32).unwrap(),
        }
    }

    /// The loss of `input`, as the case's options give it.
    fn loss_of(&self, input: &Tensor) -> dash_mag::Result<Option<Tensor>> {
        let targets = self.targets();
        if self.binned() {
            binned_loss(input, &targets, &self.binned_options())
        } else {
            regression_loss(input, &targets, &self.options())
        }
    }

    /// The loss and its gradient through [`vjp`].
    fn run(&self) -> (Tensor, Tensor) {
        let (outs, grads) = vjp(
            |p| Ok(vec![self.loss_of(&p[0])?.expect("a target")]),
            &[self.input()],
            &[Some(self.d_out())],
        )
        .unwrap();
        (outs[0].clone(), grads[0].clone())
    }

    /// Rows with a target: frames with one, times `dim`.
    fn rows(&self) -> f64 {
        let frames = self.targets().iter().filter(|t| t.is_some()).count();
        (frames * self.shape[1]) as f64
    }

    /// Bins, for a binned case.
    fn k(&self) -> f64 {
        if self.binned() {
            self.shape[2] as f64
        } else {
            0.0
        }
    }

    /// The roundings the loss's elements are allowed.
    fn allowed_out(&self) -> f64 {
        let summed = match self.reduction() {
            Reduction::None => 0.0,
            _ => self.rows(),
        };
        if self.binned() {
            summed + 2.0 * self.k() + 16.0
        } else {
            summed + 8.0
        }
    }

    /// The roundings the gradient's elements are allowed.
    fn allowed_grad(&self) -> f64 {
        if self.binned() {
            4.0 * self.k() + 40.0
        } else {
            8.0
        }
    }
}

/// `got`'s largest error against `want` in roundings of each element's magnitude, asserted under
/// `allowed`: an element of magnitude 0 is held to `want` exactly.
fn count(label: &str, got: &[f32], want: &[f64], magnitude: &[f64], allowed: f64) -> f64 {
    assert_eq!(got.len(), want.len(), "{label}");
    assert_eq!(magnitude.len(), want.len(), "{label}");
    let gamma = allowed * UNIT / (1.0 - allowed * UNIT);
    let mut worst = 0f64;
    for (i, ((&g, &w), &m)) in got.iter().zip(want).zip(magnitude).enumerate() {
        let err = (f64::from(g) - w).abs();
        assert!(
            err <= gamma * m,
            "{label}[{i}]: {g} against {w}, {:.2} roundings of {m:.3e}, {allowed} allowed",
            err / (UNIT * m)
        );
        if m > 0.0 {
            worst = worst.max(err / (UNIT * m));
        }
    }
    worst
}

#[test]
fn matches_torch() {
    let cases = Case::all();
    assert!(cases.iter().any(Case::binned) && cases.iter().any(|c| !c.binned()));
    let mut worst: BTreeMap<String, f64> = BTreeMap::new();
    for case in &cases {
        let (out, grad) = case.run();
        assert_eq!(out.dtype(), DType::F32, "{}", case.name);
        let shape = match case.reduction() {
            Reduction::None => case.shape[..2].to_vec(),
            _ => vec![],
        };
        assert_eq!(out.shape(), shape, "{}", case.name);
        assert_eq!(grad.shape(), case.shape, "{}", case.name);
        let v = &case.value;
        let o = count(
            &format!("{} out", case.name),
            &out.to_f32().unwrap(),
            &floats(&v["out"]),
            &floats(&v["out_magnitude"]),
            case.allowed_out(),
        );
        let g = count(
            &format!("{} grad", case.name),
            &grad.to_f32().unwrap(),
            &floats(&v["grad"]),
            &floats(&v["grad_magnitude"]),
            case.allowed_grad(),
        );
        println!(
            "{}: out {o:.2} roundings ({} allowed), grad {g:.2} ({} allowed)",
            case.name,
            case.allowed_out(),
            case.allowed_grad()
        );
        let kind = if case.binned() {
            "binned"
        } else {
            "elementwise"
        };
        for (part, r) in [("out", o), ("grad", g)] {
            let w = worst.entry(format!("{kind} {part}")).or_default();
            *w = w.max(r);
        }
    }
    for (part, roundings) in &worst {
        println!("worst {part}: {roundings:.2} roundings");
    }
}

/// The edges and values of each recorded case's bins are the recording's to the bit, and so is
/// the bin of each target, on an inner edge, on the last and past either end among them.
#[test]
fn the_bins_and_each_targets_bin_are_the_recordings() {
    for case in Case::all().iter().filter(|c| c.binned()) {
        let bins = case.bins();
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let recorded = |key: &str| -> Vec<u64> {
            let v = case.value[key].as_array().unwrap();
            v.iter().map(|b| b.as_u64().unwrap()).collect()
        };
        assert_eq!(bits(&bins.edges()), recorded("edges_bits"), "{}", case.name);
        assert_eq!(
            bits(&bins.values()),
            recorded("values_bits"),
            "{}",
            case.name
        );
        let got: Vec<f64> = case
            .targets()
            .iter()
            .flatten()
            .flatten()
            .map(|&y| bins.bin_of(f64::from(y)) as f64)
            .collect();
        assert_eq!(got, floats(&case.value["classes"]), "{}", case.name);
    }
}

/// The regression term's gradient passes through the softmax: in every case with a regression
/// term, some logit's gradient is further from the detached expectation's than the bound allows,
/// and the gradient computed is within it of torch's.
#[test]
fn the_expectation_is_not_detached() {
    let mut told = 0;
    for case in Case::all().iter().filter(|c| c.binned()) {
        if case.binned_options().lambda == 0.0 {
            continue;
        }
        let (_, grad) = case.run();
        let grad = grad.to_f32().unwrap();
        let detached = floats(&case.value["grad_detached"]);
        let magnitude = floats(&case.value["grad_magnitude"]);
        let allowed = case.allowed_grad() * UNIT;
        let apart = grad
            .iter()
            .zip(&detached)
            .zip(&magnitude)
            .filter(|((g, d), m)| (f64::from(**g) - **d).abs() > allowed * **m)
            .count();
        assert!(
            apart > 0,
            "{}: the detached gradient is within the bound",
            case.name
        );
        told += 1;
    }
    assert!(told >= 3);
}

/// Two frames of a two-value head and its binned twin over 4 bins, the second frame masked.
fn small() -> (Tensor, Tensor, Vec<Option<[f32; 2]>>, BinnedOptions) {
    let pred = Tensor::from_f32(&[0.5, -0.25, 1.0, 2.0], &[2, 2]).unwrap();
    let logits: Vec<f32> = (0..16).map(|i| (i % 5) as f32 * 0.5 - 1.0).collect();
    let logits = Tensor::from_f32(&logits, &[2, 2, 4]).unwrap();
    let targets = vec![Some([0.25f32, 0.0]), None];
    let options = BinnedOptions::new(Bins::uniform(-1.0, 0.5, 4));
    (pred, logits, targets, options)
}

/// A head masked on every frame of the batch has no loss under every reduction, the mean over
/// heads is the other heads' alone, and its outputs get a gradient of 0, with no NaN: as the
/// multi-head cross-entropy leaves out a head without targets.
#[test]
fn a_head_without_a_target_adds_nothing() {
    let (pred, logits, _, options) = small();
    let none: Vec<Option<[f32; 2]>> = vec![None, None];
    for reduction in [Reduction::Mean, Reduction::Sum, Reduction::None] {
        let r = RegressionOptions {
            reduction,
            ..RegressionOptions::default()
        };
        assert!(regression_loss(&pred, &none, &r).unwrap().is_none());
        let b = BinnedOptions {
            reduction,
            ..options.clone()
        };
        assert!(binned_loss(&logits, &none, &b).unwrap().is_none());
    }
    let class = Tensor::from_f32(&[2.0, -1.0, 0.5, 0.1, 0.2, 0.3], &[2, 3]).unwrap();
    let (classes, weights) = (vec![2, IGNORE], vec![1.0f32; 3]);
    let alone = head_loss(&class, &classes, &weights).unwrap().unwrap();
    let (outs, grads) = vjp(
        |p| {
            Ok(vec![mean_over_heads(&[
                head_loss(&p[0], &classes, &weights)?,
                regression_loss(&p[1], &none, &RegressionOptions::default())?,
                binned_loss(&p[2], &none, &options)?,
            ])?])
        },
        &[class, pred, logits],
        &[Some(Tensor::scalar(1.0, DType::F32).unwrap())],
    )
    .unwrap();
    assert_eq!(outs[0].item().unwrap(), alone.item().unwrap());
    for g in &grads[1..] {
        assert!(g.to_f32().unwrap().iter().all(|&x| x == 0.0), "{g:?}");
    }
    assert!(grads[0].to_f32().unwrap().iter().all(|x| x.is_finite()));
}

/// A masked frame's outputs enter no arithmetic: infinite or NaN, they change neither the loss
/// nor any other gradient, theirs is 0, and under `none` the frame's loss is 0.
#[test]
fn a_masked_frame_takes_no_part() {
    let (_, _, targets, options) = small();
    let clean = Tensor::from_f32(&[0.5, -0.25, 1.0, 2.0], &[2, 2]).unwrap();
    let dirty = Tensor::from_f32(&[0.5, -0.25, f32::NAN, f32::INFINITY], &[2, 2]).unwrap();
    let mut logits: Vec<f32> = (0..16).map(|i| (i % 5) as f32 * 0.5 - 1.0).collect();
    let clean_logits = Tensor::from_f32(&logits, &[2, 2, 4]).unwrap();
    logits[8] = f32::NAN;
    logits[13] = f32::NEG_INFINITY;
    let dirty_logits = Tensor::from_f32(&logits, &[2, 2, 4]).unwrap();
    for reduction in [Reduction::Mean, Reduction::Sum, Reduction::None] {
        let r = RegressionOptions {
            loss: Elementwise::Huber { delta: 0.5 },
            reduction,
        };
        let b = BinnedOptions {
            reduction,
            ..options.clone()
        };
        let cotangent = match reduction {
            Reduction::None => Tensor::from_f32(&[1.0, -2.0, 3.0, 4.0], &[2, 2]).unwrap(),
            _ => Tensor::scalar(1.0, DType::F32).unwrap(),
        };
        let run = |x: &Tensor, binned: bool| {
            vjp(
                |p| {
                    let loss = if binned {
                        binned_loss(&p[0], &targets, &b)?
                    } else {
                        regression_loss(&p[0], &targets, &r)?
                    };
                    Ok(vec![loss.unwrap()])
                },
                std::slice::from_ref(x),
                &[Some(cotangent.clone())],
            )
            .unwrap()
        };
        for (clean, dirty, binned) in [
            (&clean, &dirty, false),
            (&clean_logits, &dirty_logits, true),
        ] {
            let (a, ga) = run(clean, binned);
            let (b, gb) = run(dirty, binned);
            let bits = |t: &Tensor| -> Vec<u32> {
                t.to_f32().unwrap().iter().map(|v| v.to_bits()).collect()
            };
            assert_eq!(bits(&a[0]), bits(&b[0]), "{reduction:?} binned {binned}");
            assert_eq!(bits(&ga[0]), bits(&gb[0]), "{reduction:?} binned {binned}");
            let g = gb[0].to_f32().unwrap();
            let half = g.len() / 2;
            assert!(g[half..].iter().all(|&x| x == 0.0), "{g:?}");
            if reduction == Reduction::None {
                assert_eq!(b[0].to_f32().unwrap()[2..], [0.0, 0.0]);
            }
        }
    }
}

/// Heads of every kind average together, each with a target counted once; a loss that is not a
/// scalar, and a batch with no target at all, are refused.
#[test]
fn heads_of_every_kind_average_together() {
    let (pred, logits, targets, options) = small();
    let class = Tensor::from_f32(&[2.0, -1.0, 0.5, 0.1, 0.2, 0.3], &[2, 3]).unwrap();
    let weights = vec![1.0f32; 3];
    let parts = [
        head_loss(&class, &[0, 1], &weights).unwrap(),
        regression_loss(&pred, &targets, &RegressionOptions::default()).unwrap(),
        binned_loss(&logits, &targets, &options).unwrap(),
    ];
    let each: Vec<f64> = parts
        .iter()
        .map(|p| f64::from(p.as_ref().unwrap().item().unwrap()))
        .collect();
    let mean = f64::from(mean_over_heads(&parts).unwrap().item().unwrap());
    let sum: f64 = each.iter().sum();
    assert!(
        (mean - sum / 3.0).abs() <= 4.0 * UNIT * sum,
        "{mean} {each:?}"
    );
    assert!(mean_over_heads(&[None, None]).is_err());
    assert!(mean_over_heads(&[]).is_err());
    let rows = RegressionOptions {
        reduction: Reduction::None,
        ..RegressionOptions::default()
    };
    let unreduced = regression_loss(&pred, &targets, &rows).unwrap();
    assert!(mean_over_heads(&[unreduced]).is_err());
}

/// The expectation a binned head predicts is the softmax's mean of the bins' values, here
/// against f64 on the host, and takes logits of any rank.
#[test]
fn the_expectation_is_the_softmax_mean_of_the_values() {
    let bins = Bins::explicit(vec![-2.0, -1.0, 0.5, 3.0]);
    let z = [[0.3f32, -1.2, 2.0], [5.0, 5.0, -3.0]];
    let flat: Vec<f32> = z.iter().flatten().copied().collect();
    let logits = Tensor::from_f32(&flat, &[1, 2, 3]).unwrap();
    let got = expectation(&logits, &bins).unwrap();
    assert_eq!(got.shape(), [1, 2]);
    let got = got.to_f32().unwrap();
    for (row, &g) in z.iter().zip(&got) {
        let top = row
            .iter()
            .fold(f64::NEG_INFINITY, |m, &x| m.max(f64::from(x)));
        let w: Vec<f64> = row.iter().map(|&x| (f64::from(x) - top).exp()).collect();
        let total: f64 = w.iter().sum();
        let want: f64 = w
            .iter()
            .zip(bins.values())
            .map(|(w, v)| w / total * v)
            .sum();
        // A few roundings of the values' scale, 3: the log-softmax's, `exp`'s and the sum's.
        assert!(
            (f64::from(g) - want).abs() <= 32.0 * UNIT * 3.0,
            "{g} against {want}"
        );
    }
    let lower = bins.clone().with_value(BinValue::LowerEdge);
    assert_ne!(expectation(&logits, &lower).unwrap().to_f32().unwrap(), got);
    let wrong = Tensor::from_f32(&[0.0; 4], &[1, 4]).unwrap();
    assert!(expectation(&wrong, &bins).is_err());
    assert!(expectation(&logits, &Bins::explicit(vec![0.0, 1.0, 1.0, 2.0])).is_err());
}

/// bf16 predictions and logits are computed in f32: the loss comes back in f32, the gradient in
/// bf16, and the values are those of the f32 inputs the bf16 ones round to.
#[test]
fn low_precision_inputs_are_computed_in_f32() {
    let (pred, logits, targets, options) = small();
    for binned in [false, true] {
        let x = if binned { &logits } else { &pred };
        let low = x.as_dtype(DType::BF16).unwrap();
        let wide = low.as_dtype(DType::F32).unwrap();
        let loss = |p: &Tensor| {
            if binned {
                binned_loss(p, &targets, &options)
            } else {
                regression_loss(p, &targets, &RegressionOptions::default())
            }
        };
        let (outs, grads) = vjp(
            |p| Ok(vec![loss(&p[0])?.unwrap()]),
            &[low],
            &[Some(Tensor::scalar(1.0, DType::F32).unwrap())],
        )
        .unwrap();
        assert_eq!(outs[0].dtype(), DType::F32);
        assert_eq!(grads[0].dtype(), DType::BF16);
        let want = loss(&wide).unwrap().unwrap().item().unwrap();
        assert_eq!(outs[0].item().unwrap(), want);
    }
}

/// Inputs and targets that do not fit, targets that are not finite and options outside the
/// contract are refused, each before anything is computed.
#[test]
fn what_does_not_fit_is_refused() {
    let (pred, logits, targets, options) = small();
    let r = RegressionOptions::default();
    assert!(regression_loss(&pred, &targets, &r).unwrap().is_some());
    let flat = Tensor::from_f32(&[1.0, 2.0], &[2]).unwrap();
    assert!(regression_loss(&flat, &targets, &r).is_err());
    let ints = Tensor::from_i32(&[1, 2, 3, 4], &[2, 2]).unwrap();
    assert!(regression_loss(&ints, &targets, &r).is_err());
    let empty = Tensor::zeros(&[2, 0], DType::F32).unwrap();
    assert!(regression_loss(&empty, &[None::<[f32; 0]>, None], &r).is_err());
    assert!(regression_loss(&pred, &targets[..1], &r).is_err());
    assert!(regression_loss(&pred, &[Some(vec![1.0f32]), None], &r).is_err());
    assert!(regression_loss(&pred, &[Some([f32::NAN, 0.0]), None], &r).is_err());
    assert!(regression_loss(&pred, &[None, Some([0.0, f32::INFINITY])], &r).is_err());
    let huber = RegressionOptions {
        loss: Elementwise::Huber { delta: 0.0 },
        ..r
    };
    assert!(regression_loss(&pred, &targets, &huber).is_err());

    assert!(binned_loss(&logits, &targets, &options).unwrap().is_some());
    assert!(binned_loss(&pred, &targets, &options).is_err());
    let five = BinnedOptions::new(Bins::uniform(-1.0, 0.5, 5));
    assert!(binned_loss(&logits, &targets, &five).is_err());
    let negative = BinnedOptions {
        lambda: -1.0,
        ..options.clone()
    };
    assert!(binned_loss(&logits, &targets, &negative).is_err());
    let unordered = BinnedOptions::new(Bins::explicit(vec![0.0, 2.0, 1.0, 3.0, 4.0]));
    assert!(binned_loss(&logits, &targets, &unordered).is_err());
    assert!(binned_loss(&logits, &[Some([0.0f32, 0.0, 0.0]), None], &options).is_err());
    assert!(binned_loss(&logits, &[Some([f32::NAN, 0.0]), None], &options).is_err());
    assert!(binned_loss(&logits, &targets[..1], &options).is_err());
}
