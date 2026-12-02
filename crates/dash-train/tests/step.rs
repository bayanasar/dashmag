//! One training step of the gateway's MobileNetV3-Small against the Burn module's, the step this
//! crate's loop took before it moved onto the gateway: the same weights, batch, targets with some
//! masked, and dropout mask; the loss, and the gradient of every parameter.
//!
//! The Burn module's step is its forward pass on an autodiff device, batch norm on the batch's
//! statistics, with its dropout's arithmetic applied to the given mask (its `Dropout` draws its
//! own, so the test runs the module's layers and multiplies by the mask as `Dropout` does), this
//! crate's Burn-tensor loss, and Burn's backward pass. The gateway's is `forward_train`,
//! `dash_mag::loss` and `dash_mag::vjp`.
//!
//! Both run on the device the build has: Flex, or with `--features cuda` (or `rocm`) that card,
//! for both. On macOS the gateway runs on MLX and the Burn module on Flex.

use std::collections::BTreeMap;

use burn::tensor::activation::hard_swish;
use burn::tensor::module::adaptive_avg_pool2d;
use burn::tensor::{Device, Gradients, Tensor as Burn, TensorData};
use dash_mag::loss::IGNORE;
use dash_mag::random::Rng;
use dash_mag::{DType, Tensor, vjp};
use dash_models::mobilenet_v3::{Feature, Layer, NECK};
use dash_models::{MobileNetV3Small as BurnModel, mag, weights};

const HEADS: [usize; 2] = [3, 2];
const P: f64 = 0.2;

/// Burn's default device: CUDA, ROCm or Flex, the first the build has, as dash-mag chooses.
fn device() -> Device {
    Device::default()
}

fn on_flex() -> bool {
    !cfg!(target_os = "macos") && device() == Device::flex()
}

/// Weights from the gateway's initialiser, with batch norm's scales and every bias moved off 1 and
/// 0, so that each takes part: the file both models read.
fn weights_file(seed: u64) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let model = mag::MobileNetV3Small::init(&HEADS, &mut rng).unwrap();
    let values: Vec<Tensor> = model
        .parameters()
        .into_iter()
        .map(|(name, t)| match (t.rank(), name.ends_with("weight")) {
            (1, true) => rng.uniform_tensor(&t.shape(), 0.7, 1.3).unwrap(),
            (1, false) => rng.uniform_tensor(&t.shape(), -0.2, 0.2).unwrap(),
            _ => t,
        })
        .collect();
    model
        .with_parameters(&values)
        .unwrap()
        .to_safetensors()
        .unwrap()
}

/// The batch, the targets (some masked) with their class weights, and the dropout mask.
struct Batch {
    shape: [usize; 4],
    input: Vec<f32>,
    targets: Vec<Vec<i64>>,
    class_weights: Vec<Vec<f32>>,
    keep: Vec<f32>,
}

/// A batch of `shape` from `seed`: the first head's target masked on every fourth frame, the
/// second's on every third.
fn batch(seed: u64, shape: [usize; 4]) -> Batch {
    let mut rng = Rng::new(seed);
    let input = rng
        .uniform_tensor(&shape, -2.0, 2.0)
        .unwrap()
        .to_f32()
        .unwrap();
    let keep = rng
        .bernoulli_keep(&[shape[0], NECK], P)
        .unwrap()
        .to_f32()
        .unwrap();
    let n = shape[0] as i64;
    Batch {
        shape,
        input,
        targets: vec![
            (0..n)
                .map(|i| if i % 4 == 1 { IGNORE } else { i % 3 })
                .collect(),
            (0..n)
                .map(|i| if i % 3 == 2 { IGNORE } else { (i + 1) % 2 })
                .collect(),
        ],
        class_weights: vec![vec![0.6, 1.1, 1.3], vec![0.8, 1.2]],
        keep,
    }
}

/// The Burn module's step: the loss, and each parameter's gradient by torch's name (linear weights
/// `[in, out]`, as both hold them).
fn burn_step(bytes: &[u8], b: &Batch) -> (f32, BTreeMap<String, Vec<f32>>) {
    let device = device().autodiff();
    let mut model = BurnModel::new(&HEADS, P, &device);
    weights::load_safetensors(&mut model, bytes.to_vec()).unwrap();
    let mut x = Burn::<4>::from_data(TensorData::new(b.input.clone(), b.shape), &device);
    for feature in &model.features {
        x = match feature {
            Feature::Conv(m) => m.2.forward(m.1.forward(m.0.forward(x))),
            Feature::Block(m) => m.forward(x),
        };
    }
    let z: Burn<2> = adaptive_avg_pool2d(x, [1, 1]).flatten(1, 3);
    let z = hard_swish(model.neck[0].forward(z));
    // Burn's `Dropout::forward`, with this mask for the one it would draw.
    let keep = Burn::<2>::from_data(TensorData::new(b.keep.clone(), [b.shape[0], NECK]), &device);
    let z = z * keep;
    let z = z * (1.0 / (1.0 - P));
    let logits: Vec<Burn<2>> = model.heads.iter().map(|h| h.forward(z.clone())).collect();
    let loss = dash_train::loss::loss(logits, &b.targets, &b.class_weights);
    let value = loss.clone().into_data().try_to_vec::<f32>().unwrap()[0];
    let grads = loss.backward();
    let mut out = BTreeMap::new();
    let mut put = |name: String, t: Option<Vec<f32>>| {
        out.insert(name, t.expect("every parameter has a gradient"));
    };
    let g4 = |t: &Burn<4>, grads: &Gradients| {
        t.grad(grads)
            .map(|g| g.into_data().try_to_vec::<f32>().unwrap())
    };
    let g2 = |t: &Burn<2>, grads: &Gradients| {
        t.grad(grads)
            .map(|g| g.into_data().try_to_vec::<f32>().unwrap())
    };
    let g1 = |t: &Burn<1>, grads: &Gradients| {
        t.grad(grads)
            .map(|g| g.into_data().try_to_vec::<f32>().unwrap())
    };
    let mut conv_bn = |path: &str, m: &dash_models::mobilenet_v3::ConvBnAct| {
        put(format!("{path}.0.weight"), g4(&m.0.weight.val(), &grads));
        put(format!("{path}.1.weight"), g1(&m.1.gamma.val(), &grads));
        put(format!("{path}.1.bias"), g1(&m.1.beta.val(), &grads));
    };
    let mut se = Vec::new();
    for (i, feature) in model.features.iter().enumerate() {
        match feature {
            Feature::Conv(m) => conv_bn(&format!("features.{i}"), m),
            Feature::Block(block) => {
                for (j, layer) in block.block.iter().enumerate() {
                    let at = format!("features.{i}.block.{j}");
                    match layer {
                        Layer::Conv(m) => conv_bn(&at, m),
                        Layer::Se(m) => {
                            for (name, conv) in [("fc1", &m.fc1), ("fc2", &m.fc2)] {
                                se.push((
                                    format!("{at}.{name}.weight"),
                                    g4(&conv.weight.val(), &grads),
                                ));
                                let bias = conv.bias.as_ref().expect("a squeeze layer's bias");
                                se.push((format!("{at}.{name}.bias"), g1(&bias.val(), &grads)));
                            }
                        }
                    }
                }
            }
        }
    }
    for (name, g) in se {
        put(name, g);
    }
    let linears = std::iter::once(("neck.0".to_string(), &model.neck[0])).chain(
        model
            .heads
            .iter()
            .enumerate()
            .map(|(k, h)| (format!("heads.{k}"), h)),
    );
    for (path, linear) in linears {
        put(format!("{path}.weight"), g2(&linear.weight.val(), &grads));
        let bias = linear.bias.as_ref().expect("a linear layer's bias");
        put(format!("{path}.bias"), g1(&bias.val(), &grads));
    }
    (value, out)
}

/// The gateway's step: the loss, and each parameter's gradient by name.
fn gateway_step(bytes: &[u8], b: &Batch) -> (f32, BTreeMap<String, Vec<f32>>) {
    let model = mag::MobileNetV3Small::from_safetensors(&HEADS, bytes).unwrap();
    let (names, values): (Vec<String>, Vec<Tensor>) = model.parameters().into_iter().unzip();
    let x = Tensor::from_f32(&b.input, &b.shape).unwrap();
    let keep = Tensor::from_f32(&b.keep, &[b.shape[0], NECK]).unwrap();
    let one = Tensor::scalar(1.0, DType::F32).unwrap();
    let (outs, grads) = vjp(
        |p| {
            let out = model
                .with_parameters(p)?
                .forward_train(&x, Some((&keep, P)))?;
            Ok(vec![dash_mag::loss::loss(
                &out.logits,
                &b.targets,
                &b.class_weights,
            )?])
        },
        &values,
        &[Some(one)],
    )
    .unwrap();
    let grads = names
        .into_iter()
        .zip(grads)
        .map(|(n, g)| (n, g.to_f32().unwrap()))
        .collect();
    (outs[0].item().unwrap(), grads)
}

/// The largest difference over a tensor, in units of one f32 rounding at `scale`:
/// `max |a - b| / (scale · 2^-24)`.
fn roundings(a: &[f32], b: &[f32], scale: f64) -> f64 {
    assert_eq!(a.len(), b.len());
    let worst = a
        .iter()
        .zip(b)
        .fold(0f64, |m, (x, y)| m.max(f64::from((x - y).abs())));
    if worst == 0.0 {
        0.0
    } else {
        worst / (scale * f64::from(f32::EPSILON) / 2.0)
    }
}

fn top(v: &[f32]) -> f64 {
    v.iter().fold(0f64, |m, x| m.max(f64::from(x.abs())))
}

/// What one case gives: whether the loss is the Burn module's bits, how many gradients are, the
/// widest difference among the heads' and the neck's, and the widest of all in roundings, with its
/// tensor.
struct Compared {
    /// The loss's difference in roundings of the Burn module's loss.
    loss: f64,
    same: Vec<String>,
    /// The widest difference among the gradients the backward pass reaches before any batch norm.
    before_norm: f64,
    worst: (f64, String),
}

/// The heads' and the neck's parameters, which the backward pass reaches before any batch norm.
fn before_norm(name: &str) -> bool {
    name.starts_with("heads.") || name.starts_with("neck.")
}

/// One step both ways from weights `seed`, on a batch of `shape` from `seed + 1`.
///
/// Each gradient is measured at its own largest value, but for a shift of batch norm in the
/// features: those are measured at their batch norm's largest gradient, scale or shift. The shift
/// of each block's last batch norm has a gradient of 0 in exact arithmetic, since a batch norm in
/// training follows it through a convolution (and a residual sum), and a constant added before a
/// batch norm in training leaves its output as it was; what each side computes for it is rounding
/// left over from that cancellation, about 1e-9 where the scale beside it is about 1e-2.
fn compare(seed: u64, shape: [usize; 4]) -> Compared {
    let bytes = weights_file(seed);
    let b = batch(seed + 1, shape);
    let (burn_loss, burn) = burn_step(&bytes, &b);
    let (loss, ours) = gateway_step(&bytes, &b);
    assert_eq!(
        burn.keys().collect::<Vec<_>>(),
        ours.keys().collect::<Vec<_>>()
    );
    let scale = |name: &str| -> f64 {
        let norm = name
            .strip_suffix(".1.bias")
            .or_else(|| name.strip_suffix(".1.weight"))
            .filter(|layer| {
                name.starts_with("features.") && burn.contains_key(&format!("{layer}.0.weight"))
            });
        match norm {
            Some(layer) => {
                top(&burn[&format!("{layer}.1.weight")]).max(top(&burn[&format!("{layer}.1.bias")]))
            }
            None => top(&burn[name]),
        }
    };
    let mut same = Vec::new();
    let mut before = 0f64;
    let mut worst = (0f64, String::new());
    for (name, g) in &ours {
        let r = roundings(g, &burn[name], scale(name));
        if r == 0.0 {
            same.push(name.clone());
        }
        if before_norm(name) {
            before = before.max(r);
        }
        if r > worst.0 {
            worst = (r, name.clone());
        }
    }
    println!(
        "{shape:?}, seed {seed}: loss {loss:e}, Burn module's {burn_loss:e} ({:e} apart); {} of {} \
         gradients bit for bit; the heads' and the neck's within {before:.3} roundings; the widest \
         {:.1} roundings, {}",
        loss - burn_loss,
        same.len(),
        ours.len(),
        worst.0,
        worst.1
    );
    Compared {
        loss: roundings(&[loss], &[burn_loss], f64::from(burn_loss.abs())),
        same,
        before_norm: before,
        worst,
    }
}

/// The widest differences measured on Flex over [`CASES`], in roundings at each value's scale. They
/// depend on the CPU, not on the thread count or on Rust 1.97.0 against 1.97.1:
///
/// | CPU | loss | heads and neck | every gradient |
/// |---|---|---|---|
/// | AMD Ryzen 9 9900X, AVX-512 (2026-11-26; 1, 2 and 20 threads) | 2.194 | 0 | 77.659 |
/// | Intel Xeon at 2.30 GHz, AVX-512 (2026-12-02, a review; 1 and 2 threads) | 2.194 | 0 | 87.878 |
/// | Intel Core i3-10105F, AVX2 (2026-12-02; 2 and 8 threads) | 1.057 | 1.886 | 57.522 |
///
/// The widest gradient is `features.1.block.1.fc1.bias` in the second case on the first two and
/// `features.0.1.weight` in the first on the third. Each bound is the widest figure rounded up at
/// its last printed digit. Which of the CPUs' differences moves the sums is not isolated.
const FLEX_LOSS: f64 = 2.2;
const FLEX_BEFORE_NORM: f64 = 1.9;
const FLEX_GRADIENTS: f64 = 87.9;

/// Weights from `seed`, a batch from `seed + 1`, of these shapes.
const CASES: [(u64, [usize; 4]); 3] = [
    (21, [4, 3, 96, 80]),
    (31, [8, 3, 64, 64]),
    (41, [2, 3, 128, 96]),
];

/// The step is the Burn module's, or within the bounds measured on Flex, each with its mechanism.
///
/// - The gradients of the heads and the neck, which the backward pass reaches before any batch
///   norm, are its bits on Flex in every case on the two AVX-512 CPUs measured, and within
///   [`FLEX_BEFORE_NORM`] on the AVX2 one, where in the first case three of the six are not, for a
///   reason not isolated. No gradient after the first batch norm is its bits: they differ from
///   the first batch norm the backward pass meets on, whose backward here is the composition of
///   its forward operations' backward passes, and Burn's is its closed form; within
///   [`FLEX_GRADIENTS`].
/// - The loss differs in some cases by a rounding or two, [`FLEX_LOSS`] at most, where the logits
///   and so the gradients are the same: `dash_mag::loss` takes the log-softmax as
///   `x - logsumexp(x)` and Burn's `log_softmax` as `(x - max) - log(sum(exp(x - max)))`, which
///   rounds some elements differently (`the_loss_differs_by_the_order_of_the_log_softmax`).
///
/// On another side the differences are printed and held to nothing yet.
#[test]
fn one_step_gives_the_burn_modules_loss_and_gradients() {
    let (mut loss, mut widest) = (0f64, (0f64, String::new()));
    for (seed, shape) in CASES {
        let c = compare(seed, shape);
        if on_flex() {
            assert!(
                c.same.iter().all(|name| before_norm(name)),
                "{shape:?}: a gradient after the first batch norm is bits: {:?}",
                c.same
            );
            assert!(
                c.before_norm <= FLEX_BEFORE_NORM,
                "{shape:?}: the heads' and the neck's gradients {} roundings apart, past {FLEX_BEFORE_NORM}",
                c.before_norm
            );
        }
        loss = loss.max(c.loss);
        if c.worst.0 > widest.0 {
            widest = c.worst;
        }
    }
    println!(
        "widest over every case: the loss {loss:.3} roundings, the gradients {:.3}, {}",
        widest.0, widest.1
    );
    if on_flex() {
        assert!(loss <= FLEX_LOSS, "the loss {loss} past {FLEX_LOSS}");
        assert!(
            widest.0 <= FLEX_GRADIENTS,
            "{widest:?} past {FLEX_GRADIENTS}"
        );
    }
}

/// From the same logits, `dash_mag::loss::head_loss` and this crate's Burn-tensor `head_loss` give
/// log-probabilities that differ in the last bit on some elements, and so losses a rounding or two
/// apart; the gateway's operations in the order of Burn's `log_softmax` give the Burn loss's bits.
/// On Flex, where both run the same kernels.
#[test]
fn the_loss_differs_by_the_order_of_the_log_softmax() {
    if !on_flex() {
        return;
    }
    let (seed, shape) = CASES[1];
    let bytes = weights_file(seed);
    let b = batch(seed + 1, shape);
    let model = mag::MobileNetV3Small::from_safetensors(&HEADS, &bytes).unwrap();
    let x = Tensor::from_f32(&b.input, &b.shape).unwrap();
    let keep = Tensor::from_f32(&b.keep, &[b.shape[0], NECK]).unwrap();
    let out = model.forward_train(&x, Some((&keep, P))).unwrap();
    let mut differing = 0;
    for (h, l) in out.logits.iter().enumerate() {
        let (t, w) = (&b.targets[h], &b.class_weights[h]);
        let [n, c] = l.shape()[..] else { panic!() };
        let burn_logits =
            Burn::<2>::from_data(TensorData::new(l.to_f32().unwrap(), [n, c]), &device());
        let theirs = dash_train::loss::head_loss(burn_logits.clone(), t, w)
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];
        let ours = dash_mag::loss::head_loss(l, t, w)
            .unwrap()
            .unwrap()
            .item()
            .unwrap();

        let log_probs = l.sub(&l.logsumexp_axis(-1, true).unwrap()).unwrap();
        let shifted = l.sub(&l.max_axis(-1, true).unwrap()).unwrap();
        let burns_order = shifted
            .sub(
                &shifted
                    .exp()
                    .unwrap()
                    .sum_axis(-1, true)
                    .unwrap()
                    .log()
                    .unwrap(),
            )
            .unwrap();
        let burns = burn::tensor::activation::log_softmax(burn_logits, 1)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&burns_order.to_f32().unwrap()),
            bits(&burns),
            "head {h}"
        );
        let ours_elements = log_probs.to_f32().unwrap();
        differing += ours_elements
            .iter()
            .zip(&burns)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();

        // `head_loss`'s own arithmetic on the log-probabilities in Burn's order.
        let picked: Vec<(usize, f32)> = (0..n)
            .filter(|&i| t[i] != IGNORE)
            .map(|i| (i * c + t[i] as usize, w[t[i] as usize]))
            .collect();
        let index: Vec<i32> = picked.iter().map(|&(k, _)| k as i32).collect();
        let weight: Vec<f32> = picked.iter().map(|&(_, w)| w).collect();
        let total: f32 = weight.iter().sum();
        let in_burns_order = burns_order
            .reshape(&[-1])
            .unwrap()
            .take(&Tensor::from_i32(&index, &[index.len()]).unwrap(), 0)
            .unwrap()
            .mul(&Tensor::from_f32(&weight, &[weight.len()]).unwrap())
            .unwrap()
            .sum()
            .unwrap()
            .neg()
            .unwrap()
            .div(&Tensor::scalar(f64::from(total), DType::F32).unwrap())
            .unwrap()
            .item()
            .unwrap();
        assert_eq!(in_burns_order.to_bits(), theirs.to_bits(), "head {h}");
        println!("head {h}: the gateway's loss {ours:e}, the Burn module's {theirs:e}");
    }
    assert!(differing > 0, "the case shows the difference");
}
