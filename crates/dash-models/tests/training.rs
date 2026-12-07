//! MobileNetV3-Small over dash-mag's tensor, for training: drawn from a seed, its parameters
//! listed and replaced, batch norm on the batch's statistics, dropout from a given mask, written
//! back to safetensors that it reads again.
//!
//! `a_seed_gives_the_same_initial_weights_and_masks_on_every_side` holds the bits a seed gives to
//! a fingerprint recorded on Flex; run on another side (`--features dash-mag/cuda`, or on macOS
//! with MLX), it holds them to the same one.

use std::collections::BTreeMap;

use dash_mag::dropout::dropout;
use dash_mag::norm::Running;
use dash_mag::random::Rng;
use dash_mag::{DType, Tensor};
use dash_models::MobileNetV3Small;
use dash_models::mobilenet_v3::{Feature, NECK};

/// Every tensor of a safetensors file by name: its shape and values.
fn tensors(bytes: &[u8]) -> BTreeMap<String, (Vec<usize>, Vec<f32>)> {
    safetensors::SafeTensors::deserialize(bytes)
        .unwrap()
        .tensors()
        .into_iter()
        .map(|(name, view)| {
            let values = view
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            (name, (view.shape().to_vec(), values))
        })
        .collect()
}

/// FNV-1a over each name and its values' bits, in the order given.
fn fingerprint<'a>(named: impl IntoIterator<Item = (&'a str, &'a [f32])>) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut eat = |bytes: &[u8]| {
        for &b in bytes {
            h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for (name, values) in named {
        eat(name.as_bytes());
        for v in values {
            eat(&v.to_bits().to_le_bytes());
        }
    }
    h
}

/// The file a drawn model writes holds every tensor torch's MobileNetV3-Small has, by its name
/// and shape (torchvision's, with `neck.0` and `heads.N` for `classifier.0` and `classifier.3`,
/// less the counters), and reads back as the same model.
#[test]
fn a_drawn_model_writes_what_it_reads() {
    let heads = [3, 2];
    let model = MobileNetV3Small::init(&heads, &mut Rng::new(5)).unwrap();
    let bytes = model.to_safetensors().unwrap();
    let ours = tensors(&bytes);
    // The 210 tensors torchvision's checkpoint gives with one head (`pytorch`'s test), and the
    // second head's two.
    assert_eq!(ours.len(), 210 + 2, "{:?}", ours.keys());
    assert_eq!(ours["features.0.0.weight"].0, [16, 3, 3, 3]);
    assert_eq!(ours["features.1.block.1.fc1.weight"].0, [8, 16, 1, 1]);
    assert_eq!(ours["features.12.1.running_var"].0, [576]);
    assert_eq!(ours["neck.0.weight"].0, [NECK, 576]);
    assert_eq!(ours["heads.1.weight"].0, [2, NECK]);
    let again = MobileNetV3Small::from_safetensors(&heads, &bytes).unwrap();
    for ((n, a), (m, b)) in model.parameters().iter().zip(again.parameters()) {
        assert_eq!(n, &m);
        assert_eq!(a.shape(), b.shape(), "{n}");
        assert!(a.to_f32().unwrap() == b.to_f32().unwrap(), "{n}");
    }
    for (a, b) in model.running().iter().zip(again.running()) {
        assert!(a.mean.to_f32().unwrap() == b.mean.to_f32().unwrap());
        assert!(a.var.to_f32().unwrap() == b.var.to_f32().unwrap());
    }
}

/// Each tensor is drawn as the layers' initialisers draw it: batch norm's scales and variances 1,
/// its shifts and means 0, the rest uniform within `1/sqrt(fan_in)`, which a few thousand draws
/// come near.
#[test]
fn a_drawn_model_has_the_initialisers_distributions() {
    let heads = [3, 2];
    let ours = tensors(
        &MobileNetV3Small::init(&heads, &mut Rng::new(6))
            .unwrap()
            .to_safetensors()
            .unwrap(),
    );
    let mut uniform = 0;
    for (name, (_, values)) in &ours {
        // Batch norm's tensors are those beside a running mean.
        let (layer, last) = name.rsplit_once('.').unwrap();
        let constant = match last {
            _ if !ours.contains_key(&format!("{layer}.running_mean")) => None,
            "weight" | "running_var" => Some(1.0),
            _ => Some(0.0),
        };
        if let Some(c) = constant {
            assert!(values.iter().all(|&v| v == c), "{name}");
            continue;
        }
        // A weight's fan-in is all but its first axis in torch's layout; a bias has its layer's,
        // which is its weight's.
        let weight = name.replace(".bias", ".weight");
        let wshape = &ours[&weight].0;
        let fan_in: usize = wshape[1..].iter().product();
        let bound = 1.0 / (fan_in as f32).sqrt();
        let top = |v: &[f32]| v.iter().fold(0f32, |m, x| m.max(x.abs()));
        assert!(top(values) <= bound, "{name}: {} past {bound}", top(values));
        if values.len() >= 1000 {
            uniform += 1;
            assert!(top(values) > 0.99 * bound, "{name}");
            let mean = values.iter().map(|&v| f64::from(v)).sum::<f64>() / values.len() as f64;
            // The mean of n uniforms on [-b, b] has a standard deviation of b / sqrt(3 n).
            let sd = f64::from(bound) / (3.0 * values.len() as f64).sqrt();
            assert!(mean.abs() < 5.0 * sd, "{name}: mean {mean}");
        }
    }
    assert!(uniform > 20, "{uniform}");
}

/// The fingerprint of every initial tensor and of two dropout masks drawn after them, from seed
/// 42: recorded on Flex, and the same on every side, since each value is drawn and rounded on the
/// host and the device only holds it (and multiplies the mask by 1 and by 1/(1 - p), exactly).
#[test]
fn a_seed_gives_the_same_initial_weights_and_masks_on_every_side() {
    let mut rng = Rng::new(42);
    let model = MobileNetV3Small::init(&[3, 2], &mut rng).unwrap();
    let mut named: Vec<(String, Vec<f32>)> = model
        .parameters()
        .into_iter()
        .map(|(n, t)| (n, t.to_f32().unwrap()))
        .collect();
    for (k, r) in model.running().iter().enumerate() {
        named.push((format!("running.{k}.mean"), r.mean.to_f32().unwrap()));
        named.push((format!("running.{k}.var"), r.var.to_f32().unwrap()));
    }
    let weights = fingerprint(named.iter().map(|(n, v)| (n.as_str(), v.as_slice())));

    let ones = Tensor::ones(&[4, NECK], DType::F32).unwrap();
    let masks: Vec<(String, Vec<f32>)> = (0..2)
        .map(|k| {
            let keep = rng.bernoulli_keep(&[4, NECK], 0.2).unwrap();
            let applied = dropout(&ones, &keep, 0.2).unwrap().to_f32().unwrap();
            assert!(applied.iter().all(|&v| v == 0.0 || v == 1.25));
            (format!("mask.{k}"), applied)
        })
        .collect();
    let masks = fingerprint(masks.iter().map(|(n, v)| (n.as_str(), v.as_slice())));

    println!(
        "weights {weights:#018x}  masks {masks:#018x}  on {}",
        dash_mag::describe()
    );
    assert_eq!(
        (weights, masks),
        (0xe35e_0421_cb41_775d, 0xadaf_9893_8c6b_a8e3)
    );
}

/// In training batch norm runs on the batch's statistics, the running ones move by torch's rule
/// with a momentum of 0.01 and come back beside the logits, and the model keeps its own.
#[test]
fn training_moves_the_running_statistics_and_leaves_the_model_as_it_was() {
    let heads = [3, 2];
    let mut model = MobileNetV3Small::init(&heads, &mut Rng::new(8)).unwrap();
    let x = Rng::new(9)
        .uniform_tensor(&[2, 3, 64, 48], -1.0, 1.0)
        .unwrap();
    let before = model.forward(&x).unwrap();
    let out = model.forward_train(&x, None).unwrap();
    let running = model.running();
    assert_eq!(out.running.len(), running.len());
    assert_eq!(running.len(), 34);
    // The stem's batch norm: its input is the stem's convolution, whose batch statistics are
    // recomputed here, to hold the new running ones to `0.99 old + 0.01 batch`.
    let Feature::Conv(stem) = &model.features[0] else {
        panic!("the stem is a convolution")
    };
    let y = dash_mag::ops::conv2d(&x, &stem.weight, None, stem.options).unwrap();
    let [n, c, h, w] = y.shape()[..] else {
        panic!()
    };
    let y = y.to_f32().unwrap();
    let m = (n * h * w) as f64;
    for ch in 0..c {
        let v: Vec<f64> = (0..n)
            .flat_map(|i| {
                let start = (i * c + ch) * h * w;
                y[start..start + h * w].iter().map(|&v| f64::from(v))
            })
            .collect();
        let mean = v.iter().sum::<f64>() / m;
        let var = v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (m - 1.0);
        let got_mean = f64::from(out.running[0].mean.to_f32().unwrap()[ch]);
        let got_var = f64::from(out.running[0].var.to_f32().unwrap()[ch]);
        assert!((got_mean - 0.01 * mean).abs() < 1e-6, "{got_mean} {mean}");
        assert!(
            (got_var - (0.99 + 0.01 * var)).abs() < 1e-6,
            "{got_var} {var}"
        );
    }
    let after = model.forward(&x).unwrap();
    for (a, b) in before.iter().zip(&after) {
        assert!(a.to_f32().unwrap() == b.to_f32().unwrap());
    }
    // Put back, they are what eval mode normalises by.
    model.set_running(&out.running).unwrap();
    let moved = model.running();
    assert!(moved[0].mean.to_f32().unwrap() == out.running[0].mean.to_f32().unwrap());
    let changed = model.forward(&x).unwrap();
    assert!(changed[0].to_f32().unwrap() != before[0].to_f32().unwrap());
}

/// A mask of zeros leaves each head its bias; a mask of ones at `p = 0` is no dropout at all, and
/// at `p = 1/2` doubles what the neck gives after its activation.
#[test]
fn dropout_acts_after_the_neck_only_in_training() {
    let heads = [3, 2];
    let model = MobileNetV3Small::init(&heads, &mut Rng::new(10)).unwrap();
    let x = Rng::new(11)
        .uniform_tensor(&[2, 3, 32, 32], -1.0, 1.0)
        .unwrap();
    let zeros = Tensor::zeros(&[2, NECK], DType::F32).unwrap();
    let out = model.forward_train(&x, Some((&zeros, 0.5))).unwrap();
    for (logits, head) in out.logits.iter().zip(&model.heads) {
        let bias = head.bias.to_f32().unwrap();
        let got = logits.to_f32().unwrap();
        assert!(got.chunks(bias.len()).all(|row| row == bias.as_slice()));
    }
    let ones = Tensor::ones(&[2, NECK], DType::F32).unwrap();
    let kept = model.forward_train(&x, Some((&ones, 0.0))).unwrap();
    let none = model.forward_train(&x, None).unwrap();
    for (a, b) in kept.logits.iter().zip(&none.logits) {
        assert!(a.to_f32().unwrap() == b.to_f32().unwrap());
    }
    // Every element kept at p = 1/2 doubles the activated neck, and so each head's `z W` (exactly,
    // a doubling): the logits are `2 (z W + b) - b`, to the rounding of the two sums. Doubling the
    // neck before its activation would not double what the activation gives.
    let doubled = model.forward_train(&x, Some((&ones, 0.5))).unwrap();
    for ((a, b), head) in doubled.logits.iter().zip(&none.logits).zip(&model.heads) {
        let bias = head.bias.to_f32().unwrap();
        let (a, b) = (a.to_f32().unwrap(), b.to_f32().unwrap());
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            let want = 2.0 * y - bias[i % bias.len()];
            assert!(
                (x - want).abs() <= 1e-5 * (1.0 + want.abs()),
                "{x} against {want}"
            );
        }
    }
}

/// The parameters come back in the order they are listed, and only as many as there are, of
/// their shapes; so do the running statistics.
#[test]
fn parameters_are_replaced_in_order_and_checked() {
    let model = MobileNetV3Small::init(&[3], &mut Rng::new(12)).unwrap();
    let params = model.parameters();
    let names: Vec<&str> = params.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        names[..3],
        [
            "features.0.0.weight",
            "features.0.1.weight",
            "features.0.1.bias"
        ]
    );
    assert_eq!(
        names[names.len() - 4..],
        [
            "neck.0.weight",
            "neck.0.bias",
            "heads.0.weight",
            "heads.0.bias"
        ]
    );
    assert_eq!(params[params.len() - 2].1.shape(), [NECK, 3]);
    let doubled: Vec<Tensor> = params
        .iter()
        .map(|(_, t)| t.mul_scalar(2.0).unwrap())
        .collect();
    let replaced = model.with_parameters(&doubled).unwrap();
    for ((_, a), (_, b)) in params.iter().zip(replaced.parameters()) {
        let (a, b) = (a.to_f32().unwrap(), b.to_f32().unwrap());
        assert!(a.iter().zip(&b).all(|(x, y)| 2.0 * x == *y));
    }
    assert!(model.with_parameters(&doubled[1..]).is_err());
    let mut more = doubled.clone();
    more.push(doubled[0].clone());
    assert!(model.with_parameters(&more).is_err());
    let mut wrong = doubled.clone();
    wrong.swap(0, 1);
    assert!(model.with_parameters(&wrong).is_err());

    let mut model = model;
    let running = model.running();
    assert!(model.set_running(&running[1..]).is_err());
    let mut swapped = running.clone();
    swapped.swap(0, running.len() - 1);
    assert!(model.set_running(&swapped).is_err());
    let unchanged: Vec<Running> = model.running();
    assert!(unchanged[0].mean.to_f32().unwrap() == running[0].mean.to_f32().unwrap());
    model.set_running(&running).unwrap();
}
