//! MobileNetV3-Small over dash-mag's tensor against the Burn module, from the same safetensors:
//! on Flex the same logits bit for bit, for weights from a seeded generator and for torchvision's
//! checkpoint, which gives torch's class and the logits tract gives.
//!
//! The torchvision tests are ignored by default; they need what `tests/torchvision.rs` needs, and
//! the `pytorch` feature:
//!   cargo test -p dash-models --features mag,pytorch --test mag -- --include-ignored
//!
//! Both models run on the device the build has: Flex, or with `--features dash-mag/cuda` (or
//! `dash-mag/rocm`) that card, which is also Burn's default device then. On macOS the gateway's
//! model runs on MLX and the Burn module on Flex. Off Flex, the logits are not held to the Burn
//! module's bits: the difference is printed, and held to a bound.

use std::collections::BTreeMap;

use burn::tensor::{Device, Tensor as Burn, TensorData};
use dash_mag::Tensor;
use dash_models::mobilenet_v3::{FEATURES, NECK};
use dash_models::{MobileNetV3Small as BurnModel, mag, weights};
use safetensors::tensor::{Dtype, TensorView};

fn splitmix64(z: u64) -> u64 {
    let z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// `n` values uniform in `[-1, 1)` from `seed`.
fn uniform(seed: u64, n: usize) -> Vec<f32> {
    (0..n as u64)
        .map(|i| (splitmix64(seed.wrapping_mul(1 << 32) ^ i) >> 40) as f32 / (1u64 << 24) as f32)
        .map(|u| 2.0 * u - 1.0)
        .collect()
}

/// Every tensor the model names, with values a trained model's could have: weights scaled to
/// their fan-in, batch norm's scales near 1, its variances from 0.5 to 1.5. The names and shapes
/// are the Burn module's own, as written to safetensors.
fn seeded_weights(heads: &[usize]) -> BTreeMap<String, (Vec<usize>, Vec<f32>)> {
    let template = BurnModel::new(heads, 0.2, &device());
    let names = safetensors::SafeTensors::deserialize(&weights::to_safetensors(&template).unwrap())
        .unwrap()
        .tensors()
        .into_iter()
        .map(|(name, view)| (name, view.shape().to_vec()))
        .collect::<Vec<_>>();
    names
        .into_iter()
        .enumerate()
        .map(|(k, (name, shape))| {
            let n: usize = shape.iter().product();
            let u = uniform(k as u64 + 1, n);
            let values: Vec<f32> = if name.ends_with("running_var") {
                u.iter().map(|v| 1.0 + 0.5 * v).collect()
            } else if name.ends_with("running_mean") || name.ends_with("bias") {
                u.iter().map(|v| 0.2 * v).collect()
            } else if shape.len() == 1 {
                u.iter().map(|v| 1.0 + 0.3 * v).collect()
            } else {
                let fan_in: usize = shape[1..].iter().product();
                let scale = (3.0 / fan_in as f32).sqrt();
                u.iter().map(|v| scale * v).collect()
            };
            (name, (shape, values))
        })
        .collect()
}

fn serialize(tensors: &BTreeMap<String, (Vec<usize>, Vec<f32>)>) -> Vec<u8> {
    let bytes: BTreeMap<&String, Vec<u8>> = tensors
        .iter()
        .map(|(name, (_, v))| (name, v.iter().flat_map(|x| x.to_le_bytes()).collect()))
        .collect();
    let views = tensors.iter().map(|(name, (shape, _))| {
        let view = TensorView::new(Dtype::F32, shape.clone(), &bytes[name]).unwrap();
        (name.clone(), view)
    });
    safetensors::serialize(views, None).unwrap()
}

/// Burn's default device: CUDA, ROCm or Flex, the first the build has, as dash-mag chooses.
fn device() -> Device {
    Device::default()
}

/// Whether both models run on Flex: on macOS the gateway runs on MLX, the Burn module on Flex.
fn on_flex() -> bool {
    !cfg!(target_os = "macos") && device() == Device::flex()
}

fn burn_logits(model: &BurnModel, input: &[f32], shape: [usize; 4]) -> Vec<Vec<f32>> {
    let x = Burn::<4>::from_data(TensorData::new(input.to_vec(), shape), &device());
    model
        .forward(x)
        .into_iter()
        .map(|t| t.into_data().try_to_vec::<f32>().unwrap())
        .collect()
}

fn mag_logits(model: &mag::MobileNetV3Small, input: &[f32], shape: [usize; 4]) -> Vec<Vec<f32>> {
    let x = Tensor::from_f32(input, &shape).unwrap();
    model
        .forward(&x)
        .unwrap()
        .iter()
        .map(|t| t.to_f32().unwrap())
        .collect()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Three heads of different widths, a batch of two at a size that is not 224: the logits of
/// every head are the Burn module's bits.
#[test]
fn seeded_weights_give_the_burn_modules_bits() {
    let heads = [3, 1, 7];
    let bytes = serialize(&seeded_weights(&heads));
    let mut burn = BurnModel::new(&heads, 0.2, &device());
    weights::load_safetensors(&mut burn, bytes.clone()).unwrap();
    let gateway = mag::MobileNetV3Small::from_safetensors(&heads, &bytes).unwrap();
    assert_eq!(gateway.heads.len(), 3);

    let shape = [2, 3, 96, 80];
    let input = uniform(99, shape.iter().product());
    let (want, got) = (
        burn_logits(&burn, &input, shape),
        mag_logits(&gateway, &input, shape),
    );
    for (k, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_eq!(g.len(), 2 * heads[k], "head {k}");
        assert!(g.iter().all(|v| v.is_finite()));
        let d = max_diff(g, w);
        eprintln!(
            "head {k}: max |gateway - Burn module| {d:.2e} on {}",
            dash_mag::describe()
        );
        if on_flex() {
            assert_eq!(bits(g), bits(w), "head {k}: {d:.2e} from the Burn module");
        } else {
            assert!(d <= 1e-4, "head {k}: {d:.2e} from the Burn module");
        }
    }
    // A model whose logits all came out the same would match for nothing.
    let spread = got[2].iter().fold(0f32, |m, v| m.max(v.abs()));
    assert!(spread > 1e-3, "logits {:?}", got[2]);
}

/// The pooled feature is `[N, FEATURES]`, and the neck reads it.
#[test]
fn the_pooled_feature_has_the_necks_width() {
    let bytes = serialize(&seeded_weights(&[2]));
    let model = mag::MobileNetV3Small::from_safetensors(&[2], &bytes).unwrap();
    let x = Tensor::from_f32(&uniform(5, 3 * 64 * 64), &[1, 3, 64, 64]).unwrap();
    assert_eq!(model.features(&x).unwrap().shape(), [1, FEATURES]);
    assert_eq!(model.neck.weight_t.shape(), [FEATURES, NECK]);
    assert!(
        model
            .forward(&Tensor::zeros(&[1, 4, 64, 64], dash_mag::DType::F32).unwrap())
            .is_err()
    );
}

/// Loading is strict: a missing tensor, one the model has no place for and one of another shape
/// are refused, each named; torch's `num_batches_tracked` counters are not taken and not refused.
#[test]
fn loading_is_strict() {
    let heads = [4];
    let all = seeded_weights(&heads);
    let load = |t: &BTreeMap<String, (Vec<usize>, Vec<f32>)>| {
        mag::MobileNetV3Small::from_safetensors(&heads, &serialize(t))
    };
    assert!(load(&all).is_ok());

    let mut missing = all.clone();
    missing.remove("features.4.block.2.fc1.bias");
    let e = load(&missing).unwrap_err().0;
    assert!(e.contains("features.4.block.2.fc1.bias"), "{e}");

    let mut extra = all.clone();
    extra.insert(
        "heads.1.weight".into(),
        (vec![2, NECK], vec![0.0; 2 * NECK]),
    );
    let e = load(&extra).unwrap_err().0;
    assert!(e.contains("heads.1.weight"), "{e}");

    let mut reshaped = all.clone();
    reshaped.insert("heads.0.bias".into(), (vec![5], vec![0.0; 5]));
    let e = load(&reshaped).unwrap_err().0;
    assert!(e.contains("heads.0.bias"), "{e}");

    let mut counters = all.clone();
    counters.insert(
        "features.0.1.num_batches_tracked".into(),
        (vec![], vec![0.0]),
    );
    assert!(load(&counters).is_ok());

    // More heads asked for than the file has.
    let e = mag::MobileNetV3Small::from_safetensors(&[4, 4], &serialize(&all))
        .unwrap_err()
        .0;
    assert!(e.contains("heads.1.weight"), "{e}");
    assert!(mag::MobileNetV3Small::from_safetensors(&heads, b"not a file").is_err());
}

#[cfg(feature = "pytorch")]
mod torchvision {
    use super::*;
    use dash_core::{
        Artifact, ArtifactMeta, BackendKind, DType, HostTensor, Runtime, Tensor as DashTensor,
        TensorSpec, argmax,
    };
    use dash_tract::TractRuntime;
    use std::{env, fs, path::PathBuf};

    const REF_CLASS: usize = 258;
    /// The Sealed figure: the Burn module's logit for class 258, to six places.
    const REF_LOGIT: f32 = 11.728306;
    /// The Sealed figure: every logit of the Burn module within 2.62e-5 of tract's on the
    /// recorded input (2.6226e-5 here, measured 2026-11-25).
    const TRACT_RECORDED: f32 = 2.63e-5;
    /// Through dash-image, 2.24e-5 recorded.
    const TRACT_IMAGE: f32 = 2.25e-5;

    fn fixtures_dir() -> PathBuf {
        env::var("DASH_FIXTURES")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures"))
    }

    fn checkpoint() -> PathBuf {
        env::var("DASH_TORCHVISION_MNV3")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                let home = env::var("HOME").expect("HOME unset; set DASH_TORCHVISION_MNV3");
                PathBuf::from(home)
                    .join(".cache/torch/hub/checkpoints/mobilenet_v3_small-047dcff4.pth")
            })
    }

    /// The Burn module from torchvision's checkpoint, and the gateway's model from the
    /// safetensors the Burn module writes of it.
    fn models() -> (BurnModel, mag::MobileNetV3Small) {
        let mut burn = BurnModel::new(&[1000], 0.2, &device());
        weights::load_pytorch(
            &mut burn,
            checkpoint(),
            None,
            &[
                (r"^classifier\.0\.", "neck.0."),
                (r"^classifier\.3\.", "heads.0."),
            ],
        )
        .expect("checkpoint did not load whole");
        let bytes = weights::to_safetensors(&burn).unwrap();
        let gateway = mag::MobileNetV3Small::from_safetensors(&[1000], &bytes).unwrap();
        (burn, gateway)
    }

    fn tract_logits(input: &[f32]) -> Vec<f32> {
        let art = Artifact {
            backend: BackendKind::Tract,
            bytes: fs::read(fixtures_dir().join("mnv3_legacy.onnx")).expect("onnx fixture missing"),
            meta: ArtifactMeta {
                inputs: vec![TensorSpec::new(DType::F32, &[1, 3, 224, 224])],
                outputs: vec![TensorSpec::new(DType::F32, &[1, 1000])],
                ..Default::default()
            },
        };
        let session = TractRuntime::new().load(&art).unwrap();
        let out = session
            .run(&[DashTensor::Host(HostTensor::from_f32(
                vec![1, 3, 224, 224],
                input,
            ))])
            .unwrap();
        out[0].to_host().unwrap().as_f32().unwrap()
    }

    fn check(input: &[f32], bound: f32, what: &str) -> f32 {
        let (burn, gateway) = models();
        let shape = [1, 3, 224, 224];
        let got = mag_logits(&gateway, input, shape).remove(0);
        let want = burn_logits(&burn, input, shape).remove(0);
        let (class, logit) = argmax(&got).unwrap();
        assert_eq!(class, REF_CLASS, "top-1 must be class 258 (Samoyed)");
        let tract = max_diff(&got, &tract_logits(input));
        eprintln!(
            "{what}: 258 @ {logit:.6}; max |gateway - tract| over 1000 logits {tract:.4e}; \
             max |gateway - Burn module| {:.2e}",
            max_diff(&got, &want)
        );
        if on_flex() {
            assert_eq!(bits(&got), bits(&want), "{what}: the Burn module's bits");
            assert!(tract <= bound, "{what}: {tract:.4e} from tract");
        } else {
            // tests/torchvision.rs's bound, which the Burn module holds on every device.
            assert!(tract < 1e-4, "{what}: {tract:.4e} from tract");
        }
        logit
    }

    /// Every tensor of a safetensors file by name: its dtype, shape and bytes.
    fn tensors(bytes: &[u8]) -> BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)> {
        let file = safetensors::SafeTensors::deserialize(bytes).unwrap();
        file.tensors()
            .into_iter()
            .map(|(n, v)| (n, (v.dtype(), v.shape().to_vec(), v.data().to_vec())))
            .collect()
    }

    /// `dash_models::pytorch` reads torchvision's checkpoint with no model built, and gives the
    /// tensors the Burn module reads from it and writes back, byte for byte: the same names,
    /// shapes and dtype, the batch-norm counters left out.
    #[test]
    #[ignore = "needs torchvision's checkpoint"]
    fn the_checkpoint_reads_the_same_without_the_burn_module() {
        let (burn, _) = models();
        let direct = tensors(
            &dash_models::pytorch::to_safetensors(
                checkpoint(),
                None,
                &[
                    (r"^classifier\.0\.", "neck.0."),
                    (r"^classifier\.3\.", "heads.0."),
                ],
            )
            .unwrap(),
        );
        let through = tensors(&weights::to_safetensors(&burn).unwrap());
        assert_eq!(
            direct.keys().collect::<Vec<_>>(),
            through.keys().collect::<Vec<_>>()
        );
        for (name, want) in &through {
            assert!(direct[name] == *want, "{name} differs");
        }
        eprintln!("{} tensors, the same bytes", direct.len());
    }

    #[test]
    #[ignore = "needs torchvision's checkpoint and the MobileNetV3-Small fixtures"]
    fn imagenet_weights_give_torchs_answer() {
        let raw =
            fs::read(fixtures_dir().join("input_1x3x224x224.f32")).expect("input fixture missing");
        let input: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let logit = check(&input, TRACT_RECORDED, "recorded input");
        if on_flex() {
            assert_eq!(format!("{logit:.6}"), format!("{REF_LOGIT:.6}"));
        }
    }

    #[test]
    #[ignore = "needs torchvision's checkpoint and the MobileNetV3-Small fixtures"]
    fn image_through_dash_image_gives_tracts_answer() {
        let jpeg = fs::read(fixtures_dir().join("dog.jpg")).expect("dog.jpg missing");
        let input = dash_image::image_input(
            &jpeg,
            224,
            224,
            dash_image::IMAGENET_MEAN,
            dash_image::IMAGENET_STD,
        )
        .unwrap();
        check(&input, TRACT_IMAGE, "dash-image input");
    }
}
