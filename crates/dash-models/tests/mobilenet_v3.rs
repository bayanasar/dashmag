//! MobileNetV3-Small over dash-mag's tensor: from seeded weights on Flex the logits of the Burn
//! module it replaced, held to 1e-6 and, on a CPU with AVX-512, to a fingerprint of their bits
//! recorded while that module was there to compare with; loading is strict; and torchvision's
//! checkpoint, read with no model built, gives torch's class and the logits tract gives.
//!
//! The torchvision tests are ignored by default; they need torchvision's published checkpoint,
//! which no Python is needed to fetch —
//!   curl -LO https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth
//! — at `DASH_TORCHVISION_MNV3` (default: torch hub's cache, `~/.cache/torch/hub/checkpoints/`),
//! the fixtures from `tools/export_mobilenet.py` (overridable via `DASH_FIXTURES`), and the
//! `pytorch` feature:
//!   cargo test -p dash-models --features pytorch --test mobilenet_v3 -- --include-ignored
//!
//! The model runs on the device the build has: Flex, or with `--features dash-mag/cuda` (or
//! `dash-mag/rocm`) that card, or MLX on macOS. Off Flex the logits are not held to the recorded
//! ones: their fingerprint and their distance are printed, and torchvision's logits are held to
//! tract's within 1e-4.
//! For an architecture this machine is not, build the test for it and run it under qemu's user
//! mode, which can pin the CPU model — a Cortex-A53 here (needs a musl cross linker):
//!   cargo test -p dash-models --features pytorch --release \
//!     --target aarch64-unknown-linux-musl --test mobilenet_v3 --no-run
//!   qemu-aarch64 -cpu cortex-a53 target/aarch64-unknown-linux-musl/release/deps/mobilenet_v3-* \
//!     --include-ignored

use std::collections::BTreeMap;

use dash_mag::Tensor;
use dash_mag::random::Rng;
use dash_models::MobileNetV3Small;
use dash_models::mobilenet_v3::{FEATURES, NECK};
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
/// are those the model writes, in name order.
fn seeded_weights(heads: &[usize]) -> BTreeMap<String, (Vec<usize>, Vec<f32>)> {
    let template = MobileNetV3Small::init(heads, &mut Rng::new(0))
        .unwrap()
        .to_safetensors()
        .unwrap();
    let names = safetensors::SafeTensors::deserialize(&template)
        .unwrap()
        .tensors()
        .into_iter()
        .map(|(name, view)| (name, view.shape().to_vec()))
        .collect::<BTreeMap<_, _>>();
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

/// Whether the model runs on Flex: dash-mag's side is Burn's and its device Flex's.
fn on_flex() -> bool {
    !cfg!(target_os = "macos") && dash_mag::describe().contains("Flex")
}

fn logits(model: &MobileNetV3Small, input: &[f32], shape: [usize; 4]) -> Vec<Vec<f32>> {
    let x = Tensor::from_f32(input, &shape).unwrap();
    model
        .forward(&x)
        .unwrap()
        .iter()
        .map(|t| t.to_f32().unwrap())
        .collect()
}

/// FNV-1a over every logit's bits, head after head.
fn fingerprint(logits: &[Vec<f32>]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for v in logits.iter().flatten() {
        for b in v.to_bits().to_le_bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// The bits the Burn module gave on Flex for the case below, which this model gave too
/// (2026-11-30, the last commit with the module): recorded so that they still hold once it is
/// gone. They are those of a CPU with AVX-512: Flex takes the widest instructions a CPU has, and
/// its sums then group their terms by that width, so another CPU's last bits differ.
const BURN_MODULE_BITS: u64 = 0x8a0b_2fa2_b14a_09a2;

/// The logits those bits are the fingerprint of, head after head and in each the batch's first
/// image, then its second.
#[rustfmt::skip]
const LOGITS: [f32; 22] = [
    0.022256047, -0.19235793, -0.07302104,
    0.022248395, -0.192388, -0.07303255,
    -0.03790355, -0.037804414,
    0.0024681687, 0.0947496, 0.1898727, -0.23091859, 0.11125664, 0.28466934, 0.17874472,
    0.0024346113, 0.094702765, 0.1898957, -0.23088337, 0.11131401, 0.2846834, 0.17880137,
];

/// Whether Flex runs here on the instructions [`BURN_MODULE_BITS`] was recorded on.
fn as_recorded() -> bool {
    #[cfg(target_arch = "x86_64")]
    return on_flex() && std::is_x86_feature_detected!("avx512f");
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// How far a logit on Flex may be from the recorded one, on any CPU. One with AVX2 and no AVX-512
/// is at most 1.42e-7 from them (2026-12-22); the batch's two images are at least 7.7e-6 apart in
/// each logit, so that one given for the other is seen.
const FROM_RECORDED: f32 = 1e-6;

/// Three heads of different widths, a batch of two at a size that is not 224: on Flex the logits
/// of every head are the Burn module's, to [`FROM_RECORDED`], and its bits, by their fingerprint,
/// on a CPU with AVX-512.
#[test]
fn seeded_weights_give_the_burn_modules_bits() {
    let heads = [3, 1, 7];
    let model =
        MobileNetV3Small::from_safetensors(&heads, &serialize(&seeded_weights(&heads))).unwrap();
    assert_eq!(model.heads.len(), 3);

    let shape = [2, 3, 96, 80];
    let got = logits(&model, &uniform(99, shape.iter().product()), shape);
    for (k, g) in got.iter().enumerate() {
        assert_eq!(g.len(), 2 * heads[k], "head {k}");
        assert!(g.iter().all(|v| v.is_finite()));
    }
    let f = fingerprint(&got);
    let furthest = (got.iter().flatten().zip(LOGITS)).fold(0f32, |m, (g, w)| m.max((g - w).abs()));
    eprintln!(
        "logits' fingerprint {f:#018x} on {}, at most {furthest:e} from those recorded",
        dash_mag::describe()
    );
    if on_flex() {
        assert!(
            furthest <= FROM_RECORDED,
            "{furthest:e} from the recorded logits: {got:?}"
        );
    }
    if as_recorded() {
        assert_eq!(f, BURN_MODULE_BITS, "not the Burn module's bits");
    }
    // A model whose logits all came out the same would match for nothing.
    let spread = got[2].iter().fold(0f32, |m, v| m.max(v.abs()));
    assert!(spread > 1e-3, "logits {:?}", got[2]);
}

/// The pooled feature is `[N, FEATURES]`, and the neck reads it.
#[test]
fn the_pooled_feature_has_the_necks_width() {
    let bytes = serialize(&seeded_weights(&[2]));
    let model = MobileNetV3Small::from_safetensors(&[2], &bytes).unwrap();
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
        MobileNetV3Small::from_safetensors(&heads, &serialize(t))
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
    let e = MobileNetV3Small::from_safetensors(&[4, 4], &serialize(&all))
        .unwrap_err()
        .0;
    assert!(e.contains("heads.1.weight"), "{e}");
    assert!(MobileNetV3Small::from_safetensors(&heads, b"not a file").is_err());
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
    /// The Sealed figure: the logit for class 258, to six places, on Flex.
    const REF_LOGIT: f32 = 11.728306;
    /// The Sealed figure: every logit within 2.62e-5 of tract's on the recorded input (2.6226e-5
    /// here, measured 2026-11-25), on Flex.
    const TRACT_RECORDED: f32 = 2.63e-5;
    /// Through dash-image, 2.24e-5 recorded.
    const TRACT_IMAGE: f32 = 2.25e-5;
    /// Off Flex, per logit against tract. tract runs torch's ONNX export, in which batch norm is
    /// folded into the convolutions; here they run unfolded.
    const TOLERANCE: f32 = 1e-4;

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

    /// The model from torchvision's checkpoint, read with no model built. torchvision's
    /// classifier is `Sequential(Linear, Hardswish, Dropout, Linear)`: its linear layers are
    /// indices 0 and 3, the neck and the one head here.
    fn model() -> MobileNetV3Small {
        let bytes = dash_models::pytorch::to_safetensors(
            checkpoint(),
            None,
            &[
                (r"^classifier\.0\.", "neck.0."),
                (r"^classifier\.3\.", "heads.0."),
            ],
        )
        .expect("checkpoint did not read");
        MobileNetV3Small::from_safetensors(&[1000], &bytes).expect("checkpoint did not load whole")
    }

    fn max_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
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
        let got = logits(&model(), input, [1, 3, 224, 224]).remove(0);
        let (class, logit) = argmax(&got).unwrap();
        assert_eq!(class, REF_CLASS, "top-1 must be class 258 (Samoyed)");
        let tract = max_diff(&got, &tract_logits(input));
        eprintln!(
            "{what}: 258 @ {logit:.6}; max |model - tract| over 1000 logits {tract:.4e} on {}",
            dash_mag::describe()
        );
        if on_flex() {
            assert!(tract <= bound, "{what}: {tract:.4e} from tract");
        } else {
            assert!(tract < TOLERANCE, "{what}: {tract:.4e} from tract");
        }
        logit
    }

    #[test]
    #[ignore = "needs torchvision's checkpoint and the MobileNetV3-Small fixtures"]
    fn imagenet_weights_give_torchs_answer() {
        let raw =
            fs::read(fixtures_dir().join("input_1x3x224x224.f32")).expect("input fixture missing");
        let input: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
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
