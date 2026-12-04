//! torchvision's MobileNetV3-Small through the whole path — checkpoint read in Rust with no model
//! built, an artifact chosen by the registry, the model built from it and run on the build's
//! device — against tract running torch's ONNX export, both behind the same trait.
//!
//! Ignored by default: it needs torchvision's checkpoint (see `dash-models`'
//! `tests/mobilenet_v3.rs` for where and how to fetch it) and the MobileNetV3-Small fixtures.
//! Then:
//!   cargo test -p dash-burn -- --ignored
//!
//! With `--features cuda` it runs on the first CUDA device, with TF32 off (the crate's
//! documentation says why):
//!   CUBECL_CUDA_TF32=0 cargo test -p dash-burn --features cuda -- --ignored

use dash_burn::BurnRuntime;
use dash_core::{
    AccelClass, Artifact, ArtifactMeta, BackendKind, DType, HostTensor, ModelSpec, OutputSpec,
    Registry, Runtime, TargetProfile, Tensor, TensorSpec, argmax,
};
use dash_tract::TractRuntime;
use std::{env, fs, path::PathBuf};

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
            PathBuf::from(home).join(".cache/torch/hub/checkpoints/mobilenet_v3_small-047dcff4.pth")
        })
}

fn meta(model: Option<ModelSpec>) -> ArtifactMeta {
    ArtifactMeta {
        inputs: vec![TensorSpec::new(DType::F32, &[1, 3, 224, 224])],
        outputs: vec![TensorSpec::new(DType::F32, &[1, 1000])],
        model,
        ..Default::default()
    }
}

#[test]
#[ignore = "needs torchvision's checkpoint and the MobileNetV3-Small fixtures; run with --ignored"]
fn a_burn_artifact_answers_as_tract_does_through_the_registry() {
    let dir = fixtures_dir();
    let weights = dash_models::pytorch::to_safetensors(
        checkpoint(),
        None,
        &[
            (r"^classifier\.0\.", "neck.0."),
            (r"^classifier\.3\.", "heads.0."),
        ],
    )
    .unwrap();
    let classes = fs::read_to_string(dir.join("imagenet_classes.txt")).unwrap();
    let spec = ModelSpec {
        arch: "mobilenet_v3_small".to_string(),
        outputs: vec![OutputSpec {
            classes: classes.lines().map(str::to_string).collect(),
            ..OutputSpec::class("imagenet", &[])
        }],
        undefined_when: Vec::new(),
    };
    let burn = Artifact {
        backend: BackendKind::Burn,
        bytes: weights,
        meta: meta(Some(spec)),
    };
    let tract = Artifact {
        backend: BackendKind::Tract,
        bytes: fs::read(dir.join("mnv3_legacy.onnx")).unwrap(),
        meta: meta(None),
    };

    if cfg!(feature = "cuda") {
        assert_eq!(
            env::var("CUBECL_CUDA_TF32").as_deref(),
            Ok("0"),
            "set CUBECL_CUDA_TF32=0: TF32 would round every matmul input to 10 mantissa bits"
        );
    }
    let burn_rt = BurnRuntime::new();
    let accel = burn_rt.capability().accel;
    let mut reg = Registry::new();
    reg.register(Box::new(TractRuntime::new()));
    reg.register(Box::new(burn_rt));
    let cpu = TargetProfile {
        accel: AccelClass::Cpu,
        no_std: false,
    };
    let device = TargetProfile {
        accel,
        no_std: false,
    };
    let raw = fs::read(dir.join("input_1x3x224x224.f32")).unwrap();
    let x: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    let run = |art: &Artifact, target: &TargetProfile| {
        let rt = reg
            .select(art, target)
            .expect("no backend admitted the artifact");
        assert_eq!(rt.kind(), art.backend, "dispatch picked the wrong backend");
        let out = rt
            .load(art)
            .unwrap()
            .run(&[Tensor::Host(HostTensor::from_f32(vec![1, 3, 224, 224], &x))])
            .unwrap();
        assert_eq!(out[0].shape(), &[1, 1000]);
        out[0].to_host().unwrap().as_f32().unwrap()
    };
    let (got, want) = (run(&burn, &device), run(&tract, &cpu));

    let (class, logit) = argmax(&got).unwrap();
    assert_eq!(class, 258, "top-1 must be class 258 (Samoyed)");
    assert!(
        (logit - 11.7283).abs() < 1e-4,
        "logit {logit} is not torch's 11.7283"
    );
    let d = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    eprintln!(
        "Burn artifact on {}: 258 @ {logit:.6}; max |Burn - tract| over 1000 logits {d:.2e}",
        dash_mag::describe()
    );
    assert!(d < 1e-4, "Burn and tract differ by {d:.2e} on some logit");
}

/// Where `tools/record_resnet.py` wrote torch's exports and inputs: `DASH_RESNET_FIXTURES`, or
/// `resnet/` in the fixtures.
fn resnet_dir() -> PathBuf {
    env::var("DASH_RESNET_FIXTURES")
        .map(PathBuf::from)
        .unwrap_or_else(|_| fixtures_dir().join("resnet"))
}

/// Where torchvision's ResNet checkpoints are: `DASH_TORCHVISION`, or torch hub's cache.
fn torchvision_dir() -> PathBuf {
    env::var("DASH_TORCHVISION")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let home = env::var("HOME").expect("HOME unset; set DASH_TORCHVISION");
            PathBuf::from(home).join(".cache/torch/hub/checkpoints")
        })
}

/// torchvision's ResNet-18 and ResNet-50 the same way, at 224 and 448: the checkpoint read with
/// `fc` as `heads.0`, an artifact the registry gives to Burn, against tract running torch's export
/// at that size. The checkpoints and `tools/record_resnet.py`'s record are where `dash-models`'
/// `tests/resnet.rs` says.
#[test]
#[ignore = "needs torchvision's ResNet checkpoints and tools/record_resnet.py's record; run with --ignored"]
fn resnet_artifacts_answer_as_tract_does_through_the_registry() {
    let classes: Vec<String> = fs::read_to_string(fixtures_dir().join("imagenet_classes.txt"))
        .unwrap()
        .lines()
        .map(str::to_string)
        .collect();
    let burn_rt = BurnRuntime::new();
    let device = TargetProfile {
        accel: burn_rt.capability().accel,
        no_std: false,
    };
    let cpu = TargetProfile {
        accel: AccelClass::Cpu,
        no_std: false,
    };
    let mut reg = Registry::new();
    reg.register(Box::new(TractRuntime::new()));
    reg.register(Box::new(burn_rt));
    for (stem, arch) in [
        ("resnet18-f37072fd", "resnet18"),
        ("resnet50-0676ba61", "resnet50"),
    ] {
        let weights = dash_models::pytorch::to_safetensors(
            torchvision_dir().join(format!("{stem}.pth")),
            None,
            &[(r"^fc\.", "heads.0.")],
        )
        .unwrap();
        for size in [224, 448] {
            let shape = vec![1, 3, size, size];
            let meta = |model: Option<ModelSpec>| ArtifactMeta {
                inputs: vec![TensorSpec::new(DType::F32, &shape)],
                outputs: vec![TensorSpec::new(DType::F32, &[1, 1000])],
                model,
                ..Default::default()
            };
            let spec = ModelSpec {
                arch: arch.to_string(),
                outputs: vec![OutputSpec {
                    classes: classes.clone(),
                    ..OutputSpec::class("imagenet", &[])
                }],
                undefined_when: Vec::new(),
            };
            let burn = Artifact {
                backend: BackendKind::Burn,
                bytes: weights.clone(),
                meta: meta(Some(spec)),
            };
            let tract = Artifact {
                backend: BackendKind::Tract,
                bytes: fs::read(resnet_dir().join(format!("{stem}.{size}.onnx"))).unwrap(),
                meta: meta(None),
            };
            let x: Vec<f32> = fs::read(resnet_dir().join(format!("input_1x3x{size}x{size}.f32")))
                .unwrap()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            let run = |art: &Artifact, target: &TargetProfile| {
                let rt = reg.select(art, target).expect("no backend admitted it");
                assert_eq!(rt.kind(), art.backend, "dispatch picked the wrong backend");
                let out = rt
                    .load(art)
                    .unwrap()
                    .run(&[Tensor::Host(HostTensor::from_f32(shape.clone(), &x))])
                    .unwrap();
                out[0].to_host().unwrap().as_f32().unwrap()
            };
            let (got, want) = (run(&burn, &device), run(&tract, &cpu));
            let (class, logit) = argmax(&got).unwrap();
            assert_eq!(
                class, 258,
                "{stem} at {size}: top-1 must be class 258 (Samoyed)"
            );
            let d = got.iter().zip(&want).fold(0f32, |m, (a, b)| {
                let d = (a - b).abs();
                assert!(d.is_finite(), "{stem} at {size}: {a} against {b}");
                m.max(d)
            });
            eprintln!(
                "{stem} at {size}, Burn artifact on {}: 258 @ {logit:.6}; max |Burn - tract| {d:.2e}",
                dash_mag::describe()
            );
            assert!(
                d < 1e-4,
                "{stem} at {size}: Burn and tract differ by {d:.2e}"
            );
        }
    }
}
