//! `dash --backend burn`: weights and a description in, the model's own answer out.
//!
//! A three-head MobileNetV3-Small drawn from a seed, two class heads and a regression head, is
//! written as `model.safetensors` and `model.json`, as a trainer would leave them; `dash` must
//! build the model the description names, load the weights, and return the model's logits bit for
//! bit.

use dash_core::{ModelSpec, OutputKind, OutputSpec, Quantity};
use dash_mag::random::Rng;
use dash_models::Model;
use std::path::PathBuf;
use std::process::Command;
use std::{env, fs};

fn tmp(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("burn-{}-{name}", std::process::id()))
}

#[test]
fn dash_runs_a_burn_model_from_weights_and_its_description() {
    let spec = ModelSpec {
        arch: "mobilenet_v3_small".to_string(),
        outputs: vec![
            OutputSpec::class("a", &["a0", "a1", "a2"]),
            OutputSpec::class("b", &["b0", "b1"]),
            OutputSpec::values(
                "gaze",
                OutputKind::Regression(Quantity {
                    dim: 2,
                    units: "rad".into(),
                    names: vec!["yaw".into(), "pitch".into()],
                }),
            ),
        ],
        undefined_when: Vec::new(),
    };
    let model = Model::init(&spec, &mut Rng::new(1)).unwrap();
    let x = Rng::new(2)
        .uniform_tensor(&[1, 3, 64, 64], -2.0, 2.0)
        .unwrap();
    let input: Vec<f32> = x.to_f32().unwrap();
    let want: Vec<u8> = model
        .forward(&x)
        .unwrap()
        .iter()
        .flat_map(|y| y.to_f32().unwrap())
        .flat_map(f32::to_le_bytes)
        .collect();

    let (weights, meta, x_path, logits) = (
        tmp("model.safetensors"),
        tmp("model.json"),
        tmp("x.f32"),
        tmp("logits.f32"),
    );
    fs::write(&weights, model.to_safetensors().unwrap()).unwrap();
    fs::write(
        &meta,
        r#"{"arch": "mobilenet_v3_small",
            "heads": ["a", "b", {"name": "gaze", "kind": "regression", "dim": 2, "units": "rad",
                                 "names": ["yaw", "pitch"]}],
            "classes": {"a": ["a0", "a1", "a2"], "b": ["b0", "b1"]},
            "input": [1, 3, 64, 64]}"#,
    )
    .unwrap();
    fs::write(
        &x_path,
        input
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>(),
    )
    .unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_dash"))
        .args(["--backend", "burn", "--device", "cpu", "--model"])
        .arg(&weights)
        .arg("--meta")
        .arg(&meta)
        .arg("--input")
        .arg(&x_path)
        .arg("--logits")
        .arg(&logits)
        .output()
        .unwrap();
    let got = fs::read(&logits);
    for p in [&weights, &meta, &x_path, &logits] {
        fs::remove_file(p).ok();
    }
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(String::from_utf8_lossy(&out.stderr).contains("dispatch -> Burn"));
    assert_eq!(
        got.unwrap(),
        want,
        "dash must return the model's logits bit for bit"
    );
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(text.starts_with("a: a"), "{text}");
    assert!(text.lines().nth(1).unwrap().starts_with("b: b"), "{text}");
    let gaze: Vec<f32> = want[(3 + 2) * 4..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    assert_eq!(
        text.lines().nth(2).unwrap(),
        format!(
            "gaze: yaw {:.4} rad, pitch {:.4} rad   [shape [1, 2]]",
            gaze[0], gaze[1]
        )
    );
}
