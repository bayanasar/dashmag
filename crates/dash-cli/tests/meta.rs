//! `dash --meta`: a model's description names its outputs and says when one means
//! nothing, and changes no logit.
//!
//! Runs the `dash` binary on the five-head fixture (`fixtures/mh5.onnx`, random weights,
//! the attribute model's head widths 3, 3, 3, 2, 2) through tract. Its top-1 indices on
//! the fixture input are 0, 2, 2, 1, 1 (`mh5_reference.json`). The fixture is not kept in the
//! repository: the tests that run the model are ignored, and run with `--ignored` once
//! `tools/export_multihead.py` has written it (at `DASH_FIXTURES`, by default `fixtures/`).

use std::path::PathBuf;
use std::process::Command;
use std::{env, fs};

fn fixtures_dir() -> PathBuf {
    env::var("DASH_FIXTURES")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures"))
}

fn tmp(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("meta-{}-{name}", std::process::id()))
}

/// The attribute model's vocabulary, with one undefined condition.
fn description(when_class: &str) -> String {
    format!(
        r#"{{
  "heads": ["time_of_day", "weather", "road_type", "surface", "traffic"],
  "classes": {{"time_of_day": ["daytime", "night", "dawn_dusk"],
              "weather": ["clear", "overcast", "rainy"],
              "road_type": ["highway", "city_street", "parking_lot"],
              "surface": ["dry", "wet"],
              "traffic": ["flowing", "congested"]}},
  "undefined_when": {{"weather": {{"time_of_day": "{when_class}"}}}},
  "input": [1, 3, 64, 64],
  "calibration_applied": {{"head": "surface", "class": "wet", "shift": 0.5,
                          "folded_into": "heads.3.bias"}}
}}"#
    )
}

/// Run `dash` on the fixture; returns stdout and the logits it wrote.
fn dash(extra: &[&str], tag: &str) -> (String, Vec<u8>) {
    let dir = fixtures_dir();
    let logits = tmp(&format!("{tag}.f32"));
    let out = Command::new(env!("CARGO_BIN_EXE_dash"))
        .args(["--backend", "tract", "--model"])
        .arg(dir.join("mh5.onnx"))
        .arg("--input")
        .arg(dir.join("mh5_input_1x3x64x64.f32"))
        .arg("--logits")
        .arg(&logits)
        .args(extra)
        .output()
        .expect("dash did not start");
    assert!(
        out.status.success(),
        "dash failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let bytes = fs::read(&logits).unwrap();
    fs::remove_file(&logits).ok();
    (String::from_utf8(out.stdout).unwrap(), bytes)
}

fn with_meta(when_class: &str, tag: &str) -> (String, Vec<u8>) {
    let meta = tmp(&format!("{tag}.json"));
    fs::write(&meta, description(when_class)).unwrap();
    let r = dash(&["--meta", meta.to_str().unwrap()], tag);
    fs::remove_file(&meta).ok();
    r
}

#[test]
#[ignore = "needs fixtures/mh5.onnx, which tools/export_multihead.py writes"]
fn outputs_are_named_and_the_undefined_one_is_not_answered() {
    let (_, plain) = dash(
        &[
            "--shape",
            "1,3,64,64",
            "--out-shape",
            "1,3",
            "--out-shape",
            "1,3",
            "--out-shape",
            "1,3",
            "--out-shape",
            "1,2",
            "--out-shape",
            "1,2",
        ],
        "plain",
    );
    assert_eq!(
        plain.len(),
        (3 + 3 + 3 + 2 + 2) * 4,
        "every output's logits, in order"
    );

    // time_of_day's top-1 is class 0, `daytime`: the condition holds.
    let (text, named) = with_meta("daytime", "fires");
    assert_eq!(
        named, plain,
        "the description must not change a single logit bit"
    );
    let lines: Vec<&str> = text.lines().collect();
    assert!(
        lines[0].starts_with("time_of_day: daytime  (class 0"),
        "{text}"
    );
    assert!(
        lines[1].starts_with("weather: undefined (time_of_day is daytime)"),
        "{text}"
    );
    assert!(
        !lines[1].contains("rainy"),
        "an undefined output must not print an answer"
    );
    assert!(
        lines[2].starts_with("road_type: parking_lot  (class 2"),
        "{text}"
    );
    assert!(lines[3].starts_with("surface: wet  (class 1"), "{text}");
    assert!(
        lines[4].starts_with("traffic: congested  (class 1"),
        "{text}"
    );
    // Printed as a record; nothing in dash adds it to a logit.
    assert!(lines[5].starts_with("calibration applied in training, already in the weights:"));
    assert!(lines[5].contains(r#""shift":0.5"#), "{text}");

    // Under a condition that does not hold, weather answers like any other output.
    let (text, named) = with_meta("night", "holds-not");
    assert_eq!(named, plain);
    assert!(
        text.lines()
            .nth(1)
            .unwrap()
            .starts_with("weather: rainy  (class 2"),
        "{text}"
    );
}

#[test]
#[ignore = "needs fixtures/mh5.onnx, which tools/export_multihead.py writes"]
fn a_flag_that_contradicts_the_recorded_preprocessing_is_warned_about() {
    let meta = tmp("pre.json");
    let text = description("night").replace(
        r#""input": [1, 3, 64, 64],"#,
        r#""input": [1, 3, 64, 64],
  "preprocessing": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},"#,
    );
    fs::write(&meta, text).unwrap();
    let stderr = |extra: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_dash"))
            .args(["--backend", "tract", "--model"])
            .arg(fixtures_dir().join("mh5.onnx"))
            .arg("--image")
            .arg(fixtures_dir().join("dog.jpg"))
            .arg("--meta")
            .arg(&meta)
            .args(extra)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stderr).unwrap()
    };
    let wrong = stderr(&["--mean", "0.5,0.5,0.5"]);
    let same = stderr(&["--mean", "0.485,0.456,0.406"]);
    let none = stderr(&[]);
    fs::remove_file(&meta).ok();
    assert!(
        wrong.contains("warning: --mean [0.5, 0.5, 0.5] overrides"),
        "{wrong}"
    );
    assert!(!wrong.contains("--std"), "{wrong}");
    assert!(!same.contains("warning"), "{same}");
    assert!(!none.contains("warning"), "{none}");
}

#[test]
fn a_description_that_does_not_fit_the_model_is_refused() {
    let meta = tmp("bad.json");
    fs::write(&meta, description("midnight")).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_dash"))
        .args(["--backend", "tract", "--model"])
        .arg(fixtures_dir().join("mh5.onnx"))
        .arg("--input")
        .arg(fixtures_dir().join("mh5_input_1x3x64x64.f32"))
        .arg("--meta")
        .arg(&meta)
        .output()
        .unwrap();
    fs::remove_file(&meta).ok();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("midnight"));
}

/// The fixture's five outputs read as heads of every kind: a class head, a binned head of three
/// bins, regression heads of three named values and of two unnamed ones, a class head.
fn values_description(when_class: &str) -> String {
    format!(
        r#"{{
  "heads": ["time_of_day",
            {{"name": "gaze", "kind": "binned_regression", "dim": 1, "units": "deg",
              "names": ["yaw"], "bins": {{"start": -30, "width": 20, "count": 3}}}},
            {{"name": "pose", "kind": "regression", "dim": 3, "units": "rad",
              "names": ["yaw", "pitch", "roll"]}},
            {{"name": "offset", "kind": "regression", "dim": 2, "units": "px"}},
            "traffic"],
  "classes": {{"time_of_day": ["daytime", "night", "dawn_dusk"],
              "traffic": ["flowing", "congested"]}},
  "undefined_when": {{"pose": {{"time_of_day": "{when_class}"}}}},
  "input": [1, 3, 64, 64]
}}"#
    )
}

#[test]
#[ignore = "needs fixtures/mh5.onnx, which tools/export_multihead.py writes"]
fn a_head_of_values_prints_its_values_with_their_names_and_units() {
    let meta = tmp("values.json");
    fs::write(&meta, values_description("night")).unwrap();
    let (text, logits) = dash(&["--meta", meta.to_str().unwrap()], "values");
    fs::write(&meta, values_description("daytime")).unwrap();
    let (undefined, _) = dash(&["--meta", meta.to_str().unwrap()], "values-undefined");
    fs::remove_file(&meta).ok();

    let z: Vec<f32> = logits
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    assert_eq!(z.len(), 3 + 3 + 3 + 2 + 2);
    let (gaze, pose, offset) = (&z[3..6], &z[6..9], &z[9..11]);
    // Bins of 20 from -30: centres -20, 0 and 20.
    let bins = dash_core::Bins::uniform(-30.0, 20.0, 3);
    let yaw = bins.expectation(gaze);
    assert!((-20.0..=20.0).contains(&yaw), "{yaw}");
    let lines: Vec<&str> = text.lines().collect();
    assert!(
        lines[0].starts_with("time_of_day: daytime  (class 0"),
        "{text}"
    );
    assert_eq!(
        lines[1],
        format!("gaze: yaw {yaw:.4} deg  (expectation over 3 bins)   [shape [1, 3]]")
    );
    assert_eq!(
        lines[2],
        format!(
            "pose: yaw {:.4} rad, pitch {:.4} rad, roll {:.4} rad   [shape [1, 3]]",
            pose[0], pose[1], pose[2]
        )
    );
    assert_eq!(
        lines[3],
        format!(
            "offset: {:.4} px, {:.4} px   [shape [1, 2]]",
            offset[0], offset[1]
        )
    );
    assert!(
        lines[4].starts_with("traffic: congested  (class 1"),
        "{text}"
    );
    // Under its condition a head of values answers nothing either.
    let line = undefined.lines().nth(2).unwrap();
    assert_eq!(
        line,
        "pose: undefined (time_of_day is daytime)   [shape [1, 3]]"
    );
}

/// A description that feeds the model one channel copied to three: `--image` gives the model the
/// image's luma three times, normalised by the recorded mean and std.
#[cfg(feature = "image")]
#[test]
#[ignore = "needs fixtures/mh5.onnx, which tools/export_multihead.py writes"]
fn a_gray_image_is_fed_as_the_description_says() {
    let dir = fixtures_dir();
    let (mean, std) = ([0.5f32, 0.4, 0.3], [0.2f32, 0.25, 0.3]);
    let meta = tmp("gray.json");
    fs::write(
        &meta,
        description("night").replace(
            r#""input": [1, 3, 64, 64],"#,
            &format!(
                r#""input": [1, 3, 64, 64],
  "preprocessing": {{"channels": 1, "replicate": true, "mean": {mean:?}, "std": {std:?}}},"#
            ),
        ),
    )
    .unwrap();
    let run = |input: (&str, &PathBuf), tag: &str| {
        let logits = tmp(&format!("{tag}.f32"));
        let out = Command::new(env!("CARGO_BIN_EXE_dash"))
            .args(["--backend", "tract", "--model"])
            .arg(dir.join("mh5.onnx"))
            .arg(input.0)
            .arg(input.1)
            .arg("--meta")
            .arg(&meta)
            .arg("--logits")
            .arg(&logits)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let bytes = fs::read(&logits).unwrap();
        fs::remove_file(&logits).ok();
        bytes
    };
    let gray = run(("--image", &dir.join("dog.jpg")), "gray");

    let jpeg = fs::read(dir.join("dog.jpg")).unwrap();
    let three = dash_image::Channels::GrayAsRgb;
    let x = dash_image::image_input_as(&jpeg, 64, 64, three, &mean, &std).unwrap();
    let (r, g) = (&x[..64 * 64], &x[64 * 64..2 * 64 * 64]);
    // The same luma in each channel, normalised by that channel's mean and std.
    assert!(
        r.iter()
            .zip(g)
            .all(|(r, g)| (r * 0.2 + 0.5 - (g * 0.25 + 0.4)).abs() < 1e-6)
    );
    let prepared = tmp("gray-input.f32");
    let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    fs::write(&prepared, bytes).unwrap();
    let want = run(("--input", &prepared), "gray-prepared");
    fs::remove_file(&prepared).ok();
    fs::remove_file(&meta).ok();
    assert_eq!(gray, want);
}
