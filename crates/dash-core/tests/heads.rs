//! Heads of continuous values beside class heads, in the three files a model's training and its
//! answers go through: `model.json`, the training set and the predictions.
//!
//! Each file is read, written and read again to the same value, every number to the bit, and
//! written again to the same text; what a head cannot take is refused at load, in the training
//! set and the predictions with the line it is on; files of class heads alone, as they were
//! written before heads of values, read as they did. The predictions of class heads alone are
//! written byte for byte as before by the writer's own test, its expected text unchanged
//! (`model_json/predictions.rs`).

use dash_core::model_json::manifest::{self, Label};
use dash_core::model_json::predictions::{self, Answer, Prediction};
use dash_core::model_json::{self, Description};
use dash_core::{BinValue, Bins, Edges, OutputKind, OutputSpec, Quantity};

/// The attribute model's description, as `dash --meta`'s test writes it: five class heads, no
/// kind anywhere.
const CLASSES_ONLY: &str = r#"{
  "heads": ["time_of_day", "weather", "road_type", "surface", "traffic"],
  "classes": {"time_of_day": ["daytime", "night", "dawn_dusk"],
              "weather": ["clear", "overcast", "rainy"],
              "road_type": ["highway", "city_street", "parking_lot"],
              "surface": ["dry", "wet"],
              "traffic": ["flowing", "congested"]},
  "undefined_when": {"weather": {"time_of_day": "night"}},
  "input": [1, 3, 64, 64],
  "calibration_applied": {"head": "surface", "class": "wet", "shift": 0.5,
                          "folded_into": "heads.3.bias"}
}"#;

/// Every kind of head: class heads with and without an object, a binned head of uniform bins
/// standing for their lower edges, a regression head, a binned head of explicit edges, one of
/// them written in 17 digits; conditions on heads of values; one channel replicated to three.
const EVERY_KIND: &str = r#"{
  "arch": "mobilenet_v3_small",
  "heads": ["eyes",
            {"name": "gaze", "kind": "binned_regression", "dim": 2, "units": "deg",
             "names": ["yaw", "pitch"],
             "bins": {"start": -180, "width": 4, "count": 90, "value": "lower_edge"}},
            {"name": "pose", "kind": "regression", "dim": 3, "units": "rad"},
            {"name": "depth", "kind": "binned_regression", "dim": 1, "units": "m",
             "bins": {"edges": [0.1, 0.30000000000000004, 0.7, 1.5, 3.1, 6.3]}},
            {"name": "light", "kind": "class"}],
  "classes": {"eyes": ["open", "closed"], "light": ["day", "night", "ir"]},
  "undefined_when": {"gaze": {"eyes": "closed"}, "depth": {"light": "ir"}},
  "input": [1, 3, 112, 112],
  "preprocessing": {"channels": 1, "replicate": true, "mean": [0.485, 0.456, 0.406],
                    "std": [0.229, 0.224, 0.225]},
  "calibration_applied": {"head": "eyes", "class": "closed", "shift": 0.5}
}"#;

fn every_kind() -> Description {
    model_json::parse(EVERY_KIND).unwrap()
}

/// Written, read again equal, and written again to the same text.
fn round_trip(d: &Description) -> String {
    let text = d.to_json().unwrap();
    let again = model_json::parse(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert_eq!(&again, d, "{text}");
    assert_eq!(again.to_json().unwrap(), text);
    text
}

/// A small generator for the values below (xorshift64*).
struct Draws(u64);

impl Draws {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// In [0, 1), every one of 2^53 values.
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Any finite f32, by its bits.
    fn any_f32(&mut self) -> f32 {
        loop {
            let x = f32::from_bits(self.next() as u32);
            if x.is_finite() {
                return x;
            }
        }
    }
}

#[test]
fn a_description_of_class_heads_alone_reads_as_it_did_and_is_written_as_one() {
    let d = model_json::parse(CLASSES_ONLY).unwrap();
    assert!(d.spec.outputs.iter().all(|o| o.kind == OutputKind::Class));
    assert_eq!(d.spec.widths(), [3, 3, 3, 2, 2]);
    assert_eq!((d.channels, d.replicate, d.input_channels()), (3, false, 3));
    assert_eq!(
        d.spec.undefined(&[1, 0, 0, 0, 0]).unwrap(),
        [false, true, false, false, false]
    );
    let text = round_trip(&d);
    // As a reader of class heads alone reads it: every head a name, no kind.
    assert!(text.contains(r#""heads": ["time_of_day","#), "{text}");
    assert!(!text.contains("kind"), "{text}");
}

#[test]
fn every_kind_of_head_is_read_written_and_read_again_the_same() {
    let d = every_kind();
    let kinds: Vec<&OutputKind> = d.spec.outputs.iter().map(|o| &o.kind).collect();
    let quantity = |dim, units: &str, names: &[&str]| Quantity {
        dim,
        units: units.into(),
        names: names.iter().map(|n| n.to_string()).collect(),
    };
    assert_eq!(
        kinds,
        [
            &OutputKind::Class,
            &OutputKind::BinnedRegression(
                quantity(2, "deg", &["yaw", "pitch"]),
                Bins::uniform(-180.0, 4.0, 90).with_value(BinValue::LowerEdge)
            ),
            &OutputKind::Regression(quantity(3, "rad", &[])),
            &OutputKind::BinnedRegression(
                quantity(1, "m", &[]),
                Bins::explicit(vec![0.1, 0.1 + 0.2, 0.7, 1.5, 3.1, 6.3])
            ),
            &OutputKind::Class,
        ]
    );
    assert_eq!(d.spec.widths(), [2, 180, 3, 5, 3]);
    assert_eq!(d.spec.outputs[4].classes, ["day", "night", "ir"]);
    assert_eq!((d.channels, d.replicate, d.input_channels()), (1, true, 3));
    // Eyes closed: the gaze means nothing; infrared: the depth means nothing.
    assert_eq!(
        d.spec.undefined(&[1, 0, 0, 0, 0]).unwrap(),
        [false, true, false, false, false]
    );
    assert_eq!(
        d.spec.undefined(&[0, 0, 0, 0, 2]).unwrap(),
        [false, false, false, true, false]
    );
    let text = round_trip(&d);
    assert!(text.contains("0.30000000000000004"), "{text}");
}

#[test]
fn bins_and_preprocessing_keep_every_bit() {
    let mut draw = Draws(0x5eed_2026_1204);
    for _ in 0..300 {
        let start = (draw.unit() - 0.5) * 2e3;
        let width = 1e-3 + draw.unit() * 10.0;
        let mut edges = vec![(draw.unit() - 0.5) * 100.0];
        for _ in 0..(2 + draw.next() % 20) {
            edges.push(edges.last().unwrap() + 1e-6 + draw.unit());
        }
        let mean: Vec<f32> = (0..3).map(|_| draw.unit() as f32).collect();
        let std: Vec<f32> = (0..3).map(|_| (1e-3 + draw.unit()) as f32).collect();
        let mut d = every_kind();
        let lower = BinValue::LowerEdge;
        d.spec.outputs[1].kind = OutputKind::BinnedRegression(
            Quantity {
                dim: 2,
                units: "deg".into(),
                names: Vec::new(),
            },
            Bins::uniform(start, width, 2 + (draw.next() % 200) as usize).with_value(lower),
        );
        d.spec.outputs[3] = OutputSpec::values(
            "depth",
            OutputKind::BinnedRegression(
                Quantity {
                    dim: 1,
                    units: "m".into(),
                    names: Vec::new(),
                },
                Bins::explicit(edges.clone()),
            ),
        );
        d.mean = Some(mean.clone());
        d.std = Some(std.clone());
        let again = model_json::parse(&d.to_json().unwrap()).unwrap();
        let OutputKind::BinnedRegression(_, uniform) = &again.spec.outputs[1].kind else {
            panic!("gaze is binned");
        };
        let Edges::Uniform {
            start: s, width: w, ..
        } = uniform.edges
        else {
            panic!("uniform bins");
        };
        assert_eq!(
            (s.to_bits(), w.to_bits()),
            (start.to_bits(), width.to_bits())
        );
        let OutputKind::BinnedRegression(_, explicit) = &again.spec.outputs[3].kind else {
            panic!("depth is binned");
        };
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&explicit.edges()), bits(&edges));
        let bits32 = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits32(again.mean.as_deref().unwrap()), bits32(&mean));
        assert_eq!(bits32(again.std.as_deref().unwrap()), bits32(&std));
    }
}

/// A description of one head, besides a class head for conditions.
fn one_head(head: &str) -> String {
    format!(r#"{{"heads": ["eyes", {head}], "classes": {{"eyes": ["open", "closed"]}}}}"#)
}

#[test]
fn what_a_description_cannot_say_is_refused() {
    let regression = r#"{"name": "pose", "kind": "regression", "dim": 3, "units": "rad"}"#;
    let binned = |bins: &str| {
        format!(
            r#"{{"name": "gaze", "kind": "binned_regression", "dim": 2, "units": "deg", {bins}}}"#
        )
    };
    let cases: Vec<(String, &str)> = vec![
        (
            one_head(regression).replace(r#""eyes": ["#, r#""pose": ["a"], "eyes": ["#),
            r#"head "pose" gives continuous values and has no classes"#,
        ),
        (one_head(&regression.replace("3,", "0,")), "dim is 0"),
        (
            one_head(&regression.replace("3,", "-1,")),
            "dim is not a count",
        ),
        (
            one_head(&regression.replace(r#", "dim": 3"#, "")),
            r#"has no "dim""#,
        ),
        (
            one_head(&regression.replace(r#", "units": "rad""#, "")),
            r#"has no "units""#,
        ),
        (
            one_head(&regression.replace(r#""units""#, r#""unit""#)),
            r#"has no key "unit""#,
        ),
        (
            one_head(&regression.replace("}", r#", "names": ["yaw", "pitch"]}"#)),
            "2 names for 3 values",
        ),
        (
            one_head(&regression.replace("}", r#", "names": ["a", "b", "c", "d"]}"#)),
            "4 names for 3 values",
        ),
        (
            one_head(&regression.replace(r#""regression""#, r#""vector""#)),
            "kind is \"class\", \"regression\" or \"binned_regression\"",
        ),
        (
            one_head(
                &regression.replace("}", r#", "bins": {"start": 0, "width": 1, "count": 2}}"#),
            ),
            r#"has no key "bins""#,
        ),
        (
            one_head(&binned(r#""names": []"#).replace(", \"names\": []", "")),
            r#"has no "bins""#,
        ),
        (
            one_head(&binned(r#""bins": {"edges": [0, 1, 2], "start": 0}"#)),
            "one or the other",
        ),
        (
            one_head(&binned(r#""bins": {"start": 0, "width": 1, "count": 1}"#)),
            "1 bins: a binned head has from 2",
        ),
        (
            one_head(&binned(r#""bins": {"start": 0, "width": 0, "count": 4}"#)),
            "width not finite and above 0",
        ),
        (
            one_head(&binned(r#""bins": {"edges": [0, 2, 1]}"#)),
            "bin edges 2 and 1 do not increase",
        ),
        (
            one_head(&binned(r#""bins": {"edges": [0, 1], "value": "middle"}"#)),
            r#"is "centre" or "lower_edge""#,
        ),
        (
            one_head(&binned(r#""bins": {"edges": [0, 1], "values": "centre"}"#)),
            r#"has no key "values""#,
        ),
        (
            one_head(regression).replace("]}", r#"]}, "undefined_when": {"eyes": {"pose": "x"}}"#),
            r#"output "pose" is not a class head"#,
        ),
        (
            r#"{"heads": ["a"], "classes": {}}"#.into(),
            r#"no classes for head "a""#,
        ),
        (
            EVERY_KIND.replace(r#""channels": 1"#, r#""channels": 2"#),
            "channels is 1 or 3, not 2",
        ),
        (
            EVERY_KIND.replace(r#""channels": 1, "#, ""),
            "replicate copies one channel to three",
        ),
        (
            EVERY_KIND.replace(r#""replicate": true, "#, ""),
            "preprocessing.mean needs 1 values, one per channel the model is fed, has 3",
        ),
        (
            EVERY_KIND.replace(r#"[0.229, 0.224, 0.225]"#, "[0.22]"),
            "preprocessing.std needs 3 values, one per channel the model is fed, has 1",
        ),
        (
            EVERY_KIND
                .replace(r#""replicate": true, "#, "")
                .replace(r#"[0.485, 0.456, 0.406]"#, "[0.45]")
                .replace(r#"[0.229, 0.224, 0.225]"#, "[0.22]"),
            "input has 3 channels, and the preprocessing feeds the model 1",
        ),
    ];
    for (text, why) in cases {
        let err = model_json::parse(&text).expect_err(&text);
        assert!(err.contains(why), "{err:?} does not say {why:?}\n{text}");
    }
    // The one-head descriptions above are what they say but for the change in each.
    assert!(model_json::parse(&one_head(regression)).is_ok());
    let gray = EVERY_KIND
        .replace(r#""replicate": true, "#, "")
        .replace(r#"[0.485, 0.456, 0.406]"#, "[0.45]")
        .replace(r#"[0.229, 0.224, 0.225]"#, "[0.22]")
        .replace("[1, 3, 112, 112]", "[1, 1, 112, 112]");
    let d = model_json::parse(&gray).unwrap();
    assert_eq!((d.channels, d.replicate, d.input_channels()), (1, false, 1));
    round_trip(&d);
}

/// The training set as it was before heads of values: class names and nulls, a key of its own.
const OLD_ROWS: &str = r#"{"image": "a.jpg", "split": "train", "labels": {"time_of_day": "night", "weather": null, "road_type": "highway", "surface": "wet", "traffic": "flowing"}, "source": "cam2"}

{"image": "b.jpg", "split": "val", "labels": {"time_of_day": "daytime", "weather": "rainy", "road_type": "parking_lot", "surface": "dry", "traffic": null, "season": "winter"}}
"#;

#[test]
fn a_training_set_of_class_heads_alone_reads_as_it_did() {
    let spec = model_json::parse(CLASSES_ONLY).unwrap().spec;
    let rows = manifest::read(&spec, OLD_ROWS).unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(
        (rows[0].image.as_str(), rows[0].split.as_str()),
        ("a.jpg", "train")
    );
    use Label::{Class, Masked};
    assert_eq!(
        rows[0].labels,
        [Class(1), Masked, Class(0), Class(1), Class(0)]
    );
    assert_eq!(
        rows[1].labels,
        [Class(0), Class(2), Class(2), Class(0), Masked]
    );
    assert_eq!(rows[0].extra["source"], "cam2");
    assert_eq!(rows[1].other_labels["season"], "winter");
    // A class by its index is the class by its name.
    let by_index = OLD_ROWS.replace(r#""time_of_day": "night""#, r#""time_of_day": 1"#);
    assert_eq!(manifest::read(&spec, &by_index).unwrap(), rows);
    // Written back as it was, a class by its name.
    let text = manifest::write(&spec, &rows).unwrap();
    assert_eq!(
        text.lines().next().unwrap(),
        r#"{"image": "a.jpg", "split": "train", "labels": {"time_of_day": "night", "weather": null, "road_type": "highway", "surface": "wet", "traffic": "flowing"}, "source": "cam2"}"#
    );
    assert_eq!(manifest::read(&spec, &text).unwrap(), rows);
}

const ROWS: &str = r#"{"image": "f/1.jpg", "split": "train", "labels": {"eyes": "open", "gaze": [12.5, -3.25], "pose": [0.1, -0.0, 1e-7], "depth": [2.0], "light": "day"}, "subject": 7}
{"image": "f/2.jpg", "split": "train", "labels": {"eyes": 1, "gaze": null, "pose": [-1.5, 0.75, 3], "depth": null, "light": 2, "age": [30]}}
{"image": "f/3.jpg", "split": "val", "labels": {"eyes": null, "gaze": [-179.99, 179.99], "pose": null, "depth": [0.05], "light": "night"}}
"#;

#[test]
fn a_training_set_of_every_kind_is_read_written_and_read_again_the_same() {
    let spec = every_kind().spec;
    let rows = manifest::read(&spec, ROWS).unwrap();
    use Label::{Class, Masked, Values};
    assert_eq!(
        rows[0].labels,
        [
            Class(0),
            Values(vec![12.5, -3.25]),
            Values(vec![0.1, -0.0, 1e-7]),
            Values(vec![2.0]),
            Class(0)
        ]
    );
    assert_eq!(rows[1].labels[..2], [Class(1), Masked]);
    assert_eq!(rows[1].labels[4], Class(2));
    assert_eq!(rows[2].labels[1].values(), Some(&[-179.99f32, 179.99][..]));
    assert_eq!(rows[2].labels[0].class(), None);
    assert_eq!(rows[0].extra["subject"], 7);
    assert_eq!(rows[1].other_labels["age"], serde_json::json!([30]));
    // -0.0 keeps its sign.
    assert_eq!(
        rows[0].labels[2].values().unwrap()[1].to_bits(),
        (-0.0f32).to_bits()
    );

    let text = manifest::write(&spec, &rows).unwrap();
    let again = manifest::read(&spec, &text).unwrap();
    assert_eq!(again, rows);
    assert_eq!(manifest::write(&spec, &again).unwrap(), text);
    assert_eq!(
        text.lines().nth(1).unwrap(),
        r#"{"image": "f/2.jpg", "split": "train", "labels": {"eyes": "closed", "gaze": null, "pose": [-1.5, 0.75, 3.0], "depth": null, "light": "ir", "age": [30]}}"#
    );
}

#[test]
fn a_value_keeps_its_bits_through_the_training_set() {
    let spec = every_kind().spec;
    let mut draw = Draws(0x0bad_5eed);
    let rows: Vec<manifest::Row> = (0..4000)
        .map(|i| manifest::Row {
            image: format!("{i}.jpg"),
            split: "train".into(),
            labels: vec![
                Label::Masked,
                Label::Values(vec![draw.any_f32(), draw.any_f32()]),
                Label::Values(vec![draw.any_f32(), draw.any_f32(), draw.any_f32()]),
                Label::Values(vec![draw.any_f32()]),
                Label::Class(i % 3),
            ],
            other_labels: Default::default(),
            extra: Default::default(),
        })
        .collect();
    let again = manifest::read(&spec, &manifest::write(&spec, &rows).unwrap()).unwrap();
    let bits = |rows: &[manifest::Row]| -> Vec<u32> {
        rows.iter()
            .flat_map(|r| r.labels.iter().filter_map(Label::values).flatten())
            .map(|x| x.to_bits())
            .collect()
    };
    assert_eq!(bits(&again), bits(&rows));
    assert_eq!(bits(&rows).len(), 4000 * 6);
}

#[test]
fn a_label_a_head_cannot_take_is_refused_with_its_line() {
    let spec = every_kind().spec;
    let good = ROWS.lines().next().unwrap();
    let labels = r#""eyes": "open", "gaze": [12.5, -3.25], "pose": [0.1, -0.0, 1e-7], "depth": [2.0], "light": "day""#;
    assert!(good.contains(labels));
    let cases = [
        (
            r#""pose": [0.1, -0.0, 1e-7]"#,
            r#""pose": 2"#,
            r#"head "pose" gives 3 values: its label is a list of them, or null, not 2"#,
        ),
        (
            r#""pose": [0.1, -0.0, 1e-7]"#,
            r#""pose": "open""#,
            r#"head "pose" gives 3 values"#,
        ),
        (
            r#""pose": [0.1, -0.0, 1e-7]"#,
            r#""pose": [0.1, 0.2]"#,
            r#"head "pose" gives 3 values, and its label has 2"#,
        ),
        (
            r#""pose": [0.1, -0.0, 1e-7]"#,
            r#""pose": [0.1, 0.2, 0.3, 0.4]"#,
            r#"head "pose" gives 3 values, and its label has 4"#,
        ),
        (
            r#""gaze": [12.5, -3.25]"#,
            r#""gaze": 5"#,
            r#"head "gaze" gives 2 values"#,
        ),
        (
            r#""gaze": [12.5, -3.25]"#,
            r#""gaze": [12.5]"#,
            r#"head "gaze" gives 2 values, and its label has 1"#,
        ),
        (
            r#""pose": [0.1, -0.0, 1e-7]"#,
            r#""pose": [1e39, 0, 0]"#,
            "1e+39 is not a value an f32 holds finitely",
        ),
        (
            r#""pose": [0.1, -0.0, 1e-7]"#,
            r#""pose": [0.1, "x", 0]"#,
            r#""x" is not a value"#,
        ),
        (
            r#""eyes": "open""#,
            r#""eyes": [0, 1]"#,
            r#"head "eyes" is a class head"#,
        ),
        (
            r#""eyes": "open""#,
            r#""eyes": 2"#,
            r#"head "eyes" has 2 classes, and its label is class 2"#,
        ),
        (
            r#""eyes": "open""#,
            r#""eyes": -1"#,
            r#"head "eyes" has 2 classes, and its label is class -1"#,
        ),
        (
            r#""eyes": "open""#,
            r#""eyes": "half""#,
            r#"head "eyes" has no class "half""#,
        ),
        (
            r#""pose": [0.1, -0.0, 1e-7], "#,
            "",
            r#"no label for head "pose""#,
        ),
        (r#""split": "train", "#, "", "no split"),
        (
            r#""labels": {"#,
            r#""labels": 3, "x": {"#,
            "labels is not an object",
        ),
    ];
    for (old, new, why) in cases {
        let bad = good.replace(old, new);
        assert_ne!(bad, good, "{old}");
        // Two good rows and a blank line before it: the bad row is on line 4.
        let text = format!("{good}\n{good}\n\n{bad}\n{good}\n");
        let err = manifest::read(&spec, &text).unwrap_err();
        assert!(err.starts_with("line 4: "), "{err}");
        assert!(err.contains(why), "{err:?} does not say {why:?}");
    }
    let err = manifest::read(&spec, &format!("{good}\nnot json\n")).unwrap_err();
    assert!(err.starts_with("line 2: "), "{err}");
}

#[test]
fn a_prediction_is_written_as_each_head_answers() {
    let spec = model_json::parse(&one_head(
        r#"{"name": "pose", "kind": "regression", "dim": 2, "units": "rad"},
           {"name": "depth", "kind": "binned_regression", "dim": 1, "units": "m",
            "bins": {"start": 0, "width": 1, "count": 3}}"#,
    ))
    .unwrap()
    .spec;
    let p = Prediction::from_outputs(
        &spec,
        "a.jpg",
        &[&[0.0, 1.0], &[0.25, -0.5], &[0.0, 0.0, 0.0]],
    )
    .unwrap();
    // Equal logits: each bin a third, their centres 0.5, 1.5 and 2.5.
    assert_eq!(
        p.answers,
        [
            Answer::Class(1),
            Answer::Values(vec![0.25, -0.5]),
            Answer::Binned {
                values: vec![1.5],
                logits: vec![0.0; 3]
            }
        ]
    );
    let line = p.line(&spec).unwrap();
    assert_eq!(
        line,
        "{\"image\": \"a.jpg\", \"predicted\": {\"eyes\": \"closed\", \"pose\": [0.25, -0.5], \
         \"depth\": [1.5]}, \"logits\": {\"depth\": [[0.0, 0.0, 0.0]]}}\n"
    );
    assert_eq!(predictions::read(&spec, &line).unwrap(), [p]);
}

#[test]
fn predictions_of_every_kind_are_read_written_and_read_again_the_same() {
    let spec = every_kind().spec;
    let mut draw = Draws(0xfeed);
    let frames: Vec<Prediction> = (0..200)
        .map(|i| {
            let outputs: Vec<Vec<f32>> = spec
                .widths()
                .iter()
                .map(|&w| (0..w).map(|_| (draw.unit() * 20.0 - 10.0) as f32).collect())
                .collect();
            let outputs: Vec<&[f32]> = outputs.iter().map(Vec::as_slice).collect();
            Prediction::from_outputs(&spec, format!("{i}.jpg"), &outputs).unwrap()
        })
        .collect();
    // Each binned value is its expectation, in the bins' range.
    for p in &frames {
        let Answer::Binned { values, logits } = &p.answers[1] else {
            panic!("gaze is binned");
        };
        let OutputKind::BinnedRegression(_, bins) = &spec.outputs[1].kind else {
            unreachable!()
        };
        for (v, z) in values.iter().zip(logits.chunks(90)) {
            assert_eq!(*v, bins.expectation(z) as f32);
            assert!((-180.0..=176.0).contains(v), "{v}");
        }
    }
    let text = predictions::write(&spec, &frames).unwrap();
    let again = predictions::read(&spec, &text).unwrap();
    assert_eq!(again, frames);
    assert_eq!(predictions::write(&spec, &again).unwrap(), text);
}

#[test]
fn an_answer_a_head_cannot_give_is_refused_with_its_line() {
    let spec = model_json::parse(&one_head(
        r#"{"name": "pose", "kind": "regression", "dim": 2, "units": "rad"},
           {"name": "depth", "kind": "binned_regression", "dim": 1, "units": "m",
            "bins": {"start": 0, "width": 1, "count": 3}}"#,
    ))
    .unwrap()
    .spec;
    let good = r#"{"image": "a.jpg", "predicted": {"eyes": "closed", "pose": [0.25, -0.5], "depth": [1.5]}, "logits": {"depth": [[0.0, 0.0, 0.0]]}}"#;
    predictions::read(&spec, good).unwrap();
    let cases = [
        (
            r#""pose": [0.25, -0.5]"#,
            r#""pose": "open""#,
            r#"head "pose" gives 2 values: its answer is a list of them"#,
        ),
        (
            r#""pose": [0.25, -0.5]"#,
            r#""pose": [0.25]"#,
            r#"head "pose": its answer has 1 values, not 2"#,
        ),
        (
            r#""pose": [0.25, -0.5]"#,
            r#""pose": [0.25, -0.5, 1.0]"#,
            r#"head "pose": its answer has 3 values, not 2"#,
        ),
        (
            r#""pose": [0.25, -0.5]"#,
            r#""pose": [1e39, -0.5]"#,
            "1e+39 is not a value an f32 holds finitely",
        ),
        (
            r#""eyes": "closed""#,
            r#""eyes": 1"#,
            r#"head "eyes" is a class head: its answer is a class name"#,
        ),
        (
            r#""eyes": "closed""#,
            r#""eyes": "half""#,
            r#"head "eyes" has no class "half""#,
        ),
        (
            r#", "logits": {"depth": [[0.0, 0.0, 0.0]]}"#,
            "",
            r#"head "depth" is binned"#,
        ),
        (
            r#"[[0.0, 0.0, 0.0]]"#,
            "[[0.0, 0.0]]",
            "its logits per value has 2 values, not 3",
        ),
        (
            r#"[[0.0, 0.0, 0.0]]"#,
            "[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]",
            "are 2 lists, not 1, one per value",
        ),
        // An answer for a head the model does not have.
        (
            r#""depth": [1.5]}"#,
            r#""depth": [1.5], "tilt": [0.0]}"#,
            r#"predicted names "tilt", which is no head of the model"#,
        ),
        // Logits for a head that is not binned, and for no head at all.
        (
            r#""logits": {"depth": [[0.0, 0.0, 0.0]]}"#,
            r#""logits": {"depth": [[0.0, 0.0, 0.0]], "pose": [[0.25, -0.5]]}"#,
            r#"logits names "pose", which is no binned head of the model"#,
        ),
        (
            r#""logits": {"depth": [[0.0, 0.0, 0.0]]}"#,
            r#""logits": {"depth": [[0.0, 0.0, 0.0]], "tilt": [[0.0]]}"#,
            r#"logits names "tilt", which is no binned head of the model"#,
        ),
        // A key a row does not have: a score, say, that a later writer adds.
        (
            r#""image": "a.jpg", "#,
            r#""image": "a.jpg", "score": 0.9, "#,
            r#"a row has no key "score""#,
        ),
        (r#""image": "a.jpg", "#, "", "no image"),
        (
            r#""pose": [0.25, -0.5], "#,
            "",
            r#"no answer for head "pose""#,
        ),
    ];
    for (old, new, why) in cases {
        let bad = good.replace(old, new);
        assert_ne!(bad, good, "{old}");
        let err = predictions::read(&spec, &format!("{good}\n{bad}\n")).unwrap_err();
        assert!(err.starts_with("line 2: "), "{err}");
        assert!(err.contains(why), "{err:?} does not say {why:?}");
    }
    // An answer that is not finite is not written.
    let mut p = predictions::read(&spec, good).unwrap().remove(0);
    p.answers[1] = Answer::Values(vec![f32::NAN, 0.0]);
    assert!(p.line(&spec).unwrap_err().contains("NaN"));
}
