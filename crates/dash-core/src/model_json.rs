//! `model.json`: what a model's outputs mean, written by whoever trained it; and beside it the
//! training set it was trained on ([`manifest`]) and the answers it gave ([`predictions`]).
//!
//! ```json
//! {
//!   "arch": "mobilenet_v3_small",
//!   "heads": ["time_of_day", "weather"],
//!   "classes": {"time_of_day": ["daytime", "night", "dawn_dusk"],
//!               "weather": ["clear", "overcast", "rainy"]},
//!   "undefined_when": {"weather": {"time_of_day": "night"}},
//!   "input": [1, 3, 224, 224],
//!   "preprocessing": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
//!   "calibration_applied": {"head": "weather", "class": "rainy", "shift": 0.5,
//!                           "folded_into": "heads.1.bias"}
//! }
//! ```
//!
//! `heads` gives the output order and `classes` each class head's classes in logit order.
//! `undefined_when` maps an output to the conditions under which it means nothing: any one
//! of them holding, the output is undefined; a condition is on a class head. `arch` is needed
//! only by a backend that builds the model from code. `input` and `preprocessing` are defaults
//! for `--shape`, `--mean` and `--std`. `calibration_applied` is a record of a shift already
//! folded into the weights: it is printed, never applied. Other keys are ignored.
//!
//! A head is a class head unless it says otherwise: an entry of `heads` is its name, or an
//! object naming it with its `kind`, `class` (the default), `regression` or
//! `binned_regression`. A head of continuous values says how many values it gives, `dim`, in
//! what `units` (printed, never converted), and may name each value; a binned head adds its
//! bins, the binned loss's own data ([`Bins`]), as `start`, `width` and `count` or as `edges`,
//! with `value` `centre` (the default) or `lower_edge`:
//!
//! ```json
//! {
//!   "heads": ["eyes",
//!             {"name": "gaze", "kind": "binned_regression", "dim": 2, "units": "deg",
//!              "names": ["yaw", "pitch"],
//!              "bins": {"start": -180, "width": 4, "count": 90, "value": "lower_edge"}},
//!             {"name": "head_pose", "kind": "regression", "dim": 3, "units": "rad"}],
//!   "classes": {"eyes": ["open", "closed"]},
//!   "undefined_when": {"gaze": {"eyes": "closed"}},
//!   "input": [1, 3, 224, 224],
//!   "preprocessing": {"channels": 1, "replicate": true,
//!                     "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}
//! }
//! ```
//!
//! A regression head has `dim` outputs, its values; a binned head `dim × K`, the first value's
//! `K` bins first, and gives for each value the expectation over its bins ([`Bins::expectation`]).
//! A head object with a key it does not know is refused: a misspelt `units` would otherwise be
//! read as no units.
//!
//! `preprocessing.channels` is the image's, 3 (RGB, the default) or 1 (gray, as Pillow's
//! `convert("L")` gives it, or one channel of infrared); with `replicate` the one channel is
//! copied to three, for a backbone trained on RGB. `mean` and `std` have one value per channel
//! the model is fed, and `input`'s second dimension, when it has four, is that count.
//!
//! [`Description::to_json`] writes a description back, and reading what it writes gives the same
//! description: every number to the bit.

pub mod manifest;
pub mod predictions;

use crate::{Bins, Edges, ModelSpec, OutputKind, OutputSpec, Quantity, UndefinedWhen};
use dash_contract::regression::BinValue;
use serde_json::{Map, Value};
use std::fmt::Write as _;

#[derive(Debug, Clone, PartialEq)]
pub struct Description {
    pub spec: ModelSpec,
    pub input: Option<Vec<usize>>,
    /// The image's channels, 3 or 1.
    pub channels: usize,
    /// A one-channel image is copied to three channels before the model.
    pub replicate: bool,
    /// One per channel the model is fed ([`Description::input_channels`]).
    pub mean: Option<Vec<f32>>,
    pub std: Option<Vec<f32>>,
    /// As written, compact.
    pub calibration_applied: Option<String>,
}

impl Description {
    /// How many channels the model is fed: the image's, or three when one is replicated.
    pub fn input_channels(&self) -> usize {
        if self.replicate { 3 } else { self.channels }
    }

    /// The description as `model.json`, which [`parse`] reads back to `self`. A class head is
    /// written as its name, as a reader of class heads alone reads it. A description [`parse`]
    /// would refuse is refused here, with its reason.
    ///
    /// It writes what a [`Description`] holds and nothing else: the keys [`parse`] passes over,
    /// such as `entry_point` or `preprocessing.resize`, do not come back. An application that
    /// reads a description, changes it and writes it keeps those keys itself.
    pub fn to_json(&self) -> Result<String, String> {
        let q = |s: &str| quoted(s);
        let mut fields: Vec<String> = Vec::new();
        if !self.spec.arch.is_empty() {
            fields.push(format!("\"arch\": {}", q(&self.spec.arch)));
        }
        let heads: Vec<String> = self.spec.outputs.iter().map(head_json).collect();
        fields.push(format!("\"heads\": [{}]", heads.join(",\n            ")));
        let classes: Vec<String> = self
            .spec
            .outputs
            .iter()
            .filter(|o| o.kind == OutputKind::Class)
            .map(|o| format!("{}: {}", q(&o.name), strings_json(&o.classes)))
            .collect();
        fields.push(format!(
            "\"classes\": {{{}}}",
            classes.join(",\n              ")
        ));
        if !self.spec.undefined_when.is_empty() {
            // Grouped by output, in the order the outputs first appear.
            let mut outputs: Vec<(&str, Vec<String>)> = Vec::new();
            for c in &self.spec.undefined_when {
                let cond = format!("{}: {}", q(&c.when), q(&c.is));
                match outputs.iter_mut().find(|(o, _)| *o == c.output) {
                    Some((_, conds)) => conds.push(cond),
                    None => outputs.push((&c.output, vec![cond])),
                }
            }
            let outputs: Vec<String> = outputs
                .iter()
                .map(|(o, conds)| format!("{}: {{{}}}", q(o), conds.join(", ")))
                .collect();
            fields.push(format!("\"undefined_when\": {{{}}}", outputs.join(", ")));
        }
        if let Some(input) = &self.input {
            let dims: Vec<String> = input.iter().map(usize::to_string).collect();
            fields.push(format!("\"input\": [{}]", dims.join(", ")));
        }
        let mut pre: Vec<String> = Vec::new();
        if self.channels != 3 {
            pre.push(format!("\"channels\": {}", self.channels));
        }
        if self.replicate {
            pre.push("\"replicate\": true".into());
        }
        for (key, v) in [("mean", &self.mean), ("std", &self.std)] {
            if let Some(v) = v {
                pre.push(format!("\"{key}\": {}", f32s_json(v)));
            }
        }
        if !pre.is_empty() {
            fields.push(format!("\"preprocessing\": {{{}}}", pre.join(", ")));
        }
        if let Some(c) = &self.calibration_applied {
            fields.push(format!("\"calibration_applied\": {c}"));
        }
        let text = format!("{{\n  {}\n}}\n", fields.join(",\n  "));
        parse(&text).map_err(|e| format!("not a description model.json can hold: {e}"))?;
        Ok(text)
    }
}

/// `s` as a JSON string.
pub(crate) fn quoted(s: &str) -> String {
    serde_json::to_string(s).expect("a string is JSON")
}

fn strings_json(v: &[String]) -> String {
    let v: Vec<String> = v.iter().map(|s| quoted(s)).collect();
    format!("[{}]", v.join(", "))
}

/// An f32 as JSON, in the fewest digits that read back to its bits (`-0.0` keeps its sign).
/// Not finite is the caller's to refuse.
pub(crate) fn f32_json(x: f32) -> String {
    format!("{x:?}")
}

pub(crate) fn f32s_json(v: &[f32]) -> String {
    let v: Vec<String> = v.iter().map(|&x| f32_json(x)).collect();
    format!("[{}]", v.join(", "))
}

fn f64_json(x: f64) -> String {
    format!("{x:?}")
}

fn head_json(o: &OutputSpec) -> String {
    let (kind, q, bins) = match &o.kind {
        OutputKind::Class => return quoted(&o.name),
        OutputKind::Regression(q) => ("regression", q, None),
        OutputKind::BinnedRegression(q, bins) => ("binned_regression", q, Some(bins)),
    };
    let mut s = format!(
        "{{\"name\": {}, \"kind\": \"{kind}\", \"dim\": {}, \"units\": {}",
        quoted(&o.name),
        q.dim,
        quoted(&q.units)
    );
    if !q.names.is_empty() {
        let _ = write!(s, ", \"names\": {}", strings_json(&q.names));
    }
    if let Some(bins) = bins {
        let edges = match &bins.edges {
            Edges::Uniform {
                start,
                width,
                count,
            } => format!(
                "\"start\": {}, \"width\": {}, \"count\": {count}",
                f64_json(*start),
                f64_json(*width)
            ),
            Edges::Explicit(edges) => {
                let e: Vec<String> = edges.iter().map(|&x| f64_json(x)).collect();
                format!("\"edges\": [{}]", e.join(", "))
            }
        };
        let value = match bins.value {
            BinValue::Centre => "centre",
            BinValue::LowerEdge => "lower_edge",
        };
        let _ = write!(s, ", \"bins\": {{{edges}, \"value\": \"{value}\"}}");
    }
    s + "}"
}

fn strings(v: &Value, what: &str) -> Result<Vec<String>, String> {
    v.as_array()
        .ok_or(format!("{what} is not a list"))?
        .iter()
        .map(|s| {
            s.as_str()
                .map(str::to_string)
                .ok_or(format!("{what} holds a non-string"))
        })
        .collect()
}

fn floats(v: &Value, what: &str) -> Result<Vec<f32>, String> {
    v.as_array()
        .ok_or(format!("{what} is not a list"))?
        .iter()
        .map(|x| {
            x.as_f64()
                .map(|f| f as f32)
                .ok_or(format!("{what} holds a non-number"))
        })
        .collect()
}

fn number(v: &Value, what: &str) -> Result<f64, String> {
    v.as_f64().ok_or(format!("{what} is not a number"))
}

fn count(v: &Value, what: &str) -> Result<usize, String> {
    v.as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or(format!("{what} is not a count"))
}

/// The keys an object may have; another is refused.
fn known(o: &Map<String, Value>, keys: &[&str], what: &str) -> Result<(), String> {
    match o.keys().find(|k| !keys.contains(&k.as_str())) {
        Some(k) => Err(format!("{what} has no key {k:?} (it has {keys:?})")),
        None => Ok(()),
    }
}

fn bins(v: &Value, what: &str) -> Result<Bins, String> {
    let o = v.as_object().ok_or(format!("{what} is not an object"))?;
    known(o, &["start", "width", "count", "edges", "value"], what)?;
    let get = |k: &str| o.get(k).ok_or(format!("{what} has no {k:?}"));
    let edges = if let Some(edges) = o.get("edges") {
        if ["start", "width", "count"]
            .iter()
            .any(|k| o.contains_key(*k))
        {
            return Err(format!(
                "{what} has edges and start, width or count: one or the other"
            ));
        }
        Edges::Explicit(
            edges
                .as_array()
                .ok_or(format!("{what}.edges is not a list"))?
                .iter()
                .map(|e| number(e, &format!("{what}.edges")))
                .collect::<Result<_, _>>()?,
        )
    } else {
        Edges::Uniform {
            start: number(get("start")?, &format!("{what}.start"))?,
            width: number(get("width")?, &format!("{what}.width"))?,
            count: count(get("count")?, &format!("{what}.count"))?,
        }
    };
    let value = match o.get("value").map(|v| v.as_str()) {
        None | Some(Some("centre")) => BinValue::Centre,
        Some(Some("lower_edge")) => BinValue::LowerEdge,
        Some(_) => {
            return Err(format!(
                "{what}.value is \"centre\" or \"lower_edge\", not {}",
                o["value"]
            ));
        }
    };
    Ok(Bins { edges, value })
}

/// One entry of `heads`: its name, and its kind with what that kind needs, its classes aside.
fn head(v: &Value) -> Result<(String, OutputKind), String> {
    if let Some(name) = v.as_str() {
        return Ok((name.to_string(), OutputKind::Class));
    }
    let o = v
        .as_object()
        .ok_or(format!("a head is a name or an object, not {v}"))?;
    let name = o
        .get("name")
        .and_then(Value::as_str)
        .ok_or(format!("head {v} has no \"name\""))?
        .to_string();
    let what = format!("head {name:?}");
    let kind = o.get("kind").map(|k| k.as_str());
    let kind = match kind {
        None | Some(Some("class")) => {
            known(o, &["name", "kind"], &what)?;
            return Ok((name, OutputKind::Class));
        }
        Some(Some(k @ ("regression" | "binned_regression"))) => k,
        Some(_) => {
            return Err(format!(
                "{what}: kind is \"class\", \"regression\" or \"binned_regression\", not {}",
                o["kind"]
            ));
        }
    };
    let mut keys = vec!["name", "kind", "dim", "units", "names"];
    if kind == "binned_regression" {
        keys.push("bins");
    }
    known(o, &keys, &what)?;
    let q = Quantity {
        dim: count(
            o.get("dim").ok_or(format!("{what} has no \"dim\""))?,
            &format!("{what}: dim"),
        )?,
        units: o
            .get("units")
            .ok_or(format!("{what} has no \"units\" (\"\" for none)"))?
            .as_str()
            .ok_or(format!("{what}: units is not a string"))?
            .to_string(),
        names: match o.get("names") {
            None => Vec::new(),
            Some(n) => strings(n, &format!("names of {what}"))?,
        },
    };
    Ok(match kind {
        "regression" => (name, OutputKind::Regression(q)),
        _ => {
            let b = o.get("bins").ok_or(format!("{what} has no \"bins\""))?;
            let b = bins(b, &format!("bins of {what}"))?;
            (name, OutputKind::BinnedRegression(q, b))
        }
    })
}

pub fn parse(text: &str) -> Result<Description, String> {
    let j: Value = serde_json::from_str(text).map_err(|e| format!("not JSON: {e}"))?;
    let heads = j
        .get("heads")
        .ok_or("no \"heads\"")?
        .as_array()
        .ok_or("heads is not a list")?;
    let classes = j.get("classes").filter(|c| !c.is_null());
    let outputs = heads
        .iter()
        .map(|h| {
            let (name, kind) = head(h)?;
            let classes = match (&kind, classes.and_then(|c| c.get(&name))) {
                (OutputKind::Class, Some(c)) => strings(c, &format!("classes of {name:?}"))?,
                (OutputKind::Class, None) => return Err(format!("no classes for head {name:?}")),
                (_, Some(_)) => {
                    return Err(format!(
                        "head {name:?} gives continuous values and has no classes"
                    ));
                }
                (_, None) => Vec::new(),
            };
            Ok(OutputSpec {
                name,
                classes,
                kind,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let mut undefined_when = Vec::new();
    if let Some(u) = j.get("undefined_when").filter(|u| !u.is_null()) {
        for (output, conds) in u.as_object().ok_or("undefined_when is not an object")? {
            for (when, is) in conds
                .as_object()
                .ok_or(format!("undefined_when of {output:?} is not an object"))?
            {
                let is = is.as_str().ok_or(format!(
                    "undefined_when of {output:?}: {when:?} is not a class name"
                ))?;
                undefined_when.push(UndefinedWhen {
                    output: output.clone(),
                    when: when.clone(),
                    is: is.to_string(),
                });
            }
        }
    }
    let spec = ModelSpec {
        arch: j
            .get("arch")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
        outputs,
        undefined_when,
    };
    // An output no model can have, or a condition naming an output or a class the model lacks,
    // which would never fire: found now, not on the frame where it should have.
    spec.check().map_err(|e| e.to_string())?;

    let input = match j.get("input").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => Some(
            v.as_array()
                .ok_or("input is not a list")?
                .iter()
                .map(|d| {
                    d.as_u64()
                        .map(|d| d as usize)
                        .ok_or("input holds a non-integer")
                })
                .collect::<Result<Vec<_>, _>>()?,
        ),
    };
    let pre = j.get("preprocessing");
    let field = |k: &str| pre.and_then(|p| p.get(k)).filter(|v| !v.is_null());
    let channels = match field("channels") {
        None => 3,
        Some(c) => match c.as_u64() {
            Some(c @ (1 | 3)) => c as usize,
            _ => return Err(format!("preprocessing.channels is 1 or 3, not {c}")),
        },
    };
    let replicate = match field("replicate") {
        None => false,
        Some(r) => r
            .as_bool()
            .ok_or(format!("preprocessing.replicate is true or false, not {r}"))?,
    };
    if replicate && channels != 1 {
        return Err("preprocessing.replicate copies one channel to three: channels is 1".into());
    }
    let mut d = Description {
        spec,
        input,
        channels,
        replicate,
        mean: None,
        std: None,
        calibration_applied: j
            .get("calibration_applied")
            .filter(|v| !v.is_null())
            .map(Value::to_string),
    };
    let fed = d.input_channels();
    let per_channel = |k: &str| -> Result<Option<Vec<f32>>, String> {
        let Some(v) = field(k) else { return Ok(None) };
        let what = format!("preprocessing.{k}");
        let v = floats(v, &what)?;
        if v.len() != fed {
            return Err(format!(
                "{what} needs {fed} values, one per channel the model is fed, has {}",
                v.len()
            ));
        }
        Ok(Some(v))
    };
    d.mean = per_channel("mean")?;
    d.std = per_channel("std")?;
    if let Some(&[_, c, _, _]) = d.input.as_deref()
        && c != fed
    {
        return Err(format!(
            "input has {c} channels, and the preprocessing feeds the model {fed}"
        ));
    }
    Ok(d)
}

#[cfg(test)]
mod tests {
    use super::*;

    const V1_SHAPE: &str = r#"{
        "heads": ["time_of_day", "weather"],
        "classes": {"time_of_day": ["daytime", "night", "dawn_dusk"],
                    "weather": ["clear", "overcast", "rainy"]},
        "undefined_when": {"weather": {"time_of_day": "night"}},
        "input": [1, 3, 224, 224],
        "entry_point": "ignored",
        "preprocessing": {"resize": "described, not read", "mean": [0.485, 0.456, 0.406],
                          "std": [0.229, 0.224, 0.225]},
        "calibration_applied": null
    }"#;

    #[test]
    fn reads_the_trainers_description() {
        let d = parse(V1_SHAPE).unwrap();
        assert_eq!(d.spec.arch, "");
        assert_eq!(d.spec.widths(), [3, 3]);
        assert_eq!(d.spec.undefined(&[1, 0]).unwrap(), [false, true]);
        assert_eq!(d.input.as_deref(), Some(&[1, 3, 224, 224][..]));
        assert_eq!(d.std.as_deref(), Some(&[0.229, 0.224, 0.225][..]));
        assert_eq!((d.channels, d.replicate), (3, false));
        assert!(d.calibration_applied.is_none());
    }

    #[test]
    fn a_value_is_written_in_the_fewest_digits_that_keep_its_bits() {
        assert_eq!(f32_json(0.1), "0.1");
        assert_eq!(f32_json(-0.0), "-0.0");
        assert_eq!(f32_json(1.0), "1.0");
        assert_eq!(f32_json(1e-7), "1e-7");
        assert_eq!(f64_json(0.1 + 0.2), "0.30000000000000004");
        assert_eq!(f64_json(-180.0), "-180.0");
    }

    #[test]
    fn a_condition_that_could_never_fire_is_an_error() {
        let bad = V1_SHAPE.replace(r#""time_of_day": "night""#, r#""time_of_day": "midnight""#);
        assert!(parse(&bad).unwrap_err().contains("midnight"));
        let bad = V1_SHAPE.replace(r#""weather": ["clear""#, r#""sky": ["clear""#);
        assert!(parse(&bad).unwrap_err().contains("weather"));
    }
}
