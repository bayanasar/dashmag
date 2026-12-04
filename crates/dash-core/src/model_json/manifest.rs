//! The training set: JSON lines, one frame a row, each frame's label for every head of the model.
//!
//! ```json
//! {"image": "frames/0001.jpg", "split": "train", "labels": {"eyes": "open", "gaze": [0.12, -0.3]}}
//! {"image": "frames/0002.jpg", "split": "val", "labels": {"eyes": 1, "gaze": null}}
//! ```
//!
//! `image` is a path relative to the set's root, `split` the split the frame is in, and `labels`
//! names every head of the model: a class head's label is its class, by name or by index in
//! logit order; a head of continuous values' label is a list of its `dim` values. `null` masks
//! the head on that frame. Labels of heads the model does not have and the row's other keys are
//! carried through, on purpose: a training set is the application's, shared by models of other
//! heads and by its own tools, and a model reads the part it trains on (the predictions, one
//! model's answers, refuse what they do not know instead). Blank lines are skipped.
//!
//! A label that does not fit its head is refused with the line it is on: a class head given a
//! list, a head of values given a class, a list of another length than `dim`, a value that is not
//! finite as an f32. [`write()`] writes rows back, a class by its name, as a reader of class heads
//! alone reads it, and reading what it writes gives the same rows, every value to the bit.

use super::{f32s_json, quoted};
use crate::{ModelSpec, OutputSpec};
use serde_json::{Map, Value};

/// One head's label on one frame.
#[derive(Debug, Clone, PartialEq)]
pub enum Label {
    /// `null`: the head is masked on this frame.
    Masked,
    /// A class head's class, its index in logit order.
    Class(usize),
    /// A head of continuous values' `dim` values.
    Values(Vec<f32>),
}

impl Label {
    /// The class, for a class head's label that is not masked.
    pub fn class(&self) -> Option<usize> {
        match self {
            Label::Class(c) => Some(*c),
            _ => None,
        }
    }

    /// The values, for a head of values' label that is not masked: the target the regression
    /// losses take.
    pub fn values(&self) -> Option<&[f32]> {
        match self {
            Label::Values(v) => Some(v),
            _ => None,
        }
    }
}

/// One frame of the training set.
#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    pub image: String,
    pub split: String,
    /// One per output of the model, in output order.
    pub labels: Vec<Label>,
    /// Labels of heads the model does not have, as written.
    pub other_labels: Map<String, Value>,
    /// The row's keys besides `image`, `split` and `labels`, as written.
    pub extra: Map<String, Value>,
}

/// `v` as output `o`'s label, or why it is not one.
pub fn label(o: &OutputSpec, v: &Value) -> Result<Label, String> {
    let name = &o.name;
    if v.is_null() {
        return Ok(Label::Masked);
    }
    let Some(q) = o.quantity() else {
        return match v {
            Value::String(c) => o
                .classes
                .iter()
                .position(|x| x == c)
                .map(Label::Class)
                .ok_or(format!("head {name:?} has no class {c:?}")),
            Value::Number(n) => match n.as_u64().map(usize::try_from) {
                Some(Ok(i)) if i < o.classes.len() => Ok(Label::Class(i)),
                _ => Err(format!(
                    "head {name:?} has {} classes, and its label is class {n}",
                    o.classes.len()
                )),
            },
            other => Err(format!(
                "head {name:?} is a class head: its label is a class name or index, or null, \
                 not {other}"
            )),
        };
    };
    let Value::Array(items) = v else {
        return Err(format!(
            "head {name:?} gives {} values: its label is a list of them, or null, not {v}",
            q.dim
        ));
    };
    if items.len() != q.dim {
        return Err(format!(
            "head {name:?} gives {} values, and its label has {}",
            q.dim,
            items.len()
        ));
    }
    items
        .iter()
        .map(|x| match x.as_f64().map(|f| f as f32) {
            Some(f) if f.is_finite() => Ok(f),
            _ => Err(format!(
                "head {name:?}: {x} is not a value an f32 holds finitely"
            )),
        })
        .collect::<Result<_, _>>()
        .map(Label::Values)
}

/// One line of the training set, without its line number.
pub fn row(spec: &ModelSpec, line: &str) -> Result<Row, String> {
    let Value::Object(mut extra) = serde_json::from_str(line).map_err(|e| e.to_string())? else {
        return Err("a row is an object".into());
    };
    let mut text = |k: &str| match extra.remove(k) {
        Some(Value::String(s)) => Ok(s),
        Some(other) => Err(format!("{k} is not a string: {other}")),
        None => Err(format!("no {k}")),
    };
    let (image, split) = (text("image")?, text("split")?);
    let mut other_labels = match extra.remove("labels") {
        Some(Value::Object(l)) => l,
        Some(other) => return Err(format!("labels is not an object: {other}")),
        None => return Err("no labels".into()),
    };
    let labels = spec
        .outputs
        .iter()
        .map(|o| {
            let v = other_labels
                .remove(&o.name)
                .ok_or(format!("no label for head {:?}", o.name))?;
            label(o, &v)
        })
        .collect::<Result<_, _>>()?;
    Ok(Row {
        image,
        split,
        labels,
        other_labels,
        extra,
    })
}

/// Every row of a training set, in file order; a row that does not fit `spec` is refused with
/// its line number, counted from 1.
pub fn read(spec: &ModelSpec, text: &str) -> Result<Vec<Row>, String> {
    text.lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
        .map(|(i, line)| row(spec, line).map_err(|e| format!("line {}: {e}", i + 1)))
        .collect()
}

impl Row {
    /// The row as one line of the training set, its newline included.
    pub fn line(&self, spec: &ModelSpec) -> Result<String, String> {
        if self.labels.len() != spec.outputs.len() {
            return Err(format!(
                "{} labels for a model with {} outputs",
                self.labels.len(),
                spec.outputs.len()
            ));
        }
        let mut labels = Vec::new();
        for (o, l) in spec.outputs.iter().zip(&self.labels) {
            let written = match (l, o.quantity()) {
                (Label::Masked, _) => "null".to_string(),
                (Label::Class(c), None) => quoted(o.classes.get(*c).ok_or(format!(
                    "head {:?} has {} classes, and the label is class {c}",
                    o.name,
                    o.classes.len()
                ))?),
                (Label::Values(v), Some(q)) if v.len() == q.dim => {
                    if let Some(x) = v.iter().find(|x| !x.is_finite()) {
                        return Err(format!("head {:?}: the label holds {x}", o.name));
                    }
                    f32s_json(v)
                }
                (l, _) => return Err(format!("head {:?} cannot take the label {l:?}", o.name)),
            };
            labels.push(format!("{}: {written}", quoted(&o.name)));
        }
        for (k, v) in &self.other_labels {
            if spec.outputs.iter().any(|o| o.name == *k) {
                return Err(format!("head {k:?} is labelled twice"));
            }
            labels.push(format!("{}: {v}", quoted(k)));
        }
        let mut fields = vec![
            format!("\"image\": {}", quoted(&self.image)),
            format!("\"split\": {}", quoted(&self.split)),
            format!("\"labels\": {{{}}}", labels.join(", ")),
        ];
        for (k, v) in &self.extra {
            if ["image", "split", "labels"].contains(&k.as_str()) {
                return Err(format!("{k:?} is a row's own key, not an extra one"));
            }
            fields.push(format!("{}: {v}", quoted(k)));
        }
        Ok(format!("{{{}}}\n", fields.join(", ")))
    }
}

/// The rows as a training set, which [`read`] reads back to them.
pub fn write(spec: &ModelSpec, rows: &[Row]) -> Result<String, String> {
    rows.iter().map(|r| r.line(spec)).collect()
}
