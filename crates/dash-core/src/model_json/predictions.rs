//! A model's answers: JSON lines, one frame a row, each head's answer in the model's head order.
//!
//! ```json
//! {"image": "a.jpg", "predicted": {"eyes": "open", "pose": [0.1, -0.25, 0.0]}}
//! ```
//!
//! and from a model with a binned head, `gaze`, of two values over three bins each (one line in
//! the file, broken here):
//!
//! ```json
//! {"image": "b.jpg", "predicted": {"eyes": "open", "gaze": [12.5, -3.25]},
//!  "logits": {"gaze": [[-1.5, 0.25, 3.0], [0.5, 2.0, -0.75]]}}
//! ```
//!
//! A class head's answer is its top class, by name. A regression head's is its `dim` values; a
//! binned head's is the expectation of each value over its bins ([`crate::Bins::expectation`]),
//! and the row has a `logits` key, only when the model has a binned head, with each binned
//! head's logits, one list of `K` per value. A model of class heads alone writes the rows
//! byte for byte as they were written before heads of values were: `image`, then `predicted`.
//!
//! [`read`] reads them back, refusing with its line number a row that does not fit the model:
//! one with a key it does not have, an answer for a head the model does not have, or logits for a
//! head that is not binned. Where the training set carries what it does not know through
//! ([`super::manifest`]), the predictions refuse it, on purpose: they are one model's answers,
//! read to score them against its description, and a key that description does not account for
//! means the file is another model's or another writer's, whose answers would be scored as these.
//! A writer that adds a key (a score, a time) makes this reader refuse its files until the reader
//! learns the key.

use super::{f32s_json, quoted};
use crate::{ModelSpec, OutputKind, OutputSpec, argmax};
use serde_json::{Map, Value};

/// One head's answer on one frame.
#[derive(Debug, Clone, PartialEq)]
pub enum Answer {
    /// A class head's top class, its index in logit order.
    Class(usize),
    /// A regression head's values.
    Values(Vec<f32>),
    /// A binned head's values, each the expectation over its bins, and its logits, `dim × K`,
    /// the first value's `K` first.
    Binned { values: Vec<f32>, logits: Vec<f32> },
}

/// One frame's answers, one per output of the model in output order.
#[derive(Debug, Clone, PartialEq)]
pub struct Prediction {
    pub image: String,
    pub answers: Vec<Answer>,
}

impl Prediction {
    /// The answers a model's outputs on one frame give, one slice per output as wide as
    /// [`ModelSpec::widths`] says: a class head's top logit (the first of equal ones), a
    /// regression head's values, a binned head's expectations over its bins, evaluated in f64
    /// and rounded to f32.
    pub fn from_outputs(
        spec: &ModelSpec,
        image: impl Into<String>,
        outputs: &[&[f32]],
    ) -> Result<Self, String> {
        if outputs.len() != spec.outputs.len() {
            return Err(format!(
                "{} outputs for a model with {}",
                outputs.len(),
                spec.outputs.len()
            ));
        }
        let answers = spec
            .outputs
            .iter()
            .zip(outputs)
            .map(|(o, &out)| {
                o.check().map_err(|e| e.to_string())?;
                if out.len() != o.width() {
                    return Err(format!(
                        "head {:?} has {} logits, not {}",
                        o.name,
                        o.width(),
                        out.len()
                    ));
                }
                Ok(match &o.kind {
                    OutputKind::Class => Answer::Class(
                        argmax(out)
                            .map_err(|e| format!("head {:?}: {e}", o.name))?
                            .0,
                    ),
                    OutputKind::Regression(_) => Answer::Values(out.to_vec()),
                    OutputKind::BinnedRegression(_, bins) => Answer::Binned {
                        values: out
                            .chunks(bins.count())
                            .map(|z| bins.expectation(z) as f32)
                            .collect(),
                        logits: out.to_vec(),
                    },
                })
            })
            .collect::<Result<_, _>>()?;
        Ok(Prediction {
            image: image.into(),
            answers,
        })
    }

    /// The frame as one line of predictions, its newline included.
    pub fn line(&self, spec: &ModelSpec) -> Result<String, String> {
        if self.answers.len() != spec.outputs.len() {
            return Err(format!(
                "{} answers for a model with {} outputs",
                self.answers.len(),
                spec.outputs.len()
            ));
        }
        let finite = |o: &OutputSpec, v: &[f32]| match v.iter().find(|x| !x.is_finite()) {
            Some(x) => Err(format!("head {:?}: the answer holds {x}", o.name)),
            None => Ok(()),
        };
        let (mut predicted, mut logits) = (Vec::new(), Vec::new());
        for (o, a) in spec.outputs.iter().zip(&self.answers) {
            o.check().map_err(|e| e.to_string())?;
            let written = match (&o.kind, a) {
                (OutputKind::Class, Answer::Class(c)) => quoted(
                    o.classes
                        .get(*c)
                        .ok_or(format!("head {:?} has no class {c}", o.name))?,
                ),
                (OutputKind::Regression(q), Answer::Values(v)) if v.len() == q.dim => {
                    finite(o, v)?;
                    f32s_json(v)
                }
                (OutputKind::BinnedRegression(q, bins), Answer::Binned { values, logits: z })
                    if values.len() == q.dim && z.len() == o.width() =>
                {
                    finite(o, values)?;
                    finite(o, z)?;
                    let per_value: Vec<String> = z.chunks(bins.count()).map(f32s_json).collect();
                    logits.push(format!("{}: [{}]", quoted(&o.name), per_value.join(", ")));
                    f32s_json(values)
                }
                (_, a) => return Err(format!("head {:?} cannot give the answer {a:?}", o.name)),
            };
            predicted.push(format!("{}: {written}", quoted(&o.name)));
        }
        let mut line = format!(
            "{{\"image\": {}, \"predicted\": {{{}}}",
            quoted(&self.image),
            predicted.join(", ")
        );
        if !logits.is_empty() {
            line += &format!(", \"logits\": {{{}}}", logits.join(", "));
        }
        Ok(line + "}\n")
    }
}

/// The frames as predictions, which [`read`] reads back to them.
pub fn write(spec: &ModelSpec, predictions: &[Prediction]) -> Result<String, String> {
    predictions.iter().map(|p| p.line(spec)).collect()
}

fn values(o: &OutputSpec, v: Option<&Value>, dim: usize, what: &str) -> Result<Vec<f32>, String> {
    let name = &o.name;
    let Some(Value::Array(items)) = v else {
        return Err(format!(
            "head {name:?} gives {dim} values: its {what} is a list of them, not {}",
            v.map_or("missing".into(), Value::to_string)
        ));
    };
    if items.len() != dim {
        return Err(format!(
            "head {name:?}: its {what} has {} values, not {dim}",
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
        .collect()
}

/// One line of predictions, without its line number.
pub fn prediction(spec: &ModelSpec, line: &str) -> Result<Prediction, String> {
    let Value::Object(mut row) = serde_json::from_str(line).map_err(|e| e.to_string())? else {
        return Err("a row is an object".into());
    };
    let image = match row.remove("image") {
        Some(Value::String(s)) => s,
        _ => return Err("no image".into()),
    };
    let mut object = |k: &str| match row.remove(k) {
        Some(Value::Object(m)) => Ok(m),
        None => Ok(Map::new()),
        Some(other) => Err(format!("{k} is not an object: {other}")),
    };
    let (mut predicted, mut logits) = (object("predicted")?, object("logits")?);
    if let Some(k) = row.keys().next() {
        return Err(format!("a row has no key {k:?}"));
    }
    let answers = spec
        .outputs
        .iter()
        .map(|o| {
            let v = predicted
                .remove(&o.name)
                .ok_or(format!("no answer for head {:?}", o.name))?;
            Ok(match &o.kind {
                OutputKind::Class => match &v {
                    Value::String(c) => Answer::Class(
                        o.classes
                            .iter()
                            .position(|x| x == c)
                            .ok_or(format!("head {:?} has no class {c:?}", o.name))?,
                    ),
                    other => {
                        return Err(format!(
                            "head {:?} is a class head: its answer is a class name, not {other}",
                            o.name
                        ));
                    }
                },
                OutputKind::Regression(q) => Answer::Values(values(o, Some(&v), q.dim, "answer")?),
                OutputKind::BinnedRegression(q, bins) => {
                    let values = values(o, Some(&v), q.dim, "answer")?;
                    let Some(Value::Array(rows)) = logits.remove(&o.name) else {
                        return Err(format!(
                            "head {:?} is binned, and the row has no list of its logits",
                            o.name
                        ));
                    };
                    if rows.len() != q.dim {
                        return Err(format!(
                            "head {:?}: its logits are {} lists, not {}, one per value",
                            o.name,
                            rows.len(),
                            q.dim
                        ));
                    }
                    let mut z = Vec::with_capacity(o.width());
                    for r in &rows {
                        z.extend(self::values(o, Some(r), bins.count(), "logits per value")?);
                    }
                    Answer::Binned { values, logits: z }
                }
            })
        })
        .collect::<Result<_, String>>()?;
    if let Some(k) = predicted.keys().next() {
        return Err(format!(
            "predicted names {k:?}, which is no head of the model"
        ));
    }
    if let Some(k) = logits.keys().next() {
        return Err(format!(
            "logits names {k:?}, which is no binned head of the model"
        ));
    }
    Ok(Prediction { image, answers })
}

/// Every row of a predictions file, in file order; a row that does not fit `spec` is refused
/// with its line number, counted from 1.
pub fn read(spec: &ModelSpec, text: &str) -> Result<Vec<Prediction>, String> {
    text.lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
        .map(|(i, line)| prediction(spec, line).map_err(|e| format!("line {}: {e}", i + 1)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The writer's own test before heads of values, its expected text unchanged: a model of
    /// class heads alone is written byte for byte as it was.
    #[test]
    fn each_frame_is_written_with_its_own_classes_in_the_models_head_order() {
        let spec = ModelSpec {
            arch: "mobilenet_v3_small".into(),
            outputs: vec![
                OutputSpec::class("zone", &["x", "y", "z"]),
                OutputSpec::class("angle", &["p", "q"]),
            ],
            undefined_when: Vec::new(),
        };
        let frames = [("a.jpg", 2, 0), ("b \"1\".jpg", 0, 1), ("c.jpg", 1, 1)];
        let predictions: Vec<Prediction> = frames
            .iter()
            .map(|&(image, zone, angle)| Prediction {
                image: image.into(),
                answers: vec![Answer::Class(zone), Answer::Class(angle)],
            })
            .collect();
        let text = write(&spec, &predictions).unwrap();
        assert_eq!(
            text,
            "{\"image\": \"a.jpg\", \"predicted\": {\"zone\": \"z\", \"angle\": \"p\"}}\n\
             {\"image\": \"b \\\"1\\\".jpg\", \"predicted\": {\"zone\": \"x\", \"angle\": \"q\"}}\n\
             {\"image\": \"c.jpg\", \"predicted\": {\"zone\": \"y\", \"angle\": \"q\"}}\n"
        );
        assert_eq!(read(&spec, &text).unwrap(), predictions);
    }
}
