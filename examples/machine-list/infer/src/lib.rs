//! The list-of-machines recipe's inference job: ResNet-18's whole forward, from `dash-models`, as
//! one unit of a member program over `mag-mar` ([`units`]), and what the recipe needs around it:
//! images made the job's items as torchvision makes them ([`item`]), the job's graph ([`graph`]),
//! the unit run alone on one device for its standalone throughput ([`standalone`]), and the job's
//! throughput read from the pool's ledger ([`throughput`]).
//!
//! It is a crate of its own, kept with the recipe and not published, so that `mag-mar` carries
//! units of one `dash-mag` operation or module and depends on no model: a model's forward comes
//! into a pool as here, a program of one's own whose registry adds it.
//!
//! The unit, `resnet18` at version 1, holds one weight: torchvision's ResNet-18 ImageNet
//! checkpoint, the `.pth` file as torchvision publishes it (`resnet18-f37072fd.pth`, whose name
//! carries the first digits of its SHA-256), read with no model built; or the same tensors as a
//! safetensors file as `dash_models::ResNet::to_safetensors` writes it, torchvision's `fc` as
//! `heads.0`. Either is a blob by hash, fetched once by each member that runs a copy. Its input is
//! one `f32` tensor of shape `[N, 3, H, W]`, images normalised as the weights were trained, and its
//! output the logits, `[N, 1000]`, in eval mode: `dash_models::ResNet::forward`, on the device the
//! program was built for. It holds nothing from one item to the next, so a part of it is
//! replicable, and its copies share a job's items.

use std::path::Path;
use std::time::Instant;

use dash_mag::{DType, Tensor};
use dash_models::resnet::{Depth, ResNet};
use mag_by::{Blob, Dtype, Trust};
use mag_mar::unit::{self, HostTensor, Registry, Unit, UnitError, Value, Weight};

/// The unit's name, and its version.
pub const UNIT: &str = "resnet18";
pub const VERSION: u32 = 1;

/// The classes of torchvision's ImageNet checkpoint: the width of its one head.
pub const CLASSES: usize = 1000;

/// The side of the square an image is cropped to, and the side of it resized to first, as
/// torchvision's ImageNet transform for ResNet-18 has them.
pub const CROP: usize = 224;
pub const RESIZE: usize = 256;

/// Whether this build runs units over tensors: built with `flex`, `cuda`, `rocm` or `mlx`.
pub const BACKEND: bool = cfg!(any(
    feature = "flex",
    feature = "cuda",
    feature = "rocm",
    feature = "mlx"
));

/// The units the program carries: `mag-mar`'s own, and `resnet18`.
pub fn units() -> Registry {
    let mut units = Registry::builtin();
    units.register(UNIT, VERSION, Forward::make);
    units
}

/// The weight's bytes as safetensors in `dash-models`' names: a `.pth` file (a zip archive, as
/// torch saves one) read with no model built, its `fc` renamed `heads.0`; anything else read as it
/// is, for `ResNet::from_safetensors` to take or refuse.
pub fn weight_bytes(path: &Path) -> Result<Vec<u8>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if bytes.starts_with(b"PK\x03\x04") {
        dash_models::pytorch::to_safetensors(path, None, &[(r"^fc\.", "heads.0.")])
    } else {
        Ok(bytes)
    }
}

/// ResNet-18 from the weight at `path`, as the unit holds it.
pub fn model(path: &Path) -> Result<ResNet, String> {
    let bytes = weight_bytes(path)?;
    ResNet::from_safetensors(Depth::R18, &[CLASSES], &bytes).map_err(|e| e.0)
}

/// `resnet18`, version 1: the model, on the device.
struct Forward {
    model: ResNet,
}

impl Forward {
    fn make(weights: &[Weight<'_>]) -> Result<Box<dyn Unit>, UnitError> {
        let [weight] = weights else {
            return Err(UnitError::Weights {
                unit: UNIT,
                holds: 1,
                given: weights.len(),
            });
        };
        let model = model(weight.path).map_err(|why| UnitError::Weight {
            unit: UNIT,
            index: 0,
            why: format!("the blob {}: {why}", weight.blob.hash),
        })?;
        Ok(Box::new(Forward { model }))
    }
}

impl Unit for Forward {
    fn step(&mut self, inputs: &[Value]) -> Result<Vec<Value>, UnitError> {
        let (x, _) = unit::one_f32(UNIT, inputs)?;
        let shape: Vec<usize> = x.shape.iter().map(|&d| d as usize).collect();
        if !matches!(shape.as_slice(), &[n, 3, h, w] if n > 0 && h > 0 && w > 0) {
            return Err(UnitError::Input {
                unit: UNIT,
                index: 0,
                why: format!(
                    "its shape {:?} is not [N, 3, H, W], none of them 0",
                    x.shape
                ),
            });
        }
        let device = |e: dash_mag::Error| UnitError::Device {
            unit: UNIT,
            why: e.0,
        };
        let x = Tensor::from_bytes(&x.bytes, &shape, DType::F32).map_err(device)?;
        let mut logits = self.model.forward(&x).map_err(device)?;
        let y = logits.remove(0);
        Ok(vec![Value::Host(HostTensor {
            dtype: Dtype::F32,
            shape: y.shape().iter().map(|&d| d as u64).collect(),
            bytes: y.to_bytes().map_err(device)?,
        })])
    }
}

/// `sha256:` and the 64 lowercase hexadecimal digits of the SHA-256 of `bytes`: a blob's hash,
/// as the graph names it.
pub fn hash(bytes: &[u8]) -> String {
    let digest = ring::digest::digest(&ring::digest::SHA256, bytes);
    let hex: String = digest.as_ref().iter().map(|b| format!("{b:02x}")).collect();
    format!("sha256:{hex}")
}

/// The blob of a file's bytes, kept at `site`.
pub fn blob(bytes: &[u8]) -> Blob {
    Blob {
        hash: hash(bytes),
        bytes: bytes.len() as u64,
        keep: Trust::Site,
    }
}

/// The job's graph, `job`: the input `images`, each item `item_bytes` of `f32`, into `resnet18`,
/// replicable, holding `weight`, whose output, `[1, 1000]` logits, is the job's result.
pub fn graph(job: &str, weight: &Blob, item_bytes: u64) -> serde_json::Value {
    serde_json::json!({
        "format": "mag-graph",
        "version": 2,
        "job": { "name": job, "priority": 1 },
        "inputs": [{ "name": "images", "bytes": item_bytes, "keep": "site" }],
        "parts": [{
            "name": UNIT,
            "unit": { "name": UNIT, "version": VERSION },
            "mark": "replicable",
            "step": "item",
            // The weights, 47 MB, and what a forward at 224 by 224 holds besides, with room.
            "memory_bytes": 512u64 << 20,
            "weights": [weight],
            "tolerance": "f32"
        }],
        "chains": [],
        "edges": [
            { "from": "images", "to": UNIT, "dtype": "f32", "bytes": item_bytes },
            { "from": UNIT, "dtype": "f32", "bytes": CLASSES * 4 }
        ]
    })
}

/// Images made items, as torchvision's ImageNet transform for ResNet-18 makes them.
pub mod item {
    use super::*;

    /// The name of an item's one tensor in its file.
    pub const TENSOR: &str = "image";

    /// A JPEG image made an item: decoded to RGB, resized so that its shorter side is [`RESIZE`]
    /// (the longer `RESIZE · long / short`, rounded down), cropped to [`CROP`] square at its
    /// centre, scaled to [0, 1] and normalised by ImageNet's mean and standard deviation: the
    /// values of `[1, 3, CROP, CROP]` in row-major order. torchvision's `Resize(256)`,
    /// `CenterCrop(224)`, `ToTensor()` and `Normalize` on a PIL image, but for decoding, which
    /// `dash-image` does in pure Rust and Pillow with libjpeg-turbo: a level or two apart on some
    /// pixels. The resize is Pillow's bilinear byte for byte.
    pub fn from_jpeg(bytes: &[u8]) -> Result<Vec<f32>, String> {
        let img = dash_image::decode_jpeg(bytes)?;
        let (w, h) = (img.width, img.height);
        if w < 1 || h < 1 {
            return Err(format!("an image of {w}x{h}"));
        }
        let (rw, rh) = if w <= h {
            (RESIZE, RESIZE * h / w)
        } else {
            (RESIZE * w / h, RESIZE)
        };
        let resized = dash_image::resize_bilinear(&img, rw, rh);
        // torchvision's offsets: Python's `round`, halves to even.
        let top = ((rh - CROP) as f64 / 2.0).round_ties_even() as usize;
        let left = ((rw - CROP) as f64 / 2.0).round_ties_even() as usize;
        let mut data = Vec::with_capacity(CROP * CROP * 3);
        for row in resized.data.chunks_exact(rw * 3).skip(top).take(CROP) {
            data.extend_from_slice(&row[left * 3..(left + CROP) * 3]);
        }
        let cropped = dash_image::Rgb8 {
            width: CROP,
            height: CROP,
            data,
        };
        Ok(dash_image::to_nchw(
            &cropped,
            dash_image::IMAGENET_MEAN,
            dash_image::IMAGENET_STD,
        ))
    }

    /// A safetensors file of the one `f32` tensor [`TENSOR`], of `shape` and `values`: an item as
    /// the door takes it.
    pub fn file(shape: &[usize], values: &[f32]) -> Vec<u8> {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let view =
            safetensors::tensor::TensorView::new(safetensors::Dtype::F32, shape.to_vec(), &bytes)
                .expect("the values fill the shape");
        safetensors::serialize([(TENSOR, view)], None).expect("one tensor serialises")
    }

    /// The one `f32` tensor of an item's file, as a unit is given it.
    pub fn read(path: &Path) -> Result<HostTensor, String> {
        let at = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
        let bytes = std::fs::read(path).map_err(|e| at(&e))?;
        let tensors = safetensors::SafeTensors::deserialize(&bytes).map_err(|e| at(&e))?;
        let [(_, view)] = tensors
            .tensors()
            .try_into()
            .map_err(|t: Vec<_>| at(&format!("{} tensors, where an item has one", t.len())))?;
        if view.dtype() != safetensors::Dtype::F32 {
            return Err(at(&format!("its dtype is {:?}, not F32", view.dtype())));
        }
        Ok(HostTensor {
            dtype: Dtype::F32,
            shape: view.shape().iter().map(|&d| d as u64).collect(),
            bytes: view.data().to_vec(),
        })
    }
}

/// The unit run alone, on one device, as a member runs it: its standalone throughput.
pub mod standalone {
    use super::*;

    /// What a run measured.
    #[derive(Clone, Debug)]
    pub struct Report {
        /// The device, as `dash-mag` describes it.
        pub device: String,
        /// Whether it runs f32 products in TF32.
        pub tf32: bool,
        /// The steps timed, after the warm-up, and the seconds they took together.
        pub steps: usize,
        pub seconds: f64,
        /// The median step, in seconds.
        pub median: f64,
    }

    impl Report {
        pub fn rate(&self) -> f64 {
            self.steps as f64 / self.seconds
        }
    }

    /// `resnet18` made with the weight at `weight` on the device `device` of the build's backend,
    /// chosen as a member chooses it, through the registry a member makes its units from.
    fn make(weight: &Path, device: usize) -> Result<Box<dyn Unit>, String> {
        dash_mag::use_device(device).map_err(|e| e.0)?;
        Tensor::from_bytes(&[0; 4], &[1], DType::F32).map_err(|e| e.0)?;
        let bytes = std::fs::read(weight).map_err(|e| format!("{}: {e}", weight.display()))?;
        let blob = blob(&bytes);
        drop(bytes);
        let name = mag_by::Unit {
            name: UNIT.into(),
            version: VERSION,
        };
        let weights = [Weight {
            blob: &blob,
            path: weight,
        }];
        units().make(&name, &weights).map_err(|e| e.to_string())
    }

    /// What `resnet18` gives each of `items` run alone, one step each in turn, on the device
    /// `device`, made as [`run`] makes it: the reference a pool's results on that device are
    /// held to, bit for bit.
    pub fn outputs(
        weight: &Path,
        items: &[HostTensor],
        device: usize,
    ) -> Result<Vec<HostTensor>, String> {
        let mut unit = make(weight, device)?;
        items
            .iter()
            .map(|item| {
                let out = unit
                    .step(&[Value::Host(item.clone())])
                    .map_err(|e| e.to_string())?;
                match <[Value; 1]>::try_from(out) {
                    Ok([Value::Host(t)]) => Ok(t),
                    Ok(_) => Err("an output not in host memory".into()),
                    Err(out) => Err(format!("{} outputs, not one", out.len())),
                }
            })
            .collect()
    }

    /// Runs `resnet18` with the weight at `weight` on the device `device` of the build's backend,
    /// chosen as a member chooses it, over `items` in turn, again and again: `warm` steps untimed,
    /// then steps until `seconds` have passed and every item has run once timed. Each step is the
    /// unit's own, its input made a tensor on the device and its output brought back, as in a job.
    pub fn run(
        weight: &Path,
        items: &[HostTensor],
        device: usize,
        warm: usize,
        seconds: f64,
    ) -> Result<Report, String> {
        if items.is_empty() {
            return Err("no items to run".into());
        }
        let mut unit = make(weight, device)?;
        let inputs: Vec<Value> = items.iter().cloned().map(Value::Host).collect();
        let mut step = |i: usize| -> Result<f64, String> {
            let began = Instant::now();
            let out = unit
                .step(std::slice::from_ref(&inputs[i % inputs.len()]))
                .map_err(|e| e.to_string())?;
            std::hint::black_box(out);
            Ok(began.elapsed().as_secs_f64())
        };
        for i in 0..warm {
            step(i)?;
        }
        let began = Instant::now();
        let mut times = Vec::new();
        while times.len() < items.len() || began.elapsed().as_secs_f64() < seconds {
            times.push(step(warm + times.len())?);
        }
        let total = began.elapsed().as_secs_f64();
        times.sort_by(f64::total_cmp);
        Ok(Report {
            device: dash_mag::describe(),
            tf32: dash_mag::f32_products_in_tf32(),
            steps: times.len(),
            seconds: total,
            median: times[times.len() / 2],
        })
    }
}

/// A job's throughput, read from the pool's ledger.
pub mod throughput {
    use std::collections::BTreeMap;

    /// What the ledger says of a job's run.
    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct Run {
        /// Its results counted, one for each item.
        pub results: usize,
        /// When its first step began: the earliest of each step's entry less the seconds its
        /// member said it took.
        pub began: f64,
        /// When its last result was counted.
        pub ended: f64,
        /// When it was submitted, and when it was done, if it is.
        pub submitted: Option<f64>,
        pub done: Option<f64>,
        /// For each member, the steps it ran, the seconds they took together, and the results
        /// counted from it.
        pub members: BTreeMap<String, Member>,
    }

    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct Member {
        pub steps: usize,
        pub seconds: f64,
        pub results: usize,
    }

    impl Run {
        /// Results a second, from the first step's beginning to the last result.
        pub fn rate(&self) -> f64 {
            self.results as f64 / (self.ended - self.began)
        }
    }

    /// The run of `job` in the ledger whose lines are `ledger`, its header first; `None` if no
    /// result of it is there. A line that is not JSON, as a last line cut short is, is skipped.
    pub fn read(ledger: &str, job: &str) -> Option<Run> {
        let mut run = Run {
            began: f64::INFINITY,
            ended: f64::NEG_INFINITY,
            ..Run::default()
        };
        for line in ledger.lines().skip(1) {
            let Ok(entry) = serde_json::from_str::<serde_json::Value>(line) else {
                continue;
            };
            let Some(at) = entry["at"].as_f64() else {
                continue;
            };
            let change = &entry["change"];
            if change
                .pointer("/submit/graph/job/name")
                .and_then(|n| n.as_str())
                == Some(job)
            {
                run.submitted = Some(at);
            }
            if change.pointer("/done/job").and_then(|n| n.as_str()) == Some(job) {
                run.done = Some(at);
            }
            if let Some(step) = change.get("step").filter(|s| s["job"] == job) {
                let seconds = step["seconds"].as_f64().unwrap_or(0.0);
                let member = step["device"]["member"]
                    .as_str()
                    .unwrap_or_default()
                    .to_string();
                let m = run.members.entry(member).or_default();
                m.steps += 1;
                m.seconds += seconds;
                run.began = run.began.min(at - seconds);
            }
            if let Some(result) = change.get("result").filter(|r| r["job"] == job) {
                let member = result["member"].as_str().unwrap_or_default().to_string();
                run.members.entry(member).or_default().results += 1;
                run.results += 1;
                run.ended = run.ended.max(at);
            }
        }
        (run.results > 0).then_some(run)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A ledger's lines: a header, then each entry at its time.
    fn ledger(entries: &[(f64, serde_json::Value)]) -> String {
        let mut lines = vec![r#"{"format":"mag-ledger","version":3}"#.to_string()];
        lines.extend(
            entries
                .iter()
                .map(|(at, change)| serde_json::json!({ "at": at, "change": change }).to_string()),
        );
        lines.join("\n")
    }

    fn step(job: &str, item: u64, member: &str, seconds: f64) -> serde_json::Value {
        serde_json::json!({ "step": {
            "job": job, "part": UNIT, "item": item,
            "device": { "member": member, "index": 0 }, "arrangement": 0, "seconds": seconds
        }})
    }

    fn result(job: &str, item: u64, member: &str) -> serde_json::Value {
        serde_json::json!({ "result": {
            "job": job, "part": UNIT, "item": item, "member": member
        }})
    }

    #[test]
    fn a_jobs_throughput_runs_from_its_first_steps_beginning_to_its_last_result() {
        let text = ledger(&[
            (
                10.0,
                serde_json::json!({ "submit": { "graph": { "job": { "name": "infer" } } } }),
            ),
            (12.0, step("infer", 0, "a", 0.5)),
            (12.1, result("infer", 0, "a")),
            (12.2, step("other", 0, "a", 9.0)),
            (12.3, step("infer", 1, "b", 1.0)),
            (12.4, result("infer", 1, "b")),
            // Item 2 run on both: both steps count, and its one result.
            (13.0, step("infer", 2, "a", 0.5)),
            (13.4, step("infer", 2, "b", 0.6)),
            (13.5, result("infer", 2, "a")),
            (13.6, serde_json::json!({ "done": { "job": "infer" } })),
        ]) + "\n{\"at\": 14.0, \"chan";
        let run = throughput::read(&text, "infer").unwrap();
        assert_eq!(run.results, 3);
        assert_eq!(run.began, 11.3);
        assert_eq!(run.ended, 13.5);
        assert_eq!((run.submitted, run.done), (Some(10.0), Some(13.6)));
        assert!((run.rate() - 3.0 / 2.2).abs() < 1e-12);
        let a = &run.members["a"];
        assert_eq!((a.steps, a.results), (2, 2));
        assert_eq!(a.seconds, 1.0);
        let b = &run.members["b"];
        assert_eq!((b.steps, b.results), (2, 1));
        assert!(throughput::read(&text, "other").is_none());
    }
}
