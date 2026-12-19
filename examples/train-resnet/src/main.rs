//! ResNet-18 trained as a job with state (M-6.4): each of its ten pieces a pair, a forward part
//! and its back part, the forward parts one chain the pool may divide over devices. The program
//! of one's own that carries the pair's unit, the files a run reads, and the comparison of two
//! runs' states.
//!
//! ```text
//! cargo build --release -p train-resnet --features cuda
//! train-resnet prepare DIR            # the pieces, the items and the graphs, in DIR
//! MAG_START=start.json train-resnet   # a member, as `mag-mar` is started
//! train-resnet compare REF RUN        # two runs' states and losses, written out at the door
//! ```
//!
//! The unit, `resnet18.PIECE` at version 1 for each piece (`resnet18.conv1`, `resnet18.layer1.0`,
//! …, `resnet18.heads`, so that an offer prices each apart), holds one piece of ResNet-18
//! (dash-models), its weights the part's one weight, the piece's file, and AdamW over its
//! parameters (dash-mag's). Its step
//! is the piece's training forward, batch norm on the item's statistics; its step back, the vjp of
//! that forward from the input it kept and the cotangent of the piece after it, then AdamW's
//! update; its state, the piece's file and the optimiser's two moments of each parameter. The
//! heads piece also reads the item's labels, and gives the item's loss, the batch's mean
//! cross-entropy, as the job's result and as its own back part's cue. What a pair does is the
//! model's: the loop that trains is the job, one item at a time, and the optimiser is dash-mag's.
//!
//! An item is a batch of [`BATCH`] images of 3 × [`SIDE`] × [`SIDE`] with their labels, of
//! [`CLASSES`] classes, drawn once from a seed, as the initial weights are.

// Built with no backend, as a workspace without features builds it, the program compares only:
// what prepares and trains is there, unused.
#![cfg_attr(
    not(any(feature = "flex", feature = "cuda", feature = "rocm", feature = "mlx")),
    allow(dead_code)
)]

use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// Images an item.
const BATCH: usize = 16;
/// Their side, in pixels.
const SIDE: usize = 32;
/// Classes of the one head.
const CLASSES: usize = 10;
/// Items drawn: the longest run's.
const ITEMS: usize = 100;
/// The runs' lengths: a state is written at a job's end, so each is a job of its own.
const LENGTHS: [usize; 3] = [1, 10, 100];
/// AdamW's learning rate, betas and eps; no weight decay.
const RATE: f64 = 1e-3;
const BETAS: (f64, f64) = (0.9, 0.999);
const EPS: f64 = 1e-8;

#[cfg(any(feature = "flex", feature = "cuda", feature = "rocm", feature = "mlx"))]
mod pair {
    use dash_mag::optim::AdamW;
    use dash_mag::{DType, Tensor};
    use dash_models::resnet::{Depth, Piece, ResNetPiece};
    use mag_by::Dtype;
    use mag_mar::unit::{DeviceTensor, HostTensor, Registry, Unit, UnitError, Value, Weight};

    use super::{BETAS, CLASSES, EPS, RATE};

    const NAME: &str = "resnet18.piece";

    /// What the step kept for the step back: the piece's input, and for the heads the item's
    /// labels.
    struct Kept {
        x: Tensor,
        labels: Vec<i64>,
    }

    /// One piece of ResNet-18, its AdamW, and what its last step kept.
    pub struct Pair {
        piece: ResNetPiece,
        adamw: AdamW,
        kept: Option<Kept>,
    }

    fn device(why: impl ToString) -> UnitError {
        UnitError::Device {
            unit: NAME,
            why: why.to_string(),
        }
    }

    /// Input `index` as an `f32` tensor on the device.
    fn on_device(inputs: &[Value], index: usize) -> Result<Tensor, UnitError> {
        match inputs.get(index) {
            Some(Value::Host(t)) if t.dtype == Dtype::F32 => {
                let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
                Tensor::from_bytes(&t.bytes, &shape, DType::F32).map_err(device)
            }
            Some(Value::Device(t)) => Ok(t.0.clone()),
            Some(_) => Err(UnitError::Input {
                unit: NAME,
                index,
                why: "not an f32 tensor".into(),
            }),
            None => Err(UnitError::Inputs {
                unit: NAME,
                takes: index + 1,
                given: inputs.len(),
            }),
        }
    }

    /// The item's labels, each class as an `f32`.
    fn labels(inputs: &[Value]) -> Result<Vec<i64>, UnitError> {
        let t = on_device(inputs, 1)?;
        Ok(t.to_f32()
            .map_err(device)?
            .iter()
            .map(|&c| c as i64)
            .collect())
    }

    /// The batch's mean cross-entropy over the heads' logits.
    fn loss(logits: &Tensor, labels: &[i64]) -> dash_mag::Result<Tensor> {
        let weights = vec![1.0; CLASSES];
        dash_mag::loss::head_loss(logits, labels, &weights)?
            .ok_or_else(|| dash_mag::Error("every label is masked".into()))
    }

    impl Pair {
        pub fn new(piece: ResNetPiece) -> Pair {
            Pair {
                piece,
                adamw: AdamW::new(BETAS, EPS, 0.0),
                kept: None,
            }
        }

        fn make(weights: &[Weight<'_>]) -> Result<Box<dyn Unit>, UnitError> {
            let [weight] = weights else {
                return Err(UnitError::Weights {
                    unit: NAME,
                    holds: 1,
                    given: weights.len(),
                });
            };
            let bytes = std::fs::read(weight.path).map_err(|e| UnitError::Weight {
                unit: NAME,
                index: 0,
                why: e.to_string(),
            })?;
            let piece =
                ResNetPiece::from_safetensors(Depth::R18, &[CLASSES], &bytes).map_err(|e| {
                    UnitError::Weight {
                        unit: NAME,
                        index: 0,
                        why: e.0,
                    }
                })?;
            Ok(Box::new(Pair::new(piece)))
        }

        fn heads(&self) -> bool {
            self.piece.piece() == Piece::Heads
        }

        /// The training forward of `x`, its running statistics kept: the piece's output, or for
        /// the heads the loss over `labels`.
        pub fn forward(&mut self, x: Tensor, labels: Vec<i64>) -> dash_mag::Result<Tensor> {
            let out = self.piece.forward_train(&x)?;
            self.piece.set_running(&out.running)?;
            let y = match self.heads() {
                true => loss(&out.logits[0], &labels)?,
                false => out.logits[0].clone(),
            };
            self.kept = Some(Kept { x, labels });
            Ok(y)
        }

        /// The step back of the last forward, from `g`, the cotangent of its output (none for the
        /// heads, whose output is the loss), and AdamW's update: the cotangent of its input, none
        /// for the stem.
        pub fn back(&mut self, g: Option<Tensor>) -> dash_mag::Result<Option<Tensor>> {
            let kept = (self.kept.take())
                .ok_or_else(|| dash_mag::Error("a step back with no step before it".into()))?;
            let stem = self.piece.piece() == Piece::Stem;
            let named = self.piece.parameters();
            let n = named.len();
            let mut primals: Vec<Tensor> = named.iter().map(|(_, t)| t.clone()).collect();
            if !stem {
                primals.push(kept.x.clone());
            }
            let (piece, heads) = (&self.piece, self.heads());
            let f = |p: &[Tensor]| -> dash_mag::Result<Vec<Tensor>> {
                let x = if stem { &kept.x } else { &p[n] };
                let logits = piece.with_parameters(&p[..n])?.forward_train(x)?.logits;
                Ok(match heads {
                    true => vec![loss(&logits[0], &kept.labels)?],
                    false => logits,
                })
            };
            let g = match g {
                Some(g) => g,
                None => Tensor::scalar(1.0, DType::F32)?,
            };
            let (_, grads) = dash_mag::vjp(f, &primals, &[Some(g)])?;
            self.adamw.begin_step();
            let mut updated = Vec::with_capacity(n);
            for ((name, p), g) in named.iter().zip(&grads) {
                updated.push(self.adamw.update(name, p, g, RATE)?);
            }
            let mut piece = self.piece.with_parameters(&updated)?;
            let running = self.piece.running();
            piece.set_running(&running)?;
            self.piece = piece;
            // The running statistics with the rest: the forward set them, and on a lazy side
            // (MLX) nothing else evaluates them, so each item would chain its batch's statistics
            // onto the last until the state is read at the job's end.
            let mut done: Vec<&Tensor> = updated.iter().collect();
            done.extend(self.adamw.state());
            done.extend(running.iter().flat_map(|r| [&r.mean, &r.var]));
            dash_mag::eval(&done)?;
            Ok((!stem).then(|| grads[n].clone()))
        }

        /// The piece's file and AdamW's moments, each tensor by name: `adamw.m.NAME` and
        /// `adamw.v.NAME` for the parameter `NAME`.
        pub fn tensors(&self) -> dash_mag::Result<Vec<(String, HostTensor)>> {
            let file = self.piece.to_safetensors()?;
            let read = safetensors::SafeTensors::deserialize(&file)
                .map_err(|e| dash_mag::Error(e.to_string()))?;
            let mut named = Vec::new();
            for (name, view) in read.tensors() {
                let dtype = match view.dtype() {
                    safetensors::Dtype::F32 => Dtype::F32,
                    safetensors::Dtype::I64 => Dtype::I64,
                    other => return Err(dash_mag::Error(format!("`{name}` is {other:?}"))),
                };
                named.push((
                    name.clone(),
                    HostTensor {
                        dtype,
                        shape: view.shape().iter().map(|&d| d as u64).collect(),
                        bytes: view.data().to_vec(),
                    },
                ));
            }
            for (name, m, v) in self.adamw.named_state() {
                for (moment, t) in [("m", m), ("v", v)] {
                    named.push((
                        format!("adamw.{moment}.{name}"),
                        HostTensor {
                            dtype: Dtype::F32,
                            shape: t.shape().iter().map(|&d| d as u64).collect(),
                            bytes: (t.to_f32()?.iter()).flat_map(|v| v.to_le_bytes()).collect(),
                        },
                    ));
                }
            }
            Ok(named)
        }
    }

    impl Unit for Pair {
        fn step(&mut self, inputs: &[Value]) -> Result<Vec<Value>, UnitError> {
            let x = on_device(inputs, 0)?;
            let labels = if self.heads() {
                labels(inputs)?
            } else {
                Vec::new()
            };
            let y = self.forward(x, labels).map_err(device)?;
            // The heads' loss goes to its back part, as its cue, and is the item's result.
            Ok(match self.heads() {
                true => vec![
                    Value::Device(DeviceTensor(y.clone())),
                    Value::Device(DeviceTensor(y)),
                ],
                false => vec![Value::Device(DeviceTensor(y))],
            })
        }

        fn takes_device(&self) -> bool {
            true
        }

        fn back(&mut self, cotangents: &[Value]) -> Result<Vec<Value>, UnitError> {
            let g = match self.heads() {
                true => None,
                false => Some(on_device(cotangents, 0)?),
            };
            let dx = self.back(g).map_err(device)?;
            Ok(dx
                .map(|t| Value::Device(DeviceTensor(t)))
                .into_iter()
                .collect())
        }

        fn state(&self) -> Result<Vec<(String, HostTensor)>, UnitError> {
            self.tensors().map_err(device)
        }
    }

    /// The units this program carries: `mag-mar`'s own, and `resnet18.PIECE` for each piece,
    /// each of which trains. Each is made from its weight, whose names tell the piece.
    pub fn units() -> Registry {
        let mut units = Registry::builtin();
        for piece in Depth::R18.pieces() {
            units.register_trained(&super::unit_of(&piece.name()), 1, Pair::make);
        }
        units
    }
}

/// The files of a run in `dir`: each piece's initial weights, each item's images and labels, and
/// a graph for each length, its parts' memory each pair's peak as read on this device for one item.
#[cfg(any(feature = "flex", feature = "cuda", feature = "rocm", feature = "mlx"))]
fn prepare(dir: &Path) -> Result<(), String> {
    use dash_mag::random::Rng;
    use dash_mag::{DType, Tensor};
    use dash_models::resnet::{Depth, ResNet, ResNetPiece};

    let e = |e: dash_mag::Error| e.0;
    std::fs::create_dir_all(dir.join("items")).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(dir.join("pieces")).map_err(|e| e.to_string())?;
    let model = ResNet::init(Depth::R18, &[CLASSES], &mut Rng::new(1)).map_err(e)?;
    let f32_file = |path: &Path, name: &str, t: &Tensor| -> Result<(), String> {
        let shape = t.shape();
        let bytes: Vec<u8> = (t.to_f32().map_err(e)?.iter())
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let view = safetensors::tensor::TensorView::new(safetensors::Dtype::F32, shape, &bytes)
            .map_err(|e| e.to_string())?;
        let data = safetensors::serialize([(name, view)], None).map_err(|e| e.to_string())?;
        std::fs::write(path, data).map_err(|e| e.to_string())
    };
    // The items, one draw of the seed after another.
    let mut rng = Rng::new(2);
    let mut first = None;
    for k in 0..ITEMS {
        let images = rng
            .uniform_tensor(&[BATCH, 3, SIDE, SIDE], -1.0, 1.0)
            .map_err(e)?;
        let classes: Vec<f32> = (0..BATCH).map(|_| rng.below(CLASSES) as f32).collect();
        let labels = Tensor::from_f32(&classes, &[BATCH]).map_err(e)?;
        f32_file(
            &dir.join(format!("items/images-{k}.safetensors")),
            "item",
            &images,
        )?;
        f32_file(
            &dir.join(format!("items/labels-{k}.safetensors")),
            "item",
            &labels,
        )?;
        if k == 0 {
            first = Some((
                images,
                classes.iter().map(|&c| c as i64).collect::<Vec<i64>>(),
            ));
        }
    }
    let (images, labels) = first.expect("there are items");
    // Each piece: its file, its output's shape, and its pair's peak over one item, read as the
    // device's live bytes after the forward, after the step back and after the update: CubeCL
    // keeps no peak of its own, so this is the floor of the peak between them. Where the side
    // keeps one (MLX), its own peak over the pair is said beside it; the graph states the first.
    // Both count what a member running the pair holds: its piece read from its file and its
    // input, made after the bytes before are read, as the model holds the pieces' weights and
    // the input is the piece before's output.
    let mut pieces = Vec::new();
    let mut x = images;
    for p in Depth::R18.pieces() {
        let file = model.piece(p).map_err(e)?.to_safetensors().map_err(e)?;
        let path = dir.join(format!("pieces/{}.safetensors", p.name()));
        std::fs::write(&path, &file).map_err(|e| e.to_string())?;
        let live = || dash_mag::memory().map_or(0, |m| m.active as u64);
        dash_mag::synchronize().map_err(e)?;
        // MLX frees a buffer once Metal says its work is done, after the queue is: a little
        // later, so that a buffer of the piece before is not read as there before this one.
        std::thread::sleep(std::time::Duration::from_millis(100));
        let before = live();
        dash_mag::reset_peak_memory();
        let piece = ResNetPiece::from_safetensors(Depth::R18, &[CLASSES], &file).map_err(e)?;
        let input = Tensor::from_f32(&x.to_f32().map_err(e)?, &x.shape()).map_err(e)?;
        let mut pair = pair::Pair::new(piece);
        let y = pair.forward(input, labels.clone()).map_err(e)?;
        dash_mag::eval(&[&y]).map_err(e)?;
        let mut high = live();
        let g = (p != dash_models::resnet::Piece::Heads)
            .then(|| Tensor::ones(&y.shape(), DType::F32))
            .transpose()
            .map_err(e)?;
        let dx = pair.back(g).map_err(e)?;
        if let Some(dx) = &dx {
            dash_mag::eval(&[dx]).map_err(e)?;
        }
        high = high.max(live());
        let peak = high.saturating_sub(before).max(file.len() as u64);
        let kept = dash_mag::memory()
            .and_then(|m| m.peak)
            .map(|p| (p as u64).saturating_sub(before));
        pieces.push((
            p.name(),
            path,
            file.len() as u64,
            x.shape(),
            y.shape(),
            peak,
            kept,
        ));
        x = y;
    }
    for &length in &LENGTHS {
        let graph = graph(&format!("train-{length}"), &pieces)?;
        std::fs::write(dir.join(format!("train-{length}.json")), graph)
            .map_err(|e| e.to_string())?;
    }
    for (name, _, bytes, input, output, peak, kept) in &pieces {
        let kept = kept.map_or(String::new(), |k| {
            format!(", the side's own peak {k} bytes")
        });
        println!(
            "{name}: weights {bytes} bytes, in {input:?}, out {output:?}, the pair's peak read \
             {peak} bytes{kept}"
        );
    }
    Ok(())
}

/// The unit of the piece `name`: `resnet18.conv1`, `resnet18.layer1.0`, …
fn unit_of(piece: &str) -> String {
    format!("resnet18.{piece}")
}

/// A piece of the run: its name, its file, the file's size, its input's and output's shapes, its
/// pair's peak read, and the side's own peak over the pair where it keeps one.
type Prepared = (
    String,
    PathBuf,
    u64,
    Vec<usize>,
    Vec<usize>,
    u64,
    Option<u64>,
);

/// The graph of the job `job`: each piece a forward part of its unit, its weight its file,
/// in one chain, and its back part after; the heads reading the labels, its loss the result.
fn graph(job: &str, pieces: &[Prepared]) -> Result<String, String> {
    use serde_json::json;
    let bytes = |shape: &[usize]| shape.iter().product::<usize>() * 4;
    let edge = |from: &str, to: Option<&str>, n: usize| match to {
        Some(to) => json!({ "from": from, "to": to, "dtype": "f32", "bytes": n }),
        None => json!({ "from": from, "dtype": "f32", "bytes": n }),
    };
    let mut parts = Vec::new();
    let mut backs = Vec::new();
    let mut edges = vec![];
    let names: Vec<&str> = pieces.iter().map(|p| p.0.as_str()).collect();
    for (k, (name, path, size, input, _, peak, _)) in pieces.iter().enumerate() {
        let (hash, _) = mag_mar::store::hash_file(path).map_err(|e| e.to_string())?;
        parts.push(json!({
            "name": name,
            "unit": { "name": unit_of(name), "version": 1 },
            "mark": "atomic",
            "step": "item",
            "memory_bytes": peak,
            "weights": [{ "hash": hash, "bytes": size, "keep": "site" }],
            "tolerance": "f32"
        }));
        backs.push(json!({
            "name": format!("{name}.back"),
            "unit": { "name": format!("{}.back", unit_of(name)), "version": 1 },
            "mark": "atomic",
            "step": "item",
            "memory_bytes": 0,
            "weights": [],
            "tolerance": "f32",
            "with": name
        }));
        // Into the forward part: the images, or the part before's output.
        match k {
            0 => edges.push(edge("images", Some(name), bytes(input))),
            _ => edges.push(edge(names[k - 1], Some(name), bytes(input))),
        }
        // Into its back part: the cotangent of its output, from the part after's back; the
        // heads' own loss, its cue.
        let back = format!("{name}.back");
        if k + 1 < pieces.len() {
            let after = format!("{}.back", names[k + 1]);
            edges.push(edge(&after, Some(&back), bytes(&pieces[k + 1].3)));
        } else {
            edges.push(edge("labels", Some(name), BATCH * 4));
            edges.push(edge(name, Some(&back), 4));
            edges.push(edge(name, None, 4));
        }
        edges.push(json!({ "from": back, "dtype": "bytes", "bytes": 0 }));
    }
    backs.reverse();
    parts.extend(backs);
    let graph = json!({
        "format": "mag-graph",
        "version": 3,
        "job": { "name": job, "priority": 1 },
        "inputs": [
            { "name": "images", "bytes": BATCH * 3 * SIDE * SIDE * 4, "keep": "site" },
            { "name": "labels", "bytes": BATCH * 4, "keep": "site" }
        ],
        "parts": parts,
        "chains": [{ "name": "resnet18", "parts": names }],
        "edges": edges
    });
    let text = serde_json::to_string_pretty(&graph).map_err(|e| e.to_string())?;
    mag_by::Graph::from_json(&text)
        .map_err(|e| e.to_string())?
        .check()
        .map_err(|e| e.to_string())?;
    Ok(text)
}

/// Tensors by name, each as its `f32` elements.
type Named = Vec<(String, Vec<f32>)>;

/// A run's tensors, by name, from each state file in `dir`, and its losses in item order.
fn read_run(dir: &Path) -> Result<(Named, Vec<f32>), String> {
    let mut tensors = Vec::new();
    let mut losses = Vec::new();
    let mut entries: Vec<PathBuf> = (std::fs::read_dir(dir).map_err(|e| e.to_string())?)
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    entries.sort();
    for path in &entries {
        let name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_string();
        let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
        let read = safetensors::SafeTensors::deserialize(&bytes).map_err(|e| e.to_string())?;
        let f32s = |data: &[u8]| -> Vec<f32> {
            data.as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect()
        };
        if name.ends_with("-state.safetensors") {
            for (t, view) in read.tensors() {
                if view.dtype() == safetensors::Dtype::F32 {
                    tensors.push((t, f32s(view.data())));
                }
            }
        } else if let Some(item) = name.strip_prefix("heads-") {
            let item: usize = item
                .trim_end_matches(".safetensors")
                .parse()
                .map_err(|_| name)?;
            let (_, view) = read.tensors().into_iter().next().ok_or("no tensor")?;
            losses.push((item, f32s(view.data())[0]));
        }
    }
    tensors.sort_by(|a, b| a.0.cmp(&b.0));
    losses.sort_by_key(|l| l.0);
    Ok((tensors, losses.into_iter().map(|l| l.1).collect()))
}

/// The family a tensor of the state is of: the weights, the running statistics, or the
/// optimiser's moments.
fn family(name: &str) -> &'static str {
    if name.starts_with("adamw.") {
        "optimiser"
    } else if name.ends_with("running_mean") || name.ends_with("running_var") {
        "running"
    } else {
        "weights"
    }
}

/// The largest absolute difference over the reference's largest absolute value. A value that is
/// not finite in either run, and not the same bits in both, makes it infinite: a run gone to NaN
/// or infinity is as far from the other as can be, never at no distance.
fn gap(reference: &[f32], other: &[f32]) -> f64 {
    let mut scale = 0f64;
    let mut worst = 0f64;
    for (&a, &b) in reference.iter().zip(other) {
        if a.to_bits() == b.to_bits() {
            continue;
        }
        let d = (a as f64 - b as f64).abs();
        if !d.is_finite() {
            return f64::INFINITY;
        }
        worst = worst.max(d);
    }
    for a in reference.iter().filter(|a| a.is_finite()) {
        scale = scale.max(a.abs() as f64);
    }
    if scale == 0.0 { worst } else { worst / scale }
}

/// A gap as JSON: a number, or `"inf"`, which JSON has no number for.
fn number(g: f64) -> serde_json::Value {
    match g.is_finite() {
        true => serde_json::json!(g),
        false => serde_json::json!("inf"),
    }
}

/// Each family's gap between the runs written out in `reference` and `other`, the largest of its
/// tensors', and the losses', said as JSON; a run gone to NaN or infinity is said, and fails.
fn compare(reference: &Path, other: &Path) -> Result<(), String> {
    let (answer, finite) = comparison(reference, other)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&answer).map_err(|e| e.to_string())?
    );
    match finite {
        true => Ok(()),
        false => Err("a value of one run is not finite where the other's is not the same".into()),
    }
}

/// [`compare`]'s answer, and whether every family's gap and the losses' are finite.
fn comparison(reference: &Path, other: &Path) -> Result<(serde_json::Value, bool), String> {
    let (a, la) = read_run(reference)?;
    let (b, lb) = read_run(other)?;
    let names = |t: &[(String, Vec<f32>)]| t.iter().map(|t| t.0.clone()).collect::<Vec<_>>();
    if names(&a) != names(&b) || la.len() != lb.len() {
        return Err("the two runs do not hold the same tensors and items".into());
    }
    let mut families: std::collections::BTreeMap<&str, f64> = Default::default();
    let mut worst: Vec<(String, f64)> = Vec::new();
    for ((name, x), (_, y)) in a.iter().zip(&b) {
        if x.len() != y.len() {
            return Err(format!(
                "`{name}` is of {} elements and of {}",
                x.len(),
                y.len()
            ));
        }
        let g = gap(x, y);
        let at = families.entry(family(name)).or_insert(0.0);
        *at = at.max(g);
        worst.push((name.clone(), g));
    }
    worst.sort_by(|x, y| y.1.total_cmp(&x.1));
    worst.truncate(5);
    let loss = gap(&la, &lb);
    let gaps: serde_json::Map<String, serde_json::Value> = (families.iter())
        .map(|(f, &g)| (f.to_string(), number(g)))
        .collect();
    let answer = serde_json::json!({
        "families": gaps,
        "loss": number(loss),
        "losses": [la, lb],
        "tensors": a.len(),
        "worst": worst.iter().map(|(name, g)| (name, number(*g))).collect::<Vec<_>>(),
    });
    let finite = families.values().chain([&loss]).all(|g| g.is_finite());
    Ok((answer, finite))
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let done = match args
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>()
        .as_slice()
    {
        #[cfg(any(feature = "flex", feature = "cuda", feature = "rocm", feature = "mlx"))]
        [] => return mag_mar::program(pair::units()),
        #[cfg(any(feature = "flex", feature = "cuda", feature = "rocm", feature = "mlx"))]
        ["prepare", dir] => prepare(Path::new(dir)),
        ["compare", reference, other] => compare(Path::new(reference), Path::new(other)),
        _ => Err(
            "usage: train-resnet [prepare DIR | compare REF RUN], built with a backend \
                  feature to run as a member or to prepare"
                .into(),
        ),
    };
    match done {
        Ok(()) => ExitCode::SUCCESS,
        Err(why) => {
            eprintln!("train-resnet: {why}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{comparison, gap, number};
    use std::path::Path;

    #[test]
    fn a_gap_is_relative_and_infinite_where_a_value_is_not_finite() {
        assert_eq!(gap(&[2.0, -4.0], &[2.0, -3.0]), 0.25);
        assert_eq!(gap(&[0.0], &[0.5]), 0.5);
        for other in [f32::NAN, f32::INFINITY] {
            assert_eq!(gap(&[1.0, 2.0], &[1.0, other]), f64::INFINITY, "{other}");
        }
        assert_eq!(gap(&[f32::NAN], &[1.0]), f64::INFINITY);
        // The same bits in both are no difference, whatever they are.
        assert_eq!(gap(&[1.0, f32::INFINITY], &[1.0, f32::INFINITY]), 0.0);
        assert_eq!(gap(&[1.0, 3.0], &[1.0, 3.0]), 0.0);
        // The scale is the reference's largest finite value.
        assert_eq!(gap(&[f32::INFINITY, 1.0], &[f32::INFINITY, 2.0]), 1.0);
        assert_eq!(number(0.5), serde_json::json!(0.5));
        assert_eq!(number(f64::INFINITY), serde_json::json!("inf"));
    }

    /// A run as the door writes one in `dir`: a pair's state of the two weights `w0` and `w1`, and
    /// one item's loss.
    fn run(dir: &Path, w0: [f32; 2], w1: [f32; 2], loss: f32) {
        std::fs::create_dir_all(dir).unwrap();
        let bytes = |v: &[f32]| v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        let (b0, b1, bl) = (bytes(&w0), bytes(&w1), bytes(&[loss]));
        use safetensors::{Dtype, tensor::TensorView};
        let state = [
            ("s.w0", TensorView::new(Dtype::F32, vec![2], &b0).unwrap()),
            ("s.w1", TensorView::new(Dtype::F32, vec![2], &b1).unwrap()),
        ];
        let file = safetensors::serialize(state, None).unwrap();
        std::fs::write(dir.join("s.back-state.safetensors"), file).unwrap();
        let loss = [("loss", TensorView::new(Dtype::F32, vec![1], &bl).unwrap())];
        let file = safetensors::serialize(loss, None).unwrap();
        std::fs::write(dir.join("heads-0.safetensors"), file).unwrap();
    }

    #[test]
    fn a_family_keeps_its_infinite_gap_and_the_comparison_fails_on_it() {
        let dir = std::env::temp_dir().join(format!("train-resnet-{}", std::process::id()));
        run(&dir.join("a"), [1.0, 2.0], [1.0, 2.0], 0.5);
        // A NaN in the first tensor, a finite gap in the one after.
        run(&dir.join("b"), [1.0, f32::NAN], [1.0, 2.5], 0.5);
        run(&dir.join("c"), [1.0, 2.0], [1.0, 3.0], 0.5);
        let (answer, finite) = comparison(&dir.join("a"), &dir.join("b")).unwrap();
        assert_eq!(answer["families"]["weights"], "inf", "{answer}");
        assert!(!finite);
        let (answer, finite) = comparison(&dir.join("a"), &dir.join("c")).unwrap();
        assert_eq!(answer["families"]["weights"], 0.5, "{answer}");
        assert_eq!(answer["loss"], 0.0, "{answer}");
        assert!(finite);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
