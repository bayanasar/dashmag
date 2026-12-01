//! The training run: epochs over the training split, validation after each, every epoch's
//! weights kept and the best epoch's beside them.
//!
//! The model is `dash_models::mag::MobileNetV3Small`, over dash-mag's tensor, on the side and
//! device the build has. Training is an argument of its forward pass: a step runs
//! `forward_train` (batch norm on the batch's statistics, dropout from a drawn mask) under
//! `dash_mag::vjp`, and validation runs `forward`, the inference the saved model will give, so
//! what selects the best epoch is that inference.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::Instant;

use dash_core::model_json;
use dash_core::ModelSpec;
use dash_mag::loss::{ClassWeight, IGNORE, class_weights};
use dash_mag::metrics::{argmax, macro_f1, round4};
use dash_mag::norm::Running;
use dash_mag::optim::AdamW;
use dash_mag::schedule::OneCycle;
use dash_mag::{DType, Tensor, vjp};
use dash_models::mag::MobileNetV3Small;
use dash_models::mobilenet_v3::NECK;
use serde_json::{Value, json};

use crate::data::{Augment, Batch, Split, batch};
use crate::rng::Rng;

/// A dash-mag error as the loop reports one.
fn mag<T>(r: dash_mag::Result<T>) -> Result<T, String> {
    r.map_err(|e| e.to_string())
}

/// The recipe. Defaults are the PyTorch recipe this crate reproduces.
#[derive(Clone, Debug)]
pub struct Recipe {
    pub epochs: usize,
    pub batch: usize,
    /// The heads' (and neck's) peak learning rate.
    pub lr: f64,
    /// The backbone's peak learning rate, as a fraction of `lr`.
    pub backbone_lr_scale: f64,
    pub weight_decay: f64,
    pub class_weight: ClassWeight,
    pub pct_start: f64,
    pub dropout: f64,
    pub augment: Augment,
    pub seed: u64,
    /// Stop after this many optimiser steps, keeping the full run's schedule: a timing run.
    pub max_steps: Option<usize>,
}

impl Default for Recipe {
    fn default() -> Self {
        Recipe {
            epochs: 15,
            batch: 128,
            lr: 1e-3,
            backbone_lr_scale: 0.3,
            weight_decay: 0.05,
            class_weight: ClassWeight::Sqrt,
            pct_start: 0.1,
            dropout: 0.2,
            augment: Augment::default(),
            seed: 0,
            max_steps: None,
        }
    }
}

/// Where the weights start.
#[derive(Clone, Debug)]
pub enum Init {
    /// torchvision's ImageNet checkpoint (`.pth`): the backbone and the neck. The heads are
    /// drawn from the seed, as PyTorch's `nn.Linear` default draws them.
    Torchvision(PathBuf),
    /// Nothing loaded.
    Scratch,
}

pub struct Run {
    pub recipe: Recipe,
    pub spec: ModelSpec,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub cache: PathBuf,
    pub init: Init,
    pub out: PathBuf,
    /// The model's description as given; written back beside the weights with what the
    /// run adds.
    pub description: Value,
}

/// What a finished run reports.
pub struct Outcome {
    pub best_epoch: Option<usize>,
    pub best_mean_macro_f1: f64,
    pub steps: usize,
}

/// The model the run starts from, every tensor drawn from `draws`; from torchvision's checkpoint,
/// the backbone and the neck replaced by its.
fn build(run: &Run, draws: &mut Rng) -> Result<MobileNetV3Small, String> {
    if run.spec.arch != "mobilenet_v3_small" {
        return Err(format!(
            "dash-train trains mobilenet_v3_small, not {:?}",
            run.spec.arch
        ));
    }
    let mut model = mag(MobileNetV3Small::init(&run.spec.widths(), draws))?;
    if let Init::Torchvision(path) = &run.init {
        let imagenet = mag(MobileNetV3Small::from_safetensors(
            &[1000],
            &torchvision_safetensors(path)?,
        ))?;
        model.features = imagenet.features;
        model.neck = imagenet.neck;
    }
    Ok(model)
}

/// torchvision's checkpoint as safetensors in the model's names: read by burn-store's PyTorch
/// reader into the Burn module, on Flex, and written out by it. torchvision's classifier is
/// `Sequential(Linear, Hardswish, Dropout, Linear)`.
fn torchvision_safetensors(path: &Path) -> Result<Vec<u8>, String> {
    let mut imagenet =
        dash_models::MobileNetV3Small::new(&[1000], 0.0, &burn::tensor::Device::flex());
    dash_models::weights::load_pytorch(
        &mut imagenet,
        path,
        None,
        &[
            (r"^classifier\.0\.", "neck.0."),
            (r"^classifier\.3\.", "heads.0."),
        ],
    )
    .map_err(|e| format!("{}: {e}", path.display()))?;
    dash_models::weights::to_safetensors(&imagenet)
}

/// A model as `train` or `calibrate` wrote it: weights, description, preprocessing.
pub struct Trained {
    pub model: MobileNetV3Small,
    pub desc: model_json::Description,
    /// The description as written, every key kept.
    pub description: Value,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

/// Read `model.json` and `model.safetensors` from `dir`.
pub fn load(dir: &Path) -> Result<Trained, String> {
    let path = dir.join("model.json");
    let text = fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let description: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    let desc = model_json::parse(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    if desc.spec.arch != "mobilenet_v3_small" {
        return Err(format!(
            "{}: arch {:?} is not mobilenet_v3_small",
            path.display(),
            desc.spec.arch
        ));
    }
    let (mean, std) = (
        desc.mean
            .ok_or(format!("{}: no preprocessing mean", path.display()))?,
        desc.std
            .ok_or(format!("{}: no preprocessing std", path.display()))?,
    );
    let bytes = fs::read(dir.join("model.safetensors")).map_err(|e| e.to_string())?;
    let model = mag(MobileNetV3Small::from_safetensors(
        &desc.spec.widths(),
        &bytes,
    ))?;
    Ok(Trained {
        model,
        desc,
        description,
        mean,
        std,
    })
}

/// Each head's top-1 class on every frame of `split`, `[head][frame]`, in inference mode.
pub fn predict(
    model: &MobileNetV3Small,
    split: &Split,
    mean: [f32; 3],
    std: [f32; 3],
    batch_size: usize,
) -> Result<Vec<Vec<usize>>, String> {
    let heads = model.heads.len();
    let mut pred = vec![Vec::with_capacity(split.len); heads];
    let all: Vec<usize> = (0..split.len).collect();
    for chunk in all.chunks(batch_size) {
        let b = batch(split, chunk, None, mean, std)?;
        let x = mag(Tensor::from_f32(&b.input, &b.shape))?;
        for (h, logits) in mag(model.forward(&x))?.into_iter().enumerate() {
            let c = logits.shape()[1];
            let v = mag(logits.to_f32())?;
            pred[h].extend(v.chunks_exact(c).map(argmax));
        }
    }
    Ok(pred)
}

/// Each frame of the cache's `split` with each head's top-1 class, a JSON line a frame in
/// the cache's order: `{"image": <the row's image>, "predicted": {<head>: <class>, ...}}`,
/// the heads in the model's order — a model's answers, written down to be scored
/// elsewhere.
pub fn predictions(
    t: &Trained,
    cache: &Path,
    split: &str,
    batch_size: usize,
) -> Result<String, String> {
    let s = Split::open(cache, split, t.desc.spec.outputs.len())?;
    let rows = cache.join(format!("{split}.jsonl"));
    let images = s
        .image_paths
        .iter()
        .enumerate()
        .map(|(i, image)| {
            image
                .clone()
                .ok_or_else(|| format!("{} row {}: no image", rows.display(), i + 1))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let pred = predict(&t.model, &s, t.mean, t.std, batch_size)?;
    Ok(written(&t.desc.spec, &images, &pred))
}

/// What [`predictions`] writes for frames `images`, given `pred[head][frame]`.
fn written(spec: &ModelSpec, images: &[String], pred: &[Vec<usize>]) -> String {
    let quoted = |s: &str| serde_json::to_string(s).expect("a string");
    let mut out = String::new();
    for (i, image) in images.iter().enumerate() {
        let classes: Vec<String> = spec
            .outputs
            .iter()
            .zip(pred)
            .map(|(o, p)| format!("{}: {}", quoted(&o.name), quoted(&o.classes[p[i]])))
            .collect();
        out += &format!(
            "{{\"image\": {}, \"predicted\": {{{}}}}}\n",
            quoted(image),
            classes.join(", ")
        );
    }
    out
}

/// Macro-F1 per head on `split`, rounded as the recipe rounds it, and their mean.
pub fn score(spec: &ModelSpec, split: &Split, pred: &[Vec<usize>]) -> (Value, f64) {
    let mut report = serde_json::Map::new();
    let mut sum = 0.0;
    for (h, out) in spec.outputs.iter().enumerate() {
        let (p, t): (Vec<usize>, Vec<usize>) = split
            .targets
            .iter()
            .zip(&pred[h])
            .filter(|(t, _)| t[h] != IGNORE)
            .map(|(t, &p)| (p, t[h] as usize))
            .unzip();
        let (f1, recall) = macro_f1(&p, &t, out.classes.len());
        let f1 = round4(f1);
        sum += f1;
        let recall: serde_json::Map<String, Value> = out
            .classes
            .iter()
            .zip(recall)
            .map(|(c, r)| (c.clone(), r.map(round4).map_or(Value::Null, Value::from)))
            .collect();
        report.insert(
            out.name.clone(),
            json!({"macro_f1": f1, "n": t.len(), "recall": recall}),
        );
    }
    let mean = round4(sum / spec.outputs.len() as f64);
    report.insert("mean_macro_f1".into(), json!(mean));
    (Value::Object(report), mean)
}

/// `model` after `epoch` as `model.safetensors` and `model.json` hold it: the weights, and
/// the description with what the run adds.
fn snapshot(
    run: &Run,
    model: &MobileNetV3Small,
    epoch: usize,
    report: &Value,
    steps: usize,
) -> Result<(Vec<u8>, String), String> {
    let bytes = mag(model.to_safetensors())?;
    let mut d = run.description.clone();
    let r = &run.recipe;
    d["arch"] = json!(run.spec.arch);
    d["calibration_applied"] = Value::Null;
    d["trained"] = json!({
        "by": "dash-train",
        "epoch": epoch,
        "steps": steps,
        "seed": r.seed,
        "recipe": {
            "epochs": r.epochs, "batch": r.batch, "lr": r.lr,
            "backbone_lr_scale": r.backbone_lr_scale, "weight_decay": r.weight_decay,
            "class_weight": format!("{:?}", r.class_weight).to_lowercase(),
            "pct_start": r.pct_start, "dropout": r.dropout,
            "crop_scale": [r.augment.scale.0, r.augment.scale.1],
            "crop_ratio": [r.augment.ratio.0, r.augment.ratio.1],
            "flip": r.augment.flip,
            "init": match &run.init {
                Init::Torchvision(p) => p.file_name().map_or(Value::Null, |n| json!(n.to_string_lossy())),
                Init::Scratch => Value::Null,
            },
        },
    });
    d["val_mean_macro_f1"] = report["mean_macro_f1"].clone();
    d["val"] = report.clone();
    let text = serde_json::to_string_pretty(&d).map_err(|e| e.to_string())?;
    Ok((bytes, text + "\n"))
}

fn save(dir: &Path, (bytes, text): &(Vec<u8>, String)) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    fs::write(dir.join("model.safetensors"), bytes).map_err(|e| e.to_string())?;
    fs::write(dir.join("model.json"), text).map_err(|e| e.to_string())
}

/// Where epoch `epoch` (counted from 0, as `metrics.jsonl` counts it) is kept.
pub fn epoch_dir(out: &Path, epoch: usize) -> PathBuf {
    out.join("epochs").join(format!("{epoch:02}"))
}

/// AdamW under `OneCycleLR`, as PyTorch steps a model with two parameter groups: the neck and
/// the heads on one schedule, the backbone (the parameters under `features.`) on a second, at a
/// lower peak; beta1 set before each step from the first schedule's momentum, which does not
/// depend on the peak, so it is every group's.
struct Optimiser {
    adamw: AdamW,
    heads: OneCycle,
    backbone: OneCycle,
    /// The steps taken.
    step: usize,
}

impl Optimiser {
    fn new(heads: OneCycle, backbone: OneCycle, weight_decay: f64) -> Self {
        Self {
            adamw: AdamW::new((heads.max_momentum, 0.999), 1e-8, weight_decay),
            heads,
            backbone,
            step: 0,
        }
    }

    /// The next step: each parameter, by name, after it, from its value and its gradient.
    fn step(
        &mut self,
        names: &[String],
        values: &[Tensor],
        grads: &[Tensor],
    ) -> dash_mag::Result<Vec<Tensor>> {
        let (heads, beta1) = self.heads.at(self.step);
        let backbone = self.backbone.at(self.step).0;
        self.step += 1;
        self.adamw.betas.0 = beta1;
        self.adamw.begin_step();
        names
            .iter()
            .zip(values)
            .zip(grads)
            .map(|((name, value), grad)| {
                let lr = if name.starts_with("features.") {
                    backbone
                } else {
                    heads
                };
                self.adamw.update(name, value, grad, lr)
            })
            .collect()
    }
}

/// One optimiser step on `b`, the loss's value before it: the forward pass in training under
/// `vjp`, with a dropout mask drawn from `draws` at the recipe's probability (none at 0), the
/// loss over the heads, and the optimiser's step on every parameter; then the new running
/// statistics.
fn train_step(
    model: &mut MobileNetV3Small,
    optim: &mut Optimiser,
    b: &Batch,
    class_weights: &[Vec<f32>],
    (draws, p): (&mut Rng, f64),
) -> dash_mag::Result<f32> {
    let x = Tensor::from_f32(&b.input, &b.shape)?;
    let keep = if p > 0.0 {
        Some(draws.bernoulli_keep(&[b.shape[0], NECK], p)?)
    } else {
        None
    };
    let (names, values): (Vec<String>, Vec<Tensor>) = model.parameters().into_iter().unzip();
    // The loss has a cotangent; the new running statistics, two outputs per batch norm, none.
    let mut cotangents = vec![Some(Tensor::scalar(1.0, DType::F32)?)];
    cotangents.resize(1 + 2 * model.running().len(), None);
    let (outs, grads) = vjp(
        |params| {
            let out = model
                .with_parameters(params)?
                .forward_train(&x, keep.as_ref().map(|k| (k, p)))?;
            let mut outs = vec![dash_mag::loss::loss(
                &out.logits,
                &b.targets,
                class_weights,
            )?];
            for s in out.running {
                outs.extend([s.mean, s.var]);
            }
            Ok(outs)
        },
        &values,
        &cotangents,
    )?;
    let value = outs[0].item()?;
    let running: Vec<Running> = outs[1..]
        .chunks_exact(2)
        .map(|s| Running {
            mean: s[0].clone(),
            var: s[1].clone(),
        })
        .collect();
    let updated = optim.step(&names, &values, &grads)?;
    *model = model.with_parameters(&updated)?;
    model.set_running(&running)?;
    let mut held: Vec<&Tensor> = updated.iter().collect();
    held.extend(running.iter().flat_map(|s| [&s.mean, &s.var]));
    held.extend(optim.adamw.state());
    dash_mag::eval(&held)?;
    Ok(value)
}

/// Train, validating after each epoch. Each epoch's weights and description are written
/// to [`epoch_dir`] as `model.safetensors` and `model.json`, so that runs can be compared
/// at a fixed epoch as well as at the one each selected; the best epoch's are written to
/// `run.out` as well, and every epoch's report is appended to `metrics.jsonl`.
///
/// The seed fixes the weights, whatever the number of threads: the initial weights and the
/// dropout masks are drawn on the host from a generator of the run's own, the seed's first fork,
/// and the shuffles and crops from another, the seed's own; on Flex no operation's result depends
/// on the pool's size.
pub fn train(run: &Run) -> Result<Outcome, String> {
    let r = &run.recipe;
    let heads = run.spec.outputs.len();
    fs::create_dir_all(&run.out).map_err(|e| e.to_string())?;
    let train_split = Split::open(&run.cache, "train", heads)?;
    let val_split = Split::open(&run.cache, "val", heads)?;
    let weights: Vec<Vec<f32>> = run
        .spec
        .outputs
        .iter()
        .enumerate()
        .map(|(h, o)| class_weights(&train_split.column(h), o.classes.len(), r.class_weight))
        .collect();

    let mut draws = Rng::new(r.seed).fork();
    let mut model = build(run, &mut draws)?;
    let per_epoch = train_split.len / r.batch;
    if per_epoch == 0 {
        return Err(format!(
            "{} training frames make no batch of {}",
            train_split.len, r.batch
        ));
    }
    let total = r.epochs * per_epoch;
    // The heads and the neck on the recipe's peak; the backbone on its own, lower one.
    let mut optim = Optimiser::new(
        OneCycle::new(r.lr, total, r.pct_start),
        OneCycle::new(r.lr * r.backbone_lr_scale, total, r.pct_start),
        r.weight_decay,
    );

    println!(
        "train {}  val {}  steps {total} ({per_epoch} an epoch)  class weights {}",
        train_split.len,
        val_split.len,
        run.spec
            .outputs
            .iter()
            .zip(&weights)
            .map(|(o, w)| format!(
                "{}={:?}",
                o.name,
                w.iter().map(|x| round4(f64::from(*x))).collect::<Vec<_>>()
            ))
            .collect::<Vec<_>>()
            .join("  ")
    );

    let (tx, rx) = mpsc::sync_channel::<Result<Batch, String>>(2);
    let stop_at = r.max_steps.unwrap_or(total).min(total);
    std::thread::scope(|s| {
        let train_split = &train_split;
        // The producer draws every shuffle and crop from one generator, so a seed fixes
        // them whatever the consumer's pace.
        s.spawn(move || {
            let mut rng = Rng::new(r.seed);
            let mut order: Vec<usize> = (0..train_split.len).collect();
            for _ in 0..r.epochs {
                rng.shuffle(&mut order);
                for chunk in order.chunks_exact(r.batch) {
                    let b = batch(
                        train_split,
                        chunk,
                        Some((&r.augment, &mut rng)),
                        run.mean,
                        run.std,
                    );
                    if tx.send(b).is_err() {
                        return;
                    }
                }
            }
        });

        let rx = rx;
        let mut step = 0;
        let mut best = f64::NEG_INFINITY;
        let mut best_epoch = None;
        let mut metrics = OpenOptions::new()
            .create(true)
            .append(true)
            .open(run.out.join("metrics.jsonl"))
            .map_err(|e| e.to_string())?;
        for epoch in 0..r.epochs {
            if step >= stop_at {
                break;
            }
            let t0 = Instant::now();
            let (mut total_loss, mut count, mut waited) = (0.0f64, 0usize, 0.0f64);
            for _ in 0..per_epoch {
                if step >= stop_at {
                    break;
                }
                let tw = Instant::now();
                let b = rx
                    .recv()
                    .map_err(|_| "the batch producer stopped".to_string())??;
                waited += tw.elapsed().as_secs_f64();
                let ts = Instant::now();
                let value = mag(train_step(
                    &mut model,
                    &mut optim,
                    &b,
                    &weights,
                    (&mut draws, r.dropout),
                ))?;
                total_loss += f64::from(value);
                count += 1;
                step += 1;
                if step <= 5 {
                    println!(
                        "step {step}: loss {value:.4}  {:.2} s",
                        ts.elapsed().as_secs_f64()
                    );
                }
            }
            let train_seconds = t0.elapsed().as_secs_f64();
            let pred = predict(&model, &val_split, run.mean, run.std, r.batch)?;
            let (mut report, mean) = score(&run.spec, &val_split, &pred);
            report["epoch"] = json!(epoch);
            report["train_loss"] = json!(round4(total_loss / count.max(1) as f64));
            report["seconds"] = json!((t0.elapsed().as_secs_f64() * 10.0).round() / 10.0);
            report["seconds_per_step"] = json!(round4(train_seconds / count.max(1) as f64));
            report["data_wait_per_step"] = json!(round4(waited / count.max(1) as f64));
            writeln!(metrics, "{report}").map_err(|e| e.to_string())?;
            println!(
                "epoch {epoch}  loss {}  mean macro-F1 {mean}  {}  ({} s, {} s a step)",
                report["train_loss"],
                run.spec
                    .outputs
                    .iter()
                    .map(|o| format!("{} {}", o.name, report[&o.name]["macro_f1"]))
                    .collect::<Vec<_>>()
                    .join("  "),
                report["seconds"],
                report["seconds_per_step"],
            );
            let snap = snapshot(run, &model, epoch, &report, step)?;
            save(&epoch_dir(&run.out, epoch), &snap)?;
            if mean > best {
                best = mean;
                best_epoch = Some(epoch);
                save(&run.out, &snap)?;
            }
        }
        drop(rx);
        Ok(Outcome {
            best_epoch,
            best_mean_macro_f1: best,
            steps: step,
        })
    })
}

#[cfg(test)]
mod tests {
    use dash_core::OutputSpec;

    use super::*;

    fn splitmix64(z: u64) -> u64 {
        let z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// The loop's optimiser over `dash-mag`'s `tests/fixtures/adamw_torch.json`, recorded from
    /// torch 2.13 on the CPU in float32: two groups as a run builds them, `AdamW([{backbone, lr
    /// 3e-4}, {heads, lr 1e-3}], weight_decay=0.05, foreach=False)` under
    /// `OneCycleLR(max_lr=[3e-4, 1e-3], total_steps=1875, pct_start=0.1)`, the parameters after
    /// each step in `checkpoints`. Element `i` of 12 starts at `init[i]`; its gradient at step `k`
    /// in group `g` is `2^-exp[i % 6] * (bias + u - 0.5)`, `bias` 0.25 for `i < 6` and 0 after, `u`
    /// the top 24 bits of `splitmix64((k << 16) | (g << 8) | i)` over 2^24.
    ///
    /// The bound is the one the Burn optimiser this replaced was held to, 1e-6: one f32 step at
    /// these magnitudes is 2.4e-7. Either group on the other's schedule, or beta1 left at its
    /// first value, moves the result past it.
    #[test]
    fn the_optimiser_steps_the_two_groups_as_pytorch() {
        let j: Value = serde_json::from_str(include_str!(
            "../../dash-mag/tests/fixtures/adamw_torch.json"
        ))
        .unwrap();
        let ints = |key: &str| -> Vec<usize> {
            let v = j[key].as_array().unwrap();
            v.iter().map(|x| x.as_u64().unwrap() as usize).collect()
        };
        let (steps, exp, checkpoints) = (
            j["steps"].as_u64().unwrap() as usize,
            ints("exp"),
            ints("checkpoints"),
        );
        let init: Vec<f32> = j["init"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let grad = |k: usize, g: usize| -> Tensor {
            let v: Vec<f32> = (0..init.len())
                .map(|i| {
                    let bits = splitmix64(((k as u64) << 16) | ((g as u64) << 8) | i as u64) >> 40;
                    let u = bits as f64 / (1u64 << 24) as f64;
                    let bias = if i < 6 { 0.25 } else { 0.0 };
                    (2f64.powi(-(exp[i % 6] as i32)) * (bias + u - 0.5)) as f32
                })
                .collect();
            Tensor::from_f32(&v, &[v.len()]).unwrap()
        };
        let names = [
            "features.0.0.weight".to_string(),
            "heads.0.weight".to_string(),
        ];
        let mut values = vec![Tensor::from_f32(&init, &[init.len()]).unwrap(); 2];
        let mut optim = Optimiser::new(
            OneCycle::new(1e-3, steps, 0.1),
            OneCycle::new(3e-4, steps, 0.1),
            0.05,
        );
        let (mut worst, mut seen) = (0f64, 0);
        for k in 0..steps {
            let grads = [grad(k, 0), grad(k, 1)];
            values = optim.step(&names, &values, &grads).unwrap();
            if checkpoints.contains(&(k + 1)) {
                for (g, p) in values.iter().enumerate() {
                    let got = p.to_f32().unwrap();
                    let want = j["groups"][g]["at"][seen].as_array().unwrap();
                    for (a, b) in got.iter().zip(want) {
                        worst = worst.max((f64::from(*a) - b.as_f64().unwrap()).abs());
                    }
                }
                seen += 1;
            }
        }
        assert_eq!(seen, checkpoints.len());
        assert!(worst < 1e-6, "worst difference {worst:e}");
    }

    #[test]
    fn each_frame_is_written_with_its_own_classes_in_the_models_head_order() {
        let head = |name: &str, classes: &[&str]| OutputSpec {
            name: name.into(),
            classes: classes.iter().map(|c| c.to_string()).collect(),
        };
        let spec = ModelSpec {
            arch: "mobilenet_v3_small".into(),
            outputs: vec![head("zone", &["x", "y", "z"]), head("angle", &["p", "q"])],
            undefined_when: Vec::new(),
        };
        let images = [
            "a.jpg".to_string(),
            "b \"1\".jpg".to_string(),
            "c.jpg".to_string(),
        ];
        let text = written(&spec, &images, &[vec![2, 0, 1], vec![0, 1, 1]]);
        assert_eq!(
            text,
            "{\"image\": \"a.jpg\", \"predicted\": {\"zone\": \"z\", \"angle\": \"p\"}}\n\
             {\"image\": \"b \\\"1\\\".jpg\", \"predicted\": {\"zone\": \"x\", \"angle\": \"q\"}}\n\
             {\"image\": \"c.jpg\", \"predicted\": {\"zone\": \"y\", \"angle\": \"q\"}}\n"
        );
    }
}
