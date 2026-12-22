//! The files of a run of M-2's loop, in one directory: the settings both units read, the
//! adapter's first version, an item for each problem the run takes, the graph, and the door's
//! arguments that submit it with them.
//!
//! The staleness bound is the graph's `stale`, a flag with no default: it is set from measured
//! figures, by a dated entry, not by this program.

use std::path::{Path, PathBuf};

use dash_mag::DType;

use crate::policy::{AdapterShape, Policy};
use crate::pool::{self, Layout, Run};
use crate::task;

/// The run's settings from the command line, after `DIR SNAPSHOT TRAIN.jsonl`.
struct Flags {
    job: String,
    take: u32,
    stale: Option<u32>,
    steps: usize,
    first: usize,
    seed: u64,
    run: Run,
}

fn flags(rest: &[String]) -> Result<Flags, String> {
    let mut f = Flags {
        job: "rollout-learn".into(),
        take: 4,
        stale: None,
        steps: 100,
        first: 0,
        seed: 0,
        run: Run {
            group: 8,
            max_new: 384,
            positions: 1024,
            dtype: DType::BF16,
            rank: 16,
            alpha: 32.0,
            clip: 0.2,
            rate: 2e-5,
            replay: true,
            stale: 0,
        },
    };
    let mut it = rest.iter();
    while let Some(flag) = it.next() {
        let value = it.next().ok_or_else(|| format!("{flag} wants a value"))?;
        let bad = |e: &dyn std::fmt::Display| format!("{flag} {value}: {e}");
        macro_rules! parse {
            ($field:expr) => {
                $field = value.parse().map_err(|e| bad(&e))?
            };
        }
        match flag.as_str() {
            "--job" => f.job = value.clone(),
            "--k" => parse!(f.take),
            "--stale" => f.stale = Some(value.parse().map_err(|e| bad(&e))?),
            "--steps" => parse!(f.steps),
            "--first" => parse!(f.first),
            "--seed" => parse!(f.seed),
            "--group" => parse!(f.run.group),
            "--max-new" => parse!(f.run.max_new),
            "--positions" => parse!(f.run.positions),
            "--rank" => parse!(f.run.rank),
            "--alpha" => parse!(f.run.alpha),
            "--clip" => parse!(f.run.clip),
            "--rate" => parse!(f.run.rate),
            "--replay" => parse!(f.run.replay),
            "--dtype" => {
                f.run.dtype = match value.as_str() {
                    "bf16" => DType::BF16,
                    "f32" => DType::F32,
                    _ => return Err(bad(&"bf16 or f32")),
                }
            }
            _ => return Err(format!("{flag}: not a setting")),
        }
    }
    f.run.stale = f.stale.ok_or(
        "--stale is the graph's staleness bound, set from measured figures: give it, there is \
         no default",
    )?;
    if f.take == 0 || f.steps == 0 || f.run.group == 0 || f.run.max_new == 0 {
        return Err("--k, --steps, --group and --max-new may not be 0".into());
    }
    Ok(f)
}

fn absolute(path: &Path) -> Result<PathBuf, String> {
    std::fs::canonicalize(path).map_err(|e| format!("{path:?}: {e}"))
}

/// The live bytes of the device, where its side counts them.
fn live() -> Option<u64> {
    dash_mag::memory().map(|m| m.active as u64)
}

/// `prepare DIR SNAPSHOT TRAIN.jsonl [flags]`: the run's files in DIR, and what each part's
/// memory was read as on this device.
pub fn prepare(args: &[String]) -> Result<(), String> {
    let [dir, snapshot, train, rest @ ..] = args else {
        return Err("prepare DIR SNAPSHOT TRAIN.jsonl [flags]".into());
    };
    let f = flags(rest)?;
    let (dir, snapshot, train) = (Path::new(dir), Path::new(snapshot), Path::new(train));
    let e = |e: dash_mag::Error| e.0;
    std::fs::create_dir_all(dir.join("items")).map_err(|e| format!("{dir:?}: {e}"))?;
    let problems = task::read(train)?;
    if problems.is_empty() {
        return Err(format!("{train:?}: no problems"));
    }
    // Each part's memory, read on this device as train-resnet reads its pairs': the live bytes
    // after the policy is made, after a group of the first problem is sampled, and after the
    // learner's gradient and step on it, less those before. CubeCL keeps no peak of its own, so
    // this is the floor of the peak between them.
    dash_mag::synchronize().map_err(e)?;
    let before = live();
    let shape = AdapterShape {
        rank: f.run.rank,
        alpha: f.run.alpha,
    };
    let run = &f.run;
    let mut policy = (Policy::load(
        snapshot,
        run.dtype,
        run.positions,
        shape,
        f.seed,
        run.replay,
    ))
    .map_err(e)?;
    let adapter = dir.join("adapter-0.safetensors");
    std::fs::write(&adapter, pool::adapter_blob(&policy, 0)?).map_err(|e| e.to_string())?;
    let layout = Layout::of(run, policy.capacity())?;
    // Every problem the run takes, its prompt within the rows' room.
    let items = f.steps * f.take as usize;
    let indices: Vec<usize> = (0..items).map(|i| (f.first + i) % problems.len()).collect();
    let mut longest = 0;
    for &i in &indices {
        let prompt = (policy.encode(&task::prompt(&problems[i].question))).map_err(e)?;
        if prompt.len() > layout.prompt {
            return Err(format!(
                "problem {i}'s prompt is {} tokens, and {} positions less {} new tokens leave {}",
                prompt.len(),
                policy.capacity(),
                run.max_new,
                layout.prompt
            ));
        }
        longest = longest.max(prompt.len());
    }
    let mut high = live();
    let first = &problems[indices[0]];
    let prompt = (policy.encode(&task::prompt(&first.question))).map_err(e)?;
    let samples = (policy.rollouts(&prompt, run.group, f.seed, run.max_new)).map_err(e)?;
    dash_mag::synchronize().map_err(e)?;
    let rolled = live();
    high = high.max(rolled);
    let rollout_memory = rolled.zip(before).map(|(h, b)| h.saturating_sub(b));
    let tokens: Vec<&[i32]> = samples.iter().map(|s| s.tokens.as_slice()).collect();
    let old: Vec<Vec<f32>> = samples.iter().map(|s| s.logprobs.clone()).collect();
    let ones = vec![1.0; samples.len()];
    if tokens.iter().any(|t| !t.is_empty()) {
        let g = (policy.gradient(&prompt, &tokens, &old, &ones, run.clip)).map_err(e)?;
        let kept = policy.factors();
        policy.score_under(&kept, &prompt, &tokens).map_err(e)?;
        policy.apply(&g.grads, run.rate, &[&g.loss]).map_err(e)?;
        dash_mag::synchronize().map_err(e)?;
        high = high.max(live());
    }
    let learn_memory = high.zip(before).map(|(h, b)| h.saturating_sub(b));
    let model = snapshot.join("model.safetensors");
    let model_bytes = std::fs::metadata(&model)
        .map_err(|e| format!("{model:?}: {e}"))?
        .len();
    // Where the side counts no bytes, twice the checkpoint's file: it is read whole before the
    // decoder is made of it.
    let floor = 2 * model_bytes;
    let memory = (
        rollout_memory.unwrap_or(floor).max(model_bytes),
        learn_memory.unwrap_or(floor).max(model_bytes),
    );
    std::fs::write(dir.join("run.json"), run.to_json()).map_err(|e| e.to_string())?;
    let mut args: Vec<PathBuf> = Vec::new();
    for (i, &index) in indices.iter().enumerate() {
        if index >= 1 << 24 {
            return Err(format!("problem {index}: an f32 holds an index below 2^24"));
        }
        let path = dir.join(format!("items/problem-{i}.safetensors"));
        pool::f32_file(&path, "problem", &[index as f32])?;
        args.extend(["--item".into(), "problem".into(), absolute(&path)?]);
    }
    let weights = [
        absolute(&model)?,
        absolute(&snapshot.join("config.json"))?,
        absolute(&snapshot.join("tokenizer.json"))?,
        absolute(train)?,
        absolute(&dir.join("run.json"))?,
        absolute(&adapter)?,
    ];
    let parts = pool::Parts {
        job: &f.job,
        seed: f.seed,
        take: f.take,
        stale: run.stale,
        layout,
        dtype: run.dtype,
        weights: std::array::from_fn(|i| weights[i].as_path()),
        memory,
    };
    let graph = dir.join(format!("{}.json", f.job));
    std::fs::write(&graph, pool::graph(&parts)?).map_err(|e| e.to_string())?;
    for w in weights {
        args.extend(["--weight".into(), w]);
    }
    let mut lines = vec![absolute(&graph)?.to_string_lossy().into_owned()];
    lines.extend(args.iter().map(|a| a.to_string_lossy().into_owned()));
    std::fs::write(dir.join("submit.args"), lines.join("\n") + "\n").map_err(|e| e.to_string())?;
    let read = |m: Option<u64>| match m {
        Some(_) => "read on this device",
        None => "the side counts no bytes: twice the checkpoint's file",
    };
    println!(
        "{}: {items} items of {} problems from {}, K {}, stale {}, a group of {} up to {} new \
         tokens, prompts up to {longest} of {} tokens; rows of {} and {} bytes; rollout's \
         memory {} bytes ({}), learn's {} bytes ({})",
        f.job,
        problems.len(),
        f.first,
        f.take,
        run.stale,
        run.group,
        run.max_new,
        layout.prompt,
        layout.rolled() * 4,
        layout.learned() * 4,
        memory.0,
        read(rollout_memory),
        memory.1,
        read(learn_memory),
    );
    Ok(())
}
