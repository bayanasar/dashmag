//! The files of a run of M-2's loop, in one directory: the settings both units read, the
//! adapter's first version, an item for each problem the run takes, the graph, and the door's
//! arguments that submit it with them.
//!
//! The staleness bound is the graph's `stale`, a flag with no default: it is set from measured
//! figures, by a dated entry, not by this program.
//!
//! Each part's memory, which the graph states and the pool places by, is read on the device this
//! runs on: what the part's own unit takes of it, made of the run's files and put through the
//! widest work of the run ([`rollout_memory`], [`learn_memory`]). A graph states one figure a part
//! for every device, so it is that of the kind of device `prepare` ran on.

use std::path::{Path, PathBuf};

use dash_mag::{DType, Memory};
use mag_mar::unit::{Unit, UnitError, Weight};

use crate::policy::{AdapterShape, Policy, Sampled};
use crate::pool::{self, ADAPTER, Layout, Learn, Learned, Rolled, Rollout, Run};
use crate::task;
use crate::turn::turn;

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
    if f.take == 0 || f.steps == 0 || f.run.max_new == 0 {
        return Err("--k, --steps and --max-new may not be 0".into());
    }
    if f.run.group < 2 {
        return Err(format!(
            "--group {}: a group is 2 samples at least, as a sample alone has no advantage and \
             nothing is learned",
            f.run.group
        ));
    }
    Ok(f)
}

fn absolute(path: &Path) -> Result<PathBuf, String> {
    std::fs::canonicalize(path).map_err(|e| format!("{path:?}: {e}"))
}

/// The most the device has held for this process, by its side's count `m`: on CUDA and ROCm every
/// byte CubeCL has reserved, in use or kept for reuse, since it keeps no peak and gives little
/// back; on MLX the peak of the live arrays, and what the cache may keep beside them.
fn most(m: Memory) -> u64 {
    match m.peak {
        Some(peak) => (peak + pool::CACHE_LIMIT) as u64,
        None => (m.active + m.cache) as u64,
    }
}

/// The most the device held for this process at the readings since it was made, less what it held
/// then. The process's context on the device, some hundreds of MB on CUDA and ROCm, is in no
/// side's count, and so not in this.
struct Meter {
    before: u64,
    most: Option<u64>,
}

impl Meter {
    /// Of what is made from here on: what was freed before goes back to the device first.
    fn new() -> Result<Meter, String> {
        dash_mag::synchronize().map_err(|e| e.0)?;
        dash_mag::clear_cache();
        dash_mag::synchronize().map_err(|e| e.0)?;
        dash_mag::reset_peak_memory();
        Ok(Meter {
            before: dash_mag::memory().map_or(0, |m| match m.peak {
                Some(_) => m.active as u64,
                None => most(m),
            }),
            most: None,
        })
    }

    fn read(&mut self) -> Result<(), String> {
        dash_mag::synchronize().map_err(|e| e.0)?;
        self.most = self.most.max(dash_mag::memory().map(most));
        Ok(())
    }

    /// `None` where the side counts nothing, as Flex.
    fn taken(&self) -> Option<u64> {
        self.most.map(|m| m.saturating_sub(self.before))
    }
}

/// The unit `make` makes of the files `paths`, as a member makes it of its blobs.
fn unit<T>(paths: &[&Path], make: fn(&[Weight<'_>]) -> Result<T, UnitError>) -> Result<T, String> {
    let blob = blob();
    let weights: Vec<Weight<'_>> = (paths.iter())
        .map(|path| Weight { blob: &blob, path })
        .collect();
    make(&weights).map_err(|e| e.to_string())
}

/// A blob no unit here reads: it reads the file beside it.
fn blob() -> mag_by::Blob {
    mag_by::Blob {
        hash: String::new(),
        bytes: 0,
        keep: mag_by::Trust::Site,
    }
}

/// What a part's unit takes of this device, `None` where the side counts nothing; and what it gave
/// in the work that was read over.
type Read<T> = (Option<u64>, Vec<T>);

/// What each part's unit, `rollout`'s of the files `paths`, takes of this device over the run's
/// widest work: `rollout` over the longest and the shortest of the `prompts`, each with its
/// problem's index, and `learn` over steps on `take` groups of the longest.
fn memory(
    paths: &[&Path; 6],
    prompts: &[(usize, Vec<i32>)],
    take: u32,
    seed: u64,
) -> Result<(Read<Rolled>, Read<Learned>), String> {
    let length = |p: &&(usize, Vec<i32>)| p.1.len();
    let (Some(longest), Some(shortest)) = (
        prompts.iter().max_by_key(length),
        prompts.iter().min_by_key(length),
    ) else {
        return Err("no prompts".into());
    };
    Ok((
        rollout_memory(paths, &[longest.0, shortest.0], seed)?,
        learn_memory(&pool::learner_s(paths), take, longest)?,
    ))
}

/// What `rollout`'s unit, of the files `paths`, takes of this device: made, and a group sampled of
/// each of `problems`, the adapter given again after each, as a version is. The groups.
fn rollout_memory(paths: &[&Path], problems: &[usize], seed: u64) -> Result<Read<Rolled>, String> {
    let mut meter = Meter::new()?;
    let mut rollout = unit(paths, Rollout::new)?;
    meter.read()?;
    let mut groups = Vec::new();
    for &problem in problems {
        groups.push(rollout.roll(&turn(), problem as u64, seed)?);
        meter.read()?;
        let (blob, path) = (blob(), paths[ADAPTER]);
        let version = Weight { blob: &blob, path };
        rollout
            .weight(ADAPTER, version)
            .map_err(|e| e.to_string())?;
        meter.read()?;
    }
    Ok((meter.taken(), groups))
}

/// What `learn`'s unit, of the files `paths`, takes of this device: made, and two steps on `take`
/// groups of the widest rows of the run, `prompt`, its problem's index with it, and every sample at
/// its full length, each group with an advantage, so with a gradient; at the second step each is of
/// the version before, and so scored under it too. The steps move nothing: the rate is 0. Their
/// rows.
fn learn_memory(
    paths: &[&Path],
    take: u32,
    (problem, prompt): &(usize, Vec<i32>),
) -> Result<Read<Learned>, String> {
    let mut meter = Meter::new()?;
    let mut learn = unit(paths, Learn::new)?;
    learn.run.rate = 0.0;
    meter.read()?;
    let (group, max_new) = (learn.run.group, learn.run.max_new);
    let widest = Rolled {
        problem: *problem as u64,
        version: 0,
        seed: 0,
        prompt: prompt.clone(),
        samples: vec![
            Sampled {
                tokens: vec![prompt[0]; max_new],
                logprobs: vec![-1.0; max_new],
                finished: false,
            };
            group
        ],
        rewards: (0..group).map(|i| (i % 2) as f32).collect(),
        waited: 0.0,
        worked: 0.0,
    };
    let batch = vec![widest; take as usize];
    let mut rows = Vec::new();
    for _ in 0..=learn.run.stale.min(1) {
        rows.extend(learn.learn(&turn(), &batch, &vec![0; batch.len()])?.0);
        meter.read()?;
    }
    Ok((meter.taken(), rows))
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
    let shape = AdapterShape {
        rank: f.run.rank,
        alpha: f.run.alpha,
    };
    let run = &f.run;
    let policy = (Policy::load(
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
    let mut prompts: Vec<(usize, Vec<i32>)> = Vec::new();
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
        prompts.push((i, prompt));
    }
    drop(policy);
    let longest = prompts.iter().map(|(_, prompt)| prompt.len()).max();
    let model = snapshot.join("model.safetensors");
    let model_bytes = std::fs::metadata(&model)
        .map_err(|e| format!("{model:?}: {e}"))?
        .len();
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
    let paths: [&Path; 6] = std::array::from_fn(|i| weights[i].as_path());
    let ((rollout_memory, _), (learn_memory, _)) = memory(&paths, &prompts, f.take, f.seed)?;
    // Where the side counts no bytes, twice the checkpoint's file: it is read whole before the
    // decoder is made of it.
    let floor = 2 * model_bytes;
    let memory = (
        rollout_memory.unwrap_or(floor).max(model_bytes),
        learn_memory.unwrap_or(floor).max(model_bytes),
    );
    let parts = pool::Parts {
        job: &f.job,
        seed: f.seed,
        take: f.take,
        stale: run.stale,
        layout,
        dtype: run.dtype,
        weights: paths,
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
         tokens, prompts up to {} of {} tokens; rows of {} and {} bytes; rollout's \
         memory {} bytes ({}), learn's {} bytes ({})",
        f.job,
        problems.len(),
        f.first,
        f.take,
        run.stale,
        run.group,
        run.max_new,
        longest.unwrap_or(0),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pool::{Under, tiny};

    /// Each part's memory is read over the run's widest work, whatever the side counts of it: the
    /// groups of the longest prompt and of the shortest, and two steps on K groups of the longest,
    /// every sample at its full length and every group with a gradient, the second step's scored
    /// under the version before besides.
    #[test]
    fn the_memory_is_read_over_the_widest_work() {
        let dir = std::env::temp_dir().join(format!("rollout-learn-widest-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        tiny::snapshot(&dir.join("snapshot"));
        // The second problem's prompt is the longest, the third's the shortest.
        let problems = ["one two", "one two three", "one"]
            .map(|q| serde_json::json!({ "question": q, "answer": "#### 1" }).to_string());
        std::fs::write(dir.join("train.jsonl"), problems.join("\n")).unwrap();
        let args = format!(
            "{0}/run {0}/snapshot {0}/train.jsonl --k 2 --stale 2 --steps 2 --first 1 --group 4 \
             --max-new 8 --positions 64 --dtype f32 --rank 4 --alpha 8",
            dir.display()
        );
        let args: Vec<String> = args.split(' ').map(String::from).collect();
        prepare(&args).unwrap();
        let paths = [
            "snapshot/model.safetensors",
            "snapshot/config.json",
            "snapshot/tokenizer.json",
            "train.jsonl",
            "run/run.json",
            "run/adapter-0.safetensors",
        ]
        .map(|file| dir.join(file));
        // Its items are the problems from the second on, and from the first again after the last.
        let items = [0, 1, 2, 3].map(|i| {
            let bytes = std::fs::read(dir.join(format!("run/items/problem-{i}.safetensors")));
            let bytes = bytes.unwrap();
            let read = safetensors::SafeTensors::deserialize(&bytes).unwrap();
            let index = read.tensor("problem").unwrap();
            f32::from_le_bytes(index.data().try_into().unwrap())
        });
        assert_eq!(items, [1.0, 2.0, 0.0, 1.0]);
        // Where the side counts no bytes, each part's memory is twice the checkpoint's file.
        if dash_mag::memory().is_none() {
            let graph = std::fs::read_to_string(dir.join("run/rollout-learn.json")).unwrap();
            let graph: serde_json::Value = serde_json::from_str(&graph).unwrap();
            let twice = 2 * std::fs::metadata(&paths[0]).unwrap().len();
            for part in [0, 1] {
                assert_eq!(graph["parts"][part]["memory_bytes"], twice);
            }
        }
        let paths = paths.each_ref().map(|path| path.as_path());
        let mut rollout = unit(&paths, Rollout::new).unwrap();
        let prompts: Vec<(usize, Vec<i32>)> = (0..3)
            .map(|i| (i, rollout.roll(&turn(), i as u64, 0).unwrap().prompt))
            .collect();
        let ((_, groups), (_, rows)) = memory(&paths, &prompts, 2, 0).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let sampled: Vec<u64> = groups.iter().map(|g| g.problem).collect();
        assert_eq!(sampled, [1, 2]);
        let steps: Vec<u64> = rows.iter().map(|r| r.step).collect();
        assert_eq!(steps, [0, 0, 1, 1]);
        for r in &rows {
            assert_eq!((r.problem, r.tokens), (1, 4 * 8), "{r:?}");
            assert!(r.group_learned, "{r:?}");
            assert_eq!(r.under, [Under::Gradient, Under::Older][r.step as usize]);
        }
    }

    /// A group of one sample has no advantage whatever its reward, so that no step of the run
    /// would learn: the run is refused before anything is written.
    #[test]
    fn a_group_is_two_samples_at_least() {
        let of = |group: &str| {
            let args = ["--stale", "2", "--group", group].map(String::from);
            flags(&args).map(|f| f.run.group)
        };
        for group in ["0", "1"] {
            let why = of(group).unwrap_err();
            assert!(why.contains("2 samples at least"), "{why}");
        }
        assert_eq!(of("2"), Ok(2));
    }

    #[test]
    fn what_is_kept_for_reuse_is_counted() {
        // CubeCL's count has no peak: all it has reserved.
        let cube = Memory {
            active: 3,
            peak: None,
            cache: 2,
        };
        assert_eq!(most(cube), 5);
        // MLX's has one, above what is live now, and a cache of its own bound.
        let mlx = Memory {
            peak: Some(7),
            ..cube
        };
        assert_eq!(most(mlx), 7 + (2 << 30));
    }
}
