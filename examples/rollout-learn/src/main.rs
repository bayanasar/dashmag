//! M-2's rollout-and-learn example: Qwen2.5-0.5B-Instruct, as published, with a LoRA adapter on
//! its attention, sampled on GSM8K's training problems and trained with a clipped policy
//! gradient, the rewards normalised within each problem's group of samples. The model is
//! dash-models' decoder; the algorithm, the prompt and the reward are this example's.
//!
//! ```text
//! cargo build --release -p rollout-learn --features cuda
//! rollout-learn standalone SNAPSHOT TRAIN.jsonl [--steps N] [--prompts P] [--group G] ...
//!     [--save DIR] [--from DIR]
//! rollout-learn bench SNAPSHOT TRAIN.jsonl [--prompts P] [--group G] [--max-new M]
//! rollout-learn eval SNAPSHOT TEST.jsonl [--prompts P] [--group G] [--from DIR] [--against LINE]
//! rollout-learn prepare DIR SNAPSHOT TRAIN.jsonl --stale S [--k K] [--group G] [--steps N] ...
//! MAG_START=start.json rollout-learn          # a member of a pool, as `mag-mar` is started
//! rollout-learn door ...                      # the door's command, as `mag-mar door`
//! rollout-learn report LEDGER RESULTS [--job JOB] [--standalone DEVICE=TOKENS_PER_SECOND]...
//! ```
//!
//! `SNAPSHOT` is a transformers snapshot directory of the checkpoint, `TRAIN.jsonl` GSM8K's
//! training split as OpenAI publishes it. `standalone` runs the learner's steps on one device, no
//! pool: each step samples `G` rollouts of each of `P` problems, scores every sampled token again
//! as the learner, and steps on the adapter; a JSON line a step says the reward, the tokens, the
//! times and the gap between the two log-probabilities of each token. `bench` samples alone, for
//! the device's standalone rollout throughput. `eval` samples and scores `P` problems from
//! `--first` without learning, one line for all: the mean reward of an adapter, or of the
//! checkpoint alone, on problems held out, with each problem's mean reward. `--against` names a
//! file holding another `eval`'s line of the same problems and seeds, and adds the paired
//! difference, this run's less that one's, its mean over the problems and its standard error.
//! `--save` writes the adapter after the last step, in PEFT's format, and `--from` starts from
//! one.
//!
//! Over a pool, M-2's loop ([`pool`]): `prepare` writes a run's files and graph ([`prepare`]),
//! the program started as a member carries the loop's two units, and `report` reads a finished
//! run's ledger and the learner's results for what M-2's acceptance reads ([`mod@report`]).

mod policy;
mod pool;
mod prepare;
mod report;
mod task;
mod turn;

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use dash_mag::DType;
use policy::{AdapterShape, Policy, advantages, seconds};

/// The run's settings, from the command line.
#[derive(Clone, Debug)]
struct Settings {
    snapshot: PathBuf,
    train: PathBuf,
    steps: usize,
    prompts: usize,
    group: usize,
    max_new: usize,
    rate: f64,
    clip: f32,
    rank: usize,
    alpha: f64,
    seed: u64,
    first: usize,
    dtype: DType,
    /// Where the adapter is written after the last step, in PEFT's format.
    save: Option<PathBuf>,
    /// The positions a sequence holds, prompt and samples: the decoding step's capacity.
    positions: usize,
    /// Whether the decoding step is recorded once and replayed (CUDA and ROCm).
    replay: bool,
    /// An adapter in PEFT's format to start from, in the place of a new one.
    from: Option<PathBuf>,
    /// A file whose first line is another `eval`'s, for the paired difference.
    against: Option<PathBuf>,
}

fn settings(args: &[String]) -> Result<Settings, String> {
    let [snapshot, train, rest @ ..] = args else {
        return Err("SNAPSHOT and TRAIN.jsonl first".into());
    };
    let mut s = Settings {
        snapshot: snapshot.into(),
        train: train.into(),
        steps: 4,
        prompts: 4,
        group: 8,
        max_new: 384,
        rate: 2e-5,
        clip: 0.2,
        rank: 16,
        alpha: 32.0,
        seed: 0,
        first: 0,
        dtype: DType::BF16,
        save: None,
        positions: 1024,
        replay: true,
        from: None,
        against: None,
    };
    let mut it = rest.iter();
    while let Some(flag) = it.next() {
        let value = it.next().ok_or_else(|| format!("{flag} wants a value"))?;
        let bad = |e: &dyn std::fmt::Display| format!("{flag} {value}: {e}");
        match flag.as_str() {
            "--steps" => s.steps = value.parse().map_err(|e| bad(&e))?,
            "--prompts" => s.prompts = value.parse().map_err(|e| bad(&e))?,
            "--group" => s.group = value.parse().map_err(|e| bad(&e))?,
            "--max-new" => s.max_new = value.parse().map_err(|e| bad(&e))?,
            "--rate" => s.rate = value.parse().map_err(|e| bad(&e))?,
            "--clip" => s.clip = value.parse().map_err(|e| bad(&e))?,
            "--rank" => s.rank = value.parse().map_err(|e| bad(&e))?,
            "--alpha" => s.alpha = value.parse().map_err(|e| bad(&e))?,
            "--seed" => s.seed = value.parse().map_err(|e| bad(&e))?,
            "--first" => s.first = value.parse().map_err(|e| bad(&e))?,
            "--save" => s.save = Some(value.into()),
            "--positions" => s.positions = value.parse().map_err(|e| bad(&e))?,
            "--replay" => s.replay = value.parse().map_err(|e| bad(&e))?,
            "--from" => s.from = Some(value.into()),
            "--against" => s.against = Some(value.into()),
            "--dtype" => {
                s.dtype = match value.as_str() {
                    "bf16" => DType::BF16,
                    "f32" => DType::F32,
                    _ => return Err(bad(&"bf16 or f32")),
                }
            }
            _ => return Err(format!("{flag}: not a setting")),
        }
    }
    Ok(s)
}

/// The seed of problem `problem`'s group at learner step `step`: one draw a group, named in the
/// ledger once a pool runs it.
fn group_seed(run: u64, step: usize, problem: usize) -> u64 {
    // splitmix64 of the three, so that neighbours are far apart.
    let mut z = run
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((step as u64) << 32)
        .wrapping_add(problem as u64);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The larger of two gaps, NaN if either is: a NaN log-probability is the finding, and
/// `f32::max` would drop it.
fn worse(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else {
        a.max(b)
    }
}

/// The gaps between two lists of log-probabilities of the same tokens: their largest, their mean
/// and how many. A NaN gap makes both NaN.
fn gaps(a: &[Vec<f32>], b: &[Vec<f32>]) -> (f32, f64, usize) {
    let mut worst = 0f32;
    let (mut sum, mut n) = (0f64, 0usize);
    for (x, y) in a.iter().zip(b) {
        for (p, q) in x.iter().zip(y) {
            let d = (p - q).abs();
            worst = worse(worst, d);
            sum += d as f64;
            n += 1;
        }
    }
    (worst, sum / n.max(1) as f64, n)
}

/// The mean of the problems' differences, `ours` less `theirs`, and its standard error: the
/// differences' sample standard deviation over the square root of their count.
fn paired(ours: &[f64], theirs: &[f64]) -> Result<(f64, f64), String> {
    if ours.len() != theirs.len() || ours.len() < 2 {
        return Err(format!(
            "--against: {} problems here and {} there; the same problems, at least 2",
            ours.len(),
            theirs.len()
        ));
    }
    let n = ours.len() as f64;
    let d: Vec<f64> = ours.iter().zip(theirs).map(|(a, b)| a - b).collect();
    let mean = d.iter().sum::<f64>() / n;
    let var = d.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    Ok((mean, (var / n).sqrt()))
}

/// Each problem's mean reward, from the first line of an `eval`'s output.
fn problem_rewards(path: &std::path::Path) -> Result<Vec<f64>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let line: serde_json::Value = serde_json::from_str(text.lines().next().unwrap_or(""))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    line["problem_rewards"]
        .as_array()
        .and_then(|a| a.iter().map(|v| v.as_f64()).collect())
        .ok_or_else(|| format!("{}: no problem_rewards, not an eval's", path.display()))
}

fn run(command: &str, s: &Settings) -> Result<(), String> {
    if s.against.is_some() && command != "eval" {
        return Err("--against is eval's".into());
    }
    // Read before the run, so that a file that is not an eval's line stops it at once.
    let against = s.against.as_deref().map(problem_rewards).transpose()?;
    let problems = task::read(&s.train)?;
    if problems.is_empty() || s.prompts == 0 || s.group == 0 || s.max_new == 0 {
        return Err(format!(
            "{} problems, {} prompts a step, groups of {} and {} new tokens: none may be 0",
            problems.len(),
            s.prompts,
            s.group,
            s.max_new
        ));
    }
    if command == "standalone" && s.group == 1 {
        return Err("--group 1: a sample alone has no advantage, and nothing is learned".into());
    }
    let shape = AdapterShape {
        rank: s.rank,
        alpha: s.alpha,
    };
    let mut policy = Policy::load(&s.snapshot, s.dtype, s.positions, shape, s.seed, s.replay)
        .map_err(|e| e.0)?;
    if let Some(dir) = &s.from {
        let read = |name: &str| std::fs::read(dir.join(name)).map_err(|e| format!("{e}"));
        let config = String::from_utf8(read(ADAPTER_CONFIG)?).map_err(|e| format!("{e}"))?;
        policy
            .set_adapter(&config, &read(ADAPTER_WEIGHTS)?)
            .map_err(|e| e.0)?;
    }
    let steps = if command == "standalone" { s.steps } else { 1 };
    for step in 0..steps {
        let started = Instant::now();
        let (mut sampled_tokens, mut rewards_all) = (0usize, Vec::new());
        let (mut rollout_s, mut score_s, mut learn_s) = (0f64, 0f64, 0f64);
        let (mut worst, mut mean_sum, mut scored) = (0f32, 0f64, 0usize);
        let (mut loss_sum, mut clipped_sum, mut finished) = (0f64, 0f64, 0usize);
        let (mut learned, mut learned_prompts) = (0usize, 0usize);
        let mut per_problem = Vec::with_capacity(s.prompts);
        for k in 0..s.prompts {
            let index = (s.first + step * s.prompts + k) % problems.len();
            let problem = &problems[index];
            let prompt = policy
                .encode(&task::prompt(&problem.question))
                .map_err(|e| e.0)?;
            let t = Instant::now();
            let seed = group_seed(s.seed, step, index);
            let samples = policy
                .rollouts(&prompt, s.group, seed, s.max_new)
                .map_err(|e| e.0)?;
            rollout_s += seconds(t);
            sampled_tokens += samples.iter().map(|x| x.tokens.len()).sum::<usize>();
            finished += samples.iter().filter(|x| x.finished).count();
            if command == "bench" {
                continue;
            }
            let mut rewards = Vec::with_capacity(samples.len());
            for x in &samples {
                let text = policy.decode(&x.tokens).map_err(|e| e.0)?;
                rewards.push(task::reward(&text, &problem.answer));
            }
            let tokens: Vec<&[i32]> = samples.iter().map(|x| x.tokens.as_slice()).collect();
            let t = Instant::now();
            let learner = policy.score(&prompt, &tokens).map_err(|e| e.0)?;
            score_s += seconds(t);
            let rollout: Vec<Vec<f32>> = samples.iter().map(|x| x.logprobs.clone()).collect();
            let (w, m, n) = gaps(&rollout, &learner);
            worst = worse(worst, w);
            mean_sum += m * n as f64;
            scored += n;
            let advantage = advantages(&rewards);
            rewards_all.extend_from_slice(&rewards);
            per_problem.push(rewards.iter().map(|&r| r as f64).sum::<f64>() / rewards.len() as f64);
            if command == "eval" || advantage.iter().all(|&a| a == 0.0) {
                continue;
            }
            let t = Instant::now();
            let stepped = policy
                .learn(&prompt, &tokens, &learner, &advantage, s.clip, s.rate)
                .map_err(|e| e.0)?;
            learn_s += seconds(t);
            loss_sum += stepped.loss as f64;
            learned += stepped.tokens;
            learned_prompts += 1;
            clipped_sum += stepped.clipped as f64;
        }
        let rollouts = s.prompts * s.group;
        let mut line = serde_json::json!({
            "step": step,
            "rollouts": rollouts,
            "finished": finished,
            "tokens": sampled_tokens,
            "rollout_seconds": rollout_s,
            "rollout_tokens_per_second": sampled_tokens as f64 / rollout_s,
            "rollouts_per_second": rollouts as f64 / rollout_s,
            // None where nothing was scored, as in `bench`.
            "reward": (!rewards_all.is_empty())
                .then(|| rewards_all.iter().sum::<f32>() / rewards_all.len() as f32),
            "score_seconds": score_s,
            "learn_seconds": learn_s,
            "learned_tokens": learned,
            // Over the problems learned from: None where every group's samples scored alike.
            "learned_prompts": learned_prompts,
            "loss": (learned_prompts > 0).then(|| loss_sum / learned_prompts as f64),
            "clipped": (learned_prompts > 0).then(|| clipped_sum / learned_prompts as f64),
            "gap_max": worst,
            "gap_mean": mean_sum / scored.max(1) as f64,
            "seconds": seconds(started),
        });
        if command == "eval" {
            line["problem_rewards"] = serde_json::json!(per_problem);
            if let Some(theirs) = &against {
                let (mean, se) = paired(&per_problem, theirs)?;
                line["paired_difference"] = serde_json::json!(mean);
                line["paired_standard_error"] = serde_json::json!(se);
            }
        }
        println!("{line}");
    }
    if let Some(dir) = &s.save {
        let (config, weights) = policy.adapter().map_err(|e| e.0)?;
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        std::fs::write(dir.join(ADAPTER_CONFIG), config).map_err(|e| format!("{e}"))?;
        std::fs::write(dir.join(ADAPTER_WEIGHTS), weights).map_err(|e| format!("{e}"))?;
    }
    Ok(())
}

/// PEFT's two files of an adapter.
const ADAPTER_CONFIG: &str = "adapter_config.json";
const ADAPTER_WEIGHTS: &str = "adapter_model.safetensors";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let command = args.first().map(String::as_str);
    // What runs the policy: a member, and the commands of one device.
    if !matches!(command, Some("door" | "report")) {
        dash_mag::set_cache_limit(pool::CACHE_LIMIT);
    }
    let Some((command, rest)) = args.split_first() else {
        return mag_mar::program(pool::units());
    };
    let result = match command.as_str() {
        "door" => return mag_mar::program(pool::units()),
        "prepare" => prepare::prepare(rest),
        "report" => report(rest),
        "standalone" | "bench" | "eval" => settings(rest).and_then(|s| run(command, &s)),
        _ => {
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(why) => {
            eprintln!("rollout-learn: {why}");
            ExitCode::FAILURE
        }
    }
}

const USAGE: &str = "usage: rollout-learn standalone|bench|eval SNAPSHOT PROBLEMS.jsonl [settings]
       rollout-learn prepare DIR SNAPSHOT TRAIN.jsonl --stale S [settings]
       rollout-learn report LEDGER RESULTS [--job JOB] [--standalone DEVICE=TOKENS_PER_SECOND]...
       rollout-learn, with MAG_START naming a member's start file
       rollout-learn door ...";

/// `report LEDGER RESULTS [--job JOB] [--standalone DEVICE=TOKENS_PER_SECOND]...`: the report's
/// lines on standard output, its table on standard error; a failure if a condition does not hold.
/// One that is not judged is no failure: the table says which, and why.
fn report(args: &[String]) -> Result<(), String> {
    let [ledger, results, flags @ ..] = args else {
        return Err("report LEDGER RESULTS first".into());
    };
    let asked = report::Asked::from_flags(flags)?;
    let (lines, holds) = report::report(Path::new(ledger), Path::new(results), &asked)?;
    for line in &lines {
        println!("{line}");
    }
    eprint!("{}", report::table(&lines));
    match holds {
        true => Ok(()),
        false => Err("the run does not hold to M-2's conditions: see `summary`".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::{gaps, paired};

    #[test]
    fn a_paired_difference_has_its_mean_and_standard_error() {
        let (mean, se) = paired(&[1.0, 0.5, 0.0, 1.0], &[0.5, 0.5, 0.0, 0.0]).unwrap();
        // The differences 0.5, 0, 0 and 1: their mean 0.375, their sample variance 0.6875 / 3.
        assert!((mean - 0.375).abs() < 1e-12, "{mean}");
        assert!((se - (0.6875f64 / 3.0 / 4.0).sqrt()).abs() < 1e-12, "{se}");
        assert!(paired(&[1.0, 0.0], &[1.0]).is_err());
    }

    #[test]
    fn a_nan_log_probability_shows_in_the_gaps() {
        let (worst, mean, n) = gaps(&[vec![-1.0, -2.0]], &[vec![-1.5, -2.0]]);
        assert_eq!((worst, mean, n), (0.5, 0.25, 2));
        for odd in [f32::NAN, f32::NEG_INFINITY] {
            let (worst, mean, _) = gaps(&[vec![-1.0, odd]], &[vec![-1.0, f32::NEG_INFINITY]]);
            assert!(worst.is_nan() && mean.is_nan(), "{odd}: {worst} {mean}");
        }
    }
}
