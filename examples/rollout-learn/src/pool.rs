//! M-2's loop over a mag pool: the policy as two units of a member program of its own, the
//! files a run reads, and the graph that joins them (graph version 4).
//!
//! - `rollout-learn.rollout`, version 1, the part `rollout`, replicable: its weights the
//!   snapshot's three files, the problems as GSM8K publishes them, the run's settings
//!   ([`Run`]) and a version of the adapter, the last ([`ADAPTER`]), which the learner gives new
//!   versions of. An item is one problem, its index among the problems as one `f32`. Its step
//!   samples the problem's group of `group` rollouts from the item's seed (`Unit::seed`) under
//!   the adapter it holds, scores each, and gives them as one row of [`Rolled`]: the problem,
//!   the version it ran under, the seed, the prompt, each sample's tokens, its log-probability
//!   of each token on the device that drew it, and its reward, with the seconds the step waited
//!   for the device and those it worked. The device is the ledger's: the step's line names it.
//! - `rollout-learn.learn`, version 1, the part `learn`, atomic and holding state: its weights the
//!   snapshot's three files, the settings and the adapter's first version. Its step takes the K
//!   rows of a batch, and makes the next version: each group's advantages from its rewards, the
//!   clipped policy gradient of each group with an advantage under the version the step begins
//!   under, the rollout device's log-probabilities its `old`, the gradients summed over the groups
//!   and one AdamW step on their mean. For each row it also scores the sampled tokens under the
//!   version the rollout ran under, so that the gap to the rollout's own log-probabilities is
//!   the two devices' arithmetic alone: from the gradient's forward where that version is the
//!   one held, a score where the group had no advantage, and a score under that version's
//!   factors, which the unit keeps, where it is older. Its result is one row of [`Learned`] an
//!   item. Its state, written at the job's end, is the adapter, the optimiser's moments and its
//!   count of steps.
//!
//! The version a rollout ran under is the coordinator's word: the one the ledger names for the step
//! that made its row, which the learner's unit is told with each batch (`Unit::versions`). The
//! rollout writes one in its row too, the one its adapter's file says it is. The learner computes
//! under the version it is told, and refuses a batch with a row that says another, naming both:
//! one of the two is wrong, and a gap under either would be of two policies, not of two devices.
//!
//! A run that diverges stops: a token sampled at a log-probability that is not finite is the
//! rollout's error, and one scored so, a loss or a gradient that is not finite the learner's,
//! before the step is taken, so that no version is made of it. The last version has no step after
//! it, and the learner scores its last batch once more under it before it gives its state, the same
//! error if a token's is not finite. The job ends as failed, the reason naming the learner's step
//! or the version sampled under.
//!
//! A version of the adapter is one file: PEFT's `adapter_model.safetensors`, with
//! `adapter_config.json`'s text and the version's number in its metadata ([`adapter_blob`]).

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use dash_mag::{DType, Tensor};
use mag_by::Dtype;
use mag_mar::unit::{HostTensor, Registry, Unit, UnitError, Value, Weight};
use serde_json::json;

use crate::policy::{AdapterShape, Policy, Sampled, Snapshot, advantages, by_sample, norm};
use crate::task::{self, Problem};
use crate::turn::{InTurn, Turn, turn};

/// The most bytes MLX may keep cached for reuse in this program ([`dash_mag::set_cache_limit`]):
/// without a bound it keeps each buffer freed until the machine's memory is nearly full, 9 GB after
/// 16 items of the checkpoint's rollouts and 17 GB as the learner on an Apple M5 of 24 GB, where
/// 2 GiB cost no rate (452 tokens a second, against 451 and 438 without). The other sides have no
/// such bound.
pub const CACHE_LIMIT: usize = 2 << 30;

/// The units, each at version 1.
pub const ROLLOUT: &str = "rollout-learn.rollout";
pub const LEARN: &str = "rollout-learn.learn";

/// `rollout`'s weights, in order, and the index of the adapter's, the blob the learner gives
/// versions of.
pub const ROLLOUT_WEIGHTS: [&str; 6] =
    ["model", "config", "tokenizer", "problems", "run", "adapter"];
pub const ADAPTER: usize = 5;

/// `learn`'s weights, in order.
pub const LEARN_WEIGHTS: [&str; 5] = ["model", "config", "tokenizer", "run", "adapter"];

/// The settings of a run, the same for both units: one weight of each, `run.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct Run {
    /// Samples of each problem.
    pub group: usize,
    /// New tokens a sample at most.
    pub max_new: usize,
    /// The positions a sequence holds, at most the checkpoint's.
    pub positions: usize,
    pub dtype: DType,
    pub rank: usize,
    pub alpha: f64,
    pub clip: f32,
    /// AdamW's learning rate.
    pub rate: f64,
    /// Whether the decoding step is recorded once and replayed (CUDA and ROCm).
    pub replay: bool,
    /// The graph's `stale`: how many versions older than the current the learner keeps.
    pub stale: u32,
}

impl Run {
    pub fn to_json(&self) -> String {
        let dtype = match self.dtype {
            DType::F32 => "f32",
            _ => "bf16",
        };
        let run = json!({
            "group": self.group,
            "max_new": self.max_new,
            "positions": self.positions,
            "dtype": dtype,
            "rank": self.rank,
            "alpha": self.alpha,
            "clip": self.clip,
            "rate": self.rate,
            "replay": self.replay,
            "stale": self.stale,
        });
        serde_json::to_string_pretty(&run).expect("settings serialise")
    }

    pub fn from_json(text: &str) -> Result<Run, String> {
        let v: serde_json::Value = serde_json::from_str(text).map_err(|e| format!("run: {e}"))?;
        let field = |name: &str| v.get(name).ok_or_else(|| format!("run: no {name}"));
        let count = |name: &str| -> Result<usize, String> {
            (field(name)?.as_u64())
                .map(|n| n as usize)
                .ok_or_else(|| format!("run: {name} is not a count"))
        };
        let number = |name: &str| -> Result<f64, String> {
            (field(name)?.as_f64()).ok_or_else(|| format!("run: {name} is not a number"))
        };
        let dtype = match field("dtype")?.as_str() {
            Some("f32") => DType::F32,
            Some("bf16") => DType::BF16,
            _ => return Err("run: dtype is bf16 or f32".into()),
        };
        Ok(Run {
            group: count("group")?,
            max_new: count("max_new")?,
            positions: count("positions")?,
            dtype,
            rank: count("rank")?,
            alpha: number("alpha")?,
            clip: number("clip")? as f32,
            rate: number("rate")?,
            replay: (field("replay")?.as_bool()).ok_or("run: replay is true or false")?,
            stale: count("stale")? as u32,
        })
    }

    fn read(path: &Path) -> Result<Run, String> {
        Run::from_json(&std::fs::read_to_string(path).map_err(|e| format!("{path:?}: {e}"))?)
    }

    fn shape(&self) -> AdapterShape {
        AdapterShape {
            rank: self.rank,
            alpha: self.alpha,
        }
    }
}

/// The sizes of a run's rows: samples a group, new tokens a sample, and the longest prompt, the
/// policy's capacity less the new tokens.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layout {
    pub group: usize,
    pub max_new: usize,
    pub prompt: usize,
}

/// The `f32`s before a [`Rolled`] row's lists, and before a [`Learned`] row's gaps.
const ROLLED_HEAD: usize = 10;
pub const LEARNED_HEAD: usize = 25;

impl Layout {
    pub fn of(run: &Run, capacity: usize) -> Result<Layout, String> {
        let prompt = capacity
            .checked_sub(run.max_new)
            .filter(|&p| p > 0)
            .ok_or_else(|| {
                format!(
                    "{} new tokens leave no room for a prompt in {capacity} positions",
                    run.max_new
                )
            })?;
        Ok(Layout {
            group: run.group,
            max_new: run.max_new,
            prompt,
        })
    }

    /// `f32`s a rollout's row.
    pub fn rolled(&self) -> usize {
        ROLLED_HEAD + 3 * self.group + self.prompt + 2 * self.group * self.max_new
    }

    /// `f32`s a learner's row, an item's.
    pub fn learned(&self) -> usize {
        LEARNED_HEAD + self.group * self.max_new
    }
}

/// A seed as four `f32`s of 16 bits each, the lowest first: an `f32` holds 24 bits whole.
fn seed_f32s(seed: u64) -> [f32; 4] {
    std::array::from_fn(|i| ((seed >> (16 * i)) & 0xffff) as f32)
}

fn seed_of(pieces: &[f32]) -> u64 {
    (pieces.iter().enumerate()).fold(0, |s, (i, &p)| s | ((p as u64) << (16 * i)))
}

/// One problem's group as `rollout` gives it.
#[derive(Clone, Debug, PartialEq)]
pub struct Rolled {
    pub problem: u64,
    /// The adapter's version it was sampled under, as the rollout says it: its adapter's file's.
    pub version: u64,
    pub seed: u64,
    pub prompt: Vec<i32>,
    pub samples: Vec<Sampled>,
    pub rewards: Vec<f32>,
    /// The seconds its step stood waiting for the device, another unit's work on it, and those of
    /// its own work after that ([`Turn`]). Two runs of one item differ here, whatever they sampled.
    pub waited: f32,
    pub worked: f32,
}

impl PartialEq for Sampled {
    fn eq(&self, other: &Sampled) -> bool {
        (self.tokens == other.tokens && self.finished == other.finished)
            && (self.logprobs.iter().map(|v| v.to_bits()))
                .eq(other.logprobs.iter().map(|v| v.to_bits()))
    }
}

impl Rolled {
    /// Its row: the problem, the version, the seed's four pieces, the prompt's length, the tokens
    /// sampled, the seconds waited and those worked; each sample's length, whether it finished,
    /// its reward; the prompt; each sample's tokens, then each one's log-probabilities, `max_new`
    /// a sample, the rest 0.
    pub fn row(&self, at: Layout) -> Result<Vec<f32>, String> {
        let (g, m) = (at.group, at.max_new);
        if self.samples.len() != g || self.rewards.len() != g || self.prompt.len() > at.prompt {
            return Err(format!(
                "a group of {} samples and a prompt of {} tokens, for rows of {g} and {}",
                self.samples.len(),
                self.prompt.len(),
                at.prompt
            ));
        }
        let mut row = vec![0f32; at.rolled()];
        row[0] = self.problem as f32;
        row[1] = self.version as f32;
        row[2..6].copy_from_slice(&seed_f32s(self.seed));
        row[6] = self.prompt.len() as f32;
        row[7] = self.samples.iter().map(|s| s.tokens.len()).sum::<usize>() as f32;
        row[8] = self.waited;
        row[9] = self.worked;
        let lists = ROLLED_HEAD + 3 * g;
        for (k, s) in self.samples.iter().enumerate() {
            if s.tokens.len() > m || s.logprobs.len() != s.tokens.len() {
                return Err(format!("a sample of {} tokens, for {m}", s.tokens.len()));
            }
            row[ROLLED_HEAD + k] = s.tokens.len() as f32;
            row[ROLLED_HEAD + g + k] = f32::from(s.finished);
            row[ROLLED_HEAD + 2 * g + k] = self.rewards[k];
            let tokens = lists + at.prompt + k * m;
            let logprobs = lists + at.prompt + g * m + k * m;
            for (i, (&t, &l)) in s.tokens.iter().zip(&s.logprobs).enumerate() {
                row[tokens + i] = t as f32;
                row[logprobs + i] = l;
            }
        }
        for (i, &t) in self.prompt.iter().enumerate() {
            row[lists + i] = t as f32;
        }
        Ok(row)
    }

    /// The group a row holds, as [`Rolled::row`] wrote it.
    pub fn from_row(row: &[f32], at: Layout) -> Result<Rolled, String> {
        let (g, m) = (at.group, at.max_new);
        if row.len() != at.rolled() {
            return Err(format!("a row of {} f32s, for {}", row.len(), at.rolled()));
        }
        let count = |v: f32, most: usize, what: &str| -> Result<usize, String> {
            let n = v as usize;
            match v >= 0.0 && v.fract() == 0.0 && n <= most {
                true => Ok(n),
                false => Err(format!("{what} {v}, of at most {most}")),
            }
        };
        let lists = ROLLED_HEAD + 3 * g;
        let prompt_len = count(row[6], at.prompt, "a prompt of")?;
        let mut samples = Vec::with_capacity(g);
        for k in 0..g {
            let n = count(row[ROLLED_HEAD + k], m, "a sample of")?;
            let tokens = lists + at.prompt + k * m;
            let logprobs = lists + at.prompt + g * m + k * m;
            samples.push(Sampled {
                tokens: row[tokens..tokens + n].iter().map(|&t| t as i32).collect(),
                logprobs: row[logprobs..logprobs + n].to_vec(),
                finished: row[ROLLED_HEAD + g + k] != 0.0,
            });
        }
        Ok(Rolled {
            problem: row[0] as u64,
            version: row[1] as u64,
            seed: seed_of(&row[2..6]),
            prompt: (row[lists..lists + prompt_len].iter())
                .map(|&t| t as i32)
                .collect(),
            samples,
            rewards: row[ROLLED_HEAD + 2 * g..ROLLED_HEAD + 3 * g].to_vec(),
            waited: row[8],
            worked: row[9],
        })
    }
}

/// How a learner's row's log-probabilities under the rollout's version were had.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Under {
    /// The gradient's forward: the version was the one held, and the group had an advantage.
    Gradient = 0,
    /// A score under the version held, for a group with no advantage.
    Held = 1,
    /// A score under an older version, kept for it.
    Older = 2,
}

/// One item's row of `learn`'s result. The step's figures are the same in each row of a step.
#[derive(Clone, Debug, PartialEq)]
pub struct Learned {
    pub problem: u64,
    /// The rollout's version, as the learner was told it: the ledger's.
    pub version: u64,
    pub seed: u64,
    /// The learner's step, and the version it began under.
    pub step: u64,
    /// The tokens sampled, and so scored.
    pub tokens: usize,
    /// Whether this group had an advantage, and so a gradient.
    pub group_learned: bool,
    /// Whether the step learned: whether any of its groups had an advantage. Where none had, the
    /// next version's factors are the last one's.
    pub learned: bool,
    /// The group's mean reward.
    pub reward: f32,
    /// The group's loss and its share of tokens clipped: 0 where it had no gradient, which
    /// `group_learned` says.
    pub loss: f32,
    pub clipped: f32,
    /// The step's mean loss over its groups with a gradient, 0 with none, which `learned` says,
    /// and its mean reward.
    pub step_loss: f32,
    pub step_reward: f32,
    /// The mean and the largest of the gaps.
    pub gap_mean: f32,
    pub gap_max: f32,
    pub under: Under,
    /// The step's seconds scoring under older versions, and the groups so scored; its seconds
    /// scoring groups with no advantage under the version held.
    pub older_seconds: f32,
    pub older_groups: usize,
    pub held_seconds: f32,
    /// The seconds the learner's step stood waiting for the device and those of its own work
    /// after that, the same in each row of a step; and the rollout's two, as its row said them.
    pub waited: f32,
    pub worked: f32,
    pub rollout_waited: f32,
    pub rollout_worked: f32,
    /// Each sampled token's gap, `|rollout's - learner's|`, in the samples' order.
    pub gaps: Vec<f32>,
}

impl Learned {
    pub fn row(&self, at: Layout) -> Result<Vec<f32>, String> {
        if self.gaps.len() != self.tokens || self.tokens > at.group * at.max_new {
            return Err(format!(
                "{} gaps of {} tokens",
                self.gaps.len(),
                self.tokens
            ));
        }
        let mut row = vec![0f32; at.learned()];
        row[0] = self.problem as f32;
        row[1] = self.version as f32;
        row[2..6].copy_from_slice(&seed_f32s(self.seed));
        row[6] = self.step as f32;
        row[7] = self.tokens as f32;
        row[8] = f32::from(self.group_learned);
        row[9] = self.reward;
        row[10] = self.loss;
        row[11] = self.clipped;
        row[12] = self.step_loss;
        row[13] = self.step_reward;
        row[14] = self.gap_mean;
        row[15] = self.gap_max;
        row[16] = self.under as u8 as f32;
        row[17] = self.older_seconds;
        row[18] = self.older_groups as f32;
        row[19] = self.held_seconds;
        row[20] = f32::from(self.learned);
        row[21] = self.waited;
        row[22] = self.worked;
        row[23] = self.rollout_waited;
        row[24] = self.rollout_worked;
        row[LEARNED_HEAD..LEARNED_HEAD + self.tokens].copy_from_slice(&self.gaps);
        Ok(row)
    }

    /// The row as [`Learned::row`] wrote it, of any layout: its gaps are the `tokens` after the
    /// head.
    pub fn from_row(row: &[f32]) -> Result<Learned, String> {
        if row.len() < LEARNED_HEAD {
            return Err(format!("a learner's row of {} f32s", row.len()));
        }
        let whole = |v: f32| (v >= 0.0 && v.fract() == 0.0).then_some(v as usize);
        let most = row.len() - LEARNED_HEAD;
        let tokens = whole(row[7])
            .filter(|&n| n <= most)
            .ok_or_else(|| format!("{} tokens in a row of {}", row[7], row.len()))?;
        let under = match whole(row[16]) {
            Some(0) => Under::Gradient,
            Some(1) => Under::Held,
            Some(2) => Under::Older,
            _ => return Err(format!("scored under {}", row[16])),
        };
        Ok(Learned {
            problem: row[0] as u64,
            version: row[1] as u64,
            seed: seed_of(&row[2..6]),
            step: row[6] as u64,
            tokens,
            group_learned: row[8] != 0.0,
            learned: row[20] != 0.0,
            reward: row[9],
            loss: row[10],
            clipped: row[11],
            step_loss: row[12],
            step_reward: row[13],
            gap_mean: row[14],
            gap_max: row[15],
            under,
            older_seconds: row[17],
            older_groups: row[18] as usize,
            held_seconds: row[19],
            waited: row[21],
            worked: row[22],
            rollout_waited: row[23],
            rollout_worked: row[24],
            gaps: row[LEARNED_HEAD..LEARNED_HEAD + tokens].to_vec(),
        })
    }
}

/// The policy's adapter as one file, of the version `version`: PEFT's weights, with
/// `adapter_config.json`'s text under `adapter_config` and the version under `version` in its
/// metadata, beside PEFT's `format`. PEFT reads it as its weights file. The same adapter and
/// version are the same bytes each time, and so one hash.
pub fn adapter_blob(policy: &Policy, version: u64) -> Result<Vec<u8>, String> {
    let (config, weights) = policy.adapter().map_err(|e| e.0)?;
    let read = safetensors::SafeTensors::deserialize(&weights).map_err(|e| e.to_string())?;
    let mut views = Vec::new();
    for (name, view) in read.tensors() {
        let view =
            safetensors::tensor::TensorView::new(view.dtype(), view.shape().to_vec(), view.data())
                .map_err(|e| e.to_string())?;
        views.push((name, view));
    }
    let metadata = BTreeMap::from([
        ("format", "pt".to_string()),
        ("adapter_config", config),
        ("version", version.to_string()),
    ]);
    // safetensors takes its metadata in a `HashMap`, whose order is another each time: so it
    // writes the file without, and the metadata goes into the header here, in its keys' order.
    let plain = safetensors::serialize(views, None).map_err(|e| e.to_string())?;
    let (length, rest) = plain.split_first_chunk().ok_or("a file with no header")?;
    let (header, data) = rest.split_at(u64::from_le_bytes(*length) as usize);
    let tensors = (header.strip_prefix(b"{")).ok_or("a header that is no object")?;
    let metadata = serde_json::to_vec(&metadata).map_err(|e| e.to_string())?;
    let mut header = [
        &b"{\"__metadata__\":"[..],
        &metadata,
        b",",
        tensors.trim_ascii_end(),
    ]
    .concat();
    // Padded to the 8 bytes its tensors are aligned to, as safetensors pads it.
    header.resize(header.len().next_multiple_of(8), b' ');
    Ok([&(header.len() as u64).to_le_bytes()[..], &header, data].concat())
}

/// Puts the adapter of the file `path`, as [`adapter_blob`] wrote it, in the policy's place;
/// its version.
pub fn take_adapter(policy: &mut Policy, path: &Path) -> Result<u64, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path:?}: {e}"))?;
    let (_, header) = safetensors::SafeTensors::read_metadata(&bytes).map_err(|e| e.to_string())?;
    let metadata = header.metadata().clone().unwrap_or_default();
    let (Some(config), Some(version)) = (metadata.get("adapter_config"), metadata.get("version"))
    else {
        return Err("an adapter with no adapter_config or version in its metadata".into());
    };
    let version: u64 = version
        .parse()
        .map_err(|e| format!("version {version}: {e}"))?;
    policy.set_adapter(config, &bytes).map_err(|e| e.0)?;
    Ok(version)
}

/// The policy of the snapshot's three files, wherever each is, at the settings `run`; its adapter
/// a new one, which the caller replaces with the version it is given.
fn policy(
    turn: &Turn,
    [model, config, tokenizer]: [&Path; 3],
    run: &Run,
) -> Result<InTurn<Policy>, String> {
    let files = Snapshot {
        config,
        model,
        tokenizer,
    };
    let shape = run.shape();
    (Policy::from_files(files, run.dtype, run.positions, shape, 0, run.replay))
        .map(|policy| InTurn::new(turn, policy))
        .map_err(|e| e.0)
}

/// Each sample's reward on `problem`: its text, decoded, scored by the task.
pub fn rewards(
    policy: &Policy,
    samples: &[Sampled],
    problem: &Problem,
) -> Result<Vec<f32>, String> {
    let mut rewards = Vec::with_capacity(samples.len());
    for x in samples {
        let text = policy.decode(&x.tokens).map_err(|e| e.0)?;
        rewards.push(task::reward(&text, &problem.answer));
    }
    Ok(rewards)
}

fn device(unit: &'static str) -> impl Fn(String) -> UnitError {
    move |why| UnitError::Device { unit, why }
}

fn weights<'a, const N: usize>(
    unit: &'static str,
    given: &'a [Weight<'a>],
) -> Result<[&'a Path; N], UnitError> {
    match given.len() == N {
        true => Ok(std::array::from_fn(|i| given[i].path)),
        false => Err(UnitError::Weights {
            unit,
            holds: N,
            given: given.len(),
        }),
    }
}

/// The `f32`s of a host input.
fn f32s(unit: &'static str, inputs: &[Value]) -> Result<(Vec<u64>, Vec<f32>), UnitError> {
    match inputs {
        [Value::Host(t)] if t.dtype == Dtype::F32 => Ok((
            t.shape.clone(),
            (t.bytes.as_chunks::<4>().0.iter())
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
        )),
        [_] => Err(UnitError::Input {
            unit,
            index: 0,
            why: "not f32s in host memory".into(),
        }),
        _ => Err(UnitError::Inputs {
            unit,
            takes: 1,
            given: inputs.len(),
        }),
    }
}

fn host(dtype: Dtype, shape: Vec<u64>, bytes: Vec<u8>) -> Value {
    Value::Host(HostTensor {
        dtype,
        shape,
        bytes,
    })
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Lets a unit's policy go, in its last turn, and gives the device back the memory it held. A
/// runner makes its unit on a thread of its own, and CubeCL keeps what a thread's work freed for
/// that thread's next, giving no other's back when a card is full: without this a copy made again,
/// or the pool's next job, finds the card as full as the last one left it.
fn give_back(turn: &Turn, policy: &mut InTurn<Policy>) {
    policy.let_go(turn);
    // Of a device that fails here the next step says so.
    let _ = dash_mag::synchronize();
    dash_mag::clear_cache();
}

/// `rollout-learn.rollout`.
pub struct Rollout {
    policy: InTurn<Policy>,
    problems: Vec<Problem>,
    run: Run,
    layout: Layout,
    version: u64,
    seed: Option<u64>,
}

impl Rollout {
    pub fn make(given: &[Weight<'_>]) -> Result<Box<dyn Unit>, UnitError> {
        Ok(Box::new(Rollout::new(given)?))
    }

    pub fn new(given: &[Weight<'_>]) -> Result<Rollout, UnitError> {
        let turn = turn();
        let [model, config, tokenizer, problems, run, adapter] = weights::<6>(ROLLOUT, given)?;
        let on = device(ROLLOUT);
        let run = Run::read(run).map_err(&on)?;
        let mut policy = policy(&turn, [model, config, tokenizer], &run).map_err(&on)?;
        let version = take_adapter(policy.get_mut(&turn), adapter).map_err(&on)?;
        let layout = Layout::of(&run, policy.get(&turn).capacity()).map_err(&on)?;
        Ok(Rollout {
            problems: task::read(problems).map_err(&on)?,
            policy,
            run,
            layout,
            version,
            seed: None,
        })
    }

    /// The group of the problem `index`, sampled from `seed` in `turn`. Its seconds are the step's
    /// to say. An error where a token's log-probability is not finite: the adapter's version is no
    /// policy.
    pub fn roll(&mut self, turn: &Turn, index: u64, seed: u64) -> Result<Rolled, String> {
        let policy = self.policy.get_mut(turn);
        let problem = (self.problems.get(index as usize))
            .ok_or_else(|| format!("problem {index} of {}", self.problems.len()))?;
        let prompt = (policy.encode(&task::prompt(&problem.question))).map_err(|e| e.0)?;
        let samples =
            (policy.rollouts(&prompt, self.run.group, seed, self.run.max_new)).map_err(|e| e.0)?;
        let mut drawn = samples.iter().flat_map(|s| &s.logprobs);
        if let Some(odd) = drawn.find(|l| !l.is_finite()) {
            return Err(format!(
                "a token of problem {index} sampled under version {} at a log-probability of \
                 {odd}: the run diverged",
                self.version
            ));
        }
        let rewards = rewards(policy, &samples, problem)?;
        Ok(Rolled {
            problem: index,
            version: self.version,
            seed,
            prompt,
            samples,
            rewards,
            waited: 0.0,
            worked: 0.0,
        })
    }
}

impl Drop for Rollout {
    /// In its turn, as its steps are: letting a recording go waits on the device
    /// ([`Policy::release`]). The learner has none to let go: it samples nothing.
    fn drop(&mut self) {
        let turn = turn();
        self.policy.get_mut(&turn).release();
        give_back(&turn, &mut self.policy);
    }
}

impl Unit for Rollout {
    fn step(&mut self, inputs: &[Value]) -> Result<Vec<Value>, UnitError> {
        let (_, item) = f32s(ROLLOUT, inputs)?;
        let [index] = item[..] else {
            return Err(UnitError::Input {
                unit: ROLLOUT,
                index: 0,
                why: format!("{} f32s, and a problem is one", item.len()),
            });
        };
        let on = device(ROLLOUT);
        let seed =
            (self.seed.take()).ok_or_else(|| on("no seed said: the job states none".into()))?;
        let turn = turn();
        let mut rolled = self.roll(&turn, index as u64, seed).map_err(&on)?;
        (rolled.waited, rolled.worked) = (turn.waited, turn.worked());
        drop(turn);
        let row = rolled.row(self.layout).map_err(&on)?;
        Ok(vec![host(
            Dtype::F32,
            vec![row.len() as u64],
            f32_bytes(&row),
        )])
    }

    fn seed(&mut self, seed: u64) {
        self.seed = Some(seed);
    }

    fn weight(&mut self, blob: usize, weight: Weight<'_>) -> Result<bool, UnitError> {
        if blob != ADAPTER {
            return Ok(false);
        }
        let turn = turn();
        let policy = self.policy.get_mut(&turn);
        self.version = take_adapter(policy, weight.path).map_err(device(ROLLOUT))?;
        Ok(true)
    }
}

/// `rollout-learn.learn`.
pub struct Learn {
    policy: InTurn<Policy>,
    pub run: Run,
    layout: Layout,
    /// The version held, which its next step begins under.
    version: u64,
    /// The factors of the versions it may be given results of: the one held and the `stale`
    /// before it, by version.
    kept: BTreeMap<u64, Vec<Tensor>>,
    /// The version each row of its next batch was made under, as it was told ([`Unit::versions`]).
    told: Option<Vec<u64>>,
    /// The groups of its last step.
    last: Vec<Rolled>,
}

impl Learn {
    pub fn make(given: &[Weight<'_>]) -> Result<Box<dyn Unit>, UnitError> {
        Ok(Box::new(Learn::new(given)?))
    }

    pub fn new(given: &[Weight<'_>]) -> Result<Learn, UnitError> {
        let turn = turn();
        let [model, config, tokenizer, run, adapter] = weights::<5>(LEARN, given)?;
        let on = device(LEARN);
        let run = Run::read(run).map_err(&on)?;
        let mut policy = policy(&turn, [model, config, tokenizer], &run).map_err(&on)?;
        let version = take_adapter(policy.get_mut(&turn), adapter).map_err(&on)?;
        let layout = Layout::of(&run, policy.get(&turn).capacity()).map_err(&on)?;
        let kept = BTreeMap::from([(version, policy.get(&turn).factors())]);
        Ok(Learn {
            policy,
            run,
            layout,
            version,
            kept,
            told: None,
            last: Vec::new(),
        })
    }

    /// One step in `turn` on `batch`, the groups taken, each sampled under its version of
    /// `versions`: each item's row, and the next version's file. The seconds it waited and worked
    /// are the unit's step's to say. An error, and no step taken: before anything is worked, where
    /// a group says it was sampled under another version, or was under one the learner does not
    /// hold; and where a token's log-probability, a group's loss or the gradient is not finite.
    pub fn learn(
        &mut self,
        turn: &Turn,
        batch: &[Rolled],
        versions: &[u64],
    ) -> Result<(Vec<Learned>, Vec<u8>), String> {
        let e = |e: dash_mag::Error| e.0;
        let (clip, rate) = (self.run.clip, self.run.rate);
        let held = self.version;
        if versions.len() != batch.len() {
            return Err(format!(
                "step {held}: told the versions of {} rows, of a batch of {}",
                versions.len(),
                batch.len()
            ));
        }
        for (r, version) in batch.iter().zip(versions) {
            if r.version != *version {
                return Err(format!(
                    "step {held}: the rollout of problem {} says it ran under version {}, and \
                     the ledger says {version}",
                    r.problem, r.version
                ));
            }
            if !self.kept.contains_key(version) {
                return Err(format!(
                    "step {held}: a result of version {version}, which it does not hold, at {held}"
                ));
            }
        }
        let policy = self.policy.get_mut(turn);
        let mut summed: Option<Vec<Tensor>> = None;
        let mut rows = Vec::with_capacity(batch.len());
        let (mut older_seconds, mut older_groups, mut held_seconds) = (0f64, 0usize, 0f64);
        let mut losses = Vec::new();
        for (r, &version) in batch.iter().zip(versions) {
            let tokens: Vec<&[i32]> = r.samples.iter().map(|s| s.tokens.as_slice()).collect();
            let old: Vec<Vec<f32>> = r.samples.iter().map(|s| s.logprobs.clone()).collect();
            let advantage = advantages(&r.rewards);
            let n: usize = tokens.iter().map(|t| t.len()).sum();
            let group_learned = n > 0 && advantage.iter().any(|&a| a != 0.0);
            let (mut loss, mut clipped, mut now) = (0f32, 0f32, None);
            if group_learned {
                let g = (policy.gradient(&r.prompt, &tokens, &old, &advantage, clip)).map_err(e)?;
                summed = Some(match summed.take() {
                    None => g.grads,
                    Some(sum) => (sum.iter().zip(&g.grads))
                        .map(|(a, b)| a.add(b))
                        .collect::<dash_mag::Result<_>>()
                        .map_err(e)?,
                });
                // Each group's sum computed before the next's forward, so that a lazy side
                // (MLX) holds one group's work at a time.
                let sum = summed.as_ref().expect("summed");
                dash_mag::eval(&sum.iter().collect::<Vec<_>>()).map_err(e)?;
                loss = g.loss.item().map_err(e)?;
                clipped = g.clipped.item().map_err(e)?;
                if !loss.is_finite() {
                    return Err(format!(
                        "step {held}: the loss of problem {}'s group is {loss}: the run diverged",
                        r.problem
                    ));
                }
                losses.push(loss);
                if version == held {
                    now = Some(by_sample(g.now.to_f32().map_err(e)?, &tokens));
                }
            }
            let (scored, under) = match (now, version == held) {
                (Some(now), _) => (now, Under::Gradient),
                (None, true) => {
                    let t = Instant::now();
                    let scored = policy.score(&r.prompt, &tokens).map_err(e)?;
                    held_seconds += t.elapsed().as_secs_f64();
                    (scored, Under::Held)
                }
                (None, false) => {
                    let t = Instant::now();
                    let factors = &self.kept[&version];
                    let scored = (policy.score_under(factors, &r.prompt, &tokens)).map_err(e)?;
                    older_seconds += t.elapsed().as_secs_f64();
                    older_groups += 1;
                    (scored, Under::Older)
                }
            };
            let both = || old.iter().flatten().zip(scored.iter().flatten());
            if let Some((a, b)) = both().find(|(a, b)| !a.is_finite() || !b.is_finite()) {
                return Err(format!(
                    "step {held}: a token of problem {}, sampled under version {version} at a \
                     log-probability of {a}, is scored {b} here: the run diverged",
                    r.problem
                ));
            }
            let gaps: Vec<f32> = both().map(|(a, b)| (a - b).abs()).collect();
            let gap_max = gaps.iter().copied().fold(0f32, f32::max);
            let gap_mean = gaps.iter().map(|&g| g as f64).sum::<f64>() / gaps.len().max(1) as f64;
            rows.push(Learned {
                problem: r.problem,
                version,
                seed: r.seed,
                step: held,
                tokens: n,
                group_learned,
                learned: false,
                reward: r.rewards.iter().sum::<f32>() / r.rewards.len().max(1) as f32,
                loss,
                clipped,
                step_loss: 0.0,
                step_reward: 0.0,
                gap_mean: gap_mean as f32,
                gap_max,
                under,
                older_seconds: 0.0,
                older_groups: 0,
                held_seconds: 0.0,
                waited: 0.0,
                worked: 0.0,
                rollout_waited: r.waited,
                rollout_worked: r.worked,
                gaps,
            });
        }
        if let Some(sum) = summed {
            let mean = 1.0 / losses.len() as f64;
            let grads: Vec<Tensor> = (sum.iter().map(|g| g.mul_scalar(mean)))
                .collect::<dash_mag::Result<_>>()
                .map_err(e)?;
            // Each group's loss can be finite and its gradient not: that of a ratio too large
            // for an f32 is infinite where the loss takes the clip's side.
            let size = norm(&grads).map_err(e)?;
            if !size.is_finite() {
                return Err(format!(
                    "step {held}: the gradient's norm is {size}: the run diverged"
                ));
            }
            policy.apply(&grads, rate, &[]).map_err(e)?;
        }
        let step_loss = losses.iter().sum::<f32>() / losses.len().max(1) as f32;
        let rewards: Vec<f32> = batch
            .iter()
            .flat_map(|r| r.rewards.iter().copied())
            .collect();
        let step_reward = rewards.iter().sum::<f32>() / rewards.len().max(1) as f32;
        for row in &mut rows {
            row.learned = !losses.is_empty();
            row.step_loss = step_loss;
            row.step_reward = step_reward;
            row.older_seconds = older_seconds as f32;
            row.older_groups = older_groups;
            row.held_seconds = held_seconds as f32;
        }
        self.version += 1;
        self.kept.insert(self.version, policy.factors());
        let first = self.version.saturating_sub(u64::from(self.run.stale));
        self.kept.retain(|&v, _| v >= first);
        self.last = batch.to_vec();
        let blob = adapter_blob(policy, self.version)?;
        Ok((rows, blob))
    }

    /// An error where the version held is no policy: a token of its last step's groups scored
    /// under it at a log-probability that is not finite. The next step finds as much of any
    /// version but the last.
    fn sound(&self, turn: &Turn) -> Result<(), String> {
        let policy = self.policy.get(turn);
        for r in &self.last {
            let tokens: Vec<&[i32]> = r.samples.iter().map(|s| s.tokens.as_slice()).collect();
            let scored = policy.score(&r.prompt, &tokens).map_err(|e| e.0)?;
            if let Some(odd) = scored.iter().flatten().find(|l| !l.is_finite()) {
                return Err(format!(
                    "step {}: a token of problem {} is scored {odd} under version {}, which it \
                     made: the run diverged",
                    self.version - 1,
                    r.problem,
                    self.version
                ));
            }
        }
        Ok(())
    }

    /// The adapter's tensors by PEFT's names, the optimiser's moments of each factor
    /// (`adamw.m.factor.I`, `adamw.v.factor.I`), its count of steps (`adamw.step`) and the
    /// version held (`version`).
    pub fn tensors(&self, turn: &Turn) -> Result<Vec<(String, HostTensor)>, String> {
        let policy = self.policy.get(turn);
        let (_, weights) = policy.adapter().map_err(|e| e.0)?;
        let read = safetensors::SafeTensors::deserialize(&weights).map_err(|e| e.to_string())?;
        let mut named = Vec::new();
        for (name, view) in read.tensors() {
            let dtype = match view.dtype() {
                safetensors::Dtype::F32 => Dtype::F32,
                safetensors::Dtype::BF16 => Dtype::Bf16,
                safetensors::Dtype::F16 => Dtype::F16,
                other => return Err(format!("`{name}` is {other:?}")),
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
        let optimiser = policy.optimiser();
        for (name, m, v) in optimiser.named_state() {
            for (moment, t) in [("m", m), ("v", v)] {
                named.push((
                    format!("adamw.{moment}.{name}"),
                    HostTensor {
                        dtype: Dtype::F32,
                        shape: t.shape().iter().map(|&d| d as u64).collect(),
                        bytes: f32_bytes(&t.to_f32().map_err(|e| e.0)?),
                    },
                ));
            }
        }
        for (name, n) in [("adamw.step", optimiser.step), ("version", self.version)] {
            named.push((
                name.into(),
                HostTensor {
                    dtype: Dtype::I64,
                    shape: vec![1],
                    bytes: (n as i64).to_le_bytes().to_vec(),
                },
            ));
        }
        Ok(named)
    }
}

impl Drop for Learn {
    /// In its turn, as its steps are: the versions it holds first, then its policy.
    fn drop(&mut self) {
        let turn = turn();
        self.kept.clear();
        give_back(&turn, &mut self.policy);
    }
}

impl Unit for Learn {
    fn step(&mut self, inputs: &[Value]) -> Result<Vec<Value>, UnitError> {
        let (shape, values) = f32s(LEARN, inputs)?;
        let on = device(LEARN);
        let width = self.layout.rolled();
        if shape.len() != 2 || shape[1] as usize != width {
            return Err(UnitError::Input {
                unit: LEARN,
                index: 0,
                why: format!("a batch of shape {shape:?}, and a row is {width} f32s"),
            });
        }
        let batch: Vec<Rolled> = (values.chunks(width))
            .map(|row| Rolled::from_row(row, self.layout))
            .collect::<Result<_, _>>()
            .map_err(&on)?;
        let versions = (self.told.take())
            .ok_or_else(|| on("not told the versions its batch was made under".into()))?;
        let turn = turn();
        let (mut rows, blob) = self.learn(&turn, &batch, &versions).map_err(&on)?;
        let (waited, worked) = (turn.waited, turn.worked());
        drop(turn);
        for row in &mut rows {
            (row.waited, row.worked) = (waited, worked);
        }
        let mut flat = Vec::with_capacity(rows.len() * self.layout.learned());
        for row in &rows {
            flat.extend(row.row(self.layout).map_err(&on)?);
        }
        Ok(vec![
            host(Dtype::Bytes, vec![blob.len() as u64], blob),
            host(
                Dtype::F32,
                vec![rows.len() as u64, self.layout.learned() as u64],
                f32_bytes(&flat),
            ),
        ])
    }

    fn versions(&mut self, versions: &[u64]) {
        self.told = Some(versions.to_vec());
    }

    fn state(&self) -> Result<Vec<(String, HostTensor)>, UnitError> {
        let turn = turn();
        (self.sound(&turn).and_then(|()| self.tensors(&turn))).map_err(device(LEARN))
    }
}

/// The units this program carries: `mag-mar`'s own, and the two of the loop.
pub fn units() -> Registry {
    let mut units = Registry::builtin();
    units.register(ROLLOUT, 1, Rollout::make);
    units.register(LEARN, 1, Learn::make);
    units
}

/// `learn`'s weights of `rollout`'s: those of the same names, in [`LEARN_WEIGHTS`]'s order.
pub fn learner_s<T: Clone>(rollout_s: &[T; 6]) -> [T; 5] {
    LEARN_WEIGHTS.map(|name| {
        let at = ROLLOUT_WEIGHTS.iter().position(|w| *w == name);
        rollout_s[at.expect("a weight of both")].clone()
    })
}

/// A blob of the graph: a file's hash and size, kept at `site`.
fn blob(path: &Path) -> Result<serde_json::Value, String> {
    let (hash, bytes) = mag_mar::store::hash_file(path).map_err(|e| format!("{path:?}: {e}"))?;
    Ok(json!({ "hash": hash, "bytes": bytes, "keep": "site" }))
}

/// What a graph of the loop is made of.
pub struct Parts<'a> {
    pub job: &'a str,
    pub seed: u64,
    pub take: u32,
    pub stale: u32,
    pub layout: Layout,
    pub dtype: DType,
    /// `rollout`'s weights' files, in [`ROLLOUT_WEIGHTS`]'s order, and its memory; `learn`'s
    /// are those of the same names.
    pub weights: [&'a Path; 6],
    pub memory: (u64, u64),
}

/// The loop's graph, of version 4: the input `problem`, one `f32` an item, into `rollout`, whose
/// rows `learn` takes `take` at a time, at most `stale` versions old; `learn`'s state, the
/// adapter's next version on its `version_of` edge, and each item's row its result.
pub fn graph(p: &Parts<'_>) -> Result<String, String> {
    let mut all: [serde_json::Value; 6] = Default::default();
    for (blob_of, path) in all.iter_mut().zip(p.weights) {
        *blob_of = blob(path)?;
    }
    let learner = learner_s(&all);
    let tolerance = match p.dtype {
        DType::F32 => "f32",
        _ => "bf16",
    };
    let graph = json!({
        "format": "mag-graph",
        "version": 4,
        "job": { "name": p.job, "priority": 1, "seed": p.seed },
        "inputs": [{ "name": "problem", "bytes": 4, "keep": "site" }],
        "parts": [
            {
                "name": "rollout",
                "unit": { "name": ROLLOUT, "version": 1 },
                "mark": "replicable",
                "step": "item",
                "memory_bytes": p.memory.0,
                "weights": all,
                "tolerance": tolerance
            },
            {
                "name": "learn",
                "unit": { "name": LEARN, "version": 1 },
                "mark": "atomic",
                "step": "item",
                "memory_bytes": p.memory.1,
                "weights": learner,
                "tolerance": tolerance
            }
        ],
        "chains": [],
        "edges": [
            { "from": "problem", "to": "rollout", "dtype": "f32", "bytes": 4 },
            {
                "from": "rollout", "to": "learn", "dtype": "f32",
                "bytes": p.layout.rolled() * 4, "take": p.take, "stale": p.stale
            },
            { "from": "learn", "dtype": "bytes", "bytes": 0 },
            {
                "from": "learn", "dtype": "bytes", "bytes": 0,
                "version_of": { "part": "rollout", "blob": ADAPTER }
            },
            { "from": "learn", "dtype": "f32", "bytes": p.layout.learned() * 4 }
        ]
    });
    let text = serde_json::to_string_pretty(&graph).map_err(|e| e.to_string())?;
    mag_by::Graph::from_json(&text)
        .map_err(|e| e.to_string())?
        .check()
        .map_err(|e| e.to_string())?;
    Ok(text)
}

/// A safetensors file of one `f32` tensor, `name`, of `values`.
pub fn f32_file(path: &Path, name: &str, values: &[f32]) -> Result<(), String> {
    let bytes = f32_bytes(values);
    let view =
        safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![values.len()], &bytes)
            .map_err(|e| e.to_string())?;
    let data = safetensors::serialize([(name, view)], None).map_err(|e| e.to_string())?;
    std::fs::write(path, data).map_err(|e| format!("{path:?}: {e}"))
}

/// A snapshot of the small Qwen2-shaped decoder dash-models' tests hold to transformers', with a
/// tokenizer of its 128 ids, word by word, whose words of every third id hold `\boxed{1}` and of
/// the next `\boxed{2}`; and problems whose answer is 1. A sample's reward is so 1 or 0 about
/// as often, and a group's samples seldom all alike.
#[cfg(test)]
pub mod tiny {
    use std::path::Path;

    pub fn snapshot(dir: &Path) {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/dash-models/tests/fixtures/decoder/qwen2");
        std::fs::create_dir_all(dir).unwrap();
        for file in ["config.json", "model.safetensors"] {
            std::fs::copy(fixture.join(file), dir.join(file)).unwrap();
        }
        let mut vocab = serde_json::Map::new();
        for id in 0..128u32 {
            let word = match id {
                0 => "<unk>".to_string(),
                1 => "<|im_end|>".into(),
                2 => "<|endoftext|>".into(),
                _ if id % 3 == 0 => format!("a{id}\\boxed{{1}}"),
                _ if id % 3 == 1 => format!("b{id}\\boxed{{2}}"),
                _ => format!("w{id}"),
            };
            vocab.insert(word, id.into());
        }
        let tokenizer = serde_json::json!({
            "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
            "normalizer": null, "pre_tokenizer": { "type": "WhitespaceSplit" },
            "post_processor": null, "decoder": null,
            "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "<unk>" }
        });
        std::fs::write(dir.join("tokenizer.json"), tokenizer.to_string()).unwrap();
    }

    /// `n` problems in GSM8K's form, each a word long, their answers 1 and 2 by turns.
    pub fn problems(path: &Path, n: usize) {
        let lines: Vec<String> = (0..n)
            .map(|i| {
                let answer = format!("so\n#### {}", 1 + i % 2);
                serde_json::json!({ "question": format!("q{i}?"), "answer": answer }).to_string()
            })
            .collect();
        std::fs::write(path, lines.join("\n") + "\n").unwrap();
    }
}

#[cfg(test)]
mod tests {
    use dash_mag::optim::AdamW;

    use super::*;

    fn layout() -> Layout {
        Layout {
            group: 2,
            max_new: 3,
            prompt: 4,
        }
    }

    #[test]
    fn a_rollout_s_row_reads_back_as_written() {
        let rolled = Rolled {
            problem: 7,
            version: 3,
            seed: 0xdead_beef_0123_4567,
            prompt: vec![5, 6, 7],
            samples: vec![
                Sampled {
                    tokens: vec![1, 2, 3],
                    logprobs: vec![-0.5, -1.0, f32::NEG_INFINITY],
                    finished: false,
                },
                Sampled {
                    tokens: vec![9],
                    logprobs: vec![-2.0],
                    finished: true,
                },
            ],
            rewards: vec![0.0, 1.0],
            waited: 1.5,
            worked: 0.75,
        };
        let row = rolled.row(layout()).unwrap();
        assert_eq!(row.len(), layout().rolled());
        assert_eq!(Rolled::from_row(&row, layout()).unwrap(), rolled);
        // A prompt too long for the layout, or a sample, is refused.
        let mut long = rolled.clone();
        long.prompt = vec![0; 5];
        assert!(long.row(layout()).is_err());
        long = rolled.clone();
        long.samples[1].tokens = vec![0; 4];
        long.samples[1].logprobs = vec![0.0; 4];
        assert!(long.row(layout()).is_err());
        assert!(Rolled::from_row(&row[1..], layout()).is_err());
    }

    #[test]
    fn a_learner_s_row_reads_back_as_written() {
        let learned = Learned {
            problem: 4,
            version: 2,
            seed: u64::MAX,
            step: 5,
            tokens: 4,
            group_learned: false,
            learned: true,
            reward: 0.5,
            loss: -0.25,
            clipped: 0.0,
            step_loss: -0.125,
            step_reward: 0.25,
            gap_mean: 0.375,
            gap_max: 1.0,
            under: Under::Older,
            older_seconds: 0.5,
            older_groups: 1,
            held_seconds: 0.25,
            waited: 2.5,
            worked: 1.25,
            rollout_waited: 0.125,
            rollout_worked: 3.5,
            gaps: vec![0.0, 0.5, 1.0, 0.0],
        };
        let row = learned.row(layout()).unwrap();
        assert_eq!(row.len(), layout().learned());
        assert_eq!(Learned::from_row(&row).unwrap(), learned);
        // The count of its tokens and how it was scored are whole numbers, or it is no row.
        for (at, no) in [
            (7, f32::NAN),
            (7, 0.5),
            (7, -1.0),
            (7, 1e9),
            (16, f32::NAN),
            (16, 0.5),
            (16, -1.0),
            (16, 3.0),
        ] {
            let mut row = row.clone();
            row[at] = no;
            assert!(Learned::from_row(&row).is_err(), "{no} at {at}");
        }
    }

    #[test]
    fn settings_read_back_as_written() {
        let run = Run {
            group: 8,
            max_new: 384,
            positions: 1024,
            dtype: DType::BF16,
            rank: 16,
            alpha: 32.0,
            clip: 0.2,
            rate: 5e-5,
            replay: true,
            stale: 3,
        };
        assert_eq!(Run::from_json(&run.to_json()).unwrap(), run);
    }

    /// The largest gap a test takes between two devices' log-probabilities of a token on one
    /// side in f32: the decoder's states through the cache are within 1e-5 of the whole
    /// forward's size, and a log-probability is a logit less their log-sum-exp.
    const TOLERANCE: f32 = 1e-4;

    /// The run the tests make their units of: groups of 4 samples of up to 8 tokens, in f32, at a
    /// `stale` of 2, AdamW's rate `rate`.
    fn small(rate: f64) -> Run {
        Run {
            group: 4,
            max_new: 8,
            positions: 64,
            dtype: DType::F32,
            rank: 4,
            alpha: 8.0,
            clip: 0.2,
            rate,
            replay: false,
            stale: 2,
        }
    }

    /// The seed of the item `i` in the tests.
    fn seed(i: u64) -> u64 {
        mag_by::item_seed(9, i)
    }

    /// A step of `learn` on `batch`, told the versions its rows say.
    fn step_on(learn: &mut Learn, batch: &[Rolled]) -> Result<(Vec<Learned>, Vec<u8>), String> {
        let versions: Vec<u64> = batch.iter().map(|r| r.version).collect();
        learn.learn(&turn(), batch, &versions)
    }

    /// The files of a run's units, over [`tiny`]'s decoder and six problems, in a directory of
    /// their own, removed when dropped.
    struct Files {
        dir: std::path::PathBuf,
        blob: mag_by::Blob,
        layout: Layout,
    }

    impl Files {
        fn new(test: &str, run: &Run) -> Files {
            let dir =
                std::env::temp_dir().join(format!("rollout-learn-{test}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            let snap = dir.join("snapshot");
            tiny::snapshot(&snap);
            tiny::problems(&dir.join("problems"), 6);
            std::fs::write(dir.join("run"), run.to_json()).unwrap();
            let shape = run.shape();
            let first = Policy::load(&snap, run.dtype, run.positions, shape, 3, false).unwrap();
            std::fs::write(dir.join("adapter"), adapter_blob(&first, 0).unwrap()).unwrap();
            for (name, file) in [
                ("model", "model.safetensors"),
                ("config", "config.json"),
                ("tokenizer", "tokenizer.json"),
            ] {
                std::fs::rename(snap.join(file), dir.join(name)).unwrap();
            }
            Files {
                dir,
                blob: mag_by::Blob {
                    hash: "00".into(),
                    bytes: 1,
                    keep: mag_by::Trust::Site,
                },
                layout: Layout::of(run, run.positions).unwrap(),
            }
        }

        /// The unit `make` makes of its weights, `names`.
        fn unit<T>(&self, names: &[&str], make: fn(&[Weight<'_>]) -> Result<T, UnitError>) -> T {
            let paths: Vec<_> = names.iter().map(|n| self.dir.join(n)).collect();
            let given: Vec<Weight<'_>> = (paths.iter())
                .map(|path| Weight {
                    blob: &self.blob,
                    path,
                })
                .collect();
            make(&given).unwrap()
        }

        fn rollout(&self) -> Rollout {
            self.unit(&ROLLOUT_WEIGHTS, Rollout::new)
        }

        fn learner(&self) -> Learn {
            self.unit(&LEARN_WEIGHTS, Learn::new)
        }

        /// Gives `rollout` the adapter's version whose file is `bytes`, as a member does between
        /// two items.
        fn give(&self, rollout: &mut Rollout, bytes: &[u8]) {
            let path = &self.dir.join("version");
            std::fs::write(path, bytes).unwrap();
            let weight = Weight {
                blob: &self.blob,
                path,
            };
            assert!(rollout.weight(ADAPTER, weight).unwrap());
        }

        /// A learner's batch of `groups`.
        fn batch(&self, groups: &[Rolled]) -> Value {
            let rows: Vec<f32> = (groups.iter())
                .flat_map(|r| r.row(self.layout).unwrap())
                .collect();
            let shape = vec![groups.len() as u64, self.layout.rolled() as u64];
            host(Dtype::F32, shape, f32_bytes(&rows))
        }

        /// What a learner's step gave: the next version's file and its rows.
        fn learned(&self, out: &[Value]) -> (Vec<u8>, Vec<Learned>) {
            let [Value::Host(version), rows] = out else {
                panic!("{out:?}");
            };
            assert_eq!(version.dtype, Dtype::Bytes);
            let (shape, values) = f32s(LEARN, std::slice::from_ref(rows)).unwrap();
            assert_eq!(shape[1], self.layout.learned() as u64);
            let rows: Vec<Learned> = (values.chunks(self.layout.learned()))
                .map(|r| Learned::from_row(r).unwrap())
                .collect();
            assert_eq!(rows.len() as u64, shape[0]);
            (version.bytes.clone(), rows)
        }
    }

    impl Drop for Files {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    #[test]
    fn the_units_roll_learn_and_score_each_group_under_its_version() {
        let files = Files::new("units", &small(1e-2));
        let (mut rollout, mut learn) = (files.rollout(), files.learner());
        let rolled: Vec<Rolled> = (0..4)
            .map(|i| rollout.roll(&turn(), i, seed(i)).unwrap())
            .collect();
        // Each group is scored by its own problem's answer: the word of an id of 3 or more holds
        // \boxed{1} where the id is a multiple of 3 and \boxed{2} where it is one more.
        for r in &rolled {
            let answers = |s: &Sampled| {
                let boxed = s.tokens.iter().rfind(|&&id| id >= 3 && id % 3 != 2);
                boxed.is_some_and(|id| (id % 3) as u64 == r.problem % 2)
            };
            let own: Vec<f32> = r.samples.iter().map(|s| f32::from(answers(s))).collect();
            assert_eq!(r.rewards, own, "problem {}", r.problem);
        }
        let worst = |rows: &[Learned]| rows.iter().map(|r| r.gap_max).fold(0f32, f32::max);
        // Step 0, under version 0, as the groups were sampled: each gap from the gradient's
        // forward or a score under the version held.
        let (rows, version_1) = step_on(&mut learn, &rolled[..2]).unwrap();
        assert!(
            rows.iter().all(|r| r.step == 0 && r.under != Under::Older),
            "{rows:?}"
        );
        assert!(rows.iter().all(|r| r.learned), "no group had an advantage");
        assert!(rows.iter().any(|r| r.group_learned), "{rows:?}");
        let gaps = [worst(&rows), 0.0, 0.0];
        // Step 1, under version 1, of groups sampled under 0: each scored under version 0, kept.
        let (rows, _) = step_on(&mut learn, &rolled[2..]).unwrap();
        assert!(
            (rows.iter()).all(|r| r.under == Under::Older && r.older_groups == 2),
            "{rows:?}"
        );
        assert!(rows.iter().all(|r| r.older_seconds > 0.0), "{rows:?}");
        let gaps = [gaps[0], worst(&rows), 0.0];
        // The rollout takes version 1 at its item's boundary.
        files.give(&mut rollout, &version_1);
        let again = rollout.roll(&turn(), 0, seed(0)).unwrap();
        assert_eq!(again.version, 1);
        assert_ne!(
            again.samples, rolled[0].samples,
            "version 1 samples as version 0 did"
        );
        // From the item's seed still, which its row and the ledger say.
        let policy = &mut rollout.policy;
        let drawn = policy
            .get_mut(&turn())
            .rollouts(&again.prompt, 4, seed(0), 8);
        assert_eq!(drawn.unwrap(), again.samples);
        let (rows, _) = step_on(&mut learn, std::slice::from_ref(&again)).unwrap();
        assert_eq!((rows[0].step, rows[0].under), (2, Under::Older));
        let gaps = [gaps[0], gaps[1], worst(&rows)];
        println!("the largest gap of each step: {gaps:?}");
        assert!(gaps.iter().all(|&g| g <= TOLERANCE), "{gaps:?}");
        // At version 3 with a `stale` of 2 it holds versions 1 to 3, and refuses one of 0, before
        // it works a group: the first here, whose loss would be infinite.
        let mut odd = again.clone();
        odd.rewards = vec![1.0, 0.0, 0.0, 0.0];
        odd.samples[1].logprobs[0] = -200.0;
        let why = step_on(&mut learn, &[odd, rolled[0].clone()]).unwrap_err();
        assert!(
            why.contains("version 0, which it does not hold, at 3"),
            "{why}"
        );
        // Through the unit: a batch of two rows, told their versions, the next version and a row
        // an item. Told another version than a row says, or of another number of rows, or nothing,
        // it refuses the batch and has learned nothing of it.
        let mut unit: Box<dyn Unit> = Box::new(learn);
        let held = [again, rollout.roll(&turn(), 1, seed(1)).unwrap()];
        let batch = [files.batch(&held)];
        let mut refused = |told: Option<&[u64]>| {
            if let Some(told) = told {
                unit.versions(told);
            }
            unit.step(&batch).unwrap_err().to_string()
        };
        let why = refused(Some(&[1, 2]));
        assert!(
            why.contains("problem 1 says it ran under version 1, and the ledger says 2"),
            "{why}"
        );
        let why = refused(Some(&[1]));
        assert!(why.contains("versions of 1 rows, of a batch of 2"), "{why}");
        let why = refused(None);
        assert!(why.contains("not told the versions"), "{why}");
        unit.versions(&[1, 1]);
        let out = unit.step(&batch).unwrap();
        let (_, rows) = files.learned(&out);
        assert!(
            rows.len() == 2 && rows.iter().all(|r| (r.step, r.version) == (3, 1)),
            "{rows:?}"
        );
        let state = unit.state().unwrap();
        let names: Vec<&str> = state.iter().map(|(n, _)| n.as_str()).collect();
        assert!(
            names.contains(&"adamw.step") && names.contains(&"version"),
            "{names:?}"
        );
        assert!(
            names.iter().any(|n| n.ends_with("q_proj.lora_A.weight")),
            "{names:?}"
        );
    }

    /// The graph says of the job and of each part what it is given: the job's seed, a part's own
    /// memory, and the tolerance of the run's dtype.
    #[test]
    fn a_graph_says_what_it_is_made_of() {
        let run = small(1e-2);
        let files = Files::new("graph", &run);
        let paths = ROLLOUT_WEIGHTS.map(|name| files.dir.join(name));
        for (dtype, tolerance) in [(DType::F32, "f32"), (DType::BF16, "bf16")] {
            let parts = Parts {
                job: "a-job",
                seed: 7,
                take: 3,
                stale: run.stale,
                layout: files.layout,
                dtype,
                weights: std::array::from_fn(|i| paths[i].as_path()),
                memory: (1000, 2000),
            };
            let graph: serde_json::Value = serde_json::from_str(&graph(&parts).unwrap()).unwrap();
            assert_eq!(graph["job"]["name"], "a-job");
            assert_eq!(graph["job"]["seed"], 7);
            for (part, name, memory) in [(0, "rollout", 1000), (1, "learn", 2000)] {
                let part = &graph["parts"][part];
                assert_eq!(part["name"], name);
                assert_eq!(part["memory_bytes"], memory);
                assert_eq!(part["tolerance"], tolerance);
            }
            let edge = &graph["edges"][1];
            assert_eq!(
                (&edge["take"], &edge["stale"]),
                (&json!(3), &json!(run.stale))
            );
        }
    }

    /// The same adapter and version are the same bytes, whoever writes them: a version's hash is
    /// the ledger's name for it.
    #[test]
    fn an_adapter_s_file_is_the_same_each_time() {
        let files = Files::new("blob", &small(1e-2));
        let mut rollout = files.rollout();
        let first = adapter_blob(rollout.policy.get(&turn()), 3).unwrap();
        // Three keys have six orders: one order nine times is no chance.
        for _ in 0..8 {
            assert!(adapter_blob(rollout.policy.get(&turn()), 3).unwrap() == first);
        }
        files.give(&mut rollout, &first);
        assert_eq!(rollout.version, 3);
        assert!(adapter_blob(rollout.policy.get(&turn()), 3).unwrap() == first);
        let (_, header) = safetensors::SafeTensors::read_metadata(&first).unwrap();
        let metadata = header.metadata().as_ref().unwrap();
        assert_eq!((metadata.len(), metadata["format"].as_str()), (3, "pt"));
        assert!(adapter_blob(rollout.policy.get(&turn()), 4).unwrap() != first);
    }

    /// A group all of whose samples score alike has no advantage: a step on such groups alone
    /// learned nothing, which each row says, with no figure that is not a number, and its version
    /// is the last one's factors. Beside a group that has one, its row says that the step learned
    /// and that this group did not.
    #[test]
    fn a_step_with_nothing_to_learn_says_so() {
        let files = Files::new("alike", &small(1e-2));
        let (mut rollout, mut learn) = (files.rollout(), files.learner());
        let mut groups: Vec<Rolled> = (0..2)
            .map(|i| rollout.roll(&turn(), i, seed(i)).unwrap())
            .collect();
        for r in &mut groups {
            r.rewards = vec![1.0; r.rewards.len()];
        }
        let factors = |learn: &Learn| -> Vec<Vec<f32>> {
            let held = learn.policy.get(&turn()).factors();
            held.iter().map(|f| f.to_f32().unwrap()).collect()
        };
        let before = factors(&learn);
        let (rows, _) = step_on(&mut learn, &groups).unwrap();
        for r in &rows {
            assert!(!r.learned && !r.group_learned, "{r:?}");
            assert_eq!((r.loss, r.step_loss, r.clipped), (0.0, 0.0, 0.0));
            assert_eq!(r.step_reward, 1.0);
        }
        assert_eq!((learn.version, factors(&learn)), (1, before));
        groups[1].rewards[0] = 0.0;
        let (rows, _) = step_on(&mut learn, &groups).unwrap();
        assert!(rows.iter().all(|r| r.learned), "{rows:?}");
        assert_eq!([0, 1].map(|i| rows[i].group_learned), [false, true]);
        assert_eq!((rows[0].loss, rows[0].step_loss), (0.0, rows[1].loss));
    }

    /// A step is one of AdamW on the mean of the gradients of the groups that have an advantage,
    /// each under the version held, whatever version it was sampled under, `old` the rollout's own
    /// log-probabilities: taken by hand on a second learner with the policy's `gradient` and
    /// `apply`, it gives the same factors, bit for bit. Of groups 0, 1 and 2 versions old, one of
    /// them without an advantage at the second step.
    #[test]
    fn a_step_is_one_of_adamw_on_the_mean_of_its_groups_gradients() {
        let run = small(1e-2);
        let files = Files::new("mean", &run);
        let (mut rollout, mut learn) = (files.rollout(), files.learner());
        let mut twin = files.learner();
        for step in 0..3 {
            let mut batch: Vec<Rolled> = (0..4)
                .map(|i| rollout.roll(&turn(), i, seed(step * 4 + i)).unwrap())
                .collect();
            for (k, r) in batch.iter_mut().enumerate() {
                let one = |i: usize| f32::from((i + k).is_multiple_of(3));
                r.rewards = (0..r.rewards.len()).map(one).collect();
            }
            if step == 1 {
                batch[2].rewards = vec![1.0; batch[2].rewards.len()];
            }
            let gradients: Vec<Vec<Tensor>> = (batch.iter())
                .filter(|r| step != 1 || r.problem != 2)
                .map(|r| {
                    let tokens: Vec<&[i32]> =
                        r.samples.iter().map(|s| s.tokens.as_slice()).collect();
                    let old: Vec<Vec<f32>> = r.samples.iter().map(|s| s.logprobs.clone()).collect();
                    let advantage = advantages(&r.rewards);
                    let g = twin
                        .policy
                        .get(&turn())
                        .gradient(&r.prompt, &tokens, &old, &advantage, run.clip);
                    g.unwrap().grads
                })
                .collect();
            let mean: Vec<Tensor> = (0..gradients[0].len())
                .map(|k| {
                    let sum = gradients[1..]
                        .iter()
                        .fold(gradients[0][k].clone(), |sum, g| sum.add(&g[k]).unwrap());
                    sum.mul_scalar(1.0 / gradients.len() as f64).unwrap()
                })
                .collect();
            twin.policy
                .get_mut(&turn())
                .apply(&mean, run.rate, &[])
                .unwrap();
            let before = learn.policy.get(&turn()).factors();
            let (rows, _) = step_on(&mut learn, &batch).unwrap();
            let learned = rows.iter().filter(|r| r.group_learned).count();
            assert_eq!(learned, if step == 1 { 3 } else { 4 });
            let mut moved = 0f32;
            let ours = learn.policy.get(&turn()).factors();
            let by_hand = twin.policy.get(&turn()).factors();
            for ((ours, by_hand), before) in ours.iter().zip(&by_hand).zip(&before) {
                let (ours, before) = (ours.to_f32().unwrap(), before.to_f32().unwrap());
                assert_eq!(ours, by_hand.to_f32().unwrap(), "step {step}");
                moved = (ours.iter().zip(&before)).fold(moved, |m, (a, b)| m.max((a - b).abs()));
            }
            assert!(moved > 1e-3, "step {step} moved no factor past {moved}");
        }
    }

    /// The learner's state is what its next step begins from: AdamW made anew of its moments and
    /// its count takes that step on the factors held, bit for bit; and its adapter and its version
    /// are the last version's.
    #[test]
    fn a_learner_s_state_is_what_its_next_step_begins_from() {
        let run = small(1e-2);
        let files = Files::new("state", &run);
        let (mut rollout, mut learn) = (files.rollout(), files.learner());
        let mut roll = |i| {
            let mut group = rollout.roll(&turn(), i, seed(i)).unwrap();
            group.rewards = vec![1.0, 0.0, 0.0, 0.0];
            [group]
        };
        step_on(&mut learn, &roll(0)).unwrap();
        let (_, version_2) = step_on(&mut learn, &roll(1)).unwrap();
        let state: BTreeMap<String, HostTensor> = learn.state().unwrap().into_iter().collect();
        let adapter = safetensors::SafeTensors::deserialize(&version_2).unwrap();
        for (name, tensor) in adapter.tensors() {
            assert_eq!(state[&name].bytes, tensor.data(), "{name}");
        }
        let count = |name: &str| i64::from_le_bytes(state[name].bytes[..].try_into().unwrap());
        assert_eq!(count("version"), 2);
        let mut optimiser = AdamW::new((0.9, 0.999), 1e-8, 0.0);
        optimiser.step = count("adamw.step") as u64;
        let factors = |learn: &Learn| learn.policy.get(&turn()).factors();
        let held = factors(&learn);
        for i in 0..held.len() {
            let [m, v] = ["m", "v"].map(|moment| {
                let t = state[&format!("adamw.{moment}.factor.{i}")].clone();
                let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
                let (_, values) = f32s(LEARN, &[Value::Host(t)]).unwrap();
                Tensor::from_f32(&values, &shape).unwrap()
            });
            optimiser.set_state(&format!("factor.{i}"), m, v).unwrap();
        }
        let next = roll(2);
        let [r] = &next;
        let tokens: Vec<&[i32]> = r.samples.iter().map(|s| s.tokens.as_slice()).collect();
        let old: Vec<Vec<f32>> = r.samples.iter().map(|s| s.logprobs.clone()).collect();
        let advantage = advantages(&r.rewards);
        let policy = &learn.policy;
        let g = (policy.get(&turn()))
            .gradient(&r.prompt, &tokens, &old, &advantage, run.clip)
            .unwrap();
        optimiser.begin_step();
        let by_hand: Vec<Tensor> = (held.iter().zip(&g.grads).enumerate())
            .map(|(i, (f, g))| (optimiser.update(&format!("factor.{i}"), f, g, run.rate)).unwrap())
            .collect();
        step_on(&mut learn, &next).unwrap();
        for (i, (ours, by_hand)) in factors(&learn).iter().zip(&by_hand).enumerate() {
            let (ours, by_hand) = (ours.to_f32().unwrap(), by_hand.to_f32().unwrap());
            assert_eq!(ours, by_hand, "factor {i}");
        }
    }

    /// Each token's gap is the distance of the rollout's log-probability from the learner's,
    /// whichever is the larger; a row's mean and largest are those of its gaps.
    #[test]
    fn a_gap_is_the_distance_of_the_two_log_probabilities() {
        let files = Files::new("gaps", &small(1e-2));
        let (mut rollout, mut learn) = (files.rollout(), files.learner());
        let mut group = rollout.roll(&turn(), 0, seed(0)).unwrap();
        group.rewards = vec![1.0, 0.0, 0.0, 0.0];
        // Half a unit more, half a unit less, and a quarter more for the rest.
        let apart = |i: usize| [0.5, -0.5, 0.25][i.min(2)];
        let drawn = group.samples.iter_mut().flat_map(|s| &mut s.logprobs);
        for (i, l) in drawn.enumerate() {
            *l += apart(i);
        }
        let (rows, _) = step_on(&mut learn, std::slice::from_ref(&group)).unwrap();
        let row = &rows[0];
        assert_eq!((row.gaps.len(), row.under), (row.tokens, Under::Gradient));
        for (i, gap) in row.gaps.iter().enumerate() {
            assert!((gap - apart(i).abs()).abs() < TOLERANCE, "{i}: {gap}");
        }
        assert!((row.gap_max - 0.5).abs() < TOLERANCE, "{row:?}");
        let mean = (1.0 + 0.25 * (row.tokens - 2) as f32) / row.tokens as f32;
        assert!((row.gap_mean - mean).abs() < TOLERANCE, "{row:?}");
    }

    /// What is not finite ends the run by name, before the step is taken: a token's
    /// log-probability, a group's loss, a gradient whose loss is finite. The learner is then as
    /// it was, and takes the step on groups that are sound.
    #[test]
    fn a_step_on_what_is_not_finite_is_refused_by_name() {
        let files = Files::new("not-finite", &small(1e-2));
        let (mut rollout, mut learn) = (files.rollout(), files.learner());
        let mut sound = rollout.roll(&turn(), 1, seed(1)).unwrap();
        sound.rewards = vec![1.0, 0.0, 0.0, 0.0];
        let mut twin = files.learner();
        // The log-probability of the first token of the sample `sample` was `old`; the samples'
        // `rewards`; and what the refusal says.
        for (sample, old, rewards, says) in [
            // With no group to learn from, no loss is worked, and the token's own says it.
            (
                0,
                f32::NAN,
                [1.0; 4],
                "a token of problem 1, sampled under version 0 at",
            ),
            (
                0,
                f32::NEG_INFINITY,
                [1.0; 4],
                "log-probability of -inf, is scored -",
            ),
            // Its ratio is past an f32: times a negative advantage the loss is infinite; times a
            // positive one the loss is the clip's, and its gradient is not a number.
            (
                1,
                -200.0,
                [1.0, 0.0, 0.0, 0.0],
                "the loss of problem 1's group is inf",
            ),
            (
                0,
                -200.0,
                [1.0, 0.0, 0.0, 0.0],
                "the gradient's norm is NaN",
            ),
        ] {
            let mut odd = sound.clone();
            odd.samples[sample].logprobs[0] = old;
            odd.rewards = rewards.to_vec();
            let why = step_on(&mut learn, &[sound.clone(), odd]).unwrap_err();
            assert!(
                why.starts_with("step 0: ") && why.contains(says) && why.ends_with("diverged"),
                "{says}: {why}"
            );
        }
        let sound = std::slice::from_ref(&sound);
        assert_eq!(
            step_on(&mut learn, sound).unwrap().1,
            step_on(&mut twin, sound).unwrap().1
        );
    }

    /// A rate so large that version 1 is no policy: the learner's next step says so, and so does
    /// a rollout under version 1, whose samples all score 0, so that no loss would.
    #[test]
    fn a_run_that_diverges_stops_at_the_next_step() {
        let files = Files::new("diverges", &small(1e25));
        let (mut rollout, mut learn) = (files.rollout(), files.learner());
        let mut group = rollout.roll(&turn(), 0, seed(0)).unwrap();
        group.rewards = vec![1.0, 0.0, 0.0, 0.0];
        let group = std::slice::from_ref(&group);
        let (_, version_1) = step_on(&mut learn, group).unwrap();
        let why = step_on(&mut learn, group).unwrap_err();
        assert!(why.starts_with("step 1: the loss of problem 0's"), "{why}");
        files.give(&mut rollout, &version_1);
        let why = rollout.roll(&turn(), 3, seed(3)).unwrap_err();
        assert!(
            why.contains("problem 3 sampled under version 1 at a log-probability of NaN"),
            "{why}"
        );
    }

    /// The last step has none after it to find that its version is no policy: the learner then
    /// gives no state, and says why. Of a run that is sound it gives it.
    #[test]
    fn a_last_version_that_is_no_policy_is_not_given() {
        let state_after_a_step = |rate| {
            let files = Files::new("last", &small(rate));
            let (mut rollout, mut learn) = (files.rollout(), files.learner());
            let mut group = rollout.roll(&turn(), 0, seed(0)).unwrap();
            group.rewards = vec![1.0, 0.0, 0.0, 0.0];
            step_on(&mut learn, std::slice::from_ref(&group)).unwrap();
            learn.state().map(|_| ()).map_err(|e| e.to_string())
        };
        assert_eq!(state_after_a_step(1e-2), Ok(()));
        let why = state_after_a_step(1e25).unwrap_err();
        let says = "step 0: a token of problem 0 is scored NaN under version 1";
        assert!(why.contains(says) && why.ends_with("diverged"), "{why}");
    }

    /// Another unit's turn, had now and held for a second on a thread of its own, which gives when
    /// it was let go.
    fn another_s_turn() -> std::thread::JoinHandle<Instant> {
        let (had, is_had) = std::sync::mpsc::channel();
        let other = std::thread::spawn(move || {
            let turn = turn();
            had.send(()).unwrap();
            std::thread::sleep(std::time::Duration::from_secs(1));
            let let_go = Instant::now();
            drop(turn);
            let_go
        });
        is_had.recv().unwrap();
        other
    }

    /// A copy taken away lets its recorded step and its memory go in its turn, not in the middle of
    /// another unit's work, and so does the learner.
    #[test]
    fn a_unit_is_let_go_in_its_turn() {
        let files = Files::new("let-go", &small(1e-2));
        let (rollout, learn) = (files.rollout(), files.learner());
        let other = another_s_turn();
        drop(rollout);
        let gone = Instant::now();
        assert!(gone >= other.join().unwrap(), "let go in another's turn");
        let other = another_s_turn();
        drop(learn);
        let gone = Instant::now();
        assert!(gone >= other.join().unwrap(), "let go in another's turn");
    }

    /// A unit let go gives the device back all that is free on it, of every thread's work: a copy
    /// that has recorded its step samples the same after, and a learner that steps on is right.
    #[test]
    fn a_unit_let_go_leaves_the_others_as_they_were() {
        let run = Run {
            replay: true,
            ..small(1e-2)
        };
        let files = Files::new("others", &run);
        let (mut stays, mut learn) = (files.rollout(), files.learner());
        let before = stays.roll(&turn(), 0, seed(0)).unwrap();
        std::thread::scope(|s| {
            let gone = s.spawn(|| {
                let mut goes = files.rollout();
                goes.roll(&turn(), 1, seed(1)).unwrap()
            });
            assert_eq!(gone.join().unwrap().problem, 1);
            s.spawn(|| drop(files.learner())).join().unwrap();
        });
        let after = stays.roll(&turn(), 0, seed(0)).unwrap();
        assert_eq!(after.samples, before.samples);
        let (rows, _) = step_on(&mut learn, &[before, after]).unwrap();
        assert!(rows.iter().all(|r| r.gap_max <= TOLERANCE), "{rows:?}");
    }

    /// Two copies on one device, each given a version and sampling under it, over and over: one lets
    /// its recording go as it takes a version, and the other records its own next.
    #[test]
    fn copies_that_take_versions_in_turn_sample_the_same_each_time() {
        let run = Run {
            replay: true,
            ..small(1e-2)
        };
        let files = Files::new("versions", &run);
        let path = &files.dir.join("adapter");
        std::thread::scope(|s| {
            for i in 0..2 {
                let files = &files;
                s.spawn(move || {
                    let mut copy = files.rollout();
                    let first = copy.roll(&turn(), i, seed(i)).unwrap();
                    for _ in 0..10 {
                        let blob = &files.blob;
                        assert!(copy.weight(ADAPTER, Weight { blob, path }).unwrap());
                        let again = copy.roll(&turn(), i, seed(i)).unwrap();
                        assert_eq!(again.samples, first.samples);
                    }
                });
            }
        });
    }

    /// Each step says what it waited for the device, here another unit's for a second, apart from
    /// what it worked, and the learner's row carries its rollout's two figures.
    #[test]
    fn a_step_says_what_it_waited_and_what_it_worked() {
        let files = Files::new("turns", &small(1e-2));
        // The step's outputs, and the most seconds of its own it can have worked: those from the
        // other unit's letting go to the step's end.
        let behind_another = |unit: &mut dyn Unit, input: Value| -> (Vec<Value>, f32) {
            let other = another_s_turn();
            let out = unit.step(&[input]).unwrap();
            let end = Instant::now();
            (out, (end - other.join().unwrap()).as_secs_f32())
        };
        let mut rollout = files.rollout();
        rollout.seed(seed(2));
        let item = host(Dtype::F32, vec![1], f32_bytes(&[2.0]));
        let (out, most) = behind_another(&mut rollout, item);
        let (_, row) = f32s(ROLLOUT, &out).unwrap();
        let rolled = Rolled::from_row(&row, files.layout).unwrap();
        assert!(rolled.waited > 0.5, "{} s waited", rolled.waited);
        assert!(rolled.worked > 0.0 && rolled.worked <= most, "{rolled:?}");
        let batch = files.batch(std::slice::from_ref(&rolled));
        let mut learn = files.learner();
        learn.versions(&[0]);
        let (out, most) = behind_another(&mut learn, batch);
        let (_, rows) = files.learned(&out);
        let row = &rows[0];
        assert!(row.waited > 0.5, "{} s waited", row.waited);
        assert!(row.worked > 0.0 && row.worked <= most, "{row:?}");
        assert_eq!(
            (row.rollout_waited, row.rollout_worked),
            (rolled.waited, rolled.worked)
        );
    }
}
