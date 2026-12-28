//! The policy: a decoder of dash-models (Qwen2.5-0.5B-Instruct, as published) with a LoRA
//! adapter on its attention's four projections, and the tokenizer. It samples rollouts, scores
//! tokens as a learner does, and takes the learner's step on the adapter. The algorithm, a clipped
//! policy gradient with rewards normalised within each prompt's group, is the example's.

use std::path::Path;
use std::time::Instant;

use dash_mag::lora::{DEFAULT_ADAPTER, Lora, PeftAdapter, PeftConfig, set_adapter};
use dash_mag::ops::{LogprobOptions, SampleOptions, chosen_logprob, sample};
use dash_mag::optim::AdamW;
use dash_mag::random::Rng;
use dash_mag::step::{State, StepOptions, Stepper};
use dash_mag::{DType, Result, Tensor, vjp};
use dash_models::decoder::{Decoder, DecoderConfig};
use tokenizers::Tokenizer;

/// The projections the adapter is on.
pub const TARGETS: [&str; 4] = ["q_proj", "k_proj", "v_proj", "o_proj"];

/// The adapter's rank and PEFT's `lora_alpha`: the scale on its product is `alpha / rank`.
#[derive(Clone, Copy, Debug)]
pub struct AdapterShape {
    pub rank: usize,
    pub alpha: f64,
}

/// One sample of a prompt.
#[derive(Clone, Debug)]
pub struct Sampled {
    /// The tokens generated, up to and with the end of the turn if it came.
    pub tokens: Vec<i32>,
    /// Each one's log-probability on the device that drew it, at temperature 1.
    pub logprobs: Vec<f32>,
    /// Whether it ended with the end of the turn, rather than at the length.
    pub finished: bool,
}

/// What the learner's step did.
#[derive(Clone, Debug)]
pub struct Stepped {
    pub loss: f32,
    pub tokens: usize,
    /// The share of tokens whose ratio was clipped.
    pub clipped: f32,
}

/// The three files of a transformers snapshot the policy reads.
#[derive(Clone, Copy, Debug)]
pub struct Snapshot<'a> {
    /// `config.json`.
    pub config: &'a Path,
    /// `model.safetensors`.
    pub model: &'a Path,
    /// `tokenizer.json`.
    pub tokenizer: &'a Path,
}

pub struct Policy {
    model: Decoder,
    /// The checkpoint's tokenizer; none for a drawn decoder, which only samples and scores ids.
    tokenizer: Option<Tokenizer>,
    /// The ids that end a turn: `<|im_end|>` and `<|endoftext|>`.
    ends: Vec<i32>,
    adapter: PeftConfig,
    optimiser: AdamW,
    /// The positions a sequence holds, prompt and samples together: the decoding step's fixed
    /// capacity.
    capacity: usize,
    /// Runs the decoding step, recorded and replayed where `replay` asks it and the device does.
    stepper: Stepper,
}

fn err(e: impl std::fmt::Display) -> dash_mag::Error {
    dash_mag::Error(e.to_string())
}

impl Policy {
    /// The checkpoint in a transformers snapshot directory (`config.json`, `model.safetensors`,
    /// `tokenizer.json`) at `dtype`, its rotation and its decoding step holding `positions`, the
    /// step replayed if `replay` (on CUDA and ROCm), with a new adapter of
    /// `shape` drawn from `seed` as PEFT starts one: `lora_A` uniform in Kaiming's bounds,
    /// `lora_B` zero, so that the policy starts as the checkpoint.
    pub fn load(
        snapshot: &Path,
        dtype: DType,
        positions: usize,
        shape: AdapterShape,
        seed: u64,
        replay: bool,
    ) -> Result<Self> {
        let files = Snapshot {
            config: &snapshot.join("config.json"),
            model: &snapshot.join("model.safetensors"),
            tokenizer: &snapshot.join("tokenizer.json"),
        };
        Self::from_files(files, dtype, positions, shape, seed, replay)
    }

    /// [`Policy::load`] from the snapshot's three files wherever each is: a member of a pool
    /// holds each as a blob of its own, by its hash.
    pub fn from_files(
        files: Snapshot<'_>,
        dtype: DType,
        positions: usize,
        shape: AdapterShape,
        seed: u64,
        replay: bool,
    ) -> Result<Self> {
        let read = |path: &Path| std::fs::read(path).map_err(|e| err(format!("{path:?}: {e}")));
        let text = String::from_utf8(read(files.config)?).map_err(err)?;
        let mut config = DecoderConfig::from_transformers(&text)?;
        config.max_positions = positions.min(config.max_positions);
        let model = Decoder::from_safetensors(&config, &read(files.model)?, dtype)?;
        let tokenizer = Tokenizer::from_file(files.tokenizer).map_err(err)?;
        let ends: Vec<i32> = ["<|im_end|>", "<|endoftext|>"]
            .iter()
            .filter_map(|t| tokenizer.token_to_id(t))
            .map(|id| id as i32)
            .collect();
        if ends.is_empty() {
            return Err(err(
                "the tokenizer has neither <|im_end|> nor <|endoftext|>",
            ));
        }
        let mut policy = Self::from_decoder(model, ends, shape, seed, replay)?;
        policy.tokenizer = Some(tokenizer);
        Ok(policy)
    }

    /// The policy of `model` as it is, with no tokenizer, its turns ending at any of `ends`, its
    /// decoding step holding the model's `max_positions`, and a new adapter as
    /// [`Policy::load`] draws one. It samples and scores token ids; [`Policy::encode`] and
    /// [`Policy::decode`] refuse.
    pub fn from_decoder(
        mut model: Decoder,
        ends: Vec<i32>,
        shape: AdapterShape,
        seed: u64,
        replay: bool,
    ) -> Result<Self> {
        if ends.is_empty() {
            return Err(err("no token ends a turn"));
        }
        if shape.rank == 0 {
            return Err(err("an adapter of rank 0"));
        }
        let scale = shape.alpha / shape.rank as f64;
        let mut rng = Rng::new(seed);
        for (path, layer) in model.linears_mut() {
            if !TARGETS.iter().any(|t| path.ends_with(t)) {
                continue;
            }
            let (inp, out) = (layer.in_features(), layer.out_features());
            // PEFT's `kaiming_uniform_(a=sqrt(5))`: uniform in ±1/sqrt(in).
            let bound = 1.0 / (inp as f64).sqrt();
            let a = rng.uniform_tensor(&[shape.rank, inp], -bound, bound)?;
            let b = Tensor::zeros(&[out, shape.rank], DType::F32)?;
            layer.insert_adapter(DEFAULT_ADAPTER, Lora::new(&a, &b, scale)?)?;
        }
        set_adapter(
            model.linears_mut().into_iter().map(|(_, l)| l),
            Some(DEFAULT_ADAPTER),
        )?;
        let capacity = model.config().max_positions;
        Ok(Self {
            model,
            tokenizer: None,
            ends,
            adapter: PeftConfig::new(shape.rank, shape.alpha, &TARGETS),
            optimiser: AdamW::new((0.9, 0.999), 1e-8, 0.0),
            capacity,
            stepper: Stepper::new(StepOptions::default().with_replay(replay)),
        })
    }

    fn tokenizer(&self) -> Result<&Tokenizer> {
        self.tokenizer
            .as_ref()
            .ok_or_else(|| err("a policy of a drawn decoder has no tokenizer"))
    }

    /// The positions a sequence holds, prompt and samples together.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// The optimiser, whose moments a learner's state keeps.
    pub fn optimiser(&self) -> &AdamW {
        &self.optimiser
    }

    pub fn encode(&self, text: &str) -> Result<Vec<i32>> {
        let encoding = self.tokenizer()?.encode(text, false).map_err(err)?;
        Ok(encoding.get_ids().iter().map(|&id| id as i32).collect())
    }

    pub fn decode(&self, ids: &[i32]) -> Result<String> {
        let ids: Vec<u32> = ids.iter().map(|&id| id as u32).collect();
        self.tokenizer()?.decode(&ids, true).map_err(err)
    }

    /// The adapter in PEFT's format: `adapter_config.json`'s text and the safetensors bytes.
    pub fn adapter(&self) -> Result<(String, Vec<u8>)> {
        let layers = self.model.linears();
        let adapter = PeftAdapter::from_layers(self.adapter.clone(), layers).map_err(err)?;
        adapter.to_bytes().map_err(err)
    }

    /// Puts an adapter in PEFT's format, as [`Policy::adapter`] gives it, in the place of this
    /// one: a rollout member taking the learner's next version, or a run starting from a saved
    /// one. The adapter must hold a module for every projection of [`TARGETS`] and none other;
    /// its configuration (rank, alpha) becomes the policy's, and the optimiser starts again, its
    /// moments being those of the factors replaced.
    pub fn set_adapter(&mut self, config: &str, weights: &[u8]) -> Result<()> {
        let adapter = PeftAdapter::from_bytes(config, weights).map_err(err)?;
        let targets: Vec<String> = self
            .model
            .linears()
            .into_iter()
            .map(|(path, _)| path)
            .filter(|path| TARGETS.iter().any(|t| path.ends_with(t)))
            .collect();
        let held: Vec<&str> = adapter.modules().map(|(path, _)| path).collect();
        if held.len() != targets.len() || targets.iter().any(|t| !held.contains(&t.as_str())) {
            return Err(err(format!(
                "the adapter's {} modules are not the {} projections of {TARGETS:?}",
                held.len(),
                targets.len()
            )));
        }
        let layers: Vec<(String, &mut dash_mag::lora::LoraLinear)> = self
            .model
            .linears_mut()
            .into_iter()
            .filter(|(path, _)| TARGETS.iter().any(|t| path.ends_with(t)))
            .collect();
        adapter.apply(layers, &()).map_err(err)?;
        // The recorded step read the old factors' buffers.
        self.release();
        self.adapter = adapter.config;
        self.optimiser = AdamW::new((0.9, 0.999), 1e-8, 0.0);
        Ok(())
    }

    /// Gives back what the policy holds recorded, waiting until the device has let it go. CubeCL
    /// waits for the replays of a recording before it lets one go, on its own thread and some time
    /// after the drop, and such a wait spoils another unit's recording if it falls within it: so a
    /// policy that has recorded is dropped after this, and takes another adapter with it, in its
    /// unit's turn on the device.
    pub fn release(&mut self) {
        self.stepper.reset();
        let _ = dash_mag::synchronize();
    }

    /// `group` samples of one prompt, each up to `max_new` tokens or the end of the turn, drawn
    /// at temperature 1 from `seed`, the counter advanced a step at a time. The steps after the
    /// prompt's run at the policy's fixed capacity, through its stepper: recorded once and
    /// replayed where it replays, for every prompt of that many samples.
    pub fn rollouts(
        &mut self,
        prompt: &[i32],
        group: usize,
        seed: u64,
        max_new: usize,
    ) -> Result<Vec<Sampled>> {
        if prompt.len() + max_new > self.capacity {
            return Err(err(format!(
                "a prompt of {} tokens and {max_new} more pass the capacity of {}",
                prompt.len(),
                self.capacity
            )));
        }
        let rows: Vec<i32> = prompt
            .iter()
            .copied()
            .cycle()
            .take(group * prompt.len())
            .collect();
        let ids = Tensor::from_i32(&rows, &[group, prompt.len()])?;
        let (hidden, cache) = self.model.prefill(&ids)?;
        let t = prompt.len();
        let last = hidden.slice(1, t - 1..t)?.squeeze(1)?;
        let mut logits = Some(self.model.logits(&last)?);
        let mut state: Option<State> = None;
        let mut out = vec![
            Sampled {
                tokens: Vec::new(),
                logprobs: Vec::new(),
                finished: false,
            };
            group
        ];
        for step in 0..max_new {
            let options = SampleOptions {
                seed,
                offset: step as u64,
                ..SampleOptions::default()
            };
            // The logits are the state's own after a replay: drawn from where they are, then
            // let go before the next step, which writes over them.
            let drawn = match (&logits, &state) {
                (Some(l), _) => sample(l, &options)?,
                (None, Some(st)) => sample(&st[st.len() - 1], &options)?,
                (None, None) => unreachable!("the prompt's logits or a step's"),
            };
            logits = None;
            let tokens = drawn.tokens.to_i32()?;
            let logprobs = drawn.logprob.to_f32()?;
            for ((s, &token), &logprob) in out.iter_mut().zip(&tokens).zip(&logprobs) {
                if s.finished {
                    continue;
                }
                s.tokens.push(token);
                s.logprobs.push(logprob);
                s.finished = self.ends.contains(&token);
            }
            if out.iter().all(|s| s.finished) || step + 1 == max_new {
                break;
            }
            let next = match state.take() {
                None => State::new(
                    self.model
                        .step_state(&cache, &drawn.tokens, self.capacity)?,
                ),
                Some(mut st) => {
                    st.set(0, drawn.tokens);
                    st
                }
            };
            let model = &self.model;
            state = Some(self.stepper.step(next, |s| model.step_tensors(s))?);
        }
        Ok(out)
    }

    /// The batch of a prompt's samples as the learner reads it: the prompt and each sample, the
    /// shorter padded at the end, and the rows of the hidden states that predict each sampled
    /// token with the tokens they predict.
    fn batch(&self, prompt: &[i32], samples: &[&[i32]]) -> Result<(Tensor, Tensor, Tensor)> {
        let longest = samples.iter().map(|s| s.len()).max().unwrap_or(0);
        let width = prompt.len() + longest;
        let pad = self.ends[0];
        let mut rows = Vec::with_capacity(samples.len() * width);
        let (mut at, mut targets) = (Vec::new(), Vec::new());
        for (r, s) in samples.iter().enumerate() {
            rows.extend_from_slice(prompt);
            rows.extend_from_slice(s);
            rows.extend(std::iter::repeat_n(pad, longest - s.len()));
            for (k, &token) in s.iter().enumerate() {
                // Position `prompt.len() + k - 1` predicts the k-th sampled token.
                at.push((r * width + prompt.len() + k - 1) as i32);
                targets.push(token);
            }
        }
        Ok((
            Tensor::from_i32(&rows, &[samples.len(), width])?,
            Tensor::from_i32(&at, &[at.len()])?,
            Tensor::from_i32(&targets, &[targets.len()])?,
        ))
    }

    fn logprobs_of(model: &Decoder, ids: &Tensor, at: &Tensor, targets: &Tensor) -> Result<Tensor> {
        let hidden = model.forward(ids)?;
        let d = model.config().hidden as isize;
        let hidden = hidden.reshape(&[-1, d])?.take(at, 0)?;
        let options = LogprobOptions::default();
        Ok(chosen_logprob(&hidden, model.output_weight(), targets, &[], options)?.logprob)
    }

    /// Each sampled token's log-probability as the learner computes it, over the whole sequence
    /// at once, under the adapter it holds: one list a sample.
    pub fn score(&self, prompt: &[i32], samples: &[&[i32]]) -> Result<Vec<Vec<f32>>> {
        let (ids, at, targets) = self.batch(prompt, samples)?;
        let flat = Self::logprobs_of(&self.model, &ids, &at, &targets)?.to_f32()?;
        Ok(by_sample(flat, samples))
    }

    /// Each sampled token's log-probability as [`Policy::score`] gives it, under the adapter's
    /// `factors` in the place of those the policy holds, as [`Policy::factors`] gave them: a
    /// learner scoring a rollout under the version it was sampled under.
    pub fn score_under(
        &self,
        factors: &[Tensor],
        prompt: &[i32],
        samples: &[&[i32]],
    ) -> Result<Vec<Vec<f32>>> {
        let mut held = self.model.clone();
        held.set_factors(factors)?;
        let (ids, at, targets) = self.batch(prompt, samples)?;
        let flat = Self::logprobs_of(&held, &ids, &at, &targets)?.to_f32()?;
        Ok(by_sample(flat, samples))
    }

    /// The adapter's factors as they are, in the decoder's order.
    pub fn factors(&self) -> Vec<Tensor> {
        self.model.factors()
    }

    /// One step of the learner on one prompt's samples: [`Policy::gradient`], then
    /// [`Policy::apply`] at `rate`. Where `old` is [`Policy::score`]'s under the adapter the
    /// policy holds, as on one device, every ratio is 1 and nothing is clipped: the step is the
    /// plain policy gradient.
    pub fn learn(
        &mut self,
        prompt: &[i32],
        samples: &[&[i32]],
        old: &[Vec<f32>],
        advantages: &[f32],
        clip: f32,
        rate: f64,
    ) -> Result<Stepped> {
        let g = self.gradient(prompt, samples, old, advantages, clip)?;
        self.apply(&g.grads, rate, &[&g.loss, &g.clipped])?;
        Ok(Stepped {
            loss: g.loss.item()?,
            tokens: g.tokens,
            clipped: g.clipped.item()?,
        })
    }

    /// The gradient of the clipped policy gradient on one prompt's samples, under the adapter
    /// the policy holds: `-sum_t min(r_t A, clip(r_t, 1 - clip, 1 + clip) A) / tokens`, `r_t` the
    /// ratio of the token's probability now to `old`'s, `A` its sample's advantage. Its forward's
    /// log-probabilities of the sampled tokens come with it.
    pub fn gradient(
        &self,
        prompt: &[i32],
        samples: &[&[i32]],
        old: &[Vec<f32>],
        advantages: &[f32],
        clip: f32,
    ) -> Result<Gradient> {
        let (ids, at, targets) = self.batch(prompt, samples)?;
        let n = targets.size();
        if n == 0 {
            return Err(err("learn: no sampled tokens"));
        }
        let mut per_token_advantage = Vec::with_capacity(n);
        for (s, &a) in samples.iter().zip(advantages) {
            per_token_advantage.extend(std::iter::repeat_n(a, s.len()));
        }
        let old: Vec<f32> = old.iter().flatten().copied().collect();
        let advantage = Tensor::from_f32(&per_token_advantage, &[n])?;
        let old = Tensor::from_f32(&old, &[n])?;
        let mut held = self.model.clone();
        let (mut out, grads) = vjp(
            |p| {
                held.set_factors(p)?;
                let now = Self::logprobs_of(&held, &ids, &at, &targets)?;
                let ratio = now.sub(&old)?.exp()?;
                let clipped = ratio.clip(1.0 - clip as f64, 1.0 + clip as f64)?;
                let surrogate = ratio.mul(&advantage)?.minimum(&clipped.mul(&advantage)?)?;
                let loss = surrogate.sum()?.mul_scalar(-1.0 / n as f64)?;
                let outside = ratio
                    .sub(&clipped)?
                    .abs()?
                    .gt(&Tensor::scalar(0.0, DType::F32)?)?;
                Ok(vec![loss, outside.as_dtype(DType::F32)?.mean()?, now])
            },
            &self.model.factors(),
            &[Some(Tensor::scalar(1.0, DType::F32)?), None, None],
        )?;
        let now = out.pop().expect("three outputs");
        let clipped = out.pop().expect("three outputs");
        let loss = out.pop().expect("three outputs");
        Ok(Gradient {
            loss,
            clipped,
            now,
            grads,
            tokens: n,
        })
    }

    /// One AdamW step on the adapter's factors from `grads`, in their order, at `rate`; `with`
    /// computed beside it.
    pub fn apply(&mut self, grads: &[Tensor], rate: f64, with: &[&Tensor]) -> Result<()> {
        let factors = self.model.factors();
        self.optimiser.begin_step();
        let mut next = Vec::with_capacity(factors.len());
        for (i, (p, g)) in factors.iter().zip(grads).enumerate() {
            next.push(self.optimiser.update(&format!("factor.{i}"), p, g, rate)?);
        }
        // The step is computed here, not on the next read: on MLX, which computes lazily, the
        // backward pass and the update would otherwise run inside the next rollouts' first read,
        // counted in their time and holding this step's activations meanwhile.
        let mut done: Vec<&Tensor> = next.iter().collect();
        done.extend(self.optimiser.state());
        done.extend(with.iter().copied());
        dash_mag::eval(&done)?;
        self.model.set_factors(&next)?;
        // The recorded step read the old factors' buffers.
        self.stepper.reset();
        Ok(())
    }
}

/// The gradient of one prompt's samples ([`Policy::gradient`]): the loss, the share of tokens
/// whose ratio was clipped, the forward's log-probability of each sampled token in order, one
/// tensor of them all, the gradient of each factor, and the tokens.
pub struct Gradient {
    pub loss: Tensor,
    pub clipped: Tensor,
    pub now: Tensor,
    pub grads: Vec<Tensor>,
    pub tokens: usize,
}

/// The square root of the sum of every element's square, over `tensors` in f32: not finite if an
/// element is not, or if the sum is past an f32.
pub fn norm(tensors: &[Tensor]) -> Result<f32> {
    let squares: Vec<Tensor> = (tensors.iter())
        .map(|t| t.as_dtype(DType::F32)?.square()?.sum()?.expand_dims(0))
        .collect::<Result<_>>()?;
    Tensor::concat(&squares.iter().collect::<Vec<_>>(), 0)?
        .sum()?
        .sqrt()?
        .item()
}

/// `flat`, one value a sampled token, as one list a sample.
pub fn by_sample(flat: Vec<f32>, samples: &[&[i32]]) -> Vec<Vec<f32>> {
    let mut out = Vec::with_capacity(samples.len());
    let mut next = flat.into_iter();
    for s in samples {
        out.push(next.by_ref().take(s.len()).collect());
    }
    out
}

/// The advantages of a group's rewards: each less the group's mean, over its standard deviation
/// (plus `1e-6`); all 0 where every reward is the same.
pub fn advantages(rewards: &[f32]) -> Vec<f32> {
    // Tested before the mean, whose rounding would leave a difference of an ulp to amplify.
    if rewards.windows(2).all(|w| w[0] == w[1]) {
        return vec![0.0; rewards.len()];
    }
    let n = rewards.len() as f32;
    let mean = rewards.iter().sum::<f32>() / n;
    let var = rewards.iter().map(|r| (r - mean).powi(2)).sum::<f32>() / n;
    let sd = var.sqrt();
    rewards.iter().map(|r| (r - mean) / (sd + 1e-6)).collect()
}

/// Seconds since `start`.
pub fn seconds(start: Instant) -> f64 {
    start.elapsed().as_secs_f64()
}

#[cfg(test)]
mod tests {
    use dash_models::decoder::LayerType;

    use super::*;

    /// A small drawn decoder in f32 in the checkpoint's place, a tenth of its vocabulary ending a
    /// turn, so that a group's samples end at different lengths and the shorter are padded.
    fn drawn() -> Policy {
        let config = DecoderConfig {
            vocab: 128,
            hidden: 32,
            layers: 2,
            heads: 4,
            kv_heads: 2,
            head_dim: 8,
            intermediate: 64,
            rms_eps: 1e-6,
            rope_theta: 10000.0,
            max_positions: 64,
            tie_embeddings: true,
            qkv_bias: true,
            o_bias: false,
            layer_types: vec![LayerType::FullAttention; 2],
            linear: None,
            rotary_dim: 8,
            qk_norm: false,
            attention_gate: false,
            norm_from_one: false,
        };
        let model = Decoder::init(&config, &mut Rng::new(11), DType::F32).unwrap();
        let ends: Vec<i32> = (0..13).collect();
        let shape = AdapterShape {
            rank: 4,
            alpha: 8.0,
        };
        Policy::from_decoder(model, ends, shape, 5, false).unwrap()
    }

    /// Factors of the shapes of `policy`'s, drawn within `bound` of 0.
    fn draw(policy: &Policy, rng: &mut Rng, bound: f64) -> Vec<Tensor> {
        (policy.model.factors().iter())
            .map(|f| rng.uniform_tensor(&f.shape(), -bound, bound).unwrap())
            .collect()
    }

    const PROMPT: [i32; 6] = [20, 31, 42, 53, 64, 75];

    /// The learner's log-probabilities of a group's sampled tokens are the rollouts' own, within
    /// the f32 bound of the decoder's tests: the decoding step at the fixed capacity against the
    /// forward over the whole sequence, read at the rows [`Policy::batch`] gives, the adapter's
    /// factors drawn.
    #[test]
    fn the_learner_scores_the_rollouts_as_they_were_drawn() {
        let mut policy = drawn();
        assert!(policy.encode("a").is_err());
        let factors = draw(&policy, &mut Rng::new(17), 0.1);
        policy.model.set_factors(&factors).unwrap();
        let prompt = PROMPT;
        let samples = policy.rollouts(&prompt, 8, 3, 24).unwrap();
        let lengths: Vec<usize> = samples.iter().map(|s| s.tokens.len()).collect();
        assert!(lengths.iter().any(|&n| n != lengths[0]), "{lengths:?}");
        let tokens: Vec<&[i32]> = samples.iter().map(|s| s.tokens.as_slice()).collect();
        let learner = policy.score(&prompt, &tokens).unwrap();
        let (mut worst, mut size) = (0f32, 0f32);
        for (sample, scored) in samples.iter().zip(&learner) {
            assert_eq!(sample.logprobs.len(), scored.len());
            for (a, b) in sample.logprobs.iter().zip(scored) {
                assert!((a - b).is_finite(), "{a} against {b}");
                (worst, size) = (worst.max((a - b).abs()), size.max(b.abs()));
            }
        }
        eprintln!("lengths {lengths:?}: the learner's {worst:.3e} from the rollouts' of {size:.3}");
        assert!(worst <= 1e-5 * size.max(1.0), "{worst:e} of {size}");
    }

    /// A group is drawn from its seed: the same one draws it again, and another draws another.
    #[test]
    fn a_group_is_drawn_from_its_seed() {
        let mut policy = drawn();
        let mut of = |seed| policy.rollouts(&PROMPT, 4, seed, 12).unwrap();
        let three = of(3);
        assert_eq!(of(3), three);
        assert_ne!(of(4), three);
        assert_ne!(of(0), three);
        // The seed's upper half counts too: an item's seed is a hash's 64 bits.
        assert_ne!(of(3 | 1 << 32), three);
    }

    /// The loss, by a plain reading of its formula in f64 from the log-probabilities `now` and
    /// `old`; the share of tokens whose ratio is outside the clip; and the side each is on.
    fn by_hand(
        now: &[Vec<f32>],
        old: &[Vec<f32>],
        advantages: &[f32],
        clip: f64,
    ) -> (f64, f64, Vec<std::cmp::Ordering>) {
        let (mut sum, mut sides) = (0f64, Vec::new());
        for ((now, old), &a) in now.iter().zip(old).zip(advantages) {
            for (&now, &old) in now.iter().zip(old) {
                let ratio = (now as f64 - old as f64).exp();
                let clipped = ratio.clamp(1.0 - clip, 1.0 + clip);
                sum += (ratio * a as f64).min(clipped * a as f64);
                sides.push(ratio.total_cmp(&clipped));
            }
        }
        let n = sides.len() as f64;
        let outside = sides.iter().filter(|s| s.is_ne()).count();
        (-sum / n, outside as f64 / n, sides)
    }

    /// [`Policy::gradient`]'s loss and share clipped are the formula's, read by hand, and its
    /// gradient is that loss's: along six directions drawn, its central differences. `old` is of
    /// other factors, so that some tokens are clipped, and the samples are of different lengths.
    /// Once with a clip no ratio reaches, where the loss is smooth, and once with 0.2, at whose
    /// kinks it is not: a difference with a token on another side at its two ends is left out.
    #[test]
    fn the_gradient_is_the_loss_s() {
        let mut policy = drawn();
        let mut rng = Rng::new(17);
        let before = draw(&policy, &mut rng, 0.3);
        policy.model.set_factors(&before).unwrap();
        let samples = policy.rollouts(&PROMPT, 8, 3, 24).unwrap();
        let tokens: Vec<&[i32]> = samples.iter().map(|s| s.tokens.as_slice()).collect();
        assert!(
            tokens.iter().any(|t| t.len() != tokens[0].len()),
            "{tokens:?}"
        );
        let old: Vec<Vec<f32>> = samples.iter().map(|s| s.logprobs.clone()).collect();
        let factors: Vec<Tensor> = (before.iter().zip(draw(&policy, &mut rng, 0.05)))
            .map(|(a, b)| a.add(&b).unwrap())
            .collect();
        let advantage = advantages(&[1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]);
        let directions: Vec<Vec<Tensor>> = (0..6).map(|_| draw(&policy, &mut rng, 1.0)).collect();
        for clip in [1e6f32, 0.2] {
            // The loss and the sides at the factors, `far` along `direction` from them.
            let mut at = |direction: &[Tensor], far: f64| {
                let there: Vec<Tensor> = (factors.iter().zip(direction))
                    .map(|(f, d)| f.add(&d.mul_scalar(far).unwrap()).unwrap())
                    .collect();
                policy.model.set_factors(&there).unwrap();
                let now = policy.score(&PROMPT, &tokens).unwrap();
                by_hand(&now, &old, &advantage, clip as f64)
            };
            let differences: Vec<f64> = (directions.iter())
                .map(|d| {
                    let near = [1e-3, 3e-4, 1e-4, 3e-5].into_iter().find_map(|far| {
                        let (up, down) = (at(d, far), at(d, -far));
                        (up.2 == down.2).then(|| (up.0 - down.0) / (2.0 * far))
                    });
                    near.expect("two ends on the same sides of the clip")
                })
                .collect();
            let (loss, share, _) = at(&directions[0], 0.0);
            assert_eq!(share > 0.0, clip < 1.0, "{share} of the tokens clipped");
            let g = policy
                .gradient(&PROMPT, &tokens, &old, &advantage, clip)
                .unwrap();
            let (given, clipped) = (g.loss.item().unwrap(), g.clipped.item().unwrap());
            println!("clip {clip}: the loss {given} and {loss} by hand, {clipped} clipped");
            assert!((given as f64 - loss).abs() < 1e-5, "{given} for {loss}");
            assert!((clipped as f64 - share).abs() < 1e-6, "{clipped}: {share}");
            for (direction, difference) in directions.iter().zip(differences) {
                let along: f64 = (g.grads.iter().zip(direction))
                    .flat_map(|(g, d)| g.to_f32().unwrap().into_iter().zip(d.to_f32().unwrap()))
                    .map(|(g, d)| g as f64 * d as f64)
                    .sum();
                println!("  along a direction {along:.6}, by differences {difference:.6}");
                assert!(
                    (along - difference).abs() < 5e-3 * along.abs().max(1e-3),
                    "{along} for {difference}"
                );
            }
        }
    }

    /// The checkpoint's tokenizer gives transformers' ids for transformers' chat template of a
    /// turn: `prompt.json` from `tools/record_decoder.py checkpoint`, at `DASH_DECODER_FIXTURES`,
    /// the snapshot at `DASH_DECODER_SNAPSHOT`.
    #[test]
    #[ignore = "needs Qwen2.5-0.5B-Instruct's snapshot and its record"]
    fn prompts_are_transformers() {
        let var = |name: &str| std::path::PathBuf::from(std::env::var_os(name).expect(name));
        let (snapshot, record) = (var("DASH_DECODER_SNAPSHOT"), var("DASH_DECODER_FIXTURES"));
        let recorded: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(record.join("prompt.json")).unwrap())
                .unwrap();
        let text = crate::task::chatml("What is 17 times 23? Answer with the number.");
        assert_eq!(text, recorded["text"].as_str().unwrap());
        let tokenizer = tokenizers::Tokenizer::from_file(snapshot.join("tokenizer.json")).unwrap();
        let ids: Vec<u64> = tokenizer
            .encode(text, false)
            .unwrap()
            .get_ids()
            .iter()
            .map(|&i| i as u64)
            .collect();
        let want: Vec<u64> = recorded["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        assert_eq!(ids, want);
    }

    #[test]
    fn a_group_all_alike_has_no_advantage() {
        assert_eq!(advantages(&[1.0, 1.0, 1.0]), [0.0, 0.0, 0.0]);
        // Seven of 0.1 sum to 0.70000005, a mean an ulp off each.
        assert_eq!(advantages(&[0.1; 7]), [0.0; 7]);
        let a = advantages(&[1.0, 0.0]);
        assert!(
            (a[0] - 1.0).abs() < 1e-5 && (a[1] + 1.0).abs() < 1e-5,
            "{a:?}"
        );
    }
}
