//! A decoding step of a hybrid model at Qwen3.5-0.8B's shapes, through dash-mag, on random bf16
//! weights: 24 layers, three of the gated delta rule to one of attention, hidden 1024, MLP 3584,
//! vocabulary 248320 with the embedding tied to the output head. Each step embeds the last tokens,
//! runs the layers against their caches and states, and gives the logits; the next tokens are then
//! drawn on the device at temperature 1 and read back, one `i32` a row, as a generation loop does.
//!
//!   cargo run --release -p dash-mag --features cuda --example decode_bench -- direct 8
//!   cargo run --release -p dash-mag --features rocm --example decode_bench -- replay 32 1024
//!   cargo run --release -p dash-mag --features cuda --example decode_bench -- count 8
//!
//! The arguments are the way to run the step, the rows, the cache's capacity (1024 by default)
//! and the steps timed (50 by default, after 5 untimed). `direct` runs every step through
//! `step::Stepper` without replay, as calling the step; `replay` with it, so that the first step
//! records the step and the others replay it; `count` runs one step directly and counts the
//! kernels it launches by the part of the model that launched them (without fusion; with fusion
//! a kernel launches where the queue is flushed, and only the total means anything). Each process
//! runs one way, so that two ways can be timed in turn on the same card.
//!
//! `DECODE_EXTRA_MODELS`, `DECODE_BUSY`, `DECODE_HELD_MIB` and `DECODE_LORA` add what a training
//! process holds and does around its decoding ([`Around`], [`lora_rank`]).
//!
//! The model is written here, after transformers' Qwen3.5: it is the shape of the work, not any
//! application's model, and its numbers are not a model's.

use dash_mag::ops::{
    self, Activation, AttentionOptions, CausalConv1dStepOptions, GatedDeltaStepOptions,
    LowRankOptions, SampleOptions,
};
use dash_mag::rope::Rope;
use dash_mag::step::{State, StepOptions, Stepper};
use dash_mag::{DType, Result, Tensor};
use std::time::Instant;

const HIDDEN: usize = 1024;
const LAYERS: usize = 24;
/// Every fourth layer is attention; the others the gated delta rule.
const ATTENTION_EVERY: usize = 4;
const MLP: usize = 3584;
const VOCAB: usize = 248320;
const DELTA_HEADS: usize = 16;
const DELTA_DIM: usize = 128;
const CONV: usize = 4;
const QUERY_HEADS: usize = 8;
const KEY_HEADS: usize = 2;
const HEAD: usize = 256;
/// The rotated features of a head: a quarter of 256.
const ROTARY: usize = 64;
const ROPE_BASE: f32 = 10_000_000.0;
const EPS: f64 = 1e-6;

/// The part of the model that runs, for counting its kernels.
mod part {
    use std::cell::Cell;

    thread_local! {
        static PART: Cell<&'static str> = const { Cell::new("other") };
    }

    pub fn set(part: &'static str) {
        PART.with(|p| p.set(part));
    }

    #[cfg_attr(not(any(feature = "cuda", feature = "rocm")), allow(dead_code))]
    pub fn get() -> &'static str {
        PART.with(Cell::get)
    }
}

/// `n` bf16 values uniform in about `[-scale, scale)`, from `seed`, as bytes.
fn random_bf16(seed: u64, n: usize, scale: f32) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(2 * n);
    let mut z = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    for _ in 0..n {
        z ^= z << 13;
        z ^= z >> 7;
        z ^= z << 17;
        let unit = (z >> 40) as f32 / (1u64 << 24) as f32;
        let v = (2.0 * unit - 1.0) * scale;
        bytes.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
    }
    bytes
}

fn weight(seed: u64, shape: &[usize], scale: f32) -> Tensor {
    let n = shape.iter().product();
    Tensor::from_bytes(&random_bf16(seed, n, scale), shape, DType::BF16).unwrap()
}

/// The rank of the adapters every projection carries unmerged, from `DECODE_LORA`; 0, the
/// default, for none: the weights with their adapters merged, as a model is decoded alone.
fn lora_rank() -> usize {
    std::env::var("DECODE_LORA").map_or(0, |r| r.parse().expect("DECODE_LORA is a rank"))
}

/// A projection `[in, out]`, with a LoRA adapter beside it when [`lora_rank`] asks.
struct Linear {
    weight: Tensor,
    lora: Option<(Tensor, Tensor)>,
}

impl Linear {
    fn apply(&self, x: &Tensor) -> Result<Tensor> {
        let base = x.matmul(&self.weight)?;
        match &self.lora {
            None => Ok(base),
            Some((u, v)) => ops::low_rank(x, u, v, Some(&base), LowRankOptions::default()),
        }
    }
}

fn linear(seed: u64, shape: &[usize], scale: f32) -> Linear {
    let rank = lora_rank();
    let lora = (rank > 0).then(|| {
        // In f32, as LoRA's factors are kept.
        let f32 = |t: Tensor| t.as_dtype(DType::F32).unwrap();
        (
            f32(weight(seed << 32, &[shape[0], rank], scale)),
            f32(weight((seed << 32) + 1, &[rank, shape[1]], 0.01)),
        )
    });
    Linear {
        weight: weight(seed, shape, scale),
        lora,
    }
}

/// An RMSNorm inside a part of the model, counted as a norm.
fn norm_within(x: &Tensor, weight: &Tensor, within: &'static str) -> Result<Tensor> {
    part::set("norm");
    let y = x.rms_norm(Some(weight), EPS);
    part::set(within);
    y
}

fn norm(seed: u64, n: usize) -> Tensor {
    weight(seed, &[n], 0.1).add_scalar(1.0).unwrap()
}

struct DeltaLayer {
    norm: Tensor,
    qkv: Linear,
    z: Linear,
    b: Tensor,
    a: Tensor,
    conv: Tensor,
    /// `-exp(A_log)`, f32.
    decay: Tensor,
    dt_bias: Tensor,
    out_norm: Tensor,
    out: Linear,
}

struct AttentionLayer {
    norm: Tensor,
    query: Linear,
    key: Linear,
    value: Linear,
    query_norm: Tensor,
    key_norm: Tensor,
    out: Linear,
}

enum Mixer {
    Delta(Box<DeltaLayer>),
    Attention(Box<AttentionLayer>),
}

struct Layer {
    mixer: Mixer,
    mlp_norm: Tensor,
    gate: Linear,
    up: Linear,
    down: Linear,
}

struct Model {
    embed: Tensor,
    layers: Vec<Layer>,
    norm: Tensor,
    rope: Rope,
}

impl Model {
    fn new(capacity: usize) -> Self {
        let s = 1.0 / (HIDDEN as f32).sqrt();
        let mut seed = 0;
        let mut next = || {
            seed += 1;
            seed
        };
        let channels = 3 * DELTA_HEADS * DELTA_DIM;
        let layers = (0..LAYERS)
            .map(|i| {
                let mixer = if i % ATTENTION_EVERY == ATTENTION_EVERY - 1 {
                    Mixer::Attention(Box::new(AttentionLayer {
                        norm: norm(next(), HIDDEN),
                        query: linear(next(), &[HIDDEN, 2 * QUERY_HEADS * HEAD], s),
                        key: linear(next(), &[HIDDEN, KEY_HEADS * HEAD], s),
                        value: linear(next(), &[HIDDEN, KEY_HEADS * HEAD], s),
                        query_norm: norm(next(), HEAD),
                        key_norm: norm(next(), HEAD),
                        out: linear(next(), &[QUERY_HEADS * HEAD, HIDDEN], s),
                    }))
                } else {
                    Mixer::Delta(Box::new(DeltaLayer {
                        norm: norm(next(), HIDDEN),
                        qkv: linear(next(), &[HIDDEN, channels], s),
                        z: linear(next(), &[HIDDEN, DELTA_HEADS * DELTA_DIM], s),
                        b: weight(next(), &[HIDDEN, DELTA_HEADS], s),
                        a: weight(next(), &[HIDDEN, DELTA_HEADS], s),
                        conv: weight(next(), &[channels, CONV], 0.5),
                        decay: weight(next(), &[DELTA_HEADS], 1.0)
                            .as_dtype(DType::F32)
                            .unwrap()
                            .exp()
                            .unwrap()
                            .neg()
                            .unwrap(),
                        dt_bias: weight(next(), &[DELTA_HEADS], 1.0)
                            .as_dtype(DType::F32)
                            .unwrap(),
                        out_norm: norm(next(), DELTA_DIM),
                        out: linear(next(), &[DELTA_HEADS * DELTA_DIM, HIDDEN], s),
                    }))
                };
                Layer {
                    mixer,
                    mlp_norm: norm(next(), HIDDEN),
                    gate: linear(next(), &[HIDDEN, MLP], s),
                    up: linear(next(), &[HIDDEN, MLP], s),
                    down: linear(next(), &[MLP, HIDDEN], 1.0 / (MLP as f32).sqrt()),
                }
            })
            .collect();
        Self {
            embed: weight(next(), &[VOCAB, HIDDEN], 0.05),
            layers,
            norm: norm(next(), HIDDEN),
            rope: Rope::new(ROTARY, ROPE_BASE, capacity, DType::BF16).unwrap(),
        }
    }

    /// The state of `rows` rows with caches of `capacity` positions, each row `start` positions
    /// in: `[tokens, positions, then a convolution's state and a delta state for each layer of
    /// the gated delta rule, keys and values for each of attention, then the logits]`.
    fn start(&self, rows: usize, capacity: usize, start: usize) -> Vec<Tensor> {
        let tokens: Vec<i32> = (0..rows).map(|i| (1000 + 17 * i) as i32).collect();
        let mut state = vec![
            Tensor::from_i32(&tokens, &[rows]).unwrap(),
            Tensor::from_i32(&vec![start as i32; rows], &[rows]).unwrap(),
        ];
        let channels = 3 * DELTA_HEADS * DELTA_DIM;
        for layer in &self.layers {
            match layer.mixer {
                Mixer::Delta(_) => {
                    state.push(Tensor::zeros(&[rows, CONV - 1, channels], DType::F32).unwrap());
                    let shape = [rows, DELTA_HEADS, DELTA_DIM, DELTA_DIM];
                    state.push(Tensor::zeros(&shape, DType::F32).unwrap());
                }
                Mixer::Attention(_) => {
                    let shape = [rows, capacity, KEY_HEADS, HEAD];
                    state.push(Tensor::zeros(&shape, DType::BF16).unwrap());
                    state.push(Tensor::zeros(&shape, DType::BF16).unwrap());
                }
            }
        }
        state.push(Tensor::zeros(&[rows, VOCAB], DType::BF16).unwrap());
        state
    }

    /// One step: the state to the next one.
    fn step(&self, state: Vec<Tensor>) -> Result<Vec<Tensor>> {
        let mut state = state.into_iter();
        let tokens = state.next().unwrap();
        let positions = state.next().unwrap();
        let rows = tokens.shape()[0];
        let r = rows as isize;
        part::set("embedding");
        let mut x = self.embed.take(&tokens, 0)?;
        part::set("step");
        let lengths = positions
            .as_dtype(DType::F32)?
            .add_scalar(1.0)?
            .as_dtype(DType::I32)?;
        let mut next = vec![lengths.clone()];
        for layer in &self.layers {
            part::set("norm");
            let (h, mixed) = match &layer.mixer {
                Mixer::Delta(w) => {
                    let h = x.rms_norm(Some(&w.norm), EPS)?;
                    part::set("gated delta rule");
                    let conv = state.next().unwrap();
                    let delta = state.next().unwrap();
                    let silu = CausalConv1dStepOptions::default().with_activation(Activation::Silu);
                    let (qkv, conv) =
                        ops::causal_conv1d_update(&w.qkv.apply(&h)?, &w.conv, None, &conv, silu)?;
                    let parts =
                        qkv.split_at(&[DELTA_HEADS * DELTA_DIM, 2 * DELTA_HEADS * DELTA_DIM], -1)?;
                    let heads =
                        |t: &Tensor| t.reshape(&[r, DELTA_HEADS as isize, DELTA_DIM as isize]);
                    let beta = h.matmul(&w.b)?.as_dtype(DType::F32)?.sigmoid()?;
                    let g = h
                        .matmul(&w.a)?
                        .as_dtype(DType::F32)?
                        .add(&w.dt_bias)?
                        .softplus()?
                        .mul(&w.decay)?;
                    let options = GatedDeltaStepOptions::default().with_qk_l2norm(true);
                    let (o, delta) = ops::gated_delta_step(
                        &heads(&parts[0])?,
                        &heads(&parts[1])?,
                        &heads(&parts[2])?,
                        &g,
                        &beta,
                        &delta,
                        None,
                        options,
                    )?;
                    // The gated norm: per head, then by the gate's SiLU, in f32.
                    let z = heads(&w.z.apply(&h)?)?.as_dtype(DType::F32)?;
                    let o = norm_within(&o.as_dtype(DType::F32)?, &w.out_norm, "gated delta rule")?
                        .mul(&z.silu()?)?
                        .as_dtype(DType::BF16)?;
                    let o = o.reshape(&[r, (DELTA_HEADS * DELTA_DIM) as isize])?;
                    next.push(conv);
                    next.push(delta);
                    (h, w.out.apply(&o)?)
                }
                Mixer::Attention(w) => {
                    let h = x.rms_norm(Some(&w.norm), EPS)?;
                    part::set("attention");
                    let keys = state.next().unwrap();
                    let values = state.next().unwrap();
                    let (q, kv, d) = (QUERY_HEADS as isize, KEY_HEADS as isize, HEAD as isize);
                    let both = w.query.apply(&h)?.reshape(&[r, q, 2 * d])?;
                    let both = both.split_at(&[HEAD], -1)?;
                    let query = norm_within(&both[0], &w.query_norm, "attention")?;
                    let query = self.rope.apply_at(&query, &positions)?;
                    let key = w.key.apply(&h)?.reshape(&[r, kv, d])?;
                    let key = norm_within(&key, &w.key_norm, "attention")?;
                    let key = self
                        .rope
                        .apply_at(&key, &positions)?
                        .reshape(&[r, 1, kv, d])?;
                    let value = w.value.apply(&h)?.reshape(&[r, 1, kv, d])?;
                    let at = positions
                        .reshape(&[r, 1, 1, 1])?
                        .broadcast_to(&[rows, 1, KEY_HEADS, HEAD])?;
                    let keys = keys.put_along_axis_owned(&at, &key, 1)?;
                    let values = values.put_along_axis_owned(&at, &value, 1)?;
                    let o = ops::attention_decode(
                        &query,
                        &keys,
                        &values,
                        Some(&lengths),
                        AttentionOptions::default(),
                    )?;
                    let o = o.mul(&both[1].sigmoid()?)?.reshape(&[r, q * d])?;
                    next.push(keys);
                    next.push(values);
                    (h, w.out.apply(&o)?)
                }
            };
            drop(h);
            part::set("residual");
            x = x.add(&mixed)?;
            part::set("norm");
            let h = x.rms_norm(Some(&layer.mlp_norm), EPS)?;
            part::set("mlp");
            let mlp = layer.gate.apply(&h)?.silu()?.mul(&layer.up.apply(&h)?)?;
            let mlp = layer.down.apply(&mlp)?;
            part::set("residual");
            x = x.add(&mlp)?;
        }
        part::set("norm");
        let h = x.rms_norm(Some(&self.norm), EPS)?;
        part::set("output head");
        let logits = h.matmul(&self.embed.t()?)?;
        part::set("other");
        // The tokens' place holds what the caller draws from the logits.
        next.insert(0, tokens);
        next.push(logits);
        Ok(next)
    }
}

/// Draws the next tokens from the step's logits, on the device, and reads them back.
/// The next tokens, drawn from `logits` and read back to the host, as a caller that stops rows at
/// their end does.
fn draw(logits: &Tensor, step: u64) -> Tensor {
    part::set("sampling");
    let options = SampleOptions {
        seed: 7,
        offset: step,
        ..SampleOptions::default()
    };
    let drawn = ops::sample(logits, &options).unwrap();
    part::set("other");
    drawn.tokens.to_i32().unwrap();
    drawn.tokens
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
mod count {
    use cubecl_runtime::logging::{LaunchObservation, LaunchObserver};
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex};

    #[derive(Default)]
    pub struct Count(pub Mutex<BTreeMap<(&'static str, &'static str), usize>>);

    impl LaunchObserver for Count {
        fn launched(&self, kernel: &'static str) {
            *self
                .0
                .lock()
                .unwrap()
                .entry((super::part::get(), kernel))
                .or_default() += 1;
        }
    }

    /// The kernels `run` launches, by part and kernel.
    pub fn launches(run: impl FnOnce()) -> BTreeMap<(&'static str, &'static str), usize> {
        let count = Arc::new(Count::default());
        let watching = LaunchObservation::new(count.clone());
        run();
        drop(watching);
        count.0.lock().unwrap().clone()
    }
}

/// What else the process holds and does while it decodes, as a training process would, from the
/// environment: `DECODE_EXTRA_MODELS` more copies of the weights, resident and unused;
/// `DECODE_BUSY` threads spinning on the host; `DECODE_HELD_MIB`, about that many MiB in tensors
/// of many sizes, half of them dropped again, so that the device's pools hold scattered free
/// space. With `DECODE_LORA`, above, the projections carry unmerged adapters.
struct Around {
    _models: Vec<Model>,
    _held: Vec<Tensor>,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    busy: Vec<std::thread::JoinHandle<()>>,
}

impl Around {
    fn from_env(capacity: usize) -> Self {
        let count =
            |name: &str| std::env::var(name).map_or(0, |v| v.parse::<usize>().expect("a count"));
        let models = (0..count("DECODE_EXTRA_MODELS"))
            .map(|_| Model::new(capacity))
            .collect();
        let mut held = Vec::new();
        let mut left = count("DECODE_HELD_MIB") << 20;
        let mut z = 0x2545_f491_4f6c_dd1du64;
        while left > 0 {
            z ^= z << 13;
            z ^= z >> 7;
            z ^= z << 17;
            // Between 4 KiB and 64 MiB, in bf16.
            let bytes = (4096 << (z % 15)).min(left);
            left -= bytes;
            // From host bytes, so that each has a buffer of its size: MLX makes zeros a broadcast
            // scalar.
            held.push(Tensor::from_bytes(&vec![0; bytes], &[bytes / 2], DType::BF16).unwrap());
        }
        // Made before half are freed, on MLX too, whose arrays are lazy.
        dash_mag::eval(&held.iter().collect::<Vec<_>>()).unwrap();
        let mut kept = 0;
        held.retain(|_| {
            kept += 1;
            kept % 2 == 0
        });
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let busy = (0..count("DECODE_BUSY"))
            .map(|_| {
                let stop = stop.clone();
                std::thread::spawn(move || {
                    let mut x = 1u64;
                    while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                        x = std::hint::black_box(
                            x.wrapping_mul(6364136223846793005).wrapping_add(1),
                        );
                    }
                })
            })
            .collect();
        println!(
            "around: {} more models, {} MiB held, {} busy threads, LoRA rank {}",
            count("DECODE_EXTRA_MODELS"),
            held.iter().map(|t| t.size() * 2).sum::<usize>() >> 20,
            count("DECODE_BUSY"),
            lora_rank()
        );
        Self {
            _models: models,
            _held: held,
            stop,
            busy,
        }
    }
}

impl Drop for Around {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        for thread in self.busy.drain(..) {
            thread.join().unwrap();
        }
    }
}

fn median(times: &mut [f64]) -> f64 {
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let way = args.first().map_or("direct", String::as_str);
    let number = |i: usize, default: usize| {
        args.get(i).map_or(default, |a| {
            a.parse().expect("rows, capacity and steps are counts")
        })
    };
    let (rows, capacity, steps) = (number(1, 8), number(2, 1024), number(3, 50));
    let warmup = 5;
    // Rows start 100 positions in, as after a prompt; the cache is never full.
    let start = 100;
    assert!(start + warmup + steps < capacity, "the cache would fill");
    println!(
        "{}: {way}, {rows} rows, a cache of {capacity}, fusion {}",
        dash_mag::describe(),
        if cfg!(feature = "fusion") {
            "on"
        } else {
            "off"
        }
    );
    let built = Instant::now();
    let model = Model::new(capacity);
    let _around = Around::from_env(capacity);
    #[cfg_attr(not(any(feature = "cuda", feature = "rocm")), allow(unused_mut))]
    let mut state = model.start(rows, capacity, start);
    dash_mag::eval(&state.iter().collect::<Vec<_>>()).unwrap();
    println!(
        "weights and state made in {:.1} s",
        built.elapsed().as_secs_f64()
    );

    if way == "count" {
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        {
            // Once untimed and uncounted: compilation and autotune launch kernels of their own.
            state = model.step(state).unwrap();
            state[0] = draw(state.last().unwrap(), 0);
            let launches = count::launches(|| {
                state = model.step(std::mem::take(&mut state)).unwrap();
                state[0] = draw(state.last().unwrap(), 1);
            });
            let mut parts = std::collections::BTreeMap::<&str, usize>::new();
            for ((part, _), n) in &launches {
                *parts.entry(part).or_default() += n;
            }
            let total: usize = parts.values().sum();
            println!("{total} kernels a step");
            for (part, n) in &parts {
                println!("  {part}: {n}");
            }
            println!("by kernel:");
            for ((part, kernel), n) in &launches {
                println!("  {part} | {n} | {kernel}");
            }
        }
        #[cfg(not(any(feature = "cuda", feature = "rocm")))]
        println!("count: kernels are counted on CUDA and ROCm");
        return;
    }

    let replay = match way {
        "direct" => false,
        "replay" => true,
        other => panic!("{other}: direct, replay or count"),
    };
    let mut stepper = Stepper::new(StepOptions::default().with_replay(replay));
    println!("replays: {}", stepper.replays());
    let mut times = Vec::with_capacity(steps);
    let mut first = 0.0;
    let mut state = State::new(state);
    for i in 0..warmup + steps {
        let at = Instant::now();
        state = stepper.step(state, |s| model.step(s)).unwrap();
        let tokens = draw(&state[state.len() - 1], i as u64);
        state.set(0, tokens);
        let ms = at.elapsed().as_secs_f64() * 1e3;
        if i == 0 {
            first = ms;
        }
        if i >= warmup {
            times.push(ms);
        }
    }
    let low = times.iter().copied().fold(f64::INFINITY, f64::min);
    let high = times.iter().copied().fold(0.0, f64::max);
    println!(
        "{:.2} ms a step (median of {steps}; {low:.2} to {high:.2}); the first step {first:.0} ms",
        median(&mut times)
    );
    if let Some(memory) = dash_mag::memory() {
        println!(
            "device memory: {:.2} GiB in use",
            memory.active as f64 / (1u64 << 30) as f64
        );
    }
}
