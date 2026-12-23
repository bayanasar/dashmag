//! The decoder family against transformers 5.15 (torch 2.13, CPU, one thread, eager attention):
//! three small models drawn by `tools/record_decoder.py tiny`, one Qwen2-shaped (a bias on q, k
//! and v, the embeddings tied), one Llama-shaped (`attention_bias`, its own output layer) and one
//! Qwen3.5-shaped (the hybrid: linear attention in three layers of four, gated attention with
//! norms on the queries and keys in the fourth), in `tests/fixtures/decoder`. Each gives
//! transformers' logits in f32 and in bf16, and its greedy tokens through the cache; the cache
//! gives the hidden states of the forward over the whole sequence.
//!
//! The published checkpoints' tests are ignored by default: they need transformers snapshots, of
//! Qwen2.5-0.5B-Instruct at `DASH_DECODER_SNAPSHOT` and of Qwen3.5-0.8B at
//! `DASH_HYBRID_SNAPSHOT`, and their records from `tools/record_decoder.py checkpoint` at
//! `DASH_DECODER_FIXTURES` (default `decoder/` in `DASH_FIXTURES`, itself by default the
//! repository's `fixtures/`):
//!   cargo test --release -p dash-models --test decoder -- --include-ignored
//!
//! The model runs on the device the build has: Flex, or with `--features dash-mag/cuda` (and
//! `CUBECL_CUDA_TF32=0`) or `dash-mag/rocm` that card, or MLX on macOS.
//!
//! The bounds, from the figures of Flex and the RTX 5070 Ti. The small models' logits are within
//! 1e-5 of their size in f32 (measured 9e-8 and 6e-8 of 0.55) and 3e-2 in bf16 (one bf16 step of
//! their size, 2e-3). The checkpoint's last logits are within 2e-4 of transformers' in f32
//! (1.09e-4 and 1.08e-4 of 23.8). In bf16 two roundings of one sum differ, so neither side is the
//! answer; each is measured from transformers' f32, and this one is held to at most twice the
//! distance of transformers' own bf16 (an rms of 0.153 on Flex and 0.118 on CUDA, against its
//! 0.096). Greedy decoding through the cache gives transformers' tokens to the end of the turn in
//! both dtypes.
//!
//! The hybrid's small model is held to 1e-5 of its logits' size in f32 too (measured 1.3e-6 of
//! 1.01 on Flex and on CUDA), and its steps to the whole forward as much (at most 4.8e-6 of 4.3).
//! Its layers add as much as the embedding, so in bf16 it is held as the checkpoints are, by its
//! distance from transformers' f32, to 1.5 times that of transformers' own bf16 (an rms of 4.4e-3
//! on both, against 4.5e-3). Qwen3.5-0.8B is held at the 32 tokens greedy after a prompt longer
//! than a chunk of the gated delta rule, each run fed transformers' f32 tokens. In f32 the logits
//! of the whole forward and of the steps are within 1e-5 of their size of transformers' steps and
//! of each other (measured 3.5e-5, 3.3e-5 and 3.4e-5 of 30.7 on Flex; 6.9e-5, 7.0e-5 and 5.7e-5 on
//! CUDA). In bf16 both are at an rms of 3.1e-2 to 3.3e-2 from transformers' f32 on both devices,
//! against 3.3e-2 for its own bf16 (the bound twice that), and 3.7e-2 and 3.5e-2 from each other.
//! The 32 greedy tokens are transformers' in both dtypes.
//!
//! Held to the same bounds, set before they ran, every test of the Llama and the Qwen2 shape passes
//! on ROCm on a Radeon 890M (gfx1150) and on MLX on an Apple M5, the tests added after review
//! included. The small models' f32 logits are within 7.5e-8 and 1.0e-7 of 0.55. The checkpoint's
//! last logits are within 8.6e-5 and 3.7e-5 of transformers' in f32, and in bf16 at an rms of 0.099
//! and 0.084 from transformers' f32 (its own bf16: 0.096). The hybrid has run on neither.

use std::path::{Path, PathBuf};

use dash_mag::lora::{DEFAULT_ADAPTER, PeftAdapter, set_adapter};
use dash_mag::ops::{LogprobOptions, SampleOptions, chosen_logprob, sample_each};
use dash_mag::random::Rng;
use dash_mag::step::{State, StepOptions, Stepper};
use dash_mag::{DType, Tensor, vjp};
use dash_models::decoder::{Cache, Decoder, DecoderConfig, LayerType, LinearAttentionConfig};
use dash_models::memory::{Run, Weights, need};

/// The device, one test at a time: a step being recorded for replay (CUDA's global capture
/// mode) fails if another thread uses the device meanwhile.
fn device() -> std::sync::MutexGuard<'static, ()> {
    static DEVICE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    DEVICE.lock().unwrap_or_else(|e| e.into_inner())
}

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/decoder")
}

fn f32s(path: &Path) -> Vec<f32> {
    std::fs::read(path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

/// The small models recorded, by their directories.
const KINDS: [&str; 3] = ["qwen2", "llama", "qwen3_5"];

struct Tiny {
    config: DecoderConfig,
    weights: Vec<u8>,
    ids: Vec<Vec<i32>>,
    greedy: Vec<Vec<i32>>,
    logits: Vec<f32>,
    logits_bf16: Vec<f32>,
}

fn tiny(kind: &str) -> Tiny {
    let dir = fixtures().join(kind);
    let config = DecoderConfig::from_transformers(
        &std::fs::read_to_string(dir.join("config.json")).unwrap(),
    )
    .unwrap();
    let greedy: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("greedy.json")).unwrap()).unwrap();
    let rows = |v: &serde_json::Value| -> Vec<Vec<i32>> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|r| {
                r.as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_i64().unwrap() as i32)
                    .collect()
            })
            .collect()
    };
    Tiny {
        config,
        weights: std::fs::read(dir.join("model.safetensors")).unwrap(),
        ids: rows(&greedy["ids"]),
        greedy: rows(&greedy["greedy"]),
        logits: f32s(&dir.join("logits.f32")),
        logits_bf16: f32s(&dir.join("logits.bf16.f32")),
    }
}

fn ids(rows: &[Vec<i32>]) -> Tensor {
    let flat: Vec<i32> = rows.iter().flatten().copied().collect();
    Tensor::from_i32(&flat, &[rows.len(), rows[0].len()]).unwrap()
}

/// The root of the mean squared difference.
fn rms(a: &[f32], b: &[f32]) -> f64 {
    let sum: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    (sum / a.len() as f64).sqrt()
}

/// The largest difference, and the largest magnitude of the reference. Every difference must be
/// finite: `f32::max` passes over a NaN, so a NaN out would otherwise read as no difference.
fn gap(got: &[f32], want: &[f32]) -> (f32, f32) {
    assert_eq!(got.len(), want.len());
    let nonfinite = got.iter().zip(want).position(|(a, b)| !(a - b).is_finite());
    assert_eq!(nonfinite, None, "a difference that is not finite");
    let diff = got
        .iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    (diff, want.iter().map(|x| x.abs()).fold(0f32, f32::max))
}

#[test]
fn configurations_read_as_transformers_writes_them() {
    let _device = device();
    let q = tiny("qwen2").config;
    assert!(q.qkv_bias && !q.o_bias && q.tie_embeddings, "{q:?}");
    assert_eq!(
        (q.heads, q.kv_heads, q.head_dim, q.rope_theta),
        (4, 2, 8, 10000.0)
    );
    let l = tiny("llama").config;
    assert!(l.qkv_bias && l.o_bias && !l.tie_embeddings, "{l:?}");
    // transformers 4's form, as Qwen2.5-0.5B-Instruct's checkpoint has it.
    let published = r#"{"model_type": "qwen2", "hidden_act": "silu", "hidden_size": 896,
        "intermediate_size": 4864, "max_position_embeddings": 32768, "num_attention_heads": 14,
        "num_hidden_layers": 24, "num_key_value_heads": 2, "rms_norm_eps": 1e-06,
        "rope_theta": 1000000.0, "sliding_window": 32768, "tie_word_embeddings": true,
        "use_sliding_window": false, "vocab_size": 151936}"#;
    let p = DecoderConfig::from_transformers(published).unwrap();
    assert_eq!((p.head_dim, p.kv_heads, p.rope_theta), (64, 2, 1e6));
    for (from, to) in [
        (r#""hidden_size": 896"#, r#""hidden_size": 900"#),
        (r#""num_hidden_layers": 24"#, r#""num_hidden_layers": 0"#),
        (r#""qwen2""#, r#""gemma""#),
        (r#""silu""#, r#""gelu""#),
        (
            r#""use_sliding_window": false"#,
            r#""use_sliding_window": true"#,
        ),
        (
            r#""rope_theta": 1000000.0"#,
            r#""rope_scaling": {"type": "linear", "factor": 2}"#,
        ),
        (
            r#""rope_theta": 1000000.0"#,
            r#""rope_parameters": {"rope_type": "yarn", "rope_theta": 1000000.0, "factor": 4.0}"#,
        ),
        (
            r#""use_sliding_window": false"#,
            r#""use_sliding_window": false, "mlp_bias": true"#,
        ),
        // A head of odd width, its count stated: the configuration's own check refuses it.
        (
            r#""num_key_value_heads": 2"#,
            r#""num_key_value_heads": 2, "head_dim": 63"#,
        ),
    ] {
        let changed = published.replace(from, to);
        assert_ne!(changed, published, "{from} is in the text");
        assert!(DecoderConfig::from_transformers(&changed).is_err(), "{to}");
    }
    // transformers 5's form of the same rotation reads, as does `mlp_bias` false.
    let five = published.replace(
        r#""rope_theta": 1000000.0"#,
        r#""rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0}, "mlp_bias": false"#,
    );
    let p = DecoderConfig::from_transformers(&five).unwrap();
    assert_eq!(p.rope_theta, 1e6);
    // transformers' Qwen2 does not read `attention_bias`: q, k and v have a bias and o none.
    let biased = published.replace(
        r#""use_sliding_window": false"#,
        r#""use_sliding_window": false, "attention_bias": true"#,
    );
    let p = DecoderConfig::from_transformers(&biased).unwrap();
    assert!(p.qkv_bias && !p.o_bias, "{p:?}");
}

#[test]
fn a_hybrid_configuration_reads_as_published() {
    let _device = device();
    let c = tiny("qwen3_5").config;
    use LayerType::{FullAttention, LinearAttention};
    let kinds = [
        LinearAttention,
        LinearAttention,
        LinearAttention,
        FullAttention,
    ];
    assert_eq!(c.layer_types, kinds);
    assert_eq!((c.head_dim, c.rotary_dim), (16, 4));
    assert!(c.qk_norm && c.attention_gate && c.norm_from_one && !c.tie_embeddings);
    // As the 4B's file has it: the text part nested, a vision part beside it.
    let published = r#"{"model_type": "qwen3_5", "tie_word_embeddings": true,
        "vision_config": {"model_type": "qwen3_5", "depth": 24}, "text_config": {
        "model_type": "qwen3_5_text", "attention_bias": false, "attn_output_gate": true,
        "full_attention_interval": 4, "head_dim": 256, "hidden_act": "silu", "hidden_size": 2560,
        "intermediate_size": 9216, "layer_types": ["linear_attention", "linear_attention",
        "linear_attention", "full_attention"], "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128, "linear_num_key_heads": 16, "linear_num_value_heads": 32,
        "linear_value_head_dim": 128, "max_position_embeddings": 262144,
        "num_attention_heads": 16, "num_hidden_layers": 4, "num_key_value_heads": 4,
        "rms_norm_eps": 1e-06, "rope_parameters": {"mrope_interleaved": true,
        "mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25, "rope_theta": 10000000,
        "rope_type": "default"}, "vocab_size": 248320}}"#;
    let c = DecoderConfig::from_transformers(published).unwrap();
    let linear = LinearAttentionConfig {
        key_heads: 16,
        value_heads: 32,
        key_dim: 128,
        value_dim: 128,
        conv_kernel: 4,
    };
    assert_eq!(c.linear, Some(linear));
    assert_eq!((c.hidden, c.heads, c.kv_heads), (2560, 16, 4));
    assert_eq!((c.head_dim, c.rotary_dim, c.rope_theta), (256, 64, 1e7));
    assert!(c.tie_embeddings, "said outside the text part alone");
    assert!(!c.qkv_bias && !c.o_bias);
    let list = r#""layer_types": ["linear_attention", "linear_attention",
        "linear_attention", "full_attention"], "#;
    let filled = published.replace(list, "");
    assert_ne!(filled, published);
    let filled = DecoderConfig::from_transformers(&filled).unwrap();
    assert_eq!(filled, c, "layer_types from the interval");
    for (from, to) in [
        (r#""text_config""#, r#""other_config""#),
        (r#""full_attention"]"#, r#""sliding_attention"]"#),
        (r#""num_hidden_layers": 4"#, r#""num_hidden_layers": 5"#),
        (
            r#""attn_output_gate": true"#,
            r#""attn_output_gate": false"#,
        ),
        (
            r#""attn_output_gate": true"#,
            r#""output_gate_type": "tanh""#,
        ),
        (
            r#""linear_num_key_heads": 16"#,
            r#""linear_num_key_heads": 24"#,
        ),
        (
            r#""linear_conv_kernel_dim": 4"#,
            r#""linear_conv_kernel_dim": 1"#,
        ),
        (
            r#""partial_rotary_factor": 0.25"#,
            r#""partial_rotary_factor": 1.5"#,
        ),
    ] {
        let changed = published.replace(from, to);
        assert_ne!(changed, published, "{from} is in the text");
        assert!(DecoderConfig::from_transformers(&changed).is_err(), "{to}");
    }
}

/// `file`'s tensors under the names `rename` gives them, with `more` beside them.
fn renamed(file: &[u8], rename: impl Fn(&str) -> String, more: &[&str]) -> Vec<u8> {
    use safetensors::tensor::{Dtype, TensorView, serialize};
    let file = safetensors::SafeTensors::deserialize(file).unwrap();
    let kept = file.tensors().into_iter().map(|(n, v)| (rename(&n), v));
    let one = 1f32.to_le_bytes();
    let more = more.iter().map(|n| {
        let view = TensorView::new(Dtype::F32, vec![1], &one).unwrap();
        (n.to_string(), view)
    });
    serialize(kept.chain(more).collect::<Vec<_>>(), None).unwrap()
}

#[test]
fn a_model_that_also_sees_images_is_read_for_its_text() {
    let _device = device();
    let t = tiny("qwen3_5");
    // The published names: the text part's inside the whole model's, the output layer's outside.
    let nested = |n: &str| match n.strip_prefix("model.") {
        Some(rest) => format!("model.language_model.{rest}"),
        None => n.to_string(),
    };
    let left = ["model.visual.blocks.0.norm1.weight", "mtp.norm.weight"];
    let whole = renamed(&t.weights, nested, &left);
    let model = Decoder::from_safetensors(&t.config, &whole, DType::F32).unwrap();
    let plain = Decoder::from_safetensors(&t.config, &t.weights, DType::F32).unwrap();
    let run = |m: &Decoder| m.forward(&ids(&t.ids)).unwrap().to_f32().unwrap();
    assert_eq!(run(&model), run(&plain));
    assert_eq!(
        model.linears()[0].0,
        "model.layers.0.linear_attn.in_proj_qkv"
    );
    // Anything else that names no parameter is refused still.
    for other in [
        "model.audio.norm.weight",
        "model.language_model.extra.weight",
    ] {
        let more = renamed(&t.weights, nested, &[left[0], other]);
        let why = Decoder::from_safetensors(&t.config, &more, DType::F32).unwrap_err();
        assert!(
            why.0.contains(other) && !why.0.contains("visual"),
            "{why:?}"
        );
    }
}

#[test]
fn logits_are_transformers_in_f32_and_bf16() {
    let _device = device();
    for kind in KINDS {
        let t = tiny(kind);
        let model = Decoder::from_safetensors(&t.config, &t.weights, DType::F32).unwrap();
        let hidden = model.forward(&ids(&t.ids)).unwrap();
        let got = model.logits(&hidden).unwrap().to_f32().unwrap();
        let (diff, scale) = gap(&got, &t.logits);
        eprintln!("{kind} f32: {diff:.3e} of {scale:.3}");
        assert!(
            diff <= 1e-5 * scale.max(1.0),
            "{kind} f32: {diff:e} of {scale}"
        );

        let model = Decoder::from_safetensors(&t.config, &t.weights, DType::BF16).unwrap();
        let hidden = model.forward(&ids(&t.ids)).unwrap();
        let got = model.logits(&hidden).unwrap().to_f32().unwrap();
        let (diff, scale) = gap(&got, &t.logits_bf16);
        let (here, there) = (rms(&got, &t.logits), rms(&t.logits_bf16, &t.logits));
        eprintln!(
            "{kind} bf16: {diff:.3e} of {scale:.3}; from transformers' f32, rms {here:.3e} here, \
             {there:.3e} in its bf16"
        );
        match kind {
            // Its layers add as much as the embedding, so that bf16's roundings go further.
            "qwen3_5" => assert!(here <= 1.5 * there, "{here:e} against {there:e}"),
            _ => assert!(diff <= 3e-2 * scale.max(1.0), "{kind}: {diff:e} of {scale}"),
        }
    }
}

/// Greedy from the prompt through the cache, one token a step.
fn greedy(model: &Decoder, prompt: &[Vec<i32>], n: usize) -> Vec<Vec<i32>> {
    let (hidden, mut cache) = model.prefill(&ids(prompt)).unwrap();
    let t = prompt[0].len() as isize;
    let mut last = hidden
        .slice(1, (t - 1) as usize..t as usize)
        .unwrap()
        .squeeze(1)
        .unwrap();
    let mut out = vec![Vec::new(); prompt.len()];
    for _ in 0..n {
        let next = model.logits(&last).unwrap().argmax(-1, false).unwrap();
        let next = next.as_dtype(DType::I32).unwrap();
        for (row, id) in out.iter_mut().zip(next.to_i32().unwrap()) {
            row.push(id);
        }
        last = model.step(&next, &mut cache).unwrap();
    }
    out
}

#[test]
fn greedy_through_the_cache_is_transformers() {
    let _device = device();
    for kind in KINDS {
        let t = tiny(kind);
        let model = Decoder::from_safetensors(&t.config, &t.weights, DType::F32).unwrap();
        assert_eq!(
            greedy(&model, &t.ids, t.greedy[0].len()),
            t.greedy,
            "{kind}"
        );
    }
}

/// The hidden states of `rows` through the cache, the first `split` positions prefilled and one
/// at a time after, against those of the whole forward.
fn cache_against_forward(model: &Decoder, rows: &[Vec<i32>], split: usize) -> (f32, f32) {
    let (b, len, d) = (rows.len(), rows[0].len(), model.config().hidden);
    let rows = ids(rows);
    let whole = model.forward(&rows).unwrap().to_f32().unwrap();
    let (first, mut cache) = model.prefill(&rows.slice(1, 0..split).unwrap()).unwrap();
    let mut got = vec![Vec::new(); b];
    for (r, row) in first.to_f32().unwrap().chunks(split * d).enumerate() {
        got[r].extend_from_slice(row);
    }
    for p in split..len {
        let token = rows.slice(1, p..p + 1).unwrap().reshape(&[-1]).unwrap();
        let h = model.step(&token, &mut cache).unwrap().to_f32().unwrap();
        for (r, row) in h.chunks(d).enumerate() {
            got[r].extend_from_slice(row);
        }
    }
    assert_eq!(cache.len(), len);
    let got: Vec<f32> = got.into_iter().flatten().collect();
    gap(&got, &whole)
}

#[test]
fn the_cache_gives_the_whole_forward() {
    let _device = device();
    let t = tiny("qwen2");
    let drawn = Decoder::init(&t.config, &mut Rng::new(7), DType::F32).unwrap();
    for (name, model) in [("drawn", drawn), ("with the adapter", with_adapter(&t))] {
        let (diff, scale) = cache_against_forward(&model, &t.ids, 3);
        assert!(diff <= 1e-5 * scale.max(1.0), "{name}: {diff:e} of {scale}");
    }
    // The hybrid, from a prompt shorter than the convolution's kernel, within a chunk of the gated
    // delta rule, and past one; and in bf16, whose steps round where the whole forward does not.
    let t = tiny("qwen3_5");
    let model = Decoder::from_safetensors(&t.config, &t.weights, DType::F32).unwrap();
    for split in [1, 40, 66] {
        let (diff, scale) = cache_against_forward(&model, &t.ids, split);
        eprintln!("the hybrid from {split}: {diff:.3e} of {scale:.3}");
        assert!(
            diff <= 1e-5 * scale.max(1.0),
            "{split}: {diff:e} of {scale}"
        );
    }
    let model = Decoder::from_safetensors(&t.config, &t.weights, DType::BF16).unwrap();
    let (diff, scale) = cache_against_forward(&model, &t.ids, 40);
    eprintln!("the hybrid in bf16: {diff:.3e} of {scale:.3}");
    assert!(diff <= 3e-2 * scale.max(1.0), "bf16: {diff:e} of {scale}");
}

/// Greedy from the prompt through [`Decoder::step_tensors`] at `capacity`, with `stepper`, and
/// beside it through the cache: the tokens, and the largest difference of a step's logits from
/// those of the cache's step of the same tokens, with the largest magnitude of the latter.
fn greedy_fixed(
    model: &Decoder,
    prompt: &[Vec<i32>],
    n: usize,
    capacity: usize,
    stepper: &mut Stepper,
) -> (Vec<Vec<i32>>, f32, f32) {
    let (hidden, mut cache) = model.prefill(&ids(prompt)).unwrap();
    let t = prompt[0].len();
    let last = hidden.slice(1, t - 1..t).unwrap().squeeze(1).unwrap();
    let argmax = |logits: &Tensor| {
        logits
            .argmax(-1, false)
            .unwrap()
            .as_dtype(DType::I32)
            .unwrap()
    };
    let mut next = argmax(&model.logits(&last).unwrap());
    let mut out = vec![Vec::new(); prompt.len()];
    let mut state = State::new(model.step_state(&cache, &next, capacity).unwrap());
    let (mut worst, mut scale) = (0f32, 0f32);
    for _ in 0..n {
        for (row, id) in out.iter_mut().zip(next.to_i32().unwrap()) {
            row.push(id);
        }
        state = stepper.step(state, |s| model.step_tensors(s)).unwrap();
        let logits = &state[state.len() - 1];
        let want = model
            .logits(&model.step(&next, &mut cache).unwrap())
            .unwrap()
            .to_f32()
            .unwrap();
        let (diff, size) = gap(&logits.to_f32().unwrap(), &want);
        (worst, scale) = (worst.max(diff), scale.max(size));
        next = argmax(logits);
        state.set(0, next.clone());
    }
    (out, worst, scale)
}

#[test]
fn a_fixed_capacity_step_decodes_as_the_cache_does() {
    let _device = device();
    for kind in KINDS {
        let t = tiny(kind);
        let model = Decoder::from_safetensors(&t.config, &t.weights, DType::F32).unwrap();
        let n = t.greedy[0].len();
        let capacity = t.ids[0].len() + 25;
        for replay in [false, true] {
            let mut stepper = Stepper::new(StepOptions::default().with_replay(replay));
            let (got, diff, scale) = greedy_fixed(&model, &t.ids, n, capacity, &mut stepper);
            assert_eq!(got, t.greedy, "{kind}, replay {replay}");
            // The tokens of a small drawn model survive a wrong attention; its logits do not.
            eprintln!("{kind}, replay {replay}: the step's logits {diff:.3e} of {scale:.3}");
            assert!(
                diff <= 1e-5 * scale.max(1.0),
                "{kind}, replay {replay}: {diff:e} of {scale}"
            );
        }
    }
    let t = tiny("qwen2");
    let model = Decoder::from_safetensors(&t.config, &t.weights, DType::F32).unwrap();
    let (_, cache) = model.prefill(&ids(&t.ids)).unwrap();
    let tokens = Tensor::from_i32(&[1, 2], &[2]).unwrap();
    assert!(model.step_state(&cache, &tokens, t.ids[0].len()).is_err());
    assert!(
        model
            .step_state(&cache, &tokens, t.config.max_positions + 1)
            .is_err()
    );
}

#[test]
fn a_sequence_longer_than_the_rotation_is_refused() {
    let _device = device();
    let t = tiny("qwen2");
    let len = t.ids[0].len();
    let mut config = t.config.clone();
    config.max_positions = len;
    let model = Decoder::from_safetensors(&config, &t.weights, DType::F32).unwrap();
    let mut longer = t.ids.clone();
    longer.iter_mut().for_each(|row| row.push(1));
    let why = model.forward(&ids(&longer)).unwrap_err();
    assert!(why.0.contains(&format!("T from 1 to {len}")), "{why:?}");
    // A sequence of the rotation's length runs, and a step past it is refused.
    let (_, mut cache) = model.prefill(&ids(&t.ids)).unwrap();
    let tokens = Tensor::from_i32(&[1, 2], &[2]).unwrap();
    let why = model.step(&tokens, &mut cache).unwrap_err();
    assert!(why.0.contains("past the"), "{why:?}");
    assert_eq!(cache.len(), len);
    config.max_positions = len + 1;
    let model = Decoder::from_safetensors(&config, &t.weights, DType::F32).unwrap();
    model.step(&tokens, &mut cache).unwrap();
    assert_eq!(cache.len(), len + 1);
    // Keys of a capacity past the rotation's, from a model that holds more, are refused.
    let (_, cache) = model.prefill(&ids(&t.ids)).unwrap();
    let wider = Decoder::from_safetensors(&t.config, &t.weights, DType::F32).unwrap();
    let state = wider.step_state(&cache, &tokens, len + 2).unwrap();
    let why = model.step_tensors(state).unwrap_err();
    assert!(why.0.contains("capacity"), "{why:?}");
}

#[test]
fn a_position_past_the_capacity_stays_in_its_own_sequence() {
    let _device = device();
    let t = tiny("qwen2");
    let model = Decoder::from_safetensors(&t.config, &t.weights, DType::F32).unwrap();
    let (_, cache) = model.prefill(&ids(&t.ids)).unwrap();
    let len = t.ids[0].len() as i32;
    let capacity = len as usize + 2;
    let tokens = Tensor::from_i32(&[1, 2], &[2]).unwrap();
    let state = model.step_state(&cache, &tokens, capacity).unwrap();
    // One step with the first sequence at `first` and the second where its cache ends: the
    // positions after it, and every other tensor as f32.
    let run = |first: i32| -> (Vec<i32>, Vec<Vec<f32>>) {
        let mut s = state.clone();
        s[1] = Tensor::from_i32(&[first, len], &[2]).unwrap();
        let next = model.step_tensors(s).unwrap();
        let positions = next[1].to_i32().unwrap();
        let rest = next[2..].iter().map(|t| t.to_f32().unwrap()).collect();
        (positions, rest)
    };
    let last = capacity as i32 - 1;
    let (positions, past) = run(last + 3);
    assert_eq!(positions, [capacity as i32, len + 1]);
    // Past the capacity is held at its last place, and below 0 at the first.
    assert_eq!(past, run(last).1, "past the capacity");
    assert_eq!(run(-5).1, run(0).1, "below 0");
    // The second sequence's keys, values and logits are those of a step where the first is
    // where its own cache ends.
    let (_, within) = run(len);
    for (i, (got, want)) in past.iter().zip(&within).enumerate() {
        let half = got.len() / 2;
        assert_eq!(
            got[half..],
            want[half..],
            "tensor {i}: the second sequence's half"
        );
    }
}

#[test]
fn a_step_that_errs_leaves_the_cache() {
    let _device = device();
    let t = tiny("qwen2");
    let model = Decoder::from_safetensors(&t.config, &t.weights, DType::F32).unwrap();
    let bf16 = Decoder::from_safetensors(&t.config, &t.weights, DType::BF16).unwrap();
    let (_, mut cache) = model.prefill(&ids(&t.ids)).unwrap();
    let token = Tensor::from_i32(&[1, 2], &[2]).unwrap();
    // Another dtype's model, and a token count of another batch, are refused.
    assert!(bf16.step(&token, &mut cache).is_err());
    assert!(
        model
            .step(&Tensor::from_i32(&[1], &[1]).unwrap(), &mut cache)
            .is_err()
    );
    assert_eq!(cache.len(), t.ids[0].len());
    // The cache still steps on.
    model.step(&token, &mut cache).unwrap();
    assert_eq!(cache.len(), t.ids[0].len() + 1);
    assert!(
        model
            .forward(&Tensor::from_i32(&[], &[0, 3]).unwrap())
            .is_err()
    );
}

#[test]
fn loading_is_strict() {
    let _device = device();
    let t = tiny("qwen2");
    // The Qwen2 file read as a Llama with its own output layer: lm_head.weight is missing.
    let mut untied = t.config.clone();
    untied.tie_embeddings = false;
    let why = Decoder::from_safetensors(&untied, &t.weights, DType::F32).unwrap_err();
    assert!(why.0.contains("lm_head.weight"), "{why:?}");
    // Read with no bias on q, k and v: the file's biases have no parameter.
    let mut unbiased = t.config.clone();
    unbiased.qkv_bias = false;
    let why = Decoder::from_safetensors(&unbiased, &t.weights, DType::F32).unwrap_err();
    assert!(why.0.contains("q_proj.bias"), "{why:?}");
}

#[test]
fn every_projection_is_named_as_peft_names_it() {
    let _device = device();
    let t = tiny("llama");
    let mut model = Decoder::from_safetensors(&t.config, &t.weights, DType::F32).unwrap();
    let names: Vec<String> = model.linears_mut().into_iter().map(|(n, _)| n).collect();
    assert_eq!(names.len(), 7 * t.config.layers);
    assert_eq!(names[0], "model.layers.0.self_attn.q_proj");
    assert_eq!(names[13], "model.layers.1.mlp.down_proj");
    let read: Vec<String> = model.linears().into_iter().map(|(n, _)| n).collect();
    assert_eq!(read, names);
}

#[test]
fn a_hybrid_layers_projections_are_named_as_its_modules_are() {
    let _device = device();
    let t = tiny("qwen3_5");
    let model = Decoder::from_safetensors(&t.config, &t.weights, DType::F32).unwrap();
    let names: Vec<String> = model.linears().into_iter().map(|(n, _)| n).collect();
    let of = |i: usize| -> Vec<&str> {
        let at = format!("model.layers.{i}.");
        names.iter().filter_map(|n| n.strip_prefix(&at)).collect()
    };
    let mlp = ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"];
    let linear = [
        "in_proj_qkv",
        "in_proj_z",
        "in_proj_b",
        "in_proj_a",
        "out_proj",
    ];
    let full = ["q_proj", "k_proj", "v_proj", "o_proj"];
    let named = |under: &str, own: &[&str]| -> Vec<String> {
        let own = own.iter().map(|n| format!("{under}.{n}"));
        own.chain(mlp.map(str::to_string)).collect()
    };
    assert_eq!(of(2), named("linear_attn", &linear));
    assert_eq!(of(3), named("self_attn", &full));
    assert_eq!(names.len(), 3 * 8 + 7);
}

/// The Qwen2-shaped model with PEFT's adapter on every projection, chosen.
fn with_adapter(t: &Tiny) -> Decoder {
    let mut model = Decoder::from_safetensors(&t.config, &t.weights, DType::F32).unwrap();
    let adapter = PeftAdapter::read(fixtures().join("qwen2/adapter")).unwrap();
    adapter.apply(model.linears_mut(), &()).unwrap();
    set_adapter(
        model.linears_mut().into_iter().map(|(_, l)| l),
        Some(DEFAULT_ADAPTER),
    )
    .unwrap();
    model
}

#[test]
fn factors_are_set_whole_or_not_at_all() {
    let _device = device();
    let t = tiny("qwen2");
    let mut model = with_adapter(&t);
    let factors = model.factors();
    let before: Vec<Vec<f32>> = factors.iter().map(|f| f.to_f32().unwrap()).collect();
    let doubled: Vec<Tensor> = factors.iter().map(|f| f.mul_scalar(2.0).unwrap()).collect();
    let mut short = doubled.clone();
    short.pop();
    let mut misshapen = doubled.clone();
    let last = misshapen.len() - 1;
    misshapen[last] = misshapen[last].t().unwrap();
    let mut halved = doubled.clone();
    halved[last] = halved[last].as_dtype(DType::BF16).unwrap();
    for (what, wrong) in [("count", short), ("shape", misshapen), ("dtype", halved)] {
        assert!(model.set_factors(&wrong).is_err(), "{what}");
        let now: Vec<Vec<f32>> = model
            .factors()
            .iter()
            .map(|f| f.to_f32().unwrap())
            .collect();
        assert_eq!(now, before, "{what}: a refused set changed a factor");
    }
    model.set_factors(&doubled).unwrap();
    let now = model.factors();
    for (n, b) in now.iter().zip(&before) {
        let twice: Vec<f32> = b.iter().map(|x| 2.0 * x).collect();
        assert_eq!(n.to_f32().unwrap(), twice);
    }
}

/// Counts of a file that no memory holds are errors, and not the end of the process.
#[test]
fn a_configuration_past_any_memory_is_refused() {
    let _device = device();
    for kind in KINDS {
        let text = std::fs::read_to_string(fixtures().join(kind).join("config.json")).unwrap();
        let mut json: serde_json::Value = serde_json::from_str(&text).unwrap();
        // The hybrid's file as the text part's alone, and its layers' kinds left to be made.
        if let Some(part) = json.get("text_config") {
            json = part.clone();
        }
        json.as_object_mut().unwrap().remove("layer_types");
        for layers in [1_000_000_000_000_000u64, u64::MAX] {
            let mut json = json.clone();
            json["num_hidden_layers"] = layers.into();
            let read = DecoderConfig::from_transformers(&json.to_string());
            assert!(read.unwrap_err().0.contains("layers"), "{kind}");
        }
        // Widths whose products wrap, to nothing and to a little.
        let linear = json.get("linear_num_key_heads").is_some();
        let wide = [
            (vec![("vocab_size", 1u64 << 40)], true),
            (vec![("hidden_size", 1 << 62)], true),
            (vec![("intermediate_size", u64::MAX)], true),
            (vec![("head_dim", 1 << 62)], true),
            (vec![("linear_key_head_dim", 1 << 62)], linear),
            (vec![("linear_value_head_dim", 1 << 62)], linear),
            (vec![("linear_conv_kernel_dim", 1 << 62)], linear),
            (
                vec![
                    ("linear_num_value_heads", 1 << 62),
                    ("linear_num_key_heads", 1 << 62),
                    ("linear_key_head_dim", 8),
                    ("linear_value_head_dim", 8),
                ],
                linear,
            ),
        ];
        for (fields, _) in wide.into_iter().filter(|(_, reads)| *reads) {
            let mut json = json.clone();
            for (name, n) in &fields {
                json[*name] = (*n).into();
            }
            let read = DecoderConfig::from_transformers(&json.to_string());
            let said = read.unwrap_err().0;
            assert!(said.contains("of a token"), "{kind}, {fields:?}: {said}");
        }
        // The same of a configuration no file gave.
        let t = tiny(kind);
        let config = DecoderConfig {
            head_dim: 1 << 62,
            ..t.config.clone()
        };
        let read = Decoder::from_safetensors(&config, &t.weights, DType::F32);
        assert!(read.unwrap_err().0.contains("of a token"), "{kind}");
        let summed = need(&config, DType::F32, &Weights::Dense, &Run::new(1, 1, 1));
        assert!(summed.unwrap_err().0.contains("of a token"), "{kind}");
        for positions in [1_000_000_000_000_000u64, u64::MAX] {
            let mut json = json.clone();
            json["max_position_embeddings"] = positions.into();
            let config = DecoderConfig::from_transformers(&json.to_string()).unwrap();
            // MLX rotates without a table, and holds nothing for the positions.
            if !cfg!(target_os = "macos") {
                let t = tiny(kind);
                let read = Decoder::from_safetensors(&config, &t.weights, DType::F32);
                assert!(read.unwrap_err().0.contains("Rope: no memory"), "{kind}");
            }
        }
    }
}

/// What a caller may get wrong is an error at every way in, and leaves the cache as it was.
#[test]
fn a_cache_counts_and_tokens_that_do_not_fit_are_refused() {
    let _device = device();
    for kind in KINDS {
        let t = tiny(kind);
        let read = |dtype| Decoder::from_safetensors(&t.config, &t.weights, dtype).unwrap();
        let (model, other) = (read(DType::F32), read(DType::BF16));
        let row = |v: &[i32]| Tensor::from_i32(v, &[v.len()]).unwrap();
        let (_, mut cache) = model.prefill_each(&row(&[1, 2, 3]), &[2, 1]).unwrap();
        let next = row(&[1, 2]);
        // A model of another dtype, whose layers are not these. Linear attention's states are f32
        // in both, so that the hybrid is refused by its attention's.
        assert!(other.extend(&next, &[1, 1], &mut cache).is_err());
        assert!(other.step_state(&cache, &next, 8).is_err());
        let state = model.step_state(&cache, &next, 8).unwrap();
        assert!(other.cache(&state, &[0]).is_err());
        // Counts that are none, that wrap round to the tokens given, and of another batch.
        for counts in [&[0, 0][..], &[usize::MAX, 3], &[2], &[1, 1, 0]] {
            assert!(
                model.extend(&next, counts, &mut cache).is_err(),
                "{counts:?}"
            );
        }
        assert!(model.extend(&row(&[]), &[0, 0], &mut cache).is_err());
        assert_eq!(cache.lengths(), [2, 1]);
        let mut state = state;
        state[0] = Tensor::from_i32(&[1], &[]).unwrap();
        assert!(model.step_tensors(state).is_err());
        model.extend(&next, &[1, 1], &mut cache).unwrap();
        assert_eq!(cache.lengths(), [3, 2]);
    }
}

#[test]
fn a_configuration_with_nothing_in_it_is_refused() {
    let _device = device();
    let good = tiny("qwen2").config;
    let zeroed: [fn(&mut DecoderConfig); 8] = [
        |c| c.vocab = 0,
        |c| c.hidden = 0,
        |c| c.layers = 0,
        |c| c.heads = 0,
        |c| c.kv_heads = 0,
        |c| c.head_dim = 0,
        |c| c.intermediate = 0,
        |c| c.max_positions = 0,
    ];
    for (i, zero) in zeroed.iter().enumerate() {
        let mut c = good.clone();
        zero(&mut c);
        assert!(
            Decoder::init(&c, &mut Rng::new(1), DType::F32).is_err(),
            "count {i}"
        );
    }
    let numberless: [fn(&mut DecoderConfig); 5] = [
        |c| c.rope_theta = 0.0,
        |c| c.rope_theta = -1.0,
        |c| c.rope_theta = f32::INFINITY,
        |c| c.rms_eps = -1.0,
        |c| c.rms_eps = f64::NAN,
    ];
    for (i, spoil) in numberless.iter().enumerate() {
        let mut c = good.clone();
        spoil(&mut c);
        let refused = Decoder::init(&c, &mut Rng::new(1), DType::F32);
        assert!(refused.is_err(), "number {i}");
    }
    let mut ragged = good.clone();
    ragged.head_dim = 7;
    assert!(Decoder::init(&ragged, &mut Rng::new(1), DType::F32).is_err());
    let mut uneven = good;
    uneven.kv_heads = 3;
    assert!(Decoder::init(&uneven, &mut Rng::new(1), DType::F32).is_err());
}

/// The mean negative log-likelihood of each next token: `-mean(log p(ids[:, 1:]))`.
fn next_token_loss(model: &Decoder, rows: &[Vec<i32>]) -> dash_mag::Result<Tensor> {
    let (b, t) = (rows.len(), rows[0].len());
    let hidden = model.forward(&ids(rows))?.slice(1, 0..t - 1)?;
    let hidden = hidden.reshape(&[(b * (t - 1)) as isize, -1])?;
    let targets: Vec<i32> = rows.iter().flat_map(|r| r[1..].iter().copied()).collect();
    let targets = Tensor::from_i32(&targets, &[targets.len()])?;
    let options = LogprobOptions::default();
    let chosen = chosen_logprob(&hidden, model.output_weight(), &targets, &[], options)?;
    chosen.logprob.mean()?.neg()
}

#[test]
fn an_adapter_gives_peft_logits_and_gradients() {
    let _device = device();
    let t = tiny("qwen2");
    let model = with_adapter(&t);
    assert_eq!(model.factors().len(), 2 * 7 * t.config.layers);
    let got = model
        .logits(&model.forward(&ids(&t.ids)).unwrap())
        .unwrap()
        .to_f32()
        .unwrap();
    let want = f32s(&fixtures().join("qwen2/logits.lora.f32"));
    let (diff, scale) = gap(&got, &want);
    eprintln!("logits with the adapter: {diff:.3e} of {scale:.3}");
    assert!(diff <= 1e-5 * scale.max(1.0), "{diff:e} of {scale}");

    let mut held = model.clone();
    let (out, grads) = vjp(
        |p| {
            held.set_factors(p)?;
            Ok(vec![next_token_loss(&held, &t.ids)?])
        },
        &model.factors(),
        &[Some(Tensor::scalar(1.0, DType::F32).unwrap())],
    )
    .unwrap();
    let record: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixtures().join("qwen2/lora_loss.json")).unwrap(),
    )
    .unwrap();
    let loss = out[0].item().unwrap() as f64;
    let want = record["loss"].as_f64().unwrap();
    eprintln!("loss {loss} against {want}");
    assert!(
        (loss - want).abs() <= 1e-6 * want.abs(),
        "{loss} against {want}"
    );

    let file = std::fs::read(fixtures().join("qwen2/lora_grads.safetensors")).unwrap();
    let file = safetensors::SafeTensors::deserialize(&file).unwrap();
    let names: Vec<String> = model
        .linears()
        .into_iter()
        .flat_map(|(path, _)| {
            ["lora_A", "lora_B"].map(|f| format!("base_model.model.{path}.{f}.default.weight"))
        })
        .collect();
    assert_eq!(names.len(), grads.len());
    let mut worst = (0f32, 0f32, String::new());
    for (name, grad) in names.iter().zip(&grads) {
        let view = file.tensor(name).unwrap_or_else(|_| panic!("{name}"));
        let want: Vec<f32> = view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        assert_eq!(grad.shape(), view.shape(), "{name}");
        let (diff, scale) = gap(&grad.to_f32().unwrap(), &want);
        if diff / scale.max(1e-30) > worst.0 / worst.1.max(1e-30) {
            worst = (diff, scale, name.clone());
        }
    }
    eprintln!(
        "gradients: worst {:.3e} of {:.3e}, {}",
        worst.0, worst.1, worst.2
    );
    assert!(worst.0 <= 1e-5 * worst.1, "{worst:?}");
}

/// What a sequence was given so far: the tokens taken greedily, and the logits each was taken
/// from.
#[derive(Clone, Default)]
struct Taken {
    tokens: Vec<i32>,
    logits: Vec<Vec<f32>>,
}

/// Takes the likeliest token after each row of `hidden` `[B, D]` for the sequence `who` names
/// there, and gives the tokens.
fn take(model: &Decoder, hidden: &Tensor, who: &[usize], seen: &mut [Taken]) -> Vec<i32> {
    let logits = model.logits(hidden).unwrap().to_f32().unwrap();
    let rows = logits.chunks(model.config().vocab).zip(who);
    let taken = rows.map(|(row, &who)| {
        let best = |best: usize, i: usize| if row[i] > row[best] { i } else { best };
        let token = (0..row.len()).fold(0, best) as i32;
        seen[who].tokens.push(token);
        seen[who].logits.push(row.to_vec());
        token
    });
    taken.collect()
}

fn row_of(tokens: &[i32]) -> Tensor {
    Tensor::from_i32(tokens, &[tokens.len()]).unwrap()
}

/// The hidden state at each sequence's last token, of `hidden` `[N, D]` over `counts`.
fn lasts(hidden: &Tensor, counts: &[usize]) -> Tensor {
    let ends = counts.iter().scan(0, |end, n| {
        *end += n;
        Some(*end as i32 - 1)
    });
    hidden.take(&row_of(&ends.collect::<Vec<_>>()), 0).unwrap()
}

/// `n` tokens greedy after `prompt`, the sequence run by itself.
fn alone(model: &Decoder, prompt: &[i32], n: usize) -> Taken {
    let mut seen = [Taken::default()];
    let (hidden, mut cache) = model.prefill(&ids(&[prompt.to_vec()])).unwrap();
    let hidden = hidden.squeeze(0).unwrap();
    let mut next = take(model, &lasts(&hidden, &[prompt.len()]), &[0], &mut seen);
    while seen[0].tokens.len() < n {
        let hidden = model.step(&row_of(&next), &mut cache).unwrap();
        next = take(model, &hidden, &[0], &mut seen);
    }
    let [seen] = seen;
    seen
}

/// Holds `among`, a sequence's tokens and logits from a run with others, to `alone`: one greedy
/// token after another, and their logits to `bound` of the largest. Where a token differs the two
/// likeliest must have been closer than the logits are, and nothing after it is compared. Gives
/// the largest difference, the largest logit, and the tokens that agree.
fn held_to(what: &str, alone: &Taken, among: &Taken, bound: f32) -> (f32, f32, usize) {
    assert!(!among.tokens.is_empty() && among.tokens.len() <= alone.tokens.len());
    let (mut worst, mut scale) = (0f32, 0f32);
    for (i, token) in among.tokens.iter().enumerate() {
        let (diff, size) = gap(&among.logits[i], &alone.logits[i]);
        (worst, scale) = (worst.max(diff), scale.max(size));
        assert!(
            worst <= bound * scale.max(1.0),
            "{what}: {worst:e} of {scale}"
        );
        let own = alone.tokens[i];
        if *token != own {
            let row = &alone.logits[i];
            let apart = row[own as usize] - row[*token as usize];
            eprintln!("{what}: token {i} is {token}, alone {own}, {apart:.3e} apart in its logits");
            assert!(apart <= 2.0 * diff, "{what}: token {i}, {apart:e} apart");
            return (worst, scale, i);
        }
    }
    (worst, scale, among.tokens.len())
}

/// Prompts of unequal length from a small model's recorded ones, one of a single token.
fn prompts(t: &Tiny) -> Vec<Vec<i32>> {
    let (a, b) = (&t.ids[0], &t.ids[1]);
    let n = a.len();
    vec![
        a.clone(),
        b[..1].to_vec(),
        b[..n - 3].to_vec(),
        a[2..5].to_vec(),
    ]
}

/// The small models by dtype, with the bound a sequence among others is held to.
const DTYPES: [(DType, f32); 2] = [(DType::F32, 1e-5), (DType::BF16, 3e-2)];

#[test]
fn a_sequence_among_others_of_other_lengths_is_the_sequence_alone() {
    let _device = device();
    for (kind, (dtype, bound)) in KINDS.iter().flat_map(|k| DTYPES.map(|d| (k, d))) {
        let t = tiny(kind);
        let model = Decoder::from_safetensors(&t.config, &t.weights, dtype).unwrap();
        let prompts = prompts(&t);
        let lengths: Vec<usize> = prompts.iter().map(Vec::len).collect();
        let packed = row_of(&prompts.concat());
        let (hidden, mut cache) = model.prefill_each(&packed, &lengths).unwrap();
        assert_eq!(hidden.shape(), [packed.size(), t.config.hidden]);
        assert_eq!((cache.lengths(), cache.len()), (&lengths[..], lengths[0]));
        // Every position's hidden state, not the last alone.
        let whole = prompts.iter().flat_map(|p| {
            let alone = model.forward(&ids(std::slice::from_ref(p))).unwrap();
            alone.to_f32().unwrap()
        });
        let (diff, scale) = gap(&hidden.to_f32().unwrap(), &whole.collect::<Vec<_>>());
        eprintln!("{kind} {dtype:?}: the prompts' hidden states {diff:.3e} of {scale:.3}");
        assert!(
            diff <= bound * scale.max(1.0),
            "{kind}: {diff:e} of {scale}"
        );

        let who = [0, 1, 2, 3];
        let mut seen = vec![Taken::default(); 4];
        let mut next = take(&model, &lasts(&hidden, &lengths), &who, &mut seen);
        for _ in 0..11 {
            let hidden = model.step(&row_of(&next), &mut cache).unwrap();
            next = take(&model, &hidden, &who, &mut seen);
        }
        for (i, (prompt, among)) in prompts.iter().zip(&seen).enumerate() {
            let what = format!("{kind} {dtype:?} {i}");
            let (diff, scale, n) = held_to(&what, &alone(&model, prompt, 12), among, bound);
            eprintln!("{what}: {n} tokens the same, logits {diff:.3e} of {scale:.3}");
            assert!(dtype != DType::F32 || n == 12, "{what}: {n} tokens");
        }
    }
}

#[test]
fn sequences_join_leave_return_and_are_copied() {
    let _device = device();
    for (kind, (dtype, bound)) in KINDS.iter().flat_map(|k| DTYPES.map(|d| (k, d))) {
        let t = tiny(kind);
        let model = Decoder::from_safetensors(&t.config, &t.weights, dtype).unwrap();
        let prompts = prompts(&t);
        let mut seen = vec![Taken::default(); 5];
        let begin = |who: usize, seen: &mut [Taken]| {
            let prompt = &prompts[who];
            let (hidden, cache) = model.prefill(&ids(std::slice::from_ref(prompt))).unwrap();
            let last = lasts(&hidden.squeeze(0).unwrap(), &[prompt.len()]);
            (cache, take(&model, &last, &[who], seen)[0])
        };
        let run = |cache: &mut _, next: &mut Vec<i32>, who: &[usize], n, seen: &mut [Taken]| {
            for _ in 0..n {
                let hidden = model.step(&row_of(next), cache).unwrap();
                *next = take(&model, &hidden, who, seen);
            }
        };
        // 0 and 1 together.
        let ((a, x), (b, y)) = (begin(0, &mut seen), begin(1, &mut seen));
        let (mut cache, mut next) = (Cache::join(&[&a, &b]).unwrap(), vec![x, y]);
        run(&mut cache, &mut next, &[0, 1], 2, &mut seen);
        // 2 comes, between two steps.
        let (c, z) = begin(2, &mut seen);
        cache = Cache::join(&[&cache, &c]).unwrap();
        next.push(z);
        run(&mut cache, &mut next, &[0, 1, 2], 2, &mut seen);
        // 0, the longest, goes; its state is kept aside. The keys shrink to the longest left.
        let (aside, waits) = (cache.select(&[0]).unwrap(), next[0]);
        cache = cache.select(&[2, 1]).unwrap();
        assert_eq!(cache.len(), prompts[2].len() + 2, "{kind}");
        next = vec![next[2], next[1]];
        run(&mut cache, &mut next, &[2, 1], 2, &mut seen);
        // 0 comes back, and 1 is copied: the copy goes on as 4 with the tokens 1 has.
        seen[4] = seen[1].clone();
        let copied = cache.select(&[1, 0, 1]).unwrap();
        cache = Cache::join(&[&copied, &aside]).unwrap();
        next = vec![next[1], next[0], next[1], waits];
        run(&mut cache, &mut next, &[4, 2, 1, 0], 3, &mut seen);
        for (i, (prompt, n)) in [(0, 8), (1, 10), (2, 8), (1, 10)].into_iter().enumerate() {
            let among = &seen[if i == 3 { 4 } else { i }];
            assert_eq!(among.tokens.len(), n);
            let what = format!("{kind} {dtype:?} {i}");
            let own = alone(&model, &prompts[prompt], n);
            let (diff, scale, same) = held_to(&what, &own, among, bound);
            eprintln!("{what}: {same} tokens the same, logits {diff:.3e} of {scale:.3}");
            assert!(dtype != DType::F32 || same == n, "{what}: {same} tokens");
        }
        assert!(cache.select(&[]).is_err() && cache.select(&[4]).is_err());
        assert!(Cache::join(&[]).is_err());
    }
    let hybrid = tiny("qwen3_5");
    let hybrid = Decoder::from_safetensors(&hybrid.config, &hybrid.weights, DType::F32).unwrap();
    let plain = tiny("llama");
    let plain = Decoder::from_safetensors(&plain.config, &plain.weights, DType::F32).unwrap();
    let (a, b) = (hybrid.empty(1).unwrap(), plain.empty(1).unwrap());
    let why = Cache::join(&[&a, &b]).expect_err("caches of two models").0;
    assert!(why.contains("different models"), "{why}");
}

#[test]
fn a_prompt_runs_on_from_a_state() {
    let _device = device();
    for kind in KINDS {
        let t = tiny(kind);
        let model = Decoder::from_safetensors(&t.config, &t.weights, DType::F32).unwrap();
        let (long, other) = (&t.ids[0], &t.ids[1]);
        let n = long.len();
        // The long prompt in four pieces, the second row's own beside the first and the third.
        let mut cache = model.empty(2).unwrap();
        let mut pieces = Vec::new();
        let mut piece = |cache: &mut _, long: &[i32], other: &[i32]| {
            let fed = row_of(&[long, other].concat());
            let counts = [long.len(), other.len()];
            let hidden = model.extend(&fed, &counts, cache).unwrap();
            pieces.extend(hidden.slice(0, 0..long.len()).unwrap().to_f32().unwrap());
        };
        piece(&mut cache, &long[..n / 2], &other[..2]);
        let before = cache.select(&[1]).unwrap();
        piece(&mut cache, &long[n / 2..n - 2], &[]);
        assert_eq!(cache.lengths(), [n - 2, 2]);
        // A row given nothing is as it was, to the bit.
        let step = |cache: &Cache| {
            let hidden = model.step(&row_of(&[5]), &mut cache.clone()).unwrap();
            hidden.to_f32().unwrap()
        };
        assert_eq!(step(&cache.select(&[1]).unwrap()), step(&before), "{kind}");
        piece(&mut cache, &long[n - 2..n - 1], &other[2..5]);
        piece(&mut cache, &long[n - 1..], &[]);
        let whole = |row: &[i32]| model.forward(&ids(&[row.to_vec()])).unwrap();
        let want = whole(long).to_f32().unwrap();
        let (diff, scale) = gap(&pieces, &want);
        eprintln!("{kind}: in pieces {diff:.3e} of {scale:.3}");
        assert!(diff <= 1e-5 * scale.max(1.0), "{kind}: {diff:e} of {scale}");
        let fed = [&other[..5], &[5]].concat();
        let want = whole(&fed).slice(1, 5..6).unwrap().to_f32().unwrap();
        let (diff, scale) = gap(&step(&cache.select(&[1]).unwrap()), &want);
        assert!(diff <= 1e-5 * scale.max(1.0), "{kind}: {diff:e} of {scale}");

        // What does not fit is refused, and the cache left.
        let lengths = cache.lengths().to_vec();
        let one = row_of(&[1]);
        for counts in [&[1][..], &[1, 1], &[0, 0], &[0, 1, 0]] {
            assert!(
                model.extend(&one, counts, &mut cache).is_err(),
                "{counts:?}"
            );
        }
        let past = vec![1; t.config.max_positions + 1 - n];
        assert!(
            model
                .extend(&row_of(&past), &[past.len(), 0], &mut cache)
                .is_err()
        );
        assert_eq!(cache.lengths(), lengths);
        assert!(model.empty(0).is_err());
        assert!(model.prefill_each(&one, &[]).is_err());
    }
}

/// `n` steps of `stepper` from `state`, each row's likeliest token taken for the sequence `who`
/// names there, where it names one.
fn fixed_steps(
    model: &Decoder,
    stepper: &mut Stepper,
    mut state: State,
    who: &[Option<usize>],
    n: usize,
    seen: &mut [Taken],
) -> State {
    let vocab = model.config().vocab;
    for _ in 0..n {
        state = stepper.step(state, |s| model.step_tensors(s)).unwrap();
        let logits = state[state.len() - 1].to_f32().unwrap();
        let next = logits.chunks(vocab).zip(who).map(|(row, who)| {
            let best = |best: usize, i: usize| if row[i] > row[best] { i } else { best };
            let token = (0..vocab).fold(0, best) as i32;
            if let Some(who) = who {
                seen[*who].tokens.push(token);
                seen[*who].logits.push(row.to_vec());
            }
            token
        });
        state.set(0, row_of(&next.collect::<Vec<_>>()));
    }
    state
}

#[test]
fn rows_of_a_recorded_step_pass_from_one_sequence_to_another() {
    let _device = device();
    for (kind, replay) in KINDS.iter().flat_map(|k| [(k, false), (k, true)]) {
        let t = tiny(kind);
        let model = Decoder::from_safetensors(&t.config, &t.weights, DType::F32).unwrap();
        let prompts = prompts(&t);
        let capacity = t.ids[0].len() + 25;
        let mut seen = vec![Taken::default(); 4];
        let mut stepper = Stepper::new(StepOptions::default().with_replay(replay));
        // A sequence alone, its prompt run and its first token taken.
        let begin = |who: usize, seen: &mut [Taken]| {
            let prompt = &prompts[who];
            let (hidden, cache) = model.prefill(&ids(std::slice::from_ref(prompt))).unwrap();
            let last = lasts(&hidden.squeeze(0).unwrap(), &[prompt.len()]);
            (cache, take(&model, &last, &[who], seen)[0])
        };
        let of = |cache: &Cache, next: &[i32]| {
            let state = model.step_state(cache, &row_of(next), capacity);
            state.unwrap()
        };
        // 1 and 0, of unequal length, and a row that is empty.
        let ((b, y), (a, x)) = (begin(1, &mut seen), begin(0, &mut seen));
        let none = model.empty(1).unwrap();
        let first = Cache::join(&[&b, &a, &none]).unwrap();
        assert_eq!(first.lengths(), [prompts[1].len(), prompts[0].len(), 0]);
        let mut state = State::new(of(&first, &[y, x, 0]));
        let two = [Some(1), Some(0), None];
        state = fixed_steps(&model, &mut stepper, state, &two, 2, &mut seen);
        // 2 comes.
        let (c, z) = begin(2, &mut seen);
        state = stepper.put(state, 2, &of(&c, &[z])).unwrap();
        let all = [Some(1), Some(0), Some(2)];
        state = fixed_steps(&model, &mut stepper, state, &all, 3, &mut seen);
        // 0 is taken out, and 3 is given its row.
        let aside = model.cache(state.tensors(), &[1]).unwrap();
        assert_eq!(aside.lengths(), [prompts[0].len() + 5]);
        let waits = state[0].to_i32().unwrap()[1];
        let (d, w) = begin(3, &mut seen);
        state = stepper.put(state, 1, &of(&d, &[w])).unwrap();
        let now = [Some(1), Some(3), Some(2)];
        state = fixed_steps(&model, &mut stepper, state, &now, 2, &mut seen);
        // 0 comes back, in another row.
        state = stepper.put(state, 0, &of(&aside, &[waits])).unwrap();
        let then = [Some(0), Some(3), Some(2)];
        fixed_steps(&model, &mut stepper, state, &then, 4, &mut seen);
        let records = usize::from(stepper.replays());
        assert_eq!(
            stepper.recorded(),
            records,
            "one recording, whoever comes and goes"
        );
        if stepper.replays() {
            assert_eq!(stepper.copied(), 1, "the tokens alone are copied in");
        }
        for (i, n) in [10, 8, 10, 7].into_iter().enumerate() {
            let what = format!("{kind}, replay {replay}, {i}");
            assert_eq!(seen[i].tokens.len(), n, "{what}");
            let own = alone(&model, &prompts[i], n);
            let (diff, scale, same) = held_to(&what, &own, &seen[i], 1e-5);
            eprintln!("{what}: {same} tokens the same, logits {diff:.3e} of {scale:.3}");
            assert_eq!(same, n, "{what}");
        }
    }
}

/// A request: its prompt, and how its tokens are drawn. The offset is the position of the token
/// drawn, so that a draw depends on the request's own seed and position alone.
struct Request {
    prompt: Vec<i32>,
    options: SampleOptions,
}

impl Request {
    fn at(&self, position: usize) -> SampleOptions {
        SampleOptions {
            offset: position as u64,
            ..self.options.clone()
        }
    }
}

/// The tokens drawn for the requests `who` names, a row each, after `hidden` `[B, D]`, the next of
/// each at the cache's length there.
fn draw(
    model: &Decoder,
    hidden: &Tensor,
    lengths: &[usize],
    requests: &[Request],
    who: &[usize],
) -> Vec<i32> {
    let logits = model.logits(hidden).unwrap();
    let rows = who.iter().zip(lengths);
    let options: Vec<_> = rows.map(|(&r, &at)| requests[r].at(at)).collect();
    sample_each(&logits, &options)
        .unwrap()
        .tokens
        .to_i32()
        .unwrap()
}

#[test]
fn a_request_draws_the_same_tokens_among_others_and_taken_up_again() {
    let _device = device();
    for kind in KINDS {
        let t = tiny(kind);
        let model = Decoder::from_safetensors(&t.config, &t.weights, DType::F32).unwrap();
        let settings = [(1.0, 0, 1.0), (0.7, 20, 1.0), (1.3, 0, 0.9), (0.0, 0, 1.0)];
        let prompts = prompts(&t).into_iter().zip(settings).enumerate();
        let requests: Vec<Request> = prompts
            .map(|(i, (prompt, (temperature, top_k, top_p)))| Request {
                prompt,
                options: SampleOptions {
                    temperature,
                    top_k,
                    top_p,
                    seed: 100 + i as u64,
                    ..SampleOptions::default()
                },
            })
            .collect();
        // Request `r` alone, `sent` of its tokens drawn before, until it has `n`.
        let alone = |r: usize, sent: &[i32], n: usize| -> Vec<i32> {
            let fed = [&requests[r].prompt[..], sent].concat();
            let (hidden, mut cache) = model.prefill_each(&row_of(&fed), &[fed.len()]).unwrap();
            let mut out = sent.to_vec();
            let mut last = lasts(&hidden, &[fed.len()]);
            loop {
                let next = draw(&model, &last, cache.lengths(), &requests, &[r]);
                out.push(next[0]);
                if out.len() == n {
                    return out;
                }
                last = model.step(&row_of(&next), &mut cache).unwrap();
            }
        };
        let n = 16;
        let want: Vec<Vec<i32>> = (0..4).map(|r| alone(r, &[], n)).collect();
        // Broken off after 5 and taken up again from the prompt and the tokens sent.
        for (r, want) in want.iter().enumerate() {
            assert_eq!(&alone(r, &want[..5], n), want, "{kind} {r}, taken up again");
        }
        // Together, in one order and then in another, with the first gone halfway.
        for order in [[0, 1, 2, 3], [3, 2, 0, 1]] {
            let mut who = order.to_vec();
            let fed: Vec<i32> = who
                .iter()
                .flat_map(|&r| requests[r].prompt.clone())
                .collect();
            let counts: Vec<usize> = who.iter().map(|&r| requests[r].prompt.len()).collect();
            let (hidden, mut cache) = model.prefill_each(&row_of(&fed), &counts).unwrap();
            let mut last = lasts(&hidden, &counts);
            let mut got = vec![Vec::new(); 4];
            for i in 0..n {
                let mut next = draw(&model, &last, cache.lengths(), &requests, &who);
                who.iter().zip(&next).for_each(|(&r, &id)| got[r].push(id));
                if i == n / 2 {
                    who.remove(0);
                    next.remove(0);
                    cache = cache.select(&[1, 2, 3]).unwrap();
                }
                last = model.step(&row_of(&next), &mut cache).unwrap();
            }
            for (r, got) in got.iter().enumerate() {
                let sent = if r == order[0] { n / 2 + 1 } else { n };
                assert_eq!(got[..], want[r][..sent], "{kind} {r} in {order:?}");
            }
        }
    }
}

fn checkpoint_dir() -> Option<PathBuf> {
    std::env::var_os("DASH_DECODER_SNAPSHOT").map(PathBuf::from)
}

fn checkpoint_fixtures() -> PathBuf {
    std::env::var_os("DASH_DECODER_FIXTURES")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::var_os("DASH_FIXTURES")
                .map(PathBuf::from)
                .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures"))
                .join("decoder")
        })
}

/// Qwen3.5-0.8B's configuration, for sequences of up to 512 positions, and its file.
fn hybrid_checkpoint() -> (DecoderConfig, Vec<u8>) {
    let snapshot = std::env::var_os("DASH_HYBRID_SNAPSHOT").map(PathBuf::from);
    let snapshot = snapshot.expect("DASH_HYBRID_SNAPSHOT");
    let config = std::fs::read_to_string(snapshot.join("config.json")).unwrap();
    let mut config = DecoderConfig::from_transformers(&config).unwrap();
    config.max_positions = 512;
    let shard = "model.safetensors-00001-of-00001.safetensors";
    (config, std::fs::read(snapshot.join(shard)).unwrap())
}

/// The logits each of the tokens `chosen` was drawn from after `prompt`, `[n, V]`: by one forward
/// over all of them, and by the prompt's prefill and a step a token.
fn whole_and_steps(model: &Decoder, prompt: &[i32], chosen: &[i32]) -> [Vec<f32>; 2] {
    let (p, n) = (prompt.len(), chosen.len());
    let fed: Vec<i32> = [prompt, &chosen[..n - 1]].concat();
    let whole = model.forward(&ids(&[fed])).unwrap();
    let whole = whole.slice(1, p - 1..p + n - 1).unwrap();
    let whole = model.logits(&whole).unwrap().to_f32().unwrap();
    let (hidden, mut cache) = model.prefill(&ids(&[prompt.to_vec()])).unwrap();
    let last = hidden.slice(1, p - 1..p).unwrap().squeeze(1).unwrap();
    let mut steps = model.logits(&last).unwrap().to_f32().unwrap();
    for &token in &chosen[..n - 1] {
        let token = Tensor::from_i32(&[token], &[1]).unwrap();
        let hidden = model.step(&token, &mut cache).unwrap();
        steps.extend(model.logits(&hidden).unwrap().to_f32().unwrap());
    }
    [whole, steps]
}

#[test]
#[ignore = "needs Qwen3.5-0.8B's snapshot and its record"]
fn the_published_hybrid_checkpoint_is_transformers() {
    let _device = device();
    let (config, weights) = hybrid_checkpoint();
    let record = |name: &str| checkpoint_fixtures().join(format!("qwen3.5-0.8b.{name}"));
    let read = |path: PathBuf| std::fs::read_to_string(path).unwrap();
    let tokens = |json: &serde_json::Value| -> Vec<i32> {
        let ids = json.as_array().unwrap().iter();
        ids.map(|x| x.as_i64().unwrap() as i32).collect()
    };
    let json =
        |name: &str| -> serde_json::Value { serde_json::from_str(&read(record(name))).unwrap() };
    let prompt = tokens(&json("prompt.json")["ids"]);
    assert!(prompt.len() > 64, "past a chunk of the gated delta rule");
    let greedy_record = json("greedy.json");
    // The f32 run's tokens are fed in every run, so that the logits answer the same sequence.
    let chosen = tokens(&greedy_record["greedy"]);
    let exact = f32s(&record("steps.f32"));
    for (dtype, suffix) in [(DType::F32, ""), (DType::BF16, ".bf16")] {
        let model = Decoder::from_safetensors(&config, &weights, dtype).unwrap();
        let want = f32s(&record(&format!("steps{suffix}.f32")));
        let there = rms(&want, &exact);
        let runs = whole_and_steps(&model, &prompt, &chosen);
        for (way, got) in ["whole", "by steps"].iter().zip(&runs) {
            let (diff, scale) = gap(got, &want);
            let here = rms(got, &exact);
            eprintln!(
                "{dtype:?} {way}: {diff:.3e} from transformers' steps (of {scale:.3}); from its \
                 f32, rms {here:.3e} here, {there:.3e} in transformers at this dtype"
            );
            match dtype {
                DType::F32 => assert!(diff <= 1e-5 * scale, "{way}: {diff:e} of {scale}"),
                _ => assert!(here <= 2.0 * there, "{way}: {here:e} against {there:e}"),
            }
        }
        let (diff, scale) = gap(&runs[1], &runs[0]);
        let apart = rms(&runs[1], &runs[0]);
        eprintln!(
            "{dtype:?}: steps from the whole forward {diff:.3e} of {scale:.3}, rms {apart:.3e}"
        );
        match dtype {
            DType::F32 => assert!(diff <= 1e-5 * scale, "{diff:e} of {scale}"),
            _ => assert!(apart <= 2.0 * there, "{apart:e} against {there:e}"),
        }
        let want = tokens(&greedy_record[format!("greedy{suffix}")]);
        let got = greedy(&model, std::slice::from_ref(&prompt), want.len());
        assert_eq!(got[0], want, "{dtype:?} greedy");
    }
}

#[test]
#[ignore = "needs Qwen2.5-0.5B-Instruct's snapshot and its record"]
fn the_published_checkpoint_is_transformers() {
    let _device = device();
    let snapshot = checkpoint_dir().expect("DASH_DECODER_SNAPSHOT");
    let record = checkpoint_fixtures();
    let mut config = DecoderConfig::from_transformers(
        &std::fs::read_to_string(snapshot.join("config.json")).unwrap(),
    )
    .unwrap();
    config.max_positions = 512;
    let weights = std::fs::read(snapshot.join("model.safetensors")).unwrap();
    let prompt: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(record.join("prompt.json")).unwrap())
            .unwrap();
    let prompt: Vec<i32> = prompt["ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_i64().unwrap() as i32)
        .collect();
    let greedy_record: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(record.join("qwen2.5-0.5b-instruct.greedy.json")).unwrap(),
    )
    .unwrap();
    let exact = f32s(&record.join("qwen2.5-0.5b-instruct.last.f32"));
    for (dtype, suffix) in [(DType::F32, ""), (DType::BF16, ".bf16")] {
        let model = Decoder::from_safetensors(&config, &weights, dtype).unwrap();
        let rows = vec![prompt.clone()];
        let hidden = model.forward(&ids(&rows)).unwrap();
        let t = prompt.len();
        let last = hidden
            .slice(1, t - 1..t)
            .unwrap()
            .reshape(&[-1, config.hidden as isize])
            .unwrap();
        let got = model.logits(&last).unwrap().to_f32().unwrap();
        let want = f32s(&record.join(format!("qwen2.5-0.5b-instruct.last{suffix}.f32")));
        let (diff, scale) = gap(&got, &want);
        let (here, there) = (rms(&got, &exact), rms(&want, &exact));
        eprintln!(
            "{dtype:?}: the last position's logits {diff:.3e} from transformers' (of {scale:.3}); \
             from its f32, rms {here:.3e} here, {there:.3e} in transformers at this dtype"
        );
        match dtype {
            DType::F32 => assert!(diff <= 2e-4, "f32: {diff:e}"),
            _ => assert!(here <= 2.0 * there, "{dtype:?}: {here:e} against {there:e}"),
        }
        let want: Vec<i32> = greedy_record[format!("greedy{suffix}")]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_i64().unwrap() as i32)
            .collect();
        // transformers stops at the end-of-turn token; the tokens to it are compared.
        let tokens = greedy(&model, &rows, want.len());
        assert_eq!(tokens[0], want, "{dtype:?} greedy");
    }
}

#[test]
#[ignore = "needs Qwen3.5-0.8B's snapshot and its record"]
fn the_published_hybrid_checkpoint_runs_a_batch_as_its_sequences_alone() {
    let _device = device();
    let (config, weights) = hybrid_checkpoint();
    let record = std::fs::read_to_string(checkpoint_fixtures().join("qwen3.5-0.8b.prompt.json"));
    let record: serde_json::Value = serde_json::from_str(&record.unwrap()).unwrap();
    let whole: Vec<i32> = serde_json::from_value(record["ids"].clone()).unwrap();
    let n = whole.len();
    // The recorded prompt and three pieces of it.
    let prompts = [
        whole.clone(),
        whole[..7].to_vec(),
        whole[n / 3..].to_vec(),
        whole[n / 2..n / 2 + 40].to_vec(),
    ];
    let lengths: Vec<usize> = prompts.iter().map(Vec::len).collect();
    let taken = 48;
    for (dtype, bound) in [(DType::F32, 1e-5), (DType::BF16, 5e-2)] {
        let model = Decoder::from_safetensors(&config, &weights, dtype).unwrap();
        let own: Vec<Taken> = prompts.iter().map(|p| alone(&model, p, taken)).collect();
        let report = |way: &str, seen: &[Taken]| {
            for (i, (own, among)) in own.iter().zip(seen).enumerate() {
                let what = format!("{dtype:?} {way} {i}");
                let (diff, scale, same) = held_to(&what, own, among, bound);
                eprintln!("{what}: {same} of {taken} tokens, logits {diff:.3e} of {scale:.3}");
                assert!(dtype != DType::F32 || same == taken, "{what}: {same}");
            }
        };
        // Together from the prompts on, run in one pass, through the cache.
        let packed = row_of(&prompts.concat());
        let (hidden, mut cache) = model.prefill_each(&packed, &lengths).unwrap();
        let last = lasts(&hidden, &lengths);
        let mut seen = vec![Taken::default(); 4];
        let first = take(&model, &last, &[0, 1, 2, 3], &mut seen);
        let mut next = first;
        for _ in 1..taken {
            let hidden = model.step(&row_of(&next), &mut cache).unwrap();
            next = take(&model, &hidden, &[0, 1, 2, 3], &mut seen);
        }
        report("prompts together", &seen);
        // Each prompt run by itself, then at a fixed capacity, replayed where the device replays,
        // each in another row than its own, one row empty, and the third coming when the others
        // have run 10 steps.
        let mut seen = vec![Taken::default(); 4];
        let begun: Vec<_> = (0..4)
            .map(|i| {
                let (hidden, cache) = model.prefill(&ids(&prompts[i..i + 1])).unwrap();
                let last = lasts(&hidden.squeeze(0).unwrap(), &lengths[i..i + 1]);
                (cache, row_of(&take(&model, &last, &[i], &mut seen)))
            })
            .collect();
        let capacity = n + taken + 3;
        let mut stepper = Stepper::new(StepOptions::default().with_replay(true));
        let none = model.empty(5).unwrap();
        let none = model.step_state(&none, &row_of(&[0; 5]), capacity).unwrap();
        let mut state = State::new(none);
        let begin = |i: usize| model.step_state(&begun[i].0, &begun[i].1, capacity);
        for (row, i) in [(3, 0), (0, 1), (2, 3)] {
            state = stepper.put(state, row, &begin(i).unwrap()).unwrap();
        }
        let who = [Some(1), None, Some(3), Some(0), None];
        state = fixed_steps(&model, &mut stepper, state, &who, 10, &mut seen);
        state = stepper.put(state, 1, &begin(2).unwrap()).unwrap();
        let who = [Some(1), Some(2), Some(3), Some(0), None];
        let state = fixed_steps(&model, &mut stepper, state, &who, taken - 11, &mut seen);
        // The third is behind by 10, and goes on alone, out of the batch's state.
        let mut aside = model.cache(state.tensors(), &[1]).unwrap();
        let mut next = state[0].to_i32().unwrap()[1..2].to_vec();
        while seen[2].tokens.len() < taken {
            let hidden = model.step(&row_of(&next), &mut aside).unwrap();
            next = take(&model, &hidden, &[2], &mut seen);
        }
        report("prompts alone", &seen);
        assert_eq!(stepper.recorded(), usize::from(stepper.replays()));
    }
}
