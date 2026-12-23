//! A decoder-only transformer, the family transformers' Llama, Qwen2 and Qwen3.5 are of: token
//! embeddings, blocks of RMSNorm, a layer that mixes the tokens, RMSNorm and a SwiGLU
//! feed-forward, each added to the residual, then a last RMSNorm and the output layer, its weight
//! the embeddings' where they are tied. What mixes a layer's tokens is attention with rotary
//! positions and grouped key-value heads or, in the hybrid models (Qwen3.5's text part), in three
//! layers of four, linear attention: the gated delta rule after a causal convolution, whose state
//! has one size however long the sequence. A configuration in transformers' `config.json` form
//! says which of the family's choices a checkpoint makes ([`DecoderConfig`]), and the weights load
//! by transformers' names, so a published checkpoint of the family loads unchanged. It is a
//! family, not one model: nothing here is any one checkpoint's. A checkpoint that also sees images
//! or predicts several tokens at once is read for its text alone: the tensors of its vision part
//! (`model.visual.`) and of its multi-token prediction (`mtp.`) are left in the file.
//!
//! Every projection is a [`LoraLinear`], its weight frozen at the dtype the model was loaded in,
//! so that an adapter in PEFT's format goes on any of them by its module path
//! (`model.layers.0.self_attn.q_proj`), and a step trains the adapter alone.
//!
//! The arithmetic is transformers' at the model's dtype. Llama's and Qwen2's RMSNorm normalises in
//! f32, rounds to the input's dtype and then takes the weight; Qwen3.5's stores its weight less 1
//! and rounds once, after the weight. The feed-forward is `down(silu(gate(x)) * up(x))`; attention
//! scales by `1 / sqrt(head_dim)`. The small Llama and Qwen2 the tests draw have every norm's
//! weight at 1, so that the order of the rounding and the weight is held by the published
//! checkpoint's test alone, which is ignored by default.
//!
//! In linear attention two things are not rounded where transformers rounds them, for a model in
//! bf16 or f16: `beta`, the sigmoid of its projection, stays in f32, and so do the queries and keys
//! as the rule normalises them. Whole sequences go through the rule in f32 whatever the model's
//! dtype, their output rounded once: from bf16 inputs its kernels keep intermediates in bf16, which
//! on keys as alike as a trained model's puts the output about 1% from the f32 rule, and two
//! devices apart by half that (`dash_contract::gated_delta::chunk`). A step computes in f32 from
//! any dtype, so that a sequence decoded a token at a time follows the same rule. The f32 kernels
//! take about 3.4 times the bf16 ones' time, 7.3 ms against 2.2 a layer over 16384 tokens of 16
//! heads of 128 on an RTX 5070 Ti, and more memory.
//!
//! Two ways to run it: [`Decoder::forward`] over whole sequences, causal, for scoring tokens
//! (a learner recomputing log-probabilities); and [`Decoder::prefill`] then [`Decoder::step`]
//! against a cache of each layer's state, one token a sequence a step, for generating. Both give
//! the hidden states after the last norm; [`Decoder::logits`] and [`Decoder::output_weight`]
//! turn them into scores. Every sequence of a batch has the same length: a batch is one prompt's
//! samples, or prompts of one length. The generation loop, sampling's choices and when to stop
//! are the caller's.

use dash_mag::lora::LoraLinear;
use dash_mag::ops::{
    Activation, AttentionMask, AttentionOptions, CausalConv1dOptions, ChunkGatedDeltaOptions,
    attention, attention_decode, causal_conv1d, causal_conv1d_update, chunk_gated_delta_rule,
    gated_delta_step,
};
use dash_mag::random::Rng;
use dash_mag::rope::Rope;
use dash_mag::{DType, Error, Result, Tensor};

use crate::tensors::{Draw, Init, Reader, Source};

/// What mixes a layer's tokens, transformers' `layer_types`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerType {
    /// `full_attention`: every earlier position, through a cache of keys and values.
    FullAttention,
    /// `linear_attention`: the gated delta rule after a causal convolution, through a state of one
    /// size.
    LinearAttention,
}

/// The widths of the layers of linear attention.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearAttentionConfig {
    /// The heads of the queries and keys. Each serves `value_heads / key_heads` heads of values.
    pub key_heads: usize,
    /// The heads of the values, and of the state.
    pub value_heads: usize,
    /// A query's and a key's features in a head.
    pub key_dim: usize,
    /// A value's features in a head.
    pub value_dim: usize,
    /// The positions the causal convolution sees, the current one included.
    pub conv_kernel: usize,
}

impl LinearAttentionConfig {
    /// The convolution's channels: the queries, the keys and the values of every head.
    fn channels(&self) -> usize {
        2 * self.key_heads * self.key_dim + self.value_heads * self.value_dim
    }
}

/// The family's choices, as transformers' `config.json` gives them for a `llama`, a `qwen2` or a
/// `qwen3_5` checkpoint.
#[derive(Clone, Debug, PartialEq)]
pub struct DecoderConfig {
    pub vocab: usize,
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub rms_eps: f64,
    pub rope_theta: f32,
    /// The positions the rotation holds: a sequence, prompt and generated tokens together, is at
    /// most this long. transformers' `max_position_embeddings`; lower it to hold fewer.
    pub max_positions: usize,
    /// Whether the output layer's weight is the embeddings'.
    pub tie_embeddings: bool,
    /// Whether the query, key and value projections add a bias: Qwen2's do, Llama's only with
    /// `attention_bias`.
    pub qkv_bias: bool,
    /// Whether the output projection of attention adds a bias: `attention_bias`, but for Qwen2,
    /// whose output has none.
    pub o_bias: bool,
    /// What mixes each layer's tokens, one for each of the `layers`.
    pub layer_types: Vec<LayerType>,
    /// The widths of the layers of linear attention; none where there are none.
    pub linear: Option<LinearAttentionConfig>,
    /// How many of a head's features turn with the position, the first ones, in attention:
    /// `head_dim` in most of the family, a quarter of it in Qwen3.5 (`partial_rotary_factor`).
    pub rotary_dim: usize,
    /// Whether attention's queries and keys pass an RMSNorm over each head's features before the
    /// rotation: Qwen3.5's do.
    pub qk_norm: bool,
    /// Whether attention's output is multiplied by the sigmoid of a gate, the second half of a
    /// query projection twice as wide: Qwen3.5's is.
    pub attention_gate: bool,
    /// Whether every norm but linear attention's own holds its weight less 1 and applies it in f32,
    /// before the one rounding: Qwen3.5's do. Otherwise the weight comes after the rounding.
    pub norm_from_one: bool,
}

fn field<'a>(json: &'a serde_json::Value, name: &str) -> Result<&'a serde_json::Value> {
    json.get(name)
        .ok_or_else(|| Error(format!("config.json: no {name}")))
}

fn count(json: &serde_json::Value, name: &str) -> Result<usize> {
    field(json, name)?
        .as_u64()
        .filter(|&n| n > 0)
        .map(|n| n as usize)
        .ok_or_else(|| Error(format!("config.json: {name} is not a count above 0")))
}

fn number(json: &serde_json::Value, name: &str) -> Result<f64> {
    field(json, name)?
        .as_f64()
        .ok_or_else(|| Error(format!("config.json: {name} is not a number")))
}

fn flag(json: &serde_json::Value, name: &str, default: bool) -> Result<bool> {
    match json.get(name) {
        None | Some(serde_json::Value::Null) => Ok(default),
        Some(v) => v
            .as_bool()
            .ok_or_else(|| Error(format!("config.json: {name} is not true or false"))),
    }
}

/// `layer_types`, or where the file gives none, attention in every `full_attention_interval`-th
/// layer, the fourth by default, as transformers fills it in.
fn read_layer_types(json: &serde_json::Value, layers: usize) -> Result<Vec<LayerType>> {
    let Some(types) = json.get("layer_types").filter(|v| !v.is_null()) else {
        let interval = match json.get("full_attention_interval") {
            None => 4,
            Some(_) => count(json, "full_attention_interval")?,
        };
        return Ok((1..=layers)
            .map(|i| match i.is_multiple_of(interval) {
                true => LayerType::FullAttention,
                false => LayerType::LinearAttention,
            })
            .collect());
    };
    let types = types
        .as_array()
        .ok_or_else(|| Error("config.json: layer_types is not a list".into()))?;
    types
        .iter()
        .map(|t| match t.as_str() {
            Some("full_attention") => Ok(LayerType::FullAttention),
            Some("linear_attention") => Ok(LayerType::LinearAttention),
            _ => Err(Error(format!(
                "config.json: a layer of type {t}; full_attention and linear_attention are read"
            ))),
        })
        .collect()
}

impl DecoderConfig {
    /// A configuration from transformers' `config.json` of a `llama`, `qwen2` or `qwen3_5`
    /// checkpoint; of the last, its `text_config`, or a file that is the text part's alone
    /// (`qwen3_5_text`). Refuses what this family does not compute: another `model_type`, an
    /// activation other than SiLU, a scaled rotation (`rope_scaling`), a sliding window in use, a
    /// bias in the feed-forward, a layer type other than [`LayerType`]'s, a `qwen3_5` whose
    /// attention has no gate.
    pub fn from_transformers(text: &str) -> Result<Self> {
        let json: serde_json::Value =
            serde_json::from_str(text).map_err(|e| Error(format!("config.json: {e}")))?;
        let model_type = field(&json, "model_type")?.as_str().unwrap_or_default();
        let nested = model_type == "qwen3_5";
        let (qwen2, hybrid) = match model_type {
            "qwen2" => (true, false),
            "llama" => (false, false),
            "qwen3_5" | "qwen3_5_text" => (false, true),
            other => {
                return Err(Error(format!(
                    "config.json: model_type {other:?}; this family reads llama, qwen2 and qwen3_5"
                )));
            }
        };
        // The file of a model that also sees images holds its text part's as `text_config`, and
        // may say outside it whether the embeddings are tied.
        let tied = flag(&json, "tie_word_embeddings", false)?;
        let json = match nested {
            true => field(&json, "text_config")?.clone(),
            false => json,
        };
        if let Some(act) = json.get("hidden_act").and_then(|v| v.as_str())
            && act != "silu"
        {
            return Err(Error(format!("config.json: hidden_act {act:?}, not silu")));
        }
        if json.get("rope_scaling").is_some_and(|v| !v.is_null()) {
            return Err(Error("config.json: rope_scaling is not read here".into()));
        }
        // transformers 5 writes the rotation as `rope_parameters`, 4 as `rope_theta` alone.
        let rope_parameters = json.get("rope_parameters").filter(|p| !p.is_null());
        let rope_theta = match rope_parameters {
            Some(p) => {
                let kind = p
                    .get("rope_type")
                    .and_then(|v| v.as_str())
                    .unwrap_or("default");
                if kind != "default" {
                    return Err(Error(format!(
                        "config.json: rope_type {kind:?}; only the default rotation is read here"
                    )));
                }
                number(p, "rope_theta")?
            }
            _ => match json.get("rope_theta") {
                None => 10000.0,
                Some(_) => number(&json, "rope_theta")?,
            },
        };
        if flag(&json, "use_sliding_window", false)? {
            return Err(Error(
                "config.json: a sliding window is not run here".into(),
            ));
        }
        if flag(&json, "mlp_bias", false)? {
            return Err(Error("config.json: a bias in the feed-forward".into()));
        }
        let hidden = count(&json, "hidden_size")?;
        let heads = count(&json, "num_attention_heads")?;
        let kv_heads = match json.get("num_key_value_heads") {
            None | Some(serde_json::Value::Null) => heads,
            Some(_) => count(&json, "num_key_value_heads")?,
        };
        let head_dim = match json.get("head_dim") {
            None | Some(serde_json::Value::Null) if hidden.is_multiple_of(heads) => hidden / heads,
            None | Some(serde_json::Value::Null) => {
                return Err(Error(format!(
                    "config.json: no head_dim, and {hidden} features over {heads} heads"
                )));
            }
            Some(_) => count(&json, "head_dim")?,
        };
        let attention_bias = flag(&json, "attention_bias", false)?;
        let layers = count(&json, "num_hidden_layers")?;
        let mut layer_types = vec![LayerType::FullAttention; layers];
        let mut linear = None;
        let mut rotary_dim = head_dim;
        if hybrid {
            // transformers gates attention whatever these say; a file that says otherwise is
            // another model's.
            let gate = json.get("output_gate_type").and_then(|v| v.as_str());
            if !flag(&json, "attn_output_gate", true)?
                || !matches!(gate, None | Some("swish" | "silu"))
            {
                return Err(Error(
                    "config.json: an output gate other than qwen3_5's is not run here".into(),
                ));
            }
            layer_types = read_layer_types(&json, layers)?;
            linear = Some(LinearAttentionConfig {
                key_heads: count(&json, "linear_num_key_heads")?,
                value_heads: count(&json, "linear_num_value_heads")?,
                key_dim: count(&json, "linear_key_head_dim")?,
                value_dim: count(&json, "linear_value_head_dim")?,
                conv_kernel: count(&json, "linear_conv_kernel_dim")?,
            });
            // In the rotation's parameters, or beside them; a quarter where neither says, as in
            // transformers.
            let named = [rope_parameters, Some(&json)].into_iter().flatten();
            let factor = named
                .filter(|j| j.get("partial_rotary_factor").is_some())
                .map(|j| number(j, "partial_rotary_factor"))
                .next()
                .unwrap_or(Ok(0.25))?;
            rotary_dim = (head_dim as f64 * factor) as usize;
        }
        let config = Self {
            vocab: count(&json, "vocab_size")?,
            hidden,
            layers,
            heads,
            kv_heads,
            head_dim,
            intermediate: count(&json, "intermediate_size")?,
            rms_eps: number(&json, "rms_norm_eps")?,
            rope_theta: rope_theta as f32,
            max_positions: count(&json, "max_position_embeddings")?,
            tie_embeddings: flag(&json, "tie_word_embeddings", tied)?,
            // transformers' Qwen2 does not read `attention_bias`: its q, k and v have a bias and
            // its o none, whatever the file says, and so here.
            qkv_bias: qwen2 || attention_bias,
            o_bias: !qwen2 && attention_bias,
            layer_types,
            linear,
            rotary_dim,
            qk_norm: hybrid,
            attention_gate: hybrid,
            norm_from_one: hybrid,
        };
        config.check()?;
        Ok(config)
    }

    fn check(&self) -> Result<()> {
        let counts = [
            ("vocab", self.vocab),
            ("hidden", self.hidden),
            ("layers", self.layers),
            ("heads", self.heads),
            ("kv_heads", self.kv_heads),
            ("head_dim", self.head_dim),
            ("intermediate", self.intermediate),
            ("max_positions", self.max_positions),
            ("rotary_dim", self.rotary_dim),
        ];
        if let Some((name, _)) = counts.iter().find(|(_, n)| *n == 0) {
            return Err(Error(format!("decoder: {name} is 0")));
        }
        if !self.heads.is_multiple_of(self.kv_heads) || !self.head_dim.is_multiple_of(2) {
            return Err(Error(format!(
                "decoder: {} heads over {} key-value heads, of {} features each: the heads must \
                 divide evenly and a head's features be even",
                self.heads, self.kv_heads, self.head_dim
            )));
        }
        if !self.rotary_dim.is_multiple_of(2) || self.rotary_dim > self.head_dim {
            return Err(Error(format!(
                "decoder: a rotation of {} of a head's {} features: an even number of them turn",
                self.rotary_dim, self.head_dim
            )));
        }
        if self.layer_types.len() != self.layers {
            return Err(Error(format!(
                "decoder: {} layer types for {} layers",
                self.layer_types.len(),
                self.layers
            )));
        }
        let Some(l) = &self.linear else {
            return match self.layer_types.contains(&LayerType::LinearAttention) {
                true => Err(Error("decoder: linear attention with no widths".into())),
                false => Ok(()),
            };
        };
        let widths = [l.key_heads, l.value_heads, l.key_dim, l.value_dim];
        if widths.contains(&0) || l.conv_kernel < 2 || !l.value_heads.is_multiple_of(l.key_heads) {
            return Err(Error(format!(
                "decoder: {l:?}: every width above 0, a convolution over 2 positions or more, and \
                 the key heads dividing the value heads evenly"
            )));
        }
        Ok(())
    }
}

/// A projection and its bias, if it has one.
#[derive(Clone, Debug)]
struct Projection {
    linear: LoraLinear,
    bias: Option<Tensor>,
}

impl Projection {
    fn read(
        file: &mut impl Source,
        path: &str,
        inp: usize,
        out: usize,
        bias: bool,
        dtype: DType,
    ) -> Result<Self> {
        let init = Init::Uniform { fan_in: inp };
        let weight = file
            .take(&format!("{path}.weight"), &[out, inp], init)?
            .as_dtype(dtype)?;
        let bias = match bias {
            true => Some(
                file.take(&format!("{path}.bias"), &[out], init)?
                    .as_dtype(dtype)?,
            ),
            false => None,
        };
        Ok(Self {
            linear: LoraLinear::frozen(&weight)?,
            bias,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = self.linear.forward(x)?;
        match &self.bias {
            Some(b) => y.add(b),
            None => Ok(y),
        }
    }
}

/// Attention's projections, and the norms of its queries and keys where the family has them.
#[derive(Clone, Debug)]
struct Attention {
    q: Projection,
    k: Projection,
    v: Projection,
    o: Projection,
    norms: Option<(Tensor, Tensor)>,
}

impl Attention {
    fn read(file: &mut impl Source, path: &str, c: &DecoderConfig, dtype: DType) -> Result<Self> {
        let (d, q, kv) = (c.hidden, c.heads * c.head_dim, c.kv_heads * c.head_dim);
        // The gate is the second half of what the query projection gives each head.
        let queries = if c.attention_gate { 2 * q } else { q };
        let mut read = |name: &str, inp, out, bias| {
            Projection::read(file, &format!("{path}.{name}"), inp, out, bias, dtype)
        };
        let (q, k, v, o) = (
            read("q_proj", d, queries, c.qkv_bias)?,
            read("k_proj", d, kv, c.qkv_bias)?,
            read("v_proj", d, kv, c.qkv_bias)?,
            read("o_proj", q, d, c.o_bias)?,
        );
        let mut norm = |name: &str| {
            Decoder::norm_weight(c, file, &format!("{path}.{name}.weight"), c.head_dim, dtype)
        };
        let norms = match c.qk_norm {
            true => Some((norm("q_norm")?, norm("k_norm")?)),
            false => None,
        };
        Ok(Self { q, k, v, o, norms })
    }
}

/// Linear attention's projections and weights.
#[derive(Clone, Debug)]
struct LinearAttention {
    /// The queries, the keys and the values, side by side.
    qkv: Projection,
    /// `[C, K]`.
    conv: Tensor,
    /// The output's gate.
    z: Projection,
    /// What `beta` is the sigmoid of.
    b: Projection,
    /// What the decay is made from, with the next two.
    a: Projection,
    /// `-exp(A_log)`, f32.
    decay: Tensor,
    /// f32.
    dt_bias: Tensor,
    /// Over a head's values, its weight as it is whatever `norm_from_one` says.
    norm: Tensor,
    out: Projection,
}

impl LinearAttention {
    fn read(
        file: &mut impl Source,
        path: &str,
        d: usize,
        l: &LinearAttentionConfig,
        dtype: DType,
    ) -> Result<Self> {
        let (channels, values) = (l.channels(), l.value_heads * l.value_dim);
        // At the model's dtype first, as transformers holds them.
        let mut take = |name: &str, shape: &[usize], init| {
            file.take(&format!("{path}.{name}"), shape, init)?
                .as_dtype(dtype)
        };
        let a_log = take("A_log", &[l.value_heads], Init::Zeros)?;
        let dt_bias = take("dt_bias", &[l.value_heads], Init::Ones)?;
        let norm = take("norm.weight", &[l.value_dim], Init::Ones)?;
        let fan_in = l.conv_kernel;
        let conv = take(
            "conv1d.weight",
            &[channels, 1, l.conv_kernel],
            Init::Uniform { fan_in },
        )?;
        let mut read = |name: &str, inp, out| {
            Projection::read(file, &format!("{path}.{name}"), inp, out, false, dtype)
        };
        Ok(Self {
            qkv: read("in_proj_qkv", d, channels)?,
            conv: conv.squeeze(1)?,
            z: read("in_proj_z", d, values)?,
            b: read("in_proj_b", d, l.value_heads)?,
            a: read("in_proj_a", d, l.value_heads)?,
            decay: a_log.as_dtype(DType::F32)?.exp()?.neg()?,
            dt_bias: dt_bias.as_dtype(DType::F32)?,
            norm,
            out: read("out_proj", values, d)?,
        })
    }
}

/// What mixes a block's tokens.
#[derive(Clone, Debug)]
enum Mixer {
    Attention(Box<Attention>),
    Linear(Box<LinearAttention>),
}

/// One block: the tokens mixed and the feed-forward, each after its norm and added to the
/// residual. The norms' weights are as [`Decoder::norm_weight`] gives them.
#[derive(Clone, Debug)]
struct Block {
    input_norm: Tensor,
    mixer: Mixer,
    post_norm: Tensor,
    gate: Projection,
    up: Projection,
    down: Projection,
}

/// A block's projections by their names in it, in the model's order, borrowed as `$r` says.
macro_rules! projections {
    ($block:expr, $($r:tt)+) => {{
        let block = $block;
        let mut out = match $($r)+ block.mixer {
            Mixer::Attention(m) => vec![
                ("self_attn.q_proj", $($r)+ m.q),
                ("self_attn.k_proj", $($r)+ m.k),
                ("self_attn.v_proj", $($r)+ m.v),
                ("self_attn.o_proj", $($r)+ m.o),
            ],
            Mixer::Linear(m) => vec![
                ("linear_attn.in_proj_qkv", $($r)+ m.qkv),
                ("linear_attn.in_proj_z", $($r)+ m.z),
                ("linear_attn.in_proj_b", $($r)+ m.b),
                ("linear_attn.in_proj_a", $($r)+ m.a),
                ("linear_attn.out_proj", $($r)+ m.out),
            ],
        };
        out.push(("mlp.gate_proj", $($r)+ block.gate));
        out.push(("mlp.up_proj", $($r)+ block.up));
        out.push(("mlp.down_proj", $($r)+ block.down));
        out
    }};
}

/// One layer's state after the positions run so far.
#[derive(Clone, Debug)]
enum LayerState {
    /// Every position's keys and values, `[B, S, Hkv, D]` each, at the model's dtype.
    Attention { keys: Tensor, values: Tensor },
    /// The convolution's last inputs, `[B, K - 1, C]`, and the rule's state, `[B, H, Dk, Dv]`,
    /// f32 both.
    Linear { conv: Tensor, delta: Tensor },
}

impl LayerState {
    /// Its two tensors, the sequences along the first axis of each.
    fn tensors(&self) -> [&Tensor; 2] {
        match self {
            LayerState::Attention { keys, values } => [keys, values],
            LayerState::Linear { conv, delta } => [conv, delta],
        }
    }
}

/// Every block's state for the `S` positions run so far: attention's keys and values, which grow
/// with them, and linear attention's two states, which do not.
#[derive(Clone, Debug)]
pub struct Cache {
    layers: Vec<LayerState>,
    len: usize,
}

impl Cache {
    /// The positions it holds: the next token is at this one.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The sequences it holds.
    fn rows(&self) -> Option<usize> {
        self.layers.first().map(|l| l.tensors()[0].shape()[0])
    }
}

/// A layer's state as a step reads it ([`Decoder::block_step`]): attention's as the function that
/// puts a token's key and value, `[B, 1, Hkv, D]` each, with those held, and gives them all.
enum Held<'a, W> {
    Attention(W),
    Linear(&'a Tensor, &'a Tensor),
}

/// What attention reads ([`Decoder::heads`]).
struct Heads {
    queries: Tensor,
    keys: Tensor,
    values: Tensor,
    gate: Option<Tensor>,
}

/// What the gated delta rule reads ([`Decoder::rule`]).
struct Rule {
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
}

/// `[lead.., heads * d]`, in whatever shape its elements lie, as `[lead.., heads, d]`.
fn split_heads(t: &Tensor, lead: &[isize], heads: usize, d: usize) -> Result<Tensor> {
    t.reshape(&[lead, &[heads as isize, d as isize]].concat())
}

/// The rule's options: queries and keys normalised to unit length.
fn rule_options() -> ChunkGatedDeltaOptions {
    ChunkGatedDeltaOptions::default().with_qk_l2norm(true)
}

/// The convolution's options: SiLU after it.
fn conv_options() -> CausalConv1dOptions {
    CausalConv1dOptions::default().with_activation(Activation::Silu)
}

/// A decoder of the family, its weights at one dtype.
#[derive(Clone, Debug)]
pub struct Decoder {
    config: DecoderConfig,
    dtype: DType,
    embed: Tensor,
    blocks: Vec<Block>,
    norm: Tensor,
    /// `[V, D]`; `None` where it is the embeddings'.
    output: Option<Tensor>,
    rope: Rope,
}

impl Decoder {
    /// The decoder `config` describes, from a checkpoint's safetensors, every weight cast to
    /// `dtype` (a bf16 checkpoint at bf16 keeps its bits), as strictly as this crate reads. The
    /// names are transformers' for a text model (`model.layers.`) or for the text part of one that
    /// also sees images (`model.language_model.layers.`), whichever the file has. The tensors of
    /// the vision part (`model.visual.`) and of multi-token prediction (`mtp.`) are passed over;
    /// any other that names no parameter is refused.
    pub fn from_safetensors(config: &DecoderConfig, bytes: &[u8], dtype: DType) -> Result<Self> {
        let mut file = Reader::new(bytes)?;
        file.pass_over(&["model.visual.", "mtp."]);
        let nested = "model.language_model";
        let root = match file.names().iter().any(|n| n.starts_with(nested)) {
            true => nested,
            false => "model",
        };
        let model = Self::build(config, &mut file, root, dtype)?;
        file.finish()?;
        Ok(model)
    }

    /// The decoder `config` describes, every weight drawn from `rng` (uniform in
    /// `±1/sqrt(fan_in)`, a norm's at 1, and linear attention's decay from an `A_log` of 0 and a
    /// `dt_bias` of 1), at `dtype`.
    pub fn init(config: &DecoderConfig, rng: &mut Rng, dtype: DType) -> Result<Self> {
        Self::build(config, &mut Draw(rng), "model", dtype)
    }

    /// The weight of a norm but linear attention's own, as [`Decoder::rms_norm`] takes it: where
    /// the file holds it less 1, the whole weight, in f32.
    fn norm_weight(
        config: &DecoderConfig,
        file: &mut impl Source,
        name: &str,
        n: usize,
        dtype: DType,
    ) -> Result<Tensor> {
        match config.norm_from_one {
            true => file
                .take(name, &[n], Init::Zeros)?
                .as_dtype(dtype)?
                .as_dtype(DType::F32)?
                .add_scalar(1.0),
            false => file.take(name, &[n], Init::Ones)?.as_dtype(dtype),
        }
    }

    /// The model of `file`, whose names start with `root`.
    fn build(
        config: &DecoderConfig,
        file: &mut impl Source,
        root: &str,
        dtype: DType,
    ) -> Result<Self> {
        config.check()?;
        if !matches!(dtype, DType::F32 | DType::BF16 | DType::F16) {
            return Err(Error(format!("decoder: weights of {dtype:?}")));
        }
        let c = config;
        let d = c.hidden;
        let embed = file
            .take(
                &format!("{root}.embed_tokens.weight"),
                &[c.vocab, d],
                Init::Uniform { fan_in: d },
            )?
            .as_dtype(dtype)?;
        let mut blocks = Vec::with_capacity(c.layers);
        for (i, kind) in c.layer_types.iter().enumerate() {
            let at = format!("{root}.layers.{i}");
            let norm = |file: &mut _, name: &str| {
                Self::norm_weight(c, file, &format!("{at}.{name}.weight"), d, dtype)
            };
            let mlp = |file: &mut _, name: &str, inp, out| {
                Projection::read(file, &format!("{at}.mlp.{name}"), inp, out, false, dtype)
            };
            let input_norm = norm(file, "input_layernorm")?;
            let mixer = match (kind, &c.linear) {
                (LayerType::LinearAttention, Some(l)) => {
                    let path = format!("{at}.linear_attn");
                    Mixer::Linear(Box::new(LinearAttention::read(file, &path, d, l, dtype)?))
                }
                _ => {
                    let path = format!("{at}.self_attn");
                    Mixer::Attention(Box::new(Attention::read(file, &path, c, dtype)?))
                }
            };
            blocks.push(Block {
                input_norm,
                mixer,
                post_norm: norm(file, "post_attention_layernorm")?,
                gate: mlp(file, "gate_proj", d, c.intermediate)?,
                up: mlp(file, "up_proj", d, c.intermediate)?,
                down: mlp(file, "down_proj", c.intermediate, d)?,
            });
        }
        let final_norm = Self::norm_weight(c, file, &format!("{root}.norm.weight"), d, dtype)?;
        let output = match c.tie_embeddings {
            true => None,
            false => Some(
                file.take("lm_head.weight", &[c.vocab, d], Init::Uniform { fan_in: d })?
                    .as_dtype(dtype)?,
            ),
        };
        Ok(Self {
            config: config.clone(),
            dtype,
            embed,
            blocks,
            norm: final_norm,
            output,
            rope: Rope::new(c.rotary_dim, c.rope_theta, c.max_positions, dtype)?,
        })
    }

    pub fn config(&self) -> &DecoderConfig {
        &self.config
    }

    /// The dtype of its weights and activations.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// The output layer's weight, `[V, D]`: the embeddings' where they are tied. For
    /// [`dash_mag::ops::chosen_logprob`], which takes the hidden states and this.
    pub fn output_weight(&self) -> &Tensor {
        self.output.as_ref().unwrap_or(&self.embed)
    }

    /// Every projection, with its PEFT module path in the text model alone (`model.layers.`,
    /// whatever names the file had), in the model's order: for
    /// [`dash_mag::lora::PeftAdapter::apply`] and [`dash_mag::lora::set_adapter`].
    pub fn linears_mut(&mut self) -> Vec<(String, &mut LoraLinear)> {
        let blocks = self.blocks.iter_mut().enumerate();
        blocks
            .flat_map(|(i, b)| {
                projections!(b, &mut)
                    .into_iter()
                    .map(move |(name, p)| (format!("model.layers.{i}.{name}"), &mut p.linear))
            })
            .collect()
    }

    /// Every projection, with its PEFT module path, in the model's order: for
    /// [`dash_mag::lora::PeftAdapter::from_layers`].
    pub fn linears(&self) -> Vec<(String, &LoraLinear)> {
        let blocks = self.blocks.iter().enumerate();
        blocks
            .flat_map(|(i, b)| {
                projections!(b, &)
                    .into_iter()
                    .map(move |(name, p)| (format!("model.layers.{i}.{name}"), &p.linear))
            })
            .collect()
    }

    /// The factors of every projection's chosen adapter, `a` then `b` of each, in the order of
    /// [`Decoder::linears`]; a projection running its base alone has none. For
    /// [`dash_mag::vjp`]'s primals, put back with [`Decoder::set_factors`].
    pub fn factors(&self) -> Vec<Tensor> {
        self.linears()
            .into_iter()
            .filter_map(|(_, l)| l.lora())
            .flat_map(|lora| [lora.a.clone(), lora.b.clone()])
            .collect()
    }

    /// Puts `values`, in the order of [`Decoder::factors`], into the chosen adapters. Refuses
    /// another number of tensors, or one of another shape, and then changes nothing.
    pub fn set_factors(&mut self, values: &[Tensor]) -> Result<()> {
        let mut layers: Vec<&mut LoraLinear> = self
            .linears_mut()
            .into_iter()
            .map(|(_, l)| l)
            .filter(|l| l.lora().is_some())
            .collect();
        if values.len() != 2 * layers.len() {
            return Err(Error(format!(
                "set_factors: {} tensors for {} adapters",
                values.len(),
                layers.len()
            )));
        }
        for (layer, pair) in layers.iter().zip(values.as_chunks::<2>().0) {
            let lora = layer.lora().expect("chosen");
            let same = |t: &Tensor, f: &Tensor| t.shape() == f.shape() && t.dtype() == f.dtype();
            if !same(&pair[0], &lora.a) || !same(&pair[1], &lora.b) {
                return Err(Error(format!(
                    "set_factors: {:?} {:?} and {:?} {:?} for factors {:?} {:?} and {:?} {:?}",
                    pair[0].shape(),
                    pair[0].dtype(),
                    pair[1].shape(),
                    pair[1].dtype(),
                    lora.a.shape(),
                    lora.a.dtype(),
                    lora.b.shape(),
                    lora.b.dtype()
                )));
            }
        }
        for (layer, pair) in layers.iter_mut().zip(values.as_chunks::<2>().0) {
            layer.set_factors(pair[0].clone(), pair[1].clone())?;
        }
        Ok(())
    }

    /// RMSNorm in f32 to the input's dtype: as transformers' Llama and Qwen2 compute it, rounded
    /// before the weight; as its Qwen3.5 does, after, the weight from [`Decoder::norm_weight`].
    fn rms_norm(&self, x: &Tensor, weight: &Tensor) -> Result<Tensor> {
        let eps = self.config.rms_eps;
        match self.config.norm_from_one {
            true => x.rms_norm(Some(weight), eps)?.as_dtype(x.dtype()),
            false => x.rms_norm(None, eps)?.as_dtype(x.dtype())?.mul(weight),
        }
    }

    /// What attention starts from, of `h` `[lead.., D]`: the queries `[lead.., Hq, D]`, the keys
    /// and values `[lead.., Hkv, D]`, normalised where the family does and not yet turned, and the
    /// output's gate, before its sigmoid, in the queries' shape.
    fn heads(&self, m: &Attention, h: &Tensor, lead: &[isize]) -> Result<Heads> {
        let c = &self.config;
        let d = c.head_dim;
        let queries = m.q.forward(h)?;
        let (queries, gate) = match c.attention_gate {
            true => {
                let both = split_heads(&queries, lead, c.heads, 2 * d)?;
                (both.slice(-1, 0..d)?, Some(both.slice(-1, d..2 * d)?))
            }
            false => (split_heads(&queries, lead, c.heads, d)?, None),
        };
        let keys = split_heads(&m.k.forward(h)?, lead, c.kv_heads, d)?;
        let values = split_heads(&m.v.forward(h)?, lead, c.kv_heads, d)?;
        let (queries, keys) = match &m.norms {
            Some((q, k)) => (self.rms_norm(&queries, q)?, self.rms_norm(&keys, k)?),
            None => (queries, keys),
        };
        Ok(Heads {
            queries,
            keys,
            values,
            gate,
        })
    }

    /// Attention's output `[lead.., Hq, D]` through its gate and its projection, `[lead.., D]`.
    fn attended(
        &self,
        m: &Attention,
        out: &Tensor,
        gate: Option<&Tensor>,
        lead: &[isize],
    ) -> Result<Tensor> {
        let joined = [lead, &[-1]].concat();
        match gate {
            Some(gate) => m.o.forward(&out.mul(&gate.sigmoid()?)?.reshape(&joined)?),
            None => m.o.forward(&out.reshape(&joined)?),
        }
    }

    /// What the gated delta rule reads: of `h` `[lead.., D]` and the convolution's output `qkv`
    /// `[lead.., C]`, the queries, keys and values `[lead.., H, ..]`, a key head repeated for each
    /// value head it serves, and the decay's log and `beta`, `[lead.., H]` f32.
    fn rule(&self, m: &LinearAttention, h: &Tensor, qkv: &Tensor, lead: &[isize]) -> Result<Rule> {
        let l = self.config.linear.as_ref().expect("checked");
        let keys = l.key_heads * l.key_dim;
        let parts = qkv.split_at(&[keys, 2 * keys], -1)?;
        let repeated = |t: &Tensor| -> Result<Tensor> {
            let once = split_heads(t, lead, l.key_heads, l.key_dim)?;
            if l.value_heads == l.key_heads {
                return Ok(once);
            }
            let once = once.expand_dims(-2)?;
            let mut shape = once.shape();
            let at = shape.len() - 2;
            shape[at] = l.value_heads / l.key_heads;
            split_heads(&once.broadcast_to(&shape)?, lead, l.value_heads, l.key_dim)
        };
        let wide = |t: Tensor| t.as_dtype(DType::F32);
        let g = wide(m.a.forward(h)?)?.add(&m.dt_bias)?.softplus()?;
        Ok(Rule {
            q: repeated(&parts[0])?,
            k: repeated(&parts[1])?,
            v: split_heads(&parts[2], lead, l.value_heads, l.value_dim)?,
            g: g.mul(&m.decay)?,
            beta: wide(m.b.forward(h)?)?.sigmoid()?,
        })
    }

    /// The rule's output `[lead.., H, Dv]` normalised over each head, through its gate, and
    /// projected, `[lead.., D]`. As transformers rounds it: the norm, then its weight, then the
    /// product with the gate's SiLU, taken in f32.
    fn ruled(
        &self,
        m: &LinearAttention,
        h: &Tensor,
        out: &Tensor,
        lead: &[isize],
    ) -> Result<Tensor> {
        let normed = out
            .rms_norm(None, self.config.rms_eps)?
            .as_dtype(self.dtype)?
            .mul(&m.norm)?;
        let l = self.config.linear.as_ref().expect("checked");
        let gate = split_heads(&m.z.forward(h)?, lead, l.value_heads, l.value_dim)?;
        let gate = gate.as_dtype(DType::F32)?.silu()?;
        let gated = normed.as_dtype(DType::F32)?.mul(&gate)?;
        let joined = [lead, &[-1]].concat();
        m.out
            .forward(&gated.as_dtype(self.dtype)?.reshape(&joined)?)
    }

    fn embed(&self, ids: &Tensor) -> Result<Tensor> {
        if !matches!(ids.dtype(), DType::I32 | DType::I64) {
            return Err(Error(format!("decoder: token ids of {:?}", ids.dtype())));
        }
        self.embed.take(ids, 0)
    }

    fn feed_forward(&self, b: &Block, x: &Tensor) -> Result<Tensor> {
        let h = self.rms_norm(x, &b.post_norm)?;
        let gated = b.gate.forward(&h)?.silu()?.mul(&b.up.forward(&h)?)?;
        x.add(&b.down.forward(&gated)?)
    }

    /// The hidden states after the last norm, `[B, T, D]`, of token ids `[B, T]` (integer), each
    /// position seeing itself and those before it. A token id at or past the vocabulary is the
    /// caller's to avoid: no id is read to check it, and the embeddings' lookup of one out of
    /// range is the side's, as not every side checks it.
    pub fn forward(&self, ids: &Tensor) -> Result<Tensor> {
        Ok(self.run(ids, false)?.0)
    }

    /// [`Decoder::forward`] over a prompt, `[B, T]`, keeping each layer's state: the hidden
    /// states `[B, T, D]` and the cache, from which [`Decoder::step`] goes on.
    pub fn prefill(&self, ids: &Tensor) -> Result<(Tensor, Cache)> {
        let (hidden, cache) = self.run(ids, true)?;
        Ok((hidden, cache.expect("kept")))
    }

    fn run(&self, ids: &Tensor, keep: bool) -> Result<(Tensor, Option<Cache>)> {
        let shape = ids.shape();
        if shape.len() != 2
            || shape[0] == 0
            || shape[1] == 0
            || shape[1] > self.config.max_positions
        {
            return Err(Error(format!(
                "decoder: token ids {shape:?}, [B, T] with B at least 1 and T from 1 to {}",
                self.config.max_positions
            )));
        }
        let lead = [shape[0] as isize, shape[1] as isize];
        let positions = 0..shape[1];
        let mut x = self
            .embed(&ids.reshape(&[-1])?)?
            .reshape(&[lead[0], lead[1], -1])?;
        let mut layers = Vec::with_capacity(if keep { self.blocks.len() } else { 0 });
        for block in &self.blocks {
            let h = self.rms_norm(&x, &block.input_norm)?;
            let (mixed, state) = match &block.mixer {
                Mixer::Attention(m) => {
                    let heads = self.heads(m, &h, &lead)?;
                    let q = self.rope.apply_range(&heads.queries, positions.clone())?;
                    let keys = self.rope.apply_range(&heads.keys, positions.clone())?;
                    let values = heads.values;
                    let causal = AttentionOptions::causal();
                    let out = attention(&q, &keys, &values, &AttentionMask::None, causal)?;
                    let out = self.attended(m, &out, heads.gate.as_ref(), &lead)?;
                    (out, keep.then_some(LayerState::Attention { keys, values }))
                }
                Mixer::Linear(m) => {
                    let options = conv_options().with_final_state(keep);
                    let qkv = m.qkv.forward(&h)?;
                    let (qkv, conv) = causal_conv1d(&qkv, &m.conv, None, None, None, options)?;
                    let r = self.rule(m, &h, &qkv, &lead)?;
                    // In f32 whatever the model's dtype: the module's description says why.
                    let (out, delta) = chunk_gated_delta_rule(
                        &r.q.as_dtype(DType::F32)?,
                        &r.k.as_dtype(DType::F32)?,
                        &r.v.as_dtype(DType::F32)?,
                        &r.g,
                        &r.beta,
                        None,
                        None,
                        rule_options().with_final_state(keep),
                    )?;
                    let out = self.ruled(m, &h, &out.as_dtype(self.dtype)?, &lead)?;
                    let state = conv.zip(delta);
                    let state = state.map(|(conv, delta)| LayerState::Linear { conv, delta });
                    (out, state)
                }
            };
            x = self.feed_forward(block, &x.add(&mixed)?)?;
            layers.extend(state);
        }
        let hidden = self.rms_norm(&x, &self.norm)?;
        let cache = keep.then_some(Cache {
            layers,
            len: shape[1],
        });
        Ok((hidden, cache))
    }

    /// Whether `state` is what `block` leaves after `len` positions of `rows` sequences.
    fn fits(&self, block: &Block, state: &LayerState, rows: usize, len: usize) -> bool {
        let c = &self.config;
        let (dtype, shapes) = match (&block.mixer, state, &c.linear) {
            (Mixer::Attention(_), LayerState::Attention { .. }, _) => {
                let shape = vec![rows, len, c.kv_heads, c.head_dim];
                (self.dtype, [shape.clone(), shape])
            }
            (Mixer::Linear(_), LayerState::Linear { .. }, Some(l)) => {
                let conv = vec![rows, l.conv_kernel - 1, l.channels()];
                let delta = vec![rows, l.value_heads, l.key_dim, l.value_dim];
                (DType::F32, [conv, delta])
            }
            _ => return false,
        };
        let mut held = state.tensors().into_iter().zip(shapes);
        held.all(|(t, shape)| t.dtype() == dtype && t.shape() == shape)
    }

    /// One token a sequence through `block`, `x` `[B, D]` at `positions` `[B]`: its output and the
    /// block's next state. `lengths` says how many of the keys each sequence holds, its token's
    /// own included, or none where it is all of them.
    fn block_step<W>(
        &self,
        block: &Block,
        x: &Tensor,
        positions: &Tensor,
        lengths: Option<&Tensor>,
        state: Held<'_, W>,
    ) -> Result<(Tensor, LayerState)>
    where
        W: FnOnce(&Tensor, &Tensor) -> Result<(Tensor, Tensor)>,
    {
        let lead = [x.shape()[0] as isize];
        let h = self.rms_norm(x, &block.input_norm)?;
        let (mixed, state) = match (&block.mixer, state) {
            (Mixer::Attention(m), Held::Attention(put)) => {
                let heads = self.heads(m, &h, &lead)?;
                let q = self.rope.apply_at(&heads.queries, positions)?;
                let k = self.rope.apply_at(&heads.keys, positions)?;
                let (keys, values) = put(&k.expand_dims(1)?, &heads.values.expand_dims(1)?)?;
                let options = AttentionOptions::default();
                let out = attention_decode(&q, &keys, &values, lengths, options)?;
                let out = self.attended(m, &out, heads.gate.as_ref(), &lead)?;
                (out, LayerState::Attention { keys, values })
            }
            (Mixer::Linear(m), Held::Linear(conv, delta)) => {
                let qkv = m.qkv.forward(&h)?;
                let options = conv_options().into();
                let (qkv, conv) = causal_conv1d_update(&qkv, &m.conv, None, conv, options)?;
                let r = self.rule(m, &h, &qkv, &lead)?;
                let options = rule_options().into();
                let (out, delta) =
                    gated_delta_step(&r.q, &r.k, &r.v, &r.g, &r.beta, delta, None, options)?;
                let out = self.ruled(m, &h, &out, &lead)?;
                (out, LayerState::Linear { conv, delta })
            }
            _ => return Err(Error("decoder: a state of another kind of layer".into())),
        };
        Ok((self.feed_forward(block, &x.add(&mixed)?)?, state))
    }

    /// One token a sequence, `tokens` `[B]` (integer), at the cache's next position: its hidden
    /// state after the last norm, `[B, D]`, and each layer's state in the cache moved on by it: its
    /// keys and values added, linear attention's states replaced. The cache is
    /// changed only once the step has run: one that errs leaves it as it was.
    pub fn step(&self, tokens: &Tensor, cache: &mut Cache) -> Result<Tensor> {
        let shape = tokens.shape();
        let batch = cache.rows();
        if shape.len() != 1 || Some(shape[0]) != batch || cache.layers.len() != self.blocks.len() {
            return Err(Error(format!(
                "decoder: tokens {shape:?} against a cache of {batch:?} sequences and {} blocks",
                cache.layers.len()
            )));
        }
        let mut held = self.blocks.iter().zip(&cache.layers);
        if !held.all(|(block, state)| self.fits(block, state, shape[0], cache.len)) {
            return Err(Error(format!(
                "decoder: a cache not of this model's: {:?} of {} positions, for {:?} key-value \
                 heads of {} features",
                self.dtype, cache.len, self.config.kv_heads, self.config.head_dim
            )));
        }
        if cache.len >= self.config.max_positions {
            return Err(Error(format!(
                "decoder: position {} past the {} the rotation holds",
                cache.len, self.config.max_positions
            )));
        }
        let positions = Tensor::from_i32(&vec![cache.len as i32; shape[0]], &[shape[0]])?;
        let mut x = self.embed(tokens)?;
        let mut grown = Vec::with_capacity(self.blocks.len());
        for (block, state) in self.blocks.iter().zip(&cache.layers) {
            let [first, second] = state.tensors();
            let held = match state {
                LayerState::Attention { .. } => Held::Attention(|k: &Tensor, v: &Tensor| {
                    let keys = Tensor::concat(&[first, k], 1)?;
                    Ok((keys, Tensor::concat(&[second, v], 1)?))
                }),
                LayerState::Linear { .. } => Held::Linear(first, second),
            };
            let (out, state) = self.block_step(block, &x, &positions, None, held)?;
            x = out;
            grown.push(state);
        }
        let hidden = self.rms_norm(&x, &self.norm)?;
        cache.layers = grown;
        cache.len += 1;
        Ok(hidden)
    }

    /// The state of a decoding step at a fixed capacity, for [`dash_mag::step::Stepper`], which
    /// can record a step and replay it only while its tensors keep their shapes: `tokens` `[B]`
    /// (integer, the next token of each sequence), the positions they are at `[B]` (i32, the
    /// cache's length), each block's two tensors, which are attention's keys then values
    /// `[B, capacity, Hkv, D]` (the cache's, the rest zeros) or linear attention's convolution
    /// state then the rule's (the cache's), and the logits `[B, V]` (zeros, until a step writes
    /// them). A sequence holds at most `capacity` positions, at most the rotation's.
    pub fn step_state(
        &self,
        cache: &Cache,
        tokens: &Tensor,
        capacity: usize,
    ) -> Result<Vec<Tensor>> {
        let batch = cache.rows();
        if tokens.shape() != [batch.unwrap_or(0)] || cache.layers.len() != self.blocks.len() {
            return Err(Error(format!(
                "step_state: tokens {:?} against a cache of {batch:?} sequences",
                tokens.shape()
            )));
        }
        if capacity <= cache.len || capacity > self.config.max_positions {
            return Err(Error(format!(
                "step_state: a capacity of {capacity} for {} positions held, at most {}",
                cache.len, self.config.max_positions
            )));
        }
        let rows = tokens.shape()[0];
        let mut state = vec![
            tokens.as_dtype(DType::I32)?,
            Tensor::from_i32(&vec![cache.len as i32; rows], &[rows])?,
        ];
        for layer in &cache.layers {
            for t in layer.tensors() {
                state.push(match layer {
                    LayerState::Attention { .. } => t.pad(1, 0, capacity - cache.len, 0.0)?,
                    LayerState::Linear { .. } => t.clone(),
                });
            }
        }
        state.push(Tensor::zeros(&[rows, self.config.vocab], self.dtype)?);
        Ok(state)
    }

    /// One decoding step from a [`Decoder::step_state`] to the next: each sequence's token run at
    /// its position, its keys and values written there, linear attention's states moved on by it,
    /// the positions one further and the
    /// logits of the tokens' successors in the last place; the tokens are given back as they
    /// were, for the caller to replace with those it draws. A function of its tensors alone, so
    /// that a [`dash_mag::step::Stepper`] may record it once and replay it: no value is read to
    /// the host, and the weights are read where they are (after changing an adapter, reset the
    /// stepper). A sequence past its capacity is the caller's to stop: nothing here reads the
    /// positions to check them. Each is held from 0 to `capacity - 1` instead, so that a sequence
    /// run past its capacity gives a wrong answer in its own buffer, its last place written over,
    /// and never writes outside the cache's tensors or into another sequence's. Keys of a
    /// capacity past the rotation's positions are refused, from their shape.
    pub fn step_tensors(&self, state: Vec<Tensor>) -> Result<Vec<Tensor>> {
        if state.len() != 3 + 2 * self.blocks.len() {
            return Err(Error(format!(
                "step_tensors: {} tensors, for {} blocks",
                state.len(),
                self.blocks.len()
            )));
        }
        // The capacity is the keys' own second axis, known without reading a value; with no layer
        // of attention the rotation's positions are all that bounds a sequence.
        let attends = |b: &Block| matches!(b.mixer, Mixer::Attention(_));
        let keys = self.blocks.iter().position(attends);
        let capacity = match keys.map(|i| state[2 + 2 * i].shape()) {
            None => self.config.max_positions,
            Some(shape) if shape.len() == 4 => shape[1],
            Some(_) => 0,
        };
        if capacity == 0 || capacity > self.config.max_positions {
            return Err(Error(format!(
                "step_tensors: keys of a capacity of {capacity}, from 1 to the {} positions the \
                 rotation holds",
                self.config.max_positions
            )));
        }
        let mut state = state.into_iter();
        let tokens = state.next().expect("counted");
        let positions = state.next().expect("counted");
        let rows = tokens.shape()[0];
        let b = rows as isize;
        let c = &self.config;
        // Each position held from 0 to the capacity's last: a sequence run past its capacity
        // writes over its own last place, never outside the cache's tensors, and reads the
        // rotation's table within it. Two operations more, replayed as the rest are.
        let held = positions
            .as_dtype(DType::F32)?
            .clip(0.0, (capacity - 1) as f64)?;
        let positions = held.as_dtype(DType::I32)?;
        let lengths = held.add_scalar(1.0)?.as_dtype(DType::I32)?;
        let at = positions
            .reshape(&[b, 1, 1, 1])?
            .broadcast_to(&[rows, 1, c.kv_heads, c.head_dim])?;
        let mut x = self.embed(&tokens)?;
        let mut next = vec![tokens, lengths.clone()];
        for block in &self.blocks {
            let first = state.next().expect("counted");
            let second = state.next().expect("counted");
            let (conv, delta);
            let held = match block.mixer {
                Mixer::Attention(_) => Held::Attention(|k: &Tensor, v: &Tensor| {
                    let keys = first.put_along_axis_owned(&at, k, 1)?;
                    Ok((keys, second.put_along_axis_owned(&at, v, 1)?))
                }),
                Mixer::Linear(_) => {
                    (conv, delta) = (first, second);
                    Held::Linear(&conv, &delta)
                }
            };
            let (out, state) = self.block_step(block, &x, &positions, Some(&lengths), held)?;
            x = out;
            next.extend(state.tensors().map(Tensor::clone));
        }
        let hidden = self.rms_norm(&x, &self.norm)?;
        next.push(self.logits(&hidden)?);
        Ok(next)
    }

    /// The scores over the vocabulary of hidden states `[.., D]`: `[.., V]`, at the model's
    /// dtype, as transformers' `lm_head` gives them.
    pub fn logits(&self, hidden: &Tensor) -> Result<Tensor> {
        hidden.matmul(&self.output_weight().t()?)
    }
}
