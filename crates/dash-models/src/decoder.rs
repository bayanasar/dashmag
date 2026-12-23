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
//! What is called Qwen3.5 here is every checkpoint whose `model_type` is `qwen3_5`, by whatever
//! name it was published: Qwen3.5 of 0.8, 2, 4, 9 and 27 billion parameters, and Qwen3.6-27B and
//! Qwen3.8-27B, which have Qwen3.5-27B's text configuration and names of tensors. The mixtures of
//! experts published beside them (`qwen3_5_moe`) are refused.
//!
//! Every projection is a [`LoraLinear`], its weight frozen at the dtype the model was loaded in,
//! so that an adapter in PEFT's format goes on any of them by its module path
//! (`model.layers.0.self_attn.q_proj`), and a step trains the adapter alone; or, where the
//! checkpoint packs it in 4 bits ([`crate::checkpoint`]), a packed weight, with no adapter.
//!
//! The arithmetic is transformers' at the model's dtype. Llama's and Qwen2's RMSNorm normalises in
//! f32, rounds to the input's dtype and then takes the weight; Qwen3.5's stores its weight less 1
//! and rounds once, after the weight. The feed-forward is `down(silu(gate(x)) * up(x))`; attention
//! scales by `1 / sqrt(head_dim)`. The small Llama and Qwen2 the tests draw have every norm's
//! weight at 1, so that the order of the rounding and the weight is held by the published
//! checkpoint's test alone, which is ignored by default. Qwen3.5's, and the gated norm's after
//! the rule, are held bit by bit to what those modules of the small hybrid gave in transformers.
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
//! turn them into scores. The generation loop, sampling's choices, which sequences share a batch
//! and when each stops are the caller's.
//!
//! # Sequences that come and go
//!
//! The sequences of a batch need not have one length. [`Decoder::prefill_each`] runs prompts of
//! any lengths end to end, [`Decoder::extend`] several tokens a sequence from where each stands,
//! and [`Decoder::step`] each sequence's next token at its own position. Between two steps
//! [`Cache::select`] takes sequences out, or copies one, and [`Cache::join`] puts them together:
//! a layer's state, linear attention's included, is one row a sequence, and none is computed
//! again. For a step that is recorded and replayed ([`Decoder::step_state`]) the number of rows is
//! fixed, and a sequence takes the row of one that went.
//!
//! ```
//! use dash_mag::ops::{SampleOptions, sample_each};
//! use dash_mag::random::Rng;
//! use dash_mag::{DType, Tensor};
//! use dash_models::decoder::{Cache, Decoder, DecoderConfig};
//!
//! # fn main() -> dash_mag::Result<()> {
//! let config = r#"{"model_type": "llama", "hidden_act": "silu", "hidden_size": 16,
//!     "intermediate_size": 24, "max_position_embeddings": 64, "num_attention_heads": 2,
//!     "num_hidden_layers": 2, "num_key_value_heads": 1, "rms_norm_eps": 1e-06,
//!     "rope_theta": 10000.0, "tie_word_embeddings": true, "vocab_size": 32}"#;
//! let config = DecoderConfig::from_transformers(config)?;
//! let model = Decoder::init(&config, &mut Rng::new(1), DType::F32)?;
//! let ints = |v: &[i32]| Tensor::from_i32(v, &[v.len()]);
//! // Two prompts, of three tokens and of one, and the hidden state at the last token of each.
//! let (hidden, mut cache) = model.prefill_each(&ints(&[5, 9, 2, 7])?, &[3, 1])?;
//! let mut last = hidden.take(&ints(&[2, 3])?, 0)?;
//! // Each draws with a seed of its own, at the position of the token drawn.
//! let mut seeds = vec![11, 12];
//! let draw = |last: &Tensor, cache: &Cache, seeds: &[u64]| {
//!     let rows = seeds.iter().zip(cache.lengths());
//!     let options = rows.map(|(&seed, &at)| SampleOptions {
//!         temperature: 0.7,
//!         seed,
//!         offset: at as u64,
//!         ..SampleOptions::default()
//!     });
//!     let options: Vec<_> = options.collect();
//!     Ok::<_, dash_mag::Error>(sample_each(&model.logits(last)?, &options)?.tokens)
//! };
//! for _ in 0..2 {
//!     let next = draw(&last, &cache, &seeds)?;
//!     last = model.step(&next, &mut cache)?;
//! }
//! assert_eq!(cache.lengths(), [5, 3]);
//! // The first leaves; another comes, its prompt run by itself.
//! let (hidden, new) = model.prefill_each(&ints(&[1, 2, 3, 4])?, &[4])?;
//! cache = Cache::join(&[&cache.select(&[1])?, &new])?;
//! last = Tensor::concat(&[&last.slice(0, 1..2)?, &hidden.slice(0, 3..4)?], 0)?;
//! seeds = vec![12, 13];
//! let next = draw(&last, &cache, &seeds)?;
//! model.step(&next, &mut cache)?;
//! assert_eq!(cache.lengths(), [4, 5]);
//! # Ok(())
//! # }
//! ```
//!
//! What shares a batch with a sequence moves its results by rounding alone, since a matrix product
//! over other shapes adds in another order. In f32 every greedy token of the tests is the one the
//! sequence takes by itself, on Flex and on CUDA, the 48 of Qwen3.5-0.8B after prompts of 7 to 110
//! tokens among them, and the logits are within 1.0e-4 of 32. In bf16 its logits lie an eighth
//! apart at that size, so that the two likeliest tokens may tie or be one step apart, and a
//! sequence may then take the other of the two and go another way from there: of four sequences
//! whose prompts ran in one pass, two did on Flex (after 13 tokens and after 34) and one on CUDA
//! (after 2). On CUDA two things move the bits. One is running prompts in one pass: with each
//! prompt run by itself and the states put together, the 48 steps gave the bits the four have
//! alone. The other is attention's decoding kernel, which divides the keys by the number of rows:
//! on an RTX 5070 Ti a sequence of that model beside 3, 7, 15 and 31 others kept its own bits up to
//! 280, 141, 72 and 36 keys, and no further. On Flex the steps move them at any length. What a
//! request draws with a seed of its own depends on its seed and position alone, but it draws over
//! those logits: in f32 on CUDA 16 requests drew the tokens they draw alone, 96 each, among one
//! another and taken up again after 32 by a prompt run; in bf16 5 of them parted among the others,
//! the first after 15 tokens, and 7 when taken up again.

use dash_mag::lora::LoraLinear;
use dash_mag::ops::{
    Activation, AttentionMask, AttentionOptions, CausalConv1dOptions, ChunkGatedDeltaOptions,
    QuantizedWeight, attention, attention_decode, causal_conv1d, causal_conv1d_update,
    chunk_gated_delta_rule, gated_delta_step, quantized_linear,
};
use dash_mag::random::Rng;
use dash_mag::rope::Rope;
use dash_mag::{DType, Error, Result, Tensor};

use crate::checkpoint::Checkpoint;
use crate::tensors::{Draw, Init, Reader, Source, Weight};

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
    pub(crate) fn channels(&self) -> usize {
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

/// Past any decoder of this family: a file that says more is refused before a list is made of them.
const MOST_LAYERS: usize = 1 << 16;
/// The most features of a token a projection reads or writes, and the largest vocabulary: the
/// elements of a matrix between two such, and their bytes, do not wrap.
const MOST_FEATURES: usize = 1 << 30;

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
        if layers > MOST_LAYERS {
            return Err(Error(format!("config.json: {layers} layers")));
        }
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

    pub(crate) fn check(&self) -> Result<()> {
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
        if !(self.rope_theta.is_finite() && self.rope_theta > 0.0)
            || !(self.rms_eps.is_finite() && self.rms_eps >= 0.0)
        {
            return Err(Error(format!(
                "decoder: a rotation of base {} and norms with {} added give no numbers",
                self.rope_theta, self.rms_eps
            )));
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
        for width in [self.vocab, self.hidden, self.intermediate] {
            fit(width, &[])?;
        }
        // The queries and, in one projection with them, the gate.
        fit(0, &[(self.heads, self.head_dim, 2)])?;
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
        let products = [(l.key_heads, l.key_dim, 2), (l.value_heads, l.value_dim, 1)];
        fit(l.conv_kernel, &products)
    }
}

/// Refuses features of a token that no memory holds: `alone` of them, or the sum of the products
/// `(heads, features, times)`, past [`MOST_FEATURES`].
fn fit(alone: usize, products: &[(usize, usize, usize)]) -> Result<()> {
    let product = |&(heads, features, times): &(usize, usize, usize)| {
        heads.checked_mul(features)?.checked_mul(times)
    };
    let mut sum = products.iter().map(product);
    let sum = sum.try_fold(0usize, |all, n| all.checked_add(n?));
    match sum {
        Some(sum) if alone.max(sum) <= MOST_FEATURES => Ok(()),
        _ => Err(Error(format!(
            "decoder: {alone} features, or heads by features {products:?}: more than \
             {MOST_FEATURES} of a token"
        ))),
    }
}

/// A projection's weight: dense, adapters over it, or packed in 4 bits, with none.
// Each is a few handles.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug)]
enum Linear {
    Dense(LoraLinear),
    Packed(Box<QuantizedWeight>),
}

/// A projection and its bias, if it has one.
#[derive(Clone, Debug)]
struct Projection {
    linear: Linear,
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
        let linear = match file.take_weight(path, inp, out, init, dtype)? {
            Weight::Dense(weight) => Linear::Dense(LoraLinear::frozen(&weight)?),
            Weight::Packed(weight) => Linear::Packed(weight),
        };
        let bias = match bias {
            true => Some(file.take_as(&format!("{path}.bias"), &[out], init, dtype)?),
            false => None,
        };
        Ok(Self { linear, bias })
    }

    /// The layer adapters go on: none over a packed weight.
    fn lora(&self) -> Option<&LoraLinear> {
        match &self.linear {
            Linear::Dense(linear) => Some(linear),
            Linear::Packed(_) => None,
        }
    }

    fn lora_mut(&mut self) -> Option<&mut LoraLinear> {
        match &mut self.linear {
            Linear::Dense(linear) => Some(linear),
            Linear::Packed(_) => None,
        }
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = match &self.linear {
            Linear::Dense(linear) => linear.forward(x)?,
            Linear::Packed(weight) => return quantized_linear(x, weight, self.bias.as_ref()),
        };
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
            file.take_as(&format!("{path}.{name}"), shape, init, dtype)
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

    fn kind(&self) -> LayerType {
        match self {
            LayerState::Attention { .. } => LayerType::FullAttention,
            LayerState::Linear { .. } => LayerType::LinearAttention,
        }
    }

    /// A state of this kind of `first` and `second`, in [`LayerState::tensors`]' order.
    fn with(&self, first: Tensor, second: Tensor) -> Self {
        match self {
            LayerState::Attention { .. } => LayerState::Attention {
                keys: first,
                values: second,
            },
            LayerState::Linear { .. } => LayerState::Linear {
                conv: first,
                delta: second,
            },
        }
    }

    /// Its two tensors through `f`.
    fn each(&self, f: impl Fn(&Tensor) -> Result<Tensor>) -> Result<Self> {
        let [first, second] = self.tensors();
        Ok(self.with(f(first)?, f(second)?))
    }
}

/// Every block's state for the sequences run so far, one a row: attention's keys and values, which
/// grow with them, and linear attention's two states, which do not. The rows may be of unequal
/// length. Each is its own: [`Cache::select`] takes rows out, in any order, a row named twice
/// copied, and [`Cache::join`] puts them together again, computing nothing of what they hold.
#[derive(Clone, Debug)]
pub struct Cache {
    /// Attention's `[B, S, Hkv, D]` with `S` the longest row's length, at least 1; what a shorter
    /// row has past its own length is read by nothing.
    layers: Vec<LayerState>,
    lengths: Vec<usize>,
}

impl Cache {
    /// The positions the longest of its sequences holds.
    pub fn len(&self) -> usize {
        self.lengths.iter().copied().max().unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The positions each of its sequences holds: the next token of each is at this one.
    pub fn lengths(&self) -> &[usize] {
        &self.lengths
    }

    /// The sequences it holds.
    pub fn rows(&self) -> usize {
        self.lengths.len()
    }

    /// The positions its keys have room for.
    fn room(&self) -> usize {
        self.len().max(1)
    }

    /// The sequences at `rows`, in that order, in a cache of their own: to take some out, to go on
    /// without some, or, naming one twice, to copy it, as for prompts that share a prefix. The
    /// keys and values are cut to the longest left. This cache is not changed.
    pub fn select(&self, rows: &[usize]) -> Result<Cache> {
        if rows.is_empty() || rows.iter().any(|&r| r >= self.rows()) {
            return Err(Error(format!(
                "Cache::select: rows {rows:?} of {}",
                self.rows()
            )));
        }
        let lengths: Vec<usize> = rows.iter().map(|&r| self.lengths[r]).collect();
        let room = lengths.iter().copied().max().unwrap_or(0).max(1);
        let at: Vec<i32> = rows.iter().map(|&r| r as i32).collect();
        let at = Tensor::from_i32(&at, &[at.len()])?;
        let layers = self.layers.iter().map(|layer| {
            layer.each(|t| match layer {
                LayerState::Attention { .. } => t.slice(1, 0..room)?.take(&at, 0),
                LayerState::Linear { .. } => t.take(&at, 0),
            })
        });
        Ok(Cache {
            layers: layers.collect::<Result<_>>()?,
            lengths,
        })
    }

    /// The sequences of `caches`, those of the first before those of the second, in one cache.
    /// All are of one model. They are not changed.
    pub fn join(caches: &[&Cache]) -> Result<Cache> {
        let Some(first) = caches.first() else {
            return Err(Error("Cache::join: no cache".into()));
        };
        let of_one_model = |c: &&Cache| {
            let mut pairs = first.layers.iter().zip(&c.layers);
            c.layers.len() == first.layers.len() && pairs.all(|(a, b)| a.kind() == b.kind())
        };
        if !caches.iter().all(of_one_model) {
            return Err(Error("Cache::join: caches of different models".into()));
        }
        let room = caches.iter().map(|c| c.room()).max().expect("one");
        let layers = (0..first.layers.len()).map(|i| {
            let mut parts = [Vec::new(), Vec::new()];
            for cache in caches {
                let layer = &cache.layers[i];
                let more = match layer {
                    LayerState::Attention { .. } => room - cache.room(),
                    LayerState::Linear { .. } => 0,
                };
                for (part, t) in parts.iter_mut().zip(layer.tensors()) {
                    part.push(widened(t, more)?);
                }
            }
            let [a, b] = parts.map(|p| Tensor::concat(&p.iter().collect::<Vec<_>>(), 0));
            Ok(first.layers[i].with(a?, b?))
        });
        Ok(Cache {
            layers: layers.collect::<Result<_>>()?,
            lengths: caches.iter().flat_map(|c| c.lengths.clone()).collect(),
        })
    }
}

/// `t` `[B, S, ..]` with `more` positions of zeros after its own.
fn widened(t: &Tensor, more: usize) -> Result<Tensor> {
    match more {
        0 => Ok(t.clone()),
        _ => t.pad(1, 0, more, 0.0),
    }
}

/// How several tokens a sequence lie end to end, and where they go in a cache
/// ([`Decoder::extend`]).
struct Packing {
    /// Each token's position in its sequence, `[N]`.
    positions: Tensor,
    /// Where each sequence's tokens start, `[B + 1]`.
    tokens: Tensor,
    /// Where each sequence's keys start among those the tokens see, `[B + 1]`.
    keys: Tensor,
    /// Those keys, and the cache's after the run row by row: places in the cache's keys of every
    /// row end to end, then the tokens' own, then one of zeros. The first is none where the tokens'
    /// own are all there are, the cache's rows then empty and left out.
    seen: Option<Tensor>,
    grown: Tensor,
    /// The positions a row of the cache has room for after the run.
    room: usize,
}

impl Packing {
    fn new(held: &[usize], room: usize, counts: &[usize]) -> Result<Self> {
        let fresh = held.iter().all(|&l| l == 0);
        let tokens: usize = counts.iter().sum();
        // Where the tokens' own keys start in the places, and the one of zeros.
        let own = if fresh { 0 } else { held.len() * room };
        let zero = own + tokens;
        let grown_room = held.iter().zip(counts).map(|(l, n)| l + n).max();
        let grown_room = grown_room.unwrap_or(0).max(1);
        let (mut positions, mut seen, mut grown) = (Vec::new(), Vec::new(), Vec::new());
        let (mut starts, mut key_starts) = (vec![0], vec![0]);
        let mut at = own;
        for (row, (&held, &count)) in held.iter().zip(counts).enumerate() {
            let places = (row * room..row * room + held).chain(at..at + count);
            if count > 0 {
                seen.extend(places.clone());
            }
            grown.extend(places.chain(std::iter::repeat(zero)).take(grown_room));
            positions.extend(held..held + count);
            at += count;
            starts.push(positions.len());
            key_starts.push(seen.len());
        }
        let ints = |v: &[usize]| {
            let v: Vec<i32> = v.iter().map(|&x| x as i32).collect();
            Tensor::from_i32(&v, &[v.len()])
        };
        Ok(Self {
            positions: ints(&positions)?,
            tokens: ints(&starts)?,
            keys: ints(&key_starts)?,
            seen: match fresh {
                true => None,
                false => Some(ints(&seen)?),
            },
            grown: ints(&grown)?,
            room: grown_room,
        })
    }

    /// From the cache's keys (or values) `[B, S, Hkv, D]` and the tokens' own `[1, N, Hkv, D]`:
    /// those the tokens see, `[1, K, Hkv, D]`, and the cache's after them.
    fn put(&self, held: &Tensor, own: &Tensor) -> Result<(Tensor, Tensor)> {
        let shape = held.shape();
        let (b, h, d) = (shape[0] as isize, shape[2] as isize, shape[3] as isize);
        let zero = Tensor::zeros(&[1, shape[2], shape[3]], held.dtype())?;
        let flat = own.squeeze(0)?;
        let places = match self.seen {
            None => Tensor::concat(&[&flat, &zero], 0)?,
            Some(_) => Tensor::concat(&[&held.reshape(&[-1, h, d])?, &flat, &zero], 0)?,
        };
        let seen = match &self.seen {
            None => own.clone(),
            Some(seen) => places.take(seen, 0)?.expand_dims(0)?,
        };
        let grown = places.take(&self.grown, 0)?;
        Ok((seen, grown.reshape(&[b, self.room as isize, h, d])?))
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

/// What the names of a checkpoint's text model start with, among `names`: transformers' for a
/// model of text alone, or for the text part of one that also sees images.
pub(crate) fn text_root<'a>(names: impl IntoIterator<Item = &'a str>) -> &'static str {
    let nested = "model.language_model";
    match names.into_iter().any(|n| n.starts_with(nested)) {
        true => nested,
        false => "model",
    }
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
        Self::read(config, Reader::new(bytes)?, dtype)
    }

    /// The decoder `config` describes, from a checkpoint on disk, in one file or in shards: each
    /// tensor read, sent to the device and dropped in turn, so that the host holds one at a time
    /// ([`crate::checkpoint`]). As [`Decoder::from_safetensors`] reads it, the same bits, and as
    /// strictly; a projection the files hold packed in 4 bits stays packed, read as
    /// [`Checkpoint::with_gptq`] says, and runs through [`dash_mag::ops::quantized_linear`] with
    /// activations at `dtype`. A packed projection takes no adapter.
    pub fn from_checkpoint(
        config: &DecoderConfig,
        files: &Checkpoint,
        dtype: DType,
    ) -> Result<Self> {
        Self::read(config, Reader::on_disk(files), dtype)
    }

    /// The model of `file`, whole: its text part, under whichever names the file has.
    fn read(config: &DecoderConfig, mut file: Reader, dtype: DType) -> Result<Self> {
        file.pass_over(&["model.visual.", "mtp."]);
        let root = text_root(file.names());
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
                .take_as(name, &[n], Init::Zeros, dtype)?
                .as_dtype(DType::F32)?
                .add_scalar(1.0),
            false => file.take_as(name, &[n], Init::Ones, dtype),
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
        let table = |file: &mut dyn Source, name: &str| -> Result<Tensor> {
            file.take_as(name, &[c.vocab, d], Init::Uniform { fan_in: d }, dtype)
        };
        let embed = table(file, &format!("{root}.embed_tokens.weight"))?;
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
            false => Some(table(file, "lm_head.weight")?),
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

    /// Every dense projection (one packed in 4 bits takes no adapter), with its PEFT module path in
    /// the text model alone (`model.layers.`, whatever names the file had), in the model's order:
    /// for [`dash_mag::lora::PeftAdapter::apply`] and [`dash_mag::lora::set_adapter`].
    pub fn linears_mut(&mut self) -> Vec<(String, &mut LoraLinear)> {
        let blocks = self.blocks.iter_mut().enumerate();
        blocks
            .flat_map(|(i, b)| {
                projections!(b, &mut)
                    .into_iter()
                    .filter_map(move |(name, p)| {
                        Some((format!("model.layers.{i}.{name}"), p.lora_mut()?))
                    })
            })
            .collect()
    }

    /// Every dense projection, with its PEFT module path, in the model's order, as
    /// [`Decoder::linears_mut`] gives them: for [`dash_mag::lora::PeftAdapter::from_layers`].
    pub fn linears(&self) -> Vec<(String, &LoraLinear)> {
        let blocks = self.blocks.iter().enumerate();
        blocks
            .flat_map(|(i, b)| {
                projections!(b, &).into_iter().filter_map(move |(name, p)| {
                    Some((format!("model.layers.{i}.{name}"), p.lora()?))
                })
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
        let l = self.config.linear.as_ref().expect("checked");
        let gate = split_heads(&m.z.forward(h)?, lead, l.value_heads, l.value_dim)?;
        let joined = [lead, &[-1]].concat();
        m.out.forward(&self.gated(m, out, &gate)?.reshape(&joined)?)
    }

    /// `out` normalised and through its gate, both `[lead.., H, Dv]` at the model's dtype.
    fn gated(&self, m: &LinearAttention, out: &Tensor, gate: &Tensor) -> Result<Tensor> {
        let normed = out
            .rms_norm(None, self.config.rms_eps)?
            .as_dtype(self.dtype)?
            .mul(&m.norm)?;
        let gate = gate.as_dtype(DType::F32)?.silu()?;
        let gated = normed.as_dtype(DType::F32)?.mul(&gate)?;
        gated.as_dtype(self.dtype)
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
    /// states `[B, T, D]` and the cache, from which [`Decoder::step`] goes on. For prompts of
    /// unequal length, [`Decoder::prefill_each`].
    pub fn prefill(&self, ids: &Tensor) -> Result<(Tensor, Cache)> {
        let (hidden, layers) = self.run(ids, true)?;
        let shape = ids.shape();
        let lengths = vec![shape[1]; shape[0]];
        Ok((hidden, Cache { layers, lengths }))
    }

    /// Prompts of any lengths in one run, with no padding computed: `ids` `[N]` (integer) holds
    /// them end to end, `lengths[b]` tokens of row `b`, none in a row to be filled later. The
    /// hidden states `[N, D]`, in the tokens' order, and the cache. [`Decoder::extend`] from
    /// [`Decoder::empty`], whose words on token ids and on numbers past the dtype hold here.
    pub fn prefill_each(&self, ids: &Tensor, lengths: &[usize]) -> Result<(Tensor, Cache)> {
        let mut cache = self.empty(lengths.len())?;
        let hidden = self.extend(ids, lengths, &mut cache)?;
        Ok((hidden, cache))
    }

    /// The cache of `rows` sequences that hold nothing yet.
    pub fn empty(&self, rows: usize) -> Result<Cache> {
        if rows == 0 {
            return Err(Error("decoder: a cache of no sequence".into()));
        }
        let c = &self.config;
        let layers = self
            .blocks
            .iter()
            .map(|block| match (&block.mixer, &c.linear) {
                (Mixer::Linear(_), Some(l)) => Ok(LayerState::Linear {
                    conv: Tensor::zeros(&[rows, l.conv_kernel - 1, l.channels()], DType::F32)?,
                    delta: Tensor::zeros(
                        &[rows, l.value_heads, l.key_dim, l.value_dim],
                        DType::F32,
                    )?,
                }),
                _ => {
                    let keys = Tensor::zeros(&[rows, 1, c.kv_heads, c.head_dim], self.dtype)?;
                    let values = keys.clone();
                    Ok(LayerState::Attention { keys, values })
                }
            });
        Ok(Cache {
            layers: layers.collect::<Result<_>>()?,
            lengths: vec![0; rows],
        })
    }

    /// Several tokens a sequence, from where each stands: `ids` `[N]` (integer) holds them end to
    /// end, `counts[b]` of row `b` of the cache, which may be none (the row is then left as it
    /// is). The hidden states `[N, D]`, in the tokens' order; the cache holds the tokens after. A
    /// sequence's new prompt after a copied prefix, or a long prompt a piece at a time between the
    /// other sequences' steps. The cache is changed only once the run is through. As for
    /// [`Decoder::forward`], no token id is read to check it.
    ///
    /// The sequences of one call are apart as long as their numbers are finite. One whose
    /// activations pass the dtype's largest (f16's is 65504; bf16 reaches as far as f32) gives
    /// the others of the call NaN too, in their states as in their hidden states: attention
    /// multiplies the packed sequences' values together, another's by a probability of 0, and 0
    /// times infinity is NaN. A sequence read by itself, and then joined, is out of its reach.
    ///
    /// Where attention has no kernel for the dtype (f32 on CUDA; every dtype on Flex) it holds the
    /// scores of each head for every token of the run against every key: a long prompt then goes a
    /// piece at a time. In bf16 on CUDA a prompt of 32768 tokens runs whole on a card of 16 GB, to
    /// the same bits as in pieces of 4096.
    pub fn extend(&self, ids: &Tensor, counts: &[usize], cache: &mut Cache) -> Result<Tensor> {
        let tokens = counts.iter().try_fold(0usize, |all, &n| all.checked_add(n));
        let tokens = tokens.filter(|&n| n > 0 && ids.shape() == [n]);
        let Some(tokens) = tokens.filter(|_| counts.len() == cache.rows()) else {
            return Err(Error(format!(
                "decoder: token ids {:?} for {counts:?} tokens of {} sequences, against a cache \
                 of {}",
                ids.shape(),
                counts.len(),
                cache.rows()
            )));
        };
        self.check_cache(cache)?;
        let lengths = cache.lengths.iter().zip(counts).map(|(l, n)| l + n);
        let lengths: Vec<usize> = lengths.collect();
        let longest = lengths.iter().copied().max().unwrap_or(0);
        if longest > self.config.max_positions {
            return Err(Error(format!(
                "decoder: a sequence of {longest} positions, past the {} the rotation holds",
                self.config.max_positions
            )));
        }
        let packing = Packing::new(&cache.lengths, cache.room(), counts)?;
        let lead = [1, tokens as isize];
        let mut x = self.embed(ids)?.expand_dims(0)?;
        let mut grown = Vec::with_capacity(self.blocks.len());
        for (block, state) in self.blocks.iter().zip(&cache.layers) {
            let h = self.rms_norm(&x, &block.input_norm)?;
            let (mixed, state) = match (&block.mixer, state) {
                (Mixer::Attention(m), LayerState::Attention { keys, values }) => {
                    let heads = self.heads(m, &h, &lead)?;
                    let turned = |t: &Tensor| {
                        let turned = self.rope.apply_at(&t.squeeze(0)?, &packing.positions)?;
                        turned.expand_dims(0)
                    };
                    let q = turned(&heads.queries)?;
                    let (k, keys) = packing.put(keys, &turned(&heads.keys)?)?;
                    let (v, values) = packing.put(values, &heads.values)?;
                    let own = AttentionMask::Packed {
                        cu_seqlens_q: packing.tokens.clone(),
                        cu_seqlens_k: packing.keys.clone(),
                    };
                    let out = attention(&q, &k, &v, &own, AttentionOptions::causal())?;
                    let out = self.attended(m, &out, heads.gate.as_ref(), &lead)?;
                    (out, LayerState::Attention { keys, values })
                }
                (Mixer::Linear(m), LayerState::Linear { conv, delta }) => {
                    let from = Some((conv, delta, &packing.tokens));
                    let (out, state) = self.linear(m, &h, &lead, from, true)?;
                    (out, state.expect("asked for"))
                }
                _ => return Err(Error("decoder: a state of another kind of layer".into())),
            };
            x = self.feed_forward(block, &x.add(&mixed)?)?;
            grown.push(state);
        }
        let hidden = self.rms_norm(&x, &self.norm)?.squeeze(0)?;
        cache.layers = grown;
        cache.lengths = lengths;
        Ok(hidden)
    }

    /// Linear attention over `h` `[lead.., D]`, whole sequences or, `from` their states and
    /// offsets, sequences end to end: its output, and the states after where `keep` asks.
    fn linear(
        &self,
        m: &LinearAttention,
        h: &Tensor,
        lead: &[isize],
        from: Option<(&Tensor, &Tensor, &Tensor)>,
        keep: bool,
    ) -> Result<(Tensor, Option<LayerState>)> {
        let (conv, delta, offsets) = match from {
            Some((conv, delta, offsets)) => (Some(conv), Some(delta), Some(offsets)),
            None => (None, None, None),
        };
        let options = conv_options().with_final_state(keep);
        let qkv = m.qkv.forward(h)?;
        let (qkv, conv) = causal_conv1d(&qkv, &m.conv, None, conv, offsets, options)?;
        let r = self.rule(m, h, &qkv, lead)?;
        // In f32 whatever the model's dtype: the module's description says why.
        let (out, delta) = chunk_gated_delta_rule(
            &r.q.as_dtype(DType::F32)?,
            &r.k.as_dtype(DType::F32)?,
            &r.v.as_dtype(DType::F32)?,
            &r.g,
            &r.beta,
            delta,
            offsets,
            rule_options().with_final_state(keep),
        )?;
        let out = self.ruled(m, h, &out.as_dtype(self.dtype)?, lead)?;
        let state = conv.zip(delta);
        Ok((
            out,
            state.map(|(conv, delta)| LayerState::Linear { conv, delta }),
        ))
    }

    /// The hidden states `[B, T, D]` of `ids` `[B, T]`, and each block's state where `keep` asks.
    fn run(&self, ids: &Tensor, keep: bool) -> Result<(Tensor, Vec<LayerState>)> {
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
                Mixer::Linear(m) => self.linear(m, &h, &lead, None, keep)?,
            };
            x = self.feed_forward(block, &x.add(&mixed)?)?;
            layers.extend(state);
        }
        Ok((self.rms_norm(&x, &self.norm)?, layers))
    }

    /// Refuses a cache that is not of this model's.
    fn check_cache(&self, cache: &Cache) -> Result<()> {
        let mut held = self.blocks.iter().zip(&cache.layers);
        let fits = |(block, state)| self.fits(block, state, cache.rows(), cache.room());
        if cache.layers.len() != self.blocks.len() || !held.all(fits) {
            return Err(Error(format!(
                "decoder: a cache not of this model's: {:?} of {} blocks, {:?} positions, for \
                 {:?} key-value heads of {} features",
                self.dtype,
                cache.layers.len(),
                cache.lengths,
                self.config.kv_heads,
                self.config.head_dim
            )));
        }
        Ok(())
    }

    /// Whether `state` is what `block` leaves for `rows` sequences, with room for `room` positions.
    fn fits(&self, block: &Block, state: &LayerState, rows: usize, room: usize) -> bool {
        let c = &self.config;
        let (dtype, shapes) = match (&block.mixer, state, &c.linear) {
            (Mixer::Attention(_), LayerState::Attention { .. }, _) => {
                let shape = vec![rows, room, c.kv_heads, c.head_dim];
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

    /// One token a sequence, `tokens` `[B]` (integer), each at its own sequence's next position:
    /// its hidden state after the last norm, `[B, D]`, and each layer's state in the cache moved on
    /// by it: its keys and values added, linear attention's states replaced. The cache is changed
    /// only once the step has run: one that errs leaves it as it was. As for
    /// [`Decoder::forward`], no token id is read to check it.
    pub fn step(&self, tokens: &Tensor, cache: &mut Cache) -> Result<Tensor> {
        let rows = cache.rows();
        if tokens.shape() != [rows] {
            return Err(Error(format!(
                "decoder: tokens {:?} against a cache of {rows} sequences",
                tokens.shape()
            )));
        }
        self.check_cache(cache)?;
        let longest = cache.len();
        if longest >= self.config.max_positions {
            return Err(Error(format!(
                "decoder: position {longest} past the {} the rotation holds",
                self.config.max_positions
            )));
        }
        let ints = |v: Vec<i32>| Tensor::from_i32(&v, &[rows]);
        let held = cache.lengths.iter().map(|&l| l as i32);
        let positions = ints(held.clone().collect())?;
        // Sequences of one length take their keys at the end; others each at its own.
        let even = longest > 0 && cache.lengths.iter().all(|&l| l == longest);
        let (at, lengths) = match even {
            true => (None, None),
            false => {
                let shape = [rows, 1, self.config.kv_heads, self.config.head_dim];
                let at = positions.reshape(&[-1, 1, 1, 1])?.broadcast_to(&shape)?;
                (Some(at), Some(ints(held.map(|l| l + 1).collect())?))
            }
        };
        let more = longest + 1 - cache.room();
        let put = |held: &Tensor, own: &Tensor| match &at {
            None => Tensor::concat(&[held, own], 1),
            Some(at) => widened(held, more)?.put_along_axis_owned(at, own, 1),
        };
        let mut x = self.embed(tokens)?;
        let mut grown = Vec::with_capacity(self.blocks.len());
        for (block, state) in self.blocks.iter().zip(&cache.layers) {
            let [first, second] = state.tensors();
            let held = match state {
                LayerState::Attention { .. } => {
                    Held::Attention(|k: &Tensor, v: &Tensor| Ok((put(first, k)?, put(second, v)?)))
                }
                LayerState::Linear { .. } => Held::Linear(first, second),
            };
            let (out, state) = self.block_step(block, &x, &positions, lengths.as_ref(), held)?;
            x = out;
            grown.push(state);
        }
        let hidden = self.rms_norm(&x, &self.norm)?;
        cache.layers = grown;
        cache.lengths.iter_mut().for_each(|l| *l += 1);
        Ok(hidden)
    }

    /// The state of a decoding step at a fixed capacity, for [`dash_mag::step::Stepper`], which
    /// can record a step and replay it only while its tensors keep their shapes: `tokens` `[B]`
    /// (integer, the next token of each sequence), the positions they are at `[B]` (i32, the
    /// cache's lengths), each block's two tensors, which are attention's keys then values
    /// `[B, capacity, Hkv, D]` (the cache's, the rest zeros) or linear attention's convolution
    /// state then the rule's (the cache's), and the logits `[B, V]` (zeros, until a step writes
    /// them). A sequence holds at most `capacity` positions, at most the rotation's.
    ///
    /// Every tensor's first axis is the sequences', so [`dash_mag::step::Stepper::put`] puts the
    /// state of a sequence that comes in the row of one that went, with nothing recorded again:
    /// `step_state` of a cache of that sequence alone, at the same capacity. [`Decoder::cache`] is
    /// the way back. The number of rows stays what it was recorded with. A row nobody reads costs
    /// what a row in use does, at every step; it computes on whatever it holds, its position
    /// stopping at the capacity, and what it does reaches no other row. [`Decoder::empty`] starts
    /// a batch with no sequence in it.
    pub fn step_state(
        &self,
        cache: &Cache,
        tokens: &Tensor,
        capacity: usize,
    ) -> Result<Vec<Tensor>> {
        let rows = cache.rows();
        if tokens.shape() != [rows] {
            return Err(Error(format!(
                "step_state: tokens {:?} against a cache of {rows} sequences",
                tokens.shape()
            )));
        }
        self.check_cache(cache)?;
        if capacity <= cache.len() || capacity > self.config.max_positions {
            return Err(Error(format!(
                "step_state: a capacity of {capacity} for {} positions held, at most {}",
                cache.len(),
                self.config.max_positions
            )));
        }
        let positions: Vec<i32> = cache.lengths.iter().map(|&l| l as i32).collect();
        let mut state = vec![
            tokens.as_dtype(DType::I32)?,
            Tensor::from_i32(&positions, &[rows])?,
        ];
        for layer in &cache.layers {
            for t in layer.tensors() {
                state.push(match layer {
                    LayerState::Attention { .. } => widened(t, capacity - cache.room())?,
                    LayerState::Linear { .. } => t.clone(),
                });
            }
        }
        state.push(Tensor::zeros(&[rows, self.config.vocab], self.dtype)?);
        Ok(state)
    }

    /// The sequences at `rows` of a [`Decoder::step_state`], or of what [`Decoder::step_tensors`]
    /// made of one, as a cache: to take one out before its row is given to another, to go on with
    /// it elsewhere, or to copy it. Copies, that hold none of the state's buffers. Reads the
    /// positions to the host. The tokens at `state[0]`, not yet run, are not in it. A sequence
    /// that ran past the capacity has lost its last place, which nothing here can tell.
    pub fn cache(&self, state: &[Tensor], rows: &[usize]) -> Result<Cache> {
        if state.len() != 3 + 2 * self.blocks.len() {
            return Err(Error(format!(
                "Decoder::cache: {} tensors, for {} blocks",
                state.len(),
                self.blocks.len()
            )));
        }
        let lengths = state[1].to_i32()?.into_iter().map(|p| p.max(0) as usize);
        let lengths: Vec<usize> = lengths.collect();
        let longest = lengths.iter().copied().max().unwrap_or(0).max(1);
        let pairs = self.blocks.iter().zip(state[2..].as_chunks::<2>().0);
        let layers = pairs.map(|(block, [first, second])| {
            if !matches!(block.mixer, Mixer::Attention(_)) {
                let (conv, delta) = (first.clone(), second.clone());
                return Ok(LayerState::Linear { conv, delta });
            }
            Ok(LayerState::Attention {
                keys: first.slice(1, 0..longest)?,
                values: second.slice(1, 0..longest)?,
            })
        });
        let whole = Cache {
            layers: layers.collect::<Result<_>>()?,
            lengths,
        };
        self.check_cache(&whole)?;
        whole.select(rows)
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
        let [rows] = tokens.shape()[..] else {
            return Err(Error(format!(
                "step_tensors: tokens {:?}, one a sequence",
                tokens.shape()
            )));
        };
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

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::SafeTensors;

    const HYBRID: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/decoder/qwen3_5"
    );

    fn file(name: &str) -> Vec<u8> {
        std::fs::read(format!("{HYBRID}/{name}")).unwrap()
    }

    /// The small hybrid in bf16, and its first layer's linear attention.
    fn hybrid() -> Decoder {
        let config = String::from_utf8(file("config.json")).unwrap();
        let config = DecoderConfig::from_transformers(&config).unwrap();
        Decoder::from_safetensors(&config, &file("model.safetensors"), DType::BF16).unwrap()
    }

    fn linear(model: &Decoder) -> &LinearAttention {
        match &model.blocks[0].mixer {
            Mixer::Linear(m) => m,
            Mixer::Attention(_) => panic!("the first layer is of linear attention"),
        }
    }

    /// The share of the values that differ, both at bf16.
    fn differ(got: &Tensor, want: &Tensor) -> f64 {
        assert_eq!((got.dtype(), got.shape()), (want.dtype(), want.shape()));
        let (got, want) = (got.to_bytes().unwrap(), want.to_bytes().unwrap());
        let pairs = got.as_chunks::<2>().0.iter().zip(want.as_chunks::<2>().0);
        let n = pairs.len() as f64;
        pairs.filter(|(a, b)| a != b).count() as f64 / n
    }

    /// The order of the roundings, which the logits of a small model do not tell: what each module
    /// gives in bf16 from the input it had in transformers. The few values that differ were beside
    /// the middle of two of bf16's.
    #[test]
    fn the_norm_and_the_gate_round_where_transformers_rounds() {
        let bytes = file("rounding.safetensors");
        let kept = SafeTensors::deserialize(&bytes).unwrap();
        let read = |name: &str| {
            let t = kept.tensor(name).unwrap();
            Tensor::from_bytes(t.data(), t.shape(), DType::BF16).unwrap()
        };
        let model = hybrid();
        let block = &model.blocks[0];
        let normed = model.rms_norm(&read("x"), &block.input_norm).unwrap();
        let got = differ(&normed, &read("normed"));
        eprintln!("the norm: {got:.4} of the values differ");
        assert!(got <= 0.01, "the norm: {got}");
        let gated = model.gated(linear(&model), &read("ruled"), &read("gate"));
        let got = differ(&gated.unwrap(), &read("gated"));
        eprintln!("the gate: {got:.4} of the values differ");
        assert!(got <= 0.01, "the gate: {got}");
    }

    /// Which transformers rounds to bf16.
    #[test]
    fn beta_is_not_rounded_to_the_models_dtype() {
        let model = hybrid();
        let m = linear(&model);
        let kept = file("rounding.safetensors");
        let kept = SafeTensors::deserialize(&kept).unwrap();
        let h = kept.tensor("normed").unwrap();
        let lead = [h.shape()[0] as isize, h.shape()[1] as isize];
        let h = Tensor::from_bytes(h.data(), h.shape(), DType::BF16).unwrap();
        let qkv = m.qkv.forward(&h).unwrap();
        let beta = model.rule(m, &h, &qkv, &lead).unwrap().beta;
        assert_eq!(beta.dtype(), DType::F32);
        let of = m.b.forward(&h).unwrap().to_f32().unwrap();
        let got = beta.to_f32().unwrap();
        for (b, x) in got.iter().zip(of) {
            let want = 1.0 / (1.0 + (-f64::from(x)).exp());
            assert!((f64::from(*b) - want).abs() < 1e-6, "{b} for {want}");
        }
    }
}
