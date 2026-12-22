//! A decoder-only transformer, the family transformers' Llama and Qwen2 are of: token embeddings,
//! blocks of RMSNorm, attention with rotary positions and grouped key-value heads, RMSNorm and a
//! SwiGLU feed-forward, each added to the residual, then a last RMSNorm and the output layer, its
//! weight the embeddings' where they are tied. A configuration in transformers' `config.json`
//! form says which of the family's choices a checkpoint makes ([`DecoderConfig`]), and the
//! weights load by transformers' names, so a published checkpoint of the family loads unchanged.
//! It is a family, not one model: nothing here is any one checkpoint's.
//!
//! Every projection is a [`LoraLinear`], its weight frozen at the dtype the model was loaded in,
//! so that an adapter in PEFT's format goes on any of them by its module path
//! (`model.layers.0.self_attn.q_proj`), and a step trains the adapter alone.
//!
//! The arithmetic is transformers' at the model's dtype: RMSNorm normalises in f32, rounds to the
//! input's dtype and then takes the weight, as `LlamaRMSNorm` and `Qwen2RMSNorm` do; the
//! feed-forward is `down(silu(gate(x)) * up(x))`; attention scales by `1 / sqrt(head_dim)`. The
//! small models the tests draw have every norm's weight at 1, so that the order of the rounding
//! and the weight is held by the published checkpoint's test alone, which is ignored by default.
//!
//! Two ways to run it: [`Decoder::forward`] over whole sequences, causal, for scoring tokens
//! (a learner recomputing log-probabilities); and [`Decoder::prefill`] then [`Decoder::step`]
//! against a cache of keys and values, one token a sequence a step, for generating. Both give
//! the hidden states after the last norm; [`Decoder::logits`] and [`Decoder::output_weight`]
//! turn them into scores. Every sequence of a batch has the same length: a batch is one prompt's
//! samples, or prompts of one length. The generation loop, sampling's choices and when to stop
//! are the caller's.

use dash_mag::lora::LoraLinear;
use dash_mag::ops::{AttentionMask, AttentionOptions, attention, attention_decode};
use dash_mag::random::Rng;
use dash_mag::rope::Rope;
use dash_mag::{DType, Error, Result, Tensor};

use crate::tensors::{Draw, Init, Reader, Source};

/// The family's choices, as transformers' `config.json` gives them for a `llama` or a `qwen2`
/// checkpoint.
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
    /// Whether the output projection of attention adds a bias: Llama's `attention_bias` alone.
    pub o_bias: bool,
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

impl DecoderConfig {
    /// A configuration from transformers' `config.json` of a `llama` or `qwen2` checkpoint.
    /// Refuses what this family does not compute: another `model_type`, an activation other than
    /// SiLU, a scaled rotation (`rope_scaling`), a sliding window in use, a bias in the
    /// feed-forward.
    pub fn from_transformers(text: &str) -> Result<Self> {
        let json: serde_json::Value =
            serde_json::from_str(text).map_err(|e| Error(format!("config.json: {e}")))?;
        let model_type = field(&json, "model_type")?.as_str().unwrap_or_default();
        let qwen2 = match model_type {
            "qwen2" => true,
            "llama" => false,
            other => {
                return Err(Error(format!(
                    "config.json: model_type {other:?}; this family reads llama and qwen2"
                )));
            }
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
        let rope_theta = match json.get("rope_parameters") {
            Some(p) if !p.is_null() => {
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
        let config = Self {
            vocab: count(&json, "vocab_size")?,
            hidden,
            layers: count(&json, "num_hidden_layers")?,
            heads,
            kv_heads,
            head_dim,
            intermediate: count(&json, "intermediate_size")?,
            rms_eps: number(&json, "rms_norm_eps")?,
            rope_theta: rope_theta as f32,
            max_positions: count(&json, "max_position_embeddings")?,
            tie_embeddings: flag(&json, "tie_word_embeddings", false)?,
            // transformers' Qwen2 does not read `attention_bias`: its q, k and v have a bias and
            // its o none, whatever the file says, and so here.
            qkv_bias: qwen2 || attention_bias,
            o_bias: !qwen2 && attention_bias,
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

/// One block: attention and the feed-forward, each after its norm and added to the residual.
#[derive(Clone, Debug)]
struct Block {
    input_norm: Tensor,
    q: Projection,
    k: Projection,
    v: Projection,
    o: Projection,
    post_norm: Tensor,
    gate: Projection,
    up: Projection,
    down: Projection,
}

/// The keys and values of every block, `[B, S, Hkv, D]` each, for the `S` positions run so far.
#[derive(Clone, Debug)]
pub struct Cache {
    layers: Vec<(Tensor, Tensor)>,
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
    /// `dtype` (a bf16 checkpoint at bf16 keeps its bits), as strictly as this crate reads.
    pub fn from_safetensors(config: &DecoderConfig, bytes: &[u8], dtype: DType) -> Result<Self> {
        let mut file = Reader::new(bytes)?;
        let model = Self::build(config, &mut file, dtype)?;
        file.finish()?;
        Ok(model)
    }

    /// The decoder `config` describes, every weight drawn from `rng` (uniform in
    /// `±1/sqrt(fan_in)`, norms at 1), at `dtype`.
    pub fn init(config: &DecoderConfig, rng: &mut Rng, dtype: DType) -> Result<Self> {
        Self::build(config, &mut Draw(rng), dtype)
    }

    fn build(config: &DecoderConfig, file: &mut impl Source, dtype: DType) -> Result<Self> {
        config.check()?;
        if !matches!(dtype, DType::F32 | DType::BF16 | DType::F16) {
            return Err(Error(format!("decoder: weights of {dtype:?}")));
        }
        let c = config;
        let (d, q, kv) = (c.hidden, c.heads * c.head_dim, c.kv_heads * c.head_dim);
        let norm = |file: &mut dyn Source, name: &str| -> Result<Tensor> {
            file.take(name, &[d], Init::Ones)?.as_dtype(dtype)
        };
        let embed = file
            .take(
                "model.embed_tokens.weight",
                &[c.vocab, d],
                Init::Uniform { fan_in: d },
            )?
            .as_dtype(dtype)?;
        let mut blocks = Vec::with_capacity(c.layers);
        for i in 0..c.layers {
            let at = format!("model.layers.{i}");
            let attn = format!("{at}.self_attn");
            let mlp = format!("{at}.mlp");
            blocks.push(Block {
                input_norm: norm(file, &format!("{at}.input_layernorm.weight"))?,
                q: Projection::read(file, &format!("{attn}.q_proj"), d, q, c.qkv_bias, dtype)?,
                k: Projection::read(file, &format!("{attn}.k_proj"), d, kv, c.qkv_bias, dtype)?,
                v: Projection::read(file, &format!("{attn}.v_proj"), d, kv, c.qkv_bias, dtype)?,
                o: Projection::read(file, &format!("{attn}.o_proj"), q, d, c.o_bias, dtype)?,
                post_norm: norm(file, &format!("{at}.post_attention_layernorm.weight"))?,
                gate: Projection::read(
                    file,
                    &format!("{mlp}.gate_proj"),
                    d,
                    c.intermediate,
                    false,
                    dtype,
                )?,
                up: Projection::read(
                    file,
                    &format!("{mlp}.up_proj"),
                    d,
                    c.intermediate,
                    false,
                    dtype,
                )?,
                down: Projection::read(
                    file,
                    &format!("{mlp}.down_proj"),
                    c.intermediate,
                    d,
                    false,
                    dtype,
                )?,
            });
        }
        let final_norm = norm(file, "model.norm.weight")?;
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
            rope: Rope::new(c.head_dim, c.rope_theta, c.max_positions, dtype)?,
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

    /// Every projection, with its PEFT module path, in the model's order: for
    /// [`dash_mag::lora::PeftAdapter::apply`] and [`dash_mag::lora::set_adapter`].
    pub fn linears_mut(&mut self) -> Vec<(String, &mut LoraLinear)> {
        let mut out = Vec::with_capacity(self.blocks.len() * 7);
        for (i, b) in self.blocks.iter_mut().enumerate() {
            let at = format!("model.layers.{i}");
            for (name, p) in [
                ("self_attn.q_proj", &mut b.q),
                ("self_attn.k_proj", &mut b.k),
                ("self_attn.v_proj", &mut b.v),
                ("self_attn.o_proj", &mut b.o),
                ("mlp.gate_proj", &mut b.gate),
                ("mlp.up_proj", &mut b.up),
                ("mlp.down_proj", &mut b.down),
            ] {
                out.push((format!("{at}.{name}"), &mut p.linear));
            }
        }
        out
    }

    /// Every projection, with its PEFT module path, in the model's order: for
    /// [`dash_mag::lora::PeftAdapter::from_layers`].
    pub fn linears(&self) -> Vec<(String, &LoraLinear)> {
        let mut out = Vec::with_capacity(self.blocks.len() * 7);
        for (i, b) in self.blocks.iter().enumerate() {
            let at = format!("model.layers.{i}");
            for (name, p) in [
                ("self_attn.q_proj", &b.q),
                ("self_attn.k_proj", &b.k),
                ("self_attn.v_proj", &b.v),
                ("self_attn.o_proj", &b.o),
                ("mlp.gate_proj", &b.gate),
                ("mlp.up_proj", &b.up),
                ("mlp.down_proj", &b.down),
            ] {
                out.push((format!("{at}.{name}"), &p.linear));
            }
        }
        out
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

    /// RMSNorm as transformers' Llama and Qwen2 compute it: normalised in f32, rounded to the
    /// input's dtype, then times the weight.
    fn rms_norm(&self, x: &Tensor, weight: &Tensor) -> Result<Tensor> {
        x.rms_norm(None, self.config.rms_eps)?
            .as_dtype(x.dtype())?
            .mul(weight)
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

    /// [`Decoder::forward`] over a prompt, `[B, T]`, keeping its keys and values: the hidden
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
        let (b, t) = (shape[0] as isize, shape[1] as isize);
        let c = &self.config;
        let (hq, hkv, hd) = (c.heads as isize, c.kv_heads as isize, c.head_dim as isize);
        let mut x = self.embed(&ids.reshape(&[-1])?)?.reshape(&[b, t, -1])?;
        let mut layers = Vec::with_capacity(if keep { self.blocks.len() } else { 0 });
        for block in &self.blocks {
            let h = self.rms_norm(&x, &block.input_norm)?;
            let q = block.q.forward(&h)?.reshape(&[b, t, hq, hd])?;
            let k = block.k.forward(&h)?.reshape(&[b, t, hkv, hd])?;
            let v = block.v.forward(&h)?.reshape(&[b, t, hkv, hd])?;
            let q = self.rope.apply_range(&q, 0..t as usize)?;
            let k = self.rope.apply_range(&k, 0..t as usize)?;
            let a = attention(&q, &k, &v, &AttentionMask::None, AttentionOptions::causal())?;
            x = x.add(&block.o.forward(&a.reshape(&[b, t, hq * hd])?)?)?;
            x = self.feed_forward(block, &x)?;
            if keep {
                layers.push((k, v));
            }
        }
        let hidden = self.rms_norm(&x, &self.norm)?;
        let cache = keep.then_some(Cache {
            layers,
            len: t as usize,
        });
        Ok((hidden, cache))
    }

    /// One token a sequence, `tokens` `[B]` (integer), at the cache's next position: its hidden
    /// state after the last norm, `[B, D]`, its keys and values added to the cache. The cache is
    /// changed only once the step has run: one that errs leaves it as it was.
    pub fn step(&self, tokens: &Tensor, cache: &mut Cache) -> Result<Tensor> {
        let shape = tokens.shape();
        let batch = cache.layers.first().map(|(k, _)| k.shape()[0]);
        let c = &self.config;
        let fits = |t: &Tensor| {
            let s = t.shape();
            t.dtype() == self.dtype
                && s.len() == 4
                && Some(s[0]) == batch
                && s[1] == cache.len
                && s[2] == c.kv_heads
                && s[3] == c.head_dim
        };
        let held = cache.layers.iter().all(|(k, v)| fits(k) && fits(v));
        if shape.len() != 1 || Some(shape[0]) != batch || cache.layers.len() != self.blocks.len() {
            return Err(Error(format!(
                "decoder: tokens {shape:?} against a cache of {batch:?} sequences and {} blocks",
                cache.layers.len()
            )));
        }
        if !held {
            return Err(Error(format!(
                "decoder: a cache not of this model's: {:?} of {} positions, for {:?} key-value \
                 heads of {} features",
                self.dtype, cache.len, c.kv_heads, c.head_dim
            )));
        }
        if cache.len >= self.config.max_positions {
            return Err(Error(format!(
                "decoder: position {} past the {} the rotation holds",
                cache.len, self.config.max_positions
            )));
        }
        let b = shape[0] as isize;
        let (hq, hkv, hd) = (c.heads as isize, c.kv_heads as isize, c.head_dim as isize);
        let positions = Tensor::from_i32(&vec![cache.len as i32; shape[0]], &[shape[0]])?;
        let mut x = self.embed(tokens)?;
        let mut grown = Vec::with_capacity(self.blocks.len());
        for (block, (keys, values)) in self.blocks.iter().zip(&cache.layers) {
            let h = self.rms_norm(&x, &block.input_norm)?;
            let q = block.q.forward(&h)?.reshape(&[b, hq, hd])?;
            let k = block.k.forward(&h)?.reshape(&[b, hkv, hd])?;
            let v = block.v.forward(&h)?.reshape(&[b, 1, hkv, hd])?;
            let q = self.rope.apply_at(&q, &positions)?;
            let k = self
                .rope
                .apply_at(&k, &positions)?
                .reshape(&[b, 1, hkv, hd])?;
            let keys = Tensor::concat(&[keys, &k], 1)?;
            let values = Tensor::concat(&[values, &v], 1)?;
            let a = attention_decode(&q, &keys, &values, None, AttentionOptions::default())?;
            x = x.add(&block.o.forward(&a.reshape(&[b, hq * hd])?)?)?;
            x = self.feed_forward(block, &x)?;
            grown.push((keys, values));
        }
        let hidden = self.rms_norm(&x, &self.norm)?;
        cache.layers = grown;
        cache.len += 1;
        Ok(hidden)
    }

    /// The state of a decoding step at a fixed capacity, for [`dash_mag::step::Stepper`], which
    /// can record a step and replay it only while its tensors keep their shapes: `tokens` `[B]`
    /// (integer, the next token of each sequence), the positions they are at `[B]` (i32, the
    /// cache's length), each block's keys then values `[B, capacity, Hkv, D]` (the cache's, the
    /// rest zeros), and the logits `[B, V]` (zeros, until a step writes them). A sequence holds at
    /// most `capacity` positions, at most the rotation's.
    pub fn step_state(
        &self,
        cache: &Cache,
        tokens: &Tensor,
        capacity: usize,
    ) -> Result<Vec<Tensor>> {
        let batch = cache.layers.first().map(|(k, _)| k.shape()[0]);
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
        for (k, v) in &cache.layers {
            state.push(k.pad(1, 0, capacity - cache.len, 0.0)?);
            state.push(v.pad(1, 0, capacity - cache.len, 0.0)?);
        }
        state.push(Tensor::zeros(&[rows, self.config.vocab], self.dtype)?);
        Ok(state)
    }

    /// One decoding step from a [`Decoder::step_state`] to the next: each sequence's token run at
    /// its position, its keys and values written there, the positions one further and the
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
        // The capacity is the keys' own second axis, known without reading a value.
        let capacity = match state[2].shape()[..] {
            [_, n, _, _] => n,
            _ => 0,
        };
        if capacity == 0 || capacity > self.config.max_positions {
            return Err(Error(format!(
                "step_tensors: keys {:?}, of a capacity from 1 to the {} positions the rotation \
                 holds",
                state[2].shape(),
                self.config.max_positions
            )));
        }
        let mut state = state.into_iter();
        let tokens = state.next().expect("counted");
        let positions = state.next().expect("counted");
        let rows = tokens.shape()[0];
        let b = rows as isize;
        let c = &self.config;
        let (hq, hkv, hd) = (c.heads as isize, c.kv_heads as isize, c.head_dim as isize);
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
            let keys = state.next().expect("counted");
            let values = state.next().expect("counted");
            let h = self.rms_norm(&x, &block.input_norm)?;
            let q = block.q.forward(&h)?.reshape(&[b, hq, hd])?;
            let k = block.k.forward(&h)?.reshape(&[b, hkv, hd])?;
            let v = block.v.forward(&h)?.reshape(&[b, 1, hkv, hd])?;
            let q = self.rope.apply_at(&q, &positions)?;
            let k = self
                .rope
                .apply_at(&k, &positions)?
                .reshape(&[b, 1, hkv, hd])?;
            let keys = keys.put_along_axis_owned(&at, &k, 1)?;
            let values = values.put_along_axis_owned(&at, &v, 1)?;
            let options = AttentionOptions::default();
            let a = attention_decode(&q, &keys, &values, Some(&lengths), options)?;
            x = x.add(&block.o.forward(&a.reshape(&[b, hq * hd])?)?)?;
            x = self.feed_forward(block, &x)?;
            next.push(keys);
            next.push(values);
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
