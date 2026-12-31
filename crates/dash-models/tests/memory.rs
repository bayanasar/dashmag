//! What a decoder needs of memory, summed before it is loaded, against what loading and running it
//! allocates; what the host holds while a checkpoint loads; and what dropping a sequence's state
//! gives back.
//!
//! On Flex the device's memory is the process's heap, and this binary's allocator counts every byte
//! of it, so that the peaks inside a call are seen: this holds the sum to the decoder's code. On
//! CUDA and ROCm the bytes in use are CubeCL's ([`dash_mag::memory`]), read between calls, and the
//! peak is the most of them a thread sees that reads them throughout the call.
//!
//! What the kernels hold beside their outputs is on a card alone, so that a run on Flex holds none
//! of these terms; cut out of the sum on CUDA, each fails the tests named:
//!
//! - the gated delta rule's state for every 64 tokens, and its inputs as prepared for all of them:
//!   `prompts_and_steps_…`, `prompts_read_end_to_end_…` and `sequences_put_in_a_batch_…`, and the
//!   second `a_packed_models_…` too;
//! - in `Call::Extend`, the keys and values gathered for the tokens where the cache held some:
//!   `prompts_read_end_to_end_…` and `a_short_turn_…`;
//! - a packed product's partial sums, and its weight unpacked for a prompt: `a_packed_models_…`;
//! - the partial sums of a decoding step's splits of the cache: `a_step_over_a_long_cache_…`;
//! - rows padded to 512 bytes, which is CubeCL's own: `prompts_read_end_to_end_…`,
//!   `sequences_put_in_a_batch_…` and `the_weights_are_the_sum_…`.
//!
//! How many of these a call makes, dash-ops says and its own `tests/held.rs` holds to the bytes.
//! The copy of the values in blocks is made on RDNA4 alone, and so are a packed product's partial
//! sums for more than 16 rows: `a_packed_models_…` fails there without them in the sum.
//!
//! What attention's definition holds, its scores above all, is in the sum where the device runs it:
//! in f32 on every device, in bf16 and f16 on Flex and, to read prompts, on a card without the
//! kernels for that. `turns_added_…` reads in both dtypes on Flex too, and fails there if the sum
//! does not ask the device. On such a card so do `prompts_and_steps_…`,
//! `prompts_read_end_to_end_…`, `a_short_turn_…` and `sequences_put_in_a_batch_…`. On a card with
//! the kernels none can tell.
//!
//! Three are held by none:
//!
//! - in `Call::Extend`, the keys and values laid end to end (`places`), out of which those are
//!   gathered. The sum is the same without them: the room it has right after for the copy of the
//!   values that RDNA4's products read is no less, but for one position's keys at most where the
//!   longest sequence gets no token and holds a multiple of 32. CUDA makes no such copy, and has
//!   these at its peak: with both cut out, `a_short_turn_…` failed in 4 runs of 10, the peak being
//!   a short one.
//! - the tensor `Norm::run` adds for a weight taken in f32 (`Norm::Wide`). It is never at the peak:
//!   over 1350 runs of seven configurations the sum is the same without it.
//! - the copy CubeCL makes of a part of each row that does not begin at a multiple of 512 bytes
//!   (`in_place`): without it every test here passes on CUDA.
//!
//! Not on macOS: MLX runs nothing until a value is read, so that these calls hold nothing there as
//! they return, and the sum has not been measured on it.

#![cfg(not(target_os = "macos"))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};

use dash_mag::ops::{QuantFormat, QuantOptions};
use dash_mag::random::Rng;
use dash_mag::step::{State, StepOptions, Stepper};
use dash_mag::{DType, Tensor, kernels};
use dash_models::decoder::{Cache, LayerType, LinearAttentionConfig};
use dash_models::memory::{Need, Reading, Run, Stepping, Weights, need};
use dash_models::{Checkpoint, Decoder, DecoderConfig};
use safetensors::Dtype;
use safetensors::tensor::TensorView;

struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn grew(bytes: usize) {
    PEAK.fetch_max(LIVE.fetch_add(bytes, SeqCst) + bytes, SeqCst);
}

// SAFETY: the system's allocator, its calls counted.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        grew(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), SeqCst);
        unsafe { System.dealloc(at, layout) }
    }
}

#[global_allocator]
static HEAP: Counting = Counting;

/// One test at a time: the counters are the process's.
fn alone() -> std::sync::MutexGuard<'static, ()> {
    static ALONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    ALONE.lock().unwrap_or_else(|e| e.into_inner())
}

fn on_flex() -> bool {
    dash_mag::memory().is_none()
}

/// The bytes the device holds for this process: the heap's on Flex.
fn held() -> usize {
    dash_mag::synchronize().unwrap();
    dash_mag::memory().map_or_else(|| LIVE.load(SeqCst), |m| m.active)
}

/// What `f` gives, and the most the device held while it ran, past what it held before.
fn peak<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let before = held();
    if on_flex() {
        PEAK.store(LIVE.load(SeqCst), SeqCst);
        let out = f();
        return (out, PEAK.load(SeqCst) - before);
    }
    let (seen, done) = (AtomicBool::new(false), AtomicBool::new(false));
    let most = AtomicUsize::new(0);
    let out = std::thread::scope(|scope| {
        scope.spawn(|| {
            while !done.load(SeqCst) {
                let now = dash_mag::memory().map_or(0, |m| m.active);
                most.fetch_max(now, SeqCst);
                seen.store(true, SeqCst);
            }
        });
        while !seen.load(SeqCst) {
            std::thread::yield_now();
        }
        let out = f();
        dash_mag::synchronize().unwrap();
        done.store(true, SeqCst);
        out
    });
    (out, most.load(SeqCst).saturating_sub(before))
}

/// Large enough that its tensors, not the bookkeeping beside them, are what is counted.
fn small(tie: bool) -> DecoderConfig {
    DecoderConfig {
        vocab: 4096,
        hidden: 512,
        layers: 2,
        heads: 8,
        kv_heads: 4,
        head_dim: 64,
        intermediate: 1536,
        rms_eps: 1e-6,
        rope_theta: 10000.0,
        max_positions: 512,
        tie_embeddings: tie,
        qkv_bias: true,
        o_bias: false,
        layer_types: vec![LayerType::FullAttention; 2],
        linear: None,
        rotary_dim: 64,
        qk_norm: false,
        attention_gate: false,
        norm_from_one: false,
    }
}

/// A layer of linear attention, two value heads to a key head, then one of attention that is gated,
/// normalises its queries and keys and turns a quarter of a head.
fn hybrid(tie: bool) -> DecoderConfig {
    DecoderConfig {
        layer_types: vec![LayerType::LinearAttention, LayerType::FullAttention],
        linear: Some(LinearAttentionConfig {
            key_heads: 4,
            value_heads: 8,
            key_dim: 64,
            value_dim: 64,
            conv_kernel: 4,
        }),
        qkv_bias: false,
        rotary_dim: 16,
        qk_norm: true,
        attention_gate: true,
        norm_from_one: true,
        ..small(tie)
    }
}

/// The two above, and on a card three more: two whose rows CubeCL pads there, the second with a
/// small feed-forward and gated attention, and one so narrow beside its heads that what attention
/// does to them before its kernel is the peak.
fn every(tie: bool) -> Vec<DecoderConfig> {
    let padded = DecoderConfig {
        hidden: 448,
        heads: 7,
        kv_heads: 1,
        intermediate: 1216,
        ..small(tie)
    };
    match on_flex() {
        true => vec![small(tie), hybrid(tie)],
        false => {
            let gated = DecoderConfig {
                qkv_bias: false,
                rotary_dim: 16,
                qk_norm: true,
                attention_gate: true,
                norm_from_one: true,
                intermediate: 64,
                ..padded.clone()
            };
            let thin = DecoderConfig {
                hidden: 64,
                heads: 8,
                kv_heads: 8,
                vocab: 256,
                ..gated.clone()
            };
            vec![small(tie), hybrid(tie), padded, gated, thin]
        }
    }
}

/// `small`'s tensors drawn and written as safetensors in `dtype`, in shards, one projection in
/// three packed where `packed`; gives the directory.
struct Written(PathBuf);

impl Drop for Written {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn write(config: &DecoderConfig, dtype: DType, packed: bool) -> Written {
    let name = format!("dash-memory-{}-{dtype:?}-{packed}", std::process::id());
    let dir = Written(std::env::temp_dir().join(name));
    std::fs::create_dir_all(&dir.0).unwrap();
    let c = config;
    let stored = match dtype {
        DType::F32 => Dtype::F32,
        DType::BF16 => Dtype::BF16,
        _ => Dtype::F16,
    };
    let mut rng = Rng::new(3);
    let mut index = serde_json::Map::new();
    let mut put = |file: &str, tensors: Vec<(String, Dtype, Vec<usize>, Vec<u8>)>| {
        for t in &tensors {
            index.insert(t.0.clone(), file.into());
        }
        let views = tensors.iter().map(|(n, d, s, b)| {
            let view = TensorView::new(*d, s.clone(), b).unwrap();
            (n.as_str(), view)
        });
        let bytes = safetensors::serialize(views, None).unwrap();
        std::fs::write(dir.0.join(file), bytes).unwrap();
    };
    let mut draw = |name: String, shape: &[usize]| {
        let drawn = rng.uniform_tensor(shape, -0.05, 0.05).unwrap();
        let bytes = drawn.as_dtype(dtype).unwrap().to_bytes().unwrap();
        (name, stored, shape.to_vec(), bytes)
    };
    let d = c.hidden;
    // The hybrid as a model that also sees images: its text part named so, and tensors beside it
    // that the loader passes over.
    let root = match c.linear {
        Some(_) => "model.language_model",
        None => "model",
    };
    let mut first = vec![
        draw(format!("{root}.embed_tokens.weight"), &[c.vocab, d]),
        draw(format!("{root}.norm.weight"), &[d]),
    ];
    if c.linear.is_some() {
        first.push(draw("model.visual.merger.weight".into(), &[c.vocab, d]));
        first.push(draw(
            "mtp.layers.0.mlp.up_proj.weight".into(),
            &[c.vocab, d],
        ));
    }
    if !c.tie_embeddings {
        first.push(draw("lm_head.weight".into(), &[c.vocab, d]));
    }
    put("first.safetensors", first);
    let (q, kv) = (c.heads * c.head_dim, c.kv_heads * c.head_dim);
    for (i, kind) in c.layer_types.iter().enumerate() {
        let at = format!("{root}.layers.{i}");
        let mut layer = vec![
            draw(format!("{at}.input_layernorm.weight"), &[d]),
            draw(format!("{at}.post_attention_layernorm.weight"), &[d]),
        ];
        let mut projections = match (kind, &c.linear) {
            (LayerType::LinearAttention, Some(l)) => {
                let (heads, values) = (l.value_heads, l.value_heads * l.value_dim);
                let channels = 2 * l.key_heads * l.key_dim + values;
                let own = |name: &str| format!("{at}.linear_attn.{name}");
                layer.push(draw(own("A_log"), &[heads]));
                layer.push(draw(own("dt_bias"), &[heads]));
                layer.push(draw(own("norm.weight"), &[l.value_dim]));
                layer.push(draw(own("conv1d.weight"), &[channels, 1, l.conv_kernel]));
                vec![
                    ("linear_attn.in_proj_qkv", d, channels, false),
                    ("linear_attn.in_proj_a", d, heads, false),
                    ("linear_attn.in_proj_z", d, values, false),
                    ("linear_attn.out_proj", values, d, false),
                    ("linear_attn.in_proj_b", d, heads, false),
                ]
            }
            _ => {
                if c.qk_norm {
                    layer.push(draw(format!("{at}.self_attn.q_norm.weight"), &[c.head_dim]));
                    layer.push(draw(format!("{at}.self_attn.k_norm.weight"), &[c.head_dim]));
                }
                let queries = if c.attention_gate { 2 * q } else { q };
                vec![
                    ("self_attn.q_proj", d, queries, c.qkv_bias),
                    ("self_attn.k_proj", d, kv, c.qkv_bias),
                    ("self_attn.v_proj", d, kv, c.qkv_bias),
                    ("self_attn.o_proj", q, d, c.o_bias),
                ]
            }
        };
        projections.push(("mlp.gate_proj", d, c.intermediate, false));
        projections.push(("mlp.up_proj", d, c.intermediate, false));
        projections.push(("mlp.down_proj", c.intermediate, d, false));
        for (n, (path, inp, out, bias)) in projections.into_iter().enumerate() {
            let path = format!("{at}.{path}");
            if bias {
                layer.push(draw(format!("{path}.bias"), &[out]));
            }
            if !packed || n % 3 == 1 {
                layer.push(draw(format!("{path}.weight"), &[out, inp]));
                continue;
            }
            let groups = inp / 128;
            let words =
                (0..inp / 8 * out).flat_map(|i| (i as u32).wrapping_mul(0x9e37_79b9).to_le_bytes());
            let scales = Tensor::full(&[groups, out], 0.01, DType::F16).unwrap();
            for (part, dtype, shape, bytes) in [
                ("qweight", Dtype::I32, vec![inp / 8, out], words.collect()),
                (
                    "qzeros",
                    Dtype::I32,
                    vec![groups, out / 8],
                    vec![0x77; groups * out / 2],
                ),
                (
                    "scales",
                    Dtype::F16,
                    vec![groups, out],
                    scales.to_bytes().unwrap(),
                ),
            ] {
                layer.push((format!("{path}.{part}"), dtype, shape, bytes));
            }
        }
        put(&format!("layer-{i}.safetensors"), layer);
    }
    let index = serde_json::json!({ "weight_map": index });
    let to = dir.0.join("model.safetensors.index.json");
    std::fs::write(to, index.to_string()).unwrap();
    dir
}

fn open(dir: &Written) -> Checkpoint {
    let v1 = QuantOptions::default().with_format(QuantFormat::SymmetricV1);
    Checkpoint::open(&dir.0).unwrap().with_gptq(v1)
}

fn prompt(rows: usize, tokens: usize) -> Tensor {
    let ids: Vec<i32> = (0..rows * tokens).map(|i| (i * 7 % 256) as i32).collect();
    Tensor::from_i32(&ids, &[rows, tokens]).unwrap()
}

/// The same but for names and handles, which Flex's count has among the tensors.
fn near(a: usize, b: usize) -> bool {
    a.abs_diff(b) < 64 << 10
}

/// What Flex holds as it reads `tokens` that the sum leaves out: its largest product's weight laid
/// out again and, for linear attention, ten tensors of a head's features a token that the rule's
/// definition has past the kernels' own: its inputs normalised and laid out by chunks, the 64 by
/// 64 matrices of each chunk, and its states and values a second time as they are put together.
fn flex_beside(config: &DecoderConfig, tokens: usize) -> usize {
    if !on_flex() {
        return 0;
    }
    let linear = config.linear.as_ref();
    let head = linear.map_or(0, |l| tokens * l.value_heads * l.value_dim * 4);
    config.hidden * config.intermediate * 4 + 10 * head
}

/// What a prompt's states hold on Flex past their own size: linear attention's convolution state is
/// there a view of the prompt's whole projection, until a step has made another.
fn flex_states(config: &DecoderConfig, rows: usize, tokens: usize) -> usize {
    let Some(l) = config.linear.as_ref().filter(|_| on_flex()) else {
        return 0;
    };
    let channels = 2 * l.key_heads * l.key_dim + l.value_heads * l.value_dim;
    rows * tokens * channels * 4
}

/// What was in use over a number of runs.
#[derive(Clone, Copy)]
struct Got {
    /// The most, but for the few highest ([`rare`]) of runs that are alike: held to be within a
    /// sum.
    often: usize,
    /// The most in any: held to come near it.
    most: usize,
    /// How far past the sum `most` may be, where it is held to that: a tensor let go and counted
    /// still.
    late: Option<usize>,
}

impl Got {
    fn of(mut peaks: Vec<usize>) -> Self {
        peaks.sort_unstable();
        let last = peaks.len() - 1;
        Self {
            often: peaks[last - peaks.len() * rare() / 48],
            most: peaks[last],
            late: None,
        }
    }

    /// Of a call whose widest tensor is of `late` bytes: the highest is past the sum by it at the
    /// most.
    fn let_go(self, late: usize) -> Self {
        Self {
            late: Some(late),
            ..self
        }
    }

    fn past(self, from: usize) -> Self {
        Self {
            often: from + self.often,
            most: from + self.most,
            late: self.late,
        }
    }
}

/// What a call reads, for the widest tensor it has.
#[derive(Clone, Copy)]
struct Reads {
    /// The sequences.
    rows: usize,
    /// The tokens, of all of them.
    tokens: usize,
    /// The positions each sequence has room for after them.
    seen: usize,
    /// Of sequences end to end, the keys their tokens see, end to end too, and the positions the
    /// cache had room for before, a sequence. None of a batch of prompts of one length.
    end_to_end: Option<(usize, usize)>,
}

impl Reads {
    /// `rows` prompts of `each` tokens, a batch.
    fn batch(rows: usize, each: usize) -> Self {
        Self {
            rows,
            tokens: rows * each,
            seen: each,
            end_to_end: None,
        }
    }

    /// `counts` tokens to sequences that hold `held`, end to end.
    fn turns(held: &[usize], counts: &[usize]) -> Self {
        let after = || held.iter().zip(counts).map(|(h, n)| (h + n, *n));
        Self {
            rows: counts.len(),
            tokens: counts.iter().sum(),
            seen: after().map(|(all, _)| all).max().unwrap(),
            end_to_end: Some((
                after().filter(|(_, n)| *n > 0).map(|(all, _)| all).sum(),
                *held.iter().max().unwrap(),
            )),
        }
    }
}

/// The bytes of an element of `dtype`, one of [`DTYPES`].
fn size_of(dtype: DType) -> usize {
    match dtype {
        DType::F32 => 4,
        _ => 2,
    }
}

/// The bytes of a row of `width` elements of `size`: begun at a multiple of the next power of two
/// of its length, to 512 bytes, as the sum has it.
fn row(width: usize, size: usize) -> usize {
    let length = width * size;
    length.next_multiple_of(length.next_power_of_two().clamp(16, 512))
}

/// The keys, or the values, of `positions` positions in one tensor.
fn keys(config: &DecoderConfig, dtype: DType, positions: usize) -> usize {
    positions * config.kv_heads * row(config.head_dim, size_of(dtype))
}

/// The widest tensor of the states of `rows` sequences of `positions`: the keys or the values, or
/// linear attention's matrices or its convolution's positions, both in f32.
fn widest_state(config: &DecoderConfig, dtype: DType, rows: usize, positions: usize) -> usize {
    let linear = config.linear.as_ref().map_or(0, |l| {
        let delta = l.value_heads * l.key_dim * row(l.value_dim, 4);
        rows * delta.max((l.conv_kernel - 1) * row(channels(l), 4))
    });
    keys(config, dtype, rows * positions).max(linear)
}

/// The features of linear attention's queries, keys and values side by side.
fn channels(l: &LinearAttentionConfig) -> usize {
    2 * l.key_heads * l.key_dim + l.value_heads * l.value_dim
}

/// The widest tensor of a call that reads `reads`, any of which may be counted still once it is
/// let go. A card may have it beside the next ones, so that this is how far past the sum the
/// highest may be. A projection's weight may be packed in groups of `packed`.
fn widest(config: &DecoderConfig, dtype: DType, packed: Option<usize>, reads: Reads) -> usize {
    let Reads {
        rows,
        tokens,
        seen,
        end_to_end,
    } = reads;
    let (c, size) = (config, size_of(dtype));
    let (h, kv, d) = (c.heads, c.kv_heads, c.head_dim);
    let mut all = vec![
        // The norms' squares, in f32, and the last logits.
        tokens * row(c.hidden, 4),
        rows * row(c.vocab, size),
        widest_state(c, dtype, rows, seen),
    ];

    // Each projection's inputs and outputs.
    let q = if c.attention_gate { 2 * h * d } else { h * d };
    let mut projections = vec![
        (c.hidden, c.intermediate),
        (c.intermediate, c.hidden),
        (c.hidden, q),
        (c.hidden, kv * d),
        (h * d, c.hidden),
    ];
    if let Some(l) = &c.linear {
        let values = l.value_heads * l.value_dim;
        projections.extend([
            (c.hidden, channels(l)),
            (c.hidden, values),
            (values, c.hidden),
        ]);
    }
    for (inp, out) in projections {
        all.push(tokens * row(out, size));
        // Packed, the runs' sums where the device reads it so, and elsewhere the weight unpacked.
        if let Some(group) = packed {
            all.push(
                match kernels::packed_runs(dtype, [tokens, inp, out], group) {
                    Some(runs) => runs * tokens * out * 4,
                    None => (inp * row(out, size)).max(out * row(inp, size)),
                },
            );
        }
    }
    if packed.is_some() && c.qkv_bias {
        // A packed product its bias is added to, in f32.
        all.push(tokens * row(q.max(kv * d), 4));
    }

    // Attention: the queries' norm in f32, then the definition's scores and keys repeated for
    // every query head, or the copy of the values that a card's kernel may make.
    if c.qk_norm {
        all.push(tokens * h * row(d, 4));
    }
    let (batch, across) = match end_to_end {
        Some((across, _)) => (1, across),
        None => (rows, seen),
    };
    let dims = [batch, tokens.div_ceil(batch), across, h, kv, d];
    match kernels::attention(dtype, dims) {
        true => all.push(keys(c, dtype, batch * kernels::blocked_keys(across))),
        false => {
            all.push(tokens * h * row(across, 4));
            all.push(batch * across * h * row(d, 4));
        }
    }
    if let Some((_, before)) = end_to_end {
        // Every sequence's keys as they were, the tokens' own after them and one of zeros.
        all.push(keys(c, dtype, rows * before + tokens + 1));
    }

    // The gated delta rule's inputs in f32 and, for every chunk of tokens, what it prepares of
    // them and the state the chunk starts from.
    if let Some(l) = &c.linear {
        let (dk, dv) = (l.key_dim, l.value_dim);
        let chunks = match end_to_end {
            Some(_) => kernels::chunks(tokens, rows),
            None => rows * kernels::chunks(tokens / rows, 1),
        };
        all.push(tokens * l.value_heads * row(dk.max(dv), 4));
        all.push(chunks * l.value_heads * 4 * (kernels::CHUNK * dk.max(dv)).max(dk * dv));
    }
    all.into_iter().max().unwrap()
}

impl From<usize> for Got {
    fn from(got: usize) -> Self {
        Self {
            often: got,
            most: got,
            late: None,
        }
    }
}

/// Of 48 runs, how many may read past every other's peak. CubeCL now and then still counts buffers
/// that were let go beside those allocated after them, with Burn's own operations alone too. Read
/// after every operation of a prompt, the bytes in use were those summed. An RTX 5070 Ti under WSL2
/// had it in about one read in a thousand, a Radeon AI PRO R9700 under Linux in 5 to 9 runs of 48,
/// a Radeon 890M in none of ten runs of these tests. The most past the sum was one feed-forward's
/// activation: 1.16 MB of 7.50 for a dense model 512 wide on both of the first two, and 6.28 of
/// 33.2 on the R9700 for a packed one 2048 wide, which was printed to three decimals of the sum
/// (17 KB). Of the run that had 9, the count alone was kept. Any tensor let go could be the one
/// counted, so that the highest is held to the call's widest ([`widest`]). On Flex every byte is
/// counted as it is taken, and none may.
fn rare() -> usize {
    match dash_mag::describe().to_lowercase() {
        _ if on_flex() => 0,
        name if name.contains("cuda") => 2,
        _ => 12,
    }
}

/// `got` is at most `sum` and `beside`, what the sum leaves out, and at least `least` of the sum.
fn holds(what: &str, sum: u64, got: impl Into<Got>, beside: usize, least: f64) {
    let Got {
        often: got,
        most: highest,
        late,
    } = got.into();
    let share = highest as f64 / sum as f64;
    eprintln!(
        "{what}: {got} bytes of the {sum} summed ({:.3}; most {share:.3}, {highest} bytes), {beside} \
         beside it, {} let go",
        got as f64 / sum as f64,
        late.unwrap_or(0)
    );
    let most = sum as usize + beside + (64 << 10);
    assert!(got <= most, "{what}: {got} bytes, past the {sum} summed");
    if let Some(late) = late {
        assert!(
            highest <= most + late,
            "{what}: {highest} bytes at the highest, past the {sum} summed by more than {late}"
        );
    }
    assert!(
        share >= least,
        "{what}: {highest} bytes, far below the {sum} summed"
    );
}

#[test]
fn the_weights_are_the_sum_and_the_host_holds_one_tensor() {
    let _alone = alone();
    for (packed, tie, stored) in [
        (false, true, DType::BF16),
        (false, false, DType::BF16),
        (true, false, DType::BF16),
        (false, true, DType::F16),
    ] {
        // 448 inputs are not a whole number of groups of 128.
        let configs = match packed {
            true => vec![small(tie), hybrid(tie)],
            false => every(tie),
        };
        for config in configs {
            loads(&config, stored, packed);
        }
    }
    // Where one tensor is most of the model, its change of dtype is the peak.
    let mostly_embedding = DecoderConfig {
        vocab: 32768,
        layers: 1,
        layer_types: vec![LayerType::FullAttention],
        ..small(true)
    };
    let past = loads(&mostly_embedding, DType::F16, false);
    assert!(past > 1 << 24, "{past} past the weights");
    // And where the rotation's tables are, the f32 they are made in. Flex counts the host's too.
    if !on_flex() {
        let long = DecoderConfig {
            max_positions: 1 << 16,
            ..small(true)
        };
        let need = sum(&long, DType::BF16, Run::new(1, 1, 1));
        let got = most(|| Decoder::init(&long, &mut Rng::new(1), DType::BF16).unwrap());
        let summed = need.weights + need.loading;
        holds("the rotation's tables", summed, got, 0, 0.95);
    }
}

/// Loads a model written to disk and holds what it takes to the sum; gives what the sum has loading
/// take past the weights.
fn loads(config: &DecoderConfig, stored: DType, packed: bool) -> u64 {
    let dir = write(config, stored, packed);
    let files = open(&dir);
    let run = Run::new(1, 1, 1);
    let need = need(config, DType::BF16, &Weights::Of(&files), &run).unwrap();
    // A tensor before counting begins: the device's own setting up is not the model's.
    prompt(1, 1).to_i32().unwrap();
    let before = held();
    let heap = LIVE.load(SeqCst);
    PEAK.store(heap, SeqCst);
    let (model, most) = peak(|| Decoder::from_checkpoint(config, &files, DType::BF16).unwrap());
    let (host, got) = (PEAK.load(SeqCst) - heap, held() - before);
    let (wide, tie) = (config.hidden, config.tie_embeddings);
    let what = format!("{wide} wide, packed {packed}, tied {tie}, from {stored:?}");
    // The rest is the names and handles beside the tensors, on Flex.
    let share = got as f64 / need.weights as f64;
    eprintln!(
        "{what}: weights {got} bytes, summed {} ({share:.4})",
        need.weights
    );
    assert!((0.999..1.01).contains(&share), "{what}: {share}");
    // The host: the largest tensor as read, as it is sent and as it is staged.
    let largest = 2 * config.vocab * config.hidden;
    if !on_flex() {
        eprintln!("{what}: the host's peak {host}, its largest tensor {largest}");
        let allowed = 3 * largest + (1 << 20);
        assert!(
            host <= allowed,
            "{what}: the host held {host}, past {allowed}"
        );
    }
    // On Flex the host is the device, and holds the tensor's bytes as read and as handed over.
    let beside = if on_flex() { 2 * largest } else { 0 } + (1 << 20);
    let device = (need.weights + need.loading) as usize;
    eprintln!("{what}: the device's peak {most}, of the {device} summed, {beside} beside it");
    assert!(most <= device + beside, "{what}: {most}, past {device}");
    drop(model);
    need.loading
}

fn sum(config: &DecoderConfig, dtype: DType, run: Run) -> Need {
    need(config, dtype, &Weights::Dense, &run).unwrap()
}

/// The last position's logits of a prompt, and the states.
fn read(model: &Decoder, rows: usize, tokens: usize) -> (Tensor, Cache) {
    let (hidden, cache) = model.prefill(&prompt(rows, tokens)).unwrap();
    let last = hidden.slice(1, tokens - 1..tokens).unwrap();
    (model.logits(&last.squeeze(1).unwrap()).unwrap(), cache)
}

#[test]
fn prompts_and_steps_stay_within_the_sum() {
    let _alone = alone();
    for config in every(true) {
        runs(&config);
    }
}

const DTYPES: [DType; 3] = [DType::F32, DType::BF16, DType::F16];

/// Flex multiplies matrices in f32, whatever their dtype: in bf16 and f16 it holds a product's
/// weight in f32 too, which the sum does not count.
fn dtypes() -> &'static [DType] {
    match on_flex() {
        true => &DTYPES[..1],
        false => &DTYPES,
    }
}

fn kind(config: &DecoderConfig) -> String {
    let mixer = match (&config.linear, config.attention_gate) {
        (Some(_), _) => "hybrid",
        (None, true) => "gated attention",
        (None, false) => "attention",
    };
    format!("{mixer} {} wide", config.hidden)
}

fn runs(config: &DecoderConfig) {
    let kind = kind(config);
    let (rows, tokens, answer) = (3, 128, 16);
    let next = prompt(rows, 1).reshape(&[-1]).unwrap();
    let own = flex_beside(config, rows * tokens);
    for &dtype in dtypes() {
        let model = Decoder::init(config, &mut Rng::new(1), dtype).unwrap();
        let run = Run::new(rows, tokens, answer);
        let fixed = sum(config, dtype, run);
        let growing = sum(config, dtype, run.with_stepping(Stepping::Growing));
        let late = widest(config, dtype, None, Reads::batch(rows, tokens));
        let got = most(|| read(&model, rows, tokens)).let_go(late);
        let start = held();
        let (logits, mut cache) = read(&model, rows, tokens);
        holds(
            &format!("{kind}, {dtype:?}, the prompts"),
            growing.prefill,
            got,
            own,
            0.6,
        );
        drop(logits);
        let made = sum(config, dtype, Run::new(rows, tokens, 0)).state;
        holds(
            &format!("{kind}, {dtype:?}, their states"),
            made,
            held() - start,
            flex_states(config, rows, tokens),
            0.999,
        );

        // A step before the rest, that leaves nothing of the prompt but its states.
        model.step(&next, &mut cache).unwrap();

        // In place: the states copied to their full length, then a step.
        let from = held() - start;
        let (state, copying) = peak(|| model.step_state(&cache, &next, run.positions()).unwrap());
        let copying = from + copying;
        eprintln!("{kind}, {dtype:?}: {copying} bytes as the states are copied");
        assert!(
            copying as u64 <= fixed.prefill,
            "{copying} of {}",
            fixed.prefill
        );
        let before = held() - start - from;
        let step = most_of_steps(&model, state);
        holds(
            &format!("{kind}, {dtype:?}, a step in place"),
            fixed.step,
            step.past(before),
            0,
            0.6,
        );

        // The last step, from states that hold every position but its own.
        for _ in 2..answer {
            model.step(&next, &mut cache).unwrap();
        }
        let from = held() - start;
        let step = most(|| {
            let hidden = model.step(&next, &mut cache.clone()).unwrap();
            model.logits(&hidden).unwrap()
        });
        model.step(&next, &mut cache).unwrap();
        holds(
            &format!("{kind}, {dtype:?}, a growing step"),
            growing.step,
            step.past(from),
            0,
            0.6,
        );
        holds(
            &format!("{kind}, {dtype:?}, the grown states"),
            growing.state,
            held() - start,
            0,
            0.999,
        );
    }
}

/// The most `f` holds at once. On a card, where the thread that reads the bytes in use may not run
/// at a peak's time, of 48 runs.
fn most<T>(f: impl Fn() -> T) -> Got {
    f();
    if on_flex() {
        return peak(&f).1.into();
    }
    Got::of((0..48).map(|_| peak(&f).1).collect())
}

/// As [`most`], of 48 steps in place that each go on from the last.
fn most_of_steps(model: &Decoder, state: Vec<Tensor>) -> Got {
    let mut state = Some(state);
    let peaks = (0..48).map(|_| {
        let taken = state.take().unwrap();
        let (after, most) = peak(|| model.step_tensors(taken).unwrap());
        state = Some(after);
        most
    });
    Got::of(peaks.collect())
}

/// Tokens for sequences of these counts, end to end.
fn end_to_end(counts: &[usize]) -> Tensor {
    let tokens = counts.iter().sum();
    prompt(1, tokens).reshape(&[-1]).unwrap()
}

/// `hidden`'s last positions of sequences of `counts` tokens, as logits.
fn logits_after(model: &Decoder, hidden: &Tensor, counts: &[usize]) -> Tensor {
    let ends = counts.iter().scan(0, |at, n| {
        *at += *n as i32;
        Some(*at - 1)
    });
    let at = Tensor::from_i32(&ends.collect::<Vec<_>>(), &[counts.len()]).unwrap();
    model.logits(&hidden.take(&at, 0).unwrap()).unwrap()
}

#[test]
fn prompts_read_end_to_end_and_in_pieces_stay_within_the_sum() {
    let _alone = alone();
    let (rows, tokens) = (3, 128);
    for config in every(true) {
        for &dtype in dtypes() {
            let model = Decoder::init(&config, &mut Rng::new(1), dtype).unwrap();
            for piece in [tokens, 32] {
                let run = Run::new(rows, tokens, 0).with_stepping(Stepping::Growing);
                let run = run.with_reading(Reading::Extend {
                    tokens: piece,
                    held: tokens - piece,
                });
                let read = |counts: &[usize]| {
                    let ids = end_to_end(counts);
                    let mut cache = model.empty(rows).unwrap();
                    for _ in 0..tokens / piece {
                        let hidden = model.extend(&ids, counts, &mut cache).unwrap();
                        logits_after(&model, &hidden, counts);
                    }
                };
                let what = |lengths: &str| {
                    let kind = kind(&config);
                    format!("{kind}, {dtype:?}, prompts of {lengths} by {piece}")
                };
                let summed = sum(&config, dtype, run).prefill;
                let beside = flex_beside(&config, rows * piece);
                let got = |counts: [usize; 3]| {
                    // The last piece, which finds the most held.
                    let held = counts.map(|n| n * (tokens / piece - 1));
                    let reads = Reads::turns(&held, &counts);
                    most(|| read(&counts)).let_go(widest(&config, dtype, None, reads))
                };
                holds(&what("one length"), summed, got([piece; 3]), beside, 0.6);
                let got = got([piece, piece / 2, piece / 16]);
                holds(&what("other lengths"), summed, got, beside, 0.1);
            }
        }
    }
}

/// A call in which one sequence that holds little gets much, and those that hold much get a token
/// or none: every sequence's keys have room for the longest before the call and after it. Many
/// narrow layers, so that the states are most of what is held and attention's definition, where the
/// device runs it, the most beside them: on Flex in every dtype.
#[test]
fn turns_added_to_conversations_of_unequal_lengths_stay_within_the_sum() {
    let _alone = alone();
    let config = DecoderConfig {
        vocab: 256,
        hidden: 64,
        layers: 64,
        heads: 2,
        kv_heads: 2,
        intermediate: 64,
        layer_types: vec![LayerType::FullAttention; 64],
        ..small(true)
    };
    let rows = 4;
    for dtype in DTYPES {
        let model = Decoder::init(&config, &mut Rng::new(1), dtype).unwrap();
        for (before, counts) in [
            ([255, 255, 255, 1], [1, 1, 1, 255]),
            ([256, 256, 256, 56], [0, 0, 0, 200]),
        ] {
            let tokens = counts[3];
            let summed = |held| {
                let run = Run::new(rows, 256, 0).with_stepping(Stepping::Growing);
                let run = run.with_reading(Reading::Extend { tokens, held });
                sum(&config, dtype, run).prefill
            };
            let start = held();
            let (hidden, cache) = model.prefill_each(&end_to_end(&before), &before).unwrap();
            drop(hidden);
            let from = held() - start;
            let ids = end_to_end(&counts);
            let reads = Reads::turns(&before, &counts);
            let got = most(|| model.extend(&ids, &counts, &mut cache.clone()).unwrap()).past(from);
            let got = got.let_go(widest(&config, dtype, None, reads));
            let what = format!("{dtype:?}, {counts:?} to {before:?}");
            holds(&what, summed(before[0]), got, 0, 0.6);
            // As if all held what the one that gets the most does, it would not have been.
            assert!(
                got.most as u64 > summed(256 - tokens),
                "{what}: {}",
                got.most
            );
        }
    }
}

/// A few tokens to long conversations, on a model of one narrow layer: at the peak is what joining
/// the keys and the values to the tokens' own holds, and little beside. The keys and values that
/// the tokens see, gathered out of those end to end, are as large as the state before.
#[test]
fn a_short_turn_of_long_conversations_stays_within_the_sum() {
    let _alone = alone();
    if on_flex() {
        eprintln!("skipped: the definition of attention holds more than joining does");
        return;
    }
    let (rows, held_each, tokens) = (2, 2040, 8);
    let config = DecoderConfig {
        vocab: 256,
        hidden: 64,
        layers: 1,
        heads: 4,
        kv_heads: 4,
        intermediate: 64,
        max_positions: 2048,
        layer_types: vec![LayerType::FullAttention],
        ..small(true)
    };
    for dtype in [DType::BF16, DType::F16] {
        let model = Decoder::init(&config, &mut Rng::new(1), dtype).unwrap();
        let run = Run::new(rows, held_each + tokens, 0).with_stepping(Stepping::Growing);
        let run = run.with_reading(Reading::Extend {
            tokens,
            held: held_each,
        });
        let summed = sum(&config, dtype, run).prefill;
        let start = held();
        let counts = vec![held_each; rows];
        let (hidden, cache) = model.prefill_each(&end_to_end(&counts), &counts).unwrap();
        drop(hidden);
        let from = held() - start;
        let turn = vec![tokens; rows];
        let ids = end_to_end(&turn);
        let reads = Reads::turns(&counts, &turn);
        let got = most(|| model.extend(&ids, &turn, &mut cache.clone()).unwrap()).past(from);
        let got = got.let_go(widest(&config, dtype, None, reads));
        holds(&format!("{dtype:?}, a short turn"), summed, got, 0, 0.6);
    }
}

/// A packed projection's weight, unpacked for more tokens than the kernel decodes by, its bias in
/// f32, and the partial sums the decoding kernel adds up are in the sum. Flex unpacks in ways of
/// its own, which the sum does not count.
#[test]
fn a_packed_models_prompts_and_steps_stay_within_the_sum() {
    let _alone = alone();
    if on_flex() {
        eprintln!("skipped: the sum is of a card's kernels");
        return;
    }
    let (rows, tokens, answer) = (3, 128, 16);
    // One whose feed-forward is so wide that unpacking it is the peak of reading a prompt, and its
    // products' partial sums that of a step.
    let wide = DecoderConfig {
        vocab: 256,
        hidden: 2048,
        layers: 1,
        heads: 2,
        kv_heads: 2,
        intermediate: 8192,
        layer_types: vec![LayerType::FullAttention],
        ..small(true)
    };
    for config in [small(true), hybrid(true), wide] {
        let dir = write(&config, DType::BF16, true);
        let files = open(&dir);
        let model = Decoder::from_checkpoint(&config, &files, DType::BF16).unwrap();
        let weights = Weights::Of(&files);
        let run = Run::new(rows, tokens, answer);
        let summed = |run| need(&config, DType::BF16, &weights, &run).unwrap();
        let growing = summed(run.with_stepping(Stepping::Growing));
        let group = Some(QuantOptions::default().group);
        let late = widest(&config, DType::BF16, group, Reads::batch(rows, tokens));
        let got = most(|| read(&model, rows, tokens)).let_go(late);
        let what = format!("{}, packed, the prompts", kind(&config));
        holds(&what, growing.prefill, got, 0, 0.6);
        let next = end_to_end(&[rows]);
        let start = held();
        let cache = read(&model, rows, tokens).1;
        let state = model.step_state(&cache, &next, run.positions()).unwrap();
        drop(cache);
        let from = held() - start;
        let got = most_of_steps(&model, state).past(from);
        let what = format!("{}, packed, a step", kind(&config));
        holds(&what, summed(run).step, got, 0, 0.6);
    }
}

/// Many query heads of one key-value head over a long cache, in a narrow model of one layer: at the
/// peak of a step is what attention's kernel sums of each split of the cache, and little but the
/// states beside. The sum is of a card of the most processors; one of few splits the cache in few,
/// and may hold little more than the states, a third of the sum. The heads are as many as the
/// kernel's shared memory has room for on AMD's cards too.
#[test]
fn a_step_over_a_long_cache_stays_within_the_sum() {
    let _alone = alone();
    if on_flex() {
        eprintln!("skipped: its products' working buffers, not in the sum, grow with its threads");
        return;
    }
    let config = DecoderConfig {
        vocab: 256,
        hidden: 64,
        layers: 1,
        heads: 8,
        kv_heads: 1,
        head_dim: 256,
        rotary_dim: 256,
        intermediate: 64,
        max_positions: 1120,
        layer_types: vec![LayerType::FullAttention],
        ..small(true)
    };
    let (tokens, next) = (1056, end_to_end(&[1]));
    for &dtype in dtypes() {
        let model = Decoder::init(&config, &mut Rng::new(1), dtype).unwrap();
        let run = Run::new(1, tokens, config.max_positions - tokens);
        let start = held();
        let cache = read(&model, 1, tokens).1;
        let state = model.step_state(&cache, &next, run.positions()).unwrap();
        drop(cache);
        let from = held() - start;
        let got = most_of_steps(&model, state).past(from);
        let what = format!("{dtype:?}, a step over a long cache");
        holds(&what, sum(&config, dtype, run).step, got, 0, 0.3);
    }
}

#[test]
fn sequences_put_in_a_batch_and_joined_stay_within_the_sum() {
    let _alone = alone();
    let (rows, tokens, answer) = (3, 128, 64);
    for config in every(true) {
        for &dtype in dtypes() {
            let model = Decoder::init(&config, &mut Rng::new(1), dtype).unwrap();
            let run = Run::new(rows, tokens, answer).with_together(1);
            let capacity = run.positions();
            let next = |rows| end_to_end(&[rows]);
            let beside = flex_beside(&config, tokens);
            // The widest of reading one prompt, and of a state of `rows` sequences.
            let late = |rows, positions| {
                let reading = widest(&config, dtype, None, Reads::batch(1, tokens));
                reading.max(widest_state(&config, dtype, rows, positions))
            };

            // One state for the batch, and each sequence put in its row as it has been read.
            let summed = sum(&config, dtype, run.with_stepping(Stepping::Rows));
            let got = most(|| {
                let none = model.empty(rows).unwrap();
                let batch = model.step_state(&none, &next(rows), capacity).unwrap();
                drop(none);
                let mut stepper = Stepper::new(StepOptions::default());
                let mut batch = State::new(batch);
                for at in 0..rows {
                    let (logits, cache) = read(&model, 1, tokens);
                    drop(logits);
                    let own = model.step_state(&cache, &next(1), capacity).unwrap();
                    batch = stepper.put(batch, at, &own).unwrap();
                }
            });
            let got = got.let_go(late(rows, capacity));
            let what = format!("{}, {dtype:?}, put in a batch", kind(&config));
            holds(&what, summed.prefill, got, beside, 0.6);

            // Caches joined as they have been read, each as long as it gets.
            let run = Run::new(rows, tokens, 0).with_together(1);
            let summed = sum(&config, dtype, run.with_stepping(Stepping::Growing));
            let got = most(|| {
                let mut all: Option<Cache> = None;
                for _ in 0..rows {
                    let (logits, cache) = read(&model, 1, tokens);
                    drop(logits);
                    all = Some(match all {
                        None => cache,
                        Some(all) => Cache::join(&[&all, &cache]).unwrap(),
                    });
                }
            });
            let got = got.let_go(late(rows, tokens));
            let what = format!("{}, {dtype:?}, joined", kind(&config));
            holds(&what, summed.prefill, got, beside, 0.6);

            // One more joined to so many that the two copies are more than reading its prompt, by
            // attention's definition too. All are of one length, so that none is lengthened, which
            // the sum has room for.
            let many = 48;
            let run = Run::new(many, tokens, 0).with_together(1);
            let summed = sum(&config, dtype, run.with_stepping(Stepping::Growing));
            let start = held();
            let one = read(&model, 1, tokens).1;
            let others = Cache::join(&vec![&one; many - 1]).unwrap();
            let from = held() - start;
            let got = most(|| Cache::join(&[&others, &one]).unwrap()).past(from);
            let got = got.let_go(late(many, tokens));
            let what = format!("{}, {dtype:?}, joined to many", kind(&config));
            let beside = flex_states(&config, 1, tokens);
            holds(&what, summed.prefill, got, beside, 0.6);
        }
    }
}

#[test]
fn a_step_that_is_recorded_stays_within_the_sum() {
    let _alone = alone();
    if on_flex() {
        eprintln!("skipped: Flex records nothing");
        return;
    }
    let (rows, tokens, answer) = (3, 128, 384);
    for config in every(true) {
        let model = Decoder::init(&config, &mut Rng::new(1), DType::BF16).unwrap();
        let run = Run::new(rows, tokens, answer);
        let options = StepOptions::default().with_replay(true);
        let steps = |stepper: &mut Stepper, mut state: State| {
            for _ in 0..3 {
                state = stepper.step(state, |t| model.step_tensors(t)).unwrap();
            }
            state
        };
        let made = || {
            let (_, cache) = read(&model, rows, tokens);
            let next = end_to_end(&[rows]);
            let state = model.step_state(&cache, &next, run.positions());
            State::new(state.unwrap())
        };
        // Once before counting, for what is made once.
        drop(steps(&mut Stepper::new(options), made()));
        let mut got = 0;
        for _ in 0..8 {
            let start = held();
            let state = made();
            let from = held() - start;
            let mut stepper = Stepper::new(options);
            got = got.max(from + peak(|| steps(&mut stepper, state)).1);
        }
        let summed = sum(&config, DType::BF16, run.with_replay(true)).step;
        let what = format!("{}, a recorded step", kind(&config));
        holds(&what, summed, got, 0, 0.7);
        let unrecorded = sum(&config, DType::BF16, run).step;
        assert!(got as u64 > unrecorded, "{got}, not past {unrecorded}");
    }
}

#[test]
fn a_sequence_dropped_between_two_steps_gives_its_state_back() {
    let _alone = alone();
    let config = small(true);
    let model = Decoder::init(&config, &mut Rng::new(1), DType::BF16).unwrap();
    let next = prompt(1, 1).reshape(&[-1]).unwrap();
    let lengths = [200, 64, 120];
    let mut caches: Vec<_> = lengths
        .iter()
        .map(|&t| Some(read(&model, 1, t).1))
        .collect();
    let step = |caches: &mut Vec<Option<_>>| -> Vec<Vec<f32>> {
        let running = caches.iter_mut().flatten();
        running
            .map(|c| model.step(&next, c).unwrap().to_f32().unwrap())
            .collect()
    };
    step(&mut caches);
    let mut twin = caches.clone();
    let before = held();
    twin[0] = None;
    assert!(near(held(), before), "a clone shares its tensors");
    drop(twin);
    caches[0] = None;
    let freed = (before - held()) as u64;
    let state = sum(&config, DType::BF16, Run::new(1, lengths[0], 1)).state;
    eprintln!(
        "dropped a sequence of {}: {freed} bytes back, its state {state}",
        lengths[0] + 1
    );
    assert!(near(freed as usize, state as usize), "{freed} of {state}");
    // On a card the pages it was in go back to the device when the pools are asked for them.
    dash_mag::clear_cache();
    if let Some(m) = dash_mag::memory() {
        eprintln!("after clear_cache: {} in use, {} kept", m.active, m.cache);
    }
    // The others go on as they would have.
    let alone = {
        let (_, mut cache) = read(&model, 1, lengths[1]);
        model.step(&next, &mut cache).unwrap();
        model.step(&next, &mut cache).unwrap().to_f32().unwrap()
    };
    assert_eq!(step(&mut caches)[0], alone);
}

#[test]
fn a_need_past_the_limit_is_refused_before_anything_is_allocated() {
    let _alone = alone();
    let config = small(false);
    let run = Run::new(2, 256, 64);
    let before = held();
    let need = sum(&config, DType::BF16, run);
    let peak = need.peak();
    assert!(need.within(peak).is_ok());
    let why = need.within(peak - 1).unwrap_err().0;
    assert!(why.contains(&peak.to_string()), "{why}");
    // Less, if what an earlier test's thread kept has gone since.
    assert!(held() < before + (64 << 10));
    // Sequences and lengths past any device are figures too, not a wrap to a small one.
    let mut endless = config.clone();
    endless.max_positions = usize::MAX;
    let run_on = Run::new(usize::MAX, usize::MAX / 2, usize::MAX / 2);
    assert!(
        sum(&endless, DType::BF16, run_on)
            .within(u64::MAX - 1)
            .is_err()
    );
    let packed = Weights::Packed(QuantOptions::default());
    let packed = dash_models::memory::need(&endless, DType::BF16, &packed, &run_on).unwrap();
    assert!(packed.within(u64::MAX - 1).is_err());
    // What the configuration or the run does not hold is refused.
    let refused = |run: Run| need_of(&config, run).unwrap_err();
    for run in [
        Run::new(0, 16, 16),
        Run::new(1, 0, 16),
        Run::new(1, 512, 1),
        run.with_together(0),
        run.with_together(3),
        // No token, more than the prompt, and too few to come to it.
        run.with_reading(Reading::Extend {
            tokens: 0,
            held: 256,
        }),
        run.with_reading(Reading::Extend {
            tokens: 257,
            held: 0,
        }),
        run.with_reading(Reading::Extend {
            tokens: 1,
            held: 257,
        }),
        run.with_reading(Reading::Extend {
            tokens: 100,
            held: 100,
        }),
    ] {
        refused(run);
    }
}

fn need_of(config: &DecoderConfig, run: Run) -> dash_mag::Result<Need> {
    need(config, DType::BF16, &Weights::Dense, &run)
}

#[test]
fn reading_fewer_prompts_together_takes_less() {
    let config = small(false);
    let all = Run::new(8, 256, 64);
    let at_once = sum(&config, DType::BF16, all);
    let in_turn = sum(&config, DType::BF16, all.with_together(1));
    assert_eq!(at_once.state, in_turn.state);
    assert_eq!(at_once.step, in_turn.step);
    assert!(in_turn.prefill < at_once.prefill, "{in_turn:?} {at_once:?}");
}

/// Past the states, steps that grow leave only what CubeCL keeps of shapes it had not seen: as much
/// for a model of eight layers as of two, there when the states are gone, and nothing more when the
/// same steps are taken again.
#[test]
fn steps_that_grow_leave_no_more_than_their_shapes() {
    let _alone = alone();
    if on_flex() {
        eprintln!("skipped: Flex launches no kernels");
        return;
    }
    let (rows, tokens, answer, dtype) = (3, 32, 64, DType::BF16);
    let next = prompt(rows, 1).reshape(&[-1]).unwrap();
    // What is held past the summed states after the steps, and once the states are gone.
    let left = |layers| {
        let config = DecoderConfig {
            layers,
            layer_types: vec![LayerType::FullAttention; layers],
            ..small(true)
        };
        let model = Decoder::init(&config, &mut Rng::new(1), dtype).unwrap();
        let run = Run::new(rows, tokens, answer).with_stepping(Stepping::Growing);
        let state = sum(&config, dtype, run).state;
        let start = held();
        let (logits, mut cache) = read(&model, rows, tokens);
        drop(logits);
        for _ in 0..answer {
            let hidden = model.step(&next, &mut cache).unwrap();
            drop(model.logits(&hidden).unwrap());
        }
        let past = held() - start - state as usize;
        drop(cache);
        (past, held() - start)
    };
    let (past, after) = left(2);
    println!("{past} bytes past the states after {answer} steps, {after} once they are gone");
    assert_eq!(past, after);
    assert!(past <= 2048 * 16 * answer, "{past} bytes");
    assert_eq!(left(2), (0, 0), "the same steps again");
    assert_eq!(left(8), (0, 0), "the same steps, of more layers");
}
