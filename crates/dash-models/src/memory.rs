//! What a decoder needs of the device's memory, summed before anything is allocated: from its
//! configuration, how its weights are held, and how many sequences run to what length. The sum
//! gives figures; whether to take a request on is the caller's to decide.
//!
//! ```no_run
//! use dash_mag::{DType, ops::QuantFormat};
//! use dash_models::{Checkpoint, Decoder, DecoderConfig};
//! use dash_models::checkpoint::gptq_options;
//! use dash_models::memory::{Run, Weights, need};
//!
//! # fn main() -> dash_mag::Result<()> {
//! let text = std::fs::read_to_string("model/config.json").unwrap();
//! let mut config = DecoderConfig::from_transformers(&text)?;
//! let mut files = Checkpoint::open("model")?;
//! if let Some(options) = gptq_options(&text, QuantFormat::SymmetricV1)? {
//!     files = files.with_gptq(options);
//! }
//! // Four conversations of up to 8192 tokens read and 1024 written, their prompts read one at a
//! // time.
//! let run = Run::new(4, 8192, 1024).with_together(1);
//! config.max_positions = run.positions();
//! let need = need(&config, DType::BF16, &Weights::Of(&files), &run)?;
//! println!("weights {}, state {}, at most {}", need.weights, need.state, need.peak());
//! need.within(14 << 30)?; // an error here, before anything is allocated
//! let model = Decoder::from_checkpoint(&config, &files, DType::BF16)?;
//! # let _ = model;
//! # Ok(())
//! # }
//! ```
//!
//! # What it counts
//!
//! The bytes of every tensor alive at once at the worst moment: the weights and the rotation's
//! tables; the sequences' states, keys and values at the model's dtype and as long as the
//! sequence, linear attention's in f32 and of one size whatever its length; and the activations,
//! by walking each layer as [`Decoder::prefill`](crate::Decoder::prefill),
//! [`Decoder::extend`](crate::Decoder::extend) and the steps run it, every tensor held for as long
//! as the code holds it, the kernels' own working buffers and a packed projection unpacked for a
//! prompt among them. Linear attention's rule runs in f32 over whole prompts, whatever the
//! model's dtype, and keeps a state for every chunk of each while it does
//! ([`dash_mag::kernels::CHUNK`] tokens): its working memory grows with the tokens read in one
//! call, and is most of what such a decoder needs to read a long prompt. [`Reading::Extend`] reads
//! one in pieces.
//!
//! What the calls that move states about are taken to be:
//!
//! - [`Decoder::prefill_each`](crate::Decoder::prefill_each) is [`Reading::Extend`] with pieces as
//!   long as the longest prompt and none held, each of the prompts read together taken to be that
//!   long.
//! - [`Decoder::step_state`](crate::Decoder::step_state) copies the keys and values of the
//!   prompts just read, and shares the rest; [`Stepper::put`](dash_mag::step::Stepper::put) writes
//!   them into the batch's state in place, where [`Stepping::Rows`] has both held.
//! - [`Cache::join`](crate::decoder::Cache::join) holds the caches it joins and the one it makes:
//!   where the steps grow, the prompts just read are taken to be joined to the sequences already
//!   there. [`Cache::select`](crate::decoder::Cache::select) and
//!   [`Decoder::cache`](crate::Decoder::cache) copy the rows they take, which a growing step's two
//!   states have room for, and [`Stepping::Rows`]'s for as many rows as prompts are read together.
//!   Under [`Stepping::Fixed`] add the state of the rows taken.
//! - A step that is recorded to be replayed holds the state three times over while it records, on
//!   the first step of each set of shapes: [`Run::with_replay`].
//!
//! # What it does not count
//!
//! - The allocator's pools: what CubeCL reserves of the device past the bytes in use, in pages it
//!   keeps for reuse. [`dash_mag::memory`]'s `cache` is that. On CUDA the most reserved was 3 to 5
//!   percent past [`Need::peak`] for a model of 1.5 billion parameters, 16 to 29 for one of 0.5,
//!   and 2 to 23 for one of 0.8 with linear attention. What a dropped sequence held is the
//!   process's to use again at once; [`dash_mag::clear_cache`] gives the card back only the pages
//!   nothing is left in.
//! - What CubeCL keeps of each new shape a kernel is launched with: a buffer of its sizes, strides
//!   and numbers, of 2 KiB at most, for the next launch with the same. Steps that grow have new
//!   shapes at every length, so that this grows with the positions stepped over, the first time,
//!   and not with the model or the sequences: about 600 bytes a step on a Radeon 890M, whether 2
//!   layers or 8, 512 wide or 2048. It outlives the states. CubeCL keeps 4096 of them a stream, 8
//!   MiB at the most, and beside those what a recording holds.
//! - What each recording keeps reserved for itself. The figures above are of one batch at most
//!   recorded; with four batches of one sequence, each recorded by a stepper of its own, CubeCL
//!   reserved 3.2 and 1.7 times [`Need::peak`] for the models of 0.5 and 0.8 billion parameters.
//!   One batch with a row for each sequence ([`Stepping::Rows`]) is recorded once.
//! - What else uses the card: the desktop, other processes, the driver's own context.
//!   [`dash_mag::device_memory`] is the card's whole memory, not what is free of it: a caller that
//!   compares with it takes these off first.
//! - Adapters, a caller's own tensors, logits of more than one position a sequence, and gradients.
//! - What the definitions of the operations beside attention hold where a device runs them in the
//!   kernels' place: the sum takes linear attention's kernels to run in every dtype. Flex runs the
//!   definitions alone, in f32, beside working buffers of its products, and the state of a prompt
//!   just read by linear attention holds there, until a step has replaced it, the whole projection
//!   the convolution read.
//!
//! # Which attention it counts
//!
//! Attention's definition holds the scores of every query and key in f32, which grow with the
//! square of a prompt: 8192 tokens of 14 heads take 7.5 GB for them. The kernels hold none. Which
//! of the two runs is asked of the device in use ([`dash_mag::kernels`]), for reading prompts and
//! for a step apart, so that a sum is of the device it is made on:
//!
//! - CUDA cards of compute capability 8.0 and later, and AMD's RDNA4 under ROCm, have kernels for
//!   both in bf16 and f16, for heads of 64, 128 or 256 features; a step's take at most 16 query
//!   heads to a key-value head.
//! - ROCm devices without RDNA4's matrix products, as the integrated GPUs of RDNA 3.5, run the
//!   definition to read prompts, in every dtype, and the kernels in a step. There a prompt read
//!   alone and in pieces ([`Reading::Extend`]) holds fewer scores at once.
//! - Any device runs the definition in f32 and for heads of other sizes, and Flex always.
//! - On MLX the answer is by dtype and shape alone, as for the first of these.
//!
//! # What it was held to
//!
//! [`Need::within`] promises only as much as was measured of the device it is asked about:
//!
//! - CUDA (an RTX 5070 Ti): the most bytes in use were 0.91 to 1.00 of [`Need::peak`] for Qwen2.5
//!   of 0.5 and 1.5 billion parameters, dense and packed, and 0.80 to 1.00 for Qwen3.5 of 0.8,
//!   prompts of 512 to 32768 tokens and 1 to 8 sequences. No larger model was run. The small
//!   models of the tests are within the sum there, whichever way they read and step.
//! - Flex: the small models in f32, every byte counted, with what the last section says that the
//!   sum leaves out allowed for: the products' buffers and the projection the convolution read.
//! - ROCm on an integrated GPU of RDNA 3.5 (a Radeon 890M), which runs attention's definition to
//!   read prompts: the small models of the tests are within the sum, but for what CubeCL
//!   keeps of new shapes (above), up to 20 KB of it after 16 steps. No published model was run
//!   there.
//! - ROCm on an RDNA4 card (a Radeon AI PRO R9700), which has attention's kernels: the small models
//!   of the tests are within the sum, rows padded as on CUDA. Buffers let go are counted beside the
//!   next ones for a moment more often there than on CUDA: up to 1.19 times the sum in reading a
//!   prompt, by one feed-forward's activation. No published model was run there.
//! - MLX: not measured. It pads nothing, and what its operations hold beside their outputs is not
//!   what is summed here.

use dash_mag::ops::QuantOptions;
use dash_mag::{DType, Error, Result, kernels};
use safetensors::tensor::Dtype;

use crate::checkpoint::Checkpoint;
use crate::decoder::{DecoderConfig, LayerType, LinearAttentionConfig, text_root};

/// How a decoder's weights are held.
#[derive(Clone, Copy, Debug)]
pub enum Weights<'a> {
    /// Every one in the model's dtype, from files that have them in it (from another dtype each
    /// passes through f32 as it loads, which [`Weights::Of`] counts and this cannot).
    Dense,
    /// Every projection of every layer packed in 4 bits, the rest in the model's dtype.
    Packed(QuantOptions),
    /// As these files hold them: packed where they are packed, projection by projection. What the
    /// loader passes over, a vision part or multi-token prediction, is not counted.
    Of(&'a Checkpoint),
}

/// How the prompts are read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Reading {
    /// Whole, by [`crate::Decoder::prefill`]: those read together are of one length.
    #[default]
    Prefill,
    /// By [`crate::Decoder::extend`], a call taking at most `tokens` of each sequence: of prompts
    /// whose lengths differ, of one read in pieces, or of a turn added to a conversation whose
    /// states were kept, where [`Run::prompt`] is the most positions a sequence holds after it and
    /// `held` the most one holds before it. The states before the call are held beside those after
    /// it, and attention's keys gathered from both, every one with room for the longest: a
    /// sequence that holds much and gets one token makes the call cost what it holds, for each of
    /// the sequences. Prompts read in pieces from nothing hold at most [`Run::prompt`] less
    /// `tokens` before a call; read whole, `held` 0, this is [`crate::Decoder::prefill_each`].
    Extend { tokens: usize, held: usize },
}

/// How the steps keep the sequences' states.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Stepping {
    /// At the length they end at, written in place: [`crate::Decoder::step_state`] and
    /// [`crate::Decoder::step_tensors`].
    #[default]
    Fixed,
    /// The same, in one state with a row for every sequence, made before any prompt is read (from
    /// [`crate::Decoder::empty`]) and stepped as sequences come and go, each put in its row by
    /// [`dash_mag::step::Stepper::put`]: the whole batch's state is held while a prompt is read.
    Rows,
    /// Grown by a position a step: [`crate::Decoder::step`], which holds the state before the step
    /// and the one after it until the step has run: twice the state, where the sequences step in
    /// one batch as the sum takes them to, and less where they step apart.
    Growing,
}

/// The sequences run, and to what length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    /// Sequences held at once.
    pub sequences: usize,
    /// The most tokens of a prompt.
    pub prompt: usize,
    /// The most tokens of an answer.
    pub answer: usize,
    /// Prompts read in one call, at most [`Run::sequences`]: the activations grow with it. Each
    /// call's states are taken to be put to their full length, where the steps are in place, and
    /// the prompts' own dropped, before the next call.
    pub together: usize,
    pub reading: Reading,
    pub stepping: Stepping,
    /// Whether steps in place are recorded and replayed
    /// ([`StepOptions::replay`](dash_mag::step::StepOptions)), on a device that records. A growing
    /// step has another shape each time, and is taken not to be.
    pub replay: bool,
}

impl Run {
    /// `sequences` of `prompt` tokens read, all at once, and `answer` written, in place.
    pub fn new(sequences: usize, prompt: usize, answer: usize) -> Self {
        Self {
            sequences,
            prompt,
            answer,
            together: sequences,
            reading: Reading::default(),
            stepping: Stepping::default(),
            replay: false,
        }
    }

    /// The same, `together` prompts read in one call.
    pub fn with_together(self, together: usize) -> Self {
        Self { together, ..self }
    }

    /// The same, reading prompts as `reading` says.
    pub fn with_reading(self, reading: Reading) -> Self {
        Self { reading, ..self }
    }

    /// The same, stepping as `stepping` says.
    pub fn with_stepping(self, stepping: Stepping) -> Self {
        Self { stepping, ..self }
    }

    /// The same, its steps in place recorded and replayed or not.
    pub fn with_replay(self, replay: bool) -> Self {
        Self { replay, ..self }
    }

    /// The positions a sequence takes at most: what [`DecoderConfig::max_positions`] must hold,
    /// and need not pass.
    pub fn positions(&self) -> usize {
        self.prompt.saturating_add(self.answer)
    }
}

/// The bytes a decoder needs, each part of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Need {
    /// The weights and the rotation's tables, held for as long as the model is. (On MLX, which
    /// rotates without tables, less.)
    pub weights: u64,
    /// Every sequence's state at its full length.
    pub state: u64,
    /// The most past the weights while they load: a table of the rotation in f32 before it is
    /// rounded and, where the files hold tensors in another dtype than the model's, the largest of
    /// those as it passes through f32.
    pub loading: u64,
    /// The most beside the weights while prompts are read, the states held then among it.
    pub prefill: u64,
    /// The most beside the weights during a step, the states among it.
    pub step: u64,
}

impl Need {
    /// The most held at once.
    pub fn peak(&self) -> u64 {
        let beside = self.loading.max(self.prefill).max(self.step);
        self.weights.saturating_add(beside)
    }

    /// Refuses a need past `limit` bytes. The limit is the caller's figure: what is free of the
    /// device, less what the sum does not count ([this module](self)).
    pub fn within(&self, limit: u64) -> Result<()> {
        let peak = self.peak();
        if peak <= limit {
            return Ok(());
        }
        Err(Error(format!(
            "memory: {peak} bytes needed at the peak and {limit} given: weights {}, and beside \
             them {} as they load, {} reading prompts, {} in a step ({} of it the sequences' \
             states)",
            self.weights, self.loading, self.prefill, self.step, self.state
        )))
    }
}

/// `a * b * ..` in bytes; a product past `u64` is held at its largest, which no limit admits.
fn bytes(factors: &[usize]) -> u64 {
    let times = |all: u64, &n: &usize| all.saturating_mul(n as u64);
    factors.iter().fold(1, times)
}

/// The bytes of `count` rows of `width` elements of `size`: each row begins at a multiple of the
/// next power of two of its length, to 512 bytes, as CubeCL lays tensors out on CUDA. (On ROCm it
/// is to the card's own alignment, and Flex and MLX pad nothing.)
fn rows(count: &[usize], width: usize, size: usize) -> u64 {
    let length = width.saturating_mul(size).max(1);
    let to = length
        .checked_next_power_of_two()
        .map_or(512, |p| p.clamp(16, 512));
    let row = length.checked_next_multiple_of(to).unwrap_or(usize::MAX);
    bytes(count).saturating_mul(row as u64)
}

/// Whether rows of `width` elements of `size` have none between them.
fn close(width: usize, size: usize) -> bool {
    rows(&[], width, size) == bytes(&[width, size])
}

/// Whether a part of each row, `width` elements of `size` from a row's start or before its end, is
/// read where it is: CubeCL cuts at multiples of 512 bytes on CUDA, and copies what is not.
fn in_place(width: usize, size: usize) -> bool {
    width.saturating_mul(size).is_multiple_of(512)
}

fn dtype_size(dtype: DType) -> Result<usize> {
    match dtype {
        DType::F32 => Ok(4),
        DType::BF16 | DType::F16 => Ok(2),
        other => Err(Error(format!("decoder: weights of {other:?}"))),
    }
}

/// The bytes alive as an operation follows another, and the most there were.
#[derive(Clone, Copy, Debug, Default)]
struct Live {
    now: u64,
    peak: u64,
}

impl Live {
    fn from(now: u64) -> Self {
        Self { now, peak: now }
    }

    /// Allocates `bytes`, held until [`Live::free`].
    fn hold(&mut self, bytes: u64) {
        self.now = self.now.saturating_add(bytes);
        self.peak = self.peak.max(self.now);
    }

    /// Allocates `bytes` that one operation gives back.
    fn pass(&mut self, bytes: u64) {
        self.peak = self.peak.max(self.now.saturating_add(bytes));
    }

    fn free(&mut self, bytes: u64) {
        self.now = self.now.saturating_sub(bytes);
    }
}

/// One projection: its features, whether it adds a bias, the dtype of what it multiplies, and the
/// group it is packed in, if it is.
struct Projection {
    dtype: DType,
    inp: usize,
    out: usize,
    bias: bool,
    packed: Option<usize>,
}

impl Projection {
    fn weight(&self, size: usize) -> u64 {
        let bias = if self.bias {
            rows(&[], self.out, size)
        } else {
            0
        };
        let weight = match self.packed {
            // Eight values an i32, and a scale of f16 a group and output.
            Some(group) => {
                let scales = rows(&[self.inp / group], self.out, 2);
                rows(&[self.inp / 8], self.out, 4).saturating_add(scales)
            }
            None => rows(&[self.out], self.inp, size),
        };
        weight.saturating_add(bias)
    }

    /// Runs it over `tokens` rows, its output held.
    fn run(&self, live: &mut Live, tokens: usize, size: usize) {
        let out = rows(&[tokens], self.out, size);
        if let Some(group) = self.packed {
            // A few rows' kernel reads it packed, the inputs split into runs of groups, and adds
            // up the runs' f32 sums after, as RDNA4's does for more. Elsewhere the weight is
            // unpacked to the activations' dtype first for more.
            let dims = [tokens, self.inp, self.out];
            let beside = match kernels::packed_runs(self.dtype, dims, group) {
                Some(runs) => bytes(&[runs, tokens, self.out, 4]),
                None => rows(&[self.inp], self.out, size).max(rows(&[self.out], self.inp, size)),
            };
            live.pass(out.saturating_add(beside));
            if self.bias {
                // The product, then it and the sum, in f32.
                live.pass(rows(&[tokens], self.out, 4).saturating_mul(2));
            }
        } else if self.bias {
            live.pass(out.saturating_mul(2));
        }
        live.hold(out);
    }
}

/// One pass over some tokens of every sequence in a batch.
#[derive(Clone, Copy)]
struct Pass {
    call: Call,
    batch: usize,
    /// The tokens, of all the sequences.
    tokens: usize,
    /// The positions each sequence has after them.
    seen: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Call {
    /// Whole prompts of one length.
    Prefill,
    /// Tokens end to end, on a cache of `before` positions a sequence.
    Extend { before: usize },
    /// A token a sequence, its state kept at its full length and written in place.
    InPlace,
    /// A token a sequence, its state made anew, a position longer.
    Grown,
}

impl Pass {
    fn reads(&self) -> bool {
        matches!(self.call, Call::Prefill | Call::Extend { .. })
    }

    /// Whether the tokens are one row, a sequence alone or several end to end: CubeCL then copies
    /// rows that are not close together as it splits them into heads, and otherwise does not.
    fn one_row(&self) -> bool {
        self.batch == 1 || matches!(self.call, Call::Extend { .. })
    }
}

/// How a layer mixes the sequence's positions: what differs between one family's layers and
/// another's. Each kind gives its projections, its other weights, its state and the walk of its
/// own operations; the rest of the sum is the same for all.
enum Mixer {
    Attention(Attention),
    Linear(LinearAttention),
}

/// Rotary attention against keys and values.
struct Attention {
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    /// The features of a head that are turned.
    rotary: usize,
    /// Whether the queries' projection gives an output gate beside them.
    gate: bool,
    /// The queries' and keys' norms, if they have them.
    norm: Option<Norm>,
    dtype: DType,
    q: Projection,
    k: Projection,
    v: Projection,
    o: Projection,
}

/// Linear attention: a causal convolution, then the gated delta rule.
struct LinearAttention {
    of: LinearAttentionConfig,
    qkv: Projection,
    z: Projection,
    b: Projection,
    a: Projection,
    o: Projection,
}

/// How an RMSNorm's weight is held.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Norm {
    /// At the model's dtype, multiplied by after the rounding.
    Own,
    /// In f32, multiplied by before it.
    Wide,
}

impl Norm {
    fn of(config: &DecoderConfig) -> Self {
        match config.norm_from_one {
            true => Self::Wide,
            false => Self::Own,
        }
    }

    fn weight(self, features: usize, size: usize) -> u64 {
        match self {
            Self::Own => rows(&[], features, size),
            Self::Wide => rows(&[], features, 4),
        }
    }

    /// The norm of `count` rows of `width`, its output held: in f32 the input, its squares, then
    /// the quotient in their place, and the product with the weight beside it there or, rounded,
    /// after.
    fn run(self, live: &mut Live, count: &[usize], width: usize, size: usize) {
        let (wide, own) = (rows(count, width, 4), rows(count, width, size));
        let rounded = if size == 4 { 0 } else { own };
        live.pass(wide.saturating_mul(2).saturating_add(match self {
            Self::Own => rounded,
            Self::Wide if size == 4 => 0,
            Self::Wide => wide,
        }));
        live.hold(own);
    }
}

impl Mixer {
    fn projections(&self) -> Vec<&Projection> {
        match self {
            Self::Attention(m) => vec![&m.q, &m.k, &m.v, &m.o],
            Self::Linear(m) => vec![&m.qkv, &m.z, &m.b, &m.a, &m.o],
        }
    }

    /// Its weights beside the projections'.
    fn others(&self, size: usize) -> u64 {
        match self {
            Self::Attention(m) => {
                let norm = m.norm.map_or(0, |n| n.weight(m.head_dim, size));
                norm.saturating_mul(2)
            }
            Self::Linear(m) => {
                let l = &m.of;
                let conv = rows(&[l.channels()], l.conv_kernel, size);
                conv.saturating_add(rows(&[2], l.value_heads, 4))
                    .saturating_add(rows(&[], l.value_dim, size))
            }
        }
    }

    /// The state of `batch` sequences of `positions`.
    fn state(&self, batch: usize, positions: usize, size: usize) -> u64 {
        match self {
            Self::Attention(m) => rows(&[2, batch, positions, m.kv_heads], m.head_dim, size),
            Self::Linear(m) => m.conv(batch).saturating_add(m.delta(batch)),
        }
    }

    /// The part of it as long as the sequence, which a state of another length copies.
    fn grows(&self, batch: usize, positions: usize, size: usize) -> u64 {
        match self {
            Self::Attention(_) => self.state(batch, positions, size),
            Self::Linear(_) => 0,
        }
    }

    /// The operations between the norm and the residual: leaves held their output and the state
    /// they made, which it gives, 0 where the state was written in place.
    fn run(&self, live: &mut Live, pass: &Pass, size: usize) -> u64 {
        let before = live.now;
        let (made, out) = match self {
            Self::Attention(m) => {
                m.run(live, pass, size);
                let made = match pass.call {
                    Call::InPlace => 0,
                    _ => self.state(pass.batch, pass.seen, size),
                };
                (made, &m.o)
            }
            Self::Linear(m) => {
                m.run(live, pass, size);
                (self.state(pass.batch, pass.seen, size), &m.o)
            }
        };
        let out = rows(&[pass.tokens], out.out, size);
        live.now = before.saturating_add(made).saturating_add(out);
        made
    }
}

impl Attention {
    fn run(&self, live: &mut Live, pass: &Pass, size: usize) {
        let &Pass {
            call,
            batch,
            tokens,
            seen,
        } = pass;
        let d = self.head_dim;
        let (queries, keys) = (
            rows(&[tokens, self.heads], d, size),
            rows(&[tokens, self.kv_heads], d, size),
        );
        // What goes once the heads are formed, but for the queries' own.
        let mut formed = 0;
        self.q.run(live, tokens, size);
        let projected = rows(&[tokens], self.q.out, size);
        let split = pass.one_row() && !close(self.q.out, size);
        if split {
            live.hold(projected);
            formed = projected;
        }
        // The gate and the queries cut out of what holds them both, which stays if either reads it.
        let cut = self.gate && !in_place(d, size);
        if cut {
            live.hold(queries.saturating_mul(2));
            formed = formed.saturating_add(projected);
        }
        for projection in [&self.k, &self.v] {
            projection.run(live, tokens, size);
            if pass.one_row() && !close(projection.out, size) {
                live.pass(keys);
            }
        }
        if let Some(norm) = self.norm {
            norm.run(live, &[tokens, self.heads], d, size);
            norm.run(live, &[tokens, self.kv_heads], d, size);
            // Those before the norms go, but for the queries where the gate reads them.
            formed = formed.saturating_add(keys);
            if cut || !self.gate {
                formed = formed.saturating_add(queries);
            }
        }
        live.free(formed);
        for heads in [self.heads, self.kv_heads] {
            // The features turned, cut out, and with their halves swapped, and the two products
            // whose sum is the rotated tensor; then it, joined to those that are not turned. The
            // tables' rows are cut out beside. The tensor before it stays.
            let whole = rows(&[tokens, heads], d, size);
            let turned = rows(&[tokens, heads], self.rotary, size);
            let tables = rows(&[2, tokens], self.rotary, size);
            live.pass(turned.saturating_mul(4).saturating_add(tables));
            if self.rotary < d {
                let joined = turned
                    .saturating_mul(2)
                    .saturating_add(whole.saturating_mul(2));
                live.pass(joined.saturating_add(tables));
            }
            live.hold(whole);
        }
        match call {
            // The keys and the values are the state.
            Call::Prefill | Call::InPlace => {}
            Call::Grown => live.hold(rows(&[2, batch, seen, self.kv_heads], d, size)),
            Call::Extend { before } => {
                // Of the keys, then of the values: every row's and the tokens' own end to end, and
                // out of them those the tokens see, if any were there, and the state after.
                let held = batch.saturating_mul(before);
                let places = held.saturating_add(tokens).saturating_add(1);
                let places = rows(&[places, self.kv_heads], d, size);
                let gathered = rows(&[batch, seen, self.kv_heads], d, size);
                for _ in 0..2 {
                    live.hold(places);
                    if before > 0 {
                        live.hold(gathered);
                    }
                    live.hold(gathered);
                    live.free(places);
                }
            }
        }
        let output = rows(&[tokens, self.heads], d, size);
        let beside = if !self.runs_a_kernel(pass) {
            self.definition(pass)
        } else if pass.reads() {
            // A log-sum-exp a query and, on devices whose matrix products want the values
            // transposed, a copy of them, in blocks of positions.
            let keys = batch.saturating_mul(kernels::blocked_keys(seen));
            bytes(&[tokens, self.heads, 4]).saturating_add(rows(&[keys, self.kv_heads], d, size))
        } else {
            // The partial sums of the pieces each sequence and key-value head's cache is read in.
            let pieces = kernels::decode_splits(batch, seen, self.kv_heads);
            rows(&[batch, self.heads, pieces], d, 4).saturating_add(rows(
                &[batch, self.heads],
                pieces,
                4,
            ))
        };
        live.pass(output.saturating_add(beside));
        live.hold(output);
        if self.gate {
            // Its sigmoid, and the product.
            live.pass(output.saturating_mul(2));
            live.hold(output);
        }
        if !close(d, size) {
            // The heads side by side again.
            live.hold(rows(&[tokens], self.o.inp, size));
        }
        self.o.run(live, tokens, size);
    }

    /// Whether the device runs a kernel for the pass, or the definition: asked of the operation
    /// with the dimensions [`crate::Decoder`] calls it with. Sequences end to end are one batch
    /// element, their keys end to end too.
    fn runs_a_kernel(&self, pass: &Pass) -> bool {
        let (h, kv, d) = (self.heads, self.kv_heads, self.head_dim);
        let whole = |dims| kernels::attention(self.dtype, dims);
        match pass.call {
            Call::Prefill => {
                let each = pass.tokens.div_ceil(pass.batch);
                whole([pass.batch, each, pass.seen, h, kv, d])
            }
            Call::Extend { .. } => {
                let keys = pass.batch.saturating_mul(pass.seen);
                whole([1, pass.tokens, keys, h, kv, d])
            }
            Call::InPlace | Call::Grown => {
                kernels::attention_decode(self.dtype, [pass.batch, pass.seen, h, kv, d])
            }
        }
    }

    /// What the definition holds beside its output: the keys and the values repeated for every
    /// query head, a product's copy of one of them, the scores and what they become, the mask and
    /// the positions it is made from. Sequences end to end are scored against each other's keys.
    fn definition(&self, pass: &Pass) -> u64 {
        let (each, across) = match pass.call {
            Call::Extend { .. } => (pass.tokens, pass.batch.saturating_mul(pass.seen)),
            _ => (pass.tokens.div_ceil(pass.batch), pass.seen),
        };
        let repeated = rows(&[3, pass.batch, pass.seen, self.heads], self.head_dim, 4);
        let scores = rows(&[2, pass.tokens, self.heads], across, 4);
        let mask = rows(&[2, each], across, 4);
        repeated.saturating_add(scores).saturating_add(mask)
    }
}

impl LinearAttention {
    /// The convolution's state, f32: the positions its kernel looks back on.
    fn conv(&self, batch: usize) -> u64 {
        rows(&[batch, self.of.conv_kernel - 1], self.of.channels(), 4)
    }

    /// The rule's state, f32.
    fn delta(&self, batch: usize) -> u64 {
        let l = &self.of;
        rows(&[batch, l.value_heads, l.key_dim], l.value_dim, 4)
    }

    fn run(&self, live: &mut Live, pass: &Pass, size: usize) {
        let l = &self.of;
        let (tokens, heads) = (pass.tokens, l.value_heads);
        let wide = size == 4;
        let keys = |size| rows(&[tokens, heads], l.key_dim, size);
        let values = |size| rows(&[tokens, heads], l.value_dim, size);

        // The queries, keys and values as projected and as convolved, both held to the end.
        self.qkv.run(live, tokens, size);
        live.hold(rows(&[tokens], l.channels(), size));
        live.hold(self.conv(pass.batch));

        // Of the decay and beta, a value a head: each as projected, in f32, and through two
        // operations more.
        let single = rows(&[tokens], heads, 4);
        live.pass(single.saturating_mul(4));
        live.hold(single.saturating_mul(2));
        // The queries, keys and values are cut out of the convolution's output, read there where
        // they can be; then split into heads, which copies one row's unless they are apart and
        // close together, and a key head's features for each value head it serves.
        let (key_row, value_row) = (l.key_heads * l.key_dim, heads * l.value_dim);
        let cut = !(in_place(key_row, size) && in_place(value_row, size));
        if cut {
            live.hold(rows(&[2, tokens], key_row, size));
            live.hold(rows(&[tokens], value_row, size));
        }
        let split = |width| pass.one_row() && !(cut && close(width, size));
        let (keys_split, values_split) = (split(key_row), split(value_row));
        let repeats = heads > l.key_heads;
        if keys_split || repeats {
            live.hold(keys(size).saturating_mul(2));
        }
        if values_split {
            live.hold(values(size));
        }

        if pass.reads() {
            // The rule's inputs in f32, and where their rows are not close together or are read
            // out of a wider one's, on their own.
            let input = |width: usize, apart: bool| {
                let cast = if wide {
                    0
                } else {
                    rows(&[tokens, heads], width, 4)
                };
                match close(width, 4) && (apart || !wide) {
                    true => cast,
                    false => cast.saturating_add(bytes(&[tokens, heads, width, 4])),
                }
            };
            let inputs = input(l.key_dim, cut || keys_split || repeats)
                .saturating_mul(2)
                .saturating_add(input(l.value_dim, cut || values_split));
            live.hold(inputs);
            // By chunks of tokens, each sequence's own: the matrices W and U and the decayed
            // keys, the decays and the inputs they are read from; the state each chunk starts from
            // and the values it adds; and the states before the first chunk and after the last.
            let chunks = match pass.call {
                Call::Extend { .. } => kernels::chunks(tokens, pass.batch),
                _ => kernels::chunks(tokens.div_ceil(pass.batch), 1).saturating_mul(pass.batch),
            };
            let padded = chunks.saturating_mul(kernels::CHUNK);
            let prepared = bytes(&[padded, heads, 2 * l.key_dim + l.value_dim + 4, 4]);
            let states = bytes(&[chunks, heads, l.key_dim, l.value_dim, 4]);
            let added = bytes(&[padded, heads, l.value_dim, 4]);
            let last = self.delta(pass.batch);
            live.pass(
                prepared
                    .saturating_add(states)
                    .saturating_add(added)
                    .saturating_add(last.saturating_mul(2)),
            );
            live.hold(last);
            live.hold(values(4));
            live.free(inputs);
            if !wide {
                live.hold(values(size));
            }
        } else {
            live.hold(self.delta(pass.batch));
            live.hold(values(size));
        }

        // The output's norm over each head, the gate and its SiLU in f32, and their product.
        Norm::Own.run(live, &[tokens, heads], l.value_dim, size);
        self.z.run(live, tokens, size);
        if !wide {
            live.hold(values(4));
        }
        live.pass(values(4).saturating_mul(2));
        live.hold(values(4));
        live.pass(values(4).saturating_mul(if wide { 1 } else { 2 }));
        live.hold(values(4));
        if !wide {
            live.hold(values(size));
        }
        if !close(l.value_dim, size) {
            // The heads side by side again.
            live.hold(rows(&[tokens], value_row, size));
        }
        self.o.run(live, tokens, size);
    }
}

/// One layer: its mixer, then the feed-forward.
struct Layer {
    mixer: Mixer,
    gate: Projection,
    up: Projection,
    down: Projection,
}

/// What a decoder holds and runs, as the sum sees it.
struct Shape<'a> {
    config: &'a DecoderConfig,
    dtype: DType,
    size: usize,
    norm: Norm,
    layers: Vec<Layer>,
}

impl<'a> Shape<'a> {
    fn new(config: &'a DecoderConfig, dtype: DType, weights: &Weights) -> Result<Self> {
        let c = config;
        let (d, q, kv) = (c.hidden, c.heads * c.head_dim, c.kv_heads * c.head_dim);
        let root = match weights {
            Weights::Of(files) => text_root(files.names()),
            Weights::Dense | Weights::Packed(_) => "model",
        };
        let layer = |(i, kind): (usize, &LayerType)| -> Result<Layer> {
            let projection = |name: &str, inp: usize, out: usize, bias: bool| {
                let options = match weights {
                    Weights::Dense => None,
                    Weights::Packed(options) => Some(*options),
                    Weights::Of(files) => {
                        let path = format!("{root}.layers.{i}.{name}");
                        match files.is_packed(&path) {
                            false => None,
                            true => Some(files.gptq().ok_or_else(|| {
                                Error(format!(
                                    "memory: {path} is packed: say how with Checkpoint::with_gptq"
                                ))
                            })?),
                        }
                    }
                };
                let packed = options.map(|o| o.group);
                if packed.is_some_and(|g| g == 0 || !inp.is_multiple_of(g)) {
                    return Err(Error(format!(
                        "memory: {name} of {inp} inputs in groups of {packed:?}"
                    )));
                }
                Ok(Projection {
                    dtype,
                    inp,
                    out,
                    bias,
                    packed,
                })
            };
            let mixer = match (kind, &c.linear) {
                (LayerType::LinearAttention, Some(l)) => {
                    let values = l.value_heads * l.value_dim;
                    let projection = |name: &str, inp, out| {
                        projection(&format!("linear_attn.{name}"), inp, out, false)
                    };
                    Mixer::Linear(LinearAttention {
                        qkv: projection("in_proj_qkv", d, l.channels())?,
                        z: projection("in_proj_z", d, values)?,
                        b: projection("in_proj_b", d, l.value_heads)?,
                        a: projection("in_proj_a", d, l.value_heads)?,
                        o: projection("out_proj", values, d)?,
                        of: l.clone(),
                    })
                }
                _ => Mixer::Attention(Attention {
                    heads: c.heads,
                    kv_heads: c.kv_heads,
                    head_dim: c.head_dim,
                    rotary: c.rotary_dim,
                    gate: c.attention_gate,
                    norm: c.qk_norm.then(|| Norm::of(c)),
                    dtype,
                    q: projection(
                        "self_attn.q_proj",
                        d,
                        if c.attention_gate { 2 * q } else { q },
                        c.qkv_bias,
                    )?,
                    k: projection("self_attn.k_proj", d, kv, c.qkv_bias)?,
                    v: projection("self_attn.v_proj", d, kv, c.qkv_bias)?,
                    o: projection("self_attn.o_proj", q, d, c.o_bias)?,
                }),
            };
            Ok(Layer {
                mixer,
                gate: projection("mlp.gate_proj", d, c.intermediate, false)?,
                up: projection("mlp.up_proj", d, c.intermediate, false)?,
                down: projection("mlp.down_proj", c.intermediate, d, false)?,
            })
        };
        Ok(Self {
            config,
            dtype,
            size: dtype_size(dtype)?,
            norm: Norm::of(c),
            layers: c
                .layer_types
                .iter()
                .enumerate()
                .map(layer)
                .collect::<Result<_>>()?,
        })
    }

    /// One table of the vocabulary: the embedding, or the head beside it.
    fn table(&self) -> u64 {
        rows(&[self.config.vocab], self.config.hidden, self.size)
    }

    /// One of the rotation's two tables, in elements of `size`.
    fn turns(&self, size: usize) -> u64 {
        rows(&[self.config.max_positions], self.config.rotary_dim, size)
    }

    fn weights(&self) -> u64 {
        let layers = self.layers.iter().map(|l| self.layer(l));
        let head = if self.config.tie_embeddings {
            0
        } else {
            self.table()
        };
        layers
            .fold(self.table(), u64::saturating_add)
            .saturating_add(self.turns(self.size).saturating_mul(2))
            .saturating_add(head)
            .saturating_add(self.norm.weight(self.config.hidden, self.size))
    }

    /// One layer's weights.
    fn layer(&self, layer: &Layer) -> u64 {
        let feed_forward = [&layer.gate, &layer.up, &layer.down];
        let projections = layer.mixer.projections().into_iter().chain(feed_forward);
        let norms = self.norm.weight(self.config.hidden, self.size);
        let others = norms
            .saturating_mul(2)
            .saturating_add(layer.mixer.others(self.size));
        projections.fold(others, |all, p| all.saturating_add(p.weight(self.size)))
    }

    /// The most held past the weights while the model is built, its tensors read from `files` in
    /// this order: one in another dtype than the model's is in f32 beside its own bits, and then
    /// beside its bits in the model's. The rotation's tables come last, each made in f32.
    fn loading(&self, files: Option<&Checkpoint>) -> u64 {
        let tables = if self.size == 4 { 0 } else { self.turns(4) };
        let Some(files) = files else {
            return tables;
        };
        let extra = |under: &str| {
            let names = files.names().filter(|n| n.starts_with(under));
            let tensors = names.filter_map(|name| {
                let (stored, shape) = files.info(name)?;
                let own = match stored {
                    Dtype::F64 => 8,
                    Dtype::F32 => 4,
                    Dtype::BF16 | Dtype::F16 => 2,
                    _ => return None,
                };
                let kept = match self.dtype {
                    DType::F32 => stored == Dtype::F32,
                    DType::BF16 => stored == Dtype::BF16,
                    _ => stored == Dtype::F16,
                };
                if kept || name.ends_with(".scales") {
                    return None;
                }
                let (width, count) = shape.split_last()?;
                let wide = if own == 4 { 0 } else { rows(count, *width, 4) };
                Some(wide.saturating_add(rows(count, *width, own.max(self.size))))
            });
            tensors.max().unwrap_or(0)
        };
        let root = text_root(files.names());
        let mut held = self.table();
        let mut most = extra(&format!("{root}.embed_tokens."));
        for (i, layer) in self.layers.iter().enumerate() {
            held = held.saturating_add(self.layer(layer));
            most = most.max(held.saturating_add(extra(&format!("{root}.layers.{i}."))));
        }
        held = held.saturating_add(self.norm.weight(self.config.hidden, self.size));
        most = most.max(held.saturating_add(extra("lm_head.")));
        most.saturating_sub(self.weights()).max(tables)
    }

    fn state(&self, batch: usize, positions: usize) -> u64 {
        let states = self
            .layers
            .iter()
            .map(|l| l.mixer.state(batch, positions, self.size));
        states.fold(0, u64::saturating_add)
    }

    /// The part of the states that is as long as the sequences.
    fn grows(&self, batch: usize, positions: usize) -> u64 {
        let states = self
            .layers
            .iter()
            .map(|l| l.mixer.grows(batch, positions, self.size));
        states.fold(0, u64::saturating_add)
    }

    fn logits(&self, batch: usize) -> u64 {
        rows(&[batch], self.config.vocab, self.size)
    }

    fn hidden(&self, tokens: usize) -> u64 {
        rows(&[tokens], self.config.hidden, self.size)
    }

    /// The most alive while a pass goes through every layer and its sequences' last logits are
    /// taken, `held` bytes alive before.
    fn run(&self, held: u64, pass: &Pass) -> u64 {
        let (c, tokens) = (self.config, pass.tokens);
        // The logits of the call before.
        let mut live = Live::from(held.saturating_add(self.logits(pass.batch)));
        let hidden = self.hidden(tokens);
        let norm = |live: &mut Live| self.norm.run(live, &[tokens], c.hidden, self.size);
        live.hold(hidden);
        for layer in &self.layers {
            let before = live.now;
            norm(&mut live);
            let made = layer.mixer.run(&mut live, pass, self.size);
            // The sum with the residual, beside the two.
            live.hold(hidden);
            norm(&mut live);
            let inner = rows(&[tokens], c.intermediate, self.size);
            layer.gate.run(&mut live, tokens, self.size);
            live.hold(inner);
            layer.up.run(&mut live, tokens, self.size);
            live.hold(inner);
            // The activation, the other half and their product go once the product is made.
            live.free(inner.saturating_mul(3));
            layer.down.run(&mut live, tokens, self.size);
            live.pass(hidden);
            // A step in place lets the state before go, or wrote over it.
            live.now = match pass.call {
                Call::InPlace => before,
                _ => before.saturating_add(made),
            };
        }
        norm(&mut live);
        live.free(hidden);
        // The last positions, cut out, and their logits.
        live.hold(self.hidden(pass.batch));
        live.hold(self.logits(pass.batch));
        live.peak
    }
}

/// The bytes the decoder `config` describes needs, its weights held as `weights` says and its
/// activations at `dtype` (f32, bf16 or f16), for `run`, on the device in use: it is asked which
/// kernels it has, which fixes it ([`dash_mag::use_device`] comes before). No tensor is made or
/// read.
///
/// The figures are of this process's device, whatever machine the model will run on. Summed on a
/// device with attention's kernels for one without, they leave out the scores that one holds, and
/// come out short; summed on Flex, or on a device without them, for a card that has them, they
/// count scores it never holds. Ask on the machine that will run the model, in a build for its
/// device ([this module](self) says which device runs which).
///
/// Refuses a run that holds nothing or passes the configuration's positions.
pub fn need(config: &DecoderConfig, dtype: DType, weights: &Weights, run: &Run) -> Result<Need> {
    config.check()?;
    let shape = Shape::new(config, dtype, weights)?;
    let positions = run.positions();
    if run.sequences == 0 || run.prompt == 0 || positions > config.max_positions {
        return Err(Error(format!(
            "memory: {} sequences of {} tokens and {} more, for a decoder of {} positions",
            run.sequences, run.prompt, run.answer, config.max_positions
        )));
    }
    if run.together == 0 || run.together > run.sequences {
        return Err(Error(format!(
            "memory: {} prompts read together of {} sequences",
            run.together, run.sequences
        )));
    }
    let (all, together) = (run.sequences, run.together);
    let state = shape.state(all, positions);
    // Held while a prompt is read: the other sequences' states, or the whole batch's.
    let held = match run.stepping {
        Stepping::Rows => state.saturating_add(shape.logits(all)),
        Stepping::Fixed | Stepping::Growing => shape.state(all - together, positions),
    };
    let read = |call, tokens, held| {
        let pass = Pass {
            call,
            batch: together,
            tokens: together.saturating_mul(tokens),
            seen: run.prompt,
        };
        shape.run(held, &pass)
    };
    let read = match run.reading {
        Reading::Prefill => read(Call::Prefill, run.prompt, held),
        // Some sequence comes to hold the prompt's length, from what one holds and what one gets.
        Reading::Extend { tokens, held }
            if tokens == 0
                || tokens.max(held) > run.prompt
                || tokens.saturating_add(held) < run.prompt =>
        {
            return Err(Error(format!(
                "memory: {tokens} tokens a call, to sequences that hold {held} at most, for \
                 prompts of {}",
                run.prompt
            )));
        }
        // The last piece, which finds the most held. An empty cache has a place a sequence.
        Reading::Extend {
            tokens,
            held: before,
        } => {
            let cache = shape.state(together, before.max(1));
            read(Call::Extend { before }, tokens, held.saturating_add(cache))
        }
    };
    let widest = |batch| {
        let layers = shape.layers.iter();
        let grows = layers.map(|l| l.mixer.grows(batch, positions, shape.size));
        grows.max().unwrap_or(0)
    };
    // The prompts' states copied into ones of the full length: both are held, and the zeros that
    // lengthen one half of a layer's.
    let copied = |held: u64| {
        held.saturating_add(shape.state(together, positions))
            .saturating_add(shape.grows(together, run.prompt))
            .saturating_add(widest(together) / 2)
            .saturating_add(shape.logits(together))
    };
    let moved = match run.stepping {
        Stepping::Fixed | Stepping::Rows => copied(held),
        // Joined to the others: every state twice, and a layer's lengthened to the longest.
        Stepping::Growing if together < all => state.saturating_mul(2).saturating_add(widest(all)),
        Stepping::Growing => 0,
    };
    let step = |held, call| {
        let pass = Pass {
            call,
            batch: all,
            tokens: all,
            seen: positions,
        };
        shape.run(held, &pass)
    };
    let step = match run.stepping {
        Stepping::Growing => step(state, Call::Grown),
        // The runs before the recording step from a copy of the recording's own state, and make
        // a third, which is written back when they are done.
        Stepping::Fixed | Stepping::Rows if run.replay => {
            step(state.saturating_mul(2), Call::Grown)
        }
        Stepping::Fixed | Stepping::Rows => step(state, Call::InPlace),
    };
    Ok(Need {
        weights: shape.weights(),
        state,
        loading: shape.loading(match weights {
            Weights::Of(files) => Some(files),
            Weights::Dense | Weights::Packed(_) => None,
        }),
        prefill: read.max(moved),
        step,
    })
}
