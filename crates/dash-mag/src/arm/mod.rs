//! The trait each side implements. The gateway ([`crate::Tensor`]) normalises axes and shapes,
//! broadcasts and promotes dtypes before it calls here, so a side sees only what the comments say:
//! non-negative axes, one shape, one dtype.

use crate::ops::{
    AttentionOptions, CausalConv1dOptions, CausalConv1dStepOptions, ChunkGatedDeltaOptions,
    Conv2dOptions, GatedDeltaStepOptions, LogprobOptions, LowRankOptions, SampleOptions,
};
use crate::{DType, Result};

#[cfg(not(target_os = "macos"))]
mod burn;
#[cfg(not(target_os = "macos"))]
pub(crate) use self::burn::Burn as Selected;
#[cfg(target_os = "macos")]
mod mlx;
#[cfg(target_os = "macos")]
pub(crate) use self::mlx::Mlx as Selected;

/// Operations of two arrays of one shape and one floating dtype.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Binary {
    Add,
    Sub,
    Mul,
    Div,
    Maximum,
    Minimum,
}

/// Comparisons of two arrays of one shape and one dtype, floating or integer, to booleans.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Compare {
    Gt,
    Ge,
    Lt,
    Le,
    Eq,
}

/// Operations of two boolean arrays of one shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Logical {
    And,
    Or,
}

/// Elementwise operations of a floating array.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Unary {
    Neg,
    Abs,
    Exp,
    Log,
    Sqrt,
    Square,
    Sigmoid,
    Silu,
    Softplus,
}

/// Reductions of a floating array.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reduce {
    Sum,
    Mean,
    Max,
    Min,
}

/// What the attention operations take for a mask, in the side's arrays.
pub(crate) enum Mask<A> {
    None,
    KeyPadding(A),
    Packed { cu_seqlens_q: A, cu_seqlens_k: A },
}

/// What the sampler returns, in the side's arrays.
pub(crate) struct Drawn<A> {
    pub tokens: A,
    pub logprob: A,
    pub tempered_logprob: A,
    pub sampling_logprob: A,
}

/// What a vector-Jacobian product returns: the outputs, and each primal's gradient.
pub(crate) type VjpOut<A> = (Vec<A>, Vec<A>);

/// The function a vector-Jacobian product runs.
pub(crate) type VjpFn<'a, A> = &'a mut dyn FnMut(&[A]) -> Result<Vec<A>>;

/// Where [`Arm::rope`] rotates.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) enum RopeAt<A> {
    /// Positions from this one, on every row.
    Start(usize),
    /// One token a row, each at its own position, `[B]`, integer.
    Rows(A),
}

/// What the device holds, in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Memory {
    /// In live arrays.
    pub active: usize,
    /// The most in live arrays since the peak was last reset, where the side keeps one: MLX does,
    /// CubeCL does not.
    pub peak: Option<usize>,
    /// Kept cached for reuse.
    pub cache: usize,
}

pub(crate) trait Arm {
    type Array: Clone;

    /// Whether the side has [`Arm::rope`]; otherwise the gateway rotates with tables of its own.
    const HAS_ROPE: bool = false;
    /// Whether LoRA's products on a tensor of rank 3 or more take it as rows. On MLX they keep the
    /// batch shape: the shape of a bf16 matmul moves its low bits, and the models' numbers are
    /// those of the products as they are written.
    const LORA_AS_ROWS: bool = true;
    /// Whether [`Arm::quantized_linear`] has a backward pass held to its definition, so that the
    /// gateway takes it inside [`crate::vjp`].
    const QUANTIZED_BACKWARD: bool = false;
    /// [`crate::kernels::CHUNK`].
    const CHUNK: usize;

    /// [`crate::kernels::attention`].
    fn attention_runs_a_kernel(dtype: DType, dims: [usize; 6]) -> bool;
    /// [`crate::kernels::attention_decode`].
    fn decoding_runs_a_kernel(dtype: DType, dims: [usize; 5]) -> bool;
    /// [`crate::kernels::packed_runs`].
    fn packed_runs(dtype: DType, dims: [usize; 3], group: usize) -> Option<usize>;
    /// [`crate::kernels::chunks`].
    fn chunks(tokens: usize, sequences: usize) -> usize;
    /// [`crate::kernels::blocked_keys`].
    fn blocked_keys(keys: usize) -> usize;
    /// [`crate::kernels::decode_splits`].
    fn decode_splits(batch: usize, keys: usize, kv_heads: usize) -> usize;

    fn describe() -> String;
    fn clear_cache();
    /// Chooses the side's device by its index, before its first array; by default the side has one
    /// device, 0.
    fn use_device(index: usize) -> Result<()> {
        if index == 0 {
            return Ok(());
        }
        crate::refuse(format!(
            "use_device: {} has one device, 0; asked for {index}",
            Self::describe()
        ))
    }

    /// An array from little-endian bytes of a floating `dtype`, or from `i32`s, or from booleans.
    fn from_bytes(bytes: &[u8], shape: &[usize], dtype: DType) -> Result<Self::Array>;
    fn from_i32(values: &[i32], shape: &[usize]) -> Result<Self::Array>;
    fn from_bool(values: &[bool], shape: &[usize]) -> Result<Self::Array>;
    fn full(shape: &[usize], value: f64, dtype: DType) -> Result<Self::Array>;

    fn shape(a: &Self::Array) -> Vec<usize>;
    fn dtype(a: &Self::Array) -> DType;
    /// The little-endian bytes of a floating array, in its dtype.
    fn to_bytes(a: &Self::Array) -> Result<Vec<u8>>;
    fn to_i32(a: &Self::Array) -> Result<Vec<i32>>;
    fn to_bool(a: &Self::Array) -> Result<Vec<bool>>;
    /// Asks for these arrays to be computed now, where the side computes lazily.
    fn eval(arrays: &[&Self::Array]) -> Result<()>;
    /// Asks for these arrays to be computed without waiting for them, where the side can.
    fn eval_async(_: &[&Self::Array]) -> Result<()> {
        Ok(())
    }
    /// What the device holds, where the side can say.
    fn memory() -> Option<Memory> {
        None
    }
    fn reset_peak_memory() {}
    /// The bytes the device can hold, as its backend reports them, where it reports any.
    fn device_memory() -> Option<u64> {
        None
    }
    /// Whether the device runs f32 products in TF32; by default it does not.
    fn f32_products_in_tf32() -> bool {
        false
    }
    /// How much the side may keep cached for reuse, where it has such a limit.
    fn set_cache_limit(_: usize) {}

    /// To any dtype of any kind, an integer to the width asked for.
    fn cast(a: &Self::Array, dtype: DType) -> Result<Self::Array>;
    fn stop_gradient(a: &Self::Array) -> Result<Self::Array>;

    fn binary(op: Binary, a: &Self::Array, b: &Self::Array) -> Result<Self::Array>;
    fn compare(op: Compare, a: &Self::Array, b: &Self::Array) -> Result<Self::Array>;
    fn logical(op: Logical, a: &Self::Array, b: &Self::Array) -> Result<Self::Array>;
    fn logical_not(a: &Self::Array) -> Result<Self::Array>;
    fn unary(op: Unary, a: &Self::Array) -> Result<Self::Array>;
    /// Both of rank 2 or more, with one batch shape and one floating dtype.
    fn matmul(a: &Self::Array, b: &Self::Array) -> Result<Self::Array>;
    /// `a` where `condition`, else `b`: one shape, `a` and `b` one dtype, of any kind.
    fn select(condition: &Self::Array, a: &Self::Array, b: &Self::Array) -> Result<Self::Array>;

    /// A new shape of the same number of elements, of rank 0 to 6.
    fn reshape(a: &Self::Array, shape: &[usize]) -> Result<Self::Array>;
    /// `axes` a permutation of the array's axes.
    fn permute(a: &Self::Array, axes: &[usize]) -> Result<Self::Array>;
    /// `shape` of the array's rank or more, the array's axes aligned at the end.
    fn broadcast_to(a: &Self::Array, shape: &[usize]) -> Result<Self::Array>;
    /// One dtype; one shape but for `axis`.
    fn concat(arrays: &[&Self::Array], axis: usize) -> Result<Self::Array>;
    /// `indices` integer, of rank 1.
    fn take(a: &Self::Array, indices: &Self::Array, axis: usize) -> Result<Self::Array>;
    /// `start..end` of `axis`.
    fn slice(a: &Self::Array, axis: usize, start: usize, end: usize) -> Result<Self::Array>;
    /// `a` with `values` written at `indices` along `axis`: `a` floating, `values` of its dtype,
    /// `indices` integer, those two of one shape, which is `a`'s but along `axis`.
    fn put_along_axis(
        a: &Self::Array,
        indices: &Self::Array,
        values: &Self::Array,
        axis: usize,
    ) -> Result<Self::Array>;
    /// [`Arm::put_along_axis`] on an `a` its caller gives up. A side that computes at once copies
    /// `a` for a write unless nothing else holds its buffer, and only an `a` given up can be that.
    /// MLX takes the default: it frees its own reference before it computes, but still copies while
    /// the buffer's last GPU work has not released it, as right after an `eval` of it.
    fn put_along_axis_owned(
        a: Self::Array,
        indices: &Self::Array,
        values: &Self::Array,
        axis: usize,
    ) -> Result<Self::Array> {
        Self::put_along_axis(&a, indices, values, axis)
    }

    /// Over the whole array, to rank 0, or over `axis`, kept with a length of 1.
    fn reduce(op: Reduce, a: &Self::Array, axis: Option<usize>) -> Result<Self::Array>;
    /// `i32`, with `axis` kept with a length of 1.
    fn argmax(a: &Self::Array, axis: usize) -> Result<Self::Array>;
    fn sort(a: &Self::Array, axis: usize) -> Result<Self::Array>;

    /// The side's own form of [`crate::Tensor::rms_norm`], if it has one: `x` of rank 1 or more,
    /// the result in the dtype `x` and `weight` meet in.
    fn rms_norm(_: &Self::Array, _: Option<&Self::Array>, _: f32) -> Option<Result<Self::Array>> {
        None
    }
    /// The side's own log of the sum of exponentials over `axis`, kept with a length of 1, if it
    /// has one.
    fn logsumexp(_: &Self::Array, _: usize) -> Option<Result<Self::Array>> {
        None
    }
    /// Rotary embeddings of `x` `[.., T, D]` over its first `dim` features: transformers' form.
    /// Only asked of a side with [`Arm::HAS_ROPE`].
    fn rope(_: &Self::Array, _: usize, _: f32, _: RopeAt<&Self::Array>) -> Result<Self::Array> {
        crate::refuse("rope: this side has none of its own")
    }

    fn vjp(
        f: VjpFn<'_, Self::Array>,
        primals: &[Self::Array],
        cotangents: &[Option<Self::Array>],
    ) -> Result<VjpOut<Self::Array>>;

    fn attention(
        query: &Self::Array,
        key: &Self::Array,
        value: &Self::Array,
        mask: Mask<&Self::Array>,
        options: AttentionOptions,
    ) -> Result<Self::Array>;
    fn attention_decode(
        query: &Self::Array,
        key: &Self::Array,
        value: &Self::Array,
        cache_lengths: Option<&Self::Array>,
        options: AttentionOptions,
    ) -> Result<Self::Array>;
    fn causal_conv1d(
        x: &Self::Array,
        weight: &Self::Array,
        bias: Option<&Self::Array>,
        initial_state: Option<&Self::Array>,
        cu_seqlens: Option<&Self::Array>,
        options: CausalConv1dOptions,
    ) -> Result<(Self::Array, Option<Self::Array>)>;
    fn causal_conv1d_update(
        x: &Self::Array,
        weight: &Self::Array,
        bias: Option<&Self::Array>,
        state: &Self::Array,
        options: CausalConv1dStepOptions,
    ) -> Result<(Self::Array, Self::Array)>;
    /// `x` `[N, C, H, W]`, `weight` `[O, C / G, KH, KW]` and `bias` `[O]`, f32, checked by the
    /// caller against the options.
    fn conv2d(
        x: &Self::Array,
        weight: &Self::Array,
        bias: Option<&Self::Array>,
        options: Conv2dOptions,
    ) -> Result<Self::Array>;
    #[allow(clippy::too_many_arguments)]
    fn chunk_gated_delta_rule(
        q: &Self::Array,
        k: &Self::Array,
        v: &Self::Array,
        g: &Self::Array,
        beta: &Self::Array,
        initial_state: Option<&Self::Array>,
        cu_seqlens: Option<&Self::Array>,
        options: ChunkGatedDeltaOptions,
    ) -> Result<(Self::Array, Option<Self::Array>)>;
    #[allow(clippy::too_many_arguments)]
    fn gated_delta_step(
        q: &Self::Array,
        k: &Self::Array,
        v: &Self::Array,
        g: &Self::Array,
        beta: &Self::Array,
        state: &Self::Array,
        cu_seqlens: Option<&Self::Array>,
        options: GatedDeltaStepOptions,
    ) -> Result<(Self::Array, Self::Array)>;
    /// The log-probabilities and the entropies, `[n]` each.
    fn chosen_logprob(
        hidden: &Self::Array,
        weight: &Self::Array,
        targets: &Self::Array,
        masked: &[u32],
        options: LogprobOptions,
    ) -> Result<(Self::Array, Self::Array)>;
    fn sample(logits: &Self::Array, options: &SampleOptions) -> Result<Drawn<Self::Array>>;
    /// Options of each row's own, one a row.
    fn sample_each(logits: &Self::Array, options: &[SampleOptions]) -> Result<Drawn<Self::Array>>;
    /// `u` `[in, r]`, `v` `[r, out]`, `x` and `base` of rank 2 or more.
    fn low_rank(
        x: &Self::Array,
        u: &Self::Array,
        v: &Self::Array,
        base: Option<&Self::Array>,
        options: LowRankOptions,
    ) -> Result<Self::Array>;
    /// A quantized weight's `qweight` `[in / 8, out]` `i32` and `scales` `[in / group, out]`
    /// f16, checked by the caller, as the side keeps them for [`Arm::quantized_linear`], prepared
    /// once when the weight is built; a side that takes only some groups refuses the others here.
    /// By default, as they are.
    fn prepare_quantized(
        qweight: &Self::Array,
        scales: &Self::Array,
        _group: usize,
    ) -> Result<(Self::Array, Self::Array)> {
        Ok((qweight.clone(), scales.clone()))
    }
    /// `x` of rank 2 or more `[.., in]`, `bias` `[out]`, and the weight as
    /// [`Arm::prepare_quantized`] gave it: checked by the caller. A side without it refuses.
    fn quantized_linear(
        _x: &Self::Array,
        _qweight: &Self::Array,
        _scales: &Self::Array,
        _bias: Option<&Self::Array>,
        _group: usize,
    ) -> Result<Self::Array> {
        crate::refuse("quantized_linear: not on this side yet")
    }

    /// Whether the device records the kernels a step launches and replays them as one dispatch
    /// ([`crate::step`]): CUDA's and ROCm's graphs. A side that does not runs every step.
    fn records() -> bool {
        false
    }
    /// Readies the device for a recording, before the runs that warm it up.
    fn record_prepare() -> Result<()> {
        crate::refuse("record: this side does not record")
    }
    /// Waits for the device to finish what it was given.
    fn sync() -> Result<()> {
        Ok(())
    }
    /// From here the device records what is launched instead of running it.
    fn record_begin() -> Result<()> {
        crate::refuse("record: this side does not record")
    }
    /// Ends the recording and returns it.
    fn record_end() -> Result<Self::Recording> {
        crate::refuse("record: this side does not record")
    }
    /// Runs a recording once more, against the buffers it was recorded with.
    ///
    /// # Safety
    ///
    /// Every buffer the recorded kernels read and write is alive, and nothing else uses one while
    /// the replay runs (the backend's own contract: Burn's `Backend::graph_replay`).
    unsafe fn replay(_: &Self::Recording) -> Result<()> {
        crate::refuse("record: this side does not record")
    }
    /// Whether nothing but `a` holds its buffer, so that a write into it changes no other array.
    /// On Burn with fusion, a view of the buffer made by another operation (a transpose) is an
    /// array of its own, and not counted.
    fn unique(_: &Self::Array) -> bool {
        false
    }
    /// A copy of `a` in a buffer of its own.
    fn copy(a: &Self::Array) -> Result<Self::Array> {
        Ok(a.clone())
    }
    /// `values` written over all of `a`, in `a`'s buffer where [`Arm::unique`] holds of it: one
    /// shape and one dtype, checked by the caller.
    fn assign(_: Self::Array, values: &Self::Array) -> Result<Self::Array> {
        Ok(values.clone())
    }
    /// `values` written over `a`'s rows from `at` on, in `a`'s buffer where nothing else holds it:
    /// one dtype and one shape but for the first axis, within `a`'s, checked by the caller.
    fn assign_rows(a: Self::Array, at: usize, values: &Self::Array) -> Result<Self::Array> {
        let (rows, end) = (Self::shape(&a)[0], at + Self::shape(values)[0]);
        let (before, after) = (Self::slice(&a, 0, 0, at)?, Self::slice(&a, 0, end, rows)?);
        Self::concat(&[&before, values, &after], 0)
    }

    /// What [`Arm::record_end`] returns.
    type Recording;
}
