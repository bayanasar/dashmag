//! The side on MLX: dash-mlx's operations and MLX's arrays, on Metal.
//!
//! An array is MLX's own, at any rank. MLX's GPU has no f64, so an operation that reads or makes
//! f64 runs on the CPU ([`on`]); the gateway refuses it for the operations with Metal kernels.

use dash_mlx::mlx::error::Exception;
use dash_mlx::mlx::ops::indexing::{argmax_axis, slice};
use dash_mlx::mlx::ops::{
    broadcast_to, concatenate, copy, full, maximum, minimum, select, sigmoid, sort_axis,
    stop_gradient,
};
use dash_mlx::mlx::transforms::fallible_vjp;
use dash_mlx::mlx::{Array, Device, Dtype, fast, memory, nn, transforms, version, with_cpu};
use dash_mlx::quantized::{GROUP_SIZE, gptq_sym4_to_mlx};
use half::{bf16, f16};

use super::{
    Arm, Binary, Compare, Drawn, Logical, Mask, Memory, Reduce, RopeAt, Unary, VjpFn, VjpOut,
};
use crate::ops::{
    AttentionOptions, CausalConv1dOptions, CausalConv1dStepOptions, ChunkGatedDeltaOptions,
    Conv2dOptions, GatedDeltaStepOptions, LogprobOptions, LowRankOptions, SampleOptions,
};
use crate::{DType, Error, Result, refuse};

impl From<Exception> for Error {
    fn from(e: Exception) -> Self {
        Error(e.what().to_owned())
    }
}

fn mlx_dtype(dtype: DType) -> Dtype {
    match dtype {
        DType::Bool => Dtype::Bool,
        DType::I32 => Dtype::Int32,
        DType::I64 => Dtype::Int64,
        DType::F16 => Dtype::Float16,
        DType::BF16 => Dtype::Bfloat16,
        DType::F32 => Dtype::Float32,
        DType::F64 => Dtype::Float64,
    }
}

fn dims(shape: &[usize]) -> Vec<i32> {
    shape.iter().map(|&d| d as i32).collect()
}

/// `f`, on the CPU if any of `arrays` is f64.
fn on<T>(arrays: &[&Array], f: impl FnOnce() -> T) -> T {
    if arrays.iter().any(|a| a.dtype() == Dtype::Float64) {
        with_cpu(f)
    } else {
        f()
    }
}

/// `a` to read on the host: itself when its data is row-contiguous, so that the read waits for `a`
/// alone. A `contiguous` node would be scheduled behind all that is queued after `a`, which is what
/// a pipelined decoder has just queued.
fn readable(a: &Array) -> std::result::Result<Array, Exception> {
    if a.is_row_contiguous()? {
        return Ok(a.clone());
    }
    on(&[a], || a.contiguous())
}

/// The output a cotangent is taken at, in the cotangent's dtype, so that MLX's cast of it on the
/// way back rounds the cotangent to the output's own. A node of its own even in that dtype: MLX
/// skips an output that is a `stop_gradient` without taking a cotangent for it, which would hand
/// the next output this one's, and it would keep one cotangent for an output returned twice. An
/// output that is not floating takes no part: a constant in its place uses up its cotangent.
fn seeded(out: &Array, cotangent: &Array) -> std::result::Result<Array, Exception> {
    if !out.dtype().is_float() {
        return on(&[cotangent], || copy(cotangent));
    }
    on(&[out, cotangent], || {
        if out.dtype() == cotangent.dtype() {
            copy(out)
        } else {
            out.as_dtype(cotangent.dtype())
        }
    })
}

/// `exp(x)` of f64, on the host. MLX's `simd::exp` works in `Simd<float, N>`, so its f64 comes back
/// with f32's error; its log and sqrt do not. The value is the host's `c`, and
/// `c (x - stop_gradient(x) + 1)` gives it its gradient, `c`, with no custom gradient, whose
/// `stop_gradient` MLX runs on the default device. An infinite `x` comes back NaN, from
/// `inf - inf`.
fn exact_exp(x: &Array) -> std::result::Result<Array, Exception> {
    if x.size() == 0 {
        return Ok(x.clone());
    }
    let held = x.contiguous()?;
    let c: Vec<f64> = held
        .try_as_slice::<f64>()?
        .iter()
        .map(|v| v.exp())
        .collect();
    let one = Array::from_slice_f64(&[1.0], &[]);
    Array::from_slice_f64(&c, x.shape()).multiply(x.subtract(stop_gradient(x)?)?.add(one)?)
}

/// The definition in f64, on [`exact_exp`].
fn exact_sigmoid(x: &Array) -> std::result::Result<Array, Exception> {
    let one = Array::from_slice_f64(&[1.0], &[]);
    one.divide(exact_exp(&x.negative()?)?.add(&one)?)
}

/// The quantized linear on MLX takes GPTQ's groups of 128 only, as the repack does: any other is
/// refused, so that this side never differs silently from the Burn side, which takes any group.
fn groups_of_128(group: usize) -> Result<()> {
    if group != GROUP_SIZE as usize {
        return refuse(format!(
            "quantized_linear: MLX's side takes groups of {GROUP_SIZE}, not {group}"
        ));
    }
    Ok(())
}

pub(crate) struct Mlx;

impl Arm for Mlx {
    type Array = Array;
    /// MLX records nothing: its own graph is built lazily and evaluated, and every step runs.
    type Recording = ();

    const HAS_ROPE: bool = true;
    const LORA_AS_ROWS: bool = false;
    const QUANTIZED_BACKWARD: bool = true;
    const CHUNK: usize = dash_mlx::gated_delta::chunk::CHUNK_SIZE as usize;

    // What dash-ops' kernels are written for and split by, and not what MLX does.
    fn attention_runs_a_kernel(dtype: DType, [.., hq, hkv, d]: [usize; 6]) -> bool {
        Self::decoding_runs_a_kernel(dtype, [1, 1, hq, hkv, d])
    }

    fn decoding_runs_a_kernel(dtype: DType, [.., hq, hkv, d]: [usize; 5]) -> bool {
        matches!(dtype, DType::BF16 | DType::F16)
            && matches!(d, 64 | 128 | 256)
            && hq / hkv.max(1) <= 16
    }

    fn packed_runs(dtype: DType, [rows, inp, out]: [usize; 3], group: usize) -> Option<usize> {
        let groups = (inp / group.max(1)).max(1);
        let run = groups.div_ceil((1usize << 16).div_ceil(out.max(1)).clamp(1, groups));
        let floats = matches!(dtype, DType::F32 | DType::BF16 | DType::F16);
        (floats && rows <= 16).then(|| groups.div_ceil(run))
    }

    fn chunks(tokens: usize, sequences: usize) -> usize {
        tokens
            .div_ceil(Self::CHUNK)
            .saturating_add(sequences.saturating_sub(1))
    }

    fn blocked_keys(keys: usize) -> usize {
        keys.div_ceil(32).saturating_mul(32)
    }

    fn decode_splits(batch: usize, keys: usize, kv_heads: usize) -> usize {
        (2048 / batch.saturating_mul(kv_heads).max(1) + 1).min(keys.div_ceil(4))
    }

    fn describe() -> String {
        format!("MLX {}, Metal", version().unwrap_or_default())
    }

    fn clear_cache() {
        let _ = memory::clear_cache();
    }

    fn from_bytes(bytes: &[u8], shape: &[usize], dtype: DType) -> Result<Array> {
        let shape = dims(shape);
        Ok(match dtype {
            DType::F16 => {
                let values: Vec<f16> = bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| f16::from_le_bytes(*b))
                    .collect();
                Array::from_slice(&values, &shape)
            }
            DType::BF16 => {
                let values: Vec<bf16> = bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| bf16::from_le_bytes(*b))
                    .collect();
                Array::from_slice(&values, &shape)
            }
            DType::F32 => {
                let values: Vec<f32> = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect();
                Array::from_slice(&values, &shape)
            }
            DType::F64 => {
                let values: Vec<f64> = bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|b| f64::from_le_bytes(*b))
                    .collect();
                Array::from_slice_f64(&values, &shape)
            }
            other => return refuse(format!("{other:?} is not a floating dtype")),
        })
    }

    fn from_i32(values: &[i32], shape: &[usize]) -> Result<Array> {
        Ok(Array::from_slice(values, &dims(shape)))
    }

    fn from_bool(values: &[bool], shape: &[usize]) -> Result<Array> {
        Ok(Array::from_slice(values, &dims(shape)))
    }

    /// The value rounded once to `dtype`, on the host. A scalar stays there: MLX's `full` is a copy
    /// on the device, and `mul_scalar` and the like make scalars all the time.
    fn full(shape: &[usize], value: f64, dtype: DType) -> Result<Array> {
        if shape.is_empty() {
            return match dtype {
                DType::F16 => Ok(Array::from_slice(&[f16::from_f64(value)], &[])),
                DType::BF16 => Ok(Array::from_slice(&[bf16::from_f64(value)], &[])),
                DType::F32 => Ok(Array::from_f32(value as f32)),
                DType::F64 => Ok(Array::from_slice_f64(&[value], &[])),
                other => refuse(format!("{other:?} is not a floating dtype")),
            };
        }
        let shape = dims(shape);
        Ok(match dtype {
            DType::F16 => full::<f16>(&shape, Array::from_slice(&[f16::from_f64(value)], &[]))?,
            DType::BF16 => full::<bf16>(&shape, Array::from_slice(&[bf16::from_f64(value)], &[]))?,
            DType::F32 => full::<f32>(&shape, Array::from_f32(value as f32))?,
            DType::F64 => {
                let value = Array::from_slice_f64(&[value], &[]);
                with_cpu(|| full::<f64>(&shape, value))?
            }
            other => return refuse(format!("{other:?} is not a floating dtype")),
        })
    }

    fn shape(a: &Array) -> Vec<usize> {
        a.shape().iter().map(|&d| d as usize).collect()
    }

    fn dtype(a: &Array) -> DType {
        match a.dtype() {
            Dtype::Bool => DType::Bool,
            Dtype::Int32 => DType::I32,
            Dtype::Int64 => DType::I64,
            Dtype::Float16 => DType::F16,
            Dtype::Bfloat16 => DType::BF16,
            Dtype::Float32 => DType::F32,
            Dtype::Float64 => DType::F64,
            other => panic!("dash-mag: an array of {other:?}, which nothing here makes"),
        }
    }

    fn to_bytes(a: &Array) -> Result<Vec<u8>> {
        if a.size() == 0 {
            return Ok(Vec::new());
        }
        let a = readable(a)?;
        Ok(match a.dtype() {
            Dtype::Float16 => a
                .try_as_slice::<f16>()?
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            Dtype::Bfloat16 => a
                .try_as_slice::<bf16>()?
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            Dtype::Float32 => a
                .try_as_slice::<f32>()?
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            Dtype::Float64 => a
                .try_as_slice::<f64>()?
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            other => return refuse(format!("to_bytes: {other:?} is not floating")),
        })
    }

    fn to_i32(a: &Array) -> Result<Vec<i32>> {
        if a.size() == 0 {
            return Ok(Vec::new());
        }
        let a = readable(&a.as_dtype(Dtype::Int32)?)?;
        Ok(a.try_as_slice::<i32>()?.to_vec())
    }

    fn to_bool(a: &Array) -> Result<Vec<bool>> {
        if a.size() == 0 {
            return Ok(Vec::new());
        }
        let a = readable(a)?;
        Ok(a.try_as_slice::<bool>()?.to_vec())
    }

    fn eval(arrays: &[&Array]) -> Result<()> {
        Ok(transforms::eval(arrays.iter().copied())?)
    }

    fn eval_async(arrays: &[&Array]) -> Result<()> {
        Ok(transforms::async_eval(arrays.iter().copied())?)
    }

    fn sync() -> Result<()> {
        // The GPU's stream, and the CPU's, which runs what is f64 ([`on`]).
        dash_mlx::mlx::synchronize()?;
        Ok(with_cpu(dash_mlx::mlx::synchronize)?)
    }

    fn memory() -> Option<Memory> {
        Some(Memory {
            active: memory::active_memory().ok()?,
            peak: Some(memory::peak_memory().ok()?),
            cache: memory::cache_memory().ok()?,
        })
    }

    fn reset_peak_memory() {
        let _ = memory::reset_peak_memory();
    }

    /// What MLX's switch says, `MLX_ENABLE_TF32` read as MLX reads it ([`switched_on`]): MLX runs
    /// f32 matrix products in TF32 on a GPU that has the units for it unless the variable is 0,
    /// and mlx-c does not say whether this GPU has them, so with the switch on the answer is yes.
    /// MLX reads the variable once a process, so this reads it once too, at the first asking: a
    /// variable changed after that changes neither.
    fn f32_products_in_tf32() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| switched_on(std::env::var_os("MLX_ENABLE_TF32").as_deref()))
    }

    /// Metal's recommended working set for the GPU: of a machine's unified memory, what Metal
    /// says the GPU can hold without its performance suffering.
    fn device_memory() -> Option<u64> {
        let bytes = Device::gpu().info_size(c"max_recommended_working_set_size");
        bytes.ok().flatten().map(|bytes| bytes as u64)
    }

    fn set_cache_limit(bytes: usize) {
        let _ = memory::set_cache_limit(bytes);
    }

    fn cast(a: &Array, dtype: DType) -> Result<Array> {
        let dtype = mlx_dtype(dtype);
        let cast = || a.as_dtype(dtype);
        Ok(if dtype == Dtype::Float64 {
            with_cpu(cast)?
        } else {
            on(&[a], cast)?
        })
    }

    fn stop_gradient(a: &Array) -> Result<Array> {
        Ok(on(&[a], || stop_gradient(a))?)
    }

    fn binary(op: Binary, a: &Array, b: &Array) -> Result<Array> {
        Ok(on(&[a, b], || match op {
            Binary::Add => a.add(b),
            Binary::Sub => a.subtract(b),
            Binary::Mul => a.multiply(b),
            Binary::Div => a.divide(b),
            Binary::Maximum => maximum(a, b),
            Binary::Minimum => minimum(a, b),
        })?)
    }

    fn compare(op: Compare, a: &Array, b: &Array) -> Result<Array> {
        Ok(on(&[a, b], || match op {
            Compare::Gt => a.gt(b),
            Compare::Ge => a.ge(b),
            Compare::Lt => a.lt(b),
            Compare::Le => a.le(b),
            Compare::Eq => a.eq(b),
        })?)
    }

    fn logical(op: Logical, a: &Array, b: &Array) -> Result<Array> {
        Ok(match op {
            Logical::And => a.logical_and(b),
            Logical::Or => a.logical_or(b),
        }?)
    }

    fn logical_not(a: &Array) -> Result<Array> {
        Ok(a.logical_not()?)
    }

    fn unary(op: Unary, a: &Array) -> Result<Array> {
        let wide = a.dtype() == Dtype::Float64;
        Ok(on(&[a], || match op {
            Unary::Neg => a.negative(),
            Unary::Abs => a.abs(),
            Unary::Exp if wide => exact_exp(a),
            Unary::Exp => a.exp(),
            Unary::Log => a.log(),
            Unary::Sqrt => a.sqrt(),
            Unary::Square => a.square(),
            Unary::Sigmoid if wide => exact_sigmoid(a),
            Unary::Sigmoid => sigmoid(a),
            Unary::Silu if wide => a.multiply(exact_sigmoid(a)?),
            Unary::Silu => nn::silu(a),
            Unary::Softplus if wide => exact_exp(a)?.add(Array::from_slice_f64(&[1.0], &[]))?.log(),
            Unary::Softplus => nn::softplus(a),
        })?)
    }

    fn matmul(a: &Array, b: &Array) -> Result<Array> {
        Ok(on(&[a, b], || a.matmul(b))?)
    }

    fn select(condition: &Array, a: &Array, b: &Array) -> Result<Array> {
        Ok(on(&[a, b], || select(condition, a, b))?)
    }

    fn reshape(a: &Array, shape: &[usize]) -> Result<Array> {
        Ok(on(&[a], || a.reshape(&dims(shape)))?)
    }

    fn permute(a: &Array, axes: &[usize]) -> Result<Array> {
        Ok(on(&[a], || a.transpose_axes(&dims(axes)))?)
    }

    fn broadcast_to(a: &Array, shape: &[usize]) -> Result<Array> {
        Ok(on(&[a], || broadcast_to(a, &dims(shape)))?)
    }

    fn concat(arrays: &[&Array], axis: usize) -> Result<Array> {
        Ok(on(arrays, || concatenate(arrays, axis as i32))?)
    }

    fn take(a: &Array, indices: &Array, axis: usize) -> Result<Array> {
        Ok(on(&[a], || a.take_axis(indices, axis as i32))?)
    }

    fn slice(a: &Array, axis: usize, start: usize, end: usize) -> Result<Array> {
        let mut starts = vec![0; a.ndim()];
        let mut stops = a.shape().to_vec();
        let strides = vec![1; a.ndim()];
        (starts[axis], stops[axis]) = (start as i32, end as i32);
        Ok(on(&[a], || slice(a, &starts, &stops, &strides))?)
    }

    fn put_along_axis(a: &Array, indices: &Array, values: &Array, axis: usize) -> Result<Array> {
        Ok(on(&[a, values], || {
            a.put_along_axis(indices, values, axis as i32)
        })?)
    }

    fn rms_norm(x: &Array, weight: Option<&Array>, eps: f32) -> Option<Result<Array>> {
        if x.dtype() == Dtype::Float64 || weight.is_some_and(|w| w.dtype() == Dtype::Float64) {
            return None;
        }
        Some(fast::rms_norm(x, weight, eps).map_err(Error::from))
    }

    fn logsumexp(a: &Array, axis: usize) -> Option<Result<Array>> {
        // Along four or more elements it takes SIMD's `exp`, which has f32's accuracy in f64.
        if a.dtype() == Dtype::Float64 {
            return None;
        }
        Some(a.logsumexp_axis(axis as i32, true).map_err(Error::from))
    }

    fn rope(x: &Array, dim: usize, base: f32, at: RopeAt<&Array>) -> Result<Array> {
        let dim = dim as i32;
        Ok(on(&[x], || match at {
            RopeAt::Start(start) => fast::rope(x, dim, false, base, 1.0, start as i32),
            RopeAt::Rows(positions) => fast::rope_dynamic(x, dim, false, base, 1.0, positions),
        })?)
    }

    fn reduce(op: Reduce, a: &Array, axis: Option<usize>) -> Result<Array> {
        Ok(on(&[a], || match (op, axis) {
            (Reduce::Sum, None) => a.sum(None),
            (Reduce::Mean, None) => a.mean(None),
            (Reduce::Max, None) => a.max(None),
            (Reduce::Min, None) => a.min(None),
            (Reduce::Sum, Some(axis)) => a.sum_axis(axis as i32, true),
            (Reduce::Mean, Some(axis)) => a.mean_axis(axis as i32, true),
            (Reduce::Max, Some(axis)) => a.max_axis(axis as i32, true),
            (Reduce::Min, Some(axis)) => a.min_axis(axis as i32, true),
        })?)
    }

    fn argmax(a: &Array, axis: usize) -> Result<Array> {
        Ok(on(&[a], || {
            argmax_axis(a, axis as i32, true)?.as_dtype(Dtype::Int32)
        })?)
    }

    fn sort(a: &Array, axis: usize) -> Result<Array> {
        Ok(on(&[a], || sort_axis(a, axis as i32))?)
    }

    fn vjp(
        f: VjpFn<'_, Array>,
        primals: &[Array],
        cotangents: &[Option<Array>],
    ) -> Result<VjpOut<Array>> {
        if primals.iter().any(|p| !p.dtype().is_float()) {
            return refuse("vjp: every primal is floating");
        }
        // MLX makes its tracer of a primal on the primal's stream, or the default device's if it
        // has none, as an array from the host: on the GPU, which f64 cannot be on.
        let primals = primals
            .iter()
            .map(|p| match p.dtype() {
                Dtype::Float64 => with_cpu(|| copy(p)),
                _ => Ok(p.clone()),
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let taken: Vec<Array> = cotangents.iter().flatten().cloned().collect();
        let mut outs = Vec::new();
        let (_, grads) = fallible_vjp(
            |p: &[Array]| {
                let out = f(p).map_err(|e| Exception::custom(e.0))?;
                if out.len() != cotangents.len() {
                    return Err(Exception::custom(format!(
                        "vjp: {} outputs and {} cotangents",
                        out.len(),
                        cotangents.len()
                    )));
                }
                let mut seeds = Vec::with_capacity(taken.len());
                for (o, cotangent) in out.iter().zip(cotangents) {
                    let Some(cotangent) = cotangent else { continue };
                    if o.shape() != cotangent.shape() {
                        return Err(Exception::custom(format!(
                            "vjp: an output {:?} and its cotangent {:?}",
                            o.shape(),
                            cotangent.shape()
                        )));
                    }
                    seeds.push(seeded(o, cotangent)?);
                }
                outs = out;
                Ok(seeds)
            },
            &primals,
            &taken,
        )?;
        let outs = outs
            .iter()
            .map(|o| on(&[o], || stop_gradient(o)))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok((outs, grads))
    }

    fn attention(
        query: &Array,
        key: &Array,
        value: &Array,
        mask: Mask<&Array>,
        options: AttentionOptions,
    ) -> Result<Array> {
        let mask = match mask {
            Mask::None => dash_mlx::attention::AttentionMask::None,
            Mask::KeyPadding(m) => dash_mlx::attention::AttentionMask::KeyPadding(m.clone()),
            Mask::Packed {
                cu_seqlens_q,
                cu_seqlens_k,
            } => dash_mlx::attention::AttentionMask::Packed {
                cu_seqlens_q: cu_seqlens_q.clone(),
                cu_seqlens_k: cu_seqlens_k.clone(),
            },
        };
        Ok(dash_mlx::attention::attention(
            query, key, value, &mask, options,
        )?)
    }

    fn attention_decode(
        query: &Array,
        key: &Array,
        value: &Array,
        cache_lengths: Option<&Array>,
        options: AttentionOptions,
    ) -> Result<Array> {
        Ok(dash_mlx::attention::attention_decode(
            query,
            key,
            value,
            cache_lengths,
            options,
        )?)
    }

    fn causal_conv1d(
        x: &Array,
        weight: &Array,
        bias: Option<&Array>,
        initial_state: Option<&Array>,
        cu_seqlens: Option<&Array>,
        options: CausalConv1dOptions,
    ) -> Result<(Array, Option<Array>)> {
        Ok(dash_mlx::conv1d::causal_conv1d(
            x,
            weight,
            bias,
            initial_state,
            cu_seqlens,
            options,
        )?)
    }

    fn causal_conv1d_update(
        x: &Array,
        weight: &Array,
        bias: Option<&Array>,
        state: &Array,
        options: CausalConv1dStepOptions,
    ) -> Result<(Array, Array)> {
        Ok(dash_mlx::conv1d::causal_conv1d_update(
            x, weight, bias, state, options,
        )?)
    }

    fn conv2d(
        x: &Array,
        weight: &Array,
        bias: Option<&Array>,
        options: Conv2dOptions,
    ) -> Result<Array> {
        Ok(dash_mlx::conv2d::conv2d(x, weight, bias, options)?)
    }

    fn chunk_gated_delta_rule(
        q: &Array,
        k: &Array,
        v: &Array,
        g: &Array,
        beta: &Array,
        initial_state: Option<&Array>,
        cu_seqlens: Option<&Array>,
        options: ChunkGatedDeltaOptions,
    ) -> Result<(Array, Option<Array>)> {
        Ok(dash_mlx::gated_delta::chunk::chunk_gated_delta_rule(
            q,
            k,
            v,
            g,
            beta,
            initial_state,
            cu_seqlens,
            options,
        )?)
    }

    fn gated_delta_step(
        q: &Array,
        k: &Array,
        v: &Array,
        g: &Array,
        beta: &Array,
        state: &Array,
        cu_seqlens: Option<&Array>,
        options: GatedDeltaStepOptions,
    ) -> Result<(Array, Array)> {
        Ok(dash_mlx::gated_delta::recurrent::gated_delta_step(
            q, k, v, g, beta, state, cu_seqlens, options,
        )?)
    }

    fn chosen_logprob(
        hidden: &Array,
        weight: &Array,
        targets: &Array,
        masked: &[u32],
        options: LogprobOptions,
    ) -> Result<(Array, Array)> {
        let out = dash_mlx::logprob::chosen_logprob(hidden, weight, targets, masked, options)?;
        Ok((out.logprob, out.entropy))
    }

    fn sample(logits: &Array, options: &SampleOptions) -> Result<Drawn<Array>> {
        Ok(drawn(dash_mlx::sample::sample(logits, options)?))
    }

    fn sample_each(logits: &Array, options: &[SampleOptions]) -> Result<Drawn<Array>> {
        Ok(drawn(dash_mlx::sample::sample_each(logits, options)?))
    }

    fn low_rank(
        x: &Array,
        u: &Array,
        v: &Array,
        base: Option<&Array>,
        options: LowRankOptions,
    ) -> Result<Array> {
        Ok(dash_mlx::lowrank::low_rank(x, u, v, base, options)?)
    }

    /// The repack: the words in MLX's layout and the f16 scales transposed. Evaluated here, so that
    /// the checkpoint's own arrays are let go when the caller drops them, not at the weight's first
    /// call, and that call does not pay for the repack.
    fn prepare_quantized(qweight: &Array, scales: &Array, group: usize) -> Result<(Array, Array)> {
        groups_of_128(group)?;
        let (w, scales, _) = gptq_sym4_to_mlx(qweight, scales, Dtype::Float16)?;
        transforms::eval([&w, &scales])?;
        Ok((w, scales))
    }

    fn quantized_linear(
        x: &Array,
        qweight: &Array,
        scales: &Array,
        bias: Option<&Array>,
        group: usize,
    ) -> Result<Array> {
        groups_of_128(group)?;
        // The definition adds the bias in f32, and MLX's GPU has no f64.
        let bias = bias
            .map(|b| match b.dtype() {
                Dtype::Float64 => with_cpu(|| b.as_dtype(Dtype::Float32)),
                _ => Ok(b.clone()),
            })
            .transpose()?;
        // Inside `vjp`, `x`'s gradient held to the definition, at a little time on each call.
        let linear = if crate::autodiff::in_vjp() {
            dash_mlx::quantized::quantized_linear_in_vjp
        } else {
            dash_mlx::quantized::quantized_linear
        };
        Ok(linear(x, qweight, scales, bias.as_ref())?)
    }
}

fn drawn(out: dash_mlx::sample::Sampled) -> Drawn<Array> {
    Drawn {
        tokens: out.tokens,
        logprob: out.logprob,
        tempered_logprob: out.tempered_logprob,
        sampling_logprob: out.sampling_logprob,
    }
}

/// Whether MLX takes a switch of its environment as on: unset, on by default; set, as C's `atoi`
/// reads it (leading blanks, a sign and the digits after it, anything else 0), on unless that is
/// 0. MLX reads `MLX_ENABLE_TF32` so (`get_var` in its `utils.h`).
fn switched_on(value: Option<&std::ffi::OsStr>) -> bool {
    let Some(value) = value else {
        return true;
    };
    let text = value.to_string_lossy();
    let text = text.trim_start_matches([' ', '\t', '\n', '\x0b', '\x0c', '\r']);
    let digits = text.strip_prefix(['+', '-']).unwrap_or(text);
    digits
        .chars()
        .take_while(char::is_ascii_digit)
        .any(|d| d != '0')
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;

    use super::switched_on;

    /// As MLX 0.32.4 took each value of `MLX_ENABLE_TF32` on an Apple M6: a 512 × 512 f32 product
    /// off f64's by 8.4e-2 with it on, 5.3e-5 with it off.
    #[test]
    fn a_switch_is_read_as_mlx_reads_it() {
        assert!(switched_on(None));
        for on in ["1", "1x", "2", " 7", "-1", "+3"] {
            assert!(switched_on(Some(OsStr::new(on))), "{on:?}");
        }
        for off in ["0", "false", " 0", "00", "-0", "", "x1"] {
            assert!(!switched_on(Some(OsStr::new(off))), "{off:?}");
        }
    }
}
