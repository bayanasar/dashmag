//! The one crate an application names: the gateway to dash, which runs on this machine. The `mag-`
//! crates pool devices across machines; the gateway does not reach them yet, and `mag-mar`, the
//! program each machine of a pool runs, runs its units over this crate's [`Tensor`]. A model and
//! an algorithm are written once against it and run on every platform.
//!
//! ```text
//! algorithm → dash-mag ─┬ dash-ops → Burn → CubeCL → CUDA, ROCm (or Flex)
//!                       └ dash-mlx → MLX → Metal (macOS)
//! ```
//!
//! An application names only this crate: a [`Tensor`], its array operations, [`vjp`], the
//! operations in [`ops`], [`lora`], [`rope`] and [`optim`]. Which side runs is chosen at compile
//! time by the target, with no dispatch at run time, and a macOS build does not link Burn. Both
//! sides implement one internal trait, so that every method here exists on both or does not
//! compile; the gateway itself, its checks, its broadcasting and its dtype rules, is written once.
//!
//! Beside them, the modules training uses, each written once: [`loss`], a multi-head classifier's
//! masked, class-weighted cross-entropy over [`Tensor`], and the losses of heads that output
//! continuous values, L1, MSE, Huber and binned regression, masked per head
//! ([`loss::regression`]); [`norm`], batch normalisation in training and in eval mode, from the
//! tensor's own reductions; [`activation`], `relu`, `hard_sigmoid` and `hard_swish`, from its
//! comparisons and arithmetic; [`dropout`], from a mask drawn on the host; [`schedule`],
//! `OneCycleLR`; [`step`], a decoding step replayed from a graph of the device's launches where
//! the host cannot keep up with them, on request; and on the host, [`random`], a seeded generator
//! for initial weights and dropout's masks, the same bits on every side, [`metrics`] and
//! [`calibrate`].
//!
//! This crate holds no model, generation loop or training algorithm: those are the application's.
//!
//! # Conventions
//!
//! A [`Tensor`] has a dynamic rank, from 0 to 6, and a [`DType`]. Axes may count from the end
//! (`-1` is the last), and shapes broadcast as NumPy's do. Two floating dtypes in one operation
//! promote to the wider, with f32 for bf16 beside f16. Operations return a [`Result`]: what the
//! gateway can check, it refuses before either side runs. The options of [`ops`] are
//! dash-contract's, the same on both sides, and so are their layouts and their dtypes.
//!
//! A [`Tensor`] stays on the thread that made it, on every side: an unevaluated MLX array can hold
//! closures that are not `Send`. Hand values between threads, not tensors:
//!
//! ```compile_fail
//! fn send<T: Send>(_: T) {}
//! send(dash_mag::Tensor::zeros(&[1], dash_mag::DType::F32).unwrap());
//! ```
//!
//! # Gradients
//!
//! [`vjp`] is the only way to a gradient: `vjp(f, primals, cotangents)` runs `f` on `primals` and
//! gives each primal the gradient of `sum(out * cotangent)`. On MLX it is MLX's own; on Burn it
//! records `f` and runs the backward pass, with dash-ops' written-out backward passes where the
//! operations have them. A tensor `f` captures rather than takes as a primal is a constant, as a
//! frozen weight is.
//!
//! # Numbers
//!
//! Different devices round differently, so the two sides agree within the bounds dash-ops'
//! operations are held to, not bit for bit. dash-ops and dash-mlx each hold their operations to
//! the same recorded references (dash-conformance); this crate's tests hold its entry points to
//! direct calls of them. f32 results assume IEEE f32 products: `CUBECL_CUDA_TF32=0` on CUDA
//! (dash-ops' patched cubecl-cuda, a `[patch]` a dependent workspace has to repeat; without them
//! a device that would run f32 matmuls in TF32 refuses the first tensor) and `MLX_ENABLE_TF32=0`
//! on MLX.

pub mod activation;
mod arm;
mod autodiff;
pub mod calibrate;
pub mod dropout;
pub mod kernels;
pub mod lora;
pub mod loss;
pub mod metrics;
pub mod norm;
pub mod ops;
pub mod optim;
pub mod peft;
pub mod random;
pub mod rope;
pub mod schedule;
pub mod step;
mod tensor;

pub use autodiff::vjp;
pub use tensor::{
    DType, Memory, Tensor, eval, eval_async, memory, reset_peak_memory, set_cache_limit,
    synchronize,
};

/// What every fallible operation here returns.
pub type Result<T> = std::result::Result<T, Error>;

/// Why an operation refused or failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

pub(crate) fn refuse<T>(message: impl Into<String>) -> Result<T> {
    Err(Error(message.into()))
}

/// What the side this build runs on is, for a log line: its device or framework.
pub fn describe() -> String {
    <arm::Selected as arm::Arm>::describe()
}

/// The bytes the device this process runs on can hold, as its backend reports them: on CUDA and
/// ROCm the card's total memory, as CubeCL reads it, not what other processes leave free of it;
/// on MLX the working set Metal recommends for the GPU. `None` on Flex, which reports none: its
/// memory is the host's.
///
/// Asking fixes the device, as the first [`Tensor`] does: on CUDA and ROCm the figure is read
/// through a client on the card, so the device in use is the one [`use_device`] chose, or device
/// 0 if none was chosen, and choosing another after is refused. Choose the device first.
pub fn device_memory() -> Option<u64> {
    <arm::Selected as arm::Arm>::device_memory()
}

/// Whether the device this process runs on runs f32 products, matmuls and convolutions, in TF32,
/// with 10 bits of mantissa, far past the bounds this crate's results are held to. On CUDA a card
/// of compute capability 8.0 or later does, unless `CUBECL_CUDA_TF32=0` under this workspace's
/// patch of cubecl-cuda: with the variable unset such a card refuses every tensor, and with `1`
/// it takes them and runs them so. On ROCm, what CubeCL says of the card, which refuses every
/// tensor if it would. On MLX, what `MLX_ENABLE_TF32` says, read as MLX reads it: MLX runs them
/// in TF32 on a GPU that has the units for it (an Apple M6 does) unless the variable is 0, and
/// mlx-c does not say which GPUs have them, so unset, the answer is yes; as MLX does, it reads the
/// variable once a process. Flex runs them in f32.
///
/// Asking fixes the device, as [`device_memory`] does: choose the device first.
pub fn f32_products_in_tf32() -> bool {
    <arm::Selected as arm::Arm>::f32_products_in_tf32()
}

/// Chooses the device this process runs on, by its index, before the first [`Tensor`], the first
/// [`device_memory`], the first [`f32_products_in_tf32`] and the first question to [`kernels`]: on
/// CUDA and ROCm, among the cards the process sees (`CUDA_VISIBLE_DEVICES`,
/// `HIP_VISIBLE_DEVICES`); Flex and MLX have one device, 0. Without a call it is device 0.
/// Choosing again the device in use is nothing; choosing another once a tensor is made, or on CUDA
/// and ROCm once the memory, TF32 or the kernels are asked about, is refused, as is an index the
/// side has not: on CUDA and ROCm, while no device is fixed, one past the cards the process sees,
/// as CubeCL counts them with no context made on any.
///
/// One process runs on one device: a machine's other cards are other processes, each choosing its
/// own.
pub fn use_device(index: usize) -> Result<()> {
    <arm::Selected as arm::Arm>::use_device(index)
}

/// Returns what the device holds in caches to it, where the side has such a cache.
pub fn clear_cache() {
    <arm::Selected as arm::Arm>::clear_cache();
}
