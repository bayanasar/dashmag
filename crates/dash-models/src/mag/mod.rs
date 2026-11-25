//! Model architectures over [`dash_mag::Tensor`], with the `mag` feature: one source on every
//! side dash-mag builds for (Burn's devices through dash-ops, MLX on macOS), beside the Burn
//! modules this crate also holds.
//!
//! A model is a Rust type holding plain tensors, and its forward pass is the gateway's operations.
//! It reads the same safetensors as the Burn module of the same architecture: torch's names and
//! layouts (NCHW activations, OIHW convolution weights, linear weights `[out, in]`), as
//! [`crate::weights::to_safetensors`] writes them and as a torch `state_dict` saved to safetensors
//! holds them. Loading is as strict as the Burn modules': every tensor the architecture names must
//! be in the file with its shape, and every tensor in the file must be one it names, but for
//! torch's `num_batches_tracked` counters.
//!
//! Inference first: batch norm runs in eval mode, on the running statistics, and dropout, which
//! is the identity at inference, is not run. A model is built from its weights, so it needs no
//! initial values; those, and dropout's masks, come with training.

pub mod mobilenet_v3;

pub use mobilenet_v3::MobileNetV3Small;

use std::collections::BTreeSet;

use dash_mag::{DType, Error, Result, Tensor};
use safetensors::tensor::{Dtype, SafeTensors};

/// The tensors of a safetensors file, taken by name and shape, each once.
pub(crate) struct Reader<'a> {
    file: SafeTensors<'a>,
    taken: Vec<String>,
    missing: Vec<String>,
}

impl<'a> Reader<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Result<Self> {
        let file = SafeTensors::deserialize(bytes)
            .map_err(|e| Error(format!("not a safetensors file: {e}")))?;
        Ok(Self {
            file,
            taken: Vec::new(),
            missing: Vec::new(),
        })
    }

    /// The tensor `name`, of `shape`, in f32. A tensor missing from the file is noted and a
    /// placeholder returned, so that [`Reader::finish`] can name every missing tensor at once.
    pub(crate) fn take(&mut self, name: &str, shape: &[usize]) -> Result<Tensor> {
        let Ok(view) = self.file.tensor(name) else {
            self.missing.push(name.to_string());
            return Tensor::zeros(shape, DType::F32);
        };
        if view.shape() != shape {
            return Err(Error(format!(
                "{name} is {:?} in the file, where the architecture has {shape:?}",
                view.shape()
            )));
        }
        let dtype = match view.dtype() {
            Dtype::F32 => DType::F32,
            Dtype::BF16 => DType::BF16,
            Dtype::F16 => DType::F16,
            Dtype::F64 => DType::F64,
            other => return Err(Error(format!("{name} is {other:?}, not floating"))),
        };
        self.taken.push(name.to_string());
        Tensor::from_bytes(view.data(), shape, dtype)?.as_dtype(DType::F32)
    }

    /// Refuses a file that misses a tensor the architecture names, or holds one it does not.
    pub(crate) fn finish(self) -> Result<()> {
        if !self.missing.is_empty() {
            return Err(Error(format!(
                "parameters with no tensor in the file: {:?}",
                self.missing
            )));
        }
        let taken: BTreeSet<&str> = self.taken.iter().map(String::as_str).collect();
        let mut unused: Vec<&str> = self
            .file
            .names()
            .into_iter()
            .filter(|n| !taken.contains(n) && !n.ends_with("num_batches_tracked"))
            .collect();
        unused.sort_unstable();
        if !unused.is_empty() {
            return Err(Error(format!(
                "tensors in the file with no parameter: {unused:?}"
            )));
        }
        Ok(())
    }
}
