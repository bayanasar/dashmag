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
//! A model is read from its weights, or drawn from a seed: [`dash_mag::random::Rng`] draws every
//! initial value on the host, in the distributions the Burn module's initialisers use, so a seed
//! gives the same initial weights on every side. In eval mode batch norm runs on the running
//! statistics and dropout is not run; in training batch norm runs on the batch's statistics and
//! gives the new running ones back, and dropout takes a mask the caller draws from its generator.
//! Training is an argument of the forward pass, not a state the model keeps. The model's
//! parameters are named and replaced as a list, for [`dash_mag::vjp`] and an optimiser keyed by
//! name, and written back to safetensors in torch's names and layouts.

pub mod mobilenet_v3;

pub use mobilenet_v3::MobileNetV3Small;

use std::collections::BTreeSet;

use dash_mag::random::Rng;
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
    fn read(&mut self, name: &str, shape: &[usize]) -> Result<Tensor> {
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

/// What a parameter starts as when a model is drawn rather than read: Burn's initialisers for the
/// layers the Burn modules are built from.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Init {
    /// Uniform in `[-1/sqrt(fan_in), 1/sqrt(fan_in))`: Burn's default for linear and convolution
    /// weights and biases (Kaiming uniform with a gain of `1/sqrt(3)`), which is torch's default
    /// for `nn.Linear` and `nn.Conv2d` too.
    Uniform { fan_in: usize },
    /// Batch norm's scale and running variance.
    Ones,
    /// Batch norm's shift and running mean.
    Zeros,
}

/// Where a model's tensors come from as it is built: a file, or a generator.
pub(crate) trait Source {
    /// The tensor `name`, of `shape`, in f32; `init` says how it is drawn where it is drawn.
    fn take(&mut self, name: &str, shape: &[usize], init: Init) -> Result<Tensor>;
}

impl Source for Reader<'_> {
    fn take(&mut self, name: &str, shape: &[usize], _: Init) -> Result<Tensor> {
        self.read(name, shape)
    }
}

/// Every tensor drawn from a generator, in the order the model is built.
pub(crate) struct Draw<'a>(pub(crate) &'a mut Rng);

impl Source for Draw<'_> {
    fn take(&mut self, _: &str, shape: &[usize], init: Init) -> Result<Tensor> {
        match init {
            Init::Uniform { fan_in } => {
                let bound = 1.0 / (fan_in as f64).sqrt();
                self.0.uniform_tensor(shape, -bound, bound)
            }
            Init::Ones => Tensor::ones(shape, DType::F32),
            Init::Zeros => Tensor::zeros(shape, DType::F32),
        }
    }
}
