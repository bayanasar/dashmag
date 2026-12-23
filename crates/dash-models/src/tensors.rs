//! The tensors a model is built from: read from safetensors by name and shape, each once, or drawn
//! from a generator in the distributions of the layers' initialisers.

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

    /// The names of the file's tensors, in no order.
    pub(crate) fn names(&self) -> Vec<&str> {
        self.file.names()
    }

    /// Counts every tensor under one of `prefixes` as read: a part of the file's model that is not
    /// built here.
    pub(crate) fn pass_over(&mut self, prefixes: &[&str]) {
        let names = self.file.names().into_iter();
        let passed = names.filter(|n| prefixes.iter().any(|p| n.starts_with(p)));
        self.taken.extend(passed.map(str::to_string));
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

/// What a parameter starts as when a model is drawn rather than read: Burn's initialisers for its
/// layers, which are torch's defaults for `nn.Linear`, `nn.Conv2d` and `nn.BatchNorm2d`.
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
    /// Every value this one: PReLU's slopes, 0.25 in torch.
    Full(f64),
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
            Init::Full(value) => Tensor::full(shape, value, DType::F32),
        }
    }
}
