//! The tensors a model is built from: read from safetensors by name and shape, each once, or drawn
//! from a generator in the distributions of the layers' initialisers.

use std::borrow::Cow;
use std::collections::BTreeSet;

use dash_mag::ops::QuantizedWeight;
use dash_mag::random::Rng;
use dash_mag::{DType, Error, Result, Tensor};
use safetensors::tensor::{Dtype, SafeTensors};

use crate::checkpoint::Checkpoint;

/// Where a file's bytes are: in memory, whole, or on disk, read a tensor at a time.
enum Store<'a> {
    Memory(SafeTensors<'a>),
    Disk(&'a Checkpoint),
}

impl Store<'_> {
    fn names(&self) -> Vec<&str> {
        match self {
            Self::Memory(file) => file.names(),
            Self::Disk(files) => files.names().collect(),
        }
    }

    /// The dtype and the shape of `name`, where the store holds it.
    fn info(&self, name: &str) -> Option<(Dtype, Vec<usize>)> {
        match self {
            Self::Memory(file) => file
                .tensor(name)
                .ok()
                .map(|t| (t.dtype(), t.shape().to_vec())),
            Self::Disk(files) => files.info(name).map(|(d, s)| (d, s.to_vec())),
        }
    }

    fn bytes(&self, name: &str) -> Result<Cow<'_, [u8]>> {
        match self {
            Self::Memory(file) => file
                .tensor(name)
                .map(|t| Cow::Borrowed(t.data()))
                .map_err(|e| Error(format!("{name}: {e}"))),
            Self::Disk(files) => files.read(name).map(Cow::Owned),
        }
    }
}

/// The tensors of safetensors files, taken by name and shape, each once.
pub(crate) struct Reader<'a> {
    file: Store<'a>,
    taken: Vec<String>,
    missing: Vec<String>,
}

impl<'a> Reader<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Result<Self> {
        let file = SafeTensors::deserialize(bytes)
            .map_err(|e| Error(format!("not a safetensors file: {e}")))?;
        Ok(Self::over(Store::Memory(file)))
    }

    /// The tensors of a checkpoint on disk, each read when it is taken.
    pub(crate) fn on_disk(files: &'a Checkpoint) -> Self {
        Self::over(Store::Disk(files))
    }

    fn over(file: Store<'a>) -> Self {
        Self {
            file,
            taken: Vec::new(),
            missing: Vec::new(),
        }
    }

    /// The dtype and the bytes of `name`, of `shape`, noted as taken; `None` where the file has
    /// none, noted as missing.
    fn take_bytes(
        &mut self,
        name: &str,
        shape: &[usize],
    ) -> Result<Option<(Dtype, Cow<'_, [u8]>)>> {
        let Some((dtype, stored)) = self.file.info(name) else {
            self.missing.push(name.to_string());
            return Ok(None);
        };
        if stored != shape {
            return Err(Error(format!(
                "{name} is {stored:?} in the file, where the architecture has {shape:?}"
            )));
        }
        self.taken.push(name.to_string());
        Ok(Some((dtype, self.file.bytes(name)?)))
    }

    /// The tensor `name`, of `shape`, in `dtype`: its own bits where the file has it in `dtype`,
    /// and otherwise through f32, on the device. A tensor missing from the file is noted and a
    /// placeholder returned, so that [`Reader::finish`] can name every missing tensor at once.
    fn read(&mut self, name: &str, shape: &[usize], dtype: DType) -> Result<Tensor> {
        let Some((stored, bytes)) = self.take_bytes(name, shape)? else {
            return Tensor::zeros(shape, dtype);
        };
        let stored = floating(name, stored)?;
        let mut tensor = Tensor::from_bytes(&bytes, shape, stored)?;
        drop(bytes);
        if stored != dtype {
            // The file's own bits go before the tensor in `dtype` is made.
            tensor = tensor.as_dtype(DType::F32)?;
            tensor = tensor.as_dtype(dtype)?;
        }
        self.settle(&[&tensor])?;
        Ok(tensor)
    }

    /// Waits until the device has what was read from disk. A side that queues its work holds the
    /// bytes on the host until it reaches them, and reading is faster than sending: without this
    /// the queue comes to hold most of the file.
    fn settle(&self, tensors: &[&Tensor]) -> Result<()> {
        match self.file {
            Store::Memory(_) => Ok(()),
            Store::Disk(_) => {
                dash_mag::eval(tensors)?;
                dash_mag::synchronize()
            }
        }
    }

    fn read_i32(&mut self, name: &str, shape: &[usize]) -> Result<Option<Tensor>> {
        let Some((stored, bytes)) = self.take_bytes(name, shape)? else {
            return Ok(None);
        };
        if stored != Dtype::I32 {
            return Err(Error(format!("{name} is {stored:?}, not I32")));
        }
        let words: Vec<i32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b))
            .collect();
        drop(bytes);
        Tensor::from_i32(&words, shape).map(Some)
    }

    /// The projection `path` of `inp` to `out` features, where the file has it packed; `None`
    /// where it does not. A part of it the file lacks is noted as missing.
    fn read_packed(
        &mut self,
        path: &str,
        inp: usize,
        out: usize,
    ) -> Result<Option<QuantizedWeight>> {
        if self.file.info(&format!("{path}.qweight")).is_none() {
            return Ok(None);
        }
        let options = match self.file {
            Store::Disk(files) => files.gptq(),
            Store::Memory(_) => None,
        };
        let Some(options) = options else {
            return Err(Error(format!(
                "{path} is packed in 4 bits (it has a qweight): open the file as a Checkpoint and \
                 say how with Checkpoint::with_gptq"
            )));
        };
        let group = options.group;
        if group == 0 || !inp.is_multiple_of(group) || !out.is_multiple_of(8) {
            return Err(Error(format!(
                "{path}: {inp} inputs in groups of {group}, {out} outputs packed by 8"
            )));
        }
        let name = |part: &str| format!("{path}.{part}");
        let qweight = self.read_i32(&name("qweight"), &[inp / 8, out])?;
        let qzeros = self.read_i32(&name("qzeros"), &[inp / group, out / 8])?;
        let g_idx = match self.file.info(&name("g_idx")) {
            Some(_) => self.read_i32(&name("g_idx"), &[inp])?,
            None => None,
        };
        let shape = [inp / group, out];
        let scales = match self.take_bytes(&name("scales"), &shape)? {
            Some((stored, bytes)) => {
                let stored = floating(path, stored)?;
                Some(Tensor::from_bytes(&bytes, &shape, stored)?)
            }
            None => None,
        };
        let (Some(qweight), Some(qzeros), Some(scales)) = (qweight, qzeros, scales) else {
            // `finish` names what is missing; the placeholder is never run.
            return Ok(None);
        };
        self.settle(&[&qweight, &qzeros, &scales])?;
        QuantizedWeight::from_gptq(&qweight, &qzeros, &scales, g_idx.as_ref(), options)
            .map(Some)
            .map_err(|e| Error(format!("{path}: {e}")))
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

/// The dtype of a floating tensor of a file.
fn floating(name: &str, dtype: Dtype) -> Result<DType> {
    Ok(match dtype {
        Dtype::F32 => DType::F32,
        Dtype::BF16 => DType::BF16,
        Dtype::F16 => DType::F16,
        Dtype::F64 => DType::F64,
        other => return Err(Error(format!("{name} is {other:?}, not floating"))),
    })
}

/// A projection's weight as a model holds it.
pub(crate) enum Weight {
    /// `[out, in]`, in the model's dtype.
    Dense(Tensor),
    /// `[in, out]`, in 4 bits.
    Packed(Box<QuantizedWeight>),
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

    /// [`Source::take`], in `dtype`: the values of `take` cast to it.
    fn take_as(&mut self, name: &str, shape: &[usize], init: Init, dtype: DType) -> Result<Tensor> {
        self.take(name, shape, init)?.as_dtype(dtype)
    }

    /// The weight of the projection `path` of `inp` to `out` features, dense in `dtype`, or packed
    /// where the source has it so.
    fn take_weight(
        &mut self,
        path: &str,
        inp: usize,
        out: usize,
        init: Init,
        dtype: DType,
    ) -> Result<Weight> {
        self.take_as(&format!("{path}.weight"), &[out, inp], init, dtype)
            .map(Weight::Dense)
    }
}

impl Source for Reader<'_> {
    fn take(&mut self, name: &str, shape: &[usize], _: Init) -> Result<Tensor> {
        self.read(name, shape, DType::F32)
    }

    fn take_as(&mut self, name: &str, shape: &[usize], _: Init, dtype: DType) -> Result<Tensor> {
        self.read(name, shape, dtype)
    }

    fn take_weight(
        &mut self,
        path: &str,
        inp: usize,
        out: usize,
        _: Init,
        dtype: DType,
    ) -> Result<Weight> {
        let missing = self.missing.len();
        if let Some(packed) = self.read_packed(path, inp, out)? {
            return Ok(Weight::Packed(Box::new(packed)));
        }
        if self.missing.len() > missing {
            return Tensor::zeros(&[out, inp], dtype).map(Weight::Dense);
        }
        self.read(&format!("{path}.weight"), &[out, inp], dtype)
            .map(Weight::Dense)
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
