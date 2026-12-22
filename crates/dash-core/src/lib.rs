//! `dash-core` — runtime-agnostic whole-model inference traits for Dashmag.
//!
//! The abstraction seam is **whole-model inference**: load a model, tensors in,
//! tensors out. Backends of very different shapes — interpret-a-graph-file
//! (tract) vs. run-a-compiled-artifact (IREE) vs. drive-a-closed-appliance
//! (Edge TPU / TensorRT) — all sit behind one trait. No backend dependencies
//! live here.
//!
//! `Capability` is deliberately *not* a promise that backends are
//! interchangeable; it is how we surface that they are not, so the [`Registry`]
//! can negotiate rather than assume. [`Capability::admits`] is where that
//! negotiation actually happens, and it reads every field it advertises.
//!
//! A model is run through a [`Session`], tensors in and new tensors out, or, in a loop that runs
//! it once a frame, through a [`BoundSession`]: its buffers bound once, on threads the caller
//! bounds ([`Threads`]).

pub mod bound;
#[cfg(feature = "model-json")]
pub mod model_json;

use std::borrow::Cow;
use std::fmt;

pub use bound::{BoundSession, Threads};

/// Result type for all fallible `dash-core` operations.
pub type Result<T> = std::result::Result<T, Error>;

/// Errors at the runtime-agnostic call boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The backend cannot run this artifact (wrong `BackendKind`, missing capability).
    Unsupported(String),
    /// The model artifact failed to load.
    Load(String),
    /// Inference failed at run time.
    Run(String),
    /// Shape or dtype mismatch at the call boundary.
    Shape(String),
    /// A numeric result was unusable (empty output, NaN) — not a crash condition.
    Numeric(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Unsupported(s) => write!(f, "unsupported: {s}"),
            Error::Load(s) => write!(f, "load failed: {s}"),
            Error::Run(s) => write!(f, "run failed: {s}"),
            Error::Shape(s) => write!(f, "shape/dtype error: {s}"),
            Error::Numeric(s) => write!(f, "numeric error: {s}"),
        }
    }
}

impl std::error::Error for Error {}

/// Which backend produced and can consume an artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BackendKind {
    /// The model is code (a `dash-models` type over `dash-mag`'s tensor, run by `dash-burn`); the
    /// artifact carries only its weights.
    Burn,
    Iree,
    Tract,
    EdgeTpu,
    TensorRt,
}

/// Accelerator class a backend targets. Dispatch ranks against this.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AccelClass {
    Cpu,
    Cuda,
    Rocm,
    Vulkan,
    Metal,
    VendorNpu,
}

/// Scalar element type of a tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    F16,
    I64,
    I32,
    I8,
    U8,
}

impl DType {
    /// Size of one element, in bytes.
    pub fn size(self) -> usize {
        match self {
            DType::I64 => 8,
            DType::F32 | DType::I32 => 4,
            DType::F16 => 2,
            DType::I8 | DType::U8 => 1,
        }
    }
}

/// The set of dtypes a backend accepts.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DTypeSet(pub Vec<DType>);

impl DTypeSet {
    pub fn of(ds: &[DType]) -> Self {
        DTypeSet(ds.to_vec())
    }
    pub fn contains(&self, d: DType) -> bool {
        self.0.contains(&d)
    }
}

/// What a backend can actually do. This is read by dispatch; it is how we make
/// the fact that backends are *not* interchangeable explicit and machine-checkable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Capability {
    pub accel: AccelClass,
    pub dtypes: DTypeSet,
    pub dynamic_shapes: bool,
    pub quantized: bool,
    /// True only for a backend that can build without `std`.
    pub no_std: bool,
    /// For a backend that builds the model from code and loads only weights: the
    /// architectures compiled into it. Such a backend needs [`ArtifactMeta::model`] to know
    /// what to build. Empty for a backend whose artifact carries its own graph.
    pub architectures: &'static [&'static str],
}

impl Capability {
    /// Can this backend honour what the artifact declares it needs?
    ///
    /// Every advertised field is consulted. An artifact that declares nothing
    /// (an empty [`ArtifactMeta`]) is admitted — absence of a declaration is not
    /// evidence of incompatibility, and inventing a rejection would be dishonest.
    /// Returns the reason on rejection so dispatch can explain itself.
    pub fn admits(&self, meta: &ArtifactMeta) -> std::result::Result<(), String> {
        if meta.quantized && !self.quantized {
            return Err("artifact is quantized, backend is not".to_string());
        }
        if meta.dynamic_shapes && !self.dynamic_shapes {
            return Err("artifact needs dynamic shapes, backend is static-shape only".to_string());
        }
        if !self.architectures.is_empty() {
            let Some(model) = &meta.model else {
                return Err(
                    "backend builds the model from code and needs meta.model, which is absent"
                        .to_string(),
                );
            };
            if !self.architectures.contains(&model.arch.as_str()) {
                return Err(format!(
                    "architecture {:?} is not compiled into this backend (it has {:?})",
                    model.arch, self.architectures
                ));
            }
        }
        for (label, specs) in [("input", &meta.inputs), ("output", &meta.outputs)] {
            for (i, s) in specs.iter().enumerate() {
                if !self.dtypes.contains(s.dtype) {
                    return Err(format!(
                        "{label} {i} dtype {:?} not supported (backend accepts {:?})",
                        s.dtype, self.dtypes.0
                    ));
                }
            }
        }
        Ok(())
    }
}

/// IO specification for one tensor slot of an artifact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSpec {
    pub dtype: DType,
    /// Static dimensions. An empty shape means scalar or "not declared";
    /// dynamic extents are signalled by [`ArtifactMeta::dynamic_shapes`].
    pub shape: Vec<usize>,
}

impl TensorSpec {
    pub fn new(dtype: DType, shape: &[usize]) -> Self {
        TensorSpec {
            dtype,
            shape: shape.to_vec(),
        }
    }
    /// Element count implied by the shape. The product is not checked: for a shape no buffer can
    /// hold it overflows, a panic in a debug build and a wrong count in a release one. A bound
    /// buffer is sized by [`checked_numel`](Self::checked_numel), which refuses such a shape.
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// The element count, for a buffer of this tensor: refused, as [`Error::Shape`], when the
    /// dimensions that are not 0, multiplied together and by the size of one value, come to more
    /// than one allocation can be (`isize::MAX` bytes). So no product of the dimensions overflows,
    /// in any order a backend takes one (a count, a stride), and a shape with a 0 in it, which
    /// holds no values, is held to that as well.
    pub fn checked_numel(&self) -> Result<usize> {
        let held = self
            .shape
            .iter()
            .filter(|&&d| d != 0)
            .try_fold(self.dtype.size(), |bytes, &d| bytes.checked_mul(d))
            .is_some_and(|bytes| bytes <= isize::MAX as usize);
        if !held {
            return Err(Error::Shape(format!(
                "{:?} {:?} is more than one buffer can hold (isize::MAX bytes)",
                self.dtype, self.shape
            )));
        }
        Ok(self.shape.iter().product())
    }
}

/// IO metadata carried alongside an artifact's bytes.
///
/// This is *load-bearing*, not documentation: backends whose native runner
/// erases output shape (a raw buffer from a subprocess) recover it from
/// [`ArtifactMeta::output_shape`], so the same model returns the same shape
/// through every backend.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ArtifactMeta {
    pub inputs: Vec<TensorSpec>,
    pub outputs: Vec<TensorSpec>,
    /// The artifact's weights/activations are quantized.
    pub quantized: bool,
    /// The artifact requires dynamic-shape support at run time.
    pub dynamic_shapes: bool,
    /// What the model is, for a backend that builds it from code, and what its outputs
    /// mean, for anyone reading them. `None` for a self-contained graph with unnamed outputs.
    pub model: Option<ModelSpec>,
}

/// A model described by name rather than carried as a graph: its architecture, and its
/// outputs in output order.
///
/// A backend that builds models from code ([`Capability::architectures`]) constructs the
/// architecture with one output per entry of `outputs`, as wide as [`ModelSpec::widths`]
/// says, and then loads the artifact's weights into it. Any consumer reads `outputs` to name
/// what it got, and [`ModelSpec::undefined`] to know which outputs carry no answer.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ModelSpec {
    pub arch: String,
    pub outputs: Vec<OutputSpec>,
    pub undefined_when: Vec<UndefinedWhen>,
}

/// One output of a model: its name, what kind of answer it gives, and, for a class head, its
/// classes in logit order (empty for any other kind).
#[derive(Debug, Clone, PartialEq)]
pub struct OutputSpec {
    pub name: String,
    pub classes: Vec<String>,
    pub kind: OutputKind,
}

impl OutputSpec {
    /// A class head: one logit per class, in this order.
    pub fn class(name: impl Into<String>, classes: &[&str]) -> Self {
        OutputSpec {
            name: name.into(),
            classes: classes.iter().map(|c| c.to_string()).collect(),
            kind: OutputKind::Class,
        }
    }

    /// A head of continuous values, `kind` [`OutputKind::Regression`] or
    /// [`OutputKind::BinnedRegression`].
    pub fn values(name: impl Into<String>, kind: OutputKind) -> Self {
        OutputSpec {
            name: name.into(),
            classes: Vec::new(),
            kind,
        }
    }

    /// How many logits the output has for one frame: a class head one per class, a regression
    /// head one per value, a binned head `K` per value, value by value.
    pub fn width(&self) -> usize {
        match &self.kind {
            OutputKind::Class => self.classes.len(),
            OutputKind::Regression(q) => q.dim,
            OutputKind::BinnedRegression(q, bins) => q.dim.saturating_mul(bins.count()),
        }
    }

    /// What a head of continuous values measures; `None` for a class head.
    pub fn quantity(&self) -> Option<&Quantity> {
        match &self.kind {
            OutputKind::Class => None,
            OutputKind::Regression(q) | OutputKind::BinnedRegression(q, _) => Some(q),
        }
    }

    /// Why this output is not one a model can have, if it is not: a class list on a head that
    /// is not a class head, no value, names that are not one per value, or bins outside
    /// dash-contract's.
    pub fn check(&self) -> Result<()> {
        let bad = |why: String| Err(Error::Shape(format!("output {:?}: {why}", self.name)));
        let Some(q) = self.quantity() else {
            return Ok(());
        };
        if !self.classes.is_empty() {
            return bad("a head of continuous values has no classes".into());
        }
        if q.dim == 0 {
            return bad("dim is 0".into());
        }
        if !q.names.is_empty() && q.names.len() != q.dim {
            return bad(format!("{} names for {} values", q.names.len(), q.dim));
        }
        if let OutputKind::BinnedRegression(_, bins) = &self.kind {
            bins.check().or_else(|why| bad(format!("bins: {why}")))?;
        }
        Ok(())
    }
}

/// What kind of answer an output gives.
#[derive(Debug, Clone, Default, PartialEq)]
pub enum OutputKind {
    /// One class, the top logit's: the output has a logit per class.
    #[default]
    Class,
    /// `dim` continuous values, the output's own.
    Regression(Quantity),
    /// `dim` continuous values, each the expectation over `bins` of the softmax of its `K`
    /// logits ([`Bins::expectation`]); the output has `dim × K` logits, the first value's
    /// `K` first. The bins are those the binned loss trains it over
    /// ([`dash_contract::regression::BinnedOptions`]).
    BinnedRegression(Quantity, Bins),
}

/// What a head of continuous values measures: how many values, in what units, and the name of
/// each value or none.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Quantity {
    pub dim: usize,
    /// As written, `rad` or `px` or empty; printed, never converted.
    pub units: String,
    /// One per value, or none.
    pub names: Vec<String>,
}

pub use dash_contract::regression::{BinValue, Bins, Edges};

/// Output `output` carries no meaning when output `when` takes class `is`. It still returns
/// logits there, and they look as confident as any others — the condition is the only way
/// a consumer can know.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UndefinedWhen {
    pub output: String,
    pub when: String,
    pub is: String,
}

impl ModelSpec {
    /// Width of each output, in output order ([`OutputSpec::width`]).
    pub fn widths(&self) -> Vec<usize> {
        self.outputs.iter().map(OutputSpec::width).collect()
    }

    /// Why this description cannot be a model's, if it cannot: an output [`OutputSpec::check`]
    /// refuses, or a condition that could never fire.
    pub fn check(&self) -> Result<()> {
        for o in &self.outputs {
            o.check()?;
        }
        self.undefined(&vec![0; self.outputs.len()]).map(|_| ())
    }

    /// Given each output's top-1 class index, which outputs are undefined. The entry of an
    /// output that is not a class head is not read.
    ///
    /// Errors on a condition naming an output or class the model does not have, or on a
    /// condition on an output that is not a class head, and on a top-1 list of the wrong
    /// length: a condition that can never fire is a broken description, not a quiet `false`.
    pub fn undefined(&self, top1: &[usize]) -> Result<Vec<bool>> {
        if top1.len() != self.outputs.len() {
            return Err(Error::Shape(format!(
                "{} top-1 indices for a model with {} outputs",
                top1.len(),
                self.outputs.len()
            )));
        }
        let index = |name: &str| {
            self.outputs
                .iter()
                .position(|o| o.name == name)
                .ok_or_else(|| {
                    Error::Shape(format!("undefined_when names unknown output {name:?}"))
                })
        };
        let mut undefined = vec![false; self.outputs.len()];
        for c in &self.undefined_when {
            let (target, when) = (index(&c.output)?, index(&c.when)?);
            if self.outputs[when].kind != OutputKind::Class {
                return Err(Error::Shape(format!(
                    "undefined_when: output {:?} is not a class head",
                    c.when
                )));
            }
            let class = self.outputs[when]
                .classes
                .iter()
                .position(|k| *k == c.is)
                .ok_or_else(|| {
                    Error::Shape(format!(
                        "undefined_when: output {:?} has no class {:?}",
                        c.when, c.is
                    ))
                })?;
            if top1[when] == class {
                undefined[target] = true;
            }
        }
        Ok(undefined)
    }
}

impl ArtifactMeta {
    /// Declared shape of output slot `i`, if any.
    pub fn output_shape(&self, i: usize) -> Option<&[usize]> {
        self.outputs.get(i).map(|s| s.shape.as_slice())
    }
    /// Declared dtype of output slot `i`, if any.
    pub fn output_dtype(&self, i: usize) -> Option<DType> {
        self.outputs.get(i).map(|s| s.dtype)
    }
    /// Convenience: declare f32 IO with the given shapes.
    pub fn f32_io(inputs: &[&[usize]], outputs: &[&[usize]]) -> Self {
        ArtifactMeta {
            inputs: inputs
                .iter()
                .map(|s| TensorSpec::new(DType::F32, s))
                .collect(),
            outputs: outputs
                .iter()
                .map(|s| TensorSpec::new(DType::F32, s))
                .collect(),
            quantized: false,
            dynamic_shapes: false,
            model: None,
        }
    }
}

/// An opaque, backend-tagged model artifact: a graph file a runtime interprets or a
/// compiled module (`.vmfb`, ONNX/NNEF graph, edgetpu `.tflite`, TensorRT `.engine`), or
/// the weights of a model a runtime builds from code (Burn: safetensors, with
/// [`ArtifactMeta::model`] naming the architecture).
#[derive(Clone)]
pub struct Artifact {
    pub backend: BackendKind,
    pub bytes: Vec<u8>,
    pub meta: ArtifactMeta,
}

impl fmt::Debug for Artifact {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Artifact")
            .field("backend", &self.backend)
            .field("bytes", &format_args!("{} bytes", self.bytes.len()))
            .field("meta", &self.meta)
            .finish()
    }
}

/// A host-resident tensor: dtype + shape + raw little-endian bytes.
///
/// Bytes-backed (rather than typed) so a single representation carries f32,
/// i64 indices and quantized int8 alike; typed views are provided for the
/// common cases.
#[derive(Debug, Clone, PartialEq)]
pub struct HostTensor {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

impl HostTensor {
    /// Build an f32 tensor from a slice.
    pub fn from_f32(shape: Vec<usize>, v: &[f32]) -> Self {
        let mut data = vec![0u8; v.len() * 4];
        for (dst, x) in data.as_chunks_mut::<4>().0.iter_mut().zip(v) {
            *dst = x.to_le_bytes();
        }
        HostTensor {
            dtype: DType::F32,
            shape,
            data,
        }
    }

    /// Build an i64 tensor from a slice (detector index outputs).
    pub fn from_i64(shape: Vec<usize>, v: &[i64]) -> Self {
        let mut data = vec![0u8; v.len() * 8];
        for (dst, x) in data.as_chunks_mut::<8>().0.iter_mut().zip(v) {
            *dst = x.to_le_bytes();
        }
        HostTensor {
            dtype: DType::I64,
            shape,
            data,
        }
    }

    /// Build an f32 tensor, adopting `declared` when its element count matches.
    ///
    /// This is how a backend whose runner returns a shape-erased buffer restores
    /// the model's real output shape, so callers never have to branch on which
    /// backend ran.
    pub fn f32_shaped(v: &[f32], declared: Option<&[usize]>) -> Self {
        match declared {
            Some(s) if !s.is_empty() && s.iter().product::<usize>() == v.len() => {
                HostTensor::from_f32(s.to_vec(), v)
            }
            _ => HostTensor::from_f32(vec![v.len()], v),
        }
    }

    /// Number of elements implied by the shape.
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// Decode the buffer as f32. Errors if the dtype is not f32 or the byte
    /// length is not a multiple of 4.
    pub fn as_f32(&self) -> Result<Vec<f32>> {
        if self.dtype != DType::F32 {
            return Err(Error::Shape(format!("as_f32 called on {:?}", self.dtype)));
        }
        if !self.data.len().is_multiple_of(4) {
            return Err(Error::Shape("byte length not a multiple of 4".into()));
        }
        Ok(self
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }
}

/// A backend-owned handle to a tensor resident in accelerator memory.
///
/// The point of the variant is zero-copy residency across calls (no host
/// round-trip = no perf leak). No backend here implements it yet: each returns
/// host tensors. The trait has it from the start, so that what is written
/// against it does not come to assume that every tensor is on the host.
pub trait DeviceTensor: Send + Sync {
    fn shape(&self) -> &[usize];
    fn dtype(&self) -> DType;
    /// Download to host memory.
    fn to_host(&self) -> Result<HostTensor>;
}

/// A tensor living on the host, or on opaque device memory.
pub enum Tensor {
    Host(HostTensor),
    Device(Box<dyn DeviceTensor>),
}

impl Tensor {
    pub fn shape(&self) -> &[usize] {
        match self {
            Tensor::Host(h) => &h.shape,
            Tensor::Device(d) => d.shape(),
        }
    }
    pub fn dtype(&self) -> DType {
        match self {
            Tensor::Host(h) => h.dtype,
            Tensor::Device(d) => d.dtype(),
        }
    }
    /// Host view without copying when the tensor is already host-resident.
    /// Only a device tensor pays for a download.
    pub fn host(&self) -> Result<Cow<'_, HostTensor>> {
        match self {
            Tensor::Host(h) => Ok(Cow::Borrowed(h)),
            Tensor::Device(d) => Ok(Cow::Owned(d.to_host()?)),
        }
    }
    /// Owned host copy (clones a host tensor, downloads a device one).
    pub fn to_host(&self) -> Result<HostTensor> {
        match self {
            Tensor::Host(h) => Ok(h.clone()),
            Tensor::Device(d) => d.to_host(),
        }
    }
    /// Consume into a host tensor.
    pub fn into_host(self) -> Result<HostTensor> {
        match self {
            Tensor::Host(h) => Ok(h),
            Tensor::Device(d) => d.to_host(),
        }
    }
}

impl From<HostTensor> for Tensor {
    fn from(h: HostTensor) -> Self {
        Tensor::Host(h)
    }
}

/// Index and value of the largest element.
///
/// Errors rather than panics on an empty slice or NaN — a model emitting NaN
/// (a mis-quantized int8 graph, say) is a result to report, not a crash.
pub fn argmax(v: &[f32]) -> Result<(usize, f32)> {
    if v.is_empty() {
        return Err(Error::Numeric("empty output, no argmax".into()));
    }
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x.is_nan() {
            return Err(Error::Numeric(format!("output contains NaN at index {i}")));
        }
        if i == 0 || x > best_v {
            best_v = x;
            best = i;
        }
    }
    Ok((best, best_v))
}

/// A loaded, ready-to-run model. Cheap to call repeatedly; each call takes tensors and returns new
/// ones. A loop that runs a model once a frame binds it instead ([`Runtime::bind`]).
pub trait Session: Send + Sync {
    fn run(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>>;
}

/// A backend: turns an [`Artifact`] into a [`Session`], and honestly reports
/// what it can and cannot run.
pub trait Runtime: Send + Sync {
    fn kind(&self) -> BackendKind;
    fn capability(&self) -> &Capability;
    /// Honest gatekeeper: right backend kind *and* capabilities the artifact needs.
    fn can_run(&self, art: &Artifact) -> bool {
        art.backend == self.kind() && self.capability().admits(&art.meta).is_ok()
    }
    fn load(&self, art: &Artifact) -> Result<Box<dyn Session>>;
    /// Loads `art` bound to its buffers at the input shapes it declares, to compute on at most
    /// `threads` threads ([`BoundSession`]). A backend without one refuses.
    fn bind(&self, art: &Artifact, threads: &Threads) -> Result<Box<dyn BoundSession>> {
        let _ = (art, threads);
        Err(Error::Unsupported(format!(
            "{:?} has no bound session",
            self.kind()
        )))
    }
}

/// Description of the deployment target dispatch ranks backends against.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetProfile {
    pub accel: AccelClass,
    /// True for an MCU / seL4 / bare-metal build that can only pull a `no_std` backend.
    pub no_std: bool,
}

/// The dispatch brain: given an artifact and a target, pick the best admissible
/// backend. Capability negotiation with graceful degrade — never an assumption
/// that any registered backend will do.
#[derive(Default)]
pub struct Registry {
    backends: Vec<Box<dyn Runtime>>,
}

impl Registry {
    pub fn new() -> Self {
        Registry {
            backends: Vec::new(),
        }
    }

    pub fn register(&mut self, backend: Box<dyn Runtime>) -> &mut Self {
        self.backends.push(backend);
        self
    }

    pub fn len(&self) -> usize {
        self.backends.len()
    }

    pub fn is_empty(&self) -> bool {
        self.backends.is_empty()
    }

    /// Rank by `can_run(artifact)` and target fit; prefer an accelerator-class
    /// match; disqualify a non-`no_std` backend for a `no_std` target. Returns
    /// the highest-scoring admissible backend, or `None` if nothing admits.
    pub fn select(&self, art: &Artifact, target: &TargetProfile) -> Option<&dyn Runtime> {
        let mut best: Option<(&dyn Runtime, i32)> = None;
        for b in &self.backends {
            let rt = b.as_ref();
            if !rt.can_run(art) {
                continue;
            }
            let cap = rt.capability();
            if target.no_std && !cap.no_std {
                continue;
            }
            let mut score = 1;
            if cap.accel == target.accel {
                score += 10;
            }
            match best {
                Some((_, bs)) if bs >= score => {}
                _ => best = Some((rt, score)),
            }
        }
        best.map(|(rt, _)| rt)
    }

    /// Why each registered backend was refused, for diagnostics when
    /// [`Registry::select`] returns `None`. Dispatch that cannot explain itself
    /// is indistinguishable from dispatch that is broken.
    pub fn explain(&self, art: &Artifact, target: &TargetProfile) -> Vec<(BackendKind, String)> {
        self.backends
            .iter()
            .map(|b| {
                let rt = b.as_ref();
                let cap = rt.capability();
                let why = if rt.kind() != art.backend {
                    format!("wants a {:?} artifact, got {:?}", rt.kind(), art.backend)
                } else if let Err(e) = cap.admits(&art.meta) {
                    e
                } else if target.no_std && !cap.no_std {
                    "target is no_std, backend requires std".to_string()
                } else {
                    "admissible".to_string()
                };
                (rt.kind(), why)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    /// A trivial backend that echoes its inputs, for exercising the trait shape
    /// and the registry without pulling a real runtime.
    struct EchoRuntime {
        cap: Capability,
        kind: BackendKind,
    }
    struct EchoSession;

    impl Runtime for EchoRuntime {
        fn kind(&self) -> BackendKind {
            self.kind
        }
        fn capability(&self) -> &Capability {
            &self.cap
        }
        fn load(&self, _art: &Artifact) -> Result<Box<dyn Session>> {
            Ok(Box::new(EchoSession))
        }
    }
    impl Session for EchoSession {
        fn run(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
            inputs
                .iter()
                .map(|t| t.to_host().map(Tensor::Host))
                .collect()
        }
    }

    fn cap(accel: AccelClass, no_std: bool) -> Capability {
        Capability {
            accel,
            dtypes: DTypeSet::of(&[DType::F32]),
            dynamic_shapes: false,
            quantized: false,
            no_std,
            architectures: &[],
        }
    }

    fn art(backend: BackendKind) -> Artifact {
        Artifact {
            backend,
            bytes: Vec::new(),
            meta: ArtifactMeta::default(),
        }
    }

    #[test]
    fn threads_are_at_least_one_and_call_their_hook() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        assert!(Threads::new(0).is_err());
        assert_eq!(Threads::default().count(), 1);
        let seen = Arc::new(AtomicUsize::new(0));
        let hook = Arc::clone(&seen);
        let threads = Threads::new(3).unwrap().on_start(move |i| {
            hook.fetch_add(i + 1, Ordering::SeqCst);
        });
        assert_eq!(threads.count(), 3);
        for i in 0..3 {
            threads.started(i).unwrap();
        }
        assert_eq!(seen.load(Ordering::SeqCst), 6);
        // Without a hook a start is nothing.
        Threads::default().started(0).unwrap();
    }

    #[test]
    fn a_hook_that_panics_is_an_error_with_its_message() {
        let threads = Threads::new(2).unwrap().on_start(|i| {
            if i == 1 {
                panic!("no priority for thread {i}");
            }
        });
        threads.started(0).unwrap();
        let err = threads.started(1).expect_err("the panic is returned");
        assert!(
            matches!(&err, Error::Load(m) if m.contains("thread 1") && m.contains("no priority for thread 1")),
            "{err}"
        );
        // A panic with no message of a string's.
        let threads = Threads::default().on_start(|_| std::panic::panic_any(7u8));
        assert!(matches!(threads.started(0), Err(Error::Load(_))));
    }

    #[test]
    fn a_buffer_larger_than_an_allocation_is_refused() {
        let spec = |shape: &[usize]| TensorSpec::new(DType::F32, shape);
        assert_eq!(spec(&[1, 3, 4, 4]).checked_numel().unwrap(), 48);
        assert_eq!(spec(&[]).checked_numel().unwrap(), 1, "a scalar");
        let most = isize::MAX as usize;
        let bytes = |shape: &[usize]| TensorSpec::new(DType::U8, shape).checked_numel();
        // No values, and the other dimensions held all the same: a backend's strides multiply
        // those after the 0, its count those before it.
        assert_eq!(spec(&[2, 0, 3]).checked_numel().unwrap(), 0);
        assert_eq!(bytes(&[0, most]).unwrap(), 0);
        assert_eq!(bytes(&[most, 0]).unwrap(), 0);
        assert!(bytes(&[0, most, 2]).is_err());
        assert!(bytes(&[most, 2, 0]).is_err());
        assert!(spec(&[0, most / 4 + 1]).checked_numel().is_err());
        assert!(spec(&[usize::MAX, 2, 0]).checked_numel().is_err());
        // The count overflows.
        let err = spec(&[1, 3, usize::MAX / 2]).checked_numel().unwrap_err();
        assert!(
            matches!(&err, Error::Shape(m) if m.contains("isize::MAX")),
            "{err}"
        );
        // The count does not, its bytes do.
        assert!(matches!(
            spec(&[2, most / 8 + 1]).checked_numel(),
            Err(Error::Shape(_))
        ));
        // Exactly isize::MAX bytes is one allocation's most, a byte more is not.
        assert_eq!(
            TensorSpec::new(DType::U8, &[most]).checked_numel().unwrap(),
            most
        );
        assert!(
            TensorSpec::new(DType::U8, &[most + 1])
                .checked_numel()
                .is_err()
        );
        assert!(spec(&[most / 4 + 1]).checked_numel().is_err());
        assert_eq!(spec(&[most / 4]).checked_numel().unwrap(), most / 4);
    }

    #[test]
    fn a_backend_without_a_bound_session_refuses_one() {
        let rt = EchoRuntime {
            cap: cap(AccelClass::Cpu, true),
            kind: BackendKind::Tract,
        };
        let err = rt
            .bind(&art(BackendKind::Tract), &Threads::default())
            .err()
            .expect("the default refuses");
        assert!(matches!(err, Error::Unsupported(_)), "{err}");
    }

    #[test]
    fn host_tensor_f32_roundtrip() {
        let t = HostTensor::from_f32(vec![2, 2], &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(t.numel(), 4);
        assert_eq!(t.as_f32().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(t.data.len(), 16);
    }

    #[test]
    fn as_f32_rejects_wrong_dtype() {
        let t = HostTensor {
            dtype: DType::U8,
            shape: vec![3],
            data: vec![1, 2, 3],
        };
        assert!(matches!(t.as_f32(), Err(Error::Shape(_))));
    }

    #[test]
    fn registry_selects_by_backend_and_accel() {
        let mut reg = Registry::new();
        reg.register(Box::new(EchoRuntime {
            cap: cap(AccelClass::Cpu, true),
            kind: BackendKind::Tract,
        }));
        reg.register(Box::new(EchoRuntime {
            cap: cap(AccelClass::Cuda, false),
            kind: BackendKind::Iree,
        }));

        let sel = reg
            .select(
                &art(BackendKind::Tract),
                &TargetProfile {
                    accel: AccelClass::Cpu,
                    no_std: false,
                },
            )
            .expect("a backend should admit");
        assert_eq!(sel.kind(), BackendKind::Tract);

        assert!(
            reg.select(
                &art(BackendKind::Iree),
                &TargetProfile {
                    accel: AccelClass::Cpu,
                    no_std: true,
                },
            )
            .is_none()
        );

        assert!(
            reg.select(
                &art(BackendKind::EdgeTpu),
                &TargetProfile {
                    accel: AccelClass::VendorNpu,
                    no_std: false,
                },
            )
            .is_none()
        );
    }

    #[test]
    fn end_to_end_through_the_trait() {
        let rt = EchoRuntime {
            cap: cap(AccelClass::Cpu, true),
            kind: BackendKind::Tract,
        };
        let sess = rt.load(&art(BackendKind::Tract)).unwrap();
        let out = sess
            .run(&[HostTensor::from_f32(vec![3], &[1.0, 2.0, 3.0]).into()])
            .unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(
            out[0].to_host().unwrap().as_f32().unwrap(),
            vec![1.0, 2.0, 3.0]
        );
    }

    // --- capability negotiation now reads every advertised field ---

    #[test]
    fn capability_rejects_unsupported_dtype() {
        let c = cap(AccelClass::Cpu, false); // f32 only
        let meta = ArtifactMeta {
            inputs: vec![TensorSpec::new(DType::U8, &[1, 3, 224, 224])],
            ..Default::default()
        };
        let err = c.admits(&meta).unwrap_err();
        assert!(err.contains("U8"), "reason should name the dtype: {err}");
    }

    #[test]
    fn capability_rejects_quantized_and_dynamic() {
        let c = cap(AccelClass::Cpu, false);
        assert!(
            c.admits(&ArtifactMeta {
                quantized: true,
                ..Default::default()
            })
            .is_err()
        );
        assert!(
            c.admits(&ArtifactMeta {
                dynamic_shapes: true,
                ..Default::default()
            })
            .is_err()
        );
    }

    #[test]
    fn empty_meta_is_admitted_not_guessed() {
        // No declaration is not evidence of incompatibility.
        assert!(
            cap(AccelClass::Cpu, false)
                .admits(&ArtifactMeta::default())
                .is_ok()
        );
    }

    #[test]
    fn dispatch_refuses_artifact_needing_missing_capability() {
        let mut reg = Registry::new();
        reg.register(Box::new(EchoRuntime {
            cap: cap(AccelClass::Cpu, false), // not quantized-capable
            kind: BackendKind::Tract,
        }));
        let mut a = art(BackendKind::Tract);
        a.meta.quantized = true;
        let target = TargetProfile {
            accel: AccelClass::Cpu,
            no_std: false,
        };
        assert!(reg.select(&a, &target).is_none());
        let why = reg.explain(&a, &target);
        assert!(why[0].1.contains("quantized"), "explain: {:?}", why);
    }

    // --- output shape uniformity: the whole point of ArtifactMeta ---

    fn attributes() -> ModelSpec {
        let out = OutputSpec::class;
        ModelSpec {
            arch: "mobilenet_v3_small".to_string(),
            outputs: vec![
                out("time_of_day", &["daytime", "night", "dawn_dusk"]),
                out("weather", &["clear", "overcast", "rainy"]),
            ],
            undefined_when: vec![UndefinedWhen {
                output: "weather".to_string(),
                when: "time_of_day".to_string(),
                is: "night".to_string(),
            }],
        }
    }

    #[test]
    fn a_backend_that_builds_from_code_needs_a_model_it_has() {
        let mut c = cap(AccelClass::Cpu, false);
        c.architectures = &["mobilenet_v3_small"];
        let mut meta = ArtifactMeta::default();
        let why = c.admits(&meta).unwrap_err();
        assert!(why.contains("needs meta.model"), "{why}");

        meta.model = Some(ModelSpec {
            arch: "resnet18".to_string(),
            ..attributes()
        });
        let why = c.admits(&meta).unwrap_err();
        assert!(why.contains("\"resnet18\" is not compiled"), "{why}");

        meta.model = Some(attributes());
        assert!(c.admits(&meta).is_ok());
        // A backend that carries its own graph never reads the description.
        assert!(cap(AccelClass::Cpu, false).admits(&meta).is_ok());
    }

    #[test]
    fn a_head_of_values_is_as_wide_as_its_values_and_their_bins() {
        let gaze = |dim, names: &[&str], bins: Bins| {
            let q = Quantity {
                dim,
                units: "deg".into(),
                names: names.iter().map(|n| n.to_string()).collect(),
            };
            OutputSpec::values("gaze", OutputKind::BinnedRegression(q, bins))
        };
        let pose = OutputSpec::values(
            "pose",
            OutputKind::Regression(Quantity {
                dim: 3,
                ..Quantity::default()
            }),
        );
        let mut m = attributes();
        m.outputs
            .push(gaze(2, &["yaw", "pitch"], Bins::uniform(-180.0, 4.0, 90)));
        m.outputs.push(pose.clone());
        assert_eq!(m.widths(), [3, 3, 180, 3]);
        assert!(m.check().is_ok());
        assert_eq!(
            m.undefined(&[1, 0, 7, 7]).unwrap(),
            [false, true, false, false]
        );

        let refused = |o: OutputSpec, why: &str| {
            let err = o.check().unwrap_err().to_string();
            assert!(err.contains(why), "{err:?} does not say {why:?}");
        };
        refused(gaze(0, &[], Bins::uniform(0.0, 1.0, 2)), "dim is 0");
        refused(
            gaze(2, &["yaw"], Bins::uniform(0.0, 1.0, 2)),
            "1 names for 2 values",
        );
        refused(gaze(1, &[], Bins::uniform(0.0, 1.0, 1)), "1 bins");
        refused(
            OutputSpec {
                classes: vec!["a".into()],
                ..pose
            },
            "has no classes",
        );
        // A condition is on a class head.
        m.undefined_when[0].when = "pose".into();
        assert!(
            m.check()
                .unwrap_err()
                .to_string()
                .contains("not a class head")
        );
    }

    #[test]
    fn an_output_is_undefined_only_under_its_condition() {
        let m = attributes();
        assert_eq!(m.widths(), [3, 3]);
        assert_eq!(m.undefined(&[1, 2]).unwrap(), [false, true]); // night: weather undefined
        assert_eq!(m.undefined(&[0, 2]).unwrap(), [false, false]); // daytime
        assert!(m.undefined(&[1]).is_err(), "wrong number of outputs");

        let mut broken = attributes();
        broken.undefined_when[0].is = "midnight".to_string();
        assert!(
            broken.undefined(&[1, 2]).is_err(),
            "a class the output does not have"
        );
        broken.undefined_when[0].when = "season".to_string();
        assert!(
            broken.undefined(&[1, 2]).is_err(),
            "an output the model does not have"
        );
    }

    #[test]
    fn f32_shaped_adopts_declared_shape() {
        let flat: Vec<f32> = vec![0.0; 1000];
        let t = HostTensor::f32_shaped(&flat, Some(&[1, 1000]));
        assert_eq!(t.shape, vec![1, 1000]);
    }

    #[test]
    fn f32_shaped_falls_back_when_count_mismatches() {
        let flat: Vec<f32> = vec![0.0; 999];
        let t = HostTensor::f32_shaped(&flat, Some(&[1, 1000]));
        assert_eq!(
            t.shape,
            vec![999],
            "must not adopt a shape that does not fit"
        );
    }

    // --- argmax: report NaN, never panic ---

    #[test]
    fn argmax_finds_max() {
        assert_eq!(argmax(&[1.0, 9.0, 3.0]).unwrap(), (1, 9.0));
    }

    #[test]
    fn argmax_reports_nan_instead_of_panicking() {
        assert!(matches!(
            argmax(&[1.0, f32::NAN, 3.0]),
            Err(Error::Numeric(_))
        ));
    }

    #[test]
    fn argmax_reports_empty() {
        assert!(matches!(argmax(&[]), Err(Error::Numeric(_))));
    }

    #[test]
    fn tensor_host_borrows_without_copying() {
        let t: Tensor = HostTensor::from_f32(vec![2], &[1.0, 2.0]).into();
        assert!(matches!(t.host().unwrap(), Cow::Borrowed(_)));
    }
}
