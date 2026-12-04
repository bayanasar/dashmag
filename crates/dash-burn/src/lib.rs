//! `dash-burn` — the [`Runtime`] for models that are code.
//!
//! Every other backend is handed a graph (an ONNX file, a compiled module, a vendor engine) and
//! runs it. This one is handed weights: the artifact's [`dash_core::ArtifactMeta::model`] names an
//! architecture compiled into this binary (`dash-models`), the runtime builds it from the
//! safetensors, and runs it — the same type a trainer steps, over dash-mag's tensor. A model it
//! does not have is refused through [`Capability::admits`], so [`dash_core::Registry::explain`] can
//! say why.
//!
//! The device is dash-mag's, chosen at compile time, one a build: Flex (Burn's pure-Rust CPU
//! backend, and the only device a static musl binary can carry) by default; with `cuda` or `rocm`
//! that card, through Burn, loading its vendor's libraries at run time; on macOS, MLX. A runtime
//! advertises the accelerator class of the device its features name, so the registry chooses
//! between it and the other backends as it chooses among backends. A machine's second card is a
//! second process, which chooses it by its index ([`BurnRuntime::on_device`]).
//!
//! On CUDA devices of compute capability 8.0 and later, Burn 0.22 runs f32 matmuls and
//! convolutions in TF32 and has no setting to stop it. This workspace builds a patched cubecl-cuda
//! (`patches/cubecl-cuda`) in which `CUBECL_CUDA_TF32=0` keeps them in IEEE f32; a CUDA result
//! compared to another backend's is taken with it set. The patch is a `[patch]` of this workspace
//! and reaches only builds of this repository: a crate that depends on `dash-burn` gets the
//! published cubecl-cuda, where the variable does nothing, unless it patches it the same way.
//!
//! Outputs come back as host tensors.
//!
//! # Threads
//!
//! A model's tensors stay on the thread that made them (dash-mag's rule, for MLX's sake), so a
//! model runs on a thread of its own and is handed its frames. A [`Session`] runs it on a plain
//! thread, and on Flex its operations spread over rayon's global pool, one thread per CPU.
//!
//! A bound session ([`Runtime::bind`], [`BurnBound`]) keeps to the caller's [`Threads`]: it starts
//! a pool of rayon's of `n` threads when it is bound, each running the caller's hook first (a hook
//! that panics fails the bind), and builds and runs the model on one of them, so that Flex's
//! operations split over that pool and no other, `n` threads computing at most. The calling thread
//! hands each frame over and waits for it. The device's own threads are not the pool's: CubeCL's
//! on `cuda` and `rocm`, MLX's on macOS. An input of more than `isize::MAX` bytes is refused.
//!
//! Allocations: Flex makes every operation's output afresh, so a frame of a bound session
//! allocates what the model's forward pass does on Flex, the same every frame; the hand-over adds
//! nothing. `tests/allocations.rs` counts it.

use std::mem;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread;

use dash_core::{
    AccelClass, Artifact, BackendKind, BoundSession, Capability, DType, DTypeSet, Error,
    HostTensor, ModelSpec, Result as DashResult, Runtime, Session, Tensor as DashTensor,
    TensorSpec, Threads,
};
use dash_models::Model;

/// The accelerator class of the device this build's features give dash-mag.
fn accel() -> AccelClass {
    if cfg!(target_os = "macos") {
        AccelClass::Metal
    } else if cfg!(feature = "cuda") {
        AccelClass::Cuda
    } else if cfg!(feature = "rocm") {
        AccelClass::Rocm
    } else {
        AccelClass::Cpu
    }
}

/// The device dash-mag is built for, behind the `dash-core` trait.
pub struct BurnRuntime {
    cap: Capability,
}

impl Default for BurnRuntime {
    fn default() -> Self {
        Self::new()
    }
}

impl BurnRuntime {
    /// The build's device: its first, or the one [`Self::on_device`] chose.
    pub fn new() -> Self {
        BurnRuntime {
            cap: Capability {
                accel: accel(),
                dtypes: DTypeSet::of(&[DType::F32]),
                // The model is built for no particular input size; any batch and any spatial
                // size the architecture accepts will run.
                dynamic_shapes: true,
                quantized: false,
                no_std: false,
                architectures: dash_models::ARCHITECTURES,
            },
        }
    }

    /// The build's device `index`, among the cards the process sees, chosen for the whole process
    /// before its first tensor (`dash_mag::use_device`). Flex and MLX have one device, 0.
    pub fn on_device(index: usize) -> DashResult<Self> {
        dash_mag::use_device(index).map_err(|e| Error::Unsupported(e.to_string()))?;
        Ok(Self::new())
    }
}

impl Runtime for BurnRuntime {
    fn kind(&self) -> BackendKind {
        BackendKind::Burn
    }

    fn capability(&self) -> &Capability {
        &self.cap
    }

    fn load(&self, art: &Artifact) -> DashResult<Box<dyn Session>> {
        if art.backend != BackendKind::Burn {
            return Err(Error::Unsupported(format!(
                "dash-burn cannot run a {:?} artifact",
                art.backend
            )));
        }
        if let Err(why) = self.cap.admits(&art.meta) {
            return Err(Error::Unsupported(format!("dash-burn: {why}")));
        }
        // `admits` has already refused an artifact without a model description.
        let spec = art.meta.model.clone().expect("admitted without meta.model");
        let bytes = art.bytes.clone();
        // dash-mag's tensors are not `Send` on every side (MLX's arrays are not), and a session is
        // shared between threads: the model lives on a thread of its own, which builds it and runs
        // every call, and the session holds the channel to it.
        let (requests, inbox) = mpsc::channel::<Request>();
        let (replies, outbox) = mpsc::channel::<Reply>();
        thread::Builder::new()
            .name("dash-burn".into())
            .spawn(move || {
                let model = match Model::from_safetensors(&spec, &bytes) {
                    Ok(m) => m,
                    Err(e) => {
                        let _ = replies.send(Err(Error::Load(e.to_string())));
                        return;
                    }
                };
                drop(bytes);
                if replies.send(Ok(Vec::new())).is_err() {
                    return;
                }
                for (input, shape) in inbox {
                    if replies.send(forward(&model, &input, &shape)).is_err() {
                        return;
                    }
                }
            })
            .map_err(|e| Error::Load(e.to_string()))?;
        outbox
            .recv()
            .map_err(|_| Error::Load("dash-burn: the model's thread stopped".into()))??;
        Ok(Box::new(BurnSession {
            channel: Mutex::new((requests, outbox)),
        }))
    }

    fn bind(&self, art: &Artifact, threads: &Threads) -> DashResult<Box<dyn BoundSession>> {
        Ok(Box::new(BurnBound::new(self, art, threads)?))
    }
}

/// An input's values and its NCHW shape.
type Request = (Vec<f32>, Vec<usize>);
/// One `(shape, values)` per output.
type Reply = DashResult<Vec<(Vec<usize>, Vec<f32>)>>;

fn forward(model: &Model, input: &[f32], shape: &[usize]) -> Reply {
    let run = |e: dash_mag::Error| Error::Run(e.to_string());
    let x = dash_mag::Tensor::from_f32(input, shape).map_err(run)?;
    model
        .forward(&x)
        .map_err(run)?
        .into_iter()
        .map(|y| Ok((y.shape(), y.to_f32().map_err(run)?)))
        .collect()
}

struct BurnSession {
    channel: Mutex<(Sender<Request>, Receiver<Reply>)>,
}

impl Session for BurnSession {
    fn run(&self, inputs: &[DashTensor]) -> DashResult<Vec<DashTensor>> {
        let [input] = inputs else {
            return Err(Error::Shape(format!(
                "dash-burn models take one input, got {}",
                inputs.len()
            )));
        };
        let h = input.host()?;
        if h.shape.len() != 4 {
            return Err(Error::Shape(format!(
                "dash-burn expects an NCHW input, got shape {:?}",
                h.shape
            )));
        }
        let stopped = || Error::Run("dash-burn: the model's thread stopped".into());
        let channel = self.channel.lock().map_err(|_| stopped())?;
        channel
            .0
            .send((h.as_f32()?, h.shape.clone()))
            .map_err(|_| stopped())?;
        let outputs = channel.1.recv().map_err(|_| stopped())??;
        Ok(outputs
            .into_iter()
            .map(|(shape, v)| DashTensor::Host(HostTensor::from_f32(shape, &v)))
            .collect())
    }
}

/// A model bound to its buffers at the input shape its artifact declares ([`BoundSession`]), built
/// and run on one thread of a pool of the caller's size.
///
/// The bind runs the model once on zeros, as tract's does, and learns its outputs' shapes from that
/// run, so a run that fails there fails the bind. A model `dash-models` builds computes the same
/// operations on every input of its shape (no index read from an input, no branch on a value), so
/// zeros are a valid input wherever any input is, and the run fails only where every frame would.
pub struct BurnBound {
    exchange: Arc<Exchange>,
    /// The buffers: this side's between frames, the model's thread's during one.
    input: Vec<f32>,
    outputs: Vec<Vec<f32>>,
    input_specs: Vec<TensorSpec>,
    output_specs: Vec<TensorSpec>,
    spawned: usize,
    /// Dropped after the model's thread has stopped.
    _pool: rayon::ThreadPool,
}

/// Where the exchange of a frame between the caller and the model's thread is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Turn {
    /// The model is being built, and runs once.
    Building,
    /// The caller has the buffers.
    Idle,
    /// The model's thread has a frame to run.
    Run,
    /// The frame has run; the buffers are back.
    Done,
    /// The session is dropped: the model's thread is to stop.
    Stop,
    /// The model's thread has stopped.
    Gone,
}

struct Slot {
    turn: Turn,
    input: Vec<f32>,
    outputs: Vec<Vec<f32>>,
    /// The outputs' shapes, from the run the model's thread makes once it is built.
    shapes: Vec<Vec<usize>>,
    result: DashResult<()>,
}

/// The one place the caller and the model's thread meet: buffers move through it by swapping, so
/// handing a frame over allocates nothing.
struct Exchange {
    slot: Mutex<Slot>,
    /// Rung by the caller: a frame to run, or stop.
    to_model: Condvar,
    /// Rung by the model's thread: the model is built, a frame has run, or it has stopped.
    to_caller: Condvar,
}

impl Exchange {
    /// The slot, which every unlock leaves consistent: a panic of the model's is caught outside
    /// the lock.
    fn lock(&self) -> MutexGuard<'_, Slot> {
        self.slot.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn wait<'a>(
        &self,
        bell: &Condvar,
        slot: MutexGuard<'a, Slot>,
        busy: impl FnMut(&mut Slot) -> bool,
    ) -> MutexGuard<'a, Slot> {
        bell.wait_while(slot, busy)
            .unwrap_or_else(PoisonError::into_inner)
    }
}

fn stopped() -> Error {
    Error::Run("dash-burn: the model's thread stopped".into())
}

impl BurnBound {
    fn new(runtime: &BurnRuntime, art: &Artifact, threads: &Threads) -> DashResult<Self> {
        if art.backend != BackendKind::Burn {
            return Err(Error::Unsupported(format!(
                "dash-burn cannot run a {:?} artifact",
                art.backend
            )));
        }
        if let Err(why) = runtime.cap.admits(&art.meta) {
            return Err(Error::Unsupported(format!("dash-burn: {why}")));
        }
        let [input] = art.meta.inputs.as_slice() else {
            return Err(Error::Shape(format!(
                "dash-burn binds one input of the shape an artifact declares; this one declares {}",
                art.meta.inputs.len()
            )));
        };
        if input.dtype != DType::F32 || input.shape.len() != 4 {
            return Err(Error::Unsupported(format!(
                "dash-burn binds an f32 NCHW input; the artifact declares {:?} {:?}",
                input.dtype, input.shape
            )));
        }
        let numel = input.checked_numel()?;
        // `admits` has already refused an artifact without a model description.
        let spec = art.meta.model.clone().expect("admitted without meta.model");

        let n = threads.count();
        let hook = threads.clone();
        let failed = Arc::new(Mutex::new(None));
        let first = Arc::clone(&failed);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .thread_name(|i| format!("dash-burn-{i}"))
            .start_handler(move |i| {
                if let Err(e) = hook.started(i) {
                    let mut first = first.lock().unwrap_or_else(PoisonError::into_inner);
                    first.get_or_insert(e);
                }
            })
            .build()
            .map_err(|e| Error::Load(format!("dash-burn: a pool of {n} threads: {e}")))?;
        // A thread runs its start hook before any job, so once each has run one, all have, and
        // before the model's thread takes one of them for good.
        pool.broadcast(|_| ());
        if let Some(e) = failed.lock().unwrap_or_else(PoisonError::into_inner).take() {
            // The pool is let go with no model on it.
            return Err(e);
        }

        let exchange = Arc::new(Exchange {
            slot: Mutex::new(Slot {
                turn: Turn::Building,
                input: vec![0.0; numel],
                outputs: Vec::new(),
                shapes: Vec::new(),
                result: Ok(()),
            }),
            to_model: Condvar::new(),
            to_caller: Condvar::new(),
        });
        let theirs = Arc::clone(&exchange);
        let (bytes, shape) = (art.bytes.clone(), input.shape.clone());
        pool.spawn(move || model_thread(&theirs, &spec, bytes, &shape));

        let mut slot = exchange.wait(&exchange.to_caller, exchange.lock(), |s| {
            s.turn == Turn::Building
        });
        if slot.turn == Turn::Gone {
            return Err(mem::replace(&mut slot.result, Ok(()))
                .err()
                .unwrap_or_else(stopped));
        }
        slot.turn = Turn::Idle;
        let input_buffer = mem::take(&mut slot.input);
        let outputs = mem::take(&mut slot.outputs);
        let output_specs = slot
            .shapes
            .iter()
            .map(|s| TensorSpec::new(DType::F32, s))
            .collect();
        drop(slot);
        Ok(BurnBound {
            exchange,
            input: input_buffer,
            outputs,
            input_specs: vec![input.clone()],
            output_specs,
            spawned: n,
            _pool: pool,
        })
    }
}

/// The model's thread, a thread of the session's pool for the session's life: builds the model,
/// runs it once to learn its outputs' shapes, then runs each frame it is handed until it is told
/// to stop. Every panic stops here, as rayon would abort on one leaving a job.
fn model_thread(exchange: &Exchange, spec: &ModelSpec, bytes: Vec<u8>, shape: &[usize]) {
    let run = AssertUnwindSafe(|| serve(exchange, spec, bytes, shape));
    let result = catch_unwind(run).unwrap_or_else(|panic| Err(panicked(&*panic)));
    let mut slot = exchange.lock();
    if let Err(e) = result {
        slot.result = Err(e);
    }
    slot.turn = Turn::Gone;
    exchange.to_caller.notify_all();
}

fn panicked(panic: &(dyn std::any::Any + Send)) -> Error {
    let what = panic
        .downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| panic.downcast_ref::<String>().cloned())
        .unwrap_or_default();
    Error::Run(format!("dash-burn: the model panicked: {what}"))
}

fn serve(exchange: &Exchange, spec: &ModelSpec, bytes: Vec<u8>, shape: &[usize]) -> DashResult<()> {
    let model = Model::from_safetensors(spec, &bytes).map_err(|e| Error::Load(e.to_string()))?;
    drop(bytes);
    let mut input = mem::take(&mut exchange.lock().input);
    // Once, on zeros, to learn the outputs' shapes and make their buffers.
    let (shapes, mut outputs): (_, Vec<_>) = forward(&model, &input, shape)?.into_iter().unzip();
    let mut slot = exchange.lock();
    slot.input = mem::take(&mut input);
    slot.outputs = mem::take(&mut outputs);
    slot.shapes = shapes;
    slot.turn = Turn::Idle;
    exchange.to_caller.notify_all();
    loop {
        slot = exchange.wait(&exchange.to_model, slot, |s| {
            !matches!(s.turn, Turn::Run | Turn::Stop)
        });
        if slot.turn == Turn::Stop {
            return Ok(());
        }
        input = mem::take(&mut slot.input);
        outputs = mem::take(&mut slot.outputs);
        drop(slot);
        let result = catch_unwind(AssertUnwindSafe(|| {
            forward_into(&model, &input, shape, &mut outputs)
        }))
        .unwrap_or_else(|panic| Err(panicked(&*panic)));
        slot = exchange.lock();
        slot.input = mem::take(&mut input);
        slot.outputs = mem::take(&mut outputs);
        slot.result = result;
        slot.turn = Turn::Done;
        exchange.to_caller.notify_all();
    }
}

/// One frame: the input uploaded, the forward pass, each output read back into its buffer.
fn forward_into(
    model: &Model,
    input: &[f32],
    shape: &[usize],
    outputs: &mut [Vec<f32>],
) -> DashResult<()> {
    let run = |e: dash_mag::Error| Error::Run(e.to_string());
    let x = dash_mag::Tensor::from_f32(input, shape).map_err(run)?;
    let ys = model.forward(&x).map_err(run)?;
    if ys.len() != outputs.len() {
        return Err(Error::Shape(format!(
            "{} outputs where {} were bound",
            ys.len(),
            outputs.len()
        )));
    }
    for (y, out) in ys.iter().zip(outputs) {
        let values = y.to_f32().map_err(run)?;
        if values.len() != out.len() {
            return Err(Error::Shape(format!(
                "an output of {} values where {} were bound",
                values.len(),
                out.len()
            )));
        }
        out.copy_from_slice(&values);
    }
    Ok(())
}

impl BoundSession for BurnBound {
    fn inputs(&self) -> &[TensorSpec] {
        &self.input_specs
    }

    fn outputs(&self) -> &[TensorSpec] {
        &self.output_specs
    }

    fn input(&mut self, i: usize) -> DashResult<&mut [f32]> {
        match i {
            0 => Ok(&mut self.input),
            _ => Err(Error::Shape(format!("input {i} of a session with 1"))),
        }
    }

    fn run(&mut self) -> DashResult<()> {
        let exchange = &self.exchange;
        let mut slot = exchange.lock();
        if slot.turn != Turn::Idle {
            return Err(stopped());
        }
        mem::swap(&mut slot.input, &mut self.input);
        mem::swap(&mut slot.outputs, &mut self.outputs);
        slot.turn = Turn::Run;
        exchange.to_model.notify_one();
        slot = exchange.wait(&exchange.to_caller, slot, |s| s.turn == Turn::Run);
        if slot.turn == Turn::Gone {
            // The buffers went with the thread.
            return Err(mem::replace(&mut slot.result, Ok(()))
                .err()
                .unwrap_or_else(stopped));
        }
        mem::swap(&mut slot.input, &mut self.input);
        mem::swap(&mut slot.outputs, &mut self.outputs);
        slot.turn = Turn::Idle;
        mem::replace(&mut slot.result, Ok(()))
    }

    fn output(&self, i: usize) -> DashResult<&[f32]> {
        self.outputs.get(i).map(Vec::as_slice).ok_or_else(|| {
            Error::Shape(format!(
                "output {i} of a session with {}",
                self.outputs.len()
            ))
        })
    }

    fn spawned(&self) -> usize {
        self.spawned
    }

    /// Always: a bind whose run on zeros fails fails too (see [`BurnBound`]).
    fn warmed(&self) -> bool {
        true
    }
}

impl Drop for BurnBound {
    /// Stops the model's thread and waits for it, so that the model is gone with the session.
    fn drop(&mut self) {
        let exchange = &self.exchange;
        let mut slot = exchange.lock();
        if slot.turn == Turn::Gone {
            return;
        }
        slot.turn = Turn::Stop;
        exchange.to_model.notify_all();
        drop(exchange.wait(&exchange.to_caller, slot, |s| s.turn != Turn::Gone));
    }
}
