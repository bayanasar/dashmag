//! `dash-tract` — pure-Rust CPU inference backend for Dashmag.
//!
//! Wraps [`tract`](https://github.com/sonos/tract) behind the `dash-core`
//! [`Runtime`] trait. This is the *portable floor*: no C dependencies, the
//! realistic runtime for MCU-class and microkernel targets, and a
//! zero-C-dependency fallback everywhere else.
//!
//! It is deliberately the "interpret-a-graph-file" extreme of the backend
//! design — paired against IREE's "run-a-compiled-artifact" extreme — so the
//! `dash-core` trait is forced honest before a third backend arrives.
//!
//! # A bound session
//!
//! [`Runtime::bind`] gives a [`TractBound`]: the graph optimised once at the input shapes the
//! artifact declares, one tract state kept from run to run, the inputs' buffers tract's own
//! tensors, written in place and handed to each run without a copy, and the outputs copied into
//! buffers made when it was bound. What the graph itself declares of an input holds against the
//! artifact: its type, its rank and every dimension it fixes must agree, a dimension it names must
//! have one value wherever the name comes, and only what it leaves open is the artifact's to give;
//! a scalar input is a buffer of one value. A buffer of more than `isize::MAX` bytes is refused,
//! named as the input or output it would be. A run tract panics in (an index past the end of a
//! table, which tract does not check) returns an error, as a failed run does.
//!
//! Threads: with one, every run computes on the calling thread and no thread is started. With
//! `n` more than one, the session starts a pool of `n` threads when it is bound (rayon's, each
//! running the caller's hook first; a hook that panics fails the bind), and gives it to tract as
//! its executor; the calling thread runs the graph and hands a matrix product or an elementwise
//! pass large enough for tract's thresholds to the pool, waiting while the pool computes it. tract
//! starts no thread of its own, and rayon's global pool is never used. Each thread of the pool
//! runs the graph alone once when the session is bound, so that tract's scratch space on it is
//! sized for every product then, not in a frame. The calling thread's is sized by the run `bind`
//! makes on it: a session run from a thread other than the one that bound it sizes that thread's
//! in its first frame there. These runs are on zeros: where zeros are not a valid input to the
//! graph (an index read from an input), they fail, the bind goes on, the session lets go of what
//! they left as after any failed frame, and [`BoundSession::warmed`] is `false`; the first frames
//! on each thread then grow what those runs would have grown.
//!
//! Allocations: tract allocates each operation's output tensor afresh in every run, and frees
//! the intermediate ones as the run goes; the session adds none of its own, as it sets each input
//! where tract keeps it and reads each output where tract leaves it, with no list of them. The
//! number is a constant of the graph and its shapes; `tests/allocations.rs` counts it.

use dash_core::{
    AccelClass, Artifact, BackendKind, BoundSession, Capability, DType, DTypeSet, Error,
    HostTensor, Result as DashResult, Runtime, Session, Tensor as DashTensor, TensorSpec, Threads,
};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Mutex, PoisonError};

use tract_onnx::prelude::*;
use tract_onnx::tract_core::model::TypedSimpleState;
use tract_onnx::tract_hir::infer::{Factoid, InferenceFact, InferenceModel};

/// A fully lowered, runnable tract plan.
type Plan = std::sync::Arc<TypedRunnableModel>;

/// The pure-Rust CPU backend.
pub struct TractRuntime {
    cap: Capability,
}

impl TractRuntime {
    pub fn new() -> Self {
        TractRuntime {
            cap: Capability {
                accel: AccelClass::Cpu,
                // f32 compute; i64 appears as detector index/label outputs.
                dtypes: DTypeSet::of(&[DType::F32, DType::I64]),
                // Phase 0 pins static shapes; dynamic-shape support is a later step.
                dynamic_shapes: false,
                quantized: false,
                // This host build links std. A genuine no_std embedded build of
                // tract is a separate cargo feature, not this default.
                no_std: false,
                architectures: &[],
            },
        }
    }
}

impl Default for TractRuntime {
    fn default() -> Self {
        Self::new()
    }
}

/// A loaded model, ready to run repeatedly.
pub struct TractSession {
    plan: Plan,
}

impl Runtime for TractRuntime {
    fn kind(&self) -> BackendKind {
        BackendKind::Tract
    }

    fn capability(&self) -> &Capability {
        &self.cap
    }

    fn load(&self, art: &Artifact) -> DashResult<Box<dyn Session>> {
        if art.backend != BackendKind::Tract {
            return Err(Error::Unsupported(format!(
                "dash-tract cannot run a {:?} artifact",
                art.backend
            )));
        }
        if let Err(why) = self.cap.admits(&art.meta) {
            return Err(Error::Unsupported(format!("dash-tract: {why}")));
        }
        let mut reader = std::io::Cursor::new(&art.bytes);
        let plan = tract_onnx::onnx()
            .model_for_read(&mut reader)
            .map_err(|e| Error::Load(e.to_string()))?
            .into_optimized()
            .map_err(|e| Error::Load(e.to_string()))?
            .into_runnable()
            .map_err(|e| Error::Load(e.to_string()))?;
        Ok(Box::new(TractSession { plan }))
    }

    fn bind(&self, art: &Artifact, threads: &Threads) -> DashResult<Box<dyn BoundSession>> {
        Ok(Box::new(TractBound::new(self, art, threads)?))
    }
}

/// A model bound to its buffers at the input shapes its artifact declares ([`BoundSession`]).
pub struct TractBound {
    state: TypedSimpleState,
    /// What a run computes on: the calling thread alone, or with the session's pool.
    executor: multithread::Executor,
    /// Shared with tract for the length of a run, and only this session's between runs.
    inputs: Vec<Arc<Tensor>>,
    outputs: Vec<Vec<f32>>,
    input_specs: Vec<TensorSpec>,
    output_specs: Vec<TensorSpec>,
    spawned: usize,
    /// Whether the runs on zeros at bind ran, on the calling thread and on each of the pool's.
    warmed: bool,
}

impl TractBound {
    fn new(runtime: &TractRuntime, art: &Artifact, threads: &Threads) -> DashResult<Self> {
        if art.backend != BackendKind::Tract {
            return Err(Error::Unsupported(format!(
                "dash-tract cannot run a {:?} artifact",
                art.backend
            )));
        }
        if let Err(why) = runtime.cap.admits(&art.meta) {
            return Err(Error::Unsupported(format!("dash-tract: {why}")));
        }
        let input_specs = art.meta.inputs.clone();
        if input_specs.is_empty() {
            return Err(Error::Shape(
                "dash-tract binds the input shapes an artifact declares, and this one declares \
                 none"
                    .into(),
            ));
        }
        for (i, spec) in input_specs.iter().enumerate() {
            if spec.dtype != DType::F32 {
                return Err(Error::Unsupported(format!(
                    "dash-tract binds f32 inputs; input {i} is {:?} {:?}",
                    spec.dtype, spec.shape
                )));
            }
            spec.checked_numel().map_err(|e| of("input", i, e))?;
        }
        let load = |e: TractError| Error::Load(e.to_string());
        let mut model = tract_onnx::onnx()
            .model_for_read(&mut std::io::Cursor::new(&art.bytes))
            .map_err(load)?;
        if model.inputs.len() != input_specs.len() {
            return Err(Error::Shape(format!(
                "the artifact declares {} inputs, the graph has {}",
                input_specs.len(),
                model.inputs.len()
            )));
        }
        agree(&model, &input_specs)?;
        for (i, spec) in input_specs.iter().enumerate() {
            model
                .set_input_fact(i, InferenceFact::dt_shape(f32::datum_type(), &spec.shape))
                .map_err(load)?;
        }
        let model = model.into_optimized().map_err(load)?;
        let mut output_specs = Vec::with_capacity(model.outputs.len());
        let mut outputs = Vec::with_capacity(model.outputs.len());
        for i in 0..model.outputs.len() {
            let fact = model.output_fact(i).map_err(load)?;
            let shape = fact
                .shape
                .as_concrete()
                .filter(|_| fact.datum_type == f32::datum_type());
            let Some(shape) = shape else {
                return Err(Error::Unsupported(format!(
                    "dash-tract binds f32 outputs of a known shape; output {i} is {fact:?}"
                )));
            };
            let spec = TensorSpec::new(DType::F32, shape);
            outputs.push(vec![
                0.0;
                spec.checked_numel().map_err(|e| of("output", i, e))?
            ]);
            output_specs.push(spec);
        }

        let (executor, spawned) = executor(threads)?;
        // No executor of the plan's own: each run names this one (`turn`), and the pool's threads
        // compute alone below.
        let plan = model.into_runnable().map_err(load)?;
        let mut warmed = true;
        if let multithread::Executor::MultiThread(pool) = &executor {
            // tract keeps a scratch space for matrix products on each thread that computes one,
            // grown to the largest product the thread has met. Which tiles a thread of the pool
            // takes in a run is rayon's to decide, so each one runs the graph alone once here, on
            // zeros, and meets every product before the first frame rather than in one of the
            // first. Where zeros are no valid input the run fails, and the bind goes on.
            let alone = |_: rayon::BroadcastContext<'_>| {
                let run = || -> TractResult<()> {
                    let inputs = input_specs
                        .iter()
                        .map(|s| Ok(Tensor::zero::<f32>(&s.shape)?.into_tvalue()))
                        .collect::<TractResult<TVec<_>>>()?;
                    TypedSimpleState::new(&plan)?.run(inputs).map(drop)
                };
                // The panic caught inside the scope, which then puts the thread's executor back.
                let ran = multithread::multithread_tract_scope(
                    multithread::Executor::SingleThread,
                    || catch_unwind(AssertUnwindSafe(run)),
                );
                matches!(ran, Ok(Ok(())))
            };
            warmed = pool.broadcast(alone).into_iter().all(|ran| ran);
        }
        let state = TypedSimpleState::new(&plan).map_err(load)?;
        let inputs = input_specs
            .iter()
            .map(|s| Tensor::zero::<f32>(&s.shape).map(Arc::new))
            .collect::<TractResult<_>>()
            .map_err(load)?;
        let mut bound = TractBound {
            state,
            executor,
            inputs,
            outputs,
            input_specs,
            output_specs,
            spawned,
            warmed,
        };
        // One run before the first frame, on zeros: what tract keeps from run to run (the calling
        // thread's scratch space for matrix products, the table of values) is made here, not in
        // the caller's first frame. If zeros are no valid input it fails, `run` lets go of what it
        // left as after any failed frame, and the session says it is not warmed. It has written
        // no output: tract's are copied out only once all of them are made.
        if bound.run().is_err() {
            bound.warmed = false;
        }
        Ok(bound)
    }
}

/// Holds what the graph declares of each input to what the artifact declares, before the
/// artifact's shapes are pinned on the graph: the graph's type, its rank and every dimension it
/// fixes must agree, and so must every dimension it names, wherever the name comes again, in the
/// same input or another, and every dimension it gives as an expression of names: equal to its
/// value where the names that stand alone elsewhere give it one, and else equal wherever the same
/// expression comes again. Only what it leaves open (a type or rank it does not give, a dimension
/// named once or unknown) is taken from the artifact. An empty shape binds only an input the graph
/// declares a scalar, as an artifact's empty shape may also mean that it declares none.
fn agree(model: &InferenceModel, specs: &[TensorSpec]) -> DashResult<()> {
    let load = |e: TractError| Error::Load(e.to_string());
    let mut named = SymbolValues::default();
    let mut expressions = Vec::new();
    for (i, spec) in specs.iter().enumerate() {
        let graph = model.input_fact(i).map_err(load)?;
        let refused = || {
            Error::Shape(format!(
                "input {i}: the artifact declares F32 {:?}, the graph {}",
                spec.shape,
                graph.format_dt_shape()
            ))
        };
        let dims: Vec<Option<TDim>> = graph.shape.dims().map(|d| d.concretize()).collect();
        let rank = if graph.shape.is_open() {
            !spec.shape.is_empty() && dims.len() <= spec.shape.len()
        } else {
            dims.len() == spec.shape.len()
        };
        let dtype = graph
            .datum_type
            .concretize()
            .is_none_or(|dt| dt == f32::datum_type());
        if !dtype || !rank {
            return Err(refused());
        }
        for (d, &want) in dims.into_iter().zip(&spec.shape) {
            // `checked_numel` has held every dimension to isize::MAX.
            let want = want as i64;
            match d {
                Some(TDim::Val(fixed)) if fixed != want => return Err(refused()),
                Some(TDim::Sym(name)) => match named.get(&name) {
                    Some(given) if given != want => {
                        return Err(Error::Shape(format!(
                            "input {i}: the graph names a dimension {name}, which the artifact \
                             gives as {given} and as {want}"
                        )));
                    }
                    Some(_) => {}
                    None => named.set(&name, want),
                },
                Some(TDim::Val(_)) | None => {}
                Some(expression) => expressions.push((i, expression, want)),
            }
        }
    }
    // An expression of names, once every name that stands alone has its value: its value where
    // that gives it one, and else the same wherever it comes again. (tract's own equality of
    // dimensions is algebraic, so `2*N` and `N+N` are one expression.)
    let mut open: Vec<(TDim, i64)> = Vec::new();
    for (i, expression, want) in expressions {
        let value = expression.eval(&named).simplify();
        match value.as_i64() {
            Some(value) if value != want => {
                return Err(Error::Shape(format!(
                    "input {i}: the graph declares a dimension {expression}, {value} where the \
                     artifact gives {want}"
                )));
            }
            Some(_) => {}
            None => match open.iter().find(|(seen, _)| *seen == value) {
                Some(&(_, given)) if given != want => {
                    return Err(Error::Shape(format!(
                        "input {i}: the graph declares a dimension {expression}, which the \
                         artifact gives as {given} and as {want}"
                    )));
                }
                Some(_) => {}
                None => open.push((value, want)),
            },
        }
    }
    Ok(())
}

/// What a panic says, if it says anything.
fn panicked(panic: &(dyn std::any::Any + Send)) -> String {
    panic
        .downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| panic.downcast_ref::<String>().cloned())
        .unwrap_or_default()
}

/// A buffer's size refused, as the `what` `i` of the session's.
fn of(what: &str, i: usize, e: Error) -> Error {
    match e {
        Error::Shape(m) => Error::Shape(format!("{what} {i}: {m}")),
        e => e,
    }
}

/// The executor `threads` asks for, and how many threads it started: the calling thread alone, or
/// a pool of rayon's whose every thread has run the caller's hook before this returns. A hook that
/// panicked on any thread fails it with the panic's message, and the pool is let go.
fn executor(threads: &Threads) -> DashResult<(multithread::Executor, usize)> {
    let n = threads.count();
    if n == 1 {
        return Ok((multithread::Executor::SingleThread, 0));
    }
    let hook = threads.clone();
    let failed = Arc::new(Mutex::new(None));
    let first = Arc::clone(&failed);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .thread_name(|i| format!("dash-tract-{i}"))
        .start_handler(move |i| {
            if let Err(e) = hook.started(i) {
                let mut first = first.lock().unwrap_or_else(PoisonError::into_inner);
                first.get_or_insert(e);
            }
        })
        .build()
        .map_err(|e| Error::Load(format!("dash-tract: a pool of {n} threads: {e}")))?;
    // A thread runs its start hook before any job, so once each has run one, all have.
    pool.broadcast(|_| ());
    if let Some(e) = failed.lock().unwrap_or_else(PoisonError::into_inner).take() {
        return Err(e);
    }
    Ok((multithread::Executor::MultiThread(Arc::new(pool)), n))
}

impl TractBound {
    /// One run, as `SimpleState::run` makes it, but with no list of the inputs or outputs to hand
    /// over: tract's list holds four inline and allocates beyond, so a graph of five inputs or
    /// outputs would allocate in every frame for it. Each input is set where tract keeps it, and
    /// each output read where tract left it.
    fn turn(&mut self) -> DashResult<()> {
        let run = |e: TractError| Error::Run(e.to_string());
        let state = &mut self.state;
        for (i, t) in self.inputs.iter().enumerate() {
            state
                .set_input(i, TValue::from_const(Arc::clone(t)))
                .map_err(run)?;
        }
        // What `SimpleState::run` does between setting the inputs and running: an operation that
        // starts from a tensor of its own (a cache) gives its symbols' values.
        for op in state.op_states.iter_mut().flatten() {
            if op.has_init_tensor_fact() {
                op.resolve_symbols(&mut state.turn_state).map_err(run)?;
            }
        }
        // A panic of tract's is caught inside the scope, which then puts the thread's executor
        // back.
        let ran = multithread::multithread_tract_scope(self.executor.clone(), || {
            catch_unwind(AssertUnwindSafe(|| state.exec()))
        });
        ran.map_err(|panic| {
            Error::Run(format!("dash-tract: tract panicked: {}", panicked(&*panic)))
        })?
        .map_err(run)?;
        for (i, out) in self.outputs.iter_mut().enumerate() {
            let value = state.output(i).map_err(run)?;
            let values = value.try_as_plain_ram().map_err(run)?;
            let values = values.as_slice::<f32>().map_err(run)?;
            if values.len() != out.len() {
                return Err(Error::Shape(format!(
                    "an output of {} values where {} were bound",
                    values.len(),
                    out.len()
                )));
            }
            out.copy_from_slice(values);
        }
        Ok(())
    }
}

impl BoundSession for TractBound {
    fn inputs(&self) -> &[TensorSpec] {
        &self.input_specs
    }

    fn outputs(&self) -> &[TensorSpec] {
        &self.output_specs
    }

    fn input(&mut self, i: usize) -> DashResult<&mut [f32]> {
        let n = self.inputs.len();
        let tensor = self
            .inputs
            .get_mut(i)
            .ok_or_else(|| Error::Shape(format!("input {i} of a session with {n}")))?;
        // tract holds the inputs during a run only: `run` makes it let go of them, failed or not.
        let tensor = Arc::get_mut(tensor)
            .ok_or_else(|| Error::Run(format!("dash-tract still holds input {i}")))?;
        tensor
            .to_plain_array_view_mut::<f32>()
            .map_err(|e| Error::Run(e.to_string()))?
            .into_slice()
            .ok_or_else(|| Error::Run(format!("input {i} is not contiguous")))
    }

    fn run(&mut self) -> DashResult<()> {
        let result = self.turn();
        // As `SimpleState::run` ends a run, and after a failed one too: tract lets go of an input
        // once the last operation that reads it has run, so a run that fails before then leaves
        // it held, and the next frame could not write it.
        self.state
            .reset_turn()
            .map_err(|e| Error::Run(e.to_string()))?;
        result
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

    fn warmed(&self) -> bool {
        self.warmed
    }
}

impl Session for TractSession {
    fn run(&self, inputs: &[DashTensor]) -> DashResult<Vec<DashTensor>> {
        let mut tvals: TVec<TValue> = tvec!();
        for t in inputs {
            // Borrow when already host-resident; only a device tensor downloads.
            let h = t.host()?;
            if h.dtype != DType::F32 {
                return Err(Error::Shape(format!(
                    "dash-tract expects f32 inputs, got {:?}",
                    h.dtype
                )));
            }
            let data = h.as_f32()?;
            let arr = tract_ndarray::ArrayD::from_shape_vec(tract_ndarray::IxDyn(&h.shape), data)
                .map_err(|e| Error::Shape(e.to_string()))?;
            let tt: Tensor = arr.into();
            tvals.push(tt.into());
        }

        let result = self
            .plan
            .run(tvals)
            .map_err(|e| Error::Run(e.to_string()))?;

        let mut outs = Vec::with_capacity(result.len());
        for r in result {
            // tract keeps real output shape; carry it through unchanged so every
            // backend agrees on the shape a caller sees.
            match r.datum_type() {
                DatumType::F32 => {
                    let view = r
                        .to_plain_array_view::<f32>()
                        .map_err(|e| Error::Run(e.to_string()))?;
                    let shape = view.shape().to_vec();
                    let data: Vec<f32> = view.iter().copied().collect();
                    outs.push(DashTensor::Host(HostTensor::from_f32(shape, &data)));
                }
                DatumType::I64 => {
                    let view = r
                        .to_plain_array_view::<i64>()
                        .map_err(|e| Error::Run(e.to_string()))?;
                    let shape = view.shape().to_vec();
                    let data: Vec<i64> = view.iter().copied().collect();
                    outs.push(DashTensor::Host(HostTensor::from_i64(shape, &data)));
                }
                dt => {
                    return Err(Error::Shape(format!(
                        "dash-tract: unsupported output dtype {dt:?} (f32 and i64 are supported)"
                    )));
                }
            }
        }
        Ok(outs)
    }
}
