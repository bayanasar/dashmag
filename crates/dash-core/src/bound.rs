//! A model bound to its buffers, for a loop that runs it once a frame.
//!
//! [`Session::run`](crate::Session::run) takes tensors and returns new ones: each call builds its
//! inputs, the backend's own values and the outputs afresh. A [`BoundSession`] is loaded once with
//! its input shapes fixed, and holds one buffer per input and per output for its whole life; a
//! frame writes the inputs' buffers, runs, and reads the outputs' buffers, and nothing is set up
//! again between frames. What a backend still allocates inside a run is its own, and its crate says
//! how much.
//!
//! The threads a run computes on are the caller's to bound ([`Threads`]): how many at most, and
//! what each thread a session starts runs first, where the caller sets its priority or affinity.
//! A session starts its threads when it is bound and none afterwards.

use std::fmt;
use std::num::NonZeroUsize;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use crate::{Error, Result, TensorSpec};

/// How many threads a [`BoundSession`] computes on at most, and what each thread it starts runs
/// first.
///
/// `count` bounds the threads computing one run at the same time, the calling thread included when
/// it computes. A session starts all its threads when it is bound and none in a run; each one calls
/// the hook given to [`Threads::on_start`] with its index before it does anything else, so that
/// the caller sets that thread's priority or affinity there, and a bind returns only after every
/// one has. A hook that panics fails the bind with the panic's message. Whether the thread that
/// calls [`BoundSession::run`] computes or waits for the session's own threads is the backend's,
/// and [`BoundSession::spawned`] says how many threads it started. Threads a backend's library
/// starts beyond its reach (a GPU runtime's own) are not covered; each backend's crate names them.
///
/// The default is one thread and no hook.
#[derive(Clone)]
pub struct Threads {
    count: NonZeroUsize,
    on_start: Option<Arc<dyn Fn(usize) + Send + Sync>>,
}

impl Threads {
    /// At most `count` threads; 0 is refused.
    pub fn new(count: usize) -> Result<Self> {
        let count = NonZeroUsize::new(count)
            .ok_or_else(|| Error::Unsupported("a session needs at least one thread".into()))?;
        Ok(Threads {
            count,
            on_start: None,
        })
    }

    /// `hook(index)` runs on each thread the session starts, first, with the thread's index among
    /// them, from 0. If it panics on any of them, the bind fails with the panic's message and the
    /// threads are let go.
    pub fn on_start(mut self, hook: impl Fn(usize) + Send + Sync + 'static) -> Self {
        self.on_start = Some(Arc::new(hook));
        self
    }

    /// The most threads that compute at the same time.
    pub fn count(&self) -> usize {
        self.count.get()
    }

    /// For a backend: what a thread it starts calls first, with its index. A panic in the hook is
    /// caught here and returned, with its message, for the backend to fail the bind with: one
    /// left to unwind out of a pool's start handler would abort the process.
    pub fn started(&self, index: usize) -> Result<()> {
        let Some(hook) = &self.on_start else {
            return Ok(());
        };
        catch_unwind(AssertUnwindSafe(|| hook(index))).map_err(|panic| {
            let what = panic
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| panic.downcast_ref::<String>().cloned())
                .unwrap_or_default();
            Error::Load(format!("the start hook panicked on thread {index}: {what}"))
        })
    }
}

impl Default for Threads {
    fn default() -> Self {
        Threads {
            count: NonZeroUsize::MIN,
            on_start: None,
        }
    }
}

impl fmt::Debug for Threads {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Threads")
            .field("count", &self.count)
            .field("on_start", &self.on_start.is_some())
            .finish()
    }
}

/// A loaded model with one f32 buffer per input and per output, bound for its whole life: write
/// the inputs, [`run`](Self::run), read the outputs.
///
/// The input shapes are those the artifact declares ([`crate::ArtifactMeta::inputs`]), fixed when
/// the session is bound; [`outputs`](Self::outputs) gives the shapes they make. A buffer holds its
/// tensor's values in row-major order. An input keeps what was written to it until it is written
/// again, and an output holds what the last run left there. A run that fails returns its error and
/// leaves the session ready for the next frame.
///
/// A backend may run the model when it binds it, on inputs of zeros, so that what it keeps from
/// run to run on each thread it computes on is made then and not in the caller's first frames.
/// Where zeros are not a valid input to the model (an index read from an input, say), that run
/// fails, the bind does not, and [`warmed`](Self::warmed) says so: the first frames on each thread
/// then make what that run would have made.
///
/// One caller at a time, through `&mut self`; a session may be moved to the thread that runs it.
pub trait BoundSession: Send {
    /// The inputs, in order, as bound.
    fn inputs(&self) -> &[TensorSpec];

    /// The outputs, in order, at the shapes the bound inputs give them.
    fn outputs(&self) -> &[TensorSpec];

    /// Input `i`'s buffer, `inputs()[i].numel()` values, for the next run to read.
    fn input(&mut self, i: usize) -> Result<&mut [f32]>;

    /// Runs the model on the inputs' buffers into the outputs' buffers.
    fn run(&mut self) -> Result<()>;

    /// Output `i`'s buffer, `outputs()[i].numel()` values, as the last run left it.
    fn output(&self, i: usize) -> Result<&[f32]>;

    /// How many threads the session started when it was bound: 0 when every run computes on the
    /// calling thread.
    fn spawned(&self) -> usize;

    /// Whether the run the backend made when it bound the session, on zeros, ran on every thread
    /// it computes on. `false` when zeros are not a valid input: the first frames then allocate
    /// what that run would have, on each thread, and a caller that minds runs a frame of its own
    /// data before the first that counts.
    fn warmed(&self) -> bool;
}
