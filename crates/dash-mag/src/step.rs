//! A step run again and again over the same shapes, a decoding step above all: run as it is
//! written, or recorded once as a graph of the device's launches and replayed.
//!
//! A decoding step launches a kernel for every operation, about a thousand for a small hybrid
//! model, and each launch costs the host tens of microseconds of dispatch through Burn and CubeCL.
//! On a host with few cores that sets the step's time, not the device: a replayed graph is one
//! dispatch for all of them. [`StepOptions::replay`] is the switch, off by default, since a fast
//! host gains little from it and a replay has rules the step must keep (below). An application
//! that decodes on a host which cannot keep up with the device sets it, from its own
//! configuration.
//!
//! [`Stepper::step`] takes the step's state, the tensors one step reads and the next one reads
//! again, and a function `f` from that state to the next one, tensor for tensor of the same shapes
//! and dtypes. Without replay it is `f(state)`, the same call as without a [`Stepper`]. With
//! replay, on CUDA and ROCm, the first step of a set of shapes and dtypes runs `f` to warm the
//! device up, records it, and replays it; every later step of those shapes replays it, and `f` is
//! not called. A new set of shapes (another number of rows, a grown cache) records again. Flex
//! and MLX record nothing, and run `f` every step with or without replay.
//!
//! What replay asks of `f`, each the cost of skipping it:
//!
//! - **A function of its tensors.** A host value `f` reads (a position, a length, a sampling
//!   offset) is recorded as it was at the first step, and every replay uses it again. Put such
//!   values in the state as tensors, or keep the operations that take them out of `f`: on-device
//!   sampling, whose offset advances every step, runs after [`Stepper::step`], on the logits it
//!   returns.
//! - **The same tensors besides the state.** The weights `f` reads are recorded by their buffers:
//!   after changing one, call [`Stepper::reset`], or the replays keep reading the old values.
//! - **No reads to the host inside `f`**: a recording cannot wait for one, and refuses it.
//! - **Nothing else on the device while a step records**, the first step of each set of shapes:
//!   CubeCL records in CUDA's global capture mode, in which a read or a wait on the device from
//!   another thread fails, and the recording with it.
//!
//! The state a replay returns lives in the recording's own buffers, which the next replay writes
//! over. Hand it back to the next step, read from it, or copy what is kept: a tensor of it still
//! held elsewhere when the next step comes makes that step refuse, rather than change it under
//! its holder.

use crate::arm::{Arm, Selected};
use crate::{DType, Result, Tensor, refuse};

/// How [`Stepper::step`] runs a step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepOptions {
    /// Record the step once per set of shapes and replay it after, on CUDA and ROCm. `false`, the
    /// default: every step calls `f`.
    pub replay: bool,
}

impl StepOptions {
    /// The options with replay on or off.
    pub fn with_replay(self, replay: bool) -> Self {
        Self { replay }
    }
}

/// The runs that warm the device up before a recording. Burn's own capture runs three: with
/// fusion, the first run builds the fused kernels and the later ones take them, and the
/// recording must find in the pools what the later ones allocate.
const WARMUPS: usize = 3;

/// The shapes and dtypes of a state.
type Key = Vec<(Vec<usize>, DType)>;

fn key_of(state: &[Tensor]) -> Key {
    state.iter().map(|t| (t.shape(), t.dtype())).collect()
}

/// A recorded step: the graph, and the buffers its state is read from and written back to.
struct Recorded {
    key: Key,
    recording: <Selected as Arm>::Recording,
    slots: Vec<Tensor>,
}

/// Runs a step: directly, or replayed from a recording (see the [module](self)).
pub struct Stepper {
    options: StepOptions,
    recorded: Vec<Recorded>,
}

impl Stepper {
    pub fn new(options: StepOptions) -> Self {
        Self {
            options,
            recorded: Vec::new(),
        }
    }

    pub fn options(&self) -> StepOptions {
        self.options
    }

    /// Whether steps are replayed here: asked for, and on a device that records.
    pub fn replays(&self) -> bool {
        self.options.replay && Selected::records()
    }

    /// How many sets of shapes are recorded.
    pub fn recorded(&self) -> usize {
        self.recorded.len()
    }

    /// Drops every recording, and the memory each holds: after a change to a tensor the step
    /// reads besides its state, a weight above all.
    pub fn reset(&mut self) {
        self.recorded.clear();
    }

    /// The state after one step of `f` from `state` (see the [module](self)).
    pub fn step<F>(&mut self, state: Vec<Tensor>, mut f: F) -> Result<Vec<Tensor>>
    where
        F: FnMut(Vec<Tensor>) -> Result<Vec<Tensor>>,
    {
        if !self.replays() {
            return f(state);
        }
        let key = key_of(&state);
        let at = match self.recorded.iter().position(|r| r.key == key) {
            Some(at) => {
                let recorded = &mut self.recorded[at];
                let slots = std::mem::take(&mut recorded.slots);
                let brought = slots
                    .into_iter()
                    .zip(state)
                    .enumerate()
                    .map(|(i, (slot, given))| bring(i, slot, given))
                    .collect::<Result<Vec<_>>>();
                match brought {
                    Ok(slots) => recorded.slots = slots,
                    Err(why) => {
                        // The recording's buffers went with the refusal: record again next time.
                        self.recorded.remove(at);
                        return Err(why);
                    }
                }
                at
            }
            None => {
                self.recorded.push(record(key, state, &mut f)?);
                self.recorded.len() - 1
            }
        };
        let recorded = &self.recorded[at];
        // SAFETY: the buffers the recording reads and writes are alive: the state's are in
        // `slots`, held here, and every other one it touched is kept by the recording's guard on
        // its pages, which nothing new is carved from while it lives. Everything on this thread
        // runs on the one stream the recording replays on, in order.
        unsafe { Selected::replay(&recorded.recording)? };
        Ok(recorded.slots.clone())
    }
}

/// `given`, the state's tensor `i`, in the recording's buffer `slot`: nothing to do when it is
/// that buffer, as when the last step's state comes back, and written into it otherwise.
fn bring(i: usize, slot: Tensor, given: Tensor) -> Result<Tensor> {
    if Selected::unique(&slot.0) {
        // Not the slot, nor anything else holding it: a new value.
        return Ok(Tensor(Selected::assign(slot.0, &given.0)?));
    }
    drop(given);
    if Selected::unique(&slot.0) {
        return Ok(slot);
    }
    refuse(format!(
        "step: state {i}, which the last replay returned, is still held elsewhere, and this \
         replay would write over it; copy what is kept"
    ))
}

/// `slots` after `f` gave `out` from them: each written over by its successor, in its own
/// buffer, unless it is its own successor. What the recording writes back.
fn write_back(slots: Vec<Tensor>, out: Vec<Tensor>) -> Result<Vec<Tensor>> {
    if out.len() != slots.len() {
        return refuse(format!(
            "step: f returned {} tensors for a state of {}",
            out.len(),
            slots.len()
        ));
    }
    for (i, (slot, next)) in slots.iter().zip(&out).enumerate() {
        if (slot.shape(), slot.dtype()) != (next.shape(), next.dtype()) {
            return refuse(format!(
                "step: f returned {:?} {:?} for state {i}, which is {:?} {:?}",
                next.dtype(),
                next.shape(),
                slot.dtype(),
                slot.shape()
            ));
        }
    }
    let mut out: Vec<Option<Tensor>> = out.into_iter().map(Some).collect();
    for (i, slot) in slots.iter().enumerate() {
        if !Selected::unique(&slot.0) {
            // Something still holds the slot: `f` returned it as it was, or kept it.
            out[i] = None;
            if !Selected::unique(&slot.0) {
                return refuse(format!(
                    "step: f kept state {i}, or returned it as another; return a copy"
                ));
            }
        }
    }
    slots
        .into_iter()
        .zip(out)
        .map(|(slot, next)| match next {
            Some(next) => Ok(Tensor(Selected::assign(slot.0, &next.0)?)),
            None => Ok(slot),
        })
        .collect()
}

/// The buffer the recording keeps tensor `t` of the state in: `t`'s own when nothing else holds
/// it, a copy otherwise.
fn adopt(t: Tensor) -> Result<Tensor> {
    match Selected::unique(&t.0) {
        true => Ok(t),
        false => Ok(Tensor(Selected::copy(&t.0)?)),
    }
}

/// `f` recorded from `state`: warmed up on copies, then recorded on buffers of the recording's
/// own, which hold `state` until the first replay.
fn record<F>(key: Key, state: Vec<Tensor>, f: &mut F) -> Result<Recorded>
where
    F: FnMut(Vec<Tensor>) -> Result<Vec<Tensor>>,
{
    Selected::record_prepare()?;
    let slots = state.into_iter().map(adopt).collect::<Result<Vec<_>>>()?;
    // Each warm-up run does what the recording will, on buffers of its own: `f` from tensors
    // that are also held here, then the write back.
    for _ in 0..WARMUPS {
        let scratch = slots
            .iter()
            .map(|t| Ok(Tensor(Selected::copy(&t.0)?)))
            .collect::<Result<Vec<_>>>()?;
        let out = f(scratch.clone())?;
        let scratch = write_back(scratch, out)?;
        Selected::sync()?;
        drop(scratch);
    }
    Selected::record_begin()?;
    let written = f(slots.clone()).and_then(|out| write_back(slots, out));
    // The recording ends whatever `f` did, or the device keeps recording.
    let recording = Selected::record_end();
    let slots = written?;
    Ok(Recorded {
        key,
        recording: recording?,
        slots,
    })
}
