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
//! [`Stepper::step`] takes the step's [`State`], the tensors one step reads and the next one
//! reads again, and a function `f` from those tensors to the next ones, tensor for tensor of the
//! same shapes and dtypes. Without replay it is `f(state)`, the same call as without a
//! [`Stepper`]. With replay, on CUDA and ROCm, the first step of a set of shapes and dtypes runs
//! `f` to warm the device up, records it, and replays it; every later step of those shapes
//! replays it, and `f` is not called. A new set of shapes (another number of rows, a grown cache)
//! records again. Flex and MLX record nothing, and run `f` every step with or without replay.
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
//! - **Nothing kept.** A tensor `f` makes and keeps somewhere besides its result lives in a
//!   buffer every replay writes again: it reads as the last replay left it, and a read of it
//!   while a replay runs, from another thread, reads it half written.
//! - **No reads to the host inside `f`**: a recording cannot wait for one, and refuses it.
//! - **Nothing else on the device while a step records**, the first step of each set of shapes:
//!   CubeCL records in CUDA's global capture mode, in which a read or a wait on the device from
//!   another thread fails, and the recording with it.
//! - **With fusion, no view of the state returned as it, and none kept** (a transposed square
//!   matrix, a permutation of axes of one length): fusion gives a view an identity of its own, so
//!   it is not seen to share its source's buffer. Returned by `f` as the next state, the write
//!   back goes wrong; kept by the caller from a state a replay returned, the next replay changes
//!   it, without the refusal below. Copy such a view. Without fusion a view is seen, and copied
//!   or refused as its source is.
//!
//! The state a replay returns lives in the recording's own buffers, which the next replay writes
//! over. Hand it back to the next step, read from it, or copy what is kept: a tensor of it still
//! held elsewhere when the next step comes makes that step refuse, rather than change it under
//! its holder. A tensor put into the state with [`State::set`], and every tensor of a state the
//! recording did not return, is copied into the recording's buffers before the replay.
//!
//! A batch whose sequences come and go keeps its number of rows, so that nothing is recorded
//! again: [`Stepper::put`] writes the state of the sequence that comes over the row of one that
//! went, in the recording's own buffers. A row that no sequence is in still takes its share of
//! every step, as the recording runs all of them.

use crate::arm::{Arm, Selected};
use crate::{DType, Result, Tensor, refuse};
use std::ops::Index;
use std::sync::atomic::{AtomicU64, Ordering};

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

/// The tensors one step reads and the next one reads again (see the [module](self)).
///
/// A state a replay returned knows the recording whose buffers its tensors are, so that handing
/// it back costs nothing; [`State::set`] replaces a tensor of it, which the next step copies in.
#[derive(Clone, Debug)]
pub struct State {
    tensors: Vec<Tensor>,
    /// The stepper and the recording that returned the tensors, when one did.
    from: Option<(u64, u64)>,
    /// Which tensors were set since.
    set: Vec<bool>,
}

impl State {
    pub fn new(tensors: Vec<Tensor>) -> Self {
        let set = vec![true; tensors.len()];
        Self {
            tensors,
            from: None,
            set,
        }
    }

    pub fn tensors(&self) -> &[Tensor] {
        &self.tensors
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Puts `t` in place of tensor `i`.
    ///
    /// # Panics
    ///
    /// When there is no tensor `i`.
    pub fn set(&mut self, i: usize, t: Tensor) {
        self.tensors[i] = t;
        self.set[i] = true;
    }

    pub fn into_tensors(self) -> Vec<Tensor> {
        self.tensors
    }
}

impl From<Vec<Tensor>> for State {
    fn from(tensors: Vec<Tensor>) -> Self {
        Self::new(tensors)
    }
}

impl Index<usize> for State {
    type Output = Tensor;

    fn index(&self, i: usize) -> &Tensor {
        &self.tensors[i]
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
    /// Which of the stepper's recordings it is, for [`State`]'s `from`.
    serial: u64,
    recording: <Selected as Arm>::Recording,
    slots: Vec<Tensor>,
}

/// Runs a step: directly, or replayed from a recording (see the [module](self)).
pub struct Stepper {
    options: StepOptions,
    id: u64,
    serials: u64,
    recorded: Vec<Recorded>,
    copied: usize,
}

impl Stepper {
    pub fn new(options: StepOptions) -> Self {
        static IDS: AtomicU64 = AtomicU64::new(0);
        Self {
            options,
            id: IDS.fetch_add(1, Ordering::Relaxed),
            serials: 0,
            recorded: Vec::new(),
            copied: 0,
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

    /// How many tensors of its state the last step copied into a recording's buffers: those set
    /// since the replay that returned them, or all of a state no replay returned. A state handed
    /// back as the replay returned it copies none.
    pub fn copied(&self) -> usize {
        self.copied
    }

    /// Drops every recording, and the memory each holds: after a change to a tensor the step
    /// reads besides its state, a weight above all.
    pub fn reset(&mut self) {
        self.recorded.clear();
    }

    /// `state` with `rows` written over its rows from `at` on: `rows` holds as many tensors as the
    /// state, each of its counterpart's dtype and shape but for the first axis, the rows'. Written
    /// into the state's own buffers where nothing else holds them, a replay's among them, so that
    /// it costs the rows' own size and no copy of the others, and the next step finds the shapes
    /// it recorded. Another tensor made from the state must be let go first, as before a step:
    /// one that shares a replay's buffer makes this refuse. A refusal gives no state back.
    pub fn put(&mut self, state: State, at: usize, rows: &[Tensor]) -> Result<State> {
        let fits = |(t, r): (&Tensor, &Tensor)| {
            let (whole, part) = (t.shape(), r.shape());
            t.dtype() == r.dtype()
                && !whole.is_empty()
                && whole.len() == part.len()
                && whole[1..] == part[1..]
                && at.checked_add(part[0]).is_some_and(|end| end <= whole[0])
        };
        if rows.len() != state.len() {
            return refuse(format!(
                "step: rows of {} tensors for a state of {}",
                rows.len(),
                state.len()
            ));
        }
        if let Some(i) = state.tensors.iter().zip(rows).position(|p| !fits(p)) {
            let (whole, part) = (&state.tensors[i], &rows[i]);
            return refuse(format!(
                "step: rows {:?} {:?} from row {at} of state {i}, which is {:?} {:?}",
                part.dtype(),
                part.shape(),
                whole.dtype(),
                whole.shape()
            ));
        }
        let State { tensors, from, set } = state;
        let write = |whole: Tensor, part: &Tensor| -> Result<Tensor> {
            Ok(Tensor(Selected::assign_rows(whole.0, at, &part.0)?))
        };
        let of_a_recording = |r: &Recorded| from == Some((self.id, r.serial));
        let Some(index) = self.recorded.iter().position(of_a_recording) else {
            let tensors = tensors.into_iter().zip(rows);
            let tensors = tensors.map(|(t, r)| write(t, r)).collect::<Result<_>>()?;
            // Not another stepper's replay's any more: it would step from its own buffers, which
            // these rows are not in.
            return Ok(State::new(tensors));
        };
        // The state's own handles on the recording's buffers go first.
        let own: Vec<Option<Tensor>> = tensors
            .into_iter()
            .zip(&set)
            .map(|(t, &set)| set.then_some(t))
            .collect();
        let mut slots = self.recorded[index].slots.iter().zip(&set);
        if let Some(i) = slots.position(|(slot, &set)| !set && !Selected::unique(&slot.0)) {
            return refuse(format!(
                "step: state {i}, which the last replay returned, is still held elsewhere, and \
                 rows put in it would change it; copy what is kept"
            ));
        }
        let held = std::mem::take(&mut self.recorded[index].slots);
        let parts = held.into_iter().zip(own).zip(rows);
        let written = parts.map(|((slot, own), part)| match own {
            Some(t) => Ok((slot, write(t, part)?)),
            None => write(slot, part).map(|slot| (slot.clone(), slot)),
        });
        let (slots, tensors) = match written.collect::<Result<Vec<_>>>() {
            Ok(written) => written.into_iter().unzip(),
            Err(why) => {
                // The recording's buffers went with the refusal: record again next time.
                self.recorded.remove(index);
                return Err(why);
            }
        };
        self.recorded[index].slots = slots;
        Ok(State { tensors, from, set })
    }

    /// The state after one step of `f` from `state` (see the [module](self)).
    pub fn step<F>(&mut self, state: State, mut f: F) -> Result<State>
    where
        F: FnMut(Vec<Tensor>) -> Result<Vec<Tensor>>,
    {
        self.copied = 0;
        if !self.replays() {
            return f(state.tensors).map(State::new);
        }
        let key = key_of(&state.tensors);
        let at = match self.recorded.iter().position(|r| r.key == key) {
            Some(at) => {
                let recorded = &mut self.recorded[at];
                let returned = state.from == Some((self.id, recorded.serial));
                let slots = std::mem::take(&mut recorded.slots);
                match bring(slots, state, returned) {
                    Ok((slots, copied)) => {
                        recorded.slots = slots;
                        self.copied = copied;
                    }
                    Err(why) => {
                        // The recording's buffers went with the refusal: record again next time.
                        self.recorded.remove(at);
                        return Err(why);
                    }
                }
                at
            }
            None => {
                self.serials += 1;
                let copied = state.len();
                let recorded = record(key, self.serials, state.tensors, &mut f)?;
                self.copied = copied;
                self.recorded.push(recorded);
                self.recorded.len() - 1
            }
        };
        let recorded = &self.recorded[at];
        // SAFETY: the buffers the recording reads and writes are alive: the state's are in
        // `slots`, held here, and every other one it touched is kept by the recording's guard on
        // its pages, which nothing new is carved from while it lives. Nothing else writes the
        // slots, held only here; the other buffers are the recording's own unless `f` kept a
        // tensor it made, which the module's rules forbid, and which costs that tensor's values,
        // not the host's memory, since the device writes only its own buffers. Everything on
        // this thread runs on the one stream the recording replays on, in order.
        unsafe { Selected::replay(&recorded.recording)? };
        let set = vec![false; recorded.slots.len()];
        Ok(State {
            tensors: recorded.slots.clone(),
            from: Some((self.id, recorded.serial)),
            set,
        })
    }
}

/// `state` in the recording's buffers `slots`: a tensor the recording returned, and not set
/// since, is its slot, and is let go; any other is copied, then written into its slot.
fn bring(slots: Vec<Tensor>, state: State, returned: bool) -> Result<(Vec<Tensor>, usize)> {
    // Copies first: a tensor set may be a view of any slot, read before the slots are written.
    let values = state
        .tensors
        .into_iter()
        .zip(&state.set)
        .map(|(given, &set)| match returned && !set {
            true => Ok(None),
            false => Ok(Some(Tensor(Selected::copy(&given.0)?))),
        })
        .collect::<Result<Vec<_>>>()?;
    let copied = values.iter().flatten().count();
    if let Some(i) = slots.iter().position(|slot| !Selected::unique(&slot.0)) {
        return refuse(format!(
            "step: state {i}, which the last replay returned, is still held elsewhere, and this \
             replay would write over it; copy what is kept"
        ));
    }
    let slots = slots
        .into_iter()
        .zip(values)
        .map(|(slot, value)| match value {
            Some(value) => Ok(Tensor(Selected::assign(slot.0, &value.0)?)),
            None => Ok(slot),
        })
        .collect::<Result<_>>()?;
    Ok((slots, copied))
}

/// `slots` after `f` gave `out` from them: each written over by its successor, in its own
/// buffer. What the recording writes back.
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
    // A successor that shares a slot's buffer (the state returned as it was, a view of it, or
    // another state's slot) is copied out of it first, its own slot's or, when slots are still
    // held after that, every one.
    let mut out: Vec<(Tensor, bool)> = out.into_iter().map(|t| (t, false)).collect();
    for all in [false, true] {
        for (slot, (next, copied)) in slots.iter().zip(&mut out) {
            if !*copied && (all || !Selected::unique(&slot.0)) {
                *next = Tensor(Selected::copy(&next.0)?);
                *copied = true;
            }
        }
        if slots.iter().all(|slot| Selected::unique(&slot.0)) {
            break;
        }
    }
    if let Some(i) = slots.iter().position(|slot| !Selected::unique(&slot.0)) {
        return refuse(format!(
            "step: f kept state {i}; return a copy, or nothing of it"
        ));
    }
    slots
        .into_iter()
        .zip(out)
        .map(|(slot, (next, _))| Ok(Tensor(Selected::assign(slot.0, &next.0)?)))
        .collect()
}

/// Ends a recording when dropped before [`Capturing::end`], as when `f` panics: else the device
/// would go on recording whatever comes next.
struct Capturing(bool);

impl Capturing {
    fn end(mut self) -> Result<<Selected as Arm>::Recording> {
        self.0 = false;
        Selected::record_end()
    }
}

impl Drop for Capturing {
    fn drop(&mut self) {
        if self.0 {
            let _ = Selected::record_end();
        }
    }
}

/// `f` recorded from `state`: warmed up on copies, then recorded on buffers of the recording's
/// own, copies of `state`, which hold the state until the first replay.
fn record<F>(key: Key, serial: u64, state: Vec<Tensor>, f: &mut F) -> Result<Recorded>
where
    F: FnMut(Vec<Tensor>) -> Result<Vec<Tensor>>,
{
    Selected::record_prepare()?;
    // Copies, even of a tensor nothing else seems to hold: with fusion, a view of another
    // tensor's buffer is not seen to share it, and the recording writes its slots.
    let slots = state
        .iter()
        .map(|t| Ok(Tensor(Selected::copy(&t.0)?)))
        .collect::<Result<Vec<_>>>()?;
    drop(state);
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
    let capturing = Capturing(true);
    let written = f(slots.clone()).and_then(|out| write_back(slots, out));
    let recording = capturing.end();
    let slots = written?;
    Ok(Recorded {
        key,
        serial,
        recording: recording?,
        slots,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A state one stepper's replay returned, given a row by another, and taken back by the first:
    /// it holds the row, where the first's own buffers do not.
    #[test]
    fn rows_put_by_another_stepper_are_brought_in() {
        let slots = vec![Tensor::from_f32(&[1.0, 2.0], &[2, 1]).unwrap()];
        let mut other = Stepper::new(StepOptions::default());
        let first = (other.id + 1, 1);
        let state = State {
            tensors: slots.clone(),
            from: Some(first),
            set: vec![false],
        };
        let row = [Tensor::from_f32(&[9.0], &[1, 1]).unwrap()];
        let state = other.put(state, 1, &row).unwrap();
        assert_eq!(state[0].to_f32().unwrap(), [1.0, 9.0]);
        let returned = state.from == Some(first);
        assert!(!returned);
        // MLX, which records nothing, never brings a state in: it cannot tell a buffer held once.
        if cfg!(target_os = "macos") {
            return;
        }
        let (slots, copied) = bring(slots, state, returned).unwrap();
        assert_eq!(slots[0].to_f32().unwrap(), [1.0, 9.0]);
        assert_eq!(copied, 1);
    }
}
