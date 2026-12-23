//! The device's work in turn, one unit's at a time in this process: a member that runs the learner
//! and a copy, or two copies, runs each in a runner of its own, and a step recorded for replay is
//! recorded from the whole process (CUDA's global capture), so another unit's work on the device
//! meanwhile spoils it (`CUDA_ERROR_STREAM_CAPTURE_INVALIDATED`, on the CUDA card with the learner
//! and a copy on one member).
//!
//! A unit's policy is [`InTurn`]: it is reached with a [`Turn`] alone, which is held as long as the
//! policy is in hand. So a unit is made, steps, takes a version, gives its state and lets its
//! recorded step go in its turn, and the compiler refuses anything else.

use std::sync::{Mutex, MutexGuard};
use std::time::Instant;

static DEVICE: Mutex<()> = Mutex::new(());

/// A unit's turn on the device, held until it is dropped. [`turn`] alone gives one.
pub struct Turn {
    _held: MutexGuard<'static, ()>,
    /// The seconds it was waited for: another unit's work.
    pub waited: f32,
    began: Instant,
}

impl Turn {
    /// The seconds since it was had: the unit's own work.
    pub fn worked(&self) -> f32 {
        self.began.elapsed().as_secs_f32()
    }
}

/// The device's next turn, waited for.
pub fn turn() -> Turn {
    let asked = Instant::now();
    let held = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let began = Instant::now();
    Turn {
        _held: held,
        waited: (began - asked).as_secs_f32(),
        began,
    }
}

/// What works on the device, reached in a turn alone, which outlasts the reach, until it is let go.
pub struct InTurn<T>(Option<T>);

/// A unit lets go of what it works with as it is dropped, and does nothing after.
const LET_GO: &str = "reached after it was let go";

impl<T> InTurn<T> {
    /// `made` in the turn it is given with.
    pub fn new(_: &Turn, made: T) -> InTurn<T> {
        InTurn(Some(made))
    }

    pub fn get<'a>(&'a self, _: &'a Turn) -> &'a T {
        self.0.as_ref().expect(LET_GO)
    }

    pub fn get_mut<'a>(&'a mut self, _: &'a Turn) -> &'a mut T {
        self.0.as_mut().expect(LET_GO)
    }

    /// Drops it, in its unit's last turn: it is not reached again.
    pub fn let_go(&mut self, _: &Turn) {
        self.0 = None;
    }
}
