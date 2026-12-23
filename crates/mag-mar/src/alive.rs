//! That an end of a control channel is there ([`Control::Alive`]), and how long either end waits
//! to hear the other before it takes the channel for cut.
//!
//! Each end says `Alive` on a control channel that has said nothing else for [`ALIVE`], on a
//! thread of its own ([`Speaking`]): not on the coordinator's loop, nor on a ledger's sync, nor on
//! a member's loop, so that a long run of any of them is not taken for a cut. An end whose channel
//! has received nothing for its silence ends it both ways, a send waiting on it with it
//! ([`crate::TlsReceiver::end_after_silence`]). The coordinator's silence for a member is half
//! the grace its own start file gives it, and its grace counts from there; the member's is half
//! its grace as the pool records it, never longer, which the coordinator says as the member joins
//! ([`Control::Joined`]): the member then stops its parts at their next step boundary and dials
//! again ([`Heard`]). So the member's stop is due a whole grace before the pool places its parts
//! again, at least, less the time between the two ends' last receipts: the half second between
//! words, and a word's way.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::thread;
use std::time::{Duration, Instant};

use mag_by::Control;

use crate::{ChannelEnd, Identity, LinkError, Rate, Sender, TlsSender};

/// How long a control channel says nothing before its end says [`Control::Alive`]: a tenth of the
/// least grace's half ([`crate::coordinator::LEAST_GRACE`]), so that a word late by four of them
/// is not a cut.
pub(crate) const ALIVE: Duration = Duration::from_millis(500);

/// How long an end waits to hear the other on a control channel before it takes it for cut: half
/// the member's grace ([`crate::coordinator::grace`]), at least half the least.
pub(crate) fn silence(grace: Duration) -> Duration {
    grace.max(crate::coordinator::LEAST_GRACE) / 2
}

/// A control channel's sending half, said on by its end and, once nothing has been said on it for
/// [`ALIVE`], by a thread of its own: [`Control::Alive`]. The thread ends with the half, or with
/// the first word it fails to say; a word its end is saying meanwhile is said first.
pub(crate) struct Speaking {
    inner: Arc<Inner>,
    peer: Identity,
    job: String,
}

struct Inner {
    sending: Mutex<Option<TlsSender>>,
    /// When it last said a word.
    said: Mutex<Instant>,
}

impl Speaking {
    pub(crate) fn new(sending: TlsSender) -> Speaking {
        let (peer, job) = (sending.peer().clone(), sending.job().to_string());
        let inner = Arc::new(Inner {
            sending: Mutex::new(Some(sending)),
            said: Mutex::new(Instant::now()),
        });
        let weak = Arc::downgrade(&inner);
        thread::spawn(move || say_alive(&weak));
        Speaking { inner, peer, job }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Option<TlsSender>> {
        self.inner.sending.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Says [`Control::Alive`] on the half `inner` holds each time it has said nothing for [`ALIVE`],
/// until it is dropped or a word fails. A half its end is saying on is left to it: a send that
/// waits is one the channel's own limits end.
fn say_alive(inner: &Weak<Inner>) {
    loop {
        thread::sleep(ALIVE / 4);
        let Some(inner) = inner.upgrade() else {
            return;
        };
        if inner
            .said
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .elapsed()
            < ALIVE
        {
            continue;
        }
        let Ok(mut sending) = inner.sending.try_lock() else {
            continue;
        };
        let Some(half) = sending.as_mut() else {
            return;
        };
        if half.send_word(&Control::Alive).is_err() {
            return;
        }
        *inner.said.lock().unwrap_or_else(|e| e.into_inner()) = Instant::now();
    }
}

impl ChannelEnd for Speaking {
    fn peer(&self) -> &Identity {
        &self.peer
    }

    fn job(&self) -> &str {
        &self.job
    }

    fn rate(&self) -> Rate {
        self.lock()
            .as_ref()
            .map(ChannelEnd::rate)
            .unwrap_or_default()
    }
}

impl Sender for Speaking {
    fn send(&mut self, header: &[u8], body: &[u8]) -> Result<(), LinkError> {
        let mut sending = self.lock();
        let half = sending.as_mut().ok_or(LinkError::Closed)?;
        half.send(header, body)?;
        *self.inner.said.lock().unwrap_or_else(|e| e.into_inner()) = Instant::now();
        Ok(())
    }

    fn close(self) -> Result<(), LinkError> {
        let half = self.lock().take();
        half.map_or(Ok(()), Sender::close)
    }
}

/// When a member last heard the coordinator, whether its control channel is open, and the stop
/// of each of its runners, which it raises when it takes itself for cut off: once its open
/// channel has received nothing for its [`silence`], which its hearing thread finds as that
/// channel ends ([`Heard::silent`]); or, with no channel open, once nothing has been heard for as
/// long, which a thread of its own finds whatever the member's loop is doing ([`Heard::watch`]).
/// A word that takes long to come on a live channel is not a cut: bytes of it are coming. A
/// runner started while it is cut off has its stop raised at once.
pub(crate) struct Heard {
    began: Instant,
    /// When it last heard a word, in milliseconds from `began`, rounded up, so that its silence
    /// is never taken for out before it is; 0 before it first did.
    at: AtomicU64,
    /// Whether a control channel is open, its thread hearing on it.
    open: AtomicBool,
    /// Whether it took itself for cut off, since it last heard a word.
    raised: AtomicBool,
    stops: Mutex<Vec<Weak<AtomicBool>>>,
    /// Its silence, in milliseconds: from its own start file until the coordinator says the time
    /// it holds the member to ([`Control::Joined`]).
    silence: AtomicU64,
}

impl Heard {
    pub(crate) fn new(silence: Duration) -> Arc<Heard> {
        let heard = Arc::new(Heard {
            began: Instant::now(),
            at: AtomicU64::new(0),
            open: AtomicBool::new(false),
            raised: AtomicBool::new(false),
            stops: Mutex::default(),
            silence: AtomicU64::new(0),
        });
        heard.set_silence(silence);
        heard
    }

    pub(crate) fn silence(&self) -> Duration {
        Duration::from_millis(self.silence.load(Ordering::SeqCst))
    }

    /// Its silence from now on.
    pub(crate) fn set_silence(&self, silence: Duration) {
        let ms = u64::try_from(silence.as_millis()).unwrap_or(u64::MAX);
        self.silence.store(ms, Ordering::SeqCst);
    }

    /// A word came from the coordinator: it is not cut off.
    pub(crate) fn heard(&self) {
        let ms = self.began.elapsed().as_nanos().div_ceil(1_000_000).max(1);
        self.at
            .store(u64::try_from(ms).unwrap_or(u64::MAX), Ordering::SeqCst);
        self.raised.store(false, Ordering::SeqCst);
    }

    /// A control channel opened, or ended: while one is open, its hearing thread alone judges
    /// whether the coordinator is silent. Set under the lock the watch raises the stops under, so
    /// that once a channel is open, no stop is raised by the watch: a member that says what its
    /// runners run as it joins says it of runners that run on.
    pub(crate) fn open(&self, open: bool) {
        let _stops = self.stops.lock().unwrap_or_else(|e| e.into_inner());
        self.open.store(open, Ordering::SeqCst);
    }

    /// A runner's stop, raised with the rest when the member takes itself for cut off; at once,
    /// if it is.
    pub(crate) fn stops(&self, stop: &Arc<AtomicBool>) {
        let mut stops = self.stops.lock().unwrap_or_else(|e| e.into_inner());
        stops.retain(|s| s.strong_count() > 0);
        stops.push(Arc::downgrade(stop));
        if self.raised.load(Ordering::SeqCst) {
            stop.store(true, Ordering::SeqCst);
        }
    }

    /// The open channel received nothing for its silence, and ended: every runner's stop is
    /// raised. Whether this is the first time since it last heard a word.
    pub(crate) fn silent(&self) -> bool {
        self.raise(false)
    }

    /// Raises every runner's stop; `unheard`, only if, with no channel open, it has heard
    /// nothing for its silence ([`Heard::unheard`]), which it looks at again under the lock.
    /// Whether this is the first time since it last heard a word.
    fn raise(&self, unheard: bool) -> bool {
        let stops = self.stops.lock().unwrap_or_else(|e| e.into_inner());
        if unheard && !self.unheard() {
            return false;
        }
        let first = !self.raised.swap(true, Ordering::SeqCst);
        for stop in stops.iter() {
            if let Some(stop) = stop.upgrade() {
                stop.store(true, Ordering::SeqCst);
            }
        }
        first
    }

    /// Whether, with no channel open, it has heard nothing for its silence since it last heard a
    /// word; never before it first did.
    fn unheard(&self) -> bool {
        if self.open.load(Ordering::SeqCst) {
            return false;
        }
        match self.at.load(Ordering::SeqCst) {
            0 => false,
            at => self.began.elapsed() >= Duration::from_millis(at) + self.silence(),
        }
    }

    /// Watches on a thread of its own: once, with no channel open, the member has heard nothing
    /// for its silence, it raises every runner's stop, and calls `cut` once, until it hears a word
    /// again.
    pub(crate) fn watch(self: &Arc<Self>, cut: impl Fn() + Send + 'static) {
        let heard = Arc::downgrade(self);
        thread::spawn(move || {
            loop {
                thread::sleep(crate::work::LOOK);
                let Some(heard) = heard.upgrade() else {
                    return;
                };
                if heard.unheard() && heard.raise(true) {
                    cut();
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timed::{HUNG, within};
    use std::sync::atomic::AtomicUsize;

    /// How long after `since` `stop` was raised, waiting for it.
    fn raised_after(since: Instant, stop: &AtomicBool) -> Duration {
        while !stop.load(Ordering::SeqCst) {
            assert!(since.elapsed() < HUNG, "never raised");
            thread::sleep(Duration::from_millis(1));
        }
        since.elapsed()
    }

    #[test]
    fn the_silence_is_half_the_grace_and_half_the_least_at_least() {
        assert_eq!(silence(Duration::from_secs(60)), Duration::from_secs(30));
        assert_eq!(silence(Duration::ZERO), Duration::from_millis(2500));
        // Alive comes five times within the least silence.
        assert_eq!(silence(Duration::ZERO), ALIVE * 5);
    }

    /// A word's time is kept in whole milliseconds, never before the word came: else a member
    /// would take itself for cut up to a millisecond before its silence is out.
    #[test]
    fn a_word_is_not_put_before_it_came() {
        let heard = Heard::new(Duration::from_millis(200));
        for _ in 0..20 {
            let came = heard.began.elapsed();
            heard.heard();
            let kept = Duration::from_millis(heard.at.load(Ordering::SeqCst));
            assert!(kept >= came, "{kept:?} for a word at {came:?}");
            thread::sleep(Duration::from_micros(300));
        }
    }

    #[test]
    fn a_member_with_no_channel_that_hears_nothing_for_its_silence_raises_its_stops_once() {
        let silence = Duration::from_millis(200);
        within(silence, || raised_late(silence));
    }

    /// That a member given `silence` raises its stops once it is out, and not before; how long
    /// after it was out the later of two came.
    fn raised_late(silence: Duration) -> Duration {
        let heard = Heard::new(silence);
        let cuts = Arc::new(AtomicUsize::new(0));
        let c = cuts.clone();
        heard.watch(move || {
            c.fetch_add(1, Ordering::SeqCst);
        });
        let stop = Arc::new(AtomicBool::new(false));
        heard.stops(&stop);
        // Never heard: nothing is raised however long.
        thread::sleep(silence * 2);
        assert!(!stop.load(Ordering::SeqCst));
        // Heard, then nothing: raised once its silence is out, and told once.
        let told = |times: usize| {
            let since = Instant::now();
            while cuts.load(Ordering::SeqCst) < times {
                assert!(since.elapsed() < HUNG, "never told");
                thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(cuts.load(Ordering::SeqCst), times);
        };
        let since = Instant::now();
        heard.heard();
        let first = raised_after(since, &stop);
        assert!(first >= silence, "{first:?} of {silence:?}");
        told(1);
        // A runner started while it is cut off: raised at once.
        let started = Arc::new(AtomicBool::new(false));
        heard.stops(&started);
        assert!(started.load(Ordering::SeqCst));
        // Heard again: a runner started since is not raised, and is at the next silence.
        let since = Instant::now();
        heard.heard();
        let later = Arc::new(AtomicBool::new(false));
        heard.stops(&later);
        let second = raised_after(since, &later);
        assert!(second >= silence, "{second:?} of {silence:?}");
        told(2);
        first.max(second) - silence
    }

    #[test]
    fn while_a_channel_is_open_only_its_own_silence_raises_the_stops() {
        let heard = Heard::new(Duration::from_millis(100));
        let cuts = Arc::new(AtomicUsize::new(0));
        let c = cuts.clone();
        heard.watch(move || {
            c.fetch_add(1, Ordering::SeqCst);
        });
        let stop = Arc::new(AtomicBool::new(false));
        heard.stops(&stop);
        heard.open(true);
        heard.heard();
        // A word long in coming on a live channel: nothing raised.
        thread::sleep(Duration::from_millis(400));
        assert!(!stop.load(Ordering::SeqCst));
        assert_eq!(cuts.load(Ordering::SeqCst), 0);
        // Its hearing thread finds it silent: raised, the first time only, and told by one: that
        // thread, or the watch if it looked between the two.
        heard.open(false);
        let first = heard.silent();
        assert!(stop.load(Ordering::SeqCst));
        assert!(!heard.silent());
        thread::sleep(Duration::from_millis(200));
        assert_eq!(usize::from(first) + cuts.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn the_silence_the_coordinator_says_replaces_the_members_own() {
        let heard = Heard::new(Duration::from_secs(30));
        assert_eq!(heard.silence(), Duration::from_secs(30));
        heard.set_silence(Duration::from_millis(2500));
        assert_eq!(heard.silence(), Duration::from_millis(2500));
    }
}
