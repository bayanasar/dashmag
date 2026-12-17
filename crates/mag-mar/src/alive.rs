//! That an end of a control channel is there ([`Control::Alive`]), and how long either end waits
//! to hear the other before it takes the channel for cut.
//!
//! Each end says `Alive` on a control channel that has said nothing else for [`ALIVE`], on a
//! thread of its own ([`Speaking`]): not on the coordinator's loop, nor on a ledger's sync, nor on
//! a member's loop, so that a long run of any of them is not taken for a cut. Each end that has
//! heard nothing for half the member's grace takes the channel for cut: the coordinator ends it,
//! and its grace for the member counts from there; the member stops its parts at their next step
//! boundary and dials again ([`Heard`]). So the member's stop is due no later than half a grace
//! after the coordinator's side ended, and the pool places its parts again no earlier than a whole
//! grace after: a margin of half a grace, less the time a word sent before the coordinator's side
//! ended took to come.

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

/// `error`, as the end that waited `silence` to hear the other on a control channel says it: a
/// read that waited so long is the other end's silence ([`LinkError::Silent`]).
pub(crate) fn heard_nothing(error: LinkError, silence: Duration) -> LinkError {
    match error {
        LinkError::Io(e)
            if matches!(
                e.kind(),
                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
            ) =>
        {
            LinkError::Silent { after: silence }
        }
        other => other,
    }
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

/// When a member last heard the coordinator, and the stop of each of its runners, which it
/// raises once it has heard nothing for its [`silence`]: on a thread of its own, which waits on
/// nothing the member's loop does ([`Heard::watch`]).
pub(crate) struct Heard {
    began: Instant,
    /// When it last heard a word, in milliseconds from `began`; 0 before it first joined.
    at: AtomicU64,
    stops: Mutex<Vec<Weak<AtomicBool>>>,
    silence: Duration,
}

impl Heard {
    pub(crate) fn new(silence: Duration) -> Arc<Heard> {
        Arc::new(Heard {
            began: Instant::now(),
            at: AtomicU64::new(0),
            stops: Mutex::default(),
            silence,
        })
    }

    pub(crate) fn silence(&self) -> Duration {
        self.silence
    }

    /// A word came from the coordinator.
    pub(crate) fn heard(&self) {
        let ms = self.began.elapsed().as_millis().max(1);
        self.at
            .store(u64::try_from(ms).unwrap_or(u64::MAX), Ordering::SeqCst);
    }

    /// A runner's stop, raised with the rest when the member has heard nothing for its silence.
    pub(crate) fn stops(&self, stop: &Arc<AtomicBool>) {
        let mut stops = self.stops.lock().unwrap_or_else(|e| e.into_inner());
        stops.retain(|s| s.strong_count() > 0);
        stops.push(Arc::downgrade(stop));
    }

    /// Whether it has heard nothing for its silence since it last heard a word; never before it
    /// first did.
    fn cut(&self) -> bool {
        match self.at.load(Ordering::SeqCst) {
            0 => false,
            at => self.began.elapsed() >= Duration::from_millis(at) + self.silence,
        }
    }

    /// Watches on a thread of its own: once the member has heard nothing for its silence, it
    /// raises every runner's stop, and calls `cut` once, until it hears a word again.
    pub(crate) fn watch(self: &Arc<Self>, cut: impl Fn() + Send + 'static) {
        let heard = Arc::downgrade(self);
        thread::spawn(move || {
            let mut raised = false;
            loop {
                thread::sleep(crate::work::LOOK);
                let Some(heard) = heard.upgrade() else {
                    return;
                };
                if !heard.cut() {
                    raised = false;
                    continue;
                }
                for stop in heard.stops.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                    if let Some(stop) = stop.upgrade() {
                        stop.store(true, Ordering::SeqCst);
                    }
                }
                if !raised {
                    raised = true;
                    cut();
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn the_silence_is_half_the_grace_and_half_the_least_at_least() {
        assert_eq!(silence(Duration::from_secs(60)), Duration::from_secs(30));
        assert_eq!(silence(Duration::ZERO), Duration::from_millis(2500));
        // Alive comes five times within the least silence.
        assert_eq!(silence(Duration::ZERO), ALIVE * 5);
    }

    #[test]
    fn a_read_that_waited_out_the_silence_is_the_other_ends_silence() {
        let after = Duration::from_secs(5);
        for kind in [std::io::ErrorKind::WouldBlock, std::io::ErrorKind::TimedOut] {
            let e = LinkError::Io(std::io::Error::from(kind));
            assert!(
                matches!(heard_nothing(e, after), LinkError::Silent { after: a } if a == after)
            );
        }
        let reset = LinkError::Io(std::io::Error::from(std::io::ErrorKind::ConnectionReset));
        assert!(matches!(heard_nothing(reset, after), LinkError::Io(_)));
        assert!(matches!(
            heard_nothing(LinkError::Closed, after),
            LinkError::Closed
        ));
    }

    #[test]
    fn a_member_that_hears_nothing_for_its_silence_raises_its_runners_stops_once() {
        let heard = Heard::new(Duration::from_millis(200));
        let cuts = Arc::new(AtomicUsize::new(0));
        let c = cuts.clone();
        heard.watch(move || {
            c.fetch_add(1, Ordering::SeqCst);
        });
        let stop = Arc::new(AtomicBool::new(false));
        heard.stops(&stop);
        // Never heard: nothing is raised however long.
        thread::sleep(Duration::from_millis(400));
        assert!(!stop.load(Ordering::SeqCst));
        // Heard, then nothing: raised once its silence is out, and told once.
        heard.heard();
        thread::sleep(Duration::from_millis(100));
        assert!(!stop.load(Ordering::SeqCst));
        thread::sleep(Duration::from_millis(300));
        assert!(stop.load(Ordering::SeqCst));
        assert_eq!(cuts.load(Ordering::SeqCst), 1);
        // Heard again: told again at the next silence, and a runner started since is raised too.
        heard.heard();
        let later = Arc::new(AtomicBool::new(false));
        heard.stops(&later);
        thread::sleep(Duration::from_millis(100));
        assert!(!later.load(Ordering::SeqCst));
        thread::sleep(Duration::from_millis(300));
        assert!(later.load(Ordering::SeqCst));
        assert_eq!(cuts.load(Ordering::SeqCst), 2);
    }
}
