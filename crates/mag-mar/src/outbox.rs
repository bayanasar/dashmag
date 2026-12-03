//! Sending what a part made to the member that runs the part it enters, or a result to the
//! coordinator, and holding it until that member says it has taken it (`mag_by::Taken`).
//!
//! A runner hands each tensor for another member to that member's outbox ([`Outbox::push`]). The
//! outbox sends them in order on the job's channel to it, opened when there is something to send,
//! and holds each until a count the receiver says covers it. A channel that ends first, refused
//! when it opens, closed on a tensor the receiver refused after its settle wait, or lost, is opened
//! again after a wait that doubles from [`REDIAL_FIRST`] to [`REDIAL`], as a fetch's does, and what
//! it held is sent again in its order. It is held for as long as what is placed on the sender sends
//! that edge to that member ([`Placed::goes_to`]), and sent only while that member is announced at
//! the edge's level or above ([`Placed::may_send`]). A tensor whose edge now goes to another member
//! or to none, or whose job's work here is another submission's, is dropped, and said: its item
//! runs again from its first part when the coordinator places the job again.
//!
//! A count lost with its channel makes the receiver take a tensor twice: the coordinator counts a
//! result once, and a member puts a tensor for a part in its job's mailbox again, where a runner
//! that took the first takes no second.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread;
use std::time::Duration;

use mag_by::{Taken, Tensor};

use crate::member::{REDIAL, REDIAL_FIRST, say};
use crate::placed::to_name;
use crate::work::{Context, LOOK};
use crate::{Channel, Link, Receiver, Sender, TlsReceiver, TlsSender};

/// How many tensors an outbox holds, sent or not, before a runner that hands it another waits:
/// so that a member that cannot take them holds back the part that makes them, as a full socket
/// did.
pub(crate) const WINDOW: usize = 16;

/// A tensor handed to an outbox: what the edge `edge` carries, and its bytes.
struct Held {
    edge: usize,
    tensor: Tensor,
    bytes: Vec<u8>,
}

/// What an outbox holds, and how its channel stands.
#[derive(Default)]
struct State {
    /// Handed to it and not sent on the current channel, in order.
    unsent: VecDeque<Arc<Held>>,
    /// Sent on the current channel and not yet counted by the receiver, in order.
    held: VecDeque<Arc<Held>>,
    /// The count the receiver said last on the current channel.
    taken: u64,
    /// Which channel is the current one: what is read on an older one changes nothing.
    channel: u64,
    /// Why the current channel ended, once it has and the outbox has not yet seen to it.
    ended: Option<String>,
    /// The runner hands it no more: once all it holds is taken or dropped, it closes.
    done: bool,
}

struct Shared {
    state: Mutex<State>,
    changed: Condvar,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// The tensors one runner sends to one other member, and the thread that sends them. Dropped, the
/// runner hands it no more; the thread goes on until what it holds is taken or dropped.
pub(crate) struct Outbox {
    shared: Arc<Shared>,
}

impl Outbox {
    /// An outbox for what the runner of `job`'s submission `submission` sends to the member `to`.
    pub(crate) fn new(context: &Context, (job, submission): (&str, u64), to: &str) -> Outbox {
        let shared = Arc::new(Shared {
            state: Mutex::new(State::default()),
            changed: Condvar::new(),
        });
        let (context, s, job, to) = (
            context.clone(),
            shared.clone(),
            job.to_string(),
            to.to_string(),
        );
        thread::spawn(move || keep(&context, s, (&job, submission), &to));
        Outbox { shared }
    }

    /// Hands it `tensor`, what the edge `edge` carries, to be sent; first waiting while it holds
    /// [`WINDOW`] tensors, until `stop`: false then, and the tensor is not sent. A runner that
    /// stopped after its step still hands on what the step made, if there is room for it.
    pub(crate) fn push(
        &self,
        edge: usize,
        tensor: Tensor,
        bytes: Vec<u8>,
        stop: &AtomicBool,
    ) -> bool {
        let mut state = self.shared.lock();
        while state.unsent.len() + state.held.len() >= WINDOW {
            if stop.load(Ordering::Relaxed) {
                return false;
            }
            state = self
                .shared
                .changed
                .wait_timeout(state, LOOK)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        state.unsent.push_back(Arc::new(Held {
            edge,
            tensor,
            bytes,
        }));
        self.shared.changed.notify_all();
        true
    }
}

impl Drop for Outbox {
    fn drop(&mut self) {
        self.shared.lock().done = true;
        self.shared.changed.notify_all();
    }
}

/// Sends what the outbox is handed to `to` and holds it until taken, opening the channel again
/// when it ends, until the runner is done with it and all it held is taken or dropped.
fn keep(context: &Context, shared: Arc<Shared>, (job, submission): (&str, u64), to: &str) {
    let me = context.name.as_str();
    let mut sender: Option<TlsSender> = None;
    let mut waiting = Waiting::new(me);
    loop {
        let mut state = shared.lock();
        // A channel ended: what it held and was not counted goes first again, in its order.
        if let Some(why) = state.ended.take() {
            // A channel on which the receiver took something starts the waits again; one that
            // took nothing, refused or lost before a count, doubles them.
            if state.taken > 0 {
                waiting.taken();
            }
            sender = None;
            state.channel += 1;
            let held = std::mem::take(&mut state.held);
            let n = held.len();
            for h in held.into_iter().rev() {
                state.unsent.push_front(h);
            }
            drop(state);
            if n > 0 {
                waiting.not_yet(format!(
                    "{n} tensors of `{job}` for `{to}`, which it did not say it took before the \
                     channel ended ({why})"
                ));
            }
            continue;
        }
        drop_moved(context, &mut state, (job, submission), to);
        let Some(next) = state.unsent.front().cloned() else {
            if state.held.is_empty() && state.done {
                drop(state);
                if let Some(sender) = sender {
                    let _ = sender.close();
                }
                return;
            }
            let _ = shared.changed.wait_timeout(state, LOOK);
            continue;
        };
        if sender.is_none() {
            let n = state.unsent.len();
            drop(state);
            let address = {
                let placed = context.placed.lock().unwrap_or_else(|e| e.into_inner());
                placed
                    .may_send(me, &context.coordinator, job, next.edge)
                    .map(|_| crate::fetch::address(&context.peers, &placed, to))
            };
            let opened = match address {
                Ok(Some(address)) => context
                    .link
                    .open(to, &address, job)
                    .map_err(|e| format!("its channel to `{to}` at {address} did not open ({e})")),
                Ok(None) => Err(format!("`{to}` has no address")),
                Err(why) => Err(why),
            };
            match opened {
                Ok(channel) => {
                    let (s, r) = channel.split();
                    let mut state = shared.lock();
                    state.taken = 0;
                    let (shared, channel) = (shared.clone(), state.channel);
                    thread::spawn(move || read_taken(&shared, channel, r));
                    sender = Some(s);
                }
                Err(why) => waiting.not_yet(format!("{n} tensors of `{job}` for `{to}`: {why}")),
            }
            continue;
        }
        // Each send as the edge's level allows when it is sent, as a runner's first send was.
        let may = context
            .placed
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .may_send(me, &context.coordinator, job, next.edge)
            .map(|_| ());
        if let Err(why) = may {
            drop(state);
            waiting.not_yet(format!(
                "what `{}` made for `{to}` of `{job}`: {why}",
                next.tensor.from
            ));
            continue;
        }
        state.unsent.pop_front();
        state.held.push_back(next.clone());
        let channel = state.channel;
        drop(state);
        let sent = sender
            .as_mut()
            .expect("opened above")
            .send_tensor(&next.tensor, &next.bytes);
        if let Err(e) = sent {
            let mut state = shared.lock();
            if state.channel == channel && state.ended.is_none() {
                state.ended = Some(e.to_string());
            }
        }
    }
}

/// How long an outbox waits before it tries again, doubling until the receiver takes something,
/// and what it said last of why, so that a wait that goes on is said once.
struct Waiting<'a> {
    me: &'a str,
    wait: Duration,
    said: String,
}

impl<'a> Waiting<'a> {
    fn new(me: &'a str) -> Waiting<'a> {
        Waiting {
            me,
            wait: REDIAL_FIRST,
            said: String::new(),
        }
    }

    /// Says `why` it holds what it holds, unless that was said last, and waits.
    fn not_yet(&mut self, why: String) {
        if why != self.said {
            say(
                self.me,
                format_args!("holds {why}: tries again in {:?}", self.wait),
            );
            self.said = why;
        }
        thread::sleep(self.wait);
        self.wait = (self.wait * 2).min(REDIAL);
    }

    /// The receiver took something: the next wait is the first again.
    fn taken(&mut self) {
        self.wait = REDIAL_FIRST;
        self.said.clear();
    }
}

/// Drops, and says, each tensor not yet sent whose edge what is placed here no longer sends to
/// `to`, or whose job's work here is no longer the submission `submission`.
fn drop_moved(context: &Context, state: &mut State, (job, submission): (&str, u64), to: &str) {
    let me = context.name.as_str();
    let placed = context.placed.lock().unwrap_or_else(|e| e.into_inner());
    state.unsent.retain(|h| {
        let why = if placed.submission(job) != Some(submission) {
            Some("the job's work here is no longer the submission it was made for".to_string())
        } else {
            match placed.goes_to(&context.coordinator, job, h.edge) {
                Ok(now) if now == to => None,
                Ok(now) => Some(format!("it goes to `{now}` now")),
                Err(why) => Some(why),
            }
        };
        match why {
            None => true,
            Some(why) => {
                say(
                    me,
                    format_args!(
                        "drops what `{}` made for {} at item {} of `{job}`, held for `{to}`: {why}",
                        h.tensor.from,
                        to_name(h.tensor.to.as_deref()),
                        h.tensor.step
                    ),
                );
                false
            }
        }
    });
}

/// Reads the receiver's counts on the channel `channel`, dropping from what is held each tensor a
/// count covers, until the channel ends or says what is not a count of what was sent: then the
/// outbox is told why, unless it has opened another channel since.
fn read_taken(shared: &Shared, channel: u64, mut receiver: TlsReceiver) {
    loop {
        let word = receiver.recv_word::<Taken>();
        let mut state = shared.lock();
        if state.channel != channel {
            return;
        }
        let why = match word {
            Ok(Taken { tensors }) => {
                let sent = state.taken + state.held.len() as u64;
                match tensors.checked_sub(state.taken) {
                    Some(n) if tensors <= sent => {
                        state.held.drain(..n as usize);
                        state.taken = tensors;
                        shared.changed.notify_all();
                        continue;
                    }
                    _ => format!(
                        "it said it took {tensors} tensors, after {}, of {sent} sent",
                        state.taken
                    ),
                }
            }
            Err(e) => e.to_string(),
        };
        if state.ended.is_none() {
            state.ended = Some(why);
        }
        shared.changed.notify_all();
        return;
    }
}
