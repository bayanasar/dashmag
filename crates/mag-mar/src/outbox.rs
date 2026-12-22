//! Sending what a part made to the member that runs the part it enters, or a result to the
//! coordinator, and holding it until that member says it has taken it (`mag_by::Taken`).
//!
//! A runner hands each tensor for another member to that member's outbox ([`Outbox::push`]). The
//! outbox sends them in order on the job's channel to it, opened when there is something to send,
//! and holds each until a count the receiver says covers it. A channel that ends first, refused at
//! its opening or on a tensor after the receiver's settle wait as what a word from the coordinator
//! could lift, or lost, is opened again after a wait that doubles from [`REDIAL_FIRST`] to
//! [`REDIAL`], as a fetch's does, and what it held is sent again in its order. It is held for as
//! long as what is placed on the sender sends that edge to that member ([`Placed::goes_to`]), and
//! sent only while that member is announced at the edge's level or above ([`Placed::may_send`]). A
//! tensor whose edge now goes to another member or to none, or whose job's work here is another
//! submission's, is dropped, and said: its item runs again from its first part when the
//! coordinator places the job again.
//!
//! Each tensor says the arrangement of the job's work its runner runs under (`mag_by::Work`'s
//! `arrangement`). A receiver counts one of its own arrangement for a part at once only if its
//! item is the one the job's runner there is on, or an earlier one, and one for a later item once
//! the runner reaches it ([`crate::work`]); its counts are always of the first tensors sent. A
//! runner hands on its items in order, so what an outbox holds uncounted is what its receiver
//! holds ahead of its runner, and the outbox's bound is the receiver's too. Once the job's work
//! here is under another arrangement, what the outbox holds is dropped: a receiver told it would
//! count and drop it, and its runner here is replaced. Not so what a learner made, or a copy that
//! shares the job's items: its runner runs on where it is ([`Placed::runs_through`]), and the
//! coordinator, which it goes to, takes it whatever its arrangement.
//!
//! A receiver says why it refuses a channel or a tensor before it closes the channel
//! (`mag_by::Refused`). A refusal a word from the coordinator could lift is waited out as a channel
//! ended is. One no word lifts, judged by the submission the runner runs, fails the part that made
//! the tensor refused, at its item ([`crate::work::Under::fail`]): the receiver says how many it
//! took on the channel before it, so the tensor named is that one, whatever it holds ahead of its
//! runner before it. The outbox drops all it holds and takes nothing more, and the coordinator ends
//! the job as failed, rather than the tensor being sent for ever.
//!
//! A count lost with its channel makes the receiver take a tensor twice: the coordinator counts a
//! result once, and a member counts at once, and drops, a tensor for a part its runner has taken
//! or holds already.

use std::collections::{BTreeSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

use mag_by::{Refused, Taken, Tensor};

use crate::member::{REDIAL, REDIAL_FIRST, say};
use crate::placed::{Placed, to_name};
use crate::work::{Context, LOOK, Under};
use crate::{Channel, Link, Receiver, Sender, TlsReceiver, TlsSender};

/// How many tensors an outbox holds, sent or not, before a runner that hands it another waits:
/// so that a member that cannot take them holds back the part that makes them, as a full socket
/// did. Enough that small tensors are not held back by the time a count takes to come back: a
/// copy on an Apple M5 makes 250 results of 4 KiB a second, and its counts came back over Wi-Fi
/// in 60 to 290 ms; at 16 the copy sent at most about 160 a second, and with the pauses its
/// device ran at a lower clock, its steps 2.5 times as long. Tensors larger than
/// [`WINDOW_BYTES`] over this are bounded by that.
pub(crate) const WINDOW: usize = 128;

/// How many bytes of tensors an outbox holds, sent or not, before a runner that hands it another
/// waits, whichever of this and [`WINDOW`] comes first: so that tensors of tens of MiB do not fill
/// a member's memory where a socket held a few MiB. A tensor larger than this is held alone.
pub(crate) const WINDOW_BYTES: usize = 64 << 20;

/// How long a runner that ends waits for its outboxes to have what they hold taken, and their
/// channels closed ([`close_all`]): long enough for a receiver that answers to count the last of
/// it, short enough that a receiver gone does not hold a member's notice or a runner replaced for
/// long.
pub(crate) const FLUSH: Duration = Duration::from_secs(1);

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
    /// Why the receiver refused, for good, a tensor sent on the current channel, and which one of
    /// those it holds, by its place among them, until the outbox has seen to it.
    refused: Option<(usize, String)>,
    /// The part that made what it held failed: it holds nothing, and is handed nothing more.
    failed: bool,
    /// Its thread has ended: all it was handed taken or dropped, and its channel closed.
    closed: bool,
}

/// Whether one more tensor, of `bytes` bytes, may be held uncounted beside `n` of `held` bytes:
/// `n` is fewer than [`WINDOW`], and with it they are no more than [`WINDOW_BYTES`]; or `n` is 0.
/// An outbox holds no more ([`State::has_room`]), and a receiver refuses a channel whose sender
/// sends more ([`crate::placed`]).
pub(crate) fn may_hold(n: usize, held: usize, bytes: usize) -> bool {
    n == 0 || (n < WINDOW && held + bytes <= WINDOW_BYTES)
}

impl State {
    /// Whether a tensor of `bytes` bytes may be handed to it now ([`may_hold`]).
    fn has_room(&self, bytes: usize) -> bool {
        let (n, held) = self
            .unsent
            .iter()
            .chain(&self.held)
            .fold((0, 0), |(n, held), h| (n + 1, held + h.bytes.len()));
        may_hold(n, held, bytes)
    }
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
    /// An outbox for what the runner of `job` that speaks under `under` sends to the member `to`.
    pub(crate) fn new(context: &Context, job: &str, under: &Arc<Under>, to: &str) -> Outbox {
        let shared = Arc::new(Shared {
            state: Mutex::new(State::default()),
            changed: Condvar::new(),
        });
        let (context, s, job, under, to) = (
            context.clone(),
            shared.clone(),
            job.to_string(),
            under.clone(),
            to.to_string(),
        );
        thread::spawn(move || keep(&context, s, (&job, &under), &to));
        Outbox { shared }
    }

    /// Hands it `tensor`, what the edge `edge` carries, to be sent; first waiting while it has no
    /// room for it ([`WINDOW`], [`WINDOW_BYTES`]), until `stop`: false then, and the tensor is not
    /// sent. A runner that stopped after its step still hands on what the step made, if there is
    /// room for it. False too once a refusal no word lifts failed the part: the runner stops.
    pub(crate) fn push(
        &self,
        edge: usize,
        tensor: Tensor,
        bytes: Vec<u8>,
        stop: &AtomicBool,
    ) -> bool {
        let mut state = self.shared.lock();
        loop {
            if state.failed {
                return false;
            }
            if state.has_room(bytes.len()) {
                break;
            }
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

    /// What it holds, to be asked on another thread, for as long as it is held or after.
    pub(crate) fn uncounted(&self) -> Uncounted {
        Uncounted(self.shared.clone())
    }
}

/// Hands each of `outboxes` nothing more, and waits until each has had all it was handed taken or
/// dropped and has closed its channel, or until `until`: so that the receiver finds the channel
/// closed, not cut by the sender's process ending. One not done by then goes on.
pub(crate) fn close_all(outboxes: impl IntoIterator<Item = Outbox>, until: Instant) {
    // Each dropped as it is taken, so that all of them finish at once.
    let all: Vec<Arc<Shared>> = outboxes.into_iter().map(|o| o.shared.clone()).collect();
    for shared in all {
        let mut state = shared.lock();
        while !state.closed {
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return;
            }
            state = shared
                .changed
                .wait_timeout(state, left.min(LOOK))
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }
}

/// What an outbox holds, for another thread than the one that hands it its tensors to ask
/// ([`Outbox::uncounted`]).
pub(crate) struct Uncounted(Arc<Shared>);

impl Uncounted {
    /// The item of each tensor the outbox holds: sent or not, not counted by the receiver, and not
    /// dropped. Of an item counted on a channel whose count was lost with it, too: it is sent
    /// again.
    pub(crate) fn items(&self) -> BTreeSet<u64> {
        let state = self.0.lock();
        let held = state.unsent.iter().chain(&state.held);
        held.map(|h| h.tensor.step).collect()
    }
}

impl Drop for Outbox {
    fn drop(&mut self) {
        self.shared.lock().done = true;
        self.shared.changed.notify_all();
    }
}

/// Sends what the outbox is handed to `to` and holds it until taken, opening the channel again
/// when it ends, until the runner is done with it and all it held is taken or dropped. A refusal
/// no word lifts fails the part that made what was refused, and the outbox holds nothing more.
fn keep(context: &Context, shared: Arc<Shared>, (job, under): (&str, &Under), to: &str) {
    let me = context.name.as_str();
    let submission = under.submission;
    let of = (job, submission);
    let mut sender: Option<TlsSender> = None;
    let mut waiting = Waiting::new(me);
    loop {
        let mut state = shared.lock();
        if let Some((at, reason)) = state.refused.take() {
            // Set only while the tensor refused is held, sent on the current channel and not
            // counted ([`read_taken`]), and looked at here before the channel's end is: that one
            // is named, whatever the receiver holds ahead of its runner before it.
            let Some(refused) = state.held.get(at).cloned() else {
                // Not so: the channel, whose reader is gone, has ended.
                state.ended = Some(reason);
                continue;
            };
            state.unsent.clear();
            state.held.clear();
            state.failed = true;
            state.channel += 1;
            state.ended = None;
            shared.changed.notify_all();
            drop(state);
            sender = None;
            let tensor = &refused.tensor;
            under.fail(
                context,
                job,
                &tensor.from,
                Some(tensor.step),
                format!(
                    "`{to}` refused what it made for {} at item {}: {reason}",
                    to_name(tensor.to.as_deref()),
                    tensor.step
                ),
            );
            continue;
        }
        // A channel ended: what it held and was not counted goes first again, in its order, after
        // a wait whenever anything is left to send, so that a receiver refusing every channel at
        // its opening is not dialled without pause.
        if let Some(why) = state.ended.take() {
            // A channel on which the receiver took something starts the waits again; one that
            // took nothing, refused or lost before a count, doubles them.
            if state.taken > 0 {
                waiting.taken();
            }
            sender = None;
            state.channel += 1;
            let held = std::mem::take(&mut state.held);
            for h in held.into_iter().rev() {
                state.unsent.push_front(h);
            }
            // What is no longer for `to` is dropped before it waits, not sent after.
            drop_moved(context, &mut state, of, to);
            shared.changed.notify_all();
            let n = state.unsent.len();
            drop(state);
            if n > 0 {
                waiting.not_yet(format!(
                    "{n} tensors of `{job}` for `{to}`: its channel ended before `{to}` said it took \
                     them ({why})"
                ));
            }
            continue;
        }
        drop_moved(context, &mut state, of, to);
        // Sent and not yet counted, and no longer for `to`: the channel is ended here, so that
        // what it held is dropped, rather than held while the receiver says nothing.
        if let Some(why) = no_longer_for(context, &state, of, to) {
            state.ended = Some(why);
            continue;
        }
        let Some(next) = state.unsent.front().cloned() else {
            if state.held.is_empty() && state.done {
                drop(state);
                if let Some(sender) = sender {
                    let _ = sender.close();
                }
                shared.lock().closed = true;
                shared.changed.notify_all();
                return;
            }
            let _ = shared.changed.wait_timeout(state, LOOK);
            continue;
        };
        // Looked at once, just before it is sent: what is placed here may have changed since.
        let (verdict, address) = {
            let placed = context.placed.lock().unwrap_or_else(|e| e.into_inner());
            (
                verdict(&placed, me, &context.coordinator, of, to, &next),
                crate::fetch::address(&context.peers, &placed, to),
            )
        };
        match verdict {
            Verdict::Send => {}
            Verdict::Drop(why) => {
                state.unsent.pop_front();
                say_dropped(me, (job, to), &next, &why);
                continue;
            }
            Verdict::Hold(why) => {
                drop(state);
                waiting.not_yet(format!(
                    "what `{}` made for `{to}` of `{job}`: {why}",
                    next.tensor.from
                ));
                continue;
            }
        }
        if sender.is_none() {
            let n = state.unsent.len();
            drop(state);
            let opened = match address {
                Some(address) => context
                    .link
                    .open(to, &address, job)
                    .map_err(|e| format!("its channel to `{to}` at {address} did not open ({e})")),
                None => Err(format!("`{to}` has no address")),
            };
            match opened {
                Ok(channel) => {
                    let (s, r) = channel.split();
                    let mut state = shared.lock();
                    state.taken = 0;
                    let (shared, channel) = (shared.clone(), state.channel);
                    let to = to.to_string();
                    thread::spawn(move || read_taken(&shared, channel, (&to, submission), r));
                    sender = Some(s);
                }
                Err(why) => waiting.not_yet(format!("{n} tensors of `{job}` for `{to}`: {why}")),
            }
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

/// What an outbox does with a tensor it holds for `to`, as what is placed here says now.
#[derive(Debug, PartialEq)]
enum Verdict {
    /// It sends it.
    Send,
    /// It holds it and looks again later, for why: `to` is not announced at the edge's level now.
    Hold(String),
    /// It drops it, for why: it is no longer for `to`, or no longer this member's to send.
    Drop(String),
}

/// What `me`, sending to `to` what a runner of `job`'s submission `submission` made, does with
/// `held` as `placed` says: drops it if the job's work here is another submission's, or another
/// arrangement's than it was made under (a receiver told it counts and drops the tensor, and one
/// not told runs the arrangement this member's runner was replaced from), if its item is no longer
/// pending (it has its result), if `me` no longer runs the part that made it (its receiver would
/// refuse it as not from that part's member), or if its edge goes to another member or to none;
/// holds it while `to` may not be sent it ([`Placed::may_send`]); and otherwise sends it. What a
/// learner made, or a copy that shares the job's items, is not judged by its arrangement
/// ([`Placed::runs_through`]), nor a learner's by its item.
fn verdict(
    placed: &Placed,
    me: &str,
    coordinator: &str,
    (job, submission): (&str, u64),
    to: &str,
    held: &Held,
) -> Verdict {
    let Some(work) = placed.work(job).filter(|w| w.submission == submission) else {
        return Verdict::Drop(
            "the job's work here is no longer the submission it was made for".into(),
        );
    };
    let made_under = held.tensor.arrangement;
    if work.arrangement != made_under && !placed.runs_through(job, &held.tensor.from) {
        return Verdict::Drop(format!(
            "the job's work here is now under its arrangement {}, and it was made under \
             {made_under}",
            work.arrangement
        ));
    }
    // The pending items are in order, as the coordinator says them. A learner's versions and its
    // state are at its steps, which they do not judge ([`crate::rollouts`]).
    let learner = crate::rollouts::learner_edge(&work.graph, held.edge);
    let step = held.tensor.step;
    if work.pending.binary_search(&step).is_err() && !learner {
        return Verdict::Drop(format!("item {step} is no longer pending"));
    }
    let from = &held.tensor.from;
    if !placed.makes(job, from, me) {
        return Verdict::Drop(format!("the part `{from}` no longer runs here"));
    }
    match placed.goes_to(coordinator, job, held.edge) {
        Ok(now) if now == to => {}
        Ok(now) => return Verdict::Drop(format!("it goes to `{now}` now")),
        Err(why) => return Verdict::Drop(why),
    }
    match placed.may_send(me, coordinator, job, held.edge) {
        Ok(_) => Verdict::Send,
        Err(why) => Verdict::Hold(why),
    }
}

/// Says that `me` drops `held`, which it held for `to`, and why.
fn say_dropped(me: &str, (job, to): (&str, &str), held: &Held, why: &str) {
    say(
        me,
        format_args!(
            "drops what `{}` made for {} at item {} of `{job}`, held for `{to}`: {why}",
            held.tensor.from,
            to_name(held.tensor.to.as_deref()),
            held.tensor.step
        ),
    );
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

    /// Says `why` it holds what it holds and how long it waits, unless that was said last, and
    /// waits.
    fn not_yet(&mut self, why: String) {
        let said = format!("holds {why}: tries again in {:?}", self.wait);
        if said != self.said {
            say(self.me, &said);
            self.said = said;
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

/// Why some tensor sent on the current channel and not yet counted is no longer for `to`, as
/// [`verdict`] says: none if all of them still are.
fn no_longer_for(context: &Context, state: &State, of: (&str, u64), to: &str) -> Option<String> {
    let me = context.name.as_str();
    let placed = context.placed.lock().unwrap_or_else(|e| e.into_inner());
    state.held.iter().find_map(
        |h| match verdict(&placed, me, &context.coordinator, of, to, h) {
            Verdict::Drop(why) => Some(format!("what it held is no longer for `{to}`: {why}")),
            Verdict::Send | Verdict::Hold(_) => None,
        },
    )
}

/// Drops, and says, each tensor not yet sent that [`verdict`] drops, as what is placed here says.
fn drop_moved(context: &Context, state: &mut State, of: (&str, u64), to: &str) {
    let me = context.name.as_str();
    let placed = context.placed.lock().unwrap_or_else(|e| e.into_inner());
    state.unsent.retain(
        |h| match verdict(&placed, me, &context.coordinator, of, to, h) {
            Verdict::Drop(why) => {
                say_dropped(me, (of.0, to), h, &why);
                false
            }
            Verdict::Send | Verdict::Hold(_) => true,
        },
    );
}

/// What a receiver says on a job's channel opened to it.
#[derive(Debug, PartialEq)]
enum Said {
    /// How many tensors it has taken on the channel.
    Taken(u64),
    /// Why it refused the channel, or the tensor sent next on it, before it closes it.
    Refused(Refused),
}

/// The receiver's next word on a channel: a count, or a refusal; why not, if it said neither or
/// the channel ended.
fn hear(receiver: &mut TlsReceiver) -> Result<Said, String> {
    let word = receiver
        .recv_word::<serde_json::Value>()
        .map_err(|e| e.to_string())?;
    if let Ok(Taken { tensors }) = serde_json::from_value(word.clone()) {
        return Ok(Said::Taken(tensors));
    }
    serde_json::from_value(word)
        .map(Said::Refused)
        .map_err(|_| "it said what is neither a count nor a refusal".into())
}

/// Whether `refused` fails the part that made what was refused, for the runner of the submission
/// `submission`: no word from the coordinator lifts it, and it was judged by that submission's
/// work. A receiver told of a new submission later than the sender judges by the old one's graph.
fn for_good(refused: &Refused, submission: u64) -> bool {
    !refused.until_told && refused.submission == Some(submission)
}

/// Reads the receiver's counts on the channel `channel`, dropping from what is held each tensor a
/// count covers, until the channel ends, the receiver refuses, or it says what is not a count of
/// what was sent: then the outbox is told why, unless it has opened another channel since. A
/// refusal no word lifts, for the submission `submission`, of a tensor sent on the channel and not
/// counted, is told as one: the outbox fails the part.
fn read_taken(
    shared: &Shared,
    channel: u64,
    (to, submission): (&str, u64),
    mut receiver: TlsReceiver,
) {
    loop {
        let word = hear(&mut receiver);
        let mut state = shared.lock();
        // A channel the outbox has seen end, and replaced: what it held goes again on the new
        // one, where a refusal no word lifts is said again of the same tensor.
        if state.channel != channel {
            return;
        }
        let why = match word {
            Ok(Said::Taken(tensors)) => {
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
            // Of the tensor sent after the `taken` it took: one sent on the channel and not
            // counted, since the receiver takes them in the order they were sent and counts the
            // first of them. Of none of those, it is no refusal of what was sent.
            Ok(Said::Refused(refused)) if for_good(&refused, submission) => {
                let at = refused
                    .taken
                    .and_then(|taken| taken.checked_sub(state.taken))
                    .and_then(|at| usize::try_from(at).ok())
                    .filter(|&at| at < state.held.len());
                match at {
                    Some(at) => {
                        state.refused = Some((at, refused.reason));
                        shared.changed.notify_all();
                        return;
                    }
                    None => format!(
                        "it refused for good what is not a tensor sent on the channel and not \
                         counted: {}",
                        refused.reason
                    ),
                }
            }
            Ok(Said::Refused(Refused {
                reason, until_told, ..
            })) => format!(
                "`{to}` refused it {}: {reason}",
                if until_told {
                    "until it is told otherwise"
                } else {
                    "as another submission's work"
                }
            ),
            Err(e) => e,
        };
        if state.ended.is_none() {
            state.ended = Some(why);
        }
        shared.changed.notify_all();
        return;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timed::HUNG;
    use mag_by::{Announced, Arrangement, DeviceId, Dtype, Place, Trust, Work};
    use std::sync::mpsc;

    fn on(member: &str) -> Place {
        Place::On(DeviceId {
            member: member.into(),
            index: 0,
        })
    }

    /// `tally`'s submission 1, its input kept at `site`: `a` on `places[0]`, then `b` on
    /// `places[1]`, whose output is the result. Every member announced at `server`'s `trust`.
    fn placed(places: [Place; 2], trust: Trust) -> Placed {
        let part = |name: &str| {
            serde_json::json!({ "name": name, "unit": { "name": "sum", "version": 1 },
                "mark": "atomic", "step": "item", "memory_bytes": 1, "weights": [],
                "tolerance": "exact" })
        };
        let edge = |from: &str, to: Option<&str>| match to {
            Some(to) => serde_json::json!({ "from": from, "to": to, "dtype": "f32", "bytes": 4 }),
            None => serde_json::json!({ "from": from, "dtype": "f32", "bytes": 4 }),
        };
        let graph = serde_json::from_value(serde_json::json!({
            "job": { "name": "tally", "priority": 1 },
            "inputs": [{ "name": "numbers", "bytes": 4, "keep": "site" }],
            "parts": [part("a"), part("b")],
            "edges": [edge("numbers", Some("a")), edge("a", Some("b")), edge("b", None)]
        }))
        .unwrap();
        let announced = |member: &str| Announced {
            member: member.into(),
            address: None,
            serial: "01".into(),
            trust,
        };
        Placed {
            jobs: vec![Arrangement {
                job: "tally".into(),
                places: places.into(),
                counts: Vec::new(),
            }],
            peers: vec![announced("server"), announced("workstation")],
            blobs: vec![],
            work: vec![Work {
                submission: 1,
                arrangement: 3,
                graph,
                items: vec![],
                pending: vec![0, 1, 2],
                service: false,
                interactive: vec![],
            }],
        }
    }

    /// What `a` made for `b` at item 0: the edge 1.
    fn from_a() -> Held {
        Held {
            edge: 1,
            tensor: Tensor {
                from: "a".into(),
                to: Some("b".into()),
                step: 0,
                arrangement: 3,
                dtype: Dtype::F32,
                shape: vec![1],
                bytes: 4,
            },
            bytes: vec![0; 4],
        }
    }

    /// The verdict on [`from_a`], made by the runner of the arrangement 3 of `tally`'s submission
    /// `submission`, for `to`.
    fn of(placed: &Placed, submission: u64, to: &str) -> Verdict {
        under(placed, (submission, 3), to)
    }

    /// The verdict on [`from_a`], made by the runner of the arrangement `under.1` of `tally`'s
    /// submission `under.0`, for `to`.
    fn under(placed: &Placed, (submission, arrangement): (u64, u64), to: &str) -> Verdict {
        let mut held = from_a();
        held.tensor.arrangement = arrangement;
        verdict(
            placed,
            "laptop",
            "workstation",
            ("tally", submission),
            to,
            &held,
        )
    }

    #[test]
    fn a_tensor_is_sent_while_its_edge_goes_to_its_receiver_at_a_level_it_may_be_sent() {
        let now = placed([on("laptop"), on("server")], Trust::Site);
        assert_eq!(of(&now, 1, "server"), Verdict::Send);
        // Its receiver announced below the edge's level: held, not sent, not dropped.
        let lowered = placed([on("laptop"), on("server")], Trust::Outside);
        assert!(matches!(of(&lowered, 1, "server"), Verdict::Hold(why) if why.contains("below")));
    }

    /// An outbox with no thread to send what it holds: what a test hands it stays there until
    /// the test takes it out, as a receiver's count would.
    fn idle() -> Arc<Outbox> {
        Arc::new(Outbox {
            shared: Arc::new(Shared {
                state: Mutex::new(State::default()),
                changed: Condvar::new(),
            }),
        })
    }

    /// What `a` made for `b` at item 0, of `bytes` bytes.
    fn of_bytes(bytes: usize) -> (Tensor, Vec<u8>) {
        let tensor = Tensor {
            shape: vec![bytes as u64],
            bytes: bytes as u64,
            dtype: Dtype::U8,
            ..from_a().tensor
        };
        (tensor, vec![0; bytes])
    }

    /// Hands `outbox` a tensor of `bytes` bytes on a thread of its own: what `push` gave, once
    /// it returns.
    fn pushing(outbox: &Arc<Outbox>, bytes: usize) -> mpsc::Receiver<bool> {
        let (tx, rx) = mpsc::channel();
        let outbox = outbox.clone();
        thread::spawn(move || {
            let (tensor, bytes) = of_bytes(bytes);
            let _ = tx.send(outbox.push(1, tensor, bytes, &AtomicBool::new(false)));
        });
        rx
    }

    /// The tensor held longest is counted by its receiver.
    fn count_one(outbox: &Outbox) {
        outbox.shared.lock().unsent.pop_front();
        outbox.shared.changed.notify_all();
    }

    const MIB: usize = 1 << 20;

    #[test]
    fn an_outbox_holds_at_most_64_mib_of_tensors_and_one_larger_alone() {
        let outbox = idle();
        // The first of 40 MiB is held at once; the second waits, 80 MiB being more than an
        // outbox holds, until the first is counted.
        assert_eq!(pushing(&outbox, 40 * MIB).recv_timeout(HUNG), Ok(true));
        let second = pushing(&outbox, 40 * MIB);
        assert!(second.recv_timeout(Duration::from_millis(300)).is_err());
        count_one(&outbox);
        assert_eq!(second.recv_timeout(HUNG), Ok(true));
        // 24 MiB more fits beside it, to the byte; one byte past that does not.
        assert_eq!(pushing(&outbox, 24 * MIB).recv_timeout(HUNG), Ok(true));
        let past = pushing(&outbox, 1);
        assert!(past.recv_timeout(Duration::from_millis(300)).is_err());
        count_one(&outbox);
        count_one(&outbox);
        assert_eq!(past.recv_timeout(HUNG), Ok(true));
        count_one(&outbox);
        // A tensor larger than the bound is held alone: at once to an outbox that holds none,
        // and nothing beside it.
        assert_eq!(WINDOW_BYTES, 64 * MIB);
        assert_eq!(pushing(&outbox, 65 * MIB).recv_timeout(HUNG), Ok(true));
        let behind = pushing(&outbox, 1);
        assert!(behind.recv_timeout(Duration::from_millis(300)).is_err());
        count_one(&outbox);
        assert_eq!(behind.recv_timeout(HUNG), Ok(true));
    }

    #[test]
    fn an_outbox_holds_at_most_128_tensors() {
        let outbox = idle();
        assert_eq!(WINDOW, 128);
        for _ in 0..WINDOW {
            assert_eq!(pushing(&outbox, 4).recv_timeout(HUNG), Ok(true));
        }
        let next = pushing(&outbox, 4);
        assert!(next.recv_timeout(Duration::from_millis(300)).is_err());
        count_one(&outbox);
        assert_eq!(next.recv_timeout(HUNG), Ok(true));
    }

    #[test]
    fn an_outbox_whose_part_failed_is_handed_nothing_more() {
        let outbox = idle();
        outbox.shared.lock().failed = true;
        assert_eq!(pushing(&outbox, 4).recv_timeout(HUNG), Ok(false));
        assert!(outbox.shared.lock().unsent.is_empty());
    }

    /// A channel's two ends, the server's and the laptop's, on certificates of one pool.
    fn ends() -> (crate::TlsChannel, crate::TlsChannel) {
        let pool = crate::issue::Authority::new(1).unwrap();
        let credentials = |member: &str| {
            let issued = pool.issue(member, 1).unwrap();
            crate::Credentials::from_pem(
                member,
                pool.certificate(),
                &issued.certificate,
                &issued.key,
            )
            .unwrap()
        };
        let server = crate::TlsLink::bind(credentials("server"), "127.0.0.1:0").unwrap();
        let laptop = crate::TlsLink::new(credentials("laptop")).unwrap();
        let at = server.local_addr().unwrap().to_string();
        let dialling = thread::spawn(move || laptop.open("server", &at, "j").unwrap());
        let accepted = server.accept(&["laptop"]).unwrap();
        (accepted, dialling.join().unwrap())
    }

    /// The items of what an outbox holds, sent and not sent yet: each until its receiver has
    /// counted all that was made at it.
    #[test]
    fn an_outbox_says_the_items_its_receiver_has_not_counted() {
        let outbox = idle();
        let uncounted = outbox.uncounted();
        assert_eq!(uncounted.items(), BTreeSet::new());
        let at = |step| {
            let mut held = from_a();
            held.tensor.step = step;
            Arc::new(held)
        };
        {
            // Two results of item 4, on two edges.
            let mut state = outbox.shared.lock();
            state.held.extend([3, 4, 4].map(at));
            state.unsent.extend([6, 7].map(at));
        }
        let (mut server, laptop) = ends();
        let (_sending, receiving) = laptop.split();
        let shared = outbox.shared.clone();
        thread::spawn(move || read_taken(&shared, 0, ("server", 1), receiving));
        for (taken, left) in [(1, vec![4, 6, 7]), (2, vec![4, 6, 7]), (3, vec![6, 7])] {
            server.send_word(&Taken { tensors: taken }).unwrap();
            let mut state = outbox.shared.lock();
            while state.taken < taken {
                state = outbox.shared.changed.wait(state).unwrap();
            }
            drop(state);
            assert_eq!(uncounted.items(), BTreeSet::from_iter(left));
        }
    }

    #[test]
    fn a_refusal_for_good_names_the_tensor_sent_after_those_it_says_it_took() {
        // Five sent on the channel, the first two counted: the refusal of the one after the
        // four taken is of the third held, whatever the receiver holds ahead before it.
        let refusal = |taken| Refused {
            reason: "it is F16 of 2 bytes, and the edge carries F32 of 4".into(),
            until_told: false,
            submission: Some(1),
            taken,
        };
        for (taken, at) in [
            (Some(4), Some(2)),
            (Some(2), Some(0)),
            // Of none held: one counted, one past what was sent, or no tensor at all.
            (Some(1), None),
            (Some(5), None),
            (None, None),
        ] {
            let (mut server, laptop) = ends();
            let (_sending, receiving) = laptop.split();
            let shared = Arc::new(Shared {
                state: Mutex::new(State::default()),
                changed: Condvar::new(),
            });
            {
                let mut state = shared.lock();
                state.taken = 2;
                for _ in 0..3 {
                    state.held.push_back(Arc::new(from_a()));
                }
            }
            let reading = {
                let shared = shared.clone();
                thread::spawn(move || read_taken(&shared, 0, ("server", 1), receiving))
            };
            let refusal = refusal(taken);
            server.send_word(&refusal).unwrap();
            reading.join().unwrap();
            let state = shared.lock();
            match at {
                // The outbox fails the part that made that one.
                Some(at) => {
                    assert_eq!(
                        state.refused,
                        Some((at, refusal.reason.clone())),
                        "{taken:?}"
                    );
                    assert_eq!(state.ended, None);
                }
                // No tensor sent is not counted is named: the channel ends, and nothing fails.
                None => {
                    assert_eq!(state.refused, None, "{taken:?}");
                    let ended = state.ended.as_deref().unwrap();
                    assert!(
                        ended.contains("what is not a tensor sent on the channel and not counted"),
                        "{ended}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_refusal_for_good_judged_by_another_submission_ends_the_channel_and_fails_nothing() {
        // No word lifts it, but the receiver judged by submission 2, and the outbox's runner
        // runs submission 1: the receiver was told of a submission the runner was not.
        let refusal = Refused {
            reason: "the job `tally` has no edge from `a` to `b`".into(),
            until_told: false,
            submission: Some(2),
            taken: Some(0),
        };
        let (mut server, laptop) = ends();
        let (_sending, receiving) = laptop.split();
        let shared = Arc::new(Shared {
            state: Mutex::new(State::default()),
            changed: Condvar::new(),
        });
        shared.lock().held.push_back(Arc::new(from_a()));
        let reading = {
            let shared = shared.clone();
            thread::spawn(move || read_taken(&shared, 0, ("server", 1), receiving))
        };
        server.send_word(&refusal).unwrap();
        reading.join().unwrap();
        // The channel ends, and what it held is sent again; the part does not fail.
        let state = shared.lock();
        assert_eq!(state.refused, None);
        let ended = state.ended.as_deref().unwrap();
        assert!(ended.contains("as another submission's work"), "{ended}");
        assert!(ended.contains(&refusal.reason), "{ended}");
    }

    #[test]
    fn a_refusal_fails_the_part_only_if_no_word_lifts_it_judged_by_the_runners_submission() {
        let refused = |until_told, submission| Refused {
            reason: "it is F32 of 4 bytes, and the edge carries F32 of 8".into(),
            until_told,
            submission,
            taken: Some(0),
        };
        assert!(for_good(&refused(false, Some(1)), 1));
        // A word from the coordinator could lift it: sent again.
        assert!(!for_good(&refused(true, Some(1)), 1));
        // Judged by another submission's work, or by none: the receiver was not yet told the
        // runner's, and is sent it again.
        assert!(!for_good(&refused(false, Some(2)), 1));
        assert!(!for_good(&refused(false, None), 1));
    }

    #[test]
    fn a_tensor_no_longer_for_its_receiver_or_no_longer_this_members_is_dropped() {
        let drop = |v: Verdict| match v {
            Verdict::Drop(why) => why,
            other => panic!("{other:?}"),
        };
        let now = placed([on("laptop"), on("server")], Trust::Site);
        // Another submission's work now, or another arrangement's.
        assert!(drop(of(&now, 2, "server")).contains("no longer the submission"));
        assert_eq!(
            drop(under(&now, (1, 2), "server")),
            "the job's work here is now under its arrangement 3, and it was made under 2"
        );
        // Its edge goes to another member, or to none while its part waits.
        assert_eq!(drop(of(&now, 1, "workstation")), "it goes to `server` now");
        let waits = placed([on("laptop"), Place::Waiting], Trust::Site);
        assert!(drop(of(&waits, 1, "server")).contains("waits"));
        // Its item has its result now, and is no longer pending.
        let mut done = now.clone();
        done.work[0].pending = vec![1, 2];
        assert_eq!(drop(of(&done, 1, "server")), "item 0 is no longer pending");
        // The part that made it moved off this member: its receiver would refuse it.
        let moved = placed([on("phone"), on("server")], Trust::Site);
        assert_eq!(
            drop(of(&moved, 1, "server")),
            "the part `a` no longer runs here"
        );
    }

    /// What a copy that shares the job's items made before a new arrangement, or before its member
    /// was told of it, is sent after it, while the copy's part runs here still: its runner runs on
    /// through it, and the item is run once.
    #[test]
    fn what_a_copy_that_shares_the_items_made_is_sent_under_a_later_arrangement() {
        let copies = |members: &[&str]| {
            let on = members.iter().map(|m| DeviceId {
                member: (*m).into(),
                index: 0,
            });
            Place::Copies(on.collect())
        };
        // `a`'s output the job's result: nothing joins its copies to another part.
        let now = |members: &[&str]| {
            let mut now = placed([copies(members), on("server")], Trust::Site);
            now.work[0].graph.edges[1].to = None;
            now
        };
        let both = now(&["laptop", "server"]);
        assert_eq!(under(&both, (1, 2), "workstation"), Verdict::Send);
        // Its item's result came from another copy, before the arrangement was made.
        let mut has = now(&["laptop", "server"]);
        has.work[0].pending = vec![1, 2];
        let of = under(&has, (1, 2), "workstation");
        assert!(matches!(of, Verdict::Drop(why) if why.contains("item 0 is no longer pending")));
        // Its copy taken off: not this member's to send.
        let of = under(&now(&["server"]), (1, 2), "workstation");
        assert!(matches!(of, Verdict::Drop(why) if why.contains("no longer runs here")));
        // Of another submission.
        let of = under(&both, (2, 2), "workstation");
        assert!(matches!(of, Verdict::Drop(why) if why.contains("submission")));
        // With an edge to another part, whose runner is another one's now, it is dropped.
        let joined = placed([copies(&["laptop", "server"]), on("server")], Trust::Site);
        let of = under(&joined, (1, 2), "server");
        assert!(matches!(of, Verdict::Drop(why) if why.contains("made under 2")));
    }
}
