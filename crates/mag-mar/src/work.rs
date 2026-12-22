//! Running the parts placed on a member: each job's work ([`mag_by::Work`]), one item at a time.
//!
//! For each job with a part this member runs ([`Placed::runs`]), a runner works through the job's
//! pending items in order, on a thread of its own. At each item it runs this member's parts in the
//! order of the job's edges ([`order`]): a part's inputs, in the order of its edges in, are the
//! item of each input it reads, from this member's store, and what the parts before it made for
//! the same item, made here or sent from the member that runs that part; its outputs, in the order
//! of its edges out, go to the part each enters, here or on the job's channel to the member that
//! runs it, and a result goes to the coordinator. A member sends only as [`Placed::may_send`]
//! allows when it sends: to itself, or to a member announced at the edge's level or above. What it
//! sends another member is held until that member says it took it ([`crate::outbox`]). Each
//! step it says how long it took ([`Control::Stepped`]). A part that fails, its unit not made,
//! refusing a step or panicking ([`caught`]), its outputs not what its edges carry, or an item it
//! reads unreadable or not kept, its member's disk full ([`held`]), stops the runner, and the
//! member says why ([`Control::Failed`]): the coordinator ends the job as failed.
//!
//! What other members send this member's parts waits in a mailbox ([`Mailbox`]) until a part
//! takes it: one for each arrangement of a job's work ([`Work::arrangement`]), which only that
//! arrangement's runner takes from. A tensor for a part is judged by the arrangement it was made
//! under ([`crate::placed::judge`]): one made under an earlier arrangement than this member's is
//! counted at once and dropped, and one made under a later one, this member not told it yet, is
//! refused until it is, the sender sending it again. Of its own arrangement, it is counted on its
//! channel (`mag_by::Taken`) at once only if its item is the one the runner is on, or an earlier
//! one; one for a later item is kept uncounted until the runner reaches that item. So what a
//! member holds ahead of its runner is bounded by its senders' outboxes, each holding 128 tensors
//! or 64 MiB, a larger tensor alone, a channel on which more is sent uncounted being refused for
//! good ([`crate::placed`]), and nothing the item at hand needs is held back, however large.
//!
//! Within one arrangement a runner only goes forward: a tensor for an item it passed or already
//! took, or one already held, was sent again after a count was lost, and is counted (as the one
//! held is, if one is held) and dropped at once.
//!
//! When the coordinator says a job's arrangement changed, or its submission, its runner stops at
//! its next step boundary, its mailbox is closed, so that what it kept uncounted is counted and
//! dropped, and a new runner starts on the items the coordinator now says are pending, at the
//! first of them, taking from the new arrangement's mailbox. What the members upstream sent for
//! the new arrangement before this member was told was refused until it was, and is sent again.
//! A job no longer placed here loses its runner and its mailbox the same way. The member does not
//! wait for the step to end: a new runner does, before it begins, on its own thread.
//!
//! A part placed as copies whose every edge in is from an input and every edge out is a result
//! ([`mag_by::Graph::shares`]) is not the job's runner's: its copies share the job's items. Each
//! copy on this member's devices has a runner of its own, which pulls batches of items from the
//! coordinator and runs each in increasing order ([`run_copy`]); the coordinator keeps the queue
//! ([`crate::queue`]). A copy's runner is replaced, as a job's is, when the job's submission
//! changes, and stays through an arrangement that leaves the copy on its device ([`copy_stays`]):
//! the item it runs ends and its result counts, and what it says from then on it says under that
//! arrangement ([`Under`]). A part placed as copies with an edge from or to another part runs on
//! its first copy, through every item, in the job's runner.
//!
//! A loop's source, a replicable part whose results an atomic learner takes K at a time (M-2,
//! [`crate::rollouts`]), runs as such copies do, one item at a time, and its results go to the
//! coordinator, which holds them for the learner. The learner runs in a runner of its own
//! ([`run_learner`]): it pulls, and is given the K results its step takes as one blob, which it
//! fetches by hash; each step it sends the weight's next version on its `version_of` edge, and
//! its result for each item it took, and its last step its state. A copy runs each item under
//! the latest version of its weight it has held for [`crate::rollouts::VERSION_LAG`], taking it
//! at the item's boundary ([`Unit::weight`]) and saying it in its step ([`Control::Stepped`]),
//! and drops the versions too old for a result made under them to be taken. Each step of a job
//! that states a seed is told its item's first ([`Unit::seed`]). A learner's runner stays through
//! an arrangement that moves only the copies.
//!
//! Not built yet: moving a part with its state.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use mag_by::{Control, DeviceId, Dtype, Graph, Peer, Place, Runs, Tensor, Work};

use crate::TlsLink;
use crate::member::say;
use crate::outbox::{FLUSH, Outbox, close_all};
use crate::placed::{Arrived, Deliver, Placed, to_name};
use crate::store::Store;
use crate::unit::{HostTensor, Registry, Unit, Value, Weight};

/// How often a runner that waits, for a blob to be fetched, a tensor to come or a member to send
/// to, looks again, and whether it is to stop.
pub(crate) const LOOK: Duration = Duration::from_millis(50);

/// How long a runner waits before it looks again where to send what a part made, while it may not.
const RESEND: Duration = Duration::from_millis(250);

/// The order a step runs a job's parts in, by their index in the graph: each after every part
/// with an edge into it, a back part after its forward part (`mag_by::Part::with`), and otherwise
/// in the graph's order. Or why the job cannot be run so: its loop is one not built
/// ([`crate::rollouts::refused`]), its edges between parts make a cycle, two edges join the same
/// two parts, it has no result but its states (a back part's state edge is no item's:
/// [`Graph::is_state`]), or its inputs have different numbers of items (`items`, each input's
/// count, if known). What a loop's source sends on its `take` edge is its result, written as the
/// learner takes it, so a learner need have none. A learner's state edge and its edge of a
/// weight's versions ([`mag_by::Edge::version_of`]) carry no item's result, and leave it beside
/// its result: they are not two edges to the same place, as a tensor on each is told from the
/// other by its dtype ([`edge_of`]).
pub fn order(graph: &Graph, items: Option<&[usize]>) -> Result<Vec<usize>, String> {
    if let Some(why) = crate::rollouts::refused(graph) {
        return Err(format!("has a loop that is not run: {why}"));
    }
    let index = |name: &str| graph.parts.iter().position(|p| p.name == name);
    let mut pairs = BTreeSet::new();
    let mut results = BTreeSet::new();
    let mut before: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); graph.parts.len()];
    for (k, edge) in graph.edges.iter().enumerate() {
        let pair = (edge.from.as_str(), edge.to.as_deref());
        let beside = edge.version_of.is_some()
            || (graph.is_state(k) && crate::rollouts::learner_edge(graph, k));
        if !beside && !pairs.insert(pair) {
            return Err(format!(
                "two edges go from `{}` to {}",
                edge.from,
                to_name(edge.to.as_deref())
            ));
        }
        match (&edge.to, index(&edge.from)) {
            (None, Some(_)) if graph.is_state(k) || edge.version_of.is_some() => {}
            (None, Some(from)) => {
                results.insert(from);
            }
            (None, None) => {
                return Err(format!(
                    "the input `{}` is a result as it is, which no part computes",
                    edge.from
                ));
            }
            (Some(to), Some(from)) => {
                if edge.take.is_some() {
                    results.insert(from);
                }
                if let Some(to) = index(to) {
                    before[to].insert(from);
                }
            }
            (Some(_), None) => {}
        }
    }
    if results.is_empty() {
        return Err("it has no result, so no item would ever be done".into());
    }
    // A back part steps back the item its forward part just ran.
    for (b, part) in graph.parts.iter().enumerate() {
        if let Some(f) = part.with.as_deref().and_then(index) {
            before[b].insert(f);
        }
    }
    if let Some(counts) = items
        && counts.windows(2).any(|w| w[0] != w[1])
    {
        return Err(format!(
            "its inputs have different numbers of items, {counts:?}; a step takes one item of \
             each"
        ));
    }
    let mut order = Vec::with_capacity(graph.parts.len());
    let mut done = vec![false; graph.parts.len()];
    while order.len() < graph.parts.len() {
        let next = (0..graph.parts.len())
            .find(|&p| !done[p] && before[p].iter().all(|&b| done[b]))
            .ok_or_else(|| {
                let left: Vec<&str> = (0..graph.parts.len())
                    .filter(|&p| !done[p])
                    .map(|p| graph.parts[p].name.as_str())
                    .collect();
                format!("the edges between the parts {left:?} make a cycle")
            })?;
        done[next] = true;
        order.push(next);
    }
    Ok(order)
}

/// The bytes of one element of `dtype`; opaque bytes are counted one by one.
pub(crate) fn element_bytes(dtype: Dtype) -> u64 {
    match dtype {
        Dtype::F64 | Dtype::I64 => 8,
        Dtype::F32 | Dtype::I32 => 4,
        Dtype::Bf16 | Dtype::F16 => 2,
        Dtype::I8 | Dtype::U8 | Dtype::Bool | Dtype::Bytes => 1,
    }
}

/// Why a part's output `value` is not what `edge` carries: its dtype or size, or a shape that
/// does not fill its bytes, which is how a result is written out at the door. A value on the
/// device is judged by its dtype and shape, its elements not read.
fn output_refused(value: &Value, edge: &mag_by::Edge) -> Option<String> {
    // Of one variant in a build without a backend, of two with one.
    #[allow(clippy::infallible_destructuring_match)]
    let value = match value {
        Value::Host(t) => t,
        #[cfg(any(feature = "flex", feature = "cuda", feature = "rocm", feature = "mlx"))]
        Value::Device(t) => {
            let shape = t.shape();
            return match t.dtype() {
                Some(dtype) if dtype == edge.dtype => {
                    (!crate::tensors::fills(dtype, &shape, edge.bytes)).then(|| {
                        format!(
                            "it made {dtype:?} of shape {shape:?} for {}, which is not {} bytes",
                            to_name(edge.to.as_deref()),
                            edge.bytes
                        )
                    })
                }
                _ => Some(format!(
                    "it made {:?} on the device for {}, and the edge carries {:?}",
                    t.0.dtype(),
                    to_name(edge.to.as_deref()),
                    edge.dtype
                )),
            };
        }
    };
    if value.dtype != edge.dtype || value.bytes.len() as u64 != edge.bytes {
        return Some(format!(
            "it made {:?} of {} bytes for {}, and the edge carries {:?} of {}",
            value.dtype,
            value.bytes.len(),
            to_name(edge.to.as_deref()),
            edge.dtype,
            edge.bytes
        ));
    }
    if !crate::tensors::fills(value.dtype, &value.shape, edge.bytes) {
        return Some(format!(
            "it made {:?} of shape {:?} for {}, which is not {} bytes",
            value.dtype,
            value.shape,
            to_name(edge.to.as_deref()),
            edge.bytes
        ));
    }
    None
}

/// A tensor in a mailbox, by the part it comes from, the part it enters and its item.
type Key = (String, String, u64);

/// What has come on this member for the parts of one arrangement of a job's work, and how far
/// its runner is.
///
/// What has not been taken yet waits in `values`, each tensor by the part it comes from, the part
/// it enters and its item. The item the runner is on is `reached`: its first pending item before
/// it runs one, `u64::MAX` once it has run them all. A tensor put here is counted on its channel
/// ([`Count`]) at once if its item is `reached` or an earlier one; one for a later item is kept,
/// uncounted, until the runner reaches its item, so that what a member holds ahead of its runner
/// is bounded by its senders' outboxes ([`crate::outbox`]), and nothing the item at hand needs is
/// held back.
///
/// The runner only goes forward: a tensor for an item it has passed, one it has already taken at
/// the item it is on, and one already held, is one sent again after a count was lost. It is
/// counted at once, or, one held for a later item, as the one held is, and dropped
/// ([`Mailbox::put`]).
///
/// A service's mailbox is by arrival (`arrival`): its runner takes items in no order known
/// ahead, interactive ones first on the member that reads the job's inputs, and those after it in
/// the order their values came ([`Mailbox::next_come`]). An item it has passed is one it has
/// finished, and `reached` is the item it is on, `u64::MAX` before its first; what is held for
/// any other item is kept, uncounted, until its runner is on it.
pub(crate) struct Mailbox {
    held: Mutex<Held>,
    ready: Condvar,
    /// The item its runner is on, read by the counters of the channels its tensors came on
    /// without the lock ([`Count::due`]).
    reached: AtomicU64,
    /// Its arrangement is no longer this member's: what it kept uncounted is counted, to be
    /// dropped.
    closed: AtomicBool,
    /// The counters waiting on `reached` or `closed`, woken when either changes.
    waiting: Mutex<Vec<Weak<dyn Waiter>>>,
    /// Its runner takes items in no order known ahead: a service's.
    arrival: bool,
}

/// What a mailbox holds, under its lock.
#[derive(Default)]
struct Held {
    /// Not yet taken.
    values: BTreeMap<Key, HostTensor>,
    /// What the runner has taken at the item it is on: by the part each comes from and enters.
    taken_here: BTreeSet<(String, String)>,
    /// By arrival: the items its runner has finished.
    finished: BTreeSet<u64>,
    /// By arrival: when the first value held for each item came, by a count of the items that
    /// came before it.
    came: BTreeMap<u64, u64>,
    /// By arrival: how many items have come.
    count: u64,
}

/// How a tensor put in a mailbox is counted on the channel it came on (`mag_by::Taken`).
pub(crate) enum Count {
    /// At once.
    Now,
    /// Once the mailbox's runner has reached the item, or the mailbox is closed.
    Ahead(Arc<Mailbox>, u64),
    /// A result the coordinator took: once the ledger line that counts it is written and synced.
    Written(Arc<Written>),
}

impl Count {
    /// Whether it may be counted now.
    pub(crate) fn due(&self) -> bool {
        match self {
            Count::Now => true,
            Count::Ahead(mailbox, item) if mailbox.arrival => {
                mailbox.closed.load(Ordering::SeqCst)
                    || mailbox.reached.load(Ordering::SeqCst) == *item
                    || mailbox.lock().finished.contains(item)
            }
            Count::Ahead(mailbox, item) => {
                mailbox.closed.load(Ordering::SeqCst)
                    || mailbox.reached.load(Ordering::SeqCst) >= *item
            }
            Count::Written(written) => written.done.load(Ordering::SeqCst),
        }
    }
}

/// A result the coordinator took, counted on the channel it came on only once the ledger line
/// that counts it is written and synced ([`Count::Written`]), or, one it had already, once the
/// line that first counted it is. Until then the sender's outbox holds it: a coordinator killed
/// before that sync is sent it again once its sender joins it again, the sender's runner having
/// passed its item and making it no more.
#[derive(Default)]
pub(crate) struct Written {
    done: AtomicBool,
    /// The counter of the channel it came on, woken when it is written.
    waiting: Mutex<Option<Weak<dyn Waiter>>>,
}

impl Written {
    /// Wakes `waiter` once it is written.
    pub(crate) fn wait_on(&self, waiter: Weak<dyn Waiter>) {
        *self.waiting.lock().unwrap_or_else(|e| e.into_inner()) = Some(waiter);
    }

    /// Its ledger line is written and synced: it may be counted.
    pub(crate) fn done(&self) {
        self.done.store(true, Ordering::SeqCst);
        let waiter = self
            .waiting
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .and_then(|w| w.upgrade());
        if let Some(waiter) = waiter {
            waiter.wake();
        }
    }
}

/// What a mailbox wakes when its runner reaches an item, or it closes: a channel's counter.
pub(crate) trait Waiter: Send + Sync {
    fn wake(&self);
}

impl Mailbox {
    /// A mailbox whose runner, when it has one, is to begin at `reached`; by arrival, a
    /// service's, whose runner is on no item until it takes its first.
    pub(crate) fn new(reached: u64, arrival: bool) -> Mailbox {
        Mailbox {
            held: Mutex::default(),
            ready: Condvar::new(),
            reached: AtomicU64::new(if arrival { u64::MAX } else { reached }),
            closed: AtomicBool::new(false),
            waiting: Mutex::default(),
            arrival,
        }
    }

    fn lock(&self) -> MutexGuard<'_, Held> {
        self.held.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Puts what `from` sent `to` for `item`, and says how it is counted: at once if its item is
    /// the one the runner is on or an earlier one, else once the runner reaches it. One the
    /// runner has passed or already taken, or one already held, is sent again, and dropped:
    /// counted at once, or, held for a later item, once the runner reaches it, as the one held
    /// is, so that a sender's resends after a channel lost add nothing to what is held ahead.
    fn put(self: &Arc<Self>, from: String, to: String, item: u64, value: HostTensor) -> Count {
        let mut held = self.lock();
        let reached = self.reached.load(Ordering::SeqCst);
        let taken = item == reached && held.taken_here.contains(&(from.clone(), to.clone()));
        let passed = if self.arrival {
            held.finished.contains(&item)
        } else {
            item < reached
        };
        let key = (from, to, item);
        if !passed && item != reached && held.values.contains_key(&key) {
            return Count::Ahead(self.clone(), item);
        }
        if passed || taken || held.values.contains_key(&key) {
            return Count::Now;
        }
        held.values.insert(key, value);
        if self.arrival && !held.came.contains_key(&item) {
            let count = held.count;
            held.came.insert(item, count);
            held.count += 1;
        }
        self.ready.notify_all();
        if item == reached {
            Count::Now
        } else {
            Count::Ahead(self.clone(), item)
        }
    }

    /// Takes what `from` sent `to` for `item`, waiting for it until `stop`.
    fn take(&self, from: &str, to: &str, item: u64, stop: &AtomicBool) -> Option<HostTensor> {
        let key = (from.to_string(), to.to_string(), item);
        let mut held = self.lock();
        loop {
            if stop.load(Ordering::Relaxed) {
                return None;
            }
            if let Some(value) = held.values.remove(&key) {
                held.taken_here.insert((key.0, key.1));
                return Some(value);
            }
            held = self
                .ready
                .wait_timeout(held, LOOK)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }

    /// The runner is on `item`, before it takes anything for it; `u64::MAX` once it has run all
    /// its items. What was not taken of earlier items is dropped, as no runner takes it, and every
    /// tensor kept uncounted for an item up to it is counted.
    ///
    /// By arrival, the item it was on is finished, and what was not taken of it is dropped.
    pub(crate) fn reach(&self, item: u64) {
        {
            let mut held = self.lock();
            let was = self.reached.load(Ordering::SeqCst);
            if was != item {
                if self.arrival && was != u64::MAX {
                    held.finished.insert(was);
                }
                self.reached.store(item, Ordering::SeqCst);
                held.taken_here.clear();
            }
            if self.arrival {
                let Held {
                    values,
                    finished,
                    came,
                    ..
                } = &mut *held;
                values.retain(|key, _| !finished.contains(&key.2));
                came.retain(|i, _| !finished.contains(i));
            } else {
                held.values.retain(|key, _| key.2 >= item);
            }
        }
        self.wake_waiting();
    }

    /// By arrival, the item to run next: of those not finished, and not the one its runner is
    /// on, holding a value for every one of `needs`, the parts each comes from and enters, one
    /// `urgent` gives first, and of those the one whose first value came first; waited for until
    /// `stop`. `urgent` gives, in order, the items asked interactively, read again at each look,
    /// and never under the mailbox's lock.
    pub(crate) fn next_come(
        &self,
        needs: &[(String, String)],
        urgent: &dyn Fn() -> Vec<u64>,
        stop: &AtomicBool,
    ) -> Option<u64> {
        loop {
            if stop.load(Ordering::Relaxed) {
                return None;
            }
            let urgent = urgent();
            let held = self.lock();
            let reached = self.reached.load(Ordering::SeqCst);
            let ready = |item: u64| {
                item != reached
                    && needs.iter().all(|(from, to)| {
                        held.values.contains_key(&(from.clone(), to.clone(), item))
                    })
            };
            let first = |items: &mut dyn Iterator<Item = (u64, u64)>| {
                items
                    .filter(|&(item, _)| ready(item))
                    .min_by_key(|&(_, came)| came)
            };
            let next = first(
                &mut urgent
                    .iter()
                    .filter_map(|item| held.came.get(item).map(|&came| (*item, came))),
            )
            .or_else(|| first(&mut held.came.iter().map(|(&item, &came)| (item, came))));
            if let Some((item, _)) = next {
                return Some(item);
            }
            drop(
                self.ready
                    .wait_timeout(held, LOOK)
                    .unwrap_or_else(|e| e.into_inner()),
            );
        }
    }

    /// Its arrangement is no longer this member's: whatever it kept uncounted is counted.
    pub(crate) fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
        self.wake_waiting();
    }

    /// Wakes `waiter` whenever its runner reaches an item, or it closes, until it is dropped: once
    /// each time, however often it was given, so that a channel's counter keeping many tensors for
    /// it is one waiter.
    pub(crate) fn wait_on(&self, waiter: Weak<dyn Waiter>) {
        let mut waiting = self.waiting.lock().unwrap_or_else(|e| e.into_inner());
        waiting.retain(|w| w.strong_count() > 0);
        if !waiting.iter().any(|w| w.ptr_eq(&waiter)) {
            waiting.push(waiter);
        }
    }

    fn wake_waiting(&self) {
        let waiting: Vec<Arc<dyn Waiter>> = self
            .waiting
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter_map(Weak::upgrade)
            .collect();
        for waiter in waiting {
            waiter.wake();
        }
    }
}

/// Each mailbox on this member, by job, submission ([`Work::submission`]) and arrangement
/// ([`Work::arrangement`]): what was sent for one arrangement of a job's work is never taken for
/// another.
pub(crate) type Mailboxes = Arc<Mutex<BTreeMap<(String, u64, u64), Arc<Mailbox>>>>;

/// The mailbox of the arrangement `arrangement` of `job`'s submission `submission`, made if
/// there is none, its runner to begin at `first`.
fn mailbox_for(
    mailboxes: &Mailboxes,
    (job, submission, arrangement): (&str, u64, u64),
    (first, arrival): (u64, bool),
) -> Arc<Mailbox> {
    mailboxes
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .entry((job.into(), submission, arrangement))
        .or_insert_with(|| Arc::new(Mailbox::new(first, arrival)))
        .clone()
}

/// Puts a tensor sent to a part on this member in the mailbox of the arrangement it was taken
/// for, and says how it is counted ([`Mailbox::put`]). A result it is not: a member takes none
/// ([`Placed::may_receive`]), and the coordinator takes them apart. A mailbox is made only while
/// its arrangement is this member's, as `placed` says, judged under the lock [`Runners::update`]
/// removes mailboxes under: what is placed here is stored before an update, so one made after it
/// removed the arrangement's would hold what comes with no runner, for ever. A tensor for an
/// arrangement no longer this member's, its mailbox gone, is counted at once and dropped, as a
/// closed mailbox's are: the arrangement here can only have become a later one.
pub(crate) fn post(mailboxes: &Mailboxes, placed: &Mutex<Placed>, arrived: Arrived) -> Count {
    let Arrived {
        job,
        submission,
        arrangement,
        first_pending,
        tensor,
        bytes,
        ..
    } = arrived;
    let Some(to) = tensor.to else {
        return Count::Now;
    };
    let mailbox = {
        let mut mailboxes = mailboxes.lock().unwrap_or_else(|e| e.into_inner());
        let key = (job, submission, arrangement);
        match mailboxes.get(&key) {
            Some(mailbox) => mailbox.clone(),
            None => {
                let placed = placed.lock().unwrap_or_else(|e| e.into_inner());
                if placed.submission(&key.0) != Some(submission)
                    || placed.arranged(&key.0) != Some(arrangement)
                {
                    return Count::Now;
                }
                let arrival = placed.work(&key.0).is_some_and(|w| w.service);
                let mailbox = Arc::new(Mailbox::new(first_pending, arrival));
                mailboxes.insert(key, mailbox.clone());
                mailbox
            }
        }
    };
    let value = HostTensor {
        dtype: tensor.dtype,
        shape: tensor.shape,
        bytes,
    };
    mailbox.put(tensor.from, to, tensor.step, value)
}

/// What a runner needs of its member.
#[derive(Clone)]
pub(crate) struct Context {
    pub name: String,
    pub coordinator: String,
    pub link: Arc<TlsLink>,
    /// The start file's peers: where the host says each answers.
    pub peers: Vec<Peer>,
    pub store: Arc<Store>,
    pub registry: Arc<Registry>,
    /// What is placed here, as the coordinator last said: read at each send.
    pub placed: Arc<Mutex<Placed>>,
    pub mailboxes: Mailboxes,
    /// What it does with what it sends itself: a result, on the coordinator.
    pub deliver: Deliver,
    /// Says a word to the coordinator: a step's time, or a part's failure.
    pub tell: Arc<dyn Fn(Control) + Send + Sync>,
    /// What its fetches are told of the items given to its copies, which they fetch: none on the
    /// coordinator, whose copies read the job's items where they are.
    pub wants: Option<Arc<crate::fetch::Wants>>,
    /// When it last heard the coordinator, which raises each runner's stop once it has heard
    /// nothing for half its grace ([`crate::alive::Heard`]): none on the coordinator.
    pub heard: Option<Arc<crate::alive::Heard>>,
    /// The versions of each weight it was told, which its copies switch to
    /// ([`crate::rollouts::Versions`]).
    pub versions: Arc<crate::rollouts::Versions>,
}

/// What a runner's words are said under: its job's submission, the arrangement of its work
/// ([`Work::arrangement`]) and the places that made it. A runner speaks under the one it began
/// under, until its member moves it on to a later one that leaves it where it is ([`copy_stays`],
/// [`learner_stays`]).
pub(crate) struct Under {
    pub submission: u64,
    now: Mutex<Now>,
    /// Told as its runner ends.
    ends: Condvar,
}

/// What an [`Under`] says now, under its lock.
struct Now {
    arrangement: u64,
    places: Vec<Place>,
    /// Its runner has ended, or has said that its part failed: it goes on under no later one.
    over: bool,
    /// That its part failed, as it said it: the part, its item and why ([`Under::fail`]).
    failed: Option<(String, Option<u64>, String)>,
    /// Its runner has ended, its units gone with it.
    ended: bool,
}

impl Under {
    fn new(work: &Work, places: &[Place]) -> Arc<Under> {
        Arc::new(Under {
            submission: work.submission,
            now: Mutex::new(Now {
                arrangement: work.arrangement,
                places: places.to_vec(),
                over: false,
                failed: None,
                ended: false,
            }),
            ends: Condvar::new(),
        })
    }

    fn lock(&self) -> MutexGuard<'_, Now> {
        self.now.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn arrangement(&self) -> u64 {
        self.lock().arrangement
    }

    /// Moves its runner on to `arrangement`, which made `places`: what it says from now on it says
    /// under that. False, and nothing changed, for a runner that is over, under an arrangement
    /// before.
    fn moves_on(&self, arrangement: u64, places: &[Place]) -> bool {
        let mut now = self.lock();
        if now.over && now.arrangement != arrangement {
            return false;
        }
        (now.arrangement, now.places) = (arrangement, places.to_vec());
        true
    }

    /// Says again, under `arrangement`, which made `places`, that its runner's part failed, where
    /// it said so under one before: for a learner's, whose state is gone with its runner, so that
    /// none is begun again. Its word may have been dropped, as one said under an arrangement
    /// before, here or on the way.
    fn fails_again(&self, context: &Context, job: &str, arrangement: u64, places: &[Place]) {
        let failed = {
            let mut now = self.lock();
            (now.arrangement, now.places) = (arrangement, places.to_vec());
            now.failed.clone()
        };
        if let Some((part, item, reason)) = failed {
            self.fail(context, job, &part, item, reason);
        }
    }

    /// Says that the part `part` of `job` failed ([`fail`]), its runner over with it, under one
    /// lock: so a failure is said under the arrangement its member was told last, or the next one
    /// begins the runner again ([`Under::moves_on`]), or has it said again, a learner's
    /// ([`Under::fails_again`]). Said under one before by a runner that stays, it would be taken
    /// for a runner's replaced, and nothing of the part would run again.
    ///
    /// Nor is it taken at an item that is not pending. A copy that stays may run one whose result
    /// came from another copy before the arrangement was made, and a learner's item is its step:
    /// the failure is then said of no item, and the reason names it.
    pub(crate) fn fail(
        &self,
        context: &Context,
        job: &str,
        part: &str,
        item: Option<u64>,
        reason: String,
    ) {
        let (arrangement, places) = {
            let mut now = self.lock();
            now.over = true;
            now.failed = Some((part.to_string(), item, reason.clone()));
            (now.arrangement, now.places.clone())
        };
        let pending = |item: u64| {
            let placed = context.placed.lock().unwrap_or_else(|e| e.into_inner());
            placed.work(job).is_some_and(|w| w.pending.contains(&item))
        };
        let (item, reason) = match item {
            Some(i) if !pending(i) => (None, format!("at item {i}, not pending now: {reason}")),
            item => (item, reason),
        };
        let under = (job, self.submission, arrangement);
        fail(context, under, &places, part, item, reason);
    }
}

/// Its runner over, and ended, when dropped, however it ends.
struct Over<'a>(&'a Under);

impl Drop for Over<'_> {
    fn drop(&mut self) {
        let mut now = self.0.lock();
        (now.over, now.ended) = (true, true);
        self.0.ends.notify_all();
    }
}

/// Waits until each of `runners` has ended: false if `stop` came first.
fn ended(runners: &[Arc<Under>], stop: &AtomicBool) -> bool {
    runners.iter().all(|runner| {
        let mut now = runner.lock();
        while !now.ended && !stop.load(Ordering::Relaxed) {
            let waited = runner.ends.wait_timeout(now, LOOK);
            now = waited.unwrap_or_else(|e| e.into_inner()).0;
        }
        now.ended
    })
}

/// A runner, until it is dropped: then it stops at its next step boundary.
struct Running {
    work: Work,
    places: Vec<Place>,
    /// What it says its words under, moved on with `work` and `places`.
    under: Arc<Under>,
    stop: Arc<AtomicBool>,
    thread: Option<thread::JoinHandle<()>>,
    /// Where what it is told goes: a job's runner, to its learner's, if it runs one
    /// ([`run_learner`]).
    told: Option<mpsc::Sender<Told>>,
}

impl Running {
    /// Stops it at its next step boundary, and waits until it has.
    fn stop(mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Stops `runners`, each at its next step boundary, and waits until they have: every one is told
/// to stop before any is waited for, so that none waits on another that takes long to reach its
/// step boundary.
fn stop_together(runners: Vec<Running>) {
    for running in &runners {
        running.stop.store(true, Ordering::Relaxed);
    }
    for running in runners {
        running.stop();
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

/// What the runner of a copy is told, apart from what is placed: a batch of items the
/// coordinator gave it, that its member joined again, on a new control channel, or that it runs on
/// under another arrangement ([`copy_stays`]). A learner's runner is given its step's items and
/// the blob of their results and versions ([`crate::rollouts::Batch`]).
enum Told {
    Given(Vec<u64>),
    Joined,
    Arranged,
    Batch(Vec<u64>, String),
}

/// A copy, of a part whose copies share the job's items, by its job, its part, its device and
/// its number there, counted from 0 ([`mag_by::Arrangement::counts`]).
type CopyOf = (String, String, DeviceId, u32);

/// The runner of a copy, and where what it is told goes.
struct Copy {
    running: Running,
    told: mpsc::Sender<Told>,
}

impl Copy {
    /// Moves its runner, that of the copy `of` on the member `me`, on to `work`, placed at `places`
    /// ([`Under::moves_on`]), and tells it, where that is another arrangement: false where it has
    /// ended or failed, to be begun again.
    fn moves_on(&mut self, (me, of): (&str, &CopyOf), work: &Work, places: &[Place]) -> bool {
        let running = &mut self.running;
        if !running.under.moves_on(work.arrangement, places) {
            return false;
        }
        if work.arrangement != running.work.arrangement {
            let _ = self.told.send(Told::Arranged);
            let (job, part, device, copy) = of;
            say_runs_on(
                me,
                work,
                format_args!("copy {copy} of `{part}` of `{job}` on {device}"),
            );
        }
        (running.work, running.places) = (work.clone(), places.to_vec());
        true
    }
}

/// The runners of a member: one for each job with a part it runs through every item, and one for
/// each copy on its devices of a part whose copies share the job's items
/// ([`mag_by::Graph::shares`]).
pub(crate) struct Runners {
    context: Context,
    running: BTreeMap<String, Running>,
    copies: BTreeMap<CopyOf, Copy>,
    /// The runners [`Runners::update`] stopped, which may still be in their last step, a copy's
    /// with its device: those begun since begin once these have ended.
    stopping: Vec<(Option<DeviceId>, Running)>,
}

impl Runners {
    pub(crate) fn new(context: Context) -> Runners {
        Runners {
            context,
            running: BTreeMap::new(),
            copies: BTreeMap::new(),
            stopping: Vec::new(),
        }
    }

    /// Hands copy `copy` on `device` of the part `part` of `job` the items `items` the
    /// coordinator gave it ([`Control::Given`]), if it runs under that submission and
    /// arrangement; a batch given under another is void, and dropped. A learner's batch, with
    /// the blob `batch` its results are, goes to the job's runner of that submission whatever
    /// the arrangement: a learner runs on across those that move only the copies.
    pub(crate) fn given(
        &mut self,
        (job, submission, arrangement): (&str, u64, u64),
        part: &str,
        (device, copy): (&DeviceId, u32),
        items: Vec<u64>,
        batch: Option<String>,
    ) {
        let key = (job.to_string(), part.to_string(), device.clone(), copy);
        let learner = self.running.get(job).filter(|r| {
            r.work.submission == submission
                && crate::rollouts::learner(&r.work.graph)
                    .is_some_and(|p| r.work.graph.parts[p].name == part)
        });
        if let Some(running) = learner {
            match (batch, &running.told) {
                (Some(hash), Some(told)) => {
                    if let Some(wants) = &self.context.wants {
                        wants.batch((job, submission), &hash);
                    }
                    let _ = told.send(Told::Batch(items, hash));
                }
                _ => fail(
                    &self.context,
                    (job, submission, running.work.arrangement),
                    &running.places,
                    part,
                    None,
                    "it was given a batch that names no blob of its results".into(),
                ),
            }
            return;
        }
        match self.copies.get(&key) {
            Some(copy)
                if copy.running.work.submission == submission
                    && copy.running.work.arrangement == arrangement =>
            {
                if let Some(wants) = &self.context.wants {
                    wants.given((job, submission), &items);
                }
                let _ = copy.told.send(Told::Given(items));
            }
            _ => say(
                &self.context.name,
                format_args!(
                    "is given items of `{part}` of `{job}` on {device}, copy {copy}, under the \
                     arrangement {arrangement}, which no copy here runs under: dropped"
                ),
            ),
        }
    }

    /// What its runners run, as its member says at its join ([`Control::Join`]): for each job it
    /// holds a runner of, the submission and arrangement it runs under, and the parts its runners
    /// run, the job's runner's and each copy's, in the graph's order. In order of the job's name;
    /// empty for a program that has just started.
    pub(crate) fn runs(&self) -> Vec<Runs> {
        let mut runs: BTreeMap<&str, (&Work, BTreeSet<usize>)> = BTreeMap::new();
        for (job, running) in &self.running {
            let shared = |p: usize| {
                running
                    .places
                    .get(p)
                    .is_some_and(|place| running.work.graph.shares(p, place))
            };
            let parts =
                crate::placed::parts_run(&running.work.graph, &running.places, &self.context.name)
                    .into_iter()
                    .filter(|&p| !shared(p));
            runs.entry(job)
                .or_insert_with(|| (&running.work, BTreeSet::new()))
                .1
                .extend(parts);
        }
        for ((job, part, ..), copy) in &self.copies {
            let work = &copy.running.work;
            let index = work.graph.parts.iter().position(|p| p.name == *part);
            let (_, parts) = runs.entry(job).or_insert_with(|| (work, BTreeSet::new()));
            parts.extend(index);
        }
        runs.into_iter()
            .map(|(job, (work, parts))| Runs {
                job: job.into(),
                submission: work.submission,
                arrangement: work.arrangement,
                parts: parts
                    .into_iter()
                    .map(|p| work.graph.parts[p].name.clone())
                    .collect(),
            })
            .collect()
    }

    /// Its member joined again, on a new control channel: each copy whose pull was not answered
    /// pulls again on it.
    pub(crate) fn joined(&mut self) {
        for copy in self.copies.values() {
            let _ = copy.told.send(Told::Joined);
        }
        for told in self.running.values().filter_map(|r| r.told.as_ref()) {
            let _ = told.send(Told::Joined);
        }
    }

    /// Starts, stops and starts again the runners as `placed`, just said, says: a job whose
    /// submission or arrangement changed gets a new runner, on its pending items and its new
    /// arrangement's mailbox, and a job no longer placed here loses its runner. A learner's runner
    /// ([`learner_stays`]) and a copy's ([`copy_stays`]) run on through an arrangement that leaves
    /// them where they are. A runner is not replaced for what else the coordinator says again, its
    /// pending items among them: a coordinator that takes up its ledger tells the same arrangement
    /// again. A runner replaced is told to stop at its step boundary, and those begun here wait
    /// until it has before they begin, so that no two hold a device's memory together: they wait,
    /// each on its own thread, and not this one, on which a member hears its coordinator, and a
    /// coordinator every member and the door, for as long as a step may take. A mailbox whose
    /// arrangement is no longer this member's is closed, so that what it kept uncounted is
    /// counted, and removed.
    pub(crate) fn update(&mut self, placed: &Placed) {
        // A runner stopped as cut off is one no longer running: its job's runner starts again.
        self.stop_raised();
        let name = self.context.name.clone();
        let mut now: BTreeMap<String, (Work, Vec<Place>)> = BTreeMap::new();
        for work in &placed.work {
            let job = &work.graph.job.name;
            let Some(arrangement) = placed.arrangement(job) else {
                continue;
            };
            let here = work
                .graph
                .parts
                .iter()
                .any(|p| placed.runs(job, &p.name) == Some(name.as_str()));
            if here {
                now.insert(job.clone(), (work.clone(), arrangement.places.clone()));
            }
        }
        // Each copy here of a part whose copies share the items, by its device and its number
        // there: as many on a device as the arrangement counts.
        let mut copies: BTreeMap<CopyOf, (Work, Vec<Place>, usize)> = BTreeMap::new();
        for work in &placed.work {
            let job = &work.graph.job.name;
            let Some(arrangement) = placed.arrangement(job) else {
                continue;
            };
            for (p, part) in work.graph.parts.iter().enumerate() {
                for device in placed.copies(job, &part.name).unwrap_or_default() {
                    if device.member != name {
                        continue;
                    }
                    for c in 0..arrangement.copies(p, device) {
                        copies.insert(
                            (job.clone(), part.name.clone(), device.clone(), c),
                            (work.clone(), arrangement.places.clone(), p),
                        );
                    }
                }
            }
        }
        // Its runner is the arrangement's: one of another, or of a job no longer here, stops. A
        // learner's runs on where the learner stays, through what moves only its job's copies,
        // under the arrangement now.
        let replaced: Vec<String> = self
            .running
            .iter()
            .filter(|(job, running)| {
                !now.get(*job).is_some_and(|(work, places)| {
                    work.submission == running.work.submission
                        && (work.arrangement == running.work.arrangement
                            || learner_stays(running, places))
                })
            })
            .map(|(job, _)| job.clone())
            .collect();
        for (job, running) in &mut self.running {
            if let Some((work, places)) = now.get(job)
                && work.arrangement != running.work.arrangement
                && !replaced.contains(job)
            {
                match running.under.moves_on(work.arrangement, places) {
                    true => say_runs_on(
                        self.context.name.as_str(),
                        work,
                        format_args!("the learner of `{job}`"),
                    ),
                    false => {
                        let under = running.under.clone();
                        under.fails_again(&self.context, job, work.arrangement, places);
                    }
                }
                running.work = work.clone();
                running.places = places.clone();
            }
        }
        // A copy's runs on where its copy stays, under the arrangement now.
        let me = self.context.name.as_str();
        let mut copies_replaced: Vec<CopyOf> = Vec::new();
        for (key, copy) in &mut self.copies {
            let stays = copies.get(key).is_some_and(|(work, places, _)| {
                copy_stays(&copy.running, work) && copy.moves_on((me, key), work, places)
            });
            if !stays {
                copies_replaced.push(key.clone());
            }
        }
        let running = &mut self.running;
        let jobs = (replaced.iter()).filter_map(|job| running.remove(job).map(|r| (None, r)));
        let held = &mut self.copies;
        let copies_stopped = (copies_replaced.into_iter())
            .filter_map(|key| held.remove(&key).map(|c| (Some(key.2), c.running)));
        self.stopping.extend(jobs.chain(copies_stopped));
        self.stopping.retain(|(_, running)| {
            running.stop.store(true, Ordering::Relaxed);
            !running.under.lock().ended
        });
        let before: Vec<Arc<Under>> = (self.stopping.iter())
            .map(|(_, running)| running.under.clone())
            .collect();
        // A mailbox removed is closed: what it kept uncounted is counted, and dropped with it.
        let mut removed = Vec::new();
        self.context
            .mailboxes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|(job, submission, arrangement), mailbox| {
                let kept = placed.submission(job) == Some(*submission)
                    && placed.arranged(job) == Some(*arrangement);
                if !kept {
                    removed.push(mailbox.clone());
                }
                kept
            });
        for mailbox in removed {
            mailbox.close();
        }
        for (job, (work, places)) in now {
            if self.running.contains_key(&job) {
                continue;
            }
            let stop = self.stop();
            // It begins at its first pending item: what came for its arrangement before it began
            // waits for it in the mailbox, counted as if it were on that item.
            let first = crate::placed::first(&work);
            let mailbox = mailbox_for(
                &self.context.mailboxes,
                (&job, work.submission, work.arrangement),
                (first, work.service),
            );
            let (context, w, s) = (self.context.clone(), work.clone(), stop.clone());
            let under = Under::new(&work, &places);
            let (p, u) = (places.clone(), under.clone());
            let (told, inbox) = mpsc::channel();
            let before = before.clone();
            let thread = Some(spawn_feeding(move || {
                let _over = Over(&u);
                if ended(&before, &s) {
                    run(&context, &w, (&p, &u), (&mailbox, &inbox), &s);
                }
            }));
            self.running.insert(
                job,
                Running {
                    work,
                    places,
                    under,
                    stop,
                    thread,
                    told: Some(told),
                },
            );
        }
        for (key, (work, places, p)) in copies {
            if self.copies.contains_key(&key) {
                continue;
            }
            let stop = self.stop();
            let (told, inbox) = mpsc::channel();
            let (context, w, s) = (self.context.clone(), work.clone(), stop.clone());
            let under = Under::new(&work, &places);
            let (u, device, c) = (under.clone(), key.2.clone(), key.3);
            let before = before.clone();
            let thread = Some(spawn_feeding(move || {
                let _over = Over(&u);
                if ended(&before, &s) {
                    run_copy(&context, &w, &u, (p, &device, c), &inbox, &s);
                }
            }));
            self.copies.insert(
                key,
                Copy {
                    running: Running {
                        work,
                        places,
                        under,
                        stop,
                        thread,
                        told: None,
                    },
                    told,
                },
            );
        }
    }

    /// Stops the runners of the jobs with a part this member runs on `device`, and of the copies
    /// on it, each at its next step boundary, and waits until they have, and until any stopped
    /// there before has: what it does before it gives `device` back.
    /// They are not started again until the coordinator says the job's arrangement changed: the
    /// coordinator writes the device's leave as it tells this member, so the job is placed again
    /// under a new arrangement. The jobs stopped.
    pub(crate) fn stop_on(&mut self, device: &mag_by::DeviceId) -> Vec<String> {
        // Copies that share the items are no part of the job's runner here: each has its own.
        let on = |r: &Running| {
            (r.places.iter().enumerate()).any(|(p, place)| match place {
                Place::On(d) => d == device,
                Place::Copies(ds) => !r.work.graph.shares(p, place) && ds.first() == Some(device),
                Place::Waiting => false,
            })
        };
        let jobs: Vec<String> = self
            .running
            .iter()
            .filter(|(_, r)| on(r))
            .map(|(job, _)| job.clone())
            .collect();
        let copies: Vec<CopyOf> = self
            .copies
            .keys()
            .filter(|(_, _, d, _)| d == device)
            .cloned()
            .collect();
        let mut stopped: Vec<String> = jobs
            .iter()
            .chain(copies.iter().map(|(job, ..)| job))
            .cloned()
            .collect();
        stopped.sort_unstable();
        stopped.dedup();
        let before = std::mem::take(&mut self.stopping);
        let (here, elsewhere): (Vec<_>, Vec<_>) = (before.into_iter())
            .partition(|(d, r)| d.as_ref().map_or_else(|| on(r), |d| d == device));
        self.stopping = elsewhere;
        let stopping: Vec<Running> = jobs
            .iter()
            .filter_map(|job| self.running.remove(job))
            .chain(
                copies
                    .iter()
                    .filter_map(|key| self.copies.remove(key).map(|c| c.running)),
            )
            .chain(here.into_iter().map(|(_, r)| r))
            .collect();
        stop_together(stopping);
        stopped
    }

    /// A new runner's stop, raised with the rest once this member has heard nothing from the
    /// coordinator for half its grace, and at once while it has not ([`crate::alive::Heard`]).
    fn stop(&self) -> Arc<AtomicBool> {
        let stop = Arc::new(AtomicBool::new(false));
        if let Some(heard) = &self.context.heard {
            heard.stops(&stop);
        }
        stop
    }

    /// Takes away the runners whose stop is raised, as one cut off raises them, and waits until
    /// each has reached its step boundary; the jobs they ran. Its join then says it runs none of
    /// them, and the coordinator begins them again.
    pub(crate) fn stop_raised(&mut self) -> Vec<String> {
        let raised = |r: &Running| r.stop.load(Ordering::SeqCst);
        let mut stopped = Vec::new();
        let mut jobs = BTreeSet::new();
        let jobs_running: Vec<String> = self
            .running
            .iter()
            .filter(|(_, r)| raised(r))
            .map(|(job, _)| job.clone())
            .collect();
        for job in jobs_running {
            if let Some(r) = self.running.remove(&job) {
                stopped.push(r);
                jobs.insert(job);
            }
        }
        let copies: Vec<CopyOf> = self
            .copies
            .iter()
            .filter(|(_, c)| raised(&c.running))
            .map(|(key, _)| key.clone())
            .collect();
        for key in copies {
            if let Some(c) = self.copies.remove(&key) {
                jobs.insert(key.0.clone());
                stopped.push(c.running);
            }
        }
        stop_together(stopped);
        jobs.into_iter().collect()
    }

    /// Stops every runner at its next step boundary, and waits until they have: what a member
    /// does on its notice, before it says it leaves. No runner follows them here.
    pub(crate) fn stop_all(&mut self) -> usize {
        let running = std::mem::take(&mut self.running);
        let copies = std::mem::take(&mut self.copies);
        let before = std::mem::take(&mut self.stopping);
        let mut jobs: BTreeSet<String> = running.keys().cloned().collect();
        jobs.extend(copies.keys().map(|(job, ..)| job.clone()));
        stop_together(
            running
                .into_values()
                .chain(copies.into_values().map(|c| c.running))
                .chain(before.into_iter().map(|(_, r)| r))
                .collect(),
        );
        jobs.len()
    }
}

/// Whether the learner `running` runs stays where it is under the placing `places`: the job's
/// graph has one, and its place is the same.
fn learner_stays(running: &Running, places: &[Place]) -> bool {
    crate::rollouts::learner(&running.work.graph)
        .is_some_and(|p| running.places.get(p).is_some() && running.places.get(p) == places.get(p))
}

/// Says that the runner `of` on `me` runs on under `work`'s arrangement.
fn say_runs_on(me: &str, work: &Work, of: fmt::Arguments<'_>) {
    let arrangement = work.arrangement;
    say(
        me,
        format_args!("runs on under its arrangement {arrangement}: {of}"),
    );
}

/// Whether the copy `running` runs stays under `work`, which places it too: a copy of the same
/// part, on the same device, of the same number there. A runner whose part, device and copy number
/// are the same in both arrangements runs on: the item it runs ends, and its result counts.
///
/// It rests on the part's copies sharing the job's items ([`mag_by::Graph::shares`]), of a job of
/// any kind, so nothing of the copy is of one arrangement. No edge into the part is from another
/// part, whose member an arrangement may move: its inputs are the job's. What it makes goes to the
/// coordinator, a result or what a learner takes, which takes it whatever its arrangement and
/// counts it once ([`crate::placed::judge`]). A part with an edge from or to another part is run by
/// the job's runner, and begins again. The items are the submission's, so a copy does not run on
/// into another.
fn copy_stays(running: &Running, work: &Work) -> bool {
    work.submission == running.work.submission
}

/// Waits until `f` gives something, or `stop`.
fn wait_for<T>(stop: &AtomicBool, mut f: impl FnMut() -> Option<T>) -> Option<T> {
    loop {
        if stop.load(Ordering::Relaxed) {
            return None;
        }
        if let Some(t) = f() {
            return Some(t);
        }
        thread::sleep(LOOK);
    }
}

/// Holds while the file [`crate::member::HOLD_STEP`] names is there.
fn hold_step() {
    static HOLD: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
    if let Some(path) =
        HOLD.get_or_init(|| std::env::var_os(crate::member::HOLD_STEP).map(Into::into))
    {
        while path.exists() {
            thread::sleep(LOOK);
        }
    }
}

/// Runs this member's parts of `work`'s job, placed at `places`, through its pending items, until
/// done or `stop`. A learner placed here runs as [`run_learner`] says, told its batches through
/// `inbox`.
fn run(
    context: &Context,
    work: &Work,
    (places, under): (&[Place], &Arc<Under>),
    (mailbox, inbox): (&Mailbox, &mpsc::Receiver<Told>),
    stop: &AtomicBool,
) {
    let me = context.name.as_str();
    let job = work.graph.job.name.as_str();
    let graph = &work.graph;
    if let Some(p) = crate::rollouts::learner(graph) {
        let here = {
            let placed = context.placed.lock().unwrap_or_else(|e| e.into_inner());
            placed.runs(job, &graph.parts[p].name) == Some(me)
        };
        if here {
            return run_learner(context, work, (places, under), (p, inbox), stop);
        }
    }
    let failed = |part: &str, item: Option<u64>, reason: String| {
        under.fail(context, job, part, item, reason);
    };
    let counts: Vec<usize> = work.items.iter().map(|i| i.items.len()).collect();
    let order = match order(graph, Some(&counts)) {
        Ok(order) => order,
        Err(why) => {
            return say(me, format_args!("does not run the job `{job}`: {why}"));
        }
    };
    let mine: Vec<usize> = {
        let placed = context.placed.lock().unwrap_or_else(|e| e.into_inner());
        order
            .into_iter()
            .filter(|&p| placed.runs(job, &graph.parts[p].name) == Some(me))
            .collect()
    };
    // The device each of its parts runs on, which its steps name.
    let mut devices: BTreeMap<usize, &DeviceId> = BTreeMap::new();
    for &p in &mine {
        // A part whose copies do not share the items runs on the first of them.
        let device = match places.get(p) {
            Some(Place::On(device)) => Some(device),
            Some(Place::Copies(devices)) => devices.first(),
            _ => None,
        };
        match device {
            Some(device) if device.member == me => {
                devices.insert(p, device);
            }
            _ => {
                let part = &graph.parts[p].name;
                return failed(
                    part,
                    None,
                    "it is not placed on one of this member's devices".into(),
                );
            }
        }
    }
    // A back part runs on its forward part's unit, here with it: by its index, the forward's.
    let mut pairs: BTreeMap<usize, usize> = BTreeMap::new();
    for &p in &mine {
        let part = &graph.parts[p];
        let Some(forward) = &part.with else { continue };
        match (graph.parts.iter()).position(|q| &q.name == forward) {
            Some(f) if mine.contains(&f) => {
                pairs.insert(p, f);
            }
            _ => {
                return failed(
                    &part.name,
                    None,
                    format!("its forward part `{forward}` is not run on this member"),
                );
            }
        }
    }
    // Each part's unit, made with its weights once they are fetched.
    let mut units: BTreeMap<usize, Box<dyn Unit>> = BTreeMap::new();
    for &p in &mine {
        let part = &graph.parts[p];
        if pairs.contains_key(&p) {
            continue;
        }
        match make_unit(context, (job, work.submission), part, stop) {
            Some(Ok(unit)) => {
                units.insert(p, unit);
            }
            Some(Err(why)) => return failed(&part.name, None, why),
            None => return,
        }
    }
    say(
        me,
        format_args!(
            "runs {} of the job `{job}` on {} items",
            mine.iter()
                .map(|&p| format!("`{}`", graph.parts[p].name))
                .collect::<Vec<_>>()
                .join(", "),
            work.pending.len()
        ),
    );
    // What goes to each other member, held there until it says it took it. However the runner
    // ends, it first gives them a while to be taken ([`Outboxes`]).
    let mut outboxes = Outboxes::default();
    let mut settling = Settling::default();
    // What its parts take from parts on other members: by the part each comes from and enters.
    let needs: Vec<(String, String)> = graph
        .edges
        .iter()
        .filter(|e| graph.parts.iter().any(|q| q.name == e.from))
        .filter(|e| !mine.iter().any(|&q| graph.parts[q].name == e.from))
        .filter_map(|e| e.to.clone().map(|to| (e.from.clone(), to)))
        .filter(|(_, to)| mine.iter().any(|&q| graph.parts[q].name == *to))
        .collect();
    let mut pending: BTreeSet<u64> = work.pending.iter().copied().collect();
    let mut held = work.items.first().map_or(0, |i| i.items.len() as u64);
    // The last item it ran: where a pair's state is sent from, after it.
    let mut last: Option<u64> = None;
    loop {
        let item = if !work.service {
            match pending.pop_first() {
                Some(item) => item,
                None => break,
            }
        } else if !needs.is_empty() {
            // A service's runner that takes from other members runs each item as what it takes
            // for it comes: in the order the first part's member ran them, but an item asked
            // interactively first among those come ([`Mailbox::next_come`]).
            let urgent = || {
                let placed = context.placed.lock().unwrap_or_else(|e| e.into_inner());
                placed
                    .work(job)
                    .filter(|w| w.submission == work.submission)
                    .map(|w| w.interactive.clone())
                    .unwrap_or_default()
            };
            match mailbox.next_come(&needs, &urgent, stop) {
                Some(item) => item,
                None => return,
            }
        } else {
            // One that reads only the job's inputs runs, at each item, an item asked
            // interactively ahead of the rest, and waits for those asked after it began: each
            // item from the count its work held on, as what is placed here holds them
            // ([`item_of`]).
            let Some(item) = wait_for(stop, || {
                let placed = context.placed.lock().unwrap_or_else(|e| e.into_inner());
                let w = placed
                    .work(job)
                    .filter(|w| w.submission == work.submission)?;
                let now = w.items.first().map_or(0, |i| i.items.len() as u64);
                if now > held {
                    pending.extend(held..now);
                    held = now;
                }
                w.interactive
                    .iter()
                    .find(|i| pending.contains(i))
                    .or_else(|| pending.first())
                    .copied()
            }) else {
                return;
            };
            pending.remove(&item);
            item
        };
        // Stopped, it reaches no further: the item reached is the next runner's.
        if stop.load(Ordering::Relaxed) {
            return;
        }
        // On it, before it takes anything for it: what was kept uncounted for it is counted.
        mailbox.reach(item);
        // What this member's parts made for this item, by edge.
        // A value on the device stays there for a part here ([`step_part`]).
        let mut made: BTreeMap<usize, Value> = BTreeMap::new();
        let turn = settling.next();
        for &p in &mine {
            // A step boundary: stopped, it begins no step.
            if stop.load(Ordering::Relaxed) {
                return;
            }
            let part = &graph.parts[p];
            let mut inputs = Vec::new();
            for (k, edge) in graph.edges.iter().enumerate() {
                if edge.to.as_deref() != Some(part.name.as_str()) {
                    continue;
                }
                let value = if graph.inputs.iter().any(|i| i.name == edge.from) {
                    match read_item(context, stop, (work, &edge.from), item, edge.dtype) {
                        Some(Ok(value)) => value,
                        Some(Err(why)) => {
                            return failed(
                                &part.name,
                                Some(item),
                                format!("its input `{}` could not be read: {why}", edge.from),
                            );
                        }
                        None => return,
                    }
                } else if let Some(value) = made.remove(&k) {
                    inputs.push(value);
                    continue;
                } else {
                    match mailbox.take(&edge.from, &part.name, item, stop) {
                        Some(value) => value,
                        None => return,
                    }
                };
                inputs.push(Value::Host(value));
            }
            let back = pairs.get(&p).copied();
            let unit = units.get_mut(&back.unwrap_or(p)).expect("made above");
            let device = devices[&p];
            let here = |k: usize| {
                (graph.edges[k].to.as_deref())
                    .is_some_and(|to| mine.iter().any(|&q| graph.parts[q].name == to))
            };
            let Some((outputs, arrangement)) = step_part(
                context,
                work,
                under,
                (p, device, 0),
                (unit.as_mut(), &here, back.is_some()),
                (&mut settling, turn),
                (item, 0),
                inputs,
            ) else {
                return;
            };
            for (k, value) in outputs {
                let edge = &graph.edges[k];
                if here(k) {
                    made.insert(k, value);
                    continue;
                }
                let value = hosted(value);
                let tensor = Tensor {
                    from: part.name.clone(),
                    to: edge.to.clone(),
                    step: item,
                    arrangement,
                    dtype: value.dtype,
                    shape: value.shape,
                    bytes: edge.bytes,
                };
                if !send(
                    context,
                    stop,
                    &mut outboxes.0,
                    (job, under),
                    k,
                    tensor,
                    value.bytes,
                ) {
                    return;
                }
            }
        }
        last = Some(item);
    }
    // Its items run, each pair's state goes to the coordinator on its back part's state edge,
    // once, at the step of the last item it ran.
    if let Some(item) = last.filter(|_| !work.service) {
        for (&b, &f) in &pairs {
            let part = &graph.parts[b].name;
            let Some(k) =
                (0..graph.edges.len()).find(|&k| graph.is_state(k) && &graph.edges[k].from == part)
            else {
                return failed(part, None, "it has no state edge".into());
            };
            let unit = units.get(&f).expect("made above");
            let bytes = match caught(|| unit.state()) {
                Ok(named) => match crate::tensors::files(&named) {
                    Ok(bytes) => bytes,
                    Err(why) => {
                        return failed(
                            part,
                            None,
                            format!("its state could not be written: {why}"),
                        );
                    }
                },
                Err(e) => return failed(part, None, format!("its unit gave no state: {e}")),
            };
            let tensor = Tensor {
                from: part.clone(),
                to: None,
                step: item,
                arrangement: work.arrangement,
                dtype: Dtype::Bytes,
                shape: vec![bytes.len() as u64],
                bytes: bytes.len() as u64,
            };
            if !send(
                context,
                stop,
                &mut outboxes.0,
                (job, under),
                k,
                tensor,
                bytes,
            ) {
                return;
            }
            say(
                me,
                format_args!("sent the state of `{part}` of `{job}`, after item {item}"),
            );
        }
    }
    // All its items run: whatever still comes for them is counted at once, and dropped.
    mailbox.reach(u64::MAX);
    // What its parts made is taken, or given its while, before it says it ran them.
    drop(outboxes);
    say(
        me,
        format_args!(
            "ran its parts of the job `{job}` through its {} pending items",
            work.pending.len()
        ),
    );
}

/// Runs the learner of `work`'s job, the part of index `p`, placed here at `places`
/// ([`crate::rollouts`]), until it has taken the job's pending items or `stop`. It pulls a batch
/// ([`Control::Pull`]); given one through `inbox`, its step's items and the blob that holds their
/// results and the version each was made under ([`crate::rollouts::read_batch`]), it waits until
/// the blob is in this member's store, tells its unit the versions ([`Unit::versions`]), and steps
/// it on the results as one tensor of shape `[n, elements]` of the `take` edge's dtype, `n` the
/// batch's items; then it pulls again. It pulls again too when its member has joined
/// again, as the batch given for the pull before may have been lost with the channel it was said
/// on; one of the items it took last is that batch come after all, and is not taken again.
/// Its step is counted from 0 and is the step's item
/// ([`Control::Stepped`]), its seed said to the unit first, and the version it ran under is the
/// step's, as it makes the next; 0 throughout if it makes none.
///
/// Its unit gives, in the order of its edges out but the state edge, the next version of the
/// weight, as opaque bytes of any length, and its result, if it has one, of shape `[n, ...]`:
/// the version goes to the coordinator at the step, and each item's result, `...` of the edge's
/// bytes, at the item. Once it has taken every item, its state goes to the coordinator at the
/// step that is the count of its steps. It runs on through the arrangements that move only its
/// job's copies ([`learner_stays`]), each word of its said under the arrangement now ([`Under`]).
fn run_learner(
    context: &Context,
    work: &Work,
    (places, under): (&[Place], &Arc<Under>),
    (p, inbox): (usize, &mpsc::Receiver<Told>),
    stop: &AtomicBool,
) {
    let me = context.name.as_str();
    let graph = &work.graph;
    let job = graph.job.name.as_str();
    let part = &graph.parts[p];
    let failed = |item: Option<u64>, why: String| {
        under.fail(context, job, &part.name, item, why);
    };
    if let Some(why) = crate::rollouts::refused(graph) {
        return failed(None, why);
    }
    // A loop without its state's edge is refused above.
    let shape = crate::rollouts::Shape::of(graph).expect("a loop not refused has its shape");
    let device = match places.get(p) {
        Some(Place::On(device)) if device.member == me => device.clone(),
        _ => {
            return failed(
                None,
                "it is not placed on one of this member's devices".into(),
            );
        }
    };
    let mut unit = match make_unit(context, (job, work.submission), part, stop) {
        Some(Ok(unit)) => unit,
        Some(Err(why)) => return failed(None, why),
        None => return,
    };
    let take = &graph.edges[shape.take];
    let elements = take.bytes / element_bytes(take.dtype);
    // The edges its unit's outputs are on, in order: every edge out but the state edge.
    let out: Vec<usize> = (0..graph.edges.len())
        .filter(|&k| graph.edges[k].from == part.name && !graph.is_state(k))
        .collect();
    let target = work.pending.len() as u64;
    say(
        me,
        format_args!(
            "runs `{}` of the job `{job}`, the learner, taking {target} items",
            part.name
        ),
    );
    let mut outboxes = Outboxes::default();
    // Sends `bytes` on the edge `k`, under the arrangement now.
    let mut send_on = |k: usize, tensor: Tensor, bytes: Vec<u8>| -> bool {
        let tensor = Tensor {
            arrangement: under.arrangement(),
            ..tensor
        };
        send(
            context,
            stop,
            &mut outboxes.0,
            (job, under),
            k,
            tensor,
            bytes,
        )
    };
    // Says the steps it has run, by which the coordinator tells a runner begun again.
    let pull = |step: u64| {
        (context.tell)(Control::Pull {
            job: job.into(),
            submission: work.submission,
            arrangement: under.arrangement(),
            part: part.name.clone(),
            device: device.clone(),
            holds: (step > 0).then_some([0, step]).into_iter().collect(),
            copy: 0,
        });
    };
    let (mut step, mut taken, mut asked) = (0u64, 0u64, false);
    // The items it took last.
    let mut last = Vec::new();
    while taken < target {
        if stop.load(Ordering::Relaxed) {
            return;
        }
        if !asked {
            pull(step);
            asked = true;
        }
        let (items, hash) = match inbox.recv_timeout(LOOK) {
            Ok(Told::Batch(items, _)) if items == last => continue,
            Ok(Told::Batch(items, hash)) => (items, hash),
            Ok(Told::Joined) => {
                pull(step);
                continue;
            }
            Ok(Told::Given(_) | Told::Arranged) | Err(mpsc::RecvTimeoutError::Timeout) => {
                continue;
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => return,
        };
        asked = false;
        let n = items.len() as u64;
        let of = (job, work.submission);
        let path = match wait_for(stop, || held(context, of, &hash)) {
            Some(Ok(path)) => path,
            Some(Err(why)) => return failed(Some(step), why),
            None => return,
        };
        let blob = match std::fs::read(&path) {
            Ok(blob) => blob,
            Err(e) => return failed(Some(step), format!("{}: {e}", path.display())),
        };
        let (bytes, versions) = match crate::rollouts::read_batch(blob, n, take.bytes) {
            Ok(read) => read,
            Err(why) => {
                let from = &take.from;
                return failed(
                    Some(step),
                    format!("its batch {hash}, results of `{from}`, {why}"),
                );
            }
        };
        let input = Value::Host(HostTensor {
            dtype: take.dtype,
            shape: vec![n, elements],
            bytes,
        });
        if let Some(seed) = graph.job.seed
            && let Err(e) = seeded(unit.as_mut(), mag_by::item_seed(seed, step))
        {
            return failed(Some(step), e);
        }
        let told = caught(|| {
            unit.versions(&versions);
            Ok::<_, String>(())
        });
        if let Err(e) = told {
            let why = format!("its unit did not take its batch's versions: {e}");
            return failed(Some(step), why);
        }
        hold_step();
        let began = Instant::now();
        let outputs = match caught(|| unit.step(&[input])) {
            Ok(outputs) => outputs,
            Err(e) => return failed(Some(step), format!("its unit refused the step: {e}")),
        };
        if outputs.len() != out.len() {
            return failed(
                Some(step),
                format!(
                    "it made {} outputs, and it has {} edges out but its state's",
                    outputs.len(),
                    out.len()
                ),
            );
        }
        let mut hosted = Vec::with_capacity(outputs.len());
        for output in outputs {
            match caught(|| output.into_host()) {
                Ok(t) => hosted.push(t),
                Err(why) => {
                    return failed(
                        Some(step),
                        format!("what it made could not be read from the device: {why}"),
                    );
                }
            }
        }
        let seconds = began.elapsed().as_secs_f64();
        (context.tell)(Control::Stepped {
            job: job.into(),
            part: part.name.clone(),
            item: step,
            device: device.clone(),
            arrangement: under.arrangement(),
            seconds,
            settled: step > 0,
            copy: 0,
            sent: 0,
            version: shape.version.map_or(0, |_| step),
        });
        for (&k, t) in out.iter().zip(hosted) {
            let edge = &graph.edges[k];
            if edge.version_of.is_some() {
                if t.dtype != Dtype::Bytes {
                    return failed(
                        Some(step),
                        format!("it made {:?} for its weight's next version", t.dtype),
                    );
                }
                let tensor = Tensor {
                    from: part.name.clone(),
                    to: None,
                    step,
                    arrangement: 0,
                    dtype: Dtype::Bytes,
                    shape: vec![t.bytes.len() as u64],
                    bytes: t.bytes.len() as u64,
                };
                if !send_on(k, tensor, t.bytes) {
                    return;
                }
                continue;
            }
            // Its result: one for each item it took, in the order given.
            let each = &t.shape.get(1..).unwrap_or_default();
            let whole = t.shape.first() == Some(&n)
                && t.dtype == edge.dtype
                && t.bytes.len() as u64 == n * edge.bytes
                && crate::tensors::fills(t.dtype, each, edge.bytes);
            if !whole {
                return failed(
                    Some(step),
                    format!(
                        "it made {:?} of shape {:?} for {}, and {n} items' results are {:?} of \
                         shape [{n}, ...], {} bytes each",
                        t.dtype,
                        t.shape,
                        to_name(edge.to.as_deref()),
                        edge.dtype,
                        edge.bytes
                    ),
                );
            }
            for (i, &item) in items.iter().enumerate() {
                let at = i * edge.bytes as usize;
                let tensor = Tensor {
                    from: part.name.clone(),
                    to: None,
                    step: item,
                    arrangement: 0,
                    dtype: t.dtype,
                    shape: each.to_vec(),
                    bytes: edge.bytes,
                };
                if !send_on(k, tensor, t.bytes[at..at + edge.bytes as usize].to_vec()) {
                    return;
                }
            }
        }
        step += 1;
        taken += n;
        last = items;
    }
    let state = match caught(|| unit.state()) {
        Ok(named) => match crate::tensors::files(&named) {
            Ok(bytes) => bytes,
            Err(why) => return failed(None, format!("its state could not be written: {why}")),
        },
        Err(e) => return failed(None, format!("its unit gave no state: {e}")),
    };
    let tensor = Tensor {
        from: part.name.clone(),
        to: None,
        step,
        arrangement: 0,
        dtype: Dtype::Bytes,
        shape: vec![state.len() as u64],
        bytes: state.len() as u64,
    };
    if !send_on(shape.state, tensor, state) {
        return;
    }
    say(
        me,
        format_args!(
            "sent the state of `{}` of `{job}`, after its {step} steps",
            part.name
        ),
    );
    drop(outboxes);
}

/// Spawns a thread that feeds a device, its runner's: on Apple's systems at the quality of
/// service of work a user waits for (`QOS_CLASS_USER_INITIATED`). A thread spawned at the default
/// class there may run on the efficiency cores: on an Apple M5, a copy of ResNet-18 run so took 10
/// ms a step, the host's half of it, encoding the step's kernels, alone longer than the whole step
/// of the same unit run on the process's main thread (3.9 ms); at this class, 4 ms.
fn spawn_feeding<T: Send + 'static>(
    run: impl FnOnce() -> T + Send + 'static,
) -> thread::JoinHandle<T> {
    thread::spawn(move || {
        #[cfg(target_vendor = "apple")]
        // SAFETY: it sets the class of the calling thread, and is handed no pointer.
        unsafe {
            libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INITIATED, 0);
        }
        run()
    })
}

/// Runs the copy on `device` of the part of index `p` in `work`'s graph, one whose copies share
/// the job's items ([`mag_by::Graph::shares`]), until `stop`. It pulls a batch of items from the
/// coordinator once its unit is made ([`Control::Pull`]), runs each batch it is given
/// ([`Control::Given`], through `inbox`) in the order given, a service's interactive items
/// first ([`crate::queue::Queue::add`]), each item's inputs read from this
/// member's store and each result sent to the coordinator, the next items' read ([`READ_AHEAD`])
/// and the last one's sent on threads of their own while its unit steps, and pulls the next
/// batch as soon as it begins one: it holds two, so that the next is given, and its items
/// fetched, while it runs this one, and it does not stand idle for the answer. A pull said while
/// its member had no joined control channel, or on one that ended before it was answered, it
/// makes again once its member has joined again ([`Runners::joined`]); a batch it holds it runs
/// meanwhile, and then waits, holding nothing.
///
/// It runs on through an arrangement that leaves it where it is ([`copy_stays`]), with what it
/// holds: the queue made for that one gives it the same ([`crate::queue::Queue::carrying`]). A
/// pull it said under the one before and has no answer to it makes again, the queue it waited in
/// being gone.
fn run_copy(
    context: &Context,
    work: &Work,
    under: &Arc<Under>,
    (p, device, copy): (usize, &DeviceId, u32),
    inbox: &mpsc::Receiver<Told>,
    stop: &AtomicBool,
) {
    let me = context.name.as_str();
    let graph = &work.graph;
    let job = graph.job.name.as_str();
    // The part as the graph names it, for the threads that read its inputs and send its results;
    // `part`, with the version of its weights it runs under.
    let named = &graph.parts[p];
    let mut part = Cow::Borrowed(named);
    // A part whose results a learner takes holds one item at a time; one whose weight a learner
    // gives versions of runs under the latest its member holds, from an item's boundary.
    let one = graph
        .edges
        .iter()
        .any(|e| e.take.is_some() && e.from == part.name);
    let versioned: Option<crate::rollouts::Weighed> = crate::rollouts::Shape::of(graph)
        .and_then(|shape| shape.versioned(graph))
        .filter(|&(q, _)| q == p)
        .map(|(_, blob)| (job.to_string(), part.name.clone(), blob));
    let stale = crate::rollouts::Shape::of(graph).and_then(|shape| shape.take(graph).1);
    let mut version: u64 = 0;
    let mut unit = match make_unit(context, (job, work.submission), &part, stop) {
        Some(Ok(unit)) => unit,
        Some(Err(why)) => return under.fail(context, job, &part.name, None, why),
        None => return,
    };
    // Each pull says what the copy holds: the items given it that it has not finished, those it
    // began since its last pull that was answered, those whose results its sender has not sent
    // yet, and those whose results it sent since then, which may not have reached the coordinator
    // yet (an outbox holds a result until its line is in the ledger, and then the item leaves the
    // queue). Named, they are not given again, to it or to another copy, while their results are on
    // the way: so a pull made again names what the one with no answer named, which nobody may have
    // heard. The arrangement it is said under is given back.
    let sending = Mutex::new(Sending::default());
    let sending = &sending;
    let pull = |batch: &VecDeque<u64>, next: &[u64], ran: &mut Vec<u64>, unheard: &mut Vec<u64>| {
        unheard.append(ran);
        let mut holds: Vec<u64> = batch.iter().chain(next).copied().collect();
        {
            let mut sending = sending.lock().unwrap_or_else(|e| e.into_inner());
            holds.extend(sending.queued.iter().copied());
            unheard.append(&mut sending.sent);
        }
        holds.extend(&*unheard);
        holds.sort_unstable();
        holds.dedup();
        let arrangement = under.arrangement();
        (context.tell)(Control::Pull {
            job: job.into(),
            submission: work.submission,
            arrangement,
            part: named.name.clone(),
            device: device.clone(),
            holds: crate::placed::runs(&holds),
            copy,
        });
        arrangement
    };
    say(
        me,
        format_args!(
            "runs copy {copy} of `{}` of the job `{job}` on {device}, pulling its items",
            part.name
        ),
    );
    // The batch it runs, and the one given to it while it ran that one.
    let (mut batch, mut next): (VecDeque<u64>, Vec<u64>) = Default::default();
    // The items it began since it last pulled, and those it ran that the pulls with no answer yet
    // named.
    let (mut ran, mut unheard): (Vec<u64>, Vec<u64>) = Default::default();
    // The arrangement its last pull was said under, while it has no answer.
    let mut asked = Some(pull(&batch, &next, &mut ran, &mut unheard));
    // The device is kept fed: the next item's inputs are read, and each step's results sent, on
    // threads of their own while the unit steps. A device fed one step at a time with a pause
    // between them may run them at a lower clock: on an Apple M6, a pause of 0.3 ms after each
    // step, the time reading an item and sending a result took here, made its steps 2.5 times
    // as long.
    let (halt, unsent) = (AtomicBool::new(false), AtomicBool::new(false));
    let (halt, unsent) = (&halt, &unsent);
    thread::scope(|scope| {
        // However the copy ends, its reader stops waiting for an item's blob.
        let _halt = Raise(halt);
        let (ask, asked_for) = mpsc::channel::<u64>();
        let (read, reads) = mpsc::channel::<(u64, Read)>();
        scope.spawn(move || {
            for item in asked_for {
                if read
                    .send((item, read_inputs(context, halt, work, named, item)))
                    .is_err()
                {
                    return;
                }
            }
        });
        // The sender holds the outboxes, which it drops, flushing them, before the copy ends. It
        // takes one item's results while it sends another's: a copy whose results cannot be sent
        // stops stepping two items later, as one that sent them itself stopped at a full outbox,
        // rather than holding the results of all it is given.
        let (made, to_send) = mpsc::sync_channel::<(u64, u64, Vec<(usize, HostTensor)>)>(1);
        scope.spawn(move || {
            let mut outboxes = Outboxes::default();
            for (item, arrangement, outputs) in to_send {
                for (k, value) in outputs {
                    let edge = &graph.edges[k];
                    let tensor = Tensor {
                        from: named.name.clone(),
                        to: edge.to.clone(),
                        step: item,
                        arrangement,
                        dtype: value.dtype,
                        shape: value.shape,
                        bytes: edge.bytes,
                    };
                    if !send(
                        context,
                        stop,
                        &mut outboxes.0,
                        (job, under),
                        k,
                        tensor,
                        value.bytes,
                    ) {
                        unsent.store(true, Ordering::Relaxed);
                        return;
                    }
                }
                let mut sending = sending.lock().unwrap_or_else(|e| e.into_inner());
                sending.queued.remove(&item);
                sending.sent.push(item);
            }
        });
        // The items whose inputs the reader was asked for, not yet taken: the first of the batch.
        let mut reading: VecDeque<u64> = VecDeque::new();
        let mut settling = Settling::default();
        loop {
            // A step boundary: stopped, or a result it made not sent, it begins no step.
            if stop.load(Ordering::Relaxed) || unsent.load(Ordering::Relaxed) {
                return;
            }
            if batch.is_empty() {
                batch.extend(next.drain(..));
            }
            // No batch after the one it runs: it pulls the next as soon as it begins this one; one
            // whose results are taken, once it has run what it holds.
            if next.is_empty() && asked.is_none() && (!one || batch.is_empty()) {
                asked = Some(pull(&batch, &next, &mut ran, &mut unheard));
            }
            let told = if batch.is_empty() {
                match inbox.recv_timeout(LOOK) {
                    Ok(told) => Some(told),
                    Err(mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(mpsc::RecvTimeoutError::Disconnected) => return,
                }
            } else {
                inbox.try_recv().ok()
            };
            if let Some(told) = told {
                match told {
                    // Items it holds already, from a pull said again around a join whose first
                    // answer came after all, are not taken twice: each would run twice.
                    Told::Given(items) => {
                        asked = None;
                        unheard.clear();
                        for item in items {
                            if !batch.contains(&item) && !next.contains(&item) {
                                next.push(item);
                            }
                        }
                    }
                    // Its pull may have been said on the channel that ended, or on none.
                    Told::Joined if asked.is_some() => {
                        asked = Some(pull(&batch, &next, &mut ran, &mut unheard));
                    }
                    // It runs on, its settled window again. Its pull, said under an arrangement
                    // before, waits in no queue now; one it said under this one already does.
                    Told::Arranged => {
                        settling.begin_again();
                        if asked.is_some_and(|said| said != under.arrangement()) {
                            asked = Some(pull(&batch, &next, &mut ran, &mut unheard));
                        }
                    }
                    Told::Joined | Told::Batch(..) => {}
                }
                continue;
            }
            let Some(item) = batch.pop_front() else {
                continue;
            };
            ran.push(item);
            if reading.front() == Some(&item) {
                reading.pop_front();
            } else {
                // Asked for none, or for others, whose inputs are dropped as they come.
                reading.clear();
                if ask.send(item).is_err() {
                    return;
                }
            }
            let Some(inputs) = taken(&reads, stop, item) else {
                return;
            };
            // At the item's boundary, the latest version of its weight held here, if later: once
            // its inputs are here, as one may have come whole while they were waited for. With
            // none under which its result may still be taken, it waits for one.
            let mut latest = None;
            if let Some(weight) = &versioned {
                let versions = &context.versions;
                let mut said = false;
                let found = wait_for(stop, || {
                    let later = versions.latest(weight, version, |h| {
                        let path = context.store.path(h)?;
                        std::fs::metadata(path).and_then(|m| m.modified()).ok()
                    });
                    let under = later.as_ref().map_or(version, |(v, _)| *v);
                    if versions.may_take(weight, under, stale) {
                        return Some(Ok(later));
                    }
                    let newest = versions.newest(weight)?;
                    if let Some(Err(why)) = held(context, (job, work.submission), &newest) {
                        return Some(Err(why));
                    }
                    if !std::mem::replace(&mut said, true) {
                        say(
                            me,
                            format_args!(
                                "copy {copy} of `{}` of `{job}` waits with item {item} for a later \
                                 version of its weight {}: no result made under version {under} \
                                 would be taken now",
                                part.name, weight.2
                            ),
                        );
                    }
                    None
                });
                match found {
                    Some(Ok(later)) => latest = later.map(|(v, hash)| (weight, v, hash)),
                    Some(Err(why)) => {
                        return under.fail(context, job, &part.name, Some(item), why);
                    }
                    None => return,
                }
            }
            if let Some((weight, v, hash)) = latest {
                let of = (job, work.submission);
                match take_version(context, of, (&part, unit.as_mut()), (weight.2, &hash), stop) {
                    Some(Ok(remade)) => {
                        say(
                            me,
                            format_args!(
                                "copy {copy} of `{}` of `{job}` runs under version {v} of its \
                                 weight {} from item {item}",
                                part.name, weight.2
                            ),
                        );
                        let mut changed = part.into_owned();
                        changed.weights[weight.2].hash = hash.to_string();
                        part = Cow::Owned(changed);
                        if let Some(remade) = remade {
                            unit = remade;
                        }
                        version = v;
                        // The versions too old for a result made under them to be taken are of
                        // no more use: dropped, unless this member is the coordinator, which
                        // holds them for the others.
                        if *me != *context.coordinator {
                            for hash in context
                                .versions
                                .forget_before(weight, v.saturating_sub(stale.unwrap_or(0)))
                            {
                                if *hash != *graph.parts[p].weights[weight.2].hash {
                                    let _ = context.store.remove(&hash);
                                }
                            }
                        }
                    }
                    Some(Err(why)) => {
                        return under.fail(context, job, &part.name, Some(item), why);
                    }
                    None => return,
                }
            }
            let turn = settling.next();
            // The next items' inputs read while this one steps.
            for next_item in to_read(&batch, &mut reading) {
                if ask.send(next_item).is_err() {
                    return;
                }
            }
            let inputs = match inputs {
                Some(Ok(inputs)) => inputs.into_iter().map(Value::Host).collect(),
                Some(Err(why)) => {
                    return under.fail(context, job, &part.name, Some(item), why);
                }
                None => return,
            };
            let Some((outputs, arrangement)) = step_part(
                context,
                work,
                under,
                (p, device, copy),
                (unit.as_mut(), &|_| false, false),
                (&mut settling, turn),
                (item, version),
                inputs,
            ) else {
                return;
            };
            let outputs: Vec<(usize, HostTensor)> =
                outputs.into_iter().map(|(k, v)| (k, hosted(v))).collect();
            sending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .queued
                .insert(item);
            if made.send((item, arrangement, outputs)).is_err() {
                return;
            }
        }
    })
}

/// How many items a copy has its reader read ahead of the one it steps: so that a read that takes
/// longer than a step now and then does not hold the device up. A copy of ResNet-18 on a CUDA card
/// whose 36000 items, 21 GB, were not all in the page cache waited for its one item read ahead for
/// 3% to 30% of its steps' time; its reads took 4 to 15 ms an item where its steps took 8.5.
/// It reads ahead within the batch it runs, not into the next it holds: the first item of each
/// batch, one every 2 s of steps, is read as it comes. Four items' inputs are held at once, with
/// no bound in bytes: items of 100 MB hold 400 MB.
const READ_AHEAD: usize = 4;

/// The items of `batch` a copy asks its reader for next, `reading` being those it asked for and has
/// not taken, the first of `batch`: up to [`READ_AHEAD`] in all, added to `reading`.
fn to_read(batch: &VecDeque<u64>, reading: &mut VecDeque<u64>) -> Vec<u64> {
    let more: Vec<u64> = batch
        .iter()
        .skip(reading.len())
        .take(READ_AHEAD.saturating_sub(reading.len()))
        .copied()
        .collect();
    reading.extend(&more);
    more
}

/// A copy's results on the way to its sender: the items whose results it has not sent yet, and
/// those whose results it sent since the copy last pulled.
#[derive(Default)]
struct Sending {
    queued: BTreeSet<u64>,
    sent: Vec<u64>,
}

/// An item's inputs as [`read_inputs`] gives them.
type Read = Option<Result<Vec<HostTensor>, String>>;

/// Raises its flag when dropped.
struct Raise<'a>(&'a AtomicBool);

impl Drop for Raise<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// The inputs the reader read for `item`, once it has: those it read for an item asked for
/// before, which the copy no longer runs next, are passed over. `None` if stopped first, or if
/// the reader has ended.
fn taken(reads: &mpsc::Receiver<(u64, Read)>, stop: &AtomicBool, item: u64) -> Option<Read> {
    loop {
        match reads.recv_timeout(LOOK) {
            Ok((read, inputs)) if read == item => return Some(inputs),
            Ok(_) => {}
            Err(mpsc::RecvTimeoutError::Timeout) if stop.load(Ordering::Relaxed) => return None,
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => return None,
        }
    }
}

/// The inputs of item `item` of the copy's part, each read from the store once it is fetched;
/// why not, if one could not be read; `None` if stopped first.
fn read_inputs(
    context: &Context,
    stop: &AtomicBool,
    work: &Work,
    part: &mag_by::Part,
    item: u64,
) -> Read {
    let mut inputs = Vec::new();
    for edge in work
        .graph
        .edges
        .iter()
        .filter(|e| e.to.as_deref() == Some(part.name.as_str()))
    {
        if !work.graph.inputs.iter().any(|i| i.name == edge.from) {
            continue;
        }
        match read_item(context, stop, (work, &edge.from), item, edge.dtype)? {
            Ok(value) => inputs.push(value),
            Err(why) => {
                return Some(Err(format!(
                    "its input `{}` could not be read: {why}",
                    edge.from
                )));
            }
        }
    }
    Some(Ok(inputs))
}

/// `unit`, the unit of `part`, given the blob `hash` as its weight of index `blob`, the next
/// version of it ([`Unit::weight`]): `None` within if it took it so, and otherwise the unit made
/// again with its weights, that one replaced. Why not, if it could do neither; `None` if
/// stopped first.
#[allow(clippy::type_complexity)]
fn take_version(
    context: &Context,
    of: (&str, u64),
    (part, unit): (&mag_by::Part, &mut dyn Unit),
    (blob, hash): (usize, &str),
    stop: &AtomicBool,
) -> Option<Result<Option<Box<dyn Unit>>, String>> {
    let Some(path) = context.store.path(hash) else {
        return Some(Err(format!(
            "the version {hash} is not in this member's store"
        )));
    };
    let bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
    let mut changed = part.clone();
    changed.weights[blob].hash = hash.to_string();
    changed.weights[blob].bytes = bytes;
    let weight = Weight {
        blob: &changed.weights[blob],
        path: &path,
    };
    match caught(|| unit.weight(blob, weight)) {
        Ok(true) => Some(Ok(None)),
        Ok(false) => match make_unit(context, of, &changed, stop)? {
            Ok(unit) => Some(Ok(Some(unit))),
            Err(why) => Some(Err(why)),
        },
        Err(e) => Some(Err(format!(
            "its unit did not take the version {hash} of its weight {blob}: {e}"
        ))),
    }
}

/// What `call`, a call into a unit or onto its device, gives, and why it gave nothing: the error it
/// returned, or what it panicked with, as a library whose device is out of memory may. So a unit
/// that panics fails its part as one that refuses does ([`Under::fail`]), and its job ends with
/// why. Left to end its runner's thread, the panic was said to nobody: the job kept its devices and
/// waited for good.
///
/// It does not cover:
/// - a program that ends without unwinding, as an abort does, a panic in a build that aborts at
///   one, or a kill: its member is lost then, as any program's that ends;
/// - a panic on a thread of the unit's own that the call does not raise again in its runner's;
/// - what the panic leaves of the device. The unit is dropped with its runner, but the device's
///   memory and its client are the whole program's: what the unit's library does not free, and a
///   client left unfit for work, the other jobs on the device find so.
fn caught<T, E: fmt::Display>(call: impl FnOnce() -> Result<T, E>) -> Result<T, String> {
    // Nothing the call left half done is used after: the runner ends at the error, and its unit
    // with it.
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(call)) {
        Ok(done) => done.map_err(|e| e.to_string()),
        Err(panic) => {
            let said = (panic.downcast_ref::<String>().map(String::as_str))
                .or_else(|| panic.downcast_ref::<&str>().copied());
            Err(format!("it panicked: {}", said.unwrap_or("it says no why")))
        }
    }
}

/// Says `seed` to `unit` as its next step's ([`Unit::seed`]); why it did not take it.
fn seeded(unit: &mut dyn Unit, seed: u64) -> Result<(), String> {
    let told = caught(|| {
        unit.seed(seed);
        Ok::<_, String>(())
    });
    told.map_err(|e| format!("its unit did not take its step's seed: {e}"))
}

/// Where the blob `hash` of a job's submission `of` is kept here, once it is fetched; `None` while
/// it is on its way. Why not, if it came and could not be written to the store, as on a full disk:
/// what needs it fails, as the coordinator's own store ends a job. The fetch is made again all the
/// same ([`crate::fetch`]), but nothing says that the disk will ever have room, and the job would
/// keep its devices and wait for good.
fn held(
    context: &Context,
    of: (&str, u64),
    hash: &str,
) -> Option<Result<std::path::PathBuf, String>> {
    if let Some(path) = context.store.path(hash) {
        return Some(Ok(path));
    }
    let why = context.wants.as_ref()?.unkept(of, hash)?;
    Some(Err(format!("{hash} was not kept ({why})")))
}

/// The unit of `part` of a job's submission `of`, made with its weights once they are fetched; why
/// not, if it could not be made; `None` if stopped first.
fn make_unit(
    context: &Context,
    of: (&str, u64),
    part: &mag_by::Part,
    stop: &AtomicBool,
) -> Option<Result<Box<dyn Unit>, String>> {
    let paths = match wait_for(stop, || {
        (part.weights.iter())
            .map(|w| held(context, of, &w.hash))
            .collect::<Option<Result<Vec<_>, _>>>()
    })? {
        Ok(paths) => paths,
        Err(why) => return Some(Err(format!("its weight {why}"))),
    };
    let weights: Vec<Weight<'_>> = part
        .weights
        .iter()
        .zip(&paths)
        .map(|(blob, path)| Weight { blob, path })
        .collect();
    Some(
        caught(|| context.registry.make(&part.unit, &weights))
            .map_err(|e| format!("its unit could not be made: {e}")),
    )
}

/// Runs one step of the part of index `p` in `work`'s graph, its unit `unit` on `device`, on the
/// item `item` with `inputs`, under the version `version` of its weights
/// ([`crate::rollouts`]), its seed said to the unit first if the job states one ([`Unit::seed`]),
/// and says how long it took ([`Control::Stepped`]): what it made, by
/// the index of the edge out that carries each, in the order of its edges out, and the
/// arrangement the step was said under, which its outputs say too. `None` once the part has failed,
/// its unit refusing the step or making outputs its edges do not carry, which is said
/// ([`Under::fail`]).
///
/// What it made for an edge `kept` says is to a part on this member stays as the unit gave it, on
/// the device if there; anything else is brought to host memory ([`hosted`]). An input on the
/// device, to a unit that does not take one ([`Unit::takes_device`]), is brought to host memory
/// first. Both are inside the step's seconds: the step that made a value for another member, or
/// a result, pays for bringing it back, and the step whose unit takes only host values, for its
/// inputs. A step that gives a value on the device may return before the device has done its work,
/// which the next step to wait on it then pays for: within a member, a step's seconds are its
/// part's only together with those of the parts that take what it makes.
/// After a runner's first [`mag_mortar::TRIAL_STEPS`] settled items, one item in this many is
/// settled: the rest leave their work queued on the device for the part after them, as the member
/// runs fastest ([`Settling`]).
pub(crate) const SETTLE_EVERY: u64 = 32;

/// Which of a runner's items it settles, and whether the device has work of the runner's queued
/// that nothing has waited for. A step is settled, its seconds its part's own
/// (`mag_by::Control::Stepped`), where the device had nothing of the runner's queued when it began
/// and had finished what it made when it ended: in a settled item the runner waits for the device
/// before the item's first step, outside its seconds, and at the end of each step that keeps a
/// value on the device, inside them. A step whose values all go to host memory is settled wherever
/// nothing was queued before it, so a job whose units take and give host values alone has every
/// step settled but its runner's first item's, which makes the device's kernels and is settled in
/// none: a part's trace begins after it.
#[derive(Debug, Default)]
struct Settling {
    items: u64,
    queued: bool,
}

/// One item's turn of a [`Settling`]: whether it is the runner's first, and whether it is settled.
#[derive(Clone, Copy, Debug)]
struct Turn {
    first: bool,
    settle: bool,
}

impl Settling {
    /// The next item's turn: the first is not settled, the next [`mag_mortar::TRIAL_STEPS`] are,
    /// and after them one in every [`SETTLE_EVERY`].
    fn next(&mut self) -> Turn {
        let n = self.items;
        self.items += 1;
        Turn {
            first: n == 0,
            settle: n >= 1 && (n <= mag_mortar::TRIAL_STEPS || n.is_multiple_of(SETTLE_EVERY)),
        }
    }

    /// Its runner runs on under another arrangement ([`copy_stays`]), which may be the first the
    /// pool measures it under: the next [`mag_mortar::TRIAL_STEPS`] items are settled again. None
    /// is the runner's first, whose kernels are made, but where it has run none.
    fn begin_again(&mut self) {
        self.items = self.items.min(1);
    }
}

/// Waits for the device to finish what this thread gave it, where the build has one: the runner's
/// own work, as its units step on its thread (`dash_mag::synchronize`); what another thread gave
/// the device it may not wait for.
fn synchronize() -> Result<(), String> {
    #[cfg(any(feature = "flex", feature = "cuda", feature = "rocm", feature = "mlx"))]
    dash_mag::synchronize().map_err(|e| format!("waiting for the device: {}", e.0))?;
    Ok(())
}

/// Evaluates the values `made` keeps on the device and waits for the device, where the build has
/// one: whether any was kept.
fn settle(made: &[(usize, Value)]) -> Result<bool, String> {
    #[cfg(any(feature = "flex", feature = "cuda", feature = "rocm", feature = "mlx"))]
    {
        let held: Vec<&dash_mag::Tensor> = made
            .iter()
            .filter_map(|(_, v)| match v {
                Value::Device(d) => Some(&d.0),
                Value::Host(_) => None,
            })
            .collect();
        if held.is_empty() {
            return Ok(false);
        }
        dash_mag::eval(&held).map_err(|e| format!("evaluating what it made: {}", e.0))?;
        synchronize()?;
        Ok(true)
    }
    #[cfg(not(any(feature = "flex", feature = "cuda", feature = "rocm", feature = "mlx")))]
    {
        let _ = made;
        Ok(false)
    }
}

/// Whether `made` keeps a value on the device.
fn keeps_device(made: &[(usize, Value)]) -> bool {
    made.iter().any(|(_, v)| !matches!(v, Value::Host(_)))
}

#[allow(clippy::too_many_arguments)]
fn step_part(
    context: &Context,
    work: &Work,
    under: &Under,
    (p, device, copy): (usize, &DeviceId, u32),
    (unit, kept, back): (&mut dyn Unit, &dyn Fn(usize) -> bool, bool),
    (settling, turn): (&mut Settling, Turn),
    (item, version): (u64, u64),
    mut inputs: Vec<Value>,
) -> Option<(Vec<(usize, Value)>, u64)> {
    let graph = &work.graph;
    let job = graph.job.name.as_str();
    let part = &graph.parts[p];
    let failed = |reason: String| {
        under.fail(context, job, &part.name, Some(item), reason);
    };
    // A settled item begins with nothing of the runner's queued on the device.
    if turn.settle && settling.queued {
        if let Err(why) = caught(synchronize) {
            failed(why);
            return None;
        }
        settling.queued = false;
    }
    let clear = !settling.queued;
    // A job that states a seed has each item's said to its unit before the item's step.
    if let Some(seed) = graph.job.seed
        && let Err(why) = seeded(unit, mag_by::item_seed(seed, item))
    {
        failed(why);
        return None;
    }
    let before = under.arrangement();
    hold_step();
    let began = Instant::now();
    if let Err(why) = caught(|| hand_in(unit.takes_device(), &mut inputs)) {
        failed(why);
        return None;
    }
    // A back part's step is its forward part's unit's step back.
    let stepped = caught(|| match back {
        true => unit.back(&inputs),
        false => unit.step(&inputs),
    });
    let outputs = match stepped {
        Ok(outputs) => outputs,
        Err(e) => {
            let what = if back { "step back" } else { "step" };
            failed(format!("its unit refused the {what}: {e}"));
            return None;
        }
    };
    // A unit over the device's tensors may leave work queued there though it keeps nothing on
    // it, as a back part's step that sends only its state later: its step waits for the device
    // on a settled turn all the same, and otherwise leaves that work to the next.
    let device_work = unit.takes_device();
    let made = caught(|| {
        let made = hand_out(graph, &part.name, outputs, kept)?;
        let mut waited = turn.settle && settle(&made)?;
        if turn.settle && !waited && device_work {
            synchronize()?;
            waited = true;
        }
        Ok::<_, String>((made, waited))
    });
    let seconds = began.elapsed().as_secs_f64();
    // The bytes it sends to parts on other members: every output not kept here but a result.
    let sent: u64 = match &made {
        Ok((made, _)) => (made.iter())
            .filter(|(k, _)| !kept(*k) && graph.edges[*k].to.is_some())
            .map(|(_, v)| match v {
                Value::Host(t) => t.bytes.len() as u64,
                #[allow(unreachable_patterns)]
                _ => 0,
            })
            .sum(),
        Err(_) => 0,
    };
    let settled = match &made {
        Ok((made, waited)) => {
            let queues = (keeps_device(made) || device_work) && !waited;
            settling.queued |= queues;
            !turn.first && clear && !queues
        }
        Err(_) => false,
    };
    // Its runner moved on to another arrangement meanwhile, the step is said under that one, and is
    // no figure of it: another copy may have come onto the device, or left it.
    let arrangement = under.arrangement();
    (context.tell)(Control::Stepped {
        job: job.into(),
        part: part.name.clone(),
        item,
        device: device.clone(),
        arrangement,
        seconds,
        settled: settled && arrangement == before,
        copy,
        sent,
        version,
    });
    match made {
        Ok((made, _)) => Some((made, arrangement)),
        Err(why) => {
            failed(why);
            None
        }
    }
}

/// `inputs` as a unit is given them: each on the device brought to host memory, unless the unit
/// takes device values; or why one could not be.
fn hand_in(takes_device: bool, inputs: &mut [Value]) -> Result<(), String> {
    if takes_device {
        return Ok(());
    }
    for (index, input) in inputs.iter_mut().enumerate() {
        if !matches!(input, Value::Host(_)) {
            let t = std::mem::replace(input, empty_value())
                .into_host()
                .map_err(|why| {
                    format!("its input {index} could not be read from the device: {why}")
                })?;
            *input = Value::Host(t);
        }
    }
    Ok(())
}

/// What the part `part` of `graph` made, `outputs` in the order of its edges out, by the index of
/// the edge that carries each: each held to its edge ([`output_refused`]), and brought to host
/// memory unless `kept` says its edge is to a part on this member; or why not.
fn hand_out(
    graph: &Graph,
    part: &str,
    outputs: Vec<Value>,
    kept: &dyn Fn(usize) -> bool,
) -> Result<Vec<(usize, Value)>, String> {
    // A back part's state edge is not a step's: its state goes on it once, after the items.
    let out: Vec<usize> = (0..graph.edges.len())
        .filter(|&k| graph.edges[k].from == part && !graph.is_state(k))
        .collect();
    if outputs.len() != out.len() {
        return Err(format!(
            "it made {} outputs, and it has {} edges out",
            outputs.len(),
            out.len()
        ));
    }
    let mut made = Vec::with_capacity(out.len());
    for (k, output) in out.into_iter().zip(outputs) {
        if let Some(why) = output_refused(&output, &graph.edges[k]) {
            return Err(why);
        }
        if kept(k) || matches!(output, Value::Host(_)) {
            made.push((k, output));
            continue;
        }
        let t = output.into_host().map_err(|why| {
            format!(
                "what it made for {} could not be read from the device: {why}",
                to_name(graph.edges[k].to.as_deref())
            )
        })?;
        made.push((k, Value::Host(t)));
    }
    Ok(made)
}

/// A value [`step_part`] brought to host memory, as it brings every one not kept for a part on
/// this member.
fn hosted(value: Value) -> HostTensor {
    match value {
        Value::Host(t) => t,
        #[cfg(any(feature = "flex", feature = "cuda", feature = "rocm", feature = "mlx"))]
        Value::Device(_) => unreachable!("a value not kept on the member is in host memory"),
    }
}

/// A value of no elements, put in an input's place while it is brought to host memory.
fn empty_value() -> Value {
    Value::Host(HostTensor {
        dtype: Dtype::Bytes,
        shape: Vec::new(),
        bytes: Vec::new(),
    })
}

/// The part `part` of `job`'s submission `submission`, run on the placing `places` its arrangement
/// `arrangement` made, failed, at the item `item` if it had begun one, for `reason`: said here, and
/// to the coordinator, so that it ends the job as failed instead of waiting for results that will
/// not come ([`Control::Failed`]).
fn fail(
    context: &Context,
    (job, submission, arrangement): (&str, u64, u64),
    places: &[Place],
    part: &str,
    item: Option<u64>,
    reason: String,
) {
    let me = context.name.as_str();
    match item {
        Some(item) => say(
            me,
            format_args!("stops the job `{job}` at item {item}: the part `{part}`: {reason}"),
        ),
        None => say(
            me,
            format_args!("does not run the part `{part}` of `{job}`: {reason}"),
        ),
    }
    (context.tell)(Control::Failed {
        job: job.into(),
        submission,
        part: part.into(),
        places: places.to_vec(),
        arrangement: Some(arrangement),
        item,
        reason,
    });
}

/// A runner's outboxes, by the member each sends to. Dropped, however the runner ends, it waits
/// until each has had what it holds taken or dropped and has closed its channel, for at most
/// [`FLUSH`] ([`close_all`]): so that a member stopped on its notice, or giving a device back, has
/// had what its last steps made taken before it says it leaves or gave it back, where it can be.
/// An outbox not emptied by then goes on.
#[derive(Default)]
struct Outboxes(BTreeMap<String, Outbox>);

impl Drop for Outboxes {
    fn drop(&mut self) {
        close_all(
            std::mem::take(&mut self.0).into_values(),
            Instant::now() + FLUSH,
        );
    }
}

/// Item `item` of the input `input` of `work`'s job, read from the store once it is fetched, as a
/// tensor of `dtype` and of the shape the input's items were handed in with ([`item_of`]); `None`
/// if stopped first.
fn read_item(
    context: &Context,
    stop: &AtomicBool,
    (work, input): (&Work, &str),
    item: u64,
    dtype: Dtype,
) -> Option<Result<HostTensor, String>> {
    let (hash, items) = match item_of(context, stop, work, input, item)? {
        Ok(found) => found,
        Err(why) => return Some(Err(why)),
    };
    let of = (work.graph.job.name.as_str(), work.submission);
    let path = match wait_for(stop, || held(context, of, &hash))? {
        Ok(path) => path,
        Err(why) => return Some(Err(why)),
    };
    Some(
        std::fs::read(&path)
            .map_err(|e| format!("{}: {e}", path.display()))
            .and_then(|bytes| item_tensor(&items, item, dtype, bytes)),
    )
}

/// The hash of item `item` of the input `input` of `work`'s job, and that input's items as held:
/// as `work` gives them, or, for an item asked of a service after its runner began, as what is
/// placed here gives them once the ask is told ([`Control::Asked`]), its items left out. Why not,
/// if the job has no such item; `None` if stopped first.
fn item_of<'a>(
    context: &Context,
    stop: &AtomicBool,
    work: &'a Work,
    input: &str,
    item: u64,
) -> Option<Result<(String, Cow<'a, mag_by::InputItems>), String>> {
    let held = work.items.iter().find(|i| i.input == input);
    let index = usize::try_from(item).ok();
    if let Some((items, hash)) = held.and_then(|i| Some((i, i.items.get(index?)?))) {
        return Some(Ok((hash.clone(), Cow::Borrowed(items))));
    }
    if !work.service {
        return Some(Err(format!("it has no item {item}")));
    }
    let job = work.graph.job.name.as_str();
    wait_for(stop, || {
        let placed = context.placed.lock().unwrap_or_else(|e| e.into_inner());
        let w = placed
            .work(job)
            .filter(|w| w.submission == work.submission)?;
        let items = w.items.iter().find(|i| i.input == input)?;
        let hash = items.items.get(index?)?;
        Some(Ok((
            hash.clone(),
            Cow::Owned(mag_by::InputItems {
                input: items.input.clone(),
                dtype: items.dtype,
                shape: items.shape.clone(),
                items: Vec::new(),
            }),
        )))
    })
}

/// Item `item` of `items`, its bytes `bytes`, as a tensor of `dtype` and of the items' shape;
/// refused, with why, if the bytes do not fill that shape exactly.
fn item_tensor(
    items: &mag_by::InputItems,
    item: u64,
    dtype: Dtype,
    bytes: Vec<u8>,
) -> Result<HostTensor, String> {
    let n = bytes.len() as u64;
    let whole = items
        .shape
        .iter()
        .try_fold(element_bytes(dtype), |m, &d| m.checked_mul(d));
    if whole != Some(n) {
        return Err(format!(
            "its item {item} has {n} bytes, and a {dtype:?} tensor of shape {:?} has {}",
            items.shape,
            whole.map_or("more than can be counted".into(), |w| w.to_string())
        ));
    }
    Ok(HostTensor {
        dtype,
        shape: items.shape.clone(),
        bytes,
    })
}

/// Sends `tensor`, what the edge `edge` carries, as [`Placed::may_send`] allows when it is sent:
/// to this member itself through its `deliver`, or to the outbox of the member it goes to, made
/// once and kept in `outboxes`, which holds it until that member says it took it. While it may
/// not, it looks again, until `stop`; false then. It looks once even when stopped: a step that
/// ran, and was said to have run, hands on what it made if it can, rather than leave it to run
/// again. False too once a receiver refused what the runner sent it for good: the runner has failed
/// its part ([`Outbox::push`]). And false once the job's work here is another submission's, or
/// another arrangement's that begins the part again or takes it from this member
/// ([`Placed::runs_through`]): what this runner made is not for it.
fn send(
    context: &Context,
    stop: &AtomicBool,
    outboxes: &mut BTreeMap<String, Outbox>,
    (job, under): (&str, &Arc<Under>),
    edge: usize,
    tensor: Tensor,
    bytes: Vec<u8>,
) -> bool {
    let me = context.name.as_str();
    let (submission, arrangement) = (under.submission, tensor.arrangement);
    let mut said = String::new();
    loop {
        let (to, first_pending) = {
            let placed = context.placed.lock().unwrap_or_else(|e| e.into_inner());
            // The job's work now another submission's, or another arrangement's, and this runner
            // begun again or gone: what it made is not for it, nor may it be sent as that work's
            // edges allow.
            let stays = |part: &str| placed.runs_through(job, part) && placed.makes(job, part, me);
            if placed.submission(job) != Some(submission)
                || (placed.arranged(job) != Some(arrangement) && !stays(&tensor.from))
            {
                return false;
            }
            (
                placed
                    .may_send(me, &context.coordinator, job, edge)
                    .map(str::to_string),
                placed.first_pending(job),
            )
        };
        let why = match to {
            Ok(to) if to == me => {
                // Handed on within the member: no channel counts it.
                let _ = (context.deliver)(Arrived {
                    job: job.into(),
                    submission,
                    arrangement,
                    first_pending,
                    peer: me.into(),
                    channel: 0,
                    tensor,
                    bytes,
                });
                return true;
            }
            Ok(to) => {
                return outboxes
                    .entry(to.clone())
                    .or_insert_with(|| Outbox::new(context, job, under, &to))
                    .push(edge, tensor, bytes, stop);
            }
            Err(why) => why,
        };
        if why != said {
            say(
                me,
                format_args!(
                    "does not send what `{}` made for {} at item {} of `{job}` yet: {why}",
                    tensor.from,
                    to_name(tensor.to.as_deref()),
                    tensor.step
                ),
            );
            said = why;
        }
        if stop.load(Ordering::Relaxed) {
            return false;
        }
        thread::sleep(RESEND);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_copy_reads_up_to_four_items_ahead_of_the_one_it_steps_in_its_batch() {
        let batch: VecDeque<u64> = (10..20).collect();
        let mut reading = VecDeque::new();
        assert_eq!(to_read(&batch, &mut reading), [10, 11, 12, 13]);
        // Two taken: two more asked for, in the batch's order.
        let batch: VecDeque<u64> = (12..20).collect();
        reading.drain(..2);
        assert_eq!(to_read(&batch, &mut reading), [14, 15]);
        assert_eq!(reading, [12, 13, 14, 15]);
        // Nothing past the batch's end.
        let batch: VecDeque<u64> = (18..20).collect();
        let mut reading = VecDeque::from([18]);
        assert_eq!(to_read(&batch, &mut reading), [19]);
        assert_eq!(
            to_read(&VecDeque::new(), &mut VecDeque::new()),
            Vec::<u64>::new()
        );
    }

    #[cfg(target_vendor = "apple")]
    #[test]
    fn a_thread_that_feeds_a_device_runs_at_the_class_of_work_a_user_waits_for() {
        let class = || {
            let (mut class, mut priority) = (libc::qos_class_t::QOS_CLASS_UNSPECIFIED, 0);
            // SAFETY: it reads the class of the calling thread into the two places given.
            let read = unsafe {
                libc::pthread_get_qos_class_np(libc::pthread_self(), &mut class, &mut priority)
            };
            assert_eq!(read, 0);
            class as u32
        };
        let initiated = libc::qos_class_t::QOS_CLASS_USER_INITIATED as u32;
        // Spawned from a thread of a lower class, which a plain thread inherits: so that the class
        // it is spawned at is its own doing.
        thread::spawn(move || {
            // SAFETY: it sets the class of the calling thread, and is handed no pointer.
            let set = unsafe {
                libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_UTILITY, 0)
            };
            assert_eq!(set, 0);
            assert_ne!(thread::spawn(class).join().unwrap(), initiated);
            assert_eq!(spawn_feeding(class).join().unwrap(), initiated);
        })
        .join()
        .unwrap();
    }

    #[test]
    fn an_item_is_read_as_a_tensor_of_the_shape_it_was_handed_in_with() {
        let items = mag_by::InputItems {
            input: "frames".into(),
            dtype: Dtype::F32,
            shape: vec![2, 3],
            items: vec![],
        };
        let tensor = item_tensor(&items, 4, Dtype::F32, vec![0; 24]).unwrap();
        assert_eq!((tensor.dtype, tensor.shape), (Dtype::F32, vec![2, 3]));
        assert_eq!(
            item_tensor(&items, 4, Dtype::F32, vec![0; 20]).unwrap_err(),
            "its item 4 has 20 bytes, and a F32 tensor of shape [2, 3] has 24"
        );
        let huge = mag_by::InputItems {
            shape: vec![u64::MAX, 2],
            ..items
        };
        assert!(
            item_tensor(&huge, 0, Dtype::F32, vec![])
                .unwrap_err()
                .contains("more than can be counted")
        );
    }

    pub(super) fn graph(edges: &[(&str, Option<&str>)]) -> Graph {
        let part = |name: &str| {
            serde_json::json!({ "name": name, "unit": { "name": "sum", "version": 1 },
                "mark": "atomic", "step": "item", "memory_bytes": 1, "weights": [],
                "tolerance": "exact" })
        };
        let edges: Vec<_> = edges
            .iter()
            .map(|(from, to)| match to {
                Some(to) => {
                    serde_json::json!({ "from": from, "to": to, "dtype": "f32", "bytes": 4 })
                }
                None => serde_json::json!({ "from": from, "dtype": "f32", "bytes": 4 }),
            })
            .collect();
        serde_json::from_value(serde_json::json!({
            "job": { "name": "tally", "priority": 1 },
            "inputs": [{ "name": "numbers", "bytes": 4, "keep": "site" }],
            "parts": [part("a"), part("b"), part("c")],
            "edges": edges
        }))
        .unwrap()
    }

    #[test]
    fn a_step_runs_each_part_after_the_parts_with_edges_into_it() {
        let g = graph(&[
            ("numbers", Some("c")),
            ("c", Some("a")),
            ("a", Some("b")),
            ("c", Some("b")),
            ("b", None),
        ]);
        assert_eq!(order(&g, Some(&[3])), Ok(vec![2, 0, 1]));
        // Parts with no edge between them keep the graph's order.
        let g = graph(&[
            ("numbers", Some("b")),
            ("a", None),
            ("b", None),
            ("c", None),
        ]);
        assert_eq!(order(&g, None), Ok(vec![0, 1, 2]));
    }

    #[test]
    fn a_job_that_cannot_be_run_one_item_at_a_time_is_refused_with_why() {
        let cycle = graph(&[("a", Some("b")), ("b", Some("a")), ("c", None)]);
        let why = order(&cycle, None).unwrap_err();
        assert!(why.contains("cycle") && why.contains("\"a\""), "{why}");
        let twice = graph(&[("a", Some("b")), ("a", Some("b")), ("b", None)]);
        assert!(order(&twice, None).unwrap_err().contains("two edges"));
        let no_result = graph(&[("numbers", Some("a")), ("a", Some("b"))]);
        assert!(order(&no_result, None).unwrap_err().contains("no result"));
        let input_out = graph(&[("numbers", None), ("a", None)]);
        assert!(
            order(&input_out, None)
                .unwrap_err()
                .contains("input `numbers`")
        );
        let ok = graph(&[("numbers", Some("a")), ("a", None)]);
        assert!(
            order(&ok, Some(&[2, 3]))
                .unwrap_err()
                .contains("numbers of items")
        );
        assert!(order(&ok, Some(&[3, 3])).is_ok());
    }

    /// A loop's source sends its results to the learner on its `take` edge, so the learner need
    /// have none of its own: its items are done as they are taken, and the job with the learner's
    /// state. A loop no runner here runs is refused, whatever its order.
    #[test]
    fn a_loop_whose_learner_has_no_result_is_run_and_one_not_built_is_refused() {
        let mut g = graph(&[
            ("numbers", Some("a")),
            ("a", Some("b")),
            ("b", None),
            ("b", None),
        ]);
        g.parts.truncate(2);
        g.parts[0].mark = mag_by::Mark::Replicable;
        g.parts[0].weights = vec![mag_by::Blob {
            hash: "w".into(),
            bytes: 1,
            keep: mag_by::Trust::Outside,
        }];
        g.edges[1].take = Some(2);
        for e in &mut g.edges[2..] {
            (e.dtype, e.bytes) = (Dtype::Bytes, 0);
        }
        g.edges[3].version_of = Some(mag_by::VersionOf {
            part: "a".into(),
            blob: 0,
        });
        g.check().unwrap();
        assert_eq!(order(&g, Some(&[3])), Ok(vec![0, 1]));
        // The same with no versions given.
        g.edges.truncate(3);
        g.check().unwrap();
        assert_eq!(order(&g, Some(&[3])), Ok(vec![0, 1]));
        // And with another edge out of the learner, to a part.
        let mut beside = g.parts[0].clone();
        (beside.name, beside.weights) = ("c".into(), vec![]);
        g.parts.push(beside);
        let mut sends = g.edges[1].clone();
        (sends.from, sends.to, sends.take) = ("b".into(), Some("c".into()), None);
        let mut result = sends.clone();
        (result.from, result.to) = ("c".into(), None);
        g.edges.extend([sends, result]);
        g.check().unwrap();
        assert_eq!(
            order(&g, Some(&[3])).unwrap_err(),
            "has a loop that is not run: the learner `b` sends to a part, which is not built"
        );
    }

    #[test]
    fn a_back_part_runs_after_its_forward_part_and_its_state_is_no_result() {
        // `a` is `c`'s back part, listed first, with no edge from `c`: it runs after `c`.
        let mut g = graph(&[("numbers", Some("c")), ("c", None), ("a", None)]);
        g.parts[0].with = Some("c".into());
        assert!(g.is_state(2));
        assert_eq!(order(&g, None), Ok(vec![1, 2, 0]));
        // A job whose only result is a state has no item that would ever be done.
        let mut g = graph(&[("numbers", Some("c")), ("c", Some("a")), ("a", None)]);
        g.parts[0].with = Some("c".into());
        assert!(order(&g, None).unwrap_err().contains("no result"));
    }

    /// What is placed on a member: the job of [`graph`], at `submission`.
    /// What is placed on a member running `b` of `tally`: the arrangement `arrangement` of its
    /// submission `submission`'s work, item 0 pending.
    fn placed_at(submission: u64, arrangement: u64) -> Mutex<Placed> {
        Mutex::new(Placed {
            work: vec![Work {
                submission,
                arrangement,
                graph: graph(&[("numbers", Some("a"))]),
                items: vec![],
                pending: vec![0],
                service: false,
                interactive: vec![],
            }],
            ..Placed::default()
        })
    }

    /// What `a` made for `b` at `step` of `tally`, taken for the arrangement `arrangement` of its
    /// submission `submission`'s work: its value is `step`.
    fn arrived((submission, arrangement): (u64, u64), step: u64) -> Arrived {
        Arrived {
            job: "tally".into(),
            submission,
            arrangement,
            first_pending: 0,
            peer: "laptop".into(),
            channel: 1,
            tensor: Tensor {
                from: "a".into(),
                to: Some("b".into()),
                step,
                arrangement,
                dtype: Dtype::F32,
                shape: vec![1],
                bytes: 4,
            },
            bytes: (step as f32).to_le_bytes().to_vec(),
        }
    }

    #[test]
    fn a_tensor_for_another_arrangement_or_submission_goes_to_its_own_mailbox() {
        let mailboxes: Mailboxes = Arc::default();
        // Arrangement 1 of submission 1, then arrangement 3 of it, then arrangement 1's late, its
        // mailbox not yet removed; then submission 4's.
        let _ = post(&mailboxes, &placed_at(1, 1), arrived((1, 1), 0));
        let _ = post(&mailboxes, &placed_at(1, 3), arrived((1, 3), 1));
        let _ = post(&mailboxes, &placed_at(1, 3), arrived((1, 1), 2));
        let _ = post(&mailboxes, &placed_at(4, 5), arrived((4, 5), 3));
        let mailbox =
            |under: (u64, u64)| mailbox_for(&mailboxes, ("tally", under.0, under.1), (0, false));
        let (first, second, third) = (mailbox((1, 1)), mailbox((1, 3)), mailbox((4, 5)));
        let stopped = AtomicBool::new(true);
        let go = AtomicBool::new(false);
        for (mailbox, has) in [(&first, [0, 2]), (&second, [1, 1]), (&third, [3, 3])] {
            for step in 0..4 {
                let value = mailbox.take(
                    "a",
                    "b",
                    step,
                    if has.contains(&step) { &go } else { &stopped },
                );
                assert_eq!(
                    value.map(|v| v.bytes),
                    has.contains(&step)
                        .then(|| (step as f32).to_le_bytes().to_vec()),
                    "{step}"
                );
            }
        }
    }

    #[test]
    fn a_tensor_for_an_arrangement_not_this_members_makes_no_mailbox_and_is_counted_at_once() {
        let mailboxes: Mailboxes = Arc::default();
        // Arrangement 3 here: the tensor taken for arrangement 1, judged before the member was
        // told 3, finds no mailbox of 1, and makes none.
        for under in [(1, 1), (0, 3)] {
            let count = post(&mailboxes, &placed_at(1, 3), arrived(under, 1));
            assert!(matches!(count, Count::Now));
        }
        assert!(mailboxes.lock().unwrap().is_empty());
        // Of arrangement 3, item 1 is held for its runner, uncounted.
        let count = post(&mailboxes, &placed_at(1, 3), arrived((1, 3), 1));
        assert!(matches!(count, Count::Ahead(_, 1)));
        assert_eq!(mailboxes.lock().unwrap().len(), 1);
    }

    #[test]
    fn a_tensor_waits_in_its_mailbox_until_its_part_takes_it() {
        let mailboxes: Mailboxes = Arc::default();
        let placed = placed_at(0, 0);
        for step in [1, 0] {
            post(&mailboxes, &placed, arrived((0, 0), step));
        }
        let mailbox = mailboxes.lock().unwrap()[&("tally".to_string(), 0, 0)].clone();
        let go = AtomicBool::new(false);
        assert_eq!(
            mailbox.take("a", "b", 0, &go).unwrap().bytes,
            0f32.to_le_bytes()
        );
        assert_eq!(
            mailbox.take("a", "b", 1, &go).unwrap().bytes,
            1f32.to_le_bytes()
        );
        // Taken once; then it waits, until stopped.
        let stopped = AtomicBool::new(true);
        assert!(mailbox.take("a", "b", 1, &stopped).is_none());
        assert!(mailbox.take("c", "b", 0, &stopped).is_none());
        // A runner stopped takes nothing, though it waits there.
        post(&mailboxes, &placed, arrived((0, 0), 2));
        assert!(mailbox.take("a", "b", 2, &stopped).is_none());
        assert_eq!(
            mailbox.take("a", "b", 2, &go).unwrap().bytes,
            2f32.to_le_bytes()
        );
    }

    #[test]
    fn an_output_is_held_to_its_edges_dtype_size_and_a_shape_that_fills_it() {
        let edge: mag_by::Edge =
            serde_json::from_str(r#"{ "from": "sum", "dtype": "f32", "bytes": 8 }"#).unwrap();
        let value = |dtype, shape: Vec<u64>, n: usize| {
            Value::Host(HostTensor {
                dtype,
                shape,
                bytes: vec![0; n],
            })
        };
        assert_eq!(output_refused(&value(Dtype::F32, vec![2], 8), &edge), None);
        assert_eq!(
            output_refused(&value(Dtype::F32, vec![1], 4), &edge).unwrap(),
            "it made F32 of 4 bytes for a result, and the edge carries F32 of 8"
        );
        assert_eq!(
            output_refused(&value(Dtype::I32, vec![2], 8), &edge).unwrap(),
            "it made I32 of 8 bytes for a result, and the edge carries F32 of 8"
        );
        assert_eq!(
            output_refused(&value(Dtype::F32, vec![], 8), &edge).unwrap(),
            "it made F32 of shape [] for a result, which is not 8 bytes"
        );
    }

    #[test]
    #[cfg(any(feature = "flex", feature = "cuda", feature = "rocm", feature = "mlx"))]
    fn a_device_value_stays_for_a_part_here_and_is_brought_back_for_anything_else() {
        use crate::unit::DeviceTensor;
        let on_device = |values: &[f32]| {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            Value::Device(DeviceTensor(
                dash_mag::Tensor::from_bytes(&bytes, &[values.len()], dash_mag::DType::F32)
                    .unwrap(),
            ))
        };
        let host = |values: &[f32]| {
            Value::Host(HostTensor {
                dtype: Dtype::F32,
                shape: vec![values.len() as u64],
                bytes: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            })
        };
        // `a` gives `b`, here, and `c`, on another member, and a result.
        let mut graph = graph(&[("a", Some("b")), ("a", Some("c")), ("a", None)]);
        for edge in &mut graph.edges {
            edge.bytes = 8;
        }
        let here = |k: usize| k == 0;
        let made = hand_out(
            &graph,
            "a",
            vec![
                on_device(&[1.0, 2.0]),
                on_device(&[3.0, 4.0]),
                on_device(&[5.0, 6.0]),
            ],
            &here,
        )
        .unwrap();
        assert_eq!(made.iter().map(|(k, _)| *k).collect::<Vec<_>>(), [0, 1, 2]);
        assert!(matches!(made[0].1, Value::Device(_)));
        assert_eq!(made[1].1, host(&[3.0, 4.0]));
        assert_eq!(made[2].1, host(&[5.0, 6.0]));
        // Judged by its shape on the device, unread.
        let wrong = hand_out(
            &graph,
            "a",
            vec![on_device(&[1.0]), host(&[0.0, 0.0]), host(&[0.0, 0.0])],
            &here,
        );
        assert_eq!(
            wrong.unwrap_err(),
            "it made F32 of shape [1] for `b`, which is not 8 bytes"
        );
        // A unit that takes host values only is given its input there; one that takes device
        // values, as it came.
        let mut inputs = vec![on_device(&[7.0, 8.0]), host(&[9.0, 10.0])];
        hand_in(true, &mut inputs).unwrap();
        assert!(matches!(inputs[0], Value::Device(_)));
        hand_in(false, &mut inputs).unwrap();
        assert_eq!(inputs, [host(&[7.0, 8.0]), host(&[9.0, 10.0])]);
    }

    impl Mailbox {
        /// The keys of what it holds not taken.
        fn holds(&self) -> Vec<Key> {
            self.lock().values.keys().cloned().collect()
        }

        /// How many it wakes as its runner goes on.
        pub(crate) fn waiters(&self) -> usize {
            let mut waiting = self.waiting.lock().unwrap();
            waiting.retain(|w| w.strong_count() > 0);
            waiting.len()
        }
    }

    fn key(item: u64) -> Key {
        ("a".into(), "b".into(), item)
    }

    fn put(mailbox: &Arc<Mailbox>, item: u64) -> Count {
        put_value(mailbox, item, item as f32)
    }

    /// Puts what `a` sent `b` for `item`, its value `value`.
    fn put_value(mailbox: &Arc<Mailbox>, item: u64, value: f32) -> Count {
        let value = HostTensor {
            dtype: Dtype::F32,
            shape: vec![1],
            bytes: value.to_le_bytes().to_vec(),
        };
        mailbox.put("a".into(), "b".into(), item, value)
    }

    /// Takes what `a` sent `b` for `item`, waiting for it at most 5 s.
    fn take(mailbox: &Arc<Mailbox>, item: u64) -> Option<HostTensor> {
        let stop = Arc::new(AtomicBool::new(false));
        let s = stop.clone();
        thread::spawn(move || {
            thread::sleep(Duration::from_secs(5));
            s.store(true, Ordering::Relaxed);
        });
        mailbox.take("a", "b", item, &stop)
    }

    fn ahead(count: &Count) -> Option<u64> {
        match count {
            Count::Now => None,
            Count::Ahead(_, item) => Some(*item),
            Count::Written(_) => panic!("a mailbox counts no result"),
        }
    }

    #[test]
    fn a_tensor_is_counted_at_once_up_to_the_item_its_runner_is_on_and_later_once_it_reaches_it() {
        // No runner yet: the item it is on is the first pending, 2.
        let mailbox = Arc::new(Mailbox::new(2, false));
        // Item 2's and item 3's are kept for the runner; item 1's, an item it will not run, is
        // counted at once and dropped. Counted at once but item 3's.
        let (at, later, before) = (put(&mailbox, 2), put(&mailbox, 3), put(&mailbox, 1));
        assert_eq!(ahead(&at), None);
        assert_eq!(ahead(&before), None);
        assert_eq!(ahead(&later), Some(3));
        assert!(!later.due());
        assert_eq!(mailbox.holds(), [key(2), key(3)]);
        // The runner on item 2 takes it; on item 3, item 3's falls due and is taken.
        mailbox.reach(2);
        assert_eq!(take(&mailbox, 2).unwrap().bytes, 2f32.to_le_bytes());
        assert!(!later.due());
        mailbox.reach(3);
        assert!(later.due());
        assert_eq!(take(&mailbox, 3).unwrap().bytes, 3f32.to_le_bytes());
        assert!(mailbox.holds().is_empty());
    }

    #[test]
    fn a_tensor_sent_again_within_one_arrangement_is_counted_and_not_kept() {
        let mailbox = Arc::new(Mailbox::new(0, false));
        // Item 0's held at the item the runner is on, and sent again before it is taken: counted
        // at once, and the one held is the one taken. Then item 1's and item 2's held ahead.
        assert_eq!(ahead(&put(&mailbox, 0)), None);
        mailbox.reach(0);
        assert_eq!(ahead(&put_value(&mailbox, 0, 9.0)), None);
        assert_eq!(take(&mailbox, 0).unwrap().bytes, 0f32.to_le_bytes());
        assert_eq!(ahead(&put(&mailbox, 1)), Some(1));
        assert_eq!(ahead(&put(&mailbox, 2)), Some(2));
        // Sent again after a count lost: item 0's, taken at the item the runner is on, counted at
        // once; item 1's and item 2's, held, counted as the ones held are, once the runner
        // reaches them. None of them is kept: nothing of them is in the mailbox after the put
        // that was not there before it.
        assert_eq!(ahead(&put(&mailbox, 0)), None);
        assert_eq!(ahead(&put_value(&mailbox, 1, 9.0)), Some(1));
        assert_eq!(ahead(&put_value(&mailbox, 2, 9.0)), Some(2));
        assert_eq!(mailbox.holds(), [key(1), key(2)]);
        // On item 2, item 1 was passed untaken: dropped, as no runner takes it, and one sent for
        // it again is counted at once and dropped too.
        mailbox.reach(2);
        assert_eq!(mailbox.holds(), [key(2)]);
        assert_eq!(ahead(&put(&mailbox, 1)), None);
        assert_eq!(mailbox.holds(), [key(2)]);
        assert_eq!(take(&mailbox, 2).unwrap().bytes, 2f32.to_le_bytes());
        assert_eq!(ahead(&put(&mailbox, 2)), None);
        assert!(mailbox.holds().is_empty());
        // All its items run: what still comes is counted at once, and dropped.
        mailbox.reach(u64::MAX);
        assert_eq!(ahead(&put(&mailbox, 7)), None);
        assert!(mailbox.holds().is_empty());
    }

    #[test]
    fn a_services_mailbox_runs_items_as_they_come_and_counts_each_once_its_runner_is_on_it() {
        let mailbox = Arc::new(Mailbox::new(0, true));
        let needs = [("a".to_string(), "b".to_string())];
        let none = Vec::new;
        let go = AtomicBool::new(false);
        // On no item yet: each held, uncounted.
        let (five, three) = (put(&mailbox, 5), put(&mailbox, 3));
        assert_eq!((ahead(&five), ahead(&three)), (Some(5), Some(3)));
        // Item 5's came first, and is run first; item 3's falls due only once its runner is on it.
        assert_eq!(mailbox.next_come(&needs, &none, &go), Some(5));
        mailbox.reach(5);
        assert!(five.due() && !three.due());
        assert_eq!(take(&mailbox, 5).unwrap().bytes, 5f32.to_le_bytes());
        // The item it is on is not the next.
        assert_eq!(mailbox.next_come(&needs, &none, &go), Some(3));
        mailbox.reach(3);
        assert!(three.due());
        // Item 5 is finished: one sent for it again is counted at once and dropped, and item 3's
        // sent again is counted as the one taken.
        assert_eq!(ahead(&put(&mailbox, 5)), None);
        assert_eq!(take(&mailbox, 3).unwrap().bytes, 3f32.to_le_bytes());
        assert_eq!(ahead(&put(&mailbox, 3)), None);
        assert!(mailbox.holds().is_empty());
        // An item lower than those run is not passed: it is held until its runner is on it.
        let one = put(&mailbox, 1);
        assert_eq!(ahead(&one), Some(1));
        // An item waits for all its part takes: of two edges, one in is not enough.
        let both = [
            ("a".to_string(), "b".to_string()),
            ("c".to_string(), "b".to_string()),
        ];
        let stop = AtomicBool::new(true);
        assert_eq!(mailbox.next_come(&both, &none, &stop), None);
        assert_eq!(mailbox.next_come(&needs, &none, &go), Some(1));
        // An item asked interactively is run first among those come, however late it came; one
        // not come is not waited for.
        let (_seven, _six) = (put(&mailbox, 7), put(&mailbox, 6));
        let urgent = || vec![6, 9];
        assert_eq!(mailbox.next_come(&needs, &urgent, &go), Some(6));
        assert_eq!(mailbox.next_come(&needs, &none, &go), Some(1));
    }

    #[test]
    fn a_mailbox_closed_counts_what_it_kept_ahead() {
        let mailbox = Arc::new(Mailbox::new(0, false));
        let later = put(&mailbox, 4);
        assert!(!later.due());
        mailbox.close();
        assert!(later.due());
    }

    #[test]
    fn a_runner_s_words_move_on_with_its_member_until_it_is_over() {
        let on = |member: &str| {
            Place::Copies(vec![DeviceId {
                member: member.into(),
                index: 0,
            }])
        };
        let mut work = placed_at(1, 3).into_inner().unwrap().work.remove(0);
        let under = Under::new(&work, &[on("laptop")]);
        assert_eq!((under.submission, under.arrangement()), (1, 3));
        assert!(under.moves_on(5, &[on("phone")]));
        assert_eq!(under.arrangement(), 5);
        assert_eq!(under.lock().places, [on("phone")]);
        // Over, it goes on under no later one; told the one it ended under again, it stays over
        // where it is, and is not begun again for it.
        drop(Over(&under));
        assert!(under.moves_on(5, &[on("phone")]));
        assert!(!under.moves_on(6, &[on("laptop")]));
        assert_eq!(under.arrangement(), 5);
        assert_eq!(under.lock().places, [on("phone")]);
        work.arrangement = 6;
        assert!(Under::new(&work, &[on("laptop")]).moves_on(7, &[on("laptop")]));
    }

    #[test]
    fn a_runner_that_runs_on_settles_a_window_again_and_makes_no_kernels_again() {
        let settled = |settling: &mut Settling, n: u64| -> Vec<u64> {
            (0..n).filter(|_| settling.next().settle).collect()
        };
        let window: Vec<u64> = (0..mag_mortar::TRIAL_STEPS).collect();
        let mut settling = Settling::default();
        // Told before its first item: that one still makes its kernels.
        settling.begin_again();
        assert!(settling.next().first);
        assert_eq!(settled(&mut settling, SETTLE_EVERY - 1), window);
        settling.begin_again();
        assert_eq!(settled(&mut settling, SETTLE_EVERY - 1), window);
        // Its first item is past: no later one is its runner's first.
        settling.begin_again();
        assert!(!settling.next().first);
    }
}

/// A copy's runner ([`run_copy`]), begun and moved on as its member does ([`Runners::update`]), on
/// the member that is the coordinator too, so that what it sends is delivered there.
#[cfg(all(test, feature = "issue"))]
mod copy_tests {
    use super::*;

    /// How long the copy is given for each thing it is to do.
    const WITHIN: Duration = Duration::from_secs(20);

    /// What a copy made and has not sent as its member is told of another arrangement, one that
    /// leaves the copy where it is, is sent after it ([`send`]). Dropped there for the arrangement
    /// it was made under, its item would be run again, and the copy would end.
    ///
    /// The coordinator is slow to take the result before it, so that it waits with the copy's
    /// sender, made and not sent, while the arrangement comes.
    #[test]
    fn a_result_made_before_an_arrangement_and_not_sent_yet_is_sent_after_it() {
        let dir = std::env::temp_dir().join(format!("mag-mar-copy-unsent-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = Arc::new(Store::open(dir.join("blobs")).unwrap());
        let items = mag_by::InputItems {
            input: "numbers".into(),
            dtype: Dtype::F32,
            shape: vec![1],
            items: [1.0_f32, 2.0, 4.0]
                .map(|n| store.put(&mut &n.to_le_bytes()[..]).unwrap().1)
                .to_vec(),
        };
        let on = |member: &str| DeviceId {
            member: member.into(),
            index: 0,
        };
        let graph = super::tests::graph(&[("numbers", Some("a")), ("a", None)]);
        let placed = |arrangement: u64, copies: Vec<DeviceId>| Placed {
            jobs: vec![mag_by::Arrangement::new(
                "tally",
                vec![Place::Copies(copies), Place::Waiting, Place::Waiting],
            )],
            work: vec![Work {
                submission: 0,
                arrangement,
                graph: graph.clone(),
                items: vec![items.clone()],
                pending: vec![0, 1, 2],
                service: false,
                interactive: vec![],
            }],
            ..Placed::default()
        };
        let pool = crate::issue::Authority::new(1).unwrap();
        let me = pool.issue("server", 1).unwrap();
        let credentials =
            crate::Credentials::from_pem("server", pool.certificate(), &me.certificate, &me.key)
                .unwrap();
        let (says, said) = mpsc::channel();
        let (sends, sent) = mpsc::channel::<Arrived>();
        // Each result is held where it is delivered until this says so, or is dropped.
        let (takes, taken) = mpsc::channel::<()>();
        let taken = Mutex::new(taken);
        let now = Arc::new(Mutex::new(Placed::default()));
        let mut runners = Runners::new(Context {
            name: "server".into(),
            coordinator: "server".into(),
            link: Arc::new(TlsLink::new(credentials).unwrap()),
            peers: vec![],
            store: store.clone(),
            registry: Arc::new(Registry::builtin()),
            placed: now.clone(),
            mailboxes: Mailboxes::default(),
            deliver: Arc::new(move |arrived| {
                let _ = sends.send(arrived);
                let _ = taken.lock().unwrap().recv();
                Count::Now
            }),
            tell: Arc::new(move |word| {
                let _ = says.send(word);
            }),
            wants: None,
            heard: None,
            versions: Arc::default(),
        });
        let arranged = |runners: &mut Runners, placed: Placed| {
            *now.lock().unwrap() = placed.clone();
            runners.update(&placed);
        };
        let given = |runners: &mut Runners, arrangement: u64, items: &[u64]| {
            let to = (&on("server"), 0);
            runners.given(("tally", 0, arrangement), "a", to, items.to_vec(), None);
        };
        // The item of the next result sent, and the arrangement it was made under; none in time.
        let next_sent = || {
            let arrived = sent.recv_timeout(WITHIN).ok()?;
            Some((arrived.tensor.step, arrived.tensor.arrangement))
        };

        arranged(&mut runners, placed(3, vec![on("server")]));
        given(&mut runners, 3, &[0, 1]);
        assert_eq!(next_sent(), Some((0, 3)));
        // Item 0's result is not taken yet. Item 1's is made under the arrangement its step is said
        // under, and waits.
        loop {
            match said.recv_timeout(WITHIN).expect("it says a word") {
                Control::Stepped {
                    item: 1,
                    arrangement,
                    ..
                } => break assert_eq!(arrangement, 3),
                Control::Failed { reason, .. } => panic!("{reason}"),
                _ => {}
            }
        }
        arranged(&mut runners, placed(5, vec![on("server"), on("laptop")]));
        drop(takes);
        assert_eq!(next_sent(), Some((1, 3)));
        // The copy runs on, under the arrangement now.
        given(&mut runners, 5, &[2]);
        assert_eq!(next_sent(), Some((2, 5)));
        runners.stop_on(&on("server"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// The learner's runner ([`run_learner`]), alone: what it says and sends, given its batches.
#[cfg(all(test, feature = "issue"))]
mod learner_tests {
    use super::*;
    use crate::unit::UnitError;

    /// How long the runner is given for each thing it is to do.
    const WITHIN: Duration = Duration::from_secs(20);

    /// A learner's unit: it gives each result back with the version it was told it was made under
    /// added a thousand times, and one byte as its weight's next version, if it makes any.
    struct Learn {
        versioned: bool,
        told: Vec<u64>,
    }

    impl Learn {
        fn versioned(_: &[Weight<'_>]) -> Result<Box<dyn Unit>, UnitError> {
            Ok(Box::new(Learn {
                versioned: true,
                told: vec![],
            }))
        }

        fn unversioned(_: &[Weight<'_>]) -> Result<Box<dyn Unit>, UnitError> {
            Ok(Box::new(Learn {
                versioned: false,
                told: vec![],
            }))
        }
    }

    impl Unit for Learn {
        fn step(&mut self, inputs: &[Value]) -> Result<Vec<Value>, UnitError> {
            let [Value::Host(results)] = inputs else {
                panic!("one tensor in host memory, not {inputs:?}");
            };
            let version = self.versioned.then(|| HostTensor {
                dtype: Dtype::Bytes,
                shape: vec![1],
                bytes: vec![7],
            });
            let results = results.bytes.as_chunks().0;
            let told = std::mem::take(&mut self.told);
            assert_eq!(told.len(), results.len(), "told before the step");
            let back = (results.iter().zip(told))
                .map(|(&result, version)| f32::from_le_bytes(result) + 1000.0 * version as f32);
            let back = HostTensor {
                dtype: Dtype::F32,
                shape: vec![results.len() as u64],
                bytes: back.flat_map(f32::to_le_bytes).collect(),
            };
            Ok((version.into_iter().chain([back]))
                .map(Value::Host)
                .collect())
        }

        fn versions(&mut self, versions: &[u64]) {
            self.told = versions.to_vec();
        }

        fn state(&self) -> Result<Vec<(String, HostTensor)>, UnitError> {
            Ok(Vec::new())
        }
    }

    /// The learner of the loop [`crate::rollouts::tests::graph`], running on the member that is
    /// the coordinator too, so that what it sends is delivered there.
    struct Learner {
        told: mpsc::Sender<Told>,
        said: mpsc::Receiver<Control>,
        sent: mpsc::Receiver<Arrived>,
        store: Arc<Store>,
        stop: Arc<AtomicBool>,
        runs: Option<thread::JoinHandle<()>>,
        dir: std::path::PathBuf,
    }

    impl Learner {
        /// Runs the learner of `graph` on `items` items, in a directory named by `name`.
        fn run(name: &str, graph: Graph, items: u64) -> Learner {
            let dir = std::env::temp_dir().join(format!("mag-mar-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            let store = Arc::new(Store::open(dir.join("blobs")).unwrap());
            let pool = crate::issue::Authority::new(1).unwrap();
            let me = pool.issue("server", 1).unwrap();
            let credentials = crate::Credentials::from_pem(
                "server",
                pool.certificate(),
                &me.certificate,
                &me.key,
            )
            .unwrap();
            let mut registry = Registry::new();
            let makes = match graph.edges.iter().any(|e| e.version_of.is_some()) {
                true => Learn::versioned,
                false => Learn::unversioned,
            };
            registry.register("learn", 1, makes);
            let work = Work {
                submission: 0,
                arrangement: 0,
                graph,
                items: vec![],
                pending: (0..items).collect(),
                service: false,
                interactive: vec![],
            };
            let placed = Placed {
                work: vec![work.clone()],
                ..Placed::default()
            };
            let (says, said) = mpsc::channel();
            let (sends, sent) = mpsc::channel();
            let says = Mutex::new(says);
            let sends = Mutex::new(sends);
            let context = Context {
                name: "server".into(),
                coordinator: "server".into(),
                link: Arc::new(TlsLink::new(credentials).unwrap()),
                peers: vec![],
                store: store.clone(),
                registry: Arc::new(registry),
                placed: Arc::new(Mutex::new(placed)),
                mailboxes: Mailboxes::default(),
                deliver: Arc::new(move |arrived| {
                    let _ = sends.lock().unwrap().send(arrived);
                    Count::Now
                }),
                tell: Arc::new(move |word| {
                    let _ = says.lock().unwrap().send(word);
                }),
                wants: None,
                heard: None,
                versions: Arc::default(),
            };
            let device = DeviceId {
                member: "server".into(),
                index: 0,
            };
            let places = [Place::Copies(vec![]), Place::On(device)];
            let stop = Arc::new(AtomicBool::new(false));
            let (told, inbox) = mpsc::channel();
            let stopped = stop.clone();
            let runs = thread::spawn(move || {
                let under = Under::new(&work, &places);
                run_learner(&context, &work, (&places, &under), (1, &inbox), &stopped);
            });
            Learner {
                told,
                said,
                sent,
                store,
                stop,
                runs: Some(runs),
                dir,
            }
        }

        /// The next word it says.
        fn says(&self) -> Control {
            self.said.recv_timeout(WITHIN).expect("it says a word")
        }

        /// It pulls its next batch.
        fn pulls(&self) {
            let word = self.says();
            assert!(matches!(word, Control::Pull { .. }), "{word:?}");
        }

        /// It says it ran a step: which, and under what version.
        fn steps(&self) -> (u64, u64) {
            match self.says() {
                Control::Stepped { item, version, .. } => (item, version),
                word => panic!("{word:?}"),
            }
        }

        /// It is given the batch of `items`, a blob of `blob`.
        fn given(&self, items: &[u64], blob: &[u8]) {
            let (_, hash, _) = self.store.put(&mut &blob[..]).unwrap();
            self.told.send(Told::Batch(items.to_vec(), hash)).unwrap();
        }

        /// The numbers it gives back for `n` items, each its item and its number.
        fn back(&self, n: usize) -> Vec<(u64, f32)> {
            let results = std::iter::from_fn(|| self.sent.recv_timeout(WITHIN).ok())
                .filter(|a| a.tensor.dtype == Dtype::F32);
            results
                .take(n)
                .map(|a| {
                    let bytes = a.bytes.try_into().expect("one number");
                    (a.tensor.step, f32::from_le_bytes(bytes))
                })
                .collect()
        }
    }

    impl Drop for Learner {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Relaxed);
            let ended = self.runs.take().map(|runs| runs.join());
            let _ = std::fs::remove_dir_all(&self.dir);
            if !thread::panicking() {
                ended.expect("it ran").expect("it did not panic");
            }
        }
    }

    /// The blob of a batch whose results are `results`, made under `versions`.
    fn batch(results: &[f32], versions: &[u64]) -> Vec<u8> {
        let results = results.iter().flat_map(|r| r.to_le_bytes()).collect();
        crate::rollouts::batch_blob(results, versions)
    }

    /// The versions its batch says its results were made under are told its unit before the step,
    /// in the batch's order, each batch its own.
    #[test]
    fn a_learner_s_unit_is_told_the_version_each_result_was_made_under() {
        let l = Learner::run("learner-told", crate::rollouts::tests::graph(2, true), 3);
        l.given(&[1, 0], &batch(&[0.25, 0.5], &[1, 4]));
        l.given(&[2], &batch(&[0.75], &[3]));
        assert_eq!(l.back(3), [(1, 1000.25), (0, 4000.5), (2, 3000.75)]);
    }

    /// A batch's blob of another length than its results and their versions, as one of the
    /// results alone is, ends the job and says what it is and what it should be.
    #[test]
    fn a_batch_of_another_length_fails_the_learner_s_job_and_says_the_lengths() {
        let l = Learner::run("learner-length", crate::rollouts::tests::graph(2, true), 2);
        l.pulls();
        l.given(&[0, 1], &[0; 8]);
        match l.says() {
            Control::Failed { item, reason, .. } => {
                assert_eq!(item, Some(0));
                let why = "results of `rollout`, is 8 bytes, and 2 results of 4 bytes each and \
                           their versions are 24";
                assert!(reason.ends_with(why), "{reason}");
            }
            word => panic!("{word:?}"),
        }
    }

    /// A graph that is no loop this runtime runs, however it came here, ends the job and says
    /// why; the runner's thread does not end without a word.
    #[test]
    fn a_learner_with_no_edge_for_its_state_fails_its_job_and_says_why() {
        let mut graph = crate::rollouts::tests::graph(1, true);
        let state = (0..graph.edges.len()).find(|&k| graph.is_state(k)).unwrap();
        graph.edges.remove(state);
        let l = Learner::run("learner-no-state", graph, 1);
        match l.says() {
            Control::Failed {
                part, item, reason, ..
            } => {
                assert_eq!((part.as_str(), item), ("learn", None));
                assert!(reason.contains("no state edge of its own"), "{reason}");
            }
            word => panic!("{word:?}"),
        }
    }

    /// Its member joins again as it waits, and as it steps: it pulls again each time, and may be
    /// given twice the batch it pulled for. It takes it once: taken for its next step, the batch
    /// would be that step's, and the one after never taken.
    #[test]
    fn a_batch_given_again_to_a_learner_whose_member_joined_again_is_taken_once() {
        let l = Learner::run("learner-again", crate::rollouts::tests::graph(2, true), 6);
        l.pulls();
        l.told.send(Told::Joined).unwrap();
        l.pulls();
        for _ in 0..2 {
            l.given(&[1, 0], &batch(&[1.0, 0.0], &[0, 0]));
        }
        l.told.send(Told::Joined).unwrap();
        assert_eq!(l.steps(), (0, 0));
        // For its next step, and for the join.
        l.pulls();
        l.pulls();
        for _ in 0..2 {
            l.given(&[2, 3], &batch(&[2.0, 3.0], &[0, 0]));
        }
        assert_eq!(l.steps(), (1, 1));
        assert_eq!(l.back(4), [(1, 1.0), (0, 0.0), (2, 2.0), (3, 3.0)]);
    }

    /// Its step `v` runs under the version `v`, which its step before made: said so, or 0 of
    /// every step where it makes none, as the coordinator then writes none to name, if a loop of
    /// such a learner is run ([`crate::rollouts::refused`]).
    #[test]
    fn a_learner_s_step_names_the_version_it_ran_under_and_0_if_it_makes_none() {
        for versioned in [true, false] {
            let graph = crate::rollouts::tests::graph(1, versioned);
            if !versioned && crate::rollouts::refused(&graph).is_some() {
                continue;
            }
            let l = Learner::run("learner-version", graph, 3);
            for step in 0..3 {
                l.pulls();
                l.given(&[step], &batch(&[step as f32], &[0]));
                let version = if versioned { step } else { 0 };
                assert_eq!(l.steps(), (step, version));
            }
            assert_eq!(l.back(3), [(0, 0.0), (1, 1.0), (2, 2.0)]);
        }
    }
}
