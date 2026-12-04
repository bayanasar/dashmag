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
//! step it says how long it took ([`Control::Stepped`]). A part that fails, its unit not made or
//! refusing a step, its outputs not what its edges carry, or an item it reads unreadable, stops the
//! runner, and the member says why ([`Control::Failed`]): the coordinator ends the job as failed.
//!
//! When the coordinator says a job's work or arrangement changed, its runner stops at its next
//! step boundary and a new one starts on the items the coordinator now says are pending: what was
//! sent to this member for the job meanwhile is kept for it, in the job's mailbox. A job no longer
//! placed here loses its runner and its mailbox.
//!
//! Not built yet: copies of a part sharing the items (one copy, the first, works through them all),
//! a part's state between items, and moving a part with its state.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use mag_by::{Control, Dtype, Graph, Peer, Place, Tensor, Work};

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
/// with an edge into it, and otherwise in the graph's order. Or why the job cannot be run so: its
/// edges between parts make a cycle, two edges join the same two parts, a part has two results, or
/// its inputs have different numbers of items (`items`, each input's count, if known).
pub fn order(graph: &Graph, items: Option<&[usize]>) -> Result<Vec<usize>, String> {
    let index = |name: &str| graph.parts.iter().position(|p| p.name == name);
    let mut pairs = BTreeSet::new();
    let mut results = BTreeSet::new();
    let mut before: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); graph.parts.len()];
    for edge in &graph.edges {
        let pair = (edge.from.as_str(), edge.to.as_deref());
        if !pairs.insert(pair) {
            return Err(format!(
                "two edges go from `{}` to {}",
                edge.from,
                to_name(edge.to.as_deref())
            ));
        }
        match (&edge.to, index(&edge.from)) {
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
/// does not fill its bytes, which is how a result is written out at the door.
fn output_refused(value: &HostTensor, edge: &mag_by::Edge) -> Option<String> {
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

/// What has come for a job's parts on this member and not been taken yet: each tensor by the part
/// it comes from, the part it enters and its item.
#[derive(Default)]
pub(crate) struct Mailbox {
    /// Which submission of the job it holds tensors for ([`Work::submission`]).
    submission: u64,
    values: Mutex<BTreeMap<(String, String, u64), HostTensor>>,
    ready: Condvar,
}

impl Mailbox {
    fn put(&self, from: String, to: String, item: u64, value: HostTensor) {
        let mut values = self.values.lock().unwrap_or_else(|e| e.into_inner());
        values.insert((from, to, item), value);
        self.ready.notify_all();
    }

    /// Takes what `from` sent `to` for `item`, waiting for it until `stop`.
    fn take(&self, from: &str, to: &str, item: u64, stop: &AtomicBool) -> Option<HostTensor> {
        let key = (from.to_string(), to.to_string(), item);
        let mut values = self.values.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            // Stopped, it takes nothing: what waits here is for the runner that follows it.
            if stop.load(Ordering::Relaxed) {
                return None;
            }
            if let Some(value) = values.remove(&key) {
                return Some(value);
            }
            values = self
                .ready
                .wait_timeout(values, LOOK)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }
}

/// Each job's mailbox on this member, by job and submission ([`Work::submission`]): what was sent
/// for one submission of a name is never taken for another.
pub(crate) type Mailboxes = Arc<Mutex<BTreeMap<(String, u64), Arc<Mailbox>>>>;

/// The mailbox of `job`'s submission `submission`, made if there is none.
fn mailbox_for(mailboxes: &Mailboxes, job: &str, submission: u64) -> Arc<Mailbox> {
    mailboxes
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .entry((job.into(), submission))
        .or_insert_with(|| {
            Arc::new(Mailbox {
                submission,
                ..Mailbox::default()
            })
        })
        .clone()
}

/// Puts a tensor sent to a part on this member in its job's mailbox. A result it is not: a member
/// takes none ([`Placed::may_receive`]), and the coordinator takes them apart.
pub(crate) fn post(mailboxes: &Mailboxes, arrived: Arrived) {
    let Arrived {
        job,
        submission,
        tensor,
        bytes,
        ..
    } = arrived;
    let Some(to) = tensor.to else { return };
    let mailbox = mailbox_for(mailboxes, &job, submission);
    let value = HostTensor {
        dtype: tensor.dtype,
        shape: tensor.shape,
        bytes,
    };
    mailbox.put(tensor.from, to, tensor.step, value);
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
}

/// A runner, until it is dropped: then it stops at its next step boundary.
struct Running {
    work: Work,
    places: Vec<Place>,
    stop: Arc<AtomicBool>,
    thread: Option<thread::JoinHandle<()>>,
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

impl Drop for Running {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

/// The runners of a member, one for each job with a part it runs.
pub(crate) struct Runners {
    context: Context,
    running: BTreeMap<String, Running>,
}

impl Runners {
    pub(crate) fn new(context: Context) -> Runners {
        Runners {
            context,
            running: BTreeMap::new(),
        }
    }

    /// Starts, stops and starts again the runners as `placed`, just said, says: a job whose work
    /// or arrangement changed gets a new runner on its pending items, and a job no longer placed
    /// here loses its runner and its mailbox. A runner replaced is stopped at its step boundary
    /// and waited for before the next starts, so that two never take from one mailbox.
    pub(crate) fn update(&mut self, placed: &Placed) {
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
        // A runner whose job is placed otherwise stops at its step boundary, and is waited for,
        // before the one that follows it starts on the same mailbox: never two at once.
        let replaced: Vec<String> = self
            .running
            .iter()
            .filter(|(job, running)| {
                !now.get(*job).is_some_and(|(work, places)| {
                    *work == running.work && *places == running.places
                })
            })
            .map(|(job, _)| job.clone())
            .collect();
        for job in replaced {
            if let Some(running) = self.running.remove(&job) {
                running.stop();
            }
        }
        self.context
            .mailboxes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|(job, submission), _| placed.submission(job) == Some(*submission));
        for (job, (work, places)) in now {
            if self.running.contains_key(&job) {
                continue;
            }
            let stop = Arc::new(AtomicBool::new(false));
            let mailbox = mailbox_for(&self.context.mailboxes, &job, work.submission);
            let (context, w, s) = (self.context.clone(), work.clone(), stop.clone());
            let p = places.clone();
            let thread = Some(thread::spawn(move || run(&context, &w, &p, &mailbox, &s)));
            self.running.insert(
                job,
                Running {
                    work,
                    places,
                    stop,
                    thread,
                },
            );
        }
    }

    /// Stops the runners of the jobs with a part this member runs on `device`, each at its next
    /// step boundary, and waits until they have: what it does before it gives `device` back.
    /// They are not started again until the coordinator says the job's arrangement changed.
    /// The jobs stopped.
    pub(crate) fn stop_on(&mut self, device: &mag_by::DeviceId) -> Vec<String> {
        let on = |places: &[Place]| {
            places.iter().any(|place| match place {
                Place::On(d) => d == device,
                Place::Copies(ds) => ds.first() == Some(device),
                Place::Waiting => false,
            })
        };
        let jobs: Vec<String> = self
            .running
            .iter()
            .filter(|(_, r)| on(&r.places))
            .map(|(job, _)| job.clone())
            .collect();
        for job in &jobs {
            if let Some(running) = self.running.remove(job) {
                running.stop();
            }
        }
        jobs
    }

    /// Stops every runner at its next step boundary, and waits until they have: what a member
    /// does on its notice, before it says it leaves.
    pub(crate) fn stop_all(&mut self) -> usize {
        let running = std::mem::take(&mut self.running);
        let n = running.len();
        for (_, r) in running {
            r.stop();
        }
        n
    }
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

/// Runs this member's parts of `work`'s job, placed at `places`, through its pending items, until
/// done or `stop`.
fn run(context: &Context, work: &Work, places: &[Place], mailbox: &Mailbox, stop: &AtomicBool) {
    let me = context.name.as_str();
    let job = work.graph.job.name.as_str();
    let graph = &work.graph;
    let failed = |part: &str, item: Option<u64>, reason: String| {
        fail(context, (job, work.submission), places, part, item, reason);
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
    // Each part's unit, made with its weights once they are fetched.
    let mut units: BTreeMap<usize, Box<dyn Unit>> = BTreeMap::new();
    for &p in &mine {
        let part = &graph.parts[p];
        let Some(paths) = wait_for(stop, || {
            part.weights
                .iter()
                .map(|w| context.store.path(&w.hash))
                .collect::<Option<Vec<_>>>()
        }) else {
            return;
        };
        let weights: Vec<Weight<'_>> = part
            .weights
            .iter()
            .zip(&paths)
            .map(|(blob, path)| Weight { blob, path })
            .collect();
        match context.registry.make(&part.unit, &weights) {
            Ok(unit) => {
                units.insert(p, unit);
            }
            Err(e) => {
                return failed(&part.name, None, format!("its unit could not be made: {e}"));
            }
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
    for &item in &work.pending {
        // What this member's parts made for this item, by edge.
        let mut made: BTreeMap<usize, HostTensor> = BTreeMap::new();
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
                let value = if let Some(items) = work.items.iter().find(|i| i.input == edge.from) {
                    match read_item(context, stop, items, item, edge.dtype) {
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
                    value
                } else {
                    match mailbox.take(&edge.from, &part.name, item, stop) {
                        Some(value) => value,
                        None => return,
                    }
                };
                inputs.push(Value::Host(value));
            }
            let unit = units.get_mut(&p).expect("made above");
            let began = Instant::now();
            let outputs = match unit.step(&inputs) {
                Ok(outputs) => outputs,
                Err(e) => {
                    return failed(
                        &part.name,
                        Some(item),
                        format!("its unit refused the step: {e}"),
                    );
                }
            };
            let seconds = began.elapsed().as_secs_f64();
            (context.tell)(Control::Stepped {
                job: job.into(),
                part: part.name.clone(),
                item,
                seconds,
            });
            let out: Vec<usize> = (0..graph.edges.len())
                .filter(|&k| graph.edges[k].from == part.name)
                .collect();
            if outputs.len() != out.len() {
                return failed(
                    &part.name,
                    Some(item),
                    format!(
                        "it made {} outputs, and it has {} edges out",
                        outputs.len(),
                        out.len()
                    ),
                );
            }
            for (k, output) in out.into_iter().zip(outputs) {
                let edge = &graph.edges[k];
                let Value::Host(value) = output;
                if let Some(why) = output_refused(&value, edge) {
                    return failed(&part.name, Some(item), why);
                }
                let here = edge
                    .to
                    .as_deref()
                    .is_some_and(|to| mine.iter().any(|&q| graph.parts[q].name == to));
                if here {
                    made.insert(k, value);
                    continue;
                }
                let tensor = Tensor {
                    from: part.name.clone(),
                    to: edge.to.clone(),
                    step: item,
                    dtype: value.dtype,
                    shape: value.shape,
                    bytes: edge.bytes,
                };
                let submission = mailbox.submission;
                if !send(
                    context,
                    stop,
                    &mut outboxes.0,
                    (job, submission, places),
                    k,
                    tensor,
                    value.bytes,
                ) {
                    return;
                }
            }
        }
    }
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

/// The part `part` of `job`'s submission `submission`, run on the placing `places`, failed, at
/// the item `item` if it had begun one, for `reason`: said here, and to the coordinator, so that
/// it ends the job as failed instead of waiting for results that will not come
/// ([`Control::Failed`]).
pub(crate) fn fail(
    context: &Context,
    (job, submission): (&str, u64),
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

/// Item `item` of an input, read from the store once it is fetched, as a tensor of `dtype` and
/// of the shape the input's items were handed in with; `None` if stopped first.
fn read_item(
    context: &Context,
    stop: &AtomicBool,
    items: &mag_by::InputItems,
    item: u64,
    dtype: Dtype,
) -> Option<Result<HostTensor, String>> {
    let Some(hash) = usize::try_from(item).ok().and_then(|i| items.items.get(i)) else {
        return Some(Err(format!("it has no item {item}")));
    };
    let path = wait_for(stop, || context.store.path(hash))?;
    Some(
        std::fs::read(&path)
            .map_err(|e| format!("{}: {e}", path.display()))
            .and_then(|bytes| item_tensor(items, item, dtype, bytes)),
    )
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
/// again. False too once a receiver refused what the runner sent it for good: the runner, run on
/// the placing `places`, has failed its part ([`Outbox::push`]).
fn send(
    context: &Context,
    stop: &AtomicBool,
    outboxes: &mut BTreeMap<String, Outbox>,
    (job, submission, places): (&str, u64, &[Place]),
    edge: usize,
    tensor: Tensor,
    bytes: Vec<u8>,
) -> bool {
    let me = context.name.as_str();
    let mut said = String::new();
    loop {
        let to = {
            let placed = context.placed.lock().unwrap_or_else(|e| e.into_inner());
            // The job's work now another submission's: what this runner made is not for it, nor
            // may it be sent as that submission's edges allow.
            if placed.submission(job) != Some(submission) {
                return false;
            }
            placed
                .may_send(me, &context.coordinator, job, edge)
                .map(str::to_string)
        };
        let why = match to {
            Ok(to) if to == me => {
                (context.deliver)(Arrived {
                    job: job.into(),
                    submission,
                    peer: me.into(),
                    tensor,
                    bytes,
                });
                return true;
            }
            Ok(to) => {
                return outboxes
                    .entry(to.clone())
                    .or_insert_with(|| Outbox::new(context, (job, submission), places, &to))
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

    fn graph(edges: &[(&str, Option<&str>)]) -> Graph {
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

    #[test]
    fn a_tensor_for_another_submission_of_the_name_goes_to_its_own_mailbox() {
        let mailboxes: Mailboxes = Arc::default();
        let arrived = |submission, step: u64| Arrived {
            job: "tally".into(),
            submission,
            peer: "laptop".into(),
            tensor: Tensor {
                from: "a".into(),
                to: Some("b".into()),
                step,
                dtype: Dtype::F32,
                shape: vec![1],
                bytes: 4,
            },
            bytes: (step as f32).to_le_bytes().to_vec(),
        };
        // The first submission's, then the second's, then the first's late.
        post(&mailboxes, arrived(1, 0));
        post(&mailboxes, arrived(4, 1));
        post(&mailboxes, arrived(1, 2));
        let (first, second) = (
            mailbox_for(&mailboxes, "tally", 1),
            mailbox_for(&mailboxes, "tally", 4),
        );
        let stopped = AtomicBool::new(true);
        let go = AtomicBool::new(false);
        assert!(second.take("a", "b", 0, &stopped).is_none());
        assert!(second.take("a", "b", 2, &stopped).is_none());
        assert_eq!(
            second.take("a", "b", 1, &go).unwrap().bytes,
            1f32.to_le_bytes()
        );
        assert!(first.take("a", "b", 1, &stopped).is_none());
        for step in [0, 2] {
            assert_eq!(
                first.take("a", "b", step, &go).unwrap().bytes,
                (step as f32).to_le_bytes()
            );
        }
    }

    #[test]
    fn a_tensor_waits_in_its_jobs_mailbox_until_its_part_takes_it() {
        let mailboxes: Mailboxes = Arc::default();
        let tensor = |step| Tensor {
            from: "a".into(),
            to: Some("b".into()),
            step,
            dtype: Dtype::F32,
            shape: vec![1],
            bytes: 4,
        };
        for step in [1, 0] {
            post(
                &mailboxes,
                Arrived {
                    job: "tally".into(),
                    submission: 0,
                    peer: "laptop".into(),
                    tensor: tensor(step),
                    bytes: (step as f32).to_le_bytes().to_vec(),
                },
            );
        }
        let mailbox = mailboxes.lock().unwrap()[&("tally".to_string(), 0)].clone();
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
        // A runner stopped takes nothing, though it waits there: it is the next runner's.
        post(
            &mailboxes,
            Arrived {
                job: "tally".into(),
                submission: 0,
                peer: "laptop".into(),
                tensor: tensor(2),
                bytes: 2f32.to_le_bytes().to_vec(),
            },
        );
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
        let value = |dtype, shape: Vec<u64>, n: usize| HostTensor {
            dtype,
            shape,
            bytes: vec![0; n],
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
}
