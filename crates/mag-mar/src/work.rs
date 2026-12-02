//! Running the parts placed on a member: each job's work ([`mag_by::Work`]), one item at a time.
//!
//! For each job with a part this member runs ([`Placed::runs`]), a runner works through the job's
//! pending items in order, on a thread of its own. At each item it runs this member's parts in the
//! order of the job's edges ([`order`]): a part's inputs, in the order of its edges in, are the
//! item of each input it reads, from this member's store, and what the parts before it made for
//! the same item, made here or sent from the member that runs that part; its outputs, in the order
//! of its edges out, go to the part each enters, here or on the job's channel to the member that
//! runs it, and a result goes to the coordinator. A member sends only as [`Placed::may_send`]
//! allows when it sends: to itself, or to a member announced at the edge's level or above. Each
//! step it says how long it took ([`Control::Stepped`]).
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

use crate::member::say;
use crate::placed::{Arrived, Deliver, Placed, to_name};
use crate::store::Store;
use crate::unit::{HostTensor, Registry, Unit, Value, Weight};
use crate::{Link, Sender, TlsChannel, TlsLink};

/// How often a runner that waits, for a blob to be fetched, a tensor to come or a member to send
/// to, looks again, and whether it is to stop.
const LOOK: Duration = Duration::from_millis(50);

/// How long a runner waits before it opens a channel again, after a send that failed.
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

/// What has come for a job's parts on this member and not been taken yet: each tensor by the part
/// it comes from, the part it enters and its item.
#[derive(Default)]
pub(crate) struct Mailbox {
    /// The count of the job's work it holds tensors for ([`Placed::follow`]).
    generation: u64,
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

/// Each job's mailbox on this member, by job: one for the latest count of its work.
pub(crate) type Mailboxes = Arc<Mutex<BTreeMap<String, Arc<Mailbox>>>>;

/// The mailbox of `job`'s work counted `generation`: the one held, or a new one in place of one
/// for an earlier count, whose tensors were sent for another job of the name. None for an earlier
/// count than the one held: what comes for it is taken by no runner.
fn mailbox_for(mailboxes: &Mailboxes, job: &str, generation: u64) -> Option<Arc<Mailbox>> {
    let mut mailboxes = mailboxes.lock().unwrap_or_else(|e| e.into_inner());
    match mailboxes.get(job) {
        Some(held) if held.generation == generation => Some(held.clone()),
        Some(held) if held.generation > generation => None,
        _ => {
            let fresh = Arc::new(Mailbox {
                generation,
                ..Mailbox::default()
            });
            mailboxes.insert(job.into(), fresh.clone());
            Some(fresh)
        }
    }
}

/// Puts a tensor sent to a part on this member in its job's mailbox. A result it is not: a member
/// takes none ([`Placed::may_receive`]), and the coordinator takes them apart.
pub(crate) fn post(mailboxes: &Mailboxes, arrived: Arrived) {
    let Arrived {
        job,
        generation,
        tensor,
        bytes,
        ..
    } = arrived;
    let Some(to) = tensor.to else { return };
    let Some(mailbox) = mailbox_for(mailboxes, &job, generation) else {
        return;
    };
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
    /// Says a step's time to the coordinator.
    pub stepped: Arc<dyn Fn(Control) + Send + Sync>,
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
            .retain(|job, _| placed.arrangement(job).is_some());
        for (job, (work, places)) in now {
            if self.running.contains_key(&job) {
                continue;
            }
            let stop = Arc::new(AtomicBool::new(false));
            // The mailbox of this count of the job's work: another job's of the name is left.
            let Some(mailbox) = mailbox_for(&self.context.mailboxes, &job, placed.generation(&job))
            else {
                continue;
            };
            let (context, w, s) = (self.context.clone(), work.clone(), stop.clone());
            let thread = Some(thread::spawn(move || run(&context, &w, &mailbox, &s)));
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

/// Runs this member's parts of `work`'s job through its pending items, until done or `stop`.
fn run(context: &Context, work: &Work, mailbox: &Mailbox, stop: &AtomicBool) {
    let me = context.name.as_str();
    let job = work.graph.job.name.as_str();
    let graph = &work.graph;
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
                return say(
                    me,
                    format_args!("does not run the part `{}` of `{job}`: {e}", part.name),
                );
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
    let mut outgoing: BTreeMap<String, TlsChannel> = BTreeMap::new();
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
                            return say(
                                me,
                                format_args!(
                                    "stops the job `{job}` at item {item}: the input `{}`: {why}",
                                    edge.from
                                ),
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
                    return say(
                        me,
                        format_args!(
                            "stops the job `{job}` at item {item}: the part `{}`: {e}",
                            part.name
                        ),
                    );
                }
            };
            let seconds = began.elapsed().as_secs_f64();
            (context.stepped)(Control::Stepped {
                job: job.into(),
                part: part.name.clone(),
                item,
                seconds,
            });
            let out: Vec<usize> = (0..graph.edges.len())
                .filter(|&k| graph.edges[k].from == part.name)
                .collect();
            if outputs.len() != out.len() {
                return say(
                    me,
                    format_args!(
                        "stops the job `{job}` at item {item}: the part `{}` made {} outputs, and \
                         it has {} edges out",
                        part.name,
                        outputs.len(),
                        out.len()
                    ),
                );
            }
            for (k, output) in out.into_iter().zip(outputs) {
                let edge = &graph.edges[k];
                let Value::Host(value) = output;
                if value.dtype != edge.dtype || value.bytes.len() as u64 != edge.bytes {
                    return say(
                        me,
                        format_args!(
                            "stops the job `{job}` at item {item}: the part `{}` made {:?} of {} \
                             bytes for {}, and the edge carries {:?} of {}",
                            part.name,
                            value.dtype,
                            value.bytes.len(),
                            to_name(edge.to.as_deref()),
                            edge.dtype,
                            edge.bytes
                        ),
                    );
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
                let generation = mailbox.generation;
                if !send(
                    context,
                    stop,
                    &mut outgoing,
                    (job, generation),
                    k,
                    tensor,
                    value.bytes,
                ) {
                    return;
                }
            }
        }
    }
    for (_, channel) in outgoing {
        let _ = channel.close();
    }
    say(
        me,
        format_args!(
            "ran its parts of the job `{job}` through its {} pending items",
            work.pending.len()
        ),
    );
}

/// Item `item` of an input, read from the store once it is fetched, as a tensor of `dtype` with
/// one dimension; `None` if stopped first.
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
            .and_then(|bytes| {
                let size = element_bytes(dtype);
                let n = bytes.len() as u64;
                if !n.is_multiple_of(size) {
                    return Err(format!(
                        "its item {item} has {n} bytes, not whole elements of {dtype:?}"
                    ));
                }
                Ok(HostTensor {
                    dtype,
                    shape: vec![n / size],
                    bytes,
                })
            }),
    )
}

/// Sends `tensor`, what the edge `edge` carries, as [`Placed::may_send`] allows when it is sent:
/// to this member itself through its `deliver`, or on the job's channel to the member it goes to,
/// opened once and kept in `outgoing`. While it may not, or the send fails, it tries again, until
/// `stop`; false then. It tries once even when stopped, on a channel already open: a step that
/// ran, and was said to have run, sends what it made if it can, rather than leave it to run
/// again.
#[allow(clippy::too_many_arguments)]
fn send(
    context: &Context,
    stop: &AtomicBool,
    outgoing: &mut BTreeMap<String, TlsChannel>,
    (job, generation): (&str, u64),
    edge: usize,
    tensor: Tensor,
    bytes: Vec<u8>,
) -> bool {
    let me = context.name.as_str();
    let mut said = String::new();
    loop {
        let to = {
            let placed = context.placed.lock().unwrap_or_else(|e| e.into_inner());
            // The job's work now another job's of the name: what this runner made is not for it,
            // nor may it be sent as that job's edges allow.
            if placed.generation(job) != generation {
                return false;
            }
            placed
                .may_send(me, &context.coordinator, job, edge)
                .map(|to| {
                    (
                        to.to_string(),
                        crate::fetch::address(&context.peers, &placed, to),
                    )
                })
        };
        let why = match to {
            Ok((to, _)) if to == me => {
                (context.deliver)(Arrived {
                    job: job.into(),
                    generation,
                    peer: me.into(),
                    tensor,
                    bytes,
                });
                return true;
            }
            Ok((to, Some(address))) => {
                let channel = match outgoing.remove(&to) {
                    Some(channel) => Ok(channel),
                    // Stopped, it opens no channel, which could take longer than it may wait.
                    None if stop.load(Ordering::Relaxed) => return false,
                    None => context.link.open(&to, &address, job),
                };
                match channel.and_then(|mut c| c.send_tensor(&tensor, &bytes).map(|()| c)) {
                    Ok(channel) => {
                        outgoing.insert(to, channel);
                        return true;
                    }
                    Err(e) => format!("sending to `{to}` at {address} failed ({e})"),
                }
            }
            Ok((to, None)) => format!("`{to}` has no address"),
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
    fn work_placed_again_keeps_its_count_and_another_jobs_of_the_name_takes_the_next() {
        let work = Work {
            graph: graph(&[("numbers", Some("a")), ("a", None)]),
            items: vec![mag_by::InputItems {
                input: "numbers".into(),
                items: vec!["h0".into(), "h1".into()],
            }],
            pending: vec![0, 1],
        };
        let told = |work: Vec<Work>, before: &Placed| {
            let mut now = Placed {
                work,
                ..Placed::default()
            };
            now.follow(before);
            now
        };
        let first = told(vec![work.clone()], &Placed::default());
        assert_eq!(first.generation("tally"), 1);
        // Placed again, with fewer items pending: the same job.
        let again = told(
            vec![Work {
                pending: vec![1],
                ..work.clone()
            }],
            &first,
        );
        assert_eq!(again.generation("tally"), 1);
        // Other items, or another graph, under the name: another job.
        let mut other = work.clone();
        other.items[0].items[1] = "h2".into();
        let other = told(vec![other], &again);
        assert_eq!(other.generation("tally"), 2);
        let mut graph = work.clone();
        graph.graph.job.priority += 1;
        assert_eq!(told(vec![graph], &other).generation("tally"), 3);
        // Gone, then told again: counted anew, never an earlier count.
        let gone = told(vec![], &other);
        assert_eq!(told(vec![work], &gone).generation("tally"), 3);
    }

    #[test]
    fn a_tensor_for_another_job_of_the_name_goes_to_its_own_mailbox() {
        let mailboxes: Mailboxes = Arc::default();
        let arrived = |generation, step: u64| Arrived {
            job: "tally".into(),
            generation,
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
        post(&mailboxes, arrived(1, 0));
        let first = mailbox_for(&mailboxes, "tally", 1).unwrap();
        // The second job's tensor, then one of the first's late: the second's mailbox holds only
        // its own, and the first's runner never sees the second's.
        post(&mailboxes, arrived(2, 1));
        post(&mailboxes, arrived(1, 2));
        assert!(mailbox_for(&mailboxes, "tally", 1).is_none());
        let second = mailbox_for(&mailboxes, "tally", 2).unwrap();
        let stopped = AtomicBool::new(true);
        let go = AtomicBool::new(false);
        assert!(second.take("a", "b", 0, &stopped).is_none());
        assert!(second.take("a", "b", 2, &stopped).is_none());
        assert_eq!(
            second.take("a", "b", 1, &go).unwrap().bytes,
            1f32.to_le_bytes()
        );
        assert!(first.take("a", "b", 1, &stopped).is_none());
        assert_eq!(
            first.take("a", "b", 0, &go).unwrap().bytes,
            0f32.to_le_bytes()
        );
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
                    generation: 0,
                    peer: "laptop".into(),
                    tensor: tensor(step),
                    bytes: (step as f32).to_le_bytes().to_vec(),
                },
            );
        }
        let mailbox = mailboxes.lock().unwrap()["tally"].clone();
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
                generation: 0,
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
}
