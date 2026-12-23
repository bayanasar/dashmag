//! A loop of rollouts and a learner (graph version 4): copies of a replicable part make results
//! that an atomic part holding state takes K at a time ([`mag_by::Edge::take`]), and each step of
//! that part makes the next version of a weight the copies run under
//! ([`mag_by::Edge::version_of`]).
//!
//! - A copy of the source part sends each result on its `take` edge to the coordinator, which
//!   holds it and writes no line for it yet. The learner pulls (`mag_by::Control::Pull`) and is
//!   given (`mag_by::Control::Given`) K results at a time, its step's items, the oldest version
//!   first and of one version in the order they came; each taken result's line is written as it
//!   is given (`mag_by::Change::Result`), once.
//!   The K results' bytes, one after another in the order given, and after them the version each
//!   one's step ran under (`batch_blob`), are one blob in the coordinator's store, which the
//!   learner's member is named a reader of, and which the `Given` names by its hash (`batch`):
//!   the member fetches it as it fetches an item (`Batch`), and a batch given before the last is
//!   fetched is told from it by its word alone.
//! - The versions in a batch are the coordinator's word: those the ledger's steps name, by which
//!   the results were judged. The learner's unit is told them before its step
//!   (`crate::unit::Unit::versions`), so that what it computes again of a result it computes
//!   under the version that made it, whatever the result says of itself.
//! - A result is too old to be taken when more versions were given since its step began than the
//!   edge's `stale` allows: it is not given, `mag_by::Change::Stale` is written, and its item is
//!   free again under its own number, so that its seed is the same. Its step is the one that made
//!   it, not another of its item: near a job's end an item runs on two members at once, under a
//!   version each. A result is held once that step is heard (`Loop`).
//! - The coordinator gives a copy an item only while the results made and not yet taken and
//!   those out to copies are together fewer than K while the learner steps, and than `stale`
//!   times K while its pull waits for results: more would only make results older by the
//!   time they are taken (the coordinator's `cap`). An item is out until its result is here, so
//!   of several copies none is given one while it has its share of `stale` − 1 times K out, 2 at
//!   least (its `share`). So copies whose results are long on their way leave K to the others, and
//!   the loop at the others' pace, if they are at most half of `stale` − 1 times K. If they are
//!   more, the loop goes at theirs, and stands still while none of their results comes.
//! - A batch is given on the channel its pull came on, and is lost with it if that is cut before
//!   it comes. The learner pulls again once its member has joined again, and is given the same
//!   batch while its step is not heard. Its member says the steps it ran before it pulls, so that
//!   a batch it took is not given again; one that comes twice all the same, the learner drops by
//!   its items.
//! - Its pull says how many steps its runner has run. Fewer than the coordinator heard of
//!   (`Loop::learned`), and the runner is a new one, the learner's state gone with the one
//!   before: the job ends as failed. The steps heard and not the versions that came: a version
//!   comes on another channel than the pulls, and may overtake one said before its step. So a
//!   new runner is not told by its pull where the word of the first step was lost and its
//!   version came: it takes that step's batch again, and gives the version again. With the same
//!   bytes nothing was lost; with others the job ends as failed.
//! - Each step of the learner sends the next version of the weight to the coordinator, which
//!   keeps it, writes `mag_by::Change::Weights`, names each member running a copy a reader of it,
//!   and tells it the version's hash (`mag_by::Control::Weights`). A copy runs under the version
//!   it holds until its member holds every byte of a later one, and takes the latest so at an
//!   item's boundary (`Versions`): its items are fetched beside the version, and wait for none
//!   of its bytes. Only a copy whose version is too old already for the learner to take what it
//!   makes, as one begun late in the loop on the weight it was submitted with, waits for a later
//!   one. Each time the coordinator gives a member every byte of a version it writes
//!   `mag_by::Change::WeightsGiven`: a member fetches each version it changes to once, and one it
//!   had to be given again, as when a channel was cut under the first, is seen to be.
//! - The learner's pull waits until the version its last step made is written: its next step
//!   runs under that one, and by it the results are judged. The pull is a word and the version
//!   may be megabytes, on a channel of its own, so the pull can come first. A channel cut in
//!   between leaves the learner to pull again, and its version to be sent again. If its member
//!   leaves, or its program begins again, the learner's state is gone with it, and the job ends
//!   as failed, as any job with state does: no pull is left waiting. A learner that gives no
//!   versions waits for none.
//!
//! The learner's step is its item: its steps are counted from 0, and the step's line says the
//! items it took (`mag_by::Change::Step`'s `took`). Its version `v` is the one its step `v`
//! began under, and its step makes the version `v + 1`; version 0 is the weight the job was
//! submitted with.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use mag_by::{Dtype, Graph, Mark};

use crate::placed::Placed;

/// The part of index `part` takes results K at a time: an edge with a `take` enters it.
pub(crate) fn takes(graph: &Graph, part: usize) -> bool {
    let Some(name) = graph.parts.get(part).map(|p| p.name.as_str()) else {
        return false;
    };
    (graph.edges.iter()).any(|e| e.take.is_some() && e.to.as_deref() == Some(name))
}

/// The learner of `graph`, by its index: the part an edge with a `take` enters, if any.
pub(crate) fn learner(graph: &Graph) -> Option<usize> {
    (0..graph.parts.len()).find(|&p| takes(graph, p))
}

/// Whether edge `k` of `graph` leaves a learner ([`takes`]).
pub(crate) fn learner_edge(graph: &Graph, k: usize) -> bool {
    let Some(e) = graph.edges.get(k) else {
        return false;
    };
    (graph.parts.iter().position(|p| p.name == e.from)).is_some_and(|p| takes(graph, p))
}

/// Whether the edge from `from` to `to` of `graph` has a `take`: what it carries goes to the
/// coordinator, which gives it to the part it enters.
pub(crate) fn taken(graph: &Graph, from: &str, to: Option<&str>) -> bool {
    (graph.edges.iter()).any(|e| e.take.is_some() && e.from == from && e.to.as_deref() == to)
}

/// The index of the edge a tensor from `from` to `to` of `dtype` is on: the one edge between the
/// two, or, from a learner to no part, its result unless the tensor is opaque bytes, and else
/// its state edge if `state` or if it gives no versions, and its edge of a weight's versions if
/// not. A learner's result is not of opaque bytes ([`refused`]).
pub(crate) fn edge_of(
    graph: &Graph,
    (from, to): (&str, Option<&str>),
    dtype: Dtype,
    state: bool,
) -> Option<usize> {
    let on: Vec<usize> = (0..graph.edges.len())
        .filter(|&k| graph.edges[k].from == from && graph.edges[k].to.as_deref() == to)
        .collect();
    let &first = on.first()?;
    if to.is_some() || !learner_edge(graph, first) {
        return Some(first);
    }
    let state = state || on.iter().all(|&k| graph.edges[k].version_of.is_none());
    on.into_iter().find(|&k| {
        let e = &graph.edges[k];
        match (
            dtype == Dtype::Bytes,
            e.version_of.is_some(),
            graph.is_state(k),
        ) {
            (false, false, false) => e.dtype == dtype,
            (true, true, _) => !state,
            (true, false, true) => state,
            _ => false,
        }
    })
}

/// The edge with a `take` into the learner of `graph`, and the learner's edges of a weight's
/// versions, of its state and of its result, by index: the loop as `mag_by::Graph::check`
/// allows it, and each of these there.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Shape {
    pub source: usize,
    pub learner: usize,
    pub take: usize,
    pub version: Option<usize>,
    pub state: usize,
    pub result: Option<usize>,
}

impl Shape {
    /// The loop of `graph`, if it has one.
    pub(crate) fn of(graph: &Graph) -> Option<Shape> {
        let learner = learner(graph)?;
        let name = graph.parts[learner].name.as_str();
        let take =
            (graph.edges.iter()).position(|e| e.take.is_some() && e.to.as_deref() == Some(name))?;
        let source = (graph.parts.iter()).position(|p| p.name == graph.edges[take].from)?;
        let from = |k: &usize| graph.edges[*k].from == name && graph.edges[*k].to.is_none();
        let mut out = (0..graph.edges.len()).filter(from);
        let version = out.clone().find(|&k| graph.edges[k].version_of.is_some());
        let state = out.clone().find(|&k| graph.is_state(k))?;
        let result = out.find(|&k| graph.edges[k].version_of.is_none() && !graph.is_state(k));
        Some(Shape {
            source,
            learner,
            take,
            version,
            state,
            result,
        })
    }

    /// The part the learner's versions are of, and the blob of its weights, by index.
    pub(crate) fn versioned(&self, graph: &Graph) -> Option<(usize, usize)> {
        let of = graph.edges[self.version?].version_of.as_ref()?;
        let part = graph.parts.iter().position(|p| p.name == of.part)?;
        Some((part, of.blob))
    }

    /// How many results the learner takes a step, and how many versions old one may be.
    pub(crate) fn take(&self, graph: &Graph) -> (u64, Option<u64>) {
        let e = &graph.edges[self.take];
        (u64::from(e.take.unwrap_or(1)), e.stale.map(u64::from))
    }
}

/// Why the loop of `graph` is not run, if it is not: what this runtime does not build yet of the
/// loops the check takes ([`Graph::check`]). The door refuses a job for it
/// ([`crate::work::order`]). A job has one loop. Its source sends on its `take` edge alone; its
/// learner takes from that edge alone, sends nothing to another part, and gives the versions of
/// one weight at most, the source's; the learner's result, if it has one, is not of opaque bytes,
/// which its versions and its state are. Beside the loop a job has only parts whose copies share
/// the items, each run by its copies' own runners: the learner's member runs the learner in place
/// of the parts it would run through every item, which would never run.
///
/// Of a graph with a learner, `None` says too that [`Shape::of`] gives its loop, which the
/// learner's runner counts on.
pub(crate) fn refused(graph: &Graph) -> Option<String> {
    let learner = learner(graph)?;
    let name = |p: usize| graph.parts[p].name.as_str();
    let Some(shape) = Shape::of(graph) else {
        return Some(format!(
            "the learner `{}` has no state edge of its own, and is not run",
            name(learner)
        ));
    };
    let (source, learner) = (name(shape.source), name(learner));
    // Every edge but the loop's `take`.
    let others: Vec<_> = (graph.edges.iter().enumerate())
        .filter(|&(k, _)| k != shape.take)
        .map(|(_, e)| e)
        .collect();
    if others.iter().any(|e| e.take.is_some()) {
        return Some("another edge has a `take` too, and one loop a job is what is built".into());
    }
    if others.iter().any(|e| e.from == source) {
        return Some(format!(
            "an edge other than its `take` leaves the source `{source}`, which is not built"
        ));
    }
    if others.iter().any(|e| e.to.as_deref() == Some(learner)) {
        return Some(format!(
            "an edge other than its `take` enters the learner `{learner}`, which is not built"
        ));
    }
    if others.iter().any(|e| e.from == learner && e.to.is_some()) {
        return Some(format!(
            "the learner `{learner}` sends to a part, which is not built"
        ));
    }
    let versions = others.iter().filter(|e| e.version_of.is_some()).count();
    if versions > 1 {
        return Some(format!(
            "the learner `{learner}` gives versions of {versions} weights, and of one is what is \
             built"
        ));
    }
    let beside = (0..graph.parts.len()).find(|&p| {
        let shared = graph.parts[p].mark == Mark::Replicable && graph.shares_items(p);
        p != shape.source && p != shape.learner && !shared
    });
    if let Some(p) = beside {
        return Some(format!(
            "the part `{}` would run through every item beside the loop, which is not built",
            name(p)
        ));
    }
    if shape
        .result
        .is_some_and(|k| graph.edges[k].dtype == Dtype::Bytes)
    {
        return Some(format!(
            "the learner `{learner}`'s result is of opaque bytes, as its versions and its state \
             are, and would not be told from them"
        ));
    }
    None
}

/// The seconds a member waits, once it holds every byte of a weight's next version, before a
/// copy runs under it: for the tests, which so make the version's fetch as long as the pool
/// prices it (`mag_mortar`'s lag of a loop's copy), on a loopback whose fetches take next to
/// nothing. Named by the environment variable [`VERSION_LAG`]; 0 when it is not set.
pub const VERSION_LAG: &str = "MAG_MAR_VERSION_LAG";

/// The lag [`VERSION_LAG`] names, read once.
fn version_lag() -> Duration {
    static LAG: std::sync::OnceLock<Duration> = std::sync::OnceLock::new();
    *LAG.get_or_init(|| {
        std::env::var(VERSION_LAG)
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|s| s.is_finite() && *s >= 0.0)
            .map(Duration::from_secs_f64)
            .unwrap_or_default()
    })
}

/// The bytes a version takes in a batch's blob.
const VERSION_BYTES: u64 = 8;

/// The blob of a batch: `results`, its results' bytes one after another in the order given, then
/// the version the step that made each ran under, `versions`, in the same order, as 8 bytes each,
/// little-endian. 0 each where the learner makes no versions.
pub(crate) fn batch_blob(mut results: Vec<u8>, versions: &[u64]) -> Vec<u8> {
    results.extend(versions.iter().flat_map(|v| v.to_le_bytes()));
    results
}

/// The results and the versions in `blob`, a batch of `n` results of `each` bytes
/// ([`batch_blob`]); or why it is not one, of another length than theirs.
pub(crate) fn read_batch(
    mut blob: Vec<u8>,
    n: u64,
    each: u64,
) -> Result<(Vec<u8>, Vec<u64>), String> {
    let results = n * each;
    if blob.len() as u64 != results + n * VERSION_BYTES {
        return Err(format!(
            "is {} bytes, and {n} results of {each} bytes each and their versions are {}",
            blob.len(),
            results + n * VERSION_BYTES
        ));
    }
    let versions = blob.split_off(results as usize);
    let versions = (versions.as_chunks().0.iter())
        .map(|&v| u64::from_le_bytes(v))
        .collect();
    Ok((blob, versions))
}

/// A weight of a part, by its job, the part and the blob's index among its weights.
pub(crate) type Weighed = (String, String, usize);

/// A version told: its blob, shared with each copy here that is changing to it
/// ([`Versions::latest`]).
#[derive(Debug)]
struct Told {
    hash: Arc<str>,
}

/// The versions of each weight a member was told ([`mag_by::Control::Weights`]), by the weight:
/// what its copies switch to. Shared by its runners. They are of the submission of each job it
/// was told is placed here last: a job submitted again under its name begins at version 0, the
/// weight it was submitted with.
#[derive(Debug, Default)]
pub(crate) struct Versions(Mutex<BTreeMap<Weighed, BTreeMap<u64, Told>>>);

impl Versions {
    /// The version `version` of `weight` is the blob `hash`.
    pub(crate) fn told(&self, weight: Weighed, version: u64, hash: String) {
        let mut all = self.0.lock().unwrap_or_else(|e| e.into_inner());
        all.entry(weight)
            .or_default()
            .entry(version)
            .or_insert_with(|| Told { hash: hash.into() });
    }

    /// The latest version of `weight` later than `after` whose every byte this member holds,
    /// and has for its [`VERSION_LAG`]; with its hash, for as long as which is held no other copy
    /// here has the blob dropped ([`Versions::forget_before`]). `held` says when a blob's last
    /// byte was kept in its store, if it was.
    pub(crate) fn latest(
        &self,
        weight: &Weighed,
        after: u64,
        held: impl Fn(&str) -> Option<SystemTime>,
    ) -> Option<(u64, Arc<str>)> {
        let all = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let versions = all.get(weight)?;
        let lag = version_lag();
        let now = SystemTime::now();
        (versions.range(after + 1..).rev())
            .find(|(_, told)| {
                held(&told.hash).is_some_and(|at| now.duration_since(at).unwrap_or_default() >= lag)
            })
            .map(|(&v, told)| (v, told.hash.clone()))
    }

    /// The blob of the newest version of `weight` this member was told, held or not.
    pub(crate) fn newest(&self, weight: &Weighed) -> Option<Arc<str>> {
        let all = self.0.lock().unwrap_or_else(|e| e.into_inner());
        (all.get(weight)?.values().next_back()).map(|told| told.hash.clone())
    }

    /// Whether a result made from now on under the version `version` of `weight` may be taken by a
    /// learner that takes none more than `stale` versions old: the newest this member was told,
    /// held or not, is no later than that.
    pub(crate) fn may_take(&self, weight: &Weighed, version: u64, stale: Option<u64>) -> bool {
        let all = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let newest = (all.get(weight)).and_then(|versions| versions.keys().next_back());
        match (stale, newest) {
            (Some(stale), Some(&newest)) => newest <= version + stale,
            _ => true,
        }
    }

    /// Forgets the versions of `weight` before `before`, and says their blobs, those no version
    /// kept is: what a member drops once a copy of it runs under a version `stale` later. One
    /// that another copy here has chosen, and may still be reading, is kept until the next time.
    pub(crate) fn forget_before(&self, weight: &Weighed, before: u64) -> Vec<Arc<str>> {
        let mut all = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let Some(versions) = all.get_mut(weight) else {
            return Vec::new();
        };
        // One is chosen under this lock, so a blob no copy shares now is shared by none later.
        let gone: Vec<Arc<str>> = versions
            .extract_if(..before, |_, told| Arc::strong_count(&told.hash) == 1)
            .map(|(_, told)| told.hash)
            .collect();
        let keep: BTreeSet<&str> = versions.values().map(|t| &*t.hash).collect();
        (gone.into_iter())
            .filter(|h| !keep.contains(&**h))
            .collect()
    }

    /// Takes that `now` is placed on this member in place of `before`: forgets the versions of a
    /// job no longer placed here, and of one submitted again under its name since, which are of
    /// another weight. The two may come in one word, as to a member away meanwhile.
    pub(crate) fn placed(&self, before: &Placed, now: &Placed) {
        self.keep_jobs(|job| {
            let here = now.submission(job);
            here.is_some() && here == before.submission(job)
        });
    }

    /// Forgets every version of a job not `kept`, by its name.
    pub(crate) fn keep_jobs(&self, kept: impl Fn(&str) -> bool) {
        let mut all = self.0.lock().unwrap_or_else(|e| e.into_inner());
        all.retain(|(job, ..), _| kept(job));
    }
}

/// A result that came for the learner: its blob, the tensor it is, the member that made it, and
/// the arrangement that member's copy ran under, as the result says.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Made {
    pub hash: String,
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    pub member: String,
    pub arrangement: u64,
}

/// A result the coordinator holds for the learner and has not given it yet, with the version the
/// step that made it began under.
#[derive(Clone, Debug)]
pub(crate) struct Held {
    pub made: Made,
    pub version: u64,
}

/// What is kept of one member's runs of an item under one arrangement, until a batch is given the
/// item. A step and its result go together once both are here, so of `steps` and `made` one is
/// empty.
#[derive(Clone, Debug, Default)]
struct Runs {
    /// The version each step began under, of those heard whose results are not here, in order;
    /// none for a step whose word was not taken.
    steps: VecDeque<Option<u64>>,
    /// The results whose steps are not heard, in order.
    made: VecDeque<Made>,
    /// Every result that came, and the channels it came on. One whose count was lost with its
    /// channel is sent again, on another. So the same bytes on a channel they came on already are
    /// a later run's.
    seen: Vec<(Made, BTreeSet<u64>)>,
    /// How many results came that had come before, on another channel, and were not held: each
    /// that one, sent again, or a later run's that made the same bytes, and nothing says which. If
    /// a later run's, a step here, or one not heard yet, has no result to come. A step heard while
    /// another waits here is taken to say that it is the one that waited. Until then a result goes
    /// with the first step here all the same: its own, or that of a run before it, begun under no
    /// later version, so that it is judged no newer than it is. One may be let go that need not be;
    /// and where two versions made the same bytes, one may be given to the learner as made under
    /// the version of the run before its own.
    ///
    /// It takes the same result on a second channel to be in doubt at all: one sent again, its
    /// channel cut before its count came back, or one that another copy on that member made the
    /// same in a later run, as each copy of another member sends on a channel of its own. The
    /// results of the coordinator's own copies all come on channel 0, and none is ever in doubt.
    ///
    /// That leaves one case open, and only where a channel was cut. Of an item in this doubt, a
    /// result slower to come than the whole run of it after its own is judged by that run's step,
    /// so as newer than it is, and its batch tells the learner that version. Where another copy
    /// made the same bytes, no result is still to come.
    doubts: usize,
}

/// What a step heard, or a result come, makes of its item ([`Loop::ran`], [`Loop::made`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Outcome {
    /// Nothing yet: the run's other word is not here. The item is as it was, out or free.
    Waits,
    /// Both are here, and the result is held: the item runs no more.
    Held,
    /// A result of the item is held already: this one is not.
    Twice,
    /// Both are here, and the step's word was not taken: nothing says the version the result was
    /// made under. It is not held, and its item is to run again.
    Unjudged,
    /// Its bytes are those of one not held, or let go, that came on another channel: it is taken
    /// for that one, sent again, and not held. Its item is to run again, as a later run may have
    /// made the same bytes.
    Again,
}

/// A batch given to the learner: its step's items, in order, and the blob that holds their
/// results and the version each was made under ([`batch_blob`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Batch {
    pub items: Vec<u64>,
    pub hash: String,
}

/// What the coordinator holds of a job's loop: the results held for the learner, what it heard of
/// the runs of the items not given, the batches given, the learner's pull, and the weight's
/// versions.
///
/// An item may run on two members at once, as the last of a job's do, and runs again when its
/// result is too old: each run began under a version of its own. So a result is judged by the
/// step that made it and by no other of its item. The step's word and the result come on channels
/// of their own, and either may be first. Both name their member and its arrangement, a copy says
/// its step before it sends the result, and an item is out to one copy of a member at a time
/// ([`crate::queue`]): so of one member's runs of an item the first step is the first result's,
/// whatever its bytes, and a result that comes before its step waits for it. A result is held once
/// its step is heard. Until then its item stays in the queue, so that a word that never comes, its
/// member gone, holds nothing up.
#[derive(Clone, Debug, Default)]
pub(crate) struct Loop {
    /// The results held and not given, by item, and the items in the order they were held.
    pub held: BTreeMap<u64, Held>,
    pub came: VecDeque<u64>,
    /// The runs of each item not given, by the member and the arrangement they ran under.
    runs: BTreeMap<u64, BTreeMap<(String, u64), Runs>>,
    /// The batches given, by the learner's step.
    pub batches: Vec<Batch>,
    /// How many items the batches given hold.
    pub given: u64,
    /// The learner's pull, held until it can be given a batch: the channel it came on, its
    /// device, and its copy.
    pub pull: Option<(crate::queue::On, mag_by::DeviceId, u32)>,
    /// The weight's versions, by version, each its blob: 0 the one the job was submitted with.
    pub versions: Vec<String>,
    /// The learner's steps heard, by step: one said again is recorded once.
    pub steps: BTreeSet<u64>,
}

/// What [`Loop::next`] does with the results it holds.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct Next {
    /// The items whose results are too old: each, the version its step began under.
    pub stale: Vec<(u64, u64)>,
    /// The items given, in order, if a batch is.
    pub given: Vec<u64>,
}

impl Loop {
    /// Takes up, of a ledger read again, that the result of `item` was given to the learner,
    /// which takes `take` a step: of the last batch, or the next one's first.
    pub(crate) fn taken_up(&mut self, item: u64, take: u64) {
        match self.batches.last_mut() {
            Some(batch) if (batch.items.len() as u64) < take => batch.items.push(item),
            _ => self.batches.push(Batch {
                items: vec![item],
                ..Batch::default()
            }),
        }
        self.given += 1;
    }

    /// The last batch given, if its step is not heard: what a pull that comes is given again, as
    /// the learner pulls its next batch only after its step.
    pub(crate) fn unheard(&self) -> Option<&Batch> {
        let last = self.batches.len().checked_sub(1)?;
        (self.batches.last()).filter(|_| !self.steps.contains(&(last as u64)))
    }

    /// How many steps the learner was heard to have run. A version that came says one more at
    /// most, and is not counted: it may overtake a pull said before its step.
    pub(crate) fn learned(&self) -> u64 {
        self.steps.last().map_or(0, |&step| step + 1)
    }

    /// The version current: the latest given.
    pub(crate) fn current(&self) -> u64 {
        self.versions.len().saturating_sub(1) as u64
    }

    /// Hears that `member` ran a step on `item` under the arrangement `arrangement`, begun under
    /// `version`; or that it said so and the word was not taken, `version` none.
    pub(crate) fn ran(
        &mut self,
        item: u64,
        member: &str,
        arrangement: u64,
        version: Option<u64>,
    ) -> Outcome {
        let runs = self.runs_of(item, member, arrangement);
        if let Some(made) = runs.made.pop_front() {
            return self.hold(item, made, version);
        }
        if runs.doubts > 0 && runs.steps.pop_front().is_some() {
            runs.doubts -= 1;
        }
        runs.steps.push_back(version);
        Outcome::Waits
    }

    /// Takes the result `made` of `item`, which no batch was given, come on `channel`.
    pub(crate) fn made(&mut self, item: u64, made: Made, channel: u64) -> Outcome {
        let held = (self.held.get(&item)).is_some_and(|held| held.made == made);
        let runs = self.runs_of(item, &made.member, made.arrangement);
        let at = runs.seen.iter().position(|(seen, _)| *seen == made);
        let elsewhere = at.is_some_and(|at| runs.seen[at].1.insert(channel));
        // Come before, on other channels only.
        if elsewhere {
            if runs.made.contains(&made) {
                return Outcome::Waits;
            }
            runs.doubts += 1;
            return if held { Outcome::Twice } else { Outcome::Again };
        }
        if at.is_none() {
            runs.seen.push((made.clone(), [channel].into()));
        }
        let Some(version) = runs.steps.pop_front() else {
            runs.made.push_back(made);
            return Outcome::Waits;
        };
        self.hold(item, made, version)
    }

    /// Holds the result `made` of `item`, its step begun under `version`, unless one is held or
    /// the version is not known.
    fn hold(&mut self, item: u64, made: Made, version: Option<u64>) -> Outcome {
        match version {
            _ if self.held.contains_key(&item) => Outcome::Twice,
            None => Outcome::Unjudged,
            Some(version) => {
                self.held.insert(item, Held { made, version });
                self.came.push_back(item);
                Outcome::Held
            }
        }
    }

    /// Whether the last run heard of `item` by `member` is over: its step is heard and its result
    /// is here, held or not. The copy that ran it has it no more.
    pub(crate) fn over(&self, item: u64, member: &str) -> bool {
        // The last by the arrangement it ran under: of one before, a result may never come.
        let last =
            (self.runs.get(&item)).and_then(|runs| runs.iter().rfind(|((by, _), _)| by == member));
        last.is_some_and(|(_, runs)| runs.steps.len() <= runs.doubts)
    }

    fn runs_of(&mut self, item: u64, member: &str, arrangement: u64) -> &mut Runs {
        let runs = self.runs.entry(item).or_default();
        runs.entry((member.into(), arrangement)).or_default()
    }

    /// Whether the learner waits for a batch: its pull is here, and so is the version its last
    /// step made, which its next step runs under; if its steps make versions at all.
    pub(crate) fn waits(&self) -> bool {
        let given = self.batches.len() as u64;
        self.pull.is_some() && (self.versions.is_empty() || self.current() >= given)
    }

    /// What it does with the results it holds now, for a learner that takes `take` a step and
    /// `stale` versions old at most, of `items` items in all: each held result is given unless it
    /// is too old, the oldest version first and of one version in the order they came, until
    /// `take` are, or all that will come; too old, it is let go, and said stale. A batch is given
    /// only to a learner that waits ([`Loop::waits`]), so judged by the version its step runs
    /// under, and only once it is whole: `take` results, or every item left. The oldest first, as
    /// a result one version older is one version nearer its bound: of those left for the next
    /// step, none is older than one taken.
    pub(crate) fn next(&mut self, take: u64, stale: Option<u64>, items: u64) -> Next {
        let mut next = Next::default();
        if !self.waits() {
            return next;
        }
        let current = self.current();
        let too_old = |v: u64| stale.is_some_and(|s| current.saturating_sub(v) > s);
        // The stale first: each let go, wherever it came.
        let mut keep = VecDeque::new();
        for item in std::mem::take(&mut self.came) {
            match self.held.get(&item).map(|h| h.version) {
                Some(v) if too_old(v) => {
                    self.held.remove(&item);
                    next.stale.push((item, v));
                }
                _ => keep.push_back(item),
            }
        }
        self.came = keep;
        let left = items.saturating_sub(self.given);
        let want = take.min(left);
        let mut ready: Vec<(u64, usize, u64)> = (self.came.iter().enumerate())
            .filter_map(|(at, i)| Some((self.held.get(i)?.version, at, *i)))
            .collect();
        ready.sort_unstable();
        let ready: Vec<u64> = ready.iter().take(want as usize).map(|r| r.2).collect();
        if want == 0 || (ready.len() as u64) < want {
            return next;
        }
        self.came.retain(|i| !ready.contains(i));
        for item in &ready {
            self.runs.remove(item);
        }
        self.given += ready.len() as u64;
        next.given = ready;
        next
    }

    /// The results made and not given: with those out to copies, what holds a copy's pull once
    /// they are the learner's `take` or more.
    pub(crate) fn untaken(&self) -> u64 {
        self.held.len() as u64
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use mag_by::{Edge, Part, VersionOf};

    use super::*;

    /// The loop `loop`: from its input `x`, `rollout` makes one number an item, of which `learn`
    /// takes `take` a step, and gives one back for each; if `versioned`, it gives the versions
    /// of `rollout`'s weight, and takes no result over 2 of them old.
    pub(crate) fn graph(take: u32, versioned: bool) -> Graph {
        let (stale, versions) = match versioned {
            false => ("", ""),
            true => (
                r#","stale":2"#,
                r#"{"from":"learn","dtype":"bytes","bytes":0,
                    "version_of":{"part":"rollout","blob":0}},"#,
            ),
        };
        let text = format!(
            r#"{{"format":"mag-graph","version":4,"job":{{"name":"loop","priority":1,"seed":7}},
          "inputs":[{{"name":"x","bytes":4,"keep":"owner"}}],
          "parts":[
            {{"name":"rollout","unit":{{"name":"roll","version":1}},"mark":"replicable",
             "step":"item","memory_bytes":1024,"tolerance":"f32",
             "weights":[{{"hash":"sha256:v0","bytes":8,"keep":"owner"}}]}},
            {{"name":"learn","unit":{{"name":"learn","version":1}},"mark":"atomic",
             "step":"item","memory_bytes":1024,"tolerance":"f32","weights":[]}}],
          "chains":[],
          "edges":[
            {{"from":"x","to":"rollout","dtype":"f32","bytes":4}},
            {{"from":"rollout","to":"learn","dtype":"f32","bytes":4,"take":{take}{stale}}},
            {{"from":"learn","dtype":"bytes","bytes":0}},{versions}
            {{"from":"learn","dtype":"f32","bytes":4}}]}}"#
        );
        Graph::from_json(&text).unwrap()
    }

    /// A result `member` made under the arrangement 4, told from its others by `of`.
    fn made(member: &str, of: &str) -> Made {
        Made {
            hash: of.into(),
            dtype: Dtype::F32,
            shape: vec![1],
            member: member.into(),
            arrangement: 4,
        }
    }

    fn with(items: &[(u64, u64)]) -> Loop {
        let mut l = Loop {
            versions: vec!["v0".into()],
            pull: Some((
                None,
                mag_by::DeviceId {
                    member: "m".into(),
                    index: 0,
                },
                0,
            )),
            ..Loop::default()
        };
        for &(item, version) in items {
            assert_eq!(l.ran(item, "m", 4, Some(version)), Outcome::Waits);
            assert_eq!(l.made(item, made("m", "h"), 1), Outcome::Held);
        }
        l
    }

    /// `l`'s learner taking one result a step, at most 2 versions old, once `current` is.
    fn at(l: &mut Loop, current: u64) -> Next {
        l.versions = (0..=current).map(|v| format!("v{v}")).collect();
        l.next(1, Some(2), 10)
    }

    /// The results of `items` too old, or given.
    fn stale(item: u64, version: u64) -> Next {
        Next {
            stale: vec![(item, version)],
            given: vec![],
        }
    }

    fn given(items: &[u64]) -> Next {
        Next {
            stale: vec![],
            given: items.to_vec(),
        }
    }

    #[test]
    fn a_batch_is_given_whole_the_oldest_first_and_the_stale_let_go() {
        let mut l = with(&[(4, 0), (1, 0)]);
        // Two of three: not whole.
        assert_eq!(l.next(3, Some(2), 10), Next::default());
        // Its step not heard yet: not given.
        assert_eq!(l.made(7, made("m", "h"), 1), Outcome::Waits);
        assert_eq!(l.next(3, Some(2), 10), Next::default());
        assert_eq!(l.ran(7, "m", 4, Some(0)), Outcome::Held);
        assert_eq!(
            l.next(3, Some(2), 10),
            Next {
                stale: vec![],
                given: vec![4, 1, 7]
            }
        );
        // Three versions later, one of version 0 is too old at 2, and one of 1 is not.
        let mut l = with(&[(2, 0), (3, 1)]);
        l.versions.extend(["v1".into(), "v2".into(), "v3".into()]);
        assert_eq!(
            l.next(1, Some(2), 10),
            Next {
                stale: vec![(2, 0)],
                given: vec![3]
            }
        );
        assert!(!l.held.contains_key(&2) && l.came.is_empty());
        // Of three, two given: both of version 1, in the order they came, before the one of
        // version 2 that came first.
        let mut l = with(&[(5, 2), (6, 1), (8, 1)]);
        l.versions.extend(["v1".into(), "v2".into()]);
        assert_eq!(
            l.next(2, Some(2), 10),
            Next {
                stale: vec![],
                given: vec![6, 8]
            }
        );
        assert_eq!(l.came, [5]);
        // The last batch is what is left, and none without a pull.
        let mut l = with(&[(9, 0)]);
        l.given = 9;
        assert_eq!(l.next(4, None, 10).given, vec![9]);
        l.pull = None;
        assert_eq!(l.next(4, None, 10), Next::default());
    }

    /// An item run on two members, as the last of a job's are, under two versions: each result is
    /// judged by the step of the member that made it, in whatever order the four words come.
    #[test]
    fn a_result_is_judged_by_the_step_that_made_it_and_no_other_of_its_item() {
        // The phone's, made under version 0, is held when the laptop's step, under 3, is heard.
        let mut l = with(&[]);
        assert_eq!(l.ran(0, "phone", 4, Some(0)), Outcome::Waits);
        assert_eq!(l.made(0, made("phone", "p"), 1), Outcome::Held);
        assert_eq!(l.ran(0, "laptop", 4, Some(3)), Outcome::Waits);
        assert_eq!(at(&mut l, 3), stale(0, 0));
        // Its item is free again, and the laptop's result comes: its own step's.
        assert_eq!(l.made(0, made("laptop", "l"), 1), Outcome::Held);
        assert_eq!((l.held[&0].version, l.untaken()), (3, 1));
        assert_eq!(at(&mut l, 3), given(&[0]));
        // The laptop's step is heard before the phone's result, whose own is not yet: it waits
        // for its own, and is not held till then.
        let mut l = with(&[]);
        assert_eq!(l.ran(0, "laptop", 4, Some(3)), Outcome::Waits);
        assert_eq!(l.made(0, made("phone", "p"), 1), Outcome::Waits);
        assert_eq!((at(&mut l, 3), l.untaken()), (Next::default(), 0));
        assert_eq!(l.ran(0, "phone", 4, Some(0)), Outcome::Held);
        assert_eq!(at(&mut l, 3), stale(0, 0));
        // A step under another arrangement is of another run of the same member.
        let mut l = with(&[]);
        assert_eq!(l.ran(0, "phone", 3, Some(0)), Outcome::Waits);
        assert_eq!(l.made(0, made("phone", "p"), 1), Outcome::Waits);
        assert_eq!(l.ran(0, "phone", 4, Some(2)), Outcome::Held);
        assert_eq!(l.held[&0].version, 2);
        // The one that comes second is not held, and its step goes with it: run again by that
        // member, once the first is too old, the item's result is the later step's.
        let mut l = with(&[(0, 0)]);
        assert_eq!(l.ran(0, "laptop", 4, Some(1)), Outcome::Waits);
        assert_eq!(l.made(0, made("laptop", "l"), 1), Outcome::Twice);
        assert_eq!(l.made(0, made("phone", "p"), 1), Outcome::Waits);
        assert_eq!(l.ran(0, "phone", 4, Some(1)), Outcome::Twice);
        assert_eq!(at(&mut l, 3), stale(0, 0));
        for member in ["laptop", "phone"] {
            let mut l = l.clone();
            assert_eq!(l.ran(0, member, 4, Some(3)), Outcome::Waits);
            assert_eq!(l.made(0, made(member, "again"), 1), Outcome::Held);
            assert_eq!(l.held[&0].version, 3);
        }
    }

    /// Two runs of an item on one member, one after the other, on one copy or two: the first
    /// step heard is the first result's, and the next the next's.
    #[test]
    fn one_members_runs_of_an_item_are_told_apart_by_their_order() {
        let mut l = with(&[]);
        assert_eq!(l.ran(0, "phone", 4, Some(0)), Outcome::Waits);
        assert_eq!(l.ran(0, "phone", 4, Some(3)), Outcome::Waits);
        assert_eq!(l.made(0, made("phone", "first"), 1), Outcome::Held);
        assert_eq!(at(&mut l, 3), stale(0, 0));
        assert_eq!(l.made(0, made("phone", "second"), 1), Outcome::Held);
        assert_eq!(at(&mut l, 3), given(&[0]));
        // Given, nothing of the item is kept.
        assert!(l.runs.is_empty(), "{:?}", l.runs);
    }

    /// A result comes again when its count was lost with its channel: it is held once, and one
    /// that was dropped is not taken for the result of its item's next run.
    #[test]
    fn a_result_sent_again_is_no_later_runs() {
        // Held, and waiting for its step.
        let mut l = with(&[(0, 0)]);
        assert_eq!(l.made(0, made("m", "h"), 2), Outcome::Twice);
        assert_eq!(l.made(1, made("m", "h"), 1), Outcome::Waits);
        assert_eq!(l.made(1, made("m", "h"), 2), Outcome::Waits);
        assert_eq!(l.ran(1, "m", 4, Some(1)), Outcome::Held);
        assert_eq!((l.untaken(), l.came.len()), (2, 2));
        // Let go: its item runs again on that member, and the old one comes, before the word of
        // the later step and after it.
        for after in [false, true] {
            let mut l = with(&[(0, 0)]);
            assert_eq!(at(&mut l, 3), stale(0, 0));
            if after {
                assert_eq!(l.ran(0, "m", 4, Some(3)), Outcome::Waits);
            }
            assert_eq!(l.made(0, made("m", "h"), 2), Outcome::Again);
            if !after {
                assert_eq!(l.ran(0, "m", 4, Some(3)), Outcome::Waits);
            }
            assert_eq!(at(&mut l, 3), Next::default());
            assert_eq!(l.made(0, made("m", "new"), 2), Outcome::Held);
            assert_eq!((&*l.held[&0].made.hash, l.held[&0].version), ("new", 3));
        }
        // So too one never held, another's being held.
        let mut l = with(&[(0, 0)]);
        assert_eq!(l.ran(0, "phone", 4, Some(1)), Outcome::Waits);
        assert_eq!(l.made(0, made("phone", "p"), 1), Outcome::Twice);
        assert_eq!(at(&mut l, 3), stale(0, 0));
        assert_eq!(l.made(0, made("phone", "p"), 2), Outcome::Again);
        assert_eq!(l.ran(0, "phone", 4, Some(3)), Outcome::Waits);
        assert_eq!(l.made(0, made("phone", "new"), 2), Outcome::Held);
        assert_eq!((&*l.held[&0].made.hash, l.held[&0].version), ("new", 3));
    }

    /// A later run of an item may make the bytes of the one before. On the channel that one came
    /// on it is the later run's for certain, and its own step's whichever of the two comes first,
    /// run after run.
    #[test]
    fn a_later_run_that_makes_the_same_result_is_its_own_step_s() {
        for step_first in [false, true] {
            let mut l = with(&[(0, 0)]);
            for version in 1..5 {
                assert_eq!(at(&mut l, version + 2), stale(0, version - 1));
                if step_first {
                    assert_eq!(l.ran(0, "m", 4, Some(version)), Outcome::Waits);
                    assert!(!l.over(0, "m"));
                    assert_eq!(l.made(0, made("m", "h"), 1), Outcome::Held);
                } else {
                    assert_eq!(l.made(0, made("m", "h"), 1), Outcome::Waits);
                    assert_eq!(l.ran(0, "m", 4, Some(version)), Outcome::Held);
                }
                assert_eq!(l.held[&0].version, version);
                assert!(l.over(0, "m"));
            }
        }
    }

    /// On another channel, as a second copy's of the member are or one's whose channel was cut, it
    /// is taken once for the one before, sent again. Its item runs once more, and the result then
    /// is its own step's, not the step's whose result was not held.
    #[test]
    fn a_later_run_s_same_result_on_another_channel_is_held_the_second_time() {
        for step_first in [false, true] {
            let mut l = with(&[(0, 0)]);
            assert_eq!(at(&mut l, 3), stale(0, 0));
            if step_first {
                assert_eq!(l.ran(0, "m", 4, Some(1)), Outcome::Waits);
            }
            assert_eq!(l.made(0, made("m", "h"), 2), Outcome::Again);
            if !step_first {
                assert_eq!(l.ran(0, "m", 4, Some(1)), Outcome::Waits);
            }
            assert_eq!(l.ran(0, "m", 4, Some(3)), Outcome::Waits);
            assert_eq!(l.made(0, made("m", "h"), 2), Outcome::Held);
            assert_eq!(l.held[&0].version, 3);
        }
    }

    /// The run after that one may have its result here before its step. Nothing says then whether
    /// the step before is its own, and it goes with that one, begun under no later version. When
    /// its own is heard, which has no result to come, the run is over all the same; and the next
    /// step heard puts them right.
    #[test]
    fn a_result_judged_by_the_run_before_its_own_leaves_no_run_that_is_not_over() {
        for step_first in [false, true] {
            let mut l = with(&[(0, 0)]);
            assert_eq!(at(&mut l, 3), stale(0, 0));
            if step_first {
                assert_eq!(l.ran(0, "m", 4, Some(0)), Outcome::Waits);
                assert_eq!(l.made(0, made("m", "h"), 2), Outcome::Again);
                assert_eq!(l.made(0, made("m", "new"), 2), Outcome::Held);
            } else {
                assert_eq!(l.made(0, made("m", "h"), 2), Outcome::Again);
                assert_eq!(l.made(0, made("m", "new"), 2), Outcome::Waits);
                assert_eq!(l.ran(0, "m", 4, Some(0)), Outcome::Held);
            }
            assert_eq!(at(&mut l, 3), stale(0, 0));
            assert_eq!(l.ran(0, "m", 4, Some(3)), Outcome::Waits);
            assert!(l.over(0, "m"), "{step_first}");
            assert_eq!(l.ran(0, "m", 4, Some(4)), Outcome::Waits);
            assert!(!l.over(0, "m"), "{step_first}");
            assert_eq!(l.made(0, made("m", "newer"), 2), Outcome::Held);
            assert_eq!(l.held[&0].version, 4);
        }
        // Two such results, on two channels more: two steps may have none to come.
        let mut l = with(&[(0, 0)]);
        assert_eq!(at(&mut l, 3), stale(0, 0));
        for channel in [2, 3] {
            assert_eq!(l.made(0, made("m", "h"), channel), Outcome::Again);
        }
        for _ in 0..2 {
            assert_eq!(l.ran(0, "m", 4, Some(0)), Outcome::Waits);
            assert!(l.over(0, "m"));
        }
    }

    /// A learner pulls as soon as it has sent its version, and is given no batch before that is
    /// here: judged at the version before, a batch could hold a result one version older than its
    /// step allows. A loop with no versions gives a batch to a pull at once.
    #[test]
    fn a_batch_waits_for_the_version_its_step_runs_under() {
        let mut l = with(&[(0, 0), (1, 1), (2, 1)]);
        l.versions = (0..3).map(|v| format!("v{v}")).collect();
        assert_eq!((l.waits(), l.next(1, Some(2), 10)), (true, given(&[0])));
        l.batches = vec![Batch::default(); 3];
        // Its step 3 runs under version 3, and version 2 is current, by which the results of
        // version 1 are within a bound of 1 still.
        assert_eq!(
            (l.waits(), l.next(1, Some(1), 10)),
            (false, Next::default())
        );
        l.versions.push("v3".into());
        assert!(l.waits());
        let next = l.next(1, Some(1), 10);
        assert_eq!((next.stale, next.given), (vec![(1, 1), (2, 1)], vec![]));
        // With no pull, none waits; with no versions, a pull alone does.
        l.pull = None;
        assert!(!l.waits());
        let mut l = with(&[(0, 0)]);
        l.versions = vec![];
        l.batches = vec![Batch::default(); 3];
        assert_eq!((l.waits(), l.next(1, Some(2), 10)), (true, given(&[0])));
    }

    /// A member's run of an item is over once its result is here, whatever became of that, and
    /// not while it is on its way; of runs under two arrangements the later one says.
    #[test]
    fn a_run_is_over_once_its_step_is_heard_and_its_result_is_here() {
        let mut l = with(&[]);
        assert!(!l.over(0, "m"));
        l.ran(0, "m", 4, Some(0));
        assert!(!l.over(0, "m"));
        assert_eq!(l.made(0, made("m", "h"), 1), Outcome::Held);
        assert!(l.over(0, "m") && !l.over(0, "phone") && !l.over(1, "m"));
        assert_eq!(at(&mut l, 3), stale(0, 0));
        assert!(l.over(0, "m"));
        // Its next run, its step heard; and one whose result was taken for the first sent again.
        l.ran(0, "m", 4, Some(1));
        assert!(!l.over(0, "m"));
        assert_eq!(l.made(0, made("m", "h"), 2), Outcome::Again);
        assert!(l.over(0, "m"));
        // Its result was lost with the arrangement 4, and the item run again under 5.
        let mut l = with(&[]);
        l.ran(0, "m", 4, Some(0));
        l.ran(0, "m", 5, Some(0));
        assert!(!l.over(0, "m"));
        let made = Made {
            arrangement: 5,
            ..made("m", "h")
        };
        assert_eq!(l.made(0, made, 1), Outcome::Held);
        assert!(l.over(0, "m"));
    }

    /// A step whose word was not taken judges nothing: its result is not held, whichever comes
    /// first, and does not count as one made; another member's of the item is as it was.
    #[test]
    fn a_result_whose_step_was_not_taken_is_not_held() {
        let mut l = with(&[]);
        assert_eq!(l.ran(0, "phone", 4, None), Outcome::Waits);
        assert_eq!(l.made(0, made("phone", "p"), 1), Outcome::Unjudged);
        assert_eq!(l.made(0, made("phone", "q"), 1), Outcome::Waits);
        assert_eq!(l.ran(0, "phone", 4, None), Outcome::Unjudged);
        assert_eq!((l.untaken(), l.came.len()), (0, 0));
        assert_eq!(l.ran(0, "laptop", 4, Some(0)), Outcome::Waits);
        assert_eq!(l.made(0, made("laptop", "l"), 1), Outcome::Held);
        assert_eq!(l.ran(0, "phone", 4, None), Outcome::Waits);
        assert_eq!(l.made(0, made("phone", "r"), 1), Outcome::Twice);
        assert_eq!(at(&mut l, 0), given(&[0]));
    }

    /// The smallest loop with every edge of one: `r`, replicable, reads `x` and holds two weights;
    /// `l` takes 2 of its results a step, at most 2 versions old (edge 1), writes its state (edge
    /// 2), gives the versions of `r`'s first weight (edge 3) and has a result (edge 4).
    fn looped() -> Graph {
        let text = r#"{"format":"mag-graph","version":4,"job":{"name":"j","priority":1,"seed":7},
          "inputs":[{"name":"x","bytes":4,"keep":"owner"}],
          "parts":[
            {"name":"r","unit":{"name":"r","version":1},"mark":"replicable","step":"item",
             "memory_bytes":1,"tolerance":"f32",
             "weights":[{"hash":"a0","bytes":8,"keep":"owner"},
                        {"hash":"b0","bytes":8,"keep":"owner"}]},
            {"name":"l","unit":{"name":"l","version":1},"mark":"atomic","step":"item",
             "memory_bytes":1,"tolerance":"f32","weights":[]}],
          "chains":[],
          "edges":[
            {"from":"x","to":"r","dtype":"f32","bytes":4},
            {"from":"r","to":"l","dtype":"f32","bytes":4,"take":2,"stale":2},
            {"from":"l","dtype":"bytes","bytes":0},
            {"from":"l","dtype":"bytes","bytes":0,"version_of":{"part":"r","blob":0}},
            {"from":"l","dtype":"f32","bytes":4}]}"#;
        Graph::from_json(text).unwrap()
    }

    #[test]
    fn a_learners_tensor_to_no_part_is_told_by_its_dtype_and_whether_it_is_its_state() {
        let graph = looped();
        let shape = Shape::of(&graph).unwrap();
        assert_eq!(
            shape,
            Shape {
                source: 0,
                learner: 1,
                take: 1,
                version: Some(3),
                state: 2,
                result: Some(4)
            }
        );
        assert_eq!(shape.versioned(&graph), Some((0, 0)));
        assert_eq!(refused(&graph), None);
        assert_eq!(edge_of(&graph, ("l", None), Dtype::F32, false), Some(4));
        assert_eq!(edge_of(&graph, ("l", None), Dtype::Bytes, false), Some(3));
        assert_eq!(edge_of(&graph, ("l", None), Dtype::Bytes, true), Some(2));
        assert_eq!(
            edge_of(&graph, ("r", Some("l")), Dtype::F32, false),
            Some(1)
        );
        assert!(taken(&graph, "r", Some("l")) && !taken(&graph, "x", Some("r")));
        crate::work::order(&graph, None).unwrap();
        // One that gives no versions sends nothing but its state as opaque bytes.
        let mut graph = graph;
        graph.edges.remove(3);
        graph.edges[1].stale = None;
        graph.check().unwrap();
        for state in [false, true] {
            assert_eq!(edge_of(&graph, ("l", None), Dtype::Bytes, state), Some(2));
            assert_eq!(edge_of(&graph, ("l", None), Dtype::F32, state), Some(3));
        }
    }

    /// The part of index `of` of [`looped`], named `name`.
    fn part(of: usize, name: &str) -> Part {
        Part {
            name: name.into(),
            ..looped().parts[of].clone()
        }
    }

    /// The edge of index `of` of [`looped`], from `from` to `to`.
    fn edge(of: usize, from: &str, to: Option<&str>) -> Edge {
        Edge {
            from: from.into(),
            to: to.map(Into::into),
            ..looped().edges[of].clone()
        }
    }

    /// The edge on which `l` gives the versions of the blob `blob` of `part`.
    fn version_of(part: &str, blob: usize) -> Edge {
        Edge {
            version_of: Some(VersionOf {
                part: part.into(),
                blob,
            }),
            ..edge(3, "l", None)
        }
    }

    /// Adds a second learner, `l2`, that takes from `source`, with every edge of one but its
    /// versions'.
    fn second_learner(g: &mut Graph, source: &str) {
        g.parts.push(part(1, "l2"));
        g.edges.push(Edge {
            stale: None,
            ..edge(1, source, Some("l2"))
        });
        g.edges.extend([edge(2, "l2", None), edge(4, "l2", None)]);
    }

    /// What the check takes and no runner here runs is refused at the door, each with its reason:
    /// run, it would end no job, or drop a result, a version or a step without a word.
    #[test]
    fn a_loop_taken_by_the_check_and_not_built_is_refused_with_its_reason() {
        type Change = fn(&mut Graph);
        let cases: [(Change, &str); 11] = [
            // Two loops, and one source of two learners.
            (
                |g| {
                    g.parts.push(part(0, "r2"));
                    g.edges.push(edge(0, "x", Some("r2")));
                    second_learner(g, "r2");
                },
                "another edge has a `take` too, and one loop a job is what is built",
            ),
            (
                |g| second_learner(g, "r"),
                "another edge has a `take` too, and one loop a job is what is built",
            ),
            (
                |g| g.edges.push(edge(4, "r", None)),
                "an edge other than its `take` leaves the source `r`, which is not built",
            ),
            (
                |g| g.edges.push(edge(0, "x", Some("l"))),
                "an edge other than its `take` enters the learner `l`, which is not built",
            ),
            (
                |g| {
                    g.parts.push(part(1, "o"));
                    g.edges
                        .extend([edge(4, "l", Some("o")), edge(4, "o", None)]);
                },
                "the learner `l` sends to a part, which is not built",
            ),
            // The versions of both of `r`'s weights.
            (
                |g| g.edges.push(version_of("r", 1)),
                "the learner `l` gives versions of 2 weights, and of one is what is built",
            ),
            // A part beside the loop that one member runs through every item: an atomic one, a
            // `with` pair's, and a replicable one whose copies do not share the items.
            (
                |g| {
                    g.parts.push(part(1, "o"));
                    g.edges
                        .extend([edge(0, "x", Some("o")), edge(4, "o", None)]);
                },
                "the part `o` would run through every item beside the loop, which is not built",
            ),
            (
                |g| {
                    let forward = part(1, "f");
                    g.parts.push(Part {
                        unit: forward.unit.back(),
                        memory_bytes: 0,
                        with: Some("f".into()),
                        ..part(1, "f.back")
                    });
                    g.parts.push(forward);
                    g.edges.extend([
                        edge(0, "x", Some("f")),
                        edge(4, "f", None),
                        edge(2, "f.back", None),
                    ]);
                },
                "the part `f.back` would run through every item beside the loop, which is not \
                 built",
            ),
            (
                |g| {
                    g.parts.extend([part(1, "o"), part(0, "r2")]);
                    g.edges.extend([
                        edge(0, "x", Some("r2")),
                        edge(4, "r2", Some("o")),
                        edge(4, "o", None),
                    ]);
                },
                "the part `o` would run through every item beside the loop, which is not built",
            ),
            (
                |g| {
                    g.parts.extend([part(0, "r2"), part(1, "o")]);
                    g.edges.extend([
                        edge(0, "x", Some("r2")),
                        edge(4, "r2", Some("o")),
                        edge(4, "o", None),
                    ]);
                },
                "the part `r2` would run through every item beside the loop, which is not built",
            ),
            (
                |g| g.edges[4].dtype = Dtype::Bytes,
                "the learner `l`'s result is of opaque bytes, as its versions and its state are, \
                 and would not be told from them",
            ),
        ];
        for (change, why) in cases {
            let mut g = looped();
            change(&mut g);
            g.check().unwrap();
            assert_eq!(refused(&g).as_deref(), Some(why));
            assert_eq!(
                crate::work::order(&g, None),
                Err(format!("has a loop that is not run: {why}"))
            );
        }
        // Its copies share the items: run beside the loop by their own runners.
        let mut g = looped();
        g.parts.push(part(0, "r2"));
        g.edges
            .extend([edge(0, "x", Some("r2")), edge(4, "r2", None)]);
        g.check().unwrap();
        assert_eq!(refused(&g), None);
        // No loop at all.
        g.edges.retain(|e| e.take.is_none() && e.from != "l");
        g.parts.remove(1);
        assert_eq!((learner(&g), refused(&g)), (None, None));
    }

    /// The graphs one gets from [`looped`] by up to three changes, each an edge put in or taken out
    /// or its `stale`, with a third part `o` where an edge names it. One with a learner that the
    /// check takes is refused here, or is a loop as the runners and the coordinator read one: so
    /// none comes to them that they would run wrongly without a word, nor one that the learner's
    /// runner finds no [`Shape`] of.
    #[test]
    fn a_small_loop_is_refused_or_is_as_its_runners_read_it() {
        let taken = |from, to| Edge {
            stale: None,
            ..edge(1, from, Some(to))
        };
        let bytes = |from| Edge {
            dtype: Dtype::Bytes,
            ..edge(4, from, None)
        };
        // The loop's own edges, then those put in.
        let mut all = looped().edges;
        let own = all.len();
        all.extend([
            edge(0, "x", Some("l")),
            edge(0, "x", Some("o")),
            edge(4, "r", Some("o")),
            edge(4, "l", Some("o")),
            edge(4, "o", Some("l")),
            edge(4, "o", Some("r")),
            taken("r", "o"),
            taken("o", "l"),
            edge(4, "r", None),
            edge(4, "o", None),
            bytes("r"),
            bytes("l"),
            edge(2, "r", None),
            edge(2, "o", None),
            version_of("r", 1),
            version_of("o", 0),
        ]);
        let unstale = all.len();
        let (mut run, mut reasons) = (0, BTreeSet::new());
        let changes = (0..=unstale)
            .flat_map(|a| (a..=unstale).flat_map(move |b| (b..=unstale).map(move |c| [a, b, c])));
        for (changes, mark) in changes.flat_map(|c| [(c, Mark::Atomic), (c, Mark::Replicable)]) {
            let mut g = looped();
            g.edges = (0..all.len())
                .filter(|k| (*k < own) != changes.contains(k))
                .map(|k| all[k].clone())
                .collect();
            if changes.contains(&unstale) {
                (g.edges.iter_mut()).for_each(|e| e.stale = None);
            }
            if (g.edges.iter()).any(|e| e.from == "o" || e.to.as_deref() == Some("o")) {
                g.parts.push(Part {
                    mark,
                    ..part(0, "o")
                });
            }
            if learner(&g).is_none() || g.check().is_err() {
                continue;
            }
            if let Some(why) = refused(&g) {
                reasons.insert(why);
                continue;
            }
            // The door takes it, but where one part has two results, as in any job.
            if let Err(why) = crate::work::order(&g, None) {
                assert!(why.starts_with("two edges go from"), "{why}: {g:?}");
                continue;
            }
            run += 1;
            let shape = Shape::of(&g).unwrap();
            // The source's copies have a queue of its items, and the versions, if the learner gives
            // any, are of its weight.
            assert!(g.shares_items(shape.source), "{g:?}");
            let versions = g.edges.iter().any(|e| e.version_of.is_some());
            assert_eq!(
                shape.versioned(&g).map(|w| w.0),
                versions.then_some(shape.source),
                "{g:?}"
            );
            // Each tensor the learner sends is told from its others, and its state is let in, as a
            // version is, by its dtype alone (`Placed::may_receive`).
            let l = g.parts[shape.learner].name.as_str();
            for k in (0..g.edges.len()).filter(|&k| g.edges[k].from == l) {
                let e = &g.edges[k];
                let told = edge_of(&g, (l, e.to.as_deref()), e.dtype, g.is_state(k));
                assert_eq!((told, &e.to), (Some(k), &None), "{g:?}");
            }
            assert!(edge_of(&g, (l, None), Dtype::Bytes, false).is_some());
            // The coordinator counts one result of a part for each item (`result_parts`).
            let mut made: Vec<&str> = (0..g.edges.len())
                .filter(|&k| {
                    let e = &g.edges[k];
                    let result = e.to.is_none() && e.version_of.is_none() && !g.is_state(k);
                    result || e.take.is_some()
                })
                .map(|k| g.edges[k].from.as_str())
                .collect();
            made.sort_unstable();
            assert!(made.windows(2).all(|w| w[0] != w[1]), "{g:?}");
            // Every part but the learner is run by its copies' own runners.
            for p in (0..g.parts.len()).filter(|&p| p != shape.learner) {
                assert!(
                    g.parts[p].mark == Mark::Replicable && g.shares_items(p),
                    "{g:?}"
                );
            }
        }
        assert!(run > 0 && reasons.len() > 6, "{run} run, and {reasons:?}");
    }

    /// A learner [`Shape::of`] does not know, which the check refuses, is refused here too, so
    /// that its runner is never left without its shape: with no state edge, and the forward part
    /// of a `with` pair, as the check once took it.
    #[test]
    fn a_learner_with_no_shape_is_refused() {
        let mut bare = looped();
        bare.edges.remove(2);
        let mut pair = looped();
        pair.edges.remove(2);
        pair.parts.push(Part {
            unit: pair.parts[1].unit.back(),
            memory_bytes: 0,
            with: Some("l".into()),
            ..part(1, "l.back")
        });
        pair.edges.push(edge(2, "l.back", None));
        for g in [bare, pair] {
            g.check().unwrap_err();
            assert_eq!((learner(&g), Shape::of(&g)), (Some(1), None));
            assert_eq!(
                refused(&g).unwrap(),
                "the learner `l` has no state edge of its own, and is not run"
            );
        }
    }

    #[test]
    fn a_batch_s_blob_is_its_results_and_then_their_versions_and_no_other_length() {
        let blob = batch_blob(vec![1, 2, 3, 4], &[7, 256]);
        assert_eq!(blob.len(), 4 + 16);
        assert_eq!(blob[..6], [1, 2, 3, 4, 7, 0]);
        assert_eq!(blob[12..14], [0, 1]);
        let read = read_batch(blob.clone(), 2, 2).unwrap();
        assert_eq!(read, (vec![1, 2, 3, 4], vec![7, 256]));
        // Of the results alone, or of more or fewer than were given.
        for (blob, n) in [(&blob[..4], 2), (&blob[..], 1), (&blob[..], 3)] {
            let why = read_batch(blob.to_vec(), n, 2).unwrap_err();
            let is = format!("is {} bytes, and {n} results of 2 bytes", blob.len());
            assert!(why.starts_with(&is), "{why}");
        }
    }

    #[test]
    fn nothing_is_given_or_let_go_while_the_learner_has_not_pulled() {
        let mut l = with(&[(0, 0), (1, 3)]);
        let pull = l.pull.take();
        assert_eq!(at(&mut l, 3), Next::default());
        assert_eq!(l.untaken(), 2);
        // The same results, once it pulls.
        l.pull = pull;
        let next = Next {
            stale: vec![(0, 0)],
            given: vec![1],
        };
        assert_eq!(at(&mut l, 3), next);
    }

    #[test]
    fn the_last_batch_is_unheard_until_its_step_is() {
        let mut l = Loop::default();
        assert_eq!(l.unheard(), None);
        let batch = |items: &[u64]| Batch {
            items: items.to_vec(),
            hash: format!("{items:?}"),
        };
        l.batches.push(batch(&[3, 1]));
        assert_eq!(l.unheard(), Some(&batch(&[3, 1])));
        l.steps.insert(0);
        assert_eq!(l.unheard(), None);
        l.batches.push(batch(&[2]));
        assert_eq!(l.unheard(), Some(&batch(&[2])));
    }

    /// The blobs that go with the versions of `w` before `before` ([`Versions::forget_before`]).
    fn forgets(v: &Versions, w: &Weighed, before: u64) -> Vec<String> {
        let gone = v.forget_before(w, before);
        gone.iter().map(|hash| hash.to_string()).collect()
    }

    #[test]
    fn a_version_is_taken_once_held_and_those_before_are_forgotten() {
        let v = Versions::default();
        let w: Weighed = ("j".into(), "r".into(), 0);
        v.told(w.clone(), 1, "a1".into());
        v.told(w.clone(), 2, "a2".into());
        let then = Some(SystemTime::UNIX_EPOCH);
        assert_eq!(v.latest(&w, 0, |_| None), None);
        assert_eq!(
            v.latest(&w, 0, |h| then.filter(|_| h == "a1")),
            Some((1, "a1".into()))
        );
        assert_eq!(v.latest(&w, 0, |_| then), Some((2, "a2".into())));
        assert_eq!(v.latest(&w, 2, |_| then), None);
        assert_eq!(forgets(&v, &w, 2), ["a1"]);
    }

    /// Of two copies of one member the one is changing to version 1, its blob being read, when the
    /// other, under 3, forgets those before: that of 1 is not dropped, and is the next time, once
    /// the first copy has it no more.
    #[test]
    fn a_version_a_copy_is_changing_to_is_not_dropped_for_another_copy_s() {
        let v = Versions::default();
        let w: Weighed = ("j".into(), "r".into(), 0);
        for version in 1..=3 {
            v.told(w.clone(), version, format!("a{version}"));
        }
        let held = v.latest(&w, 0, |h| (h == "a1").then_some(SystemTime::UNIX_EPOCH));
        assert_eq!(held, Some((1, "a1".into())));
        assert_eq!(forgets(&v, &w, 3), ["a2"]);
        drop(held);
        assert_eq!(forgets(&v, &w, 3), ["a1"]);
    }

    /// Told the version 5, held or not, a learner that takes results two versions old takes one
    /// made under 3, and none under 2; one with no bound takes any, and so does one told of no
    /// version.
    #[test]
    fn a_result_may_be_taken_while_the_newest_version_told_is_within_the_bound() {
        let v = Versions::default();
        let w: Weighed = ("j".into(), "r".into(), 0);
        assert!(v.may_take(&w, 0, Some(0)));
        v.told(w.clone(), 4, "a4".into());
        v.told(w.clone(), 5, "a5".into());
        let taken = |version, stale| v.may_take(&w, version, stale);
        assert_eq!([2, 3, 5].map(|v| taken(v, Some(2))), [false, true, true]);
        assert!(taken(0, None));
    }

    /// The versions a member keeps are of the submission they were told for, however its job is
    /// arranged since: a version is told under the job's name alone, and one told already is not
    /// told over. A job may end and be submitted again between two words of what is placed.
    #[test]
    fn a_member_forgets_the_versions_of_a_job_submitted_again_under_its_name() {
        let placed = |jobs: &[(&str, u64, u64)]| {
            let work = |&(job, submission, arrangement): &(&str, u64, u64)| {
                let mut graph = graph(1, true);
                graph.job.name = job.into();
                mag_by::Work {
                    submission,
                    arrangement,
                    graph,
                    items: vec![],
                    pending: vec![],
                    service: false,
                    interactive: vec![],
                }
            };
            Placed {
                work: jobs.iter().map(work).collect(),
                ..Placed::default()
            }
        };
        let v = Versions::default();
        let of = |job: &str| (job.to_string(), "r".to_string(), 0);
        v.told(of("j"), 1, "a1".into());
        v.told(of("k"), 1, "b1".into());
        let held = |_: &str| Some(SystemTime::UNIX_EPOCH);
        let first = placed(&[("j", 0, 0), ("k", 3, 3)]);
        let second = placed(&[("j", 5, 5), ("k", 3, 6)]);
        v.placed(&first, &second);
        assert_eq!(v.latest(&of("j"), 0, held), None);
        assert_eq!(v.latest(&of("k"), 0, held), Some((1, "b1".into())));
        v.told(of("j"), 1, "c1".into());
        v.placed(&second, &placed(&[("j", 5, 7)]));
        assert_eq!(v.latest(&of("j"), 0, held), Some((1, "c1".into())));
        assert_eq!(v.latest(&of("k"), 0, held), None);
    }

    /// A step of the learner that changes nothing makes a version of the bytes of the one before.
    #[test]
    fn a_blob_that_a_version_kept_still_is_goes_with_no_version_before_it() {
        let v = Versions::default();
        let w: Weighed = ("j".into(), "r".into(), 0);
        for (version, hash) in [(1, "a1"), (2, "a2"), (3, "a2"), (4, "a4")] {
            v.told(w.clone(), version, hash.into());
        }
        assert_eq!(forgets(&v, &w, 3), ["a1"]);
        assert_eq!(forgets(&v, &w, 4), ["a2"]);
    }
}
