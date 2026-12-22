//! A loop of rollouts and a learner (graph version 4): copies of a replicable part make results
//! that an atomic part holding state takes K at a time ([`mag_by::Edge::take`]), and each step of
//! that part makes the next version of a weight the copies run under
//! ([`mag_by::Edge::version_of`]).
//!
//! - A copy of the source part sends each result on its `take` edge to the coordinator, which
//!   holds it and writes no line for it yet. The learner pulls (`mag_by::Control::Pull`) and is
//!   given (`mag_by::Control::Given`) K results at a time, its step's items, in the order they
//!   came; each taken result's line is written as it is given (`mag_by::Change::Result`), once.
//!   The K results' bytes, one after another in the order given, are one blob in the
//!   coordinator's store, which the learner's member is named a reader of, and which the `Given`
//!   names by its hash (`batch`): the member fetches it as it fetches an item (`Batch`), and a
//!   batch given before the last is fetched is told from it by its word alone.
//! - A result is too old to be taken when more versions were given since its step began than the
//!   edge's `stale` allows: it is not given, `mag_by::Change::Stale` is written, and its item is
//!   free again under its own number, so that its seed is the same.
//! - The coordinator gives a copy an item only while the results made and not yet taken and
//!   those out to copies are fewer than the learner's next step takes, and, while the learner's
//!   pull waits, one to each idle copy: a copy that ran on would make results only older by the
//!   time they are taken (the coordinator's `cap`).
//! - Each step of the learner sends the next version of the weight to the coordinator, which
//!   keeps it, writes `mag_by::Change::Weights`, names each member running a copy a reader of it,
//!   and tells it the version's hash (`mag_by::Control::Weights`). A copy runs under the version
//!   it holds until its member holds every byte of a later one, and takes the latest so at an
//!   item's boundary (`Versions`).
//!
//! The learner's step is its item: its steps are counted from 0, and the step's line says the
//! items it took (`mag_by::Change::Step`'s `took`). Its version `v` is the one its step `v`
//! began under, and its step makes the version `v + 1`; version 0 is the weight the job was
//! submitted with.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Mutex;
use std::time::{Duration, SystemTime};

use mag_by::{Dtype, Graph, Mark};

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
/// its state edge if `state`, and its edge of a weight's versions if not. A learner's result is
/// not of opaque bytes ([`refused`]).
pub(crate) fn edge_of(
    graph: &Graph,
    (from, to): (&str, Option<&str>),
    dtype: Dtype,
    state: bool,
) -> Option<usize> {
    let mut on = (0..graph.edges.len())
        .filter(|&k| graph.edges[k].from == from && graph.edges[k].to.as_deref() == to);
    let first = on.next()?;
    if to.is_some() || !learner_edge(graph, first) {
        return Some(first);
    }
    std::iter::once(first).chain(on).find(|&k| {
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
/// one weight, the source's; the learner's result, if it has one, is not of opaque bytes, which
/// its versions and its state are. Beside the loop a job has only parts whose copies share the
/// items, each run by its copies' own runners: the learner's member runs the learner in place of
/// the parts it would run through every item, which would never run.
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
    if versions != 1 {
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

/// A weight of a part, by its job, the part and the blob's index among its weights.
pub(crate) type Weighed = (String, String, usize);

/// A version told: its blob.
#[derive(Clone, Debug)]
struct Told {
    hash: String,
}

/// The versions of each weight a member was told ([`mag_by::Control::Weights`]), by the weight:
/// what its copies switch to. Shared by its runners.
#[derive(Debug, Default)]
pub(crate) struct Versions(Mutex<BTreeMap<Weighed, BTreeMap<u64, Told>>>);

impl Versions {
    /// The version `version` of `weight` is the blob `hash`.
    pub(crate) fn told(&self, weight: Weighed, version: u64, hash: String) {
        let mut all = self.0.lock().unwrap_or_else(|e| e.into_inner());
        all.entry(weight)
            .or_default()
            .entry(version)
            .or_insert(Told { hash });
    }

    /// The latest version of `weight` later than `after` whose every byte this member holds,
    /// and has for its [`VERSION_LAG`]; with its hash. `held` says when a blob's last byte was
    /// kept in its store, if it was.
    pub(crate) fn latest(
        &self,
        weight: &Weighed,
        after: u64,
        held: impl Fn(&str) -> Option<SystemTime>,
    ) -> Option<(u64, String)> {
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

    /// Forgets the versions of `weight` before `before`, and says their blobs, those no version
    /// kept is: what a member drops once its copies run under a version `stale` later.
    pub(crate) fn forget_before(&self, weight: &Weighed, before: u64) -> Vec<String> {
        let mut all = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let Some(versions) = all.get_mut(weight) else {
            return Vec::new();
        };
        let kept = versions.split_off(&before);
        let gone = std::mem::replace(versions, kept);
        let keep: BTreeSet<&str> = versions.values().map(|t| t.hash.as_str()).collect();
        (gone.into_values())
            .map(|t| t.hash)
            .filter(|h| !keep.contains(h.as_str()))
            .collect()
    }

    /// Forgets every version of a job not in `jobs`.
    pub(crate) fn keep_jobs(&self, jobs: &BTreeSet<&str>) {
        let mut all = self.0.lock().unwrap_or_else(|e| e.into_inner());
        all.retain(|(job, ..), _| jobs.contains(job.as_str()));
    }
}

/// A result the coordinator holds for the learner and has not given it yet.
#[derive(Clone, Debug)]
pub(crate) struct Held {
    pub hash: String,
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    pub member: String,
}

/// A batch given to the learner: its step's items, in order, and the blob their results are.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Batch {
    pub items: Vec<u64>,
    pub hash: String,
}

/// What the coordinator holds of a job's loop: the results held for the learner, the version of
/// each item's step, the batches given, the learner's pull, and the weight's versions.
#[derive(Clone, Debug, Default)]
pub(crate) struct Loop {
    /// The results held and not given, by item, and the items in the order they came.
    pub held: BTreeMap<u64, Held>,
    pub came: VecDeque<u64>,
    /// The version each item's latest step began under, as its member said it
    /// ([`mag_by::Control::Stepped`]): a result is given only once its step is heard.
    pub stepped: BTreeMap<u64, u64>,
    /// The batches given, by the learner's step.
    pub batches: Vec<Batch>,
    /// How many items the batches given hold.
    pub given: u64,
    /// The learner's pull, held until it can be given a batch: the channel it came on, its
    /// device, and its copy.
    pub pull: Option<(crate::queue::On, mag_by::DeviceId, u32)>,
    /// The weight's versions, by version, each its blob: 0 the one the job was submitted with.
    pub versions: Vec<String>,
    /// Each member given every byte of a version since it joined, with the version: written
    /// once ([`mag_by::Change::WeightsGiven`]).
    pub weights_given: BTreeSet<(String, u64)>,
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
    /// The version current: the latest given.
    pub(crate) fn current(&self) -> u64 {
        self.versions.len().saturating_sub(1) as u64
    }

    /// What it does with the results it holds now, for a learner that takes `take` a step and
    /// `stale` versions old at most, of `items` items in all: each held result whose step is
    /// heard is given unless it is too old, the oldest version first and of one version in the
    /// order they came, until `take` are, or all that will come; too old, it is let go, and
    /// said stale. A batch is given only to a pull held, and only once it is whole: `take`
    /// results, or every item left. The oldest first, as a result one version older is one
    /// version nearer its bound: of those left for the next step, none is older than one taken.
    pub(crate) fn next(&mut self, take: u64, stale: Option<u64>, items: u64) -> Next {
        let mut next = Next::default();
        if self.pull.is_none() {
            return next;
        }
        let current = self.current();
        let too_old = |v: u64| stale.is_some_and(|s| current.saturating_sub(v) > s);
        // The stale first: each let go, wherever it came.
        let mut keep = VecDeque::new();
        for item in std::mem::take(&mut self.came) {
            match self.stepped.get(&item) {
                Some(&v) if too_old(v) => {
                    self.held.remove(&item);
                    self.stepped.remove(&item);
                    next.stale.push((item, v));
                }
                _ => keep.push_back(item),
            }
        }
        self.came = keep;
        let left = items.saturating_sub(self.given);
        let want = take.min(left);
        let mut ready: Vec<(u64, usize, u64)> = (self.came.iter().enumerate())
            .filter_map(|(at, i)| Some((*self.stepped.get(i)?, at, *i)))
            .collect();
        ready.sort_unstable();
        let ready: Vec<u64> = ready.iter().take(want as usize).map(|r| r.2).collect();
        if want == 0 || (ready.len() as u64) < want {
            return next;
        }
        self.came.retain(|i| !ready.contains(i));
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
mod tests {
    use mag_by::{Edge, Part, VersionOf};

    use super::*;

    fn held() -> Held {
        Held {
            hash: "h".into(),
            dtype: Dtype::F32,
            shape: vec![1],
            member: "m".into(),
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
            l.held.insert(item, held());
            l.came.push_back(item);
            l.stepped.insert(item, version);
        }
        l
    }

    #[test]
    fn a_batch_is_given_whole_the_oldest_first_and_the_stale_let_go() {
        let mut l = with(&[(4, 0), (1, 0)]);
        // Two of three: not whole.
        assert_eq!(l.next(3, Some(2), 10), Next::default());
        l.held.insert(7, held());
        l.came.push_back(7);
        // Its step not heard yet: not given.
        assert_eq!(l.next(3, Some(2), 10), Next::default());
        l.stepped.insert(7, 0);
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
        let cases: [(Change, &str); 12] = [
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
            // No versions, as nothing it takes then grows old, and those of both of `r`'s weights.
            (
                |g| {
                    g.edges[1].stale = None;
                    g.edges.remove(3);
                },
                "the learner `l` gives versions of 0 weights, and of one is what is built",
            ),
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
            // The source's copies have a queue of its items, and the versions are of its weight.
            assert!(g.shares_items(shape.source), "{g:?}");
            assert_eq!(
                shape.versioned(&g).map(|w| w.0),
                Some(shape.source),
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
        assert_eq!(v.forget_before(&w, 2), vec!["a1".to_string()]);
    }
}
