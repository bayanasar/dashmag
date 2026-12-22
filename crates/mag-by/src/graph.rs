//! A job's graph: the parts to place, the inputs they read, the edges between them, and what the
//! job needs.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::{Place, Trust};

/// The graph file's `format`.
pub const GRAPH_FORMAT: &str = "mag-graph";

/// The graph file's `version` this crate writes. It reads every version from 1 to this one, an
/// earlier one to the same meaning. It is the file's own, apart from the wire form's and from the
/// crate's.
///
/// Version 2 states trust as a level: an input's and a blob's `keep`, and the level an edge's
/// `release` releases to, where version 1 had `local_only` and a `release` of true or false.
///
/// Version 3 only adds to version 2, so that every file of version 2 is one of version 3: a part
/// that runs a forward part's backward on its device and shares its state ([`Part::with`]), as a
/// training job's graph has (M-6.4). It closed with M-6's acceptance on 2026-12-20, with the
/// ledger's version 4 and the wire's version 3, which carry a graph.
///
/// Version 4 only adds to version 3, so that every file of version 3 is one of version 4: for a
/// loop (M-2), an edge from the copies of a replicable part into an atomic part that holds state,
/// one step of which takes the results of a stated number of items ([`Edge::take`]), with the
/// most versions old a result may be when it is taken ([`Edge::stale`]); an edge on which a part
/// that holds state gives the next version of a weight of the part whose results it takes
/// ([`Edge::version_of`]); the job's seed ([`Job::seed`]); and a part with no `with` that holds
/// state, which its state edge marks once a `take` edge enters it ([`Graph::holds_state`]). It is
/// open until M-2's acceptance, with the ledger's version 5 and the wire's version 4, which carry
/// a graph.
pub const GRAPH_VERSION: u64 = 4;

/// The least [`Edge::stale`] a graph may state: 2, so that a graph the check takes is one the loop
/// can place. A result's age when its learner takes it is the lag of the version its copy held,
/// its item's seconds and its wait in the queue, and the loop counts and places a copy only while
/// the first two are within the staleness less that wait, which it counts as `mag-mortar`'s
/// `QUEUE_PERIODS` version periods; what was measured of the wait is in that constant's doc. The
/// floor is the least staleness above it: one below the floor leaves an item no time at all, and
/// no copy would ever be placed; at the floor, a copy on a device whose items and fetches take
/// almost no time is, as `mag-mortar`'s tests hold.
pub const STALE_FLOOR: u32 = 2;

/// One submitted job.
///
/// Every name in a graph (inputs, parts and chains together) is unique, and edges and chains
/// refer to inputs and parts by name. [`Graph::check`] says whether a graph is well formed.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct Graph {
    /// The job's name, its weight and its need.
    pub job: Job,
    /// What the job reads from outside its parts.
    #[cfg_attr(feature = "graph", serde(default))]
    pub inputs: Vec<Input>,
    /// The pieces mag places. At least one.
    pub parts: Vec<Part>,
    /// Ordered runs of parts that may be divided between devices at any part boundary.
    #[cfg_attr(feature = "graph", serde(default))]
    pub chains: Vec<Chain>,
    /// What moves between inputs and parts, and out of the job.
    #[cfg_attr(feature = "graph", serde(default))]
    pub edges: Vec<Edge>,
    /// Free text: the author's reasons. mag never reads it.
    #[cfg_attr(
        feature = "graph",
        serde(
            default,
            deserialize_with = "present",
            skip_serializing_if = "Option::is_none"
        )
    )]
    pub note: Option<String>,
}

/// A job's name, how much it weighs against the other jobs in the pool, and what it needs.
///
/// Beyond its need a job wants to run as fast as it can: when jobs share the pool, an
/// arrangement is judged by the sum over jobs of priority times each job's rate.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct Job {
    pub name: String,
    /// The job's weight against other jobs. At least 1.
    pub priority: u32,
    #[cfg_attr(feature = "graph", serde(default))]
    pub need: Need,
    /// The job's seed (version 4): the one number its items' randomness is drawn from, so that a
    /// rollout can be made again from the ledger alone. It is the job's and not a part's or an
    /// item's, as its name, priority and need are: the coordinator, which does not read items,
    /// gives each item its own seed from it ([`item_seed`]), the same on every run of the item.
    /// Left out, the job states none.
    #[cfg_attr(
        feature = "graph",
        serde(
            default,
            deserialize_with = "present",
            skip_serializing_if = "Option::is_none"
        )
    )]
    pub seed: Option<u64>,
    /// Free text: the author's reasons. mag never reads it.
    #[cfg_attr(
        feature = "graph",
        serde(
            default,
            deserialize_with = "present",
            skip_serializing_if = "Option::is_none"
        )
    )]
    pub note: Option<String>,
}

/// What an arrangement must give a job. Each field is optional, and a job with neither only
/// wants to run as fast as its priority allows.
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct Need {
    /// The rate it must sustain, in its own steps per second (items, tokens or optimiser
    /// steps): a service's need. Finite and above 0.
    #[cfg_attr(
        feature = "graph",
        serde(
            default,
            deserialize_with = "present",
            skip_serializing_if = "Option::is_none"
        )
    )]
    pub rate_per_second: Option<f64>,
    /// Seconds from its submission by which it must finish. Finite and above 0.
    #[cfg_attr(
        feature = "graph",
        serde(
            default,
            deserialize_with = "present",
            skip_serializing_if = "Option::is_none"
        )
    )]
    pub deadline_seconds: Option<f64>,
}

/// Data a job reads from outside its parts. The graph file names an input and its level; which
/// data it is gets bound at submission, where the pool can check the data's own level against its
/// record of it. The level here is only as good as that binding.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct Input {
    pub name: String,
    pub bytes: u64,
    /// The least trust a member must have to hold it, or anything computed from it unless a part
    /// releases that. The graph file must say it, `outside` included: left out, it is refused, so
    /// that forgetting it never lets an input move.
    pub keep: Trust,
}

/// The smallest piece mag places: a unit with the weights it holds, the memory it needs, and
/// where it can stop.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct Part {
    pub name: String,
    /// The function the part runs, already built into each member's binary.
    pub unit: Unit,
    #[cfg_attr(feature = "graph", serde(default))]
    pub mark: Mark,
    /// Where the part can stop with its state written out, to move or to make way.
    pub step: Step,
    /// The memory it needs on its device, weights and working memory together. Above 0: memory
    /// decides where a part fits, and 0 would say it fits anywhere.
    pub memory_bytes: u64,
    /// The weights it holds, fetched once per member and kept.
    #[cfg_attr(feature = "graph", serde(default))]
    pub weights: Vec<Blob>,
    /// The numerics it accepts, which decide the devices it may run on.
    pub tolerance: Tolerance,
    /// A member or a backend it must run on.
    #[cfg_attr(
        feature = "graph",
        serde(
            default,
            deserialize_with = "present",
            skip_serializing_if = "Option::is_none"
        )
    )]
    pub pin: Option<Pin>,
    /// The forward part whose backward this part runs (version 3): it is placed on that part's
    /// device, with it, and shares its state there, the weights it updates included; the member
    /// builds one unit for both. Such a part is a training job's back half: its unit is the
    /// forward's [`Unit::back`], it holds no weights and needs no memory of its own (the forward
    /// part's `memory_bytes` is the pair's peak), both are [`Mark::Atomic`], and it is in no
    /// chain, since a cut never parts it from its forward. It has one edge to no part, its state
    /// edge, of `bytes` and 0 bytes: the pair's state, weights and optimiser's, goes to the
    /// coordinator on it once, after the job's last item, and no item's result does
    /// ([`Graph::is_state`]). [`Graph::check`] refuses it otherwise.
    #[cfg_attr(
        feature = "graph",
        serde(
            default,
            deserialize_with = "present",
            skip_serializing_if = "Option::is_none"
        )
    )]
    pub with: Option<String>,
    /// Free text: the author's reasons. mag never reads it.
    #[cfg_attr(
        feature = "graph",
        serde(
            default,
            deserialize_with = "present",
            skip_serializing_if = "Option::is_none"
        )
    )]
    pub note: Option<String>,
}

/// A named, versioned function.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct Unit {
    pub name: String,
    pub version: u32,
}

impl Unit {
    /// The unit that runs this one's backward and its update, for a part with a `with`
    /// ([`Part::with`]): its name with `.back` added, of the same version. An offer states its
    /// cost as any unit's, so that a back step is priced and measured apart from the forward's.
    pub fn back(&self) -> Unit {
        Unit {
            name: alloc::format!("{}.back", self.name),
            version: self.version,
        }
    }
}

/// Data named by its content's hash, such as weights a part holds.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct Blob {
    pub hash: String,
    pub bytes: u64,
    /// The least trust a member must have to hold it, as for weights trained in an earlier job on
    /// data kept at that level. The part that holds it is kept at least as far, and so is what
    /// that part computes unless it releases it. The graph file must say it: left out, it is
    /// refused, as an input's level is.
    pub keep: Trust,
}

/// How a part may be spread over devices.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(rename_all = "snake_case"))]
pub enum Mark {
    /// One copy, on one device.
    #[default]
    Atomic,
    /// As many copies as there are devices to hold them, each pulling items from one queue.
    ///
    /// Only a part whose copies share the job's items is placed so ([`Graph::shares_items`]):
    /// every edge into it from an input, every edge out of it a result or one with a `take`
    /// ([`Edge::take`]). A part marked replicable that cannot share is placed as an atomic part
    /// and counts as a group, exactly as if it were marked atomic, so a graph with several such
    /// parts reaches the bound on candidates sooner (`mag-mortar`'s `EXHAUSTIVE`). The mark
    /// changes what the graph tells its reader, not the plan.
    Replicable,
}

/// The point where a part can stop with its state written out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(rename_all = "snake_case"))]
pub enum Step {
    /// After each item, as a map stops.
    Item,
    /// After each token, as a decoder stops.
    Token,
    /// After each optimiser step, as a learner stops.
    OptimiserStep,
    /// After each round of a loop.
    Round,
}

/// The numerics a part accepts. A device takes the part only if its measured bounds for the
/// part's operations meet it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(rename_all = "snake_case"))]
pub enum Tolerance {
    /// The reference's bits.
    Exact,
    F32,
    Bf16,
    Int8,
}

/// Where a part must run.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(rename_all = "snake_case"))]
pub enum Pin {
    /// On this member.
    Member(String),
    /// On a device of this backend, so that results stay comparable.
    Backend(Backend),
}

/// A backend a device runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(rename_all = "snake_case"))]
pub enum Backend {
    Cuda,
    Rocm,
    Mlx,
    /// The CPU.
    Flex,
}

/// What an edge carries: a tensor's element type, or opaque bytes (an encoded image, a record).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(rename_all = "snake_case"))]
pub enum Dtype {
    F64,
    F32,
    Bf16,
    F16,
    I64,
    I32,
    I8,
    U8,
    Bool,
    Bytes,
}

/// An ordered run of parts, such as a model's blocks, that may sit on one device or be divided
/// between devices at any boundary between two of them.
///
/// Each part's output feeds the next, so an edge joins each part to the next. Dividing a model
/// between devices is placing a chain's parts on more than one; only the edge at a division
/// crosses between them.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct Chain {
    pub name: String,
    /// The parts in order. At least 2, none replicable, none in another chain.
    pub parts: Vec<String>,
}

/// Data that moves from an input or a part to a part, or out of the job.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct Edge {
    /// An input or a part.
    pub from: String,
    /// A part, or `None` for a result of the job.
    #[cfg_attr(
        feature = "graph",
        serde(
            default,
            deserialize_with = "present",
            skip_serializing_if = "Option::is_none"
        )
    )]
    pub to: Option<String>,
    /// What the data is: a tensor's element type, or opaque bytes.
    pub dtype: Dtype,
    /// Its size. 0 is taken: an edge may carry nothing but the order between two parts.
    pub bytes: u64,
    /// The level the producing part releases this output to, if it releases it: the output is
    /// then kept at that level where what the part read is kept higher. A release never keeps
    /// data higher than it is. Only a part releases; an input is never released, and nor are a
    /// weight's versions ([`Edge::version_of`]).
    #[cfg_attr(
        feature = "graph",
        serde(
            default,
            deserialize_with = "present",
            skip_serializing_if = "Option::is_none"
        )
    )]
    pub release: Option<Trust>,
    /// How many items' results one step of the edge's part takes (version 4): K, at least 1. Such
    /// an edge goes from a replicable part whose copies share the job's items
    /// ([`Graph::shares_items`]): every edge into that part is from an input, and every edge out of
    /// it has a `take` or is a result. It goes into an atomic part that holds state of its own
    /// ([`Graph::holds_state`]), such as a learner that takes K rollouts a step, and a part has at
    /// most one edge with a `take` into it. It enters no part of a `with` pair ([`Part::with`]): a
    /// pair steps once an item, forward and back, and its edges carry one item's values, so that a
    /// step of it over K items has no meaning. The copies' results go to the coordinator, which
    /// gives them to the part K at a time.
    #[cfg_attr(
        feature = "graph",
        serde(
            default,
            deserialize_with = "present",
            skip_serializing_if = "Option::is_none"
        )
    )]
    pub take: Option<u32>,
    /// The most versions old a result on this edge may be when its part takes it (version 4): the
    /// versions given between the one the result's step began under and the one current when it
    /// would be taken. A result older than that is not taken, and its item runs again. Only on an
    /// edge with a `take` whose source part a [`Edge::version_of`] edge gives versions of, and at
    /// least [`STALE_FLOOR`].
    #[cfg_attr(
        feature = "graph",
        serde(
            default,
            deserialize_with = "present",
            skip_serializing_if = "Option::is_none"
        )
    )]
    pub stale: Option<u32>,
    /// The blob of a part's weights whose next version this edge's bytes are (version 4). Such an
    /// edge goes to no part, of `bytes` and 0 bytes as a state edge is, from a part that holds
    /// state ([`Graph::holds_state`]), and names a part with a `take` edge into its source: each
    /// step of the source writes the next version of that part's blob, which goes to the
    /// coordinator and from it to each member running a copy of the part. It is no item's result.
    /// It has no `release`: the versions are kept at the level of the part that makes them, and so
    /// is the part that holds them ([`Graph::keeps`]). What a learner releases is its result.
    #[cfg_attr(
        feature = "graph",
        serde(
            default,
            deserialize_with = "present",
            skip_serializing_if = "Option::is_none"
        )
    )]
    pub version_of: Option<VersionOf>,
    /// Free text: the author's reasons. mag never reads it.
    #[cfg_attr(
        feature = "graph",
        serde(
            default,
            deserialize_with = "present",
            skip_serializing_if = "Option::is_none"
        )
    )]
    pub note: Option<String>,
}

/// What an edge's bytes become the next version of ([`Edge::version_of`]): the blob of index
/// `blob`, counted from 0, in the `weights` of the part `part`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct VersionOf {
    pub part: String,
    pub blob: usize,
}

/// The seed of the item of index `item` of a job whose seed is `seed` ([`Job::seed`]): the
/// output, numbered `item` from 0, of SplitMix64 begun at `seed`. That is the mix of
/// `seed + (item + 1) × 0x9E3779B97F4A7C15`, wrapping, so that any item's seed is had without the
/// ones before it, and the same item has the same seed on every run.
pub fn item_seed(seed: u64, item: u64) -> u64 {
    let mut z = seed.wrapping_add(item.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Why a graph is refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// The job, an input, a part, a chain, a unit or a blob's hash has an empty name.
    EmptyName { what: &'static str },
    /// The job is named as a channel for no job is opened: [`crate::PROBE`], the probe channel's.
    ReservedName { name: String },
    /// Two inputs, parts or chains share a name.
    DuplicateName { name: String },
    /// The graph has no part.
    NoParts,
    /// A part needs no memory.
    ZeroMemory { part: String },
    /// The job's priority is 0.
    ZeroPriority,
    /// A need is not finite or not above 0.
    BadNeed { field: &'static str },
    /// An edge leaves a name that is no input or part.
    UnknownSource { edge: usize, name: String },
    /// An edge enters a name that is no part.
    UnknownTarget { edge: usize, name: String },
    /// An edge enters an input.
    EdgeIntoInput { edge: usize, name: String },
    /// An edge leaving an input is released: only a part releases what it computes.
    ReleaseFromInput { edge: usize, name: String },
    /// A chain has fewer than 2 parts.
    ShortChain { chain: String },
    /// A chain names a part the graph does not have.
    UnknownChainPart { chain: String, part: String },
    /// A chain names a replicable part.
    ReplicableInChain { chain: String, part: String },
    /// A replicable part has no edge into it, so its copies have no items to pull.
    ReplicableWithoutSource { part: String },
    /// A part appears more than once across the chains.
    RepeatedChainPart { part: String },
    /// No edge joins two consecutive parts of a chain.
    ChainGap {
        chain: String,
        from: String,
        to: String,
    },
    /// A part with a `with` ([`Part::with`]) is not as such a part must be, or a part without
    /// one has a back part's unit.
    BadWith { part: String, why: WithFault },
    /// An edge's `take` or `stale` ([`Edge::take`], [`Edge::stale`]) is not as it must be.
    BadTake { edge: usize, why: TakeFault },
    /// An edge's `version_of` ([`Edge::version_of`]) is not as it must be.
    BadVersionOf { edge: usize, why: VersionOfFault },
}

/// Why an edge's `take` or `stale` is refused ([`Refusal::BadTake`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TakeFault {
    /// Its `take` is 0: a step takes at least one item's result.
    Zero,
    /// It leaves `name`, which is an input or a part that is not replicable.
    NotReplicable { name: String },
    /// It leaves `name`, a replicable part whose copies do not share the job's items
    /// ([`Graph::shares_items`]): it runs on one device through every item, as an atomic part does.
    NotShared { name: String },
    /// It goes to no part.
    ToNoPart,
    /// It enters `name`, a part of a `with` pair ([`Part::with`]), whose step is an item's.
    InPair { name: String },
    /// It enters `name`, which is not an atomic part that holds state of its own
    /// ([`Graph::holds_state`]).
    NoState { name: String },
    /// Another edge with a `take` enters `name` too.
    Twice { name: String },
    /// It has a `stale` and no `take`.
    StaleWithoutTake,
    /// Its `stale` is below [`STALE_FLOOR`].
    StaleFloor { stale: u32 },
    /// It has a `stale`, but no `version_of` edge gives versions of its source part `name`, so
    /// nothing it carries can grow old.
    StaleUnversioned { name: String },
}

impl fmt::Display for TakeFault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TakeFault::Zero => write!(f, "its `take` is 0; a step takes at least 1 item's result"),
            TakeFault::NotReplicable { name } => write!(
                f,
                "it has a `take` and leaves `{name}`, which is not a replicable part"
            ),
            TakeFault::NotShared { name } => write!(
                f,
                "it has a `take` and leaves `{name}`, whose copies do not share the job's items: \
                 an edge enters it from a part, or one with no `take` leaves it for one"
            ),
            TakeFault::ToNoPart => write!(f, "it has a `take` and goes to no part"),
            TakeFault::InPair { name } => write!(
                f,
                "it has a `take` and enters `{name}`, a part of a `with` pair, which steps once an \
                 item"
            ),
            TakeFault::NoState { name } => write!(
                f,
                "it has a `take` and enters `{name}`, which is not an atomic part that holds state: \
                 one with one state edge, to no part, of `bytes` and 0 bytes"
            ),
            TakeFault::Twice { name } => write!(
                f,
                "another edge with a `take` enters `{name}` too; a part takes from one edge"
            ),
            TakeFault::StaleWithoutTake => write!(f, "it has a `stale` and no `take`"),
            TakeFault::StaleFloor { stale } => write!(
                f,
                "its `stale` is {stale}; it must be at least {STALE_FLOOR}, as below it a result's \
                 wait in its learner's queue leaves no copy time to run its item"
            ),
            TakeFault::StaleUnversioned { name } => write!(
                f,
                "it has a `stale`, but no edge gives versions of `{name}`'s weights, so nothing \
                 it carries grows old"
            ),
        }
    }
}

/// Why an edge's `version_of` is refused ([`Refusal::BadVersionOf`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VersionOfFault {
    /// It enters a part: a version goes to the coordinator, on an edge to no part.
    ToPart,
    /// It is not of `bytes` and 0 bytes, a state edge's form: a version is the unit's size.
    Form,
    /// It has a `release`, to whatever level: a version goes to every member running a copy of
    /// the part, at the level of what made it.
    Released,
    /// It leaves `name`, which is an input or a part that holds no state
    /// ([`Graph::holds_state`]).
    NoState { name: String },
    /// It names `name`, which is no part.
    Unknown { name: String },
    /// It names the blob of index `blob` of a part with `count` blobs in its weights.
    Blob { blob: usize, count: usize },
    /// The part it names, `name`, has no edge with a `take` into the edge's source: a version
    /// goes to the part whose results its source takes.
    NoTake { name: String },
    /// Another edge gives versions of the same blob.
    Twice,
}

impl fmt::Display for VersionOfFault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VersionOfFault::ToPart => write!(
                f,
                "it has a `version_of` and enters a part; a version goes to no part"
            ),
            VersionOfFault::Form => write!(
                f,
                "it has a `version_of` and is not of `bytes` and 0 bytes; a version is the unit's \
                 size"
            ),
            VersionOfFault::Released => write!(
                f,
                "it has a `version_of` and a `release`; a version goes to every member running a \
                 copy, at the level of what made it, and what a learner releases is its result"
            ),
            VersionOfFault::NoState { name } => write!(
                f,
                "it has a `version_of` and leaves `{name}`, which is not a part that holds state"
            ),
            VersionOfFault::Unknown { name } => {
                write!(f, "its `version_of` names `{name}`, which is no part")
            }
            VersionOfFault::Blob { blob, count } => write!(
                f,
                "its `version_of` names blob {blob}, and the part has {count} in its weights"
            ),
            VersionOfFault::NoTake { name } => write!(
                f,
                "its `version_of` names `{name}`, which has no edge with a `take` into the \
                 edge's source"
            ),
            VersionOfFault::Twice => {
                write!(f, "another edge gives versions of the same blob")
            }
        }
    }
}

/// Why a part with a `with`, or one with a back part's unit, is refused ([`Refusal::BadWith`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WithFault {
    /// It names no part of the graph.
    Unknown { name: String },
    /// It names itself, or a part that has a `with` too.
    NamesBack { name: String },
    /// Another part names the same forward part.
    NamedTwice { name: String },
    /// Its unit is not the forward part's [`Unit::back`].
    Unit,
    /// It holds weights: a back part updates its forward part's.
    Weights,
    /// It needs memory: the forward part's is the pair's peak.
    Memory,
    /// It, or the part it names, is not atomic.
    Mark,
    /// It is in a chain.
    InChain,
    /// It names no forward part, and its unit's name ends in `.back`: such a unit is a back
    /// part's only, so that an offer's cost for it is read one way.
    NoWith,
    /// It has not one edge to no part, of `bytes` and no stated size: its state edge, which
    /// carries the state of the pair to the coordinator at the job's end, its size the unit's
    /// ([`Graph::is_state`]).
    State,
    /// It is pinned, or its tolerance is not the forward part's: it goes where its forward part
    /// goes.
    Placement,
}

impl fmt::Display for WithFault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WithFault::Unknown { name } => write!(f, "it names `{name}`, which is no part"),
            WithFault::NamesBack { name } => {
                write!(f, "it names `{name}`, which is a back part itself")
            }
            WithFault::NamedTwice { name } => {
                write!(
                    f,
                    "another part names `{name}` too; a forward part has one back"
                )
            }
            WithFault::Unit => write!(f, "its unit is not its forward part's back"),
            WithFault::Weights => write!(f, "it holds weights; it updates its forward part's"),
            WithFault::Memory => write!(
                f,
                "it needs memory; its forward part's memory is the pair's peak, and its own is 0"
            ),
            WithFault::Mark => write!(f, "it or its forward part is not atomic"),
            WithFault::InChain => write!(f, "it is in a chain; it goes with its forward part"),
            WithFault::State => write!(
                f,
                "it has not one edge to no part of `bytes` and 0 bytes, its state edge; its state \
                 is the unit's size"
            ),
            WithFault::NoWith => write!(
                f,
                "its unit's name ends in `.back` and it names no forward part; such a unit is a \
                 back part's only"
            ),
            WithFault::Placement => write!(
                f,
                "it is pinned, or its tolerance is not its forward part's; it goes with its \
                 forward part"
            ),
        }
    }
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Refusal::EmptyName { what } => write!(f, "a {what} has an empty name"),
            Refusal::ReservedName { name } => write!(
                f,
                "the job is named `{name}`, the name a probe channel is opened for, which no job \
                 may have"
            ),
            Refusal::DuplicateName { name } => {
                write!(f, "the name `{name}` is used more than once")
            }
            Refusal::NoParts => write!(f, "the graph has no part"),
            Refusal::ZeroMemory { part } => {
                write!(
                    f,
                    "the part `{part}` needs 0 bytes of memory; it needs some"
                )
            }
            Refusal::ZeroPriority => write!(f, "the job's priority is 0; it must be at least 1"),
            Refusal::BadNeed { field } => {
                write!(f, "the need's `{field}` must be finite and above 0")
            }
            Refusal::UnknownSource { edge, name } => {
                write!(f, "edge {edge} leaves `{name}`, which is no input or part")
            }
            Refusal::UnknownTarget { edge, name } => {
                write!(f, "edge {edge} enters `{name}`, which is no part")
            }
            Refusal::EdgeIntoInput { edge, name } => {
                write!(f, "edge {edge} enters `{name}`, which is an input")
            }
            Refusal::ReleaseFromInput { edge, name } => write!(
                f,
                "edge {edge} leaves the input `{name}` and is released; only a part releases \
                 what it computes"
            ),
            Refusal::ShortChain { chain } => {
                write!(f, "the chain `{chain}` has fewer than 2 parts")
            }
            Refusal::UnknownChainPart { chain, part } => {
                write!(f, "the chain `{chain}` names `{part}`, which is no part")
            }
            Refusal::ReplicableInChain { chain, part } => {
                write!(f, "the chain `{chain}` names `{part}`, which is replicable")
            }
            Refusal::ReplicableWithoutSource { part } => write!(
                f,
                "the part `{part}` is replicable, but no edge brings it items"
            ),
            Refusal::RepeatedChainPart { part } => {
                write!(f, "the part `{part}` appears more than once in the chains")
            }
            Refusal::ChainGap { chain, from, to } => write!(
                f,
                "in the chain `{chain}`, no edge goes from `{from}` to the next part, `{to}`"
            ),
            Refusal::BadWith { part, why } => write!(f, "the part `{part}`: {why}"),
            Refusal::BadTake { edge, why } => write!(f, "edge {edge}: {why}"),
            Refusal::BadVersionOf { edge, why } => write!(f, "edge {edge}: {why}"),
        }
    }
}

impl core::error::Error for Refusal {}

/// An option in the graph file is present with a value, or left out: an explicit `null` is
/// refused, so that a value that cannot be written (a need that is not finite, written as
/// `null`) is not read back as no value at all.
#[cfg(feature = "graph")]
pub(crate) fn present<'de, D, T>(d: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::Deserialize<'de>,
{
    T::deserialize(d).map(Some)
}

/// Whether an edge has a state edge's form: `bytes`, and 0 bytes, its size the unit's.
fn is_state_form(e: &Edge) -> bool {
    e.dtype == Dtype::Bytes && e.bytes == 0
}

/// What a name in a graph refers to.
#[derive(Clone, Copy)]
enum Named {
    Input,
    Part(usize),
    Chain,
}

impl Graph {
    /// Whether the copies of the part of index `part`, placed at `place`, share the job's items:
    /// it is placed as copies, every edge into it is from an input of the job, and every edge out
    /// of it is a result or has a `take` ([`Edge::take`]). Each copy then runs its share of the
    /// items, and the part runs at the sum of its copies' rates. A part placed as copies with
    /// another edge from or to another part runs on its first copy alone, through every item, as
    /// one placed on a device does; its other copies hold its memory. The members run the parts so
    /// (`mag-mar`), and the loop rates them so (`mag-mortar`). Since loop 9 the loop places no such
    /// part as copies, but a ledger written before may hold one.
    pub fn shares(&self, part: usize, place: &Place) -> bool {
        matches!(place, Place::Copies(_)) && self.shares_items(part)
    }

    /// Whether copies of the part of index `part` would share the job's items, from the graph
    /// alone, before it has a place: every edge into it is from an input of the job, and every
    /// edge out of it is a result or has a `take` ([`Edge::take`]), whose results the coordinator
    /// holds and gives to the part it enters. [`Graph::shares`] is this and a place of copies.
    ///
    /// It is read from the edges, not from the file's version: no graph before version 4 has a
    /// `take`, so an older graph means what it meant.
    pub fn shares_items(&self, part: usize) -> bool {
        let Some(name) = self.parts.get(part).map(|p| p.name.as_str()) else {
            return false;
        };
        let is_input = |from: &str| self.inputs.iter().any(|i| i.name == from);
        self.edges.iter().all(|e| {
            (e.to.as_deref() != Some(name) || is_input(&e.from))
                && (e.from != name || e.to.is_none() || e.take.is_some())
        })
    }

    /// Whether the graph is well formed: names unique and not empty, at least one part, each part
    /// but a back part needing some memory, a priority of at least 1, a need that is finite and
    /// above 0, edges that leave an input or a part and enter a part (or leave the job), no input
    /// released, every replicable part fed by an edge, and chains of at least 2 parts that exist,
    /// are not replicable, appear in one chain only and are joined by edges in order, each back
    /// part as [`Part::with`] says, and each edge's `take`, `stale` and `version_of` as
    /// [`Edge::take`], [`Edge::stale`] and [`Edge::version_of`] say. The first problem found is
    /// returned.
    ///
    /// Edges that make a cycle are taken: the check looks for none, and what runs a job may refuse
    /// them, as `mag-mar` does a job whose items it is handed. A loop of rollouts and a learner is
    /// no cycle: the learner's next version goes to no part ([`Edge::version_of`]).
    pub fn check(&self) -> Result<(), Refusal> {
        let names = self.names()?;
        if self.parts.is_empty() {
            return Err(Refusal::NoParts);
        }
        if self.job.priority == 0 {
            return Err(Refusal::ZeroPriority);
        }
        if let Some(p) = (self.parts.iter()).find(|p| p.memory_bytes == 0 && p.with.is_none()) {
            return Err(Refusal::ZeroMemory {
                part: p.name.clone(),
            });
        }
        for (field, value) in [
            ("rate_per_second", self.job.need.rate_per_second),
            ("deadline_seconds", self.job.need.deadline_seconds),
        ] {
            if let Some(v) = value
                && !(v.is_finite() && v > 0.0)
            {
                return Err(Refusal::BadNeed { field });
            }
        }
        for (i, edge) in self.edges.iter().enumerate() {
            match names.get(edge.from.as_str()) {
                Some(Named::Input) if edge.release.is_some() => {
                    return Err(Refusal::ReleaseFromInput {
                        edge: i,
                        name: edge.from.clone(),
                    });
                }
                Some(Named::Input | Named::Part(_)) => {}
                Some(Named::Chain) | None => {
                    return Err(Refusal::UnknownSource {
                        edge: i,
                        name: edge.from.clone(),
                    });
                }
            }
            if let Some(to) = &edge.to {
                match names.get(to.as_str()) {
                    Some(Named::Part(_)) => {}
                    Some(Named::Input) => {
                        return Err(Refusal::EdgeIntoInput {
                            edge: i,
                            name: to.clone(),
                        });
                    }
                    Some(Named::Chain) | None => {
                        return Err(Refusal::UnknownTarget {
                            edge: i,
                            name: to.clone(),
                        });
                    }
                }
            }
        }
        for part in self.parts.iter().filter(|p| p.mark == Mark::Replicable) {
            if !self
                .edges
                .iter()
                .any(|e| e.to.as_deref() == Some(part.name.as_str()))
            {
                return Err(Refusal::ReplicableWithoutSource {
                    part: part.name.clone(),
                });
            }
        }
        self.check_chains(&names)?;
        self.check_withs(&names)?;
        self.check_takes(&names)?;
        self.check_versions(&names)?;
        self.check_sources(&names)
    }

    /// Refuses an edge's `take` or `stale` that is not as [`Edge::take`] and [`Edge::stale`] say.
    fn check_takes(&self, names: &BTreeMap<&str, Named>) -> Result<(), Refusal> {
        let mut entered = BTreeMap::new();
        for (i, edge) in self.edges.iter().enumerate() {
            let bad = |why| Refusal::BadTake { edge: i, why };
            if let Some(take) = edge.take {
                if take == 0 {
                    return Err(bad(TakeFault::Zero));
                }
                match names.get(edge.from.as_str()) {
                    Some(&Named::Part(p)) if self.parts[p].mark == Mark::Replicable => {}
                    _ => {
                        return Err(bad(TakeFault::NotReplicable {
                            name: edge.from.clone(),
                        }));
                    }
                }
                let Some(to) = &edge.to else {
                    return Err(bad(TakeFault::ToNoPart));
                };
                match names.get(to.as_str()) {
                    Some(&Named::Part(t)) if self.own_state(t) => {}
                    Some(&Named::Part(t)) if self.in_pair(t) => {
                        return Err(bad(TakeFault::InPair { name: to.clone() }));
                    }
                    _ => return Err(bad(TakeFault::NoState { name: to.clone() })),
                }
                if entered.insert(to.as_str(), ()).is_some() {
                    return Err(bad(TakeFault::Twice { name: to.clone() }));
                }
            }
            if let Some(stale) = edge.stale {
                if edge.take.is_none() {
                    return Err(bad(TakeFault::StaleWithoutTake));
                }
                if stale < STALE_FLOOR {
                    return Err(bad(TakeFault::StaleFloor { stale }));
                }
                let versioned = (self.edges.iter())
                    .any(|e| e.version_of.as_ref().is_some_and(|v| v.part == edge.from));
                if !versioned {
                    return Err(bad(TakeFault::StaleUnversioned {
                        name: edge.from.clone(),
                    }));
                }
            }
        }
        Ok(())
    }

    /// Refuses an edge's `version_of` that is not as [`Edge::version_of`] says.
    fn check_versions(&self, names: &BTreeMap<&str, Named>) -> Result<(), Refusal> {
        let mut given = BTreeMap::new();
        for (i, edge) in self.edges.iter().enumerate() {
            let Some(of) = &edge.version_of else {
                continue;
            };
            let bad = |why| Refusal::BadVersionOf { edge: i, why };
            if edge.to.is_some() {
                return Err(bad(VersionOfFault::ToPart));
            }
            if edge.dtype != Dtype::Bytes || edge.bytes != 0 {
                return Err(bad(VersionOfFault::Form));
            }
            if edge.release.is_some() {
                return Err(bad(VersionOfFault::Released));
            }
            match names.get(edge.from.as_str()) {
                Some(&Named::Part(s)) if self.holds_state(s) => {}
                _ => {
                    return Err(bad(VersionOfFault::NoState {
                        name: edge.from.clone(),
                    }));
                }
            }
            let Some(&Named::Part(p)) = names.get(of.part.as_str()) else {
                return Err(bad(VersionOfFault::Unknown {
                    name: of.part.clone(),
                }));
            };
            let count = self.parts[p].weights.len();
            if of.blob >= count {
                return Err(bad(VersionOfFault::Blob {
                    blob: of.blob,
                    count,
                }));
            }
            let takes = (self.edges.iter()).any(|e| {
                e.take.is_some() && e.from == of.part && e.to.as_deref() == Some(edge.from.as_str())
            });
            if !takes {
                return Err(bad(VersionOfFault::NoTake {
                    name: of.part.clone(),
                }));
            }
            if given.insert((of.part.as_str(), of.blob), ()).is_some() {
                return Err(bad(VersionOfFault::Twice));
            }
        }
        Ok(())
    }

    /// Refuses an edge's `take` from a part whose copies do not share the job's items, as
    /// [`Edge::take`] says. The last of the checks: an edge that is wrong in itself, as one with a
    /// `version_of` that enters the part it is of, is refused as that, and not as what it makes of
    /// the part's copies.
    fn check_sources(&self, names: &BTreeMap<&str, Named>) -> Result<(), Refusal> {
        for (i, edge) in self.edges.iter().enumerate() {
            if edge.take.is_some()
                && let Some(&Named::Part(source)) = names.get(edge.from.as_str())
                && !self.shares_items(source)
            {
                return Err(Refusal::BadTake {
                    edge: i,
                    why: TakeFault::NotShared {
                        name: edge.from.clone(),
                    },
                });
            }
        }
        Ok(())
    }

    /// Refuses a part with a `with` that is not as [`Part::with`] says.
    fn check_withs(&self, names: &BTreeMap<&str, Named>) -> Result<(), Refusal> {
        let mut named = BTreeMap::new();
        for back in &self.parts {
            let bad = |why| Refusal::BadWith {
                part: back.name.clone(),
                why,
            };
            let Some(name) = &back.with else {
                if back.unit.name.ends_with(".back") {
                    return Err(bad(WithFault::NoWith));
                }
                continue;
            };
            let Some(&Named::Part(i)) = names.get(name.as_str()) else {
                return Err(bad(WithFault::Unknown { name: name.clone() }));
            };
            let forward = &self.parts[i];
            if forward.with.is_some() || forward.name == back.name {
                return Err(bad(WithFault::NamesBack { name: name.clone() }));
            }
            if named.insert(name.as_str(), ()).is_some() {
                return Err(bad(WithFault::NamedTwice { name: name.clone() }));
            }
            if back.unit != forward.unit.back() {
                return Err(bad(WithFault::Unit));
            }
            if !back.weights.is_empty() {
                return Err(bad(WithFault::Weights));
            }
            if back.memory_bytes != 0 {
                return Err(bad(WithFault::Memory));
            }
            if back.mark != Mark::Atomic || forward.mark != Mark::Atomic {
                return Err(bad(WithFault::Mark));
            }
            if self.chains.iter().any(|c| c.parts.contains(&back.name)) {
                return Err(bad(WithFault::InChain));
            }
            if back.pin.is_some() || back.tolerance != forward.tolerance {
                return Err(bad(WithFault::Placement));
            }
            let results: Vec<&Edge> = (self.edges.iter())
                .filter(|e| e.from == back.name && e.to.is_none())
                .collect();
            if !matches!(&results[..], [e] if e.dtype == Dtype::Bytes && e.bytes == 0) {
                return Err(bad(WithFault::State));
            }
        }
        Ok(())
    }

    /// Whether edge `k` is a state edge, which carries its part's state once, at the job's end,
    /// and no item's result: a back part's one edge to no part ([`Part::with`]), or, in graph
    /// version 4, the one edge to no part of `bytes` and 0 bytes, with no `version_of`, of a part
    /// with no `with` that holds state ([`Graph::holds_state`]).
    pub fn is_state(&self, k: usize) -> bool {
        let Some(e) = self.edges.get(k) else {
            return false;
        };
        if e.to.is_some() || e.version_of.is_some() {
            return false;
        }
        let Some(p) = self.parts.iter().position(|p| p.name == e.from) else {
            return false;
        };
        self.parts[p].with.is_some() || (self.own_state(p) && is_state_form(e))
    }

    /// Whether the part of index `part` holds state, which the job writes once, at its end, on a
    /// state edge ([`Graph::is_state`]). A part of a `with` pair does, back or forward
    /// ([`Part::with`]): the back part's state edge carries the pair's. So, in graph version 4,
    /// does an atomic part with no `with` that no part names in its `with`, that an edge with a
    /// `take` enters ([`Edge::take`]), and that has one state edge of its own, an edge to no part
    /// of `bytes` and 0 bytes with no `version_of`, such as a learner that takes rollouts.
    ///
    /// The `take` is what marks it: a file of version 3 has none, and there an edge to no part of
    /// `bytes` and 0 bytes from a part with no `with` is a result of the job, as it was. So an
    /// older graph means what it meant, read from the graph and not from the file's version, as
    /// [`Graph::shares_items`] is.
    pub fn holds_state(&self, part: usize) -> bool {
        part < self.parts.len() && (self.in_pair(part) || self.own_state(part))
    }

    /// Whether the part of index `part` is one of a `with` pair: a back part, or the forward part
    /// one names ([`Part::with`]).
    fn in_pair(&self, part: usize) -> bool {
        let p = &self.parts[part];
        p.with.is_some() || (self.parts.iter()).any(|b| b.with.as_deref() == Some(p.name.as_str()))
    }

    /// Whether the part of index `part` holds state of its own, in no `with` pair, as
    /// [`Graph::holds_state`] says: what an edge with a `take` may enter ([`Edge::take`]).
    fn own_state(&self, part: usize) -> bool {
        let p = &self.parts[part];
        let name = p.name.as_str();
        let taken = (self.edges.iter()).any(|e| e.take.is_some() && e.to.as_deref() == Some(name));
        let states = (self.edges.iter())
            .filter(|e| {
                e.from == name && e.to.is_none() && e.version_of.is_none() && is_state_form(e)
            })
            .count();
        !self.in_pair(part) && p.mark == Mark::Atomic && taken && states == 1
    }

    /// Every name, with what it refers to; refuses an empty or repeated one.
    fn names(&self) -> Result<BTreeMap<&str, Named>, Refusal> {
        if self.job.name.is_empty() {
            return Err(Refusal::EmptyName { what: "job" });
        }
        if self.job.name == crate::PROBE {
            return Err(Refusal::ReservedName {
                name: self.job.name.clone(),
            });
        }
        let mut names = BTreeMap::new();
        let all = self
            .inputs
            .iter()
            .map(|x| (x.name.as_str(), Named::Input, "input"))
            .chain(
                self.parts
                    .iter()
                    .enumerate()
                    .map(|(i, x)| (x.name.as_str(), Named::Part(i), "part")),
            )
            .chain(
                self.chains
                    .iter()
                    .map(|x| (x.name.as_str(), Named::Chain, "chain")),
            );
        for (name, named, what) in all {
            if name.is_empty() {
                return Err(Refusal::EmptyName { what });
            }
            if names.insert(name, named).is_some() {
                return Err(Refusal::DuplicateName { name: name.into() });
            }
        }
        for part in &self.parts {
            if part.unit.name.is_empty() {
                return Err(Refusal::EmptyName { what: "unit" });
            }
            if part.weights.iter().any(|w| w.hash.is_empty()) {
                return Err(Refusal::EmptyName {
                    what: "blob's hash",
                });
            }
            if let Some(Pin::Member(member)) = &part.pin
                && member.is_empty()
            {
                return Err(Refusal::EmptyName {
                    what: "pinned member",
                });
            }
        }
        Ok(names)
    }

    fn check_chains(&self, names: &BTreeMap<&str, Named>) -> Result<(), Refusal> {
        let mut seen = BTreeMap::new();
        for chain in &self.chains {
            if chain.parts.len() < 2 {
                return Err(Refusal::ShortChain {
                    chain: chain.name.clone(),
                });
            }
            for part in &chain.parts {
                let Some(&Named::Part(i)) = names.get(part.as_str()) else {
                    return Err(Refusal::UnknownChainPart {
                        chain: chain.name.clone(),
                        part: part.clone(),
                    });
                };
                if self.parts[i].mark == Mark::Replicable {
                    return Err(Refusal::ReplicableInChain {
                        chain: chain.name.clone(),
                        part: part.clone(),
                    });
                }
                if seen.insert(part.as_str(), ()).is_some() {
                    return Err(Refusal::RepeatedChainPart { part: part.clone() });
                }
            }
            for pair in chain.parts.windows(2) {
                let joined = self
                    .edges
                    .iter()
                    .any(|e| e.from == pair[0] && e.to.as_deref() == Some(pair[1].as_str()));
                if !joined {
                    return Err(Refusal::ChainGap {
                        chain: chain.name.clone(),
                        from: pair[0].clone(),
                        to: pair[1].clone(),
                    });
                }
            }
        }
        Ok(())
    }
}
