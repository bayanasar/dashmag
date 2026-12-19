//! The words of the door: what a command run on the coordinator's machine asks the pool, and
//! what the pool answers.
//!
//! The door is a local socket on the coordinator's machine, which the start file names (`door`).
//! The host reaches it by a command run there, by hand on a list of machines, as a step of the
//! coordinator's job under a cluster's scheduler. Each request is one [`DoorRequest`], and the
//! coordinator answers it with one [`DoorAnswer`]. A change the request makes to the pool is
//! written to the pool's ledger before it is answered, so an answer is never given for a change
//! a restarted coordinator would not find.
//!
//! With the `graph` feature each word has serde, written as the files' words are: on the socket,
//! a request is one JSON object on one line, and so is its answer.

use alloc::string::String;
use alloc::vec::Vec;

#[cfg(feature = "graph")]
use crate::graph::present;
use crate::{
    Arrangement, Asks, Description, DeviceId, Dtype, Failure, Graph, Measured, Place, Record,
    Stamp, TakeBack, Trust,
};

/// What a command asks at the door.
// One request is made for each command, so a graph held inline costs nothing worth a box.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(
    feature = "graph",
    serde(rename_all = "snake_case", deny_unknown_fields)
)]
pub enum DoorRequest {
    /// A job, with the host's stamp on it: the pool places it against the jobs it holds, or it
    /// waits. With it, the data the job reads, as files on the coordinator's machine, which the
    /// coordinator reads and keeps by hash: each input's items, and the file of each weight the
    /// graph names that the pool does not hold. The door's caller is the host, on a socket only
    /// its owner reaches, so a file it names is one it may hand in.
    Submit {
        graph: Graph,
        stamp: Stamp,
        /// Each input's items, by the input's name: in order, each one file of the input's
        /// `bytes`. A part works through them one item at a time.
        #[cfg_attr(
            feature = "graph",
            serde(default, skip_serializing_if = "Vec::is_empty")
        )]
        inputs: Vec<Items>,
        /// Files of weights the graph names, each found by its content's hash.
        #[cfg_attr(
            feature = "graph",
            serde(default, skip_serializing_if = "Vec::is_empty")
        )]
        weights: Vec<String>,
        /// The job is a service ([`crate::Change::Submit`]): it runs until it is ended, and
        /// items are asked of it while it runs ([`DoorRequest::Ask`]). Written only when true.
        #[cfg_attr(
            feature = "graph",
            serde(default, skip_serializing_if = "crate::is_false")
        )]
        service: bool,
    },
    /// Items asked of the service `job`, as files on the coordinator's machine as a
    /// submission's are, under `key`, which the asker chooses: an ask of a key the job holds is
    /// answered with that ask's items' numbers and writes nothing, if it asks the same items, and
    /// is refused if it asks others. So a request whose answer was lost is asked again as the
    /// same request. `interactive`: a person waits on them, and the job's first part takes them
    /// ahead of any other at its next step.
    Ask {
        job: String,
        key: String,
        inputs: Vec<Items>,
        #[cfg_attr(
            feature = "graph",
            serde(default, skip_serializing_if = "crate::is_false")
        )]
        interactive: bool,
    },
    /// The results of one item of a service, or of any job, once each is in, written as
    /// [`DoorRequest::Result`] writes a job's.
    Answer {
        job: String,
        item: u64,
        directory: String,
    },
    /// A job ends, by its name: it finishes, or is withdrawn.
    End { job: String },
    /// The pool as one virtual device, with its jobs.
    Status,
    /// The results of a job that is done, written as files in `directory` on the coordinator's
    /// machine, which it makes if it is not there: one file for each result, named by the part
    /// that made it and its item, `<part>-<item>`, holding its bytes. A file there already is not
    /// written over. The door's caller is the host, on a socket only its owner reaches, so a
    /// directory it names is one it may write in.
    Result { job: String, directory: String },
    /// The host takes a device back: by need ([`TakeBack::Need`]), a device of a kind within a
    /// deadline, whichever the pool loses least by. Taking back by name is the host's SIGTERM to
    /// the member's program, not the door's: a coordinator answers a request by name
    /// [`DoorRefusal::ByName`].
    TakeBack(TakeBack),
}

/// One input's items at a submission: the input, by its name in the graph, and the paths of its
/// items' files on the coordinator's machine, in order.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct Items {
    pub input: String,
    pub files: Vec<String>,
}

/// The coordinator's answer to one [`DoorRequest`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(
    feature = "graph",
    serde(rename_all = "snake_case", deny_unknown_fields)
)]
pub enum DoorAnswer {
    /// The job is in the pool, and in its ledger: the record of the loop's run on its arrival,
    /// and where its parts are, each on a device or waiting.
    Submitted {
        record: Record,
        arrangement: Arrangement,
    },
    /// The job's end is in the pool, and in its ledger: the record of the loop's run on it.
    Ended { record: Record },
    /// The pool now: its members, their devices' offers, and its jobs, where each is and how
    /// long each waiting one has waited, at the pool's time.
    Status {
        pool: Description,
        /// What the pool asks of its host: the kind of device it most wants, and the members it
        /// would give back. Left out by a coordinator that does not say.
        #[cfg_attr(
            feature = "graph",
            serde(
                default,
                deserialize_with = "present",
                skip_serializing_if = "Option::is_none"
            )
        )]
        asks: Option<Asks>,
        /// How far each job with data has run, the jobs done among them, as long as the
        /// coordinator holds their results.
        #[cfg_attr(
            feature = "graph",
            serde(default, skip_serializing_if = "Vec::is_empty")
        )]
        progress: Vec<Progress>,
        /// Each unit on each device in the pool that ran a step of it, its seconds a step as
        /// predicted and as measured: how far the loop's predictions are from what ran.
        #[cfg_attr(
            feature = "graph",
            serde(default, skip_serializing_if = "Vec::is_empty")
        )]
        measured: Vec<Measured>,
    },
    /// The results of a job that is done, each written to its file.
    Results { job: String, files: Vec<ResultFile> },
    /// The items asked are in the pool, and in its ledger: their numbers are `first` and the
    /// `count - 1` after it. `again`: the key's ask was in already, the same items, and nothing
    /// was written now.
    Asked {
        job: String,
        first: u64,
        count: u64,
        #[cfg_attr(
            feature = "graph",
            serde(default, skip_serializing_if = "crate::is_false")
        )]
        again: bool,
    },
    /// The results of one item, each written to its file.
    Answered {
        job: String,
        item: u64,
        files: Vec<ResultFile>,
    },
    /// A device is taken back for the host's need: the device the pool chose, the record of the
    /// loop's run on its leave, which is in the pool's ledger, and whether it is given back.
    TakenBack {
        device: DeviceId,
        record: Record,
        /// Whether the device's member said it gave the device back before the deadline, or the
        /// device was the coordinator's own, which it stops offering itself. False when the
        /// deadline passed first, or the member could not be told; the device is the host's at
        /// the deadline either way, and the pool places nothing on it from its leave.
        given_back: bool,
    },
    /// The request is refused, and nothing was written.
    Refused { refusal: DoorRefusal },
}

impl DoorAnswer {
    /// For a submission, whether the job is placed: every part on a device. `None` for any
    /// other answer.
    pub fn placed(&self) -> Option<bool> {
        match self {
            DoorAnswer::Submitted { arrangement, .. } => Some(
                !arrangement
                    .places
                    .iter()
                    .any(|p| matches!(p, Place::Waiting)),
            ),
            _ => None,
        }
    }
}

/// How far a job has run: how many of its results are in, of how many, one for each item and
/// each part with a result. It is done when every one is, but a service, which runs until it is
/// ended, however many of the items asked of it are answered; `failed`, why it ended before.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct Progress {
    pub job: String,
    pub results: u64,
    pub of: u64,
    #[cfg_attr(
        feature = "graph",
        serde(
            default,
            deserialize_with = "present",
            skip_serializing_if = "Option::is_none"
        )
    )]
    pub failed: Option<Failure>,
    /// The job is a service. Written only when true (version 3).
    #[cfg_attr(
        feature = "graph",
        serde(default, skip_serializing_if = "crate::is_false")
    )]
    pub service: bool,
}

impl Progress {
    /// Whether every result is in, of a job that is not a service.
    pub fn done(&self) -> bool {
        self.results == self.of && !self.service
    }
}

/// One result of a job, written to a file: the part that made it, its item, its hash, the
/// tensor it is, and the file. Or a back part's state ([`crate::Graph::is_state`]), `state`
/// set: a safetensors file of its own, its tensors by the unit's names, `item` 0, `dtype`
/// `bytes` and `shape` empty.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct ResultFile {
    pub part: String,
    pub item: u64,
    pub hash: String,
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    pub path: String,
    /// The file is a back part's state, `<part>-state.safetensors`, written as its member made
    /// it. Written only when true (M-6.4).
    #[cfg_attr(
        feature = "graph",
        serde(default, skip_serializing_if = "crate::is_false")
    )]
    pub state: bool,
}

/// Why the door refused a request. Nothing it refuses is in the ledger.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(
    feature = "graph",
    serde(rename_all = "snake_case", deny_unknown_fields)
)]
pub enum DoorRefusal {
    /// The request is not one this coordinator reads: not JSON, not a request, or one it does
    /// not take yet. Why, in words.
    Unreadable { error: String },
    /// The pool refused the change, as its placement library says: a graph that fails its
    /// check, a stamp it cannot take, a second job of one name. Why, in words.
    Pool { reason: String },
    /// The pool holds no job of this name, so it has nothing to end.
    NoJob { job: String },
    /// Nothing the pool holds meets the need: no device of the kind, or none whose member gives
    /// a device back within the deadline. `slow` lists the devices of the kind whose members take
    /// longer, and is empty when no device is of the kind.
    Unmet { slow: Vec<DeviceId> },
    /// A take-back by name, of a device or a member: the host's to do, by SIGTERM to the member's
    /// program, which gives all its devices back within its time to give back. The door takes
    /// back by need only.
    ByName,
    /// The submission hands in data or needs some, and the coordinator keeps none: its start file
    /// names no state directory.
    NoStore,
    /// The data the submission hands in does not hold together with its graph: an input with no
    /// items, given twice or not in the graph, an item of another size than its input's, a
    /// weight's file the graph does not name, or a file that cannot be read. Why, in words.
    Data { reason: String },
    /// A weight the graph names is held by no member, and the submission does not hand it in.
    NotHeld { hash: String },
    /// What the submission hands in or makes is kept above the coordinator's own member's trust,
    /// whose machine would hold it: an input or a weight, which it keeps, or a result, which it
    /// is to hand back. `what` names it.
    AboveCoordinator {
        what: String,
        keep: Trust,
        coordinator: Trust,
    },
    /// The submission names or hands in a blob at a level below the one the pool knows it at:
    /// within a pool a blob's level only rises, as a member's trust only falls. `known` is the
    /// highest level it was kept at before, by an earlier submission's input or weight or as a
    /// result, or by this submission elsewhere; `asked` the level the submission gives it.
    BelowKnown {
        hash: String,
        known: Trust,
        asked: Trust,
    },
    /// The job's results are not all in: `results` of `of`.
    NotDone { job: String, results: u64, of: u64 },
    /// The job ended because a part failed, and has no results to write: `failure` says which
    /// part, on which item and member, and why.
    Failed { job: String, failure: Failure },
    /// A result's file could not be written. Why, in words; the files written before it stay.
    Unwritten { reason: String },
    /// Items asked of a job that is not a service.
    NotService { job: String },
    /// Items asked under a key the job holds an ask of already, and not the same items, or not
    /// of the same class (interactive or not).
    KeyReused { job: String, key: String },
    /// An item whose results are not all in: `results` of `of`, one for each part with a result.
    NotAnswered {
        job: String,
        item: u64,
        results: u64,
        of: u64,
    },
    /// An item the job does not have: it has `items`.
    NoItem { job: String, item: u64, items: u64 },
}

impl core::fmt::Display for DoorRefusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            DoorRefusal::Unreadable { error } => {
                write!(f, "the coordinator does not read the request: {error}")
            }
            DoorRefusal::Pool { reason } => write!(f, "the pool refuses it: {reason}"),
            DoorRefusal::NoJob { job } => write!(f, "the pool holds no job named `{job}`"),
            DoorRefusal::Unmet { slow } if slow.is_empty() => {
                write!(f, "no device in the pool is of the kind asked for")
            }
            DoorRefusal::Unmet { slow } => {
                write!(f, "the devices of the kind asked for (")?;
                for (i, d) in slow.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{d}")?;
                }
                write!(
                    f,
                    ") are each of a member that takes longer than the deadline to give a \
                     device back"
                )
            }
            DoorRefusal::ByName => write!(
                f,
                "the door takes a device back by need only; by name, send the member's program \
                 SIGTERM"
            ),
            DoorRefusal::NoStore => write!(
                f,
                "the coordinator keeps no data: its start file names no state directory"
            ),
            DoorRefusal::Data { reason } => write!(f, "the data handed in: {reason}"),
            DoorRefusal::NotHeld { hash } => write!(
                f,
                "no member holds the weight {hash}, and the submission does not hand it in"
            ),
            DoorRefusal::AboveCoordinator {
                what,
                keep,
                coordinator,
            } => write!(
                f,
                "{what} is kept at `{keep}`, above the coordinator's own trust, `{coordinator}`"
            ),
            DoorRefusal::BelowKnown { hash, known, asked } => write!(
                f,
                "{hash} is kept at `{known}` in this pool, and the submission gives it `{asked}`: \
                 a blob's level is never lowered"
            ),
            DoorRefusal::Failed { job, failure } => write!(f, "`{job}` failed: {failure}"),
            DoorRefusal::NotDone { job, results, of } => {
                write!(
                    f,
                    "`{job}` is not done: {results} of its {of} results are in"
                )
            }
            DoorRefusal::Unwritten { reason } => write!(f, "a result was not written: {reason}"),
            DoorRefusal::NotService { job } => {
                write!(
                    f,
                    "the job `{job}` is not a service: nothing is asked of it"
                )
            }
            DoorRefusal::KeyReused { job, key } => write!(
                f,
                "the job `{job}` holds an ask of the key `{key}` already, of other items or of \
                 the other class"
            ),
            DoorRefusal::NotAnswered {
                job,
                item,
                results,
                of,
            } => write!(
                f,
                "item {item} of the job `{job}` is not answered yet: {results} of its {of} results \
                 are in"
            ),
            DoorRefusal::NoItem { job, item, items } => {
                write!(f, "the job `{job}` has no item {item}: it has {items}")
            }
        }
    }
}
