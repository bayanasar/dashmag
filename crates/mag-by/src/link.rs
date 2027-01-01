//! The words of a link between two members: opening a channel for a job, a tensor crossing it,
//! and a member's words to the coordinator on its control channel.
//!
//! A member links to another with one channel for each job they share, so that one job's words
//! never reach another's, and to the coordinator with one control channel besides, for no job,
//! and once a program, before its first join, one probe channel, for no job either.
//! How a channel is carried (TCP with TLS, and how a word is framed) is the transport's, in
//! `mag-mar`; what is said on it is these words, and the others of this crate.

use alloc::string::String;
use alloc::vec::Vec;

#[cfg(feature = "graph")]
use crate::graph::present;
use crate::{Arrangement, DeviceId, Dtype, Graph, InputItems, Member, Offer, Trust};

/// The version of the words members send each other on a link. Its own, apart from each file's
/// version and from the crate's.
/// Version 2 closed, as the ledger's version 3 did, with M-1's acceptance on 2026-12-11. Version 3
/// adds: a step's `settled` ([`Control::Stepped`]); items asked of a service ([`Control::Asked`]),
/// and a work's `service` and `interactive` ([`Work`]); a channel's word that it is there
/// ([`Control::Alive`]); the time a member's join is held to ([`Control::Joined`]'s
/// `give_back_seconds`); a fetch ahead of a move ([`Control::FetchAhead`],
/// [`Control::FetchedAhead`]); which of a part's copies on a device pulled, was given or stepped
/// (`copy` on [`Control::Pull`], [`Control::Given`] and [`Control::Stepped`]), and the count of a
/// part's copies on a device in [`Control::Placed`]'s arrangements
/// ([`crate::Arrangement::counts`]); and the arrangement a part failed under ([`Control::Failed`]'s
/// `arrangement`); and for a job with state (M-6.4), a work's graph of version 3 with back parts
/// ([`crate::Part::with`], in [`Work`] and [`WorkTold`]) and the bytes a step's outputs sent to
/// other members ([`Control::Stepped`]'s `sent`). It closed, as it is, with M-6's acceptance on
/// 2026-12-20, as Bayan ruled on 2026-12-18.
///
/// Version 4 adds, for a loop (M-2): the version of its part's weights a step began under
/// ([`Control::Stepped`]'s `version`); the next version of a part's weight, said to each member
/// running a copy of the part ([`Control::Weights`]); the blob that holds a learner's batch
/// ([`Control::Given`]'s `batch`); and a work's graph of version 4
/// ([`crate::Edge::take`], [`crate::Edge::stale`], [`crate::Edge::version_of`],
/// [`crate::Job::seed`], in [`Work`] and [`WorkTold`]). It closed, as it is, with M-2's
/// acceptance on 2027-01-01, with the graph file's version 4 and the ledger's version 5.
pub const WIRE_VERSION: u64 = 4;

/// The job a control channel is opened for: none, written as the empty name, which no job may
/// have ([`crate::Graph::check`] refuses it). A member opens one to the coordinator when its
/// lease begins, and says [`Control`] on it.
pub const CONTROL: &str = "";

/// The job a probe channel is opened for: none, written as `/probe`, which no job may have
/// ([`crate::Graph::check`] refuses it). A member opens one to the coordinator once a program,
/// before its first join, and times one probe on it ([`Fetch::Probe`]): the rate it states then,
/// before its own fetches have kept as many bytes ([`crate::Member::fetch_bytes_per_second`]). The
/// coordinator alone takes one, and serves it as it gives blobs, on the channel's own thread.
pub const PROBE: &str = "/probe";

/// The first word on a channel, said once by each end. The member that dials names the job the
/// channel is for, or [`CONTROL`]; the other answers with the same job when it takes the channel.
/// Each states the wire version it speaks, and a channel whose two ends differ is closed.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct Open {
    pub wire: u64,
    pub job: String,
}

/// A tensor crossing a link: the value one edge of the channel's job carries at one step. Its
/// `bytes` follow it on the channel, the elements in row-major order over `shape`, each
/// little-endian.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct Tensor {
    /// The edge's input or part, as the graph names it.
    pub from: String,
    /// The edge's part, or `None` for a result of the job.
    #[cfg_attr(
        feature = "graph",
        serde(
            default,
            deserialize_with = "present",
            skip_serializing_if = "Option::is_none"
        )
    )]
    pub to: Option<String>,
    /// The step whose value it is, counted from 0.
    pub step: u64,
    /// The arrangement of the job's work its sender's runner runs under ([`Work::arrangement`]):
    /// a receiver judges by it which of its runners the tensor is for, if any ([`Taken`]).
    pub arrangement: u64,
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    /// How many bytes follow.
    pub bytes: u64,
}

/// The words on a member's control channel to the coordinator ([`CONTROL`]): the member's,
/// [`Control::Join`], [`Control::Leave`], [`Control::GaveBack`], [`Control::Stepped`],
/// [`Control::Failed`], [`Control::Pull`], [`Control::Dropped`] and [`Control::FetchRate`], and
/// the coordinator's, [`Control::Joined`],
/// [`Control::Placed`], [`Control::GiveBack`], [`Control::Recorded`], [`Control::Given`] and
/// [`Control::Weights`]. Each end takes only the other's.
///
/// When its lease begins, a member dials the coordinator and joins; the host tells the
/// coordinator nothing. The coordinator says [`Control::Joined`] once the join is in its ledger;
/// a join it refuses it answers by closing its way of the channel without it, and the member
/// does not join again. A channel that ends any other way, the member not leaving, is dialled
/// again and joined again. When the host ends the lease (SIGTERM), the member says it leaves,
/// closes its way of the channel, and waits for the coordinator to close the other way, the sign
/// that the leaving is recorded, until its `give_back_seconds` are up. When the host takes a
/// device back by need at the door, and the pool chooses one of this member's, the coordinator
/// tells it to give that device back, and the member says when it has. After each join, and
/// whenever what is placed on a member's devices changes, or a member it shares a job with, the
/// coordinator tells it the whole of it again ([`Control::Placed`]).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(
    feature = "graph",
    serde(rename_all = "snake_case", deny_unknown_fields)
)]
pub enum Control {
    /// The member joins the pool: itself as its start file's pool describes it (its trust and its
    /// time to give a device back, as the host wrote them), and what each of its devices offers.
    /// Its name is the one its certificate carries, which the coordinator checks.
    /// `port` is the port its start file's `listen` is bound to, where it answers other
    /// members, or `None` for a member that only dials. It names no host: a `listen` on every
    /// interface has none another member could dial. The coordinator announces the member at
    /// the address its control channel came from, with this port.
    ///
    /// `runs` is what it runs, one [`Runs`] for each job it holds a live runner of, in order of
    /// the job's name: none for a program that has just started, whose runners are all new. The
    /// ledger wins on where parts are: a member that runs a job under an earlier arrangement than
    /// the ledger's, or one the ledger does not place on it, is told the ledger's, as after any
    /// join. Where the ledger places a part of a job on the member under an arrangement it runs
    /// no runner of, what its runners held of it is gone, and the coordinator writes an entry
    /// that begins the job's runners again, on every member, but those that run on
    /// ([`crate::Change::Differs`], [`Work::arrangement`]).
    Join {
        member: Member,
        offers: Vec<Offer>,
        #[cfg_attr(
            feature = "graph",
            serde(
                default,
                deserialize_with = "present",
                skip_serializing_if = "Option::is_none"
            )
        )]
        port: Option<u16>,
        #[cfg_attr(
            feature = "graph",
            serde(default, skip_serializing_if = "Vec::is_empty")
        )]
        runs: Vec<Runs>,
    },
    /// The coordinator's word: the join is in the ledger, or was already, and the member is in
    /// the pool with the devices it offered. `give_back_seconds` is the time the pool holds the
    /// member to, as its join is recorded: the shorter of the member's own and the coordinator's
    /// start file's. The member's grace is reckoned from it, and so how long the member hears
    /// nothing before it stops its parts (version 3).
    Joined { give_back_seconds: f64 },
    /// The member leaves: its lease is ending, and its devices are given back.
    Leave,
    /// The coordinator's word: give this device back within `deadline_seconds`, as the host
    /// took a device back by need and the pool chose this one. Its leave is in the ledger before
    /// the word is said; the member stops offering it, and keeps its other devices and its lease.
    GiveBack {
        device: DeviceId,
        deadline_seconds: f64,
    },
    /// The member has given this device back, as the coordinator told it to: it offers it no
    /// longer.
    GaveBack { device: DeviceId },
    /// The coordinator's word: every job with a part on this member's devices, where each of its
    /// parts is, and the other members that hold its parts. It is the whole of it each time,
    /// said after each `Joined`, empty or not, and whenever it changes: a job not in it has
    /// nothing here, and a member not in `peers` may open no job's channel to this one. So a
    /// member that joins again holds nothing it was told on a channel before, unless it is said
    /// again.
    ///
    /// `blobs` are the blobs this member's parts read that another member holds, each with its
    /// holder, and the blobs this member holds that another member's parts read, each with its
    /// reader: the reader fetches each from the holder on the job's channel, and the holder gives
    /// it only to a reader that `blobs` names, announced at the blob's `keep` or above.
    ///
    /// `items_held` stands for the blobs of `blobs` that are a whole input's items: each names
    /// the input, and stands for a [`Holding`] of each of its items in the job's work, at the
    /// input's `bytes` and `keep`. So a job's items are not said again for every member that
    /// reads them on every change.
    ///
    /// `work` is each of these jobs' work, for a job whose data the coordinator holds: what a
    /// member needs to run the parts placed on it, and, for the coordinator's own member, to take
    /// the job's results. Its items are said the first time on the channel the work of a
    /// submission is, and not again while each word after it holds that submission's work: see
    /// [`WorkTold`].
    Placed {
        jobs: Vec<Arrangement>,
        peers: Vec<Announced>,
        blobs: Vec<Holding>,
        #[cfg_attr(
            feature = "graph",
            serde(default, skip_serializing_if = "Vec::is_empty")
        )]
        items_held: Vec<ItemsHeld>,
        work: Vec<WorkTold>,
    },
    /// The coordinator's word: items were asked of the service `job`, of its submission
    /// `submission` ([`crate::Change::Ask`]): each input's items by hash, numbered from `first`,
    /// which is the count of the job's items before them. Said to each member the job's work is
    /// said to, after the [`Control::Placed`] that holds the work, in the order the asks are in
    /// the ledger: the member adds them to the work's items and to its pending ones, and the
    /// blobs of `items_held` that stand for an input's items stand for them too. `interactive`:
    /// the first part takes them ahead of any other item at its next step; written only when
    /// true (version 3).
    Asked {
        job: String,
        submission: u64,
        first: u64,
        items: Vec<InputItems>,
        #[cfg_attr(
            feature = "graph",
            serde(default, skip_serializing_if = "crate::is_false")
        )]
        interactive: bool,
    },
    /// The member's word: a part placed on its device `device` ran one step, on the item `item`
    /// (counted from 0), under the arrangement `arrangement` its runner runs under
    /// ([`Work::arrangement`]), in `seconds`, from its inputs being there to its outputs being
    /// made. What the pool measures a part's rate by, on the device that ran it. The coordinator
    /// takes `seconds` under 0 as 0, and over 1e9 as that.
    ///
    /// `settled`: whether `seconds` are the part's own. A step's work may be left queued on the
    /// device for a part after it on the member, which then pays for it; a settled step began with
    /// nothing of its runner's work queued on the device and ended once the device had finished
    /// what it made. The pool measures a part's cost by its settled steps, and a member's time an
    /// item by its steps past the runner's settled window. Written only when false (version 3).
    ///
    /// `copy`: for a part whose copies share the job's items, which of its copies on `device`
    /// ran the step, counted from 0 ([`crate::Arrangement::counts`]); 0 for any other part.
    /// Written only when not 0 (version 3).
    ///
    /// `sent`: the bytes the step's outputs sent to other members, on the job's channels to them;
    /// 0 when none crossed. Written only when not 0 (version 3).
    ///
    /// `version`: the version of the part's weights the runner held when the step began, of the
    /// blob an edge gives versions of ([`crate::Edge::version_of`], [`Control::Weights`]); 0, the
    /// submitted weights, for any other part. A runner switches to a version it holds every byte
    /// of at an item's boundary, so a step is under one version. Written only when not 0
    /// (version 4).
    Stepped {
        job: String,
        part: String,
        item: u64,
        device: DeviceId,
        arrangement: u64,
        seconds: f64,
        #[cfg_attr(
            feature = "graph",
            serde(default = "crate::settled", skip_serializing_if = "crate::is_settled")
        )]
        settled: bool,
        #[cfg_attr(
            feature = "graph",
            serde(default, skip_serializing_if = "crate::is_first_copy")
        )]
        copy: u32,
        #[cfg_attr(
            feature = "graph",
            serde(default, skip_serializing_if = "crate::is_zero")
        )]
        sent: u64,
        #[cfg_attr(
            feature = "graph",
            serde(default, skip_serializing_if = "crate::is_zero")
        )]
        version: u64,
    },
    /// The coordinator's word: the first `steps` [`Control::Stepped`] the member said on this
    /// control channel are in the ledger, written and synced. A member keeps each step it has not
    /// been told so of, and each it could not say, and says them when it joins again; the
    /// coordinator records a step said again, the same word, once.
    Recorded { steps: u64 },
    /// The member's word, from the runner of one copy of a part whose copies share the job's
    /// items, the copy on `device`: give it a batch of the items of `job`'s `submission` that
    /// `part` has no result of, under the arrangement `arrangement`. A part's copies share the
    /// items only if every edge into it is from an input of the job and every edge out of it is
    /// a result ([`Work`]). The coordinator answers with [`Control::Given`], or holds the pull
    /// while it has nothing to give, and drops it once the job ends or its arrangement is another;
    /// a pull under an arrangement not the job's now it drops at once. A runner whose pull was
    /// said on a channel that ended pulls again once it is told it joined again, and one that runs
    /// on under another arrangement once it is told that one. `holds` is what
    /// the copy holds, as runs `[first, end)`: the items given it that it has not run, and, in
    /// every pull until then, those it ran whose results the coordinator has not said taken
    /// ([`crate::Taken`]). An item the coordinator gave the copy that `holds` does not name, and
    /// that has no result, is given again; one it names that has none is the copy's, the
    /// coordinator having given it or not.
    /// A learner ([`crate::Edge::take`]) pulls its next batch with the same word, and `holds` is
    /// then the steps its runner has run, `[0, n)`, none before its first: fewer than the
    /// coordinator knows of, and the learner has lost its state, for which its job ends as failed.
    ///
    /// `copy`: which of the part's copies on `device` pulls, counted from 0, where the
    /// arrangement counts more than one there ([`crate::Arrangement::counts`]). Written only when
    /// not 0 (version 3).
    Pull {
        job: String,
        submission: u64,
        arrangement: u64,
        part: String,
        device: DeviceId,
        #[cfg_attr(
            feature = "graph",
            serde(default, skip_serializing_if = "crate::is_first_copy")
        )]
        copy: u32,
        holds: Vec<[u64; 2]>,
    },
    /// The coordinator's answer to a [`Control::Pull`]: the copy on `device` runs `items`, as
    /// runs `[first, end)` like [`WorkTold::pending`], each in increasing order, and sends each
    /// result to the coordinator. An item may be given to two copies at the end of the job's
    /// items; the first result is counted, once. `copy` is the pull's: which of the part's copies
    /// on `device` runs them. Written only when not 0 (version 3).
    ///
    /// `batch`: to a learner's pull (M-2, [`crate::Edge::take`]), the hash of the blob that holds
    /// the results its step takes, one for each of `items` in their order, each its edge's
    /// bytes, and after them the version of the weights each was made under, in the same order, a
    /// `u64` in little endian each: the version its step began under, as the ledger has it. The
    /// coordinator holds the blob and names the learner's member its reader in a
    /// [`Control::Placed`] said before; the learner runs its step `items`' count of results at
    /// once, and the batches given it are its steps, in the order given. Written only when
    /// present: never to a copy (version 4).
    Given {
        job: String,
        submission: u64,
        arrangement: u64,
        part: String,
        device: DeviceId,
        #[cfg_attr(
            feature = "graph",
            serde(default, skip_serializing_if = "crate::is_first_copy")
        )]
        copy: u32,
        items: Vec<[u64; 2]>,
        #[cfg_attr(
            feature = "graph",
            serde(
                default,
                deserialize_with = "present",
                skip_serializing_if = "Option::is_none"
            )
        )]
        batch: Option<String>,
    },
    /// The member's word: a part placed on it failed, on the item `item` if it had begun one,
    /// and runs no more of the job's `submission`: its unit could not be made, refused a step, or
    /// made outputs its edges do not carry, or an item could not be read. `reason` says which, in
    /// words. `places` is the job's arrangement its runner runs under, and `arrangement` the
    /// entry that made it: a runner of a placing since changed may say it late, and the
    /// coordinator takes it only while the job is placed so, under that entry where it is named
    /// (version 3; none before), as a count of copies raised or gone back leaves the places as
    /// they were (J11). The coordinator ends the job as failed.
    Failed {
        job: String,
        submission: u64,
        part: String,
        places: Vec<crate::Place>,
        #[cfg_attr(
            feature = "graph",
            serde(
                default,
                deserialize_with = "present",
                skip_serializing_if = "Option::is_none"
            )
        )]
        arrangement: Option<u64>,
        #[cfg_attr(
            feature = "graph",
            serde(
                default,
                deserialize_with = "present",
                skip_serializing_if = "Option::is_none"
            )
        )]
        item: Option<u64>,
        reason: String,
    },
    /// The coordinator's word: of `blobs`, each kept above this member's trust, it may hold none.
    /// Said after each join, in words of at most [`DROP_AT_ONCE`] hashes, for every blob the
    /// coordinator knows above the member's trust, so that a member lowered drops what it fetched
    /// before, and one that missed the word drops it at its next join.
    Drop { blobs: Vec<String> },
    /// The member's answer to [`Control::Drop`]: the blobs of it its store held, which it removes
    /// once this is said. The coordinator records that it held them.
    Dropped { blobs: Vec<String> },
    /// The member's word, while joined: the rate its fetches keep blobs at now, in bytes a
    /// second, the rate a join states ([`Member::fetch_bytes_per_second`]). Said after a round of
    /// fetches that kept bytes, when it is the first rate the member's program says, or when it
    /// has moved from the one the program last said, here or at a join, by more than a factor
    /// the program states (`mag-mar`'s `RESTATE_FACTOR`). So a member that had fetched nothing
    /// when it joined, and one that stays joined, still states the rate it fetches at.
    ///
    /// The coordinator records it as the member's report ([`crate::Change::Report`]): the member
    /// as the pool holds it, with this rate, when the pool holds another. A report weighs no move
    /// of a running job, as a join does: the rate prices the moves weighed after it. A rate not
    /// above 0, or not finite, it does not take.
    FetchRate { bytes_per_second: f64 },
    /// The coordinator's word: fetch `blobs`, the weights of `job` this member does not hold,
    /// ahead of a move of the job onto its device `device` that the pool would make once it held
    /// them ([`crate::FetchAhead`]; version 3). Said after the [`Control::Placed`] that names the
    /// member a reader of each, which it fetches as any blob it reads, though it runs no part of
    /// the job; and said again after each join while the pool asks it. The member answers with
    /// [`Control::FetchedAhead`] once its store holds them all.
    FetchAhead {
        job: String,
        device: DeviceId,
        blobs: Vec<String>,
    },
    /// The member's answer to [`Control::FetchAhead`]: its store holds `blobs`, asked ahead of a
    /// move onto `device` (version 3). The coordinator records it ([`crate::Change::Fetched`]),
    /// and the pool weighs the moves onto the device again with them held.
    FetchedAhead {
        device: DeviceId,
        blobs: Vec<String>,
    },
    /// The coordinator's word: `hash` is the next version, `version`, of the blob of index `blob`
    /// in the weights of `part` of `job` ([`crate::Change::Weights`]; version 4). Said, once it is
    /// in the ledger, to each member running a copy of the part. The member fetches it from the
    /// coordinator as any blob it reads ([`Fetch::Ask`]), and runs on under the version it holds
    /// meanwhile: one such fetch in flight at most, a version a later word supersedes skipped,
    /// and the switch made at an item's boundary once its store holds every byte. It says
    /// nothing back: its next [`Control::Stepped`] names the version.
    Weights {
        job: String,
        part: String,
        blob: usize,
        version: u64,
        hash: String,
    },
    /// Either end's word on a control channel that has said nothing else for half a second (version
    /// 3): that it is there. Each end says it on a thread of its own, which waits on nothing the
    /// end does, so that a quiet channel is told from a cut one. A member that has heard nothing
    /// from the coordinator for half its grace (at least 2.5 s) stops its parts at their next step
    /// boundary and dials again; the coordinator ends a channel it has heard nothing on for as
    /// long, and its grace counts from there (`mag-mar`'s `coordinator::grace`).
    Alive,
}

/// What a member runs of one job, as it says at its join ([`Control::Join`]), or as the ledger
/// places it there ([`crate::Change::Differs`]): the job's submission and arrangement its runners
/// run under ([`Work::submission`], [`Work::arrangement`]), and the parts they run, in the
/// graph's order: each part it runs through every item, on its device or its first copy's, and
/// each part whose copies share the items with a copy on its devices.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct Runs {
    pub job: String,
    pub submission: u64,
    pub arrangement: u64,
    pub parts: Vec<String>,
}

/// The most hashes one [`Control::Drop`] names: about 0.7 MiB, so that the word fits a header.
pub const DROP_AT_ONCE: usize = 10_000;

/// A job's work, as the members holding its parts run it: its graph, each input's items in order,
/// and the items still to run.
///
/// A step is one item: item `i` of each input, through each part in the order of its edges, to
/// the job's results for item `i`. Each part runs on the member holding it, on its first device
/// if it has copies, and works through `pending` in order, but a part placed as copies whose
/// every edge in is from an input and every edge out is a result: its copies share the items,
/// each pulling batches of them from the coordinator ([`Control::Pull`]). What an edge carries
/// goes to the member holding the part it enters, on the job's channel ([`Tensor`], its `step`
/// the item), or within the member if that is itself, and a result to the coordinator. `pending`
/// is the items with a result still missing, when the job's arrangement last changed: a part
/// placed again runs those again, and a result is counted once, by job, part and item.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct Work {
    /// Which submission of the job this is: the place of its `submit` among the coordinator's
    /// ledger's entries. A job submitted again under a name is another submission, and what was
    /// sent for the one is not taken for the other.
    pub submission: u64,
    /// Which arrangement of the submission's work this is: the place among the coordinator's
    /// ledger's entries of the one that last changed where the job's parts are, or that began its
    /// runners again ([`crate::Change::Differs`]). The same on every member told it, greater for
    /// each later arrangement of the submission, and the same again when a coordinator that takes
    /// up its ledger tells it again. A runner says the arrangement it runs under on every
    /// [`Tensor`] it sends: so a receiver tells a tensor sent anew by a runner that started again
    /// from one sent again by the same runner after a count was lost. It runs under one, but for
    /// two that run on through a later one that leaves them where they are, and say that from then
    /// on: a learner's ([`crate::Edge::take`]), and that of a copy, of a part whose copies share
    /// the job's items, whose device and number there are the same in both. What those send goes to
    /// the coordinator, which takes it whatever its arrangement.
    pub arrangement: u64,
    pub graph: Graph,
    /// Each input's items, by hash, in order: every input has as many.
    pub items: Vec<InputItems>,
    /// The items still to run, in order, each counted from 0.
    pub pending: Vec<u64>,
    /// The job is a service ([`crate::Change::Submit`]): items are asked of it while it runs
    /// ([`Control::Asked`]), and its runners, through their pending items, wait for more until
    /// they are stopped. Written only when true (version 3).
    #[cfg_attr(
        feature = "graph",
        serde(default, skip_serializing_if = "crate::is_false")
    )]
    pub service: bool,
    /// Of `pending`, the items a service was asked interactively ([`Control::Asked`]), in order:
    /// the runner that reads the job's inputs takes each ahead of the rest at its next item.
    /// Written only when there are some (version 3).
    #[cfg_attr(
        feature = "graph",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub interactive: Vec<u64>,
}

/// A job's [`Work`] as a [`Control::Placed`] says it. `items` is said only when the word before it
/// on the channel held no work of this submission: otherwise it is absent, and the items are the
/// ones that word gave. `pending` is the pending items as runs, each `[first, end)`: so a job of
/// 100 000 items with none run is `[[0, 100000]]`.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct WorkTold {
    pub submission: u64,
    pub arrangement: u64,
    pub graph: Graph,
    #[cfg_attr(
        feature = "graph",
        serde(
            default,
            deserialize_with = "present",
            skip_serializing_if = "Option::is_none"
        )
    )]
    pub items: Option<Vec<InputItems>>,
    pub pending: Vec<[u64; 2]>,
    #[cfg_attr(
        feature = "graph",
        serde(default, skip_serializing_if = "crate::is_false")
    )]
    pub service: bool,
    /// [`Work::interactive`] as runs, each `[first, end)`.
    #[cfg_attr(
        feature = "graph",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub interactive: Vec<[u64; 2]>,
}

/// Every item of the input `input` of `job`'s work, held by `holder` for `reader`: a [`Holding`]
/// of each, at the bytes and the keep the job's graph gives the input.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct ItemsHeld {
    pub job: String,
    pub input: String,
    pub holder: String,
    pub reader: String,
}

/// The words on a job's channel by which a member whose part reads a blob fetches it from the
/// member that holds it ([`Holding`]): the reader asks for it by hash, and the holder answers with
/// the blob, its bytes in the body, or says why it does not give it. The holder gives a blob only
/// to a reader the coordinator named for it, announced at the blob's `keep` or above. The reader
/// checks the bytes against the hash before it keeps them. And on a probe channel to the
/// coordinator ([`PROBE`]), the one probe a member's program times before its first join.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(
    feature = "graph",
    serde(rename_all = "snake_case", deny_unknown_fields)
)]
pub enum Fetch {
    /// The reader's: the blob of this hash.
    Ask { hash: String },
    /// The holder's: the blob, its `bytes` following in the body.
    Blob { hash: String, bytes: u64 },
    /// The holder's: it does not give the blob, and why, in words.
    NotGiven { hash: String, reason: String },
    /// The member's, on a probe channel to the coordinator ([`PROBE`]), its one word there: `bytes`
    /// bytes the coordinator makes, to time from this ask to the last of them read. They are of
    /// no blob and no job: nothing keeps them, and the ledger holds only the rate the member's
    /// join states. The rate is of the link to the coordinator, not to the member a weight will
    /// come from: one figure for every link.
    Probe { bytes: u64 },
    /// The coordinator's answer to [`Fetch::Probe`]: the `bytes` asked for follow in the body.
    /// One it does not serve it answers with [`Refused`], and closes the channel.
    Probed { bytes: u64 },
}

/// What the member a job's channel was opened to says of the [`Tensor`]s it takes on it: how many
/// it has counted on the channel so far, always the first of those sent.
///
/// A tensor for a part it judges by the arrangement it was sent under ([`Tensor::arrangement`])
/// against its own for the job ([`Work::arrangement`]):
/// - **its own:** the tensor is for its runner. Counted at once if its item (its `step`) is the
///   one the runner is on, or an earlier one; one for a later item kept uncounted until the runner
///   reaches it, so that what it holds ahead of its runner is bounded by what its senders hold
///   uncounted. One for an item the runner passed or already took, or one it holds already, was
///   sent again after a count was lost: counted, as the one held is if it holds one, and not kept.
/// - **an earlier one:** its sender's runner is one the coordinator has replaced. Counted at once,
///   and not kept.
/// - **a later one, or none here:** this member is not told yet. It waits a while to be told, then
///   refuses it until it is ([`Refused`]), and the sender sends it again.
///
/// A result it counts at once, whatever its arrangement. A channel on which more is sent
/// uncounted than a sender holds, 128 tensors and 64 MiB of them unless one alone, it refuses for
/// good. One count may cover more than one tensor. The member that sends holds each tensor until a
/// count covers it, and sends it again on a new channel if this one ends first: a tensor refused,
/// or lost with its channel, is not lost with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct Taken {
    pub tensors: u64,
}

/// What the member a job's channel was opened to says, in place of a count, when it does not take
/// the channel or the tensor sent next on it, before it closes the channel: why, in words, and
/// whether a word from the coordinator could lift it. `until_told` is true for what it refuses on
/// what is placed on it: the job not placed there, the part the tensor enters not run there, the
/// sender not running the part it names. The member that sends then sends it again, as it does
/// on a channel ended with no reason. It is false for what no word lifts, such as an edge the
/// job's graph does not have, a dtype or a size the edge does not carry, a step past the job's
/// items, or a word that is neither a tensor nor an ask for a blob. Then the sender's part fails
/// ([`Control::Failed`]), unless `submission`, the submission of the job's work the refusal was
/// judged by, is not the sender's: a member told of a new submission later than the sender judges
/// by the old one's graph, and that refusal is sent again too.
///
/// `taken` is how many tensors it took on the channel before the one it refuses, counted or held
/// ahead uncounted, when what it refuses is a tensor: the part that made that one fails, at its
/// item, and not the one that made the first tensor not counted.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct Refused {
    pub reason: String,
    pub until_told: bool,
    #[cfg_attr(
        feature = "graph",
        serde(
            default,
            deserialize_with = "present",
            skip_serializing_if = "Option::is_none"
        )
    )]
    pub submission: Option<u64>,
    #[cfg_attr(
        feature = "graph",
        serde(
            default,
            deserialize_with = "present",
            skip_serializing_if = "Option::is_none"
        )
    )]
    pub taken: Option<u64>,
}

/// A blob a part reads, as the coordinator says where it is: the job, the blob, the member that
/// holds it, and the member whose part reads it.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct Holding {
    pub job: String,
    pub hash: String,
    pub bytes: u64,
    pub keep: Trust,
    pub holder: String,
    pub reader: String,
}

/// A member the coordinator announces to another, as sharing a job with it: where it answers, if
/// it does, and the serial of the certificate it joined on. A channel for the job is taken from
/// it only on that certificate: an ended lease does not come back on its old one.
///
/// Where it answers is the address its control channel came from, with the port its join gave;
/// for the coordinator itself, the address the member told reached it at. A member whose own
/// start file gives the announced member an address dials that one instead, as the host wrote
/// it, as it always does the coordinator.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct Announced {
    pub member: String,
    /// Where it answers; `None` for a member that only dials, which dials this one instead.
    #[cfg_attr(
        feature = "graph",
        serde(
            default,
            deserialize_with = "present",
            skip_serializing_if = "Option::is_none"
        )
    )]
    pub address: Option<String>,
    /// Its certificate's serial, in hexadecimal.
    pub serial: String,
    /// Its trust, as the pool holds it: a holder gives it a blob only at the blob's `keep` or
    /// above.
    pub trust: Trust,
}
