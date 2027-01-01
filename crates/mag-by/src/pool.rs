//! The words of a pool: its members and devices, what each device offers, where a job's parts
//! are, what happens, the record of each run of the placement loop, the pool as an author sees
//! it, and the ledger of what the pool was told.
//!
//! `mag-mar` on each member reports offers and carries out placements; `mag-mortar` runs the loop
//! and keeps the record. Both speak these words, and a ledger keeps the record.
//!
//! With the `graph` feature each word has serde, written as the graph file's words are: snake
//! case, unknown fields refused, and an option present with a value or left out, never `null`.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

#[cfg(feature = "graph")]
use crate::graph::present;
use crate::{Backend, DeviceKind, Dtype, Graph, Stamp, Tolerance, Trust, Unit};

/// The ledger's `format`.
pub const LEDGER_FORMAT: &str = "mag-ledger";

/// The ledger's `version` this crate writes. It reads versions 1 and 2 too, to the same meaning.
///
/// Version 2 carries the graph file's version 2 in its submissions, each with the host's
/// [`Stamp`]; a member's `trust` where version 1 had `remote`; the levels in a guard's removal
/// and the new removal by a stamp; a record's `lowered` where version 1 had `marked_remote`; and
/// in its header the version of `mag-mortar` that wrote it and the ledger it follows.
///
/// Version 3 only adds to version 2, so that every line of version 2 is a line of version 3: a
/// submission's data, by hash ([`InputItems`]); the end of a member's lease on a certificate
/// ([`Change::Ended`]); a take-back by need ([`Change::GiveUp`]); a member's report with no device,
/// or of the rate it fetches at ([`Change::Report`]); each step a part ran ([`Change::Step`]),
/// each result counted ([`Change::Result`]), a job that ended because it was done
/// ([`Change::Done`]) and one that ended because a part failed ([`Change::Failed`]); the blobs a
/// member held above its trust and drops ([`Change::Dropped`]); the units a member carries
/// ([`Member::units`]) and a candidate removed for a unit ([`Removal::Unit`]); a running job a
/// candidate moves on a join ([`Candidate::moved`], [`Move::Migrate`]); and what a member said it
/// runs at its join, where it differs from the ledger ([`Change::Differs`]). It closed with M-1's
/// acceptance on 2026-12-11: a record added after it is version 4.
///
/// Version 4 only adds to version 3: a step not settled ([`Change::Step`]'s `settled`); a service
/// ([`Change::Submit`]'s `service`) and items asked of it ([`Change::Ask`], [`Event::Asked`]); a
/// run of the loop on the coordinator's timer while a job waits ([`Change::Tick`],
/// [`Event::Tick`]); the parts kept off devices before listing ([`Record::kept_off`]) and a group
/// too large for a device alone ([`Removal::Alone`]); the copies a candidate takes off a running
/// job ([`Move::Squeeze`]); and a running job stopped ([`Move::Stop`]); and the figure a candidate
/// priced a job's parts at where other jobs' parts share their device ([`Candidate::shares`]) and a
/// share's trial ([`Trial::slowed`]); a fetch ahead of a move asked ([`Record::fetch_ahead`]) and
/// answered ([`Change::Fetched`]); and the count of a part's copies on a device
/// ([`Arrangement::counts`]) and the copy that ran a step ([`Change::Step`]'s `copy`); for a job
/// with state (M-6.4), its submission's graph of version 3 with back parts ([`crate::Part::with`]),
/// the bytes a step sent ([`Change::Step`]'s `sent`), a part's state written ([`Change::State`],
/// [`Event::State`]), a candidate removed for a job's state ([`Removal::Stateful`]) and a job with
/// state ended for a place it lost ([`Record::lost`]); and the rates a chosen candidate promised
/// ([`Candidate::rates`]).
/// It closed, as it is, with M-6's acceptance on 2026-12-20, as Bayan ruled on 2026-12-18.
///
/// Version 5 only adds to version 4, for a loop (M-2): its submission's graph of version 4, with
/// an edge's `take`, `stale` and `version_of` and the job's `seed` ([`crate::Edge::take`],
/// [`crate::Edge::stale`], [`crate::Edge::version_of`], [`crate::Job::seed`]); a weight's next
/// version ([`Change::Weights`], [`Event::Weights`]) and each version given to a member
/// ([`Change::WeightsGiven`], [`Event::WeightsGiven`]); the version a step began under, its item's
/// seed and the items it took ([`Change::Step`]'s `version`, `seed` and `took`); and a result too
/// old to be taken ([`Change::Stale`], [`Event::Stale`]). It closed, as it is, with M-2's
/// acceptance on 2027-01-01, with the graph file's version 4 and the wire's version 4: a record
/// added after it is version 6.
pub const LEDGER_VERSION: u64 = 5;

/// The pool file's `format`: a pool's [`Description`].
pub const POOL_FORMAT: &str = "mag-pool";

/// The pool file's `version` this crate writes. It reads version 1 too, to the same meaning.
///
/// Version 2 gives each member its `trust` where version 1 had `remote`.
pub const POOL_VERSION: u64 = 2;

/// A machine in the pool, running `mag-mar`: one lease of the host's.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct Member {
    /// A DNS name in lower case, as [`is_member_name`] takes it: the member's certificate
    /// carries it so.
    #[cfg_attr(
        feature = "graph",
        schemars(
            regex(
                pattern = r"^(?!(.*\.)?[0-9]+$)[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?(\.[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?)*$"
            ),
            length(min = 1, max = 253)
        )
    )]
    pub name: String,
    /// How far the host trusts it. Nothing kept at a higher level is placed on its devices.
    pub trust: Trust,
    /// Seconds within which the member gives a device back when the host takes it back. Finite,
    /// and not below 0: a member given 0 gives its devices back at once, with no time to say it
    /// leaves, as a host that takes them back without warning allows.
    #[cfg_attr(feature = "graph", schemars(range(min = 0.0)))]
    pub give_back_seconds: f64,
    /// The units its program carries, by name and version, as it said when it joined: a part
    /// whose unit is not among them is not placed on its devices. Left out, as a pool file
    /// written by hand and every ledger before version 3 leave it, the member is taken to carry
    /// every unit. Of two reports for one member, the later stands: the program that joined last
    /// is the one that runs.
    #[cfg_attr(
        feature = "graph",
        serde(
            default,
            deserialize_with = "present",
            skip_serializing_if = "Option::is_none"
        )
    )]
    pub units: Option<Vec<Unit>>,
    /// The rate its program fetched blobs from the pool's other members at, in bytes a second,
    /// as it said when it joined: what a move that has it fetch a weight, or take an edge's
    /// tensors from another member, is priced at. Measured by the program: from the probe of
    /// the coordinator's bytes it times once before its first join ([`crate::Fetch::Probe`]) until
    /// its own fetches have kept as many bytes, and from then from those fetches, the bytes kept
    /// over the seconds from asking to keeping. Either way one figure for every link: the probe's
    /// is of the link to the coordinator, not to the member a weight will come from. Left out by a
    /// program whose probe failed and that has fetched nothing yet, by a pool file written by hand
    /// and by every ledger before it, when the loop takes an estimate
    /// (`mag_mortar::FETCH_BYTES_PER_SECOND`). Of two reports for one
    /// member, the later's stands where it states one. The loop takes a rate not above 0, or not
    /// finite, as none stated, and one under a byte a second as a byte a second.
    #[cfg_attr(
        feature = "graph",
        serde(
            default,
            deserialize_with = "present",
            skip_serializing_if = "Option::is_none"
        )
    )]
    pub fetch_bytes_per_second: Option<f64>,
}

/// Whether `name` may name a member: a DNS name in lower case, since the member's certificate
/// carries its name as a DNS name, and DNS names are compared without regard to case. Labels of
/// `a` to `z`, `0` to `9` and `-`, each of 1 to 63 bytes and neither beginning nor ending with
/// `-`, joined by `.`, at most 253 bytes in all, the last label not all digits, so that no name
/// reads as an address. The pool file and the start file refuse any other.
pub fn is_member_name(name: &str) -> bool {
    let label = |l: &str| {
        let b = l.as_bytes();
        !b.is_empty()
            && b.len() <= 63
            && b[0] != b'-'
            && b[b.len() - 1] != b'-'
            && b.iter()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == b'-')
    };
    !name.is_empty()
        && name.len() <= 253
        && name.split('.').all(label)
        && name
            .rsplit('.')
            .next()
            .is_some_and(|last| !last.bytes().all(|c| c.is_ascii_digit()))
}

/// A device: its member, and its index on that member.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct DeviceId {
    pub member: String,
    pub index: u32,
}

/// `member/index`, as `workstation/0`.
impl fmt::Display for DeviceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.member, self.index)
    }
}

/// What a device gives the pool now.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct Offer {
    pub device: DeviceId,
    pub backend: Backend,
    /// The memory it can give: what is free of anything else holding it.
    pub memory_bytes: u64,
    /// The tolerance classes its measured bounds meet.
    pub tolerances: Vec<Tolerance>,
    /// The dtypes it computes in.
    pub dtypes: Vec<Dtype>,
    /// Its time per step for each part kind it has run or estimated.
    pub costs: Vec<Cost>,
}

/// A part kind's time on a device, per step, at the batch the device's memory allows.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct Cost {
    pub unit: Unit,
    pub seconds_per_step: f64,
    /// How far a measurement may be from the prediction, relative: taken from past differences
    /// between the two.
    pub band: f64,
    /// Not measured on this device: estimated from the part's shapes, and so to be probed, not
    /// trusted.
    pub estimate: bool,
}

/// Where a part is.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(rename_all = "snake_case"))]
pub enum Place {
    /// Not placed: its job waits.
    Waiting,
    /// On one device.
    On(DeviceId),
    /// A replicable part's copies, each pulling items from one queue: on each device named once,
    /// one copy, or as many as the arrangement's [`Arrangement::counts`] say.
    Copies(Vec<DeviceId>),
}

/// Where each part of one job is, in the graph's order of parts.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct Arrangement {
    pub job: String,
    pub places: Vec<Place>,
    /// The devices of a part's copies that hold more than one of them, and how many; on every
    /// other device of its copies, one. Written only where some device holds more than one, so
    /// that an arrangement of one copy a device reads as it did before ledger version 4.
    #[cfg_attr(
        feature = "graph",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub counts: Vec<CopyCount>,
}

impl Arrangement {
    /// The arrangement of `job` at `places`, one copy on each device of a part's copies.
    pub fn new(job: impl Into<String>, places: Vec<Place>) -> Arrangement {
        Arrangement {
            job: job.into(),
            places,
            counts: Vec::new(),
        }
    }

    /// How many copies of the part `part` (its index in the graph's order) `device` holds: as
    /// [`Arrangement::counts`] say, else one where the part is on it, else none.
    pub fn copies(&self, part: usize, device: &DeviceId) -> u32 {
        let on = match self.places.get(part) {
            Some(Place::On(d)) => d == device,
            Some(Place::Copies(on)) => on.contains(device),
            _ => false,
        };
        if !on {
            return 0;
        }
        (self.counts.iter())
            .find(|c| c.part == part && &c.device == device)
            .map_or(1, |c| c.copies)
    }
}

/// How many copies of one part one device holds, where it is more than one: `part` is the part's
/// index in the graph's order, as in [`Arrangement::places`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct CopyCount {
    pub part: usize,
    pub device: DeviceId,
    pub copies: u32,
}

/// What the loop runs on.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(
    feature = "graph",
    serde(rename_all = "snake_case", deny_unknown_fields)
)]
pub enum Event {
    /// A job is submitted.
    Arrival { job: String },
    /// A job finishes, or is withdrawn.
    End { job: String },
    /// A device joins the pool.
    Join { device: DeviceId },
    /// A device leaves, or the host takes it back.
    Leave { device: DeviceId },
    /// A device's offer changes.
    OfferChanged { device: DeviceId },
    /// A measured cost leaves its predicted band.
    Drift { job: String, part: String },
    /// A job's deadline comes at risk.
    DeadlineAtRisk { job: String },
    /// A member's lease ended on a certificate: the loop does not run on it.
    LeaseEnded { member: String },
    /// A member reported itself offering no device, or the rate it fetches at while joined: no
    /// running job is weighed for a move onto another device on it, as on [`Event::Join`]; a
    /// spread onto a device freed and not yet weighed is, as on any run (version 3).
    Reported { member: String },
    /// The coordinator's timer ran the loop while a job waited ([`Change::Tick`]): as on a report,
    /// no running job is weighed for a move onto another device on it; a spread onto a device
    /// freed and not yet weighed is, as on any run (version 4).
    Tick,
    /// The host took a device back by need, and the pool gave up `device`: then it is as
    /// [`Event::Leave`]. `weighed` is every device that met the need, with the score the pool
    /// loses by it, in the order the pool ranked them; empty when no device met it (version 3).
    GivenUp {
        device: DeviceId,
        weighed: Vec<Weighed>,
    },
    /// A part ran a step on an item: the loop does not run on it (version 3).
    Step {
        job: String,
        part: String,
        item: u64,
    },
    /// A result of a job was counted: the loop does not run on it (version 3).
    Result {
        job: String,
        part: String,
        item: u64,
    },
    /// A part of a job with state wrote its state ([`Change::State`]): the loop does not run on
    /// it (version 4).
    State { job: String, part: String },
    /// The next version of a part's weight was written ([`Change::Weights`]): the loop does not
    /// run on it (version 5).
    Weights {
        job: String,
        part: String,
        blob: usize,
        version: u64,
    },
    /// A version of a part's weight was given to a member ([`Change::WeightsGiven`]): the loop
    /// does not run on it (version 5).
    WeightsGiven {
        job: String,
        part: String,
        blob: usize,
        version: u64,
        member: String,
    },
    /// A result too old to be taken was not ([`Change::Stale`]): the loop does not run on it
    /// (version 5).
    Stale {
        job: String,
        part: String,
        item: u64,
    },
    /// Items were asked of a service ([`Change::Ask`]): their numbers are `first` and the
    /// `count - 1` after it. The loop does not run on it (version 4).
    Asked {
        job: String,
        key: String,
        first: u64,
        count: u64,
    },
    /// A job is done, every result in, and ends: then it is as [`Event::End`] (version 3).
    Done { job: String },
    /// A part of a job failed, and the job ends: then it is as [`Event::End`] (version 3).
    Failed { job: String },
    /// A member held blobs above its trust, and drops them: the loop does not run on it
    /// (version 3).
    Dropped { member: String },
    /// The member of `device` fetched blobs ahead of a move ([`Change::Fetched`]): the loop runs,
    /// weighing the running jobs' moves onto `device` as at its join (version 4).
    Fetched { device: DeviceId },
    /// What a member said it runs at its join differs from the ledger ([`Change::Differs`]): the
    /// loop does not run on it, and no part moves. `began` is the jobs whose runners begin again,
    /// under this entry's place as their arrangement number, in the order the change names them
    /// (version 3).
    Differs { member: String, began: Vec<String> },
}

/// A device the pool weighed giving up for a need, and the score it loses by it: see
/// [`Event::GivenUp`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct Weighed {
    pub device: DeviceId,
    pub loss: f64,
}

/// How a candidate changes the current arrangement.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(
    feature = "graph",
    serde(rename_all = "snake_case", deny_unknown_fields)
)]
pub enum Move {
    /// Waiting parts onto devices with memory free.
    Fit,
    /// A chain onto more devices, or more copies of a replicable part.
    Spread,
    /// Parts into the memory another job leaves free on a device.
    Share,
    /// Copies of a running job's replicable parts taken off devices a waiting job is placed on
    /// in the same candidate, the job keeping a copy of each part and its other parts where they
    /// are (version 4): each copy taken, as its part's name and its device, in the order of the
    /// parts and then of the devices.
    Squeeze { taken: Vec<(String, DeviceId)> },
    /// A running job with no end stopped whole, every part of it waiting, for a starved job no
    /// candidate without a stop places, on a device it held (version 4). Its [`Moved`] has rate 0
    /// and a gain of 0 by rule.
    Stop,
    /// The arrival, or a job of lower priority, left in the queue.
    Wait,
    /// A running job's parts onto a device that joined, its other parts where they are (J6,
    /// version 3): the job's runners begin again, and each item without a result runs again from
    /// its first part, but for the copies that stay ([`crate::Work::arrangement`]) and what they
    /// hold. A move that only adds copies of a running job's replicable parts there is
    /// [`Move::Spread`].
    Migrate,
}

/// Why a candidate was removed before it was scored, or why a device was given no copy of a
/// replicable part.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(
    feature = "graph",
    serde(rename_all = "snake_case", deny_unknown_fields)
)]
pub enum Removal {
    /// The device is not in the pool.
    NoDevice { device: DeviceId },
    /// The parts placed on a device need more memory than it offers, together: each group fits
    /// it alone (version 4; before it, a group that does not fit alone too), or a copy does not
    /// fit beside them.
    Memory { device: DeviceId },
    /// The device's memory does not hold a group's parts, those that go on one device, even with
    /// nothing else on it: for a chain, the chain's memory together, not each part's alone. Kept
    /// off before listing (version 4).
    Alone {
        parts: Vec<String>,
        device: DeviceId,
    },
    /// The device's bounds do not meet the part's tolerance class.
    Tolerance { part: String, device: DeviceId },
    /// The device does not compute in a dtype one of the part's edges carries.
    Dtype { part: String, device: DeviceId },
    /// The part is pinned elsewhere.
    Pin { part: String, device: DeviceId },
    /// The device's member does not carry the part's unit.
    Unit { part: String, device: DeviceId },
    /// The part carries data kept at a level above the trust of the device's member: `keep` is
    /// the part's level, `trust` the member's (`outside` for a member the pool does not know).
    Guard {
        part: String,
        device: DeviceId,
        keep: Trust,
        trust: Trust,
    },
    /// The device is not among those the job's stamp allows.
    Stamp { job: String, device: DeviceId },
    /// The job's need is not met: its rate is below the rate it declared.
    Need { job: String },
    /// The candidate moves a running job whose gain and stop overlap in their bands, and two
    /// stops, there and back, are more than its trial may take (`Moved::trial_seconds`): where the
    /// prediction cannot say that the move pays and a trial is too dear, the job stays (version 3).
    Trial { job: String },
    /// The candidate moves a placed part of a running job that holds state
    /// ([`crate::Graph::holds_state`]: a part of a `with` pair, or a learner), or stops such a
    /// job, or places such a part from waiting beside another job's part: its state is on its
    /// device and is not moved (version 4, M-6.4). Since graph version 4 the part's, not the
    /// job's: the job's parts that hold no state are moved as any are (M-2).
    Stateful { job: String },
    /// The device's copy of a learner's source is late: its item and its version's lag, `seconds`,
    /// the device's settled figure, are more than `bound`: the staleness in version periods, the
    /// period worked with the copy counted, less a step of the learner's; or, for the copy beside
    /// the learner, the staleness times what the learner's step leaves of a period. Its results
    /// would come too old to be taken (version 5, M-2). Written in the entry that takes the copy
    /// off, or, of a device with more copies than one, sets their count back to the one before, and
    /// as each later candidate leaves the device out.
    Late {
        part: String,
        device: DeviceId,
        seconds: f64,
        bound: f64,
    },
}

/// The reason in words, for a person reading a plan.
impl fmt::Display for Removal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Removal::NoDevice { device } => write!(f, "{device} is not in the pool"),
            Removal::Memory { device } => write!(
                f,
                "{device} has not the memory for all the parts that would be on it"
            ),
            Removal::Alone { parts, device } => write!(
                f,
                "{device} has not the memory for {} even alone",
                parts.join(" and ")
            ),
            Removal::Tolerance { part, device } => write!(
                f,
                "{device}'s measured bounds do not meet {part}'s tolerance class"
            ),
            Removal::Dtype { part, device } => write!(
                f,
                "{device} does not compute in a dtype that {part}'s edges carry"
            ),
            Removal::Pin { part, device } => {
                write!(
                    f,
                    "{part} is pinned to a member or backend that {device} is not"
                )
            }
            Removal::Unit { part, device } => {
                write!(f, "{device}'s member does not carry {part}'s unit")
            }
            Removal::Guard {
                part,
                device,
                keep,
                trust,
            } => write!(
                f,
                "the guard: {part} carries data kept at {keep}, and {device}'s member is trusted \
                 only at {trust}"
            ),
            Removal::Stamp { job, device } => {
                write!(f, "{device} is not among the devices {job}'s stamp allows")
            }
            Removal::Need { job } => {
                write!(f, "{job} would run below the rate it needs")
            }
            Removal::Trial { job } => write!(
                f,
                "{job}'s move may or may not pay, and trying it would cost more than its trial may \
                 take"
            ),
            Removal::Stateful { job } => write!(
                f,
                "{job} has state on its devices, which is not moved, and it runs alone where it is \
                 placed"
            ),
            Removal::Late {
                part,
                device,
                seconds,
                bound,
            } => write!(
                f,
                "{device}'s copy of {part} is late: its item and its version's lag take {seconds} \
                 s, and its results are taken in time only within {bound} s"
            ),
        }
    }
}

/// One candidate arrangement of the jobs an event touches.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct Candidate {
    pub arrangements: Vec<Arrangement>,
    pub moves: Vec<Move>,
    /// Why it was removed, if it was.
    #[cfg_attr(
        feature = "graph",
        serde(
            default,
            deserialize_with = "present",
            skip_serializing_if = "Option::is_none"
        )
    )]
    pub removed: Option<Removal>,
    /// The devices given no copy of a replicable part, each with why: a candidate keeps the
    /// devices that may take a copy and have room for it, and says why it left out the rest.
    pub left_out: Vec<(String, Removal)>,
    /// Its predicted score, if it was not removed.
    #[cfg_attr(
        feature = "graph",
        serde(
            default,
            deserialize_with = "present",
            skip_serializing_if = "Option::is_none"
        )
    )]
    pub score: Option<f64>,
    /// The score's band, relative.
    #[cfg_attr(
        feature = "graph",
        serde(
            default,
            deserialize_with = "present",
            skip_serializing_if = "Option::is_none"
        )
    )]
    pub band: Option<f64>,
    /// Each running job it moves, with what moving it costs and gains, in the order of
    /// `arrangements` after the jobs the event touched (version 3; none before).
    #[cfg_attr(
        feature = "graph",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub moved: Vec<Moved>,
    /// Each job with parts on a device that parts of another job are on too, under the
    /// candidate, and the figure its parts there were priced at: in the order of the devices,
    /// then of the jobs' names (version 4; none before).
    #[cfg_attr(
        feature = "graph",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub shares: Vec<Share>,
    /// On the candidate chosen only, each job it places, in the order of the pool's jobs, with
    /// the rate the candidate's score was worked from: what was promised, which the job's later
    /// steps are read against ([`Predicted`]). None on any other candidate, nor where none is
    /// chosen (version 4; none before).
    #[cfg_attr(
        feature = "graph",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub rates: Vec<Predicted>,
}

/// A job's rate as the rate model predicts it under the candidate chosen, in items a second, with
/// its band, relative: the same figure the candidate's score was worked from. Of a job with state
/// ([`crate::Part::with`]) it is the serial rate: an item's seconds are the sum of its parts'
/// steps, forward and back, and its crossings both ways, so its steps are read against it summed
/// over an item, never one by one (version 4, M-6.4).
///
/// The costs it is worked from are of steps run back to back. A member that waits between a
/// serial job's steps, for another member's part and the link, can run them slower than that:
/// on the Mac a member whose thread slept 36 ms between items ran an item's steps 3.2 times
/// their back-to-back seconds. How long a member waits is the arrangement's, not the device's,
/// so no offer states it; the job's own steps, read against this rate, are what show it.
///
/// A job with state is weighed against its need when it is placed, from these costs, and is not
/// taken off for its need once it runs. Divided across members it may run slower than that, and it
/// keeps its place. Its need then only guards it against other jobs: a candidate that would take
/// its rate as modelled below its need is removed, unless it is below it already and the candidate
/// leaves it no slower, and a share's trial beside it that finds its measured rate below its need
/// sends the newcomer back. Nothing moves it to meet its need, so a need on such a job is a floor
/// the pool aimed at, not one it holds.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct Predicted {
    pub job: String,
    pub rate: f64,
    pub band: f64,
}

/// A job's parts on a device that parts of other jobs share under a candidate, and what the rate
/// model took for them: the seconds an item of the job takes on the device, with their band.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct Share {
    pub job: String,
    pub device: DeviceId,
    pub figure: Figure,
    /// The seconds an item of the job takes on the device: measured, the mean of its parts'
    /// steps there while the same parts of the other jobs stepped beside them, summed over its
    /// parts there; summed, the device's load, every part placed on it at its cost.
    pub seconds: f64,
    /// Their band, relative: measured, the widest spread of the steps; summed, the widest band
    /// of the costs summed.
    pub band: f64,
}

/// Where the seconds of a [`Share`] came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(rename_all = "snake_case"))]
pub enum Figure {
    /// Measured while the same parts of the other jobs shared the device.
    Measured,
    /// Not measured: the device's load summed from each part's cost.
    Summed,
}

/// A running job a candidate moves on a join (J6), and the two figures the move is weighed by,
/// each with its band in seconds: the seconds its progress stops, and the seconds it saves on the
/// items it has left. The candidate scores the job at its rate over what it has left,
/// `items_left / (stop_seconds + items_left / rate)`, so that the move is charged once and wins,
/// for this job, only where `gain_seconds` is more than `stop_seconds`.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct Moved {
    pub job: String,
    /// Its items without a result: of the items its submission handed in, those some part with
    /// an edge out of the job has no result for. 0 for a job with no end, which a squeeze or a
    /// spread moves (version 4).
    pub items_left: u64,
    /// Its rate where it runs now, in items a second.
    pub rate_now: f64,
    /// Its rate under the candidate, in items a second: the rate model's there, `modelled`, with
    /// the edges that change timed on the side where they cross, `rate_now × (1 / rate_now +
    /// crossing_stops_seconds) / (1 / modelled + crossing_begins_seconds)`.
    pub rate: f64,
    /// Seconds to fetch the weights each part moved holds to a member that does not hold them,
    /// each member's bytes at its rate in `fetch_rates`.
    pub fetch_seconds: f64,
    /// The rate each member was priced at that would fetch a weight, or take an edge's tensors
    /// from another member, under the candidate or now: by name. Left out with none.
    #[cfg_attr(
        feature = "graph",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub fetch_rates: Vec<FetchRate>,
    /// Seconds the steps run on its items without a result took, since its runners last began, by
    /// the runners the move begins again: those steps run again.
    pub rerun_seconds: f64,
    /// Seconds of the steps in flight, which run again: for each member that runs parts of it
    /// now, half a step of the costliest of them there (not of a learner that stays, which runs
    /// on), and for each copy of a part whose copies share the items, which runs on its own, half
    /// a step on its device, unless it stays, since a step may have just begun or be nearly done.
    /// Its band is as much again.
    pub in_flight_seconds: f64,
    /// Seconds an item would spend on the edges between its parts that the move makes begin to
    /// cross from one member to another: each edge's bytes over the link's rate and a constant
    /// for the crossing, estimates both.
    pub crossing_begins_seconds: f64,
    /// Seconds an item spends now on the edges between its parts that cross from one member to
    /// another and that the move makes stop crossing, taken as `crossing_begins_seconds` is.
    pub crossing_stops_seconds: f64,
    /// The seconds its progress stops: `fetch_seconds`, `rerun_seconds` and `in_flight_seconds`
    /// together.
    pub stop_seconds: f64,
    /// How far the seconds stopped may be from `stop_seconds`, either way.
    pub stop_band_seconds: f64,
    /// The seconds saved on its items left: `items_left / rate_now` less `items_left / rate`. For
    /// a [`Move::Stop`] it is 0 by rule, and nothing reads it: its rate is 0.
    pub gain_seconds: f64,
    /// How far the seconds saved may be from `gain_seconds`, either way, from the bands of the
    /// costs each rate was taken from: wide where a cost is an estimate, as on a device the
    /// job's parts never ran on. For a [`Move::Stop`], 0 by rule.
    pub gain_band_seconds: f64,
    /// Where the two figures' bands overlap ([`Moved::overlaps`]): the seconds a trial of the
    /// move may take, 5% of the job's remaining time at the rate measured where it runs now. A
    /// move made with it is on trial; a candidate whose two stops are more is removed
    /// ([`Removal::Trial`]). Left out where the bands do not overlap, and in going back.
    #[cfg_attr(
        feature = "graph",
        serde(
            default,
            deserialize_with = "present",
            skip_serializing_if = "Option::is_none"
        )
    )]
    pub trial_seconds: Option<f64>,
}

/// The rate a move was priced at for a member's fetches: see [`Moved::fetch_rates`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct FetchRate {
    pub member: String,
    /// In bytes a second.
    pub bytes_per_second: f64,
    /// Whether the member stated it ([`Member::fetch_bytes_per_second`]); if not, it is the
    /// loop's estimate, with its band.
    pub stated: bool,
}

impl Moved {
    /// Whether the two figures' bands overlap, so that the prediction cannot say whether the move
    /// pays: the move is then tried, if a trial is cheap enough (`trial_seconds`).
    pub fn overlaps(&self) -> bool {
        (self.gain_seconds - self.stop_seconds).abs()
            <= self.gain_band_seconds + self.stop_band_seconds
    }
}

/// A unit's seconds a step on a device, as predicted and as measured: the steps of it that ran
/// there, as the pool was told them.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct Measured {
    pub unit: Unit,
    pub device: DeviceId,
    /// The seconds a step the loop takes from the device's offer, or estimates.
    pub predicted_seconds: f64,
    /// Its band, relative.
    pub predicted_band: f64,
    /// The mean of the steps' seconds.
    pub mean_seconds: f64,
    /// How many steps.
    pub count: u64,
}

impl Measured {
    /// How far the mean is from the prediction, relative to the prediction: above 0 where the
    /// steps took longer.
    pub fn difference(&self) -> f64 {
        (self.mean_seconds - self.predicted_seconds) / self.predicted_seconds
    }
}

/// The end of a move's trial (J6): what it measured, and whether the job went back. A move whose
/// gain and stop overlap in their bands is made on trial; the trial ends with the change that
/// finds each part moved with 8 steps on its new device, with the job's own step or result past
/// the trial's seconds once each part moved has one, or with any change past twice them. Going
/// back is weighed as any J6 move, from the rates measured on both sides, its own stop charged
/// and the first stop not counted again.
///
/// A raise's trial (J11) ends in one too: a count of a part's copies on a device raised
/// ([`Arrangement::counts`]), tried as a share is. Its `rate_before` and `rate_measured` are not
/// the job's: they are the items a second the part's copies on the devices raised ran there
/// alone, at the count before and at the count raised, each from their steps past the window.
/// Of copies a learner takes from ([`crate::Edge::take`]) they are the job's: the rate its loop
/// runs at with what those copies ran at each count, the other copies' figures as they are at the
/// end. The count goes back where `rate_measured`, at the top of its mean's band, is below
/// `rate_before`, or the job's need breaks. Where another job's part came beside the copies, or
/// they told fewer than two steps by the deadline, it is not judged, `rate_measured` is 0, and
/// the count stays. It has no `back` and no `slowed`.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct Trial {
    pub job: String,
    /// The rate the move predicted, in items a second, and its band.
    pub rate_predicted: f64,
    pub rate_predicted_band: f64,
    /// The rate measured on trial: the rate model, on the seconds of the steps run since the
    /// move in place of the costs it predicted from.
    pub rate_measured: f64,
    /// The rate measured where it ran before the move: on the steps its runners ran there, a
    /// cost taken as measured once it had 8 steps.
    pub rate_before: f64,
    /// Each unit of the job on each device of either arrangement that ran a step of it, as the
    /// pool tallies it (the door's status gives the same): every step of the unit on the device
    /// the pool was told since it began, of any job, before the trial and during it. Not the steps
    /// the two rates are worked from, which are this job's alone: `rate_measured`'s since the
    /// move, `rate_before`'s since its runners last began before it. Where the device ran the unit
    /// before the trial, or for another job, its mean here is not the cost either rate took.
    pub costs: Vec<Measured>,
    /// Going back, as a J6 move weighs it: `rate_now` the rate measured on trial. Left out where
    /// it cannot go back: a device it was on left, or its old places break a constraint now.
    #[cfg_attr(
        feature = "graph",
        serde(
            default,
            deserialize_with = "present",
            skip_serializing_if = "Option::is_none"
        )
    )]
    pub back: Option<Moved>,
    /// Whether it went back: where going back's gain is more than its stop. For a share's trial,
    /// whether the job placed beside the others went back to waiting.
    pub went_back: bool,
    /// For a share's trial, each running job the job placed beside it slowed, with its rates alone
    /// and beside it (version 4; none for a move's trial). A job placed from waiting on a device
    /// that parts of running jobs share, at a figure summed ([`Figure::Summed`]), is placed on
    /// trial: the trial ends once the figure is measured for every job there, and the job placed
    /// goes back to waiting where the score of it and the jobs it slowed, each at its rate
    /// measured, at its priority over its best alone (its own as it was placed), is below that of
    /// the jobs it slowed alone, or a need breaks. A trial that ends otherwise, past its deadline
    /// or with a job it slowed moved meanwhile, is not judged, and the job stays: each
    /// `rate_shared` is left out. Its `rate_before` is 0 and it has no `back`.
    #[cfg_attr(
        feature = "graph",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub slowed: Vec<Slowed>,
}

/// A fetch ahead of a move, asked of the member of `device` as it joins (version 4): the move of
/// `job`, which has an end, onto `device` in the candidate the run would have chosen with every
/// fetch priced at no seconds, which it did not choose, would have the member fetch `blobs`, the
/// weights it does not hold. The member fetches them into its store while the job runs where it
/// is, and says so ([`Change::Fetched`]); the move is then weighed again with them held. A job has
/// one fetch ahead at a time: a run asks none of a job one is asked of until its member answers
/// it, the job ends, the device leaves, or no part of the job may go on the device any more.
/// Blobs fetched for a move no run chooses stay in the member's store, as any it holds.
///
/// The fetches not yet said fetched are the pool's, from the ledger alone
/// ([`Record::fetch_ahead`] and [`Change::Fetched`]): a coordinator begun again from its ledger
/// holds them as the one before it did, and asks each again of its member when it joins.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct FetchAhead {
    pub job: String,
    pub device: DeviceId,
    pub blobs: Vec<String>,
}

/// A running job a share's trial slowed ([`Trial::slowed`]): its rates, in items a second, alone
/// before the job beside it was placed, and beside it at the trial's end, each as the rate model
/// gives it from the steps measured.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct Slowed {
    pub job: String,
    pub rate_alone: f64,
    /// Left out where the trial was not judged: not measured beside the job placed.
    #[cfg_attr(
        feature = "graph",
        serde(
            default,
            deserialize_with = "present",
            skip_serializing_if = "Option::is_none"
        )
    )]
    pub rate_shared: Option<f64>,
}

/// One run of the placement loop: the event, every candidate, and the choice.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct Record {
    pub event: Event,
    pub candidates: Vec<Candidate>,
    /// The candidate committed, by index; `None` when nothing moved.
    #[cfg_attr(
        feature = "graph",
        serde(
            default,
            deserialize_with = "present",
            skip_serializing_if = "Option::is_none"
        )
    )]
    pub chosen: Option<usize>,
    /// Whether the candidates were too many to list and were generated greedily instead.
    pub greedy: bool,
    /// Members whose trust this event lowered below an earlier report's: of two reports for one
    /// member, the lower trust stands.
    pub lowered: Vec<String>,
    /// The trials of moves this change ended, each with what it measured and the choice, before
    /// the change's own run of the loop for any change but a step or a result (version 3).
    #[cfg_attr(
        feature = "graph",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub trials: Vec<Trial>,
    /// Why parts were kept off devices before any candidate was listed, for each job the run
    /// touched (the jobs waiting, and a running job a join weighs moving onto the device that
    /// joined, its copies' reasons for that device following its groups') whose reasons differ
    /// from its last record's that carries it: a job present with its reasons now, or with none,
    /// where none are left. A job absent is unchanged, or was not touched by this run: a running
    /// job's reasons are those of the last run that touched it, and may name a device that has
    /// left since. So a job's
    /// reasons are those of the last record since its submission that carries it, none if no
    /// record does ([`kept_off`], the one reader). The rule holds as long as the reasons depend
    /// only on the job, the offers and the members' trust and units, as they do.
    ///
    /// For each group of the job (a chain, or a part) and each device it may not go on: each part
    /// the device may not take, with the first reason why as the loop checks them (eligibility:
    /// pin, unit, stamp, guard, tolerance, dtypes); or, where every part may, the group's memory
    /// alone ([`Removal::Alone`]). In the order of the group, the pool's devices, and the group's
    /// parts (version 4; none before).
    #[cfg_attr(
        feature = "graph",
        serde(default, skip_serializing_if = "BTreeMap::is_empty")
    )]
    pub kept_off: BTreeMap<String, Vec<Removal>>,
    /// The fetches ahead of a move this run asks, after its choice ([`FetchAhead`]): none where
    /// the candidate it chose is the one it would choose with every fetch priced at no seconds
    /// (version 4; none before).
    #[cfg_attr(
        feature = "graph",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub fetch_ahead: Vec<FetchAhead>,
    /// The jobs with state this change ended as failed ([`Lost`]), in the order of the pool's
    /// jobs: a job with state that loses a place cannot be placed again, its state on that
    /// device gone, so it ends in the change that took the place (version 4, M-6.4).
    #[cfg_attr(
        feature = "graph",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub lost: Vec<Lost>,
}

/// A job with state ([`crate::Part::with`]) that a change took a place from, and that ended for
/// it as failed: its device left or was given back, a part of it is no longer eligible where it
/// is or its device holds more than it offers, or its member began its runners again. A job with
/// state holds its state on its devices, which the pool does not move, so it is not placed
/// again; the coordinator ends it as it ends a job a part of which failed (version 4, M-6.4).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct Lost {
    pub job: String,
    /// Why, as a failure: the part that lost its place, its member, and the reason.
    pub failure: Failure,
}

/// A job's reasons for parts kept off devices before listing, as a ledger's entries say them:
/// those of the last entry since the job's submission whose record carries the job, none if no
/// entry does. The one reader of [`Record::kept_off`]; [`Ledger::kept_off`] reads a ledger with
/// it.
pub fn kept_off<'a>(entries: &'a [Entry], job: &str) -> &'a [Removal] {
    for e in entries.iter().rev() {
        if let Some(reasons) = e.record.kept_off.get(job) {
            return reasons;
        }
        if matches!(&e.change, Change::Submit { graph, .. } if graph.job.name == job) {
            break;
        }
    }
    &[]
}

impl Ledger {
    /// A job's reasons for parts kept off devices before listing, as its entries say
    /// ([`kept_off`]).
    pub fn kept_off(&self, job: &str) -> &[Removal] {
        kept_off(&self.entries, job)
    }
}

/// A file format a pool reads, at the version it reads.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct Format {
    pub name: String,
    pub version: u64,
}

/// A job a pool holds, as the pool's description shows it.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct Held {
    /// Where its parts are. The job's name is the arrangement's.
    pub arrangement: Arrangement,
    pub priority: u32,
    /// Seconds it has waited since it arrived or last lost its place: 0 while it is placed.
    pub waited_seconds: f64,
}

/// The pool as an author sees it, as one virtual device: its members and what each device
/// offers, where each job it holds is and how long each waiting one has waited, and the file
/// formats it reads. An author reads it before writing a graph.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct Description {
    /// The pool's time, in seconds: the latest it has been told of.
    pub at: f64,
    /// Its members, each with the lowest trust and the shortest time to give a device back it was
    /// reported with.
    pub members: Vec<Member>,
    /// What each device offers, with the costs measured or estimated on it, in the order of the
    /// devices' ids.
    pub offers: Vec<Offer>,
    /// The jobs it holds, in the order they arrived.
    pub jobs: Vec<Held>,
    /// The file formats it reads.
    pub formats: Vec<Format>,
}

/// What a pool is told: the only ways its state changes.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(
    feature = "graph",
    serde(rename_all = "snake_case", deny_unknown_fields)
)]
pub enum Change {
    /// A job arrives, with the host's stamp on it, and the data it reads that the submission
    /// handed in, each input's items by hash (version 3; none in versions 1 and 2).
    ///
    /// `service`: the job is a service, with no end of its own: items are asked of it while it
    /// runs ([`Change::Ask`]), after those handed in here, and it runs until it is ended. Written
    /// only when true (version 4). A job that is not a service and is handed no items has no end
    /// the pool knows either, and runs nothing; it takes no ask.
    Submit {
        graph: Graph,
        stamp: Stamp,
        #[cfg_attr(
            feature = "graph",
            serde(default, skip_serializing_if = "Vec::is_empty")
        )]
        items: Vec<InputItems>,
        #[cfg_attr(
            feature = "graph",
            serde(default, skip_serializing_if = "crate::is_false")
        )]
        service: bool,
    },
    /// A job finishes, or is withdrawn.
    End { job: String },
    /// A device joins, with its member's report if the member has one to make.
    Join {
        #[cfg_attr(
            feature = "graph",
            serde(
                default,
                deserialize_with = "present",
                skip_serializing_if = "Option::is_none"
            )
        )]
        member: Option<Member>,
        offer: Offer,
    },
    /// A device leaves, or the host takes it back.
    Leave { device: DeviceId },
    /// The host takes back one device of `kind` within `deadline_seconds`, and `device` is the
    /// one given up: of the devices of the kind whose members give one back within the deadline,
    /// the one the pool loses least by, `coordinator`'s own last. Then it is as [`Change::Leave`];
    /// the record weighs the devices again, as [`Event::GivenUp`] (version 3).
    GiveUp {
        device: DeviceId,
        kind: DeviceKind,
        deadline_seconds: f64,
        coordinator: String,
    },
    /// A member's report, with no device: it joined offering none, or, joined, it said the rate
    /// it fetches at ([`crate::Control::FetchRate`]), its member as the pool holds it with that
    /// rate. The pool holds the member at the stricter of its reports, as it holds a join's, and
    /// at the later's units and fetch rate, each where it states one (version 3). Unlike a join,
    /// it weighs no move of a running job onto another device; a spread onto a device freed and
    /// not yet weighed it weighs, as any run does ([`Event::Reported`]).
    Report { member: Member },
    /// Nothing changed but the time: the coordinator runs the loop on its timer while a job waits,
    /// so that the job's aging, or a tie with waiting, is weighed without waiting for another
    /// change. As a report, it weighs no move of a running job onto another device; a spread onto
    /// a device freed and not yet weighed it weighs, as any run does ([`Event::Tick`]; version 4).
    Tick,
    /// A member's lease ended on the certificate of `serial`, in hexadecimal, as the member said
    /// when it left: a join on that certificate is refused for the pool's life, by any coordinator
    /// that takes up the ledger (version 3). Its devices' leaves are entries of their own.
    Ended { member: String, serial: String },
    /// The part `part` of `job` ran a step on the item `item` on `device`, under the arrangement
    /// `arrangement` of the job's work ([`crate::Work::arrangement`]), in `seconds`, as the
    /// device's member said: one entry for each step attempted, a step run again after its part
    /// was placed again included (version 3). The pool's arrangement is unchanged.
    ///
    /// `settled`: whether the seconds are the part's own, the device having had nothing of its
    /// runner's work queued when the step began and having finished what the step made when it
    /// ended
    /// ([`crate::Control::Stepped`]). Written only when false; a step without it is settled, as
    /// every step before it was, its outputs read back in host memory (version 4).
    ///
    /// `copy`: which of the part's copies on `device` ran it, counted from 0, as the member said
    /// ([`crate::Control::Stepped`]). Written only when not 0 (version 4).
    ///
    /// `sent`: the bytes the step's outputs sent to other members, as the member said
    /// ([`crate::Control::Stepped`]): at a division of a training job, a forward part's are the
    /// activations forward and a back part's the gradients back. Written only when not 0
    /// (version 4).
    ///
    /// `version`: the version of the part's weights its copy held when the step began, as the
    /// member said ([`crate::Control::Stepped`]): of the blob an edge gives versions of
    /// ([`crate::Edge::version_of`], [`Change::Weights`]). 0 is the submitted weights, and is a
    /// step's of any other part. Written only when not 0 (version 5).
    ///
    /// `seed`: the item's seed, [`crate::item_seed`] of the job's seed and `item`, which the
    /// coordinator computes and hands to the unit, the same on every run of the item. Written only
    /// for a job that states a seed ([`crate::Job::seed`]; version 5).
    ///
    /// `took`: for a step of a part with a `take` edge into it ([`crate::Edge::take`]), the items
    /// of the edge's source whose results the step took, as the coordinator gave them, each with
    /// a [`Change::Result`] and taken once. Such a step's `item` is its own number, from 0, and it
    /// makes the version `item + 1` of what its `version_of` edge gives. Written only when not
    /// empty (version 5).
    Step {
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
        #[cfg_attr(
            feature = "graph",
            serde(
                default,
                deserialize_with = "present",
                skip_serializing_if = "Option::is_none"
            )
        )]
        seed: Option<u64>,
        #[cfg_attr(
            feature = "graph",
            serde(default, skip_serializing_if = "Vec::is_empty")
        )]
        took: Vec<u64>,
    },
    /// The result of `part` for the item `item` of `job`, from `member`, kept by `hash`: written
    /// once for each part and item, before it is counted, so that a coordinator that takes up the
    /// ledger counts it and runs the item no more (version 3). The pool's arrangement is
    /// unchanged.
    Result {
        job: String,
        part: String,
        item: u64,
        member: String,
        hash: String,
        dtype: Dtype,
        shape: Vec<u64>,
    },
    /// Items asked of the service `job` ([`Change::Submit`]'s `service`), under the key `key` its
    /// asker chose: each input's items by hash, every input as many, numbered on from the job's
    /// items before them. A job holds one ask of each key: the door answers an ask of a key the
    /// job holds with that ask's items, and writes nothing, so a request asked again is the same
    /// request. `interactive`: the items are a person's, waiting, which the job's first part
    /// takes ahead of any other at its next step; written only when true (version 4).
    Ask {
        job: String,
        key: String,
        items: Vec<InputItems>,
        #[cfg_attr(
            feature = "graph",
            serde(default, skip_serializing_if = "crate::is_false")
        )]
        interactive: bool,
    },
    /// The state of `part`, a back part of a job with state ([`crate::Part::with`]), and of its
    /// forward part, kept by `hash`: the weights they updated and the optimiser's state, written
    /// once at the job's end, before its [`Change::Done`], so that the door gives it with the
    /// results (version 4, M-6.4). The pool's arrangement is unchanged.
    State {
        job: String,
        part: String,
        hash: String,
    },
    /// The next version, `version`, of the blob of index `blob` in the weights of `part` of `job`,
    /// kept by `hash`: the bytes a step of the part that takes `part`'s results sent on its
    /// `version_of` edge ([`crate::Edge::version_of`]), the step numbered `version - 1`. The
    /// coordinator holds it and gives it, as it gives the job's submitted blobs, to each member
    /// running a copy of `part` ([`crate::Control::Weights`]). Version 0 is the submitted blob,
    /// and is not written (version 5). The pool's arrangement is unchanged.
    Weights {
        job: String,
        part: String,
        blob: usize,
        version: u64,
        hash: String,
    },
    /// The coordinator gave `member` every byte of the version `version` of the blob `blob` of
    /// `part`'s weights in `job` ([`Change::Weights`]): recorded by the end that sent the bytes,
    /// not by the member's word that it holds them, each time it has, so that a version given a
    /// member twice is two entries (version 5). Of versions that are the same bytes, one blob, the
    /// line names the latest as it was given, and the others have none of their own. The pool's
    /// arrangement is unchanged.
    WeightsGiven {
        job: String,
        part: String,
        blob: usize,
        version: u64,
        member: String,
    },
    /// The result of `part` for the item `item` of `job`, its step begun under the version
    /// `version`, was more versions old than its edge's `stale` when `current` was the current
    /// version ([`crate::Edge::stale`]): it is not given to the part that would take it and has
    /// no [`Change::Result`], and its item runs again, under the same seed (version 5). The pool's
    /// arrangement is unchanged.
    Stale {
        job: String,
        part: String,
        item: u64,
        version: u64,
        current: u64,
    },
    /// A job is done, every result of every item in, and ends by itself: as [`Change::End`],
    /// with its reason (version 3).
    Done { job: String },
    /// A part of `job` failed, as its member said, and the job ends: as [`Change::End`], with
    /// its reason. Its results already counted stay; nothing of it runs again unless it is
    /// submitted again (version 3).
    Failed { job: String, failure: Failure },
    /// `member`, at `trust`, said it held `blobs`, each kept above `trust` (the ledger's
    /// submissions give their levels), and drops them from its store: it held them, at an earlier,
    /// higher trust, which cannot be undone, so it is recorded (version 3). The pool's arrangement
    /// is unchanged.
    Dropped {
        member: String,
        trust: Trust,
        blobs: Vec<String>,
    },
    /// The member of `device` fetched `blobs` ahead of a move onto it ([`FetchAhead`]), and holds
    /// them: the pool counts them held, so that a move onto the member fetches them no more; each
    /// fetch ahead asked of the device is answered once the member holds every blob of it, and not
    /// before; and the loop runs (version 4), asking no fetch ahead. Blobs it
    /// could not fetch are not among them, and are priced as before.
    Fetched {
        device: DeviceId,
        blobs: Vec<String>,
    },
    /// What `member` said it runs at its join differs from where the ledger places the jobs'
    /// parts on it, as the ledger stood when it joined (version 3): `placed` is, for each job
    /// that differs, what the ledger places of it on the member, if anything, and `said` what the
    /// member said it runs of it, if anything ([`crate::Runs`]). The coordinator writes one for
    /// its own member when it starts, saying nothing, as its runners there are all new.
    ///
    /// The ledger wins on where parts are, and no part moves. A job that `placed` names and `said`
    /// does not, still under the arrangement `placed` gives, begins its runners again: what the
    /// member's runners held of it is gone, so its arrangement number becomes this entry's place,
    /// every member's runner of it is replaced, and each item without a result runs again from its
    /// first part ([`Event::Differs`]); but a copy that shares the items, or a learner, on another
    /// member runs on, and what it holds runs once. Where `placed` names a part of it that holds
    /// state ([`crate::Graph::holds_state`]), that state is gone, and the job ends as failed, under
    /// whatever arrangement it is by then ([`Record::lost`]). Any other difference changes nothing:
    /// a member running an earlier arrangement missed a word, and is told the ledger's, and one
    /// running a job the ledger does not place on it is told so, and stops it.
    Differs {
        member: String,
        placed: Vec<crate::Runs>,
        said: Vec<crate::Runs>,
    },
}

/// Why a job's part failed: the part, the item it was running if it had begun one, the member
/// that ran it, and why, in words.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct Failure {
    pub part: String,
    #[cfg_attr(
        feature = "graph",
        serde(
            default,
            deserialize_with = "present",
            skip_serializing_if = "Option::is_none"
        )
    )]
    pub item: Option<u64>,
    pub member: String,
    pub reason: String,
}

impl core::fmt::Display for Failure {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "the part `{}` failed", self.part)?;
        if let Some(item) = self.item {
            write!(f, " at item {item}")?;
        }
        write!(f, " on `{}`: {}", self.member, self.reason)
    }
}

/// One input's items as a submission handed them in: the input, by its name in the graph, each
/// item's tensor's `dtype` and `shape`, the same for all of them, and the hash of each item, in
/// order, as the coordinator keeps it. An item is handed in as a safetensors file of one tensor;
/// the coordinator keeps the tensor's bytes, little-endian and row-major, by their hash, and a
/// part reads it back as a tensor of this dtype and shape.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct InputItems {
    pub input: String,
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    pub items: Vec<String>,
}

/// One change a pool took, at the time it was told of it, with the record the loop made of it.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "graph",
    derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)
)]
#[cfg_attr(feature = "graph", serde(deny_unknown_fields))]
pub struct Entry {
    /// Seconds, as the pool was told: finite.
    pub at: f64,
    pub change: Change,
    pub record: Record,
}

/// A pool's ledger: the members and offers it began with, then every change it took, in order.
///
/// The pool is deterministic, so this is all of its state: applying the changes again to a pool
/// begun the same way gives it back, and each entry's record checks that it went the same way. A
/// refused change is not in it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Ledger {
    /// The pool's time when it began, in seconds, on the clock its changes are told by. Which time
    /// that is depends on what began the pool:
    ///
    /// - `mag_mortar::Pool::new`: 0.
    /// - `mag_mortar::Pool::from_description`: the description's `at`, as given, such as a pool
    ///   file's.
    /// - `mag_mortar::Pool::follow`: the time it is given, when the new pool begins, and not the
    ///   `at` of the ledger it follows.
    /// - `mag_mortar::Pool::replay`: the replayed ledger's own.
    /// - `mag-mar`'s coordinator, with no ledger at its place: the Unix time when it begins one,
    ///   through `Pool::from_description`, in seconds since 1970-01-01 UTC with their fraction. A
    ///   ledger it takes up that its own version wrote is replayed and keeps its `at`; one another
    ///   version wrote is followed, and the new ledger's `at` is the Unix time when it takes it up.
    pub at: f64,
    /// The version of `mag-mortar` that began it, which `mag-mortar` writes. Absent in a ledger
    /// of version 1, which did not record it.
    pub written_by: Option<String>,
    /// The name of the ledger this one follows, where a new coordinator began it from an earlier
    /// one; absent for a first ledger. What a name is, is the host's: the ledger's place, as a
    /// start file gives it.
    pub follows: Option<String>,
    pub members: Vec<Member>,
    /// In the order of the devices' ids.
    pub offers: Vec<Offer>,
    pub entries: Vec<Entry>,
}
