//! The coordinator: what the member the start file names as coordinator runs, in the member
//! program, in place of dialling one.
//!
//! It keeps the pool's state in a `mag_mortar::Pool`, and the pool's ledger in the file its start
//! file names (`ledger`), and takes its members' joins and leaves into both:
//!
//! 1. **It begins a ledger, or takes one up** ([`take_up`]). With nothing at the ledger's place,
//!    the pool begins with the coordinator's own member and devices, at the time it starts, and
//!    the ledger's header is written and synced before any member is taken. A ledger already
//!    there is one a coordinator left when it stopped, and this one takes it up:
//!    - written by this version of `mag-mortar`, the pool is replayed from it
//!      (`mag_mortar::Pool::replay`), each record checked against the one logged, and the ledger
//!      is appended to, once written again whole if it is of an earlier version of the format
//!      (its old lines copied beside it, as when it follows one). A record that differs, or a
//!      change the pool refuses, is a defect: the coordinator does not start, and says which
//!      entry;
//!    - written by another version, or by one that did not say, it is read for its facts alone.
//!      It is copied beside its place, at the first free name with `.1`, `.2`, ..., added, and a
//!      new ledger takes its place, whose header names the copy as the ledger it follows
//!      (`mag_mortar::Pool::follow`), with the jobs it held submitted again;
//!    - a last line cut short was never acknowledged: it is dropped, and said, and the file is
//!      cut back to its whole lines before anything is appended. A ledger refused otherwise is
//!      left as it is, and the coordinator does not start.
//!
//!    Its own devices then join again as a member's do (4), its runners all new: for each job with
//!    a part on them it writes that its member runs nothing of it, which begins the job's runners
//!    again ([`differs`]). Every other member the pool holds a device of is awaited for its grace
//!    (6).
//! 2. **It takes a control channel from any member of the pool** (`Link::accept_any`): whoever
//!    holds a certificate the pool's authority signed naming one member, since a member that joins
//!    later is named by nothing the coordinator was told. A channel for a job is taken as what is
//!    placed on its own member says ([`crate::placed`]): a reader fetching the blobs it holds, or
//!    a member sending a job's results. A probe channel (`mag_by::PROBE`), which a member's
//!    program opens once, before its first join, is taken from any member of the pool and served
//!    on the channel's own thread, as a job's channel is: the bytes it asks for
//!    (`mag_by::Fetch::Probe`), made there, of no blob and no job, and nothing of them reaches the
//!    pool or the ledger but the rate the member's join then states. The coordinator's own member
//!    probes nothing.
//! 3. **It checks a join** ([`check_join`]): the member it names and every offer's member must be
//!    the member the certificate names, and that member may hold no other live control channel,
//!    nor be the coordinator itself. A join refused for good, as another member's or the
//!    coordinator's, is answered by closing the coordinator's way of the channel without
//!    `mag_by::Control::Joined`, so that the member dials no more. One refused for now, the
//!    member holding another channel the coordinator has not yet found ended, or a second join on
//!    one channel, is cut short unclosed, and the member dials again.
//! 4. **It records a join** ([`join_changes`]): a `mag_by::Change::Join` for each device offered
//!    that the pool does not hold as it is offered, the member as [`recorded_member`] makes it;
//!    a `mag_by::Change::Leave` for each device of the member the pool holds and the join does not
//!    offer; and nothing for a device the pool holds as offered. So a member that comes back is
//!    taken back in without its devices joining twice. The changes are applied to the pool, the
//!    new lines written to the ledger and synced, and only then the coordinator says
//!    `mag_by::Control::Joined`. A member with no offers is recorded by its report
//!    (`mag_by::Change::Report`, ledger version 3), unless the pool holds it as it reports: it
//!    holds its channel, is told it joined, and leaves as any other. Then it tells the member the
//!    blobs it knows kept above the member's trust (`mag_by::Control::Drop`); those the member says
//!    its store held (`mag_by::Control::Dropped`), fetched when its trust was higher, it records
//!    as `mag_by::Change::Dropped`, and the member removes them. The rate a joined member says
//!    its fetches keep blobs at (`mag_by::Control::FetchRate`) it writes as the member's report
//!    (`mag_by::Change::Report`), the member as the pool holds it with that rate, where the pool
//!    holds another: a report weighs no move of a running job, as a join does, so a member's rate
//!    is kept up to date without a join, and a member that joins again stating it joins as the
//!    pool holds it. A member that joins again stating another rate, and nothing else the pool
//!    does not hold, is written the same way, its devices held already: a program started
//!    again, which times a probe again, has its rate reported, not its devices weighed as joining.
//!
//!    What the join says the member runs (`mag_by::Runs`) it weighs against where the ledger
//!    placed the jobs' parts on it as it joined ([`differs`]): the ledger wins on where parts are,
//!    and every difference is written (`mag_by::Change::Differs`) before `Joined`. A member that
//!    runs an earlier arrangement, or a job not placed on it, is told the ledger's, as after any
//!    join. A job placed on it that it runs no runner of, still under that arrangement, begins its
//!    runners again: its arrangement number becomes the entry's place, every member's runner of it
//!    is replaced but those that run on through an arrangement (the `work` module), and its pending
//!    items are worked out again (9).
//! 5. **It records a leave**: on `mag_by::Control::Leave`, one `mag_by::Change::Leave` per device
//!    the member joined with, the lines written and synced, and only then the coordinator closes
//!    its way of the channel. That close is the acknowledgement the member waits for, within its
//!    `give_back_seconds`.
//! 6. **It awaits a member gone** for its [`grace`]: a member whose control channel ended without
//!    `Leave`, or whose devices the ledger it took up holds. A member that joins again within the
//!    grace keeps its devices in the pool, as in 4; at the grace's end, the leave of each of its
//!    devices the pool still holds is recorded, and nothing is acknowledged.
//! 7. **It serves the door** ([`crate::door`]), at the start file's `door`, opened before the
//!    ledger is begun or taken up, so that a coordinator refused its door leaves no ledger behind.
//!    A command there submits a job with its stamp (`mag_by::Change::Submit`), ends one
//!    (`mag_by::Change::End`), or asks the pool's status (`mag_mortar::Pool::describe`), with
//!    what the pool asks of its host at that moment (`mag_mortar::Pool::asks`): the kind of
//!    device it most wants while jobs wait, and the members it would give back after the start
//!    file's `idle_seconds`, never the coordinator's own. The host polls the status, and decides;
//!    the coordinator calls no one. A submission or an end is applied to the pool, and its line
//!    written to the ledger and synced, before it is answered; one the pool refuses is answered
//!    with why, and nothing is written. Ending a job the pool does not hold is refused by the
//!    pool (`mag_mortar::ChangeError::NoJob`), and so at the door, rather than written as an end
//!    of nothing.
//! 8. **It takes a device back by need**, for a take-back at the door: a kind of device within a
//!    deadline. The pool chooses the device ([`mag_mortar::Pool::give_up`]): of those of the kind
//!    whose members give a device back within the deadline, the one whose loss costs it least,
//!    the coordinator's own last. Its `mag_by::Change::GiveUp` is applied, the device's leave
//!    with the need, the deadline and the coordinator, its record weighing every device that met
//!    the need (ledger version 3), and written to the ledger and synced first, so nothing is
//!    placed on it from then on; then its member is told on its control channel
//!    (`mag_by::Control::GiveBack`), and the door is answered with the
//!    device once the member says it gave it back (`mag_by::Control::GaveBack`), or once the
//!    deadline passes, the device being the host's then whatever the member says. A device of
//!    the coordinator's own it stops offering itself. A need nothing meets is refused with the
//!    devices of the kind too slow to give one back, and nothing is written; a take-back by
//!    name is refused, since it is the host's SIGTERM.
//! 9. **It runs jobs.** Each member told a job's work (`mag_by::Work`): its graph, its items by
//!    hash, and the items pending, those with a result still missing when the job's arrangement
//!    last changed. So a part placed again, its member taken back or gone past its grace, runs
//!    those again. Each result, sent on the job's channel or made by a part on its own devices, it
//!    keeps by hash in its store and counts once, by the part that made it and its item, as a
//!    `mag_by::Change::Result`; each step a member says it ran (`mag_by::Control::Stepped`) it
//!    writes as a `mag_by::Change::Step`. Those two are written and synced together once no event
//!    waits, the results' blobs synced first, rather than each on its own; then each result is
//!    counted on the channel it came on, its sender holding it until then, and it tells each
//!    member how many of the steps it said on its channel are written
//!    (`mag_by::Control::Recorded`), and records a step said again once. A part whose copies
//!    share the items ([`mag_by::Graph::shares`]) has a queue of them here (the `queue` module):
//!    each copy's pull (`mag_by::Control::Pull`) is answered with a batch
//!    (`mag_by::Control::Given`) on the channel it came on, or, for a copy on its own devices, to
//!    its runner, and says what its copy holds, which the queue takes as so; the queue is made
//!    again when the job's arrangement changes, with what the copies that stay hold, and when a
//!    coordinator takes up the ledger, and nothing of it is written. A job with every
//!    result of every item is done, and ends by itself (`mag_by::Change::Done`); one a member says
//!    a part of failed (`mag_by::Control::Failed`) ends as failed (`mag_by::Change::Failed`), with
//!    why, its results so far kept and none written at the door. A coordinator
//!    that takes up the ledger counts the results in it, and runs their items no more. The parts
//!    placed on its own devices it runs as any member does (the `work` module). A job with
//!    state, of forward and back parts (`mag_by::Part::with`), is done only once each back part's
//!    state is in too, sent on its state edge after the last item (`mag_by::Graph::is_state`)
//!    and written as `mag_by::Change::State` before the job's `done`; the door writes each as
//!    `<part>-state.safetensors` beside the results. A coordinator that takes up the ledger ends
//!    every such job as failed: which items its pairs applied on their members is not known to it
//!    then, and one applied twice or skipped would go unseen.
//! 10. **On its own notice** it records its own devices' leave the same way, and returns. Its
//!     members' channels end without a close: their leave is not recorded by this coordinator,
//!     and a coordinator that takes up its ledger awaits them.
//!
//! **One thread keeps the pool.** The members' channels and the door's connections are each heard
//! on a thread of their own, and each hands what it hears to the one thread that holds the pool
//! and the ledger, as an event, and the door's waits for its answer. A probe is sent on its
//! channel's own thread and handed on to none: 8 MB sent on the thread that writes the ledger would
//! stall every event behind it. So the pool takes one change
//! at a time, in the order the events come, and the ledger's lines are written in that order: a
//! submission while members join is one more event between theirs. The door's requests are on a
//! queue of their own, taken first, and a submission's files are read into the store on the
//! door's thread, so that neither waits behind the other.
//!
//! **The ledger is written on a thread of its own** (`write_away`), which writes and syncs
//! together whatever it was handed, the store's blobs first, while the pool goes on taking
//! changes. Steps and results are handed over once no event waits; every other line as it is
//! taken. What rests on a line waits for its sync, and nothing else does:
//! - each word to a member, and to the coordinator's own runners, waits, in the order it was made,
//!   for the ledger's entries as they were when it was made: told it joined, what is placed on it,
//!   that its steps are recorded, to give a device back, its leave acknowledged; and so does a
//!   result counted to its sender, and the door's answer to a submission, an end or a take-back;
//! - a copy's pull is answered once the last decision is synced, an entry taken or recorded or a
//!   step or result that moved a job (`Keeper::decided`), and not the steps and results noted
//!   since: the items it gives are free items of an arrangement already told, and it never says
//!   that there are none;
//! - the pool's status, and a refusal, wrote nothing, and are answered at once.
//!
//! A word never goes before one made before it to the same place. A ledger line that cannot be
//! written stops the coordinator at once, with nothing after the last line synced acknowledged or
//! answered.
//!
//! Not built yet: a member cut off from the coordinator for its grace stopping its parts, so that
//! the pool placing them again at the grace's end never has a part live in two places.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::net::SocketAddr;
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use mag_by::{
    Announced, Blob, CONTROL, Change, Control, Description, DeviceId, DoorAnswer, DoorRefusal,
    DoorRequest, Dtype, Failure, FetchAhead, Graph, InputItems, Items, Ledger, LedgerError, Member,
    Offer, Place, Progress, Record, ResultFile, Runs, TakeBack, Trust, Work,
};
use mag_mortar::{ChangeError, Pool, ReplayError};

use crate::member::{Ended, MemberError, Notice, give_back_by, say};
use crate::placed::{Arrived, Deliver, Placed};
use crate::queue::{CopyAt, On, Queue, STEPS_MEANT};
use crate::rollouts::{Batch, Made, Outcome, Shape};
use crate::store::{Store, hash_file};
use crate::unit::Registry;
use crate::work::{Context, Runners, Written};
use crate::{Channel, TlsSender};
use crate::{ChannelEnd, Identity, Link, LinkError, Receiver, Sender, TlsLink, TlsReceiver};

/// The member a join is recorded as: the member the coordinator's start file lists under that
/// name, at the lower of the two trusts and the shorter of the two times to give a device back,
/// or, for a member the coordinator's start file does not list, the member as it says it is, but
/// trusted at [`Trust::Outside`], whatever it says. The units are the member's own word either
/// way: its program is what carries them, and a member that says less than it carries only has
/// less placed on it. So is its fetch rate, held to what the pool works with
/// ([`mag_mortar::rate_taken`]).
///
/// Not settled: how far a member that joins after the coordinator began is to be trusted. A
/// member the coordinator does not list is known only by its own join, and a machine holding a
/// certificate the host meant for `outside` could say `owner`. One answer is that the host writes
/// the trust, and the time to give a device back, into the certificate it signs, and the
/// coordinator reads them from there and believes nothing the member says; the other is that
/// such a member is trusted at `outside` and no further. Until it is settled, this takes the
/// second, the one that can place nothing kept above `outside` where it should not go. Either
/// answer changes this function alone.
pub fn recorded_member(listed: &[Member], said: &Member) -> Member {
    let rate = said.fetch_bytes_per_second.and_then(mag_mortar::rate_taken);
    match listed.iter().find(|m| m.name == said.name) {
        Some(known) => Member {
            name: said.name.clone(),
            trust: known.trust.min(said.trust),
            give_back_seconds: known.give_back_seconds.min(said.give_back_seconds),
            units: said.units.clone(),
            fetch_bytes_per_second: rate,
        },
        None => Member {
            name: said.name.clone(),
            trust: Trust::Outside,
            give_back_seconds: said.give_back_seconds,
            units: said.units.clone(),
            fetch_bytes_per_second: rate,
        },
    }
}

/// The least grace a member gone without leaving is given: more than twice the longest wait
/// between a member's dials ([`crate::member::REDIAL`]), so that a member waiting that long to
/// dial again as the coordinator returns still comes back within its grace, its opening too.
pub const LEAST_GRACE: Duration = Duration::from_secs(5);

/// How long the coordinator keeps a member's devices in the pool for it to come back, once its
/// control channel ended without `Leave`, or once the coordinator took up a ledger that holds
/// them: the member's `give_back_seconds`, as the pool holds them, and at least [`LEAST_GRACE`];
/// `None` for a time too long to count, which is awaited for ever.
///
/// The `give_back_seconds` are what the host already gives the member to let its devices go
/// after its notice, so the pool keeps a device it has lost touch with no longer than the host
/// would wait for it; and a member slow to give back is slow to come back too. A member that
/// comes back within its grace keeps its devices, so a coordinator restarted, or a channel cut
/// and dialled again, moves nothing.
///
/// What this leaves for when parts run: a member cut off from the coordinator runs its parts on,
/// and at the grace's end the pool places them again elsewhere. A part must never be live on two
/// devices at once, so the member must stop its parts at a step, and write their state, once it
/// has been cut off for as long, before the pool places them again; and the member's count must
/// not start later than the coordinator's.
pub fn grace(give_back_seconds: f64) -> Option<Duration> {
    Duration::try_from_secs_f64(give_back_seconds)
        .ok()
        .map(|d| d.max(LEAST_GRACE))
}

/// Why a join was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JoinRefused {
    /// The join names another member than the certificate.
    NotItself { said: String, certificate: String },
    /// An offer is for a device of another member than the certificate names.
    NotItsDevice {
        device: DeviceId,
        certificate: String,
    },
    /// The member holds another live control channel to the coordinator.
    Held(String),
    /// The member is the coordinator itself.
    Coordinator(String),
    /// The channel has joined already.
    Twice,
    /// The member left on this certificate: its lease ended, and a lease the host gives it again
    /// comes with a new certificate.
    Ended { member: String, serial: String },
}

impl JoinRefused {
    /// Whether the refusal holds for good, whatever the member does: a join of another member's
    /// name or device, or of the coordinator's. Such a join is answered by closing the channel,
    /// and the member dials no more. Otherwise the channel is cut short, and the member dials
    /// again: a channel the coordinator holds of the same member may be one already gone, which
    /// it has not yet found ended.
    pub fn lasting(&self) -> bool {
        match self {
            JoinRefused::NotItself { .. }
            | JoinRefused::NotItsDevice { .. }
            | JoinRefused::Coordinator(_)
            | JoinRefused::Ended { .. } => true,
            JoinRefused::Held(_) | JoinRefused::Twice => false,
        }
    }
}

impl fmt::Display for JoinRefused {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            JoinRefused::NotItself { said, certificate } => write!(
                f,
                "it joins as `{said}`, and its certificate names `{certificate}`"
            ),
            JoinRefused::NotItsDevice {
                device,
                certificate,
            } => write!(
                f,
                "it offers {device}, a device of another member than `{certificate}`, whom its \
                 certificate names"
            ),
            JoinRefused::Held(member) => {
                write!(f, "`{member}` is in the pool already, on another channel")
            }
            JoinRefused::Coordinator(member) => write!(f, "`{member}` is the coordinator"),
            JoinRefused::Twice => write!(f, "it joined already on this channel"),
            JoinRefused::Ended { member, serial } => write!(
                f,
                "`{member}` left on the certificate {serial}: its lease ended, and a new one comes \
                 with a new certificate"
            ),
        }
    }
}

/// Whether the member `certificate` names may join as `member`, with `offers`: the member and
/// every offer's device must be its own. Whether it is held already is the caller's to check.
pub fn check_join(certificate: &str, member: &Member, offers: &[Offer]) -> Result<(), JoinRefused> {
    if member.name != certificate {
        return Err(JoinRefused::NotItself {
            said: member.name.clone(),
            certificate: certificate.into(),
        });
    }
    match offers.iter().find(|o| o.device.member != certificate) {
        Some(o) => Err(JoinRefused::NotItsDevice {
            device: o.device.clone(),
            certificate: certificate.into(),
        }),
        None => Ok(()),
    }
}

/// What a join changes, `pool` holding what it holds: the member as recorded joins with
/// `offers`. A `Change::Leave` for each device of the member the pool holds that the join does not
/// offer, then a `Change::Join` for each device offered that the pool does not hold as offered;
/// for every device offered, if the member is recorded at a lower trust or a shorter time to give
/// a device back than the pool holds it at, so that the pool lowers it, or carrying other units.
/// Offering none, a `Change::Report` of the member, if the pool does not know it or knows it
/// laxer (ledger version 3). A member coming back as it was changes nothing, and its devices do
/// not join twice. A member the pool holds that states another fetch rate, and joins no device,
/// is written as a `Change::Report` of the member as the pool holds it with that rate, as
/// `Control::FetchRate` is: a report weighs no move of a running job, and a program started
/// again, which probes again, does not have its devices weighed as joining.
pub fn join_changes(pool: &Description, member: &Member, offers: &[Offer]) -> Vec<Change> {
    let known = pool.members.iter().find(|m| m.name == member.name);
    // Stricter than the pool holds it, or carrying other units, which a later report changes.
    let stricter = known.is_none_or(|k| {
        member.trust < k.trust
            || member.give_back_seconds < k.give_back_seconds
            || (member.units.is_some() && member.units != k.units)
    });
    // Held, and stating a rate the pool does not hold it at.
    let rate = known.filter(|k| {
        member.fetch_bytes_per_second.is_some()
            && member.fetch_bytes_per_second != k.fetch_bytes_per_second
    });
    let held = pool
        .offers
        .iter()
        .filter(|o| o.device.member == member.name);
    let gone = held
        .filter(|h| !offers.iter().any(|o| o.device == h.device))
        .map(|h| Change::Leave {
            device: h.device.clone(),
        });
    let new: Vec<Change> = offers
        .iter()
        .filter(|o| stricter || !pool.offers.contains(o))
        .map(|offer| Change::Join {
            member: Some(member.clone()),
            offer: offer.clone(),
        })
        .collect();
    // Offering none, the member itself, so that the pool holds it as reported; joining no device
    // at another rate, the member as held with that rate. A device that joins carries the rate.
    let report = if offers.is_empty() && stricter {
        Some(member.clone())
    } else if new.is_empty() {
        rate.map(|k| Member {
            fetch_bytes_per_second: member.fetch_bytes_per_second,
            ..k.clone()
        })
    } else {
        None
    }
    .map(|member| Change::Report { member });
    gone.chain(new).chain(report).collect()
}

/// Where what `member` said it runs at its join, `said`, differs from what the ledger places on
/// it, `placed` (the coordinator's `Keeper::placed_runs`): a `Change::Differs` naming, for each
/// job that differs, the ledger's side and the member's, each if it has one; `None` if nothing
/// differs. A job differs where the two sides are not the same submission, arrangement and parts.
pub fn differs(member: &str, placed: &[Runs], said: &[Runs]) -> Option<Change> {
    let find = |runs: &[Runs], job: &str| runs.iter().find(|r| r.job == job).cloned();
    let mut jobs: Vec<&str> = placed.iter().chain(said).map(|r| r.job.as_str()).collect();
    jobs.sort_unstable();
    jobs.dedup();
    let (mut ledger, mut member_said) = (Vec::new(), Vec::new());
    for job in jobs {
        let (p, s) = (find(placed, job), find(said, job));
        if p != s {
            ledger.extend(p);
            member_said.extend(s);
        }
    }
    (!ledger.is_empty() || !member_said.is_empty()).then(|| Change::Differs {
        member: member.into(),
        placed: ledger,
        said: member_said,
    })
}

/// The devices of `member` the pool holds.
fn held_by(pool: &Pool, member: &str) -> Vec<DeviceId> {
    pool.describe()
        .offers
        .into_iter()
        .map(|o| o.device)
        .filter(|d| d.member == member)
        .collect()
}

/// How the coordinator came by its ledger.
#[derive(Debug)]
pub enum Begun {
    /// Nothing was at its place: it began a ledger there.
    New,
    /// This version of `mag-mortar` wrote the ledger there: replayed, its `entries` each checked,
    /// and appended to. A ledger of an earlier version of the format is first written again
    /// whole in this one's, its old lines copied to `rewritten`'s name, with their version.
    Replayed {
        entries: usize,
        rewritten: Option<(u64, String)>,
    },
    /// Another version wrote the ledger there, `written_by`, or one that did not say: read for its
    /// facts, copied to `moved`, and a new ledger begun in its place following it, with each job
    /// it held submitted again but those `refused`, each with why.
    Followed {
        written_by: Option<String>,
        moved: String,
        jobs: usize,
        refused: Vec<(String, ChangeError)>,
    },
}

/// Why a ledger at the coordinator's place was not taken up. It is left as it is.
#[derive(Debug)]
pub enum TakeUpError {
    /// Another coordinator holds the ledger's lock: it writes the ledger still.
    Held,
    /// Reading it, cutting it back to its whole lines, or writing the ledger that follows it.
    Io(io::Error),
    /// Its whole lines are not UTF-8 text.
    NotText,
    /// Its lines are refused: not a ledger, a version this reader does not read, a line that is
    /// not one, or a line cut short that is not the last.
    Lines(LedgerError),
    /// This version wrote it, and it does not replay.
    Replay(ReplayError),
}

impl fmt::Display for TakeUpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TakeUpError::Held => write!(
                f,
                "another coordinator holds its lock, and writes it still (the ledger's path with \
                 `.lock` added)"
            ),
            TakeUpError::Io(e) => write!(f, "{e}"),
            TakeUpError::NotText => write!(f, "its lines are not UTF-8 text"),
            TakeUpError::Lines(e) => write!(f, "it is not read as a ledger: {e}"),
            TakeUpError::Replay(e) => write!(
                f,
                "this version of mag-mortar ({}) wrote it, and it does not replay: {e}; a \
                 ledger this version wrote must replay, so this is a defect, or the ledger was \
                 changed",
                mag_mortar::VERSION
            ),
        }
    }
}

impl std::error::Error for TakeUpError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            TakeUpError::Io(e) => Some(e),
            TakeUpError::Lines(e) => Some(e),
            TakeUpError::Replay(e) => Some(e),
            TakeUpError::NotText | TakeUpError::Held => None,
        }
    }
}

impl From<io::Error> for TakeUpError {
    fn from(e: io::Error) -> Self {
        TakeUpError::Io(e)
    }
}

/// A ledger begun or taken up, by [`take_up`].
pub struct TakenUp {
    pub pool: Pool,
    pub file: LedgerFile,
    pub begun: Begun,
    /// The number of a last line that was cut short, and dropped.
    pub dropped: Option<usize>,
}

/// The pool and the ledger file at `path`, at `at`: a new ledger begun with `me` and `offers` if
/// nothing is there, or the ledger there taken up, with the number of a last line cut short that
/// was dropped. See [`Begun`]. A ledger refused is left as it is; a ledger begun is refused if
/// something comes to its place meanwhile.
///
/// On Unix the ledger's lock, a file at `path` with `.lock` added, never removed, is taken first,
/// and held for as long as the ledger file is: a ledger whose lock another coordinator holds is
/// refused, so that two coordinators never write one ledger.
pub fn take_up(
    path: &str,
    me: Member,
    offers: Vec<Offer>,
    at: f64,
) -> Result<TakenUp, MemberError> {
    let failed = |error| MemberError::TakeUp {
        path: path.into(),
        error,
    };
    #[cfg(unix)]
    let lock = lock(path).map_err(failed)?;
    let mut taken = take_up_locked(path, me, offers, at)?;
    #[cfg(unix)]
    {
        taken.file._lock = Some(lock);
    }
    #[cfg(not(unix))]
    let _ = &mut taken;
    Ok(taken)
}

/// Takes the lock of the ledger at `path`, unless another process holds it.
#[cfg(unix)]
fn lock(path: &str) -> Result<File, TakeUpError> {
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::OpenOptionsExt;

    let lock = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .open(format!("{path}.lock"))?;
    // SAFETY: flock(2) on a descriptor this function owns.
    if unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        let e = io::Error::last_os_error();
        return Err(if e.kind() == io::ErrorKind::WouldBlock {
            TakeUpError::Held
        } else {
            TakeUpError::Io(e)
        });
    }
    Ok(lock)
}

fn take_up_locked(
    path: &str,
    me: Member,
    offers: Vec<Offer>,
    at: f64,
) -> Result<TakenUp, MemberError> {
    let failed = |error| MemberError::TakeUp {
        path: path.into(),
        error,
    };
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            let pool = Pool::from_description(&Description {
                at,
                members: vec![me],
                offers,
                jobs: Vec::new(),
                formats: Vec::new(),
            })
            .expect("a description with no jobs");
            let file =
                LedgerFile::create(path, pool.ledger()).map_err(|error| MemberError::Ledger {
                    path: path.into(),
                    error,
                })?;
            return Ok(TakenUp {
                pool,
                file,
                begun: Begun::New,
                dropped: None,
            });
        }
        Err(e) => return Err(failed(e.into())),
    };
    // A last line cut short is the part after the last newline; only it may be other than text.
    let whole = bytes.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1);
    let mut text = std::str::from_utf8(&bytes[..whole])
        .map_err(|_| failed(TakeUpError::NotText))?
        .to_string();
    text.push_str(&String::from_utf8_lossy(&bytes[whole..]));
    let read = Ledger::from_lines(&text).map_err(|e| failed(TakeUpError::Lines(e)))?;
    let old = read.ledger;
    if old.written_by.as_deref() == Some(mag_mortar::VERSION) {
        let pool = Pool::replay(&old).map_err(|e| failed(TakeUpError::Replay(e)))?;
        if read.version < mag_by::LEDGER_VERSION {
            // Its lines are read as this version's, and a line of this version under its header
            // would not be: written again whole first, the old lines kept beside it.
            let moved = free_name(path);
            let entries = old.entries.len();
            let file = replace(path, &moved, pool.ledger()).map_err(|e| failed(e.into()))?;
            return Ok(TakenUp {
                pool,
                file,
                begun: Begun::Replayed {
                    entries,
                    rewritten: Some((read.version, moved)),
                },
                dropped: read.dropped,
            });
        }
        let file = OpenOptions::new()
            .append(true)
            .open(path)
            .map_err(|e| failed(e.into()))?;
        if read.dropped.is_some() {
            file.set_len(whole as u64).map_err(|e| failed(e.into()))?;
            file.sync_all().map_err(|e| failed(e.into()))?;
        }
        let entries = old.entries.len();
        let file = LedgerFile {
            path: path.into(),
            file,
            written: entries,
            _lock: None,
        };
        return Ok(TakenUp {
            pool,
            file,
            begun: Begun::Replayed {
                entries,
                rewritten: None,
            },
            dropped: read.dropped,
        });
    }
    let moved = free_name(path);
    let (pool, refused) = Pool::follow(&old, &moved, at);
    let jobs = pool.ledger().entries.len();
    let file = replace(path, &moved, pool.ledger()).map_err(|e| failed(e.into()))?;
    Ok(TakenUp {
        pool,
        file,
        begun: Begun::Followed {
            written_by: old.written_by,
            moved,
            jobs,
            refused,
        },
        dropped: read.dropped,
    })
}

/// The first of `path`.1, `path`.2, ... that nothing is at.
fn free_name(path: &str) -> String {
    (1..)
        .map(|n| format!("{path}.{n}"))
        .find(|p| !Path::new(p).exists())
        .expect("a free name")
}

/// Puts `ledger` in the place of the ledger at `path`, which it follows, as `moved`: the old one
/// copied to `moved` and synced, the new one written and synced beside it, at `path` with `.new`
/// added, then renamed into its place. Stopped at any point, the old ledger is still at `path`,
/// and a copy of it or a `.new` left over is harmless.
fn replace(path: &str, moved: &str, ledger: &Ledger) -> io::Result<LedgerFile> {
    std::fs::copy(path, moved)?;
    File::open(moved)?.sync_all()?;
    let new = format!("{path}.new");
    match std::fs::remove_file(&new) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
        _ => {}
    }
    let mut file = LedgerFile::create(&new, ledger)?;
    std::fs::rename(&new, path)?;
    sync_directory(path)?;
    file.path = path.into();
    Ok(file)
}

/// Syncs the directory `path` is in, so that a name made or changed in it is found after a crash.
fn sync_directory(path: &str) -> io::Result<()> {
    #[cfg(unix)]
    if let Some(dir) = Path::new(path).parent() {
        let dir = if dir.as_os_str().is_empty() {
            Path::new(".")
        } else {
            dir
        };
        File::open(dir)?.sync_all()?;
    }
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

/// The ledger's file: written as the pool takes each change, and synced before the change is
/// acknowledged.
pub struct LedgerFile {
    path: String,
    file: File,
    /// The ledger's entries written so far.
    written: usize,
    /// The ledger's lock, held while the file is, where [`take_up`] took it.
    _lock: Option<File>,
}

impl LedgerFile {
    /// Begins the ledger at `path`, a new file: its header, and any entries it holds, synced. A
    /// file already there is refused, and left as it is.
    pub fn create(path: &str, ledger: &Ledger) -> io::Result<LedgerFile> {
        let file = OpenOptions::new()
            .append(true)
            .create_new(true)
            .open(path)?;
        let mut this = LedgerFile {
            path: path.into(),
            file,
            written: 0,
            _lock: None,
        };
        this.file.write_all(ledger.header_line().as_bytes())?;
        this.write(ledger)?;
        // The file's name in its directory, so that the new file is found after a crash.
        sync_directory(path)?;
        Ok(this)
    }

    /// Writes the entries of `ledger` not yet written, each as its line, and syncs them. Returns
    /// once they are on the disk, as far as the system can say.
    pub fn write(&mut self, ledger: &Ledger) -> io::Result<()> {
        let text = lines(&ledger.entries[self.written..]);
        self.append(&text, ledger.entries.len())
    }

    /// Appends `text`, the lines of the entries after those written, and syncs them: `entries`
    /// written then.
    fn append(&mut self, text: &str, entries: usize) -> io::Result<()> {
        self.file.write_all(text.as_bytes())?;
        self.file.sync_data()?;
        self.written = entries;
        Ok(())
    }

    /// Where it is.
    pub fn path(&self) -> &str {
        &self.path
    }
}

/// The lines of `entries`, in order.
fn lines(entries: &[mag_by::Entry]) -> String {
    entries.iter().map(Ledger::line).collect()
}

/// Names a file that, while it is there, holds the ledger's writer before it writes what it was
/// handed: for the tests, which hold a sync so, to see what waits on it and what does not. Read
/// once, as the coordinator starts.
pub const HOLD_SYNC: &str = "MAG_MAR_HOLD_SYNC";

/// The lines of the ledger's entries after those handed before, and how many entries the ledger
/// holds with them.
struct Lines {
    text: String,
    entries: usize,
}

/// Where the keeper's lines go: written and synced on its own thread, before the writer starts
/// and in the tests; or handed to the writer's thread.
enum Writing {
    Here(LedgerFile),
    Away {
        path: String,
        lines: mpsc::Sender<Lines>,
    },
}

/// Writes the ledger's lines on a thread of its own, as the keeper hands them over, in order:
/// whatever waits is written together, the store's blobs synced first, so that no line on the
/// disk names a blob that is not, then the lines appended and synced; then it says how many
/// entries are synced ([`Event::Synced`]). A line it cannot write it says ([`Event::Unwritten`])
/// and writes nothing more, and the coordinator stops.
fn write_away(
    mut file: LedgerFile,
    store: Option<Arc<Store>>,
    lines: mpsc::Receiver<Lines>,
    events: mpsc::Sender<Event>,
    hold: Option<std::path::PathBuf>,
) {
    thread::spawn(move || {
        while let Ok(first) = lines.recv() {
            let (mut text, mut entries) = (first.text, first.entries);
            let more = |text: &mut String, entries: &mut usize| {
                while let Ok(next) = lines.try_recv() {
                    text.push_str(&next.text);
                    *entries = next.entries;
                }
            };
            more(&mut text, &mut entries);
            if let Some(hold) = &hold {
                while hold.exists() {
                    thread::sleep(Duration::from_millis(5));
                }
                more(&mut text, &mut entries);
            }
            let written = match &store {
                Some(store) => store.sync(),
                None => Ok(()),
            }
            .and_then(|()| file.append(&text, entries));
            let said = match written {
                Ok(()) => events.send(Event::Synced(entries)),
                Err(error) => {
                    let _ = events.send(Event::Unwritten(error));
                    return;
                }
            };
            if said.is_err() {
                return;
            }
        }
    });
}

/// How long the coordinator lets the pool go without a run of the loop while a job waits, in
/// seconds: past it, it writes a tick ([`Change::Tick`]), so that a job's aging, or a tie with
/// waiting, is weighed with nothing else happening (proposed). Counted from the last change that
/// ran the loop, a tick among them; a step or a result runs none. A pool that holds no member,
/// or with no job waiting and nothing else due, as a count of copies to raise
/// ([`Pool::raise_due`]), gets no tick.
pub const TICK_SECONDS: f64 = 10.0;

/// When the loop last ran, from the ledger's entries: what [`TICK_SECONDS`] counts from. Kept as
/// an [`Instant`], so that the wall clock set back or forward moves no tick.
struct Timer {
    /// When the last entry whose change ran the loop was written, as far back as
    /// [`TICK_SECONDS`], or what that comes to for the ledger it began with.
    ran: Instant,
    /// How many of the ledger's entries it has looked at.
    seen: usize,
}

impl Timer {
    /// For a coordinator beginning at `at` on the wall clock, `now`: counting from the last entry
    /// of the ledger it took up that ran the loop, as far back as [`TICK_SECONDS`], or from `now`
    /// if there is none.
    fn new(pool: &Pool, at: f64, now: Instant) -> Timer {
        let entries = &pool.ledger().entries;
        let ago = (entries.iter().rev())
            .find(|e| runs_loop(&e.change))
            .map_or(0.0, |e| (at - e.at).clamp(0.0, TICK_SECONDS));
        Timer {
            ran: now.checked_sub(Duration::from_secs_f64(ago)).unwrap_or(now),
            seen: entries.len(),
        }
    }

    /// Takes in the entries written since it last looked, at `now`, `at` on the wall clock: one
    /// whose change runs the loop starts the count again from when it was written, as far back as
    /// [`TICK_SECONDS`], so that a long sync before the coordinator looks again holds no tick off.
    fn look(&mut self, pool: &Pool, at: f64, now: Instant) {
        let entries = &pool.ledger().entries;
        if let Some(e) = entries[self.seen.min(entries.len())..]
            .iter()
            .rfind(|e| runs_loop(&e.change))
        {
            let ago = (at - e.at).clamp(0.0, TICK_SECONDS);
            self.ran = now.checked_sub(Duration::from_secs_f64(ago)).unwrap_or(now);
        }
        self.seen = entries.len();
    }

    /// When the next tick is due: [`TICK_SECONDS`] after the loop last ran, while a job waits
    /// and the pool holds a member, or a count of a part's copies may be raised, which only a
    /// tick weighs ([`Pool::raise_due`]), or a loop's copy is placed that the device rule no
    /// longer counts, which a tick takes off ([`Pool::late_due`]), or a device waits to be weighed
    /// that a trial, now over, kept waiting ([`Pool::freed_due`]). None otherwise.
    fn due(&self, pool: &Pool) -> Option<Instant> {
        (pool.waits_with_members() || pool.raise_due() || pool.late_due() || pool.freed_due())
            .then(|| self.ran + Duration::from_secs_f64(TICK_SECONDS))
    }
}

/// Whether the pool runs the loop on `change`: on all but what ran of a job, what a member says
/// it holds or runs, and the end of a lease.
fn runs_loop(change: &Change) -> bool {
    match change {
        Change::Step { .. }
        | Change::Result { .. }
        | Change::State { .. }
        | Change::Weights { .. }
        | Change::WeightsGiven { .. }
        | Change::Stale { .. }
        | Change::Dropped { .. }
        | Change::Differs { .. }
        | Change::Ended { .. }
        | Change::Ask { .. } => false,
        Change::Submit { .. }
        | Change::End { .. }
        | Change::Join { .. }
        | Change::Leave { .. }
        | Change::GiveUp { .. }
        | Change::Report { .. }
        | Change::Tick
        | Change::Fetched { .. }
        | Change::Done { .. }
        | Change::Failed { .. } => true,
    }
}

/// Seconds since 1970, the pool's time.
fn now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// What the coordinator's one waiting thread is told.
enum Event {
    Notice,
    /// A request waits at the door: it is on the door's own queue, taken before any other event.
    Knock,
    /// A control channel opened: the member at its other end, and its sending half.
    Opened {
        id: u64,
        peer: Identity,
        sending: TlsSender,
    },
    /// A word on a control channel.
    Said {
        id: u64,
        word: Control,
    },
    /// A control channel ended, as its receiving half found it.
    Ended {
        id: u64,
        error: LinkError,
    },
    /// A request at the door, and where its answer goes.
    Door {
        request: DoorRequest,
        /// For a submission, its data handed in, or why it is refused: read on the door's own
        /// thread, so that the coordinator goes on taking steps and results, and answering, while
        /// a submission's files are read and synced into the store.
        handed: Option<Box<Handed>>,
        reply: mpsc::Sender<DoorAnswer>,
    },
    /// A result, sent on a job's channel or made by a part on the coordinator's own devices, and
    /// what counts it on its channel once its ledger line is synced.
    Result(Arrived, Arc<Written>),
    /// A step a part on the coordinator's own devices ran.
    Stepped(Control),
    /// It gave `member` every byte of the blob `hash` for `job` ([`crate::placed::Gave`]).
    Gave {
        member: String,
        job: String,
        hash: String,
    },
    /// The ledger's writer synced its entries up to this many.
    Synced(usize),
    /// The ledger's writer could not write a line: the coordinator stops.
    Unwritten(io::Error),
}

/// A device the coordinator told its member to give back, for a take-back at the door, and the
/// door's answer, which waits until the member says it has or the deadline passes.
struct Giving {
    /// The member's control channel.
    id: u64,
    device: DeviceId,
    /// The member's seconds to give it back, counted from when it is told: the word waits for
    /// the device's leave to be synced, and the member's time does not run meanwhile.
    seconds: f64,
    /// The deadline, once the member is told, unless it is too far to be kept as an instant.
    by: Option<Instant>,
    told: bool,
    /// The record of the device's leave, in the ledger already, and the ledger's entries after
    /// it, which the answer waits to be synced.
    record: Record,
    need: usize,
    reply: mpsc::Sender<DoorAnswer>,
}

impl Giving {
    /// Its deadline counts from now: the member is told, or what would have told it was
    /// dropped, and the door's answer is then left to the deadline.
    fn told(&mut self) {
        if !self.told {
            self.told = true;
            self.by = Duration::try_from_secs_f64(self.seconds)
                .ok()
                .and_then(|d| Instant::now().checked_add(d));
        }
    }

    /// Answers the door, once the device's leave is synced: the device is taken back, given back
    /// or not.
    fn answer(self, holding: &mut Holding, given_back: bool) {
        let answer = DoorAnswer::TakenBack {
            device: self.device,
            record: self.record,
            given_back,
        };
        holding.doors.push((self.need, self.reply, answer));
    }
}

/// What the coordinator does with a request at the door, once what it changes is in the ledger.
enum Answering {
    /// Answers it now.
    Now(DoorAnswer),
    /// Tells the member holding the device chosen for a take-back to give it back, or stops
    /// offering it if it is the coordinator's own; then answers.
    GiveBack {
        device: DeviceId,
        deadline_seconds: f64,
        record: Record,
    },
}

/// A member's control channel, as the coordinator holds it.
struct Attached {
    peer: Identity,
    /// Its sending half, until it is closed or dropped: said on by the loop, and by a thread of
    /// its own when it has said nothing for a while ([`crate::alive::Speaking`]).
    sending: Option<crate::alive::Speaking>,
    /// The devices it joined with, once it has joined: none for a member with no offers.
    joined: Option<Vec<DeviceId>>,
    /// Where it answers other members: the address its channel came from, with the port its
    /// join gave.
    address: Option<String>,
    /// Where its channel came from.
    came_from: Option<SocketAddr>,
    /// Where it reached the coordinator, which is where the coordinator is announced to it.
    reached: Option<SocketAddr>,
    /// What it was last told is placed on it on this channel: `None` until it is first told.
    told: Option<Placed>,
    /// How many steps it has said on this channel that were taken, and how many of them it has
    /// been told are recorded ([`Control::Recorded`]).
    steps: u64,
    recorded: u64,
    /// For each step taken, the ledger's entries after it and the steps taken then: told as
    /// recorded once those entries are synced.
    steps_at: VecDeque<(usize, u64)>,
    /// What waits to be said on this channel, in order, each with the ledger's entries it waits
    /// to be synced: a word never goes before one made before it ([`release`]).
    held: VecDeque<(usize, Held)>,
    /// Its receiving half ended while a close was held for it: kept until that is said, then
    /// dropped.
    gone: bool,
    /// The fetches ahead of a move asked of it on this channel ([`Control::FetchAhead`]), while
    /// the pool asks them: one asked again, after a join, is said again.
    ahead: Vec<FetchAhead>,
    /// The latest version of each job's weight told on this channel ([`Control::Weights`]), with
    /// the job's submission, while its copies are placed there.
    versions: BTreeMap<String, (u64, u64)>,
}

/// A word held for a member's channel until what it rests on is synced.
enum Held {
    /// A word, and what is said once it is.
    Word(Control, Option<String>),
    /// The close that acknowledges its leave, and what is said when it is closed or is not.
    Close { closed: String, not: String },
}

/// What waits for the coordinator's own member, in order, each with the ledger's entries it
/// waits to be synced: what is placed on it, which its runners and the channels other members
/// open to it go by, and the answers to its copies' pulls.
enum Own {
    Placed(Placed),
    Given(Control),
}

/// What the coordinator holds until it is synced: each member's words ([`Attached::held`]), its
/// own member's ([`Own`]), and the door's answers, each with the entries it waits for.
#[derive(Default)]
struct Holding {
    own: VecDeque<(usize, Own)>,
    /// What was last held for its own member, said or not.
    own_told: Option<Placed>,
    /// The door's answers, each on a connection of its own, so in no order between them.
    doors: Vec<(usize, mpsc::Sender<DoorAnswer>, DoorAnswer)>,
    /// The answers handed to the door's threads and not yet written to their connections.
    unwritten: Arc<Unwritten>,
}

/// How long the coordinator, on its notice, waits for the door's threads to write the answers it
/// handed them before it returns: an answer is a line, written at once unless its asker has
/// stopped reading, and a program that returned first would close the connection unanswered.
const ANSWERS_WRITTEN: Duration = Duration::from_secs(2);

/// A count of the answers the coordinator handed to the door's threads and they have not yet
/// written (or failed to write) to their connections.
#[derive(Default)]
struct Unwritten {
    handed: Mutex<usize>,
    written: Condvar,
}

impl Unwritten {
    fn handed(&self) {
        *self.handed.lock().unwrap_or_else(|e| e.into_inner()) += 1;
    }

    /// One answer is written to its connection, or its connection failed.
    fn written(&self) {
        let mut handed = self.handed.lock().unwrap_or_else(|e| e.into_inner());
        *handed = handed.saturating_sub(1);
        self.written.notify_all();
    }

    /// Waits until every answer handed is written, at most `limit`: whether they all were.
    fn all_written(&self, limit: Duration) -> bool {
        let handed = self.handed.lock().unwrap_or_else(|e| e.into_inner());
        let (handed, _) = self
            .written
            .wait_timeout_while(handed, limit, |handed| *handed > 0)
            .unwrap_or_else(|e| e.into_inner());
        *handed == 0
    }
}

/// Holds for each member whose steps taken on its channel are synced up to `synced`, more of them
/// than it was told before, the word that they are recorded ([`Control::Recorded`]). A member
/// whose channel fails to take it says those steps again when it joins again.
fn recorded(members: &mut BTreeMap<u64, Attached>, synced: usize) {
    for m in members.values_mut() {
        let mut steps = None;
        while let Some(&(need, n)) = m.steps_at.front() {
            if need > synced {
                break;
            }
            steps = Some((need, n));
            m.steps_at.pop_front();
        }
        if let Some((need, steps)) = steps.filter(|&(_, n)| n > m.recorded) {
            m.held
                .push_back((need, Held::Word(Control::Recorded { steps }, None)));
            m.recorded = steps;
        }
    }
}

/// Says what is held whose entries are synced, `synced` at least, in the order it was held:
/// each member's words on its channel, its own member's to its runners, and the door's answers.
/// A member whose channel fails to take a word is held nothing more on it, and will be told
/// everything again ([`Attached::told`]): whether it heard is not known. Returns whether one
/// failed so.
fn release(
    name: &str,
    synced: usize,
    members: &mut BTreeMap<u64, Attached>,
    holding: &mut Holding,
    own: &Mutex<Placed>,
    mut runners: Option<&mut Runners>,
    giving: &mut [Giving],
) -> bool {
    let mut failed = false;
    // A step said again writes no line: it is told as recorded on the next release, not only on
    // a sync.
    recorded(members, synced);
    for (&id, m) in members.iter_mut() {
        for held in due(&mut m.held, synced) {
            match held {
                Held::Word(word, then) => {
                    let said = m.sending.as_mut().map(|s| s.send_word(&word));
                    if let Control::GiveBack { device, .. } = &word {
                        giving
                            .iter_mut()
                            .filter(|g| g.id == id && g.device == *device)
                            .for_each(Giving::told);
                    }
                    if let (Some(Ok(())), Some(then)) = (&said, then) {
                        say(name, then);
                    }
                    if let Some(Err(e)) = said {
                        say(
                            name,
                            format_args!(
                                "could not tell `{}` {} ({e})",
                                m.peer.member,
                                what_word(&word)
                            ),
                        );
                        // Nothing more is said on it: what was due after this word is dropped
                        // with what is still held.
                        m.told = None;
                        m.ahead.clear();
                        m.versions.clear();
                        m.held.clear();
                        giving
                            .iter_mut()
                            .filter(|g| g.id == id)
                            .for_each(Giving::told);
                        failed = true;
                        break;
                    }
                }
                Held::Close { closed, not } => match m.sending.take().map(Sender::close) {
                    Some(Ok(())) => say(name, closed),
                    Some(Err(e)) => say(name, format_args!("{not} ({e})")),
                    None => {}
                },
            }
        }
    }
    for held in due(&mut holding.own, synced) {
        match held {
            Own::Placed(placed) => {
                *own.lock().unwrap_or_else(|e| e.into_inner()) = placed.clone();
                if let Some(runners) = runners.as_mut() {
                    runners.update(&placed);
                }
            }
            Own::Given(Control::Given {
                job,
                submission,
                arrangement,
                part,
                device,
                items,
                copy,
                batch,
            }) => match runners.as_mut() {
                Some(runners) => {
                    let items = items.iter().flat_map(|&[first, end]| first..end).collect();
                    runners.given(
                        (&job, submission, arrangement),
                        &part,
                        (&device, copy),
                        items,
                        batch,
                    );
                }
                None => say(
                    name,
                    format_args!(
                        "could not give `{part}` of `{job}` on {device} its items: given again \
                         once it pulls holding none of them"
                    ),
                ),
            },
            Own::Given(_) => {}
        }
    }
    members.retain(|_, m| !(m.gone && m.held.is_empty()));
    answer_doors(name, synced, holding);
    failed
}

/// Answers the door where what it waits for is synced up to `synced`. Each answer goes on a
/// connection of its own: none waits behind another's.
fn answer_doors(name: &str, synced: usize, holding: &mut Holding) {
    let (now, later) = std::mem::take(&mut holding.doors)
        .into_iter()
        .partition(|(need, ..)| *need <= synced);
    holding.doors = later;
    for (_, reply, answer) in now {
        say(name, format_args!("the door: {}", told(&answer)));
        // Counted before it is sent, so that the door's thread never counts it written first.
        holding.unwritten.handed();
        if reply.send(answer).is_err() {
            holding.unwritten.written();
        }
    }
}

/// Takes from `held`, in order, what may go once the ledger's entries are synced up to `synced`:
/// the words at its front whose entries are synced, up to the first that waits. A word whose own
/// entries are synced still waits behind one made before it that waits.
fn due<T>(held: &mut VecDeque<(usize, T)>, synced: usize) -> Vec<T> {
    let mut due = Vec::new();
    while held.front().is_some_and(|(need, _)| *need <= synced) {
        if let Some((_, t)) = held.pop_front() {
            due.push(t);
        }
    }
    due
}

/// What a word held for a member says, for what is said when it could not be said.
fn what_word(word: &Control) -> String {
    match word {
        Control::Placed { .. } => "what is placed on it".into(),
        Control::Joined { .. } => "it joined".into(),
        Control::Drop { .. } => "the blobs above its trust".into(),
        Control::FetchAhead { job, device, .. } => {
            format!(
                "to fetch weights of `{job}` ahead of a move onto {device}: asked again at its join"
            )
        }
        Control::GiveBack { device, .. } => format!("to give {device} back"),
        Control::Recorded { steps } => format!("that its {steps} steps are recorded"),
        Control::Asked { job, first, .. } => {
            format!("the items asked of `{job}` from {first}: said again with what is placed on it")
        }
        Control::Given {
            job, part, device, ..
        } => format!(
            "the items of `{part}` of `{job}` on {device}: given again once it pulls holding \
             none of them"
        ),
        other => format!("{other:?}"),
    }
}

/// Where a member answers: the address its control channel `came_from`, with the `port` its join
/// gave, or `None` for a member that only dials. An IPv4 address taken on an IPv6 socket is
/// written as IPv4.
fn answers_at(came_from: Option<SocketAddr>, port: Option<u16>) -> Option<String> {
    let ip = came_from?.ip().to_canonical();
    Some(SocketAddr::new(ip, port?).to_string())
}

/// Says to each joined member what is placed on it ([`Placed::of`]) when it was not told yet on
/// its channel, even if nothing is, or when that differs from what it was last told; and keeps
/// what is placed on the coordinator's own member, `me`, for the channels other members open to
/// it and its own parts. The coordinator is announced to each member at the address that member
/// reached it at. The blobs each part reads are `data`'s, which the coordinator holds, and each
/// job's work is `works`'. Each fetch ahead the pool asks (`ahead`) names its member a reader of
/// its blobs, and is said to it after that word, once on each channel ([`Control::FetchAhead`]):
/// so a member joining again, and a coordinator begun again from its ledger, ask it again.
#[allow(clippy::too_many_arguments)]
fn tell(
    members: &mut BTreeMap<u64, Attached>,
    pool: &Description,
    data: &BTreeMap<String, Data>,
    works: &BTreeMap<String, Work>,
    me: &Announced,
    holding: &mut Holding,
    need: usize,
    ahead: &[FetchAhead],
) {
    let trust = |member: &str| {
        pool.members
            .iter()
            .find(|m| m.name == member)
            .map(|m| m.trust)
    };
    let announced: BTreeMap<String, Announced> = members
        .values()
        .filter(|m| m.joined.is_some())
        .filter_map(|m| {
            Some(Announced {
                member: m.peer.member.clone(),
                address: m.address.clone(),
                serial: m.peer.serial_hex(),
                trust: trust(&m.peer.member)?,
            })
        })
        .chain(std::iter::once(me.clone()))
        .map(|a| (a.member.clone(), a))
        .collect();
    let announce = |member: &str| announced.get(member).cloned();
    let reads = |job: &str, part: usize| {
        data.get(job)
            .and_then(|d| d.reads.get(part))
            .cloned()
            .unwrap_or_default()
    };
    let work = |job: &str| works.get(job).cloned();
    let mine = Placed::of_ahead(&me.member, pool, announce, reads, &me.member, work, ahead);
    if holding.own_told.as_ref() != Some(&mine) {
        holding.own.push_back((need, Own::Placed(mine.clone())));
        holding.own_told = Some(mine);
    }
    for m in members.values_mut().filter(|m| m.joined.is_some()) {
        let reached = m.reached.map(|a| a.to_string());
        let placed = Placed::of_ahead(
            &m.peer.member,
            pool,
            |member: &str| {
                let mut a = announce(member)?;
                if a.member == me.member {
                    a.address = reached.clone().or(a.address);
                }
                Some(a)
            },
            reads,
            &me.member,
            work,
            ahead,
        );
        // Each fetch ahead asked of it and not yet said on this channel, after the word that
        // names it a reader of the blobs; one no longer asked is forgotten, to be said again if
        // it is asked again.
        let asked: Vec<&FetchAhead> = (ahead.iter())
            .filter(|f| f.device.member == m.peer.member)
            .collect();
        m.ahead.retain(|f| asked.contains(&f));
        let unsaid: Vec<FetchAhead> = (asked.into_iter())
            .filter(|f| !m.ahead.contains(f))
            .cloned()
            .collect();
        if m.told.as_ref() != Some(&placed) {
            tell_placed(m, placed, data, need);
        }
        for f in unsaid {
            let then = format!(
                "asks `{}` to fetch {} blobs of `{}` ahead of a move onto {}",
                m.peer.member,
                f.blobs.len(),
                f.job,
                f.device
            );
            let word = Control::FetchAhead {
                job: f.job.clone(),
                device: f.device.clone(),
                blobs: f.blobs.clone(),
            };
            m.held.push_back((need, Held::Word(word, Some(then))));
            m.ahead.push(f);
        }
    }
}

/// Tells `m` that `placed` is placed on it, held until the ledger's first `need` entries are
/// synced.
fn tell_placed(m: &mut Attached, placed: Placed, data: &BTreeMap<String, Data>, need: usize) {
    // The items asked of a service since the last word on this channel, each ask as a word
    // of its own, before the word that gives them pending ([`asked_since`]).
    let mut told = m.told.clone();
    if let Some(told) = told.as_mut() {
        for word in asked_since(told, &placed, data) {
            m.held.push_back((need, Held::Word(word, None)));
        }
    }
    // Only what the last word on this channel did not say: a job's items once. Held until
    // the lines it rests on are synced, and the next word made against it: a word that
    // cannot be said makes the next say everything again ([`release`]).
    let word = placed.word(told.as_ref());
    let then = format!(
        "tells `{}` what is placed on it: {} jobs, shared with {}",
        m.peer.member,
        placed.jobs.len(),
        sharing(&placed)
    );
    m.held.push_back((need, Held::Word(word, Some(then))));
    m.told = Some(placed);
}

/// Of `pending`, in order, the items asked interactively of the job whose data is `data`: each
/// interactive ask's items still pending, found by halving, since `pending` is in order.
fn interactive_pending(data: &Data, pending: &[u64]) -> Vec<u64> {
    let mut items = Vec::new();
    for &(first, n, _) in data.asks.iter().filter(|a| a.2) {
        let from = pending.partition_point(|&i| i < first);
        let to = pending.partition_point(|&i| i < first + n);
        items.extend_from_slice(&pending[from..to]);
    }
    items
}

/// The asks ([`Control::Asked`]) of each service in `now` that `told`, what a channel was last
/// told, has the work of under the same submission and fewer of its items: each ask of the
/// job's `data` past those items, in the ledger's order, cut at them. `told` then holds the
/// items, so that the word after them says them no more.
fn asked_since(told: &mut Placed, now: &Placed, data: &BTreeMap<String, Data>) -> Vec<Control> {
    let mut words = Vec::new();
    for work in now.work.iter().filter(|w| w.service) {
        let job = &work.graph.job.name;
        let Some(before) = told
            .work
            .iter_mut()
            .find(|b| b.graph.job.name == *job && b.submission == work.submission)
        else {
            continue;
        };
        let count = |items: &[InputItems]| items.first().map_or(0, |i| i.items.len() as u64);
        let had = count(&before.items);
        if count(&work.items) <= had {
            continue;
        }
        let asks = data.get(job).map(|d| d.asks.as_slice()).unwrap_or_default();
        for &(first, n, interactive) in asks.iter().filter(|(f, n, _)| f + n > had) {
            let from = first.max(had);
            let items = work
                .items
                .iter()
                .map(|i| InputItems {
                    items: i.items[from as usize..(first + n) as usize].to_vec(),
                    ..i.clone()
                })
                .collect();
            words.push(Control::Asked {
                job: job.clone(),
                submission: work.submission,
                first: from,
                items,
                interactive,
            });
        }
        before.items = work.items.clone();
    }
    words
}

/// Holds each answer to a pull the keeper holds ([`Keeper::answers`]), a [`Control::Given`], for
/// the control channel it goes on, or for the runner of a copy on the coordinator's own devices
/// (`On` none), until the last decision is synced ([`Keeper::decided`]): not the steps and
/// results noted since, on which nothing it gives rests. One that cannot be said is lost with its
/// channel: its copy pulls again once its member joins again, holding none of its items, and they
/// come free then.
fn give(members: &mut BTreeMap<u64, Attached>, holding: &mut Holding, keeper: &mut Keeper) {
    let need = keeper.decided;
    // A learner's batch goes after its results' lines, and after the word that names its
    // member a reader of its blob, which went before it.
    let taken = keeper.len();
    for (on, word) in std::mem::take(&mut keeper.rollouts.given) {
        match on {
            None => holding.own.push_back((taken, Own::Given(word))),
            Some(id) => match members.get_mut(&id) {
                Some(m) => m.held.push_back((taken, Held::Word(word, None))),
                None => say(
                    &keeper.name,
                    format_args!("could not give {}", what_word(&word)),
                ),
            },
        }
    }
    for (on, word) in std::mem::take(&mut keeper.answers) {
        match on {
            None => holding.own.push_back((need, Own::Given(word))),
            Some(id) => match members.get_mut(&id) {
                Some(m) => m.held.push_back((need, Held::Word(word, None))),
                None => say(
                    &keeper.name,
                    format_args!("could not give {}", what_word(&word)),
                ),
            },
        }
    }
}

/// Tells each member running a copy of a part whose weight a loop's learner gives versions of
/// the latest version it was not told on its channel ([`Control::Weights`]): it fetches it, as
/// what is placed on it names it a reader of it, and its copies switch to it. Told after the word
/// that places the job's submission there ([`tell`]), at which the member forgets the versions of
/// a job of that name before: so called after each such word is.
fn tell_versions(members: &mut BTreeMap<u64, Attached>, keeper: &Keeper) {
    for (job, run) in &keeper.runs {
        let current = run.rollouts.current();
        let submission = keeper.submissions.get(job).copied();
        let Some(submission) = submission.filter(|_| current > 0) else {
            continue;
        };
        let Some(graph) = keeper.data.get(job).and_then(|d| d.graph.as_ref()) else {
            continue;
        };
        let Some((q, blob)) = Shape::of(graph).and_then(|s| s.versioned(graph)) else {
            continue;
        };
        let Some(place) = (keeper.pool.arrangement(job)).and_then(|a| a.places.get(q)) else {
            continue;
        };
        for m in members.values_mut().filter(|m| m.joined.is_some()) {
            let runs = crate::placed::devices(place).any(|d| d.member == m.peer.member);
            let placed = m.told.as_ref().and_then(|placed| placed.submission(job));
            if !runs || placed != Some(submission) {
                m.versions.remove(job);
                continue;
            }
            let told = m.versions.get(job);
            if told.is_some_and(|&(of, version)| of == submission && version >= current) {
                continue;
            }
            m.versions.insert(job.clone(), (submission, current));
            let word = Control::Weights {
                job: job.clone(),
                part: graph.parts[q].name.clone(),
                blob,
                version: current,
                hash: run.rollouts.versions[current as usize].clone(),
            };
            m.held.push_back((keeper.len(), Held::Word(word, None)));
        }
    }
}

/// The members a member shares its jobs with, as said.
pub(crate) fn sharing(placed: &Placed) -> String {
    if placed.peers.is_empty() {
        return "no one".into();
    }
    placed
        .peers
        .iter()
        .map(|p| format!("`{}`", p.member))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Takes channels on a thread of its own, and hands each control channel on. A channel for a job
/// is taken or refused as what is placed on the coordinator's own member says
/// ([`crate::placed::answer`]), a result taken on it goes to `deliver`, and a blob given whole
/// on it is told to `gave`.
fn take(
    link: Arc<TlsLink>,
    name: String,
    events: mpsc::Sender<Event>,
    own: Arc<Mutex<Placed>>,
    store: Option<Arc<Store>>,
    (deliver, gave): (Deliver, crate::placed::Gave),
    silences: BTreeMap<String, Duration>,
) {
    thread::spawn(move || {
        let mut id = 0;
        loop {
            match link.accept_any() {
                Ok(channel) if channel.job() == CONTROL => {
                    id += 1;
                    let (sending, receiving) = channel.split();
                    let peer = sending.peer().clone();
                    let silence = silences
                        .get(&peer.member)
                        .copied()
                        .unwrap_or_else(|| crate::alive::silence(LEAST_GRACE));
                    if events.send(Event::Opened { id, peer, sending }).is_err() {
                        return;
                    }
                    hear(id, receiving, events.clone(), silence);
                }
                Ok(channel) => crate::placed::answer(
                    &name,
                    &own,
                    store.as_ref(),
                    &deliver,
                    Some(&gave),
                    channel,
                ),
                Err(LinkError::Io(e)) => {
                    say(&name, format_args!("takes no channel ({e})"));
                    thread::sleep(Duration::from_millis(100));
                }
                Err(e) => say(&name, format_args!("a channel was not taken ({e})")),
            }
        }
    });
}

/// Hears a member on its control channel's receiving half, on a thread of its own; ends the
/// channel once it has heard nothing for `silence`. That the member is there
/// ([`Control::Alive`]) goes no further.
fn hear(id: u64, mut receiving: TlsReceiver, events: mpsc::Sender<Event>, silence: Duration) {
    thread::spawn(move || {
        if let Err(e) = receiving.end_after_silence(silence) {
            let _ = events.send(Event::Ended {
                id,
                error: LinkError::Io(e),
            });
            return;
        }
        loop {
            match receiving.recv_word::<Control>() {
                Ok(Control::Alive) => {}
                Ok(word) => {
                    if events.send(Event::Said { id, word }).is_err() {
                        return;
                    }
                }
                Err(error) => {
                    let _ = events.send(Event::Ended { id, error });
                    return;
                }
            }
        }
    });
}

/// The coordinator's pool, its ledger file, and what it says.
struct Keeper {
    name: String,
    pool: Pool,
    ledger: Writing,
    /// How many of the ledger's entries were handed to be written, and how many are synced.
    handed: usize,
    synced: usize,
    /// The ledger's entries after the last change taken or recorded ([`Keeper::take`],
    /// [`Keeper::record`]), or noted and moving a job: what an answer to a pull waits for. A pull
    /// waits for every decision, and for no step or result noted: the items it gives are free
    /// items of an arrangement already told.
    decided: usize,
    /// The start file's idle time, after which the pool offers a member back.
    idle_seconds: f64,
    /// Its own member's trust: what it may keep, and hand back.
    trust: Trust,
    /// Its store of blobs, if its start file names a state directory; shared with the thread that
    /// gives them to members.
    store: Option<Arc<Store>>,
    /// The data each live job reads, as handed in at the door, its items in the ledger with the
    /// job's arrival: a coordinator that takes up the ledger reads them back.
    data: BTreeMap<String, Data>,
    /// What has run of each live job with data.
    runs: BTreeMap<String, Run>,
    /// The jobs done, with their results, by job: the last done of each name, until a job of
    /// that name is submitted again.
    done: BTreeMap<String, Run>,
    /// How many jobs have been done since it began: a step or a result that does none changes
    /// nothing placed, unless it moves one ([`Keeper::moved`]).
    finished: u64,
    /// How many steps and results noted since it began moved a job: one that ends a trial by
    /// going back places the job anew, under its entry's arrangement number
    /// ([`Pool::arranged`]). Any other moves nothing.
    moved: u64,
    /// Which submission of each job is the latest: the place of its `submit` among the ledger's
    /// entries ([`Work::submission`]).
    submissions: BTreeMap<String, u64>,
    /// The highest level each blob the pool has held was kept at: an input's items and a weight
    /// at their keep, a result at its edge's. A submission that gives one a lower level is
    /// refused (`DoorRefusal::BelowKnown`): within a pool a blob's level only rises, as a
    /// member's trust only falls. Read back from the ledger, and the ledgers it follows.
    levels: BTreeMap<String, Trust>,
    /// The blobs in its store when it started, if a ledger its ledger follows could not be read:
    /// the levels that one gave are lost, and a later one may give a blob a lower level than it
    /// did. Each is taken as kept at `owner` when a submission names it; a blob read in since is
    /// not.
    levels_lost: BTreeSet<String>,
    /// The answers to copies' pulls not yet said, each with the channel it goes on: said, or
    /// handed to its runner, after each event ([`give`]).
    answers: Vec<(On, Control)>,
    /// The results taken and not yet counted, each with the ledger's entries after it: counted on
    /// its channel once those are synced ([`Keeper::count`]).
    written: Vec<(usize, Arc<Written>)>,
    /// What the coordinator says of a line it wrote, each with the ledger's entries after it:
    /// said once those are synced, so that "written" is so when it is said.
    said: Vec<(usize, String)>,
    /// What it keeps for the loops of rollouts and a learner beside each job's run.
    rollouts: Rollouts,
}

/// What the coordinator keeps for the loops of rollouts and a learner ([`crate::rollouts`]),
/// beside what each job's [`Run`] holds of its own.
#[derive(Default)]
struct Rollouts {
    /// The versions of each weight its own member's copies switch to: shared with its runners.
    versions: Arc<crate::rollouts::Versions>,
    /// Its members are told again what is placed on them before the next answers go: a batch's
    /// blob, or a weight's next version, was named a reader's since they were last told, and a
    /// batch's `Given` goes after the holding that names its blob.
    retell: bool,
    /// The batches given and not yet said, each a [`Control::Given`] naming its blob, with the
    /// channel its learner's pull came on.
    given: Vec<(On, Control)>,
}

/// What has run of a job: its results, by the part that made each and its item, each kept by
/// hash in the store and counted once; its parts' steps; and its pending items, the items with a
/// result still missing, worked out when its arrangement last changed.
#[derive(Clone, Debug, Default)]
struct Run {
    /// Its job's graph, by which a step's line says its seed and the items it took: kept here too,
    /// as a step may be heard after its job's end, when the job's data is gone
    /// ([`Keeper::stepped`]).
    graph: Option<Graph>,
    /// The arrangement its pending items were worked out at ([`Pool::arranged`]).
    arranged: Option<u64>,
    pending: Vec<u64>,
    results: BTreeMap<(String, u64), Kept>,
    /// How many results it has when done: one for each item and each part with a result. A
    /// service's grows with each ask, and it is never done.
    of: u64,
    /// How many of its parts have a result: each item's results.
    parts: u64,
    /// Its states, by the back part that sent each ([`Change::State`]): the shape of each a
    /// file's length, as its member said.
    states: BTreeMap<String, Kept>,
    /// How many states it has when done: one for each back part, each sent after its last item.
    states_of: u64,
    /// Each part's steps: how many, and their seconds in all. A step run again counts again.
    steps: BTreeMap<String, (u64, f64)>,
    /// Each step heard, by its part, item, copy, arrangement, the bits of its seconds and the
    /// version it began under: one said again, the same word, as a member says again what it was
    /// not told is recorded, is taken once. A result let go as too old has its item run again, by
    /// the same copy under the same arrangement it may be, but not under the same version.
    recorded: BTreeSet<(String, u64, CopyAt, u64, u64, u64)>,
    /// The seconds of the last [`STEPS_MEANT`] steps of each part by each member: a copy's step
    /// time, which sizes the batches it is given ([`crate::queue::batch`]).
    recent: BTreeMap<(String, String), VecDeque<f64>>,
    /// The queue of the items of each part whose copies share them, by the part, made when its
    /// pending items are ([`crate::queue`]).
    queues: BTreeMap<String, Queue>,
    /// Its loop of rollouts and a learner, if its graph has one ([`crate::rollouts`]): kept
    /// through its arrangements.
    rollouts: crate::rollouts::Loop,
    /// Why it ended before its results were all in: a part failed.
    failed: Option<Failure>,
    /// The ledger's length once its `Done` or `Failed` was taken: an answer at the door that says
    /// it ended, its status or its results, waits until the ledger is synced that far, its last
    /// results' lines with it ([`Keeper::ended_reported`]). 0 for a job ended in a ledger taken
    /// up, which is on the disk already.
    ended_at: usize,
}

/// A result as the coordinator keeps it: its hash in the store, and the tensor it is.
#[derive(Clone, Debug)]
struct Kept {
    hash: String,
    dtype: Dtype,
    shape: Vec<u64>,
    /// The ledger's length once its line was taken: written once the ledger is synced that far.
    /// 0 for a result in a ledger taken up, which is on the disk already.
    at: usize,
}

/// The most items a loop's source may have out to its copies, of the loop `shape` of `graph`
/// as `rollouts` holds it ([`Queue::cap`]). With K what its learner takes a step and s the
/// staleness its edge states, a copy is given an item only while the items out and the results
/// held for the learner are together fewer than
///
/// - K while the learner steps: what is made and being made is what its next step takes, and a
///   copy that ran on would make results only older by then;
/// - s × K while it waits for results, its pull held and fewer than K of them: the copies then
///   bound the loop, and those idle are given K for the step it waits to take and K for each of
///   the s − 1 after it, within which an item ends on a copy that keeps the device rule. No bound
///   where the edge states no staleness.
///
/// So a batch leaves at most (s − 1) × K held or out, however many copies there are and in whatever
/// order their words come, and a result waits for s − 1 batches at most. At a staleness of 2 every
/// result is in the first batch given after it came, which is the premise of the device rule
/// (`mag-mortar`'s doc). Counted by items out and not by copies: a copy's pull is heard before the
/// result it has just made, whose item is out until that comes.
///
/// With no bound while the learner waits, the rule before, every pull was then given an item: with
/// more copies than K, as once the pool raises a device's, more than K were left by a batch, and
/// the last of them to come waited for the step after the next and came stale.
fn cap(shape: &Shape, graph: &Graph, rollouts: &crate::rollouts::Loop) -> Option<usize> {
    let (take, stale) = shape.take(graph);
    let untaken = rollouts.untaken();
    let most = match rollouts.pull.is_some() && untaken < take {
        true => take.saturating_mul(stale?),
        false => take,
    };
    Some(most.saturating_sub(untaken) as usize)
}

/// The most items one of the `copies` copies of a loop's source may have out
/// ([`Queue::at_most_each`]): its share of the (s − 1) × K a batch may leave, and 2 at least, the
/// one it runs and the one before, its result on its way. None for a copy alone, which holds no
/// other up; nor where the edge states no staleness, as [`cap`] sets no bound then while the
/// learner waits.
///
/// An item is out until its result is here, so those of a copy whose results take longer to come
/// than its items to run add up. With no share, one such copy came to have all that [`cap`] lets
/// out, and the others waited for its results. What the share does depends on how many such copies
/// there are (`tests/paced.rs`):
///
/// - at most (s − 1) × K / 2: all that they have out is (s − 1) × K at most, so K are left to the
///   others while the learner waits. The loop goes on at the others' pace, whenever the results of
///   these come, or if they never do. A batch may take the learner's step longer, as [`cap`] lets
///   out K while it steps, which these may have.
/// - More: they may leave fewer than K, and no batch is then whole without a result of theirs. The
///   loop goes at their pace, and stands still where their results never come, until they leave.
///
/// One item each would leave K beside more of them, but each pull of every copy would then wait for
/// its own last result to be heard and, where that one filled a batch, for the step it began:
/// twelve copies alike, none slow, with K at 4, s at 5 and a step of 2.5 s, made a batch in 9.51 s
/// so, and in 8.90 s with two.
fn share(shape: &Shape, graph: &Graph, copies: usize) -> Option<usize> {
    let (take, stale) = shape.take(graph);
    let left = take.saturating_mul(stale?.saturating_sub(1)) as usize;
    (copies > 1).then(|| (left / copies).max(2))
}

/// The version 0 of the weight the loop `shape` of `graph` makes versions of, if it does: the
/// blob the job was submitted with.
fn first_version(graph: &Graph, shape: &Shape) -> Option<String> {
    let (part, blob) = shape.versioned(graph)?;
    Some(graph.parts[part].weights[blob].hash.clone())
}

/// The parts of `graph` with an edge to a result: one each, as `work::order` allows. The source
/// of an edge with a `take` is one too: each of its results is written as its learner takes it
/// ([`crate::rollouts`]). An edge of a weight's versions carries no result.
fn result_parts(graph: &Graph) -> Vec<String> {
    (0..graph.edges.len())
        .filter(|&k| {
            let e = &graph.edges[k];
            (e.to.is_none() && !graph.is_state(k) && e.version_of.is_none()) || e.take.is_some()
        })
        .map(|k| graph.edges[k].from.clone())
        .collect()
}

/// How many states a job of `graph` has when done: one for each back part, on its state edge
/// ([`Graph::is_state`]).
fn states_of(graph: &Graph) -> u64 {
    (0..graph.edges.len())
        .filter(|&k| graph.is_state(k))
        .count() as u64
}

/// Whether `part` of `graph` sends its state to no part: the tensor it sends there is its state.
fn sends_state(graph: &Graph, part: &str) -> bool {
    (0..graph.edges.len()).any(|k| graph.is_state(k) && graph.edges[k].from == part)
}

/// How many items a job's data gives each input.
fn item_count(data: &Data) -> u64 {
    data.inputs.first().map_or(0, |i| i.items.len() as u64)
}

/// The data a job reads, as the coordinator keeps it: each input's items, in order, and the
/// weights handed in, each by hash; the blobs each part reads, by the part's index in the
/// graph: its weights, and the items of each input with an edge into it; and the graph, which
/// the members that run the job's parts are told. The items are in the ledger with the job's
/// arrival; the weights handed in are not, and a coordinator that takes up a ledger knows only
/// that each weight the graph names was kept.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Data {
    pub inputs: Vec<InputItems>,
    pub weights: Vec<String>,
    pub reads: Vec<Vec<Blob>>,
    pub graph: Option<Graph>,
    /// A service's asks, in the ledger's order, each as its first item's number, how many items
    /// it asked, and whether they are interactive: their items are `inputs`' from `first` on.
    pub asks: Vec<(u64, u64, bool)>,
}

impl Data {
    /// Adds the items of an ask ([`Change::Ask`]) after those it holds, each input's to its own,
    /// and the blobs they are to the reads of the parts their inputs go into. The first's number
    /// and how many.
    pub fn add(&mut self, items: &[InputItems], interactive: bool) -> (u64, u64) {
        let first = item_count(self);
        let count = items.first().map_or(0, |i| i.items.len() as u64);
        for asked in items {
            match self.inputs.iter_mut().find(|i| i.input == asked.input) {
                Some(held) => held.items.extend(asked.items.iter().cloned()),
                None => self.inputs.push(asked.clone()),
            }
        }
        if let Some(graph) = &self.graph {
            self.reads = reads_of(graph, &self.inputs);
        }
        self.asks.push((first, count, interactive));
        (first, count)
    }
}

/// Takes in the data a submission hands in, as the door does before the job reaches the pool:
/// what is kept, or why the submission is refused. `trust` is the coordinator's own member's,
/// and `store` its store.
///
/// A result kept above `trust` is refused, whatever is handed in: the coordinator could not hand
/// it back. A submission that hands in nothing is taken as before, with no data, and is placed and
/// runs nothing. One that hands in anything must hand in all: items for every input, as many for
/// each, each of the input's `bytes`, and every weight the graph names either kept already or
/// handed in; and its graph must run one item at a time (`work::order`). A service
/// ([`hand_in_reading`]'s `service`) is kept with its graph even if it hands in nothing, and may
/// hand in no items: they come with its asks ([`DoorRequest::Ask`]). An input or a weight handed
/// in is refused if kept above `trust`, before it is read into the store. Files are read into the
/// store only once every check that needs no reading has passed; a refusal after that leaves what
/// was read there, kept by hash, which no job names.
pub fn hand_in(
    graph: &Graph,
    inputs: &[Items],
    weights: &[String],
    trust: Trust,
    store: Option<&Store>,
) -> Result<Data, DoorRefusal> {
    hand_in_reading(graph, inputs, weights, trust, store, false).data
}

/// A submission's data as [`hand_in`] takes it, and what it read into the store whatever it
/// answers: each blob's hash, and the level the submission gave it.
#[derive(Debug)]
pub struct Handed {
    pub data: Result<Data, DoorRefusal>,
    pub read: Vec<(String, Trust)>,
}

/// [`hand_in`], and what it read into the store: a refusal after reading leaves that in the
/// store, and the coordinator holds it at the level the submission gave it all the same.
pub fn hand_in_reading(
    graph: &Graph,
    inputs: &[Items],
    weights: &[String],
    trust: Trust,
    store: Option<&Store>,
    service: bool,
) -> Handed {
    let mut read = Vec::new();
    let data = hand_in_into(graph, inputs, weights, trust, store, service, &mut read);
    // A blob the graph names twice, as an item and a weight or as two weights, is held at the
    // higher of the levels it gives it, refused or not.
    for (hash, level) in &mut read {
        for blob in graph.parts.iter().flat_map(|p| &p.weights) {
            if blob.hash == *hash {
                *level = (*level).max(blob.keep);
            }
        }
    }
    Handed { data, read }
}

fn hand_in_into(
    graph: &Graph,
    inputs: &[Items],
    weights: &[String],
    trust: Trust,
    store: Option<&Store>,
    service: bool,
    read: &mut Vec<(String, Trust)>,
) -> Result<Data, DoorRefusal> {
    let data = |reason: String| DoorRefusal::Data { reason };
    let above = |what: String, keep: Trust| DoorRefusal::AboveCoordinator {
        what,
        keep,
        coordinator: trust,
    };
    // A graph the pool refuses gets the pool's refusal, after this.
    if let Ok(keeps) = graph.keeps() {
        for (edge, &keep) in graph.edges.iter().zip(&keeps.edges) {
            if edge.to.is_none() && keep > trust {
                return Err(above(format!("the result of `{}`", edge.from), keep));
            }
        }
    }
    // A service is kept with its graph whatever it hands in: its items come with its asks.
    if inputs.is_empty() && weights.is_empty() && !service {
        return Ok(Data::default());
    }
    let store = store.ok_or(DoorRefusal::NoStore)?;
    // A job runs one item at a time, and its items are its inputs': with none, it has none to run.
    if graph.inputs.is_empty() {
        return Err(data(
            "the graph has no input, so no item to run: a job handed data in reads its items \
             from its inputs"
                .into(),
        ));
    }
    for (i, items) in inputs.iter().enumerate() {
        let Some(input) = graph.inputs.iter().find(|g| g.name == items.input) else {
            return Err(data(format!("the graph has no input `{}`", items.input)));
        };
        if inputs[..i]
            .iter()
            .any(|earlier| earlier.input == items.input)
        {
            return Err(data(format!("the input `{}` is given twice", items.input)));
        }
        if input.keep > trust {
            return Err(above(format!("the input `{}`", input.name), input.keep));
        }
    }
    // A service may hand in no items at all; otherwise each input has some.
    for input in &graph.inputs {
        if !(service && inputs.is_empty())
            && !inputs
                .iter()
                .any(|i| i.input == input.name && !i.files.is_empty())
        {
            return Err(data(format!("the input `{}` has no items", input.name)));
        }
    }
    let counts: Vec<usize> = graph
        .inputs
        .iter()
        .filter_map(|g| inputs.iter().find(|i| i.input == g.name))
        .map(|i| i.files.len())
        .collect();
    crate::work::order(graph, Some(&counts)).map_err(|why| data(format!("the job {why}")))?;
    let named: Vec<&Blob> = graph.parts.iter().flat_map(|p| &p.weights).collect();
    // Every weight the graph names, handed in or kept already: one kept above the coordinator's
    // trust could not be given to a member it trusts, nor kept by it.
    if let Some(blob) = named.iter().find(|b| b.keep > trust) {
        return Err(above(format!("the weight {}", blob.hash), blob.keep));
    }
    let mut given: Vec<(&Blob, &str)> = Vec::new();
    for file in weights {
        let (hash, _) = hash_file(Path::new(file)).map_err(|e| data(e.to_string()))?;
        let Some(&blob) = named.iter().find(|b| b.hash == hash) else {
            return Err(data(format!(
                "{file}: its hash, {hash}, is no weight the graph names"
            )));
        };
        if blob.keep > trust {
            return Err(above(format!("the weight {hash}"), blob.keep));
        }
        given.push((blob, file));
    }
    let mut kept = Data::default();
    for items in inputs {
        kept.inputs.push(read_items(graph, items, store, read)?);
    }
    for (blob, file) in given {
        store
            .keep_file(blob, Path::new(file))
            .map_err(|e| data(format!("{file}: {e}")))?;
        read.push((blob.hash.clone(), blob.keep));
        kept.weights.push(blob.hash.clone());
    }
    for blob in named {
        let Some(path) = store.path(&blob.hash) else {
            return Err(DoorRefusal::NotHeld {
                hash: blob.hash.clone(),
            });
        };
        // Kept by its hash, it is the blob; but the graph may give it another count of bytes,
        // which no member could then fetch.
        let bytes = std::fs::metadata(&path)
            .map_err(|e| data(format!("{}: {e}", path.display())))?
            .len();
        if bytes != blob.bytes {
            return Err(data(format!(
                "the weight {} has {bytes} bytes, and the graph gives it {}",
                blob.hash, blob.bytes
            )));
        }
    }
    kept.reads = reads_of(graph, &kept.inputs);
    kept.graph = Some(graph.clone());
    Ok(kept)
}

/// Reads the files of one input's items into the store, each checked against the input in
/// `graph`: its tensor of the dtype the input's edges carry and of the input's bytes, and all of
/// one dtype and shape. What was read is in `read`, with the input's level, refused or not.
fn read_items(
    graph: &Graph,
    items: &Items,
    store: &Store,
    read: &mut Vec<(String, Trust)>,
) -> Result<InputItems, DoorRefusal> {
    let data = |reason: String| DoorRefusal::Data { reason };
    let Some(input) = graph.inputs.iter().find(|g| g.name == items.input) else {
        return Err(data(format!("the graph has no input `{}`", items.input)));
    };
    // The dtype the input's edges carry, which each item's tensor is to be.
    let carried: Vec<Dtype> = graph
        .edges
        .iter()
        .filter(|e| e.from == input.name)
        .map(|e| e.dtype)
        .collect();
    let mut hashes = Vec::new();
    let mut first: Option<(Dtype, Vec<u64>)> = None;
    for (n, file) in items.files.iter().enumerate() {
        let what = format!("{file}, item {n} of the input `{}`", input.name);
        let bytes = std::fs::read(file).map_err(|e| data(format!("{file}: {e}")))?;
        let (dtype, shape, tensor) =
            crate::tensors::one(&bytes).map_err(|why| data(format!("{what}: {why}")))?;
        if let Some(&wanted) = carried.iter().find(|&&w| !crate::tensors::meets(dtype, w)) {
            return Err(data(format!(
                "{what}: its tensor is {dtype:?}, and the input's edges carry {wanted:?}"
            )));
        }
        if tensor.len() as u64 != input.bytes {
            return Err(data(format!(
                "{what}: its tensor has {} bytes, and the input's items have {}",
                tensor.len(),
                input.bytes
            )));
        }
        match &first {
            None => first = Some((dtype, shape)),
            Some((kept, _)) if *kept != dtype => {
                return Err(data(format!(
                    "{what}: its tensor is {dtype:?}, and item 0's is {kept:?}: an input's \
                     items are of one dtype"
                )));
            }
            Some((_, kept)) if *kept != shape => {
                return Err(data(format!(
                    "{what}: its tensor's shape is {shape:?}, and item 0's is {kept:?}: an \
                     input's items are of one shape"
                )));
            }
            Some(_) => {}
        }
        // Not synced one by one: the sync before the submission's line is written covers
        // them all, as it does a batch of results, and nothing names them before it.
        let (_, hash, _) = store
            .put_unsynced(&mut &tensor[..])
            .map_err(|e| data(e.to_string()))?;
        read.push((hash.clone(), input.keep));
        hashes.push(hash);
    }
    let Some((dtype, shape)) = first else {
        return Err(data(format!("the input `{}` has no items", input.name)));
    };
    // Recorded as its edges carry it: a tensor of bytes is read in as `u8`.
    let dtype = carried.first().copied().unwrap_or(dtype);
    Ok(InputItems {
        input: items.input.clone(),
        dtype,
        shape,
        items: hashes,
    })
}

/// The blobs each part of `graph` reads, by the part's index: its weights, and the items `inputs`
/// gives for each input with an edge into it, each once, in order of hash.
fn reads_of(graph: &Graph, inputs: &[InputItems]) -> Vec<Vec<Blob>> {
    graph
        .parts
        .iter()
        .map(|part| {
            let mut reads = part.weights.clone();
            for edge in graph
                .edges
                .iter()
                .filter(|e| e.to.as_ref() == Some(&part.name))
            {
                let Some(input) = graph.inputs.iter().find(|i| i.name == edge.from) else {
                    continue;
                };
                let Some(items) = inputs.iter().find(|i| i.input == input.name) else {
                    continue;
                };
                reads.extend(items.items.iter().map(|hash| Blob {
                    hash: hash.clone(),
                    bytes: input.bytes,
                    keep: input.keep,
                }));
            }
            // One blob read twice, kept at two levels, is kept at the higher: `dedup_by` keeps
            // the first of a run, so the higher goes first.
            reads.sort_by(|a, b| a.hash.cmp(&b.hash).then(b.keep.cmp(&a.keep)));
            reads.dedup_by(|a, b| a.hash == b.hash);
            reads
        })
        .collect()
}

/// The data each job `ledger` holds live reads, as its submission recorded it: what a coordinator
/// that takes up the ledger keeps, as the one that wrote it did.
fn data_of(ledger: &Ledger) -> BTreeMap<String, Data> {
    let mut data = BTreeMap::new();
    for entry in &ledger.entries {
        match &entry.change {
            Change::Submit {
                graph,
                items,
                service,
                ..
            } if !items.is_empty() || *service => {
                data.insert(
                    graph.job.name.clone(),
                    Data {
                        inputs: items.clone(),
                        weights: vec![],
                        reads: reads_of(graph, items),
                        graph: Some(graph.clone()),
                        asks: vec![],
                    },
                );
            }
            Change::Ask {
                job,
                items,
                interactive,
                ..
            } => {
                if let Some(data) = data.get_mut(job) {
                    data.add(items, *interactive);
                }
            }
            Change::End { job } | Change::Done { job } | Change::Failed { job, .. } => {
                data.remove(job);
            }
            _ => {}
        }
        for lost in &entry.record.lost {
            data.remove(&lost.job);
        }
    }
    data
}

/// Writes `results`, each a part's for an item and as the coordinator keeps it, as files in
/// `directory`, made if it is not there: each `<part>-<item>`, its bytes from `store`, never over a
/// file there already. A part whose name is not one plain file name is not written.
fn write_files<'a>(
    store: &Store,
    directory: &str,
    results: impl IntoIterator<Item = (&'a String, u64, &'a Kept)>,
) -> Result<Vec<ResultFile>, DoorRefusal> {
    let results: Vec<(&String, u64, &Kept)> = results.into_iter().collect();
    let unwritten = |reason: String| DoorRefusal::Unwritten { reason };
    // Each file is named by its part: a part whose name is not one plain file name, as one
    // with a `/` or `..` would not be, is not written, so that nothing is written outside
    // `directory`.
    if let Some((part, _, _)) = results.iter().find(|(part, _, _)| !plain_name(part)) {
        return Err(unwritten(format!(
            "the part `{part}` names no plain file: its results would be written outside \
             {directory}"
        )));
    }
    std::fs::create_dir_all(directory).map_err(|e| unwritten(format!("{directory}: {e}")))?;
    let mut files = Vec::new();
    for (part, item, kept) in results {
        let path = Path::new(directory).join(format!("{part}-{item}.safetensors"));
        store
            .path(&kept.hash)
            .ok_or_else(|| format!("{} is not in the store", kept.hash))
            .and_then(|from| {
                let tensor =
                    std::fs::read(&from).map_err(|e| format!("{}: {e}", from.display()))?;
                // One tensor, named by its part, with the dtype and shape its member said.
                let bytes = crate::tensors::file(part, kept.dtype, &kept.shape, &tensor)
                    .map_err(|e| format!("the result of `{part}` for item {item}: {e}"))?;
                let mut file = OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&path)
                    .map_err(|e| format!("{}: {e}", path.display()))?;
                file.write_all(&bytes)
                    .and_then(|()| file.sync_all())
                    .map_err(|e| format!("{}: {e}", path.display()))
            })
            .map_err(unwritten)?;
        files.push(ResultFile {
            part: part.clone(),
            item,
            hash: kept.hash.clone(),
            dtype: kept.dtype,
            shape: kept.shape.clone(),
            path: path.display().to_string(),
            state: false,
        });
    }
    Ok(files)
}

/// Writes each state of `states` as its own file in `directory`, `<part>-state.safetensors`,
/// its bytes from the store as its member made them, never over a file there already: after
/// [`write_files`], which makes `directory` and refuses a part that names no plain file.
fn write_states<'a>(
    store: &Store,
    directory: &str,
    states: impl IntoIterator<Item = (&'a String, &'a Kept)>,
) -> Result<Vec<ResultFile>, DoorRefusal> {
    let unwritten = |reason: String| DoorRefusal::Unwritten { reason };
    let mut files = Vec::new();
    for (part, kept) in states {
        if !plain_name(part) {
            return Err(unwritten(format!(
                "the part `{part}` names no plain file: its state would be written outside \
                 {directory}"
            )));
        }
        std::fs::create_dir_all(directory).map_err(|e| unwritten(format!("{directory}: {e}")))?;
        let path = Path::new(directory).join(format!("{part}-state.safetensors"));
        store
            .path(&kept.hash)
            .ok_or_else(|| format!("{} is not in the store", kept.hash))
            .and_then(|from| {
                let bytes = std::fs::read(&from).map_err(|e| format!("{}: {e}", from.display()))?;
                let mut file = OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&path)
                    .map_err(|e| format!("{}: {e}", path.display()))?;
                file.write_all(&bytes)
                    .and_then(|()| file.sync_all())
                    .map_err(|e| format!("{}: {e}", path.display()))
            })
            .map_err(unwritten)?;
        files.push(ResultFile {
            part: part.clone(),
            item: 0,
            hash: kept.hash.clone(),
            dtype: kept.dtype,
            shape: Vec::new(),
            path: path.display().to_string(),
            state: true,
        });
    }
    Ok(files)
}

/// Whether `name` is one plain file name, the same on every system: no separator, not `.` or
/// `..`, and nothing a file name cannot hold.
fn plain_name(name: &str) -> bool {
    !name.is_empty() && name != "." && name != ".." && !name.contains(['/', '\\', '\0', ':'])
}

/// Which submission of each job `ledger` holds is the latest: the place of its last `submit`
/// among the entries.
fn submissions_of(ledger: &Ledger) -> BTreeMap<String, u64> {
    let mut submissions = BTreeMap::new();
    for (at, entry) in ledger.entries.iter().enumerate() {
        if let Change::Submit { graph, .. } = &entry.change {
            submissions.insert(graph.job.name.clone(), at as u64);
        }
    }
    submissions
}

/// Raises `hash`'s level in `levels` to `keep`, if `keep` is higher.
fn raise(levels: &mut BTreeMap<String, Trust>, hash: &str, keep: Trust) {
    match levels.get_mut(hash) {
        Some(level) => *level = (*level).max(keep),
        None => {
            levels.insert(hash.to_string(), keep);
        }
    }
}

/// The level a submission of `graph` with `items` gives each blob it names or hands in: each
/// weight the graph names at its keep, and each item at its input's.
fn levels_given<'a>(
    graph: &'a Graph,
    items: &'a [InputItems],
) -> impl Iterator<Item = (&'a str, Trust)> {
    let weights = graph
        .parts
        .iter()
        .flat_map(|p| &p.weights)
        .map(|b| (b.hash.as_str(), b.keep));
    let items = items.iter().flat_map(move |given| {
        let keep = graph
            .inputs
            .iter()
            .find(|i| i.name == given.input)
            .map(|i| i.keep);
        given
            .items
            .iter()
            .filter_map(move |hash| Some((hash.as_str(), keep?)))
    });
    weights.chain(items)
}

/// The level the result of `part` in `graph` is kept at: its edge's, as the graph's keeps work it
/// out, after a release the released level. An edge with a `take` carries its source's.
fn result_level(graph: &Graph, part: &str) -> Option<Trust> {
    let keeps = graph.keeps().ok()?;
    (graph.edges.iter().enumerate())
        .find(|&(k, e)| {
            let result = e.to.is_none() && e.version_of.is_none() && !graph.is_state(k);
            e.from == part && (result || e.take.is_some())
        })
        .map(|(k, _)| keeps.edges[k])
}

/// The level the state of `part` in `graph` is kept at: its state edge's ([`Graph::is_state`]),
/// which no release of a learner's result beside it lowers.
fn state_level(graph: &Graph, part: &str) -> Option<Trust> {
    let keeps = graph.keeps().ok()?;
    (0..graph.edges.len())
        .find(|&k| graph.edges[k].from == part && graph.is_state(k))
        .map(|k| keeps.edges[k])
}

/// The level the versions of the blob `blob` of the part `part`'s weights are kept at
/// ([`mag_by::Edge::version_of`]): their edge's, the highest among what their learner reads, which
/// no release lowers ([`Graph::keeps`]).
fn version_level(graph: &Graph, part: &str, blob: usize) -> Option<Trust> {
    let keeps = graph.keeps().ok()?;
    (graph.edges.iter().zip(&keeps.edges))
        .find(|(e, _)| {
            e.version_of
                .as_ref()
                .is_some_and(|v| v.part == part && v.blob == blob)
        })
        .map(|(_, &keep)| keep)
}

/// Why a submission of `graph` with `items` is refused for a blob it gives a level below the one
/// `levels` holds it at, or below another this submission gives it: the first such blob.
///
/// `owned` says whether a blob is taken as kept at `owner` whatever `levels` says: one in the
/// store that no level is known for, being read in for another submission at the door, or any in
/// the store once the levels a lost ledger gave are not known.
fn below_known(
    levels: &BTreeMap<String, Trust>,
    owned: &dyn Fn(&str) -> bool,
    graph: &Graph,
    items: &[InputItems],
) -> Option<DoorRefusal> {
    let mut own: BTreeMap<&str, Trust> = BTreeMap::new();
    for (hash, keep) in levels_given(graph, items) {
        let level = own.entry(hash).or_insert(keep);
        *level = (*level).max(keep);
    }
    levels_given(graph, items).find_map(|(hash, asked)| {
        let mut known = own[hash].max(levels.get(hash).copied().unwrap_or(asked));
        if owned(hash) {
            known = Trust::Owner;
        }
        (asked < known).then(|| DoorRefusal::BelowKnown {
            hash: hash.to_string(),
            known,
            asked,
        })
    })
}

/// The highest level each blob `ledger` names was kept at: each submission's weights and items at
/// theirs, each result at its edge's in its job's graph as last submitted, and each version of a
/// weight ([`Change::Weights`]) at its versions' ([`version_level`]).
fn levels_of(ledger: &Ledger) -> BTreeMap<String, Trust> {
    let mut levels = BTreeMap::new();
    let mut graphs: BTreeMap<&str, &Graph> = BTreeMap::new();
    for entry in &ledger.entries {
        match &entry.change {
            Change::Submit { graph, items, .. } => {
                for (hash, keep) in levels_given(graph, items) {
                    raise(&mut levels, hash, keep);
                }
                graphs.insert(&graph.job.name, graph);
            }
            Change::Ask { job, items, .. } => {
                // The graph's weights again with them, at the levels its submission raised them to.
                if let Some(graph) = graphs.get(job.as_str()) {
                    for (hash, keep) in levels_given(graph, items) {
                        raise(&mut levels, hash, keep);
                    }
                }
            }
            Change::Result {
                job, part, hash, ..
            } => {
                if let Some(keep) = graphs.get(job.as_str()).and_then(|g| result_level(g, part)) {
                    raise(&mut levels, hash, keep);
                }
            }
            Change::State { job, part, hash } => {
                if let Some(keep) = graphs.get(job.as_str()).and_then(|g| state_level(g, part)) {
                    raise(&mut levels, hash, keep);
                }
            }
            Change::Weights {
                job,
                part,
                blob,
                hash,
                ..
            } => {
                let level = graphs.get(job.as_str());
                if let Some(keep) = level.and_then(|g| version_level(g, part, *blob)) {
                    raise(&mut levels, hash, keep);
                }
            }
            _ => {}
        }
    }
    levels
}

/// [`levels_of`] `ledger`, and of each ledger it follows, read from where its header says: a
/// coordinator of another version that followed one submitted again only the jobs it held, and
/// the levels the earlier ones gave are in the ledger followed. One that cannot be read is said,
/// and the ones before it are not looked for: the coordinator then holds every blob in its store
/// that no ledger gives a level at `owner`.
fn levels_followed(ledger: &Ledger, name: &str) -> (BTreeMap<String, Trust>, bool) {
    let mut levels = levels_of(ledger);
    let mut lost = false;
    let mut follows = ledger.follows.clone();
    let mut seen = BTreeSet::new();
    while let Some(path) = follows.take() {
        if !seen.insert(path.clone()) {
            break;
        }
        let read = std::fs::read_to_string(&path)
            .map_err(|e| e.to_string())
            .and_then(|text| Ledger::from_lines(&text).map_err(|e| e.to_string()));
        match read {
            Ok(read) => {
                for (hash, keep) in levels_of(&read.ledger) {
                    raise(&mut levels, &hash, keep);
                }
                follows = read.ledger.follows;
            }
            Err(e) => {
                lost = true;
                say(
                    name,
                    format_args!(
                        "could not read {path}, the ledger its ledger follows, for the levels its \
                         blobs were kept at ({e}): the blobs in its store that no other ledger \
                         gives a level are held at `owner`, and a submission naming any blob in \
                         its store is taken to name one kept at `owner`"
                    ),
                )
            }
        }
    }
    (levels, lost)
}

/// What has run of each job `ledger` holds live, and of each it holds done, as its results and
/// steps recorded it: what a coordinator that takes up the ledger knows of them, as the one that
/// wrote it did. A job submitted again after it ended begins again. Of a loop, whose learner
/// holds state and so ends with the coordinator, they know what a step of it heard yet says: its
/// weight's versions, and the items of each batch.
fn runs_of(ledger: &Ledger) -> (BTreeMap<String, Run>, BTreeMap<String, Run>) {
    let (mut runs, mut done): (BTreeMap<String, Run>, BTreeMap<String, Run>) = Default::default();
    // The source of each job's loop, and how many of its results the learner takes a step.
    let mut sources: BTreeMap<&str, (&str, u64)> = BTreeMap::new();
    for entry in &ledger.entries {
        match &entry.change {
            Change::Submit { graph, items, .. } => {
                // A job of a name done before begins again: the door gives the new one's results.
                done.remove(&graph.job.name);
                // How many results it is to have, as a failed one's progress still says.
                let parts = result_parts(graph).len() as u64;
                let of = parts * items.first().map_or(0, |i| i.items.len() as u64);
                let mut rollouts = crate::rollouts::Loop::default();
                sources.remove(graph.job.name.as_str());
                if let Some(shape) = Shape::of(graph) {
                    rollouts.versions = Vec::from_iter(first_version(graph, &shape));
                    let source = graph.parts[shape.source].name.as_str();
                    sources.insert(&graph.job.name, (source, shape.take(graph).0));
                }
                runs.insert(
                    graph.job.name.clone(),
                    Run {
                        graph: Some(graph.clone()),
                        rollouts,
                        of,
                        parts,
                        states_of: states_of(graph),
                        ..Run::default()
                    },
                );
            }
            Change::Ask { job, items, .. } => {
                if let Some(run) = runs.get_mut(job) {
                    run.of += run.parts * items.first().map_or(0, |i| i.items.len() as u64);
                }
            }
            Change::Step {
                job,
                part,
                item,
                device,
                arrangement,
                seconds,
                copy,
                version,
                ..
            } => {
                if let Some(run) = runs.get_mut(job) {
                    let (count, total) = run.steps.entry(part.clone()).or_default();
                    *count += 1;
                    *total += seconds;
                    run.recorded.insert((
                        part.clone(),
                        *item,
                        (device.clone(), *copy),
                        *arrangement,
                        seconds.to_bits(),
                        *version,
                    ));
                    run.timed(part, &device.member, *seconds);
                }
            }
            Change::Result {
                job,
                part,
                item,
                hash,
                dtype,
                shape,
                ..
            } => {
                if let Some(run) = runs.get_mut(job) {
                    if let Some(&(source, take)) = sources.get(job.as_str())
                        && source == part
                    {
                        run.rollouts.taken_up(*item, take);
                    }
                    run.results.insert(
                        (part.clone(), *item),
                        Kept {
                            hash: hash.clone(),
                            dtype: *dtype,
                            shape: shape.clone(),
                            at: 0,
                        },
                    );
                }
            }
            Change::Weights { job, hash, .. } => {
                if let Some(run) = runs.get_mut(job) {
                    run.rollouts.versions.push(hash.clone());
                }
            }
            Change::State { job, part, hash } => {
                if let Some(run) = runs.get_mut(job) {
                    run.states
                        .insert(part.clone(), Kept::state(hash.clone(), 0));
                }
            }
            Change::End { job } => {
                runs.remove(job);
            }
            Change::Done { job } => {
                if let Some(mut run) = runs.remove(job) {
                    run.of = run.results.len() as u64;
                    run.states_of = run.states.len() as u64;
                    done.insert(job.clone(), run);
                }
            }
            Change::Failed { job, failure } => {
                if let Some(mut run) = runs.remove(job) {
                    run.failed = Some(failure.clone());
                    done.insert(job.clone(), run);
                }
            }
            _ => {}
        }
        // A job with state the change ended for a place it lost failed as one a part of which
        // failed did.
        for lost in &entry.record.lost {
            if let Some(mut run) = runs.remove(&lost.job) {
                run.failed = Some(lost.failure.clone());
                done.insert(lost.job.clone(), run);
            }
        }
    }
    (runs, done)
}

impl Run {
    /// A step of `part` by `member` took `seconds`: kept among the last [`STEPS_MEANT`].
    fn timed(&mut self, part: &str, member: &str, seconds: f64) {
        let recent = self.recent.entry((part.into(), member.into())).or_default();
        if recent.len() == STEPS_MEANT {
            recent.pop_front();
        }
        recent.push_back(seconds);
    }

    /// What it has of what it has when done: its results and its states.
    fn have(&self) -> u64 {
        (self.results.len() + self.states.len()) as u64
    }

    /// What it has when done: a result for each item and each part with one, and a state for
    /// each back part.
    fn wanted(&self) -> u64 {
        self.of + self.states_of
    }
}

impl Kept {
    /// A state kept by `hash`, its line taken at `at`: one safetensors file of its own, kept as
    /// its bytes.
    fn state(hash: String, at: usize) -> Kept {
        Kept {
            hash,
            dtype: Dtype::Bytes,
            shape: Vec::new(),
            at,
        }
    }
}

/// The mean of the last [`STEPS_MEANT`] steps of `part` by `member` in `recent`
/// ([`Run::recent`]): its copies' step time. `None` before its first.
/// A copy as the coordinator's words name it: its device, and its number there after the first.
fn named((device, copy): &CopyAt) -> String {
    match copy {
        0 => device.to_string(),
        c => format!("{device} (copy {c})"),
    }
}

fn step_time(
    recent: &BTreeMap<(String, String), VecDeque<f64>>,
    part: &str,
    member: &str,
) -> Option<f64> {
    let recent = recent.get(&(part.to_string(), member.to_string()))?;
    (!recent.is_empty()).then(|| recent.iter().sum::<f64>() / recent.len() as f64)
}

impl Keeper {
    /// Applies `changes` to the pool, then hands their lines to be written and synced. Only once
    /// the ledger's entries after them are synced ([`Keeper::len`], [`Keeper::synced`]) may they
    /// be acknowledged.
    fn record(&mut self, changes: Vec<Change>) -> Result<(), MemberError> {
        let before = self.len();
        let mut lost = Vec::new();
        for change in changes {
            let what = describe(&change);
            match self.pool.apply(change, now()) {
                Ok(record) => lost.extend(record.lost.iter().cloned()),
                Err(e) => say(&self.name, format_args!("the pool refused {what} ({e})")),
            }
        }
        if self.len() > before {
            self.decided = self.len();
        }
        self.sync()?;
        self.end_lost(&lost);
        Ok(())
    }

    /// Each job with state a change ended for a place it lost ([`mag_by::Record::lost`]) ends as
    /// failed, as one a part of which failed does: said once its line is synced, its results so
    /// far kept for the door, which refuses the rest with its failure.
    fn end_lost(&mut self, lost: &[mag_by::Lost]) {
        for lost in lost {
            let job = &lost.job;
            self.says_written(format_args!(
                "`{job}` failed: {}. It has state, which is not moved; it ends, written",
                lost.failure
            ));
            if let Some(mut run) = self.runs.remove(job) {
                run.failed = Some(lost.failure.clone());
                run.ended_at = self.len();
                self.done.insert(job.clone(), run);
            }
            self.finished += 1;
            self.data.remove(job);
        }
    }

    /// How many entries the ledger holds: what a word made now waits to be synced.
    fn len(&self) -> usize {
        self.pool.ledger().entries.len()
    }

    /// Applies `changes` to the pool, and leaves their lines to be written later: steps and
    /// results, on which nothing is answered. The next line synced, or the coordinator's next
    /// wait for an event, writes and syncs them, after the results' blobs are synced, so that no
    /// line on the disk names a blob that is not. A crash before then loses them, and only them: a
    /// result is counted to its sender only after that sync ([`crate::work::Count::Written`]),
    /// so a result lost so is sent again once its member joins again, and still counted once; and
    /// a job is done only once its `done` is synced, with every result before it.
    ///
    /// A change that moves a job, a step or a result ending its trial by going back, is counted
    /// in [`Keeper::moved`]: a job it moves is arranged by its entry.
    fn note(&mut self, changes: Vec<Change>) {
        for change in changes {
            let what = describe(&change);
            let entry = self.pool.ledger().entries.len() as u64;
            match self.pool.apply(change, now()) {
                Ok(record) => {
                    let tried: Vec<String> = record.trials.iter().map(|t| t.job.clone()).collect();
                    if tried
                        .iter()
                        .any(|job| self.pool.arranged(job) == Some(entry))
                    {
                        self.moved += 1;
                        // It places the job anew: a pull of its new arrangement waits for it.
                        self.decided = self.len();
                    }
                }
                Err(e) => say(&self.name, format_args!("the pool refused {what} ({e})")),
            }
        }
    }

    /// Hands every line not yet handed to be written and synced, the blobs they name synced
    /// first: on this thread, written before it returns, or to the writer's, which says when they
    /// are synced ([`Event::Synced`]). Then counts each result whose line is synced.
    fn sync(&mut self) -> Result<(), MemberError> {
        let len = self.len();
        if self.handed < len {
            match &mut self.ledger {
                Writing::Here(file) => {
                    let path: String = file.path().into();
                    // A blob not synced leaves its line unwritten: the ledger is what fails.
                    let unwritten = |error| MemberError::LedgerUnwritten {
                        path: path.clone(),
                        error,
                    };
                    if let Some(store) = &self.store {
                        store.sync().map_err(unwritten)?;
                    }
                    file.write(self.pool.ledger()).map_err(unwritten)?;
                    self.synced = len;
                }
                Writing::Away { lines: to, .. } => {
                    let text = lines(&self.pool.ledger().entries[self.handed..]);
                    // A writer that stopped has said why, as an event: the coordinator stops on it.
                    let _ = to.send(Lines { text, entries: len });
                }
            }
            self.handed = len;
        }
        self.count();
        Ok(())
    }

    /// Takes the writer's word that the ledger's entries are synced up to `entries`.
    fn synced(&mut self, entries: usize) {
        self.synced = self.synced.max(entries);
        self.count();
    }

    /// Counts to its sender each result taken whose line is synced, or that was in the ledger
    /// already: it drops it.
    fn count(&mut self) {
        let synced = self.synced;
        self.written.retain(|(need, written)| {
            if *need <= synced {
                written.done();
            }
            *need > synced
        });
        let name = &self.name;
        self.said.retain(|(need, what)| {
            if *need <= synced {
                say(name, what);
            }
            *need > synced
        });
    }

    /// Says `what`, of the lines written so far, once they are synced: at once if they are.
    fn says_written(&mut self, what: impl fmt::Display) {
        self.said.push((self.len(), what.to_string()));
        self.count();
    }

    /// Hands the lines on to a writer of their own thread from now on, which says on `events`
    /// when they are synced, held while a file is at `hold`.
    fn write_away(&mut self, events: mpsc::Sender<Event>, hold: Option<std::path::PathBuf>) {
        let (to, from) = mpsc::channel();
        let path = match &self.ledger {
            Writing::Here(file) => file.path().to_string(),
            Writing::Away { .. } => return,
        };
        let Writing::Here(file) =
            std::mem::replace(&mut self.ledger, Writing::Away { path, lines: to })
        else {
            return;
        };
        write_away(file, self.store.clone(), from, events, hold);
    }

    /// Where the ledger is.
    fn path(&self) -> &str {
        match &self.ledger {
            Writing::Here(file) => file.path(),
            Writing::Away { path, .. } => path,
        }
    }

    /// Applies one change to the pool, and if the pool takes it, hands its line to be written and
    /// synced: the record of the loop's run on it, or why the pool refused it, which writes
    /// nothing. Only once the ledger's entries after it are synced may it be answered.
    fn take(&mut self, change: Change) -> Result<Result<Record, ChangeError>, MemberError> {
        let record = match self.pool.apply(change, now()) {
            Ok(record) => record.clone(),
            Err(e) => return Ok(Err(e)),
        };
        self.decided = self.len();
        self.sync()?;
        self.end_lost(&record.lost);
        Ok(Ok(record))
    }

    /// What the ledger places on `member` for it to run, for each job whose data it holds: the
    /// job's submission and arrangement number ([`Pool::arranged`]), and the parts `member` runs
    /// ([`crate::placed::parts_run`]), as its runners would say them at a join (`mag_by::Runs`).
    /// None for a job of which it runs no part.
    fn placed_runs(&self, member: &str) -> Vec<Runs> {
        let mut runs = Vec::new();
        for (job, data) in &self.data {
            let (Some(graph), Some(arrangement), Some(arranged), Some(&submission)) = (
                &data.graph,
                self.pool.arrangement(job),
                self.pool.arranged(job),
                self.submissions.get(job),
            ) else {
                continue;
            };
            let parts = crate::placed::parts_run(graph, &arrangement.places, member);
            if !parts.is_empty() {
                runs.push(Runs {
                    job: job.clone(),
                    submission,
                    arrangement: arranged,
                    parts: parts.iter().map(|&p| graph.parts[p].name.clone()).collect(),
                });
            }
        }
        runs
    }

    /// Writes where what `member` said it runs, `said`, differs from what the ledger placed on it
    /// when it joined, `placed` ([`differs`]), and says each difference. A job the ledger places
    /// a part of on it that it runs nothing of, still under that arrangement, begins its runners
    /// again, under this entry's place ([`Pool::arranged`]); nothing else changes. Synced before
    /// the member is told it joined.
    fn compare(&mut self, member: &str, placed: &[Runs], said: &[Runs]) -> Result<(), MemberError> {
        let Some(change) = differs(member, placed, said) else {
            return Ok(());
        };
        let entry = self.pool.ledger().entries.len() as u64;
        let began = match self.take(change)? {
            Ok(Record {
                event: mag_by::Event::Differs { began, .. },
                ..
            }) => began,
            Ok(_) => Vec::new(),
            Err(e) => {
                say(
                    &self.name,
                    format_args!("the pool refused what `{member}` runs, against the ledger ({e})"),
                );
                return Ok(());
            }
        };
        let find = |runs: &[Runs], job: &str| runs.iter().find(|r| r.job == job).cloned();
        let differs = |job: &str| find(placed, job) != find(said, job);
        let mut jobs: Vec<&str> = placed.iter().chain(said).map(|r| r.job.as_str()).collect();
        jobs.sort_unstable();
        jobs.dedup();
        for job in jobs.into_iter().filter(|job| differs(job)) {
            let what = match (find(placed, job), find(said, job)) {
                (Some(p), None) if began.iter().any(|b| b == job) => format!(
                    "runs nothing of `{job}`, placed on it under the arrangement {}: what it held \
                     of it is gone, and the job's runners begin again, under {entry}",
                    p.arrangement
                ),
                (Some(p), None) => format!(
                    "runs nothing of `{job}`, placed on it under the arrangement {}, which its \
                     join changed: written",
                    p.arrangement
                ),
                (Some(p), Some(s)) => format!(
                    "runs `{job}` under the arrangement {} of the submission {}, its parts {:?}, \
                     where the ledger places it under {} of {}, its parts {:?}: written, and it is \
                     told the ledger's",
                    s.arrangement, s.submission, s.parts, p.arrangement, p.submission, p.parts
                ),
                (None, Some(s)) => format!(
                    "runs `{job}` under the arrangement {}, which the ledger does not place on \
                     it: written, and it is told so, and stops it",
                    s.arrangement
                ),
                (None, None) => continue,
            };
            self.says_written(format_args!("`{member}` {what}"));
        }
        Ok(())
    }

    /// Works out again the pending items of each job whose arrangement changed since they were
    /// last worked out ([`Pool::arranged`]): the items with a result still missing. So a part
    /// placed again after its member was taken back or stayed gone runs those again, and nothing
    /// else.
    fn refresh(&mut self) {
        let described = self.pool.describe();
        self.runs.retain(|job, _| {
            described
                .jobs
                .iter()
                .any(|held| held.arrangement.job == *job)
        });
        for held in &described.jobs {
            let job = &held.arrangement.job;
            let Some(data) = self.data.get(job) else {
                continue;
            };
            let Some(graph) = &data.graph else { continue };
            let Some(arranged) = self.pool.arranged(job) else {
                continue;
            };
            let run = self.runs.entry(job.clone()).or_default();
            if run.arranged == Some(arranged) {
                continue;
            }
            run.arranged = Some(arranged);
            run.graph = Some(graph.clone());
            let results = result_parts(graph);
            run.parts = results.len() as u64;
            run.of = results.len() as u64 * item_count(data);
            run.states_of = states_of(graph);
            run.pending = (0..item_count(data))
                .filter(|&i| {
                    results
                        .iter()
                        .any(|r| !run.results.contains_key(&(r.clone(), i)))
                })
                .collect();
            // Each part whose copies share the items: a queue of those it has no result of, with
            // what the copies that stay hold of them. The pulls held under the arrangement before
            // are dropped with its queue: those copies pull again, told this one.
            let before = std::mem::take(&mut run.queues);
            run.queues = graph
                .parts
                .iter()
                .enumerate()
                .filter_map(|(p, part)| {
                    let place = held.arrangement.places.get(p)?;
                    let Place::Copies(copies) = place else {
                        return None;
                    };
                    if !graph.shares(p, place) {
                        return None;
                    }
                    let items: Vec<u64> = (0..item_count(data))
                        .filter(|&i| !run.results.contains_key(&(part.name.clone(), i)))
                        .collect();
                    // A copy a pull, each device as many as the arrangement counts there.
                    let copies: Vec<CopyAt> = (copies.iter())
                        .flat_map(|d| {
                            (0..held.arrangement.copies(p, d)).map(move |c| (d.clone(), c))
                        })
                        .collect();
                    // A service's items asked interactively still go first.
                    let mut queue = Queue::new(copies, items.iter().copied());
                    queue.add(interactive_pending(data, &items), true);
                    if let Some(before) = before.get(&part.name) {
                        queue = queue.carrying(before);
                    }
                    Some((part.name.clone(), queue))
                })
                .collect();
            // A loop's source holds an item at a time, and gives none of those whose results
            // are held for its learner, nor any while they are as many as it takes a step.
            if let Some(shape) = Shape::of(graph) {
                let rollouts = &mut run.rollouts;
                if rollouts.versions.is_empty() {
                    rollouts.versions.extend(first_version(graph, &shape));
                }
                let source = &graph.parts[shape.source].name;
                if let Some(queue) = run.queues.remove(source) {
                    let each = share(&shape, graph, queue.copies());
                    let mut queue = queue.one_at_a_time().at_most_each(each);
                    for &item in rollouts.held.keys() {
                        queue.result(item);
                    }
                    queue.cap(cap(&shape, graph, rollouts));
                    run.queues.insert(source.clone(), queue);
                }
            }
        }
    }

    /// Takes the pull `word` of `who`, said on the control channel `on` ([`Control::Pull`]): the
    /// batch given it, and any pull held that what came free as it pulled answers, wait in
    /// `answers` to be said. Nothing for a pull held, nor for one that is void: of a job not
    /// running here, of another submission or arrangement than the job's now, of a part whose
    /// copies do not share its items, or of a copy not placed, or not on `who`'s devices.
    fn pull(&mut self, who: &str, on: On, word: Control) {
        let Control::Pull {
            job,
            submission,
            arrangement,
            part,
            device,
            copy,
            holds,
        } = word
        else {
            return;
        };
        let at = (device, copy);
        let void = |why: &str| {
            say(
                &self.name,
                format_args!(
                    "drops the pull of `{part}` of `{job}` on {} under the arrangement \
                     {arrangement}: {why}",
                    named(&at)
                ),
            );
        };
        if at.0.member != who {
            return void(&format!("said by `{who}`, which does not hold the device"));
        }
        if self.submissions.get(&job) != Some(&submission) {
            return void("not the job's submission now");
        }
        let Some(run) = self.runs.get_mut(&job) else {
            return void("the job does not run here");
        };
        // A learner's pull, of whatever arrangement: it runs on through those that move only
        // its job's copies. Held until a batch is whole.
        let graph = self.data.get(&job).and_then(|d| d.graph.as_ref());
        let shape = graph.and_then(Shape::of);
        let is = |p: usize| graph.is_some_and(|g| g.parts[p].name == part);
        if shape.as_ref().is_some_and(|shape| is(shape.learner)) {
            // Seen to first: another member's word leaves the learner's own pull held.
            if !self.makes(&job, &part, who) {
                return say(
                    &self.name,
                    format_args!(
                        "drops the pull of `{part}` of `{job}`: `{who}` does not run the learner"
                    ),
                );
            }
            // Its member says its steps before it pulls, on the same channel: one that ran fewer
            // than were heard began again, and what it had learned is gone.
            let run = self.runs.get_mut(&job).expect("found above");
            let ran = holds.iter().map(|&[_, end]| end).max().unwrap_or(0);
            let known = run.rollouts.learned();
            if ran < known {
                let failure = Failure {
                    part,
                    item: None,
                    member: who.into(),
                    reason: format!(
                        "it began again, its state gone: it says it ran {ran} steps, and ran \
                         {known}"
                    ),
                };
                if let Err(e) = self.end_failed(&job, failure) {
                    say(&self.name, format_args!("did not end `{job}` ({e})"));
                }
                return;
            }
            // The batch it was given last, its step not heard: lost on the way, with the channel
            // it was said on, or on its way still. The learner takes it once, by its items.
            let pull = (on, at.0.clone(), at.1);
            if let Some(batch) = run.rollouts.unheard().cloned() {
                let step = run.rollouts.batches.len() - 1;
                say(
                    &self.name,
                    format_args!(
                        "gives `{part}` of `{job}` its step {step} again: it pulls, and that \
                         step is not heard"
                    ),
                );
                return self.give(&job, part, pull, batch);
            }
            run.rollouts.pull = Some(pull);
            if let Err(e) = self.next_batch(&job) {
                say(
                    &self.name,
                    format_args!("gives `{part}` of `{job}` no batch ({e})"),
                );
            }
            return;
        }
        if run.arranged != Some(arrangement) {
            return void("not the job's arrangement now");
        }
        let step = step_time(&run.recent, &part, who);
        let Some(queue) = run.queues.get_mut(&part).filter(|q| q.has(&at)) else {
            return void("no copy of a part sharing the job's items is placed there");
        };
        let mut given = Vec::new();
        let mut holds: BTreeSet<u64> = holds.iter().flat_map(|&[first, end]| first..end).collect();
        // What a loop's source's copy ran is named by its pulls until it is told that the result is
        // here. One that is and was let go, as too old, is out to no copy: its item is free.
        if shape.as_ref().is_some_and(|shape| is(shape.source)) {
            holds.retain(|&item| !run.rollouts.over(item, who));
        }
        match queue.pull(&at, on, &holds, step) {
            Some(items) => given.push((at, on, items)),
            None => say(
                &self.name,
                format_args!(
                    "holds the pull of `{part}` of `{job}` on {}: nothing to give it yet",
                    named(&at)
                ),
            ),
        }
        self.answer_held(&job, &part, given);
    }

    /// Answers each pull held of `job`'s `part` that its queue now has something for, after
    /// `given`, each copy's batch already given: each a [`Control::Given`] in `answers`, said.
    fn answer_held(&mut self, job: &str, part: &str, mut given: Vec<(CopyAt, On, Vec<u64>)>) {
        let submission = self.submissions.get(job).copied().unwrap_or_default();
        let Some(run) = self.runs.get_mut(job) else {
            return;
        };
        let arrangement = run.arranged.unwrap_or_default();
        let Some(queue) = run.queues.get_mut(part) else {
            return;
        };
        let recent = &run.recent;
        given.extend(queue.answer_held(|(d, _)| step_time(recent, part, &d.member)));
        let (free, out) = queue.counts();
        for (at, on, items) in given {
            say(
                &self.name,
                format_args!(
                    "gives `{part}` of `{job}` on {} {} items, from {}: {free} free, {out} out",
                    named(&at),
                    items.len(),
                    items[0]
                ),
            );
            let (device, copy) = at;
            self.answers.push((
                on,
                Control::Given {
                    job: job.into(),
                    submission,
                    arrangement,
                    part: part.into(),
                    device,
                    copy,
                    items: crate::placed::runs(&items),
                    batch: None,
                },
            ));
        }
    }

    /// The answer to `request` at the door ([`Keeper::door`]), and how far the ledger must be
    /// synced before it goes: through what it wrote, through the end of each job it says ended
    /// ([`Keeper::ended_reported`]), and, for an ask under a key the job holds, through that
    /// key's `Ask`, which the answer repeats: told sooner, a client asking again because its
    /// answer was slow could be given numbers a crash then loses, and the next ask takes. An
    /// answer that wrote nothing, says no job ended and repeats no ask, a refusal or the status
    /// of jobs still running, goes at once (0).
    fn answer(
        &mut self,
        request: DoorRequest,
        handed: Option<Handed>,
    ) -> Result<(usize, Answering), MemberError> {
        let before = self.len();
        let ended = self.ended_reported(&request);
        let repeated = match &request {
            DoorRequest::Ask { job, key, .. } => {
                self.pool.asked(job, key).map_or(0, |(.., entry)| entry + 1)
            }
            _ => 0,
        };
        let answering = self.door(request, handed)?;
        let wrote = if self.len() > before { self.len() } else { 0 };
        Ok((wrote.max(ended).max(repeated), answering))
    }

    /// How far the ledger must be synced before the answer to `request` goes: the end of each
    /// ended job it reports: the pool's status every one, a request for an end the job's. A job's
    /// end is handed to the ledger's writer when it is taken, and synced later: told sooner, a
    /// client could read the ledger without it, or be told of an end a crash then loses. Any
    /// other request reports no end.
    fn ended_reported(&self, request: &DoorRequest) -> usize {
        match request {
            DoorRequest::Status => self.done.values().map(|run| run.ended_at).max(),
            // An end asked of a job ended is refused, the pool holding it no more: that too says
            // it ended. Its results are refused until then, not held ([`Keeper::write_results`]):
            // held, they would be written out first, and a crash before the sync would leave
            // files that the same request, made again, would refuse to write over.
            DoorRequest::End { job } => self.done.get(job).map(|run| run.ended_at),
            _ => None,
        }
        .unwrap_or(0)
    }

    /// How far each job with data has run, and each done, in order of name within each.
    fn progress(&self) -> Vec<Progress> {
        self.runs
            .iter()
            .chain(&self.done)
            .map(|(job, run)| Progress {
                job: job.clone(),
                results: run.have(),
                of: run.wanted(),
                failed: run.failed.clone(),
                service: self.pool.is_service(job),
            })
            .collect()
    }

    /// Writes the results of `job`, which is done, as files in `directory`, made if it is not
    /// there: each `<part>-<item>`, its bytes from the store, never over a file there already.
    /// A job whose end is not yet synced is not done here: refused as [`DoorRefusal::NotDone`],
    /// and nothing is written.
    fn write_results(&self, job: &str, directory: &str) -> Result<Vec<ResultFile>, DoorRefusal> {
        if let Some(run) = self.runs.get(job) {
            return Err(DoorRefusal::NotDone {
                job: job.into(),
                results: run.have(),
                of: run.wanted(),
            });
        }
        let Some(run) = self.done.get(job) else {
            return Err(DoorRefusal::NoJob { job: job.into() });
        };
        // Its end handed to the ledger's writer and not yet synced: not done to anyone outside,
        // who could read the ledger without it, or lose it to a crash after being answered. The
        // status that would say it ended waits for that sync ([`Keeper::ended_reported`]), so a
        // client that hears it ended is given its results.
        if self.synced < run.ended_at {
            return Err(DoorRefusal::NotDone {
                job: job.into(),
                results: run.have(),
                of: run.wanted(),
            });
        }
        if let Some(failure) = &run.failed {
            return Err(DoorRefusal::Failed {
                job: job.into(),
                failure: failure.clone(),
            });
        }
        let store = self.store.as_ref().ok_or(DoorRefusal::NoStore)?;
        let mut files = write_files(
            store,
            directory,
            run.results
                .iter()
                .map(|((part, item), kept)| (part, *item, kept)),
        )?;
        files.extend(write_states(store, directory, &run.states)?);
        Ok(files)
    }

    /// Takes the items `inputs` asked of the service `job` under `key` ([`DoorRequest::Ask`]):
    /// read into the store as a submission's are, checked against the job's graph and the
    /// items it holds, and written to the ledger ([`Change::Ask`]); then added to the job's
    /// data, its pending items and the queues of its parts whose copies share them, so that
    /// its members are told them with what is placed on them ([`tell`]). An ask of a key the job
    /// holds is answered with that ask, written again, if it asked the same items, and refused
    /// if not.
    fn ask(
        &mut self,
        job: &str,
        key: &str,
        inputs: &[Items],
        interactive: bool,
    ) -> Result<Result<DoorAnswer, DoorRefusal>, MemberError> {
        let data_refusal = |reason: String| DoorRefusal::Data { reason };
        if !self.pool.is_service(job) {
            return Ok(Err(if self.pool.arrangement(job).is_some() {
                DoorRefusal::NotService { job: job.into() }
            } else {
                DoorRefusal::NoJob { job: job.into() }
            }));
        }
        let Some(graph) = self.data.get(job).and_then(|d| d.graph.clone()) else {
            return Ok(Err(DoorRefusal::NoJob { job: job.into() }));
        };
        let Some(store) = self.store.clone() else {
            return Ok(Err(DoorRefusal::NoStore));
        };
        // Every input once, each with items: as many of each, the pool checks.
        for (i, items) in inputs.iter().enumerate() {
            let Some(input) = graph.inputs.iter().find(|g| g.name == items.input) else {
                return Ok(Err(data_refusal(format!(
                    "the graph has no input `{}`",
                    items.input
                ))));
            };
            if inputs[..i].iter().any(|e| e.input == items.input) {
                return Ok(Err(data_refusal(format!(
                    "the input `{}` is given twice",
                    items.input
                ))));
            }
            if input.keep > self.trust {
                return Ok(Err(DoorRefusal::AboveCoordinator {
                    what: format!("the input `{}`", input.name),
                    keep: input.keep,
                    coordinator: self.trust,
                }));
            }
        }
        if let Some(input) = graph
            .inputs
            .iter()
            .find(|g| !inputs.iter().any(|i| i.input == g.name))
        {
            return Ok(Err(data_refusal(format!(
                "the input `{}` has no items",
                input.name
            ))));
        }
        let mut read = Vec::new();
        let mut asked = Vec::new();
        let mut refusal = None;
        for items in inputs {
            match read_items(&graph, items, &store, &mut read) {
                Ok(items) => asked.push(items),
                Err(why) => {
                    refusal = Some(why);
                    break;
                }
            }
        }
        // What it read is held at its input's level, whatever the answer, as a submission's is.
        for (hash, keep) in &read {
            raise(&mut self.levels, hash, *keep);
        }
        if let Some(refusal) = refusal {
            return Ok(Err(refusal));
        }
        // Each input's items are of one dtype and shape, the ones asked before among them.
        let held = &self.data[job].inputs;
        for items in &asked {
            if let Some(before) = held
                .iter()
                .find(|h| h.input == items.input && !h.items.is_empty())
                && (before.dtype, &before.shape) != (items.dtype, &items.shape)
            {
                return Ok(Err(data_refusal(format!(
                    "the items asked of the input `{}` are {:?} of the shape {:?}, and those it \
                     holds {:?} of {:?}",
                    items.input, items.dtype, items.shape, before.dtype, before.shape
                ))));
            }
        }
        if let Some((first, before, was_interactive, _)) = self.pool.asked(job, key) {
            let count = before.first().map_or(0, |i| i.items.len() as u64);
            let same = graph.inputs.iter().all(|g| {
                let of = |list: &[InputItems]| {
                    list.iter()
                        .find(|i| i.input == g.name)
                        .map(|i| i.items.clone())
                };
                of(before) == of(&asked)
            }) && was_interactive == interactive;
            return Ok(if same {
                Ok(DoorAnswer::Asked {
                    job: job.into(),
                    first,
                    count,
                    again: true,
                })
            } else {
                Err(DoorRefusal::KeyReused {
                    job: job.into(),
                    key: key.into(),
                })
            });
        }
        let owned = |hash: &str| {
            self.levels_lost.contains(hash)
                || (!self.levels.contains_key(hash) && store.path(hash).is_some())
        };
        if let Some(refusal) = below_known(&self.levels, &owned, &graph, &asked) {
            return Ok(Err(refusal));
        }
        match self.take(Change::Ask {
            job: job.into(),
            key: key.into(),
            items: asked.clone(),
            interactive,
        })? {
            Ok(_) => {}
            Err(e) => {
                return Ok(Err(DoorRefusal::Pool {
                    reason: e.to_string(),
                }));
            }
        }
        for (hash, keep) in levels_given(&graph, &asked) {
            raise(&mut self.levels, hash, keep);
        }
        let data = self.data.get_mut(job).expect("found above");
        let (first, count) = data.add(&asked, interactive);
        let items = first..first + count;
        let mut shared = Vec::new();
        if let Some(run) = self.runs.get_mut(job) {
            run.of += run.parts * count;
            run.pending.extend(items.clone());
            for (part, queue) in &mut run.queues {
                queue.add(items.clone(), interactive);
                shared.push(part.clone());
            }
        }
        // A copy whose pull was held for want of items is given some now.
        for part in shared {
            self.answer_held(job, &part, Vec::new());
        }
        say(
            &self.name,
            format_args!(
                "takes {count} items asked of `{job}` under `{key}`, from item {first}{}",
                if interactive { ", interactive" } else { "" }
            ),
        );
        Ok(Ok(DoorAnswer::Asked {
            job: job.into(),
            first,
            count,
            again: false,
        }))
    }

    /// Writes the results of item `item` of `job`, running or done, as files in `directory`,
    /// made if it is not there, as [`Keeper::write_results`] writes a job's: each
    /// `<part>-<item>`, never over a file there already. Refused until every result of the item
    /// is in and its line synced, so that no client is answered with what a crash could lose; of
    /// a job that failed, an item whose results are not all in is refused as the job is. A job
    /// the coordinator holds no run of, never submitted or ended, is no job here.
    fn write_item(
        &self,
        job: &str,
        item: u64,
        directory: &str,
    ) -> Result<Vec<ResultFile>, DoorRefusal> {
        let Some(run) = self.runs.get(job).or_else(|| self.done.get(job)) else {
            return Err(DoorRefusal::NoJob { job: job.into() });
        };
        let items = run.of.checked_div(run.parts).unwrap_or(0);
        if item >= items {
            return Err(DoorRefusal::NoItem {
                job: job.into(),
                item,
                items,
            });
        }
        let results: Vec<(&String, &Kept)> = run
            .results
            .iter()
            .filter(|((_, i), kept)| *i == item && kept.at <= self.synced)
            .map(|((part, _), kept)| (part, kept))
            .collect();
        if (results.len() as u64) < run.parts {
            // Of a job that failed, the rest never come: said once its failure is synced, so
            // that no client is told of a failure a crash could lose, as its results are not
            // ([`Keeper::write_results`]).
            return Err(match &run.failed {
                Some(failure) if self.synced >= run.ended_at => DoorRefusal::Failed {
                    job: job.into(),
                    failure: failure.clone(),
                },
                _ => DoorRefusal::NotAnswered {
                    job: job.into(),
                    item,
                    results: results.len() as u64,
                    of: run.parts,
                },
            });
        }
        let store = self.store.as_ref().ok_or(DoorRefusal::NoStore)?;
        write_files(
            store,
            directory,
            results.into_iter().map(|(part, kept)| (part, item, kept)),
        )
    }

    /// Each running job's work, as its members are told it.
    fn works(&self) -> BTreeMap<String, Work> {
        self.runs
            .iter()
            .filter_map(|(job, run)| {
                let data = self.data.get(job)?;
                Some((
                    job.clone(),
                    Work {
                        submission: self.submissions.get(job).copied().unwrap_or_default(),
                        arrangement: run.arranged.unwrap_or_default(),
                        graph: data.graph.clone()?,
                        items: data.inputs.clone(),
                        pending: run.pending.clone(),
                        service: self.pool.is_service(job),
                        interactive: interactive_pending(data, &run.pending),
                    },
                ))
            })
            .collect()
    }

    /// A step `who` said it ran ([`Control::Stepped`]), of a job running or done, written to the
    /// ledger: one entry for each step attempted, with the version of the weights it began under,
    /// its item's seed if the job states one, and for a learner's step the items it took. A step
    /// on a device not `who`'s is dropped, and so is a live learner's said by a member it does not
    /// run on, and one under a version the ledger has not written ([`Change::Weights`]): of a
    /// loop's source, its result is not held then, and its item runs again.
    fn stepped(&mut self, who: &str, word: Control) -> Result<(), MemberError> {
        let Control::Stepped {
            job,
            part,
            item,
            device,
            arrangement,
            seconds,
            settled,
            copy,
            sent,
            version,
        } = word
        else {
            return Ok(());
        };
        let (job, part) = (job.as_str(), part.as_str());
        // Held to what the pool measures by, for the coordinator's own means and the ledger too.
        let seconds = mag_mortar::seconds_taken(seconds);
        if device.member != who {
            say(
                &self.name,
                format_args!(
                    "drops a step of `{part}` on item {item} of `{job}` on {device}: said by \
                     `{who}`, which does not hold the device"
                ),
            );
            return Ok(());
        }
        // Of a job of the name that ended before this one was submitted: not this one's.
        if (self.submissions.get(job)).is_some_and(|&submitted| arrangement < submitted) {
            say(
                &self.name,
                format_args!(
                    "drops a step of `{part}` on item {item} of `{job}` from `{who}`: run for an \
                     earlier job of that name"
                ),
            );
            return Ok(());
        }
        // A learner is not moved while its job runs: only its member ran a step of it. Taken from
        // another, the step would be the learner's own, its batch read.
        let graph = self.data.get(job).and_then(|d| d.graph.as_ref());
        let learner = graph.and_then(|g| Some(&g.parts[Shape::of(g)?.learner].name));
        if learner.is_some_and(|name| name == part) && !self.makes(job, part, who) {
            say(
                &self.name,
                format_args!(
                    "drops a step of `{part}` of `{job}`: `{who}` does not run the learner"
                ),
            );
            return Ok(());
        }
        // A step said after its job's end, on another channel than what ended it, is written as
        // one before it is: the job's data is gone, and the run has kept the graph.
        let Some(run) = self.runs.get_mut(job).or_else(|| self.done.get_mut(job)) else {
            say(
                &self.name,
                format_args!("`{who}` says it ran a step of `{job}`, which does not run here"),
            );
            return Ok(());
        };
        let graph = (self.data.get(job))
            .and_then(|data| data.graph.as_ref())
            .or(run.graph.as_ref());
        let shape = graph.and_then(Shape::of);
        let named = |p: usize| graph.is_some_and(|g| g.parts[p].name == part);
        let (learner, source) =
            (shape.as_ref()).map_or((false, false), |s| (named(s.learner), named(s.source)));
        let seed = graph
            .and_then(|g| g.job.seed)
            .map(|s| mag_by::item_seed(s, item));
        // A source's step began its item's result under its version, by which that result is
        // judged when it would be taken.
        let fresh = source && !run.results.contains_key(&(part.to_string(), item));
        if !run.recorded.insert((
            part.into(),
            item,
            (device.clone(), copy),
            arrangement,
            seconds.to_bits(),
            version,
        )) {
            say(
                &self.name,
                format_args!(
                    "`{who}` says again a step of `{part}` on item {item} of `{job}`: recorded \
                     once"
                ),
            );
            return Ok(());
        }
        if version > run.rollouts.current() {
            say(
                &self.name,
                format_args!(
                    "drops a step of `{part}` on item {item} of `{job}` from `{who}`: it names \
                     version {version} of its weight, which is not written"
                ),
            );
            if !fresh {
                return Ok(());
            }
            let outcome = run.rollouts.ran(item, who, arrangement, None);
            return self.outcome(job, part, item, who, outcome);
        }
        let (count, total) = run.steps.entry(part.into()).or_default();
        *count += 1;
        *total += seconds;
        run.timed(part, who, seconds);
        let learner_index = shape.as_ref().map(|s| s.learner);
        // A learner's step took its batch.
        let mut took = Vec::new();
        let mut unread = None;
        if learner
            && run.rollouts.steps.insert(item)
            && let Some(batch) = run.rollouts.batches.get(item as usize)
        {
            took = batch.items.clone();
            unread = Some(batch.hash.clone());
        }
        let outcome = match fresh {
            true => run.rollouts.ran(item, who, arrangement, Some(version)),
            false => Outcome::Waits,
        };
        self.note(vec![Change::Step {
            job: job.into(),
            part: part.into(),
            item,
            device,
            arrangement,
            seconds,
            settled,
            copy,
            sent,
            version,
            seed,
            took,
        }]);
        // The learner has read its batch's blob: no member is named a reader of it any more.
        if let (Some(hash), Some(p)) = (unread, learner_index)
            && let Some(reads) = self.data.get_mut(job).and_then(|d| d.reads.get_mut(p))
        {
            reads.retain(|b| b.hash != hash);
            self.rollouts.retell = true;
        }
        self.outcome(job, part, item, who, outcome)
    }

    /// Does what `outcome` says a step heard, or a result come, from `peer` makes of the item
    /// `item` of `job`'s source `part`: its result held, it leaves the source's queue, and the
    /// learner may be given a batch; its result not held for want of its version, it is free
    /// again.
    fn outcome(
        &mut self,
        job: &str,
        part: &str,
        item: u64,
        peer: &str,
        outcome: Outcome,
    ) -> Result<(), MemberError> {
        let Some(run) = self.runs.get_mut(job) else {
            return Ok(());
        };
        let held = run.rollouts.untaken();
        let queue = run.queues.get_mut(part);
        let of = format!("the result of `{part}` for item {item} of `{job}` from `{peer}`");
        match outcome {
            Outcome::Waits => return Ok(()),
            Outcome::Twice => {
                say(
                    &self.name,
                    format_args!("does not hold {of}: it holds one of the item already"),
                );
                return Ok(());
            }
            Outcome::Held => {
                if let Some(queue) = queue {
                    queue.result(item);
                }
                say(
                    &self.name,
                    format_args!("holds {of} for its learner: {held} held"),
                );
            }
            Outcome::Unjudged | Outcome::Again => {
                if let Some(queue) = queue {
                    queue.again(item);
                }
                let why = match outcome {
                    Outcome::Again => {
                        "it is as one of another channel, and may be that one sent again"
                    }
                    _ => "the version its step names is not written",
                };
                say(
                    &self.name,
                    format_args!("does not hold {of}: {why}; the item runs again"),
                );
            }
        }
        self.next_batch(job)
    }

    /// The words that tell `member` the blobs kept above its trust, of which it may hold none:
    /// every blob whose level the coordinator knows above it, [`mag_by::DROP_AT_ONCE`] to a word.
    /// None for a member at the highest trust, or one the pool does not hold.
    ///
    /// Not one a part placed on it reads now: a job live at a lower level, from before a later
    /// submission raised the blob's, keeps the member it was placed on, which would fetch it
    /// again at once. It is told at a join after that job leaves it.
    fn drops(&self, member: &str) -> Vec<Control> {
        let Some(trust) = self.trust_of(member) else {
            return Vec::new();
        };
        let described = self.pool.describe();
        let reads: BTreeSet<&str> = described
            .jobs
            .iter()
            .flat_map(|held| {
                let reads = self
                    .data
                    .get(&held.arrangement.job)
                    .map(|d| d.reads.as_slice())
                    .unwrap_or_default();
                held.arrangement
                    .places
                    .iter()
                    .zip(reads)
                    .filter(|(place, _)| crate::placed::devices(place).any(|d| d.member == member))
                    .flat_map(|(_, blobs)| blobs.iter().map(|b| b.hash.as_str()))
            })
            .collect();
        let above: Vec<String> = self
            .levels
            .iter()
            .filter(|&(hash, &level)| level > trust && !reads.contains(hash.as_str()))
            .map(|(hash, _)| hash.clone())
            .collect();
        above
            .chunks(mag_by::DROP_AT_ONCE)
            .map(|blobs| Control::Drop {
                blobs: blobs.to_vec(),
            })
            .collect()
    }

    /// The trust the pool holds `member` at.
    fn trust_of(&self, member: &str) -> Option<Trust> {
        self.pool
            .describe()
            .members
            .iter()
            .find(|m| m.name == member)
            .map(|m| m.trust)
    }

    /// Takes `who`'s word that its store held `blobs`, which it was told are kept above its trust,
    /// and that it removes them: written, as `Change::Dropped`, with the blobs of them the
    /// coordinator knows above its trust. A word naming none of those changes nothing.
    fn dropped(&mut self, who: &str, blobs: Vec<String>) -> Result<(), MemberError> {
        let Some(trust) = self.trust_of(who) else {
            return Ok(());
        };
        let blobs: Vec<String> = blobs
            .into_iter()
            .filter(|h| self.levels.get(h).is_some_and(|&level| level > trust))
            .collect();
        if blobs.is_empty() {
            return Ok(());
        }
        let n = blobs.len();
        match self.take(Change::Dropped {
            member: who.into(),
            trust,
            blobs,
        })? {
            Ok(_) => self.says_written(format_args!(
                "`{who}` held {n} blobs kept above its trust {trust}, and removes them: written"
            )),
            Err(e) => say(
                &self.name,
                format_args!(
                    "`{who}` held {n} blobs above its trust, and the pool refused it ({e})"
                ),
            ),
        }
        Ok(())
    }

    /// Takes `who`'s word that its store holds `blobs`, fetched ahead of a move onto `device`
    /// ([`Control::FetchedAhead`]): written as [`Change::Fetched`] and synced, and the pool weighs
    /// the moves onto the device again. Only of a device of `who`'s, and of the blobs the pool
    /// asked of it; a word of none of them changes nothing.
    fn fetched(
        &mut self,
        who: &str,
        device: DeviceId,
        blobs: Vec<String>,
    ) -> Result<(), MemberError> {
        let asked: BTreeSet<&String> = (self.pool.fetching_ahead())
            .filter(|f| f.device == device)
            .flat_map(|f| &f.blobs)
            .collect();
        let blobs: Vec<String> = (blobs.into_iter()).filter(|b| asked.contains(b)).collect();
        if device.member != who || blobs.is_empty() {
            say(
                &self.name,
                format_args!("`{who}` says it fetched ahead what was not asked of it: not taken"),
            );
            return Ok(());
        }
        let n = blobs.len();
        let what = format!("`{who}` fetched {n} blobs ahead of a move onto {device}");
        match self.take(Change::Fetched { device, blobs })? {
            Ok(_) => self.says_written(format_args!("{what}: written")),
            Err(e) => say(
                &self.name,
                format_args!("{what}, and the pool refused it ({e})"),
            ),
        }
        Ok(())
    }

    /// Answers the fetches ahead asked of its own devices, done since it holds every job's data,
    /// one word a device, and then reads the jobs' runs from the pool ([`Keeper::refresh`]):
    /// what the members are told after is read from the pool as those answers left it. Gives
    /// the count of entries the ledger then has, which what is told waits to be synced.
    fn answer_own_and_refresh(&mut self) -> Result<usize, MemberError> {
        let name = self.name.clone();
        // One word a device, of every blob asked of it: the moves onto it weighed together.
        let mut own: BTreeMap<DeviceId, BTreeSet<String>> = BTreeMap::new();
        for f in self
            .pool
            .fetching_ahead()
            .filter(|f| f.device.member == name)
        {
            own.entry(f.device.clone())
                .or_default()
                .extend(f.blobs.iter().cloned());
        }
        for (device, blobs) in own {
            self.fetched(&name, device, blobs.into_iter().collect())?;
        }
        self.refresh();
        Ok(self.len())
    }

    /// Takes `who`'s word that its fetches keep blobs at `bytes_per_second`
    /// ([`Control::FetchRate`]): written, as `Change::Report` of the member as the pool holds it
    /// with that rate, and synced, unless the pool holds that rate already. A report weighs no
    /// move of a running job, as a join would: the rate prices the moves weighed after it. A rate
    /// not above 0, or not finite, or of a member the pool does not know, changes nothing; one
    /// under the least the pool works with is written as that ([`mag_mortar::rate_taken`]).
    fn fetch_rate(&mut self, who: &str, bytes_per_second: f64) -> Result<(), MemberError> {
        let Some(rate) = mag_mortar::rate_taken(bytes_per_second) else {
            say(
                &self.name,
                format_args!(
                    "`{who}` says it fetches at {bytes_per_second} bytes a second: not taken"
                ),
            );
            return Ok(());
        };
        let bytes_per_second = rate;
        let Some(known) = (self.pool.describe().members)
            .into_iter()
            .find(|m| m.name == who)
        else {
            return Ok(());
        };
        if known.fetch_bytes_per_second == Some(bytes_per_second) {
            return Ok(());
        }
        let member = Member {
            fetch_bytes_per_second: Some(bytes_per_second),
            ..known
        };
        match self.take(Change::Report { member })? {
            Ok(_) => self.says_written(format_args!(
                "`{who}` fetches at {bytes_per_second} bytes a second: its report written"
            )),
            Err(e) => say(
                &self.name,
                format_args!("`{who}`'s fetch rate, and the pool refused it ({e})"),
            ),
        }
        Ok(())
    }

    /// Takes a member's word that a part of `job`'s `submission` failed: the job ends as failed,
    /// its end written to the ledger with why, its devices free, and its results counted so far
    /// kept for the record. The door's `result` refuses it with the reason. A word for an earlier
    /// submission of the name, or for a job that does not run here, changes nothing.
    fn failed(&mut self, who: &str, said: Control) -> Result<(), MemberError> {
        let Control::Failed {
            job,
            submission,
            part,
            places,
            arrangement,
            item,
            reason,
        } = said
        else {
            return Ok(());
        };
        let job = job.as_str();
        if self.submissions.get(job) != Some(&submission) || !self.runs.contains_key(job) {
            say(
                &self.name,
                format_args!(
                    "`{who}` says the part `{part}` of `{job}` failed ({reason}), for a job that \
                     does not run here: nothing changes"
                ),
            );
            return Ok(());
        }
        // Only a member the part runs on now may end the job: one it was taken from may still
        // finish a step there, and its word is of a placing that is gone.
        if !self.makes(job, &part, who) {
            say(
                &self.name,
                format_args!(
                    "`{who}` says the part `{part}` of `{job}` failed ({reason}), and the part does \
                     not run on it: nothing changes"
                ),
            );
            return Ok(());
        }
        // Nor from a runner of a placing since changed, which its member may say late: the word
        // names the arrangement its runner was started on, and an item of the pending items it
        // was given, which are worked out again with the arrangement, and after a restart. One of
        // the runner now is taken even at an item whose result came in from elsewhere since: it
        // has stopped, and nothing would start it again.
        let placed_now = self
            .pool
            .describe()
            .jobs
            .iter()
            .find(|h| h.arrangement.job == job)
            .map(|h| h.arrangement.places.clone());
        let pending = |i: u64| self.runs.get(job).is_some_and(|r| r.pending.contains(&i));
        let before = arrangement.is_some_and(|a| self.pool.arranged(job) != Some(a));
        let moved = placed_now.as_ref() != Some(&places) || before;
        // But a learner's runner runs on through what moves its job's copies, and its place, which
        // no arrangement moves, is this member's: its word is of the runner now whichever it was
        // said under, and its item is its step, not one of the pending items.
        let graph = self.data.get(job).and_then(|d| d.graph.as_ref());
        let learner = graph
            .is_some_and(|g| crate::rollouts::learner(g).is_some_and(|p| g.parts[p].name == part));
        if !learner && (moved || item.is_some_and(|i| !pending(i))) {
            say(
                &self.name,
                format_args!(
                    "`{who}` says the part `{part}` of `{job}` failed ({reason}), as it was placed \
                     before: nothing changes"
                ),
            );
            return Ok(());
        }
        let failure = Failure {
            part,
            item,
            member: who.into(),
            reason,
        };
        self.end_failed(job, failure)
    }

    /// Ends as failed every live job with state ([`Graph::holds_state`]) when the coordinator
    /// `name` takes up its ledger: at its first back part, or else its learner, no item, for the
    /// restart.
    fn end_with_state(&mut self, name: &str) -> Result<(), MemberError> {
        let with_state: Vec<(String, String)> = (self.runs.keys())
            .filter_map(|job| {
                let graph = self.data.get(job)?.graph.as_ref()?;
                let back = (graph.parts.iter().position(|p| p.with.is_some()))
                    .or_else(|| (0..graph.parts.len()).find(|&p| graph.holds_state(p)))?;
                Some((job.clone(), graph.parts[back].name.clone()))
            })
            .collect();
        for (job, part) in with_state {
            let failure = Failure {
                part,
                item: None,
                member: name.into(),
                reason: "the coordinator began again, and a job with state does not run on \
                         across that: which items its parts that hold state applied is not known"
                    .into(),
            };
            self.end_failed(&job, failure)?;
        }
        Ok(())
    }

    /// Ends `job` as failed for `failure`: written, its run kept done with why.
    fn end_failed(&mut self, job: &str, failure: Failure) -> Result<(), MemberError> {
        match self.take(Change::Failed {
            job: job.into(),
            failure: failure.clone(),
        })? {
            Ok(_) => self.says_written(format_args!("`{job}` failed: {failure}. It ends, written")),
            Err(e) => say(
                &self.name,
                format_args!("`{job}` failed ({failure}), and the pool refused its end ({e})"),
            ),
        }
        if let Some(mut run) = self.runs.remove(job) {
            run.failed = Some(failure);
            run.ended_at = self.len();
            self.done.insert(job.into(), run);
        }
        self.finished += 1;
        self.data.remove(job);
        Ok(())
    }

    /// Whether the part `part` of `job` runs on `member` now, as the pool places it: on its
    /// device, or its first copy's, which works through the items; or, if its copies share the
    /// items ([`mag_by::Graph::shares`]), on any of them.
    fn makes(&self, job: &str, part: &str, member: &str) -> bool {
        let Some(graph) = self.data.get(job).and_then(|d| d.graph.as_ref()) else {
            return false;
        };
        let Some(index) = graph.parts.iter().position(|p| p.name == part) else {
            return false;
        };
        let Some(place) = (self.pool.arrangement(job)).and_then(|a| a.places.get(index)) else {
            return false;
        };
        if graph.shares(index, place) {
            crate::placed::devices(place).any(|d| d.member == member)
        } else {
            crate::placed::runs_on(place) == Some(member)
        }
    }

    /// Takes a result a member sent, or that a part on the coordinator's own devices made: kept
    /// by hash in the store, and counted once, by the part that made it and its item. When the
    /// job has every result of every item, it is done: it ends, its end written to the ledger,
    /// and its results are kept. It is counted on the channel it came on (`written`) once the
    /// ledger's entries after it are synced, whether this counts it or one before it did, or it
    /// is not taken.
    fn result(&mut self, arrived: Arrived, written: Arc<Written>) -> Result<(), MemberError> {
        let taken = self.take_result(arrived);
        // Counted once the ledger's entries after it are synced: its own line, or one before it
        // that counted it, and the job's end if it is done.
        self.written.push((self.len(), written));
        taken
    }

    fn take_result(&mut self, arrived: Arrived) -> Result<(), MemberError> {
        let Arrived {
            job,
            submission,
            peer,
            channel,
            tensor,
            bytes,
            ..
        } = arrived;
        let (from, item) = (tensor.from.clone(), tensor.step);
        // Sent for an earlier submission of the name, and taken before this one was placed.
        if self.submissions.get(&job) != Some(&submission) {
            say(
                &self.name,
                format_args!(
                    "takes no result of `{from}` for item {item} sent for an earlier job named \
                     `{job}`"
                ),
            );
            return Ok(());
        }
        let (Some(run), Some(store)) = (self.runs.get_mut(&job), self.store.as_ref()) else {
            say(
                &self.name,
                format_args!(
                    "takes no result of `{from}` for item {item} of `{job}` from `{peer}`: the \
                     job does not run here"
                ),
            );
            return Ok(());
        };
        // A loop's: a source's result for its learner is held, and a learner's opaque bytes are
        // its weight's next version, but at the step after its last, its state.
        let graph = self.data.get(&job).and_then(|d| d.graph.as_ref());
        if let Some((g, shape)) = graph.and_then(|g| Some((g, Shape::of(g)?))) {
            let learner = g.parts[shape.learner].name.as_str();
            if from == g.parts[shape.source].name && tensor.to.as_deref() == Some(learner) {
                return self.hold(&job, (&peer, channel), tensor, bytes);
            }
            let all = self.data.get(&job).map_or(0, item_count);
            let last = item == run.rollouts.batches.len() as u64 && run.rollouts.given == all;
            if from == learner && tensor.dtype == Dtype::Bytes && !last {
                return self.take_version(&job, &peer, item, bytes);
            }
        }
        // What a back part sends to no part is its state, sent once, after its last item; a
        // learner's, of opaque bytes, as its result is not.
        let graph = self.data.get(&job).and_then(|d| d.graph.as_ref());
        let state = graph.is_some_and(|g| {
            sends_state(g, &from) && (Shape::of(g).is_none() || tensor.dtype == Dtype::Bytes)
        });
        if state && run.states.contains_key(&from) {
            say(
                &self.name,
                format_args!(
                    "has the state of `{from}` of `{job}` already: the one `{peer}` sent again is \
                     not taken again"
                ),
            );
            return Ok(());
        }
        if state {
            let hash = match store.put_unsynced(&mut &bytes[..]) {
                Ok((_, hash, _)) => hash,
                Err(e) => {
                    say(
                        &self.name,
                        format_args!("did not keep the state of `{from}` of `{job}` ({e})"),
                    );
                    return Ok(());
                }
            };
            // Synced with what follows it, at the latest with the job's `done`, which waits for it.
            self.note(vec![Change::State {
                job: job.clone(),
                part: from.clone(),
                hash: hash.clone(),
            }]);
            if let Some(keep) = (self.data.get(&job).and_then(|d| d.graph.as_ref()))
                .and_then(|g| state_level(g, &from))
            {
                raise(&mut self.levels, &hash, keep);
            }
            let at = self.len();
            let run = self.runs.get_mut(&job).expect("found above");
            run.states.insert(from.clone(), Kept::state(hash, at));
            say(
                &self.name,
                format_args!(
                    "takes the state of `{from}` of `{job}` from `{peer}`, after item {item}: {} \
                     of {}",
                    run.have(),
                    run.wanted()
                ),
            );
            return self.done_if_all_in(&job);
        }
        if run.results.contains_key(&(from.clone(), item)) {
            say(
                &self.name,
                format_args!(
                    "has the result of `{from}` for item {item} of `{job}` already: the one \
                     `{peer}` sent again is not counted again"
                ),
            );
            return Ok(());
        }
        // Synced with the ledger line that counts it, before that line is written.
        let hash = match store.put_unsynced(&mut &bytes[..]) {
            Ok((_, hash, _)) => hash,
            Err(e) => {
                say(
                    &self.name,
                    format_args!(
                        "did not keep the result of `{from}` for item {item} of `{job}` ({e})"
                    ),
                );
                return Ok(());
            }
        };
        // Written before it is counted: a coordinator that takes up the ledger counts it, and runs
        // the item no more. Synced with what follows it, at the latest with the job's `done`.
        self.note(vec![Change::Result {
            job: job.clone(),
            part: from.clone(),
            item,
            member: peer.clone(),
            hash: hash.clone(),
            dtype: tensor.dtype,
            shape: tensor.shape.clone(),
        }]);
        // Kept at its edge's level from now on, whatever a later submission names it as.
        if let Some(keep) = self
            .data
            .get(&job)
            .and_then(|d| d.graph.as_ref())
            .and_then(|g| result_level(g, &from))
        {
            raise(&mut self.levels, &hash, keep);
        }
        let at = self.len();
        let run = self.runs.get_mut(&job).expect("found above");
        let shared = run.queues.get_mut(&from).map(|queue| queue.result(item));
        run.results.insert(
            (from.clone(), item),
            Kept {
                hash,
                dtype: tensor.dtype,
                shape: tensor.shape,
                at,
            },
        );
        let (have, wanted) = (run.have(), run.wanted());
        say(
            &self.name,
            format_args!(
                "takes the result of `{from}` for item {item} of `{job}` from `{peer}`: {have} \
                 of {wanted}"
            ),
        );
        // A copy that held it may be idle now, its pull held.
        if shared.is_some() {
            self.answer_held(&job, &from, Vec::new());
        }
        self.done_if_all_in(&job)
    }

    /// Takes the result `tensor`, of `bytes`, that `peer` sent on `channel` of a loop's source for
    /// its learner ([`crate::rollouts`]): kept by hash in the store, held once the step that made
    /// it is heard ([`Keeper::outcome`]), its line written when it is taken, and counted once, by
    /// its item.
    fn hold(
        &mut self,
        job: &str,
        (peer, channel): (&str, u64),
        tensor: mag_by::Tensor,
        bytes: Vec<u8>,
    ) -> Result<(), MemberError> {
        let (from, item) = (tensor.from.clone(), tensor.step);
        let (Some(run), Some(store)) = (self.runs.get_mut(job), self.store.as_ref()) else {
            return Ok(());
        };
        if run.results.contains_key(&(from.clone(), item)) {
            say(
                &self.name,
                format_args!(
                    "has the result of `{from}` for item {item} of `{job}` already: the one \
                     `{peer}` sent again is not counted again"
                ),
            );
            return Ok(());
        }
        // Synced with the line that takes it.
        let hash = match store.put_unsynced(&mut &bytes[..]) {
            Ok((_, hash, _)) => hash,
            Err(e) => {
                say(
                    &self.name,
                    format_args!(
                        "did not keep the result of `{from}` for item {item} of `{job}` ({e})"
                    ),
                );
                return Ok(());
            }
        };
        let made = Made {
            hash,
            dtype: tensor.dtype,
            shape: tensor.shape,
            member: peer.into(),
            arrangement: tensor.arrangement,
        };
        let outcome = run.rollouts.made(item, made, channel);
        self.outcome(job, &from, item, peer, outcome)
    }

    /// Takes the next version of a loop's weight, `bytes`, that `peer` sent of the learner's
    /// step `step` ([`crate::rollouts`]): the version `step + 1`, kept by hash in the store and
    /// written ([`Change::Weights`]). Each member running a copy of the part is named a reader of
    /// it in place of the version before, and told its hash; the coordinator's own copies hold
    /// it at once, given it once ([`Change::WeightsGiven`]). The learner's pull may have waited for
    /// it, and is then given its batch. A version it has, or one not next, is not taken; and one it
    /// has that comes with other bytes is of a learner begun again, whose state is not the one the
    /// loop runs on, and fails the job. So does one it cannot keep, as its learner sends it no more
    /// and no batch would be given after it.
    fn take_version(
        &mut self,
        job: &str,
        peer: &str,
        step: u64,
        bytes: Vec<u8>,
    ) -> Result<(), MemberError> {
        let Some(graph) = self.data.get(job).and_then(|d| d.graph.clone()) else {
            return Ok(());
        };
        let Some(shape) = Shape::of(&graph) else {
            return Ok(());
        };
        let Some((q, blob)) = shape.versioned(&graph) else {
            return Ok(());
        };
        let (Some(run), Some(store)) = (self.runs.get_mut(job), self.store.as_ref()) else {
            return Ok(());
        };
        let version = step + 1;
        let current = run.rollouts.current();
        let kept = run.rollouts.versions.get(version as usize);
        if kept.is_some_and(|kept| *kept != crate::store::hash_of(&bytes)) {
            let failure = Failure {
                part: graph.parts[shape.learner].name.clone(),
                item: Some(step),
                member: peer.into(),
                reason: format!(
                    "it began again, its state gone: it gives version {version} of its weight \
                     again, with other bytes"
                ),
            };
            return self.end_failed(job, failure);
        }
        if version != current + 1 {
            say(
                &self.name,
                format_args!(
                    "takes no version {version} of `{job}`'s weight from `{peer}`: version \
                     {current} is current"
                ),
            );
            return Ok(());
        }
        let hash = match store.put_unsynced(&mut &bytes[..]) {
            Ok((_, hash, _)) => hash,
            Err(e) => {
                let failure = Failure {
                    part: graph.parts[shape.learner].name.clone(),
                    item: Some(step),
                    member: self.name.clone(),
                    reason: format!("version {version} of its weight was not kept ({e})"),
                };
                return self.end_failed(job, failure);
            }
        };
        let before = run.rollouts.versions.last().cloned();
        run.rollouts.versions.push(hash.clone());
        let part = graph.parts[q].name.clone();
        let mut changes = vec![Change::Weights {
            job: job.into(),
            part: part.clone(),
            blob,
            version,
            hash: hash.clone(),
        }];
        // Its own copies read it where it is.
        let described = self.pool.describe();
        let here = (described.jobs.iter())
            .find(|h| h.arrangement.job == job)
            .and_then(|h| h.arrangement.places.get(q))
            .is_some_and(|place| crate::placed::devices(place).any(|d| d.member == self.name));
        if here {
            changes.push(Change::WeightsGiven {
                job: job.into(),
                part: part.clone(),
                blob,
                version,
                member: self.name.clone(),
            });
        }
        // Kept at its versions' level from now on, as the ledger says ([`levels_of`]), and served
        // as any blob is.
        let keep = version_level(&graph, &part, blob).unwrap_or(Trust::Owner);
        raise(&mut self.levels, &hash, keep);
        let first = graph.parts[q].weights[blob].hash.clone();
        if let Some(reads) = self.data.get_mut(job).and_then(|d| d.reads.get_mut(q)) {
            reads.retain(|b| Some(&b.hash) != before.as_ref() || b.hash == first);
            reads.push(Blob {
                hash: hash.clone(),
                bytes: bytes.len() as u64,
                keep,
            });
        }
        self.rollouts
            .versions
            .told((job.into(), part.clone(), blob), version, hash.clone());
        self.rollouts.retell = true;
        self.note(changes);
        say(
            &self.name,
            format_args!(
                "takes version {version} of the weight {blob} of `{part}` of `{job}` from \
                 `{peer}`, made by its step {step}: {hash}"
            ),
        );
        self.next_batch(job)
    }

    /// Gives a loop's learner its next batch if it can ([`crate::rollouts::Loop::next`]): the
    /// results too old written stale ([`Change::Stale`]) and their items free again, and those
    /// given written ([`Change::Result`]), their bytes and the versions they were judged by one
    /// blob its member is named a reader of ([`crate::rollouts::batch_blob`]).
    /// Then its source's copies are held or let go ([`Keeper::pace`]).
    fn next_batch(&mut self, job: &str) -> Result<(), MemberError> {
        let Some(data) = self.data.get(job) else {
            return Ok(());
        };
        let Some(graph) = data.graph.clone() else {
            return Ok(());
        };
        let Some(shape) = Shape::of(&graph) else {
            return Ok(());
        };
        let items = item_count(data);
        let (take, stale) = shape.take(&graph);
        let (source, learner) = (
            graph.parts[shape.source].name.clone(),
            graph.parts[shape.learner].name.clone(),
        );
        let (Some(run), Some(store)) = (self.runs.get_mut(job), self.store.as_ref()) else {
            return Ok(());
        };
        let next = run.rollouts.next(take, stale, items);
        let current = run.rollouts.current();
        let mut changes = Vec::new();
        for &(item, version) in &next.stale {
            say(
                &self.name,
                format_args!(
                    "takes no result of `{source}` for item {item} of `{job}`: its step began \
                     under version {version}, and {current} is current; it runs again"
                ),
            );
            changes.push(Change::Stale {
                job: job.into(),
                part: source.clone(),
                item,
                version,
                current,
            });
            if let Some(queue) = run.queues.get_mut(&source) {
                queue.again(item);
            }
        }
        if !next.given.is_empty() {
            let mut bytes = Vec::new();
            let mut versions = Vec::new();
            for item in &next.given {
                let held = &run.rollouts.held[item];
                versions.push(held.version);
                match store.path(&held.made.hash).map(std::fs::read) {
                    Some(Ok(read)) => bytes.extend(read),
                    _ => {
                        self.note(changes);
                        let failure = Failure {
                            part: learner,
                            item: None,
                            member: self.name.clone(),
                            reason: format!(
                                "the result of `{source}` for item {item} is not in the \
                                 coordinator's store"
                            ),
                        };
                        return self.end_failed(job, failure);
                    }
                }
            }
            let bytes = crate::rollouts::batch_blob(bytes, &versions);
            let hash = match store.put_unsynced(&mut &bytes[..]) {
                Ok((_, hash, _)) => hash,
                Err(e) => {
                    self.note(changes);
                    let failure = Failure {
                        part: learner,
                        item: None,
                        member: self.name.clone(),
                        reason: format!("its batch was not kept ({e})"),
                    };
                    return self.end_failed(job, failure);
                }
            };
            let step = run.rollouts.batches.len();
            let mut taken = Vec::new();
            for &item in &next.given {
                let made = (run.rollouts.held.remove(&item).expect("held above")).made;
                changes.push(Change::Result {
                    job: job.into(),
                    part: source.clone(),
                    item,
                    member: made.member.clone(),
                    hash: made.hash.clone(),
                    dtype: made.dtype,
                    shape: made.shape.clone(),
                });
                taken.push((item, made));
            }
            let batch = Batch {
                items: next.given.clone(),
                hash: hash.clone(),
            };
            run.rollouts.batches.push(batch.clone());
            let pull = run.rollouts.pull.take().expect("a batch is given a pull");
            self.note(changes);
            changes = Vec::new();
            let at = self.len();
            let keep = result_level(&graph, &source);
            let run = self.runs.get_mut(job).expect("found above");
            for (item, made) in taken {
                run.results.insert(
                    (source.clone(), item),
                    Kept {
                        hash: made.hash.clone(),
                        dtype: made.dtype,
                        shape: made.shape,
                        at,
                    },
                );
                if let Some(keep) = keep {
                    raise(&mut self.levels, &made.hash, keep);
                }
            }
            let (have, wanted) = (run.have(), run.wanted());
            // Kept as each result in it is.
            let level = (graph.keeps().ok()).map_or(Trust::Owner, |k| k.edges[shape.take]);
            raise(&mut self.levels, &hash, level);
            if let Some(reads) = self
                .data
                .get_mut(job)
                .and_then(|d| d.reads.get_mut(shape.learner))
            {
                reads.push(Blob {
                    hash: hash.clone(),
                    bytes: bytes.len() as u64,
                    keep: level,
                });
            }
            say(
                &self.name,
                format_args!(
                    "gives `{learner}` of `{job}` its step {step}, {} results of `{source}` from \
                     item {}, as {hash}: {have} of {wanted}",
                    next.given.len(),
                    next.given[0]
                ),
            );
            self.give(job, learner, pull, batch);
        }
        self.note(changes);
        self.pace(job);
        Ok(())
    }

    /// Gives `batch` to the learner `part` of `job`, whose pull is `pull`
    /// ([`crate::rollouts::Loop`]'s): said once its member is told that it reads the batch's
    /// blob.
    fn give(
        &mut self,
        job: &str,
        part: String,
        (on, device, copy): (On, DeviceId, u32),
        batch: Batch,
    ) {
        let submission = self.submissions.get(job).copied().unwrap_or_default();
        let arrangement = (self.runs.get(job))
            .and_then(|run| run.arranged)
            .unwrap_or_default();
        self.rollouts.retell = true;
        self.rollouts.given.push((
            on,
            Control::Given {
                job: job.into(),
                submission,
                arrangement,
                part,
                device,
                copy,
                items: crate::placed::runs(&batch.items),
                batch: Some(batch.hash),
            },
        ));
    }

    /// Holds a loop's source's copies as [`cap`] says, and answers their pulls held that it
    /// lets go.
    fn pace(&mut self, job: &str) {
        let Some(graph) = self.data.get(job).and_then(|d| d.graph.as_ref()) else {
            return;
        };
        let Some(shape) = Shape::of(graph) else {
            return;
        };
        let source = graph.parts[shape.source].name.clone();
        let Some(run) = self.runs.get_mut(job) else {
            return;
        };
        let cap = cap(&shape, graph, &run.rollouts);
        if let Some(queue) = run.queues.get_mut(&source) {
            queue.cap(cap);
        }
        if cap != Some(0) {
            self.answer_held(job, &source, Vec::new());
        }
    }

    /// Takes its word that it gave `member` every byte of the blob `hash` for `job`
    /// ([`Event::Gave`]): for a version of a loop's weight, written each time
    /// ([`Change::WeightsGiven`]), so that one given it twice is seen to be. Where versions are
    /// the same bytes it names the latest: a blob has one hash, and is given once for them all, so
    /// the earlier have no line of their own. Any other blob changes nothing.
    fn gave(&mut self, member: &str, job: &str, hash: &str) {
        let Some(graph) = self.data.get(job).and_then(|d| d.graph.as_ref()) else {
            return;
        };
        let Some((q, blob)) = Shape::of(graph).and_then(|s| s.versioned(graph)) else {
            return;
        };
        let part = graph.parts[q].name.clone();
        let Some(run) = self.runs.get(job) else {
            return;
        };
        let versions = &run.rollouts.versions;
        let Some(version) = (1..versions.len()).rev().find(|&v| versions[v] == hash) else {
            return;
        };
        self.note(vec![Change::WeightsGiven {
            job: job.into(),
            part,
            blob,
            version: version as u64,
            member: member.into(),
        }]);
    }

    /// Ends `job` as done once every result and every state is in: a job with state is done only
    /// with its states, which its members send after its last item. A service is never done.
    fn done_if_all_in(&mut self, job: &str) -> Result<(), MemberError> {
        let job = job.to_string();
        let Some(run) = self.runs.get(&job) else {
            return Ok(());
        };
        let wanted = run.wanted();
        // A service is never done: it runs until it is ended, and more may be asked of it.
        if run.have() < wanted || self.pool.is_service(&job) {
            return Ok(());
        }
        let steps = run
            .steps
            .iter()
            .map(|(part, (count, total))| {
                format!(
                    "`{part}` {count} steps, {:.3} ms each on average, settled or not",
                    1e3 * total / (*count).max(1) as f64
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        match self.take(Change::Done { job: job.clone() })? {
            Ok(_) => self.says_written(format_args!(
                "`{job}` is done, its {wanted} results in ({steps}): it ends, written"
            )),
            Err(e) => say(
                &self.name,
                format_args!("`{job}` is done, and the pool refused its end ({e})"),
            ),
        }
        if let Some(mut run) = self.runs.remove(&job) {
            run.ended_at = self.len();
            self.done.insert(job.clone(), run);
        }
        self.finished += 1;
        self.data.remove(&job);
        Ok(())
    }

    /// The answer to a request at the door, once what it changes is in the ledger; for a
    /// take-back, the device chosen, whose leave is in the ledger, and which its member is to
    /// be told to give back before the door is answered.
    /// `handed` is a submission's data as the door's thread read it; `None`, it is read here.
    fn door(
        &mut self,
        request: DoorRequest,
        handed: Option<Handed>,
    ) -> Result<Answering, MemberError> {
        let refused = |e: ChangeError| DoorAnswer::Refused {
            refusal: DoorRefusal::Pool {
                reason: e.to_string(),
            },
        };
        Ok(Answering::Now(match request {
            DoorRequest::Submit {
                graph,
                stamp,
                inputs,
                weights,
                service,
            } => {
                let job = graph.job.name.clone();
                let Handed { data, read } = handed.unwrap_or_else(|| {
                    hand_in_reading(
                        &graph,
                        &inputs,
                        &weights,
                        self.trust,
                        self.store.as_deref(),
                        service,
                    )
                });
                // What it read into the store is held at the level it gave, whatever the answer:
                // refused, its blobs stay in the store, and no ledger line names them.
                for (hash, keep) in &read {
                    raise(&mut self.levels, hash, *keep);
                }
                let data = match data {
                    Ok(data) => data,
                    Err(refusal) => return Ok(Answering::Now(DoorAnswer::Refused { refusal })),
                };
                // Checked here, on the loop, against what every submission before it gave.
                // Another submission's items may be in the store already, read in on its own
                // connection, their level not known until its turn here: taken as `owner`.
                let owned = |hash: &str| {
                    self.levels_lost.contains(hash)
                        || (!self.levels.contains_key(hash)
                            && self.store.as_ref().is_some_and(|s| s.path(hash).is_some()))
                };
                if let Some(refusal) = below_known(&self.levels, &owned, &graph, &data.inputs) {
                    return Ok(Answering::Now(DoorAnswer::Refused { refusal }));
                }
                let given: Vec<(String, Trust)> = levels_given(&graph, &data.inputs)
                    .map(|(hash, keep)| (hash.to_string(), keep))
                    .collect();
                let items = data.inputs.clone();
                match self.take(Change::Submit {
                    service,
                    graph,
                    stamp,
                    items,
                })? {
                    Ok(record) => {
                        // The results of a job of this name done before are not this one's, nor
                        // the versions of its weight.
                        self.done.remove(&job);
                        self.rollouts.versions.keep_jobs(|other| other != job);
                        let at = self.pool.ledger().entries.len() as u64 - 1;
                        self.submissions.insert(job.clone(), at);
                        for (hash, keep) in &given {
                            raise(&mut self.levels, hash, *keep);
                        }
                        if data != Data::default() || service {
                            say(
                                &self.name,
                                format_args!(
                                    "keeps the job `{job}`'s data: {} items, {} weights handed in",
                                    data.inputs.iter().map(|i| i.items.len()).sum::<usize>(),
                                    data.weights.len()
                                ),
                            );
                            self.data.insert(job.clone(), data);
                        }
                        DoorAnswer::Submitted {
                            record,
                            arrangement: self
                                .pool
                                .arrangement(&job)
                                .expect("the pool holds a job it took")
                                .clone(),
                        }
                    }
                    Err(e) => refused(e),
                }
            }
            DoorRequest::End { job } => match self.take(Change::End { job: job.clone() })? {
                Ok(record) => {
                    self.data.remove(&job);
                    DoorAnswer::Ended { record }
                }
                Err(ChangeError::NoJob { job }) => DoorAnswer::Refused {
                    refusal: DoorRefusal::NoJob { job },
                },
                Err(e) => refused(e),
            },
            DoorRequest::Status => DoorAnswer::Status {
                pool: self.pool.describe(),
                asks: Some(self.pool.asks(&self.name, self.idle_seconds, now())),
                progress: self.progress(),
                measured: self.pool.measured(),
            },
            DoorRequest::Result { job, directory } => match self.write_results(&job, &directory) {
                Ok(files) => DoorAnswer::Results { job, files },
                Err(refusal) => DoorAnswer::Refused { refusal },
            },
            DoorRequest::Ask {
                job,
                key,
                inputs,
                interactive,
            } => match self.ask(&job, &key, &inputs, interactive)? {
                Ok(answer) => answer,
                Err(refusal) => DoorAnswer::Refused { refusal },
            },
            DoorRequest::Answer {
                job,
                item,
                directory,
            } => match self.write_item(&job, item, &directory) {
                Ok(files) => DoorAnswer::Answered { job, item, files },
                Err(refusal) => DoorAnswer::Refused { refusal },
            },
            DoorRequest::TakeBack(TakeBack::Need {
                kind,
                deadline_seconds,
            }) => {
                let device = match self
                    .pool
                    .give_up(&self.name, &kind, deadline_seconds, now())
                {
                    Ok(chosen) => chosen.device,
                    Err(unmet) => {
                        return Ok(Answering::Now(DoorAnswer::Refused {
                            refusal: DoorRefusal::Unmet { slow: unmet.slow },
                        }));
                    }
                };
                match self.take(Change::GiveUp {
                    device: device.clone(),
                    kind,
                    deadline_seconds,
                    coordinator: self.name.clone(),
                })? {
                    Ok(record) => {
                        return Ok(Answering::GiveBack {
                            device,
                            deadline_seconds,
                            record,
                        });
                    }
                    Err(e) => refused(e),
                }
            }
            DoorRequest::TakeBack(TakeBack::Device { .. } | TakeBack::Member { .. }) => {
                DoorAnswer::Refused {
                    refusal: DoorRefusal::ByName,
                }
            }
        }))
    }
}

/// What a door's answer says, for the coordinator's own lines.
fn told(answer: &DoorAnswer) -> String {
    match answer {
        DoorAnswer::Submitted { arrangement, .. } => format!(
            "`{}` submitted, written, and {}",
            arrangement.job,
            if answer.placed() == Some(true) {
                "placed"
            } else {
                "waits"
            }
        ),
        DoorAnswer::Ended { record } => match &record.event {
            mag_by::Event::End { job } => format!("`{job}` ended, written"),
            other => format!("{other:?} written"),
        },
        DoorAnswer::Status { .. } => "status given".into(),
        DoorAnswer::Results { job, files } => {
            format!("the {} results of `{job}` written", files.len())
        }
        DoorAnswer::TakenBack {
            device,
            given_back: true,
            ..
        } => format!("{device} taken back, written, and given back"),
        DoorAnswer::TakenBack { device, .. } => format!(
            "{device} taken back and written; its member did not say it gave it back before the \
             deadline, and it is the host's now"
        ),
        DoorAnswer::Asked {
            job,
            first,
            count,
            again: false,
        } => format!("{count} items asked of `{job}` from {first}, written"),
        DoorAnswer::Asked { job, first, .. } => {
            format!("an ask of `{job}` from {first} asked again: nothing written")
        }
        DoorAnswer::Answered { job, item, files } => {
            format!(
                "the {} results of item {item} of `{job}` written",
                files.len()
            )
        }
        DoorAnswer::Refused { refusal } => format!("refused: {refusal}"),
    }
}

fn describe(change: &Change) -> String {
    match change {
        Change::Join { offer, .. } => format!("the join of {}", offer.device),
        Change::Leave { device } => format!("the leave of {device}"),
        Change::GiveUp { device, .. } => format!("{device} given up for a need"),
        Change::Report { member } => format!("the report of `{}`", member.name),
        Change::Tick => "the run on the timer".to_string(),
        Change::Submit { graph, .. } => format!("the job `{}`", graph.job.name),
        Change::End { job } => format!("the end of `{job}`"),
        Change::Ended { member, serial } => {
            format!("the end of `{member}`'s lease on the certificate {serial}")
        }
        Change::Step {
            job, part, item, ..
        } => format!("a step of `{part}` on item {item} of `{job}`"),
        Change::Result {
            job, part, item, ..
        } => format!("the result of `{part}` for item {item} of `{job}`"),
        Change::State { job, part, .. } => format!("the state of `{part}` of `{job}`"),
        Change::Weights {
            job,
            part,
            blob,
            version,
            ..
        } => format!("version {version} of blob {blob} of `{part}` of `{job}`"),
        Change::WeightsGiven {
            job,
            part,
            blob,
            version,
            member,
        } => format!("version {version} of blob {blob} of `{part}` of `{job}` given to `{member}`"),
        Change::Stale {
            job, part, item, ..
        } => format!("the result of `{part}` for item {item} of `{job}`, too old to be taken"),
        Change::Done { job } => format!("`{job}` done"),
        Change::Ask { job, key, .. } => format!("the ask `{key}` of `{job}`"),
        Change::Failed { job, failure } => format!("`{job}` failed: {failure}"),
        Change::Dropped { member, blobs, .. } => {
            format!("`{member}`'s {} blobs above its trust", blobs.len())
        }
        Change::Differs { member, .. } => {
            format!("what `{member}` runs, against the ledger")
        }
        Change::Fetched { device, blobs } => {
            format!(
                "{} blobs fetched ahead of a move onto {device}",
                blobs.len()
            )
        }
    }
}

/// The certificates leases ended on in `ledger`, each with its member, the serial in hexadecimal.
fn ended_of(ledger: &Ledger) -> BTreeSet<(String, String)> {
    ledger
        .entries
        .iter()
        .filter_map(|e| match &e.change {
            Change::Ended { member, serial } => Some((member.clone(), serial.clone())),
            _ => None,
        })
        .collect()
}

/// When the grace of `member` ends, counted from now: see [`grace`]. A member the pool was not
/// told of, which only a device's offer names, is given the least.
fn grace_of(pool: &Description, member: &str) -> Option<Instant> {
    let give_back = pool
        .members
        .iter()
        .find(|m| m.name == member)
        .map_or(0.0, |m| m.give_back_seconds);
    grace(give_back).and_then(|g| Instant::now().checked_add(g))
}

/// How long until `by`, for the coordinator's lines.
fn within(by: Option<Instant>) -> String {
    match by {
        Some(by) => format!(
            "its grace of {:.1} s",
            by.saturating_duration_since(Instant::now()).as_secs_f64()
        ),
        None => "ever, its grace too long to count".into(),
    }
}

fn leaves(devices: &[DeviceId]) -> Vec<Change> {
    devices
        .iter()
        .map(|device| Change::Leave {
            device: device.clone(),
        })
        .collect()
}

/// Runs the coordinator on `link`, the coordinator's member being `me`, with `offers`, until its
/// notice, making the parts placed on its own devices from `units`. The ledger is begun before
/// anything else, and a ledger that cannot be begun is an error, as a start file that cannot be
/// read is.
pub(crate) fn run(
    start: &mag_by::Start,
    me: Member,
    offers: Vec<Offer>,
    link: TlsLink,
    notice: Notice,
    give_back: Duration,
    units: Arc<Registry>,
) -> Result<Ended, MemberError> {
    let name = me.name.clone();
    let mut mine: Vec<DeviceId> = offers.iter().map(|o| o.device.clone()).collect();
    // The door first: a coordinator refused its door begins no ledger.
    #[cfg(unix)]
    let door = crate::door::Door::open(&start.door).map_err(|error| MemberError::Door {
        path: start.door.clone(),
        error,
    })?;
    let TakenUp {
        pool,
        file: ledger,
        begun,
        dropped,
    } = take_up(&start.ledger, me.clone(), offers.clone(), now())?;
    if let Some(line) = dropped {
        say(
            &name,
            format_args!(
                "the ledger {}'s last line, line {line}, was cut short and so never \
                 acknowledged: dropped",
                start.ledger
            ),
        );
    }
    let path = &start.ledger;
    match &begun {
        Begun::New => say(
            &name,
            format_args!(
                "coordinates: the ledger is {path}, begun with {} devices of its own",
                mine.len()
            ),
        ),
        Begun::Replayed { entries, rewritten } => say(
            &name,
            format_args!(
                "coordinates: takes up the ledger {path}, which this version wrote: its {entries} \
                 entries replayed, each record as logged, and appended to{}",
                match rewritten {
                    Some((version, moved)) => format!(
                        ", once written again whole in version {} (its lines of version \
                         {version} copied to {moved})",
                        mag_by::LEDGER_VERSION
                    ),
                    None => String::new(),
                }
            ),
        ),
        Begun::Followed {
            written_by,
            moved,
            jobs,
            refused,
        } => {
            say(
                &name,
                format_args!(
                    "coordinates: the ledger {path} was written by {}, and this is mag-mortar {}: \
                     read for its facts, kept as {moved}, and a new ledger begun in its place \
                     that follows it, with {jobs} jobs it held submitted again",
                    match written_by {
                        Some(v) => format!("mag-mortar {v}"),
                        None => "a version that does not say".into(),
                    },
                    mag_mortar::VERSION
                ),
            );
            for (job, why) in refused {
                say(
                    &name,
                    format_args!("refuses the job `{job}` the old ledger held: {why}"),
                );
            }
        }
    }
    let store = match &start.state_directory {
        Some(dir) => {
            let blobs = Path::new(dir).join("blobs");
            let store = Store::open(&blobs).map_err(|error| MemberError::Store {
                path: blobs.display().to_string(),
                error,
            })?;
            say(&name, format_args!("keeps blobs in {}", blobs.display()));
            Some(Arc::new(store))
        }
        None => None,
    };
    let mut keeper = Keeper {
        name: name.clone(),
        pool,
        handed: ledger.written,
        synced: ledger.written,
        decided: ledger.written,
        ledger: Writing::Here(ledger),
        idle_seconds: start.idle_seconds,
        trust: me.trust,
        store,
        data: BTreeMap::new(),
        runs: BTreeMap::new(),
        done: BTreeMap::new(),
        finished: 0,
        moved: 0,
        submissions: BTreeMap::new(),
        levels: BTreeMap::new(),
        levels_lost: BTreeSet::new(),
        answers: Vec::new(),
        written: Vec::new(),
        said: Vec::new(),
        rollouts: Rollouts::default(),
    };
    // The data of each job it holds, and what has run of it, as the ledger it took up recorded
    // them.
    keeper.data = data_of(keeper.pool.ledger());
    (keeper.runs, keeper.done) = runs_of(keeper.pool.ledger());
    keeper.submissions = submissions_of(keeper.pool.ledger());
    let lost;
    (keeper.levels, lost) = levels_followed(keeper.pool.ledger(), &name);
    // A blob in its store that no ledger gives a level: read in for a submission refused, or
    // named by a ledger that could not be read. Held at the highest level.
    if let Some(store) = &keeper.store {
        let hashes = store.hashes().map_err(|error| MemberError::Store {
            path: Path::new(start.state_directory.as_deref().unwrap_or_default())
                .join("blobs")
                .display()
                .to_string(),
            error,
        })?;
        if lost {
            keeper.levels_lost = hashes.iter().cloned().collect();
        }
        let unknown: Vec<String> = hashes
            .into_iter()
            .filter(|h| !keeper.levels.contains_key(h))
            .collect();
        if !unknown.is_empty() {
            say(
                &name,
                format_args!(
                    "holds {} blobs in its store at `owner`: no ledger it reads gives their level",
                    unknown.len()
                ),
            );
        }
        for hash in unknown {
            keeper.levels.insert(hash, Trust::Owner);
        }
    }
    keeper.runs.retain(|job, _| keeper.data.contains_key(job));
    for (job, run) in &keeper.runs {
        if !run.results.is_empty() {
            say(
                &name,
                format_args!(
                    "knows {} results of `{job}` from the ledger: their items run no more",
                    run.results.len()
                ),
            );
        }
    }
    if !keeper.data.is_empty() {
        say(
            &name,
            format_args!(
                "knows the data of {} jobs from the ledger: {}",
                keeper.data.len(),
                keeper
                    .data
                    .keys()
                    .map(|j| format!("`{j}`"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        );
    }
    // A job with state ends as failed: what its pairs hold on their members, and which items
    // they applied, is not what the ledger says of it once the coordinator begins again, its
    // results not yet synced lost, an item in flight perhaps applied, and none is known to be
    // run on rightly. So a coordinator's restart ends every job with state (M-6.4).
    keeper.end_with_state(&name)?;
    // Its own devices join again, as a member's do: nothing is written for a device the pool holds
    // as offered. Its runners are all new: a job with a part on its own devices begins its runners
    // again, on every member, as one whose member's program was started again does.
    let placed = keeper.placed_runs(&name);
    let own = join_changes(&keeper.pool.describe(), &me, &offers);
    if !own.is_empty() {
        say(
            &name,
            format_args!(
                "its own devices differ from the ledger's: {} changes",
                own.len()
            ),
        );
    }
    keeper.record(own)?;
    keeper.compare(&name, &placed, &[])?;
    // Every other member the pool holds a device of is awaited for its grace.
    let mut away: BTreeMap<String, Option<Instant>> = BTreeMap::new();
    let described = keeper.pool.describe();
    for m in described.offers.iter().map(|o| &o.device.member) {
        if *m != name && !away.contains_key(m) {
            let by = grace_of(&described, m);
            say(
                &name,
                format_args!(
                    "awaits `{m}`, whose devices the ledger holds, for {}",
                    within(by)
                ),
            );
            away.insert(m.clone(), by);
        }
    }

    let (events_tx, events) = mpsc::channel();
    // From here the ledger's lines are written on a thread of their own, and what is said waits
    // for them there, not here: the coordinator goes on taking changes, and answers what rests on
    // nothing unsynced, while a sync is slow.
    keeper.write_away(
        events_tx.clone(),
        std::env::var_os(HOLD_SYNC).map(std::path::PathBuf::from),
    );
    // The door's requests, apart: taken before the events waiting, so that the door is answered
    // within an event, however many steps and results wait before it.
    let (doors_tx, doors) = mpsc::channel::<Event>();
    {
        let events = events_tx.clone();
        give_back_by(notice, give_back, name.clone(), move || {
            let _ = events.send(Event::Notice);
        });
    }
    let unwritten = Arc::new(Unwritten::default());
    #[cfg(unix)]
    {
        let events = events_tx.clone();
        let doors = doors_tx.clone();
        let (trust, store) = (keeper.trust, keeper.store.clone());
        let written = unwritten.clone();
        crate::door::serve(
            &door,
            name.clone(),
            move || written.written(),
            move |request| {
                let handed = match &request {
                    DoorRequest::Submit {
                        graph,
                        inputs,
                        weights,
                        service,
                        ..
                    } => Some(Box::new(hand_in_reading(
                        graph,
                        inputs,
                        weights,
                        trust,
                        store.as_deref(),
                        *service,
                    ))),
                    _ => None,
                };
                let (reply, answer) = mpsc::channel();
                doors
                    .send(Event::Door {
                        request,
                        handed,
                        reply,
                    })
                    .ok()?;
                events.send(Event::Knock).ok()?;
                answer.recv().ok()
            },
        )
        .map_err(|error| MemberError::Door {
            path: start.door.clone(),
            error: crate::door::DoorError::Io(error),
        })?;
        say(&name, format_args!("serves the door at {}", start.door));
    }
    // The coordinator's own member, as it is announced to the others.
    let me_announced = Announced {
        member: name.clone(),
        address: link.local_addr().map(|a| a.to_string()),
        serial: link.credentials().identity().serial_hex(),
        trust: me.trust,
    };
    let own = Arc::new(Mutex::new(Placed::default()));
    let link = Arc::new(link);
    // A result goes to this thread; what an edge carries to a part on its own devices, to the
    // part.
    let mailboxes = crate::work::Mailboxes::default();
    let deliver: Deliver = {
        let (events, mailboxes, own) = (events_tx.clone(), mailboxes.clone(), own.clone());
        Arc::new(move |arrived: Arrived| {
            let to_coordinator = arrived.tensor.to.is_none()
                || (own.lock().unwrap_or_else(|e| e.into_inner()))
                    .to_coordinator(&arrived.job, &arrived.tensor);
            if to_coordinator {
                // Counted once the ledger line that counts it is synced, not at once: its sender
                // holds it until then, and sends it again to a coordinator started again after a
                // kill that lost the line.
                let written = Arc::new(Written::default());
                let _ = events.send(Event::Result(arrived, written.clone()));
                crate::work::Count::Written(written)
            } else {
                crate::work::post(&mailboxes, &own, arrived)
            }
        })
    };
    // The parts placed on its own devices, run as any member runs them, if it keeps blobs.
    let mut runners = keeper.store.clone().map(|store| {
        let events = events_tx.clone();
        Runners::new(Context {
            name: name.clone(),
            coordinator: name.clone(),
            link: link.clone(),
            peers: start.peers.clone(),
            store,
            registry: units,
            placed: own.clone(),
            mailboxes,
            deliver: deliver.clone(),
            tell: Arc::new(move |word| {
                let _ = events.send(Event::Stepped(word));
            }),
            // Its copies read the job's items where they are: nothing is fetched for them.
            wants: None,
            // It is the coordinator: it is never cut off from it.
            heard: None,
            versions: keeper.rollouts.versions.clone(),
        })
    });
    // How long it hears nothing from each member before it ends its channel: half the member's
    // grace, as its start file holds it, so that the grace counts from a silence too.
    let silences: BTreeMap<String, Duration> = start
        .pool
        .members
        .iter()
        .map(|m| {
            let grace = grace(m.give_back_seconds).unwrap_or(LEAST_GRACE);
            (m.name.clone(), crate::alive::silence(grace))
        })
        .collect();
    let gave: crate::placed::Gave = {
        let events = events_tx.clone();
        Arc::new(move |member: &str, job: &str, hash: &str| {
            let _ = events.send(Event::Gave {
                member: member.into(),
                job: job.into(),
                hash: hash.into(),
            });
        })
    };
    take(
        link,
        name.clone(),
        events_tx,
        own.clone(),
        keeper.store.clone(),
        (deliver, gave),
        silences,
    );

    let mut members: BTreeMap<u64, Attached> = BTreeMap::new();
    let mut holding = Holding {
        unwritten,
        ..Holding::default()
    };
    let mut giving: Vec<Giving> = Vec::new();
    // The certificates members left on, each with its member: a join on one is refused. In the
    // ledger, so that one started again on it refuses them too.
    let mut ended = ended_of(keeper.pool.ledger());
    // Whether the last event was a step or a result that ended no job and moved none: then
    // nothing placed has changed, and no member is told anything new, so the pool is not worked
    // through again. A job's parts send a step and a result for every item, and the coordinator
    // keeps up with them, and answers the door between them, only so. One that ends a trial by
    // going back moves its job ([`Keeper::moved`]): its members are told at once.
    let mut quiet = false;
    let mut timer = Timer::new(&keeper.pool, now(), Instant::now());
    loop {
        // A tick, once the loop has not run for its seconds while a job waits: checked on every
        // pass, so that steps and results arriving without pause do not hold it off. Written and
        // synced, as a report is, before any member is told what it placed.
        timer.look(&keeper.pool, now(), Instant::now());
        if timer
            .due(&keeper.pool)
            .is_some_and(|due| due <= Instant::now())
        {
            let placed = |pool: &Pool| -> Vec<String> {
                (pool.describe().jobs.iter())
                    .filter(|held| !held.arrangement.places.contains(&Place::Waiting))
                    .map(|held| held.arrangement.job.clone())
                    .collect()
            };
            let before = placed(&keeper.pool);
            // The counts of copies each job holds on its devices: a raise changes them alone, as
            // does a count set back once late (`Removal::Late`).
            let counts = |pool: &Pool| -> Vec<Vec<mag_by::CopyCount>> {
                (pool.describe().jobs.iter())
                    .map(|held| held.arrangement.counts.clone())
                    .collect()
            };
            let counts_before = counts(&keeper.pool);
            if let Ok(record) = keeper.take(Change::Tick)?
                && record.chosen.is_some()
            {
                let now_placed: Vec<String> = placed(&keeper.pool)
                    .into_iter()
                    .filter(|job| !before.contains(job))
                    .collect();
                // Else what the run chose is a spread of a running job onto a device freed and not
                // yet weighed, which any run weighs, or a candidate that places no waiting job
                // whole.
                let spread = record
                    .chosen
                    .is_some_and(|c| record.candidates[c].moves.contains(&mag_by::Move::Spread));
                let counts_now = counts(&keeper.pool);
                let raised = counts_now.iter().zip(&counts_before).any(|(now, before)| {
                    now.iter().any(|c| {
                        let held = (before.iter())
                            .find(|b| b.part == c.part && b.device == c.device)
                            .map_or(1, |b| b.copies);
                        c.copies > held
                    })
                });
                let what = if !now_placed.is_empty() {
                    format!("`{}` placed", now_placed.join("`, `"))
                } else if raised {
                    "a count of a running job's copies on a device raised, on trial".to_string()
                } else if counts_now != counts_before {
                    "a count of a running job's copies on a device set back".to_string()
                } else if spread {
                    "a running job spread onto a device freed and not yet weighed".to_string()
                } else {
                    "a candidate chosen that places no waiting job whole".to_string()
                };
                say(&name, format_args!("ran the loop on its timer: {what}"));
            }
            timer.look(&keeper.pool, now(), Instant::now());
            quiet = false;
        }
        if !quiet {
            let need = keeper.answer_own_and_refresh()?;
            let ahead: Vec<FetchAhead> = keeper.pool.fetching_ahead().cloned().collect();
            tell(
                &mut members,
                &keeper.pool.describe(),
                &keeper.data,
                &keeper.works(),
                &me_announced,
                &mut holding,
                need,
                &ahead,
            );
            tell_versions(&mut members, &keeper);
        }
        // What waits on nothing unsynced goes now; a member that could not take a word is told
        // everything again on the next pass.
        let mut failed = release(
            &name,
            keeper.synced,
            &mut members,
            &mut holding,
            &own,
            runners.as_mut(),
            &mut giving,
        );
        quiet = false;
        // The next event, or the first deadline: of a device being given back, or of a member's
        // grace.
        let ticks = timer.due(&keeper.pool);
        let first = giving
            .iter()
            .filter_map(|g| g.by)
            .chain(away.values().flatten().copied())
            .chain(ticks)
            .min();
        // Lines noted and not synced are synced once no event waits: many results that arrive
        // together share one sync.
        let event = match doors.try_recv() {
            Ok(door) => Ok(door),
            Err(_) => events.try_recv(),
        };
        let event = match event {
            Ok(event) => Some(event),
            Err(mpsc::TryRecvError::Empty) => {
                keeper.sync()?;
                None
            }
            Err(mpsc::TryRecvError::Disconnected) => {
                unreachable!("the taking thread holds a sender")
            }
        };
        let event = match (event, first) {
            (Some(event), _) => event,
            (None, None) => events.recv().expect("the taking thread holds a sender"),
            (None, Some(by)) => {
                match events.recv_timeout(by.saturating_duration_since(Instant::now())) {
                    Ok(event) => event,
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        let now = Instant::now();
                        let (passed, waiting) = giving
                            .into_iter()
                            .partition(|g| g.by.is_some_and(|by| by <= now));
                        giving = waiting;
                        for g in passed {
                            g.answer(&mut holding, false);
                        }
                        let gone: Vec<String> = away
                            .iter()
                            .filter(|(_, by)| by.is_some_and(|by| by <= now))
                            .map(|(m, _)| m.clone())
                            .collect();
                        for m in gone {
                            away.remove(&m);
                            // Those it still holds: one may have been taken back by need meanwhile.
                            let devices = held_by(&keeper.pool, &m);
                            keeper.record(leaves(&devices))?;
                            say(
                                &name,
                                format_args!(
                                    "`{m}` did not join again within its grace: its {} devices \
                                 recorded as left",
                                    devices.len()
                                ),
                            );
                        }
                        continue;
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => {
                        unreachable!("the taking thread holds a sender")
                    }
                }
            }
        };
        let routine = matches!(
            &event,
            Event::Knock
                | Event::Synced(_)
                | Event::Stepped(_)
                | Event::Result(..)
                | Event::Gave { .. }
                | Event::Said {
                    word: Control::Stepped { .. } | Control::Pull { .. },
                    ..
                }
        );
        let (finished, moved) = (keeper.finished, keeper.moved);
        match event {
            // Its hearing thread keeps it: never said here.
            Event::Said {
                word: Control::Alive,
                ..
            } => {}
            Event::Notice => {
                say(&name, "has its notice: records its own devices' leave");
                if let Some(runners) = runners.as_mut() {
                    runners.stop_all();
                }
                // Its own parts stopped, the steps and results they and its members sent before
                // are taken first, so that none is lost from the ledger.
                while let Ok(event) = events.try_recv() {
                    match event {
                        Event::Result(arrived, written) => keeper.result(arrived, written)?,
                        Event::Stepped(word @ Control::Stepped { .. }) => {
                            keeper.stepped(&name, word)?
                        }
                        Event::Said {
                            id,
                            word: word @ Control::Stepped { .. },
                        } => {
                            if let Some(m) = members.get(&id).filter(|m| m.joined.is_some()) {
                                let who = m.peer.member.clone();
                                keeper.stepped(&who, word)?;
                            }
                        }
                        Event::Stepped(word @ Control::Failed { .. }) => {
                            keeper.failed(&name, word)?
                        }
                        Event::Said {
                            id,
                            word: word @ Control::Failed { .. },
                        } => {
                            if let Some(m) = members.get(&id).filter(|m| m.joined.is_some()) {
                                let who = m.peer.member.clone();
                                keeper.failed(&who, word)?;
                            }
                        }
                        Event::Said {
                            id,
                            word: Control::Dropped { blobs },
                        } => {
                            if let Some(m) = members.get(&id).filter(|m| m.joined.is_some()) {
                                let who = m.peer.member.clone();
                                keeper.dropped(&who, blobs)?;
                            }
                        }
                        Event::Synced(entries) => keeper.synced(entries),
                        Event::Unwritten(error) => {
                            return Err(MemberError::LedgerUnwritten {
                                path: keeper.path().into(),
                                error,
                            });
                        }
                        _ => {}
                    }
                }
                // Written and synced with the leave, or alone when it holds no device, before it
                // returns.
                keeper.record(leaves(&mine))?;
                let len = keeper.len();
                while keeper.synced < len {
                    match events.recv() {
                        Ok(Event::Synced(entries)) => keeper.synced(entries),
                        Ok(Event::Unwritten(error)) => {
                            return Err(MemberError::LedgerUnwritten {
                                path: keeper.path().into(),
                                error,
                            });
                        }
                        Ok(_) => {}
                        Err(_) => unreachable!("the taking thread holds a sender"),
                    }
                }
                // What the door was promised and is now on the disk, it is told: a submission
                // synced with the leave is there when the coordinator starts again.
                answer_doors(&name, keeper.synced, &mut holding);
                // Written to their connections, not only handed to the door's threads: the
                // program exits once this returns.
                if !holding.unwritten.all_written(ANSWERS_WRITTEN) {
                    say(
                        &name,
                        format_args!(
                            "returns with an answer of the door not written within {} s",
                            ANSWERS_WRITTEN.as_secs()
                        ),
                    );
                }
                return Ok(Ended::Coordinator);
            }
            Event::Opened { id, peer, sending } => {
                say(
                    &name,
                    format_args!(
                        "a control channel from `{}`, certificate {}",
                        peer.member,
                        peer.serial_hex()
                    ),
                );
                members.insert(
                    id,
                    Attached {
                        peer,
                        came_from: sending.peer_addr(),
                        reached: sending.local_addr(),
                        sending: Some(crate::alive::Speaking::new(sending)),
                        joined: None,
                        address: None,
                        told: None,
                        steps: 0,
                        recorded: 0,
                        steps_at: VecDeque::new(),
                        held: VecDeque::new(),
                        gone: false,
                        ahead: Vec::new(),
                        versions: BTreeMap::new(),
                    },
                );
            }
            Event::Said {
                id,
                word:
                    Control::Join {
                        member,
                        offers,
                        port,
                        runs,
                    },
            } => {
                let Some(m) = members.get(&id) else { continue };
                let who = m.peer.member.clone();
                let refused = if m.joined.is_some() {
                    Err(JoinRefused::Twice)
                } else if ended.contains(&(who.clone(), m.peer.serial_hex())) {
                    Err(JoinRefused::Ended {
                        member: who.clone(),
                        serial: m.peer.serial_hex(),
                    })
                } else {
                    check_join(&who, &member, &offers).and_then(|()| {
                        if who == name {
                            Err(JoinRefused::Coordinator(who.clone()))
                        } else if members.iter().any(|(other, o)| {
                            *other != id && o.joined.is_some() && o.peer.member == who
                        }) {
                            Err(JoinRefused::Held(who.clone()))
                        } else {
                            Ok(())
                        }
                    })
                };
                if let Err(why) = refused {
                    say(
                        &name,
                        format_args!(
                            "refuses the join on `{who}`'s channel: {why}; {}",
                            if why.lasting() {
                                "it is told so, and is to dial no more"
                            } else {
                                "it may dial again"
                            }
                        ),
                    );
                    if let Some(m) = members.get_mut(&id) {
                        // Refused for good: closed without `Joined`, which the member reads as
                        // its refusal. Refused for now: dropped unclosed, so the member finds the
                        // channel cut short, and dials again.
                        if let (Some(sending), true) = (m.sending.take(), why.lasting()) {
                            let _ = sending.close();
                        }
                        if m.joined.is_none() {
                            members.remove(&id);
                        }
                    }
                    continue;
                }
                let recorded = recorded_member(&start.pool.members, &member);
                let devices: Vec<DeviceId> = offers.iter().map(|o| o.device.clone()).collect();
                let back = away.remove(&who).is_some() || !held_by(&keeper.pool, &who).is_empty();
                // What the ledger places on it as it joins, which what it runs is weighed against.
                let placed = keeper.placed_runs(&who);
                let changes = join_changes(&keeper.pool.describe(), &recorded, &offers);
                let joins = changes
                    .iter()
                    .filter(|c| matches!(c, Change::Join { .. }))
                    .count();
                let left = changes
                    .iter()
                    .filter(|c| matches!(c, Change::Leave { .. }))
                    .count();
                let reported = changes.iter().any(|c| matches!(c, Change::Report { .. }));
                keeper.record(changes)?;
                keeper.compare(&who, &placed, &runs)?;
                if back {
                    keeper.says_written(format_args!(
                        "`{who}` joined again with {} devices, at trust {}: {} held already, \
                             {joins} joined, {left} left{}",
                        devices.len(),
                        recorded.trust,
                        devices.len() - joins,
                        if reported { ", its report written" } else { "" }
                    ));
                } else {
                    keeper.says_written(format_args!(
                        "`{who}` joined with {} devices, at trust {}{}",
                        devices.len(),
                        recorded.trust,
                        if reported { ": its report written" } else { "" }
                    ));
                }
                if let Some(m) = members.get_mut(&id) {
                    m.joined = Some(devices);
                    m.address = answers_at(m.came_from, port);
                    // Told it is in once its join is synced, and not before.
                    let need = keeper.len();
                    m.held.push_back((
                        need,
                        Held::Word(
                            Control::Joined {
                                give_back_seconds: recorded.give_back_seconds,
                            },
                            None,
                        ),
                    ));
                    // The blobs above its trust, which it may have fetched when that was higher:
                    // after each join, so that one that missed the word is told again.
                    let drops = keeper.drops(&who);
                    let named: usize = drops
                        .iter()
                        .map(|d| match d {
                            Control::Drop { blobs } => blobs.len(),
                            _ => 0,
                        })
                        .sum();
                    let count = drops.len();
                    for (i, word) in drops.into_iter().enumerate() {
                        let then = (i + 1 == count && named > 0).then(|| {
                            format!(
                                "tells `{who}` the {named} blobs kept above its trust, to hold \
                                 none of them"
                            )
                        });
                        m.held.push_back((need, Held::Word(word, then)));
                    }
                }
            }
            Event::Said {
                id,
                word: Control::Leave,
            } => {
                let Some(m) = members.get_mut(&id) else {
                    continue;
                };
                let who = m.peer.member.clone();
                let joined = m.joined.is_some();
                let devices = m.joined.take().unwrap_or_default();
                let mut changes = leaves(&devices);
                if joined {
                    let serial = m.peer.serial_hex();
                    ended.insert((who.clone(), serial.clone()));
                    changes.push(Change::Ended {
                        member: who.clone(),
                        serial,
                    });
                }
                // Synced first: the close is the acknowledgement, held until then.
                keeper.record(changes)?;
                // Leaving, it gives back every device, the one it was told to give back too.
                let (left, waiting) = giving.into_iter().partition(|g| g.id == id);
                giving = waiting;
                for g in left {
                    g.answer(&mut holding, true);
                }
                if let Some(m) = members.get_mut(&id) {
                    let need = keeper.len();
                    m.held.push_back((
                        need,
                        Held::Close {
                            closed: format!("`{who}` left, its {} devices recorded", devices.len()),
                            not: format!("`{who}` left, recorded, and was not told"),
                        },
                    ));
                }
            }
            Event::Door {
                request,
                handed,
                reply,
            } => {
                // Synced first: the answer, and the word to a member to give a device back, wait
                // for what `door` wrote, and for the end of each job the answer says ended.
                let (need, answering) = keeper.answer(request, handed.map(|h| *h))?;
                let (device, deadline_seconds, record) = match answering {
                    Answering::Now(answer) => {
                        holding.doors.push((need, reply, answer));
                        continue;
                    }
                    Answering::GiveBack {
                        device,
                        deadline_seconds,
                        record,
                    } => (device, deadline_seconds, record),
                };
                let holder = members
                    .iter_mut()
                    .find(|(_, m)| m.joined.as_ref().is_some_and(|d| d.contains(&device)));
                let mut g = Giving {
                    id: 0,
                    device: device.clone(),
                    seconds: deadline_seconds,
                    by: None,
                    told: false,
                    record,
                    need,
                    reply,
                };
                let Some((&id, m)) = holder else {
                    // Its own: its parts there stop at their step boundary, and it stops offering
                    // it, and does not record its leave again on its notice.
                    let own = mine.contains(&device);
                    if let Some(runners) = runners.as_mut().filter(|_| own) {
                        runners.stop_on(&device);
                    }
                    mine.retain(|d| d != &device);
                    if own {
                        say(&name, format_args!("gives its own {device} back"));
                    } else {
                        say(
                            &name,
                            format_args!("holds no channel to {device}'s member, to tell it"),
                        );
                    }
                    g.answer(&mut holding, own);
                    continue;
                };
                // Its leave is in the ledger: neither it nor this coordinator's notice records it
                // again.
                if let Some(joined) = m.joined.as_mut() {
                    joined.retain(|d| d != &device);
                }
                let word = Control::GiveBack {
                    device: device.clone(),
                    deadline_seconds,
                };
                if m.sending.is_some() {
                    // Told once its leave is synced; a word it cannot take leaves the door's
                    // answer to the deadline.
                    let then = format!(
                        "tells `{}` to give {device} back within {deadline_seconds} s",
                        m.peer.member
                    );
                    m.held.push_back((need, Held::Word(word, Some(then))));
                    g.id = id;
                    giving.push(g);
                } else {
                    say(
                        &name,
                        format_args!(
                            "could not tell `{}` to give {device} back (its channel is closed)",
                            m.peer.member
                        ),
                    );
                    g.answer(&mut holding, false);
                }
            }
            Event::Said {
                id,
                word: Control::GaveBack { device },
            } => {
                let who = members.get(&id).map(|m| m.peer.member.clone());
                match giving.iter().position(|g| g.id == id && g.device == device) {
                    Some(i) => {
                        say(
                            &name,
                            format_args!("`{}` gave {device} back", who.unwrap_or_default()),
                        );
                        giving.swap_remove(i).answer(&mut holding, true);
                    }
                    None => say(
                        &name,
                        format_args!(
                            "`{}` says it gave {device} back, which no take-back waits for",
                            who.unwrap_or_default()
                        ),
                    ),
                }
            }
            Event::Said {
                id,
                word: word @ Control::Stepped { .. },
            } => {
                // Only a member that has joined says what it ran.
                match members.get_mut(&id).filter(|m| m.joined.is_some()) {
                    Some(m) => {
                        let who = m.peer.member.clone();
                        m.steps += 1;
                        keeper.stepped(&who, word)?;
                        // Told as recorded once its line, and every line before it, is synced.
                        m.steps_at.push_back((keeper.len(), m.steps));
                    }
                    None => {
                        if let Control::Stepped { job, .. } = &word {
                            say(
                                &name,
                                format_args!(
                                    "a step of `{job}` said on a channel not joined: not taken"
                                ),
                            );
                        }
                    }
                }
            }
            Event::Stepped(word @ Control::Stepped { .. }) => keeper.stepped(&name, word)?,
            Event::Stepped(word @ Control::Failed { .. }) => keeper.failed(&name, word)?,
            // A pull by a copy on its own devices, answered to its runner directly.
            Event::Stepped(word @ Control::Pull { .. }) => keeper.pull(&name, None, word),
            Event::Stepped(_) => {}
            Event::Said {
                id,
                word: word @ Control::Pull { .. },
            } => match members.get(&id).filter(|m| m.joined.is_some()) {
                Some(m) => {
                    let who = m.peer.member.clone();
                    keeper.pull(&who, Some(id), word);
                }
                None => say(&name, "a pull said on a channel not joined: not taken"),
            },
            Event::Said {
                id,
                word: Control::Dropped { blobs },
            } => {
                if let Some(m) = members.get(&id).filter(|m| m.joined.is_some()) {
                    let who = m.peer.member.clone();
                    keeper.dropped(&who, blobs)?;
                }
            }
            Event::Said {
                id,
                word: Control::FetchedAhead { device, blobs },
            } => {
                if let Some(m) = members.get(&id).filter(|m| m.joined.is_some()) {
                    let who = m.peer.member.clone();
                    keeper.fetched(&who, device, blobs)?;
                }
            }
            Event::Said {
                id,
                word: Control::FetchRate { bytes_per_second },
            } => {
                // A member not joined states its rate at its join.
                if let Some(m) = members.get(&id).filter(|m| m.joined.is_some()) {
                    let who = m.peer.member.clone();
                    keeper.fetch_rate(&who, bytes_per_second)?;
                }
            }
            Event::Said {
                id,
                word: word @ Control::Failed { .. },
            } => match members.get(&id).filter(|m| m.joined.is_some()) {
                Some(m) => {
                    let who = m.peer.member.clone();
                    keeper.failed(&who, word)?;
                }
                None => say(
                    &name,
                    "a part's failure said on a channel not joined: not taken",
                ),
            },
            Event::Result(arrived, written) => keeper.result(arrived, written)?,
            Event::Gave { member, job, hash } => keeper.gave(&member, &job, &hash),
            // Its request is on the door's queue, taken at the next turn, if not already.
            Event::Knock => {}
            Event::Said {
                id,
                word:
                    word @ (Control::GiveBack { .. }
                    | Control::Joined { .. }
                    | Control::Placed { .. }
                    | Control::Drop { .. }
                    | Control::FetchAhead { .. }
                    | Control::Recorded { .. }
                    | Control::Given { .. }
                    | Control::Asked { .. }
                    | Control::Weights { .. }),
            } => {
                let who = members.get(&id).map(|m| m.peer.member.clone());
                say(
                    &name,
                    format_args!(
                        "`{}` says {word:?}, a coordinator's word: not taken",
                        who.unwrap_or_default()
                    ),
                );
            }
            Event::Synced(entries) => keeper.synced(entries),
            Event::Unwritten(error) => {
                return Err(MemberError::LedgerUnwritten {
                    path: keeper.path().into(),
                    error,
                });
            }
            Event::Ended { id, error } => {
                let Some(mut m) = members.remove(&id) else {
                    continue;
                };
                // Told to give a device back, or about to be: what would tell it goes with its
                // channel, and the door's answer is left to the deadline, which runs from now.
                giving
                    .iter_mut()
                    .filter(|g| g.id == id)
                    .for_each(Giving::told);
                // A member that left closes its own way at once, and waits for the coordinator's
                // close, held until its leave is synced: its sending half is kept for that.
                if m.held.iter().any(|(_, h)| matches!(h, Held::Close { .. })) {
                    m.gone = true;
                    members.insert(id, m);
                    continue;
                }
                if m.joined.is_none() {
                    continue;
                }
                let who = m.peer.member;
                let devices = held_by(&keeper.pool, &who);
                if devices.is_empty() {
                    say(
                        &name,
                        format_args!("`{who}` went without leaving ({error}), holding no device"),
                    );
                    continue;
                }
                // Not recorded as left yet: for its grace, it may join again and keep them.
                let by = grace_of(&keeper.pool.describe(), &who);
                say(
                    &name,
                    format_args!(
                        "`{who}` went without leaving ({error}): its {} devices are kept for it \
                         to join again, for {}",
                        devices.len(),
                        within(by)
                    ),
                );
                away.insert(who, by);
            }
        }
        // The members are told again what is placed on them if a batch's blob or a version is new,
        // and each running a loop's copy its weight's latest version: before the answers, which a
        // learner's batch is among.
        if std::mem::take(&mut keeper.rollouts.retell) {
            let ahead: Vec<FetchAhead> = keeper.pool.fetching_ahead().cloned().collect();
            tell(
                &mut members,
                &keeper.pool.describe(),
                &keeper.data,
                &keeper.works(),
                &me_announced,
                &mut holding,
                keeper.len(),
                &ahead,
            );
        }
        tell_versions(&mut members, &keeper);
        // The answers to the copies' pulls this event made, or a result it took.
        give(&mut members, &mut holding, &mut keeper);
        // A step or a result that moved a job is handed to be synced at once: its members are
        // told the arrangement once it is in the ledger, as after any other change that moves one.
        if keeper.moved != moved {
            keeper.sync()?;
        }
        failed |= release(
            &name,
            keeper.synced,
            &mut members,
            &mut holding,
            &own,
            runners.as_mut(),
            &mut giving,
        );
        quiet = routine && keeper.finished == finished && keeper.moved == moved && !failed;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mag_by::Backend;

    mod paced;

    /// A directory of its own under the system's temporary directory, removed after.
    struct Temp(std::path::PathBuf);

    impl Temp {
        fn new(name: &str) -> Temp {
            let dir =
                std::env::temp_dir().join(format!("mag-mar-hand-in-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Temp(dir)
        }

        /// A file of `bytes` in it, by its path.
        fn file(&self, name: &str, bytes: &[u8]) -> String {
            let path = self.0.join(name);
            std::fs::write(&path, bytes).unwrap();
            path.to_str().unwrap().into()
        }

        /// An item as the door takes one: a safetensors file of one `F32` tensor of `bytes`.
        fn item(&self, name: &str, bytes: &[u8]) -> String {
            let n = bytes.len() as u64 / 4;
            self.file(
                name,
                &crate::tensors::file("item", mag_by::Dtype::F32, &[n], bytes).unwrap(),
            )
        }

        fn store(&self) -> Store {
            Store::open(self.0.join("blobs")).unwrap()
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// `numbers`, of items of 8 bytes kept at `input`, into `split`, which holds `weight` if
    /// given, into `sum`, whose result is released to `release` if given.
    fn graph(input: Trust, weight: Option<(&[u8], u64, Trust)>, release: Option<Trust>) -> Graph {
        let weights: Vec<serde_json::Value> = weight
            .map(|(bytes, n, keep)| {
                serde_json::json!({
                    "hash": crate::store::hash_of(bytes), "bytes": n, "keep": keep.to_string()
                })
            })
            .into_iter()
            .collect();
        let part = |name: &str, weights: &[serde_json::Value]| {
            serde_json::json!({
                "name": name, "unit": { "name": name, "version": 1 }, "mark": "atomic",
                "step": "item", "memory_bytes": 1024, "weights": weights, "tolerance": "exact"
            })
        };
        let mut result = serde_json::json!({ "from": "sum", "dtype": "f32", "bytes": 4 });
        if let Some(to) = release {
            result["release"] = to.to_string().into();
        }
        let graph = serde_json::json!({
            "format": "mag-graph", "version": 2,
            "job": { "name": "tally", "priority": 1 },
            "inputs": [{ "name": "numbers", "bytes": 8, "keep": input.to_string() }],
            "parts": [part("split", &weights), part("sum", &[])],
            "chains": [],
            "edges": [
                { "from": "numbers", "to": "split", "dtype": "f32", "bytes": 8 },
                { "from": "split", "to": "sum", "dtype": "f32", "bytes": 8 },
                result
            ]
        });
        Graph::from_json(&graph.to_string()).unwrap()
    }

    fn items(input: &str, files: &[&str]) -> Items {
        Items {
            input: input.into(),
            files: files.iter().map(|f| f.to_string()).collect(),
        }
    }

    fn reason(refused: Result<Data, DoorRefusal>) -> String {
        match refused {
            Err(DoorRefusal::Data { reason }) => reason,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn the_data_of_each_live_job_is_read_back_from_the_ledger() {
        let g = graph(Trust::Site, Some((b"w", 1, Trust::Site)), None);
        let items = vec![InputItems {
            input: "numbers".into(),
            dtype: mag_by::Dtype::F32,
            shape: vec![2],
            items: vec!["sha256:b".into(), "sha256:a".into()],
        }];
        let entry = |change| mag_by::Entry {
            at: 0.0,
            change,
            record: Record {
                event: mag_by::Event::End { job: "x".into() },
                candidates: vec![],
                chosen: None,
                greedy: false,
                lowered: vec![],
                trials: vec![],
                kept_off: Default::default(),
                fetch_ahead: Vec::new(),
                lost: Vec::new(),
            },
        };
        let submit = |name: &str, items: Vec<InputItems>| {
            let mut graph = g.clone();
            graph.job.name = name.into();
            entry(Change::Submit {
                service: false,
                graph,
                stamp: Default::default(),
                items,
            })
        };
        let ledger = Ledger {
            entries: vec![
                submit("tally", items.clone()),
                submit("ended", items.clone()),
                submit("no-data", vec![]),
                entry(Change::End {
                    job: "ended".into(),
                }),
            ],
            ..Ledger::default()
        };
        let data = data_of(&ledger);
        assert_eq!(data.keys().collect::<Vec<_>>(), ["tally"]);
        let tally = &data["tally"];
        assert_eq!(tally.inputs, items);
        // `split` reads its weight and both items, in order of hash; `sum` reads nothing.
        let hashes: Vec<&str> = tally.reads[0].iter().map(|b| b.hash.as_str()).collect();
        let mut expected = vec![
            "sha256:a".to_string(),
            "sha256:b".to_string(),
            crate::store::hash_of(b"w"),
        ];
        expected.sort();
        assert_eq!(hashes, expected);
        assert!(tally.reads[1].is_empty());
    }

    #[test]
    fn a_submission_handing_in_nothing_is_taken_as_before_with_no_store() {
        let g = graph(Trust::Site, Some((b"w", 1, Trust::Site)), None);
        assert_eq!(
            hand_in(&g, &[], &[], Trust::Owner, None),
            Ok(Data::default())
        );
    }

    #[test]
    fn a_result_kept_above_the_coordinators_trust_is_refused_unless_released() {
        let g = graph(Trust::Owner, None, None);
        assert_eq!(
            hand_in(&g, &[], &[], Trust::Site, None),
            Err(DoorRefusal::AboveCoordinator {
                what: "the result of `sum`".into(),
                keep: Trust::Owner,
                coordinator: Trust::Site,
            })
        );
        let released = graph(Trust::Owner, None, Some(Trust::Site));
        assert_eq!(
            hand_in(&released, &[], &[], Trust::Site, None),
            Ok(Data::default())
        );
    }

    #[test]
    fn data_handed_in_is_kept_by_hash_in_order() {
        let temp = Temp::new("kept");
        let store = temp.store();
        let (a, b) = (temp.item("a", b"aaaaaaaa"), temp.item("b", b"bbbbbbbb"));
        let w = temp.file("w", b"weights");
        let g = graph(Trust::Site, Some((b"weights", 7, Trust::Site)), None);
        let data = hand_in(
            &g,
            &[items("numbers", &[&b, &a])],
            &[w],
            Trust::Site,
            Some(&store),
        )
        .unwrap();
        let hash = crate::store::hash_of;
        assert_eq!(
            data,
            Data {
                inputs: vec![InputItems {
                    input: "numbers".into(),
                    dtype: mag_by::Dtype::F32,
                    shape: vec![2],
                    items: vec![hash(b"bbbbbbbb"), hash(b"aaaaaaaa")],
                }],
                weights: vec![hash(b"weights")],
                // `split` reads its weight and the input's items, by hash; `sum` reads nothing
                // the coordinator holds.
                reads: vec![
                    {
                        let blob = |bytes: &[u8], n| Blob {
                            hash: hash(bytes),
                            bytes: n,
                            keep: Trust::Site,
                        };
                        let mut split = vec![
                            blob(b"weights", 7),
                            blob(b"aaaaaaaa", 8),
                            blob(b"bbbbbbbb", 8),
                        ];
                        split.sort_by(|a, b| a.hash.cmp(&b.hash));
                        split
                    },
                    vec![],
                ],
                graph: Some(g.clone()),
                asks: vec![],
            }
        );
        for h in [hash(b"aaaaaaaa"), hash(b"bbbbbbbb"), hash(b"weights")] {
            assert!(store.path(&h).is_some(), "{h}");
        }
        // The weight kept now: items alone are enough.
        let a = temp.item("a", b"aaaaaaaa");
        assert!(
            hand_in(
                &g,
                &[items("numbers", &[&a])],
                &[],
                Trust::Site,
                Some(&store)
            )
            .is_ok()
        );
    }

    #[test]
    fn data_that_does_not_hold_together_with_its_graph_is_refused_and_says_why() {
        let temp = Temp::new("refused");
        let store = temp.store();
        let a = temp.item("a", b"aaaaaaaa");
        let g = graph(Trust::Site, None, None);
        let at = |inputs: &[Items], weights: &[String]| {
            hand_in(&g, inputs, weights, Trust::Site, Some(&store))
        };
        assert_eq!(
            hand_in(&g, &[items("numbers", &[&a])], &[], Trust::Site, None),
            Err(DoorRefusal::NoStore)
        );
        assert_eq!(
            reason(at(&[items("numbers", &[&a]), items("pixels", &[&a])], &[])),
            "the graph has no input `pixels`"
        );
        assert_eq!(
            reason(at(&[items("numbers", &[&a]), items("numbers", &[&a])], &[])),
            "the input `numbers` is given twice"
        );
        assert_eq!(
            reason(at(&[items("numbers", &[])], &[])),
            "the input `numbers` has no items"
        );
        // Weights alone: the input still needs its items.
        let w = temp.file("w", b"w");
        let with_weight = graph(Trust::Site, Some((b"w", 1, Trust::Site)), None);
        assert_eq!(
            reason(hand_in(
                &with_weight,
                &[],
                std::slice::from_ref(&w),
                Trust::Site,
                Some(&store)
            )),
            "the input `numbers` has no items"
        );
        let short = temp.item("short", b"aaaa");
        assert_eq!(
            reason(at(&[items("numbers", &[&a, &short])], &[])),
            format!(
                "{short}, item 1 of the input `numbers`: its tensor has 4 bytes, and the input's \
                 items have 8"
            )
        );
        // Each item one tensor, of the dtype the input's edges carry, all of one shape.
        let wide = temp.file(
            "wide",
            &crate::tensors::file("item", mag_by::Dtype::F32, &[1, 2], b"bbbbbbbb").unwrap(),
        );
        assert_eq!(
            reason(at(&[items("numbers", &[&a, &wide])], &[])),
            format!(
                "{wide}, item 1 of the input `numbers`: its tensor's shape is [1, 2], and item \
                 0's is [2]: an input's items are of one shape"
            )
        );
        let ints = temp.file(
            "ints",
            &crate::tensors::file("item", mag_by::Dtype::I32, &[2], b"bbbbbbbb").unwrap(),
        );
        assert_eq!(
            reason(at(&[items("numbers", &[&ints])], &[])),
            format!(
                "{ints}, item 0 of the input `numbers`: its tensor is I32, and the input's edges \
                 carry F32"
            )
        );
        let raw = temp.file("raw", b"bbbbbbbb");
        assert!(reason(at(&[items("numbers", &[&raw])], &[])).contains("no safetensors file"));
        let missing = temp.0.join("missing");
        let missing = missing.to_str().unwrap();
        assert!(reason(at(&[items("numbers", &[missing])], &[])).starts_with(missing));
        assert_eq!(
            reason(at(&[items("numbers", &[&a])], std::slice::from_ref(&w))),
            format!(
                "{w}: its hash, {}, is no weight the graph names",
                crate::store::hash_of(b"w")
            )
        );
        assert!(
            reason(at(&[items("numbers", &[&a])], &[missing.to_string()])).starts_with(missing)
        );
        // A weight whose bytes are not as many as the graph says.
        let wrong = graph(Trust::Site, Some((b"w", 2, Trust::Site)), None);
        assert!(
            reason(hand_in(
                &wrong,
                &[items("numbers", &[&a])],
                &[w],
                Trust::Site,
                Some(&store)
            ))
            .contains("has 2 bytes, and 1 were read")
        );
    }

    #[test]
    fn a_blob_in_the_store_of_no_known_level_or_under_a_lost_ledger_is_taken_as_owner_at_the_door()
    {
        let temp = Temp::new("owned");
        let path = temp.0.join("ledger.jsonl");
        let store = Arc::new(temp.store());
        // Read in for another submission still reading: in the store, its level not known yet.
        let (_, weight, _) = store.put(&mut &b"aaaaaaaa"[..]).unwrap();
        let pool = Pool::new(vec![], vec![]);
        let ledger = LedgerFile::create(path.to_str().unwrap(), pool.ledger()).unwrap();
        let mut keeper = Keeper {
            name: "workstation".into(),
            pool,
            handed: ledger.written,
            synced: ledger.written,
            decided: ledger.written,
            ledger: Writing::Here(ledger),
            idle_seconds: 900.0,
            trust: Trust::Owner,
            store: Some(store),
            data: BTreeMap::new(),
            runs: BTreeMap::new(),
            done: BTreeMap::new(),
            finished: 0,
            moved: 0,
            submissions: BTreeMap::new(),
            levels: BTreeMap::new(),
            levels_lost: BTreeSet::new(),
            answers: Vec::new(),
            written: Vec::new(),
            said: Vec::new(),
            rollouts: Rollouts::default(),
        };
        let submit = |keeper: &mut Keeper| {
            let request = DoorRequest::Submit {
                graph: graph(Trust::Site, Some((b"aaaaaaaa", 8, Trust::Site)), None),
                stamp: Default::default(),
                inputs: vec![],
                weights: vec![],
                service: false,
            };
            match keeper.door(request, None).unwrap() {
                Answering::Now(DoorAnswer::Refused { refusal }) => Some(refusal),
                Answering::Now(_) => None,
                _ => panic!("answered later"),
            }
        };
        let below = Some(DoorRefusal::BelowKnown {
            hash: weight.clone(),
            known: Trust::Owner,
            asked: Trust::Site,
        });
        assert_eq!(submit(&mut keeper), below);
        // Known at `site`: taken, unless the levels a lost ledger gave are not known.
        keeper.levels.insert(weight.clone(), Trust::Site);
        keeper.levels_lost = BTreeSet::from([weight.clone()]);
        assert_eq!(submit(&mut keeper), below);
        // An item read in since, under a lost ledger: taken at the level it is given.
        let item = temp.item("new", b"cccccccc");
        let mut fresh = graph(Trust::Site, None, None);
        fresh.job.name = "fresh".into();
        let request = DoorRequest::Submit {
            graph: fresh,
            stamp: Default::default(),
            inputs: vec![items("numbers", &[&item])],
            weights: vec![],
            service: false,
        };
        assert!(matches!(
            keeper.door(request, None).unwrap(),
            Answering::Now(DoorAnswer::Submitted { .. })
        ));
        keeper.levels_lost.clear();
        assert_eq!(submit(&mut keeper), None);
    }

    #[test]
    fn an_input_no_edge_leaves_still_takes_items_of_one_dtype() {
        let temp = Temp::new("aux");
        let store = temp.store();
        let mut g = graph(Trust::Site, None, None);
        let mut aux = g.inputs[0].clone();
        aux.name = "aux".into();
        g.inputs.push(aux);
        let a = temp.item("a", b"aaaaaaaa");
        let floats = temp.item("floats", b"cccccccc");
        let ints = temp.file(
            "ints",
            &crate::tensors::file("item", mag_by::Dtype::I32, &[2], b"dddddddd").unwrap(),
        );
        let given = |aux: &[&str]| {
            hand_in(
                &g,
                &[items("numbers", &[&a, &a]), items("aux", aux)],
                &[],
                Trust::Site,
                Some(&store),
            )
        };
        let data = given(&[&floats, &floats]).unwrap();
        assert_eq!(data.inputs[1].dtype, mag_by::Dtype::F32);
        assert_eq!(
            given(&[&floats, &ints]),
            Err(DoorRefusal::Data {
                reason: format!(
                    "{ints}, item 1 of the input `aux`: its tensor is I32, and item 0's is F32: \
                     an input's items are of one dtype"
                )
            })
        );
    }

    #[test]
    fn a_blob_read_in_as_an_item_and_named_a_weight_is_held_at_the_higher_level() {
        let temp = Temp::new("item-weight");
        let store = temp.store();
        // The item's bytes are the weight's, which the graph keeps at `owner`.
        let g = graph(Trust::Site, Some((b"aaaaaaaa", 8, Trust::Owner)), None);
        let a = temp.item("a", b"aaaaaaaa");
        let handed = hand_in_reading(
            &g,
            &[items("numbers", &[&a])],
            &[],
            Trust::Owner,
            Some(&store),
            false,
        );
        assert_eq!(
            handed.read,
            [(crate::store::hash_of(b"aaaaaaaa"), Trust::Owner)]
        );
    }

    #[test]
    fn a_weight_neither_kept_nor_handed_in_is_refused() {
        let temp = Temp::new("not-held");
        let store = temp.store();
        let a = temp.item("a", b"aaaaaaaa");
        let g = graph(Trust::Site, Some((b"absent", 6, Trust::Site)), None);
        assert_eq!(
            hand_in(
                &g,
                &[items("numbers", &[&a])],
                &[],
                Trust::Site,
                Some(&store)
            ),
            Err(DoorRefusal::NotHeld {
                hash: crate::store::hash_of(b"absent")
            })
        );
    }

    #[test]
    fn a_weight_kept_already_is_held_to_the_graphs_keep_and_bytes() {
        let temp = Temp::new("kept-weight");
        let store = temp.store();
        let a = temp.item("a", b"aaaaaaaa");
        store.put(&mut &b"w"[..]).unwrap();
        let hand = |g: &Graph| {
            hand_in(
                g,
                &[items("numbers", &[&a])],
                &[],
                Trust::Site,
                Some(&store),
            )
        };
        // Kept already, and not handed in: still refused above the coordinator's trust.
        assert_eq!(
            hand(&graph(
                Trust::Site,
                Some((b"w", 1, Trust::Owner)),
                Some(Trust::Site)
            )),
            Err(DoorRefusal::AboveCoordinator {
                what: format!("the weight {}", crate::store::hash_of(b"w")),
                keep: Trust::Owner,
                coordinator: Trust::Site,
            })
        );
        // Kept already, and given another count of bytes by the graph.
        assert_eq!(
            reason(hand(&graph(
                Trust::Site,
                Some((b"w", 9, Trust::Site)),
                None
            ))),
            format!(
                "the weight {} has 1 bytes, and the graph gives it 9",
                crate::store::hash_of(b"w")
            )
        );
        assert!(hand(&graph(Trust::Site, Some((b"w", 1, Trust::Site)), None)).is_ok());
    }

    #[test]
    fn a_graph_with_no_input_handed_data_is_refused() {
        let temp = Temp::new("no-input");
        let store = temp.store();
        let w = temp.file("w", b"w");
        let mut g = graph(Trust::Site, Some((b"w", 1, Trust::Site)), None);
        g.inputs.clear();
        g.edges.retain(|e| e.from != "numbers");
        assert_eq!(
            reason(hand_in(&g, &[], &[w], Trust::Site, Some(&store))),
            "the graph has no input, so no item to run: a job handed data in reads its items \
             from its inputs"
        );
    }

    #[test]
    fn a_blob_a_part_reads_twice_is_read_once_at_the_higher_keep() {
        // The weight, read first, is kept lower than the item with the same bytes.
        let g = graph(Trust::Owner, Some((b"aaaaaaaa", 8, Trust::Site)), None);
        let hash = crate::store::hash_of(b"aaaaaaaa");
        let reads = reads_of(
            &g,
            &[InputItems {
                input: "numbers".into(),
                dtype: mag_by::Dtype::F32,
                shape: vec![2],
                items: vec![hash.clone()],
            }],
        );
        assert_eq!(
            reads[0],
            [Blob {
                hash,
                bytes: 8,
                keep: Trust::Owner
            }]
        );
    }

    #[test]
    fn a_part_name_that_is_not_one_plain_file_name_is_not_written() {
        for plain in ["sum", "head.1", "..x", "a b"] {
            assert!(plain_name(plain), "{plain}");
        }
        for not in ["", ".", "..", "a/b", "/tmp/x", "a\\b", "c:x", "a\0b"] {
            assert!(!plain_name(not), "{not:?}");
        }
    }

    #[test]
    fn the_items_pending_asked_interactively_are_found_in_order() {
        let data = Data {
            asks: vec![(0, 10, false), (10, 2, true), (12, 5, false), (17, 3, true)],
            ..Data::default()
        };
        let pending: Vec<u64> = (5..20).filter(|i| *i != 11 && *i != 18).collect();
        assert_eq!(interactive_pending(&data, &pending), [10, 17, 19]);
        assert!(interactive_pending(&data, &[0, 1, 12]).is_empty());
        assert!(interactive_pending(&Data::default(), &pending).is_empty());
    }

    #[test]
    fn an_item_is_answered_once_its_results_are_written_and_refused_with_why_until_then() {
        let temp = Temp::new("answer");
        let path = temp.0.join("ledger.jsonl");
        let path = path.to_str().unwrap();
        let pool = Pool::new(vec![], vec![]);
        let ledger = LedgerFile::create(path, pool.ledger()).unwrap();
        let store = temp.store();
        let (_, hash, _) = store.put_unsynced(&mut &2.0f32.to_le_bytes()[..]).unwrap();
        let mut keeper = Keeper {
            name: "workstation".into(),
            pool,
            handed: ledger.written,
            synced: 5,
            decided: ledger.written,
            ledger: Writing::Here(ledger),
            idle_seconds: 900.0,
            trust: Trust::Site,
            store: Some(Arc::new(store)),
            data: BTreeMap::new(),
            runs: BTreeMap::new(),
            done: BTreeMap::new(),
            finished: 0,
            moved: 0,
            submissions: BTreeMap::new(),
            levels: BTreeMap::new(),
            levels_lost: BTreeSet::new(),
            answers: Vec::new(),
            written: Vec::new(),
            said: Vec::new(),
            rollouts: Rollouts::default(),
        };
        // Three items of one part with a result: item 0's written, item 1's taken and not yet
        // synced (its line the sixth, the ledger synced through five), item 2's not in.
        let kept = |at| Kept {
            hash: hash.clone(),
            dtype: Dtype::F32,
            shape: vec![],
            at,
        };
        keeper.runs.insert(
            "serve".into(),
            Run {
                of: 3,
                parts: 1,
                results: BTreeMap::from([
                    (("sum".into(), 0), kept(4)),
                    (("sum".into(), 1), kept(6)),
                ]),
                ..Run::default()
            },
        );
        let out = temp.0.join("out");
        let out = out.to_str().unwrap();
        let files = keeper.write_item("serve", 0, out).unwrap();
        assert_eq!((files.len(), files[0].item), (1, 0));
        for item in [1, 2] {
            assert_eq!(
                keeper.write_item("serve", item, out).unwrap_err(),
                DoorRefusal::NotAnswered {
                    job: "serve".into(),
                    item,
                    results: 0,
                    of: 1,
                }
            );
        }
        assert_eq!(
            keeper.write_item("serve", 3, out).unwrap_err(),
            DoorRefusal::NoItem {
                job: "serve".into(),
                item: 3,
                items: 3,
            }
        );
        assert_eq!(
            keeper.write_item("other", 0, out).unwrap_err(),
            DoorRefusal::NoJob {
                job: "other".into()
            }
        );
        // Failed: an item whose results never come is refused as the job is, and one whose
        // results are written is still answered.
        let failure = Failure {
            part: "sum".into(),
            item: Some(2),
            member: "laptop".into(),
            reason: "the unit refused the step".into(),
        };
        let mut run = keeper.runs.remove("serve").unwrap();
        run.failed = Some(failure.clone());
        run.ended_at = 6;
        keeper.done.insert("serve".into(), run);
        // Not until the failure's line is synced: a crash before it would run the job again.
        assert_eq!(
            keeper.write_item("serve", 2, out).unwrap_err(),
            DoorRefusal::NotAnswered {
                job: "serve".into(),
                item: 2,
                results: 0,
                of: 1,
            }
        );
        keeper.synced = 6;
        assert_eq!(
            keeper.write_item("serve", 2, out).unwrap_err(),
            DoorRefusal::Failed {
                job: "serve".into(),
                failure,
            }
        );
        let again = temp.0.join("again");
        assert_eq!(
            keeper
                .write_item("serve", 0, again.to_str().unwrap())
                .unwrap()
                .len(),
            1
        );
    }

    #[test]
    fn a_pull_waits_for_what_was_decided_and_not_for_a_step_noted_or_nothing_recorded() {
        let temp = Temp::new("decided");
        let path = temp.0.join("ledger.jsonl");
        let path = path.to_str().unwrap();
        let pool = Pool::new(vec![], vec![]);
        let ledger = LedgerFile::create(path, pool.ledger()).unwrap();
        let mut keeper = Keeper {
            name: "workstation".into(),
            pool,
            handed: ledger.written,
            synced: ledger.written,
            decided: ledger.written,
            ledger: Writing::Here(ledger),
            idle_seconds: 900.0,
            trust: Trust::Site,
            store: Some(Arc::new(temp.store())),
            data: BTreeMap::new(),
            runs: BTreeMap::new(),
            done: BTreeMap::new(),
            finished: 0,
            moved: 0,
            submissions: BTreeMap::new(),
            levels: BTreeMap::new(),
            levels_lost: BTreeSet::new(),
            answers: Vec::new(),
            written: Vec::new(),
            said: Vec::new(),
            rollouts: Rollouts::default(),
        };
        let submit = Change::Submit {
            service: false,
            graph: graph(Trust::Site, None, None),
            stamp: Default::default(),
            items: vec![],
        };
        assert!(keeper.take(submit).unwrap().is_ok());
        let decided = keeper.len();
        assert_eq!(keeper.decided, decided);
        // A step noted moves nothing; a join again that changes nothing records nothing.
        keeper.note(vec![Change::Step {
            job: "tally".into(),
            part: "split".into(),
            item: 0,
            device: DeviceId {
                member: "laptop".into(),
                index: 0,
            },
            arrangement: 0,
            seconds: 0.5,
            settled: true,
            copy: 0,
            sent: 0,
            version: 0,
            seed: None,
            took: vec![],
        }]);
        keeper.record(vec![]).unwrap();
        assert_eq!(keeper.len(), decided + 1);
        assert_eq!(keeper.decided, decided);
    }

    #[test]
    fn steps_noted_are_written_when_nothing_else_is_recorded() {
        let temp = Temp::new("noted");
        let path = temp.0.join("ledger.jsonl");
        let path = path.to_str().unwrap();
        let pool = Pool::new(vec![], vec![]);
        let ledger = LedgerFile::create(path, pool.ledger()).unwrap();
        let mut keeper = Keeper {
            name: "workstation".into(),
            pool,
            handed: ledger.written,
            synced: ledger.written,
            decided: ledger.written,
            ledger: Writing::Here(ledger),
            idle_seconds: 900.0,
            trust: Trust::Site,
            store: Some(Arc::new(temp.store())),
            data: BTreeMap::new(),
            runs: BTreeMap::new(),
            done: BTreeMap::new(),
            finished: 0,
            moved: 0,
            submissions: BTreeMap::new(),
            levels: BTreeMap::new(),
            levels_lost: BTreeSet::new(),
            answers: Vec::new(),
            written: Vec::new(),
            said: Vec::new(),
            rollouts: Rollouts::default(),
        };
        let submit = Change::Submit {
            service: false,
            graph: graph(Trust::Site, None, None),
            stamp: Default::default(),
            items: vec![],
        };
        assert!(keeper.take(submit).unwrap().is_ok());
        keeper.note(vec![Change::Step {
            job: "tally".into(),
            part: "split".into(),
            item: 0,
            device: DeviceId {
                member: "laptop".into(),
                index: 0,
            },
            arrangement: 0,
            seconds: 0.5,
            settled: true,
            copy: 0,
            sent: 0,
            version: 0,
            seed: None,
            took: vec![],
        }]);
        let lines = || std::fs::read_to_string(path).unwrap().lines().count();
        assert_eq!(lines(), 2, "a step noted is not written by itself");
        // As on a notice, with no device of its own to leave: no change, and still written.
        keeper.record(vec![]).unwrap();
        assert_eq!(lines(), 3);
    }

    #[test]
    fn a_step_said_again_is_recorded_once_and_one_run_again_is_recorded_again() {
        let temp = Temp::new("said-again");
        let path = temp.0.join("ledger.jsonl");
        let path = path.to_str().unwrap();
        let pool = Pool::new(vec![], vec![]);
        let ledger = LedgerFile::create(path, pool.ledger()).unwrap();
        let mut keeper = Keeper {
            name: "workstation".into(),
            pool,
            handed: ledger.written,
            synced: ledger.written,
            decided: ledger.written,
            ledger: Writing::Here(ledger),
            idle_seconds: 900.0,
            trust: Trust::Site,
            store: Some(Arc::new(temp.store())),
            data: BTreeMap::new(),
            runs: BTreeMap::new(),
            done: BTreeMap::new(),
            finished: 0,
            moved: 0,
            submissions: BTreeMap::new(),
            levels: BTreeMap::new(),
            levels_lost: BTreeSet::new(),
            answers: Vec::new(),
            written: Vec::new(),
            said: Vec::new(),
            rollouts: Rollouts::default(),
        };
        let submit = Change::Submit {
            service: false,
            graph: graph(Trust::Site, None, None),
            stamp: Default::default(),
            items: vec![],
        };
        assert!(keeper.take(submit).unwrap().is_ok());
        keeper.runs.entry("tally".into()).or_default();
        let steps = |keeper: &Keeper| {
            keeper
                .pool
                .ledger()
                .entries
                .iter()
                .filter(|e| matches!(e.change, Change::Step { .. }))
                .count()
        };
        let step = |member: &str, index: u32, arrangement: u64, seconds: f64| Control::Stepped {
            job: "tally".into(),
            part: "split".into(),
            item: 0,
            device: DeviceId {
                member: member.into(),
                index,
            },
            arrangement,
            seconds,
            settled: true,
            copy: 0,
            sent: 0,
            version: 0,
        };
        // The same word twice, as a member says again a step it was not told is recorded.
        keeper.stepped("laptop", step("laptop", 0, 7, 0.5)).unwrap();
        keeper.stepped("laptop", step("laptop", 0, 7, 0.5)).unwrap();
        assert_eq!(steps(&keeper), 1);
        assert_eq!(keeper.runs["tally"].steps["split"], (1, 0.5));
        // The item run again, which took another time, on another member, on another device of
        // the same member, or under another arrangement in the same time: each recorded.
        keeper
            .stepped("laptop", step("laptop", 0, 7, 0.75))
            .unwrap();
        keeper.stepped("phone", step("phone", 0, 7, 0.5)).unwrap();
        keeper.stepped("laptop", step("laptop", 1, 7, 0.5)).unwrap();
        keeper.stepped("laptop", step("laptop", 0, 9, 0.5)).unwrap();
        assert_eq!(steps(&keeper), 5);
        // A step said of a device its member does not hold is not recorded.
        keeper.stepped("laptop", step("phone", 0, 7, 0.25)).unwrap();
        assert_eq!(steps(&keeper), 5);
        // The bytes a step sent to other members go into the ledger as the member said them.
        let mut word = step("laptop", 0, 7, 0.5);
        if let Control::Stepped { item, sent, .. } = &mut word {
            (*item, *sent) = (1, 602_112);
        }
        keeper.stepped("laptop", word).unwrap();
        assert_eq!(steps(&keeper), 6);
        assert!(matches!(
            keeper.pool.ledger().entries.last().unwrap().change,
            Change::Step {
                item: 1,
                sent: 602_112,
                ..
            }
        ));
        // Taken up from the ledger, a coordinator started again knows them all.
        keeper.record(vec![]).unwrap();
        let (runs, _) = runs_of(keeper.pool.ledger());
        assert_eq!(runs["tally"].recorded.len(), 6);
        // Seconds no step takes are held to what the pool measures by, in the ledger and in the
        // coordinator's own sums, so that none of them is without end; so is a member's rate.
        for (said, taken) in [(1e308, mag_mortar::MOST_SECONDS), (-1e308, 0.0)] {
            keeper.stepped("phone", step("phone", 0, 7, said)).unwrap();
            let last = &keeper.pool.ledger().entries.last().unwrap().change;
            assert!(matches!(last, Change::Step { seconds, .. } if *seconds == taken));
        }
        keeper
            .take(Change::Report {
                member: Member {
                    name: "phone".into(),
                    trust: Trust::Site,
                    give_back_seconds: 5.0,
                    units: None,
                    fetch_bytes_per_second: None,
                },
            })
            .unwrap()
            .unwrap();
        keeper.fetch_rate("phone", 1e-303).unwrap();
        let last = &keeper.pool.ledger().entries.last().unwrap().change;
        let least = Some(mag_mortar::LEAST_FETCH_BYTES_PER_SECOND);
        assert!(
            matches!(last, Change::Report { member } if member.fetch_bytes_per_second == least)
        );
    }

    #[test]
    fn a_member_is_told_the_blobs_above_its_trust_and_only_those_it_held_are_written() {
        let temp = Temp::new("dropped");
        let path = temp.0.join("ledger.jsonl");
        let member = |name: &str, trust| Member {
            name: name.into(),
            trust,
            give_back_seconds: 30.0,
            units: None,
            fetch_bytes_per_second: None,
        };
        let pool = Pool::new(
            vec![member("lab", Trust::Site), member("home", Trust::Owner)],
            vec![],
        );
        let ledger = LedgerFile::create(path.to_str().unwrap(), pool.ledger()).unwrap();
        let (owner, site) = (
            crate::store::hash_of(b"owner"),
            crate::store::hash_of(b"site"),
        );
        let mut keeper = Keeper {
            name: "workstation".into(),
            pool,
            handed: ledger.written,
            synced: ledger.written,
            decided: ledger.written,
            ledger: Writing::Here(ledger),
            idle_seconds: 900.0,
            trust: Trust::Owner,
            store: Some(Arc::new(temp.store())),
            data: BTreeMap::new(),
            runs: BTreeMap::new(),
            done: BTreeMap::new(),
            finished: 0,
            moved: 0,
            submissions: BTreeMap::new(),
            levels: BTreeMap::from([(owner.clone(), Trust::Owner), (site.clone(), Trust::Site)]),
            levels_lost: BTreeSet::new(),
            answers: Vec::new(),
            written: Vec::new(),
            said: Vec::new(),
            rollouts: Rollouts::default(),
        };
        assert_eq!(
            keeper.drops("lab"),
            [Control::Drop {
                blobs: vec![owner.clone()]
            }]
        );
        assert!(keeper.drops("home").is_empty() && keeper.drops("nobody").is_empty());
        let written = |keeper: &Keeper| keeper.pool.ledger().entries.len();
        // Naming only blobs it may hold, or none the coordinator knows: nothing is written.
        keeper
            .dropped("lab", vec![site.clone(), "sha256:unknown".into()])
            .unwrap();
        assert_eq!(written(&keeper), 0);
        keeper.dropped("lab", vec![owner.clone(), site]).unwrap();
        assert_eq!(
            keeper.pool.ledger().entries[0].change,
            Change::Dropped {
                member: "lab".into(),
                trust: Trust::Site,
                blobs: vec![owner],
            }
        );
    }

    /// A device of `member` that runs both parts of [`graph`]'s job.
    fn runs_tally(member: &str) -> Offer {
        let mut device = offer(member, 0);
        device.tolerances = vec![mag_by::Tolerance::Exact];
        device.dtypes = vec![Dtype::F32];
        device.costs = ["split", "sum"]
            .iter()
            .map(|u| mag_by::Cost {
                unit: mag_by::Unit {
                    name: (*u).into(),
                    version: 1,
                },
                seconds_per_step: 0.01,
                band: 0.05,
                estimate: false,
            })
            .collect();
        device
    }

    /// The timer's count: from the last change that ran the loop, a tick among them, never a
    /// step; due only while a job waits and the pool holds a member.
    #[test]
    fn a_word_held_goes_once_its_entries_are_synced_and_never_before_one_held_before_it() {
        // Placed after entry 5, then told recorded after entry 3: the second, its own entries
        // synced, waits behind the first.
        let mut held: VecDeque<(usize, &str)> = VecDeque::from([(5, "placed"), (3, "recorded")]);
        assert!(due(&mut held, 4).is_empty());
        assert_eq!(held.len(), 2);
        assert_eq!(due(&mut held, 5), ["placed", "recorded"]);
        assert!(held.is_empty());
        // What waits on nothing goes at once, in order.
        let mut held = VecDeque::from([(0, "a"), (2, "b"), (9, "c")]);
        assert_eq!(due(&mut held, 2), ["a", "b"]);
        assert_eq!(held, [(9, "c")]);
    }

    #[test]
    fn a_tick_is_due_its_seconds_after_the_loop_last_ran_while_a_job_waits() {
        let laptop = member("laptop", Trust::Site, 5.0);
        let mut pool = Pool::new(vec![laptop.clone()], vec![runs_tally("laptop")]);
        // The ledger's times, counted on an `Instant` from `base` at 0.0.
        let base = Instant::now();
        let at = |t: f64| base + Duration::from_secs_f64(t);
        let mut timer = Timer::new(&pool, 0.0, base);
        let submit = |graph: Graph| Change::Submit {
            service: false,
            graph,
            stamp: Default::default(),
            items: vec![],
        };
        // `tally` runs on the laptop's one device; no job waits, so no tick is due.
        pool.apply(submit(graph(Trust::Site, None, None)), 100.0)
            .unwrap();
        timer.look(&pool, 100.0, at(100.0));
        assert_eq!(timer.due(&pool), None);
        // `big` needs more memory than any device has: it waits, and a tick is due 10 s after
        // its submission ran the loop.
        let mut big = graph(Trust::Site, None, None);
        big.job.name = "big".into();
        big.parts[0].memory_bytes = 2 << 30;
        pool.apply(submit(big), 101.0).unwrap();
        timer.look(&pool, 101.0, at(101.0));
        assert_eq!(timer.due(&pool), Some(at(101.0 + TICK_SECONDS)));
        // A step runs no loop: the count stands.
        let step = Change::Step {
            job: "tally".into(),
            part: "split".into(),
            item: 0,
            device: offer("laptop", 0).device,
            arrangement: pool.arranged("tally").unwrap(),
            seconds: 0.5,
            settled: true,
            copy: 0,
            sent: 0,
            version: 0,
            seed: None,
            took: vec![],
        };
        pool.apply(step, 105.0).unwrap();
        timer.look(&pool, 105.0, at(105.0));
        assert_eq!(pool.ledger().entries.len(), 3);
        assert_eq!(timer.due(&pool), Some(at(101.0 + TICK_SECONDS)));
        // A report runs it: the count starts again.
        pool.apply(Change::Report { member: laptop }, 107.0)
            .unwrap();
        timer.look(&pool, 107.0, at(107.0));
        assert_eq!(timer.due(&pool), Some(at(107.0 + TICK_SECONDS)));
        // Looked at 12 s after the report, as after a long sync: due at once, not 10 s later; and
        // 4 s after, 6 s from then.
        let late = |looked: f64| {
            let mut late = Timer::new(&pool, 0.0, base);
            late.seen -= 1;
            late.look(&pool, looked, at(looked));
            late.due(&pool)
        };
        assert_eq!(late(119.0), Some(at(119.0)));
        assert_eq!(late(111.0), Some(at(117.0)));
        // And a tick does.
        pool.apply(Change::Tick, 117.0).unwrap();
        timer.look(&pool, 117.0, at(117.0));
        assert_eq!(timer.due(&pool), Some(at(117.0 + TICK_SECONDS)));
        // `big` ended: nothing waits, nothing is due.
        pool.apply(Change::End { job: "big".into() }, 120.0)
            .unwrap();
        timer.look(&pool, 120.0, at(120.0));
        assert_eq!(timer.due(&pool), None);
        // A pool that holds no member gets no tick, though a job waits.
        let mut alone = Pool::new(vec![], vec![]);
        alone
            .apply(submit(graph(Trust::Site, None, None)), 0.0)
            .unwrap();
        let timer = Timer::new(&alone, 0.0, base);
        assert_eq!(timer.due(&alone), None);
        // A coordinator started again 4 s after the ledger's last run of the loop, `big` waiting:
        // the tick is due 6 s after it starts, and at once if it starts more than 10 s after.
        let mut again = Pool::new(vec![member("laptop", Trust::Site, 5.0)], vec![]);
        again
            .apply(submit(graph(Trust::Site, None, None)), 100.0)
            .unwrap();
        let due = |at: f64| Timer::new(&again, at, base + Duration::from_secs(20)).due(&again);
        assert_eq!(due(104.0), Some(base + Duration::from_secs(26)));
        assert_eq!(due(130.0), Some(base + Duration::from_secs(20)));
    }

    /// A device that joined while a job it could take a copy of was on trial waits for the trial's
    /// end, and a step ends it, which runs no loop: with no job waiting, a tick is due for it.
    #[test]
    fn a_tick_is_due_for_a_device_a_trial_kept_waiting() {
        let members = ["a", "b", "c"].map(|m| member(m, Trust::Site, 5.0));
        let mut pool = Pool::new(members.to_vec(), vec![runs_tally("a")]);
        let mut timer = Timer::new(&pool, 0.0, Instant::now());
        let base = timer.ran;
        // `split` alone, in copies that share the items.
        let mut g = graph(Trust::Site, None, None);
        g.parts.truncate(1);
        g.parts[0].mark = mag_by::Mark::Replicable;
        g.edges.remove(1);
        g.edges[1].from = "split".into();
        let submit = Change::Submit {
            service: false,
            graph: g,
            stamp: Default::default(),
            items: vec![InputItems {
                input: "numbers".into(),
                dtype: Dtype::F32,
                shape: vec![2],
                items: (0..100_000).map(|k| format!("sha256:{k:064x}")).collect(),
            }],
        };
        pool.apply(submit, 0.0).unwrap();
        // `b` states no cost, so its copy is an estimate, tried; `c` joins meanwhile.
        let mut unstated = runs_tally("b");
        unstated.costs.clear();
        for (offer, at) in [(unstated, 1.0), (runs_tally("c"), 2.0)] {
            let join = Change::Join {
                member: None,
                offer,
            };
            pool.apply(join, at).unwrap();
        }
        let copies = |pool: &Pool| match &pool.arrangement("tally").unwrap().places[0] {
            mag_by::Place::Copies(on) => on.len(),
            place => panic!("{place:?}"),
        };
        assert_eq!(copies(&pool), 2);
        let mut look = |pool: &Pool, at: f64| {
            let now = base + Duration::from_secs_f64(at);
            timer.look(pool, at, now);
            timer.due(pool)
        };
        assert_eq!(look(&pool, 2.0), None);
        for item in 0..16 {
            let step = Change::Step {
                job: "tally".into(),
                part: "split".into(),
                item,
                device: offer("b", 0).device,
                arrangement: pool.arranged("tally").unwrap(),
                seconds: 0.01,
                settled: true,
                copy: 0,
                sent: 0,
                version: 0,
                seed: None,
                took: vec![],
            };
            pool.apply(step, 3.0).unwrap();
        }
        let then = base + Duration::from_secs_f64(2.0 + TICK_SECONDS);
        assert_eq!(look(&pool, 3.0), Some(then));
        pool.apply(Change::Tick, 12.0).unwrap();
        assert_eq!(copies(&pool), 3);
        assert_eq!(look(&pool, 12.0), None);
    }

    #[test]
    fn a_member_is_not_told_to_drop_a_blob_a_part_placed_on_it_reads_now() {
        let temp = Temp::new("drops-read");
        let path = temp.0.join("ledger.jsonl");
        let pool = Pool::new(
            vec![member("laptop", Trust::Site, 5.0)],
            vec![runs_tally("laptop")],
        );
        let ledger = LedgerFile::create(path.to_str().unwrap(), pool.ledger()).unwrap();
        let (item, other) = (
            crate::store::hash_of(b"aaaaaaaa"),
            crate::store::hash_of(b"bbbbbbbb"),
        );
        // A job live at `site` reads `item`; a later submission raised it to `owner`.
        let g = graph(Trust::Site, None, None);
        let items = vec![InputItems {
            input: "numbers".into(),
            dtype: Dtype::F32,
            shape: vec![2],
            items: vec![item.clone()],
        }];
        let mut keeper = Keeper {
            name: "workstation".into(),
            pool,
            handed: ledger.written,
            synced: ledger.written,
            decided: ledger.written,
            ledger: Writing::Here(ledger),
            idle_seconds: 900.0,
            trust: Trust::Owner,
            store: Some(Arc::new(temp.store())),
            data: BTreeMap::new(),
            runs: BTreeMap::new(),
            done: BTreeMap::new(),
            finished: 0,
            moved: 0,
            submissions: BTreeMap::new(),
            levels: BTreeMap::from([(item.clone(), Trust::Owner), (other.clone(), Trust::Owner)]),
            levels_lost: BTreeSet::new(),
            answers: Vec::new(),
            written: Vec::new(),
            said: Vec::new(),
            rollouts: Rollouts::default(),
        };
        let submit = Change::Submit {
            service: false,
            graph: g.clone(),
            stamp: Default::default(),
            items: items.clone(),
        };
        assert!(keeper.take(submit).unwrap().is_ok());
        let blobs = |keeper: &Keeper| match keeper.drops("laptop").as_slice() {
            [Control::Drop { blobs }] => blobs.clone(),
            other => panic!("{other:?}"),
        };
        // Its data not held here, no part reads it: both.
        assert_eq!(blobs(&keeper), [item.clone(), other.clone()]);
        keeper.data.insert(
            "tally".into(),
            Data {
                reads: reads_of(&g, &items),
                inputs: items,
                graph: Some(g),
                ..Data::default()
            },
        );
        assert_eq!(blobs(&keeper), [other]);
    }

    #[test]
    fn a_failure_of_another_submission_member_or_placing_ends_nothing() {
        let temp = Temp::new("failed-earlier");
        let path = temp.0.join("ledger.jsonl");
        let path = path.to_str().unwrap();
        // One device, on the laptop, that runs both parts: the server holds none.
        let pool = Pool::new(
            vec![
                member("laptop", Trust::Site, 5.0),
                member("server", Trust::Site, 5.0),
            ],
            vec![runs_tally("laptop")],
        );
        let ledger = LedgerFile::create(path, pool.ledger()).unwrap();
        let mut keeper = Keeper {
            name: "workstation".into(),
            pool,
            handed: ledger.written,
            synced: ledger.written,
            decided: ledger.written,
            ledger: Writing::Here(ledger),
            idle_seconds: 900.0,
            trust: Trust::Site,
            store: Some(Arc::new(temp.store())),
            data: BTreeMap::new(),
            runs: BTreeMap::new(),
            done: BTreeMap::new(),
            finished: 0,
            moved: 0,
            submissions: BTreeMap::new(),
            levels: BTreeMap::new(),
            levels_lost: BTreeSet::new(),
            answers: Vec::new(),
            written: Vec::new(),
            said: Vec::new(),
            rollouts: Rollouts::default(),
        };
        let submit = Change::Submit {
            service: false,
            graph: graph(Trust::Site, None, None),
            stamp: Default::default(),
            items: vec![],
        };
        assert!(keeper.take(submit).unwrap().is_ok());
        assert!(
            !keeper.makes("tally", "split", "laptop"),
            "no data, no graph"
        );
        keeper.data.insert(
            "tally".into(),
            Data {
                graph: Some(graph(Trust::Site, None, None)),
                ..Data::default()
            },
        );
        assert!(keeper.makes("tally", "split", "laptop"));
        assert!(!keeper.makes("tally", "split", "server"));
        // Item 1's result is in.
        keeper.runs.insert(
            "tally".into(),
            Run {
                pending: vec![0, 1],
                results: BTreeMap::from([(
                    ("sum".to_string(), 1),
                    Kept {
                        hash: crate::store::hash_of(b"sum"),
                        dtype: Dtype::F32,
                        shape: vec![],
                        at: 0,
                    },
                )]),
                ..Run::default()
            },
        );
        keeper.submissions.insert("tally".into(), 0);
        let now = keeper.pool.arrangement("tally").unwrap().places.clone();
        let arranged = keeper.pool.arranged("tally");
        let said = |who: &str, submission, places: &[mag_by::Place], item| {
            (
                who.to_string(),
                Control::Failed {
                    job: "tally".into(),
                    submission,
                    part: "split".into(),
                    places: places.to_vec(),
                    arrangement: arranged,
                    item: Some(item),
                    reason: "its unit refused the step".into(),
                },
            )
        };
        let fail_at = |keeper: &mut Keeper, (who, word): (String, Control)| {
            keeper.failed(&who, word).unwrap()
        };
        let fail = |keeper: &mut Keeper, who: &str, submission| {
            fail_at(keeper, said(who, submission, &now, 0))
        };
        // At an item not among the pending ones the runner now was given: the same.
        fail_at(&mut keeper, said("laptop", 0, &now, 2));
        assert!(keeper.runs.contains_key("tally") && keeper.done.is_empty());
        assert_eq!(keeper.pool.ledger().entries.len(), 1);
        // From a runner of another placing, said late: the same.
        let before = vec![mag_by::Place::Waiting; now.len()];
        fail_at(&mut keeper, said("laptop", 0, &before, 0));
        assert!(keeper.runs.contains_key("tally") && keeper.done.is_empty());
        assert_eq!(keeper.pool.ledger().entries.len(), 1);
        // From a runner of the same places under an arrangement before, as a count of copies
        // raised or gone back leaves them: the same.
        let (who, mut word) = said("laptop", 0, &now, 0);
        if let Control::Failed { arrangement, .. } = &mut word {
            *arrangement = arranged.map(|a| a + 1);
        }
        fail_at(&mut keeper, (who, word));
        assert!(keeper.runs.contains_key("tally") && keeper.done.is_empty());
        assert_eq!(keeper.pool.ledger().entries.len(), 1);
        // For another submission: the job runs on, and nothing is written.
        fail(&mut keeper, "laptop", 7);
        assert!(keeper.runs.contains_key("tally") && keeper.done.is_empty());
        assert_eq!(keeper.pool.ledger().entries.len(), 1);
        // By a member the part does not run on, as one it was taken from: the same.
        fail(&mut keeper, "server", 0);
        assert!(keeper.runs.contains_key("tally") && keeper.done.is_empty());
        assert_eq!(keeper.pool.ledger().entries.len(), 1);
        // For this one, by the member it runs on, of the placing now: it ends, failed, even at an
        // item whose result came in from elsewhere, as its runner has stopped.
        assert!(arranged.is_some());
        fail_at(&mut keeper, said("laptop", 0, &now, 1));
        assert!(!keeper.runs.contains_key("tally"));
        assert!(keeper.done["tally"].failed.is_some());
        // Its end is where the door's answers that say it failed wait for the ledger.
        assert_eq!(keeper.done["tally"].ended_at, keeper.len());
        assert!(keeper.pool.arrangement("tally").is_none());
    }

    #[test]
    fn a_result_for_an_earlier_submission_is_not_counted_and_each_is_counted_to_its_sender_once_synced()
     {
        let temp = Temp::new("submission");
        let path = temp.0.join("ledger.jsonl");
        let pool = Pool::new(vec![], vec![]);
        let ledger = LedgerFile::create(path.to_str().unwrap(), pool.ledger()).unwrap();
        let mut keeper = Keeper {
            name: "workstation".into(),
            pool,
            handed: ledger.written,
            synced: ledger.written,
            decided: ledger.written,
            ledger: Writing::Here(ledger),
            idle_seconds: 900.0,
            trust: Trust::Site,
            store: Some(Arc::new(temp.store())),
            data: BTreeMap::new(),
            runs: BTreeMap::new(),
            done: BTreeMap::new(),
            finished: 0,
            moved: 0,
            submissions: BTreeMap::new(),
            levels: BTreeMap::new(),
            levels_lost: BTreeSet::new(),
            answers: Vec::new(),
            written: Vec::new(),
            said: Vec::new(),
            rollouts: Rollouts::default(),
        };
        let submit = Change::Submit {
            service: false,
            graph: graph(Trust::Site, None, None),
            stamp: Default::default(),
            items: vec![],
        };
        assert!(keeper.take(submit).unwrap().is_ok());
        // The ledger's first entry: this job is submission 0.
        keeper.submissions.insert("tally".into(), 0);
        keeper.runs.insert(
            "tally".into(),
            Run {
                of: 2,
                ..Run::default()
            },
        );
        let arrived = |submission| Arrived {
            job: "tally".into(),
            submission,
            arrangement: 0,
            first_pending: 0,
            peer: "laptop".into(),
            channel: 1,
            tensor: mag_by::Tensor {
                from: "sum".into(),
                to: None,
                step: 0,
                arrangement: 0,
                dtype: Dtype::F32,
                shape: vec![],
                bytes: 4,
            },
            bytes: vec![0; 4],
        };
        keeper.result(arrived(7), Arc::default()).unwrap();
        assert!(keeper.runs["tally"].results.is_empty());
        keeper.result(arrived(0), Arc::default()).unwrap();
        assert_eq!(keeper.runs["tally"].results.len(), 1);
        // Each is counted to its sender only once the ledger is synced, the one not taken too:
        // a coordinator killed before then is sent it again.
        let written: Vec<Arc<Written>> = (0..2).map(|_| Arc::default()).collect();
        keeper.result(arrived(0), written[0].clone()).unwrap();
        keeper.result(arrived(7), written[1].clone()).unwrap();
        let due = |w: &Arc<Written>| crate::work::Count::Written(w.clone()).due();
        assert!(!written.iter().any(due));
        keeper.sync().unwrap();
        assert!(written.iter().all(due));
    }

    #[test]
    fn the_door_says_a_job_ended_only_once_its_end_is_synced() {
        let temp = Temp::new("done-synced");
        let pool = Pool::new(vec![], vec![]);
        // The lines go to a writer that has synced nothing yet: this test holds its other end.
        let (to, lines) = mpsc::channel();
        let mut keeper = Keeper {
            name: "workstation".into(),
            pool,
            handed: 0,
            synced: 0,
            decided: 0,
            ledger: Writing::Away {
                path: temp.0.join("ledger.jsonl").to_str().unwrap().into(),
                lines: to,
            },
            idle_seconds: 900.0,
            trust: Trust::Site,
            store: Some(Arc::new(temp.store())),
            data: BTreeMap::new(),
            runs: BTreeMap::new(),
            done: BTreeMap::new(),
            finished: 0,
            moved: 0,
            submissions: BTreeMap::new(),
            levels: BTreeMap::new(),
            levels_lost: BTreeSet::new(),
            answers: Vec::new(),
            written: Vec::new(),
            said: Vec::new(),
            rollouts: Rollouts::default(),
        };
        let submit = Change::Submit {
            service: false,
            graph: graph(Trust::Site, None, None),
            stamp: Default::default(),
            items: vec![],
        };
        assert!(keeper.take(submit).unwrap().is_ok());
        keeper.submissions.insert("tally".into(), 0);
        keeper.runs.insert(
            "tally".into(),
            Run {
                of: 1,
                ..Run::default()
            },
        );
        let arrived = Arrived {
            job: "tally".into(),
            submission: 0,
            arrangement: 0,
            first_pending: 0,
            peer: "laptop".into(),
            channel: 1,
            tensor: mag_by::Tensor {
                from: "sum".into(),
                to: None,
                step: 0,
                arrangement: 0,
                dtype: Dtype::F32,
                shape: vec![],
                bytes: 4,
            },
            bytes: vec![0; 4],
        };
        // Its one result in: it is done, its result and its end handed to the writer.
        keeper.result(arrived, Arc::default()).unwrap();
        assert!(keeper.done.contains_key("tally"));
        let handed: usize = lines.try_iter().map(|l: Lines| l.entries).max().unwrap();
        assert_eq!(handed, keeper.len());
        // A job that failed, its end at the same line: what is said of it waits as well.
        let failure = Failure {
            part: "sum".into(),
            item: Some(0),
            member: "laptop".into(),
            reason: "its unit refused the step".into(),
        };
        keeper.done.insert(
            "other".into(),
            Run {
                failed: Some(failure),
                ended_at: handed,
                ..Run::default()
            },
        );
        // And a job ended in a ledger taken up, on the disk already: the status waits for the
        // latest end among those it lists, not for any.
        keeper.done.insert(
            "before".into(),
            Run {
                ended_at: 0,
                ..Run::default()
            },
        );
        let out = temp.0.join("results");
        let out = out.to_str().unwrap().to_string();
        let result = |job: &str| DoorRequest::Result {
            job: job.into(),
            directory: out.clone(),
        };
        // Synced short of the end: the status that says `tally` done and `other` failed waits
        // for that line, and so does an end asked of either; their results are refused as not
        // done, at once, and nothing is written.
        keeper.synced(handed - 1);
        let (need, status) = keeper.answer(DoorRequest::Status, None).unwrap();
        assert_eq!(need, handed);
        let Answering::Now(DoorAnswer::Status { progress, .. }) = status else {
            panic!("not a status");
        };
        assert!(progress.iter().any(|p| p.job == "tally" && p.done()));
        assert!(
            progress
                .iter()
                .any(|p| p.job == "other" && p.failed.is_some())
        );
        for job in ["tally", "other"] {
            let (need, refused) = keeper.answer(result(job), None).unwrap();
            assert_eq!(need, 0);
            assert!(matches!(
                refused,
                Answering::Now(DoorAnswer::Refused {
                    refusal: DoorRefusal::NotDone { .. }
                })
            ));
        }
        assert!(!temp.0.join("results").exists());
        // An end asked of either is refused, as the pool holds neither: that waits as well.
        let (need, end) = keeper
            .answer(
                DoorRequest::End {
                    job: "tally".into(),
                },
                None,
            )
            .unwrap();
        assert_eq!(need, handed);
        assert!(matches!(
            end,
            Answering::Now(DoorAnswer::Refused {
                refusal: DoorRefusal::NoJob { .. }
            })
        ));
        // Synced through the end: the results of the one done, and why the other failed.
        keeper.synced(handed);
        let (_, results) = keeper.answer(result("tally"), None).unwrap();
        let Answering::Now(DoorAnswer::Results { files, .. }) = results else {
            panic!("no results");
        };
        assert_eq!(files.len(), 1);
        let (_, failed) = keeper.answer(result("other"), None).unwrap();
        assert!(matches!(
            failed,
            Answering::Now(DoorAnswer::Refused {
                refusal: DoorRefusal::Failed { .. }
            })
        ));
        // An answer that says no job ended goes at once: no such job, or a pool with none ended.
        assert_eq!(keeper.answer(result("none"), None).unwrap().0, 0);
        keeper.done.clear();
        assert_eq!(keeper.answer(DoorRequest::Status, None).unwrap().0, 0);
    }

    #[test]
    fn each_jobs_latest_submission_is_where_its_last_submit_is_in_the_ledger() {
        let entry = |name: &str| {
            let mut g = graph(Trust::Site, None, None);
            g.job.name = name.into();
            mag_by::Entry {
                at: 0.0,
                change: Change::Submit {
                    service: false,
                    graph: g,
                    stamp: Default::default(),
                    items: vec![],
                },
                record: Record {
                    event: mag_by::Event::Arrival { job: name.into() },
                    candidates: vec![],
                    chosen: None,
                    greedy: false,
                    lowered: vec![],
                    trials: vec![],
                    kept_off: Default::default(),
                    fetch_ahead: Vec::new(),
                    lost: Vec::new(),
                },
            }
        };
        let ledger = Ledger {
            entries: vec![entry("tally"), entry("other"), entry("tally")],
            ..Default::default()
        };
        let submissions = submissions_of(&ledger);
        assert_eq!(submissions["tally"], 2);
        assert_eq!(submissions["other"], 1);
    }

    #[test]
    fn a_job_done_and_submitted_again_begins_again_from_the_ledger() {
        let g = graph(Trust::Site, None, None);
        let hash = crate::store::hash_of(b"aaaaaaaa");
        let submit = Change::Submit {
            service: false,
            graph: g.clone(),
            stamp: Default::default(),
            items: vec![InputItems {
                input: "numbers".into(),
                dtype: mag_by::Dtype::F32,
                shape: vec![2],
                items: vec![hash.clone()],
            }],
        };
        let result = Change::Result {
            job: "tally".into(),
            part: "sum".into(),
            item: 0,
            member: "server".into(),
            hash: hash.clone(),
            dtype: Dtype::F32,
            shape: vec![],
        };
        let done = Change::Done {
            job: "tally".into(),
        };
        let entry = |change: Change| mag_by::Entry {
            at: 0.0,
            change,
            record: Record {
                event: mag_by::Event::End {
                    job: "tally".into(),
                },
                candidates: vec![],
                chosen: None,
                greedy: false,
                lowered: vec![],
                trials: vec![],
                kept_off: Default::default(),
                fetch_ahead: Vec::new(),
                lost: Vec::new(),
            },
        };
        let mut ledger = Ledger {
            entries: [submit, result, done].into_iter().map(entry).collect(),
            ..Default::default()
        };
        // Done: its results kept for the door, its data no longer held.
        let (runs, done_runs) = runs_of(&ledger);
        assert!(runs.is_empty());
        assert_eq!(done_runs["tally"].results.len(), 1);
        assert!(data_of(&ledger).is_empty());
        // Submitted again: a new run, and the old results no longer this job's.
        ledger.entries.push(entry(Change::Submit {
            service: false,
            graph: g,
            stamp: Default::default(),
            items: vec![],
        }));
        let (runs, done_runs) = runs_of(&ledger);
        assert!(runs["tally"].results.is_empty());
        assert!(done_runs.is_empty());
        assert!(data_of(&ledger).is_empty());
    }

    /// A ledger of `changes`, each with a record that does not matter here.
    fn ledger_of(changes: Vec<Change>) -> Ledger {
        let entry = |change: Change| mag_by::Entry {
            at: 0.0,
            change,
            record: Record {
                event: mag_by::Event::Arrival {
                    job: "tally".into(),
                },
                candidates: vec![],
                chosen: None,
                greedy: false,
                lowered: vec![],
                trials: vec![],
                kept_off: Default::default(),
                fetch_ahead: Vec::new(),
                lost: Vec::new(),
            },
        };
        Ledger {
            entries: changes.into_iter().map(entry).collect(),
            ..Default::default()
        }
    }

    #[test]
    fn a_blob_is_never_given_a_level_below_one_the_pool_kept_it_at() {
        let item = crate::store::hash_of(b"aaaaaaaa");
        let submit = |g: Graph, items: Vec<String>| Change::Submit {
            service: false,
            graph: g,
            stamp: Default::default(),
            items: vec![InputItems {
                input: "numbers".into(),
                dtype: mag_by::Dtype::F32,
                shape: vec![2],
                items,
            }],
        };
        // An input's item, kept at `owner`.
        let owner = graph(Trust::Owner, None, None);
        let levels = levels_of(&ledger_of(vec![submit(owner, vec![item.clone()])]));
        assert_eq!(levels[&item], Trust::Owner);
        // Named by a later job as a weight at `outside`: refused; at `owner`: taken.
        let as_weight = |keep| graph(Trust::Outside, Some((b"aaaaaaaa", 8, keep)), None);
        assert_eq!(
            below_known(&levels, &|_| false, &as_weight(Trust::Outside), &[]),
            Some(DoorRefusal::BelowKnown {
                hash: item.clone(),
                known: Trust::Owner,
                asked: Trust::Outside,
            })
        );
        assert_eq!(
            below_known(&levels, &|_| false, &as_weight(Trust::Owner), &[]),
            None
        );
        // Handed in by a later job as an item at a lower level: refused too.
        let items = [InputItems {
            input: "numbers".into(),
            dtype: mag_by::Dtype::F32,
            shape: vec![2],
            items: vec![item.clone()],
        }];
        assert_eq!(
            below_known(&levels, &|_| false, &graph(Trust::Site, None, None), &items),
            Some(DoorRefusal::BelowKnown {
                hash: item.clone(),
                known: Trust::Owner,
                asked: Trust::Site,
            })
        );
        // One submission giving one blob two levels: the lower is refused, with nothing before.
        assert_eq!(
            below_known(
                &BTreeMap::new(),
                &|_| false,
                &graph(Trust::Owner, Some((b"aaaaaaaa", 8, Trust::Site)), None),
                &items
            ),
            Some(DoorRefusal::BelowKnown {
                hash: item.clone(),
                known: Trust::Owner,
                asked: Trust::Site,
            })
        );
        // A hash the pool never held: any level.
        assert_eq!(
            below_known(&levels, &|_| false, &graph(Trust::Outside, None, None), &[]),
            None
        );
        // One in the store taken as kept at `owner`, being read in for another submission or its
        // level lost with a ledger: refused below it, whatever the levels say.
        let site = BTreeMap::from([(item.clone(), Trust::Site)]);
        assert_eq!(
            below_known(&site, &|_| false, &graph(Trust::Site, None, None), &items),
            None
        );
        assert_eq!(
            below_known(
                &site,
                &|h| h == item,
                &graph(Trust::Site, None, None),
                &items
            ),
            Some(DoorRefusal::BelowKnown {
                hash: item.clone(),
                known: Trust::Owner,
                asked: Trust::Site,
            })
        );
    }

    #[test]
    fn a_result_is_kept_at_its_edges_level_and_refused_below_it_as_a_later_weight() {
        let result = crate::store::hash_of(b"rrrrrrrr");
        let submit = |g: Graph| Change::Submit {
            service: false,
            graph: g,
            stamp: Default::default(),
            items: vec![InputItems {
                input: "numbers".into(),
                dtype: mag_by::Dtype::F32,
                shape: vec![2],
                items: vec![crate::store::hash_of(b"aaaaaaaa")],
            }],
        };
        let counted = Change::Result {
            job: "tally".into(),
            part: "sum".into(),
            item: 0,
            member: "server".into(),
            hash: result.clone(),
            dtype: Dtype::F32,
            shape: vec![],
        };
        // Computed from `site` data and not released: kept at `site`.
        let site = graph(Trust::Site, None, None);
        let levels = levels_of(&ledger_of(vec![submit(site.clone()), counted.clone()]));
        assert_eq!(levels[&result], Trust::Site);
        assert_eq!(result_level(&site, "sum"), Some(Trust::Site));
        let as_weight = graph(Trust::Outside, Some((b"rrrrrrrr", 8, Trust::Outside)), None);
        assert_eq!(
            below_known(&levels, &|_| false, &as_weight, &[]),
            Some(DoorRefusal::BelowKnown {
                hash: result.clone(),
                known: Trust::Site,
                asked: Trust::Outside,
            })
        );
        // Released to `outside`: kept there, and named at `outside` freely.
        let released = graph(Trust::Site, None, Some(Trust::Outside));
        let levels = levels_of(&ledger_of(vec![submit(released), counted]));
        assert_eq!(levels[&result], Trust::Outside);
        assert_eq!(below_known(&levels, &|_| false, &as_weight, &[]), None);
    }

    /// A loop whose learner reads a reward kept at `owner`: each version of `rollout`'s adapter is
    /// kept at `owner`, though the adapter was submitted at `outside` and the learner's result is
    /// released to it, and a later submission naming the version lower is refused.
    #[test]
    fn a_weight_s_version_is_kept_at_its_learner_s_level() {
        let part = |name: &str, mark: &str, weights: serde_json::Value| {
            serde_json::json!({
                "name": name, "unit": { "name": name, "version": 1 }, "mark": mark,
                "step": "item", "memory_bytes": 1024, "weights": weights, "tolerance": "exact"
            })
        };
        let adapter = serde_json::json!([{
            "hash": crate::store::hash_of(b"v0"), "bytes": 2, "keep": "outside"
        }]);
        let whole = |extra: serde_json::Value| {
            let mut e = serde_json::json!({ "from": "learn", "dtype": "bytes", "bytes": 0 });
            e.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            e
        };
        let graph_of = graph;
        let graph = Graph::from_json(
            &serde_json::json!({
                "format": "mag-graph", "version": 4,
                "job": { "name": "loop", "priority": 1, "seed": 7 },
                "inputs": [
                    { "name": "prompts", "bytes": 8, "keep": "outside" },
                    { "name": "reward", "bytes": 8, "keep": "owner" }
                ],
                "parts": [
                    part("rollout", "replicable", adapter),
                    part("learn", "atomic", serde_json::json!([]))
                ],
                "chains": [],
                "edges": [
                    { "from": "prompts", "to": "rollout", "dtype": "f32", "bytes": 8 },
                    { "from": "rollout", "to": "learn", "dtype": "f32", "bytes": 8,
                      "take": 2, "stale": 2 },
                    { "from": "reward", "to": "learn", "dtype": "f32", "bytes": 8 },
                    whole(serde_json::json!({})),
                    whole(serde_json::json!({
                        "version_of": { "part": "rollout", "blob": 0 }
                    })),
                    { "from": "learn", "dtype": "f32", "bytes": 4, "release": "outside" }
                ]
            })
            .to_string(),
        )
        .unwrap();
        assert_eq!(version_level(&graph, "rollout", 0), Some(Trust::Owner));
        let v1 = crate::store::hash_of(b"v1");
        let submit = Change::Submit {
            service: false,
            graph: graph.clone(),
            stamp: Default::default(),
            items: vec![],
        };
        let weights = Change::Weights {
            job: "loop".into(),
            part: "rollout".into(),
            blob: 0,
            version: 1,
            hash: v1.clone(),
        };
        let levels = levels_of(&ledger_of(vec![submit, weights]));
        assert_eq!(levels[&v1], Trust::Owner);
        assert_eq!(levels[&crate::store::hash_of(b"v0")], Trust::Outside);
        let as_weight = graph_of(Trust::Outside, Some((b"v1", 2, Trust::Outside)), None);
        assert_eq!(
            below_known(&levels, &|_| false, &as_weight, &[]),
            Some(DoorRefusal::BelowKnown {
                hash: v1,
                known: Trust::Owner,
                asked: Trust::Outside,
            })
        );
    }

    /// A learner's state is kept at its state edge's level, what it read, though its result is
    /// released and its edge comes first: a later submission naming the state lower is refused.
    #[test]
    fn a_learner_s_state_is_kept_at_its_own_edge_s_level_whatever_its_result_s() {
        let graph = Graph::from_json(
            r#"{"format":"mag-graph","version":4,"job":{"name":"loop","priority":1,"seed":7},
              "inputs":[{"name":"x","bytes":4,"keep":"owner"}],
              "parts":[
                {"name":"r","unit":{"name":"r","version":1},"mark":"replicable","step":"item",
                 "memory_bytes":1,"tolerance":"f32",
                 "weights":[{"hash":"a0","bytes":8,"keep":"owner"}]},
                {"name":"l","unit":{"name":"l","version":1},"mark":"atomic","step":"item",
                 "memory_bytes":1,"tolerance":"f32","weights":[]}],
              "chains":[],
              "edges":[
                {"from":"x","to":"r","dtype":"f32","bytes":4},
                {"from":"r","to":"l","dtype":"f32","bytes":4,"take":2,"stale":2},
                {"from":"l","dtype":"f32","bytes":4,"release":"outside"},
                {"from":"l","dtype":"bytes","bytes":0,"version_of":{"part":"r","blob":0}},
                {"from":"l","dtype":"bytes","bytes":0}]}"#,
        )
        .unwrap();
        // Whichever of the learner's edges comes first.
        let mut last = graph.clone();
        last.edges[2..].reverse();
        for g in [&graph, &last] {
            assert_eq!(result_level(g, "l"), Some(Trust::Outside));
            assert_eq!(state_level(g, "l"), Some(Trust::Owner));
            assert_eq!(result_level(g, "r"), Some(Trust::Owner));
        }
        let state = crate::store::hash_of(b"state");
        let levels = levels_of(&ledger_of(vec![
            Change::Submit {
                service: false,
                graph,
                stamp: Default::default(),
                items: vec![],
            },
            Change::State {
                job: "loop".into(),
                part: "l".into(),
                hash: state.clone(),
            },
        ]));
        assert_eq!(levels[&state], Trust::Owner);
    }

    #[test]
    fn the_levels_of_a_ledger_followed_are_read_from_where_its_header_says() {
        let temp = Temp::new("followed");
        let item = crate::store::hash_of(b"aaaaaaaa");
        let old = ledger_of(vec![Change::Submit {
            service: false,
            graph: graph(Trust::Owner, None, None),
            stamp: Default::default(),
            items: vec![InputItems {
                input: "numbers".into(),
                dtype: mag_by::Dtype::F32,
                shape: vec![2],
                items: vec![item.clone()],
            }],
        }]);
        let path = temp.0.join("ledger.jsonl.1");
        std::fs::write(&path, old.to_lines()).unwrap();
        let new = Ledger {
            follows: Some(path.display().to_string()),
            ..Default::default()
        };
        assert!(levels_of(&new).is_empty());
        assert_eq!(levels_followed(&new, "workstation").0[&item], Trust::Owner);
        // One that cannot be read: what the others say.
        let gone = Ledger {
            follows: Some(temp.0.join("nothing").display().to_string()),
            ..Default::default()
        };
        let (levels, lost) = levels_followed(&gone, "workstation");
        assert!(levels.is_empty() && lost);
    }

    #[test]
    fn a_job_failed_is_read_back_with_its_results_so_far_and_why() {
        let g = graph(Trust::Site, None, None);
        let items: Vec<String> = [b"aaaaaaaa", b"bbbbbbbb"]
            .iter()
            .map(|b| crate::store::hash_of(*b))
            .collect();
        let failure = Failure {
            part: "split".into(),
            item: Some(1),
            member: "laptop".into(),
            reason: "its unit refused the step".into(),
        };
        let mut ledger = ledger_of(vec![
            Change::Submit {
                service: false,
                graph: g.clone(),
                stamp: Default::default(),
                items: vec![InputItems {
                    input: "numbers".into(),
                    dtype: mag_by::Dtype::F32,
                    shape: vec![2],
                    items,
                }],
            },
            Change::Result {
                job: "tally".into(),
                part: "sum".into(),
                item: 0,
                member: "server".into(),
                hash: crate::store::hash_of(b"r"),
                dtype: Dtype::F32,
                shape: vec![],
            },
            Change::Failed {
                job: "tally".into(),
                failure: failure.clone(),
            },
        ]);
        let (runs, done) = runs_of(&ledger);
        assert!(runs.is_empty());
        let run = &done["tally"];
        assert_eq!((run.results.len(), run.of), (1, 2));
        assert_eq!(run.failed.as_ref(), Some(&failure));
        assert!(data_of(&ledger).is_empty());
        // Submitted again: it begins again, no longer failed.
        ledger.entries.extend(
            ledger_of(vec![Change::Submit {
                service: false,
                graph: g,
                stamp: Default::default(),
                items: vec![],
            }])
            .entries,
        );
        let (runs, done) = runs_of(&ledger);
        assert!(runs["tally"].failed.is_none() && done.is_empty());
    }

    /// A device that leaves takes a place of a job with state: the job ends as failed as the
    /// coordinator takes the leave, its run with the door's failed ones and its data dropped,
    /// before any restart.
    #[test]
    fn a_job_with_state_whose_device_leaves_ends_as_failed_at_once() {
        let temp = Temp::new("lost");
        let path = temp.0.join("ledger.jsonl");
        let store = Arc::new(temp.store());
        let unit = |name: &str| mag_by::Unit {
            name: name.into(),
            version: 1,
        };
        let device = mag_by::DeviceId {
            member: "server".into(),
            index: 0,
        };
        let offer = mag_by::Offer {
            device: device.clone(),
            backend: mag_by::Backend::Flex,
            memory_bytes: 1 << 30,
            tolerances: vec![mag_by::Tolerance::Exact],
            dtypes: vec![Dtype::F32],
            costs: ["split", "sum", "sum.back"]
                .map(|u| mag_by::Cost {
                    unit: unit(u),
                    seconds_per_step: 0.01,
                    band: 0.0,
                    estimate: false,
                })
                .to_vec(),
        };
        let pool = Pool::new(
            vec![mag_by::Member {
                name: "server".into(),
                trust: Trust::Owner,
                give_back_seconds: 5.0,
                units: None,
                fetch_bytes_per_second: None,
            }],
            vec![offer],
        );
        let ledger = LedgerFile::create(path.to_str().unwrap(), pool.ledger()).unwrap();
        let mut keeper = Keeper {
            name: "workstation".into(),
            pool,
            handed: ledger.written,
            synced: ledger.written,
            decided: ledger.written,
            ledger: Writing::Here(ledger),
            idle_seconds: 900.0,
            trust: Trust::Owner,
            store: Some(store),
            data: BTreeMap::new(),
            runs: BTreeMap::new(),
            done: BTreeMap::new(),
            finished: 0,
            moved: 0,
            submissions: BTreeMap::new(),
            levels: BTreeMap::new(),
            levels_lost: BTreeSet::new(),
            answers: Vec::new(),
            written: Vec::new(),
            said: Vec::new(),
            rollouts: Rollouts::default(),
        };
        // `sum` trains: its back part updates it from the result's cotangent.
        let mut g = graph(Trust::Site, None, None);
        let mut back = g.parts[1].clone();
        back.name = "sum.back".into();
        back.unit = back.unit.back();
        back.memory_bytes = 0;
        back.with = Some("sum".into());
        g.parts.push(back);
        let mut edge = g.edges[2].clone();
        edge.to = Some("sum.back".into());
        g.edges.push(edge);
        let mut out = g.edges[2].clone();
        out.from = "sum.back".into();
        (out.dtype, out.bytes) = (Dtype::Bytes, 0);
        g.edges.push(out);
        g.check().unwrap();
        let item = temp.item("a", b"aaaaaaaa");
        let request = DoorRequest::Submit {
            graph: g,
            stamp: Default::default(),
            inputs: vec![items("numbers", &[&item])],
            weights: vec![],
            service: false,
        };
        assert!(matches!(
            keeper.door(request, None).unwrap(),
            Answering::Now(DoorAnswer::Submitted { .. })
        ));
        keeper.refresh();
        assert!(keeper.pool.arrangement("tally").is_some());
        assert!(keeper.runs.contains_key("tally"));
        keeper.record(vec![Change::Leave { device }]).unwrap();
        assert!(!keeper.runs.contains_key("tally"));
        assert!(!keeper.data.contains_key("tally"));
        let failure = keeper.done["tally"].failed.clone().expect("failed");
        assert_eq!(
            (failure.part.as_str(), failure.member.as_str()),
            ("split", "server")
        );
        assert!(
            failure.reason.contains("left the pool"),
            "{}",
            failure.reason
        );
    }

    /// A state sent again, as a member sends a tensor not counted in time, is not taken again:
    /// one `State` line for the pair, the run's count unchanged, and the job done only once the
    /// other pair's state is in too.
    #[test]
    fn a_state_sent_again_is_not_taken_again() {
        let temp = Temp::new("state-twice");
        let path = temp.0.join("ledger.jsonl");
        let store = Arc::new(temp.store());
        let unit = |name: &str| mag_by::Unit {
            name: name.into(),
            version: 1,
        };
        let offer = mag_by::Offer {
            device: mag_by::DeviceId {
                member: "server".into(),
                index: 0,
            },
            backend: mag_by::Backend::Flex,
            memory_bytes: 1 << 30,
            tolerances: vec![mag_by::Tolerance::Exact],
            dtypes: vec![Dtype::F32],
            costs: ["split", "sum", "split.back", "sum.back"]
                .map(|u| mag_by::Cost {
                    unit: unit(u),
                    seconds_per_step: 0.01,
                    band: 0.0,
                    estimate: false,
                })
                .to_vec(),
        };
        let pool = Pool::new(
            vec![mag_by::Member {
                name: "server".into(),
                trust: Trust::Owner,
                give_back_seconds: 5.0,
                units: None,
                fetch_bytes_per_second: None,
            }],
            vec![offer],
        );
        let ledger = LedgerFile::create(path.to_str().unwrap(), pool.ledger()).unwrap();
        let mut keeper = Keeper {
            name: "workstation".into(),
            pool,
            handed: ledger.written,
            synced: ledger.written,
            decided: ledger.written,
            ledger: Writing::Here(ledger),
            idle_seconds: 900.0,
            trust: Trust::Owner,
            store: Some(store),
            data: BTreeMap::new(),
            runs: BTreeMap::new(),
            done: BTreeMap::new(),
            finished: 0,
            moved: 0,
            submissions: BTreeMap::new(),
            levels: BTreeMap::new(),
            levels_lost: BTreeSet::new(),
            answers: Vec::new(),
            written: Vec::new(),
            said: Vec::new(),
            rollouts: Rollouts::default(),
        };
        // Both parts train: `sum.back` from the result's cotangent, `split.back` from its.
        let mut g = graph(Trust::Site, None, None);
        for (k, forward) in [(1, "sum"), (0, "split")] {
            let mut back = g.parts[k].clone();
            back.name = format!("{forward}.back");
            back.unit = back.unit.back();
            back.memory_bytes = 0;
            back.weights = vec![];
            back.with = Some(forward.into());
            g.parts.push(back);
        }
        let mut edge = g.edges[2].clone();
        edge.to = Some("sum.back".into());
        g.edges.push(edge);
        let mut edge = g.edges[1].clone();
        (edge.from, edge.to) = ("sum.back".into(), Some("split.back".into()));
        g.edges.push(edge);
        for back in ["sum.back", "split.back"] {
            let mut out = g.edges[2].clone();
            out.from = back.into();
            (out.dtype, out.bytes) = (Dtype::Bytes, 0);
            g.edges.push(out);
        }
        g.check().unwrap();
        let item = temp.item("a", b"aaaaaaaa");
        let request = DoorRequest::Submit {
            graph: g,
            stamp: Default::default(),
            inputs: vec![items("numbers", &[&item])],
            weights: vec![],
            service: false,
        };
        assert!(matches!(
            keeper.door(request, None).unwrap(),
            Answering::Now(DoorAnswer::Submitted { .. })
        ));
        keeper.refresh();
        let submission = keeper.submissions["tally"];
        let arrived = |from: &str, dtype: Dtype, bytes: Vec<u8>| Arrived {
            job: "tally".into(),
            submission,
            arrangement: 0,
            first_pending: 0,
            peer: "server".into(),
            channel: 1,
            tensor: mag_by::Tensor {
                from: from.into(),
                to: None,
                step: 0,
                arrangement: 0,
                dtype,
                shape: vec![bytes.len() as u64 / if dtype == Dtype::F32 { 4 } else { 1 }],
                bytes: bytes.len() as u64,
            },
            bytes,
        };
        keeper
            .result(arrived("sum", Dtype::F32, vec![0; 4]), Arc::default())
            .unwrap();
        let state = || arrived("sum.back", Dtype::Bytes, b"the state of sum".to_vec());
        keeper.result(state(), Arc::default()).unwrap();
        let have = keeper.runs["tally"].have();
        // Sent again before the other pair's state: not taken, not written, not done.
        keeper.result(state(), Arc::default()).unwrap();
        assert_eq!(keeper.runs["tally"].have(), have);
        assert!(!keeper.done.contains_key("tally"));
        keeper.sync().unwrap();
        let states = |part: &str| {
            (std::fs::read_to_string(&path).unwrap().lines())
                .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
                .filter(|e| e.pointer("/change/state/part").and_then(|p| p.as_str()) == Some(part))
                .count()
        };
        assert_eq!(states("sum.back"), 1);
        // The other pair's state ends it.
        let other = arrived("split.back", Dtype::Bytes, b"the state of split".to_vec());
        keeper.result(other, Arc::default()).unwrap();
        keeper.sync().unwrap();
        assert!(keeper.done.contains_key("tally"), "{:#?}", keeper.said);
        assert_eq!((states("sum.back"), states("split.back")), (1, 1));
    }

    /// A coordinator begun again from a ledger in which a change ended a job with state for a
    /// place it lost reads the job back as failed, with that failure, its results so far kept,
    /// and holds no data of it: it never runs on.
    #[test]
    fn a_job_with_state_ended_for_a_place_it_lost_is_read_back_failed() {
        let items: Vec<String> = [b"aaaaaaaa", b"bbbbbbbb"]
            .iter()
            .map(|b| crate::store::hash_of(*b))
            .collect();
        let failure = Failure {
            part: "sum".into(),
            item: None,
            member: "server".into(),
            reason: "its device `server/0` left the pool, and its state there with it".into(),
        };
        let mut ledger = ledger_of(vec![
            Change::Submit {
                service: false,
                graph: graph(Trust::Site, None, None),
                stamp: Default::default(),
                items: vec![InputItems {
                    input: "numbers".into(),
                    dtype: mag_by::Dtype::F32,
                    shape: vec![2],
                    items,
                }],
            },
            Change::Result {
                job: "tally".into(),
                part: "sum".into(),
                item: 0,
                member: "server".into(),
                hash: crate::store::hash_of(b"r"),
                dtype: Dtype::F32,
                shape: vec![],
            },
            Change::Leave {
                device: mag_by::DeviceId {
                    member: "server".into(),
                    index: 0,
                },
            },
        ]);
        let (runs, _) = runs_of(&ledger);
        assert!(runs.contains_key("tally"));
        ledger.entries[2].record.lost = vec![mag_by::Lost {
            job: "tally".into(),
            failure: failure.clone(),
        }];
        let (runs, done) = runs_of(&ledger);
        assert!(runs.is_empty());
        let run = &done["tally"];
        assert_eq!(run.results.len(), 1);
        assert_eq!(run.failed.as_ref(), Some(&failure));
        assert!(data_of(&ledger).is_empty());
    }

    #[test]
    fn data_kept_above_the_coordinators_trust_is_refused_before_it_is_read_in() {
        let temp = Temp::new("above");
        let store = temp.store();
        let a = temp.item("a", b"aaaaaaaa");
        let owner = graph(Trust::Owner, None, Some(Trust::Site));
        assert_eq!(
            hand_in(
                &owner,
                &[items("numbers", &[&a])],
                &[],
                Trust::Site,
                Some(&store)
            ),
            Err(DoorRefusal::AboveCoordinator {
                what: "the input `numbers`".into(),
                keep: Trust::Owner,
                coordinator: Trust::Site,
            })
        );
        let w = temp.file("w", b"w");
        let owners_weight = graph(
            Trust::Site,
            Some((b"w", 1, Trust::Owner)),
            Some(Trust::Site),
        );
        assert_eq!(
            hand_in(
                &owners_weight,
                &[items("numbers", &[&a])],
                &[w],
                Trust::Site,
                Some(&store)
            ),
            Err(DoorRefusal::AboveCoordinator {
                what: format!("the weight {}", crate::store::hash_of(b"w")),
                keep: Trust::Owner,
                coordinator: Trust::Site,
            })
        );
        // Nothing was read in.
        assert_eq!(std::fs::read_dir(temp.0.join("blobs")).unwrap().count(), 0);
    }

    #[test]
    fn a_member_answers_where_its_channel_came_from_at_the_port_it_gave() {
        let from = |a: &str| Some(a.parse::<SocketAddr>().unwrap());
        assert_eq!(
            answers_at(from("192.0.2.7:51000"), Some(7070)).as_deref(),
            Some("192.0.2.7:7070")
        );
        // Taken on an IPv6 socket that also takes IPv4: written as the IPv4 address it is.
        assert_eq!(
            answers_at(from("[::ffff:192.0.2.7]:51000"), Some(7070)).as_deref(),
            Some("192.0.2.7:7070")
        );
        assert_eq!(
            answers_at(from("[2001:db8::7]:51000"), Some(7070)).as_deref(),
            Some("[2001:db8::7]:7070")
        );
        // A member that only dials, or a channel whose address is not known: nowhere.
        assert_eq!(answers_at(from("192.0.2.7:51000"), None), None);
        assert_eq!(answers_at(None, Some(7070)), None);
    }

    fn member(name: &str, trust: Trust, give_back_seconds: f64) -> Member {
        Member {
            name: name.into(),
            trust,
            give_back_seconds,
            units: None,
            fetch_bytes_per_second: None,
        }
    }

    fn offer(member: &str, index: u32) -> Offer {
        Offer {
            device: DeviceId {
                member: member.into(),
                index,
            },
            backend: Backend::Flex,
            memory_bytes: 1 << 30,
            tolerances: vec![],
            dtypes: vec![],
            costs: vec![],
        }
    }

    #[test]
    fn a_listed_member_is_recorded_at_the_stricter_of_the_two_and_an_unlisted_one_at_outside() {
        let listed = [
            member("server", Trust::Site, 30.0),
            member("laptop", Trust::Owner, 5.0),
        ];
        // Saying more than the listing gives: the listing stands.
        assert_eq!(
            recorded_member(&listed, &member("server", Trust::Owner, 60.0)),
            member("server", Trust::Site, 30.0)
        );
        // Saying less: what it says stands.
        assert_eq!(
            recorded_member(&listed, &member("laptop", Trust::Site, 2.0)),
            member("laptop", Trust::Site, 2.0)
        );
        // Unlisted: `outside` whatever it says, and its own time to give back.
        for trust in [Trust::Owner, Trust::Site, Trust::Outside] {
            assert_eq!(
                recorded_member(&listed, &member("rented", trust, 7.0)),
                member("rented", Trust::Outside, 7.0)
            );
        }
    }

    #[test]
    fn a_member_joining_again_changes_only_what_differs_from_what_the_pool_holds() {
        let laptop = member("laptop", Trust::Site, 2.0);
        let mut larger = offer("laptop", 1);
        larger.memory_bytes *= 2;
        let pool = Description {
            at: 0.0,
            members: vec![laptop.clone()],
            offers: vec![offer("laptop", 0), offer("laptop", 1)],
            jobs: vec![],
            formats: vec![],
        };
        let leave = |i| Change::Leave {
            device: DeviceId {
                member: "laptop".into(),
                index: i,
            },
        };
        let join = |m: &Member, o: &Offer| Change::Join {
            member: Some(m.clone()),
            offer: o.clone(),
        };
        // As it was: nothing.
        assert_eq!(
            join_changes(&pool, &laptop, &[offer("laptop", 0), offer("laptop", 1)]),
            []
        );
        // A device gone: its leave.
        assert_eq!(
            join_changes(&pool, &laptop, &[offer("laptop", 0)]),
            [leave(1)]
        );
        // A device offered otherwise, and one new: each joins; a leave comes first.
        let new = offer("laptop", 2);
        assert_eq!(
            join_changes(&pool, &laptop, &[larger.clone(), new.clone()]),
            [leave(0), join(&laptop, &larger), join(&laptop, &new)]
        );
        // Stricter than the pool holds it, in trust or in time to give back: every device joins,
        // to lower it. Laxer: nothing, since the pool keeps the stricter.
        for stricter in [
            member("laptop", Trust::Outside, 2.0),
            member("laptop", Trust::Site, 1.0),
        ] {
            assert_eq!(
                join_changes(&pool, &stricter, &[offer("laptop", 0)]),
                [leave(1), join(&stricter, &offer("laptop", 0))]
            );
        }
        let laxer = member("laptop", Trust::Owner, 9.0);
        assert_eq!(
            join_changes(&pool, &laxer, &[offer("laptop", 0)]),
            [leave(1)]
        );
        // A member the pool does not know: every device joins.
        let server = member("server", Trust::Owner, 2.0);
        assert_eq!(
            join_changes(&pool, &server, &[offer("server", 0)]),
            [join(&server, &offer("server", 0))]
        );
        // Offering none: its devices leave, and its report is written if the pool does not know
        // it or knows it laxer; as it was, nothing more.
        let report = |m: &Member| Change::Report { member: m.clone() };
        assert_eq!(join_changes(&pool, &server, &[]), [report(&server)]);
        assert_eq!(join_changes(&pool, &laptop, &[]), [leave(0), leave(1)]);
        assert_eq!(join_changes(&pool, &laxer, &[]), [leave(0), leave(1)]);
        let stricter = member("laptop", Trust::Outside, 2.0);
        assert_eq!(
            join_changes(&pool, &stricter, &[]),
            [leave(0), leave(1), report(&stricter)]
        );
        // Carrying other units than the pool holds: every device joins, so that the pool takes
        // them; offering none, its report. Saying none, or the same: as it was.
        let carrying = |units: Option<Vec<mag_by::Unit>>| Member {
            units,
            ..laptop.clone()
        };
        let split = mag_by::Unit {
            name: "split".into(),
            version: 1,
        };
        let other = carrying(Some(vec![split.clone()]));
        assert_eq!(
            join_changes(&pool, &other, &[offer("laptop", 0)]),
            [leave(1), join(&other, &offer("laptop", 0))]
        );
        assert_eq!(
            join_changes(&pool, &other, &[]),
            [leave(0), leave(1), report(&other)]
        );
        assert_eq!(
            join_changes(&pool, &carrying(None), &[offer("laptop", 0)]),
            [leave(1)]
        );
        let held = Description {
            members: vec![other.clone()],
            ..pool.clone()
        };
        assert_eq!(
            join_changes(&held, &other, &[offer("laptop", 0)]),
            [leave(1)]
        );
        // A member coming back stating a fetch rate the pool does not hold it at is written as its
        // report, the member as held with that rate, its devices held already, so that the pool
        // takes the rate and weighs no move; stating the same one, or none, it is not. Laxer as
        // well, the report keeps the pool's stricter trust. A device that joins carries the rate,
        // with no report beside it; and offering none, so does the report.
        let fast = Member {
            fetch_bytes_per_second: Some(16e6),
            ..other.clone()
        };
        assert_eq!(
            join_changes(&held, &fast, &[offer("laptop", 0)]),
            [leave(1), report(&fast)]
        );
        let fast_laxer = Member {
            trust: Trust::Owner,
            ..fast.clone()
        };
        assert_eq!(
            join_changes(&held, &fast_laxer, &[offer("laptop", 0)]),
            [leave(1), report(&fast)]
        );
        assert_eq!(
            join_changes(&held, &fast, &[offer("laptop", 0), offer("laptop", 2)]),
            [leave(1), join(&fast, &offer("laptop", 2))]
        );
        assert_eq!(
            join_changes(&held, &fast, &[]),
            [leave(0), leave(1), report(&fast)]
        );
        let holds_fast = Description {
            members: vec![fast.clone()],
            ..pool.clone()
        };
        assert_eq!(
            join_changes(&holds_fast, &fast, &[offer("laptop", 0)]),
            [leave(1)]
        );
        assert_eq!(
            join_changes(&holds_fast, &other, &[offer("laptop", 0)]),
            [leave(1)]
        );
        // The rate a member says is the one recorded, whether the coordinator lists it or not.
        assert_eq!(
            recorded_member(&pool.members, &fast).fetch_bytes_per_second,
            Some(16e6)
        );
        assert_eq!(
            recorded_member(&[], &fast).fetch_bytes_per_second,
            Some(16e6)
        );
        // Held to what the pool works with: at least its least, and none where it is no rate.
        let least = mag_mortar::LEAST_FETCH_BYTES_PER_SECOND;
        for (said, taken) in [(1e-303, Some(least)), (0.0, None), (-1.0, None)] {
            let slow = Member {
                fetch_bytes_per_second: Some(said),
                ..other.clone()
            };
            for listed in [&pool.members[..], &[]] {
                let recorded = recorded_member(listed, &slow);
                assert_eq!(recorded.fetch_bytes_per_second, taken, "{said:e}");
            }
        }
    }

    #[test]
    fn the_grace_is_the_time_to_give_back_and_at_least_the_least() {
        assert_eq!(LEAST_GRACE, Duration::from_secs(5));
        assert!(LEAST_GRACE > crate::member::REDIAL * 2);
        assert_eq!(grace(0.0), Some(LEAST_GRACE));
        assert_eq!(grace(2.0), Some(LEAST_GRACE));
        assert_eq!(grace(30.0), Some(Duration::from_secs(30)));
        assert_eq!(grace(1e20), None);
    }

    #[test]
    fn a_refusal_holds_for_good_only_for_another_members_name_or_device_or_the_coordinators() {
        let device = DeviceId {
            member: "laptop".into(),
            index: 0,
        };
        for (refused, lasting) in [
            (
                JoinRefused::NotItself {
                    said: "laptop".into(),
                    certificate: "server".into(),
                },
                true,
            ),
            (
                JoinRefused::NotItsDevice {
                    device,
                    certificate: "server".into(),
                },
                true,
            ),
            (JoinRefused::Coordinator("workstation".into()), true),
            (JoinRefused::Held("server".into()), false),
            (JoinRefused::Twice, false),
        ] {
            assert_eq!(refused.lasting(), lasting, "{refused:?}");
        }
    }

    #[test]
    fn a_join_must_name_the_certificates_member_and_offer_only_its_devices() {
        let server = member("server", Trust::Owner, 2.0);
        assert_eq!(
            check_join("server", &server, &[offer("server", 0), offer("server", 1)]),
            Ok(())
        );
        assert_eq!(check_join("server", &server, &[]), Ok(()));
        assert_eq!(
            check_join("laptop", &server, &[offer("server", 0)]),
            Err(JoinRefused::NotItself {
                said: "server".into(),
                certificate: "laptop".into()
            })
        );
        assert_eq!(
            check_join("server", &server, &[offer("server", 0), offer("laptop", 0)]),
            Err(JoinRefused::NotItsDevice {
                device: DeviceId {
                    member: "laptop".into(),
                    index: 0
                },
                certificate: "server".into()
            })
        );
    }

    /// A keeper named `workstation` over a new ledger in `temp`, holding `pool`.
    fn keeper_over(temp: &Temp, pool: Pool) -> Keeper {
        let path = temp.0.join("ledger.jsonl");
        let ledger = LedgerFile::create(path.to_str().unwrap(), pool.ledger()).unwrap();
        Keeper {
            name: "workstation".into(),
            pool,
            handed: ledger.written,
            synced: ledger.written,
            decided: ledger.written,
            ledger: Writing::Here(ledger),
            idle_seconds: 900.0,
            trust: Trust::Owner,
            store: Some(Arc::new(temp.store())),
            data: BTreeMap::new(),
            runs: BTreeMap::new(),
            done: BTreeMap::new(),
            finished: 0,
            moved: 0,
            submissions: BTreeMap::new(),
            levels: BTreeMap::new(),
            levels_lost: BTreeSet::new(),
            answers: Vec::new(),
            written: Vec::new(),
            said: Vec::new(),
            rollouts: Rollouts::default(),
        }
    }

    /// The coordinator of a loop, what its members say said by the test: `learn` on the server's
    /// device, and a copy of `rollout` on each of the laptop's two and on the phone's.
    struct Looped {
        keeper: Keeper,
        /// Its store's and its ledger's directory, removed with it.
        temp: Temp,
        /// Whether its learner's steps make versions.
        versioned: bool,
    }

    /// What the ledger says of the results that came ([`Looped::judged`]).
    type Judged<'a> = (Vec<(u64, u64, u64)>, Vec<(u64, &'a str)>);

    /// The laptop's copies, on a device each, and the phone's.
    const LAPTOP: (&str, u32) = ("laptop", 0);
    const LAPTOP_2: (&str, u32) = ("laptop", 1);
    const PHONE: (&str, u32) = ("phone", 0);

    impl Looped {
        /// The loop of `items` items, whose learner takes `take` results a step and, if
        /// `versioned`, gives the versions of `rollout`'s weight, no result over 2 old taken.
        fn new(name: &str, items: u64, take: u32, versioned: bool) -> Looped {
            let temp = Temp::new(name);
            let unit = |name: &str| mag_by::Unit {
                name: name.into(),
                version: 1,
            };
            let member = |(name, runs): (&str, &str)| Member {
                name: name.into(),
                trust: Trust::Owner,
                give_back_seconds: 5.0,
                units: Some(vec![unit(runs)]),
                fetch_bytes_per_second: None,
            };
            let offer = |(member, index): (&str, u32), runs: &str, seconds: f64| Offer {
                device: DeviceId {
                    member: member.into(),
                    index,
                },
                backend: Backend::Cuda,
                memory_bytes: 1 << 30,
                tolerances: vec![mag_by::Tolerance::F32],
                dtypes: vec![Dtype::F32],
                costs: vec![mag_by::Cost {
                    unit: unit(runs),
                    seconds_per_step: seconds,
                    band: 0.05,
                    estimate: false,
                }],
            };
            let members = [
                ("workstation", "none"),
                ("server", "learn"),
                ("laptop", "roll"),
                ("phone", "roll"),
            ];
            let pool = Pool::new(
                members.map(member).to_vec(),
                vec![
                    offer(("server", 0), "learn", 1.0),
                    offer(LAPTOP, "roll", 0.1),
                    offer(LAPTOP_2, "roll", 0.1),
                    offer(PHONE, "roll", 0.1),
                ],
            );
            let graph = crate::rollouts::tests::graph(take, versioned);
            let mut keeper = keeper_over(&temp, pool);
            let inputs = vec![InputItems {
                input: "x".into(),
                dtype: Dtype::F32,
                shape: vec![1],
                items: (0..items).map(|i| format!("sha256:x{i}")).collect(),
            }];
            let submit = Change::Submit {
                service: false,
                graph: graph.clone(),
                stamp: Default::default(),
                items: inputs.clone(),
            };
            assert!(keeper.take(submit).unwrap().is_ok());
            keeper.submissions.insert("loop".into(), 0);
            let data = Data {
                inputs,
                weights: vec![],
                reads: vec![vec![]; 2],
                graph: Some(graph),
                asks: vec![],
            };
            keeper.data.insert("loop".into(), data);
            keeper.refresh();
            let places = &keeper.pool.arrangement("loop").unwrap().places;
            let copies = [LAPTOP, LAPTOP_2, PHONE].map(Looped::device);
            let learner = Looped::device(("server", 0));
            assert_eq!(places, &[Place::Copies(copies.into()), Place::On(learner)]);
            Looped {
                keeper,
                temp,
                versioned,
            }
        }

        fn device((member, index): (&str, u32)) -> DeviceId {
            DeviceId {
                member: member.into(),
                index,
            }
        }

        /// The arrangement of the job, which nothing here moves, running or ended.
        fn arrangement(&self) -> u64 {
            let run = self.keeper.runs.get("loop");
            run.map_or(0, |run| run.arranged.unwrap())
        }

        /// The changes in the ledger, in order.
        fn written(&self) -> impl Iterator<Item = &Change> {
            let ledger = self.keeper.pool.ledger();
            ledger.entries.iter().map(|e| &e.change)
        }

        /// The results written too old, each its item, its version and the one current; and those
        /// taken, each its item and its member.
        fn judged(&self) -> Judged<'_> {
            let stale = self.written().filter_map(|c| match c {
                &Change::Stale {
                    item,
                    version,
                    current,
                    ..
                } => Some((item, version, current)),
                _ => None,
            });
            let taken = self.written().filter_map(|c| match c {
                Change::Result {
                    part, item, member, ..
                } if part == "rollout" => Some((*item, member.as_str())),
                _ => None,
            });
            (stale.collect(), taken.collect())
        }

        /// `copy` of `part` pulls, holding `holds`.
        fn pulls(&mut self, part: &str, copy: (&str, u32), holds: &[u64]) {
            let word = Control::Pull {
                job: "loop".into(),
                submission: 0,
                arrangement: self.arrangement(),
                part: part.into(),
                device: Looped::device(copy),
                holds: crate::placed::runs(holds),
                copy: 0,
            };
            self.keeper.pull(copy.0, Some(1), word);
        }

        /// A copy of `rollout` pulls, holding `holds`: the item each copy is given for it.
        fn pull(&mut self, copy: (&str, u32), holds: &[u64]) -> Vec<(String, u64)> {
            self.pulls("rollout", copy, holds);
            self.given()
        }

        /// The item each copy of `rollout` was given since it was last asked.
        fn given(&mut self) -> Vec<(String, u64)> {
            let given = |(_, word)| match word {
                Control::Given { device, items, .. } => {
                    assert_eq!(items.len(), 1);
                    assert_eq!(items[0][1], items[0][0] + 1);
                    (device.to_string(), items[0][0])
                }
                other => panic!("{other:?}"),
            };
            let answers = std::mem::take(&mut self.keeper.answers);
            answers.into_iter().map(given).collect()
        }

        /// How many items of `rollout` are free, and how many out to its copies.
        fn counts(&self) -> (usize, usize) {
            self.keeper.runs["loop"].queues["rollout"].counts()
        }

        /// The learner pulls, having run every step heard: the batches it is given for it.
        fn learner_pulls(&mut self) -> Vec<Vec<u64>> {
            let ran = self.keeper.runs["loop"].rollouts.learned();
            self.pulls("learn", ("server", 0), &Vec::from_iter(0..ran));
            self.batches()
        }

        /// The items of each batch the learner was given since it was last asked.
        fn batches(&mut self) -> Vec<Vec<u64>> {
            let given = std::mem::take(&mut self.keeper.rollouts.given);
            let items = |(_, word)| match word {
                Control::Given { items, .. } => {
                    items.iter().flat_map(|&[first, end]| first..end).collect()
                }
                other => panic!("{other:?}"),
            };
            given.into_iter().map(items).collect()
        }

        /// The last batch's blob: its results, each a number, and their versions.
        fn blob(&self) -> (Vec<f32>, Vec<u64>) {
            let batch = self.keeper.runs["loop"].rollouts.batches.last();
            let batch = batch.expect("a batch given");
            let path = self.temp.store().path(&batch.hash).expect("kept");
            let blob = std::fs::read(path).unwrap();
            let n = batch.items.len() as u64;
            let (results, versions) = crate::rollouts::read_batch(blob, n, 4).unwrap();
            let numbers = results.as_chunks().0.iter().map(|&b| f32::from_le_bytes(b));
            (numbers.collect(), versions)
        }

        /// Hears that `copy` ran `rollout` on `item`, begun under `version`.
        fn ran(&mut self, copy: (&str, u32), item: u64, version: u64) {
            let word = Control::Stepped {
                job: "loop".into(),
                part: "rollout".into(),
                item,
                device: Looped::device(copy),
                arrangement: self.arrangement(),
                // No two are alike, but one said twice, which is the same word.
                seconds: 0.1 + 1e-3 * version as f64 + 1e-6 * self.keeper.len() as f64,
                settled: true,
                copy: 0,
                sent: 0,
                version,
            };
            self.keeper.stepped(copy.0, word).unwrap();
        }

        /// Takes the result `value` that a copy on `member` made of `item`.
        fn made(&mut self, member: &str, item: u64, value: f32) {
            let bytes = value.to_le_bytes().to_vec();
            let tensor = mag_by::Tensor {
                from: "rollout".into(),
                to: Some("learn".into()),
                step: item,
                arrangement: self.arrangement(),
                dtype: Dtype::F32,
                shape: vec![1],
                bytes: 4,
            };
            self.comes(member, tensor, bytes);
        }

        /// Takes `tensor`, of `bytes`, from `member`.
        fn comes(&mut self, member: &str, tensor: mag_by::Tensor, bytes: Vec<u8>) {
            let arrived = Arrived {
                job: "loop".into(),
                submission: 0,
                arrangement: self.arrangement(),
                first_pending: 0,
                peer: member.into(),
                channel: 1,
                tensor,
                bytes,
            };
            self.keeper.result(arrived, Arc::default()).unwrap();
        }

        /// The learner's result of each item comes, and its state after its steps, `steps` of
        /// them: with every version in, the job is done.
        fn finishes(&mut self, items: u64, steps: u64) {
            let tensor = |step, dtype, bytes| mag_by::Tensor {
                from: "learn".into(),
                to: None,
                step,
                arrangement: self.arrangement(),
                dtype,
                shape: vec![1],
                bytes,
            };
            let results = (0..items).map(|item| (tensor(item, Dtype::F32, 4), vec![0; 4]));
            let state = (tensor(steps, Dtype::Bytes, 1), vec![0]);
            for (tensor, bytes) in Vec::from_iter(results.chain([state])) {
                self.comes("server", tensor, bytes);
            }
        }

        /// `copy` ran `rollout` on `item` under `version`, and its result came after it.
        fn runs(&mut self, copy: (&str, u32), item: u64, version: u64) {
            self.ran(copy, item, version);
            self.made(copy.0, item, version as f32);
        }

        /// Hears that the learner ran its step `step`, whose version has not come.
        fn learned(&mut self, step: u64) {
            self.learned_on(("server", 0), step);
        }

        /// Hears that the learner's part ran its step `step` on `device`, as the device's member
        /// says.
        fn learned_on(&mut self, device: (&str, u32), step: u64) {
            let word = Control::Stepped {
                job: "loop".into(),
                part: "learn".into(),
                item: step,
                device: Looped::device(device),
                arrangement: self.arrangement(),
                seconds: 1.0,
                settled: true,
                copy: 0,
                sent: 0,
                version: if self.versioned { step } else { 0 },
            };
            self.keeper.stepped(device.0, word).unwrap();
        }

        /// Takes the weight's versions up to `version`, as the learner's steps gave them.
        fn at_version(&mut self, version: u64) {
            for step in self.keeper.runs["loop"].rollouts.current()..version {
                let bytes = (step + 1).to_le_bytes().to_vec();
                (self.keeper.take_version("loop", "server", step, bytes)).unwrap();
            }
        }
    }

    /// The last item runs on the phone under version 0, and on the laptop, idle, under version 3.
    /// With 3 current the phone's result, 3 versions old, is too old, and the laptop's is not:
    /// each is so judged whatever the order the two steps and the two results are heard in.
    #[test]
    fn a_result_is_judged_by_the_step_of_the_member_that_made_it() {
        // The phone's result is held when the laptop's step is heard, or comes after it, before
        // its own step or after.
        for order in ["phone, laptop", "result between", "result first"] {
            let mut l = Looped::new("judged-by-its-step", 1, 2, true);
            assert_eq!(l.pull(PHONE, &[]), [("phone/0".into(), 0)], "{order}");
            l.at_version(3);
            assert_eq!(l.pull(LAPTOP, &[]), [("laptop/0".into(), 0)], "{order}");
            match order {
                "phone, laptop" => {
                    l.ran(PHONE, 0, 0);
                    l.made("phone", 0, 1.0);
                    l.ran(LAPTOP, 0, 3);
                }
                "result between" => {
                    l.ran(PHONE, 0, 0);
                    l.ran(LAPTOP, 0, 3);
                    l.made("phone", 0, 1.0);
                }
                _ => {
                    l.ran(LAPTOP, 0, 3);
                    l.made("phone", 0, 1.0);
                    l.ran(PHONE, 0, 0);
                }
            }
            assert_eq!(l.learner_pulls(), Vec::<Vec<u64>>::new(), "{order}");
            assert_eq!(l.judged(), (vec![(0, 0, 3)], vec![]), "{order}");
            l.made("laptop", 0, 2.0);
            assert_eq!(l.batches(), [vec![0]], "{order}");
            assert_eq!(
                l.judged(),
                (vec![(0, 0, 3)], vec![(0, "laptop")]),
                "{order}"
            );
        }
        // And the laptop's result, held, is not judged by the phone's step heard after it.
        let mut l = Looped::new("judged-by-its-step", 1, 2, true);
        l.pull(PHONE, &[]);
        l.at_version(3);
        l.pull(LAPTOP, &[]);
        l.ran(LAPTOP, 0, 3);
        l.made("laptop", 0, 2.0);
        l.ran(PHONE, 0, 0);
        assert_eq!(l.learner_pulls(), [vec![0]]);
        assert_eq!(l.judged(), (vec![], vec![(0, "laptop")]));
        // The phone's comes too late for a batch given: it is not taken again.
        l.made("phone", 0, 1.0);
        assert_eq!(l.judged(), (vec![], vec![(0, "laptop")]));
    }

    /// Two copies of one member are never both given an item: which of the two made a result, the
    /// result does not say, and they may run under versions of their own.
    #[test]
    fn a_member_s_second_copy_is_given_no_item_its_first_one_holds() {
        let mut l = Looped::new("one-member-twice", 1, 2, true);
        assert_eq!(l.pull(LAPTOP, &[]), [("laptop/0".into(), 0)]);
        assert_eq!(l.pull(LAPTOP_2, &[]), []);
        // The phone, idle too, takes it over.
        assert_eq!(l.pull(PHONE, &[]), [("phone/0".into(), 0)]);
        // Let go as too old, it is free, and goes to the copy whose pull waits.
        l.ran(LAPTOP, 0, 0);
        l.made("laptop", 0, 1.0);
        l.at_version(3);
        assert_eq!(l.learner_pulls(), Vec::<Vec<u64>>::new());
        assert_eq!(l.given(), [("laptop/1".into(), 0)]);
        l.ran(LAPTOP_2, 0, 3);
        l.made("laptop", 0, 2.0);
        assert_eq!(l.batches(), [vec![0]]);
        assert_eq!(l.judged(), (vec![(0, 0, 3)], vec![(0, "laptop")]));
    }

    /// A step that names a version not written is not recorded, and nothing says what its result
    /// was made under: that is not held, and its item is free again at once, whichever of the two
    /// comes first. The word said again, as after a channel cut, is no other step.
    #[test]
    fn a_result_whose_step_named_a_version_not_written_is_not_held_and_its_item_runs_again() {
        for step_first in [true, false] {
            let mut l = Looped::new("version-not-written", 1, 2, true);
            assert_eq!(l.learner_pulls(), Vec::<Vec<u64>>::new());
            assert_eq!(l.pull(PHONE, &[]), [("phone/0".into(), 0)]);
            let entries = l.keeper.len();
            if step_first {
                l.ran(PHONE, 0, 7);
                l.ran(PHONE, 0, 7);
                assert_eq!(l.counts(), (0, 1));
                l.made("phone", 0, 7.0);
            } else {
                l.made("phone", 0, 7.0);
                assert_eq!(l.counts(), (0, 1));
                l.ran(PHONE, 0, 7);
                l.ran(PHONE, 0, 7);
            }
            assert_eq!(l.counts(), (1, 0), "{step_first}");
            assert_eq!(l.keeper.len(), entries, "{step_first}");
            assert_eq!(l.batches(), Vec::<Vec<u64>>::new(), "{step_first}");
            // Its next run is judged by its own step.
            assert_eq!(l.pull(PHONE, &[]), [("phone/0".into(), 0)], "{step_first}");
            l.ran(PHONE, 0, 0);
            l.made("phone", 0, 0.0);
            assert_eq!(l.batches(), [vec![0]], "{step_first}");
            assert_eq!(l.judged(), (vec![], vec![(0, "phone")]), "{step_first}");
        }
    }

    /// A copy's next pull names the item it ran, as its result may be on the way still. Once that
    /// has come and is let go, too old, the item is free: were it taken as the copy's, it would
    /// be given to none, and with no other copy to take it over the loop would wait for ever.
    #[test]
    fn an_item_whose_result_was_let_go_is_not_held_by_the_copy_whose_pull_names_it() {
        let mut l = Looped::new("let-go-then-pulled", 1, 2, true);
        assert_eq!(l.learner_pulls(), Vec::<Vec<u64>>::new());
        assert_eq!(l.pull(PHONE, &[]), [("phone/0".into(), 0)]);
        l.at_version(3);
        l.ran(PHONE, 0, 0);
        l.made("phone", 0, 1.0);
        assert_eq!(l.judged(), (vec![(0, 0, 3)], vec![]));
        assert_eq!(l.pull(PHONE, &[0]), [("phone/0".into(), 0)]);
        // While the result is on its way, the item is the copy's, however often it is named: not
        // given again to it, and no more free for another.
        l.ran(PHONE, 0, 3);
        for _ in 0..3 {
            assert_eq!(l.pull(PHONE, &[0]), []);
            assert_eq!(l.counts(), (0, 1));
        }
        l.made("phone", 0, 2.0);
        assert_eq!(l.batches(), [vec![0]]);
    }

    /// A copy names an item it ran for as long as its result's count has not come to it: let go
    /// here meanwhile, the result, and the item run again by its member's other copy. The item is
    /// that one's alone, before its step is heard and after, when it is the member's that waits for
    /// a result: were it the first one's too, dropped by the other it would be given to neither.
    #[test]
    fn an_item_a_member_s_other_copy_runs_again_is_not_held_by_the_one_that_names_it() {
        let mut l = Looped::new("run-again-beside", 1, 2, true);
        assert_eq!(l.learner_pulls(), Vec::<Vec<u64>>::new());
        assert_eq!(l.pull(LAPTOP, &[]), [("laptop/0".into(), 0)]);
        l.at_version(3);
        l.runs(LAPTOP, 0, 0);
        assert_eq!(l.judged(), (vec![(0, 0, 3)], vec![]));
        assert_eq!(l.pull(LAPTOP_2, &[]), [("laptop/1".into(), 0)]);
        assert_eq!(l.pull(LAPTOP, &[0]), []);
        l.ran(LAPTOP_2, 0, 3);
        assert_eq!(l.pull(LAPTOP, &[0]), []);
        // It drops it, as if its program had begun again.
        assert_eq!(l.pull(LAPTOP_2, &[]), [("laptop/1".into(), 0)]);
    }

    /// A copy names an item in every pull until its result is counted to it, and the item may have
    /// left the queue long before: held for the learner, or taken by it. It is not out to the copy
    /// for that: the copy is idle, and at the end of the items takes over what another holds.
    #[test]
    fn a_copy_that_names_only_items_whose_results_are_here_is_idle() {
        let mut l = Looped::new("named-and-here", 3, 2, true);
        assert_eq!(l.learner_pulls(), Vec::<Vec<u64>>::new());
        assert_eq!(l.pull(PHONE, &[]), [("phone/0".into(), 0)]);
        assert_eq!(l.pull(LAPTOP, &[]), [("laptop/0".into(), 1)]);
        l.runs(PHONE, 0, 0);
        assert_eq!(l.pull(PHONE, &[0]), [("phone/0".into(), 2)]);
        l.runs(PHONE, 2, 0);
        // Taken by the learner, both.
        assert_eq!(l.batches(), [[0, 2]]);
        l.learned(0);
        l.at_version(1);
        assert_eq!(l.learner_pulls(), Vec::<Vec<u64>>::new());
        assert_eq!(l.counts(), (0, 1));
        assert_eq!(l.pull(PHONE, &[0, 2]), [("phone/0".into(), 1)]);
        assert_eq!(l.counts(), (0, 1));
        // Held for it.
        l.runs(PHONE, 1, 1);
        assert_eq!(l.batches(), [[1]]);
        assert_eq!(l.pull(PHONE, &[0, 1, 2]), []);
        assert_eq!(l.counts(), (0, 0));
    }

    /// So too where the result comes before its step, and has the bytes of one let go, as another
    /// run under the same version makes: the phone, slow to have version 3, runs the item under 0
    /// three times, and then under 3. Each result is its own step's, and no run is one too many.
    #[test]
    fn a_result_before_its_step_waits_for_it_whatever_its_bytes() {
        let mut l = Looped::new("alike", 1, 2, true);
        assert_eq!(l.learner_pulls(), Vec::<Vec<u64>>::new());
        assert_eq!(l.pull(PHONE, &[]), [("phone/0".into(), 0)]);
        l.at_version(3);
        for run in 1..=3 {
            l.made("phone", 0, 1.0);
            l.ran(PHONE, 0, 0);
            assert_eq!(l.judged(), (vec![(0, 0, 3); run], vec![]));
            assert_eq!(l.pull(PHONE, &[0]), [("phone/0".into(), 0)], "{run}");
        }
        l.made("phone", 0, 1.0);
        assert_eq!(l.batches(), Vec::<Vec<u64>>::new());
        l.ran(PHONE, 0, 3);
        assert_eq!(l.batches(), [vec![0]]);
        assert_eq!(l.blob(), (vec![1.0], vec![3]));
    }

    /// A batch is lost with the channel it was said on, its step then never heard: the learner,
    /// its member joined again, pulls again, and is given that batch and not the next, which it
    /// would take for that step's. Each step is then written with what it took.
    #[test]
    fn a_batch_whose_step_is_not_heard_is_given_again_to_a_learner_that_pulls_again() {
        let mut l = Looped::new("batch-again", 4, 2, true);
        for item in [1, 0, 2, 3] {
            l.runs(PHONE, item, 0);
        }
        assert_eq!(l.learner_pulls(), [[1, 0]]);
        let entries = l.keeper.len();
        for _ in 0..2 {
            assert_eq!(l.learner_pulls(), [[1, 0]]);
        }
        assert_eq!(l.keeper.len(), entries);
        l.learned(0);
        l.at_version(1);
        // Its pull was answered: it is given the next batch for its next one.
        assert_eq!(l.batches(), Vec::<Vec<u64>>::new());
        assert_eq!(l.learner_pulls(), [[2, 3]]);
        assert_eq!(l.learner_pulls(), [[2, 3]]);
        l.learned(1);
        let took = l.written().filter_map(|c| match c {
            Change::Step { part, took, .. } if part == "learn" => Some(took.clone()),
            _ => None,
        });
        assert_eq!(Vec::from_iter(took), [[1, 0], [2, 3]]);
    }

    /// A learner that says it ran no step after one was heard is a new one: its state is gone, and
    /// the job ends as failed. One of which no step was heard is given its batch again, though the
    /// version its step made came: that may have overtaken a pull said before the step.
    #[test]
    fn a_learner_that_pulls_having_run_fewer_steps_than_were_heard_ends_the_job_as_failed() {
        for known in ["nothing", "its version", "its step"] {
            let mut l = Looped::new("learner-again", 4, 1, true);
            l.runs(PHONE, 0, 0);
            assert_eq!(l.learner_pulls(), [[0]]);
            match known {
                "its step" => l.learned(0),
                "its version" => l.at_version(1),
                _ => {}
            }
            l.pulls("learn", ("server", 0), &[]);
            let Some(ended) = l.keeper.done.get("loop") else {
                assert_ne!(known, "its step");
                assert_eq!(l.batches(), [[0]], "{known}");
                // The step, heard after, is the one the version is of, and the loop goes on.
                l.at_version(1);
                l.learned(0);
                l.runs(PHONE, 1, 1);
                assert_eq!(l.learner_pulls(), [[1]], "{known}");
                continue;
            };
            assert_eq!(known, "its step");
            let failure = ended.failed.as_ref().expect("failed");
            assert_eq!((&*failure.part, &*failure.member), ("learn", "server"));
            assert!(failure.reason.contains("began again"), "{failure}");
            assert_eq!(l.batches(), Vec::<Vec<u64>>::new());
        }
    }

    /// The version the first step made came, and the step's word did not. A version said again as
    /// it was changes nothing: its member sends it until it is told that it came. With other bytes
    /// it is of a learner that began again and took the batch again, and the job ends as failed.
    #[test]
    fn a_version_given_again_with_other_bytes_ends_the_job_as_failed() {
        let mut l = Looped::new("version-again", 4, 1, true);
        l.runs(PHONE, 0, 0);
        assert_eq!(l.learner_pulls(), [[0]]);
        l.at_version(1);
        let entries = l.keeper.len();
        let mut give = |bytes: u64| {
            let bytes = bytes.to_le_bytes().to_vec();
            (l.keeper.take_version("loop", "server", 0, bytes)).unwrap();
            (l.keeper.len(), l.keeper.done.contains_key("loop"))
        };
        assert_eq!(give(1), (entries, false));
        assert_eq!(give(7), (entries + 1, true));
        let failure = l.keeper.done["loop"].failed.as_ref().expect("failed");
        assert_eq!((&*failure.part, failure.item), ("learn", Some(0)));
        assert!(failure.reason.contains("began again"), "{failure}");
    }

    /// The phone, which runs a copy and not the learner, says a pull and a step of the learner's
    /// part. The learner's own pull is held as it was, and given the batch once it is whole; and
    /// the step is not written, nor its batch taken as read: the learner's member, joining again,
    /// is given it again. Nor does a pull of the phone's that names no step end the job, as the
    /// learner's own would that had lost those it ran.
    #[test]
    fn a_pull_or_a_step_of_the_learner_s_said_by_another_member_changes_nothing() {
        let mut l = Looped::new("not-the-learner", 4, 2, true);
        assert_eq!(l.learner_pulls(), Vec::<Vec<u64>>::new());
        l.pulls("learn", PHONE, &[]);
        l.runs(LAPTOP, 0, 0);
        l.runs(LAPTOP, 1, 0);
        let to = |(_, word): &(_, Control)| match word {
            Control::Given { device, .. } => device.member.clone(),
            other => panic!("{other:?}"),
        };
        let given = &l.keeper.rollouts.given;
        assert_eq!(Vec::from_iter(given.iter().map(to)), ["server"]);
        assert_eq!(l.batches(), [[0, 1]]);
        let entries = l.keeper.len();
        l.learned_on(PHONE, 0);
        assert_eq!(l.keeper.len(), entries);
        assert_eq!(l.learner_pulls(), [[0, 1]]);
        l.learned(0);
        l.pulls("learn", PHONE, &[]);
        assert!(l.keeper.runs.contains_key("loop"));
        assert_eq!(l.batches(), Vec::<Vec<u64>>::new());
    }

    /// The learner's results are released to `outside`, and its state, computed from data kept at
    /// `owner` and released by nothing, is kept at `owner`.
    #[test]
    fn a_learner_s_state_is_kept_at_its_own_level_beside_a_released_result() {
        let mut l = Looped::new("state-level", 2, 2, false);
        let data = l.keeper.data.get_mut("loop").unwrap();
        let graph = data.graph.as_mut().unwrap();
        let result = (0..graph.edges.len())
            .find(|&k| {
                let edge = &graph.edges[k];
                edge.from == "learn" && edge.to.is_none() && !graph.is_state(k)
            })
            .unwrap();
        graph.edges[result].release = Some(Trust::Outside);
        l.runs(LAPTOP, 0, 0);
        l.runs(LAPTOP, 1, 0);
        assert_eq!(l.learner_pulls(), [[0, 1]]);
        l.learned(0);
        let tensor = |step, dtype, bytes| mag_by::Tensor {
            from: "learn".into(),
            to: None,
            step,
            arrangement: 0,
            dtype,
            shape: vec![1],
            bytes,
        };
        l.comes("server", tensor(0, Dtype::F32, 4), vec![7; 4]);
        l.comes("server", tensor(1, Dtype::Bytes, 1), vec![9]);
        let level = |bytes: &[u8]| l.keeper.levels.get(&crate::store::hash_of(bytes)).copied();
        assert_eq!(level(&[7; 4]), Some(Trust::Outside));
        assert_eq!(level(&[9]), Some(Trust::Owner));
    }

    /// The learner's member read a batch, and is then trusted below what the results in it are
    /// kept at: the job ends, and it is told to drop the batch's blob, as it is each result's.
    #[test]
    fn a_member_trusted_below_a_batch_s_results_is_told_to_drop_the_batch() {
        let mut l = Looped::new("batch-level", 4, 2, true);
        l.runs(LAPTOP, 0, 0);
        l.runs(LAPTOP, 1, 0);
        assert_eq!(l.learner_pulls(), [[0, 1]]);
        let run = &l.keeper.runs["loop"];
        let results = [0, 1].map(|item| run.results[&("rollout".to_string(), item)].hash.clone());
        let batch = run.rollouts.batches[0].hash.clone();
        let mut members = l.keeper.pool.describe().members.into_iter();
        let member = Member {
            trust: Trust::Outside,
            ..members.find(|m| m.name == "server").unwrap()
        };
        l.keeper.record(vec![Change::Report { member }]).unwrap();
        assert!(!l.keeper.runs.contains_key("loop"));
        let dropped = |hash: &String| {
            l.keeper.drops("server").iter().any(|word| match word {
                Control::Drop { blobs } => blobs.contains(hash),
                _ => false,
            })
        };
        assert!(results.iter().all(dropped));
        assert!(dropped(&batch));
    }

    /// A batch holds the version each of its results was made under, in its order: the step's
    /// that made it, as the ledger has it, of a batch that mixes them, of an item that ran on two
    /// members, and of one run again. Nothing in the result says it.
    #[test]
    fn a_batch_holds_the_version_the_ledger_has_for_the_step_that_made_each_result() {
        let mut l = Looped::new("batch-versions", 4, 2, true);
        // Item 0 runs on both: the laptop's result is held, under 1, and not the phone's.
        l.at_version(1);
        l.ran(PHONE, 0, 0);
        l.runs(LAPTOP, 0, 1);
        l.made("phone", 0, 100.0);
        l.runs(PHONE, 1, 0);
        l.runs(LAPTOP, 2, 1);
        l.at_version(3);
        // Item 1, 3 versions old, runs again.
        assert_eq!(l.learner_pulls(), [[0, 2]]);
        assert_eq!(l.blob(), (vec![1.0, 1.0], vec![1, 1]));
        l.learned(0);
        l.runs(LAPTOP, 1, 3);
        l.runs(PHONE, 3, 2);
        assert_eq!(l.learner_pulls(), [[3, 1]]);
        assert_eq!(l.blob(), (vec![2.0, 3.0], vec![2, 3]));
        assert_eq!(l.judged().0, [(1, 0, 3)]);
        // A loop with no versions says 0 of each.
        let mut l = Looped::new("batch-no-versions", 2, 2, false);
        l.runs(PHONE, 0, 0);
        l.runs(LAPTOP, 1, 0);
        assert_eq!(l.learner_pulls(), [[0, 1]]);
        assert_eq!(l.blob().1, [0, 0]);
    }

    /// The learner's pull comes before the version its last step made: no batch is given until
    /// that is written, and then one judged by it. Judged by the version before, the phone's
    /// result, 2 versions old then and 3 at the step that takes it, would be taken.
    #[test]
    fn a_learner_s_pull_waits_for_the_version_its_last_step_made() {
        let mut l = Looped::new("version-awaited", 8, 1, true);
        for step in 0..3 {
            l.at_version(step);
            l.runs(LAPTOP, step + 1, step);
            assert_eq!(l.learner_pulls(), [vec![step + 1]]);
            l.learned(step);
        }
        l.runs(PHONE, 0, 0);
        assert_eq!(l.learner_pulls(), Vec::<Vec<u64>>::new());
        assert!(
            l.judged().0.is_empty(),
            "judged before its version is written"
        );
        l.at_version(3);
        assert_eq!(l.batches(), Vec::<Vec<u64>>::new());
        assert_eq!(l.judged().0, [(0, 0, 3)]);
        // Run again within the bound, it is given to the pull, which waits still.
        l.runs(LAPTOP, 0, 3);
        assert_eq!(l.batches(), [vec![0]]);
        assert_eq!(l.judged().0.len(), 1);
    }

    /// The learner's member leaves after its step and before the version that step made has come:
    /// its state is gone with it, and the job ends as failed at once, its pull with it. The
    /// version coming after is of no job.
    #[test]
    fn a_learner_s_member_that_leaves_before_its_version_comes_ends_the_job_as_failed() {
        let mut l = Looped::new("version-lost", 2, 1, true);
        l.runs(PHONE, 0, 0);
        assert_eq!(l.learner_pulls(), [vec![0]]);
        l.learned(0);
        assert_eq!(l.learner_pulls(), Vec::<Vec<u64>>::new());
        let device = Looped::device(("server", 0));
        l.keeper.record(vec![Change::Leave { device }]).unwrap();
        let failure = l.keeper.done["loop"].failed.clone().expect("failed");
        assert_eq!((&*failure.part, &*failure.member), ("learn", "server"));
        assert!(!l.keeper.runs.contains_key("loop"));
        let entries = l.keeper.len();
        (l.keeper.take_version("loop", "server", 0, vec![1])).unwrap();
        assert_eq!((l.batches().len(), l.keeper.len()), (0, entries));
    }

    /// Every give of a version is written, so that whether a member was given one twice is read
    /// off the ledger, not promised by what writes it. No other blob's is, the submitted
    /// weight's, which is version 0, among them.
    #[test]
    fn each_time_a_member_is_given_a_version_it_is_written() {
        let mut l = Looped::new("versions-given", 2, 1, true);
        l.at_version(2);
        let versions = l.keeper.runs["loop"].rollouts.versions.clone();
        for (member, version) in [("phone", 0), ("phone", 2), ("laptop", 1), ("phone", 2)] {
            l.keeper.gave(member, "loop", &versions[version]);
        }
        l.keeper.gave("phone", "loop", "sha256:x0");
        let given = l.written().filter_map(|c| match c {
            Change::WeightsGiven {
                member, version, ..
            } => Some((member.as_str(), *version)),
            _ => None,
        });
        assert_eq!(
            Vec::from_iter(given),
            [("phone", 2), ("laptop", 1), ("phone", 2)]
        );
    }

    /// An item run again under a later version is another step, though the same copy ran it under
    /// the same arrangement in the same seconds; and one said again is not.
    #[test]
    fn a_step_run_again_under_a_later_version_is_recorded_again() {
        let mut l = Looped::new("again-later", 2, 1, true);
        l.at_version(1);
        for version in [0, 1, 1] {
            let word = Control::Stepped {
                job: "loop".into(),
                part: "rollout".into(),
                item: 0,
                device: Looped::device(PHONE),
                arrangement: l.arrangement(),
                seconds: 0.5,
                settled: true,
                copy: 0,
                sent: 0,
                version,
            };
            l.keeper.stepped("phone", word).unwrap();
        }
        let steps = l.written().filter_map(|c| match c {
            Change::Step { version, .. } => Some(*version),
            _ => None,
        });
        assert_eq!(Vec::from_iter(steps), [0, 1]);
        // Taken up from the ledger, both are known.
        let (runs, _) = runs_of(l.keeper.pool.ledger());
        assert_eq!(runs["loop"].recorded.len(), 2);
    }

    /// Of two versions that are the same bytes, and so one blob, a give of it names the later.
    #[test]
    fn a_blob_that_is_two_versions_is_given_as_the_later() {
        let mut l = Looped::new("one-blob-two-versions", 2, 1, true);
        l.at_version(2);
        let first = l.keeper.runs["loop"].rollouts.versions[1].clone();
        let bytes = 1u64.to_le_bytes().to_vec();
        l.keeper.take_version("loop", "server", 2, bytes).unwrap();
        assert_eq!(l.keeper.runs["loop"].rollouts.versions[3], first);
        l.keeper.gave("phone", "loop", &first);
        let given = l.written().filter_map(|c| match c {
            Change::WeightsGiven { version, .. } => Some(*version),
            _ => None,
        });
        assert_eq!(Vec::from_iter(given), [3]);
    }

    /// A member forgets the versions of a job once another of its name is placed on it, or none.
    /// It is told the version current after the word that places the job, and each job's anew:
    /// told before that word, or not told as the job before had come further, it would run its
    /// copies under the submitted weight, their results too old for ever.
    #[test]
    fn a_member_is_told_the_version_current_once_the_job_s_submission_is_placed_on_it() {
        let mut l = Looped::new("versions-told", 4, 1, true);
        l.at_version(3);
        let graph = crate::rollouts::tests::graph(1, true);
        let mut members = BTreeMap::from([(
            1,
            Attached {
                peer: Identity {
                    member: "phone".into(),
                    serial: vec![1],
                },
                sending: None,
                joined: Some(vec![Looped::device(PHONE)]),
                address: None,
                came_from: None,
                reached: None,
                told: None,
                steps: 0,
                recorded: 0,
                steps_at: VecDeque::new(),
                held: VecDeque::new(),
                gone: false,
                ahead: Vec::new(),
                versions: BTreeMap::new(),
            },
        )]);
        let placed = |members: &mut BTreeMap<u64, Attached>, submission| {
            let work = Work {
                submission,
                arrangement: submission,
                graph: graph.clone(),
                items: vec![],
                pending: vec![],
                service: false,
                interactive: vec![],
            };
            members.get_mut(&1).unwrap().told = Some(Placed {
                work: vec![work],
                ..Placed::default()
            });
        };
        let told = |members: &mut BTreeMap<u64, Attached>, keeper: &Keeper| {
            tell_versions(members, keeper);
            let held = std::mem::take(&mut members.get_mut(&1).unwrap().held);
            let version = |(_, held)| match held {
                Held::Word(Control::Weights { version, .. }, _) => version,
                _ => panic!("another word"),
            };
            Vec::from_iter(held.into_iter().map(version))
        };
        // It has joined, and is not told what is placed on it yet.
        assert_eq!(told(&mut members, &l.keeper), [0; 0]);
        placed(&mut members, 0);
        assert_eq!(told(&mut members, &l.keeper), [3]);
        assert_eq!(told(&mut members, &l.keeper), [0; 0]);
        l.at_version(4);
        assert_eq!(told(&mut members, &l.keeper), [4]);
        // Another job of the name, at its version 1.
        l.keeper.submissions.insert("loop".into(), 9);
        let versions = &mut l.keeper.runs.get_mut("loop").unwrap().rollouts.versions;
        versions.truncate(2);
        assert_eq!(told(&mut members, &l.keeper), [0; 0]);
        placed(&mut members, 9);
        assert_eq!(told(&mut members, &l.keeper), [1]);
        // And another, placed in the same pass of the coordinator's loop as it was submitted in.
        l.keeper.submissions.insert("loop".into(), 12);
        placed(&mut members, 12);
        assert_eq!(told(&mut members, &l.keeper), [1]);
        // Its copy leaves it: told anew if one comes again.
        assert!(members[&1].versions.contains_key("loop"));
        let device = Looped::device(PHONE);
        l.keeper.record(vec![Change::Leave { device }]).unwrap();
        assert_eq!(told(&mut members, &l.keeper), [0; 0]);
        assert!(!members[&1].versions.contains_key("loop"));
    }

    /// The last steps of a job that ended may be heard once another of its name was submitted.
    /// They are not that one's: a learner's would be written as having taken its batch.
    #[test]
    fn a_step_run_for_an_earlier_job_of_its_name_is_not_written_as_this_one_s() {
        let mut l = Looped::new("earlier-job", 2, 1, true);
        l.runs(PHONE, 0, 0);
        assert_eq!(l.learner_pulls(), [[0]]);
        let entries = l.keeper.len();
        l.keeper.submissions.insert("loop".into(), 1);
        l.learned(0);
        l.ran(PHONE, 1, 0);
        assert_eq!(l.keeper.len(), entries);
        assert!(l.keeper.runs["loop"].rollouts.steps.is_empty());
        l.keeper.submissions.insert("loop".into(), 0);
        l.learned(0);
        assert_eq!(l.keeper.len(), entries + 1);
    }

    /// A version the coordinator cannot keep is lost, as its sender is told it came: the job
    /// ends, and says so, where its learner's pull would wait for ever.
    #[test]
    fn a_version_the_coordinator_cannot_keep_ends_the_job_and_says_why() {
        let mut l = Looped::new("version-not-kept", 2, 1, true);
        l.runs(PHONE, 0, 0);
        assert_eq!(l.learner_pulls(), [vec![0]]);
        l.learned(0);
        // A directory stands where its blob would be kept.
        let hash = crate::store::hash_of(&1u64.to_le_bytes());
        let kept = l
            .temp
            .0
            .join("blobs")
            .join(&hash[crate::store::SHA256.len()..]);
        std::fs::create_dir(kept).unwrap();
        l.at_version(1);
        let failure = l.keeper.done["loop"].failed.clone().expect("failed");
        assert_eq!((&*failure.part, failure.item), ("learn", Some(0)));
        let why = "version 1 of its weight was not kept";
        assert!(failure.reason.contains(why), "{}", failure.reason);
    }

    /// A loop whose learner makes no versions waits for none: every batch is given to its pull,
    /// the results all of version 0, and each step of the learner is recorded with what it took.
    #[test]
    fn a_loop_whose_learner_gives_no_versions_runs_to_its_end() {
        let mut l = Looped::new("no-versions", 5, 2, false);
        for step in 0..3u64 {
            let items = Vec::from_iter(step * 2..(step * 2 + 2).min(5));
            assert_eq!(l.learner_pulls(), Vec::<Vec<u64>>::new());
            for &item in &items {
                l.runs(PHONE, item, 0);
            }
            assert_eq!(l.batches(), std::slice::from_ref(&items));
            l.learned(step);
            let took = l.written().filter_map(|c| match c {
                Change::Step {
                    part, item, took, ..
                } if part == "learn" => Some((*item, took.clone())),
                _ => None,
            });
            assert_eq!(took.last(), Some((step, items)));
        }
        assert!(l.judged().0.is_empty());
    }

    /// A step's word comes on another channel than what ends its job, and may come after it. It
    /// is written as one before it is, its seed and the items it took with it, however the job
    /// ended, and by a coordinator that took up the ledger since.
    #[test]
    fn a_step_heard_after_its_job_s_end_is_written_with_its_seed_and_what_it_took() {
        for end in ["done", "taken up", "failed", "lost"] {
            let mut l = Looped::new("step-after-the-end", 3, 2, true);
            assert_eq!(l.learner_pulls(), Vec::<Vec<u64>>::new());
            l.runs(PHONE, 0, 0);
            l.runs(PHONE, 1, 0);
            assert_eq!(l.batches(), [[0, 1]]);
            l.learned(0);
            l.at_version(1);
            assert_eq!(l.learner_pulls(), Vec::<Vec<u64>>::new());
            l.runs(PHONE, 2, 1);
            assert_eq!(l.batches(), [[2]]);
            // The learner's last step is not heard, nor a copy's that ran beside the phone's.
            match end {
                "failed" => {
                    let failure = Failure {
                        part: "learn".into(),
                        item: Some(1),
                        member: "server".into(),
                        reason: "as asked".into(),
                    };
                    l.keeper.end_failed("loop", failure).unwrap();
                }
                "lost" => {
                    let device = Looped::device(("server", 0));
                    l.keeper.record(vec![Change::Leave { device }]).unwrap();
                }
                _ => {
                    l.at_version(2);
                    l.finishes(3, 2);
                }
            }
            if end == "taken up" {
                (l.keeper.runs, l.keeper.done) = runs_of(l.keeper.pool.ledger());
            }
            assert!(!l.keeper.data.contains_key("loop"), "{end}");
            assert!(l.keeper.done.contains_key("loop"), "{end}");
            l.learned(1);
            l.ran(LAPTOP, 2, 1);
            let steps: Vec<_> = (l.written())
                .filter_map(|c| match c {
                    Change::Step {
                        part,
                        item,
                        version,
                        seed,
                        took,
                        ..
                    } => Some((part.as_str(), *item, *version, *seed, took.as_slice())),
                    _ => None,
                })
                .collect();
            let seed = |item| Some(mag_by::item_seed(7, item));
            let after = [
                ("learn", 1, 1, seed(1), &[2][..]),
                ("rollout", 2, 1, seed(2), &[]),
            ];
            assert_eq!(steps[steps.len() - 2..], after, "{end}");
        }
    }

    /// `tally`'s 50 items run on `laptop/0`, at a second a step; then `joins` offers `split`, the
    /// part that reads the weight of 100 GB, at 0.01 s, and `sum` at 10 s: the move of `split`
    /// would pay but for the fetch, and its fetch is asked ahead.
    fn tally_asked_ahead_of(temp: &Temp, joins: &str) -> Keeper {
        let member = |name: &str| Member {
            name: name.into(),
            trust: Trust::Owner,
            give_back_seconds: 5.0,
            units: None,
            fetch_bytes_per_second: None,
        };
        let offer = |member: &str, costs: &[(&str, f64)]| Offer {
            device: DeviceId {
                member: member.into(),
                index: 0,
            },
            backend: Backend::Cuda,
            memory_bytes: 16 << 30,
            tolerances: vec![mag_by::Tolerance::Exact, mag_by::Tolerance::F32],
            dtypes: vec![Dtype::F32],
            costs: (costs.iter())
                .map(|&(unit, seconds)| mag_by::Cost {
                    unit: mag_by::Unit {
                        name: unit.into(),
                        version: 1,
                    },
                    seconds_per_step: seconds,
                    band: 0.05,
                    estimate: false,
                })
                .collect(),
        };
        let pool = Pool::new(
            ["workstation", "laptop", "laptop2"].map(member).to_vec(),
            vec![offer("laptop", &[("split", 1.0), ("sum", 1.0)])],
        );
        let mut keeper = keeper_over(temp, pool);
        let submit = Change::Submit {
            service: false,
            graph: graph(
                Trust::Site,
                Some((b"w", 100_000_000_000, Trust::Site)),
                None,
            ),
            stamp: Default::default(),
            items: vec![InputItems {
                input: "numbers".into(),
                dtype: Dtype::F32,
                shape: vec![2],
                items: (0..50).map(|i| format!("sha256:{i:04}")).collect(),
            }],
        };
        assert!(keeper.take(submit).unwrap().is_ok());
        let join = Change::Join {
            member: None,
            offer: offer(joins, &[("split", 0.01), ("sum", 10.0)]),
        };
        assert!(keeper.take(join).unwrap().is_ok());
        let asked: Vec<&FetchAhead> = keeper.pool.fetching_ahead().collect();
        assert_eq!(asked.len(), 1, "{asked:?}");
        assert_eq!(asked[0].device.member, joins);
        keeper
    }

    #[test]
    fn a_fetch_ahead_of_its_own_device_is_answered_and_written_before_what_is_told_is_read() {
        let temp = Temp::new("own-ahead");
        let mut keeper = tally_asked_ahead_of(&temp, "workstation");
        let graph = keeper
            .pool
            .ledger()
            .entries
            .iter()
            .find_map(|e| match &e.change {
                Change::Submit { graph, .. } => Some(graph.clone()),
                _ => None,
            });
        keeper.data.insert(
            "tally".into(),
            Data {
                inputs: vec![],
                weights: vec![],
                reads: vec![],
                graph,
                asks: vec![],
            },
        );
        keeper.refresh();
        let was = keeper.pool.arranged("tally");
        assert_eq!(keeper.runs["tally"].arranged, was);
        let before = keeper.len();
        let need = keeper.answer_own_and_refresh().unwrap();
        // The answer is written, and the loop run on it moved `split` onto its device: what is
        // told waits for that entry, and the runs are read at the arrangement it made.
        assert_ne!(keeper.pool.arranged("tally"), was);
        assert_eq!(keeper.runs["tally"].arranged, keeper.pool.arranged("tally"));
        assert_eq!(keeper.pool.fetching_ahead().count(), 0);
        assert_eq!(need, keeper.len());
        assert!(need > before);
        let entries = &keeper.pool.ledger().entries;
        assert!(
            matches!(&entries[before].change, Change::Fetched { device, .. }
                if device.member == "workstation"),
            "{:?}",
            entries[before]
        );
        let place = &keeper.pool.arrangement("tally").unwrap().places[0];
        assert!(
            matches!(place, Place::On(d) if d.member == "workstation"),
            "{place:?}"
        );
    }

    #[test]
    fn a_word_that_it_fetched_ahead_is_taken_of_its_member_alone_and_only_for_the_blobs_asked() {
        let temp = Temp::new("said-ahead");
        let mut keeper = tally_asked_ahead_of(&temp, "laptop2");
        let device = DeviceId {
            member: "laptop2".into(),
            index: 0,
        };
        let w = crate::store::hash_of(b"w");
        let other = || "sha256:other".to_string();
        let before = keeper.len();
        // Another member's word of the device, and a word naming no blob asked: not taken.
        keeper
            .fetched("laptop", device.clone(), vec![w.clone()])
            .unwrap();
        keeper
            .fetched("laptop2", device.clone(), vec![other()])
            .unwrap();
        assert_eq!(keeper.len(), before);
        assert_eq!(keeper.pool.fetching_ahead().count(), 1);
        // Its own word: taken, of the blobs asked alone.
        (keeper.fetched("laptop2", device.clone(), vec![other(), w.clone()])).unwrap();
        let entries = &keeper.pool.ledger().entries;
        assert_eq!(
            entries[before].change,
            Change::Fetched {
                device,
                blobs: vec![w]
            }
        );
        assert_eq!(keeper.pool.fetching_ahead().count(), 0);
    }

    /// `tally`'s one part shares its four items between a copy on the laptop and one on the phone,
    /// each holding one, as the phone leaves and the server joins. The queue made under each
    /// arrangement gives the item the phone held again, and never the one the laptop holds, whose
    /// copy runs on: to nobody while an item is free, and to the laptop only once its pull, begun
    /// again with its program, names it no more.
    #[test]
    fn an_arrangement_s_queue_gives_nobody_what_a_copy_that_stays_holds() {
        let temp = Temp::new("stays");
        let device = |member: &str| DeviceId {
            member: member.into(),
            index: 0,
        };
        let member = |name: &str| Member {
            name: name.into(),
            trust: Trust::Owner,
            give_back_seconds: 5.0,
            units: None,
            fetch_bytes_per_second: None,
        };
        let offer = |member: &str| Offer {
            device: device(member),
            backend: Backend::Cuda,
            memory_bytes: 1 << 30,
            tolerances: vec![mag_by::Tolerance::Exact],
            dtypes: vec![Dtype::F32],
            costs: vec![mag_by::Cost {
                unit: mag_by::Unit {
                    name: "split".into(),
                    version: 1,
                },
                seconds_per_step: 1.0,
                band: 0.05,
                estimate: false,
            }],
        };
        let mut graph = graph(Trust::Site, None, None);
        graph.parts.truncate(1);
        graph.parts[0].mark = mag_by::Mark::Replicable;
        graph.edges.truncate(2);
        graph.edges[1].to = None;
        graph.check().unwrap();
        let items = vec![InputItems {
            input: "numbers".into(),
            dtype: Dtype::F32,
            shape: vec![2],
            items: (0..4).map(|i| format!("sha256:{i:04}")).collect(),
        }];
        let pool = Pool::new(
            ["laptop", "phone", "server"].map(member).to_vec(),
            ["laptop", "phone"].map(offer).to_vec(),
        );
        let mut keeper = keeper_over(&temp, pool);
        let submit = Change::Submit {
            service: false,
            graph: graph.clone(),
            stamp: Default::default(),
            items: items.clone(),
        };
        assert!(keeper.take(submit).unwrap().is_ok());
        keeper.data.insert(
            "tally".into(),
            Data {
                inputs: items,
                weights: vec![],
                reads: vec![],
                graph: Some(graph),
                asks: vec![],
            },
        );
        keeper.submissions.insert("tally".into(), 1);
        keeper.refresh();
        // `member`'s copy pulls, holding `holds`, under the arrangement now: what it is given.
        let pull = |keeper: &mut Keeper, member: &str, holds: &[u64]| -> Vec<u64> {
            let word = Control::Pull {
                job: "tally".into(),
                submission: 1,
                arrangement: keeper.pool.arranged("tally").unwrap(),
                part: "split".into(),
                device: device(member),
                copy: 0,
                holds: crate::placed::runs(holds),
            };
            keeper.pull(member, Some(1), word);
            (keeper.answers.drain(..))
                .flat_map(|(_, word)| match word {
                    Control::Given { items, .. } => items,
                    word => panic!("{word:?}"),
                })
                .flat_map(|[first, end]| first..end)
                .collect()
        };
        assert_eq!(pull(&mut keeper, "laptop", &[]), [0]);
        assert_eq!(pull(&mut keeper, "phone", &[]), [1]);
        let before = keeper.pool.arranged("tally");
        let leave = Change::Leave {
            device: device("phone"),
        };
        keeper.record(vec![leave]).unwrap();
        keeper.refresh();
        assert_ne!(keeper.pool.arranged("tally"), before);
        assert_eq!(keeper.runs["tally"].queues["split"].counts(), (3, 1));
        let join = Change::Join {
            member: None,
            offer: offer("server"),
        };
        keeper.record(vec![join]).unwrap();
        keeper.refresh();
        assert_eq!(keeper.runs["tally"].queues["split"].counts(), (3, 1));
        assert_eq!(pull(&mut keeper, "server", &[]), [1]);
        // The laptop's copy, that ends the item, says so in its pull, and is given another.
        assert_eq!(pull(&mut keeper, "laptop", &[0]), [2]);
        // Its program begun again, it holds nothing: item 0 is free again, and 2.
        assert_eq!(pull(&mut keeper, "laptop", &[]), [0]);
        assert_eq!(pull(&mut keeper, "server", &[1]), [2]);
    }

    /// A learner's failure ends its job, said under the arrangement now or, as a copy's member
    /// leaves, under the one before, which its runner ran on through; and at its step, whose number
    /// may be no pending item's. From a member that does not run it, it ends nothing.
    #[test]
    fn a_learner_s_failure_ends_its_job_under_whichever_arrangement_it_was_said() {
        let member = |name: &str| Member {
            name: name.into(),
            trust: Trust::Owner,
            give_back_seconds: 5.0,
            units: None,
            fetch_bytes_per_second: None,
        };
        let device = |member: &str| DeviceId {
            member: member.into(),
            index: 0,
        };
        let offer = |(member, memory_bytes): (&str, u64)| Offer {
            device: device(member),
            backend: Backend::Cuda,
            memory_bytes,
            tolerances: vec![mag_by::Tolerance::F32],
            dtypes: vec![Dtype::F32],
            costs: vec![],
        };
        let part = |name: &str, mark: &str, memory: u64| {
            serde_json::json!({
                "name": name, "unit": { "name": name, "version": 1 }, "mark": mark,
                "step": "item", "memory_bytes": memory, "weights": [], "tolerance": "f32"
            })
        };
        let graph = serde_json::json!({
            "format": "mag-graph",
            "version": 4,
            "job": { "name": "loop", "priority": 1 },
            "inputs": [{ "name": "x", "bytes": 4, "keep": "site" }],
            "parts": [part("roll", "replicable", 1 << 20), part("learn", "atomic", 1 << 30)],
            "chains": [],
            "edges": [
                { "from": "x", "to": "roll", "dtype": "f32", "bytes": 4 },
                { "from": "roll", "to": "learn", "dtype": "f32", "bytes": 4, "take": 2 },
                { "from": "learn", "dtype": "bytes", "bytes": 0 },
                { "from": "learn", "dtype": "f32", "bytes": 4 }
            ]
        });
        let graph = Graph::from_json(&graph.to_string()).unwrap();
        let items = vec![InputItems {
            input: "x".into(),
            dtype: Dtype::F32,
            shape: vec![1],
            items: (0..4).map(|i| format!("sha256:{i:04}")).collect(),
        }];
        for late in [false, true] {
            let temp = Temp::new(&format!("learner-fails-{late}"));
            let pool = Pool::new(
                ["laptop", "phone", "server"].map(member).to_vec(),
                [("laptop", 1 << 30), ("phone", 1 << 28), ("server", 1 << 28)]
                    .map(offer)
                    .to_vec(),
            );
            let mut keeper = keeper_over(&temp, pool);
            let submit = Change::Submit {
                service: false,
                graph: graph.clone(),
                stamp: Default::default(),
                items: items.clone(),
            };
            assert!(keeper.take(submit).unwrap().is_ok());
            keeper.data.insert(
                "loop".into(),
                Data {
                    inputs: items.clone(),
                    graph: Some(graph.clone()),
                    ..Data::default()
                },
            );
            keeper.submissions.insert("loop".into(), 1);
            keeper.refresh();
            assert!(keeper.makes("loop", "learn", "laptop"));
            let said = |keeper: &Keeper| Control::Failed {
                job: "loop".into(),
                submission: 1,
                part: "learn".into(),
                places: keeper.pool.arrangement("loop").unwrap().places.clone(),
                arrangement: keeper.pool.arranged("loop"),
                item: Some(9),
                reason: "a test's".into(),
            };
            let before = said(&keeper);
            let leave = Change::Leave {
                device: device("phone"),
            };
            keeper.record(vec![leave]).unwrap();
            keeper.refresh();
            let now = said(&keeper);
            assert_ne!(before, now);
            let word = if late { before } else { now };
            keeper.failed("server", word.clone()).unwrap();
            assert!(keeper.runs.contains_key("loop"));
            keeper.failed("laptop", word).unwrap();
            assert!(!keeper.runs.contains_key("loop"), "late: {late}");
            let failure = keeper.done["loop"].failed.as_ref().unwrap();
            assert_eq!((failure.part.as_str(), failure.item), ("learn", Some(9)));
        }
    }
}
