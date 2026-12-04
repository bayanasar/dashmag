//! What is placed on a member, as the coordinator last said it (`mag_by::Control::Placed`), and
//! which member may open which job's channel to it.
//!
//! The coordinator works out, for each member, every job with a part on that member's devices and
//! the other members that hold that job's parts ([`Placed::of`]), and says it whenever it
//! changes. With it, the blobs that member's parts read and who holds them, and the blobs it holds
//! and whose parts read them: the coordinator, holding a job's data, takes the channels of the
//! job's readers though it runs no part of it. A member takes a channel for a job only from a
//! member the coordinator announced as holding a part of that job, on the certificate it joined on
//! ([`Placed::may_open`]): a channel for a job not placed here, from a member that holds none of
//! its parts, or on another certificate of that member, is refused, whatever the dialling end says.
//!
//! On a channel taken ([`answer`]) the member that opened it asks for blobs this member holds for
//! it, each given only as [`Placed::may_give`] allows, or sends what an edge of the job carries to
//! a part placed here, or a result to the coordinator, each taken only as [`Placed::may_receive`]
//! allows, and answers each tensor taken with the count taken so far (`mag_by::Taken`). Whatever
//! is not allowed is refused: the member says why before it closes the channel (`mag_by::Refused`),
//! and whether a word from the coordinator could lift it ([`NotReceived`]). The dialling end sends
//! again what was not counted, unless no word lifts the refusal: then its part fails
//! ([`crate::outbox`]).
//!
//! A member sends what an edge carries only to a member announced at the edge's level or above
//! ([`Placed::may_send`]), as a holder gives a blob only to a reader announced at the blob's: both
//! are [`Placed::trusted`].

use std::collections::BTreeSet;
use std::fmt;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use mag_by::{
    Announced, Arrangement, Blob, CONTROL, Control, Description, DeviceId, Edge, Fetch, Holding,
    ItemsHeld, Place, Refused, Taken, Tensor, Trust, Work, WorkTold,
};

use crate::member::say;
use crate::store::Store;
use crate::{
    Channel, ChannelEnd, Identity, Link, LinkError, Receiver, Sender, TlsChannel, TlsLink,
    TlsReceiver,
};

/// What is placed on one member: every job with a part on its devices or a blob it holds for
/// one, where each part of it is, the other members that hold those jobs' parts or the blobs its
/// parts read, as far as the coordinator can announce them, and those blobs; and each of those
/// jobs' work, for a job whose data the coordinator holds. The coordinator, holding the data and
/// taking the results, is placed every job with a part on some member.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Placed {
    pub jobs: Vec<Arrangement>,
    pub peers: Vec<Announced>,
    /// The blobs its parts read that `holder` holds, and those it holds that others' parts read.
    pub blobs: Vec<Holding>,
    pub work: Vec<Work>,
}

impl Placed {
    /// What is placed on `member` in `pool`. `announce` gives the members the coordinator can
    /// announce, where each answers, the serial it joined on and its trust; a member that holds a
    /// part but is not attached now (gone, within its grace) is left out of `peers` until it
    /// joins again. `reads` gives the blobs a job's part reads, by the part's index in the graph,
    /// and `holder` is the member that holds them all, the coordinator: a part on it reads them
    /// where they are, and needs no `Holding`. `work` gives a job's work, if the coordinator
    /// holds its data: a member told a job's work is told of `holder` too, which takes its
    /// results.
    pub fn of(
        member: &str,
        pool: &Description,
        announce: impl Fn(&str) -> Option<Announced>,
        reads: impl Fn(&str, usize) -> Vec<Blob>,
        holder: &str,
        work: impl Fn(&str) -> Option<Work>,
    ) -> Placed {
        let mut blobs = Vec::new();
        for arrangement in pool.jobs.iter().map(|held| &held.arrangement) {
            for (part, place) in arrangement.places.iter().enumerate() {
                let mut readers: Vec<&str> = devices(place).map(|d| d.member.as_str()).collect();
                // A member holding two copies is told once: `blobs` is deduplicated below.
                readers.retain(|r| *r != holder && (*r == member || holder == member));
                if readers.is_empty() {
                    continue;
                }
                for blob in reads(&arrangement.job, part) {
                    for reader in &readers {
                        blobs.push(Holding {
                            job: arrangement.job.clone(),
                            hash: blob.hash.clone(),
                            bytes: blob.bytes,
                            keep: blob.keep,
                            holder: holder.into(),
                            reader: (*reader).into(),
                        });
                    }
                }
            }
        }
        blobs.sort();
        blobs.dedup();
        let jobs: Vec<Arrangement> = pool
            .jobs
            .iter()
            .map(|held| &held.arrangement)
            .filter(|a| {
                holders(a).any(|m| m == member)
                    || (member == holder && holders(a).next().is_some())
                    || blobs.iter().any(|b| b.job == a.job && b.holder == member)
            })
            .cloned()
            .collect();
        let mut others: Vec<&str> = jobs
            .iter()
            .flat_map(holders)
            .chain(
                blobs
                    .iter()
                    .flat_map(|b| [b.holder.as_str(), b.reader.as_str()]),
            )
            .filter(|m| *m != member)
            .collect();
        let work: Vec<Work> = jobs.iter().filter_map(|a| work(&a.job)).collect();
        // A member running a job's parts sends its results to the holder.
        if !work.is_empty() && holder != member {
            others.push(holder);
        }
        others.sort_unstable();
        others.dedup();
        let peers = others.into_iter().filter_map(announce).collect();
        Placed {
            jobs,
            peers,
            blobs,
            work,
        }
    }

    /// The word that says this on a channel whose last word said `before`, `None` if none was
    /// said on it: a whole input's items held for a reader as one [`ItemsHeld`], a job's pending
    /// items as runs, and its items only if `before` held no work of the same submission.
    pub fn word(&self, before: Option<&Placed>) -> Control {
        let all: BTreeSet<&Holding> = self.blobs.iter().collect();
        let mut covered: BTreeSet<Holding> = BTreeSet::new();
        let mut items_held = Vec::new();
        let ways: BTreeSet<(&str, &str, &str)> = self
            .blobs
            .iter()
            .map(|b| (b.job.as_str(), b.holder.as_str(), b.reader.as_str()))
            .collect();
        for (job, holder, reader) in ways {
            let Some(work) = self.work(job) else {
                continue;
            };
            for items in work.items.iter().filter(|i| !i.items.is_empty()) {
                let Some(input) = work.graph.inputs.iter().find(|i| i.name == items.input) else {
                    continue;
                };
                let held: Vec<Holding> = items
                    .items
                    .iter()
                    .map(|hash| Holding {
                        job: job.into(),
                        hash: hash.clone(),
                        bytes: input.bytes,
                        keep: input.keep,
                        holder: holder.into(),
                        reader: reader.into(),
                    })
                    .collect();
                if held.iter().all(|h| all.contains(h)) {
                    covered.extend(held);
                    items_held.push(ItemsHeld {
                        job: job.into(),
                        input: input.name.clone(),
                        holder: holder.into(),
                        reader: reader.into(),
                    });
                }
            }
        }
        let told_before = |w: &Work| {
            before
                .and_then(|b| b.work(&w.graph.job.name))
                .is_some_and(|b| b.submission == w.submission && b.items == w.items)
        };
        Control::Placed {
            jobs: self.jobs.clone(),
            peers: self.peers.clone(),
            blobs: self
                .blobs
                .iter()
                .filter(|b| !covered.contains(*b))
                .cloned()
                .collect(),
            items_held,
            work: self
                .work
                .iter()
                .map(|w| WorkTold {
                    submission: w.submission,
                    graph: w.graph.clone(),
                    items: (!told_before(w)).then(|| w.items.clone()),
                    pending: runs(&w.pending),
                })
                .collect(),
        }
    }

    /// What a [`Control::Placed`] says, on a channel whose last word said `before`: the work's
    /// items and pending items, and the blobs held, each whole, the blobs in order. Refused, with
    /// why, if a work comes without items that `before` does not give for its submission, or
    /// names a run past its items or not after the run before it, or an input held that its work
    /// does not have.
    pub fn from_word(
        jobs: Vec<Arrangement>,
        peers: Vec<Announced>,
        mut blobs: Vec<Holding>,
        items_held: Vec<ItemsHeld>,
        work: Vec<WorkTold>,
        before: &Placed,
    ) -> Result<Placed, String> {
        let work = work
            .into_iter()
            .map(|w| {
                let name = &w.graph.job.name;
                let items = match w.items {
                    Some(items) => items,
                    None => before
                        .work(name)
                        .filter(|b| b.submission == w.submission)
                        .map(|b| b.items.clone())
                        .ok_or_else(|| {
                            format!(
                                "the work of `{name}` came without its items, and no word before \
                                 gave them"
                            )
                        })?,
                };
                let count = items.first().map_or(0, |i| i.items.len() as u64);
                let mut pending = Vec::new();
                for &[first, end] in &w.pending {
                    if first > end || end > count {
                        return Err(format!(
                            "the work of `{name}` has the pending run [{first}, {end}) of its \
                             {count} items"
                        ));
                    }
                    // In order, each after the one before: so a member finds an item among them
                    // by halving.
                    if first < end && pending.last().is_some_and(|&last| first <= last) {
                        return Err(format!(
                            "the work of `{name}` has the pending run [{first}, {end}) after one \
                             that ends past {first}"
                        ));
                    }
                    pending.extend(first..end);
                }
                Ok(Work {
                    submission: w.submission,
                    graph: w.graph,
                    items,
                    pending,
                })
            })
            .collect::<Result<Vec<Work>, String>>()?;
        for held in items_held {
            let found = work
                .iter()
                .find(|w| w.graph.job.name == held.job)
                .and_then(|w| {
                    let input = w.graph.inputs.iter().find(|i| i.name == held.input)?;
                    let items = w.items.iter().find(|i| i.input == held.input)?;
                    Some((input, items))
                });
            let Some((input, items)) = found else {
                return Err(format!(
                    "the items of `{}`'s input `{}` are held, and its work has no such input",
                    held.job, held.input
                ));
            };
            blobs.extend(items.items.iter().map(|hash| Holding {
                job: held.job.clone(),
                hash: hash.clone(),
                bytes: input.bytes,
                keep: input.keep,
                holder: held.holder.clone(),
                reader: held.reader.clone(),
            }));
        }
        blobs.sort();
        blobs.dedup();
        Ok(Placed {
            jobs,
            peers,
            blobs,
            work,
        })
    }

    /// Which submission of `job` its work here is for ([`Work::submission`]), if it has work here.
    pub(crate) fn submission(&self, job: &str) -> Option<u64> {
        self.work(job).map(|w| w.submission)
    }

    /// Whether `peer` may open a channel for `job` to this member: the job is placed here, the
    /// peer holds a part of it, and it is the certificate the peer joined on.
    pub fn may_open(&self, peer: &Identity, job: &str) -> Result<(), NotTaken> {
        if job == CONTROL {
            return Err(NotTaken::Control);
        }
        let Some(arrangement) = self.jobs.iter().find(|a| a.job == job) else {
            return Err(NotTaken::NotPlaced);
        };
        if !holders(arrangement).any(|m| m == peer.member) {
            return Err(NotTaken::HoldsNoPart);
        }
        let Some(announced) = self.peers.iter().find(|p| p.member == peer.member) else {
            return Err(NotTaken::NotAnnounced);
        };
        if announced.serial != peer.serial_hex() {
            return Err(NotTaken::OtherCertificate {
                announced: announced.serial.clone(),
            });
        }
        Ok(())
    }
}

impl Placed {
    /// Whether `me`, holding blobs, gives `peer` the blob `hash` for `job`: the holding that names
    /// `peer` its reader there, announced at the blob's `keep` or above; or why not, in words.
    pub fn may_give(
        &self,
        me: &str,
        peer: &Identity,
        job: &str,
        hash: &str,
    ) -> Result<&Holding, String> {
        let holding = self
            .blobs
            .iter()
            .find(|b| b.job == job && b.hash == hash && b.holder == me && b.reader == peer.member)
            .ok_or_else(|| {
                format!(
                    "`{}` is not named a reader of {hash} for the job `{job}` here",
                    peer.member
                )
            })?;
        self.trusted(&peer.member, holding.keep, "the blob's")?;
        Ok(holding)
    }

    /// Whether `member` is announced at `keep` or above: the one check by which a holder gives a
    /// blob and a member sends what an edge carries. `whose` names the level, for the reason.
    pub fn trusted(&self, member: &str, keep: Trust, whose: &str) -> Result<&Announced, String> {
        let announced = self
            .peers
            .iter()
            .find(|p| p.member == member)
            .ok_or_else(|| format!("`{member}` is not announced"))?;
        if announced.trust < keep {
            return Err(format!(
                "`{member}` is announced at `{}`, below {whose} `{keep}`",
                announced.trust
            ));
        }
        Ok(announced)
    }

    /// The work of `job`, if it is placed here and its data held.
    pub fn work(&self, job: &str) -> Option<&Work> {
        self.work.iter().find(|w| w.graph.job.name == job)
    }

    /// The arrangement of `job`, if it is placed here.
    pub fn arrangement(&self, job: &str) -> Option<&Arrangement> {
        self.jobs.iter().find(|a| a.job == job)
    }

    /// The member that runs the part `part` of `job`: the member of its device, or of its first
    /// copy's; `None` while it waits, or if no such part is placed here.
    pub fn runs(&self, job: &str, part: &str) -> Option<&str> {
        let work = self.work(job)?;
        let index = work.graph.parts.iter().position(|p| p.name == part)?;
        runs_on(self.arrangement(job)?.places.get(index)?)
    }

    /// Where `me`, running a part of `job`, sends what the edge `edge` carries: to the member
    /// that runs the part it enters, or for a result to `coordinator`; and whether it may, that
    /// member being itself or announced at the edge's level or above ([`Placed::trusted`]). The
    /// member, or why not.
    pub fn may_send<'a>(
        &'a self,
        me: &'a str,
        coordinator: &'a str,
        job: &str,
        edge: usize,
    ) -> Result<&'a str, String> {
        let to = self.goes_to(coordinator, job, edge)?;
        if to == me {
            return Ok(to);
        }
        let work = self
            .work(job)
            .ok_or_else(|| format!("the job `{job}` has no work here"))?;
        let keep = work
            .graph
            .keeps()
            .map_err(|e| format!("the graph of `{job}` is refused: {e}"))?
            .edges[edge];
        self.trusted(to, keep, "the edge's")?;
        Ok(to)
    }

    /// The member what the edge `edge` of `job` carries goes to, whoever sends it: the member that
    /// runs the part it enters, or for a result `coordinator`. Or why it goes to none: the job has
    /// no work here, no such edge, or its part waits. Whether it may be sent there is
    /// [`Placed::may_send`]'s.
    pub fn goes_to<'a>(
        &'a self,
        coordinator: &'a str,
        job: &str,
        edge: usize,
    ) -> Result<&'a str, String> {
        let work = self
            .work(job)
            .ok_or_else(|| format!("the job `{job}` has no work here"))?;
        let e = work
            .graph
            .edges
            .get(edge)
            .ok_or_else(|| format!("the job `{job}` has no edge {edge}"))?;
        match &e.to {
            Some(part) => self
                .runs(job, part)
                .ok_or_else(|| format!("the part `{part}` of `{job}` waits")),
            None => Ok(coordinator),
        }
    }

    /// Whether `me` takes `tensor` from `peer` on the job `job`'s channel: it is what an edge of
    /// the job carries from a part `peer` runs, at an item of the job, of the edge's dtype and
    /// size, and it enters a part `me` runs, or, for a result, `results` says `me` takes the
    /// job's results. The edge, or why not, and whether a word from the coordinator could lift it
    /// ([`NotReceived`]).
    pub fn may_receive(
        &self,
        me: &str,
        peer: &str,
        job: &str,
        tensor: &Tensor,
        results: bool,
    ) -> Result<&Edge, NotReceived> {
        let work = self
            .work(job)
            .ok_or_else(|| NotReceived::until_told(format!("the job `{job}` has no work here")))?;
        let edge = work
            .graph
            .edges
            .iter()
            .find(|e| e.from == tensor.from && e.to == tensor.to)
            .ok_or_else(|| {
                NotReceived::for_good(format!(
                    "the job `{job}` has no edge from `{}` to {}",
                    tensor.from,
                    to_name(tensor.to.as_deref())
                ))
            })?;
        if !work.graph.parts.iter().any(|p| p.name == tensor.from) {
            return Err(NotReceived::for_good(format!(
                "`{}` is an input of `{job}`, which no member sends",
                tensor.from
            )));
        }
        if self.runs(job, &tensor.from) != Some(peer) {
            return Err(NotReceived::until_told(format!(
                "`{peer}` does not run the part `{}`",
                tensor.from
            )));
        }
        match &tensor.to {
            Some(part) if self.runs(job, part) != Some(me) => {
                return Err(NotReceived::until_told(format!(
                    "this member does not run the part `{part}`"
                )));
            }
            None if !results => {
                return Err(NotReceived::for_good("this member takes no job's results"));
            }
            _ => {}
        }
        let items = work.items.first().map_or(0, |i| i.items.len()) as u64;
        if tensor.step >= items {
            return Err(NotReceived::for_good(format!(
                "its step is {}, and the job has {items} items",
                tensor.step
            )));
        }
        if tensor.dtype != edge.dtype || tensor.bytes != edge.bytes {
            return Err(NotReceived::for_good(format!(
                "it is {:?} of {} bytes, and the edge carries {:?} of {}",
                tensor.dtype, tensor.bytes, edge.dtype, edge.bytes
            )));
        }
        if !crate::tensors::fills(tensor.dtype, &tensor.shape, tensor.bytes) {
            return Err(NotReceived::for_good(format!(
                "its shape is {:?}, and a {:?} tensor of that shape is not {} bytes",
                tensor.shape, tensor.dtype, tensor.bytes
            )));
        }
        Ok(edge)
    }
}

/// Why a member does not take a tensor sent to it, and whether a word from the coordinator could
/// lift it: `until_told` for what it refuses on what is placed on it, the job not placed here,
/// the part the tensor enters not run here, or the sender not running the part it names. Said to
/// the sender before the channel closes ([`mag_by::Refused`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NotReceived {
    pub reason: String,
    pub until_told: bool,
}

impl NotReceived {
    fn until_told(reason: impl Into<String>) -> NotReceived {
        NotReceived {
            reason: reason.into(),
            until_told: true,
        }
    }

    fn for_good(reason: impl Into<String>) -> NotReceived {
        NotReceived {
            reason: reason.into(),
            until_told: false,
        }
    }
}

impl fmt::Display for NotReceived {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.reason)
    }
}

/// The members that hold a part of a job, a member once for each part or copy it holds.
fn holders(arrangement: &Arrangement) -> impl Iterator<Item = &str> {
    arrangement
        .places
        .iter()
        .flat_map(devices)
        .map(|d| d.member.as_str())
}

/// The member that runs a part placed at `place`: its device's, or its first copy's; `None`
/// while it waits. One copy works through the items; copies sharing them are not built.
pub(crate) fn runs_on(place: &Place) -> Option<&str> {
    match place {
        Place::Waiting => None,
        Place::On(device) => Some(&device.member),
        Place::Copies(devices) => devices.first().map(|d| d.member.as_str()),
    }
}

/// A part's name, or a result's, for what is said.
pub(crate) fn to_name(to: Option<&str>) -> String {
    match to {
        Some(part) => format!("`{part}`"),
        None => "a result".into(),
    }
}

/// The devices a part is on: none while it waits.
pub(crate) fn devices(place: &Place) -> impl Iterator<Item = &DeviceId> {
    match place {
        Place::Waiting => &[][..],
        Place::On(device) => std::slice::from_ref(device),
        Place::Copies(devices) => devices.as_slice(),
    }
    .iter()
}

/// Why a channel another member opened is not taken.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NotTaken {
    /// A control channel, to a member that does not coordinate.
    Control,
    /// The job has no part on this member.
    NotPlaced,
    /// The member that opened it holds no part of the job.
    HoldsNoPart,
    /// The coordinator has not announced the member that opened it, which is not attached now.
    NotAnnounced,
    /// It was opened on a certificate other than the one its member joined on.
    OtherCertificate { announced: String },
}

impl fmt::Display for NotTaken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NotTaken::Control => {
                f.write_str("a control channel, and this member does not coordinate")
            }
            NotTaken::NotPlaced => f.write_str("the job has no part here"),
            NotTaken::HoldsNoPart => f.write_str("it holds no part of the job"),
            NotTaken::NotAnnounced => {
                f.write_str("the coordinator has not announced it as holding a part of the job")
            }
            NotTaken::OtherCertificate { announced } => write!(
                f,
                "its certificate is not the one it joined on, {announced}"
            ),
        }
    }
}

/// How long a member waits to be told what allows a tensor sent to it, before it refuses it: the
/// coordinator tells each member in turn, so the member that sends may be told a change before the
/// one it sends to.
const SETTLE: Duration = Duration::from_secs(2);

/// A tensor taken on a job's channel: what an edge carries from the part `peer` runs, its bytes
/// read.
pub(crate) struct Arrived {
    pub job: String,
    /// Which submission of the job it was taken for ([`Work::submission`]).
    pub submission: u64,
    pub peer: String,
    pub tensor: Tensor,
    pub bytes: Vec<u8>,
}

/// What a member does with a tensor it takes: hands it to the part it enters, or, on the
/// coordinator, takes it as a result.
pub(crate) type Deliver = Arc<dyn Fn(Arrived) + Send + Sync>;

/// Takes or refuses a channel for a job that another member opened, as `placed` says. One taken
/// is served on a thread of its own ([`serve_channel`]). One refused is told why, as a refusal a
/// word from the coordinator could lift ([`Refused`]), and closed; a control channel refused, to a
/// member that does not coordinate, is dropped unclosed. `results` says whether this member takes
/// the job's results: the coordinator's does.
pub(crate) fn answer(
    name: &str,
    placed: &Arc<Mutex<Placed>>,
    store: Option<&Arc<Store>>,
    deliver: &Deliver,
    results: bool,
    channel: TlsChannel,
) {
    let (peer, job) = (channel.peer().clone(), channel.job().to_string());
    let (may, submission) = {
        let placed = placed.lock().unwrap_or_else(|e| e.into_inner());
        (placed.may_open(&peer, &job), placed.submission(&job))
    };
    match may {
        Ok(()) => {
            say(
                name,
                format_args!(
                    "takes the channel for the job `{job}` from `{}`, certificate {}",
                    peer.member,
                    peer.serial_hex()
                ),
            );
            let (name, placed, store, deliver) = (
                name.to_string(),
                placed.clone(),
                store.cloned(),
                deliver.clone(),
            );
            thread::spawn(move || {
                serve_channel(&name, &placed, store.as_deref(), &deliver, results, channel)
            });
        }
        Err(why) => {
            say(
                name,
                format_args!(
                    "refuses a channel from `{}`, certificate {}, for {}: {why}",
                    peer.member,
                    peer.serial_hex(),
                    if job == CONTROL {
                        "no job".to_string()
                    } else {
                        format!("the job `{job}`")
                    }
                ),
            );
            if why == NotTaken::Control {
                return;
            }
            // Everything it refuses a channel on is what is placed on it: told otherwise, it
            // takes it. Said as the channel is dropped, with nothing read after it and no thread
            // held for it: a word few bytes long goes into a socket nothing was written to. Lost
            // with the channel, as when what the sender wrote meanwhile is left unread, it is
            // what the sender takes it as anyway, a channel ended to be opened again.
            let refused = Refused {
                reason: why.to_string(),
                until_told: true,
                submission,
            };
            let mut channel = channel;
            let _ = channel.send_word(&refused);
            let _ = channel.close();
        }
    }
}

/// Serves a job's channel another member opened, until it closes it: gives each blob it asks for
/// as `placed` allows when it is asked ([`Placed::may_give`]), and takes each tensor it sends as
/// `placed` allows when it comes ([`Placed::may_receive`]), handing it to `deliver` and then saying
/// how many it has taken ([`Taken`]). Anything else, or anything not allowed, closes the channel:
/// a tensor refused so is not counted, and its sender sends it again.
fn serve_channel(
    name: &str,
    placed: &Mutex<Placed>,
    store: Option<&Store>,
    deliver: &Deliver,
    results: bool,
    mut channel: TlsChannel,
) {
    let (peer, job) = (channel.peer().clone(), channel.job().to_string());
    let ended = |e: LinkError| {
        say(
            name,
            format_args!(
                "the job `{job}`'s channel from `{}` ended ({e})",
                peer.member
            ),
        )
    };
    // The tensors taken on this channel so far, said after each ([`Taken`]).
    let mut taken = 0;
    loop {
        let incoming = match channel.recv() {
            Ok(incoming) => incoming,
            Err(LinkError::Closed) => return,
            Err(e) => return ended(e),
        };
        // What it said that is not taken: as it is said here, why, as the sender is told, and
        // the submission of the job's work here it was judged by.
        let now = || {
            placed
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .submission(&job)
        };
        let (what, refused, judged) = match serde_json::from_slice::<Fetch>(&incoming.header) {
            Ok(Fetch::Ask { hash }) if incoming.body == 0 => {
                match give(name, placed, store, &peer, &job, hash, &mut channel) {
                    Ok(()) => continue,
                    Err(e) => return ended(e),
                }
            }
            Ok(other) => (
                format!("said {other:?}"),
                NotReceived::for_good("it may only ask for blobs, or send tensors"),
                now(),
            ),
            Err(_) => match serde_json::from_slice::<Tensor>(&incoming.header) {
                Ok(tensor) => {
                    // Taken for the submission it was allowed by: if the job's work changes while
                    // its bytes are read, it goes to the old submission's mailbox.
                    let may = || {
                        let placed = placed.lock().unwrap_or_else(|e| e.into_inner());
                        let submission = placed.submission(&job);
                        placed
                            .may_receive(name, &peer.member, &job, &tensor, results)
                            .map(|_| submission.unwrap_or_default())
                            .map_err(|refused| (refused, submission))
                    };
                    // The coordinator tells the members of a change one after another: the
                    // sender may have been told before this member was.
                    let settled = Instant::now() + SETTLE;
                    let mut allowed = may();
                    while allowed.is_err() && Instant::now() < settled {
                        thread::sleep(Duration::from_millis(50));
                        allowed = may();
                    }
                    let allowed = allowed.and_then(|submission| {
                        usize::try_from(incoming.body)
                            .ok()
                            .filter(|_| incoming.body == tensor.bytes)
                            .map(|length| (length, submission))
                            .ok_or_else(|| {
                                let refused = NotReceived::for_good(format!(
                                    "its body has {} bytes, and it says {}",
                                    incoming.body, tensor.bytes
                                ));
                                (refused, Some(submission))
                            })
                    });
                    match allowed {
                        Ok((length, submission)) => {
                            let mut bytes = vec![0; length];
                            if let Err(e) = channel.read_body(&mut bytes) {
                                return ended(e);
                            }
                            deliver(Arrived {
                                job: job.clone(),
                                submission,
                                peer: peer.member.clone(),
                                tensor,
                                bytes,
                            });
                            // Said once it is handed on: the sender holds it until then.
                            taken += 1;
                            if let Err(e) = channel.send_word(&Taken { tensors: taken }) {
                                return ended(e);
                            }
                            continue;
                        }
                        Err((refused, judged)) => (
                            format!(
                                "sent what `{}` carries to {} at item {}, which is not taken",
                                tensor.from,
                                to_name(tensor.to.as_deref()),
                                tensor.step
                            ),
                            refused,
                            judged,
                        ),
                    }
                }
                Err(_) => (
                    "said what is neither an ask for a blob nor a tensor".into(),
                    NotReceived::for_good("it may only ask for blobs, or send tensors"),
                    now(),
                ),
            },
        };
        say(
            name,
            format_args!(
                "`{}` {what}: {refused}{}, on the job `{job}`'s channel: closed",
                peer.member,
                if refused.until_told {
                    ", until it is told otherwise"
                } else {
                    ""
                }
            ),
        );
        // Why, before it closes: a refusal no word lifts, judged by the sender's submission,
        // fails the sender's part.
        let refused = Refused {
            reason: refused.reason,
            until_told: refused.until_told,
            submission: judged,
        };
        return refuse(channel, &refused);
    }
}

/// How long a member that refused a channel or a tensor goes on reading, and dropping, what the
/// sender still sends on it, for the sender to read the refusal and close the channel first: a
/// channel closed with what was sent on it unread is reset, and the refusal can be lost with it.
const LINGER: Duration = Duration::from_secs(2);

/// Says `refused` on `channel`, a channel taken, and closes its way of it; then reads and drops
/// what the other end still sends, the body of the tensor refused first, until it closes the
/// channel, for no longer than [`LINGER`] at the next word, and no read waiting longer than
/// [`LINGER`]. A sender that trickles a body holds it longer, as it would hold the channel served.
fn refuse(channel: TlsChannel, refused: &Refused) {
    let (mut sending, mut receiving): (_, TlsReceiver) = channel.split();
    let _ = sending.send_word(refused);
    let _ = sending.close();
    if receiving.wait_at_most(LINGER).is_err() {
        return;
    }
    let until = Instant::now() + LINGER;
    while receiving.drop_body().is_ok() && Instant::now() < until {
        if receiving.recv().is_err() {
            return;
        }
    }
}

/// Gives `peer` the blob `hash` for `job` on `channel` as `placed` allows now, or says why not.
/// Fails only if the channel does.
fn give(
    name: &str,
    placed: &Mutex<Placed>,
    store: Option<&Store>,
    peer: &Identity,
    job: &str,
    hash: String,
    channel: &mut TlsChannel,
) -> Result<(), LinkError> {
    let allowed = placed
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .may_give(name, peer, job, &hash)
        .cloned();
    let read = allowed.and_then(|holding| {
        let path = store
            .and_then(|store| store.path(&hash))
            .ok_or_else(|| format!("{hash} is not in this member's store"))?;
        std::fs::read(&path)
            .map(|bytes| (holding, bytes))
            .map_err(|e| format!("{}: {e}", path.display()))
    });
    match read {
        Ok((holding, bytes)) => {
            let word = Fetch::Blob {
                hash: hash.clone(),
                bytes: bytes.len() as u64,
            };
            let header = serde_json::to_vec(&word).map_err(LinkError::Word)?;
            channel.send(&header, &bytes)?;
            say(
                name,
                format_args!(
                    "gives `{}` {hash}, {} bytes, for the job `{}`",
                    peer.member, holding.bytes, holding.job
                ),
            );
            Ok(())
        }
        Err(reason) => {
            say(
                name,
                format_args!("does not give `{}` {hash}: {reason}", peer.member),
            );
            channel.send_word(&Fetch::NotGiven { hash, reason })
        }
    }
}

/// Takes the channels other members open to this one, on a thread of its own, each as
/// [`answer`] does; a member that does not coordinate takes no job's results.
pub(crate) fn serve(
    link: Arc<TlsLink>,
    name: String,
    placed: Arc<Mutex<Placed>>,
    store: Option<Arc<Store>>,
    deliver: Deliver,
) {
    thread::spawn(move || {
        loop {
            match link.accept_any() {
                Ok(channel) => answer(&name, &placed, store.as_ref(), &deliver, false, channel),
                Err(LinkError::Io(e)) => {
                    say(&name, format_args!("takes no channel ({e})"));
                    thread::sleep(Duration::from_millis(100));
                }
                Err(e) => say(&name, format_args!("a channel was not taken ({e})")),
            }
        }
    });
}

/// `items` as runs of items one after another, each `[first, end)`, in their order.
fn runs(items: &[u64]) -> Vec<[u64; 2]> {
    let mut runs: Vec<[u64; 2]> = Vec::new();
    for &item in items {
        match runs.last_mut() {
            Some(run) if run[1] == item && item != u64::MAX => run[1] += 1,
            _ => runs.push([item, item.saturating_add(1)]),
        }
    }
    runs
}

#[cfg(test)]
mod tests {
    use super::*;
    use mag_by::{Held, Trust};

    fn device(member: &str, index: u32) -> DeviceId {
        DeviceId {
            member: member.into(),
            index,
        }
    }

    /// A pool holding the job `tally`, its parts at `places`.
    fn pool(places: Vec<Place>) -> Description {
        Description {
            at: 0.0,
            members: vec![],
            offers: vec![],
            jobs: vec![Held {
                arrangement: Arrangement {
                    job: "tally".into(),
                    places,
                },
                priority: 1,
                waited_seconds: 0.0,
            }],
            formats: vec![],
        }
    }

    fn announce(member: &str) -> Option<Announced> {
        Some(Announced {
            member: member.into(),
            address: None,
            serial: "01".into(),
            trust: Trust::Site,
        })
    }

    fn blob(hash: &str) -> Blob {
        Blob {
            hash: hash.into(),
            bytes: 8,
            keep: Trust::Site,
        }
    }

    /// Part 0 reads `w` and `x`; part 1 reads nothing the coordinator holds.
    fn reads(job: &str, part: usize) -> Vec<Blob> {
        match (job, part) {
            ("tally", 0) => vec![blob("w"), blob("x")],
            _ => vec![],
        }
    }

    fn holding(hash: &str, reader: &str) -> Holding {
        Holding {
            job: "tally".into(),
            hash: hash.into(),
            bytes: 8,
            keep: Trust::Site,
            holder: "workstation".into(),
            reader: reader.into(),
        }
    }

    fn names(placed: &Placed) -> Vec<&str> {
        placed.peers.iter().map(|p| p.member.as_str()).collect()
    }

    #[test]
    fn a_reader_is_told_the_blobs_its_parts_read_and_their_holder() {
        let pool = pool(vec![
            Place::Copies(vec![device("laptop", 0), device("server", 0)]),
            Place::On(device("server", 1)),
        ]);
        let laptop = Placed::of("laptop", &pool, announce, reads, "workstation", |_| None);
        assert_eq!(
            laptop.blobs,
            [holding("w", "laptop"), holding("x", "laptop")]
        );
        // The holder among its peers, so that it may dial it; the other copy's member too.
        assert_eq!(names(&laptop), ["server", "workstation"]);
        assert_eq!(laptop.jobs.len(), 1);
    }

    #[test]
    fn the_holder_is_told_each_reader_and_takes_their_channels_though_it_runs_no_part() {
        let pool = pool(vec![
            Place::Copies(vec![device("laptop", 0), device("server", 0)]),
            Place::On(device("server", 1)),
        ]);
        let holder = Placed::of("workstation", &pool, announce, reads, "workstation", |_| {
            None
        });
        assert_eq!(
            holder.blobs,
            [
                holding("w", "laptop"),
                holding("w", "server"),
                holding("x", "laptop"),
                holding("x", "server"),
            ]
        );
        assert_eq!(holder.jobs.len(), 1);
        assert_eq!(names(&holder), ["laptop", "server"]);
        let laptop = Identity {
            member: "laptop".into(),
            serial: vec![1],
        };
        assert_eq!(holder.may_open(&laptop, "tally"), Ok(()));
        let phone = Identity {
            member: "phone".into(),
            serial: vec![1],
        };
        assert_eq!(holder.may_open(&phone, "tally"), Err(NotTaken::HoldsNoPart));
        // With nothing read, the holder still takes the job's channels: it takes its results.
        let nothing = Placed::of(
            "workstation",
            &pool,
            announce,
            |_, _| vec![],
            "workstation",
            |_| None,
        );
        assert!(nothing.blobs.is_empty());
        assert_eq!(nothing.jobs.len(), 1);
        assert_eq!(nothing.may_open(&laptop, "tally"), Ok(()));
        // Another member, holding no part and no blob, takes none of them.
        let phone = Placed::of("phone", &pool, announce, reads, "workstation", |_| None);
        assert!(phone.jobs.is_empty());
        assert_eq!(phone.may_open(&laptop, "tally"), Err(NotTaken::NotPlaced));
    }

    #[test]
    fn the_holder_gives_a_blob_only_to_its_named_reader_announced_at_its_keep_or_above() {
        let pool = pool(vec![
            Place::On(device("laptop", 0)),
            Place::On(device("server", 0)),
        ]);
        let laptop = Identity {
            member: "laptop".into(),
            serial: vec![1],
        };
        let holder = Placed::of("workstation", &pool, announce, reads, "workstation", |_| {
            None
        });
        assert_eq!(
            holder.may_give("workstation", &laptop, "tally", "w"),
            Ok(&holding("w", "laptop"))
        );
        // Another blob, another job, another reader, another holder: not named.
        let server = Identity {
            member: "server".into(),
            serial: vec![1],
        };
        for (me, peer, job, hash) in [
            ("workstation", &laptop, "tally", "y"),
            ("workstation", &laptop, "other", "w"),
            ("workstation", &server, "tally", "w"),
            ("server", &laptop, "tally", "w"),
        ] {
            let refused = holder.may_give(me, peer, job, hash).unwrap_err();
            assert!(refused.contains("is not named a reader"), "{refused}");
        }
        // Named, and announced below the blob's level: not given.
        let outside = |member: &str| {
            announce(member).map(|a| Announced {
                trust: Trust::Outside,
                ..a
            })
        };
        let holder = Placed::of("workstation", &pool, outside, reads, "workstation", |_| {
            None
        });
        assert_eq!(
            holder.may_give("workstation", &laptop, "tally", "w"),
            Err("`laptop` is announced at `outside`, below the blob's `site`".into())
        );
        // At it: given.
        let at_keep = Placed::of("workstation", &pool, announce, reads, "workstation", |_| {
            None
        });
        assert!(
            at_keep
                .may_give("workstation", &laptop, "tally", "x")
                .is_ok()
        );
    }

    #[test]
    fn a_part_on_the_holder_or_waiting_reads_nothing_from_another_member() {
        let on_holder = pool(vec![
            Place::On(device("workstation", 0)),
            Place::On(device("laptop", 0)),
        ]);
        for member in ["workstation", "laptop"] {
            let placed = Placed::of(member, &on_holder, announce, reads, "workstation", |_| None);
            assert!(placed.blobs.is_empty(), "{member}: {:?}", placed.blobs);
        }
        let waiting = pool(vec![Place::Waiting, Place::On(device("laptop", 0))]);
        let holder = Placed::of(
            "workstation",
            &waiting,
            announce,
            reads,
            "workstation",
            |_| None,
        );
        assert!(holder.blobs.is_empty());
        // A job with no part on any member: not even the holder takes its channels.
        let nowhere = pool(vec![Place::Waiting, Place::Waiting]);
        let holder = Placed::of(
            "workstation",
            &nowhere,
            announce,
            reads,
            "workstation",
            |_| None,
        );
        assert!(holder.jobs.is_empty());
        // A member that reads nothing is told none of another's blobs.
        let server = Placed::of(
            "server",
            &pool(vec![
                Place::On(device("laptop", 0)),
                Place::On(device("server", 0)),
            ]),
            announce,
            reads,
            "workstation",
            |_| None,
        );
        assert!(server.blobs.is_empty());
        assert_eq!(names(&server), ["laptop"]);
    }

    /// The work of `tally`: `numbers`, kept at `site`, split by `halves` and summed by `total`
    /// into its result, over 3 items.
    fn work() -> Work {
        let graph = serde_json::json!({
            "job": { "name": "tally", "priority": 1 },
            "inputs": [{ "name": "numbers", "bytes": 16, "keep": "site" }],
            "parts": [
                { "name": "halves", "unit": { "name": "split", "version": 1 }, "mark": "atomic",
                  "step": "item", "memory_bytes": 1, "weights": [], "tolerance": "exact" },
                { "name": "total", "unit": { "name": "sum", "version": 1 }, "mark": "atomic",
                  "step": "item", "memory_bytes": 1, "weights": [], "tolerance": "exact" }
            ],
            "edges": [
                { "from": "numbers", "to": "halves", "dtype": "f32", "bytes": 16 },
                { "from": "halves", "to": "total", "dtype": "f32", "bytes": 16 },
                { "from": "total", "dtype": "f32", "bytes": 4 }
            ]
        });
        Work {
            submission: 0,
            graph: serde_json::from_value(graph).unwrap(),
            items: vec![mag_by::InputItems {
                input: "numbers".into(),
                dtype: mag_by::Dtype::F32,
                shape: vec![2],
                items: vec!["a".into(), "b".into(), "c".into()],
            }],
            pending: vec![0, 1, 2],
        }
    }

    /// What is placed on `member` with `tally` of `n` items, `halves` on the laptop reading them
    /// and a weight `w`, `total` on the server, and the items from `pending` on still to run.
    fn placed_with(member: &str, n: usize, pending: Vec<u64>) -> Placed {
        let mut tally = work();
        tally.items[0].items = (0..n)
            .map(|i| crate::store::hash_of(&i.to_le_bytes()))
            .collect();
        tally.pending = pending;
        let items = tally.items[0].items.clone();
        let reads = move |_: &str, part: usize| {
            if part != 0 {
                return vec![];
            }
            let mut reads: Vec<Blob> = items
                .iter()
                .map(|hash| Blob {
                    hash: hash.clone(),
                    bytes: 16,
                    keep: Trust::Site,
                })
                .collect();
            reads.push(blob("w"));
            reads
        };
        let pool = pool(vec![
            Place::On(device("laptop", 0)),
            Place::On(device("server", 0)),
        ]);
        Placed::of(member, &pool, announce, reads, "workstation", |_| {
            Some(tally.clone())
        })
    }

    /// The word's bytes as JSON, as it goes on the control channel.
    fn bytes(word: &Control) -> usize {
        serde_json::to_vec(word).unwrap().len()
    }

    /// What `word`, a `Placed`, says, read against `before`.
    fn read(word: Control, before: &Placed) -> Result<Placed, String> {
        match word {
            Control::Placed {
                jobs,
                peers,
                blobs,
                items_held,
                work,
            } => Placed::from_word(jobs, peers, blobs, items_held, work, before),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_placed_word_says_a_jobs_items_once_and_is_read_back_whole() {
        for member in ["laptop", "workstation", "server"] {
            let placed = placed_with(member, 5, vec![0, 1, 3, 4]);
            // The first on a channel: everything, read back whole.
            let first = placed.word(None);
            assert_eq!(read(first.clone(), &Placed::default()).unwrap(), placed);
            // The pending items as runs, and the items held as one.
            let Control::Placed {
                blobs,
                items_held,
                work,
                ..
            } = &first
            else {
                unreachable!()
            };
            assert_eq!(work[0].pending, [[0, 2], [3, 5]]);
            assert!(work[0].items.is_some());
            if member == "server" {
                assert!(blobs.is_empty() && items_held.is_empty());
            } else {
                assert_eq!(items_held.len(), 1, "{member}");
                assert_eq!(
                    blobs.iter().map(|b| b.hash.as_str()).collect::<Vec<_>>(),
                    ["w"]
                );
            }
            // After it, without the items, and read back whole against it.
            let pending = placed_with(member, 5, vec![3, 4]);
            let next = pending.word(Some(&placed));
            match &next {
                Control::Placed { work, .. } => assert!(work[0].items.is_none()),
                other => panic!("{other:?}"),
            }
            assert_eq!(read(next.clone(), &placed).unwrap(), pending);
            // Against a word that held another submission, or none: refused, with why.
            let mut other = placed.clone();
            other.work[0].submission = 9;
            for before in [Placed::default(), other.clone()] {
                assert!(
                    read(next.clone(), &before)
                        .unwrap_err()
                        .contains("came without its items"),
                    "{member}"
                );
            }
            // After a word of another submission, the items are said again.
            match pending.word(Some(&other)) {
                Control::Placed { work, .. } => assert!(work[0].items.is_some()),
                other => panic!("{other:?}"),
            }
        }
    }

    #[test]
    fn a_placed_word_naming_a_run_past_its_items_or_out_of_order_or_an_input_it_lacks_is_refused() {
        let placed = placed_with("laptop", 3, vec![0, 1, 2]);
        let Control::Placed {
            jobs,
            peers,
            blobs,
            items_held,
            mut work,
        } = placed.word(None)
        else {
            unreachable!()
        };
        let mut past = work.clone();
        past[0].pending = vec![[2, 4]];
        let why = Placed::from_word(
            jobs.clone(),
            peers.clone(),
            blobs.clone(),
            items_held.clone(),
            past,
            &Placed::default(),
        )
        .unwrap_err();
        assert!(why.contains("[2, 4) of its 3 items"), "{why}");
        // Runs out of order, or overlapping: refused, so that the pending items are in order.
        for runs in [vec![[2, 3], [0, 1]], vec![[0, 2], [1, 3]]] {
            let mut unordered = work.clone();
            unordered[0].pending = runs;
            let why = Placed::from_word(
                jobs.clone(),
                peers.clone(),
                blobs.clone(),
                items_held.clone(),
                unordered,
                &Placed::default(),
            )
            .unwrap_err();
            assert!(why.contains("after one that ends past"), "{why}");
        }
        work[0].pending = vec![[2, 1]];
        assert!(
            Placed::from_word(
                jobs.clone(),
                peers.clone(),
                blobs.clone(),
                items_held.clone(),
                work.clone(),
                &Placed::default()
            )
            .is_err()
        );
        work[0].pending = vec![];
        let mut held = items_held;
        held[0].input = "pages".into();
        let why =
            Placed::from_word(jobs, peers, blobs, held, work, &Placed::default()).unwrap_err();
        assert!(why.contains("no such input"), "{why}");
    }

    #[test]
    fn runs_are_the_items_one_after_another() {
        assert_eq!(runs(&[]), Vec::<[u64; 2]>::new());
        assert_eq!(runs(&[0, 1, 2, 5, 7, 8]), [[0, 3], [5, 6], [7, 9]]);
        assert_eq!(runs(&[4, 2, 3]), [[4, 5], [2, 4]]);
    }

    /// The word's size for a job of 3000 and of 100 000 items, read by one member: as it was
    /// said before, every item's hash in the work and in a holding on every word, and now, the
    /// first word on a channel and each after it. Run with `--nocapture` to see them.
    #[test]
    fn a_placed_word_after_the_first_does_not_grow_with_the_items() {
        for n in [3000, 100_000] {
            let placed = placed_with("laptop", n, (0..n as u64).collect());
            let whole = serde_json::json!({ "placed": {
                "jobs": placed.jobs, "peers": placed.peers, "blobs": placed.blobs,
                "work": placed.work,
            } });
            let whole = serde_json::to_vec(&whole).unwrap().len();
            let first = bytes(&placed.word(None));
            let later = placed_with("laptop", n, (1..n as u64).collect());
            let next = bytes(&later.word(Some(&placed)));
            println!(
                "{n} items: before {whole} bytes every word; now {first} the first, {next} after"
            );
            assert!(first * 2 < whole, "{n}: {first} of {whole}");
            assert!(next < 4096, "{n}: {next}");
        }
    }

    fn tensor(from: &str, to: Option<&str>, step: u64, bytes: u64) -> Tensor {
        Tensor {
            from: from.into(),
            to: to.map(Into::into),
            step,
            dtype: mag_by::Dtype::F32,
            shape: vec![bytes / 4],
            bytes,
        }
    }

    #[test]
    fn a_member_sends_what_an_edge_carries_only_to_a_member_trusted_at_its_level() {
        let pool = pool(vec![
            Place::Copies(vec![device("laptop", 0), device("phone", 0)]),
            Place::On(device("server", 0)),
        ]);
        let with = |trust: Trust| {
            move |member: &str| {
                announce(member).map(|a| Announced {
                    trust: if member == "server" { trust } else { a.trust },
                    ..a
                })
            }
        };
        let laptop = Placed::of(
            "laptop",
            &pool,
            with(Trust::Site),
            reads,
            "workstation",
            |_| Some(work()),
        );
        assert_eq!(laptop.runs("tally", "halves"), Some("laptop"));
        assert_eq!(laptop.runs("tally", "total"), Some("server"));
        // `halves` to `total`, on `server`, kept at `site`.
        assert_eq!(
            laptop.may_send("laptop", "workstation", "tally", 1),
            Ok("server")
        );
        let below = Placed::of(
            "laptop",
            &pool,
            with(Trust::Outside),
            reads,
            "workstation",
            |_| Some(work()),
        );
        assert_eq!(
            below.may_send("laptop", "workstation", "tally", 1),
            Err("`server` is announced at `outside`, below the edge's `site`".into())
        );
        // A result goes to the coordinator, under the same check.
        let server = Placed::of(
            "server",
            &pool,
            with(Trust::Site),
            reads,
            "workstation",
            |_| Some(work()),
        );
        assert_eq!(
            server.may_send("server", "workstation", "tally", 2),
            Ok("workstation")
        );
        // To itself, with no check: the coordinator running the part that makes the result.
        assert_eq!(
            server.may_send("workstation", "workstation", "tally", 2),
            Ok("workstation")
        );
        // No work, no edge: nothing sent.
        assert!(
            server
                .may_send("server", "workstation", "other", 2)
                .is_err()
        );
        assert!(
            server
                .may_send("server", "workstation", "tally", 3)
                .is_err()
        );
    }

    #[test]
    fn a_member_takes_a_tensor_only_from_the_part_that_makes_it_for_a_part_it_runs() {
        let pool = pool(vec![
            Place::On(device("laptop", 0)),
            Place::On(device("server", 0)),
        ]);
        let server = Placed::of("server", &pool, announce, reads, "workstation", |_| {
            Some(work())
        });
        let ok = tensor("halves", Some("total"), 2, 16);
        assert!(
            server
                .may_receive("server", "laptop", "tally", &ok, false)
                .is_ok()
        );
        // Each refused, and whether a word from the coordinator could lift it: what is placed
        // here could say otherwise of who runs which part, and of nothing else.
        for (peer, t, why, until_told) in [
            (
                "phone",
                ok.clone(),
                "`phone` does not run the part `halves`",
                true,
            ),
            (
                "laptop",
                tensor("halves", Some("total"), 3, 16),
                "its step is 3",
                false,
            ),
            (
                "laptop",
                tensor("halves", Some("total"), 0, 8),
                "of 8 bytes",
                false,
            ),
            (
                "laptop",
                tensor("numbers", Some("halves"), 0, 16),
                "`numbers` is an input of `tally`, which no member sends",
                false,
            ),
            (
                "laptop",
                tensor("halves", None, 0, 16),
                "no edge from `halves` to a result",
                false,
            ),
            (
                "laptop",
                Tensor {
                    shape: vec![3],
                    ..ok.clone()
                },
                "its shape is [3], and a F32 tensor of that shape is not 16 bytes",
                false,
            ),
        ] {
            let refused = server
                .may_receive("server", peer, "tally", &t, false)
                .unwrap_err();
            assert!(refused.reason.contains(why), "{refused}");
            assert_eq!(refused.until_told, until_told, "{refused}");
        }
        // `laptop` runs `halves`, not `total`: it takes nothing for `total`, until told.
        let laptop = Placed::of("laptop", &pool, announce, reads, "workstation", |_| {
            Some(work())
        });
        let refused = laptop
            .may_receive("laptop", "laptop", "tally", &ok, false)
            .unwrap_err();
        assert!(
            refused.reason.contains("does not run the part `total`") && refused.until_told,
            "{refused:?}"
        );
        // A job with no work here: until told.
        let refused = Placed::default()
            .may_receive("server", "laptop", "tally", &ok, false)
            .unwrap_err();
        assert!(
            refused.reason.contains("has no work here") && refused.until_told,
            "{refused:?}"
        );
        // A result: only where results are taken, which no word changes.
        let result = tensor("total", None, 0, 4);
        let holder = Placed::of("workstation", &pool, announce, reads, "workstation", |_| {
            Some(work())
        });
        assert!(
            holder
                .may_receive("workstation", "server", "tally", &result, true)
                .is_ok()
        );
        let refused = server
            .may_receive("server", "server", "tally", &result, false)
            .unwrap_err();
        assert!(
            refused.reason.contains("takes no job's results") && !refused.until_told,
            "{refused:?}"
        );
    }
}
