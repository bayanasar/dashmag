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
//! On a channel taken (`answer`) the member that opened it asks for blobs this member holds for
//! it, each given only as [`Placed::may_give`] allows, or sends what an edge of the job carries to
//! a part placed here, or a result to the coordinator, each taken only as [`Placed::may_receive`]
//! allows. A thread of the channel's own says how many tensors taken it has counted
//! (`mag_by::Taken`): a result at once, and a tensor for a part at once if its item is the one the
//! job's runner here is on, or an earlier one, else once the runner reaches it, as the job's
//! mailbox says; the counts are always of the first tensors sent on the channel.
//! Whatever is not allowed is refused: the member says why before it closes the channel
//! (`mag_by::Refused`), and whether a word from the coordinator could lift it ([`NotReceived`]).
//! The dialling end sends again what was not counted, unless no word lifts the refusal: then its
//! part fails (the `outbox` module).
//!
//! A member sends what an edge carries only to a member announced at the edge's level or above
//! ([`Placed::may_send`]), as a holder gives a blob only to a reader announced at the blob's: both
//! are [`Placed::trusted`].

use std::collections::{BTreeSet, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak};
use std::thread;
use std::time::{Duration, Instant};

use mag_by::{
    Announced, Arrangement, Blob, CONTROL, Control, Description, DeviceId, Edge, Fetch, FetchAhead,
    Graph, Holding, ItemsHeld, PROBE, Place, Refused, Taken, Tensor, Trust, Work, WorkTold,
};

use crate::member::{PROBE_BYTES, PROBE_WITHIN, say};
use crate::outbox::{WINDOW, WINDOW_BYTES, may_hold};
use crate::store::Store;
use crate::work::{Count, LOOK, Waiter};
use crate::{
    Channel, ChannelEnd, Identity, Link, LinkError, Receiver, Sender, TlsChannel, TlsLink,
    TlsReceiver, TlsSender,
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
        Placed::of_ahead(member, pool, announce, reads, holder, work, &[])
    }

    /// [`Placed::of`], with the fetches ahead of a move the pool asks (`mag_by::FetchAhead`):
    /// the member asked is named a reader of each blob of one, held by `holder`, though it runs
    /// no part of the job, and `holder` names it so.
    pub fn of_ahead(
        member: &str,
        pool: &Description,
        announce: impl Fn(&str) -> Option<Announced>,
        reads: impl Fn(&str, usize) -> Vec<Blob>,
        holder: &str,
        work: impl Fn(&str) -> Option<Work>,
        ahead: &[FetchAhead],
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
        for asked in ahead {
            let reader = asked.device.member.as_str();
            if reader == holder || (reader != member && holder != member) {
                continue;
            }
            let Some(arrangement) = (pool.jobs.iter())
                .map(|held| &held.arrangement)
                .find(|a| a.job == asked.job)
            else {
                continue;
            };
            let read: Vec<Blob> = (0..arrangement.places.len())
                .flat_map(|part| reads(&asked.job, part))
                .collect();
            for hash in &asked.blobs {
                if let Some(blob) = read.iter().find(|b| &b.hash == hash) {
                    blobs.push(Holding {
                        job: asked.job.clone(),
                        hash: blob.hash.clone(),
                        bytes: blob.bytes,
                        keep: blob.keep,
                        holder: holder.into(),
                        reader: reader.into(),
                    });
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
                    arrangement: w.arrangement,
                    graph: w.graph.clone(),
                    items: (!told_before(w)).then(|| w.items.clone()),
                    pending: runs(&w.pending),
                    service: w.service,
                    interactive: runs(&w.interactive),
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
                // Interactive items are among the pending, in order: each run checked before it
                // is read out, so that one past the items allocates nothing.
                let mut interactive: Vec<u64> = Vec::new();
                let mut wrong = false;
                for &[first, end] in &w.interactive {
                    if first > end
                        || end > count
                        || interactive.last().is_some_and(|&last| first <= last)
                    {
                        wrong = true;
                        break;
                    }
                    interactive.extend(first..end);
                }
                if wrong
                    || interactive
                        .iter()
                        .any(|i| pending.binary_search(i).is_err())
                {
                    return Err(format!(
                        "the work of `{name}` has interactive items {:?} that are not among its \
                         pending ones in order",
                        w.interactive
                    ));
                }
                Ok(Work {
                    submission: w.submission,
                    arrangement: w.arrangement,
                    graph: w.graph,
                    items,
                    pending,
                    service: w.service,
                    interactive,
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

    /// Items asked of the service `job` ([`Control::Asked`]), of its submission `submission`,
    /// numbered from `first`: added to its work's items, each input's to its own, and to its
    /// pending items, and its interactive ones if `interactive`; and held where its other items
    /// of the same input are, for the same readers. Refused, with why, if its work here is of
    /// another submission, or `first` is not the count of the items it holds: a word was missed,
    /// and the next [`Control::Placed`] with its items mends it.
    pub(crate) fn asked(
        &mut self,
        job: &str,
        submission: u64,
        first: u64,
        (items, interactive): (&[mag_by::InputItems], bool),
    ) -> Result<(), String> {
        let Some(work) = self
            .work
            .iter_mut()
            .find(|w| w.graph.job.name == job && w.submission == submission)
        else {
            return Err(format!(
                "it holds no work of `{job}` under the submission {submission}"
            ));
        };
        let held = work.items.first().map_or(0, |i| i.items.len() as u64);
        if first != held {
            return Err(format!(
                "they are numbered from {first}, and it holds {held} items of `{job}`"
            ));
        }
        let count = items.first().map_or(0, |i| i.items.len() as u64);
        let mut added = Vec::new();
        for asked in items {
            // Held as the input's items before them are, for each of their readers.
            let before: BTreeSet<&String> = work
                .items
                .iter()
                .filter(|i| i.input == asked.input)
                .flat_map(|i| &i.items)
                .collect();
            let ways: BTreeSet<(String, String, u64, Trust)> = self
                .blobs
                .iter()
                .filter(|b| b.job == job && before.contains(&b.hash))
                .map(|b| (b.holder.clone(), b.reader.clone(), b.bytes, b.keep))
                .collect();
            for hash in &asked.items {
                for (holder, reader, bytes, keep) in &ways {
                    added.push(Holding {
                        job: job.into(),
                        hash: hash.clone(),
                        bytes: *bytes,
                        keep: *keep,
                        holder: holder.clone(),
                        reader: reader.clone(),
                    });
                }
            }
            match work.items.iter_mut().find(|i| i.input == asked.input) {
                Some(held) => held.items.extend(asked.items.iter().cloned()),
                None => work.items.push(asked.clone()),
            }
        }
        work.pending.extend(first..first + count);
        if interactive {
            work.interactive.extend(first..first + count);
        }
        self.blobs.extend(added);
        self.blobs.sort();
        self.blobs.dedup();
        Ok(())
    }

    /// Which submission of `job` its work here is for ([`Work::submission`]), if it has work here.
    pub(crate) fn submission(&self, job: &str) -> Option<u64> {
        self.work(job).map(|w| w.submission)
    }

    /// Which arrangement of `job`'s work its work here is under ([`Work::arrangement`]), if it has
    /// work here.
    pub(crate) fn arranged(&self, job: &str) -> Option<u64> {
        self.work(job).map(|w| w.arrangement)
    }

    /// The first of `job`'s pending items here, where a runner of it begins; `u64::MAX` if none
    /// is pending, or it has no work here. A service with none pending begins at the first item
    /// asked next, the count of those it holds ([`first`]).
    pub(crate) fn first_pending(&self, job: &str) -> u64 {
        self.work(job).map_or(u64::MAX, first)
    }

    /// Whether `peer` may open a channel for `job` to this member: the job is placed here, the
    /// peer holds a part of it or is named a reader of a blob of it held here, and it is the
    /// certificate the peer joined on.
    pub fn may_open(&self, peer: &Identity, job: &str) -> Result<(), NotTaken> {
        if job == CONTROL {
            return Err(NotTaken::Control);
        }
        let Some(arrangement) = self.jobs.iter().find(|a| a.job == job) else {
            return Err(NotTaken::NotPlaced);
        };
        // A member named a reader of a blob of the job held here, as one fetching it ahead of a
        // move, holds none of its parts yet.
        if !holders(arrangement).any(|m| m == peer.member)
            && !(self.blobs.iter()).any(|b| b.job == job && b.reader == peer.member)
        {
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

    /// The member that runs the part `part` of `job` through every item: the member of its
    /// device, or of its first copy's; `None` while it waits, if its copies share the items
    /// ([`Graph::shares`]), or if no such part is placed here.
    pub fn runs(&self, job: &str, part: &str) -> Option<&str> {
        let work = self.work(job)?;
        let index = work.graph.parts.iter().position(|p| p.name == part)?;
        let place = self.arrangement(job)?.places.get(index)?;
        if work.graph.shares(index, place) {
            return None;
        }
        runs_on(place)
    }

    /// The copies of the part `part` of `job`, if they share the job's items
    /// ([`Graph::shares`]): the devices each pulls batches of the items on.
    pub fn copies(&self, job: &str, part: &str) -> Option<&[DeviceId]> {
        let work = self.work(job)?;
        let index = work.graph.parts.iter().position(|p| p.name == part)?;
        let place = self.arrangement(job)?.places.get(index)?;
        match place {
            Place::Copies(devices) if work.graph.shares(index, place) => Some(devices),
            _ => None,
        }
    }

    /// Whether a runner of the part `part` of `job` runs on through an arrangement that leaves it
    /// where it is ([`crate::work`]): a learner's ([`crate::rollouts`]), or that of a copy that
    /// shares the job's items ([`Placed::copies`]). What it makes goes to the coordinator, which
    /// takes it whatever the arrangement it was made under ([`judge`]), so it is not dropped for
    /// that where it was made either.
    pub(crate) fn runs_through(&self, job: &str, part: &str) -> bool {
        let learner = || {
            let graph = &self.work(job)?.graph;
            crate::rollouts::learner(graph).map(|p| graph.parts[p].name == part)
        };
        self.copies(job, part).is_some() || learner() == Some(true)
    }

    /// Whether `member` makes what the part `part` of `job` makes: it runs the part
    /// ([`Placed::runs`]), or holds one of its copies that share the items.
    pub fn makes(&self, job: &str, part: &str, member: &str) -> bool {
        self.runs(job, part) == Some(member)
            || self
                .copies(job, part)
                .is_some_and(|copies| copies.iter().any(|d| d.member == member))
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
    /// runs the part it enters, or for a result, or what an edge with a `take` carries
    /// ([`mag_by::Edge::take`]), `coordinator`. Or why it goes to none: the job has no work here,
    /// no such edge, or its part waits. Whether it may be sent there is [`Placed::may_send`]'s.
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
            Some(_) if e.take.is_some() => Ok(coordinator),
            Some(part) => self
                .runs(job, part)
                .ok_or_else(|| format!("the part `{part}` of `{job}` waits")),
            None => Ok(coordinator),
        }
    }

    /// Whether what `tensor` carries of `job` goes to the coordinator: a result, or what an edge
    /// with a `take` carries, which the coordinator holds for the part it enters.
    pub fn to_coordinator(&self, job: &str, tensor: &Tensor) -> bool {
        tensor.to.is_none()
            || self.work(job).is_some_and(|w| {
                crate::rollouts::taken(&w.graph, &tensor.from, tensor.to.as_deref())
            })
    }

    /// Whether `me` takes `tensor` from `peer` on the job `job`'s channel: it is what an edge of
    /// the job carries from a part `peer` runs, at an item of the job, of the edge's dtype and
    /// size, and it enters a part `me` runs, or, for a result or what an edge with a `take`
    /// carries, `results` says `me` takes the job's results. The edge, or why not, and whether a
    /// word from the coordinator could lift it ([`NotReceived`]). A learner's state and its
    /// weight's next version ([`crate::rollouts`]) state no size, and are at its step, not at an
    /// item.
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
        // A learner's state, to no part, is told from its next version by its step: it is sent
        // once, after the last item; either is of opaque bytes, and of no size stated.
        let k = crate::rollouts::edge_of(
            &work.graph,
            (&tensor.from, tensor.to.as_deref()),
            tensor.dtype,
            false,
        )
        .ok_or_else(|| {
            NotReceived::for_good(format!(
                "the job `{job}` has no edge from `{}` to {}",
                tensor.from,
                to_name(tensor.to.as_deref())
            ))
        })?;
        let edge = &work.graph.edges[k];
        if !work.graph.parts.iter().any(|p| p.name == tensor.from) {
            return Err(NotReceived::for_good(format!(
                "`{}` is an input of `{job}`, which no member sends",
                tensor.from
            )));
        }
        if !self.makes(job, &tensor.from, peer) {
            return Err(NotReceived::until_told(format!(
                "`{peer}` does not run the part `{}`",
                tensor.from
            )));
        }
        let taken = edge.take.is_some();
        match &tensor.to {
            Some(_) if taken && !results => {
                return Err(NotReceived::until_told(
                    "what an edge with a `take` carries goes to the coordinator",
                ));
            }
            Some(part) if !taken && self.runs(job, part) != Some(me) => {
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
        let stepped = edge.version_of.is_some() || work.graph.is_state(k);
        if tensor.step >= items && !(stepped && crate::rollouts::learner_edge(&work.graph, k)) {
            // A service's items grow under one submission: an item asked that this member has not
            // been told of yet is told of by a word to come.
            let why = format!("its step is {}, and the job has {items} items", tensor.step);
            return Err(if work.service {
                NotReceived::until_told(why)
            } else {
                NotReceived::for_good(why)
            });
        }
        // A state edge states no size: a state is as large as its unit makes it; nor does a
        // weight's next version.
        let size = stepped || tensor.bytes == edge.bytes;
        if tensor.dtype != edge.dtype || !size {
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
/// while it waits. Whether its copies share the items instead is [`Graph::shares`]'.
pub(crate) fn runs_on(place: &Place) -> Option<&str> {
    match place {
        Place::Waiting => None,
        Place::On(device) => Some(&device.member),
        Place::Copies(devices) => devices.first().map(|d| d.member.as_str()),
    }
}

/// The parts of a job of `graph`, placed at `places`, that `member` runs, by their index in the
/// graph, in its order: each it runs through every item, on its device or its first copy's
/// ([`runs_on`]), and each whose copies share the items ([`Graph::shares`]) with a copy on its
/// devices.
/// What a member says it runs at its join (`mag_by::Runs`), and what the coordinator holds the
/// ledger places on it.
pub(crate) fn parts_run(graph: &Graph, places: &[Place], member: &str) -> Vec<usize> {
    places
        .iter()
        .enumerate()
        .filter(|&(p, place)| {
            if graph.shares(p, place) {
                devices(place).any(|d| d.member == member)
            } else {
                runs_on(place) == Some(member)
            }
        })
        .map(|(p, _)| p)
        .filter(|&p| p < graph.parts.len())
        .collect()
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
pub(crate) const SETTLE: Duration = Duration::from_secs(2);

/// A tensor taken on a job's channel: what an edge carries from the part `peer` runs, its bytes
/// read.
pub(crate) struct Arrived {
    pub job: String,
    /// Which submission of the job it was taken for ([`Work::submission`]).
    pub submission: u64,
    /// Which arrangement of that submission's work it was taken for ([`Work::arrangement`]).
    pub arrangement: u64,
    /// The first of that submission's pending items, as what is placed here said when it was
    /// taken ([`Placed::first_pending`]): where the job's runner here is, while it has none.
    pub first_pending: u64,
    pub peer: String,
    /// The channel it came on ([`numbered`]), or 0 for what a runner of this member made, which
    /// comes on none. A sender sends a tensor once on a channel, and again only on another.
    pub channel: u64,
    pub tensor: Tensor,
    pub bytes: Vec<u8>,
}

/// A number for a channel this program serves, which no other has: from 1.
fn numbered() -> u64 {
    static SERVED: AtomicU64 = AtomicU64::new(0);
    SERVED.fetch_add(1, Ordering::Relaxed) + 1
}

/// What a member does with a tensor taken on a job's channel, as what is placed on it says when it
/// comes ([`judge`]).
#[derive(Debug, PartialEq)]
pub(crate) enum Judged {
    /// It takes it, as [`Taking`] says.
    Take(Taking),
    /// It counts it at once and drops it: it was made under an earlier arrangement of the job's
    /// work than this member's, by a runner the coordinator has replaced. None is of a part whose
    /// runner runs on through an arrangement ([`Placed::runs_through`]): what that one makes goes
    /// to the coordinator, which judges it by no arrangement.
    Earlier,
    /// It refuses it, as [`NotReceived`] says.
    Refuse(NotReceived),
}

/// What a tensor taken is taken for: the submission and the arrangement of the job's work here,
/// and the first of its pending items, where its runner is while it has none.
#[derive(Debug, PartialEq)]
pub(crate) struct Taking {
    pub submission: u64,
    pub arrangement: u64,
    pub first_pending: u64,
}

/// How `me` takes `tensor`, which `peer` sent on `job`'s channel, as `placed` says ([`Judged`]). A
/// tensor for a part is judged first by the arrangement it was made under against this member's
/// for the job ([`Work::arrangement`]): an earlier one is counted and dropped; a later one, this
/// member not told it yet, is refused until it is; its own is taken as [`Placed::may_receive`]
/// allows. A result is taken as that allows, whatever its arrangement: the coordinator counts a
/// result by its part and item, whichever runner made it. So is what an edge with a `take`
/// carries, which the coordinator holds by its item ([`Placed::to_coordinator`]).
pub(crate) fn judge(
    placed: &Placed,
    me: &str,
    peer: &str,
    job: &str,
    tensor: &Tensor,
    results: bool,
) -> Judged {
    if !placed.to_coordinator(job, tensor)
        && let Some(own) = placed.arranged(job)
    {
        if tensor.arrangement < own {
            return Judged::Earlier;
        }
        if tensor.arrangement > own {
            return Judged::Refuse(NotReceived::until_told(format!(
                "it was made under the arrangement {} of `{job}`, and this member is told {own}",
                tensor.arrangement
            )));
        }
    }
    match placed.may_receive(me, peer, job, tensor, results) {
        Ok(_) => Judged::Take(Taking {
            submission: placed.submission(job).unwrap_or_default(),
            arrangement: placed.arranged(job).unwrap_or_default(),
            first_pending: placed.first_pending(job),
        }),
        Err(refused) => Judged::Refuse(refused),
    }
}

/// What a member does with a tensor it takes: hands it to the part it enters, or, on the
/// coordinator, takes it as a result. How it is counted on its channel: a result at once, and a
/// tensor for a part as its job's mailbox says ([`crate::work::post`]).
pub(crate) type Deliver = Arc<dyn Fn(Arrived) -> Count + Send + Sync>;

/// Takes or refuses a channel for a job that another member opened, as `placed` says. One taken
/// is served on a thread of its own ([`serve_channel`]). A probe channel (`mag_by::PROBE`) the
/// coordinator takes from any member of the pool and serves on a thread of its own too
/// ([`serve_probe`]); any other member refuses it. One refused is told why, as a refusal a
/// word from the coordinator could lift ([`Refused`]), and closed; a control channel refused, to a
/// member that does not coordinate, is dropped unclosed. `results` says whether this member takes
/// the job's results: the coordinator's does, and is told of every blob it gives whole
/// ([`Gave`]).
pub(crate) fn answer(
    name: &str,
    placed: &Arc<Mutex<Placed>>,
    store: Option<&Arc<Store>>,
    deliver: &Deliver,
    results: Option<&Gave>,
    channel: TlsChannel,
) {
    let (peer, job) = (channel.peer().clone(), channel.job().to_string());
    if job == PROBE {
        if results.is_some() {
            let name = name.to_string();
            match Serving::probe() {
                Some(serving) => {
                    thread::spawn(move || {
                        serve_probe(&name, channel);
                        drop(serving);
                    });
                }
                None => {
                    let reason = format!(
                        "the coordinator gives at most {PROBES_AT_ONCE} probes at once; join \
                         without one"
                    );
                    say(
                        &name,
                        format_args!("refuses `{}`'s probe: {reason}", peer.member),
                    );
                    let refused = Refused {
                        reason,
                        until_told: false,
                        submission: None,
                        taken: None,
                    };
                    // Said and closed here, with no linger: this is the thread that takes
                    // channels, and a word this small does not wait on the peer's reading.
                    let (mut sending, _) = channel.split();
                    let _ = sending.send_word(&refused);
                    let _ = sending.close();
                }
            }
        } else {
            say(
                name,
                format_args!(
                    "refuses a probe channel from `{}`: only the coordinator serves a probe",
                    peer.member
                ),
            );
            let mut channel = channel;
            let _ = channel.send_word(&Refused {
                reason: "only the coordinator serves a probe".into(),
                until_told: false,
                submission: None,
                taken: None,
            });
            let _ = channel.close();
        }
        return;
    }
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
            let (name, placed, store, deliver, results) = (
                name.to_string(),
                placed.clone(),
                store.cloned(),
                deliver.clone(),
                results.cloned(),
            );
            thread::spawn(move || {
                serve_channel(
                    &name,
                    &placed,
                    store.as_deref(),
                    &deliver,
                    results.as_ref(),
                    channel,
                )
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
                taken: None,
            };
            let mut channel = channel;
            let _ = channel.send_word(&refused);
            let _ = channel.close();
        }
    }
}

/// Serves a job's channel another member opened, until it closes it: gives each blob it asks for
/// as `placed` allows when it is asked ([`Placed::may_give`]), and takes each tensor it sends as
/// `placed` allows when it comes ([`Placed::may_receive`]), handing it to `deliver`. How many it
/// has counted is said by a thread of the channel's own ([`Taken`], [`Counter`]): a tensor at
/// once, or, one its job's mailbox keeps ahead of the job's runner, once the runner reaches its
/// item. Anything else, or anything not allowed, closes the channel, once what is due is counted:
/// a tensor refused so is not counted, nor one kept ahead, and its sender sends it again.
fn serve_channel(
    name: &str,
    placed: &Mutex<Placed>,
    store: Option<&Store>,
    deliver: &Deliver,
    gave: Option<&Gave>,
    channel: TlsChannel,
) {
    let results = gave.is_some();
    let (peer, job) = (channel.peer().clone(), channel.job().to_string());
    let ended = |e: String| {
        say(
            name,
            format_args!(
                "the job `{job}`'s channel from `{}` ended ({e})",
                peer.member
            ),
        )
    };
    // Split at once: this thread reads, while the counter says counts on the sending half, as
    // they fall due, whatever this thread waits for. A blob given, and a refusal, are said on the
    // same half, under its lock.
    let (sending, mut receiving) = channel.split();
    let sending = Arc::new(Mutex::new(sending));
    let counter = Counter::start(sending.clone(), LOOK);
    let number = numbered();
    // How many tensors it has taken on the channel, counted or not: a refusal says it.
    let mut taken: u64 = 0;
    loop {
        // Closed or lost: what is not counted yet ends with the channel, and is sent again.
        let incoming = match receiving.recv() {
            Ok(incoming) => incoming,
            Err(LinkError::Closed) => return,
            Err(e) => return ended(e.to_string()),
        };
        // What it said that is not taken: as it is said here, why, as the sender is told, and
        // the submission of the job's work here it was judged by.
        let now = || {
            placed
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .submission(&job)
        };
        let (what, refused, judged, before) = match serde_json::from_slice::<Fetch>(
            &incoming.header,
        ) {
            Ok(Fetch::Ask { hash }) if incoming.body == 0 => {
                let mut sending = sending.lock().unwrap_or_else(|e| e.into_inner());
                match give(name, placed, store, &peer, &job, hash, &mut sending) {
                    Ok(Some(hash)) => {
                        if let Some(gave) = gave {
                            gave(&peer.member, &job, &hash);
                        }
                        continue;
                    }
                    Ok(None) => continue,
                    Err(e) => return ended(e.to_string()),
                }
            }
            Ok(other) => (
                format!("said {other:?}"),
                NotReceived::for_good("it may only ask for blobs, or send tensors"),
                now(),
                None,
            ),
            Err(_) => match serde_json::from_slice::<Tensor>(&incoming.header) {
                Ok(tensor) => {
                    // Judged as it comes, and taken for the submission and arrangement it was
                    // judged by: if the job's work here changes while its bytes are read, it goes
                    // to the old arrangement's mailbox, which counts it at once ([`post`]).
                    let judged = || {
                        let placed = placed.lock().unwrap_or_else(|e| e.into_inner());
                        let own = placed.submission(&job);
                        (
                            judge(&placed, name, &peer.member, &job, &tensor, results),
                            own,
                        )
                    };
                    // The coordinator tells the members of a change one after another: the
                    // sender may have been told before this member was.
                    let settled = Instant::now() + SETTLE;
                    let mut now_judged = judged();
                    while matches!(now_judged.0, Judged::Refuse(_)) && Instant::now() < settled {
                        thread::sleep(Duration::from_millis(50));
                        now_judged = judged();
                    }
                    let (verdict, own) = now_judged;
                    // More uncounted than an outbox may hold: its sender keeps to no outbox, and
                    // is refused before the body is read, so that a peer speaking the wire itself
                    // cannot grow what this member holds ahead.
                    let window = || {
                        NotReceived::for_good(format!(
                            "with it, it holds more uncounted on the channel than an outbox may: \
                             {WINDOW} tensors, and {} MiB of them unless one alone",
                            WINDOW_BYTES >> 20
                        ))
                    };
                    let outcome = match verdict {
                        Judged::Refuse(refused) => Err(refused),
                        // Its body is dropped as it is read, and none of it held.
                        Judged::Earlier if counter.admits(0) => Ok(None),
                        Judged::Earlier => Err(window()),
                        Judged::Take(taking) => usize::try_from(incoming.body)
                            .ok()
                            .filter(|_| incoming.body == tensor.bytes)
                            .ok_or_else(|| {
                                NotReceived::for_good(format!(
                                    "its body has {} bytes, and it says {}",
                                    incoming.body, tensor.bytes
                                ))
                            })
                            .and_then(|length| {
                                if counter.admits(length) {
                                    Ok(Some((length, taking)))
                                } else {
                                    Err(window())
                                }
                            }),
                    };
                    match outcome {
                        Ok(None) => {
                            if let Err(e) = receiving.drop_body() {
                                return ended(e.to_string());
                            }
                            say(
                                name,
                                format_args!(
                                    "counts and drops what `{}` sent of `{}` for {} at item {}, \
                                     on the job `{job}`'s channel: it was made under its \
                                     arrangement {}, and this member's is a later one",
                                    peer.member,
                                    tensor.from,
                                    to_name(tensor.to.as_deref()),
                                    tensor.step,
                                    tensor.arrangement
                                ),
                            );
                            if let Err(e) = counter.push(Count::Now, 0) {
                                return ended(e);
                            }
                            taken += 1;
                            continue;
                        }
                        Ok(Some((length, taking))) => {
                            let mut bytes = vec![0; length];
                            if let Err(e) = receiving.read_body(&mut bytes) {
                                return ended(e.to_string());
                            }
                            let count = deliver(Arrived {
                                job: job.clone(),
                                submission: taking.submission,
                                arrangement: taking.arrangement,
                                first_pending: taking.first_pending,
                                peer: peer.member.clone(),
                                channel: number,
                                tensor,
                                bytes,
                            });
                            // Counted once it is handed on, and its count due: the sender holds
                            // it until then.
                            if let Err(e) = counter.push(count, length) {
                                return ended(e);
                            }
                            taken += 1;
                            continue;
                        }
                        Err(refused) => (
                            format!(
                                "sent what `{}` carries to {} at item {}, which is not taken",
                                tensor.from,
                                to_name(tensor.to.as_deref()),
                                tensor.step
                            ),
                            refused,
                            own,
                            Some(taken),
                        ),
                    }
                }
                Err(_) => (
                    "said what is neither an ask for a blob nor a tensor".into(),
                    NotReceived::for_good("it may only ask for blobs, or send tensors"),
                    now(),
                    None,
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
        // fails the sender's part. What is due is counted first, and the counter stopped: the
        // refusal is the last word on the channel.
        let refused = Refused {
            reason: refused.reason,
            until_told: refused.until_told,
            submission: judged,
            taken: before,
        };
        counter.finish();
        // The counter, stopped, holds the sending half no more.
        let Ok(sending) = Arc::try_unwrap(sending) else {
            return;
        };
        let sending = sending.into_inner().unwrap_or_else(|e| e.into_inner());
        return refuse(sending, receiving, &refused);
    }
}

/// The counts said on a channel served ([`Taken`]), by a thread of its own. A count falls due as
/// a runner reaches an item ([`crate::work::Mailbox::reach`]), when the thread serving the channel
/// may be reading the sender, which may wait for that very count; and the runner itself writes to
/// no channel, whose sending half may be giving a blob. So the counter says it.
struct Counter {
    state: Mutex<Counting>,
    changed: Condvar,
}

/// What a counter holds.
#[derive(Default)]
struct Counting {
    /// How each tensor handed on from the channel and not yet counted is counted, in the order
    /// they came on it, with its bytes.
    waiting: VecDeque<(Count, usize)>,
    /// The bytes of those.
    bytes: usize,
    /// Whether it is to stop, and how.
    stop: Option<Stop>,
    /// Why a count could not be said: it says none after it.
    failed: Option<String>,
}

/// How a counter stops.
#[derive(Clone, Copy, PartialEq)]
enum Stop {
    /// Once it has said what is due: before a refusal.
    WhenSaid,
    /// At once: the channel has ended.
    Now,
}

impl Counter {
    fn lock(&self) -> MutexGuard<'_, Counting> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A counter saying counts on `sending`, on a thread of its own that looks whether something
    /// fell due when woken, and at least every `look`.
    fn start(sending: Arc<Mutex<TlsSender>>, look: Duration) -> Counted {
        let counter = Arc::new(Counter {
            state: Mutex::default(),
            changed: Condvar::new(),
        });
        let c = counter.clone();
        let thread = thread::spawn(move || count(&c, &sending, look));
        Counted {
            counter,
            thread: Some(thread),
        }
    }
}

impl Waiter for Counter {
    /// Under its lock: a counter that has just found nothing due, and is about to wait, is woken
    /// all the same.
    fn wake(&self) {
        let _state = self.lock();
        self.changed.notify_all();
    }
}

/// Counts what a counter was handed from the first, while each is due ([`Count::due`]), and says
/// on `sending` how many it has counted on the channel whenever that grows: so that the counts are
/// always of the first tensors sent on it, and a sender, whose runner hands on its items in
/// order, holds uncounted only the last it sent. Only the latest count is said: a sender takes a
/// count that skips ([`crate::outbox`]). Until it is stopped, or a count cannot be said.
fn count(counter: &Counter, sending: &Mutex<TlsSender>, look: Duration) {
    let (mut counted, mut said) = (0, 0);
    let mut state = counter.lock();
    loop {
        if state.stop == Some(Stop::Now) {
            return;
        }
        while state.waiting.front().is_some_and(|(count, _)| count.due()) {
            if let Some((_, bytes)) = state.waiting.pop_front() {
                state.bytes -= bytes;
            }
            counted += 1;
        }
        if counted > said {
            drop(state);
            let sent = sending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .send_word(&Taken { tensors: counted });
            state = counter.lock();
            match sent {
                Ok(()) => said = counted,
                Err(e) => {
                    state.failed = Some(e.to_string());
                    return;
                }
            }
            continue;
        }
        if state.stop == Some(Stop::WhenSaid) {
            return;
        }
        state = counter
            .changed
            .wait_timeout(state, look)
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
}

/// A channel's counter, and its thread. Dropped, it stops at once.
struct Counted {
    counter: Arc<Counter>,
    thread: Option<thread::JoinHandle<()>>,
}

impl Counted {
    /// Hands it how the next tensor taken on the channel is counted; one kept ahead, it is woken
    /// as its mailbox's runner goes on. Why not, if it could not say a count: the channel has
    /// failed.
    fn push(&self, count: Count, bytes: usize) -> Result<(), String> {
        let waiter = || -> Weak<Counter> { Arc::downgrade(&self.counter) };
        match &count {
            Count::Ahead(mailbox, _) => mailbox.wait_on(waiter()),
            Count::Written(written) => written.wait_on(waiter()),
            Count::Now => {}
        }
        let mut state = self.counter.lock();
        if let Some(why) = &state.failed {
            return Err(why.clone());
        }
        state.waiting.push_back((count, bytes));
        state.bytes += bytes;
        self.counter.changed.notify_all();
        Ok(())
    }

    /// Whether the channel's sender may send one more tensor, of `bytes` bytes, beside those it
    /// sent that are not yet counted: no more than an outbox holds uncounted ([`may_hold`]).
    fn admits(&self, bytes: usize) -> bool {
        let state = self.counter.lock();
        may_hold(state.waiting.len(), state.bytes, bytes)
    }

    /// Says what is due, then stops, and waits until it has.
    fn finish(mut self) {
        self.counter.lock().stop = Some(Stop::WhenSaid);
        self.counter.changed.notify_all();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        self.counter.lock().stop = Some(Stop::Now);
        self.counter.changed.notify_all();
    }
}

/// How long a member that refused a channel or a tensor goes on reading, and dropping, what the
/// sender still sends on it, for the sender to read the refusal and close the channel first: a
/// channel closed with what was sent on it unread is reset, and the refusal can be lost with it.
const LINGER: Duration = Duration::from_secs(2);

/// Says `refused` on `sending`, the sending half of a channel taken, and closes it; then reads and
/// drops on `receiving` what the other end still sends, the body of the tensor refused first,
/// until it closes the channel, for no longer than [`LINGER`] at the next word, and no read
/// waiting longer than [`LINGER`]. A sender that trickles a body holds it longer, as it would hold
/// the channel served.
fn refuse(mut sending: TlsSender, mut receiving: TlsReceiver, refused: &Refused) {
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

/// The most probes the coordinator gives at once; one more is refused, and its member joins
/// without a rate. Each holds a thread and its place for at most `PROBE_WITHIN` waiting for its
/// ask and `PROBE_WITHIN` writing its bytes, however its peer reads: a peer that opens probes
/// and reads none, or a little now and then, holds at most this many, each for no longer.
pub const PROBES_AT_ONCE: usize = 2;

/// The bytes of every probe: zeros, made once.
static PROBE_ZEROS: [u8; PROBE_BYTES as usize] = [0; PROBE_BYTES as usize];

/// The probes being given now.
static PROBES_SERVING: AtomicUsize = AtomicUsize::new(0);

/// A probe being given: one of [`PROBES_AT_ONCE`], until dropped.
struct Serving;

impl Serving {
    /// One of the probes the coordinator may give at once, if one is free.
    fn probe() -> Option<Serving> {
        let mut n = PROBES_SERVING.load(Ordering::Acquire);
        while n < PROBES_AT_ONCE {
            match PROBES_SERVING.compare_exchange(n, n + 1, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Some(Serving),
                Err(now) => n = now,
            }
        }
        None
    }
}

impl Drop for Serving {
    fn drop(&mut self) {
        PROBES_SERVING.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Serves a probe channel a member opened to the coordinator (`mag_by::PROBE`): on this thread,
/// the one [`answer`] started for the channel as for each job's channel the coordinator gives
/// blobs on, never the coordinator's thread that keeps the pool and writes the ledger, where 8 MB
/// sent would stall every join, step and request at the door behind it. Its one ask
/// (`mag_by::Fetch::Probe`) is answered with the bytes asked for, at most
/// [`crate::member::PROBE_BYTES`], made here, all zero: of no blob and no job, kept by no one,
/// and written nowhere. The channel is said a probe and closed; one that asks for anything else,
/// or for more, is refused and closed. A member that asks nothing holds it no longer than
/// [`crate::member::PROBE_WITHIN`].
fn serve_probe(name: &str, channel: TlsChannel) {
    let peer = channel.peer().member.clone();
    let (mut sending, mut receiving) = channel.split();
    if let Err(e) = receiving.wait_at_most(PROBE_WITHIN) {
        return say(name, format_args!("`{peer}`'s probe channel ended ({e})"));
    }
    let incoming = match receiving.recv() {
        Ok(incoming) => incoming,
        Err(e) => return say(name, format_args!("`{peer}`'s probe channel ended ({e})")),
    };
    let asked = match serde_json::from_slice::<Fetch>(&incoming.header) {
        Ok(Fetch::Probe { bytes }) if incoming.body == 0 && (1..=PROBE_BYTES).contains(&bytes) => {
            Ok(bytes)
        }
        Ok(Fetch::Probe { bytes }) if incoming.body == 0 => Err(format!(
            "it asked for a probe of {bytes} bytes, and the coordinator gives one of 1 to \
             {PROBE_BYTES}"
        )),
        _ => Err("on a probe channel it may only ask for a probe".to_string()),
    };
    let bytes = match asked {
        Ok(bytes) => bytes,
        Err(reason) => {
            say(name, format_args!("refuses `{peer}`'s probe: {reason}"));
            let refused = Refused {
                reason,
                until_told: false,
                submission: None,
                taken: None,
            };
            return refuse(sending, receiving, &refused);
        }
    };
    // One buffer of zeros for every probe, not one made for each; and the whole send done within
    // `PROBE_WITHIN`, so that a peer that stops reading, or reads a little now and then, holds
    // one of the places for no longer.
    let body = &PROBE_ZEROS[..usize::try_from(bytes).unwrap_or_default()];
    let sent = sending
        .write_by(Some(Instant::now() + PROBE_WITHIN))
        .and_then(|()| serde_json::to_vec(&Fetch::Probed { bytes }).map_err(LinkError::Word))
        .and_then(|header| sending.send(&header, body));
    match sent {
        Ok(()) => {
            say(
                name,
                format_args!(
                    "gives `{peer}` a probe of {bytes} bytes made here, on its probe channel's own \
                     thread"
                ),
            );
            let _ = sending.close();
        }
        Err(e) => say(
            name,
            format_args!("its probe for `{peer}` was cut short ({e})"),
        ),
    }
}

/// What the coordinator is told of each blob it gave a member whole, on that member's channel
/// for a job: the member, the job and the blob's hash. A weight's version so given is written
/// ([`mag_by::Change::WeightsGiven`]).
pub(crate) type Gave = Arc<dyn Fn(&str, &str, &str) + Send + Sync>;

/// Gives `peer` the blob `hash` for `job` on `sending`, a channel's sending half, as `placed`
/// allows now, or says why not: the hash, if it gave it, its every byte handed to the channel.
/// Fails only if the channel does.
fn give(
    name: &str,
    placed: &Mutex<Placed>,
    store: Option<&Store>,
    peer: &Identity,
    job: &str,
    hash: String,
    sending: &mut TlsSender,
) -> Result<Option<String>, LinkError> {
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
            sending.send(&header, &bytes)?;
            say(
                name,
                format_args!(
                    "gives `{}` {hash}, {} bytes, for the job `{}`",
                    peer.member, holding.bytes, holding.job
                ),
            );
            Ok(Some(hash))
        }
        Err(reason) => {
            say(
                name,
                format_args!("does not give `{}` {hash}: {reason}", peer.member),
            );
            sending
                .send_word(&Fetch::NotGiven { hash, reason })
                .map(|()| None)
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
                Ok(channel) => answer(&name, &placed, store.as_ref(), &deliver, None, channel),
                Err(LinkError::Io(e)) => {
                    say(&name, format_args!("takes no channel ({e})"));
                    thread::sleep(Duration::from_millis(100));
                }
                Err(e) => say(&name, format_args!("a channel was not taken ({e})")),
            }
        }
    });
}

/// The item a runner of `work` begins at: its first pending item; with none pending, for a
/// service the first item asked next, the count of those it holds, and `u64::MAX` for any other
/// job. What came for it before its runner began waits in its mailbox, counted as if the runner
/// were on that item: a service's runner, waiting for an ask, takes what its peers send for the
/// item asked as it comes.
pub(crate) fn first(work: &Work) -> u64 {
    match work.pending.first() {
        Some(&item) => item,
        None if work.service => work.items.first().map_or(0, |i| i.items.len() as u64),
        None => u64::MAX,
    }
}

/// `items` as runs of items one after another, each `[first, end)`, in their order.
pub(crate) fn runs(items: &[u64]) -> Vec<[u64; 2]> {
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
                    counts: Vec::new(),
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
    fn each_channel_served_has_a_number_of_its_own() {
        let first = numbered();
        assert!(first > 0 && numbered() != first);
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
    fn a_member_asked_to_fetch_ahead_is_named_a_reader_and_its_channel_taken() {
        // `tally` runs on `server`; `laptop` is asked to fetch `w` ahead of a move onto it.
        let pool = pool(vec![
            Place::On(device("server", 0)),
            Place::On(device("server", 1)),
        ]);
        let ahead = [FetchAhead {
            job: "tally".into(),
            device: device("laptop", 0),
            blobs: vec!["w".into()],
        }];
        let laptop = Placed::of_ahead(
            "laptop",
            &pool,
            announce,
            reads,
            "workstation",
            |_| None,
            &ahead,
        );
        assert_eq!(laptop.blobs, [holding("w", "laptop")]);
        assert_eq!(names(&laptop), ["workstation"]);
        // It runs no part of it: its work is not told it.
        assert!(laptop.jobs.is_empty() && laptop.work.is_empty());
        let holder = Placed::of_ahead(
            "workstation",
            &pool,
            announce,
            reads,
            "workstation",
            |_| None,
            &ahead,
        );
        assert!(
            holder.blobs.contains(&holding("w", "laptop")),
            "{:?}",
            holder.blobs
        );
        assert_eq!(names(&holder), ["laptop", "server"]);
        let identity = Identity {
            member: "laptop".into(),
            serial: vec![1],
        };
        assert_eq!(holder.may_open(&identity, "tally"), Ok(()));
        // Asked of nobody, it holds no part, and its channel is refused.
        let before = Placed::of("workstation", &pool, announce, reads, "workstation", |_| {
            None
        });
        assert_eq!(
            before.may_open(&identity, "tally"),
            Err(NotTaken::HoldsNoPart)
        );
        // A member neither asked nor holding is told nothing of it.
        let phone = Placed::of_ahead(
            "phone",
            &pool,
            announce,
            reads,
            "workstation",
            |_| None,
            &ahead,
        );
        assert!(phone.blobs.is_empty() && phone.peers.is_empty());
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
            arrangement: 0,
            graph: serde_json::from_value(graph).unwrap(),
            items: vec![mag_by::InputItems {
                input: "numbers".into(),
                dtype: mag_by::Dtype::F32,
                shape: vec![2],
                items: vec!["a".into(), "b".into(), "c".into()],
            }],
            pending: vec![0, 1, 2],
            service: false,
            interactive: vec![],
        }
    }

    #[test]
    fn a_runner_begins_at_its_first_pending_item_and_a_service_with_none_at_the_next_asked() {
        let mut tally = work();
        tally.pending = vec![1, 2];
        assert_eq!(first(&tally), 1);
        // Nothing pending: a job that is not a service has nothing to begin at, and a service
        // begins at the next item asked of it, the count of those it holds.
        tally.pending.clear();
        assert_eq!(first(&tally), u64::MAX);
        tally.service = true;
        assert_eq!(first(&tally), 3);
        tally.items.clear();
        assert_eq!(first(&tally), 0);
        let placed = Placed {
            work: vec![tally],
            ..Placed::default()
        };
        assert_eq!(placed.first_pending("tally"), 0);
        assert_eq!(placed.first_pending("other"), u64::MAX);
    }

    #[test]
    fn items_asked_are_added_after_those_held_pending_and_held_for_the_same_readers() {
        let mut tally = work();
        tally.service = true;
        tally.pending.clear();
        let mut placed = Placed {
            work: vec![tally],
            blobs: vec![holding("a", "laptop"), holding("b", "laptop")],
            ..Placed::default()
        };
        let asked = |hashes: &[&str]| {
            vec![mag_by::InputItems {
                input: "numbers".into(),
                dtype: mag_by::Dtype::F32,
                shape: vec![2],
                items: hashes.iter().map(|h| h.to_string()).collect(),
            }]
        };
        placed
            .asked("tally", 0, 3, (&asked(&["d", "e"]), true))
            .unwrap();
        let w = placed.work("tally").unwrap();
        assert_eq!(w.items[0].items, ["a", "b", "c", "d", "e"]);
        assert_eq!(w.pending, [3, 4]);
        assert_eq!(w.interactive, [3, 4]);
        // Held for the laptop, as the input's items before them are.
        for hash in ["d", "e"] {
            assert!(placed.blobs.contains(&holding(hash, "laptop")), "{hash}");
        }
        // Numbered from what it does not hold, or of another submission: refused, nothing added.
        let before = placed.clone();
        assert!(
            placed
                .asked("tally", 0, 6, (&asked(&["f"]), false))
                .is_err()
        );
        assert!(
            placed
                .asked("tally", 1, 5, (&asked(&["f"]), false))
                .is_err()
        );
        assert!(
            placed
                .asked("other", 0, 5, (&asked(&["f"]), false))
                .is_err()
        );
        assert_eq!(placed, before);
    }

    #[test]
    fn copies_share_the_items_only_of_a_part_that_reads_inputs_and_makes_results() {
        let mut tally = work();
        let copies = Place::Copies(vec![device("laptop", 0), device("server", 1)]);
        let graph = |edges: serde_json::Value| -> Graph {
            let mut g = serde_json::to_value(&tally.graph).unwrap();
            g["edges"] = edges;
            serde_json::from_value(g).unwrap()
        };
        // `total` reads what `halves` makes: its copies do not share the items, nor do `halves`'
        // copies, whose edge goes to `total`.
        assert!(!tally.graph.shares(1, &copies));
        assert!(!tally.graph.shares(0, &copies));
        // Each part reads the input and makes a result: as copies, each shares the items; on one
        // device, or waiting, neither does.
        let alone = graph(serde_json::json!([
            { "from": "numbers", "to": "halves", "dtype": "f32", "bytes": 16 },
            { "from": "numbers", "to": "total", "dtype": "f32", "bytes": 16 },
            { "from": "halves", "dtype": "f32", "bytes": 16 },
            { "from": "total", "dtype": "f32", "bytes": 4 }
        ]));
        assert!(alone.shares(0, &copies) && alone.shares(1, &copies));
        assert!(!alone.shares(1, &Place::On(device("laptop", 0))));
        assert!(!alone.shares(1, &Place::Waiting));
        assert!(!alone.shares(2, &copies));
        // Placed so, no member runs `total` through every item: each copy's member makes it.
        tally.graph = alone;
        let placed = Placed {
            jobs: vec![Arrangement {
                job: "tally".into(),
                places: vec![Place::On(device("laptop", 0)), copies.clone()],
                counts: Vec::new(),
            }],
            work: vec![tally],
            ..Placed::default()
        };
        assert_eq!(placed.runs("tally", "halves"), Some("laptop"));
        assert_eq!(placed.runs("tally", "total"), None);
        assert_eq!(
            placed.copies("tally", "total"),
            Some(&[device("laptop", 0), device("server", 1)][..])
        );
        assert_eq!(placed.copies("tally", "halves"), None);
        assert!(
            placed.makes("tally", "total", "server") && placed.makes("tally", "total", "laptop")
        );
        assert!(!placed.makes("tally", "halves", "server"));
        assert!(!placed.makes("tally", "total", "phone"));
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
        // Interactive runs not among the pending, reversed, past the items or out of order:
        // refused, and none read out first.
        for runs in [
            vec![[0, 1]],
            vec![[2, 1]],
            vec![[1, u64::MAX]],
            vec![[2, 3], [1, 2]],
        ] {
            let mut wrong = work.clone();
            wrong[0].pending = vec![[1, 3]];
            wrong[0].interactive = runs.clone();
            let why = Placed::from_word(
                jobs.clone(),
                peers.clone(),
                blobs.clone(),
                items_held.clone(),
                wrong,
                &Placed::default(),
            )
            .unwrap_err();
            assert!(why.contains("interactive items"), "{runs:?}: {why}");
        }
        let mut right = work.clone();
        right[0].pending = vec![[1, 3]];
        right[0].interactive = vec![[2, 3]];
        let taken = Placed::from_word(
            jobs.clone(),
            peers.clone(),
            blobs.clone(),
            items_held.clone(),
            right,
            &Placed::default(),
        )
        .unwrap();
        assert_eq!(taken.work[0].interactive, [2]);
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
            arrangement: 0,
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
        // A service's item past those it was told of: until told, as an ask adds it.
        let mut served = server.clone();
        for w in &mut served.work {
            w.service = true;
        }
        let refused = served
            .may_receive(
                "server",
                "laptop",
                "tally",
                &tensor("halves", Some("total"), 3, 16),
                false,
            )
            .unwrap_err();
        assert!(
            refused.reason.contains("its step is 3") && refused.until_told,
            "{refused:?}"
        );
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

    /// A channel's two ends, the server's and the laptop's, on certificates of one pool.
    #[test]
    fn a_tensor_for_a_part_is_judged_by_the_arrangement_it_was_made_under() {
        let pool = pool(vec![
            Place::On(device("laptop", 0)),
            Place::On(device("server", 0)),
        ]);
        let mut tally = work();
        (tally.submission, tally.arrangement, tally.pending) = (2, 7, vec![1, 2]);
        let server = Placed::of("server", &pool, announce, reads, "workstation", |_| {
            Some(tally.clone())
        });
        let made_under = |arrangement, to: Option<&str>| Tensor {
            arrangement,
            ..tensor("halves", to, 2, 16)
        };
        let judged = |t: &Tensor, results| judge(&server, "server", "laptop", "tally", t, results);
        // Its own: taken for this member's submission and arrangement, its runner to begin at
        // the first pending item.
        assert_eq!(
            judged(&made_under(7, Some("total")), false),
            Judged::Take(Taking {
                submission: 2,
                arrangement: 7,
                first_pending: 1
            })
        );
        // An earlier one: counted and dropped, whatever else is said of it.
        assert_eq!(
            judged(&made_under(6, Some("total")), false),
            Judged::Earlier
        );
        assert_eq!(
            judged(&made_under(0, Some("halves")), false),
            Judged::Earlier
        );
        // A later one: refused until this member is told it.
        let Judged::Refuse(later) = judged(&made_under(8, Some("total")), false) else {
            panic!("a later arrangement taken")
        };
        assert!(later.until_told);
        assert_eq!(
            later.reason,
            "it was made under the arrangement 8 of `tally`, and this member is told 7"
        );
        // A job with no work here: refused until told, of any arrangement.
        let none = Placed::default();
        for arrangement in [0, 7, 9] {
            let Judged::Refuse(no_work) = judge(
                &none,
                "server",
                "laptop",
                "tally",
                &made_under(arrangement, Some("total")),
                false,
            ) else {
                panic!("taken with no work here")
            };
            assert!(no_work.until_told, "{arrangement}");
        }
        // A result on the coordinator, whatever its arrangement: counted by its part and item,
        // whichever runner made it.
        let coordinator = Placed::of("workstation", &pool, announce, reads, "workstation", |_| {
            Some(tally.clone())
        });
        for arrangement in [0, 7, 9] {
            let result = Tensor {
                arrangement,
                ..tensor("total", None, 1, 4)
            };
            assert!(
                matches!(
                    judge(
                        &coordinator,
                        "workstation",
                        "server",
                        "tally",
                        &result,
                        true
                    ),
                    Judged::Take(_)
                ),
                "{arrangement}"
            );
        }
    }

    fn ends() -> (TlsChannel, TlsChannel) {
        let pool = crate::issue::Authority::new(1).unwrap();
        let credentials = |member: &str| {
            let issued = pool.issue(member, 1).unwrap();
            crate::Credentials::from_pem(
                member,
                pool.certificate(),
                &issued.certificate,
                &issued.key,
            )
            .unwrap()
        };
        let server = TlsLink::bind(credentials("server"), "127.0.0.1:0").unwrap();
        let laptop = TlsLink::new(credentials("laptop")).unwrap();
        let at = server.local_addr().unwrap().to_string();
        let dialling = thread::spawn(move || laptop.open("server", &at, "j").unwrap());
        let accepted = server.accept(&["laptop"]).unwrap();
        (accepted, dialling.join().unwrap())
    }

    #[test]
    fn a_count_kept_for_a_later_item_is_said_once_its_runner_reaches_it_and_counts_stay_a_prefix() {
        use crate::work::Mailbox;
        let (server, laptop) = ends();
        let (sending, _receiving) = server.split();
        // It looks again only when woken, within the test: a mailbox's runner wakes it.
        let counter = Counter::start(Arc::new(Mutex::new(sending)), Duration::from_secs(600));
        let (_sending, mut receiving) = laptop.split();
        let (tx, counts) = std::sync::mpsc::channel();
        thread::spawn(move || {
            while let Ok(Taken { tensors }) = receiving.recv_word::<Taken>() {
                if tx.send(tensors).is_err() {
                    return;
                }
            }
        });
        let next = || counts.recv_timeout(Duration::from_secs(5));
        let none = || counts.recv_timeout(Duration::from_millis(300)).is_err();
        let mailbox = Arc::new(Mailbox::new(0, false));
        counter.push(Count::Now, 0).unwrap();
        assert_eq!(next(), Ok(1));
        // Kept for item 2 while its runner is on item 0: the next, due at once, waits behind it,
        // so that the counts are of the first tensors sent.
        counter.push(Count::Ahead(mailbox.clone(), 2), 0).unwrap();
        counter.push(Count::Now, 0).unwrap();
        assert!(none());
        mailbox.reach(1);
        assert!(none());
        // The runner on item 2: both counted, said in one count.
        mailbox.reach(2);
        assert_eq!(next(), Ok(3));
        // Kept by a mailbox that is closed: counted.
        let other = Arc::new(Mailbox::new(0, false));
        counter.push(Count::Ahead(other.clone(), 5), 0).unwrap();
        assert!(none());
        other.close();
        assert_eq!(next(), Ok(4));
        // Finished, before a refusal: what is due is said first.
        counter.push(Count::Ahead(other, 6), 0).unwrap();
        counter.finish();
        assert_eq!(next(), Ok(5));
    }

    #[test]
    fn a_channel_holds_uncounted_no_more_than_an_outbox_may() {
        use crate::work::Mailbox;
        const MIB: usize = 1 << 20;
        let (server, _laptop) = ends();
        let (sending, _receiving) = server.split();
        let sending = Arc::new(Mutex::new(sending));
        let start = || Counter::start(sending.clone(), Duration::from_secs(600));
        // Its runner held at item 0: what is kept for later items is not counted.
        let held = Arc::new(Mailbox::new(0, false));
        let counter = start();
        for item in 1..=WINDOW as u64 {
            assert!(counter.admits(4096), "{item}");
            counter
                .push(Count::Ahead(held.clone(), item), 4096)
                .unwrap();
        }
        assert!(!counter.admits(4096));
        // Woken once as its runner goes on, however many it keeps for it.
        assert_eq!(held.waiters(), 1);
        drop(counter);
        // A tensor larger than an outbox holds with others, alone; then none beside it.
        let counter = start();
        assert!(counter.admits(70 * MIB));
        counter
            .push(Count::Ahead(held.clone(), 1), 70 * MIB)
            .unwrap();
        assert!(!counter.admits(1));
        drop(counter);
        // Two that together pass the bytes: the second is not; once the first is counted, it is.
        let counter = start();
        assert!(counter.admits(40 * MIB));
        counter
            .push(Count::Ahead(held.clone(), 1), 40 * MIB)
            .unwrap();
        assert!(!counter.admits(40 * MIB));
        held.reach(1);
        let limit = Instant::now() + Duration::from_secs(5);
        while !counter.admits(40 * MIB) {
            assert!(Instant::now() < limit, "not counted within 5 s");
            thread::sleep(Duration::from_millis(10));
        }
    }
}
