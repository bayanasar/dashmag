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
//! allows. Whatever is not allowed closes the channel. A refused channel the dialling end finds cut
//! short.
//!
//! A member sends what an edge carries only to a member announced at the edge's level or above
//! ([`Placed::may_send`]), as a holder gives a blob only to a reader announced at the blob's: both
//! are [`Placed::trusted`].

use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use mag_by::{
    Announced, Arrangement, Blob, CONTROL, Description, DeviceId, Edge, Fetch, Holding, Place,
    Tensor, Trust, Work,
};

use crate::member::say;
use crate::store::Store;
use crate::{ChannelEnd, Identity, Link, LinkError, Receiver, Sender, TlsChannel, TlsLink};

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
    /// This member's own count of each job's work, by job ([`Placed::follow`]): a job of a name
    /// submitted again is counted anew, so that what was sent for the one is not taken for the
    /// other. Not on the wire.
    pub(crate) generations: BTreeMap<String, u64>,
    /// The last count given.
    pub(crate) last_generation: u64,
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
            ..Placed::default()
        }
    }

    /// Counts each job's work as it follows `before`, what this member was told last: the work of
    /// a job placed again, on the same graph and items, keeps its count; another job's, of a new
    /// name or of one already held, takes the next.
    pub(crate) fn follow(&mut self, before: &Placed) {
        self.last_generation = before.last_generation;
        self.generations.clear();
        for work in &self.work {
            let job = &work.graph.job.name;
            let kept = before
                .work(job)
                .filter(|old| same_job(old, work))
                .and_then(|_| before.generations.get(job));
            let generation = match kept {
                Some(&generation) => generation,
                None => {
                    self.last_generation += 1;
                    self.last_generation
                }
            };
            self.generations.insert(job.clone(), generation);
        }
    }

    /// The count of `job`'s work here ([`Placed::follow`]); 0 if it has none.
    pub(crate) fn generation(&self, job: &str) -> u64 {
        self.generations.get(job).copied().unwrap_or(0)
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
        let work = self
            .work(job)
            .ok_or_else(|| format!("the job `{job}` has no work here"))?;
        let e = work
            .graph
            .edges
            .get(edge)
            .ok_or_else(|| format!("the job `{job}` has no edge {edge}"))?;
        let to = match &e.to {
            Some(part) => self
                .runs(job, part)
                .ok_or_else(|| format!("the part `{part}` of `{job}` waits"))?,
            None => coordinator,
        };
        if to == me {
            return Ok(to);
        }
        let keep = work
            .graph
            .keeps()
            .map_err(|e| format!("the graph of `{job}` is refused: {e}"))?
            .edges[edge];
        self.trusted(to, keep, "the edge's")?;
        Ok(to)
    }

    /// Whether `me` takes `tensor` from `peer` on the job `job`'s channel: it is what an edge of
    /// the job carries from a part `peer` runs, at an item of the job, of the edge's dtype and
    /// size, and it enters a part `me` runs, or, for a result, `results` says `me` takes the
    /// job's results. The edge, or why not.
    pub fn may_receive(
        &self,
        me: &str,
        peer: &str,
        job: &str,
        tensor: &Tensor,
        results: bool,
    ) -> Result<&Edge, String> {
        let work = self
            .work(job)
            .ok_or_else(|| format!("the job `{job}` has no work here"))?;
        let edge = work
            .graph
            .edges
            .iter()
            .find(|e| e.from == tensor.from && e.to == tensor.to)
            .ok_or_else(|| {
                format!(
                    "the job `{job}` has no edge from `{}` to {}",
                    tensor.from,
                    to_name(tensor.to.as_deref())
                )
            })?;
        if self.runs(job, &tensor.from) != Some(peer) {
            return Err(format!("`{peer}` does not run the part `{}`", tensor.from));
        }
        match &tensor.to {
            Some(part) if self.runs(job, part) != Some(me) => {
                return Err(format!("this member does not run the part `{part}`"));
            }
            None if !results => return Err("this member takes no job's results".into()),
            _ => {}
        }
        let items = work.items.first().map_or(0, |i| i.items.len()) as u64;
        if tensor.step >= items {
            return Err(format!(
                "its step is {}, and the job has {items} items",
                tensor.step
            ));
        }
        if tensor.dtype != edge.dtype || tensor.bytes != edge.bytes {
            return Err(format!(
                "it is {:?} of {} bytes, and the edge carries {:?} of {}",
                tensor.dtype, tensor.bytes, edge.dtype, edge.bytes
            ));
        }
        Ok(edge)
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
fn devices(place: &Place) -> impl Iterator<Item = &DeviceId> {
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
    /// The count of the job's work it was taken for ([`Placed::follow`]).
    pub generation: u64,
    pub peer: String,
    pub tensor: Tensor,
    pub bytes: Vec<u8>,
}

/// Whether `a` and `b` are the work of one job, placed again with other items pending, rather than
/// of two jobs of one name: one graph, on the same items.
pub(crate) fn same_job(a: &Work, b: &Work) -> bool {
    a.graph == b.graph && a.items == b.items
}

/// What a member does with a tensor it takes: hands it to the part it enters, or, on the
/// coordinator, takes it as a result.
pub(crate) type Deliver = Arc<dyn Fn(Arrived) + Send + Sync>;

/// Takes or refuses a channel for a job that another member opened, as `placed` says. One taken
/// is served on a thread of its own ([`serve_channel`]); one refused is dropped unclosed.
/// `results` says whether this member takes the job's results: the coordinator's does.
pub(crate) fn answer(
    name: &str,
    placed: &Arc<Mutex<Placed>>,
    store: Option<&Arc<Store>>,
    deliver: &Deliver,
    results: bool,
    channel: TlsChannel,
) {
    let (peer, job) = (channel.peer().clone(), channel.job().to_string());
    let may = placed
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .may_open(&peer, &job);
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
        Err(why) => say(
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
        ),
    }
}

/// Serves a job's channel another member opened, until it closes it: gives each blob it asks for
/// as `placed` allows when it is asked ([`Placed::may_give`]), and takes each tensor it sends as
/// `placed` allows when it comes ([`Placed::may_receive`]), handing it to `deliver`. Anything else,
/// or anything not allowed, closes the channel.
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
    loop {
        let incoming = match channel.recv() {
            Ok(incoming) => incoming,
            Err(LinkError::Closed) => return,
            Err(e) => return ended(e),
        };
        let refused = match serde_json::from_slice::<Fetch>(&incoming.header) {
            Ok(Fetch::Ask { hash }) if incoming.body == 0 => {
                match give(name, placed, store, &peer, &job, hash, &mut channel) {
                    Ok(()) => continue,
                    Err(e) => return ended(e),
                }
            }
            Ok(other) => format!("said {other:?}, where it may only ask for blobs"),
            Err(_) => match serde_json::from_slice::<Tensor>(&incoming.header) {
                Ok(tensor) => {
                    // Taken for the work it was allowed by: if the job's work changes while its
                    // bytes are read, it goes to the old work's mailbox, not the new one's.
                    let may = || {
                        let placed = placed.lock().unwrap_or_else(|e| e.into_inner());
                        placed
                            .may_receive(name, &peer.member, &job, &tensor, results)
                            .map(|_| placed.generation(&job))
                    };
                    // The coordinator tells the members of a change one after another: the
                    // sender may have been told before this member was.
                    let settled = Instant::now() + SETTLE;
                    let mut allowed = may();
                    while allowed.is_err() && Instant::now() < settled {
                        thread::sleep(Duration::from_millis(50));
                        allowed = may();
                    }
                    let allowed = allowed.and_then(|generation| {
                        usize::try_from(incoming.body)
                            .ok()
                            .filter(|_| incoming.body == tensor.bytes)
                            .map(|length| (length, generation))
                            .ok_or_else(|| {
                                format!(
                                    "its body has {} bytes, and it says {}",
                                    incoming.body, tensor.bytes
                                )
                            })
                    });
                    match allowed {
                        Ok((length, generation)) => {
                            let mut bytes = vec![0; length];
                            if let Err(e) = channel.read_body(&mut bytes) {
                                return ended(e);
                            }
                            deliver(Arrived {
                                job: job.clone(),
                                generation,
                                peer: peer.member.clone(),
                                tensor,
                                bytes,
                            });
                            continue;
                        }
                        Err(why) => format!(
                            "sent what `{}` carries to {} at item {}, which is not taken: {why}",
                            tensor.from,
                            to_name(tensor.to.as_deref()),
                            tensor.step
                        ),
                    }
                }
                Err(_) => "said what is neither an ask for a blob nor a tensor".into(),
            },
        };
        say(
            name,
            format_args!(
                "`{}` {refused}, on the job `{job}`'s channel: closed",
                peer.member
            ),
        );
        break;
    }
    let _ = channel.close();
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
            graph: serde_json::from_value(graph).unwrap(),
            items: vec![mag_by::InputItems {
                input: "numbers".into(),
                items: vec!["a".into(), "b".into(), "c".into()],
            }],
            pending: vec![0, 1, 2],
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
        for (peer, t, why) in [
            (
                "phone",
                ok.clone(),
                "`phone` does not run the part `halves`",
            ),
            (
                "laptop",
                tensor("halves", Some("total"), 3, 16),
                "its step is 3",
            ),
            (
                "laptop",
                tensor("halves", Some("total"), 0, 8),
                "of 8 bytes",
            ),
            (
                "laptop",
                tensor("numbers", Some("halves"), 0, 16),
                "does not run",
            ),
            (
                "laptop",
                tensor("halves", None, 0, 16),
                "no edge from `halves` to a result",
            ),
        ] {
            let refused = server
                .may_receive("server", peer, "tally", &t, false)
                .unwrap_err();
            assert!(refused.contains(why), "{refused}");
        }
        // `laptop` runs `halves`, not `total`: it takes nothing for `total`.
        let laptop = Placed::of("laptop", &pool, announce, reads, "workstation", |_| {
            Some(work())
        });
        let refused = laptop
            .may_receive("laptop", "laptop", "tally", &ok, false)
            .unwrap_err();
        assert!(
            refused.contains("does not run the part `total`"),
            "{refused}"
        );
        // A result: only where results are taken.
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
        assert!(refused.contains("takes no job's results"), "{refused}");
    }
}
