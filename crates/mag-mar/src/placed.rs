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
//! No part runs yet, so a channel taken is closed at once ([`answer`]): the dialling end finds it
//! closed, where it finds a refused one cut short.

use std::fmt;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use mag_by::{Announced, Arrangement, Blob, CONTROL, Description, DeviceId, Fetch, Holding, Place};

use crate::member::say;
use crate::store::Store;
use crate::{ChannelEnd, Identity, Link, LinkError, Receiver, Sender, TlsChannel, TlsLink};

/// What is placed on one member: every job with a part on its devices or a blob it holds for
/// one, where each part of it is, the other members that hold those jobs' parts or the blobs its
/// parts read, as far as the coordinator can announce them, and those blobs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Placed {
    pub jobs: Vec<Arrangement>,
    pub peers: Vec<Announced>,
    /// The blobs its parts read that `holder` holds, and those it holds that others' parts read.
    pub blobs: Vec<Holding>,
}

impl Placed {
    /// What is placed on `member` in `pool`. `announce` gives the members the coordinator can
    /// announce, where each answers, the serial it joined on and its trust; a member that holds a
    /// part but is not attached now (gone, within its grace) is left out of `peers` until it
    /// joins again. `reads` gives the blobs a job's part reads, by the part's index in the graph,
    /// and `holder` is the member that holds them all, the coordinator: a part on it reads them
    /// where they are, and needs no `Holding`.
    pub fn of(
        member: &str,
        pool: &Description,
        announce: impl Fn(&str) -> Option<Announced>,
        reads: impl Fn(&str, usize) -> Vec<Blob>,
        holder: &str,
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
        others.sort_unstable();
        others.dedup();
        let peers = others.into_iter().filter_map(announce).collect();
        Placed { jobs, peers, blobs }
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
        let announced = self
            .peers
            .iter()
            .find(|p| p.member == peer.member)
            .ok_or_else(|| format!("`{}` is not announced", peer.member))?;
        if announced.trust < holding.keep {
            return Err(format!(
                "`{}` is announced at `{}`, below the blob's `{}`",
                peer.member, announced.trust, holding.keep
            ));
        }
        Ok(holding)
    }

    /// Whether this member holds a blob that `peer`'s parts read for `job`.
    fn holds_for(&self, me: &str, peer: &str, job: &str) -> bool {
        self.blobs
            .iter()
            .any(|b| b.job == job && b.holder == me && b.reader == peer)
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

/// Takes or refuses a channel for a job that another member opened, as `placed` says. One taken
/// from a member whose parts read blobs this member holds for the job is served on a thread of
/// its own, giving each blob asked for as `placed` allows ([`give`]); any other taken is closed,
/// since no part runs yet. One refused is dropped unclosed.
pub(crate) fn answer(
    name: &str,
    placed: &Arc<Mutex<Placed>>,
    store: Option<&Arc<Store>>,
    channel: TlsChannel,
) {
    let (peer, job) = (channel.peer().clone(), channel.job().to_string());
    let (may, serves) = {
        let placed = placed.lock().unwrap_or_else(|e| e.into_inner());
        (
            placed.may_open(&peer, &job),
            placed.holds_for(name, &peer.member, &job),
        )
    };
    match (may, store) {
        (Ok(()), Some(store)) if serves => {
            say(
                name,
                format_args!(
                    "takes the channel for the job `{job}` from `{}`, certificate {}, to give it \
                     the blobs it reads",
                    peer.member,
                    peer.serial_hex()
                ),
            );
            let (name, placed, store) = (name.to_string(), placed.clone(), store.clone());
            thread::spawn(move || give(&name, &placed, &store, channel));
        }
        (Ok(()), _) => {
            let closed = channel.close();
            say(
                name,
                format_args!(
                    "takes the channel for the job `{job}` from `{}`, certificate {}, and closes \
                     it: no part runs here yet{}",
                    peer.member,
                    peer.serial_hex(),
                    match closed {
                        Ok(()) => String::new(),
                        Err(e) => format!(" (closing it: {e})"),
                    }
                ),
            );
        }
        (Err(why), _) => say(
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

/// Gives the blobs a reader asks for on `channel`, each as `placed` allows when it is asked
/// ([`Placed::may_give`]), until the reader closes the channel.
fn give(name: &str, placed: &Mutex<Placed>, store: &Store, mut channel: TlsChannel) {
    let (peer, job) = (channel.peer().clone(), channel.job().to_string());
    loop {
        let hash = match channel.recv_word::<Fetch>() {
            Ok(Fetch::Ask { hash }) => hash,
            Ok(other) => {
                say(
                    name,
                    format_args!(
                        "`{}` said {other:?} on the job `{job}`'s channel, where it may only ask \
                         for blobs: closed",
                        peer.member
                    ),
                );
                break;
            }
            Err(LinkError::Closed) => return,
            Err(e) => {
                say(
                    name,
                    format_args!(
                        "the job `{job}`'s channel from `{}` ended ({e})",
                        peer.member
                    ),
                );
                return;
            }
        };
        let allowed = placed
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .may_give(name, &peer, &job, &hash)
            .cloned();
        let read = allowed.and_then(|holding| {
            let path = store
                .path(&hash)
                .ok_or_else(|| format!("{hash} is not in this member's store"))?;
            std::fs::read(&path)
                .map(|bytes| (holding, bytes))
                .map_err(|e| format!("{}: {e}", path.display()))
        });
        let sent = match read {
            Ok((holding, bytes)) => {
                let word = Fetch::Blob {
                    hash: hash.clone(),
                    bytes: bytes.len() as u64,
                };
                let header = serde_json::to_vec(&word).expect("a word is JSON");
                channel.send(&header, &bytes).map(|()| {
                    say(
                        name,
                        format_args!(
                            "gives `{}` {hash}, {} bytes, for the job `{}`",
                            peer.member, holding.bytes, holding.job
                        ),
                    )
                })
            }
            Err(reason) => {
                say(
                    name,
                    format_args!("does not give `{}` {hash}: {reason}", peer.member),
                );
                channel.send_word(&Fetch::NotGiven { hash, reason })
            }
        };
        if let Err(e) = sent {
            say(
                name,
                format_args!(
                    "the job `{job}`'s channel to `{}` failed ({e})",
                    peer.member
                ),
            );
            return;
        }
    }
    let _ = channel.close();
}

/// Takes the channels other members open to this one, on a thread of its own, each as
/// [`answer`] does.
pub(crate) fn serve(
    link: Arc<TlsLink>,
    name: String,
    placed: Arc<Mutex<Placed>>,
    store: Option<Arc<Store>>,
) {
    thread::spawn(move || {
        loop {
            match link.accept_any() {
                Ok(channel) => answer(&name, &placed, store.as_ref(), channel),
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
        let laptop = Placed::of("laptop", &pool, announce, reads, "workstation");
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
        let holder = Placed::of("workstation", &pool, announce, reads, "workstation");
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
        // With nothing read, the holder has no part in the job, and takes none of its channels.
        let nothing = Placed::of("workstation", &pool, announce, |_, _| vec![], "workstation");
        assert!(nothing.jobs.is_empty() && nothing.blobs.is_empty());
        assert_eq!(nothing.may_open(&laptop, "tally"), Err(NotTaken::NotPlaced));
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
        let holder = Placed::of("workstation", &pool, announce, reads, "workstation");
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
        let holder = Placed::of("workstation", &pool, outside, reads, "workstation");
        assert_eq!(
            holder.may_give("workstation", &laptop, "tally", "w"),
            Err("`laptop` is announced at `outside`, below the blob's `site`".into())
        );
        // At it: given.
        let at_keep = Placed::of("workstation", &pool, announce, reads, "workstation");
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
            let placed = Placed::of(member, &on_holder, announce, reads, "workstation");
            assert!(placed.blobs.is_empty(), "{member}: {:?}", placed.blobs);
        }
        let waiting = pool(vec![Place::Waiting, Place::On(device("laptop", 0))]);
        let holder = Placed::of("workstation", &waiting, announce, reads, "workstation");
        assert!(holder.blobs.is_empty() && holder.jobs.is_empty());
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
        );
        assert!(server.blobs.is_empty());
        assert_eq!(names(&server), ["laptop"]);
    }
}
