//! A member fetching the blobs its parts read from the members that hold them, as the coordinator
//! says where each is (`mag_by::Holding`).
//!
//! For each job and holder, it opens the job's channel to the holder, at the address its own start
//! file gives that member if it gives one, as the host wrote it, and otherwise where the
//! coordinator announced it. On the channel it asks for each blob in turn (`mag_by::Fetch`), and
//! keeps each it is given in its store once the bytes are checked against the hash. A blob it is
//! not given, or that fails its check, is said, and asked for again after a wait that doubles from
//! [`REDIAL_FIRST`] to [`REDIAL`], as the redial's does, for as long as what is placed here names
//! it, whether or not the coordinator says so again.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use mag_by::{Blob, Fetch, Holding, Peer, Refused};

use crate::member::{REDIAL, REDIAL_FIRST, say};
use crate::placed::Placed;
use crate::store::Store;
use crate::{Link, Receiver, Sender, TlsChannel, TlsLink};

/// The blobs being fetched now, by hash, so that one is not fetched twice at once. A hash stays in
/// it from the moment a fetch takes it until that fetch has it kept, or finds under this lock that
/// what is placed here no longer names it.
pub(crate) type Fetching = Arc<Mutex<BTreeSet<String>>>;

/// What a member's fetches share: who it is, its link and peers, what is placed on it now, its
/// store, and the blobs being fetched.
#[derive(Clone)]
pub(crate) struct Fetcher {
    pub(crate) name: String,
    pub(crate) link: Arc<TlsLink>,
    /// The start file's.
    pub(crate) peers: Vec<Peer>,
    /// What the coordinator said last is placed here: stored before [`fetch`] is called on it.
    pub(crate) placed: Arc<Mutex<Placed>>,
    pub(crate) store: Arc<Store>,
    pub(crate) fetching: Fetching,
}

/// Fetches, each holder on a thread of its own, every blob what is placed here now names this
/// member a reader of, that its store does not hold and no fetch is getting already.
pub(crate) fn fetch(fetcher: &Fetcher) {
    let fetching = fetcher.fetching.clone();
    let mut now = fetching.lock().unwrap_or_else(|e| e.into_inner());
    start(fetcher, &mut now, REDIAL_FIRST);
}

/// Takes, under the lock on `now`, every blob the current `Placed` names this member a reader of
/// that its store lacks and `now` does not hold, and starts a fetch for each job and holder. A
/// fetch that fails waits `wait` before the blobs it did not get are looked at again.
fn start(fetcher: &Fetcher, now: &mut BTreeSet<String>, wait: Duration) {
    let placed = fetcher
        .placed
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let mut by_holder: BTreeMap<(String, String), Vec<Holding>> = BTreeMap::new();
    for holding in placed.blobs.iter().filter(|b| b.reader == fetcher.name) {
        if fetcher.store.path(&holding.hash).is_some() || !now.insert(holding.hash.clone()) {
            continue;
        }
        by_holder
            .entry((holding.job.clone(), holding.holder.clone()))
            .or_default()
            .push(holding.clone());
    }
    for ((job, holder), wanted) in by_holder {
        let address = address(&fetcher.peers, &placed, &holder);
        let fetcher = fetcher.clone();
        thread::spawn(move || {
            let name = &fetcher.name;
            match address {
                Some(address) => match fetcher.link.open(&holder, &address, &job) {
                    Ok(channel) => ask(name, channel, &holder, &wanted, &fetcher.store),
                    Err(e) => say(
                        name,
                        format_args!(
                            "could not open the job `{job}`'s channel to `{holder}` at \
                             {address} to fetch {} blobs ({e})",
                            wanted.len()
                        ),
                    ),
                },
                None => say(
                    name,
                    format_args!(
                        "has no address for `{holder}`, which holds {} blobs of the job `{job}` \
                         its parts read",
                        wanted.len()
                    ),
                ),
            }
            let lacking = wanted.iter().any(|h| fetcher.store.path(&h.hash).is_none());
            if lacking {
                // Held as being fetched while it waits, so that what the coordinator says
                // meanwhile starts no second fetch of them.
                thread::sleep(wait);
            }
            let fetching = fetcher.fetching.clone();
            let mut now = fetching.lock().unwrap_or_else(|e| e.into_inner());
            for holding in &wanted {
                now.remove(&holding.hash);
            }
            if lacking {
                // Under the same lock as a new `Placed`'s fetch takes, and that `Placed` is
                // stored before it does: what it names is either taken here or there, never
                // left by both.
                start(&fetcher, &mut now, (wait * 2).min(REDIAL));
                for holding in &wanted {
                    let hash = &holding.hash;
                    if fetcher.store.path(hash).is_none() && !now.contains(hash) {
                        say(
                            name,
                            format_args!(
                                "stops fetching {hash}: what is placed here no longer names \
                                 it a reader of it"
                            ),
                        );
                    }
                }
            }
        });
    }
}

/// Where `member` answers: at the address the start file's `peers` give it, as the host wrote it,
/// if they give one, and otherwise where the coordinator announced it.
pub(crate) fn address(peers: &[Peer], placed: &Placed, member: &str) -> Option<String> {
    peers
        .iter()
        .find(|p| p.member == member)
        .and_then(|p| p.address.clone())
        .or_else(|| {
            placed
                .peers
                .iter()
                .find(|p| p.member == member)
                .and_then(|p| p.address.clone())
        })
}

/// Asks `holder` for each blob `wanted` on `channel`, keeping each it is given; then closes it.
fn ask(name: &str, mut channel: TlsChannel, holder: &str, wanted: &[Holding], store: &Store) {
    for holding in wanted {
        let hash = &holding.hash;
        let got = channel
            .send_word(&Fetch::Ask { hash: hash.clone() })
            .map_err(|e| e.to_string())
            .and_then(|()| receive(&mut channel, holding, store));
        match got {
            Ok(()) => say(
                name,
                format_args!(
                    "fetched {hash}, {} bytes, for the job `{}` from `{holder}`",
                    holding.bytes, holding.job
                ),
            ),
            Err(why) => {
                say(
                    name,
                    format_args!("did not fetch {hash} from `{holder}`: {why}"),
                );
                return;
            }
        }
    }
    let _ = channel.close();
}

/// Receives the holder's answer to one ask, and keeps the blob if given and checked.
fn receive(channel: &mut TlsChannel, holding: &Holding, store: &Store) -> Result<(), String> {
    let incoming = channel.recv().map_err(|e| e.to_string())?;
    let word: Fetch = match serde_json::from_slice(&incoming.header) {
        Ok(word) => word,
        // The holder took no channel for the job, and said why before it closed it.
        Err(e) => {
            return Err(match serde_json::from_slice::<Refused>(&incoming.header) {
                Ok(refused) => format!("refused: {}", refused.reason),
                Err(_) => e.to_string(),
            });
        }
    };
    match word {
        Fetch::Blob { hash, bytes } if hash == holding.hash && bytes == incoming.body => {
            if bytes != holding.bytes {
                return Err(format!(
                    "it gave {bytes} bytes, and the coordinator says the blob has {}",
                    holding.bytes
                ));
            }
            let mut body = vec![0; usize::try_from(bytes).map_err(|e| e.to_string())?];
            channel.read_body(&mut body).map_err(|e| e.to_string())?;
            let blob = Blob {
                hash,
                bytes,
                keep: holding.keep,
            };
            store
                .keep(&blob, &mut &body[..])
                .map(|_| ())
                .map_err(|e| e.to_string())
        }
        Fetch::NotGiven { hash, reason } if hash == holding.hash => {
            Err(format!("not given: {reason}"))
        }
        other => Err(format!("it answered {other:?}")),
    }
}
