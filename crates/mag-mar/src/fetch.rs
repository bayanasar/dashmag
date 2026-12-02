//! A member fetching the blobs its parts read from the members that hold them, as the coordinator
//! says where each is (`mag_by::Holding`).
//!
//! For each job and holder, it opens the job's channel to the holder, at the address its own start
//! file gives that member if it gives one, as the host wrote it, and otherwise where the
//! coordinator announced it. On the channel it asks for each blob in turn (`mag_by::Fetch`), and
//! keeps each it is given in its store once the bytes are checked against the hash. A blob it is
//! not given, or that fails its check, is said, and asked for again when the coordinator next
//! says what is placed here.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};
use std::thread;

use mag_by::{Blob, Fetch, Holding, Peer};

use crate::member::say;
use crate::placed::Placed;
use crate::store::Store;
use crate::{Link, Receiver, Sender, TlsChannel, TlsLink};

/// The blobs being fetched now, by hash, so that one is not fetched twice at once.
pub(crate) type Fetching = Arc<Mutex<BTreeSet<String>>>;

/// Fetches, each holder on a thread of its own, every blob `placed` names `name` a reader of that
/// `store` does not hold and no fetch is getting already. `peers` are the start file's.
pub(crate) fn fetch(
    name: &str,
    link: &Arc<TlsLink>,
    peers: &[Peer],
    placed: &Placed,
    store: &Arc<Store>,
    fetching: &Fetching,
) {
    let mut by_holder: BTreeMap<(String, String), Vec<Holding>> = BTreeMap::new();
    {
        let mut now = fetching.lock().unwrap_or_else(|e| e.into_inner());
        for holding in placed.blobs.iter().filter(|b| b.reader == name) {
            if store.path(&holding.hash).is_some() || !now.insert(holding.hash.clone()) {
                continue;
            }
            by_holder
                .entry((holding.job.clone(), holding.holder.clone()))
                .or_default()
                .push(holding.clone());
        }
    }
    for ((job, holder), wanted) in by_holder {
        let address = address(peers, placed, &holder);
        let (name, link, store, fetching) = (
            name.to_string(),
            link.clone(),
            store.clone(),
            fetching.clone(),
        );
        thread::spawn(move || {
            match address {
                Some(address) => match link.open(&holder, &address, &job) {
                    Ok(channel) => ask(&name, channel, &holder, &wanted, &store),
                    Err(e) => say(
                        &name,
                        format_args!(
                            "could not open the job `{job}`'s channel to `{holder}` at \
                             {address} to fetch {} blobs ({e})",
                            wanted.len()
                        ),
                    ),
                },
                None => say(
                    &name,
                    format_args!(
                        "has no address for `{holder}`, which holds {} blobs of the job `{job}` \
                         its parts read",
                        wanted.len()
                    ),
                ),
            }
            let mut now = fetching.lock().unwrap_or_else(|e| e.into_inner());
            for holding in &wanted {
                now.remove(&holding.hash);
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
    let word: Fetch = serde_json::from_slice(&incoming.header).map_err(|e| e.to_string())?;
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
