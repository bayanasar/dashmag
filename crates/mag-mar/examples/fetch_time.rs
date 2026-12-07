//! `fetch_time`: the time a member takes to fetch blobs from another, on the wire a member's
//! fetch uses, with the time split into its parts, as a measure of the fetch path apart from the
//! rest of a job.
//!
//!     fetch_time hold START LIST FILE...
//!         keeps each FILE in a store of its own, writes each blob's hash and bytes to LIST,
//!         and answers asks for them on any channel a member of the pool opens to it, as a
//!         member gives a blob: the whole file read, then sent as one message
//!     fetch_time fetch START HOLDER ADDRESS LIST [--ahead N] [--keep synced|unsynced|none]
//!                      [--count N]
//!         asks HOLDER at ADDRESS for each blob of LIST in turn on one channel, as a member's
//!         fetch does, or for the first N, and prints the time each part took, so far after
//!         every 100 blobs and in all at the end
//!
//! START is a member's start file: its credentials are the ones used, and in `hold` the address
//! it listens at. The store is `fetch-time-<member>` beside the start file, emptied first.
//!
//! `--ahead N` keeps N asks unanswered at once (1 by default, as a member's fetch was before it
//! kept 8). `--keep` keeps each blob as a member's fetch does, synced (by default); unsynced, with
//! one sync of the store at the end, counted; or not at all, its bytes read and dropped. Each
//! blob's time is split into the wait from its ask to its answer's header, the reading of its body,
//! and its keeping (hashing, writing, and the sync if any). With several asks at once a blob's wait
//! overlaps the reading and keeping of those asked before it, so the waits' sum is no part of the
//! wall time; the wall time and the rate are what compare. Run it with `--release`.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use mag_by::{Blob, Fetch, Start, Trust};
use mag_mar::store::Store;
use mag_mar::{Credentials, Link, Receiver, Sender, TlsLink};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let run = match args.split_first() {
        Some((first, rest)) if first == "hold" => hold(rest),
        Some((first, rest)) if first == "fetch" => fetch(rest),
        _ => Err(
            "usage: fetch_time hold START LIST FILE... | fetch START HOLDER ADDRESS LIST \
                  [--ahead N] [--keep synced|unsynced|none]"
                .into(),
        ),
    };
    match run {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("fetch_time: {e}");
            ExitCode::from(2)
        }
    }
}

/// The start file at `path`, its credentials, and a new empty store beside it.
fn begin(path: &str) -> Result<(Start, Credentials, Store), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let start = Start::from_json(&text).map_err(|e| format!("{path}: {e}"))?;
    let credentials = Credentials::from_start(&start).map_err(|e| e.to_string())?;
    let dir: PathBuf = Path::new(path)
        .parent()
        .unwrap_or(Path::new("."))
        .join(format!("fetch-time-{}", start.member));
    if dir.exists() {
        std::fs::remove_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let store = Store::open(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    Ok((start, credentials, store))
}

fn hold(args: &[String]) -> Result<(), String> {
    let [start, list, files @ ..] = args else {
        return Err("hold START LIST FILE...".into());
    };
    let (start, credentials, store) = begin(start)?;
    let listen = start
        .listen
        .clone()
        .ok_or("the start file gives no address to listen at")?;
    let mut lines = String::new();
    for file in files {
        let (_, hash, bytes) = store
            .put_file(Path::new(file))
            .map_err(|e| format!("{file}: {e}"))?;
        lines.push_str(&format!("{hash} {bytes}\n"));
    }
    std::fs::write(list, lines).map_err(|e| format!("{list}: {e}"))?;
    let link = TlsLink::bind(credentials, listen.as_str()).map_err(|e| e.to_string())?;
    eprintln!(
        "`{}` holds {} blobs, listed in {list}, and answers at {listen}",
        start.member,
        files.len()
    );
    let store = Arc::new(store);
    loop {
        let mut channel = match link.accept_any() {
            Ok(channel) => channel,
            Err(e) => {
                eprintln!("refused a channel: {e}");
                continue;
            }
        };
        let store = store.clone();
        thread::spawn(move || {
            let mut given = 0u64;
            while let Ok(incoming) = channel.recv() {
                let Ok(Fetch::Ask { hash }) = serde_json::from_slice(&incoming.header) else {
                    eprintln!("an ask was expected");
                    return;
                };
                // As a member gives a blob: the whole file read, then sent as one message.
                let sent = match store.path(&hash).map(std::fs::read) {
                    Some(Ok(bytes)) => {
                        let word = Fetch::Blob {
                            hash,
                            bytes: bytes.len() as u64,
                        };
                        let header = serde_json::to_vec(&word).expect("a word");
                        channel.send(&header, &bytes)
                    }
                    _ => channel.send_word(&Fetch::NotGiven {
                        hash,
                        reason: "not held".into(),
                    }),
                };
                if sent.is_err() {
                    return;
                }
                given += 1;
            }
            eprintln!("gave {given} blobs on a channel, which ended");
        });
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Keep {
    Synced,
    Unsynced,
    None,
}

fn fetch(args: &[String]) -> Result<(), String> {
    let [start, holder, address, list, options @ ..] = args else {
        return Err("fetch START HOLDER ADDRESS LIST [--ahead N] [--keep ...] [--count N]".into());
    };
    let (mut ahead, mut keep, mut count) = (1usize, Keep::Synced, usize::MAX);
    let mut options = options.iter();
    while let Some(option) = options.next() {
        let value = options.next().ok_or(format!("{option} takes a value"))?;
        match (option.as_str(), value.as_str()) {
            ("--ahead", n) => ahead = n.parse().map_err(|_| format!("--ahead {n}"))?,
            ("--count", n) => count = n.parse().map_err(|_| format!("--count {n}"))?,
            ("--keep", "synced") => keep = Keep::Synced,
            ("--keep", "unsynced") => keep = Keep::Unsynced,
            ("--keep", "none") => keep = Keep::None,
            _ => return Err(format!("{option} {value}: not taken")),
        }
    }
    let ahead = ahead.max(1);
    let text = std::fs::read_to_string(list).map_err(|e| format!("{list}: {e}"))?;
    let blobs: Vec<(String, u64)> = text
        .lines()
        .filter_map(|l| {
            let (hash, bytes) = l.split_once(' ')?;
            Some((hash.to_string(), bytes.parse().ok()?))
        })
        .take(count)
        .collect();
    let (_, credentials, store) = begin(start)?;
    let link = TlsLink::new(credentials).map_err(|e| e.to_string())?;

    let opening = Instant::now();
    let mut channel = link
        .open(holder, address, "fetch-time")
        .map_err(|e| e.to_string())?;
    let opened = opening.elapsed().as_secs_f64();

    let start = Instant::now();
    let (mut wait, mut body, mut keeping) = (0.0f64, 0.0f64, 0.0f64);
    let mut waits = Vec::with_capacity(blobs.len());
    let mut asked: VecDeque<(usize, Instant)> = VecDeque::new();
    let mut next = 0;
    let mut total = 0u64;
    let mut buffer = Vec::new();
    while next < blobs.len() || !asked.is_empty() {
        while next < blobs.len() && asked.len() < ahead {
            channel
                .send_word(&Fetch::Ask {
                    hash: blobs[next].0.clone(),
                })
                .map_err(|e| e.to_string())?;
            asked.push_back((next, Instant::now()));
            next += 1;
        }
        let (i, at) = asked.pop_front().expect("an ask");
        let incoming = channel.recv().map_err(|e| e.to_string())?;
        let header = Instant::now();
        let waited = header.duration_since(at).as_secs_f64();
        wait += waited;
        waits.push(waited);
        let (hash, bytes) = &blobs[i];
        match serde_json::from_slice(&incoming.header) {
            Ok(Fetch::Blob { hash: h, bytes: b }) if &h == hash && b == *bytes => {}
            other => return Err(format!("for {hash}: {other:?}")),
        }
        buffer.resize(*bytes as usize, 0);
        channel.read_body(&mut buffer).map_err(|e| e.to_string())?;
        let read = Instant::now();
        body += read.duration_since(header).as_secs_f64();
        let blob = Blob {
            hash: hash.clone(),
            bytes: *bytes,
            keep: Trust::Owner,
        };
        match keep {
            Keep::Synced => {
                store
                    .keep(&blob, &mut &buffer[..])
                    .map_err(|e| e.to_string())?;
            }
            Keep::Unsynced => {
                let (_, h, _) = store
                    .put_unsynced(&mut &buffer[..])
                    .map_err(|e| e.to_string())?;
                if &h != hash {
                    return Err(format!("{hash} arrived as {h}"));
                }
            }
            Keep::None => {}
        }
        keeping += read.elapsed().as_secs_f64();
        total += bytes;
        if waits.len() % 100 == 0 {
            let so_far = start.elapsed().as_secs_f64();
            eprintln!(
                "{} blobs in {so_far:.1} s: {:.2} MB/s; waiting {wait:.1} s, reading {body:.1} \
                 s, keeping {keeping:.1} s",
                waits.len(),
                total as f64 / so_far / 1e6
            );
        }
    }
    let synced = Instant::now();
    if keep == Keep::Unsynced {
        store.sync().map_err(|e| e.to_string())?;
    }
    let sync = synced.elapsed().as_secs_f64();
    let wall = start.elapsed().as_secs_f64();
    let _ = channel.close();

    waits.sort_by(f64::total_cmp);
    let median = waits.get(waits.len() / 2).copied().unwrap_or(0.0);
    let keep = match keep {
        Keep::Synced => "synced each",
        Keep::Unsynced => "unsynced, one sync at the end",
        Keep::None => "not kept",
    };
    println!(
        "{} blobs, {total} bytes, from `{holder}` at {address}; {ahead} asks at once; {keep}",
        blobs.len()
    );
    println!("channel opened in {opened:.3} s");
    println!(
        "wall {wall:.3} s: {:.2} MB/s, {:.1} blobs/s",
        total as f64 / wall / 1e6,
        blobs.len() as f64 / wall
    );
    println!(
        "  waiting for an answer {wait:.3} s (median {:.2} ms a blob; with several asks at once \
         the waits overlap, and their sum may pass the wall time), reading bodies {body:.3} s \
         ({:.2} MB/s while reading), keeping {keeping:.3} s, the last sync {sync:.3} s",
        median * 1e3,
        total as f64 / body.max(1e-9) / 1e6
    );
    Ok(())
}
