//! A member fetching the blobs its parts read from the members that hold them, as the coordinator
//! says where each is (`mag_by::Holding`), in the order its runners need them.
//!
//! For each job and holder one fetch follows what is placed here for as long as it names this
//! member a reader of a blob of that job the holder holds; for a job with a loop
//! ([`crate::rollouts`]) three do, one a [`Lane`], so that no item waits for a version's bytes. It
//! fetches in rounds: each round it takes the blobs its runners need that the store lacks, in the
//! order they need them ([`wanted`]), and asks for them on one channel to the holder, opened at
//! the address its own start file gives that member if it gives one, as the host wrote it, and
//! otherwise where the coordinator announced it, and closed when the round ends. It keeps
//! [`AHEAD`] asks unanswered at once (`mag_by::Fetch`), so that the link does not stand idle for
//! a round trip between two blobs, and keeps each blob it is given in its store once the bytes
//! are checked against the hash. A blob it is not given, or that fails its check, is said, and
//! the round is made again after a wait that doubles from [`REDIAL_FIRST`] to [`REDIAL`], as the
//! redial's does, for as long as what is placed here names it, whether or not the coordinator
//! says so again. One it was given and could not write to its store, as on a full disk, it
//! remembers ([`Wants::unkept`]), and the part that needs it fails. With nothing to fetch it waits
//! until it is told more: a new `Placed`, or items given to a copy here ([`Wants::given`]).
//!
//! The order: first the weights of every part placed here, then the job's items, as its runners
//! will take them: the pending items in order for a part that runs through every item, and for a
//! copy of a part whose copies share the items ([`mag_by::Graph::shares`]) the batches given to
//! the copies here, in the order given. An item no copy here was given is not fetched: another
//! copy runs it.
//!
//! And the probe ([`probe`]): once a program, before its first join, a member times one ask of
//! [`crate::member::PROBE_BYTES`] bytes the coordinator makes, on a probe channel of its own
//! (`mag_by::PROBE`), so that a program that has fetched nothing yet states a rate. The probe's
//! rate stands until the member's own rounds have kept as many bytes, and theirs from then
//! ([`Fetched::rate`]). It is the rate of the link to the coordinator, not to the member a weight
//! will come from: one figure for every link, as the rounds' rate is too.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use mag_by::{Blob, Fetch, Holding, PROBE, Peer, Refused, Work};

use crate::member::{PROBE_WITHIN, REDIAL, REDIAL_FIRST, say};
use crate::placed::Placed;
use crate::store::{Store, StoreError};
use crate::{Channel, Link, Receiver, Sender, TlsChannel, TlsLink};

/// The asks a fetch keeps unanswered at once on its channel. One a round trip leaves the link
/// idle between two blobs: on a link of 16 MB/s and 7 ms, 300 blobs of 0.6 MB came at 6.8 MB/s
/// one at a time, and at 18.0 with 8 at once, the rate of one blob of 1 GB on that link.
///
/// Not bounded in bytes as well, though the designer's answer asked for 64 MiB of blobs asked and
/// not yet kept: the holder answers one ask at a time, in order, and this end reads and keeps one
/// answer at a time, so what an ask holds here is its place in the line, not its bytes. What the
/// count alone costs is after a failure, when the round drops up to 7 blobs already on the way,
/// which may be checkpoints, and asks for them again.
pub(crate) const AHEAD: usize = 8;

/// How long a fetch with nothing to fetch waits before it looks again unasked.
const IDLE: Duration = Duration::from_secs(1);

/// Which of a job's blobs a fetch follows. Each has a thread and a channel of its own, so that none
/// waits for what another has on its way: a copy runs its items under the version it holds while
/// the next is fetched, and the learner steps on its batch meanwhile.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Lane {
    /// The weights the job's graph names and its items: every blob, where the job has no loop.
    Submitted,
    /// The versions of a loop's weight, one blob a round: so one is on its way at a time, and the
    /// next asked for is the one named then, none superseded meanwhile.
    Versions,
    /// The batches given to a loop's learner here ([`Wants::batch`]).
    Batches,
}

/// The job, the holder and the lane a fetch follows.
type Followed = (String, String, Lane);

/// The fetches following now, so that no two follow the same. One stays in it from the moment it
/// starts until it finds, under this lock, that what is placed here no longer names this member a
/// reader of a blob of the job the holder holds.
pub(crate) type Fetching = Arc<Mutex<BTreeSet<Followed>>>;

/// The blobs a round asks for now, by hash, so that two fetches, of two jobs that read one blob,
/// do not fetch it both at once: a round leaves out what another takes, and looks again once it
/// has ended.
pub(crate) type Taking = Arc<Mutex<BTreeSet<String>>>;

/// The bytes this member has fetched and the seconds it took, from asking for a blob to keeping
/// it, and the probe it timed before its first join, if it did: its fetch rate ([`Fetched::rate`]),
/// which it says when it joins ([`mag_by::Member::fetch_bytes_per_second`]), and while joined
/// once it has moved ([`crate::member::RESTATE_FACTOR`]). A round is timed from its first ask to
/// the last blob it kept, so that blobs asked for [`AHEAD`] at once are not timed twice; a round
/// that ends without a blob kept adds nothing.
#[derive(Clone, Default)]
pub(crate) struct Fetched {
    tally: Arc<Mutex<Tally>>,
    /// Called after each round that kept blobs, its bytes and seconds added: the member program
    /// looks then whether its rate has moved enough to say it, and what it was asked to fetch
    /// ahead it now holds. A round that kept only blobs of no bytes, or in no time, calls it too.
    kept: Option<Arc<dyn Fn() + Send + Sync>>,
}

/// The bytes kept by the rounds and their seconds, and the probe's bytes and seconds.
#[derive(Default)]
struct Tally {
    bytes: u64,
    seconds: f64,
    probe: Option<(u64, f64)>,
}

impl Fetched {
    /// A tally that calls `kept` after each round that kept blobs, its bytes and seconds added.
    pub(crate) fn telling(kept: impl Fn() + Send + Sync + 'static) -> Fetched {
        Fetched {
            tally: Arc::default(),
            kept: Some(Arc::new(kept)),
        }
    }

    /// Adds a round's bytes kept and seconds, where it kept some bytes in some time, and tells
    /// the member program of a round that kept any blob, `blobs` the count it kept.
    pub(crate) fn add(&self, blobs: usize, bytes: u64, seconds: f64) {
        if bytes > 0 && seconds.is_finite() && seconds > 0.0 {
            let mut tally = self.tally.lock().unwrap_or_else(|e| e.into_inner());
            tally.bytes = tally.bytes.saturating_add(bytes);
            tally.seconds += seconds;
        }
        if blobs == 0 {
            return;
        }
        if let Some(kept) = &self.kept {
            kept();
        }
    }

    /// The probe timed before the first join ([`probe`]): `bytes` in `seconds`. A probe of no
    /// bytes, or of no time, is none.
    pub(crate) fn probed(&self, bytes: u64, seconds: f64) {
        if bytes == 0 || !seconds.is_finite() || seconds <= 0.0 {
            return;
        }
        self.tally.lock().unwrap_or_else(|e| e.into_inner()).probe = Some((bytes, seconds));
    }

    /// Its rate in bytes a second: the probe's, until the rounds have kept at least the probe's
    /// bytes; from then, or with no probe, the rounds', all of them, or none before a blob is
    /// kept. Not the two averaged: the probe times one ask of the coordinator's bytes, and once
    /// the rounds have kept as many they time the member's own fetches over as many bytes.
    pub(crate) fn rate(&self) -> Option<f64> {
        let tally = self.tally.lock().unwrap_or_else(|e| e.into_inner());
        match tally.probe {
            Some((bytes, seconds)) if tally.bytes < bytes => Some(bytes as f64 / seconds),
            _ => {
                (tally.bytes > 0 && tally.seconds > 0.0).then(|| tally.bytes as f64 / tally.seconds)
            }
        }
    }
}

/// Times one probe of `bytes` from the coordinator `coordinator`, dialled at `address`, on a probe
/// channel of its own (`mag_by::PROBE`): its bytes and its seconds, from the ask to the last of
/// them read, or why not. Nothing of them is kept: they are read and dropped a piece at a time.
/// The whole of it, the channel's opening with it, takes no longer than [`PROBE_WITHIN`].
pub(crate) fn probe(
    link: &TlsLink,
    coordinator: &str,
    address: &str,
    bytes: u64,
) -> Result<(u64, f64), String> {
    let by = Instant::now() + PROBE_WITHIN;
    let channel = link
        .open(coordinator, address, PROBE)
        .map_err(|e| format!("its channel did not open ({e})"))?;
    let (mut sending, mut receiving) = channel.split();
    let began = Instant::now();
    sending
        .send_word(&Fetch::Probe { bytes })
        .map_err(|e| format!("the ask was not sent ({e})"))?;
    let left = by.saturating_duration_since(Instant::now());
    receiving
        .wait_at_most(left.max(Duration::from_millis(1)))
        .map_err(|e| e.to_string())?;
    let incoming = receiving.recv().map_err(|e| e.to_string())?;
    match serde_json::from_slice::<Fetch>(&incoming.header) {
        Ok(Fetch::Probed { bytes: given }) if given == bytes && incoming.body == bytes => {}
        Ok(other) => {
            return Err(format!(
                "it answered {other:?}, with {} bytes",
                incoming.body
            ));
        }
        Err(e) => {
            return Err(match serde_json::from_slice::<Refused>(&incoming.header) {
                Ok(refused) => format!("refused: {}", refused.reason),
                Err(_) => e.to_string(),
            });
        }
    }
    receiving
        .drop_body_by(by)
        .map_err(|e| format!("its bytes were not all read within {PROBE_WITHIN:?} ({e})"))?;
    let seconds = began.elapsed().as_secs_f64();
    let _ = sending.close();
    Ok((bytes, seconds))
}

/// What the runners here want fetched besides what is placed here: the items given to the copies
/// here, and the batches given to a learner here, by job and submission, in the order given; what
/// was fetched for them and could not be kept; and a count of every change to what they want or to
/// what is placed, which a fetch with nothing to fetch waits on.
#[derive(Default)]
pub(crate) struct Wants {
    state: Mutex<WantsState>,
    changed: Condvar,
}

#[derive(Default)]
struct WantsState {
    told: u64,
    /// By job and submission.
    given: BTreeMap<(String, u64), Given>,
    /// By job and submission, each blob the store could not be written with last, and why.
    unkept: BTreeMap<(String, u64), BTreeMap<String, String>>,
}

/// What the runners of one submission were given.
#[derive(Clone, Default)]
struct Given {
    items: Vec<u64>,
    /// Each batch's blob.
    batches: Vec<String>,
}

impl Wants {
    /// The copies here were given `items` of `job`'s submission `submission`.
    pub(crate) fn given(&self, of: (&str, u64), items: &[u64]) {
        self.add(of, |given| given.items.extend_from_slice(items));
    }

    /// The learner here was given the batch `hash` of `job`'s submission `submission`.
    pub(crate) fn batch(&self, of: (&str, u64), hash: &str) {
        self.add(of, |given| given.batches.push(hash.into()));
    }

    fn add(&self, (job, submission): (&str, u64), add: impl FnOnce(&mut Given)) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        add((state.given)
            .entry((job.to_string(), submission))
            .or_default());
        state.told += 1;
        self.changed.notify_all();
    }

    /// Whether the blob `hash` of `job`'s submission `submission`, fetched, was kept; if its bytes
    /// could not be written to the store, why.
    fn kept(&self, (job, submission): (&str, u64), hash: &str, kept: Result<(), String>) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let unkept = (state.unkept)
            .entry((job.to_string(), submission))
            .or_default();
        match kept {
            Ok(()) => unkept.remove(hash),
            Err(why) => unkept.insert(hash.into(), why),
        };
    }

    /// Why the store could not be written with the blob `hash` of `job`'s submission `submission`
    /// when it was fetched last, if it could not.
    pub(crate) fn unkept(&self, (job, submission): (&str, u64), hash: &str) -> Option<String> {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        (state.unkept.get(&(job.to_string(), submission)))?
            .get(hash)
            .cloned()
    }

    /// What is placed here changed: what was given of a submission that is not the job's work here
    /// now is dropped. Of another arrangement it is not: a copy that stays runs what it was given
    /// before ([`crate::work`]).
    fn placed(&self, placed: &Placed) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let here = |(job, submission): &(String, u64)| placed.submission(job) == Some(*submission);
        state.given.retain(|of, _| here(of));
        state.unkept.retain(|of, _| here(of));
        state.told += 1;
        self.changed.notify_all();
    }

    fn told(&self) -> u64 {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).told
    }

    /// Waits until told more than `told`, or [`IDLE`] has passed.
    fn wait(&self, told: u64) {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let _ = self
            .changed
            .wait_timeout_while(state, IDLE, |s| s.told == told);
    }

    fn of(&self, job: &str, submission: u64) -> Given {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state
            .given
            .get(&(job.to_string(), submission))
            .cloned()
            .unwrap_or_default()
    }
}

/// What a member's fetches share: who it is, its link and peers, what is placed on it now, its
/// store, what its runners want, and the fetches following now.
#[derive(Clone)]
pub(crate) struct Fetcher {
    pub(crate) name: String,
    pub(crate) link: Arc<TlsLink>,
    /// The start file's.
    pub(crate) peers: Vec<Peer>,
    /// What the coordinator said last is placed here: stored before [`fetch`] is called on it.
    pub(crate) placed: Arc<Mutex<Placed>>,
    pub(crate) store: Arc<Store>,
    pub(crate) wants: Arc<Wants>,
    pub(crate) fetching: Fetching,
    pub(crate) taking: Taking,
    pub(crate) fetched: Fetched,
}

/// Starts a fetch, on a thread of its own, for each lane of each job and holder of which what is
/// placed here now names this member a reader of a blob, and that no fetch follows already; and
/// tells those that do that what is placed changed.
pub(crate) fn fetch(fetcher: &Fetcher) {
    let fetching = fetcher.fetching.clone();
    let mut now = fetching.lock().unwrap_or_else(|e| e.into_inner());
    let named: BTreeSet<Followed> = {
        let placed = fetcher.placed.lock().unwrap_or_else(|e| e.into_inner());
        fetcher.wants.placed(&placed);
        let pairs: BTreeSet<(&str, &str)> = (placed.blobs.iter())
            .filter(|b| b.reader == fetcher.name)
            .map(|b| (b.job.as_str(), b.holder.as_str()))
            .collect();
        (pairs.into_iter())
            .flat_map(|(job, holder)| {
                let of = move |&lane| (job.to_string(), holder.to_string(), lane);
                lanes(&placed, job).iter().map(of)
            })
            .collect()
    };
    for followed in named {
        if now.insert(followed.clone()) {
            let fetcher = fetcher.clone();
            thread::spawn(move || follow(&fetcher, &followed));
        }
    }
}

/// The lanes of `job`'s blobs, as it is placed here.
fn lanes(placed: &Placed, job: &str) -> &'static [Lane] {
    match (placed.work(job)).and_then(|work| crate::rollouts::learner(&work.graph)) {
        Some(_) => &[Lane::Submitted, Lane::Versions, Lane::Batches],
        None => &[Lane::Submitted],
    }
}

/// The fetch of the blobs of `followed`, in rounds, until what is placed here names none of its job
/// that its holder holds for this member.
fn follow(fetcher: &Fetcher, followed: &Followed) {
    let (job, holder, lane) = followed;
    let name = &fetcher.name;
    let mut wait = REDIAL_FIRST;
    // The blobs of the last round that failed, to say which of them it stops fetching.
    let mut failed: Vec<Holding> = Vec::new();
    loop {
        let told = fetcher.wants.told();
        let (wanted, address) = wanted(fetcher, (job, *lane), holder);
        let wanted = take(fetcher, wanted);
        for holding in failed.drain(..) {
            let hash = &holding.hash;
            if fetcher.store.path(hash).is_none() && !wanted.iter().any(|w| w.hash == *hash) {
                say(
                    name,
                    format_args!(
                        "stops fetching {hash}: what is placed here no longer names it a reader \
                         of it"
                    ),
                );
            }
        }
        if wanted.is_empty() {
            {
                // Under the same lock as a new `Placed`'s fetch takes, and that `Placed` is
                // stored before it does: what it names is either followed here or there.
                let mut now = fetcher.fetching.lock().unwrap_or_else(|e| e.into_inner());
                if !names(fetcher, followed) {
                    now.remove(followed);
                    return;
                }
            }
            fetcher.wants.wait(told);
            continue;
        }
        let fetched = match address {
            Some(address) => match fetcher.link.open(holder, &address, job) {
                Ok(channel) => ask(name, channel, holder, &wanted, fetcher),
                Err(e) => {
                    say(
                        name,
                        format_args!(
                            "could not open the job `{job}`'s channel to `{holder}` at \
                             {address} to fetch {} blobs ({e})",
                            wanted.len()
                        ),
                    );
                    false
                }
            },
            None => {
                say(
                    name,
                    format_args!(
                        "has no address for `{holder}`, which holds {} blobs of the job `{job}` \
                         its parts read",
                        wanted.len()
                    ),
                );
                false
            }
        };
        {
            let mut taking = fetcher.taking.lock().unwrap_or_else(|e| e.into_inner());
            for holding in &wanted {
                taking.remove(&holding.hash);
            }
        }
        if fetched {
            wait = REDIAL_FIRST;
        } else {
            thread::sleep(wait);
            wait = (wait * 2).min(REDIAL);
            failed = wanted;
        }
    }
}

/// Of `wanted`, those no other round asks for now, taken for this one.
fn take(fetcher: &Fetcher, wanted: Vec<Holding>) -> Vec<Holding> {
    let mut taking = fetcher.taking.lock().unwrap_or_else(|e| e.into_inner());
    wanted
        .into_iter()
        .filter(|h| taking.insert(h.hash.clone()))
        .collect()
}

/// Whether what is placed here names this member a reader of a blob of `followed`'s job that its
/// holder holds, and gives the job its lane.
fn names(fetcher: &Fetcher, (job, holder, lane): &Followed) -> bool {
    let placed = fetcher.placed.lock().unwrap_or_else(|e| e.into_inner());
    lanes(&placed, job).contains(lane)
        && (placed.blobs.iter())
            .any(|b| b.job == *job && b.holder == *holder && b.reader == fetcher.name)
}

/// The blobs of `job` on `lane` that `holder` holds which the runners here need and the store
/// lacks, in the order they need them, and where `holder` answers. Of those submitted, first the
/// weights, by hash; then the items, as the runners will take them; without the job's work here,
/// all of them, by hash. Of a loop's batches, those given. Of its versions one: a blob that is none
/// of these, and so may be a batch not given yet, which is fetched all the same.
fn wanted(
    fetcher: &Fetcher,
    (job, lane): (&str, Lane),
    holder: &str,
) -> (Vec<Holding>, Option<String>) {
    let me = fetcher.name.as_str();
    let (ordered, address) = {
        let placed = fetcher.placed.lock().unwrap_or_else(|e| e.into_inner());
        let mut holdings: BTreeMap<&str, &Holding> = placed
            .blobs
            .iter()
            .filter(|b| b.job == job && b.holder == holder && b.reader == me)
            .map(|b| (b.hash.as_str(), b))
            .collect();
        let mut given = Given::default();
        if let Some(work) = placed.work(job) {
            given = fetcher.wants.of(job, work.submission);
            let made = made(work);
            holdings.retain(|&hash, _| match lane {
                Lane::Submitted => !made(hash),
                Lane::Versions => made(hash) && !given.batches.iter().any(|b| b == hash),
                Lane::Batches => given.batches.iter().any(|b| b == hash),
            });
        }
        let address = address(&fetcher.peers, &placed, holder);
        let ordered: Vec<Holding> = match (placed.work(job), placed.arrangement(job)) {
            (Some(work), Some(arrangement)) => {
                let items: BTreeSet<&str> = work
                    .items
                    .iter()
                    .flat_map(|i| i.items.iter().map(String::as_str))
                    .collect();
                let graph = &work.graph;
                // A part's weight first, even one whose bytes are also an item's: a copy makes
                // its unit, which reads them, before it pulls any item.
                let weights: BTreeSet<&str> = graph
                    .parts
                    .iter()
                    .flat_map(|p| p.weights.iter().map(|w| w.hash.as_str()))
                    .collect();
                let mut ordered: Vec<&Holding> = holdings
                    .values()
                    .filter(|h| {
                        weights.contains(h.hash.as_str()) || !items.contains(h.hash.as_str())
                    })
                    .copied()
                    .collect();
                let places = &arrangement.places;
                let parts = crate::placed::parts_run(graph, places, me);
                let shared = |p: usize| graph.shares(p, &places[p]);
                let mut order: Vec<u64> = Vec::new();
                if parts.iter().any(|&p| !shared(p)) {
                    order.extend(&work.pending);
                }
                if parts.iter().any(|&p| shared(p)) {
                    order.extend(&given.items);
                }
                let mut seen: BTreeSet<&str> = ordered.iter().map(|h| h.hash.as_str()).collect();
                for item in order {
                    let Ok(i) = usize::try_from(item) else {
                        continue;
                    };
                    for input in &work.items {
                        if let Some(holding) = input
                            .items
                            .get(i)
                            .and_then(|hash| holdings.get(hash.as_str()))
                            && seen.insert(holding.hash.as_str())
                        {
                            ordered.push(holding);
                        }
                    }
                }
                ordered.into_iter().cloned().collect()
            }
            _ => holdings.values().map(|h| (*h).clone()).collect(),
        };
        (ordered, address)
    };
    let mut lacking: Vec<Holding> = ordered
        .into_iter()
        .filter(|h| fetcher.store.path(&h.hash).is_none())
        .collect();
    if lane == Lane::Versions {
        lacking.truncate(1);
    }
    (lacking, address)
}

/// Whether a blob of `work`'s job was made by its loop: a version of its weight, or a batch of its
/// learner's, and so neither a weight its graph names nor an item.
fn made(work: &Work) -> impl Fn(&str) -> bool {
    let submitted: Option<BTreeSet<&str>> = crate::rollouts::learner(&work.graph).map(|_| {
        let weights = work.graph.parts.iter().flat_map(|p| &p.weights);
        let items = work.items.iter().flat_map(|input| &input.items);
        (weights.map(|w| w.hash.as_str()))
            .chain(items.map(String::as_str))
            .collect()
    });
    move |hash| submitted.as_ref().is_some_and(|s| !s.contains(hash))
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

/// Asks `holder` for each blob `wanted` on `channel`, in order, [`AHEAD`] at once, keeping each it
/// is given, and adds what it kept to `fetcher`'s rate ([`Fetched`]); then closes it. Whether it
/// got every one: it stops at the first it does not get.
fn ask(
    name: &str,
    mut channel: TlsChannel,
    holder: &str,
    wanted: &[Holding],
    fetcher: &Fetcher,
) -> bool {
    let store = &fetcher.store;
    let began = Instant::now();
    let (mut kept, mut until, mut blobs) = (0u64, 0.0, 0usize);
    let mut asked: VecDeque<&Holding> = VecDeque::new();
    let mut next = wanted.iter();
    let got = 'round: loop {
        while asked.len() < AHEAD {
            let Some(holding) = next.next() else { break };
            if let Err(e) = channel.send_word(&Fetch::Ask {
                hash: holding.hash.clone(),
            }) {
                say(
                    name,
                    format_args!("did not fetch {} from `{holder}`: {e}", holding.hash),
                );
                break 'round false;
            }
            asked.push_back(holding);
        }
        let Some(holding) = asked.pop_front() else {
            break true;
        };
        let hash = &holding.hash;
        let received = receive(&mut channel, holding).and_then(|body| {
            let blob = Blob {
                hash: hash.clone(),
                bytes: holding.bytes,
                keep: holding.keep,
            };
            let kept = store.keep(&blob, &mut &body[..]).map(|_| ());
            let placed = fetcher.placed.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(submission) = placed.submission(&holding.job) {
                let written = match &kept {
                    Err(e @ StoreError::Io(_)) => Err(e.to_string()),
                    _ => Ok(()),
                };
                (fetcher.wants).kept((&holding.job, submission), hash, written);
            }
            kept.map_err(|e| e.to_string())
        });
        match received {
            Ok(()) => {
                kept = kept.saturating_add(holding.bytes);
                until = began.elapsed().as_secs_f64();
                blobs += 1;
                say(
                    name,
                    format_args!(
                        "fetched {hash}, {} bytes, for the job `{}` from `{holder}`",
                        holding.bytes, holding.job
                    ),
                )
            }
            Err(why) => {
                say(
                    name,
                    format_args!("did not fetch {hash} from `{holder}`: {why}"),
                );
                break false;
            }
        }
    };
    fetcher.fetched.add(blobs, kept, until);
    if got {
        let _ = channel.close();
    }
    got
}

/// Receives the holder's answer to one ask: the blob's bytes, if given.
fn receive(channel: &mut TlsChannel, holding: &Holding) -> Result<Vec<u8>, String> {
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
            Ok(body)
        }
        Fetch::NotGiven { hash, reason } if hash == holding.hash => {
            Err(format!("not given: {reason}"))
        }
        other => Err(format!("it answered {other:?}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fetch_rate_is_the_bytes_kept_over_the_rounds_seconds_and_none_before_any() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        // The member program is told of each round that kept blobs, and of no other: of one that
        // kept only a blob of no bytes, or in no time, too, though its rate adds nothing.
        let told = Arc::new(AtomicUsize::new(0));
        let fetched = {
            let told = told.clone();
            Fetched::telling(move || {
                told.fetch_add(1, Ordering::SeqCst);
            })
        };
        assert_eq!(fetched.rate(), None);
        // A round that kept no blob tells nothing; one that kept no bytes, or took no time, adds
        // nothing to the rate.
        fetched.add(0, 0, 1.0);
        assert_eq!(told.load(Ordering::SeqCst), 0);
        fetched.add(1, 0, 1.0);
        fetched.add(1, 1000, 0.0);
        fetched.add(1, 1000, f64::NAN);
        assert_eq!(fetched.rate(), None);
        assert_eq!(told.load(Ordering::SeqCst), 3);
        // Two rounds: 3 MB over 2 s, whatever each round's own rate.
        fetched.add(1, 1_000_000, 1.5);
        fetched.add(2, 2_000_000, 0.5);
        assert_eq!(fetched.rate(), Some(1_500_000.0));
        assert_eq!(told.load(Ordering::SeqCst), 5);
    }

    /// A round's rate is held from both sides: its bytes are every byte kept, and its seconds no
    /// more than the round took from the reader's side and no less than the holder waited before
    /// it answered. So the rate lies between the bytes over the whole call and the bytes over
    /// that wait. Behind `issue`, which the test build always has: mag-mar's dev-dependency on
    /// itself turns it on.
    #[cfg(feature = "issue")]
    #[test]
    fn a_rounds_rate_is_the_bytes_it_kept_over_the_seconds_from_its_first_ask_to_its_last_blob() {
        use crate::Credentials;
        use crate::issue::Authority;
        use mag_by::Trust;

        const BLOB: usize = 256 << 10;
        const WAIT: Duration = Duration::from_millis(200);
        let pool = Authority::new(1).unwrap();
        let credentials = |member: &str| {
            let issued = pool.issue(member, 1).unwrap();
            Credentials::from_pem(member, pool.certificate(), &issued.certificate, &issued.key)
                .unwrap()
        };
        let server = TlsLink::bind(credentials("server"), "127.0.0.1:0").unwrap();
        let laptop = Arc::new(TlsLink::new(credentials("laptop")).unwrap());
        let at = server.local_addr().unwrap().to_string();

        // Three blobs of different bytes, which the holder gives once it has waited.
        let blobs: Vec<Vec<u8>> = (0..3u8).map(|i| vec![i; BLOB]).collect();
        let wanted: Vec<Holding> = blobs
            .iter()
            .map(|b| Holding {
                job: "j".into(),
                hash: crate::store::hash_of(b),
                bytes: b.len() as u64,
                keep: Trust::Outside,
                holder: "server".into(),
                reader: "laptop".into(),
            })
            .collect();
        let given = blobs.clone();
        let holder = thread::spawn(move || {
            let mut channel = server.accept(&["laptop"]).unwrap();
            let mut waited = false;
            while let Ok(incoming) = channel.recv() {
                let Ok(Fetch::Ask { hash }) = serde_json::from_slice(&incoming.header) else {
                    panic!("not an ask");
                };
                if !waited {
                    thread::sleep(WAIT);
                    waited = true;
                }
                let body = given
                    .iter()
                    .find(|b| crate::store::hash_of(b) == hash)
                    .unwrap();
                let word = Fetch::Blob {
                    hash,
                    bytes: body.len() as u64,
                };
                channel
                    .send(&serde_json::to_vec(&word).unwrap(), body)
                    .unwrap();
            }
        });

        let dir = std::env::temp_dir().join(format!("mag-mar-fetch-rate-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let fetcher = Fetcher {
            name: "laptop".into(),
            link: laptop.clone(),
            peers: Vec::new(),
            placed: Arc::default(),
            store: Arc::new(Store::open(&dir).unwrap()),
            wants: Arc::default(),
            fetching: Fetching::default(),
            taking: Taking::default(),
            fetched: Fetched::default(),
        };
        let began = Instant::now();
        let channel = laptop.open("server", &at, "j").unwrap();
        assert!(ask("laptop", channel, "server", &wanted, &fetcher));
        let took = began.elapsed().as_secs_f64();
        holder.join().unwrap();
        for b in &wanted {
            assert!(fetcher.store.path(&b.hash).is_some(), "{} not kept", b.hash);
        }
        let _ = std::fs::remove_dir_all(&dir);

        let bytes = (3 * BLOB) as f64;
        let rate = fetcher.fetched.rate().unwrap();
        assert!(
            rate >= bytes / took,
            "{rate} B/s, {bytes} bytes in {took} s"
        );
        assert!(
            rate <= bytes / WAIT.as_secs_f64(),
            "{rate} B/s, {bytes} bytes and the holder waited {WAIT:?}"
        );
    }

    /// Of a loop's blobs, the one place of the versions' lane is a version's: a batch given to
    /// the learner here, whose hash comes before the version's, has a lane of its own. In the
    /// versions' lane it would hold the next version back until its own bytes had come.
    #[cfg(feature = "issue")]
    #[test]
    fn a_batch_given_does_not_take_the_place_of_the_next_version() {
        use crate::Credentials;
        use crate::issue::Authority;
        use mag_by::{Arrangement, DeviceId, InputItems, Place, Trust};

        let issued = Authority::new(1).unwrap();
        let laptop = issued.issue("laptop", 1).unwrap();
        let credentials = Credentials::from_pem(
            "laptop",
            issued.certificate(),
            &laptop.certificate,
            &laptop.key,
        )
        .unwrap();
        let holding = |hash: &str| Holding {
            job: "loop".into(),
            hash: hash.into(),
            bytes: 8,
            keep: Trust::Owner,
            holder: "server".into(),
            reader: "laptop".into(),
        };
        let device = DeviceId {
            member: "laptop".into(),
            index: 0,
        };
        let graph = crate::rollouts::tests::graph(2, true);
        let placed = Placed {
            jobs: vec![Arrangement::new(
                "loop",
                vec![Place::Copies(vec![device.clone()]), Place::On(device)],
            )],
            blobs: ["sha256:batch", "sha256:item", "sha256:v0", "sha256:v1"]
                .map(holding)
                .to_vec(),
            work: vec![Work {
                submission: 3,
                arrangement: 4,
                items: vec![InputItems {
                    input: "x".into(),
                    dtype: mag_by::Dtype::F32,
                    shape: vec![1],
                    items: vec!["sha256:item".into()],
                }],
                pending: vec![0],
                service: false,
                interactive: Vec::new(),
                graph,
            }],
            ..Placed::default()
        };
        let dir = std::env::temp_dir().join(format!("mag-mar-fetch-lane-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let fetcher = Fetcher {
            name: "laptop".into(),
            link: Arc::new(TlsLink::new(credentials).unwrap()),
            peers: Vec::new(),
            placed: Arc::new(Mutex::new(placed)),
            store: Arc::new(Store::open(&dir).unwrap()),
            wants: Arc::default(),
            fetching: Fetching::default(),
            taking: Taking::default(),
            fetched: Fetched::default(),
        };
        let asks = |lane| -> Vec<String> {
            (wanted(&fetcher, ("loop", lane), "server").0.into_iter())
                .map(|h| h.hash)
                .collect()
        };
        fetcher.wants.batch(("loop", 3), "sha256:batch");
        assert_eq!(asks(Lane::Versions), ["sha256:v1"]);
        assert_eq!(asks(Lane::Batches), ["sha256:batch"]);
        assert_eq!(asks(Lane::Submitted), ["sha256:v0", "sha256:item"]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
