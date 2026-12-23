//! The pacing of a loop's copies ([`cap`]) on a virtual clock: a [`Keeper`] is told what the
//! members of a loop would tell it, word by word and each at its time, and what it answers is
//! done as they would do it. No thread, socket or wait is in it, so that what the rule gives of a
//! pool is the same however loaded the machine is.
//!
//! What is held to is the device rule's premise (`mag-mortar`'s doc) and what bounds it: how many
//! of the learner's batches a result waits for, and how many versions old it is when taken; and
//! what the pacing costs a loop of its rate.
//!
//! The items never run out in a run, so that none is given to two copies: a loop's end is the pool
//! test's (`tests/rollouts.rs`).

use super::*;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Microseconds of the virtual clock.
type Micros = u64;

fn micros(seconds: f64) -> Micros {
    (seconds * 1e6).round() as Micros
}

fn seconds(micros: Micros) -> f64 {
    micros as f64 / 1e6
}

/// A copy of the loop's source part.
#[derive(Clone, Debug)]
struct CopyOf {
    /// Its member, by number, and its own number on that member's device.
    member: usize,
    number: u32,
    /// The seconds of its item, and of a version's way to its member.
    item: f64,
    lag: f64,
    /// The seconds each of its results takes up its member's way, one after another.
    up: f64,
}

/// Which the coordinator hears first of a copy that ended an item: they come on two channels, its
/// step and its pull on one, its result on the other.
#[derive(Clone, Copy, Debug, PartialEq)]
enum First {
    /// The pull, and the result so many seconds after: the usual order.
    Pull(f64),
    /// The result.
    Result,
}

/// A loop: its learner takes `take` results a step of `step` seconds, `stale` versions old at
/// most; its copies' items take their seconds, each time within the share `spread` of them.
#[derive(Clone, Debug)]
struct Paced {
    take: u64,
    stale: u64,
    step: f64,
    copies: Vec<CopyOf>,
    /// The copy on the learner's device, if one is: its item stands still while the learner steps.
    beside: Option<usize>,
    spread: f64,
    first: First,
    /// How many batches it is run for.
    batches: u64,
}

impl Paced {
    /// The period the copies and the learner give where no copy is ever held: K over the copies'
    /// rate, the one beside the learner losing L of each period to it, or L if that is longer.
    fn unheld(&self) -> f64 {
        let rate: f64 = self.copies.iter().map(|c| 1.0 / c.item).sum();
        let beside = self.beside.map_or(0.0, |c| 1.0 / self.copies[c].item);
        ((self.take as f64 + beside * self.step) / rate).max(self.step)
    }
}

/// A result as a run showed it.
#[derive(Clone, Copy, Debug)]
struct Seen {
    /// The version its item began under; and the version of the step that took it, or the one
    /// current when it was let go as too old.
    version: u64,
    current: u64,
    /// When its item began, when it came, and when it was taken or let go.
    began: Micros,
    came: Micros,
    gone: Micros,
    /// The seconds the version it began under had taken to its member.
    lag: Micros,
    /// How many batches it waited for: those given since it came, and the one that took it, or
    /// that it was too old for.
    batches: u64,
    stale: bool,
}

/// What a run showed.
#[derive(Clone, Debug, Default)]
struct Shown {
    results: Vec<Seen>,
    /// When each batch was given.
    batches: Vec<Micros>,
    /// The most items out and results held together: at any time, and just after a batch.
    most: u64,
    left: u64,
    /// Each time a copy's pull was held: from its coming to its answer.
    idle: Vec<(Micros, Micros)>,
    /// How many items each copy was given; and the most that one was given while one pull of
    /// another's was held.
    gifts: Vec<u64>,
    passed: u64,
}

impl Shown {
    /// The mean seconds between two batches, an eighth of them left out at each end.
    fn period(&self) -> f64 {
        let n = self.batches.len();
        let (from, to) = (n / 8, n - 1 - n / 8);
        seconds(self.batches[to] - self.batches[from]) / (to - from).max(1) as f64
    }

    /// The most batches a result waited for, and the longest wait, in mean periods.
    fn waited(&self) -> (u64, f64) {
        let longest = (self.results.iter()).map(|r| r.gone - r.came).max();
        (
            self.results.iter().map(|r| r.batches).max().unwrap_or(0),
            seconds(longest.unwrap_or(0)) / self.period(),
        )
    }

    fn stale(&self) -> usize {
        self.results.iter().filter(|r| r.stale).count()
    }

    /// The seconds a copy stood idle, its pull held, of each period: all copies' together.
    fn idle(&self) -> f64 {
        let all: Micros = self.idle.iter().map(|(from, to)| to - from).sum();
        seconds(all) / self.batches.len() as f64
    }

    /// What it showed, in a line.
    fn said(&self) -> String {
        let (batches, periods) = self.waited();
        format!(
            "period {:.3} s; the longest wait {batches} batches, {periods:.2} periods; {} of {} \
             stale; {} at once, {} left by a batch; idle {:.2} s a period",
            self.period(),
            self.stale(),
            self.results.len(),
            self.most,
            self.left,
            self.idle()
        )
    }
}

const JOB: &str = "loop";

fn device(member: usize) -> DeviceId {
    DeviceId {
        member: format!("m{member}"),
        index: 0,
    }
}

/// The learner's device, its member the coordinator's own.
fn learner() -> DeviceId {
    DeviceId {
        member: "workstation".into(),
        index: 0,
    }
}

/// The loop's graph: a source `r`, and a learner `l` that takes `take` of its results a step,
/// `stale` versions old at most, if that is stated.
fn graph(take: u64, stale: Option<u64>) -> Graph {
    let stale = stale.map_or(String::new(), |s| format!(r#","stale":{s}"#));
    let text = format!(
        r#"{{"format":"mag-graph","version":4,"job":{{"name":"{JOB}","priority":1}},
      "inputs":[{{"name":"x","bytes":4,"keep":"owner"}}],
      "parts":[
        {{"name":"r","unit":{{"name":"r","version":1}},"mark":"replicable","step":"item",
         "memory_bytes":1,"tolerance":"f32",
         "weights":[{{"hash":"a0","bytes":8,"keep":"owner"}}]}},
        {{"name":"l","unit":{{"name":"l","version":1}},"mark":"atomic","step":"item",
         "memory_bytes":1,"tolerance":"f32","weights":[]}}],
      "chains":[],
      "edges":[
        {{"from":"x","to":"r","dtype":"f32","bytes":4}},
        {{"from":"r","to":"l","dtype":"f32","bytes":4,"take":{take}{stale}}},
        {{"from":"l","dtype":"bytes","bytes":0}},
        {{"from":"l","dtype":"bytes","bytes":0,"version_of":{{"part":"r","blob":0}}}},
        {{"from":"l","dtype":"f32","bytes":4}}]}}"#
    );
    Graph::from_json(&text).unwrap()
}

/// A keeper of no job, as [`begin`] gives it one.
fn keeper(temp: &Temp) -> Keeper {
    keeper_over(temp, Pool::new(vec![], vec![]))
}

/// Has `keeper` hold the job of the loop `graph` anew, of `items` items, all free, for the copies
/// `copies`: its version is 0.
fn begin(keeper: &mut Keeper, graph: Graph, items: u64, copies: Vec<CopyAt>) {
    let each = share(&Shape::of(&graph).unwrap(), &graph, copies.len());
    let data = Data {
        inputs: vec![InputItems {
            input: "x".into(),
            dtype: Dtype::F32,
            shape: vec![1],
            items: (0..items).map(|i| format!("sha256:{i}")).collect(),
        }],
        weights: vec![],
        reads: vec![vec![], vec![]],
        graph: Some(graph),
        asks: vec![],
    };
    let mut run = Run {
        arranged: Some(0),
        of: 2 * items,
        ..Run::default()
    };
    let queue = Queue::new(copies, 0..items).one_at_a_time();
    let queue = queue.at_most_each(each);
    run.queues.insert("r".into(), queue);
    run.rollouts.versions = vec!["a0".into()];
    keeper.submissions.insert(JOB.into(), 0);
    keeper.data.insert(JOB.into(), data);
    keeper.runs.insert(JOB.into(), run);
    keeper.pace(JOB);
}

/// The word that a step of `part` on `item`, begun under `version`, ended.
fn stepped(part: &str, (device, copy): CopyAt, item: u64, version: u64, seconds: f64) -> Control {
    Control::Stepped {
        job: JOB.into(),
        part: part.into(),
        item,
        device,
        arrangement: 0,
        seconds,
        settled: true,
        copy,
        sent: 0,
        version,
    }
}

/// The pull of the copy `copy` on `device`, which holds `holds`.
fn pull((device, copy): CopyAt, holds: Vec<[u64; 2]>) -> Control {
    Control::Pull {
        job: JOB.into(),
        submission: 0,
        arrangement: 0,
        part: "r".into(),
        device,
        copy,
        holds,
    }
}

/// What `peer` sent of `item` from the part `from` to `to`, heard whole. Its bytes are the version
/// `version`'s: that which made the result, or the one that it is. An item runs again only when its
/// result was let go as too old, so under a later version, and its bytes are not then those of the
/// first run, as a sampled rollout's are not. A result with the bytes of one let go that comes on
/// another channel may be that one sent again, and need not be taken; what is counted here is what
/// the ages let go.
fn sent(
    peer: &str,
    from: &str,
    to: Option<&str>,
    item: u64,
    dtype: Dtype,
    version: u64,
) -> Arrived {
    Arrived {
        job: JOB.into(),
        submission: 0,
        arrangement: 0,
        first_pending: 0,
        peer: peer.into(),
        channel: 1,
        tensor: mag_by::Tensor {
            from: from.into(),
            to: to.map(Into::into),
            step: item,
            arrangement: 0,
            dtype,
            shape: vec![1],
            bytes: 4,
        },
        bytes: (version as u32).to_le_bytes().to_vec(),
    }
}

/// The learner's pull is heard.
fn learner_pulls(keeper: &mut Keeper) {
    keeper.runs.get_mut(JOB).unwrap().rollouts.pull = Some((None, learner(), 0));
    keeper.next_batch(JOB).unwrap();
}

/// The items out and the results held, together.
fn out_or_held(keeper: &Keeper) -> u64 {
    let run = &keeper.runs[JOB];
    run.queues["r"].counts().1 as u64 + run.rollouts.untaken()
}

/// The items the keeper has given since last asked: each with the copy it is given to.
fn given(keeper: &mut Keeper) -> Vec<(CopyAt, u64)> {
    (std::mem::take(&mut keeper.answers).into_iter())
        .map(|(_, word)| match word {
            Control::Given {
                device,
                copy,
                items,
                ..
            } if matches!(items[..], [[a, b]] if b == a + 1) => ((device, copy), items[0][0]),
            word => panic!("not one item given: {word:?}"),
        })
        .collect()
}

/// The batches the keeper has given the learner since last asked, each its items.
fn batches(keeper: &mut Keeper) -> Vec<Vec<u64>> {
    (std::mem::take(&mut keeper.rollouts.given).into_iter())
        .map(|(_, word)| match word {
            Control::Given { items, .. } => items.iter().flat_map(|&[a, b]| a..b).collect(),
            word => panic!("not a batch given: {word:?}"),
        })
        .collect()
}

/// An item a copy ran or runs: the item, the version it began under, and when.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Ran {
    copy: usize,
    item: u64,
    version: u64,
    began: Micros,
}

/// What happens at a time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Event {
    /// A copy ends its item, unless its end was put off since: `turn` is the last set's.
    Ends { ran: Ran, turn: u64 },
    /// A copy's result comes, after its pull.
    Comes(Ran),
    /// The learner ends its step.
    Learned { step: u64 },
}

/// A run of `paced` on the keeper, as far as it has come.
struct Clock<'a> {
    keeper: &'a mut Keeper,
    paced: &'a Paced,
    now: Micros,
    /// What is to happen, by its time, and at one time in the order it was set.
    events: BinaryHeap<Reverse<(Micros, u64, Event)>>,
    set: u64,
    /// When each version was made, and when the learner's last step ends.
    made: Vec<Micros>,
    steps_until: Micros,
    /// Of each copy: when its pull was heard, if it is held; and what it runs, until when, and
    /// the turn of the event that ends it.
    pulled: Vec<Option<Micros>>,
    running: Vec<Option<(Ran, Micros, u64)>>,
    /// The items of each copy whose results are on their way, which its pulls name; and when the
    /// last of them is up its member's.
    on_way: Vec<BTreeSet<u64>>,
    up_until: Vec<Micros>,
    /// The results held, by item: what made each, when it came, and the batches given by then.
    held: BTreeMap<u64, (Ran, Micros, u64)>,
    /// How many items each copy, second, was given since the pull held of each, first, came.
    since: BTreeMap<(usize, usize), u64>,
    dice: Dice,
    shown: Shown,
}

impl<'a> Clock<'a> {
    fn new(keeper: &'a mut Keeper, paced: &'a Paced) -> Clock<'a> {
        let copies = paced.copies.len();
        // More items than any rule lets out before the last batch.
        let items = paced.take * (paced.batches + paced.stale) + 4 * copies as u64;
        let at = (0..copies).map(|c| Clock::at(paced, c)).collect();
        begin(keeper, graph(paced.take, Some(paced.stale)), items, at);
        Clock {
            keeper,
            paced,
            now: 0,
            events: BinaryHeap::new(),
            set: 0,
            made: vec![0],
            steps_until: 0,
            pulled: vec![Some(0); copies],
            running: vec![None; copies],
            on_way: vec![BTreeSet::new(); copies],
            up_until: vec![0; copies],
            held: BTreeMap::new(),
            since: BTreeMap::new(),
            dice: Dice(7),
            shown: Shown {
                gifts: vec![0; copies],
                ..Shown::default()
            },
        }
    }

    /// The copy `copy`'s place.
    fn at(paced: &Paced, copy: usize) -> CopyAt {
        let on = &paced.copies[copy];
        (device(on.member), on.number)
    }

    fn set(&mut self, time: Micros, event: Event) -> u64 {
        self.set += 1;
        self.events.push(Reverse((time, self.set, event)));
        self.set
    }

    /// `ran` ends at `end`, whatever was set of its copy before.
    fn ends_at(&mut self, ran: Ran, end: Micros) {
        let turn = self.set + 1;
        self.set(end, Event::Ends { ran, turn });
        self.running[ran.copy] = Some((ran, end, turn));
    }

    /// The result that `ran` made is heard.
    fn comes(&mut self, ran: Ran) {
        let given = self.shown.batches.len() as u64;
        self.on_way[ran.copy].remove(&ran.item);
        self.held.insert(ran.item, (ran, self.now, given));
        let member = device(self.paced.copies[ran.copy].member).member;
        let result = sent(&member, "r", Some("l"), ran.item, Dtype::F32, ran.version);
        self.keeper.result(result, Arc::default()).unwrap();
    }

    /// A copy ended `ran`: its step and its pull are heard, and its result, in the loop's order.
    fn ends(&mut self, ran: Ran) {
        self.running[ran.copy] = None;
        let at = Clock::at(self.paced, ran.copy);
        // No two steps say the same seconds, as no two of a pool's do: by them the keeper tells a
        // step said again from one of an item let go as too old and given to the same copy.
        self.set += 1;
        let took = self.paced.copies[ran.copy].item + self.set as f64 * 1e-9;
        let word = stepped("r", at.clone(), ran.item, ran.version, took);
        if self.paced.first == First::Result {
            self.comes(ran);
        }
        self.keeper.stepped(&at.0.member, word).unwrap();
        self.pulled[ran.copy] = Some(self.now);
        self.on_way[ran.copy].insert(ran.item);
        let holds = Vec::from_iter(self.on_way[ran.copy].iter().copied());
        if self.paced.first == First::Result {
            // Named all the same, its count not here yet.
            self.on_way[ran.copy].remove(&ran.item);
        }
        let word = pull(at.clone(), crate::placed::runs(&holds));
        self.keeper.pull(&at.0.member, None, word);
        if let First::Pull(link) = self.paced.first {
            let up = self.up_until[ran.copy].max(self.now) + micros(self.paced.copies[ran.copy].up);
            self.up_until[ran.copy] = up;
            self.set(up + micros(link), Event::Comes(ran));
        }
    }

    /// The learner's step `step` ended: its step, the version it made and its pull are heard.
    fn learned(&mut self, step: u64) {
        let word = stepped("l", (learner(), 0), step, step, self.paced.step);
        self.keeper.stepped("workstation", word).unwrap();
        let version = sent("workstation", "l", None, step, Dtype::Bytes, step + 1);
        self.keeper.result(version, Arc::default()).unwrap();
        self.made.push(self.now);
        learner_pulls(self.keeper);
    }

    /// The result of `item` is held no more: taken in the batch given next, for the step of the
    /// version `current`, or let go as too old for it.
    fn gone(&mut self, item: u64, current: u64, stale: bool) {
        let (ran, came, before) = self.held.remove(&item).unwrap();
        let given = self.shown.batches.len() as u64 + 1;
        self.shown.results.push(Seen {
            version: ran.version,
            current,
            began: ran.began,
            came,
            gone: self.now,
            lag: micros(self.paced.copies[ran.copy].lag),
            batches: given - before,
            stale,
        });
    }

    /// Does what the keeper has said since: the results let go, the batch given if one is, and
    /// the items given.
    fn take_in(&mut self) {
        let batches = batches(self.keeper);
        let rollouts = &self.keeper.runs[JOB].rollouts;
        let current = rollouts.current();
        let let_go: Vec<u64> = (self.held.keys().copied())
            .filter(|item| !rollouts.held.contains_key(item))
            .filter(|item| !batches.iter().any(|b| b.contains(item)))
            .collect();
        for item in let_go {
            self.gone(item, current, true);
        }
        for items in batches {
            let step = self.shown.batches.len() as u64;
            assert_eq!(items.len() as u64, self.paced.take, "a batch is whole");
            for item in items {
                self.gone(item, step, false);
            }
            self.shown.batches.push(self.now);
            self.steps_until = self.now + micros(self.paced.step);
            self.set(self.steps_until, Event::Learned { step });
            // The copy beside it stands still until its step ends.
            if let Some((ran, end, _)) = self.paced.beside.and_then(|c| self.running[c]) {
                self.ends_at(ran, end + micros(self.paced.step));
            }
            self.shown.left = self.shown.left.max(out_or_held(self.keeper));
        }
        for (at, item) in given(self.keeper) {
            let copy = (0..self.paced.copies.len())
                .find(|&c| Clock::at(self.paced, c) == at)
                .unwrap();
            let on = &self.paced.copies[copy];
            let took = on.item * (1.0 + self.paced.spread * self.dice.within(-1.0, 1.0));
            let began = match self.paced.beside == Some(copy) {
                true => self.now.max(self.steps_until),
                false => self.now,
            };
            let lag = micros(on.lag);
            let version = (self.made.iter()).rposition(|&made| made == 0 || made + lag <= began);
            let ran = Ran {
                copy,
                item,
                version: version.unwrap() as u64,
                began,
            };
            let on_way = self.on_way.iter().any(|items| items.contains(&item));
            assert!(!on_way, "item {item} given again, its result on its way");
            let pulled = self.pulled[copy].take().unwrap();
            self.shown.gifts[copy] += 1;
            self.since.retain(|&(held, _), _| held != copy);
            for held in (0..self.pulled.len()).filter(|&c| self.pulled[c].is_some()) {
                let given = self.since.entry((held, copy)).or_default();
                *given += 1;
                self.shown.passed = self.shown.passed.max(*given);
            }
            if pulled < self.now {
                self.shown.idle.push((pulled, self.now));
            }
            self.ends_at(ran, began + micros(took));
        }
        self.shown.most = self.shown.most.max(out_or_held(self.keeper));
        self.keeper.written.clear();
    }

    /// Runs until the loop's last batch is given.
    fn run(mut self) -> Shown {
        for copy in 0..self.paced.copies.len() {
            let at = Clock::at(self.paced, copy);
            let word = pull(at.clone(), vec![]);
            self.keeper.pull(&at.0.member, None, word);
        }
        learner_pulls(self.keeper);
        self.take_in();
        while (self.shown.batches.len() as u64) < self.paced.batches {
            let Some(Reverse((time, _, event))) = self.events.pop() else {
                panic!("the loop stands still at {}: {:?}", self.now, self.paced);
            };
            self.now = time;
            match event {
                Event::Ends { ran, turn } => {
                    if self.running[ran.copy].is_some_and(|(_, _, last)| last == turn) {
                        self.ends(ran);
                    }
                }
                Event::Comes(ran) => self.comes(ran),
                Event::Learned { step } => self.learned(step),
            }
            self.take_in();
        }
        self.shown
    }
}

/// Draws, the same each time.
struct Dice(u64);

impl Dice {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    fn of<T: Copy>(&mut self, of: &[T]) -> T {
        of[(self.next() % of.len() as u64) as usize]
    }

    fn within(&mut self, from: f64, to: f64) -> f64 {
        from + (to - from) * (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// `n` copies alike, on a device of each of `n` members from the number `first` on.
fn alike(first: usize, n: usize, item: f64, lag: f64) -> Vec<CopyOf> {
    (first..first + n)
        .map(|member| CopyOf {
            member,
            number: 0,
            item,
            lag,
            up: 0.0,
        })
        .collect()
}

/// A pool of the sweep. 1 to 12 copies on devices of 1 to 3 speeds, up to three to a device, one
/// beside the learner or none; the learner's step a tenth of the period and up, to a loop it
/// bounds; a version's lag up to half a period; a result heard before its copy's pull, just after
/// it, or up to a third of a period after. Its staleness is the least at which every copy keeps
/// the device rule, none being beside a learner that leaves it little of a period, or, `past` it,
/// 2, whatever the copies take.
fn drawn(dice: &mut Dice, past: bool) -> Paced {
    let speeds: Vec<f64> = (0..dice.of(&[1, 2, 3]))
        .map(|_| dice.within(0.5, 3.0))
        .collect();
    let count = dice.of(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    let mut copies: Vec<CopyOf> = Vec::new();
    for member in 0..count {
        let item = dice.of(&speeds);
        for number in 0..dice.of(&[1, 1, 2, 3]) {
            copies.push(CopyOf {
                member,
                number,
                item,
                lag: 0.0,
                up: 0.0,
            });
        }
    }
    copies.truncate(count);
    let mut paced = Paced {
        take: dice.of(&[2, 2, 4, 4, 8]),
        stale: 2,
        step: 0.0,
        copies,
        beside: dice.of(&[None, Some(0)]),
        spread: dice.of(&[0.0, 0.1, 0.3]),
        first: First::Result,
        batches: 8,
    };
    paced.step = dice.within(0.1, 1.5) * paced.unheld();
    if !past && paced.unheld() < 1.25 * paced.step {
        paced.beside = None;
    }
    let period = paced.unheld();
    let late = dice.within(0.0, 0.3) * period;
    paced.first = dice.of(&[First::Result, First::Pull(0.001), First::Pull(late)]);
    let lag = dice.within(0.0, 0.5) * period;
    let mut least: f64 = 2.0;
    for copy in &mut paced.copies {
        copy.lag = lag;
        least = least.max(match paced.beside == Some(copy.member) {
            true => (copy.item + lag) / (period - paced.step),
            false => (copy.item + lag + paced.step) / period,
        });
    }
    if !past {
        paced.stale = least.ceil() as u64;
    }
    paced
}

/// Of every pool of the sweep, whatever its copies, its links and the order its words come in:
///
/// - at most s × K items are out and results held together, and a batch leaves (s − 1) × K;
/// - so a result waits for s − 1 batches at most: at a staleness of 2 it is in the first given
///   after it came. A batch that passes it over was full as the learner's pull came, so that its
///   wait is a step of the learner for each of those, at most, and the one interval between two
///   batches that ends with its own;
/// - a result is as old when taken as the versions made since the one after its own was on its
///   way, one to a step of the learner at most, and those of the batches it waited for; and it is
///   let go, not taken, when it is older than its staleness, and only then;
/// - no copy is given a second item while the pull of another is held.
#[test]
fn a_result_waits_for_no_more_batches_than_its_staleness_less_one() {
    let temp = Temp::new("paced-sweep");
    let mut keeper = keeper(&temp);
    let mut dice = Dice(1);
    let began = Instant::now();
    let (mut results, mut stale, mut full, mut waited) = (0, 0, 0, 0);
    let pools = 40;
    for n in 0..pools {
        let paced = drawn(&mut dice, n % 2 == 0);
        let shown = Clock::new(&mut keeper, &paced).run();
        let (k, s) = (paced.take, paced.stale);
        let why = || format!("{}: {paced:?}", shown.said());
        assert!(shown.most <= s * k, "{}", why());
        assert!(shown.left <= (s - 1) * k, "{}", why());
        assert!(shown.passed <= 1, "{} passed: {}", shown.passed, why());
        let step = micros(paced.step);
        for r in &shown.results {
            assert!(r.batches < s, "{r:?}: {}", why());
            let last = shown.batches.iter().rfind(|&&b| b < r.gone).copied();
            let passed = last.unwrap_or(0).saturating_sub(r.came);
            assert!(passed <= (r.batches - 1) * step, "{r:?}: {}", why());
            let made = (r.came - r.began + r.lag).div_ceil(step);
            let age = r.current - r.version;
            assert!(age <= made + r.batches, "{r:?}: {}", why());
            assert_eq!(age > s, r.stale, "{r:?}: {}", why());
        }
        results += shown.results.len();
        stale += shown.stale();
        full += u64::from(shown.most == s * k);
        waited = waited.max(shown.waited().0);
    }
    println!(
        "{pools} pools: {results} results, {stale} let go as stale; {full} pools had s × K out or \
         held; the longest wait {waited} batches; in {:?}",
        began.elapsed()
    );
    // The bounds are reached: pools that never came near them would hold any rule.
    assert!(full > 0 && waited > 1 && stale > 0);
}

/// The loop of the pool test (`tests/rollouts.rs`): K 2, a staleness of 2, the learner's step 1.2 s
/// and a version's lag 0.408 s; the phone's copy of 0.492 s, a quarter of a period inside the
/// device rule, and the laptop's `fast` copies of 0.2 s, on one device.
fn pool_test(fast: u32, first: First) -> Paced {
    let laptop = (0..fast).map(|number| CopyOf {
        member: 0,
        number,
        item: 0.2,
        lag: 0.408,
        up: 0.0,
    });
    Paced {
        take: 2,
        stale: 2,
        step: 1.2,
        copies: laptop.chain(alike(1, 1, 0.492, 0.408)).collect(),
        beside: None,
        spread: 0.1,
        first,
        batches: 40,
    }
}

/// The wait that passed a period in the pool test's loop, 1.49 of one with nothing standing still.
/// A copy's pull is heard before the result it has just made, and every pull heard while the
/// learner waited was given an item, so that more were out than there are copies: as many more as
/// had their results on the way. Once the pool had raised the laptop to a second copy, one such was
/// enough: three were out as a batch was given, one more than the next takes, and the last of them
/// to come waited for the step after it. With two copies it took both their results on the way at
/// once, as a tenth of a second has them here. Held to s × K, none waits so long in either order,
/// whatever a device is raised to and however long a result is on its way.
#[test]
fn a_device_raised_to_more_copies_makes_no_result_wait_for_the_step_after_the_next() {
    let temp = Temp::new("paced-raised");
    let mut keeper = keeper(&temp);
    for fast in [1, 2, 4] {
        for first in [First::Pull(0.001), First::Pull(0.1), First::Result] {
            let paced = pool_test(fast, first);
            let shown = Clock::new(&mut keeper, &paced).run();
            println!("{fast} fast copies, {first:?}: {}", shown.said());
            assert_eq!(shown.waited().0, 1, "{fast} fast copies, {first:?}");
            assert_eq!(shown.stale(), 0, "{fast} fast copies, {first:?}");
            assert!(shown.period() < 1.01 * paced.step, "the learner bounds it");
        }
    }
}

/// The items one copy may have out: its part of the (s − 1) × K a batch may leave, and 2 at least.
/// None is set for a copy alone, which holds no other up, nor where no staleness is stated.
#[test]
fn a_copys_share_is_of_what_a_batch_may_leave() {
    let of = |take, stale, copies| {
        let graph = graph(take, stale);
        share(&Shape::of(&graph).unwrap(), &graph, copies)
    };
    assert_eq!(
        [1, 2, 3, 4, 12].map(|n| of(4, Some(3), n)),
        [None, Some(4), Some(2), Some(2), Some(2)]
    );
    assert_eq!(
        [1, 2, 3].map(|n| of(8, Some(2), n)),
        [None, Some(4), Some(2)]
    );
    assert_eq!([1, 2].map(|n| of(4, None, n)), [None, None]);
}

/// What the pacing costs a loop that its copies bound: next to nothing of its rate, with fewer
/// copies than K, one of them slow and one beside the learner, and with three times as many as K.
/// Held to K while the learner waits as well, a copy would stand idle for as long as the slowest
/// took: the first loop's period was then a seventh longer, and the second's three times as long.
#[test]
fn the_pacing_takes_next_to_nothing_of_a_rate_its_copies_bound() {
    let temp = Temp::new("paced-rate");
    let mut keeper = keeper(&temp);
    let of = |stale, copies, beside| Paced {
        take: 4,
        stale,
        step: 2.5,
        copies,
        beside,
        spread: 0.1,
        first: First::Pull(0.001),
        batches: 60,
    };
    let three = [alike(0, 2, 4.9, 1.0), alike(2, 1, 9.8, 1.0)].concat();
    let twelve = alike(0, 12, 26.4, 1.0);
    for (name, most, paced) in [
        ("4.9 s beside, 4.9 s, 9.8 s", 1.01, of(3, three, Some(0))),
        ("twelve of 26.4 s", 1.03, of(5, twelve, None)),
    ] {
        let shown = Clock::new(&mut keeper, &paced).run();
        let unheld = paced.unheld();
        println!("{name}: {}; {unheld:.3} s with none held", shown.said());
        assert!(
            shown.period() < most * unheld,
            "{name}: {}, against {unheld:.3} s with none held",
            shown.said()
        );
    }
}

/// Three devices well within the device rule at a staleness of 2, the slowest at 0.64 of its bound
/// (M-2's run, `examples/rollout-learn`): no result is too old, though each item may take half as
/// long again as another, none waits for a second batch, and the rate is the one at 3.
#[test]
fn devices_well_within_the_rule_at_two_make_no_result_too_old() {
    let temp = Temp::new("paced-within");
    let mut keeper = keeper(&temp);
    let of = |member, item, lag| CopyOf {
        member,
        number: 0,
        item,
        lag,
        up: 0.05,
    };
    let mut run = |stale, spread| {
        let paced = Paced {
            take: 4,
            stale,
            step: 2.49,
            copies: vec![of(0, 4.94, 0.0), of(1, 4.17, 0.3), of(2, 6.11, 0.9)],
            beside: Some(0),
            spread,
            first: First::Pull(0.001),
            batches: 200,
        };
        let shown = Clock::new(&mut keeper, &paced).run();
        println!("s {stale}, spread {spread}: {}", shown.said());
        assert_eq!((shown.stale(), shown.waited().0), (0, 1));
        shown.period()
    };
    for spread in [0.1, 0.5] {
        let (two, three) = (run(2, spread), run(3, spread));
        assert!((two / three - 1.0).abs() < 0.01, "{two} s against {three}");
    }
}

/// The seconds for which no result of a copy comes that sends none: longer than any run here.
const NEVER: f64 = 1e6;

/// The period of the loop of `others` copies, items of 0.1 s and a learner's step of `step`, by
/// itself; and with `slow` copies more, alike but for their results, each of which takes 0.4 s to
/// come, or 1 s, or never does.
fn with_slow_ways(
    keeper: &mut Keeper,
    (take, stale, step): (u64, u64, f64),
    (others, slow): (usize, usize),
) -> (f64, [f64; 3]) {
    let mut period = |slow: Vec<CopyOf>| {
        let paced = Paced {
            take,
            stale,
            step,
            copies: [alike(0, others, 0.1, 0.05), slow].concat(),
            beside: None,
            spread: 0.1,
            first: First::Pull(0.002),
            batches: 40,
        };
        Clock::new(keeper, &paced).run().period()
    };
    let without = period(vec![]);
    let with = [0.4, 1.0, NEVER].map(|up| {
        let mut slow = alike(others, slow, 0.1, 0.05);
        slow.iter_mut().for_each(|copy| copy.up = up);
        period(slow)
    });
    println!(
        "K {take}, s {stale}, a step of {step} s, {others} copies: {without:.3} s a batch; with \
         {slow} slow ones {with:.3?}"
    );
    (without, with)
}

/// Up to (s - 1) x K / 2 copies whose results take longer to come than their items to run, or never
/// come, leave the loop at the others' pace, or faster by what they add: a batch takes the
/// learner's step longer at most. Their items are out until their results are here, and with no
/// share each ([`share`]) those of one copy came to be all that the copies may have: the first loop
/// took 0.91 s a batch with 0.4 s a result, and 2.28 s with 1 s, against 0.40 s without that copy;
/// and it stood still where they never came.
#[test]
fn few_copies_whose_results_are_long_on_their_way_leave_the_loop_at_the_others_pace() {
    let temp = Temp::new("paced-few-slow-ways");
    let mut keeper = keeper(&temp);
    for (take, stale, step, others, slow) in [
        (4, 2, 0.02, 1, 1),
        (4, 2, 0.2, 1, 1),
        (2, 2, 0.02, 1, 1),
        (4, 2, 0.02, 1, 2),
        (4, 2, 0.2, 2, 2),
        (8, 2, 0.02, 1, 3),
        (8, 2, 0.1, 3, 1),
        (4, 3, 0.2, 1, 2),
        (4, 4, 0.02, 1, 1),
        (16, 2, 0.5, 2, 1),
    ] {
        assert!(2 * slow as u64 <= (stale - 1) * take);
        let (without, with) = with_slow_ways(&mut keeper, (take, stale, step), (others, slow));
        let most = 1.02 * (without + step);
        assert!(
            with.iter().all(|&with| with < most),
            "{with:.3?}, {most:.3}"
        );
    }
}

/// The other side of that: more of them than (s - 1) x K / 2, with two items each, leave fewer than
/// K to the others, and no batch is whole without a result of theirs. The loop goes at their pace,
/// more than twice the others' own period where a result takes 1 s, and waits for as long as
/// their results do.
#[test]
fn more_copies_whose_results_are_long_on_their_way_set_the_loops_pace() {
    let temp = Temp::new("paced-many-slow-ways");
    let mut keeper = keeper(&temp);
    for (take, others, slow) in [(1, 1, 1), (2, 1, 2), (2, 2, 2), (4, 1, 3), (8, 2, 6)] {
        assert!(2 * slow as u64 > take);
        let (without, with) = with_slow_ways(&mut keeper, (take, 2, 0.02), (others, slow));
        assert!(with[1] > 2.0 * without, "{with:.3?}, {without:.3}");
        assert!(with[2] > 0.01 * NEVER, "{with:.3?}");
    }
}

/// The hold while the learner steps takes hold with fewer copies than K too: with K at 4 and three
/// copies, the first to end its item within a step is given another, the fourth held or out, and
/// the second stands idle to that step's end, whatever comes in between.
#[test]
fn a_copy_held_while_the_learner_steps_is_idle_to_the_step_s_end() {
    let temp = Temp::new("paced-held");
    let mut keeper = keeper(&temp);
    let paced = Paced {
        take: 4,
        stale: 2,
        step: 2.5,
        copies: alike(0, 3, 3.0, 0.5),
        beside: None,
        spread: 0.1,
        first: First::Pull(0.001),
        batches: 40,
    };
    let shown = Clock::new(&mut keeper, &paced).run();
    println!("{}; {:.3} s with none held", shown.said(), paced.unheld());
    let step = micros(paced.step);
    let ends: BTreeSet<Micros> = shown.batches.iter().map(|b| b + step).collect();
    assert!(shown.idle.len() > 20, "{} pulls held", shown.idle.len());
    for (from, to) in &shown.idle {
        assert!(ends.contains(to), "idle from {from} to {to}");
    }
    assert!(shown.period() > 1.02 * paced.unheld(), "{}", shown.said());
}

/// Where the learner bounds the loop and the copies are more than it lets have an item at a time,
/// each still has its turn: no copy is given a second item while another's pull is held. So each
/// runs enough of them for its seconds to settle, by which the pool judges whether it is late.
/// Answered in the order of the copies' names, the last was given nothing for as long as the loop
/// ran.
#[test]
fn each_copy_has_its_turn_where_the_learner_bounds_the_loop() {
    let temp = Temp::new("paced-turns");
    let mut keeper = keeper(&temp);
    for (take, item) in [(1, 0.2), (2, 0.2), (1, 0.492), (2, 0.492)] {
        let paced = Paced {
            take,
            copies: [alike(0, 2, 0.2, 0.408), alike(2, 1, item, 0.408)].concat(),
            ..pool_test(1, First::Pull(0.001))
        };
        let shown = Clock::new(&mut keeper, &paced).run();
        let (gifts, passed) = (&shown.gifts, shown.passed);
        println!(
            "K {take}, the last of {item} s: given {gifts:?}, {passed} at most in another's wait"
        );
        assert!(shown.period() < 1.01 * paced.step, "the learner bounds it");
        assert!(passed <= 1 && !shown.idle.is_empty(), "{gifts:?}, {passed}");
        let share = take * paced.batches / 3;
        assert!(gifts.iter().all(|&g| g >= share / 2), "{gifts:?}");
    }
}

/// How many items may be out, by the results held: K less those while the learner steps; s × K less
/// those while its pull waits, and none once K are held, as it then waits for no result; and with
/// no staleness stated, any number while it waits for one.
#[test]
fn the_items_out_are_held_to_k_while_the_learner_steps_and_to_s_times_k_while_it_waits() {
    let temp = Temp::new("paced-cap");
    let mut keeper = keeper(&temp);
    let at = |c: u64| (device(c as usize), 0);
    for (stale, waiting) in [
        (Some(2), [8, 7, 6, 5, 0, 0].map(Some)),
        (Some(3), [12, 11, 10, 9, 0, 0].map(Some)),
        (None, [None, None, None, None, Some(0), Some(0)]),
    ] {
        begin(&mut keeper, graph(4, stale), 100, (0..6).map(at).collect());
        for held in 0..6u64 {
            let graph = keeper.data[JOB].graph.clone().unwrap();
            let shape = Shape::of(&graph).unwrap();
            let rollouts = &mut keeper.runs.get_mut(JOB).unwrap().rollouts;
            assert_eq!(rollouts.untaken(), held);
            let most = Some(4usize.saturating_sub(held as usize));
            assert_eq!(cap(&shape, &graph, rollouts), most, "{held} held, stepping");
            rollouts.pull = Some((None, learner(), 0));
            let most = waiting[held as usize];
            assert_eq!(cap(&shape, &graph, rollouts), most, "{held} held, waiting");
            rollouts.pull = None;
            // One more is made: its item out to a copy, its step heard, and its result.
            let word = stepped("r", at(held), held, 0, 1.0);
            keeper.stepped(&at(held).0.member, word).unwrap();
            let result = sent(&at(held).0.member, "r", Some("l"), held, Dtype::F32, 0);
            keeper.result(result, Arc::default()).unwrap();
        }
    }
}
