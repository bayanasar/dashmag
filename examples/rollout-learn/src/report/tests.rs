//! The report against runs written by hand: [`Made`] plays the loop's pool, its three devices, its
//! learner and its clock, and writes the ledger and the results a run of it leaves. Each test
//! breaks one thing in them and holds the report to say which of M-2's conditions it breaks, at
//! which line; the runs that are as they should be pass.

mod driven;

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use mag_by::{Change, Place};
use serde_json::{Value, json};

use super::places::{Placed, Places};
use super::run::{Fate, Run};
use super::{Asked, Check, judge};
use crate::policy::Sampled;
use crate::pool::{Layout, Learned, Rolled, Under};

/// The loop's K, `stale`, items and seed.
const K: usize = 4;
const STALE: u64 = 2;
const ITEMS: u64 = 144;
const SEED: u64 = 9;

/// Tokens a second each device makes alone, and the seconds of the learner's step.
const RATE: f64 = 20.0;
const LEARN: f64 = 0.1;

const LAYOUT: Layout = Layout {
    group: 2,
    max_new: 30,
    prompt: 4,
};

/// What of a played run differs from one that nothing happens to.
#[derive(Clone, Copy, Default)]
struct Plan {
    /// The server is killed at this second, and the pool sees it gone a second later.
    killed: Option<f64>,
    /// It is started again at this one: within that second its return is all the ledger has.
    back: Option<f64>,
    /// And killed again at this one, for good.
    again: Option<f64>,
}

/// A rollout under way.
#[derive(Clone, Copy)]
struct Roll {
    item: u64,
    version: u64,
    began: f64,
    waited: f64,
    ends: f64,
}

/// The learner's step under way: the items and versions it took, when it began, its wait for the
/// card, and its end.
type Learns = (Vec<(u64, u64)>, f64, f64, f64);

/// A run's ledger, its entries after the header, and each result's row, whose hash the ledger's
/// line of it takes when the run is written out, unless it is `forged`.
#[derive(Clone)]
struct Made {
    entries: Vec<Value>,
    rolled: Vec<Option<Vec<f32>>>,
    learned: Vec<Option<Vec<f32>>>,
    forged: BTreeSet<(&'static str, u64)>,
}

const MEMBERS: [&str; 3] = ["workstation", "server", "laptop"];

fn member(name: &str) -> Value {
    json!({ "name": name, "trust": "owner", "give_back_seconds": 10.0 })
}

fn offer(name: &str) -> Value {
    json!({
        "device": { "member": name, "index": 0 }, "backend": "flex",
        "memory_bytes": 1 << 30, "tolerances": ["f32"], "dtypes": ["f32"], "costs": []
    })
}

fn entry(at: f64, change: Value) -> Value {
    let record = json!({ "event": "tick", "candidates": [], "greedy": false, "lowered": [] });
    json!({ "at": at, "change": change, "record": record })
}

/// The line of `member`, back within its grace, on which the ledger places the jobs `placed`, and
/// that says it runs those of `said`, under an arrangement before.
fn comes_back(at: f64, member: &str, placed: &[&str], said: &[&str]) -> Value {
    let runs = |jobs: &[&str], arrangement| -> Vec<Value> {
        (jobs.iter())
            .map(|job| {
                json!({
                    "job": job, "submission": 2, "arrangement": arrangement, "parts": ["rollout"]
                })
            })
            .collect()
    };
    let (placed, said) = (runs(placed, 3), runs(said, 2));
    entry(
        at,
        json!({ "differs": { "member": member, "placed": placed, "said": said } }),
    )
}

fn submit(at: f64) -> Value {
    let blob = json!({ "hash": "sha256:00", "bytes": 1, "keep": "site" });
    let part = |name: &str, mark: &str| {
        json!({
            "name": name, "unit": { "name": name, "version": 1 }, "mark": mark, "step": "item",
            "memory_bytes": 1, "weights": [blob], "tolerance": "f32"
        })
    };
    let items: Vec<String> = (0..ITEMS).map(|i| format!("sha256:{i:02}")).collect();
    let graph = json!({
        "job": { "name": "loop", "priority": 1, "seed": SEED },
        "inputs": [{ "name": "problem", "bytes": 4, "keep": "site" }],
        "parts": [part("rollout", "replicable"), part("learn", "atomic")],
        "chains": [],
        "edges": [
            { "from": "problem", "to": "rollout", "dtype": "f32", "bytes": 4 },
            {
                "from": "rollout", "to": "learn", "dtype": "f32", "bytes": 4,
                "take": K, "stale": STALE
            },
            { "from": "learn", "dtype": "bytes", "bytes": 0 },
            {
                "from": "learn", "dtype": "bytes", "bytes": 0,
                "version_of": { "part": "rollout", "blob": 0 }
            },
            { "from": "learn", "dtype": "f32", "bytes": 4 }
        ]
    });
    let problem = json!({ "input": "problem", "dtype": "f32", "shape": [1], "items": items });
    let change = json!({ "submit": { "graph": graph, "stamp": {}, "items": [problem] } });
    entry(at, change)
}

fn counted(at: f64, part: &str, item: u64, member: &str) -> Value {
    entry(
        at,
        json!({ "result": {
            "job": "loop", "part": part, "item": item, "member": member, "hash": "",
            "dtype": "f32", "shape": [1]
        }}),
    )
}

/// The entry `e`, its record placing the job: a rollout's copies on the members, as many as said,
/// and the learner on the workstation.
fn placing<const N: usize>(mut e: Value, copies: [(&str, u32); N]) -> Value {
    let device = |m: &str| json!({ "member": m, "index": 0 });
    let on: Vec<Value> = (copies.iter().filter(|c| c.1 > 0))
        .map(|c| device(c.0))
        .collect();
    let counts: Vec<Value> = (copies.iter().filter(|c| c.1 > 1))
        .map(|c| json!({ "part": 0, "device": device(c.0), "copies": c.1 }))
        .collect();
    let mut arrangement = json!({
        "job": "loop", "places": [{ "copies": on }, { "on": device("workstation") }]
    });
    if !counts.is_empty() {
        arrangement["counts"] = json!(counts);
    }
    e["record"]["candidates"] = json!([{
        "arrangements": [arrangement], "moves": ["fit"], "left_out": [], "score": 1.0, "band": 0.1
    }]);
    e["record"]["chosen"] = json!(0);
    e
}

/// Where a played run's copies are: as [`placing`] says in its records, and on no device that left.
/// The records are not a pool's, so none can be asked ([`Places::of`]).
fn by_hand(run: &Run<'_>) -> Places {
    let mut places = Places::default();
    let mut copies = BTreeMap::new();
    for (index, e) in run.entries.iter().enumerate().skip(run.submitted) {
        if let Some(chosen) = e.record.chosen {
            let a = &e.record.candidates[chosen].arrangements[0];
            let Place::Copies(on) = &a.places[0] else {
                panic!("a rollout's place is its copies'")
            };
            copies = (on.iter().map(|d| (d.clone(), a.copies(0, d)))).collect();
        }
        if let Change::Leave { device } = &e.change {
            copies.remove(device);
        }
        places.change(Placed {
            index,
            at: e.at,
            copies: copies.clone(),
        });
    }
    places
}

/// A copy on each member.
const ONE_EACH: [(&str, u32); 3] = [("workstation", 1), ("server", 1), ("laptop", 1)];

/// The change's kind and body.
fn body(e: &Value) -> (&str, &Value) {
    match &e["change"] {
        Value::Object(o) => {
            let (kind, body) = o.iter().next().unwrap();
            (kind, body)
        }
        kind => (kind.as_str().unwrap(), &Value::Null),
    }
}

impl Made {
    /// The loop played: the workstation learns and rolls out on one card, a unit at a time, the
    /// server and the laptop roll out; items go out in order to the copy that is free, and one of
    /// the laptop's is so slow that its result is too old.
    fn run(plan: Plan) -> Made {
        let mut m = Made {
            entries: Vec::new(),
            rolled: vec![None; ITEMS as usize],
            learned: vec![None; ITEMS as usize],
            forged: BTreeSet::new(),
        };
        for name in &MEMBERS[1..] {
            let change = json!({ "join": { "member": member(name), "offer": offer(name) } });
            m.entries.push(entry(0.0, change));
        }
        m.entries.push(placing(submit(0.0), ONE_EACH));
        let mut arrangement = m.entries.len() - 1;
        let mut free: BTreeSet<u64> = (0..ITEMS).collect();
        let mut copies: [Option<Roll>; 3] = [None; 3];
        let mut alive = [true; 3];
        let mut holds = [0u64; 3];
        // When the workstation's card is free.
        let mut card = 0f64;
        // The results made and not taken: item, version, member.
        let mut waiting: Vec<(u64, u64, &str)> = Vec::new();
        // The learner's step: what it took, when it began, its wait for the card, and its end.
        let mut learning: Option<Learns> = None;
        let (mut current, mut slowed) = (0u64, false);
        let Plan {
            mut killed,
            mut back,
            mut again,
        } = plan;
        let mut goes = (killed.map(|t| t + 1.0)).filter(|&t| back.is_none_or(|b| b > t));
        let mut now = 0f64;
        while current < ITEMS / K as u64 {
            // The learner takes what waits; a result too old goes back to its item.
            if learning.is_none() {
                let old = |v: u64| current - v > STALE;
                for &(item, version, _) in waiting.iter().filter(|w| old(w.1)) {
                    let change = json!({ "stale": {
                        "job": "loop", "part": "rollout", "item": item, "version": version,
                        "current": current
                    }});
                    m.entries.push(entry(now, change));
                    free.insert(item);
                }
                waiting.retain(|w| !old(w.1));
                if waiting.len() >= K {
                    let batch: Vec<(u64, u64, &str)> = waiting.drain(..K).collect();
                    for &(item, _, by) in &batch {
                        m.entries.push(counted(now, "rollout", item, by));
                    }
                    let begins = card.max(now);
                    card = begins + LEARN;
                    let took = batch.iter().map(|b| (b.0, b.1)).collect();
                    learning = Some((took, now, begins - now, card));
                }
            }
            for i in 0..3 {
                if !alive[i] || copies[i].is_some() {
                    continue;
                }
                let Some(item) = free.pop_first() else { break };
                let mut works = if i == 2 { 0.8 } else { 1.0 };
                if i == 2 && item > 20 && !slowed {
                    (works, slowed) = (4.6, true);
                }
                let begins = if i == 0 { card.max(now) } else { now };
                if i == 0 {
                    card = begins + works;
                }
                copies[i] = Some(Roll {
                    item,
                    version: holds[i],
                    began: now,
                    waited: begins - now,
                    ends: begins + works,
                });
            }
            let end = |i: usize| copies[i].filter(|_| alive[i]).map(|r| r.ends);
            let times = [
                killed,
                goes,
                back,
                learning.as_ref().map(|l| l.3),
                end(0),
                end(1),
                end(2),
            ];
            let (at, what) = (times.iter().enumerate())
                .filter_map(|(what, t)| Some(((*t)?, what)))
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .expect("the loop goes on");
            now = at;
            match what {
                // The server's process is dead; the pool has not seen it.
                0 => (alive[1], killed) = (false, None),
                1 | 2 => {
                    let joins = goes.is_none() && !alive[1] && copies[1].is_none();
                    let device = json!({ "member": "server", "index": 0 });
                    let e = match (what, joins) {
                        (1, _) => entry(now, json!({ "leave": { "device": device } })),
                        (_, true) => {
                            let (member, offer) = (member("server"), offer("server"));
                            entry(now, json!({ "join": { "member": member, "offer": offer } }))
                        }
                        _ => comes_back(now, "server", &["loop"], &[]),
                    };
                    let places = what != 1 && joins;
                    (m.entries).push(if places { placing(e, ONE_EACH) } else { e });
                    arrangement = m.entries.len() - 1;
                    free.extend(copies[1].take().map(|r| r.item));
                    if what == 1 {
                        goes = None;
                        continue;
                    }
                    (alive[1], back) = (true, None);
                    killed = again.take();
                    goes = killed.map(|t| t + 1.0);
                    if joins || holds[1] < current {
                        m.gives(now, "server", current);
                        holds[1] = current;
                    }
                }
                3 => {
                    let (took, began, waited, _) = learning.take().unwrap();
                    m.learns(now, arrangement, current, &took, began, waited);
                    current += 1;
                    for i in (0..3).filter(|&i| alive[i]) {
                        m.gives(now, MEMBERS[i], current);
                        holds[i] = current;
                    }
                }
                _ => {
                    let i = what - 4;
                    let r = copies[i].take().unwrap();
                    m.rolls(now, arrangement, i, r);
                    waiting.push((r.item, r.version, MEMBERS[i]));
                }
            }
        }
        m.entries
            .push(entry(now, json!({ "done": { "job": "loop" } })));
        m
    }

    fn gives(&mut self, at: f64, member: &str, version: u64) {
        let change = json!({ "weights_given": {
            "job": "loop", "part": "rollout", "blob": 0, "version": version, "member": member
        }});
        self.entries.push(entry(at, change));
    }

    /// The step of the rollout `r` on the member `i`, and its row.
    fn rolls(&mut self, at: f64, arrangement: usize, i: usize, r: Roll) {
        let mut step = json!({
            "job": "loop", "part": "rollout", "item": r.item,
            "device": { "member": MEMBERS[i], "index": 0 }, "arrangement": arrangement,
            "seconds": at - r.began, "seed": mag_by::item_seed(SEED, r.item)
        });
        if r.version > 0 {
            step["version"] = json!(r.version);
        }
        self.entries.push(entry(at, json!({ "step": step })));
        let tokens = (RATE * if i == 2 { 0.8 } else { 1.0 }).round() as usize;
        let sample = |n: usize| Sampled {
            tokens: vec![5; n],
            logprobs: vec![-1.0; n],
            finished: true,
        };
        let row = Rolled {
            problem: r.item,
            version: r.version,
            seed: mag_by::item_seed(SEED, r.item),
            prompt: vec![1, 2],
            samples: vec![sample(tokens / 2), sample(tokens - tokens / 2)],
            rewards: vec![0.0, 1.0],
            waited: r.waited as f32,
            worked: (at - r.began - r.waited) as f32,
        };
        self.rolled[r.item as usize] = Some(row.row(LAYOUT).unwrap());
    }

    /// The learner's step `n`, on the items and versions `took`: its line, its version, its
    /// results' lines and their rows.
    fn learns(
        &mut self,
        at: f64,
        arrangement: usize,
        n: u64,
        took: &[(u64, u64)],
        began: f64,
        waited: f64,
    ) {
        let items: Vec<u64> = took.iter().map(|t| t.0).collect();
        let mut step = json!({
            "job": "loop", "part": "learn", "item": n,
            "device": { "member": "workstation", "index": 0 }, "arrangement": arrangement,
            "seconds": at - began, "seed": mag_by::item_seed(SEED, n), "took": items
        });
        if n > 0 {
            step["version"] = json!(n);
        }
        self.entries.push(entry(at, json!({ "step": step })));
        let change = json!({ "weights": {
            "job": "loop", "part": "rollout", "blob": 0, "version": n + 1,
            "hash": format!("sha256:v{}", n + 1)
        }});
        self.entries.push(entry(at, change));
        for &(item, version) in took {
            self.entries.push(counted(at, "learn", item, "workstation"));
            let rolled = self.rolled[item as usize].as_ref().unwrap();
            let rolled = Rolled::from_row(rolled, LAYOUT).unwrap();
            let tokens = rolled.samples.iter().map(|s| s.tokens.len()).sum();
            let gap = 1e-4 * (1 + item % 3) as f32;
            let row = Learned {
                problem: item,
                version,
                seed: rolled.seed,
                step: n,
                tokens,
                // Every seventh step finds no advantage.
                group_learned: n % 7 != 6,
                learned: n % 7 != 6,
                reward: 0.5,
                loss: if n % 7 != 6 { -0.25 } else { 0.0 },
                clipped: if n % 7 != 6 { 0.125 } else { 0.0 },
                step_loss: if n % 7 != 6 { -0.25 } else { 0.0 },
                step_reward: 0.5,
                gap_mean: gap,
                gap_max: gap,
                under: match version == n {
                    true => Under::Gradient,
                    false => Under::Older,
                },
                older_seconds: 0.0,
                older_groups: 0,
                held_seconds: 0.0,
                waited: waited as f32,
                worked: LEARN as f32,
                rollout_waited: rolled.waited,
                rollout_worked: rolled.worked,
                gaps: vec![gap; tokens],
            };
            self.learned[item as usize] = Some(row.row(LAYOUT).unwrap());
        }
    }

    /// The indices and bodies of the entries of the kind `kind` that `is` takes.
    fn of<'a>(&'a self, kind: &str, is: impl Fn(&Value) -> bool) -> Vec<(usize, &'a Value)> {
        (self.entries.iter().enumerate())
            .map(|(i, e)| (i, body(e)))
            .filter(|(_, (k, b))| *k == kind && is(b))
            .map(|(i, (_, b))| (i, b))
            .collect()
    }

    /// The steps of the part `part`.
    fn steps(&self, part: &str) -> Vec<(usize, &Value)> {
        self.of("step", |b| b["part"] == part)
    }

    /// The step of `rollout` whose result of `item` was counted: its last.
    fn step_of(&self, item: u64) -> usize {
        let of = |b: &Value| b["part"] == "rollout" && b["item"] == item;
        self.of("step", of).last().unwrap().0
    }

    /// The learner's step that took `item`: its index and number.
    fn taker(&self, item: u64) -> (usize, u64) {
        let took = |b: &Value| (b["took"].as_array()).is_some_and(|t| t.contains(&json!(item)));
        let (i, b) = self.of("step", took)[0];
        (i, b["item"].as_u64().unwrap())
    }

    /// The line `part` counts `item`'s result at.
    fn count_of(&self, part: &str, item: u64) -> usize {
        self.of("result", |b| b["part"] == part && b["item"] == item)[0].0
    }

    fn at(&mut self, index: usize) -> &mut Value {
        let change = self.entries[index]["change"].as_object_mut().unwrap();
        change.values_mut().next().unwrap()
    }

    /// Puts `new` before the entry `index`; an arrangement's number is its entry's place, and stays
    /// so.
    fn insert(&mut self, index: usize, mut new: Vec<Value>) {
        let by = new.len();
        self.renumber(|a| if a >= index { a + by } else { a });
        for (i, e) in new.drain(..).enumerate() {
            self.entries.insert(index + i, e);
        }
    }

    fn remove(&mut self, gone: &[usize]) {
        let gone: BTreeSet<usize> = gone.iter().copied().collect();
        self.renumber(|a| a - gone.range(..a).count());
        let mut i = 0;
        self.entries.retain(|_| {
            i += 1;
            !gone.contains(&(i - 1))
        });
    }

    fn renumber(&mut self, to: impl Fn(usize) -> usize) {
        for e in &mut self.entries {
            if let Some(a) = e.pointer_mut("/change/step/arrangement") {
                *a = json!(to(a.as_u64().unwrap() as usize));
            }
        }
    }

    /// The run's result files, written to a directory, and its ledger's text.
    fn written(&self) -> (Dir, String) {
        let dir = Dir::new();
        let mut hashes = BTreeMap::new();
        for (part, rows) in [("rollout", &self.rolled), ("learn", &self.learned)] {
            for (item, row) in rows.iter().enumerate() {
                let Some(row) = row else { continue };
                let file = dir.0.join(format!("{part}-{item}.safetensors"));
                crate::pool::f32_file(&file, part, row).unwrap();
                if !self.forged.contains(&(part, item as u64)) {
                    let bytes: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
                    hashes.insert((part, item as u64), mag_mar::store::hash_of(&bytes));
                }
            }
        }
        let mut entries = self.entries.clone();
        for r in (entries.iter_mut()).filter_map(|e| e["change"].get_mut("result")) {
            let of = (r["part"].as_str().unwrap(), r["item"].as_u64().unwrap());
            let hash = hashes.get(&of).cloned();
            r["hash"] = json!(hash.unwrap_or_else(|| "sha256:11".into()));
        }
        let header = json!({
            "format": "mag-ledger", "version": 5, "at": 0.0,
            "members": [member("workstation")], "offers": [offer("workstation")]
        });
        let lines: Vec<String> = (std::iter::once(&header).chain(&entries))
            .map(|l| format!("{l}\n"))
            .collect();
        (dir, lines.concat())
    }

    /// The run written out and read by the report: its lines, and whether it holds.
    fn reported(&self, asked: &Asked) -> Result<(Vec<Value>, bool), String> {
        let (dir, text) = self.written();
        let read = mag_by::Ledger::from_lines(&text).map_err(|e| e.to_string())?;
        let mut run = Run::of(&read.ledger, asked.job.as_deref())?;
        run.places = by_hand(&run);
        judge(&run, &dir.0, asked)
    }

    /// Holds the report to say that the run breaks `broken`, each at the line of its entry's index
    /// first and for a reason that has these words, and nothing else.
    #[track_caller]
    fn breaks(&self, broken: &[(Check, usize, &str)]) -> Vec<Value> {
        let (lines, holds) = self.reported(&alone()).unwrap();
        assert_eq!(holds, broken.is_empty(), "{:#}", of(&lines, "summary")[0]);
        for check in super::CHECKS {
            let verdict = verdict(&lines, check);
            match broken.iter().find(|b| b.0 == check) {
                Some(&(_, index, why)) => {
                    assert_eq!(verdict["holds"], false, "{check:?}: {verdict:#}");
                    assert_eq!(verdict["line"], index + 2, "{check:?}: {verdict:#}");
                    let said = verdict["why"].as_str().unwrap();
                    assert!(said.contains(why), "{check:?}: {said}");
                }
                None => assert_ne!(verdict["holds"], false, "{check:?}: {verdict:#}"),
            }
        }
        lines
    }
}

/// A directory of its own, gone with it.
struct Dir(PathBuf);

impl Dir {
    fn new() -> Dir {
        static RUNS: AtomicU64 = AtomicU64::new(0);
        let dir = Dir(std::env::temp_dir().join(format!(
            "rollout-learn-report-{}-{}",
            std::process::id(),
            RUNS.fetch_add(1, Ordering::Relaxed)
        )));
        std::fs::create_dir_all(&dir.0).unwrap();
        dir
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Each device's standalone figure.
fn alone() -> Asked {
    Asked {
        job: None,
        standalone: MEMBERS.map(|m| (format!("{m}/0"), RATE)).into(),
    }
}

fn of<'a>(lines: &'a [Value], kind: &str) -> Vec<&'a Value> {
    lines.iter().filter_map(|l| l.get(kind)).collect()
}

fn verdict(lines: &[Value], check: Check) -> Value {
    let summary = of(lines, "summary")[0];
    match check {
        Check::Whole => summary["run"].clone(),
        _ => summary["conditions"][(check as usize).to_string()].clone(),
    }
}

/// A run nothing happens to, but for one result too old.
fn made() -> Made {
    Made::run(Plan::default())
}

/// One whose server is killed, is seen gone, and joins again.
fn made_with_a_leave() -> Made {
    Made::run(Plan {
        killed: Some(20.3),
        back: Some(26.0),
        again: None,
    })
}

#[test]
fn a_run_as_it_should_be_holds() {
    let made = made();
    let lines = made.breaks(&[]);
    let steps = (ITEMS / K as u64) as usize;
    let summary = of(&lines, "summary")[0];
    assert_eq!(summary["taken"], ITEMS);
    assert_eq!(summary["learner_steps"], steps);
    assert_eq!(summary["learner_steps_asked"], steps);
    assert_eq!(summary["written_stale"], 1);
    for check in [
        Check::Whole,
        Check::Versions,
        Check::Given,
        Check::Gaps,
        Check::Throughput,
    ] {
        assert_eq!(verdict(&lines, check)["holds"], true, "{check:?}");
    }
    let leaving = verdict(&lines, Check::Leaving);
    assert_eq!(leaving["holds"], "not judged");
    assert!(leaving["why"].as_str().unwrap().contains("no member left"));
    // The stale result is the laptop's, and its item's two steps are told apart.
    let stale: Vec<u64> = (of(&lines, "stale").iter())
        .map(|s| s["stale"].as_u64().unwrap())
        .collect();
    assert_eq!(stale, [1, 0, 0], "of laptop, server and workstation");
    let (at, thrown) = made.of("stale", |_| true)[0];
    let again = of(&lines, "again");
    assert_eq!(again.len(), 1);
    assert_eq!(again[0]["item"], thrown["item"]);
    assert_eq!(
        again[0]["steps"][0]["became"],
        format!("too old at line {}", at + 2)
    );
    let counted = again[0]["steps"][1]["became"].as_str().unwrap();
    assert!(counted.starts_with("counted at line"), "{counted}");
    // A gap for every token, each pair apart, the workstation with itself the baseline.
    let gaps = of(&lines, "gaps");
    assert_eq!(gaps.len(), 3);
    for g in &gaps {
        assert_eq!(g["baseline"], g["rollout"] == "workstation/0");
        assert_eq!((&g["nan"], &g["clipped"]), (&json!(0), &json!(0.125)));
    }
    let total =
        |of: &[&Value], what: &str| of.iter().map(|g| g[what].as_u64().unwrap()).sum::<u64>();
    let devices = of(&lines, "throughput");
    assert_eq!(
        total(&gaps, "count"),
        devices.last().unwrap()["tokens"].as_u64().unwrap()
    );
    // Its loss is said where a step learned, and as none where no group had an advantage.
    let learner = of(&lines, "learner");
    assert_eq!(learner[0]["loss"], -0.25);
    assert_eq!(
        (&learner[6]["loss"], &learner[6]["learned"]),
        (&Value::Null, &json!(false))
    );
    println!("{}", super::table(&lines));
}

#[test]
fn a_run_with_a_member_that_left_and_joined_again_holds() {
    let made = made_with_a_leave();
    let lines = made.breaks(&[]);
    println!("{}", super::table(&lines));
    assert_eq!(verdict(&lines, Check::Leaving)["holds"], true);
    let (at, _) = made.of("leave", |_| true)[0];
    let went = of(&lines, "went");
    let (join, _) = *made.of("join", |_| true).last().unwrap();
    let said: Vec<(&Value, &Value)> = went.iter().map(|w| (&w["line"], &w["how"])).collect();
    assert_eq!(
        said,
        [
            (&json!(at + 2), &json!("left")),
            (&json!(join + 2), &json!("joined again"))
        ]
    );
    let summary = of(&lines, "summary")[0];
    assert_eq!(
        (&summary["went"], &summary["came_back"]),
        (&json!(1), &json!(1))
    );
    // Its one item in flight ran again on another member and was counted.
    let lost = went[0]["in_flight"].as_array().unwrap();
    assert_eq!(lost.len(), 1);
    let item = lost[0]["item"].as_u64().unwrap();
    assert_eq!(lost[0]["counted_of_line"], made.step_of(item) + 2);
    for none in ["result_on_its_way", "made_before", "of_the_others"] {
        assert!(went[0][none].as_array().unwrap().is_empty(), "{none}");
    }
}

/// An item both runs take, ran under the version before its learner's step's, and the entries of
/// its step and of that step.
fn one(made: &Made) -> (u64, usize, usize, u64) {
    (30..ITEMS)
        .map(|item| {
            let (taker, n) = made.taker(item);
            (item, made.step_of(item), taker, n)
        })
        .find(|&(_, step, _, n)| made.entries[step]["change"]["step"]["version"] == n - 1)
        .unwrap()
}

/// The `f32`s of a learner's row the tests change, and of a rollout's: the version, the learner's
/// step, the tokens, the group's loss, the step's, how the gaps were had.
const VERSION: usize = 1;
const STEP: usize = 6;
const TOKENS: usize = 7;
const LOSS: usize = 10;
const STEP_LOSS: usize = 12;
const UNDER: usize = 16;

impl Made {
    fn learned_row(&mut self, item: u64) -> &mut Vec<f32> {
        self.learned[item as usize].as_mut().unwrap()
    }

    fn rolled_row(&mut self, item: u64) -> &mut Vec<f32> {
        self.rolled[item as usize].as_mut().unwrap()
    }

    /// The run with the items `a` and `b` each in the other's place.
    fn exchange(&mut self, a: u64, b: u64) {
        let other = |i: &Value| match i.as_u64() {
            Some(i) if i == a => json!(b),
            Some(i) if i == b => json!(a),
            _ => i.clone(),
        };
        for e in &mut self.entries {
            for kind in ["step", "result", "stale"] {
                let Some(body) = e["change"].get_mut(kind) else {
                    continue;
                };
                if let Some(took) = body.get_mut("took") {
                    let its: Vec<Value> = took.as_array().unwrap().iter().map(other).collect();
                    *took = json!(its);
                } else {
                    body["item"] = other(&body["item"]);
                    if kind == "step" {
                        let item = body["item"].as_u64().unwrap();
                        body["seed"] = json!(mag_by::item_seed(SEED, item));
                    }
                }
            }
        }
        // The problem and the seed stay the item's.
        for rows in [&mut self.rolled, &mut self.learned] {
            rows.swap(a as usize, b as usize);
            let head = |rows: &[Option<Vec<f32>>], i: u64| -> [f32; 6] {
                let r = rows[i as usize].as_ref().unwrap();
                [r[0], 0.0, r[2], r[3], r[4], r[5]]
            };
            let (of_b, of_a) = (head(rows, a), head(rows, b));
            for (item, its) in [(a, of_a), (b, of_b)] {
                let row = rows[item as usize].as_mut().unwrap();
                row[0] = its[0];
                row[2..6].copy_from_slice(&its[2..]);
            }
        }
    }

    /// The items whose counted step is `member`'s.
    fn items_of(&self, member: &str) -> Vec<u64> {
        (0..ITEMS)
            .filter(|&i| {
                let r = self.count_of("rollout", i);
                self.entries[r]["change"]["result"]["member"] == member
            })
            .collect()
    }

    /// The first entry at which a result of `items` is counted.
    fn first_count(&self, part: &str, items: &[u64]) -> usize {
        items.iter().map(|&i| self.count_of(part, i)).min().unwrap()
    }

    fn stale(&self) -> (usize, u64, usize) {
        let (at, thrown) = self.of("stale", |_| true)[0];
        let item = thrown["item"].as_u64().unwrap();
        let steps = self.of("step", |b| b["part"] == "rollout" && b["item"] == item);
        (at, item, steps[0].0)
    }

    fn done(&self) -> usize {
        self.of("done", |_| true)[0].0
    }

    /// Gives the tokens of `member`'s rollouts the gaps `gap`, of a token's place among them all
    /// and their count.
    fn gaps_of(&mut self, member: &str, gap: impl Fn(usize, usize) -> f32) {
        let items = self.items_of(member);
        let tokens = |m: &mut Made, item| m.learned_row(item)[TOKENS] as usize;
        let n = items.iter().map(|&item| tokens(self, item)).sum();
        let mut i = 0;
        for &item in &items {
            let of_item = tokens(self, item);
            let head = crate::pool::LEARNED_HEAD;
            for g in &mut self.learned_row(item)[head..head + of_item] {
                *g = gap(i, n);
                i += 1;
            }
        }
    }

    /// Takes a token each from as many of `member`'s rollouts as leave it a multiple of 25.
    fn tokens_by_25(&mut self, member: &str) {
        let items = self.items_of(member);
        let n: f32 = items.iter().map(|&i| self.learned_row(i)[TOKENS]).sum();
        for &item in &items[..n as usize % 25] {
            self.learned_row(item)[TOKENS] -= 1.0;
            self.rolled_row(item)[TOKENS] -= 1.0;
        }
    }
}

/// Whether the report has, among all it says is broken, this too.
#[track_caller]
fn also(lines: &[Value], check: Check, index: usize, why: &str) {
    let broken = of(lines, "broken");
    let has = broken.iter().any(|b| {
        b["condition"] == check as usize
            && b["line"] == index + 2
            && b["why"].as_str().unwrap().contains(why)
    });
    assert!(has, "{check:?} at line {}, `{why}`: {broken:#?}", index + 2);
}

// Condition 1: every rollout's version and seed are in the ledger, and none used is older than the
// bound.

#[test]
fn a_step_with_no_seed_or_another_is_told() {
    for (seed, why) in [(None, "says no seed"), (Some(1), "says the seed 1,")] {
        // Of a rollout taken, and of one too old.
        for stale in [false, true] {
            let mut m = made();
            let step = if stale { m.stale().2 } else { one(&m).1 };
            match seed {
                None => drop(m.at(step).as_object_mut().unwrap().remove("seed")),
                Some(seed) => m.at(step)["seed"] = json!(seed),
            }
            m.breaks(&[(Check::Versions, step, why)]);
        }
    }
}

#[test]
fn a_job_with_no_seed_is_told() {
    let mut m = made();
    let submit = m.of("submit", |_| true)[0].0;
    let job = m.at(submit)["graph"]["job"].as_object_mut().unwrap();
    job.remove("seed");
    let first = m.steps("rollout")[0].0;
    m.breaks(&[(Check::Versions, first, "the job gives the item no seed")]);
}

#[test]
fn a_rollout_taken_too_old_is_told() {
    let mut m = made();
    let (item, step, _, n) = one(&m);
    m.at(step)["version"] = json!(n - 3);
    // The ledger says so alone, and the rows say it ran under another.
    let lines = m.breaks(&[
        (Check::Versions, step, "3 older"),
        (
            Check::Gaps,
            m.count_of("rollout", item),
            "worked under version",
        ),
    ]);
    let rollout = of(&lines, "rollout")
        .into_iter()
        .find(|r| r["item"] == item)
        .unwrap();
    assert_eq!(
        (&rollout["staleness"], &rollout["over"]),
        (&json!(3), &json!(true))
    );
    assert_eq!(rollout["agrees"], false);
    // Both say so.
    m.learned_row(item)[VERSION] = (n - 3) as f32;
    m.rolled_row(item)[VERSION] = (n - 3) as f32;
    let lines = m.breaks(&[(Check::Versions, step, "3 older")]);
    let rollout = of(&lines, "rollout")
        .into_iter()
        .find(|r| r["item"] == item)
        .unwrap();
    assert_eq!(rollout["agrees"], true);
}

#[test]
fn the_first_of_two_runs_under_one_arrangement_is_the_one_counted() {
    let mut m = made();
    let (item, step, _, n) = one(&m);
    // The member ran the item before, under a version too old: that run's result came first, and
    // the rows name the second's version.
    let mut before = m.entries[step].clone();
    before["change"]["step"]["version"] = json!(n - 3);
    m.insert(step, vec![before]);
    let lines = m.breaks(&[
        (Check::Versions, step, "3 older"),
        (
            Check::Gaps,
            m.count_of("rollout", item),
            "worked under version",
        ),
    ]);
    let again = of(&lines, "again")
        .into_iter()
        .find(|a| a["item"] == item)
        .unwrap();
    assert_eq!(
        again["steps"][0]["became"],
        format!("counted at line {}", m.count_of("rollout", item) + 2)
    );
    assert_eq!(
        again["steps"][1]["became"],
        "another run of the item was counted"
    );
}

#[test]
fn of_two_runs_under_two_arrangements_the_result_says_which_was_counted() {
    let m = made_with_a_leave();
    let leave = m.of("leave", |_| true)[0].0;
    // The laptop ran an item before the leave and again after it, under a version later.
    let after = |b: &Value| b["part"] == "rollout" && b["device"]["member"] == "laptop";
    let (step, body) = (m.of("step", after).into_iter())
        .find(|s| s.0 > leave + 6)
        .unwrap();
    let (item, version) = (
        body["item"].as_u64().unwrap(),
        body["version"].as_u64().unwrap(),
    );
    let mut m = m.clone();
    let mut before = m.entries[step].clone();
    before["change"]["step"]["version"] = json!(version - 1);
    before["change"]["step"]["arrangement"] = json!(m.of("submit", |_| true)[0].0);
    before["at"] = json!(m.entries[leave - 1]["at"].as_f64().unwrap());
    m.insert(leave, vec![before]);
    let which = |m: &Made| -> Vec<String> {
        let (lines, _) = m.reported(&alone()).unwrap();
        let again = of(&lines, "again")
            .into_iter()
            .find(|a| a["item"] == item)
            .unwrap();
        let steps = again["steps"].as_array().unwrap().iter();
        steps
            .map(|s| s["became"].as_str().unwrap().to_string())
            .collect()
    };
    let counted = format!("counted at line {}", m.count_of("rollout", item) + 2);
    let dropped = format!("dropped at line {}: server left", leave + 1 + 2);
    assert_eq!(which(&m), [dropped, counted.clone()]);
    m.rolled_row(item)[VERSION] -= 1.0;
    assert_eq!(
        which(&m),
        [counted, "another run of the item was counted".to_string()]
    );
}

#[test]
fn a_step_told_after_its_item_s_result_is_not_the_one_counted() {
    let mut m = made_with_a_leave();
    let leave = m.of("leave", |_| true)[0].0;
    // One of the laptop's, counted before the leave, ran on it again after, under that version.
    let its = |b: &Value| b["part"] == "rollout" && b["member"] == "laptop";
    let (counted, body) = (m.of("result", its).into_iter())
        .rfind(|r| r.0 < leave)
        .unwrap();
    let item = body["item"].as_u64().unwrap();
    let step = m.step_of(item);
    let mut again = m.entries[step].clone();
    again["at"] = m.entries[leave]["at"].clone();
    again["change"]["step"]["arrangement"] = json!(leave);
    m.insert(leave + 1, vec![again]);
    let lines = m.breaks(&[]);
    let again = of(&lines, "again")
        .into_iter()
        .find(|a| a["item"] == item)
        .unwrap();
    let became = |i: usize| again["steps"][i]["became"].as_str().unwrap().to_string();
    assert_eq!(became(0), format!("counted at line {}", counted + 2));
    assert_eq!(became(1), "another run of the item was counted");
}

#[test]
fn a_rollout_under_a_version_not_made_yet_is_told() {
    let mut m = made();
    let (item, step, _, n) = one(&m);
    m.at(step)["version"] = json!(n + 5);
    let row = m.learned_row(item);
    (row[VERSION], row[UNDER]) = ((n + 5) as f32, 2.0);
    m.rolled_row(item)[VERSION] = (n + 5) as f32;
    let lines = m.breaks(&[
        (Check::Versions, step, "which no line before it writes"),
        (Check::Given, step, "which it had not been given"),
    ]);
    also(
        &lines,
        Check::Versions,
        step,
        "before that version was made",
    );
    let rollout = of(&lines, "rollout")
        .into_iter()
        .find(|r| r["item"] == item)
        .unwrap();
    assert_eq!(
        (&rollout["staleness"], &rollout["over"]),
        (&json!(-5), &json!(false))
    );
}

#[test]
fn versions_with_no_line_are_told() {
    let mut m = made();
    let gone: Vec<usize> = m.of("weights", |_| true).iter().map(|w| w.0).collect();
    m.remove(&gone);
    let under = |b: &Value| b["part"] == "rollout" && b["version"].is_u64();
    m.breaks(&[
        (
            Check::Versions,
            m.of("step", under)[0].0,
            "which no line before it writes",
        ),
        (Check::Whole, m.steps("learn")[0].0, "wrote no version 1"),
        (
            Check::Given,
            m.of("weights_given", |_| true)[0].0,
            "which no line before it writes",
        ),
    ]);
}

#[test]
fn a_version_written_after_what_ran_under_it_is_told() {
    let mut m = made();
    let written = m.of("weights", |b| b["version"] == 10)[0].0;
    let line = m.entries[written].clone();
    let under = |b: &Value| b["part"] == "rollout" && b["version"] == 10;
    let to = m.of("step", under).last().unwrap().0;
    m.insert(to + 1, vec![line]);
    m.remove(&[written]);
    // The batch the learner took under it was judged by the version before.
    let took: Vec<u64> = (m.steps("learn")[10].1["took"].as_array().unwrap().iter())
        .map(|i| i.as_u64().unwrap())
        .collect();
    let lines = m.breaks(&[
        (
            Check::Versions,
            m.of("step", under)[0].0,
            "ran under version 10, which no line before it",
        ),
        (
            Check::Given,
            m.of("weights_given", |b| b["version"] == 10)[0].0,
            "no line before it",
        ),
    ]);
    also(
        &lines,
        Check::Versions,
        m.first_count("rollout", &took),
        "step 10 was made here, before line",
    );
}

#[test]
fn a_result_thrown_away_that_was_not_too_old_is_told() {
    let mut m = made();
    let (at, item, step) = m.stale();
    let version = m.at(at)["version"].as_u64().unwrap();
    m.at(at)["current"] = json!(version + 2);
    m.breaks(&[(Check::Versions, at, "within 2")]);
    // And one of a version no step of the item ran under.
    let mut m = made();
    m.at(at)["version"] = json!(version - 1);
    let lines = m.breaks(&[
        // The step whose result was thrown away is then the first of the two that may be counted.
        (Check::Versions, step, "3 older than the"),
        (
            Check::Gaps,
            m.count_of("rollout", item),
            "worked under version",
        ),
    ]);
    also(&lines, Check::Versions, at, "no step of it ran under that");
    let again = of(&lines, "again")[0];
    assert_eq!(
        (&again["item"], &again["steps"][0]["line"]),
        (&json!(item), &json!(step + 2))
    );
}

#[test]
fn a_result_with_no_step_is_told() {
    let mut m = made();
    let (item, step, ..) = one(&m);
    m.remove(&[step]);
    m.breaks(&[(
        Check::Versions,
        m.count_of("rollout", item),
        "no step of it there",
    )]);
}

#[test]
fn a_learner_s_step_under_another_version_is_told() {
    let mut m = made();
    let step = m.steps("learn")[12].0;
    m.at(step)["version"] = json!(11);
    m.breaks(&[(Check::Versions, step, "step 12 began under version 11")]);
}

#[test]
fn a_row_that_says_another_run_is_told() {
    // Two rows of one step that are each other's, as the results of the ledger.
    let mut m = made();
    let took = |m: &Made, n: usize| -> Vec<u64> {
        let took = m.steps("learn")[n].1["took"].as_array().unwrap().clone();
        took.iter().map(|i| i.as_u64().unwrap()).collect()
    };
    let alike = |m: &Made, a: u64, b: u64| {
        let row = |i: u64| m.learned[i as usize].as_ref().unwrap();
        row(a)[VERSION] == row(b)[VERSION] && row(a)[TOKENS] == row(b)[TOKENS]
    };
    let two = (0..36)
        .map(|n| took(&m, n))
        .find_map(|t| {
            let other = t[1..].iter().find(|&&i| alike(&m, t[0], i))?;
            Some([t[0], *other])
        })
        .unwrap();
    m.learned.swap(two[0] as usize, two[1] as usize);
    let step = m.step_of(two[0]).min(m.step_of(two[1]));
    let lines = m.breaks(&[(Check::Versions, step, "the learner's row says version")]);
    also(&lines, Check::Versions, step, "the learner's of");
    // The same with the files alone exchanged: neither is the result the ledger counts.
    m.forged.extend(two.iter().map(|&i| ("learn", i)));
    let first = m.first_count("learn", &two);
    m.breaks(&[(Check::Gaps, first, "is not the result the ledger counts")]);
    // The learner's row of another step, and the rollout's own of another version.
    let mut m = made();
    let (item, step, ..) = one(&m);
    m.learned_row(item)[STEP] += 1.0;
    m.breaks(&[(Check::Versions, step, "the learner's row says")]);
    let mut m = made();
    m.rolled_row(item)[VERSION] -= 1.0;
    m.breaks(&[(Check::Versions, step, "the rollout's row says")]);
}

// Condition 2: each version is given each member once.

#[test]
fn a_version_given_twice_is_told() {
    // The coordinator's own member too.
    for whose in ["laptop", "workstation"] {
        let mut m = made();
        let (give, _) = m.of("weights_given", |b| b["member"] == whose)[20];
        let line = m.entries[give].clone();
        m.insert(give + 1, vec![line]);
        let lines = m.breaks(&[(Check::Given, give + 1, "again in one membership")]);
        let over: Vec<&Value> = (of(&lines, "weights_given").into_iter())
            .filter(|g| g["over"] == true)
            .collect();
        assert_eq!((over.len(), &over[0]["count"]), (1, &json!(2)));
    }
}

#[test]
fn a_version_run_and_never_given_is_told() {
    for whose in [None, Some("laptop"), Some("workstation")] {
        let mut m = made();
        let its = |b: &Value| whose.is_none_or(|w| b["member"] == w);
        let gone: Vec<usize> = m.of("weights_given", its).iter().map(|g| g.0).collect();
        assert!(!gone.is_empty());
        m.remove(&gone);
        // The coordinator's own member keeps each version as it is written.
        let ran = |b: &Value| {
            let member = &b["device"]["member"];
            let given = member != "workstation" && whose.is_none_or(|w| member == w);
            b["part"] == "rollout" && b["version"].is_u64() && given
        };
        match m.of("step", ran).first() {
            Some(step) => {
                let why = "which it had not been given";
                let step = step.0;
                m.breaks(&[(Check::Given, step, why)]);
            }
            None => _ = m.breaks(&[]),
        }
    }
}

#[test]
fn a_member_that_joined_again_may_be_given_a_version_again() {
    let mut m = made_with_a_leave();
    let join = m.of("join", |_| true)[2].0;
    let (_, before) = m.of("weights_given", |b| b["member"] == "server")[2];
    let line = entry(
        m.entries[join]["at"].as_f64().unwrap(),
        json!({ "weights_given": before }),
    );
    let version = before["version"].clone();
    m.insert(join + 1, vec![line]);
    let lines = m.breaks(&[]);
    let again: Vec<&Value> = (of(&lines, "weights_given").into_iter())
        .filter(|g| g["member"] == "server" && g["version"] == version)
        .collect();
    let said = |g: &Value| {
        (
            g["membership"].clone(),
            g["count"].clone(),
            g["before"].clone(),
        )
    };
    assert_eq!(said(again[0]), (json!(1), json!(1), json!(false)));
    assert_eq!(said(again[1]), (json!(2), json!(1), json!(true)));
}

// Condition 3: the gap of each token sampled, a device pair.

#[test]
fn a_gap_that_is_no_number_is_told() {
    let head = crate::pool::LEARNED_HEAD;
    // Every one of a device's, and one alone.
    let mut m = made();
    let laptop_s = m.items_of("laptop");
    for &item in &laptop_s {
        let row = m.learned_row(item);
        let tokens = row[TOKENS] as usize;
        row[head..head + tokens].fill(f32::NAN);
    }
    let first = m.first_count("rollout", &laptop_s);
    let lines = m.breaks(&[(Check::Gaps, first, "16 of its 16 gaps are no number")]);
    let pair = of(&lines, "gaps")
        .into_iter()
        .find(|g| g["rollout"] == "laptop/0")
        .unwrap();
    assert_eq!(
        (&pair["count"], &pair["nan"]),
        (&json!(0), &json!(16 * laptop_s.len()))
    );
    for odd in [f32::NAN, f32::INFINITY] {
        let mut m = made();
        m.learned_row(40)[head] = odd;
        m.breaks(&[(Check::Gaps, m.count_of("rollout", 40), "1 of its")]);
    }
}

#[test]
fn a_gap_worked_under_another_version_is_told() {
    let mut m = made();
    let older: Vec<u64> = (0..ITEMS)
        .filter(|&i| m.learned_row(i)[UNDER] == 2.0)
        .collect();
    for &item in &older {
        m.learned_row(item)[UNDER] = 1.0;
    }
    let first = m.first_count("rollout", &older);
    m.breaks(&[(Check::Gaps, first, "its gaps were worked under version")]);
}

#[test]
fn a_file_that_is_not_the_ledger_s_result_is_told() {
    let mut m = made();
    for item in 0..ITEMS {
        let row = m.learned_row(item);
        row[crate::pool::LEARNED_HEAD..]
            .iter_mut()
            .for_each(|g| *g *= 100.0);
        m.forged.insert(("learn", item));
    }
    let first = m.first_count("learn", &[0, 1, 2, 3]);
    let lines = m.breaks(&[(Check::Gaps, first, "is not the result the ledger counts")]);
    assert!(
        of(&lines, "gaps").is_empty(),
        "a gap read from a file that is no evidence"
    );
    // The rollout's own, whose tokens are then not known.
    let mut m = made();
    m.forged.insert(("rollout", 40));
    let counted = m.count_of("rollout", 40);
    let lines = m.breaks(&[(
        Check::Gaps,
        counted,
        "rollout-40.safetensors is not the result",
    )]);
    assert_eq!(verdict(&lines, Check::Throughput)["holds"], "not judged");
    // And a file that is not there.
    let mut m = made();
    let counted = m.count_of("learn", 40);
    m.learned[40] = None;
    m.breaks(&[(Check::Gaps, counted, "learn-40.safetensors")]);
}

#[test]
fn a_row_with_fewer_gaps_than_tokens_is_told() {
    let mut m = made();
    for item in 0..ITEMS {
        let row = m.learned_row(item);
        row[TOKENS] = (row[TOKENS] / 2.0).floor();
    }
    let every: Vec<u64> = (0..ITEMS).collect();
    let first = m.first_count("rollout", &every);
    m.breaks(&[(Check::Gaps, first, " gaps, of the ")]);
    let mut m = made();
    let laptop_s = m.items_of("laptop");
    for &item in &laptop_s {
        m.learned_row(item)[TOKENS] = 0.0;
    }
    let first = m.first_count("rollout", &laptop_s);
    m.breaks(&[(Check::Gaps, first, "0 gaps, of the 16 tokens")]);
    // A rollout that sampled nothing has no gap to say.
    let mut m = made();
    m.learned_row(40)[TOKENS] = 0.0;
    m.rolled_row(40)[TOKENS] = 0.0;
    m.breaks(&[(
        Check::Gaps,
        m.count_of("rollout", 40),
        "0 gaps, of the 0 tokens",
    )]);
}

/// The gaps of each device's pair with the learner's that are said to be over M-2's bounds: the
/// pair's rollouts' device, and the line.
fn over(lines: &[Value]) -> Vec<(&'static str, u64)> {
    let mut over = Vec::new();
    for b in of(lines, "broken") {
        let why = b["why"].as_str().unwrap();
        for member in MEMBERS {
            if why.contains(&format!("the gaps {member}/0 -> workstation/0 are")) {
                assert_eq!(b["condition"], Check::Gaps as usize, "{why}");
                over.push((member, b["line"].as_u64().unwrap()));
            }
        }
    }
    over
}

/// Gaps over 0.015 in the mean alone: their 99th percentile is as small.
fn mean_over(_: usize, _: usize) -> f32 {
    0.016
}

/// Gaps over 0.20 at the 99th percentile alone, 2% of them large: their mean is about 0.005.
fn p99_over(i: usize, n: usize) -> f32 {
    if i <= n / 50 { 0.25 } else { 1e-4 }
}

/// One device's alone, which over all three together are within both bounds; the learner's own
/// device is bound as the others are.
#[test]
fn a_device_pair_over_either_bound_is_told_and_no_other_is() {
    for gap in [mean_over, p99_over] {
        for member in MEMBERS {
            let mut m = made();
            m.gaps_of(member, gap);
            let pair = format!("{member}/0 -> workstation/0");
            let lines = m.breaks(&[(Check::Gaps, m.done(), &pair)]);
            assert_eq!(over(&lines), [(member, m.done() as u64 + 2)]);
            assert_eq!(of(&lines, "broken").len(), 1, "{pair}");
        }
    }
}

#[test]
fn each_device_pair_over_the_bounds_is_told_once() {
    let mut m = made();
    // The laptop's over both bounds, the server's over one.
    m.gaps_of("laptop", |_, _| 0.25);
    m.gaps_of("server", p99_over);
    let lines = m.breaks(&[(Check::Gaps, m.done(), " -> workstation/0")]);
    let line = m.done() as u64 + 2;
    assert_eq!(over(&lines), [("laptop", line), ("server", line)]);
    assert_eq!(of(&lines, "broken").len(), 2);
}

/// Of every 25 gaps 24 are 1/64 and one is 0, which is 0.015 in the mean with nothing rounded.
#[test]
fn a_mean_gap_at_its_bound_holds_and_just_over_it_breaks() {
    let mut m = made();
    for member in MEMBERS {
        m.tokens_by_25(member);
        m.gaps_of(member, |i, n| if i < n / 25 { 0.0 } else { 1.0 / 64.0 });
    }
    let lines = m.breaks(&[]);
    assert_eq!(verdict(&lines, Check::Gaps)["holds"], true);
    for pair in of(&lines, "gaps") {
        assert_eq!(pair["mean"], 0.015, "{pair:#}");
    }
    for member in MEMBERS {
        let mut m = m.clone();
        // One gap of them all larger, by 1/64.
        m.gaps_of(member, |i, n| if i + 1 < n / 25 { 0.0 } else { 1.0 / 64.0 });
        let lines = m.breaks(&[(Check::Gaps, m.done(), member)]);
        assert_eq!(over(&lines), [(member, m.done() as u64 + 2)]);
    }
}

/// The hundredth of the gaps above the 99th percentile may be as large as they are.
#[test]
fn a_99th_percentile_at_its_bound_holds_and_just_over_it_breaks() {
    let at = |p99: f32| {
        move |i: usize, n: usize| match i.cmp(&(n / 100)) {
            std::cmp::Ordering::Less => 0.5,
            std::cmp::Ordering::Equal => p99,
            std::cmp::Ordering::Greater => 0.0,
        }
    };
    let mut m = made();
    for member in MEMBERS {
        m.gaps_of(member, at(0.2));
    }
    let lines = m.breaks(&[]);
    assert_eq!(verdict(&lines, Check::Gaps)["holds"], true);
    for pair in of(&lines, "gaps") {
        assert_eq!((&pair["p99"], &pair["max"]), (&json!(0.2f32), &json!(0.5)));
    }
    for member in MEMBERS {
        let mut m = m.clone();
        m.gaps_of(member, at(0.2f32.next_up()));
        let lines = m.breaks(&[(Check::Gaps, m.done(), member)]);
        assert_eq!(over(&lines), [(member, m.done() as u64 + 2)]);
    }
}

/// They break the condition themselves, and neither put a pair over a bound nor hide that it is.
#[test]
fn gaps_that_are_no_number_are_in_neither_the_mean_nor_the_percentile() {
    for odd in [f32::NAN, f32::INFINITY] {
        // Half of them, and all.
        for share in [2, 1] {
            let mut m = made();
            m.gaps_of("laptop", |i, _| if i % share == 0 { odd } else { 1e-4 });
            let first = m.first_count("rollout", &m.items_of("laptop"));
            let lines = m.breaks(&[(Check::Gaps, first, "gaps are no number")]);
            assert_eq!(over(&lines), [], "{odd}, one of {share}");
        }
        for gap in [mean_over, p99_over] {
            let mut m = made();
            m.gaps_of("laptop", |i, n| match i % 2 {
                0 => odd,
                _ => gap(i / 2, n / 2),
            });
            let first = m.first_count("rollout", &m.items_of("laptop"));
            let lines = m.breaks(&[(Check::Gaps, first, "gaps are no number")]);
            assert_eq!(over(&lines), [("laptop", m.done() as u64 + 2)], "{odd}");
        }
    }
}

// Condition 4: the throughput against the devices' alone.

/// The run's clock `by` times as slow; and its rollouts too, if `steps`.
fn slower(by: f64, steps: bool) -> Made {
    let mut m = made();
    for e in &mut m.entries {
        e["at"] = json!(e["at"].as_f64().unwrap() * by);
        if let Some(s) = e.pointer_mut("/change/step/seconds")
            && steps
        {
            *s = json!(s.as_f64().unwrap() * by);
        }
    }
    m
}

#[test]
fn a_run_too_slow_is_told_and_where_its_time_went() {
    for (steps, why) in [(false, "idle with no rollout"), (true, "slower than alone")] {
        let m = slower(10.0, steps);
        let lines = m.breaks(&[(Check::Throughput, m.done(), "the pool made 9.")]);
        let said = verdict(&lines, Check::Throughput)["why"]
            .as_str()
            .unwrap()
            .to_string();
        let first = said.split("the rest: ").nth(1).unwrap();
        assert!(first.contains(why), "{first}");
        // Without the devices' own figures it is not judged, and never held to be so.
        let (lines, holds) = m.reported(&Asked::default()).unwrap();
        assert!(holds);
        let verdict = verdict(&lines, Check::Throughput);
        assert_eq!(verdict["holds"], "not judged");
        let why = verdict["why"].as_str().unwrap();
        assert!(
            why.ends_with("of laptop/0, server/0, workstation/0"),
            "{why}"
        );
    }
    // The spans no device ran anything in have their lines.
    let (lines, _) = slower(10.0, false).reported(&alone()).unwrap();
    assert!(!of(&lines, "nothing_ran").is_empty());
}

/// Condition 4's 81%, from both sides: the share is worked out here, from the run's own steps and
/// tokens, and each device's figure alone is made the one that gives it.
#[test]
fn a_throughput_just_under_the_81_percent_breaks_and_just_over_it_holds() {
    let mut m = made();
    let steps: Vec<(f64, f64)> = (m.entries.iter())
        .filter_map(|e| {
            let step = e.pointer("/change/step")?;
            let at = e["at"].as_f64().unwrap();
            (step["part"] == "rollout").then(|| (at - step["seconds"].as_f64().unwrap(), at))
        })
        .collect();
    let first = steps.iter().map(|s| s.0).fold(f64::INFINITY, f64::min);
    let last = steps.iter().map(|s| s.1).fold(0.0, f64::max);
    let tokens: f64 = (0..ITEMS).map(|i| f64::from(m.rolled_row(i)[TOKENS])).sum();
    // No member comes or goes: each device is in the pool all along.
    let device_seconds = MEMBERS.len() as f64 * (last - first);
    for (share, holds) in [(0.8099, false), (0.8101, true)] {
        let mut asked = alone();
        for figure in asked.standalone.values_mut() {
            *figure = tokens / (share * device_seconds);
        }
        let (lines, all) = m.reported(&asked).unwrap();
        let verdict = verdict(&lines, Check::Throughput);
        assert_eq!(verdict["holds"], holds, "{share}: {verdict:#}");
        assert_eq!(all, holds, "{share}");
    }
}

#[test]
fn a_throughput_wants_every_device_s_figure_and_no_other_s() {
    let m = made();
    let mut asked = alone();
    asked.standalone.remove("server/0");
    let (lines, holds) = m.reported(&asked).unwrap();
    assert!(holds);
    let verdict = verdict(&lines, Check::Throughput);
    assert_eq!(verdict["holds"], "not judged");
    assert!(verdict["why"].as_str().unwrap().ends_with("of server/0"));
    asked.standalone.insert("sever/0".into(), 20.0);
    let why = m.reported(&asked).unwrap_err();
    assert!(
        why.contains("the pool's devices are laptop/0, server/0, workstation/0"),
        "{why}"
    );
}

#[test]
fn a_wait_behind_the_learner_is_told_apart() {
    let (lines, _) = made().reported(&alone()).unwrap();
    let of_device = |device: &str| -> f64 {
        (of(&lines, "throughput").into_iter())
            .find(|t| t["device"] == device)
            .and_then(|t| t["seconds_not_useful"]["behind"].as_f64())
            .unwrap()
    };
    assert_eq!((of_device("server/0"), of_device("laptop/0")), (0.0, 0.0));
    assert!(
        of_device("workstation/0") > 0.5,
        "{}",
        of_device("workstation/0")
    );
}

// Condition 5: what a member that leaves loses.

/// The server's last step before it left, and its leave.
fn left(m: &Made) -> (usize, usize) {
    let leave = m.of("leave", |_| true)[0].0;
    let its = m.of("step", |b| b["device"]["member"] == "server");
    let last = its.iter().rfind(|s| s.0 < leave).unwrap().0;
    (last, leave)
}

#[test]
fn items_lost_for_good_are_told() {
    let mut m = made_with_a_leave();
    let (lines, _) = m.reported(&alone()).unwrap();
    let in_flight = of(&lines, "went")[0]["in_flight"][0]["item"]
        .as_u64()
        .unwrap();
    let lost = [in_flight, 100, 101];
    let mut first = usize::MAX;
    for item in lost {
        let (taker, _) = m.taker(item);
        first = first.min(taker);
        let took = m.at(taker)["took"].as_array_mut().unwrap();
        took.retain(|i| *i != item);
        m.learned[item as usize] = None;
        m.rolled[item as usize] = None;
    }
    let of_them = |b: &Value| lost.iter().any(|&i| b["item"] == i) && b["part"] != "learn";
    let steps = m.of("step", of_them);
    let results = m.of("result", |b| lost.iter().any(|&i| b["item"] == i));
    let gone: Vec<usize> = steps.iter().chain(&results).map(|e| e.0).collect();
    let named = m.at(first)["took"].as_array().unwrap().len();
    let short = format!("names {named} items it took, of 4");
    first -= gone.iter().filter(|&&g| g < first).count();
    let (last, _) = left(&m);
    assert!(gone.iter().all(|&g| g > last));
    m.remove(&gone);
    let missing = format!("item {in_flight} of the 144 has 0 results");
    let lines = m.breaks(&[
        (Check::Whole, first, &short),
        (Check::Leaving, m.done(), &missing),
    ]);
    also(&lines, Check::Whole, m.done(), &missing);
    // The server had ended the first of them: the result was lost on its way, and it never ran
    // again.
    let mut told = m.entries[last].clone();
    told["change"]["step"]["item"] = json!(in_flight);
    told["change"]["step"]["seed"] = json!(mag_by::item_seed(SEED, in_flight));
    m.insert(last + 1, vec![told]);
    let lines = m.breaks(&[
        (Check::Whole, first + 1, &short),
        (Check::Leaving, m.done(), &missing),
    ]);
    let went = of(&lines, "went")[0];
    let lost = json!([{
        "item": in_flight, "member": "server", "line": last + 3, "counted_of_line": null
    }]);
    assert_eq!(went["result_on_its_way"], lost);
    // Lost by the leave, and not again by the coming back.
    assert_eq!(of(&lines, "went")[1]["result_on_its_way"], json!([]));
}

#[test]
fn results_a_leaving_member_had_made_and_lost_are_told() {
    let mut m = made_with_a_leave();
    let (last, leave) = left(&m);
    let after = |b: &Value| b["part"] == "rollout" && b["device"]["member"] == "laptop";
    let items: Vec<u64> = (m.of("step", after).iter())
        .filter(|s| s.0 > leave)
        .map(|s| s.1["item"].as_u64().unwrap())
        .take(6)
        .collect();
    let made: Vec<Value> = (items.iter())
        .map(|&item| {
            let mut step = m.entries[last].clone();
            step["change"]["step"]["item"] = json!(item);
            step["change"]["step"]["seed"] = json!(mag_by::item_seed(SEED, item));
            step
        })
        .collect();
    // The last of them may have been on its way; the five before it were not.
    m.insert(last + 1, made.clone());
    let lines = m.breaks(&[(
        Check::Leaving,
        leave + 6,
        "made before the last of its copy",
    )]);
    let went = of(&lines, "went")[0];
    assert_eq!(went["made_before"].as_array().unwrap().len(), 5);
    assert_eq!(went["result_on_its_way"].as_array().unwrap().len(), 1);
    // Where the ledger does not replay, as this one, of records no pool wrote, does not, the copy
    // may have been taken off between, and they lost by that: they are said, and not judged.
    let (dir, text) = m.written();
    let ledger = dir.0.join("ledger.jsonl");
    std::fs::write(&ledger, text).unwrap();
    let (lines, _) = super::report(&ledger, &dir.0, &alone()).unwrap();
    let went = of(&lines, "went")[0];
    assert_eq!(went["in_flight"], Value::Null);
    assert_eq!(went["made_before"].as_array().unwrap().len(), 5);
    let leaving = verdict(&lines, Check::Leaving);
    assert_eq!(leaving["holds"], "not judged", "{leaving}");
    let mut m = made_with_a_leave();
    m.insert(last + 1, made[..1].to_vec());
    m.breaks(&[]);
    // It is the leave that lost it, also where the pool had placed the job again between.
    let (tick, leave) = (last + 2, leave + 1);
    let at = m.entries[last]["at"].as_f64().unwrap();
    m.insert(tick, vec![entry(at, json!("tick"))]);
    let between = m
        .steps("rollout")
        .iter()
        .map(|s| s.0)
        .find(|&i| i > tick)
        .unwrap();
    assert!(between < leave + 1);
    m.at(between)["arrangement"] = json!(tick);
    let lines = m.breaks(&[]);
    let went = of(&lines, "went")[0];
    assert_eq!(went["result_on_its_way"].as_array().unwrap().len(), 1);
}

#[test]
fn an_item_counted_twice_is_told() {
    for mut m in [made(), made_with_a_leave()] {
        let counted = m.count_of("rollout", 50);
        let line = m.entries[counted].clone();
        m.insert(counted + 1, vec![line]);
        m.breaks(&[
            (
                Check::Whole,
                counted + 1,
                "item 50 of the 144 has 2 results",
            ),
            (
                Check::Leaving,
                counted + 1,
                "item 50 of the 144 has 2 results",
            ),
        ]);
    }
}

#[test]
fn a_rollout_of_a_member_that_stayed_lost_by_a_leave_is_told() {
    let m = made_with_a_leave();
    let submitted = m.of("submit", |_| true)[0].0;
    let (_, leave) = left(&m);
    let join = m.of("join", |_| true).last().unwrap().0;
    assert!(join > leave);
    // By the leave, and by the coming back: each is told of its own alone. Its copy runs on, or the
    // pool chose to take it off with that line, and puts it back.
    for (n, (before, change)) in [(submitted, leave), (leave, join)].into_iter().enumerate() {
        for moved in [false, true] {
            let mut m = made_with_a_leave();
            let after = |b: &Value| b["part"] == "rollout" && b["device"]["member"] == "laptop";
            let steps = m.of("step", after);
            let step = steps.iter().find(|s| s.0 > change + 6).unwrap().0;
            // Under way at the change, told after, and run again under the change's arrangement.
            let mut dropped = m.entries[step].clone();
            let at = m.entries[change]["at"].as_f64().unwrap();
            dropped["at"] = json!(at + 0.1);
            dropped["change"]["step"]["arrangement"] = json!(before);
            let version = m.of("weights_given", |b| b["member"] == "laptop");
            let version = version.iter().rfind(|g| g.0 < change).unwrap().1["version"].clone();
            dropped["change"]["step"]["version"] = version;
            let mut line = change + 3;
            m.insert(change + 1, vec![dropped]);
            if moved {
                let copies =
                    |laptop| [("workstation", 1), ("server", n as u32), ("laptop", laptop)];
                m.entries[change] = placing(m.entries[change].clone(), copies(0));
                let back = placing(entry(at, json!("tick")), copies(1));
                m.insert(change + 1, vec![back]);
                line += 1;
            }
            let lines = m.breaks(&[(Check::Leaving, change, "of a member that stayed")]);
            let went = of(&lines, "went");
            let others = &went[n]["of_the_others"];
            assert_eq!(
                (&others[0]["member"], &others[0]["line"]),
                (&json!("laptop"), &json!(line))
            );
            assert_eq!(went[1 - n]["of_the_others"], json!([]));
        }
    }
}

/// The rollouts under way at the leave `leave`, by item: each one's step, and its member's next.
fn under_way(m: &Made, leave: usize) -> BTreeMap<u64, (usize, usize)> {
    let at = m.entries[leave]["at"].as_f64().unwrap();
    let steps = m.steps("rollout");
    (steps.iter().filter(|s| s.0 > leave))
        .filter(|s| {
            let end = m.entries[s.0]["at"].as_f64().unwrap();
            end - s.1["seconds"].as_f64().unwrap() < at
        })
        .map(|(step, body)| {
            let next = |s: &&(usize, &Value)| s.0 > *step && s.1["device"] == body["device"];
            let next = steps.iter().find(next).unwrap().0;
            (body["item"].as_u64().unwrap(), (*step, next))
        })
        .collect()
}

#[test]
fn more_items_out_than_a_member_ran_at_a_time_are_told() {
    let mut m = made_with_a_leave();
    let (_, leave) = left(&m);
    // The one given last of those under way: since the server ended its last step.
    let (item, (_, next)) = under_way(&m, leave).pop_last().unwrap();
    let later = m.entries[next]["change"]["step"]["item"].as_u64().unwrap();
    // The member ran its next item at the leave, and the one it ran then only after it.
    m.exchange(item, later);
    let why = "which had been given out, and it ran 1 at a time";
    m.breaks(&[(Check::Leaving, leave, why)]);
}

#[test]
fn an_item_a_staying_member_had_not_begun_is_not_held_against_the_one_that_left() {
    let mut m = made_with_a_leave();
    let (_, leave) = left(&m);
    let (item, (step, _)) = under_way(&m, leave).pop_first().unwrap();
    // Given to a member that stayed before the leave, and begun after it.
    m.at(step)["seconds"] = json!(1e-3);
    let lines = m.breaks(&[]);
    let went = of(&lines, "went")[0];
    let in_flight = went["in_flight"].as_array().unwrap();
    assert_eq!(in_flight.len(), 2);
    for i in in_flight {
        assert_eq!(i["or_another_s"], i["item"] == item);
    }
}

#[test]
fn an_item_begun_late_by_a_copy_s_first_step_was_not_in_flight() {
    let mut m = made_with_a_leave();
    let (_, leave) = left(&m);
    let under = under_way(&m, leave);
    let late = *under.first_key_value().unwrap().0;
    let (step, later) = (under.first_key_value(), under.last_key_value());
    let (step, later) = (step.unwrap().1.0, later.unwrap().1.0);
    let at = |i: usize| m.entries[i]["at"].as_f64().unwrap();
    let began = at(later)
        - m.entries[later]["change"]["step"]["seconds"]
            .as_f64()
            .unwrap();
    let seconds = at(step) - (began + at(leave)) / 2.0;
    // Its copy, a second one there since the submission, ran on through the leave: the step says
    // the arrangement of its end, which is later than the item was out.
    let by = m.entries[step]["change"]["step"]["device"]["member"].clone();
    m.at(step)["seconds"] = json!(seconds);
    m.at(step)["copy"] = json!(1);
    assert!(m.at(step)["arrangement"].as_u64().unwrap() >= leave as u64);
    let copies = ONE_EACH.map(|(member, n)| (member, n + u32::from(by == member)));
    let submitted = m.of("submit", |_| true)[0].0;
    m.entries[submitted] = placing(m.entries[submitted].clone(), copies);
    let lines = m.breaks(&[]);
    let went = of(&lines, "went")[0];
    let in_flight = went["in_flight"].as_array().unwrap();
    assert_eq!(in_flight.len(), 1);
    assert_ne!(in_flight[0]["item"], late);
}

#[test]
fn a_copy_that_never_told_a_step_may_have_held_one() {
    // As where more were out than it ran at a time, but it had two copies.
    let mut m = made_with_a_leave();
    let (_, leave) = left(&m);
    let (item, (_, next)) = under_way(&m, leave).pop_last().unwrap();
    let later = m.entries[next]["change"]["step"]["item"].as_u64().unwrap();
    m.exchange(item, later);
    let submitted = m.of("submit", |_| true)[0].0;
    let two = ONE_EACH.map(|(member, n)| (member, n + u32::from(member == "server")));
    m.entries[submitted] = placing(m.entries[submitted].clone(), two);
    let lines = m.breaks(&[]);
    let went = of(&lines, "went")[0];
    assert_eq!(went["ran_at_a_time"], 2);
    assert_eq!(went["in_flight"].as_array().unwrap().len(), 2);
    assert_eq!(verdict(&lines, Check::Leaving)["holds"], true);
}

#[test]
fn an_item_another_may_have_lost_does_not_try_the_condition() {
    // Just before the leave a second copy of the laptop's was taken off, or its program began again
    // within its grace: the item may have been that one's.
    let line = [
        entry(0.0, json!("tick")),
        comes_back(0.0, "laptop", &["loop"], &[]),
    ];
    for (mut line, copies) in line.into_iter().zip([2, 1]) {
        let mut m = made_with_a_leave();
        let (_, leave) = left(&m);
        let submitted = m.of("submit", |_| true)[0].0;
        let before = [("workstation", 1), ("server", 1), ("laptop", copies)];
        m.entries[submitted] = placing(m.entries[submitted].clone(), before);
        let at = m.entries[leave]["at"].as_f64().unwrap() - 1e-3;
        line["at"] = json!(at);
        m.insert(leave, vec![placing(line, ONE_EACH)]);
        let lines = m.breaks(&[]);
        let went = of(&lines, "went");
        let went = went.iter().find(|w| w["member"] == "server").unwrap();
        let in_flight = went["in_flight"].as_array().unwrap();
        assert_eq!(in_flight.len(), 1);
        assert_eq!(in_flight[0]["or_another_s"], true);
        let leaving = verdict(&lines, Check::Leaving);
        assert_eq!(leaving["holds"], "not judged");
        let why = leaving["why"].as_str().unwrap();
        assert!(why.contains("nothing was surely in flight"), "{why}");
        // Told by the server after its line, though begun only then, it was the server's.
        let item = in_flight[0]["item"].clone();
        let (last, leave) = left(&m);
        let mut told = m.entries[last].clone();
        told["at"] = json!(m.entries[leave]["at"].as_f64().unwrap() + 2e-3);
        told["change"]["step"]["seconds"] = json!(1e-3);
        told["change"]["step"]["item"] = item.clone();
        told["change"]["step"]["seed"] = json!(mag_by::item_seed(SEED, item.as_u64().unwrap()));
        m.insert(leave + 1, vec![told]);
        let lines = m.breaks(&[]);
        let went = of(&lines, "went");
        let went = went.iter().find(|w| w["member"] == "server").unwrap();
        let in_flight = went["in_flight"].as_array().unwrap();
        assert_eq!(in_flight.len(), 1);
        assert_eq!(in_flight[0]["item"], item);
        assert_eq!(in_flight[0]["or_another_s"], false);
        assert_eq!(verdict(&lines, Check::Leaving)["holds"], true);
    }
}

/// A copy of the laptop's that told nothing was taken off after another's was free and before that
/// one began a later item. That item may have been given it before then, with the one the taken-off
/// copy held still out: it is no sign that the item lost was not that one's.
#[test]
fn a_later_item_begun_since_a_copy_was_taken_off_may_have_been_given_before() {
    let mut m = made_with_a_leave();
    let (_, leave) = left(&m);
    let submitted = m.of("submit", |_| true)[0].0;
    let before = [("workstation", 1), ("server", 1), ("laptop", 2)];
    m.entries[submitted] = placing(m.entries[submitted].clone(), before);
    // The later item given last, and the end of its copy's step before.
    let (_, (step, _)) = under_way(&m, leave).pop_last().unwrap();
    let device = m.entries[step]["change"]["step"]["device"].clone();
    let steps = m.of("step", |b| b["device"] == device && b["part"] == "rollout");
    let told = steps.iter().rfind(|s| s.0 < step).unwrap().0;
    let at = |i: usize| m.entries[i]["at"].as_f64().unwrap();
    let (free, end) = (at(told), at(step));
    let off = (told..).find(|&i| at(i) > free + 1e-3).unwrap();
    m.at(step)["seconds"] = json!(end - free - 2e-3);
    m.insert(
        off,
        vec![placing(entry(free + 1e-3, json!("tick")), ONE_EACH)],
    );
    let lines = m.breaks(&[]);
    let went = of(&lines, "went")[0];
    assert_eq!(went["in_flight"].as_array().unwrap().len(), 1);
    assert_eq!(went["in_flight"][0]["or_another_s"], true);
    assert_eq!(verdict(&lines, Check::Leaving)["holds"], "not judged");
}

#[test]
fn an_item_out_by_what_began_only_after_the_leave_was_in_flight() {
    let mut m = made_with_a_leave();
    let (_, leave) = left(&m);
    let (lines, _) = m.reported(&alone()).unwrap();
    let lost = of(&lines, "went")[0]["in_flight"].clone();
    // What the members that stayed had been given before the leave they began after it, the later
    // item first. The one it held is lower, and was run only then: so it was out when they were
    // given theirs, and neither had it.
    let under = under_way(&m, leave);
    assert!(under.keys().all(|&i| json!(i) != lost[0]["item"]) && under.len() == 2);
    for ((_, (step, _)), seconds) in under.into_iter().zip([1e-3, 1e-2]) {
        m.at(step)["seconds"] = json!(seconds);
    }
    let lines = m.breaks(&[]);
    assert_eq!(of(&lines, "went")[0]["in_flight"], lost);
    assert_eq!(verdict(&lines, Check::Leaving)["holds"], true);
}

#[test]
fn each_leave_is_told_of_the_item_it_lost() {
    let mut m = Made::run(Plan {
        killed: Some(20.3),
        back: Some(26.0),
        again: Some(30.3),
    });
    let mut both: Vec<[Vec<(u64, bool)>; 2]> = Vec::new();
    // The second time, a later item that shows the second loss is the first of a new copy's, on
    // the member that did not run the lost one again.
    for new in [false, true] {
        if new {
            let leave = m.of("leave", |_| true)[1].0;
            let lost = both[0][1][0].0;
            let by =
                |m: &Made, i: usize| m.entries[i]["change"]["step"]["device"]["member"].clone();
            let again = by(&m, m.step_of(lost));
            let mut under = under_way(&m, leave).into_iter();
            let (_, (step, _)) = under
                .find(|&(item, (step, _))| item > lost && by(&m, step) != again)
                .unwrap();
            m.at(step)["copy"] = json!(1);
            let by = by(&m, step);
            let copies = ONE_EACH.map(|(member, n)| (member, n + u32::from(by == member)));
            let join = m.of("join", |_| true).last().unwrap().0;
            let at = m.entries[join]["at"].as_f64().unwrap();
            m.insert(join + 1, vec![placing(entry(at, json!("tick")), copies)]);
        }
        let lines = m.breaks(&[]);
        let went = of(&lines, "went");
        let how: Vec<&Value> = went.iter().map(|w| &w["how"]).collect();
        assert_eq!(how, ["left", "joined again", "left"]);
        let items = |w: &Value| -> Vec<(u64, bool)> {
            let in_flight = w["in_flight"].as_array().unwrap().iter();
            in_flight
                .map(|i| (i["item"].as_u64().unwrap(), i["or_another_s"] == true))
                .collect()
        };
        assert!(items(went[1]).is_empty());
        let lost = [items(went[0]), items(went[2])];
        assert!(lost.iter().all(|l| l.len() == 1 && !l[0].1), "{lost:?}");
        assert!(lost[0][0].0 < lost[1][0].0, "{lost:?}");
        both.push(lost);
    }
    assert_eq!(both[0], both[1]);
}

#[test]
fn what_was_out_before_a_member_s_coming_back_is_not_its() {
    let mut m = made_with_a_leave();
    let (join, _) = *m.of("join", |_| true).last().unwrap();
    // Given to a member that stayed before the other joined; begun after that one, back for a
    // moment, had left again.
    let (_, (step, _)) = under_way(&m, join).pop_first().unwrap();
    m.at(step)["seconds"] = json!(1e-3);
    let at = |i: usize| m.entries[i]["at"].as_f64().unwrap();
    let (now, next) = (at(join), (join..).find(|&i| at(i) > at(join)).unwrap());
    let leave = json!({ "leave": { "device": { "member": "server", "index": 0 } } });
    let back = m.entries[join]["change"].clone();
    let back = placing(entry(now + 2e-4, back), ONE_EACH);
    m.insert(next, vec![entry(now + 1e-4, leave), back]);
    let lines = m.breaks(&[]);
    let went = of(&lines, "went");
    assert_eq!(went.len(), 4);
    assert_eq!(
        (&went[2]["how"], &went[2]["in_flight"]),
        (&json!("left"), &json!([]))
    );
}

#[test]
fn a_member_that_joins_again_held_nothing_until_then() {
    let mut m = made_with_a_leave();
    let (join, _) = *m.of("join", |_| true).last().unwrap();
    // Given to a member that stayed before the other joined, and begun after it.
    let (_, (step, _)) = under_way(&m, join).pop_first().unwrap();
    m.at(step)["seconds"] = json!(1e-3);
    let lines = m.breaks(&[]);
    let went = of(&lines, "went")[1];
    assert_eq!(
        (&went["how"], &went["in_flight"]),
        (&json!("joined again"), &json!([]))
    );
}

#[test]
fn an_item_begun_late_by_the_copy_that_held_it_was_not_in_flight() {
    let mut m = made_with_a_leave();
    let (_, leave) = left(&m);
    let under = under_way(&m, leave);
    let (step, later) = (under.first_key_value(), under.last_key_value());
    let (step, later) = (step.unwrap().1.0, later.unwrap().1.0);
    let at = |i: usize| m.entries[i]["at"].as_f64().unwrap();
    let began = at(later)
        - m.entries[later]["change"]["step"]["seconds"]
            .as_f64()
            .unwrap();
    // Its member stayed, and began it after the one given out next, but before the leave.
    let seconds = at(step) - (began + at(leave)) / 2.0;
    m.at(step)["seconds"] = json!(seconds);
    let lines = m.breaks(&[]);
    let went = of(&lines, "went")[0];
    assert_eq!(went["in_flight"].as_array().unwrap().len(), 1);
    assert_eq!(went["in_flight"][0]["or_another_s"], false);
}

#[test]
fn an_item_that_ran_again_on_the_member_that_came_back_was_in_flight() {
    // Back as soon as it is seen gone: the item it held is given to it again.
    let m = Made::run(Plan {
        killed: Some(20.3),
        back: Some(21.31),
        again: None,
    });
    let (_, leave) = left(&m);
    let its = |b: &Value| b["part"] == "rollout" && b["device"]["member"] == "server";
    let steps = m.of("step", its);
    let (again, step) = *steps.iter().find(|s| s.0 > leave).unwrap();
    let lines = m.breaks(&[]);
    let went = of(&lines, "went");
    let lost = json!([{
        "item": step["item"], "counted_of_line": again + 2, "or_another_s": false
    }]);
    assert_eq!(went[0]["in_flight"], lost);
    assert_eq!(
        (&went[1]["how"], &went[1]["in_flight"]),
        (&json!("joined again"), &json!([]))
    );
}

#[test]
fn an_item_placed_again_before_the_leave_is_written_was_in_flight() {
    let mut m = made_with_a_leave();
    let (_, leave) = left(&m);
    let (lines, _) = m.reported(&alone()).unwrap();
    let item = &of(&lines, "went")[0]["in_flight"][0]["item"];
    // The pool placed the job again on its timer, and the item began again before the line; on a
    // copy that was there, or on one the pool then added.
    let again = m.step_of(item.as_u64().unwrap());
    let end = m.entries[again]["at"].as_f64().unwrap();
    let line = m.entries[leave]["change"].clone();
    m.entries[leave]["change"] = json!("tick");
    m.insert(again, vec![entry(end, line)]);
    let by = m.entries[again + 1]["change"]["step"]["device"]["member"].clone();
    for copy in [0, 1] {
        m.at(again + 1)["copy"] = json!(copy);
        let copies = ONE_EACH.map(|(member, n)| (member, n + copy * u32::from(by == member)));
        m.entries[leave] = placing(m.entries[leave].clone(), copies);
        let lines = m.breaks(&[]);
        assert_eq!(verdict(&lines, Check::Leaving)["holds"], true);
        let went = of(&lines, "went")[0];
        assert_eq!(went["line"], again + 2);
        let lost = json!([{ "item": item, "counted_of_line": again + 3, "or_another_s": false }]);
        assert_eq!(went["in_flight"], lost);
    }
}

#[test]
fn an_item_out_before_a_member_s_last_step_ended_is_not_that_member_s() {
    let mut m = made_with_a_leave();
    let (_, leave) = left(&m);
    // The laptop's line of leaving comes first; it had told a step since the server's last item
    // was given out.
    let line = json!({ "leave": { "device": { "member": "laptop", "index": 0 } } });
    let at = m.entries[leave]["at"].as_f64().unwrap();
    m.insert(leave, vec![entry(at, line)]);
    let (lines, _) = m.reported(&alone()).unwrap();
    let went = of(&lines, "went");
    assert_eq!(
        (&went[0]["member"], &went[0]["in_flight"]),
        (&json!("laptop"), &json!([]))
    );
    assert_eq!(went[1]["member"], "server");
    assert_eq!(went[1]["in_flight"].as_array().unwrap().len(), 1);
}

#[test]
fn an_item_thrown_away_as_too_old_and_then_lost_was_in_flight() {
    let mut m = made_with_a_leave();
    let (lines, _) = m.reported(&alone()).unwrap();
    let item = of(&lines, "went")[0]["in_flight"][0]["item"]
        .as_u64()
        .unwrap();
    let (last, leave) = left(&m);
    // The laptop had run it before the server was given it, under a version too old.
    let current = m
        .of("weights", |_| true)
        .iter()
        .filter(|w| w.0 < last)
        .count();
    let mut old = m.entries[last].clone();
    old["change"]["step"]["item"] = json!(item);
    old["change"]["step"]["seed"] = json!(mag_by::item_seed(SEED, item));
    old["change"]["step"]["version"] = json!(current - 3);
    old["change"]["step"]["device"]["member"] = json!("laptop");
    let thrown = json!({ "stale": {
        "job": "loop", "part": "rollout", "item": item, "version": current - 3, "current": current
    }});
    let thrown = entry(m.entries[last]["at"].as_f64().unwrap(), thrown);
    m.insert(last, vec![old, thrown]);
    let lines = m.breaks(&[]);
    assert_eq!(verdict(&lines, Check::Leaving)["holds"], true);
    let went = of(&lines, "went")[0];
    assert_eq!(
        (&went["line"], &went["in_flight"][0]["item"]),
        (&json!(leave + 2 + 2), &json!(item))
    );
}

#[test]
fn a_leave_that_loses_nothing_does_not_try_the_condition() {
    let mut m = made();
    let done = m.done();
    let at = m.entries[done]["at"].as_f64().unwrap();
    let leave = json!({ "leave": { "device": { "member": "server", "index": 0 } } });
    m.insert(done, vec![entry(at, leave)]);
    let lines = m.breaks(&[]);
    let verdict = verdict(&lines, Check::Leaving);
    assert_eq!(verdict["holds"], "not judged");
    let why = verdict["why"].as_str().unwrap();
    let said = format!(
        "as far as the ledger shows: nothing was surely in flight at server's leaving at line {}",
        done + 2
    );
    assert!(why.contains(&said), "{why}");
}

#[test]
fn a_leave_with_a_result_on_its_way_alone_tries_the_condition() {
    let mut m = made();
    let its = |b: &Value| b["part"] == "rollout" && b["device"]["member"] == "server";
    let last = m.of("step", its).last().unwrap().0;
    let item = m.entries[last]["change"]["step"]["item"].as_u64().unwrap();
    let at = m.entries[last]["at"].as_f64().unwrap();
    // The server left just after its last step, whose item the laptop ran again.
    let leave = json!({ "leave": { "device": { "member": "server", "index": 0 } } });
    let mut again = m.entries[last].clone();
    again["at"] = json!(at + 2e-3);
    again["change"]["step"]["seconds"] = json!(5e-4);
    again["change"]["step"]["device"]["member"] = json!("laptop");
    m.insert(last + 1, vec![entry(at + 1e-3, leave), again]);
    m.at(last + 2)["arrangement"] = json!(last + 1);
    let counted = m.count_of("rollout", item);
    m.at(counted)["member"] = json!("laptop");
    let lines = m.breaks(&[]);
    let went = of(&lines, "went")[0];
    assert_eq!(went["in_flight"], json!([]));
    assert_eq!(went["result_on_its_way"][0]["item"], item);
    assert_eq!(verdict(&lines, Check::Leaving)["holds"], true);
}

#[test]
fn a_member_back_within_its_grace_has_not_left() {
    let mut m = Made::run(Plan {
        killed: Some(20.3),
        back: Some(20.8),
        again: None,
    });
    let lines = m.breaks(&[]);
    let verdict = verdict(&lines, Check::Leaving);
    assert_eq!(verdict["holds"], "not judged");
    assert!(
        verdict["why"]
            .as_str()
            .unwrap()
            .contains("no member left for good")
    );
    let went = of(&lines, "went")[0];
    assert_eq!(went["how"], "came back");
    // Its program was the one that had it, though the same copy ran it again.
    let in_flight = went["in_flight"].as_array().unwrap();
    assert_eq!(in_flight.len(), 1);
    assert_eq!(in_flight[0]["or_another_s"], false);
    // Given what it had again, it is given it twice in the one membership.
    let back = m.of("differs", |_| true)[0].0;
    let its = m.of("weights_given", |b| b["member"] == "server");
    let had = its.iter().rfind(|g| g.0 < back).unwrap().0;
    let line = m.entries[had].clone();
    m.insert(back + 1, vec![line]);
    let why = format!("having come back at line {}", back + 2);
    m.breaks(&[(Check::Given, back + 1, &why)]);
    // The server had ended the item, its result on its way: it is lost by the coming back, though
    // the pool placed the job again before a step was told under it.
    let mut m = Made::run(Plan {
        killed: Some(20.3),
        back: Some(20.8),
        again: None,
    });
    let item = &in_flight[0]["item"];
    let steps = m.of("step", |b| b["device"]["member"] == "server");
    let last = steps.iter().rfind(|s| s.0 < back).unwrap().0;
    let mut told = m.entries[last].clone();
    told["change"]["step"]["item"] = item.clone();
    told["change"]["step"]["seed"] = json!(mag_by::item_seed(SEED, item.as_u64().unwrap()));
    m.insert(last + 1, vec![told]);
    let (back, tick) = (back + 1, back + 2);
    let at = m.entries[back]["at"].as_f64().unwrap();
    m.insert(tick, vec![entry(at, json!("tick"))]);
    let under = m.of("step", |b| b["arrangement"] == back);
    for step in under.iter().map(|s| s.0).collect::<Vec<usize>>() {
        m.at(step)["arrangement"] = json!(tick);
    }
    let lines = m.breaks(&[]);
    let went = of(&lines, "went")[0];
    assert_eq!(went["line"], back + 2);
    assert_eq!(went["in_flight"], json!([]));
    assert_eq!(went["result_on_its_way"][0]["item"], *item);
}

/// Puts `lines` in at the time `at`, the last of them a change of the job's arrangement: what ends
/// after it ends under it. Its index.
fn changes_at(m: &mut Made, at: f64, lines: Vec<Value>) -> usize {
    let next = |e: &Value| e["at"].as_f64().unwrap() >= at;
    let first = m.entries.iter().position(next).unwrap();
    let change = first + lines.len() - 1;
    m.insert(first, lines);
    for step in m
        .of("step", |_| true)
        .iter()
        .map(|s| s.0)
        .collect::<Vec<_>>()
    {
        if step > change {
            m.at(step)["arrangement"] = json!(change);
        }
    }
    change
}

/// The step of index `like` as `member` told it of `item` at `at`, having begun at `began`.
fn step_like(m: &Made, like: usize, member: &str, item: u64, (began, at): (f64, f64)) -> Value {
    let mut told = m.entries[like].clone();
    told["at"] = json!(at);
    let step = &mut told["change"]["step"];
    step["device"]["member"] = json!(member);
    step["item"] = json!(item);
    step["seed"] = json!(mag_by::item_seed(SEED, item));
    step["seconds"] = json!(at - began);
    told
}

fn ran(m: &Made, step: usize) -> (f64, f64) {
    let at = m.entries[step]["at"].as_f64().unwrap();
    let seconds = m.entries[step]["change"]["step"]["seconds"].as_f64();
    (at - seconds.unwrap(), at)
}

/// What became of each run of `item`, by the report's `again`.
fn became(lines: &[Value], item: u64) -> Vec<String> {
    let again = of(lines, "again").into_iter().find(|a| a["item"] == item);
    (again.unwrap()["steps"].as_array().unwrap().iter())
        .map(|s| s["became"].as_str().unwrap().to_string())
        .collect()
}

const BESIDE: &str = "another run of the item was counted";

/// Near the end an idle copy takes over what another holds, and its result is counted. A member
/// left meanwhile: the other's run was not lost by that, whether the copy took the item over before
/// the leave, and ended it after, or only after it, with no item free by then. With items free
/// after the leave, or where its own member runs it again, one of a member that stayed was given
/// again for it alone.
#[test]
fn an_item_taken_over_across_a_leave_is_not_lost_by_it() {
    let free = |m: &Made| {
        // One the workstation ran long before the job's end.
        let its = m.of("step", |b| {
            b["device"]["member"] == "workstation" && b["part"] == "rollout"
        });
        its.iter().find(|s| ran(m, s.0).0 > 40.0).unwrap().0
    };
    let last = |m: &Made| m.step_of(ITEMS - 1);
    type Which = fn(&Made) -> usize;
    // When the member left, in seconds after the second run began; whether that is of the member
    // that ran it first; and whether the first was lost.
    let ways: [(Which, f64, bool, bool); 5] = [
        (last, 0.1, false, false),
        (last, -0.1, false, false),
        (last, -0.1, true, true),
        (free, -0.1, false, true),
        (free, 0.1, false, false),
    ];
    for (which, after, own, lost) in ways {
        let mut m = made();
        let step = which(&m);
        let item = m.entries[step]["change"]["step"]["item"].as_u64().unwrap();
        let by = m.entries[step]["change"]["step"]["device"]["member"].clone();
        let stayed = match (by == "laptop") == own {
            true => "laptop",
            false => "workstation",
        };
        let (began, _) = ran(&m, step);
        // The other's step ends, its result on its way, and the server leaves.
        let at = began + after;
        let other = step_like(&m, step, stayed, item, (at - 0.5, at - 1e-3));
        let leave = json!({ "leave": { "device": { "member": "server", "index": 0 } } });
        // What the server still had to tell the workstation tells.
        let its = m.of("step", |b| b["device"]["member"] == "server");
        let told: Vec<usize> = (its.iter().map(|s| s.0))
            .filter(|&s| ran(&m, s).1 > at)
            .collect();
        for step in told {
            m.at(step)["device"]["member"] = json!("workstation");
            let item = m.entries[step]["change"]["step"]["item"].as_u64().unwrap();
            let counted = m.count_of("rollout", item);
            m.at(counted)["member"] = json!("workstation");
        }
        let leave = changes_at(&mut m, at, vec![other, entry(at, leave)]);
        let (lines, _) = m.reported(&alone()).unwrap();
        let first = &became(&lines, item)[0];
        let others = &of(&lines, "went")[0]["of_the_others"];
        let holds = &verdict(&lines, Check::Leaving)["holds"];
        match lost {
            true => {
                assert_eq!(
                    *first,
                    format!("dropped at line {}: server left", leave + 2)
                );
                assert_eq!(others[0]["item"], item);
                assert_eq!(holds, false);
            }
            false => {
                assert_eq!(first, BESIDE, "{after}");
                assert_eq!(*others, json!([]));
                assert_ne!(holds, false);
            }
        }
    }
}

/// A ledger of the submission, of a run of each item but the first `left`, and of `after`, each a
/// line or, for a rollout, its member, its item, its beginning and end, whether it ended under
/// the submission's arrangement or the last line's, and its version: what became of each rollout of
/// `after`, by the index there.
fn fates(left: u64, after: &[Line]) -> Vec<Fate> {
    let whole = made();
    let submitted = whole.of("submit", |_| true)[0].0;
    let step = whole.steps("rollout")[0].0;
    let mut m = Made {
        entries: whole.entries[..=submitted].to_vec(),
        ..made()
    };
    for item in left..ITEMS {
        (m.entries).push(step_like(&whole, step, "workstation", item, (-1.0, 0.0)));
        let step = m.entries.last_mut().unwrap();
        step["change"]["step"]["arrangement"] = json!(submitted);
    }
    let first = m.entries.len();
    let mut last = submitted;
    for line in after {
        m.entries.push(match line {
            Line::Is(line) => {
                last = m.entries.len();
                line.clone()
            }
            &Line::Ran(by, item, times, before, version) => {
                let mut told = step_like(&whole, step, by, item, times);
                let under = if before { submitted } else { last };
                told["change"]["step"]["arrangement"] = json!(under);
                told["change"]["step"]["version"] = json!(version);
                told
            }
        });
    }
    let (_dir, text) = m.written();
    let read = mag_by::Ledger::from_lines(&text).unwrap();
    let mut run = Run::of(&read.ledger, None).unwrap();
    run.places = by_hand(&run);
    let of = |by: usize| by - first;
    (run.fates(|_| None)
        .into_iter()
        .skip((ITEMS - left) as usize))
    .map(|f| match f {
        Fate::Dropped(by) => Fate::Dropped(of(by)),
        Fate::Stale(by) => Fate::Stale(of(by)),
        f => f,
    })
    .collect()
}

enum Line {
    Is(Value),
    Ran(&'static str, u64, (f64, f64), bool, u64),
}

/// The laptop ends an item, the pool changes the copies, and the workstation runs the item again.
/// It was given it for that change if more items are left that were given to none before than there
/// are copies that may be in them: else it may have taken it over, with none free. Nor was it for
/// that where it had begun it before the change.
#[test]
fn an_item_is_said_to_have_been_free_where_the_copies_cannot_hold_all_that_are_left() {
    // The item itself is one of those left; three copies.
    for (left, began, lost) in [(5, 2.5, true), (4, 2.5, false), (5, 1.5, false)] {
        let run = fates(
            left,
            &[
                Line::Ran("laptop", 0, (0.0, 1.0), true, 0),
                Line::Is(entry(2.0, json!("tick"))),
                Line::Ran("workstation", 0, (began, 3.5), false, 0),
                Line::Ran("workstation", 1, (3.5, 4.5), false, 0),
            ],
        );
        let first = if lost {
            Fate::Dropped(1)
        } else {
            Fate::Unheard
        };
        assert_eq!(run, [first, Fate::Unheard, Fate::Unheard], "{left} {began}");
    }
}

/// The laptop took over the item the workstation ran, its result came first, and was too old: the
/// workstation is given the item again for that, and not for the change of the copies between.
#[test]
fn a_run_beside_one_too_old_is_not_lost_by_a_change_after() {
    let stale = |at, version| {
        let stale = json!({ "job": "loop", "part": "rollout", "item": 0, "version": version, "current": 3 });
        Line::Is(entry(at, json!({ "stale": stale })))
    };
    let tick = |at| Line::Is(entry(at, json!("tick")));
    let first = || Line::Ran("workstation", 0, (0.0, 1.0), true, 0);
    let again = || Line::Ran("workstation", 0, (2.5, 3.5), false, 0);
    let taken_over = Line::Ran("laptop", 0, (0.3, 0.8), true, 0);
    let run = fates(
        ITEMS,
        &[taken_over, first(), stale(1.5, 0), tick(2.0), again()],
    );
    assert_eq!(run, [Fate::Stale(2), Fate::Unheard, Fate::Unheard]);
    // With none thrown away between, the change it is.
    let run = fates(ITEMS, &[first(), tick(2.0), again()]);
    assert_eq!(run, [Fate::Dropped(1), Fate::Unheard]);
    // Nor is it by a run that the change did bring, whose own result was too old at once.
    let soon = Line::Ran("laptop", 0, (2.1, 2.1005), false, 1);
    let run = fates(
        ITEMS,
        &[first(), tick(2.0), soon, stale(2.1006, 1), again()],
    );
    assert_eq!(run, [Fate::Dropped(1), Fate::Stale(3), Fate::Unheard]);
}

/// A copy taken off in the middle of an item, or whose device is taken back, tells the step after,
/// its result dropped: the one too old is of the run that was given the item for that, though told
/// later.
#[test]
fn a_result_too_old_is_not_that_of_a_copy_that_had_gone() {
    let without = [("workstation", 1), ("laptop", 1)];
    let stale = json!({ "job": "loop", "part": "rollout", "item": 0, "version": 0, "current": 3 });
    let back = json!({ "give_up": {
        "device": { "member": "server", "index": 0 }, "deadline_seconds": 30.0,
        "kind": { "backend": "flex", "memory_bytes": 0 }, "coordinator": "workstation"
    }});
    let off = placing(entry(1.0, json!("tick")), without);
    for gone in [off, entry(1.0, back)] {
        let run = fates(
            ITEMS,
            &[
                Line::Is(gone),
                Line::Ran("server", 0, (0.5, 1.5), true, 0),
                Line::Ran("laptop", 0, (1.1, 2.0), false, 0),
                Line::Is(entry(3.0, json!({ "stale": stale }))),
            ],
        );
        assert_eq!(run, [Fate::Dropped(0), Fate::Stale(3)]);
    }
}

/// `m` as the report reads it, by hand, for `does` to look at.
fn read<T>(m: &Made, does: impl FnOnce(&Run<'_>) -> T) -> T {
    let (_dir, text) = m.written();
    let read = mag_by::Ledger::from_lines(&text).unwrap();
    let mut run = Run::of(&read.ledger, None).unwrap();
    run.places = by_hand(&run);
    does(&run)
}

/// What a member that came back lost was on any of its devices: of one of them that went before, it
/// is another's; and of the member's coming back again, not this one's.
#[test]
fn what_a_member_that_came_back_lost_is_not_a_device_s_that_went_before() {
    let mut m = made();
    let leave = json!({ "leave": { "device": { "member": "server", "index": 1 } } });
    let back = || comes_back(0.0, "server", &["loop"], &[]);
    changes_at(&mut m, 20.5, vec![entry(20.5, leave)]);
    for at in [20.7, 20.9] {
        let mut back = back();
        back["at"] = json!(at);
        changes_at(&mut m, at, vec![entry(at, json!("tick")), back]);
    }
    read(&m, |run| {
        let lost = |w: usize, to| run.lost_by_another(&run.went[w], 20.6, to);
        assert_eq!([lost(0, 20.65), lost(0, 20.8)], [false, true]);
        assert_eq!([lost(1, 20.8), lost(1, 21.0)], [false, true]);
        // Given again at the very time it was lost.
        assert!(lost(1, 20.9));
        assert!(run.lost_by_another(&run.went[1], 20.9, 21.0));
    });
}

/// A member that comes back with less room is placed otherwise by its own join, on the line before
/// the one that says it came back: what its copies held, as many as it had, went with that.
#[test]
fn a_member_that_comes_back_otherwise_lost_what_its_copies_before_held() {
    let mut m = made();
    let submitted = m.of("submit", |_| true)[0].0;
    let two = [("workstation", 1), ("server", 2), ("laptop", 1)];
    m.entries[submitted] = placing(m.entries[submitted].clone(), two);
    let join = json!({ "join": { "member": member("server"), "offer": offer("server") } });
    let lines = vec![
        placing(entry(20.5, join), ONE_EACH),
        comes_back(20.5, "server", &["loop"], &[]),
    ];
    let last = |m: &Made| {
        let its = m.of("step", |b| b["device"]["member"] == "server");
        its.iter().rfind(|s| ran(m, s.0).1 < 20.5).unwrap().0
    };
    let step = last(&m);
    let back = changes_at(&mut m, 20.5, lines);
    // The arrangement is the join's: the line that says it came back changes none after it.
    for step in m
        .of("step", |_| true)
        .iter()
        .map(|s| s.0)
        .collect::<Vec<_>>()
    {
        if step > back {
            m.at(step)["arrangement"] = json!(back - 1);
        }
    }
    read(&m, |run| {
        let w = &run.went[0];
        assert_eq!((w.since, w.index), (back - 1, back));
        let costs = super::leaves::costs(run, &run.fates(|_| None));
        assert_eq!(costs[0].held.as_ref().unwrap().copies, 2);
        // Its copies' steps went with its coming back, the second's too, which is gone since.
        let mut r = run.rolls.iter().find(|r| r.index == step).unwrap();
        assert_eq!(run.gone(r, usize::MAX), Some(back));
        let second = super::run::Roll {
            device: r.device.clone(),
            copy: 1,
            ..*r
        };
        r = &second;
        assert_eq!(run.gone(r, usize::MAX), Some(back));
    });
}

/// What a member that stayed lost by a line of another's coming back is lost by that, though the
/// line is the join's before the one that says it; unless the pool took its copy off there as late.
#[test]
fn what_the_join_of_a_coming_back_drops_of_another_is_lost_by_it() {
    let join = json!({ "join": { "member": member("server"), "offer": offer("server") } });
    let without = [("workstation", 1), ("server", 1)];
    for late in [false, true] {
        let mut m = made();
        let mut joined = placing(entry(20.5, join.clone()), without);
        if late {
            let laptop = json!({ "member": "laptop", "index": 0 });
            joined["record"]["candidates"][0]["left_out"] = json!([["the laptop's copy", { "late": {
                "part": "rollout", "device": laptop, "seconds": 9.0, "bound": 1.0
            }}]]);
        }
        let back = comes_back(20.5, "server", &["loop"], &[]);
        let back = changes_at(&mut m, 20.5, vec![joined, back]);
        read(&m, |run| {
            let its = |r: &super::run::Roll| r.device.member == "laptop" && r.at < 20.5;
            let fate = |r| match its(r) {
                true => Fate::Dropped(back - 1),
                false => Fate::Beside,
            };
            let fates: Vec<Fate> = run.rolls.iter().map(fate).collect();
            let lost = run.rolls.iter().filter(|r| its(r)).count();
            assert!(lost > 0);
            let costs = super::leaves::costs(run, &fates);
            let others = if late { 0 } else { lost };
            assert_eq!(costs[0].others.len(), others, "{late}");
        });
    }
}

/// What a member that stayed lost by a device's leaving is that leaving's, and not again that of
/// the coming back it is a line of.
#[test]
fn what_a_leaving_dropped_of_another_is_not_lost_twice() {
    let mut m = made();
    let leave = json!({ "leave": { "device": { "member": "server", "index": 1 } } });
    let back = comes_back(20.5, "server", &["loop"], &[]);
    let back = changes_at(&mut m, 20.5, vec![entry(20.5, leave), back]);
    read(&m, |run| {
        let mut fates = vec![Fate::Beside; run.rolls.len()];
        let its = |r: &super::run::Roll| r.device.member == "laptop" && r.at < 20.5;
        fates[run.rolls.iter().position(its).unwrap()] = Fate::Dropped(back - 1);
        let costs = super::leaves::costs(run, &fates);
        let others: Vec<usize> = costs.iter().map(|c| c.others.len()).collect();
        assert_eq!(others, [1, 0]);
    });
}

/// One that comes back without two devices it had: what ran on each went with that device's own
/// leaving, and its coming back counts the copies of the one it kept alone, and loses no other's.
#[test]
fn a_member_that_comes_back_without_a_device_lost_what_it_kept_alone() {
    let mut m = made();
    let leave = |index: u32| {
        let device = json!({ "member": "server", "index": index });
        entry(20.5, json!({ "leave": { "device": device } }))
    };
    let back = comes_back(20.5, "server", &["loop"], &[]);
    let back = changes_at(&mut m, 20.5, vec![leave(1), leave(2), back]);
    let (_dir, text) = m.written();
    let read = mag_by::Ledger::from_lines(&text).unwrap();
    let mut run = Run::of(&read.ledger, None).unwrap();
    run.places = Places::default();
    let on = |index| mag_by::DeviceId {
        member: "server".into(),
        index,
    };
    for (index, at, copies) in [
        (run.submitted, 0.0, vec![(on(0), 1), (on(1), 2), (on(2), 3)]),
        (back - 2, 20.5, vec![(on(0), 1), (on(2), 3)]),
        (back - 1, 20.5, vec![(on(0), 1)]),
    ] {
        let copies = copies.into_iter().collect();
        run.places.change(Placed { index, at, copies });
    }
    let costs = super::leaves::costs(&run, &run.fates(|_| None));
    let copies = costs.iter().map(|c| c.held.as_ref().unwrap().copies);
    assert_eq!(copies.collect::<Vec<_>>(), [2, 3, 1]);
    // To the one it kept, what the two that left held is another's.
    assert!(run.lost_by_another(&run.went[2], 20.4, 20.6));
    let its = run.rolls.iter().find(|r| r.device == on(0) && r.at < 20.5);
    let gone = [0, 1, 2].map(|index| {
        let its = super::run::Roll {
            device: on(index),
            ..*its.unwrap()
        };
        run.gone(&its, usize::MAX)
    });
    assert_eq!(gone, [Some(back), Some(back - 2), Some(back - 1)]);
}

/// One that comes back without the only device it ran copies on: what was in flight there is surely
/// that device's, since the coming back kept no copy that may have held it.
#[test]
fn a_coming_back_with_no_copy_holds_nothing_a_leaving_lost() {
    for (left, lost) in [(0, false), (1, true)] {
        let mut m = made();
        let leave = json!({ "leave": { "device": { "member": "server", "index": left } } });
        let back = comes_back(20.5, "server", &["loop"], &[]);
        changes_at(&mut m, 20.5, vec![entry(20.5, leave), back]);
        read(&m, |run| {
            assert_eq!(run.went.len(), 2);
            let another = run.lost_by_another(&run.went[0], 20.4, 20.6);
            assert_eq!(another, lost, "{left}");
        });
    }
}

/// A member adds a device, and comes back some time after with no line of another between: that
/// joining is not of its coming back, which the arrangement placed on it as it came back says.
#[test]
fn a_joining_before_is_not_of_the_coming_back_after_it() {
    let mut second = offer("server");
    second["device"]["index"] = json!(1);
    let join = json!({ "join": { "member": member("server"), "offer": second } });
    for (own, since) in [(false, 1), (true, 0)] {
        let mut m = made();
        let at = m
            .entries
            .iter()
            .position(|e| e["at"].as_f64() >= Some(20.5));
        let joined = at.unwrap();
        let mut back = comes_back(20.5, "server", &["loop"], &[]);
        let before = if own { joined - 1 } else { joined };
        back["change"]["differs"]["placed"][0]["arrangement"] = json!(before);
        changes_at(&mut m, 20.5, vec![entry(20.5, join.clone()), back]);
        read(&m, |run| {
            let w = &run.went[0];
            assert_eq!((w.since, w.index), (joined + since, joined + 1), "{own}");
        });
    }
}

/// A copy of its own that is taken off some time after a member came back held an item too, and
/// what is lost with it is not lost by the coming back.
#[test]
fn a_copy_taken_off_later_is_another_s_loss() {
    let mut m = made();
    let without = [("workstation", 1), ("laptop", 1)];
    let back = comes_back(20.5, "server", &["loop"], &[]);
    changes_at(&mut m, 20.5, vec![back]);
    let off = placing(entry(20.9, json!("tick")), without);
    // Its copy tells no step after.
    let its = m.of("step", |b| b["device"]["member"] == "server");
    let told: Vec<usize> = its
        .iter()
        .map(|s| s.0)
        .filter(|&s| ran(&m, s).1 > 20.9)
        .collect();
    m.remove(&told);
    changes_at(&mut m, 20.9, vec![off]);
    read(&m, |run| {
        let lost = |to| run.lost_by_another(&run.went[0], 20.4, to);
        assert_eq!([lost(20.8), lost(21.0)], [false, true]);
    });
}

/// The server had run the item first, under the same version, and its result was lost as it came
/// back: the one too old is of the laptop's run after.
#[test]
fn a_result_too_old_is_not_that_of_a_run_lost_before() {
    let mut m = made();
    let (_, item, slow) = m.stale();
    let (began, _) = ran(&m, slow);
    let lost = step_like(&m, slow, "server", item, (began - 0.5, began - 2e-3));
    let at = began - 1e-3;
    let back = changes_at(
        &mut m,
        at,
        vec![lost, comes_back(at, "server", &["loop"], &[])],
    );
    let (lines, _) = m.reported(&alone()).unwrap();
    let became = became(&lines, item);
    assert_eq!(
        became[0],
        format!("dropped at line {}: server came back", back + 2)
    );
    assert!(became[1].starts_with("too old at line"), "{became:?}");
    let stale = |device: &str| -> u64 {
        let of = of(&lines, "stale")
            .into_iter()
            .find(|s| s["device"] == device);
        of.unwrap()["stale"].as_u64().unwrap()
    };
    assert_eq!((stale("server/0"), stale("laptop/0")), (0, 1));
    let went = of(&lines, "went")[0];
    assert_eq!(went["result_on_its_way"][0]["item"], item);
}

/// A member may have more devices than one. One that goes takes what ran there, and what another of
/// the member's holds, or loses, is not its own.
#[test]
fn a_device_that_goes_is_not_its_member_s_others() {
    let mut m = made();
    let mut second = offer("server");
    second["device"]["index"] = json!(1);
    let join = json!({ "join": { "member": member("server"), "offer": second } });
    m.insert(0, vec![entry(0.0, join)]);
    let leave = json!({ "leave": { "device": { "member": "server", "index": 1 } } });
    let mut lost = m.clone();
    let gone = changes_at(&mut m, 20.5, vec![entry(20.5, leave.clone())]);
    let lines = m.breaks(&[]);
    let went = of(&lines, "went")[0];
    assert_eq!(
        (&went["line"], &went["device"]),
        (&json!(gone + 2), &json!("server/1"))
    );
    assert_eq!(
        (&went["ran_at_a_time"], &went["in_flight"]),
        (&json!(0), &json!([]))
    );
    assert_eq!(verdict(&lines, Check::Leaving)["holds"], "not judged");
    // The first device's rollout, run again after it by the same copy.
    let its = lost.of("step", |b| b["device"]["member"] == "server");
    let step = its.iter().find(|s| ran(&lost, s.0).0 > 21.0).unwrap().0;
    let item = lost.entries[step]["change"]["step"]["item"]
        .as_u64()
        .unwrap();
    let mut before = step_like(&lost, step, "server", item, (20.0, 20.4));
    let given = lost.of("weights_given", |b| b["member"] == "server");
    let given = given
        .iter()
        .rfind(|g| lost.entries[g.0]["at"].as_f64().unwrap() < 20.4);
    before["change"]["step"]["version"] = given.unwrap().1["version"].clone();
    let gone = changes_at(&mut lost, 20.5, vec![before, entry(20.5, leave)]);
    lost.breaks(&[(Check::Leaving, gone, "of a member that stayed")]);
}

/// One that ran on, and missed a word alone, or that differs in another job, lost nothing of this
/// one: it did not come back to it. One the pool had placed otherwise by its own join, as its line
/// came, begins no runner again by the record, and lost what it held all the same.
#[test]
fn a_member_that_differs_and_runs_on_has_not_come_back() {
    let cases: [(&[&str], &[&str], usize); 4] = [
        (&["loop"], &["loop"], 0),
        (&["another"], &[], 0),
        (&[], &["loop"], 0),
        (&["loop"], &[], 1),
    ];
    for (placed, said, went) in cases {
        let mut m = made();
        let line = comes_back(20.5, "server", placed, said);
        changes_at(&mut m, 20.5, vec![line]);
        let (lines, _) = m.reported(&alone()).unwrap();
        assert_eq!(of(&lines, "went").len(), went, "{placed:?} {said:?}");
    }
}

/// An item that one of two may have held is still to be told of the second, that went after: the
/// first, a member that told no step, left just before the server did.
#[test]
fn what_one_that_went_may_have_held_may_be_the_next_one_s() {
    let mut m = made_with_a_leave();
    let submitted = m.of("submit", |_| true)[0].0;
    let [w, s, l] = ONE_EACH;
    let four = [w, s, l, ("phone", 1)];
    m.entries[submitted] = placing(m.entries[submitted].clone(), four);
    let (_, leave) = left(&m);
    let at = m.entries[leave]["at"].as_f64().unwrap() - 1e-3;
    let phone = json!({ "leave": { "device": { "member": "phone", "index": 0 } } });
    m.insert(leave, vec![entry(at, phone)]);
    let lines = m.breaks(&[]);
    let went = of(&lines, "went");
    let held =
        |member: &str| went.iter().find(|w| w["member"] == member).unwrap()["in_flight"].clone();
    assert_eq!(held("phone").as_array().unwrap().len(), 1);
    assert_eq!(held("phone"), held("server"));
    assert_eq!(held("server")[0]["or_another_s"], true);
    assert_eq!(verdict(&lines, Check::Leaving)["holds"], "not judged");
}

// The run whole.

#[test]
fn a_run_with_steps_missing_is_told() {
    let mut m = made();
    let from = m.steps("learn")[20].0;
    let done = m.done();
    let gone: Vec<usize> = (from..done).collect();
    // What the twenty steps took is all there is of the run.
    m.remove(&gone);
    let counted = |m: &Made, i: u64| {
        let of = m.of("result", |b| b["part"] == "learn" && b["item"] == i);
        !of.is_empty()
    };
    let not: Vec<u64> = (0..ITEMS).filter(|&i| !counted(&m, i)).collect();
    let extra = |b: &Value| not.iter().any(|&i| b["item"] == i) && b["part"] == "rollout";
    let steps = m.of("step", extra);
    let results = m.of("result", extra);
    let gone: Vec<usize> = steps.iter().chain(&results).map(|e| e.0).collect();
    m.remove(&gone);
    let lines = m.breaks(&[(Check::Whole, m.done(), "16 of the 36 learner's steps")]);
    assert_eq!(verdict(&lines, Check::Leaving)["holds"], "not judged");
}

/// The learner's step took them, and the ledger ends before its results: no gap of theirs was seen.
#[test]
fn a_run_that_ended_before_the_learner_s_results_judges_no_gap() {
    let mut m = made();
    let last = m.steps("learn").last().unwrap().0;
    let learned = m.of("result", |b| b["part"] == "learn");
    let mut gone: Vec<usize> = learned.iter().map(|r| r.0).filter(|&r| r > last).collect();
    assert_eq!(gone.len(), K);
    gone.push(m.done());
    m.remove(&gone);
    let (lines, _) = m.reported(&alone()).unwrap();
    let gaps = verdict(&lines, Check::Gaps);
    assert_eq!(gaps["holds"], "not judged");
    let why = "the learner's results of 4 rollouts it took are not in the ledger";
    assert_eq!(gaps["why"], why);
}

/// The coordinator's clock was set back between the joins and the submission: no device was in the
/// pool by it as the rollouts ran, and what they would have made alone is not known.
#[test]
fn a_run_in_which_no_device_was_there_by_the_clock_judges_no_throughput() {
    let mut m = made();
    let submitted = m.of("submit", |_| true)[0].0;
    for e in &mut m.entries[submitted..] {
        e["at"] = json!(e["at"].as_f64().unwrap() - 1e6);
    }
    let (lines, _) = m.reported(&alone()).unwrap();
    let throughput = verdict(&lines, Check::Throughput);
    assert_eq!(throughput["holds"], "not judged", "{throughput}");
    assert!(
        throughput["why"]
            .as_str()
            .unwrap()
            .contains("no device was in the pool")
    );
}

/// A device's share of a bound that leaves it no time is said as it is, and not as not known.
#[test]
fn a_share_of_no_time_is_said_in_the_table() {
    let rule = |share: Value| json!({ "share_of_its_bound": share, "most": share });
    let line = |rule: Value| {
        super::table(&[json!({ "stale": {
            "device": "server/0", "steps": 9, "stale": 1, "device_rule": rule
        }})])
    };
    assert!(
        line(rule(json!("inf"))).contains("at inf of the device rule's bound, inf at the most")
    );
    assert!(line(rule(json!(0.5))).contains("at 50.0% of"));
    assert!(line(Value::Null).contains("at not known of"));
}

#[test]
fn a_run_that_ended_before_a_step_judges_no_gap_and_no_throughput() {
    let mut m = made();
    let first = m.first_count("rollout", &(0..ITEMS).collect::<Vec<_>>());
    let gone: Vec<usize> = (first..m.entries.len()).collect();
    m.remove(&gone);
    let lines = m.breaks(&[(Check::Whole, first - 1, "the ledger ends here")]);
    for check in [Check::Gaps, Check::Throughput] {
        let verdict = verdict(&lines, check);
        assert_eq!(verdict["why"], "no rollout was taken", "{check:?}");
    }
}

#[test]
fn a_step_out_of_turn_is_told() {
    let mut m = made();
    let steps: Vec<usize> = m.steps("learn").iter().map(|s| s.0).collect();
    let took = m.at(steps[6])["took"].as_array().unwrap().clone();
    let first = (took.iter().map(|i| m.step_of(i.as_u64().unwrap())))
        .min()
        .unwrap();
    // Of them, those whose gaps come from the step's own forward are under the version it says.
    let own: Vec<u64> = (took.iter().map(|i| i.as_u64().unwrap()))
        .filter(|&i| m.learned_row(i)[UNDER] == 0.0)
        .collect();
    let gaps = m.first_count("rollout", &own);
    // The fifth step a second time, in the sixth's place, whose rows say the sixth.
    m.at(steps[6])["item"] = json!(5);
    let lines = m.breaks(&[
        (Check::Whole, steps[6], "step 5 comes after step"),
        (
            Check::Versions,
            first,
            "and the learner's step 6, the ledger",
        ),
        (Check::Gaps, gaps, "under version 5, and it ran under 6"),
    ]);
    also(
        &lines,
        Check::Versions,
        steps[6],
        "step 5 began under version 6",
    );
    also(
        &lines,
        Check::Whole,
        m.done(),
        "1 of the 36 learner's steps",
    );
}

#[test]
fn a_step_with_no_items_is_told() {
    let mut m = made();
    let step = m.steps("learn").last().unwrap().0;
    m.at(step).as_object_mut().unwrap().remove("took");
    let lines = m.breaks(&[(Check::Whole, step, "step 35 names 0 items it took, of 4")]);
    also(&lines, Check::Whole, m.done(), "was taken 0 times");
}

#[test]
fn a_version_written_twice_or_not_is_told() {
    let mut m = made();
    let last = m.of("weights", |b| b["version"] == 36)[0].0;
    let line = m.entries[last].clone();
    m.insert(last + 1, vec![line]);
    m.breaks(&[(
        Check::Whole,
        last + 1,
        "version 36 is written a second time",
    )]);
    m.remove(&[last, last + 1]);
    let given: Vec<usize> = (m.of("weights_given", |b| b["version"] == 36).iter())
        .map(|g| g.0)
        .collect();
    m.remove(&given);
    m.breaks(&[(Check::Whole, m.steps("learn")[35].0, "wrote no version 36")]);
}

#[test]
fn a_learner_that_diverged_is_told() {
    let mut m = made();
    for item in 0..ITEMS {
        let row = m.learned_row(item);
        if row[STEP] >= 10.0 && row[20] == 1.0 {
            (row[LOSS], row[STEP_LOSS]) = (f32::NAN, f32::NAN);
        }
    }
    let lines = m.breaks(&[(
        Check::Whole,
        m.steps("learn")[10].0,
        "step 10 has a loss of NaN",
    )]);
    assert_eq!(of(&lines, "learner")[10]["loss"], "NaN");
    // A step's loss alone, and a group's.
    for what in [STEP_LOSS, LOSS] {
        let mut m = made();
        let step = m.steps("learn")[15].0;
        for item in 0..ITEMS {
            let row = m.learned_row(item);
            if row[STEP] == 15.0 {
                row[what] = f32::INFINITY;
            }
        }
        m.breaks(&[(Check::Whole, step, "step 15 has a loss of inf")]);
    }
}

#[test]
fn a_job_that_did_not_end_well_is_told() {
    let failure = json!({ "part": "learn", "member": "workstation", "reason": "it diverged" });
    let ends = [
        (
            json!({ "failed": { "job": "loop", "failure": failure } }),
            "it diverged",
        ),
        (
            json!({ "end": { "job": "loop" } }),
            "ended before it was done",
        ),
        (json!("tick"), "the ledger ends here"),
    ];
    for (change, why) in ends {
        let mut m = made();
        let done = m.done();
        m.entries[done]["change"] = change;
        m.breaks(&[(Check::Whole, done, why)]);
    }
    // Lost with a device, in the record of the change that took it.
    let mut m = made();
    let done = m.done();
    m.entries[done]["change"] = json!("tick");
    m.entries[done]["record"]["lost"] = json!([{ "job": "loop", "failure": failure }]);
    m.breaks(&[(Check::Whole, done, "it failed")]);
    // Or in that of a member's joining.
    let join = json!({ "join": { "member": member("laptop"), "offer": offer("laptop") } });
    m.entries[done]["change"] = join;
    m.breaks(&[(Check::Whole, done, "it failed")]);
}

#[test]
fn only_the_last_submission_is_read() {
    // Submitted again after it was done, and nothing of it run.
    let mut m = made();
    m.entries.push(submit(100.0));
    let last = m.entries.len() - 1;
    let lines = m.breaks(&[(Check::Whole, last, "the ledger ends here")]);
    for check in &super::CHECKS[1..] {
        assert_eq!(verdict(&lines, *check)["holds"], "not judged", "{check:?}");
    }
    assert_eq!(of(&lines, "summary")[0]["submitted_line"], last + 2);
    // A first try withdrawn after some rollouts, then the whole run.
    let mut m = made();
    let submitted = m.of("submit", |_| true)[0].0;
    let mut first: Vec<Value> = m.entries[submitted..submitted + 40].to_vec();
    first.push(entry(0.0, json!({ "end": { "job": "loop" } })));
    m.insert(submitted, first);
    m.breaks(&[]);
}

#[test]
fn an_item_run_beside_the_one_counted_is_said_and_breaks_nothing() {
    let mut m = made();
    let step = m.step_of(ITEMS - 1);
    let mut beside = m.entries[step].clone();
    let is = beside["change"]["step"]["device"]["member"].clone();
    let other = if is == "server" { "laptop" } else { "server" };
    beside["change"]["step"]["device"]["member"] = json!(other);
    m.insert(step, vec![beside]);
    let lines = m.breaks(&[]);
    let again = of(&lines, "again")
        .into_iter()
        .find(|a| a["item"] == ITEMS - 1)
        .unwrap();
    assert_eq!(
        again["steps"][0]["became"],
        "another run of the item was counted"
    );
}

#[test]
fn quantiles_are_by_nearest_rank() {
    let v: Vec<f32> = (1..=100).map(|i| i as f32).collect();
    assert_eq!(super::quantile(&v, 0.5), 50.0);
    assert_eq!(super::quantile(&v, 0.9), 90.0);
    assert_eq!(super::quantile(&v, 0.99), 99.0);
    assert_eq!(super::quantile(&v[..1], 0.99), 1.0);
    assert_eq!(super::quantile(&[], 0.5), 0.0);
}

#[test]
fn the_flags_read() {
    let flags = |f: &[&str]| -> Result<Asked, String> {
        Asked::from_flags(&f.iter().map(|s| s.to_string()).collect::<Vec<_>>())
    };
    let asked = flags(&[
        "--standalone",
        "a/0=388.5",
        "--job",
        "loop",
        "--standalone",
        "b/1=2",
    ]);
    let asked = asked.unwrap();
    assert_eq!(asked.job.as_deref(), Some("loop"));
    assert_eq!(
        asked.standalone,
        [("a/0".into(), 388.5), ("b/1".into(), 2.0)].into()
    );
    for odd in [
        &["--standalone", "a/0"][..],
        &["--standalone", "a/0=fast"],
        &["--standalone", "a/0=0"],
        &["--standalone", "a/0=nan"],
        &["--standalone", "a/0=1", "--standalone", "a/0=2"],
        &["--standalone"],
        &["--all", "a"],
    ] {
        assert!(flags(odd).is_err(), "{odd:?}");
    }
}
