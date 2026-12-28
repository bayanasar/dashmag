//! The report against ledgers a pool wrote: [`Driven`] runs the loop on one in virtual time, so its
//! copies come and go as the pool decides, and the ledger is the pool's own. It knows what each
//! copy held as its member left, which the ledger does not say, and the report is held to that.

use std::collections::{BTreeMap, BTreeSet};

use mag_by::{Change, DeviceId, Entry, Ledger, Removal};
use mag_mortar::Pool;
use serde_json::{Value, json};

use super::super::leaves::free_since;
use super::super::places::{Placed, Places};
use super::super::run::{Run, line, name};
use super::super::{report, table};
use super::{Asked, Check, Dir, K, LEARN, SEED, STALE, member, of, offer, submit, verdict};

/// mag-mar's: a tick that is due comes so many seconds after the loop last ran.
const TICK: f64 = 10.0;

/// How a member goes.
#[derive(Clone, Copy, PartialEq)]
enum Goes {
    /// Its process is killed, and its leave written a second later.
    Killed,
    /// Its device is taken back: its copies end the steps they are in, and tell them.
    TakenBack,
}

/// A loop to run.
struct Loop {
    /// Each member and the seconds an item takes on its device alone. The first is the
    /// coordinator's, and the learner is there.
    members: Vec<(&'static str, f64)>,
    /// The copies each device has memory for, and the member whose device has it for none.
    room: u64,
    without: Option<&'static str>,
    items: u64,
    /// Who goes, when and how.
    goes: Vec<(&'static str, f64, Goes)>,
    /// When the job is ended, if that is not once it is done.
    ended: f64,
}

/// A copy's item, its version, when it began and when it ends.
type Runs = (u64, u64, f64, f64);

#[derive(Default)]
struct Copy {
    runs: Option<Runs>,
    /// Since when it has been idle, and the steps it told.
    idle: f64,
    told: u64,
}

/// A run of a [`Loop`].
struct Driven {
    ledger: Ledger,
    /// How many copies each member that went had then, and what they held, by its line.
    held: BTreeMap<usize, (usize, Vec<u64>)>,
}

fn id(member: &str) -> DeviceId {
    serde_json::from_value(json!({ "member": member, "index": 0 })).unwrap()
}

fn change(v: Value) -> Change {
    serde_json::from_value(v).unwrap()
}

/// The members whose copies the pool took off as late with the entry `e`.
fn taken_off(e: &Entry) -> Vec<&str> {
    let left_out = e.record.candidates.first().map(|c| c.left_out.iter());
    (left_out.into_iter().flatten())
        .filter_map(|(_, why)| match why {
            Removal::Late { device, .. } => Some(device.member.as_str()),
            _ => None,
        })
        .collect()
}

impl Driven {
    /// As mag-mar's coordinator runs it: a copy holds one item at a time, the lowest free, and is
    /// given it while the items out and the results not taken are fewer than K, or than K for each
    /// version of the staleness while the learner waits; copies on one device take turns; what a
    /// copy taken off held is free again, though every other one still ends the step it was in and
    /// tells it under the arrangement before, its result dropped; and the others run on. The
    /// coordinator's member has a line of a version given it as the version is written, if it has a
    /// copy then; another has it once it runs a copy and is given that version.
    fn run(l: &Loop) -> Driven {
        let gib = |n: u64| json!(n << 30);
        let mut submit = submit(0.0)["change"].take();
        let items: Vec<String> = (0..l.items).map(|i| format!("sha256:{i:02}")).collect();
        submit["submit"]["items"][0]["items"] = json!(items);
        submit["submit"]["graph"]["parts"][0]["memory_bytes"] = gib(1);
        submit["submit"]["graph"]["parts"][1]["memory_bytes"] = gib(8);
        let offers = |i: usize| {
            let mut offer = offer(l.members[i].0);
            let copies = match l.without == Some(l.members[i].0) {
                true => 0,
                false => l.room,
            };
            offer["memory_bytes"] = gib(copies + if i == 0 { 8 } else { 0 });
            offer
        };
        let its = |v: Value| serde_json::from_value(v).unwrap();
        let mut pool = Pool::new(
            vec![its(member(l.members[0].0))],
            vec![serde_json::from_value(offers(0)).unwrap()],
        );
        for (i, (name, _)) in l.members.iter().enumerate().skip(1) {
            let join = json!({ "join": { "member": member(name), "offer": offers(i) } });
            pool.apply(change(join), 0.0).unwrap();
        }
        pool.apply(change(submit), 0.0).unwrap();

        let (mut now, mut ran) = (0f64, 0f64);
        let mut free: BTreeSet<u64> = (0..l.items).collect();
        let mut copies: BTreeMap<(usize, u32), Copy> = BTreeMap::new();
        // The steps the copies taken off have still to tell, each with its arrangement.
        let mut off: Vec<((usize, u32), Runs, u64)> = Vec::new();
        let mut arranged = pool.arranged("loop").unwrap();
        let mut dead: BTreeSet<usize> = BTreeSet::new();
        // The results made and not taken, and the learner's step: what it took, and its end.
        let mut made: Vec<(u64, u64, usize)> = Vec::new();
        let mut learning: Option<(Vec<u64>, f64)> = None;
        // The version current, and the one each member has.
        let mut current = 0u64;
        let mut has = vec![0u64; l.members.len()];
        let mut goes: Vec<(f64, usize, Goes, bool)> = (l.goes.iter())
            .map(|&(m, at, how)| {
                let i = l.members.iter().position(|x| x.0 == m).unwrap();
                (at, i, how, how == Goes::TakenBack)
            })
            .collect();
        let mut held = BTreeMap::new();
        let word = loop {
            if current * K as u64 == l.items {
                break "done";
            }
            // The copies are where the pool has them now.
            let a = pool.arrangement("loop").unwrap();
            let there: BTreeSet<(usize, u32)> = (l.members.iter().enumerate())
                .flat_map(|(i, (m, _))| (0..a.copies(0, &id(m))).map(move |copy| (i, copy)))
                .collect();
            copies.retain(|at, c| {
                let stays = there.contains(at);
                if let Some(runs) = c.runs.filter(|_| !stays) {
                    free.insert(runs.0);
                    if runs.0 % 2 == 1 {
                        off.push((*at, runs, arranged));
                    }
                }
                stays
            });
            arranged = pool.arranged("loop").unwrap();
            off.retain(|((i, _), ..)| !dead.contains(i));
            for &at in &there {
                copies.entry(at).or_insert(Copy {
                    idle: now,
                    ..Copy::default()
                });
                if has[at.0] < current && !dead.contains(&at.0) {
                    has[at.0] = current;
                    if at.0 > 0 {
                        let given = json!({ "weights_given": {
                            "job": "loop", "part": "rollout", "blob": 0, "version": current,
                            "member": l.members[at.0].0
                        }});
                        pool.apply(change(given), now).unwrap();
                    }
                }
            }
            if learning.is_none() {
                for (item, version, _) in made.extract_if(.., |m| current - m.1 > STALE) {
                    let stale = json!({ "stale": {
                        "job": "loop", "part": "rollout", "item": item, "version": version,
                        "current": current
                    }});
                    pool.apply(change(stale), now).unwrap();
                    free.insert(item);
                }
                if made.len() >= K {
                    let batch: Vec<(u64, u64, usize)> = made.drain(..K).collect();
                    for &(item, _, by) in &batch {
                        let counted = super::counted(now, "rollout", item, l.members[by].0);
                        pool.apply(change(counted["change"].clone()), now).unwrap();
                    }
                    learning = Some((batch.iter().map(|b| b.0).collect(), now + LEARN));
                }
            }
            let mut idle: Vec<(usize, u32)> = (copies.iter())
                .filter(|((i, _), c)| c.runs.is_none() && !dead.contains(i))
                .map(|(&at, _)| at)
                .collect();
            idle.sort_by(|a, b| copies[a].idle.total_cmp(&copies[b].idle));
            let most = match learning.is_some() {
                true => K,
                false => K * STALE as usize,
            };
            for at in idle {
                let out = copies.values().filter(|c| c.runs.is_some()).count();
                if out + made.len() >= most {
                    break;
                }
                let Some(item) = free.pop_first() else { break };
                let turns = there.iter().filter(|t| t.0 == at.0).count() as f64;
                // No two alike: an item's length differs.
                let length = 1.0 + 0.02 * ((item * 7 % 11) as f64 - 5.0) / 5.0;
                let ends = now + l.members[at.0].1 * turns * length;
                copies.get_mut(&at).unwrap().runs = Some((item, has[at.0], now, ends));
            }

            let due = pool.raise_due()
                || pool.late_due()
                || pool.freed_due()
                || pool.waits_with_members();
            let tick = match due {
                true => (ran + TICK).max(now),
                false => f64::INFINITY,
            };
            let ends = (copies.iter())
                .filter(|((i, _), _)| !dead.contains(i))
                .filter_map(|(&at, c)| Some((c.runs?.3, at)))
                .min_by(|a, b| a.0.total_cmp(&b.0));
            let learnt = learning.as_ref().map_or(f64::INFINITY, |l| l.1);
            goes.sort_by(|a, b| a.0.total_cmp(&b.0));
            let gone = goes.first().map_or(f64::INFINITY, |g| g.0);
            let last = off.iter().map(|o| o.1.3).fold(f64::INFINITY, f64::min);
            let next = [
                tick,
                learnt,
                gone,
                last,
                ends.map_or(f64::INFINITY, |e| e.0),
            ]
            .into_iter()
            .fold(f64::INFINITY, f64::min);
            assert!(next.is_finite(), "the loop stands still");
            if next > l.ended {
                break "end";
            }
            now = next;
            let step = |(i, copy): (usize, u32),
                        (item, version, began, _): Runs,
                        under,
                        settled| {
                change(json!({ "step": {
                    "job": "loop", "part": "rollout", "item": item, "device": id(l.members[i].0),
                    "arrangement": under, "seconds": now - began, "settled": settled,
                    "copy": copy, "version": version, "seed": mag_by::item_seed(SEED, item)
                }}))
            };
            if now == gone {
                let (at, i, how, seen) = goes.remove(0);
                if !seen {
                    dead.insert(i);
                    goes.push((at + 1.0, i, how, true));
                    continue;
                }
                let its: Vec<&Copy> = (copies.iter())
                    .filter(|((of, _), _)| *of == i)
                    .map(|(_, c)| c)
                    .collect();
                let items = its.iter().filter_map(|c| Some(c.runs?.0)).collect();
                held.insert(line(pool.ledger().entries.len()), (its.len(), items));
                let device = id(l.members[i].0);
                let goes = match how {
                    Goes::Killed => json!({ "leave": { "device": device } }),
                    Goes::TakenBack => json!({ "give_up": {
                        "device": device, "kind": { "backend": "flex", "memory_bytes": 0 },
                        "deadline_seconds": 30.0, "coordinator": l.members[0].0
                    }}),
                };
                pool.apply(change(goes), now).unwrap();
                ran = now;
            } else if now == learnt {
                let (took, _) = learning.take().unwrap();
                let step = json!({ "step": {
                    "job": "loop", "part": "learn", "item": current,
                    "device": id(l.members[0].0), "arrangement": arranged, "seconds": LEARN,
                    "settled": current > 0, "version": current, "took": took,
                    "seed": mag_by::item_seed(SEED, current)
                }});
                pool.apply(change(step), now).unwrap();
                current += 1;
                let weights = json!({ "weights": {
                    "job": "loop", "part": "rollout", "blob": 0, "version": current,
                    "hash": format!("sha256:v{current}")
                }});
                pool.apply(change(weights), now).unwrap();
                if there.iter().any(|t| t.0 == 0) {
                    let given = json!({ "weights_given": {
                        "job": "loop", "part": "rollout", "blob": 0, "version": current,
                        "member": l.members[0].0
                    }});
                    pool.apply(change(given), now).unwrap();
                }
                for &item in &took {
                    let counted = super::counted(now, "learn", item, l.members[0].0);
                    pool.apply(change(counted["change"].clone()), now).unwrap();
                }
            } else if now == last {
                let at = off.iter().position(|o| o.1.3 == now).unwrap();
                let (at, runs, under) = off.remove(at);
                pool.apply(step(at, runs, under, true), now).unwrap();
            } else if let Some((_, at)) = ends.filter(|e| e.0 == now) {
                let c = copies.get_mut(&at).unwrap();
                let runs = c.runs.take().unwrap();
                let step = step(at, runs, arranged, c.told > 0);
                pool.apply(step, now).unwrap();
                (c.idle, c.told) = (now, c.told + 1);
                made.push((runs.0, runs.1, at.0));
            } else {
                pool.apply(Change::Tick, now).unwrap();
                ran = now;
            }
        };
        let end = json!({ word: { "job": "loop" } });
        pool.apply(change(end), now).unwrap();
        Driven {
            ledger: pool.ledger().clone(),
            held,
        }
    }

    /// The first entry with which the pool took copies off as late, by its index, and whose.
    fn late(&self) -> Option<(usize, Vec<&str>)> {
        (self.ledger.entries.iter().enumerate())
            .map(|(i, e)| (i, taken_off(e)))
            .find(|(_, whose)| !whose.is_empty())
    }

    /// The first step of a rollout told after the entry of index `after`, and that is as `is` says
    /// of its item and member: its time, its item and its version.
    fn step(&self, after: usize, is: impl Fn(u64, &str) -> bool) -> Option<(f64, u64, u64)> {
        (self.ledger.entries.iter().skip(after + 1)).find_map(|e| match &e.change {
            Change::Step {
                part,
                item,
                device,
                version,
                ..
            } if part == "rollout" && is(*item, &device.member) => Some((e.at, *item, *version)),
            _ => None,
        })
    }

    /// The item of the first step told after the entry of index `off` by a copy of `member` that
    /// ran it under the places before that entry, if another member ran the item again since.
    fn dropped(&self, off: usize, member: &str) -> Option<u64> {
        let item = (self.ledger.entries.iter().skip(off + 1)).find_map(|e| match &e.change {
            Change::Step {
                part,
                item,
                device,
                arrangement,
                ..
            } if part == "rollout" && device.member == member => {
                (*arrangement < off as u64).then_some(*item)
            }
            _ => None,
        })?;
        self.step(off, |i, by| i == item && by != member)?;
        Some(item)
    }

    /// What the copies of the first member that went held then, and its line.
    fn first(&self) -> (usize, &[u64]) {
        let (line, (_, held)) = self.held.first_key_value().unwrap();
        (*line, held)
    }

    /// The report's lines of it.
    fn reported(&self) -> Vec<Value> {
        let dir = Dir::new();
        let mut text = self.ledger.header_line();
        text.extend(self.ledger.entries.iter().map(Ledger::line));
        let ledger = dir.0.join("ledger.jsonl");
        std::fs::write(&ledger, text).unwrap();
        report(&ledger, &dir.0, &Asked::default()).unwrap().0
    }

    /// Holds the report to say of each going how many copies the member had, no item as surely
    /// lost with them but those they held, and nothing else lost; that conditions 1 and 2 hold; and
    /// that condition 5 is not broken. Its `went` lines, and condition 5's verdict.
    #[track_caller]
    fn told(&self) -> (Vec<Value>, Value) {
        let lines = self.reported();
        let went: Vec<Value> = of(&lines, "went").into_iter().cloned().collect();
        assert_eq!(went.len(), self.held.len(), "{went:?}");
        for (w, (at, (copies, held))) in went.iter().zip(&self.held) {
            assert_eq!(w["line"], *at);
            assert_eq!(w["ran_at_a_time"], *copies, "{w}");
            for item in surely(w) {
                assert!(held.contains(&item), "item {item} of {held:?}: {w}");
            }
            // Each result it had made is counted.
            for none in ["result_on_its_way", "made_before", "of_the_others"] {
                assert_eq!(w[none], json!([]), "{w}");
            }
        }
        for check in [Check::Versions, Check::Given] {
            let v = verdict(&lines, check);
            assert_eq!(v["holds"], true, "{v}");
        }
        let leaving = verdict(&lines, Check::Leaving);
        assert_ne!(leaving["holds"], false, "{leaving}");
        (went, leaving)
    }
}

/// The items in flight at `went` that were no other's.
fn surely(went: &Value) -> Vec<u64> {
    (went["in_flight"].as_array().unwrap().iter())
        .filter(|f| f["or_another_s"] == false)
        .map(|f| f["item"].as_u64().unwrap())
        .collect()
}

/// Four devices as fast as each other, that lose none.
fn steady() -> Loop {
    Loop {
        members: ["workstation", "server", "laptop", "phone"]
            .map(|m| (m, 1.0))
            .to_vec(),
        room: 1,
        without: None,
        items: 160,
        goes: vec![],
        ended: f64::INFINITY,
    }
}

/// The same, but for the device `slow`, with `seconds` an item: the pool takes its copy off as late
/// once its steps have settled.
fn one_slow(slow: &str, seconds: f64) -> Loop {
    let mut l = steady();
    l.members.iter_mut().find(|m| m.0 == slow).unwrap().1 = seconds;
    l
}

/// The first run of `loops` that is as `is` says: when a copy is late, and when the pool would have
/// it again, are the pool's to decide.
#[track_caller]
fn first_as(loops: impl Iterator<Item = Loop>, is: impl Fn(&Driven) -> bool) -> Driven {
    let mut runs = loops.map(|l| Driven::run(&l));
    runs.find(is).expect("a run as the test needs one")
}

/// Seconds an item with which a device is late beside three that take one, and with the last ones
/// beside two too. How far the copy is in which item as it is taken off differs with them.
const LATE: [f64; 12] = [2.4, 1.8, 2.7, 3.0, 2.1, 2.5, 2.6, 3.2, 3.3, 4.0, 4.3, 4.6];

/// A count set back takes the last copies off, and the first runs on.
#[test]
fn a_count_set_back_takes_off_the_copies_past_it() {
    let (laptop, phone) = (id("laptop"), id("phone"));
    let mut places = Places::default();
    for (index, at, n) in [(2, 1.0, 3), (5, 2.0, 1)] {
        let copies = BTreeMap::from([(laptop.clone(), n), (phone.clone(), 1)]);
        places.change(Placed { index, at, copies });
    }
    let off = |member, from, to| places.others_off(|d| d.member == member, from, to);
    assert_eq!(off("phone", 1.5, 2.5), [(5, &laptop, 1), (5, &laptop, 2)]);
    assert_eq!(off("laptop", 1.5, 2.5), []);
    assert_eq!(off("phone", 2.0, 2.5), []);
    assert_eq!(off("phone", 1.5, 2.0), []);
    let taken_off = [0, 1, 2].map(|copy| places.taken_off(&laptop, copy, 2));
    assert_eq!(taken_off, [None, Some(5), Some(5)]);
    let since = [0, 1].map(|copy| places.there_since(&laptop, copy, 5));
    assert_eq!(since, [Some(1.0), None]);
}

/// The pool takes a copy off as late with no choice. Its member, leaving after, held nothing: the
/// item the copy had was given out again then, and is not one the leave lost.
#[test]
fn a_member_whose_copy_was_taken_off_as_late_before_it_left_held_nothing() {
    let loops = LATE.iter().map(|&seconds| Loop {
        goes: vec![("phone", 30.0, Goes::Killed)],
        ..one_slow("phone", seconds)
    });
    let run = first_as(loops, |run| {
        (run.late()).is_some_and(|(late, _)| line(late) < run.first().0)
    });
    let (late, whose) = run.late().unwrap();
    assert_eq!(whose, ["phone"]);
    assert_eq!(run.ledger.entries[late].record.chosen, None);
    let (went, leaving) = run.told();
    assert_eq!(went[0]["ran_at_a_time"], 0);
    assert_eq!(went[0]["in_flight"], json!([]));
    assert_eq!(leaving["holds"], "not judged");
    let why = leaving["why"].as_str().unwrap();
    assert!(
        why.starts_with("not tried, as far as the ledger shows"),
        "{why}"
    );
}

/// The mean seconds of the rollout's settled steps on `device` among `entries`, less what of the
/// learner's steps there, told before, lies in each.
fn own_mean(entries: &[Entry], device: &str) -> f64 {
    let (mut learnt, mut own) = (Vec::new(), Vec::new());
    for e in entries {
        let Change::Step {
            part,
            device: on,
            seconds,
            settled,
            ..
        } = &e.change
        else {
            continue;
        };
        if name(on) != device {
            continue;
        }
        let began = e.at - seconds;
        if part == "learn" {
            learnt.push((began, e.at));
        } else if *settled {
            let within = |(from, to): &(f64, f64)| (to - from.max(began)).max(0.0);
            own.push(seconds - learnt.iter().map(within).sum::<f64>());
        }
    }
    own.iter().sum::<f64>() / own.len() as f64
}

/// Each device's results too old stand beside what the pool's device rule weighed of it: the very
/// figures it takes the phone's copy off by, over its bound then, and the others' within it to the
/// end; an item's seconds each the mean of the device's settled steps, what of the learner's lies
/// in them taken off.
#[test]
fn a_device_s_stale_results_stand_beside_its_share_of_the_rule_s_bound() {
    let run = first_as(LATE.iter().map(|&s| one_slow("phone", s)), |run| {
        run.late().is_some()
    });
    let (late, whose) = run.late().unwrap();
    assert_eq!(whose, ["phone"]);
    let entry = &run.ledger.entries[late];
    let (seconds, bound) = (entry.record.candidates.iter())
        .flat_map(|c| &c.left_out)
        .find_map(|(_, r)| match r {
            Removal::Late { seconds, bound, .. } => Some((*seconds, *bound)),
            _ => None,
        })
        .expect("the record says why");
    // The largest share each had, and the first line it had it at, of a pool told the ledger again.
    let mut most: BTreeMap<String, (f64, usize)> = BTreeMap::new();
    let l = &run.ledger;
    let mut pool = Pool::new(l.members.clone(), l.offers.clone());
    for (index, e) in l.entries.iter().enumerate() {
        pool.apply(e.change.clone(), e.at).unwrap();
        for a in pool.aged("loop") {
            let of = most.entry(name(&a.device)).or_insert((0.0, 0));
            if a.share() > of.0 {
                *of = (a.share(), line(index));
            }
        }
    }
    let lines = run.reported();
    let stale = of(&lines, "stale");
    assert_eq!(stale.len(), 4);
    assert!(
        (stale.iter()).any(|s| s["device_rule"]["most_line"] != s["device_rule"]["line"]),
        "a device's largest share is not its last"
    );
    let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-9, "{a} for {b}");
    for s in stale {
        let rule = &s["device_rule"];
        let f = |k: &str| rule[k].as_f64().unwrap();
        let told = &run.ledger.entries[..rule["line"].as_u64().unwrap() as usize - 1];
        close(f("item"), own_mean(told, s["device"].as_str().unwrap()));
        let (own, step, period) = (f("item") + f("lag"), f("learner"), f("period"));
        let s_is = STALE as f64;
        let share = match rule["beside_the_learner"] == true {
            true => own / (s_is * (period - step)),
            false => (own + step) / (s_is * period),
        };
        close(f("share_of_its_bound"), share);
        let (largest, at) = most[s["device"].as_str().unwrap()];
        close(f("most"), largest);
        assert_eq!(rule["most_line"], at, "{rule}");
        if s["device"] == "phone/0" {
            close(own, seconds);
            close(s_is * period - step, bound);
            assert!(f("most") > 1.0, "{rule}");
            assert!(rule["line"].as_u64().unwrap() < line(late) as u64, "{rule}");
        } else {
            assert!(f("share_of_its_bound") < 1.0, "{rule}");
            assert!(rule["line"].as_u64().unwrap() > line(late) as u64, "{rule}");
        }
    }
}

/// The other way round: the copy beside the learner is taken off as late, and put back with the
/// leave of a member that held an item, which it runs first. It was not there to have held that
/// item, so the item is surely the member's, and the leave tries condition 5. And it runs the item
/// under a version written while no copy was there, of which no line says it was given: the
/// coordinator's member has it all the same.
#[test]
fn a_copy_put_back_with_a_leave_had_not_held_what_the_leave_lost() {
    // The version under which the copy put back ran first what the leave lost, if it did.
    let under = |run: &Driven| {
        let (leave, held) = run.first();
        run.late().filter(|(late, _)| line(*late) < leave)?;
        // Past the entry of index `leave - 2`.
        let its = run.step(leave - 2, |_, by| by == "workstation")?;
        let lost = run.step(leave - 2, |item, _| held == [item])?;
        (its == lost).then_some(its.2)
    };
    let loops = LATE.iter().map(|&seconds| Loop {
        goes: vec![("laptop", 30.0, Goes::Killed)],
        ..one_slow("workstation", seconds)
    });
    let run = first_as(loops, |run| under(run).is_some());
    let version = under(&run).unwrap();
    let given = |e: &Entry| match &e.change {
        Change::WeightsGiven {
            member, version: v, ..
        } => member == "workstation" && *v == version,
        _ => false,
    };
    assert!(!run.ledger.entries.iter().any(given));
    let (went, leaving) = run.told();
    assert_eq!(surely(&went[0]), run.first().1);
    assert_eq!(leaving["holds"], true, "{leaving}");
}

/// A raise's trial that goes back changes the copies with no choice, at a step. A member killed
/// in the trial ran two items at a time, and one killed after it one.
#[test]
fn a_member_ran_as_many_as_the_pool_had_there_as_a_trial_began_and_went_back() {
    let run = |(workstation, phone), goes: Vec<(&'static str, f64, Goes)>, ended| {
        Driven::run(&Loop {
            members: vec![("workstation", workstation), ("phone", phone)],
            room: 2,
            without: None,
            items: 600,
            goes,
            ended,
        })
    };
    // Whether a trial goes back is the pool's to decide, by how fast the loop runs in it.
    let seconds = [(1.0, 2.0), (0.6, 2.0), (2.0, 1.4), (1.0, 3.2), (1.4, 3.2)];
    let (seconds, raised, back) = (seconds.into_iter())
        .find_map(|seconds| {
            let calm = run(seconds, vec![], f64::INFINITY).ledger;
            let at = |is: &dyn Fn(&Entry) -> bool| Some(calm.entries.iter().find(|e| is(e))?.at);
            let raised = at(&|e| e.record.chosen.is_some() && e.change == Change::Tick)?;
            let back = at(&|e| e.record.trials.iter().any(|t| t.went_back))?;
            Some((seconds, raised, back))
        })
        .expect("a trial that goes back");
    assert!(raised < back);
    for (killed, copies) in [(raised - 5.0, 1), (raised + 9.0, 2), (back + 5.0, 1)] {
        let run = run(
            seconds,
            vec![("phone", killed, Goes::Killed)],
            killed + 30.0,
        );
        assert_eq!(run.held.first_key_value().unwrap().1.0, copies);
        let (went, leaving) = run.told();
        assert!(!surely(&went[0]).is_empty(), "{went:?}");
        assert_eq!(leaving["holds"], true, "{leaving}");
    }
}

/// A device taken back ends the step its copy is in, and tells it after its line: the item was in
/// flight, once, and is no result it had made before.
#[test]
fn a_step_told_after_its_device_was_taken_back_was_in_flight() {
    let mut told = 0;
    for at in [4.3, 5.4, 6.5, 7.6] {
        let run = Driven::run(&Loop {
            goes: vec![("phone", at, Goes::TakenBack)],
            ended: at + 12.0,
            ..steady()
        });
        let (line, held) = run.first();
        let (went, leaving) = run.told();
        assert_eq!(went[0]["how"], "taken back");
        // The entry of index `line - 2`.
        if run.step(line - 2, |_, by| by == "phone").is_some() {
            assert_eq!(surely(&went[0]), held);
            assert_eq!(leaving["holds"], true, "{leaving}");
            told += 1;
        }
    }
    assert!(told > 0, "no step told after");
}

/// Loops in which the phone's copy is late and is taken off only some seconds after, each with the
/// time it would be. The pool ran before the copy was late, as the tablet's device was taken back,
/// and its next tick comes ten seconds after that. The tablet had no memory for a copy, so its
/// going moved none, and the phone's steps go on being counted. The slowest first, late whoever
/// leaves.
fn late_for_a_while() -> impl Iterator<Item = (Loop, f64)> {
    LATE.iter().rev().flat_map(|&seconds| {
        let mut l = one_slow("phone", seconds);
        l.members.push(("tablet", 1.0));
        l.without = Some("tablet");
        l.items = 240;
        let calm = Driven::run(&l);
        let late = calm.late().map(|(late, _)| calm.ledger.entries[late].at);
        (1..36).filter_map(move |quarters| {
            let ran = late? - f64::from(quarters) / 4.0;
            let goes = vec![("tablet", ran, Goes::TakenBack)];
            let members = l.members.clone();
            Some((Loop { members, goes, ..l }, ran + TICK))
        })
    })
}

/// The phone's copy taken off as late with the line of the laptop's leave, the rollout it was in
/// told after and run again. The laptop was killed, and tells none.
#[track_caller]
fn late_at_a_leave() -> Driven {
    let loops = late_for_a_while().map(|(mut l, tick)| {
        l.goes.push(("laptop", tick - 1.6, Goes::Killed));
        l.ended = tick + 12.0;
        l
    });
    first_as(loops, |run| {
        let Some((late, whose)) = run.late() else {
            return false;
        };
        let dropped = run.dropped(late, "phone").is_some();
        whose == ["phone"] && run.held.contains_key(&line(late)) && dropped
    })
}

/// The pool takes a late copy off with whatever line it runs at, another member's leave too. The
/// rollout that copy was in is its rule's to lose, and not the leave's: it tells its step after,
/// and so held no other, and what the leaver held is surely the leaver's.
#[test]
fn what_a_copy_late_at_a_leave_was_running_is_not_lost_by_the_leave() {
    let run = late_at_a_leave();
    let (went, leaving) = run.told();
    let (_, held) = &run.held[&line(run.late().unwrap().0)];
    assert_eq!(held.len(), 1);
    assert_eq!(surely(&went[1]), *held);
    assert_eq!(leaving["holds"], true, "{leaving}");
}

/// A leave written right after the pool took the late copy off on its timer, before a step is told
/// under the places it left: the rollout the copy was in is lost with the copy, and not by the
/// leave, though the leave's arrangement is the first anything ran under since.
#[test]
fn what_a_copy_taken_off_right_before_a_leave_was_running_is_not_lost_by_the_leave() {
    let loops = LATE.iter().filter_map(|&seconds| {
        let calm = Driven::run(&one_slow("phone", seconds));
        let at = calm.ledger.entries[calm.late()?.0].at + 0.01;
        Some(Loop {
            goes: vec![("laptop", at, Goes::TakenBack)],
            ended: at + 12.0,
            ..one_slow("phone", seconds)
        })
    });
    let run = first_as(loops, |run| {
        let (late, leave) = (run.late().unwrap().0, run.first().0 - 2);
        let mut between = run.ledger.entries.iter().take(leave).skip(late + 1);
        let step = |e: &Entry| matches!(e.change, Change::Step { .. });
        late < leave && !between.any(step) && run.dropped(late, "phone").is_some()
    });
    run.told();
}

/// Where it is not known where the copies were, nor is it what took that copy off: the leave has
/// the rollout in its line, as the change that came between its two runs, and it is not held
/// against it.
#[test]
fn what_another_lost_is_not_held_against_a_leave_where_the_copies_are_not_known() {
    let mut run = late_at_a_leave();
    let (late, _) = run.late().unwrap();
    let item = run.dropped(late, "phone").unwrap();
    // The pool answers the line after the submission's with another record.
    let submitted = |e: &Entry| matches!(e.change, Change::Submit { .. });
    let at = run.ledger.entries.iter().position(submitted).unwrap() + 1;
    let record = &mut run.ledger.entries[at].record;
    record.greedy = !record.greedy;
    let lines = run.reported();
    let went = of(&lines, "went")[1];
    assert_eq!(went["line"], line(late));
    let others = went["of_the_others"].as_array().unwrap();
    let its: Vec<(&Value, &Value)> = others.iter().map(|o| (&o["item"], &o["member"])).collect();
    assert_eq!(its, [(&json!(item), &json!("phone"))]);
    let leaving = verdict(&lines, Check::Leaving);
    assert_eq!(leaving["holds"], "not judged", "{leaving}");
    let why = leaving["why"].as_str().unwrap();
    let from = format!("is not known from line {} on: ", line(at));
    assert!(why.contains(&from), "{why}");
}

/// A copy taken off and put back is free since it was put back, though it tells the step it was in
/// as it was taken off only after.
#[test]
fn a_copy_put_back_is_free_since_then_whatever_it_tells_of_before() {
    let loops = LATE.iter().flat_map(|&seconds| {
        let calm = Driven::run(&one_slow("workstation", seconds));
        let at = calm.late().map(|(late, _)| calm.ledger.entries[late].at);
        [0.2, 0.6, 1.0].into_iter().filter_map(move |after| {
            Some(Loop {
                goes: vec![("laptop", at? + after, Goes::TakenBack)],
                ended: at? + 12.0,
                ..one_slow("workstation", seconds)
            })
        })
    });
    // Since when the first step of its that it was given once back finds it free, if it told one of
    // before in between.
    let since = |driven: &Driven| {
        let back = driven.first().0 - 2;
        let run = Run::of(&driven.ledger, None).unwrap();
        let mut its = (run.rolls.iter())
            .filter(|r| r.device.member == "workstation" && r.index > back)
            .skip_while(|r| r.arrangement >= back);
        its.next()?;
        let r = its.next()?;
        free_since(&run, (&r.device, r.copy), r.index, r.arrangement)
    };
    let driven = first_as(loops, |driven| since(driven).is_some());
    let back = driven.ledger.entries[driven.first().0 - 2].at;
    assert_eq!(since(&driven), Some(back));
}

/// A copy taken off as late that tells no step after may have held what the member that goes next
/// did not tell of. Not so once a later item is given after: what that copy held was free, and
/// would have gone first. Until then it may.
#[test]
fn a_copy_taken_off_held_nothing_still_out_as_a_later_item_is_given() {
    let calm = |seconds| Driven::run(&one_slow("server", seconds));
    // One whose copy tells nothing after it is taken off.
    let (seconds, late) = (LATE.iter())
        .find_map(|&seconds| {
            let run = calm(seconds);
            let (late, _) = run.late()?;
            let under = |e: &Entry| match &e.change {
                Change::Step {
                    device,
                    arrangement,
                    ..
                } => device.member == "server" && *arrangement < late as u64,
                _ => false,
            };
            let told = run.ledger.entries.iter().skip(late).any(under);
            (!told).then_some((seconds, run.ledger.entries[late].at))
        })
        .expect("a copy taken off that tells nothing after");
    let (mut sure, mut unsure, mut told) = (0, 0, 0);
    for tenth in 1..=12 {
        let at = late + f64::from(tenth) / 10.0;
        let run = Driven::run(&Loop {
            goes: vec![("phone", at, Goes::TakenBack)],
            ended: at + 12.0,
            ..one_slow("server", seconds)
        });
        let (leave, held) = run.first();
        let (went, leaving) = run.told();
        if held.is_empty() {
            continue;
        }
        // Its device taken back, the phone may tell the step: then it is no question.
        if run.step(leave - 2, |_, by| by == "phone").is_some() {
            assert_eq!(surely(&went[0]), held);
            assert_eq!(leaving["holds"], true, "{leaving}");
            told += 1;
            continue;
        }
        let its = (went[0]["in_flight"].as_array().unwrap().iter()).find(|f| f["item"] == held[0]);
        match its.map(|f| &f["or_another_s"]) {
            Some(Value::Bool(false)) => {
                sure += 1;
                assert_eq!(leaving["holds"], true, "{leaving}");
            }
            Some(_) => unsure += 1,
            None => {}
        }
    }
    assert!(
        sure > 0 && unsure > 0 && told > 0,
        "sure {sure}, unsure {unsure}, told {told}"
    );
}

/// A step a copy taken off told, and the job ended before the item ran again: it was lost as the
/// copy was taken off, and not by its member's going after.
#[test]
fn a_step_of_a_copy_taken_off_and_never_run_again_is_not_a_later_leave_s() {
    let found = late_for_a_while().find_map(|(mut l, tick)| {
        l.ended = tick + 6.0;
        let run = Driven::run(&l);
        let (late, _) = run.late()?;
        let told = run.step(late, |_, by| by == "phone")?;
        let again = run.step(late, |item, by| item == told.1 && by != "phone")?;
        (told.0 < again.0).then_some((l, (told.0 + again.0) / 2.0))
    });
    let (mut l, at) = found.expect("a step told before its item ran again");
    l.goes.push(("phone", at, Goes::TakenBack));
    l.ended = at;
    let (went, _) = Driven::run(&l).told();
    assert_eq!(went[1]["ran_at_a_time"], 0);
    assert_eq!(went[1]["in_flight"], json!([]));
}

/// The job's end takes its copies from the pool, and none of them held what a member that left
/// just before had in flight, never run again.
#[test]
fn the_job_s_end_takes_no_copy_off() {
    let run = Driven::run(&Loop {
        goes: vec![("phone", 30.0, Goes::Killed)],
        ended: 31.5,
        ..steady()
    });
    let (went, leaving) = run.told();
    assert_eq!(surely(&went[0]), run.first().1);
    assert_eq!(went[0]["in_flight"][0]["counted_of_line"], Value::Null);
    assert_eq!(leaving["holds"], true, "{leaving}");
}

/// Where the pool answers a change otherwise than the ledger, or refuses it, nothing is known of
/// the copies from there on: what a member that left held is not told, and the condition not
/// judged, for that line. With none that left it is not tried, as ever.
#[test]
fn a_ledger_that_does_not_replay_tells_nothing_of_what_a_leave_lost() {
    let kept = |ledger: &mut Ledger, at: usize| {
        for c in &mut ledger.entries[at].record.candidates {
            c.left_out.clear();
        }
    };
    let refused = |ledger: &mut Ledger, at: usize| {
        ledger.entries[at].change = change(json!({ "end": { "job": "another" } }));
    };
    type Way = fn(&mut Ledger, usize);
    let ways: [(Way, &str); 2] = [
        (kept, "answers that line's change with another record"),
        (refused, "refuses that line's change: "),
    ];
    for goes in [vec![("laptop", 30.0, Goes::Killed)], vec![]] {
        let left = !goes.is_empty();
        let loops = LATE.iter().map(|&seconds| Loop {
            goes: goes.clone(),
            ..one_slow("phone", seconds)
        });
        let run = first_as(loops, |run| {
            let left = run.held.keys().next().copied().unwrap_or(usize::MAX);
            (run.late()).is_some_and(|(late, _)| line(late) < left)
        });
        let at = run.late().unwrap().0;
        for (way, why) in ways {
            let mut run = Driven {
                ledger: run.ledger.clone(),
                held: BTreeMap::new(),
            };
            way(&mut run.ledger, at);
            let lines = run.reported();
            let leaving = verdict(&lines, Check::Leaving);
            assert_eq!(leaving["holds"], "not judged");
            let said = leaving["why"].as_str().unwrap();
            if !left {
                assert_eq!(said, "not tried: no member left while the job ran");
                continue;
            }
            let from = format!("is not known from line {} on: ", line(at));
            assert!(said.contains(&from) && said.contains(why), "{said}");
            let went = of(&lines, "went")[0];
            assert_eq!(went["ran_at_a_time"], Value::Null);
            assert_eq!(went["in_flight"], Value::Null);
            assert_eq!(went["of_the_others"], json!([]));
            assert!(table(&lines).contains("laptop left; in flight not known, "));
        }
    }
}

/// Whenever a member goes, however, and whichever copy is slow: the report takes no item for its
/// that it did not hold, counts its copies as the pool had them, and finds nothing broken.
#[test]
fn a_going_at_any_time_is_told_no_more_of_than_is_so() {
    for how in [Goes::Killed, Goes::TakenBack] {
        let (mut held, mut sure) = (0, 0);
        for (slow, seconds) in [("workstation", 2.4), ("server", 2.7), ("phone", 2.7)] {
            for goes in ["laptop", "phone"] {
                for tenth in (100..440).step_by(31) {
                    let at = f64::from(tenth) / 10.0;
                    let run = Driven::run(&Loop {
                        goes: vec![(goes, at, how)],
                        ended: at + 12.0,
                        ..one_slow(slow, seconds)
                    });
                    let (went, _) = run.told();
                    held += run.first().1.len();
                    sure += surely(&went[0]).len();
                }
            }
        }
        // And as a rule it knows them for its.
        assert!(sure * 2 > held, "{sure} of {held}");
    }
}
