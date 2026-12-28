//! M-2: which of a loop's copies the device rule takes off as late ([`Removal::Late`]), which it
//! keeps and which it puts back: a loop run in virtual time over the pool, as the runtime runs
//! one, and the pool told steps one by one.

mod common;

use std::collections::BTreeSet;

use common::*;
use mag_by::{Backend, Change, DeviceId, Dtype, Graph, Mark, Member, Place, Record, Removal};
use mag_mortar::{FETCH_BYTES_PER_SECOND, Pool, TRIAL_STEPS};

/// mag-mar's `TICK_SECONDS`.
const TICK: f64 = 10.0;

/// A device a copy may run on, named by its member; `l` is the learner's.
#[derive(Clone, Copy)]
struct Roller {
    on: &'static str,
    /// An item's seconds there alone, the first and, reached evenly over the first ten minutes
    /// as a machine that heats does, the last.
    seconds: (f64, f64),
    /// The seconds its offer states, if it states any.
    stated: Option<f64>,
    /// The bytes a second its member says it fetches at, if it says so.
    fetches: Option<f64>,
}

fn roller(on: &'static str, seconds: f64, stated: Option<f64>) -> Roller {
    Roller {
        on,
        seconds: (seconds, seconds),
        stated,
        fetches: None,
    }
}

/// A loop to run: its K and staleness, its learner's step's seconds, a version's bytes, how far
/// an item's seconds are spread about their mean, and what they are drawn from.
#[derive(Clone, Copy)]
struct Loop {
    take: u32,
    stale: u32,
    learner: f64,
    version: u64,
    spread: f64,
    seed: u64,
}

struct Copy {
    device: DeviceId,
    /// The item it runs, when it began and when it ends.
    item: Option<(u64, f64, f64)>,
    /// The version it holds as the item began.
    version: u64,
    /// How many steps its runner has told.
    told: u64,
}

struct Run {
    pool: Pool,
    /// The learner's steps, and when the last ended.
    steps: (u64, f64),
    /// Each change of where the rollouts are, with its time.
    moves: Vec<(f64, Vec<String>)>,
    /// The results dropped as too old to learn from.
    stale: u64,
}

impl Run {
    /// The items learnt from a second.
    fn rate(&self, of: Loop) -> f64 {
        self.steps.0 as f64 * f64::from(of.take) / self.steps.1
    }
}

fn members_of(place: &Place) -> Vec<String> {
    match place {
        Place::Copies(on) => on.iter().map(|d| d.member.clone()).collect(),
        _ => vec![],
    }
}

fn rollouts(pool: &Pool) -> Vec<String> {
    members_of(&pool.arrangement("rl").unwrap().places[0])
}

fn told(part: &str, d: &DeviceId, item: u64, arrangement: u64, seconds: f64, nth: u64) -> Change {
    Change::Step {
        job: "rl".into(),
        part: part.into(),
        item,
        device: d.clone(),
        arrangement,
        seconds,
        settled: nth > 0,
        copy: 0,
        sent: 0,
        version: 0,
        seed: None,
        took: vec![],
    }
}

fn result(part: &str, item: u64) -> Change {
    Change::Result {
        job: "rl".into(),
        part: part.into(),
        item,
        member: "l".into(),
        hash: format!("sha256:{item:064x}"),
        dtype: Dtype::Bf16,
        shape: vec![1],
    }
}

/// The learner on `l`, which a copy fits beside where one of `rollers` is there, and a copy of the
/// rollout on each other's device, run until the learner has stepped `steps` times. As the runtime
/// has it: a copy runs one item at a time, under the version it holds as it is given it, and is
/// given one while the items out and the results not taken are fewer than K, or than the staleness
/// times K while the learner waits (`cap` in mag-mar's coordinator); its pull is heard before the
/// result it has just made, whose item is out until that comes, and the pulls held are answered
/// the one held longest first; a batch takes the oldest versions first; a copy's step is told at
/// its end, settled but for its runner's first, which takes twice as long; a move of the copies
/// begins every copy's runner again and leaves the learner's; and a tick comes 10 s after the loop
/// last ran, while the pool has one due. The copy beside the learner stands still while that
/// steps, its step told from beginning to end. A result more than the staleness of versions older
/// than the learner's is dropped, its item run again.
fn run(of: Loop, rollers: &[Roller], steps: u64) -> Run {
    let beside = rollers.iter().find(|r| r.on == "l");
    let says = |r: &Roller| r.stated.map(|s| ("roll", s));
    let member = |name: &str, fetches: Option<f64>| Member {
        fetch_bytes_per_second: fetches,
        ..member(name, Owner)
    };
    // Where an offer states a cost of the rollout the learner's states its own.
    let mut costs: Vec<(&str, f64)> = beside.iter().filter_map(|r| says(r)).collect();
    if rollers.iter().any(|r| r.stated.is_some()) {
        costs.push(("learn", of.learner));
    }
    let gib = if beside.is_some() { 8 } else { 6 };
    let mut members = vec![member("l", beside.and_then(|r| r.fetches))];
    let mut offers = vec![offer(device("l", 0), Backend::Cuda, gib, &costs)];
    for r in rollers.iter().filter(|r| r.on != "l") {
        members.push(member(r.on, r.fetches));
        let costs: Vec<_> = says(r).into_iter().collect();
        offers.push(offer(device(r.on, 0), Backend::Cuda, 2, &costs));
    }
    let mut pool = Pool::new(members, offers);
    let mut g = rollout_and_learn("rl", (of.take, of.stale), (2, 6));
    g.parts[0].weights[0].bytes = of.version;
    pool.apply(submit_items(g, 1_000_000), 0.0).unwrap();
    let mut state = of.seed;
    let mut drawn = |seconds: f64, nth: u64| {
        state = (state.wrapping_mul(6364136223846793005)).wrapping_add(1442695040888963407);
        let u = 2.0 * (state >> 40) as f64 / (1u64 << 24) as f64 - 1.0;
        seconds * (1.0 + of.spread * u) * if nth == 0 { 2.0 } else { 1.0 }
    };
    let speed = |d: &DeviceId, now: f64| {
        let (cold, hot) = rollers.iter().find(|r| r.on == d.member).unwrap().seconds;
        cold + (hot - cold) * (now / 600.0).min(1.0)
    };
    let (take, l) = (of.take as usize, device("l", 0));
    let (mut now, mut ran, mut arranged) = (0.0f64, 0.0f64, u64::MAX);
    let mut copies: Vec<Copy> = Vec::new();
    // The copies whose pull is held, the one held longest first.
    let mut held: Vec<usize> = Vec::new();
    let (mut free, mut next): (BTreeSet<u64>, u64) = (BTreeSet::new(), 0);
    // The results held, each with its version, and the one that has just been made.
    let mut made: Vec<(u64, u64)> = Vec::new();
    let mut came: Option<(u64, u64)> = None;
    // When each version was given, and its way to a copy at the rate a member states none of.
    let (mut given, lag) = (Vec::new(), 2.0 * of.version as f64 / FETCH_BYTES_PER_SECOND);
    let mut stale = 0;
    // The batch the learner steps on, when it began, and when it ends.
    let mut learning: Option<(Vec<u64>, f64, f64)> = None;
    let mut stepped = 0u64;
    let mut moves = Vec::new();
    while stepped < steps {
        let is = pool.arranged("rl").unwrap();
        if is != arranged {
            arranged = is;
            for c in copies.drain(..) {
                free.extend(c.item.map(|(i, ..)| i));
            }
            let on = rollouts(&pool);
            copies = (on.iter())
                .map(|m| Copy {
                    device: device(m, 0),
                    item: None,
                    version: 0,
                    told: 0,
                })
                .collect();
            held = (0..copies.len()).collect();
            moves.push((now, on));
        }
        // The pull of the copy that has just made a result, then the result; after each, the pulls
        // held.
        for heard in [false, true] {
            if heard {
                made.extend(came.take());
                if learning.is_none() {
                    for (item, _) in made.extract_if(.., |m| stepped - m.1 > u64::from(of.stale)) {
                        free.insert(item);
                        stale += 1;
                    }
                }
                if learning.is_none() && made.len() >= take {
                    made.sort_by_key(|m| m.1);
                    let batch: Vec<u64> = made.drain(..take).map(|m| m.0).collect();
                    for &item in &batch {
                        pool.apply(result("rollout", item), now).unwrap();
                    }
                    let seconds = drawn(of.learner, stepped);
                    learning = Some((batch, now, now + seconds));
                    for c in copies.iter_mut().filter(|c| c.device == l) {
                        if let Some((_, _, ends)) = &mut c.item {
                            *ends += seconds;
                        }
                    }
                }
            } else if came.is_none() {
                continue;
            }
            for c in std::mem::take(&mut held) {
                let running = copies.iter().filter(|c| c.item.is_some()).count();
                let out = running + usize::from(came.is_some());
                let most = take
                    * if learning.is_some() {
                        1
                    } else {
                        of.stale as usize
                    };
                if out + made.len() >= most {
                    held.push(c);
                } else {
                    let item = free.pop_first().unwrap_or_else(|| {
                        next += 1;
                        next - 1
                    });
                    let from = match &learning {
                        Some((_, _, ends)) if copies[c].device == l => *ends,
                        _ => now,
                    };
                    let seconds = drawn(speed(&copies[c].device, now), copies[c].told);
                    copies[c].item = Some((item, now, from + seconds));
                    copies[c].version = given.iter().filter(|&g| g + lag <= now).count() as u64;
                }
            }
        }
        let due =
            pool.waits_with_members() || pool.raise_due() || pool.late_due() || pool.freed_due();
        let tick = if due {
            (ran + TICK).max(now)
        } else {
            f64::INFINITY
        };
        let learnt_at = learning.as_ref().map_or(f64::INFINITY, |l| l.2);
        let (c, copy_at) = (copies.iter().enumerate())
            .map(|(n, c)| (n, c.item.map_or(f64::INFINITY, |i| i.2)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        now = tick.min(learnt_at).min(copy_at);
        assert!(now.is_finite(), "the loop stands still");
        if now == learnt_at {
            let (batch, began, _) = learning.take().unwrap();
            let step = told("learn", &l, stepped, arranged, now - began, stepped);
            pool.apply(step, now).unwrap();
            for item in batch {
                pool.apply(result("learn", item), now).unwrap();
            }
            stepped += 1;
            given.push(now);
        } else if now == copy_at {
            let (item, began, _) = copies[c].item.take().unwrap();
            let step = told(
                "rollout",
                &copies[c].device,
                item,
                arranged,
                now - began,
                copies[c].told,
            );
            pool.apply(step, now).unwrap();
            copies[c].told += 1;
            came = Some((item, copies[c].version));
            held.push(c);
        } else {
            pool.apply(Change::Tick, now).unwrap();
            ran = now;
        }
    }
    Run {
        pool,
        steps: (stepped, now),
        moves,
        stale,
    }
}

/// M-2's own three machines, their offers stating no cost as a member's first does: the learner
/// beside a copy of 4.9 s, one of 4.17 s and one of 6.1 s, or of 5.1 s that heats to 6.1 s, a
/// version of 8.7 MB, K = 4. No copy is taken off, at a staleness of 2 or of 3, from the first
/// item to the learner's hundredth step, and the loop is rated at what it runs at.
#[test]
fn the_three_machines_keep_every_copy_with_no_cost_stated() {
    for (stale, learner, last) in [
        (2, 2.5, (5.1, 6.1)),
        (2, 3.3, (6.1, 6.1)),
        (3, 2.5, (6.1, 6.1)),
        (3, 3.3, (5.1, 6.1)),
    ] {
        let of = Loop {
            take: 4,
            stale,
            learner,
            version: 8_700_000,
            spread: 0.1,
            seed: 1,
        };
        let heats = Roller {
            seconds: last,
            ..roller("m", 0.0, None)
        };
        let rollers = [roller("l", 4.9, None), roller("a", 4.17, None), heats];
        let r = run(of, &rollers, 100);
        let said = format!("s {stale}, L {learner}, {last:?}: {:?}", r.moves);
        assert_eq!(r.moves.len(), 1, "{said}");
        assert_eq!(r.moves[0].1, ["a", "l", "m"], "{said}");
        assert_eq!(r.stale, 0, "{said}");
        let (rated, ran) = (r.pool.rate("rl").unwrap().0, r.rate(of));
        assert!(
            (rated / ran - 1.0).abs() < 0.04,
            "{rated} for {ran}, {said}"
        );
    }
}

/// A copy beside the learner is rated at its own seconds, though its steps are told with the
/// learner's in them: a loop runs at what it is rated at, with that copy alone, of one step a
/// version or several, and with copies elsewhere.
#[test]
fn a_loop_with_a_copy_beside_its_learner_runs_at_what_it_is_rated_at() {
    let elsewhere = [roller("a", 4.17, Some(4.17)), roller("m", 6.1, Some(6.1))];
    for (take, seconds, learner, others) in [
        (4, 2.0, 4.0, &[][..]),
        (4, 4.9, 2.5, &[][..]),
        (2, 1.0, 5.0, &[][..]),
        (4, 4.9, 2.5, &elsewhere[..]),
    ] {
        let of = Loop {
            take,
            stale: 3,
            learner,
            version: 1 << 20,
            spread: 0.0,
            seed: 1,
        };
        let mut rollers = vec![roller("l", seconds, Some(seconds))];
        rollers.extend(others);
        let r = run(of, &rollers, 200);
        let (rated, ran) = (r.pool.rate("rl").unwrap().0, r.rate(of));
        assert!(
            (rated / ran - 1.0).abs() < 0.02,
            "K {take}, {seconds} s beside {learner} s: {rated} for {ran}"
        );
    }
}

/// The copy beside the learner has what the learner's steps leave of the staleness: of 3 s beside a
/// step of 4 s, with four copies of 2 s elsewhere and K = 4, a period is 4.3 s, and leaves it 0.3
/// s. Within the others' bound, two periods less the step, it is past its own and is taken off:
/// kept, it holds one of the K places through steps of the learner's, half its results come too
/// old, and the loop runs at 0.8 items a second for 1. At a staleness of 3 the learner's steps
/// take as large a part of each period: it has 0.9 s, and not the 4.9 s that three periods less
/// two steps are.
#[test]
fn a_copy_the_learner_leaves_no_time_is_late_within_the_others_bound() {
    for stale in [2, 3] {
        let of = Loop {
            take: 4,
            stale,
            learner: 4.0,
            version: 1 << 20,
            spread: 0.1,
            seed: 1,
        };
        let mut rollers = vec![roller("l", 3.0, None)];
        rollers.extend(["m", "n", "o", "p"].map(|m| roller(m, 2.0, None)));
        let r = run(of, &rollers, 200);
        let left = rollouts(&r.pool);
        assert_eq!(left, ["m", "n", "o", "p"], "stale {stale}: {:?}", r.moves);
        assert_eq!(r.moves.len(), 2, "stale {stale}: {:?}", r.moves);
        // Four of 2 s make K in a step, which is then the period, 1 item a second, but for the
        // steps before the copy is taken off.
        let rate = r.rate(of);
        assert!(rate > 0.9, "stale {stale}: {rate} items a second");
    }
}

// The pool told steps one by one.

fn on(member: &str) -> Place {
    Place::On(device(member, 0))
}

/// `l` of 6 GiB, the learner's alone, a step of `learner` s; one device of 2 GiB a rollout, its
/// offer stating its seconds.
fn rated(learner: f64, rollers: &[(&str, f64)]) -> Pool {
    let mut members = vec![member("l", Owner)];
    let mut offers = vec![offer(
        device("l", 0),
        Backend::Cuda,
        6,
        &[("learn", learner)],
    )];
    for &(m, seconds) in rollers {
        members.push(member(m, Owner));
        offers.push(offer(device(m, 0), Backend::Cuda, 2, &[("roll", seconds)]));
    }
    Pool::new(members, offers)
}

/// The loop, of K and a staleness.
fn looped(take: u32, stale: u32) -> Graph {
    rollout_and_learn("rl", (take, stale), (2, 6))
}

/// A step of `part` of `job` on `d` that ends at `at`, settled.
fn step(pool: &mut Pool, (job, part): (&str, &str), d: &str, item: u64, s: f64, at: f64) -> Record {
    let step = Change::Step {
        job: job.into(),
        part: part.into(),
        item,
        device: device(d, 0),
        arrangement: pool.arranged(job).unwrap(),
        seconds: s,
        settled: true,
        copy: 0,
        sent: 0,
        version: 0,
        seed: None,
        took: vec![],
    };
    pool.apply(step, at).unwrap().clone()
}

const LEARN: (&str, &str) = ("rl", "learn");
const ROLL: (&str, &str) = ("rl", "rollout");

/// Tells [`TRIAL_STEPS`] steps of the learner's and of each rollout, a device after another.
fn settle(pool: &mut Pool, learner: f64, rollers: &[(&str, f64)], at: &mut f64) {
    for i in 0..TRIAL_STEPS {
        *at += learner;
        step(pool, LEARN, "l", i, learner, *at);
        for (n, &(m, seconds)) in rollers.iter().enumerate() {
            *at += seconds;
            step(pool, ROLL, m, 1000 * (n as u64 + 1) + i, seconds, *at);
        }
    }
}

/// `n` ticks: how many of them found one due, and in how many the rollouts moved.
fn ticks(pool: &mut Pool, n: u64, at: &mut f64) -> (u64, u64) {
    let (mut due, mut moved) = (0, 0);
    for _ in 0..n {
        *at += TICK;
        let before = rollouts(pool);
        due += u64::from(pool.late_due());
        pool.apply(Change::Tick, *at).unwrap();
        moved += u64::from(rollouts(pool) != before);
    }
    (due, moved)
}

/// The members left out as late, first, in every candidate of a record.
fn late(record: &Record) -> Vec<&str> {
    (record.candidates[0].left_out.iter())
        .filter_map(|(_, why)| match why {
            Removal::Late { device, .. } => Some(device.member.as_str()),
            _ => None,
        })
        .collect()
}

/// The last copy stays whatever its figure: placed at the offers' figures or a slow member's, and
/// kept once its own are settled past the bound, which its version's lag alone can put it: the
/// period is no shorter than its item. A loop with none would hold its learner's device and wait
/// for ever.
#[test]
fn the_last_copy_is_placed_and_stays_past_the_bound() {
    for stated in [1.0, 0.4] {
        let mut pool = rated(0.5, &[("a", stated)]);
        pool.apply(submit_items(looped(1, 2), 400), 0.0).unwrap();
        assert_eq!(rollouts(&pool), ["a"], "an item of {stated} s");
        let mut at = 0.0;
        settle(&mut pool, 0.5, &[("a", 1.0)], &mut at);
        assert_eq!(ticks(&mut pool, 20, &mut at), (0, 0));
        assert_eq!(rollouts(&pool), ["a"]);
    }

    // Versions of 300 MB to members that fetch 20 MB/s: a lag of 30 s for an item of 3 s, where
    // two periods of 12 s less the learner's step are 23.5 s.
    let mut pool = rated(0.5, &[("a", 3.0)]);
    for m in ["l", "a"] {
        let slow = Member {
            fetch_bytes_per_second: Some(20e6),
            ..member(m, Owner)
        };
        let costs = if m == "l" {
            ("learn", 0.5)
        } else {
            ("roll", 3.0)
        };
        let gib = if m == "l" { 6 } else { 2 };
        pool.join(
            Some(slow),
            offer(device(m, 0), Backend::Cuda, gib, &[costs]),
            0.0,
        )
        .unwrap();
    }
    let mut g = looped(4, 2);
    g.parts[0].weights[0].bytes = 300_000_000;
    pool.apply(submit_items(g, 400), 0.0).unwrap();
    assert_eq!(rollouts(&pool), ["a"]);
    let mut at = 0.0;
    settle(&mut pool, 0.5, &[("a", 3.0)], &mut at);
    let aged = pool.aged("rl");
    assert!(aged[0].share() > 1.0, "past the bound: {aged:?}");
    assert_eq!(ticks(&mut pool, 20, &mut at), (0, 0));
    assert_eq!(rollouts(&pool), ["a"]);

    // Two copies, both past the bound: the slower goes, the other stays.
    let mut pool = rated(0.5, &[("a", 1.0), ("b", 1.0)]);
    pool.apply(submit_items(looped(1, 2), 400), 0.0).unwrap();
    let mut at = 0.0;
    settle(&mut pool, 0.5, &[("a", 1.2), ("b", 1.5)], &mut at);
    assert_eq!(ticks(&mut pool, 20, &mut at), (1, 1));
    assert_eq!(rollouts(&pool), ["a"]);
}

/// Of two copies past the rule, the one further past its own bound is the first left out, and what
/// it took from the period is not held against the other, though that one's item is the longer.
/// Under K = 4 and a staleness of 2, a step of 1 s, and copies of 1 s on `a`, 5.5 s on `b` and 5.1
/// s beside the learner, a period is 3.05 s: `b` is 0.4 s past 2 × 3.05 - 1, and the copy beside
/// the learner 1 s past 2 × (3.05 - 1). Without that one a period is 3.38 s, and `b` is within 5.77
/// s.
#[test]
fn the_copy_furthest_past_its_own_bound_is_the_first_left_out() {
    let mut pool = Pool::new(
        ["l", "a", "b"].map(|m| member(m, Owner)).to_vec(),
        vec![
            offer(
                device("l", 0),
                Backend::Cuda,
                8,
                &[("roll", 1.0), ("learn", 1.0)],
            ),
            offer(device("a", 0), Backend::Cuda, 2, &[("roll", 1.0)]),
            offer(device("b", 0), Backend::Cuda, 2, &[("roll", 1.0)]),
        ],
    );
    pool.apply(submit_items(looped(4, 2), 4000), 0.0).unwrap();
    assert_eq!(rollouts(&pool), ["a", "b", "l"]);
    let mut at = 0.0;
    // The learner's figure settles last, and nothing is late before it.
    for (n, (m, seconds)) in [("a", 1.0), ("b", 5.5), ("l", 5.1)].into_iter().enumerate() {
        for i in 0..TRIAL_STEPS {
            at += seconds;
            step(&mut pool, ROLL, m, 1000 * (n as u64 + 1) + i, seconds, at);
        }
    }
    assert_eq!(ticks(&mut pool, 3, &mut at), (0, 0));
    for i in 0..TRIAL_STEPS {
        at += 1.0;
        step(&mut pool, LEARN, "l", i, 1.0, at);
    }
    let shares = |pool: &Pool| -> Vec<(String, bool)> {
        (pool.aged("rl").iter())
            .map(|a| (a.device.member.clone(), a.share() > 1.0))
            .collect()
    };
    let late_alone = [("a", false), ("b", false), ("l", true)].map(|(m, l)| (m.to_string(), l));
    assert_eq!(shares(&pool), late_alone);
    at += TICK;
    let record = pool.apply(Change::Tick, at).unwrap().clone();
    assert_eq!(late(&record), ["l"]);
    assert_eq!(rollouts(&pool), ["a", "b"]);
    assert_eq!(ticks(&mut pool, 20, &mut at), (0, 0));
}

/// A copy is not late against a figure that has not settled: not another copy's, whose offer says
/// 0.2 s where it takes 2.5 s, nor a twin's that has told no step, nor the learner's.
#[test]
fn a_copy_is_judged_late_against_settled_figures_alone() {
    for (first, stated, takes) in [(1.0, 0.2, 2.5), (3.5, 1.0, 3.5)] {
        let mut pool = rated(0.1, &[("a", 1.0)]);
        pool.apply(submit_items(looped(4, 2), 4000), 0.0).unwrap();
        let mut at = 0.0;
        settle(&mut pool, 0.1, &[("a", first)], &mut at);
        let joined = offer(device("b", 0), Backend::Cuda, 2, &[("roll", stated)]);
        pool.join(Some(member("b", Owner)), joined, at).unwrap();
        assert_eq!(rollouts(&pool), ["a", "b"], "`b` said to take {stated} s");
        assert_eq!(ticks(&mut pool, 20, &mut at), (0, 0));
        settle(&mut pool, 0.1, &[("a", first), ("b", takes)], &mut at);
        assert_eq!(ticks(&mut pool, 20, &mut at), (0, 0));
        assert_eq!(rollouts(&pool), ["a", "b"], "`b` measured at {takes} s");
    }

    // The learner's step is said to take 0.1 s and takes 5 s: the period is 5 s and not 1.6 s,
    // two of which less the step `b` would be past.
    let two = [("a", 1.0), ("b", 3.5)];
    let mut pool = rated(0.1, &two);
    pool.apply(submit_items(looped(2, 2), 4000), 0.0).unwrap();
    let mut at = 0.0;
    for i in 0..TRIAL_STEPS {
        for (n, (m, seconds)) in two.into_iter().enumerate() {
            at += seconds;
            step(&mut pool, ROLL, m, 1000 * (n as u64 + 1) + i, seconds, at);
        }
    }
    assert_eq!(ticks(&mut pool, 3, &mut at), (0, 0));
    settle(&mut pool, 5.0, &two, &mut at);
    assert_eq!(ticks(&mut pool, 3, &mut at), (0, 0));
    assert_eq!(rollouts(&pool), ["a", "b"]);
}

/// A copy taken off as late beside faster ones is weighed again once they have left and the rule
/// would count it: of 2.5 s beside three of 1 s it is late, and beside one of them it is not. The
/// timer runs for it once, and neither before they leave nor after it is back.
#[test]
fn a_late_copy_comes_back_once_the_rule_would_count_it() {
    let four = [("a", 2.5), ("b", 1.0), ("c", 1.0), ("d", 1.0)];
    let mut pool = rated(0.1, &four);
    pool.apply(submit_items(looped(4, 2), 1_000_000), 0.0)
        .unwrap();
    let mut at = 0.0;
    settle(&mut pool, 0.1, &four, &mut at);
    at += TICK;
    assert_eq!(late(pool.apply(Change::Tick, at).unwrap()), ["a"]);
    assert_eq!(rollouts(&pool), ["b", "c", "d"]);
    assert_eq!(ticks(&mut pool, 20, &mut at), (0, 0));
    for m in ["b", "c"] {
        at += TICK;
        let device = device(m, 0);
        pool.apply(Change::Leave { device }, at).unwrap();
    }
    let (due, _) = ticks(&mut pool, 20, &mut at);
    assert!(due <= 1, "{due} ticks");
    assert_eq!(rollouts(&pool), ["a", "d"]);
    settle(&mut pool, 0.1, &[("a", 2.5), ("d", 1.0)], &mut at);
    assert_eq!(ticks(&mut pool, 20, &mut at), (0, 0));
    assert_eq!(rollouts(&pool), ["a", "d"]);
}

/// A figure that moves by steps told alone, no device coming or going, brings a late copy back on
/// the timer, and does not take it off again before it has run: of 2.5 s beside one of 0.2 s it is
/// late, and with that one's mean past 0.38 s it is not. That mean back at 0.23 s, the rule would
/// have the copy off at once; it runs its [`TRIAL_STEPS`] steps first, so that figures that go to
/// and fro move it no faster than that.
#[test]
fn a_figure_that_moves_brings_a_late_copy_back_for_its_settled_steps_at_least() {
    let two = [("a", 2.5), ("b", 0.2)];
    let mut pool = rated(0.1, &two);
    pool.apply(submit_items(looped(4, 2), 1_000_000), 0.0)
        .unwrap();
    let mut at = 0.0;
    settle(&mut pool, 0.1, &two, &mut at);
    assert_eq!(ticks(&mut pool, 5, &mut at), (1, 1));
    assert_eq!(rollouts(&pool), ["b"]);
    let mut item = 10_000;
    let mut told = |pool: &mut Pool, m: &str, n: u64, seconds: f64, at: &mut f64| {
        for _ in 0..n {
            *at += seconds;
            item += 1;
            step(pool, ROLL, m, item, seconds, *at);
        }
    };
    // Eight steps of 0.2 s and eight of 0.9 s: 0.55 s.
    told(&mut pool, "b", TRIAL_STEPS, 0.9, &mut at);
    assert_eq!(rollouts(&pool), ["b"], "no step runs the loop");
    assert_eq!(ticks(&mut pool, 5, &mut at), (1, 1));
    assert_eq!(rollouts(&pool), ["a", "b"]);

    // Forty of 0.1 s beside them: 0.23 s.
    told(&mut pool, "b", 5 * TRIAL_STEPS, 0.1, &mut at);
    assert_eq!(ticks(&mut pool, 5, &mut at), (0, 0), "`a` has told no step");
    told(&mut pool, "a", TRIAL_STEPS - 1, 2.5, &mut at);
    assert_eq!(ticks(&mut pool, 5, &mut at), (0, 0), "nor its eighth");
    told(&mut pool, "a", 1, 2.5, &mut at);
    assert_eq!(ticks(&mut pool, 5, &mut at), (1, 1));
    assert_eq!(rollouts(&pool), ["b"]);
}

/// A plain job of one part, unit `o`, held to one member.
fn other(on: &str) -> Graph {
    let part = pinned(
        part("p", "o", Mark::Atomic, 1),
        mag_by::Pin::Member(on.into()),
    );
    let edges = vec![edge("y", Some("p")), edge("p", None)];
    job("o", 1, vec![input("y", Owner)], vec![part], edges)
}

/// What a device takes beside another job's part is no figure of the part alone. A copy measured
/// at 4 s beside `o` is late once a third device joins, and is taken off; `o` ends, and it runs
/// there again, its own figure not known to break the rule.
#[test]
fn a_copy_late_beside_another_job_comes_back_when_that_job_ends() {
    let costs = [("roll", 1.0), ("o", 1.0)];
    let on_l = [("learn", 0.1)];
    let mut pool = Pool::new(
        vec![member("l", Owner), member("a", Owner), member("b", Owner)],
        vec![
            offer(device("l", 0), Backend::Cuda, 6, &on_l),
            offer(device("a", 0), Backend::Cuda, 3, &costs),
            offer(device("b", 0), Backend::Cuda, 2, &costs),
        ],
    );
    pool.apply(submit_items(other("a"), 100_000), 0.0).unwrap();
    let mut g = looped(4, 2);
    g.job.priority = 100;
    pool.apply(submit_items(g, 100_000), 0.0).unwrap();
    assert_eq!(rollouts(&pool), ["a", "b"]);
    let mut at = 0.0;
    let beside = |pool: &mut Pool, steps: u64, at: &mut f64| {
        for i in 0..steps {
            *at += 1.0;
            step(pool, LEARN, "l", i, 0.1, *at);
            step(pool, ROLL, "b", 2000 + i, 1.0, *at);
            step(pool, ("o", "p"), "a", i, 2.0, *at);
            *at += 3.0;
            step(pool, ROLL, "a", 1000 + i, 4.0, *at);
        }
    };
    beside(&mut pool, 4 * TRIAL_STEPS, &mut at);
    let third = offer(device("c", 0), Backend::Cuda, 2, &costs);
    pool.join(Some(member("c", Owner)), third, at).unwrap();
    assert_eq!(rollouts(&pool), ["a", "b", "c"]);
    beside(&mut pool, 4 * TRIAL_STEPS, &mut at);
    for i in 0..TRIAL_STEPS {
        at += 1.0;
        step(&mut pool, ROLL, "c", 3000 + i, 1.0, at);
    }
    ticks(&mut pool, 1, &mut at);
    assert_eq!(rollouts(&pool), ["b", "c"]);
    pool.end("o", at).unwrap();
    ticks(&mut pool, 3, &mut at);
    assert_eq!(rollouts(&pool), ["a", "b", "c"]);
}

/// A loop whose copy, or whose learner, has another job's part tried beside it is rated as a job of
/// one part there is: at half before a step is told, each taking its turn, at a third once steps
/// are measured of three times the seconds, and the other job is sent back.
#[test]
fn a_loop_beside_another_job_is_rated_at_what_the_two_take_there() {
    // The part beside `o`, on which device, the learner's step's and an item's seconds; for the
    // learner's, its step is the period, of four copies of 4 s.
    for (shares, d, learner, seconds) in [(ROLL, "a", 0.1, 1.0), (LEARN, "l", 4.0, 4.0)] {
        let costs = [("learn", learner), ("roll", seconds), ("o", seconds)];
        let elsewhere: &[&str] = if d == "a" {
            &["a"]
        } else {
            &["a", "b", "c", "e"]
        };
        let room = |m: &str, gib: u64| if m == d { gib + 1 } else { gib };
        let mut members = vec![member("l", Owner)];
        let mut offers = vec![offer(device("l", 0), Backend::Cuda, room("l", 6), &costs)];
        for m in elsewhere {
            members.push(member(m, Owner));
            offers.push(offer(device(m, 0), Backend::Cuda, room(m, 2), &costs));
        }
        let mut pool = Pool::new(members, offers);
        pool.apply(submit_items(looped(4, 3), 100_000), 0.0)
            .unwrap();
        assert_eq!(rollouts(&pool), elsewhere);
        let mut at = 0.0;
        let all: Vec<(&str, f64)> = elsewhere.iter().map(|m| (*m, seconds)).collect();
        settle(&mut pool, learner, &all, &mut at);
        let alone = pool.rate("rl").unwrap().0;
        pool.apply(submit_items(other(d), 100_000), at).unwrap();
        assert_eq!(pool.arrangement("o").unwrap().places, [on(d)]);
        let before = pool.rate("rl").unwrap().0;
        assert!(
            (before / alone - 0.5).abs() < 0.01,
            "{shares:?}: {before} of {alone}"
        );
        let trial = (0..200u64).find_map(|k| {
            at += 3.0 * seconds;
            let a = step(&mut pool, shares, d, 9000 + k, 3.0 * seconds, at);
            at += 3.0 * seconds;
            let b = step(&mut pool, ("o", "p"), d, k, 3.0 * seconds, at);
            a.trials.first().or(b.trials.first()).cloned()
        });
        let trial = trial.expect("the trial ends");
        let shared = trial.slowed[0].rate_shared.unwrap();
        assert!(
            (shared / alone - 1.0 / 3.0).abs() < 0.01,
            "{shares:?}: {shared} of {alone}"
        );
        assert!(trial.went_back, "{shares:?}");
    }
}

/// The learner's step is taken off a copy's beside it where it lies within it, and only there. An
/// item of 2 s and a step of 4 s, K = 4, are 12 s a version, 1/3 of an item a second: whether the
/// copy began an item as the learner's step did, and was told 6 s, or stood idle through it, and
/// was told 2 s; and however long the learner stepped with no copy beside it.
#[test]
fn only_the_learner_s_steps_within_a_copy_s_own_are_taken_off_it() {
    for idle in [false, true] {
        let of = Loop {
            take: 4,
            stale: 3,
            learner: 4.0,
            version: 1 << 20,
            spread: 0.0,
            seed: 1,
        };
        let mut pool = run(of, &[roller("l", 2.0, None)], 1).pool;
        let mut at = 1000.0;
        for i in 0..10 {
            for n in 0..4 {
                let within = if n == 0 && !idle { 4.0 } else { 0.0 };
                if n == 0 {
                    at += 4.0;
                    step(&mut pool, LEARN, "l", i, 4.0, at);
                }
                at += 2.0;
                step(&mut pool, ROLL, "l", 100 + 4 * i + n, 2.0 + within, at);
            }
        }
        let (rate, _) = pool.rate("rl").unwrap();
        assert!((rate * 3.0 - 1.0).abs() < 0.03, "idle {idle}: {rate}");
    }
}
