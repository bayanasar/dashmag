//! M-2: which of a loop's copies the device rule takes off as late ([`Removal::Late`]), which it
//! keeps and which it puts back, the pool told steps one by one.

mod common;

use common::*;
use mag_by::{Backend, Change, Graph, Member, Place, Record, Removal};
use mag_mortar::{Pool, TRIAL_STEPS};

/// mag-mar's `TICK_SECONDS`.
const TICK: f64 = 10.0;

fn members_of(place: &Place) -> Vec<String> {
    match place {
        Place::Copies(on) => on.iter().map(|d| d.member.clone()).collect(),
        _ => vec![],
    }
}

fn rollouts(pool: &Pool) -> Vec<String> {
    members_of(&pool.arrangement("rl").unwrap().places[0])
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
/// kept once its own are settled past the bound. A loop with none would hold its learner's device
/// and wait for ever.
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

    // Versions of 100 MB to members that fetch 20 MB/s: a lag of 10 s for an item of 3 s.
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
    g.parts[0].weights[0].bytes = 100_000_000;
    pool.apply(submit_items(g, 400), 0.0).unwrap();
    assert_eq!(rollouts(&pool), ["a"]);

    // Two copies, both past the bound: the slower goes, the other stays.
    let mut pool = rated(0.5, &[("a", 1.0), ("b", 1.0)]);
    pool.apply(submit_items(looped(1, 2), 400), 0.0).unwrap();
    let mut at = 0.0;
    settle(&mut pool, 0.5, &[("a", 1.2), ("b", 1.5)], &mut at);
    assert_eq!(ticks(&mut pool, 20, &mut at), (1, 1));
    assert_eq!(rollouts(&pool), ["a"]);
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

    // The learner's step is said to take 0.1 s and takes 3 s: the period is 3 s and not 1.3 s.
    let two = [("a", 1.0), ("b", 2.0)];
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
    settle(&mut pool, 3.0, &two, &mut at);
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
