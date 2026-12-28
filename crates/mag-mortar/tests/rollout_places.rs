//! M-2: a loop where its pool changes under it: which of its places it loses, which it is given
//! again, and which stay, its learner's among them, whose state is on its device; when an item of
//! it is done; and a copy whose results come just in time. `rollouts.rs` places such a job and
//! shows what the rules come to; each test here holds one that no other test does.

mod common;

use common::*;
use mag_by::{Backend, Change, DeviceId, Dtype, Graph, Mark, Member, Place, Record};
use mag_mortar::{Aged, Pool, TRIAL_STEPS};

/// The loop `rl`, K = 4 and a staleness of 2, its `rollout` of 2 GiB and its `learn` of 6.
fn looped() -> Graph {
    rollout_and_learn("rl", (4, 2), (2, 6))
}

fn copies(on: &[&str]) -> Place {
    Place::Copies(on.iter().map(|m| device(m, 0)).collect())
}

fn on(member: &str) -> Place {
    Place::On(device(member, 0))
}

fn places(pool: &Pool, job: &str) -> Vec<Place> {
    pool.arrangement(job).unwrap().places.clone()
}

/// The member `name`, trusted at owner, which carries `units` and no other.
fn only(name: &str, units: &[&str]) -> Member {
    Member {
        units: Some(units.iter().map(|u| unit(u)).collect()),
        ..member(name, Owner)
    }
}

/// The units a device's member carries, each with the seconds of a step there.
type Costs<'a> = &'a [(&'a str, f64)];

/// A pool of the devices `of`, one a member: its name, its GiB, and its costs.
fn pool(of: &[(&str, u64, Costs<'_>)]) -> Pool {
    let members = (of.iter())
        .map(|(name, _, costs)| only(name, &costs.iter().map(|c| c.0).collect::<Vec<_>>()))
        .collect();
    let offers = (of.iter())
        .map(|(name, gib, costs)| offer(device(name, 0), Backend::Cuda, *gib, costs))
        .collect();
    Pool::new(members, offers)
}

/// The device of the member `name` joins, of `gib` GiB and with `costs`.
fn joins(name: &str, gib: u64, costs: Costs<'_>) -> Change {
    Change::Join {
        member: Some(only(name, &costs.iter().map(|c| c.0).collect::<Vec<_>>())),
        offer: offer(device(name, 0), Backend::Cuda, gib, costs),
    }
}

fn leaves(name: &str) -> Change {
    Change::Leave {
        device: device(name, 0),
    }
}

/// `change` told at `at`, taken, with no job lost to it.
fn told(pool: &mut Pool, change: Change, at: f64) -> Record {
    let record = pool.apply(change, at).unwrap().clone();
    assert!(record.lost.is_empty(), "{:#?}", record.lost);
    record
}

/// A copy that may no longer be where it is goes alone: the learner stays, though the loop placed
/// afresh would put it elsewhere. `c`, which joins, would hold `learn` and a copy, and leave `l` to
/// another copy; `learn` is on `l`, and stays there when `a` is trusted no more.
#[test]
fn a_copy_no_longer_eligible_leaves_the_learner_where_placed_afresh_it_would_not_go() {
    let costs = [("roll", 1.0), ("learn", 0.5)];
    let mut pool = pool(&[("a", 2, &costs), ("b", 2, &costs), ("l", 6, &costs)]);
    told(&mut pool, submit_items(looped(), 400), 0.0);
    assert_eq!(places(&pool, "rl"), [copies(&["a", "b"]), on("l")]);
    told(&mut pool, joins("c", 16, &costs), 1.0);
    assert_eq!(places(&pool, "rl"), [copies(&["a", "b", "c"]), on("l")]);
    let lowered = Change::Report {
        member: member("a", Outside),
    };
    told(&mut pool, lowered, 2.0);
    assert_eq!(places(&pool, "rl"), [copies(&["b", "c"]), on("l")]);
    // The same loop, submitted to the pool as it now is.
    told(&mut pool, Change::End { job: "rl".into() }, 3.0);
    told(&mut pool, submit_items(looped(), 400), 4.0);
    assert_eq!(places(&pool, "rl"), [copies(&["b", "c", "l"]), on("c")]);
}

/// [`looped`] with a part beside it that holds no state and is not in copies: `eval`, atomic,
/// which reads the problems too and writes a result of its own.
fn evaluated() -> Graph {
    let mut g = looped();
    g.parts.push(part("eval", "eval", Mark::Atomic, 1));
    g.edges.push(edge("x", Some("eval")));
    g.edges.push(edge("eval", None));
    g.check().unwrap();
    assert!(!g.holds_state(2));
    g
}

/// Only the loss of a part that holds state ends a loop. A part on one device that holds none is
/// begun again where its member began its runners again, and placed again where its device may no
/// longer hold it or leaves, or waits for one that may; the learner and the copies are where they
/// were all along.
#[test]
fn a_part_on_one_device_with_no_state_is_lost_without_ending_the_loop() {
    let eval = [("eval", 0.1)];
    let mut pool = pool(&[
        ("a", 4, &[("roll", 1.0)]),
        ("e", 2, &eval),
        ("f", 2, &eval),
        ("l", 6, &[("learn", 0.5)]),
    ]);
    told(&mut pool, submit_items(evaluated(), 400), 0.0);
    let with = |place: Place| [copies(&["a"]), on("l"), place];
    let first = match &places(&pool, "rl")[2] {
        Place::On(d) => d.member.clone(),
        p => panic!("{p:?}"),
    };
    let second = if first == "e" { "f" } else { "e" };
    assert_eq!(places(&pool, "rl"), with(on(&first)));

    let arranged = pool.arranged("rl").unwrap();
    let differs = Change::Differs {
        member: first.clone(),
        placed: vec![mag_by::Runs {
            job: "rl".into(),
            submission: arranged,
            arrangement: arranged,
            parts: vec!["eval".into()],
        }],
        said: vec![],
    };
    let record = told(&mut pool, differs, 1.0);
    let began = mag_by::Event::Differs {
        member: first.clone(),
        began: vec!["rl".into()],
    };
    assert_eq!(record.event, began);
    assert_eq!(places(&pool, "rl"), with(on(&first)));

    let lowered = Change::Report {
        member: member(&first, Outside),
    };
    told(&mut pool, lowered, 2.0);
    assert_eq!(places(&pool, "rl"), with(on(second)));

    told(&mut pool, leaves(second), 3.0);
    assert_eq!(places(&pool, "rl"), with(Place::Waiting));
    told(&mut pool, joins("g", 2, &eval), 4.0);
    assert_eq!(places(&pool, "rl"), with(on("g")));
}

/// An item is done with the results of the parts that write one. The version `learn` gives on its
/// `version_of` edge is no item's result: a learner that writes none has its items done as their
/// rollouts are taken, and ten taken of 400 leave 390 to a move.
#[test]
fn an_item_of_a_learner_that_writes_no_result_is_done_once_its_rollout_is_taken() {
    let mut graph = looped();
    let learnt = graph.edges.pop().unwrap();
    assert_eq!((&learnt.from[..], learnt.version_of), ("learn", None));
    graph.check().unwrap();
    assert!(graph.holds_state(1));
    assert!(graph.edges.iter().any(|e| e.version_of.is_some()));
    let mut pool = pool(&[("a", 2, &[("roll", 1.0)]), ("l", 6, &[("learn", 0.5)])]);
    told(&mut pool, submit_items(graph, 400), 0.0);
    for item in 0..10 {
        let taken = Change::Result {
            job: "rl".into(),
            part: "rollout".into(),
            item,
            member: "a".into(),
            hash: format!("sha256:{item:064x}"),
            dtype: Dtype::Bf16,
            shape: vec![1],
        };
        told(&mut pool, taken, 1.0);
    }
    let record = told(&mut pool, joins("b", 2, &[("roll", 0.1)]), 2.0);
    let left: Vec<u64> = (record.candidates.iter())
        .flat_map(|c| c.moved.iter().map(|m| m.items_left))
        .collect();
    assert!(!left.is_empty(), "{record:#?}");
    assert!(left.iter().all(|&n| n == 390), "{left:?}");
}

/// A service gives up copies for what a loop lost only where there is no room beside them. The
/// loop's copies were on `a` alone, of `rollout` and of `score`, a second part that shares the
/// items. `rollout` may go onto `x` alone, where the service's copy leaves no room, and `score`
/// onto `l` alone, where there is room beside the service's copy and `learn`. The copy on `x` is
/// given up and the one on `l` stays: only a learner placed from waiting is to have its device to
/// itself, and `learn` is placed.
#[test]
fn a_loop_s_lost_copies_take_no_service_s_copy_from_beside_its_placed_learner() {
    let mut graph = looped();
    let score = part("score", "mark", Mark::Replicable, 2);
    graph.parts.push(score);
    graph.edges.push(edge("x", Some("score")));
    graph.edges.push(edge("score", None));
    graph.check().unwrap();
    let mut pool = pool(&[
        ("a", 4, &[("roll", 1.0), ("mark", 1.0)]),
        ("l", 20, &[("learn", 0.5), ("mark", 1.0), ("u", 1.0)]),
        ("x", 4, &[("roll", 1.0), ("u", 1.0)]),
        ("y", 4, &[("u", 1.0)]),
    ]);
    // `x` carries `roll`, and `l` `mark`, only once the service has copies there.
    let carries = |name: &str, units: &[&str]| Change::Report {
        member: only(name, units),
    };
    told(&mut pool, carries("x", &["u"]), 0.0);
    told(&mut pool, carries("l", &["learn", "u"]), 0.0);
    told(&mut pool, submit_items(graph, 4000), 0.0);
    let on_a = [copies(&["a"]), on("l"), copies(&["a"])];
    assert_eq!(places(&pool, "rl"), on_a);
    let serve = Change::Submit {
        graph: job(
            "serve",
            1,
            vec![input("q", Owner)],
            vec![part("s", "u", Mark::Replicable, 4)],
            vec![edge("q", Some("s")), edge("s", None)],
        ),
        stamp: Stamp::default(),
        items: vec![],
        service: true,
    };
    told(&mut pool, serve, 1.0);
    // Long past the deadline of a trial of the two on `l`: not measured, it is not judged.
    told(&mut pool, Change::Tick, 10_000.0);
    assert_eq!(places(&pool, "serve"), [copies(&["l", "x", "y"])]);
    told(&mut pool, carries("x", &["roll", "u"]), 10_001.0);
    told(&mut pool, carries("l", &["learn", "mark", "u"]), 10_002.0);
    assert_eq!(places(&pool, "rl"), on_a);
    told(&mut pool, leaves("a"), 10_003.0);
    let placed = [copies(&["x"]), on("l"), copies(&["l"])];
    assert_eq!(places(&pool, "rl"), placed);
    assert_eq!(places(&pool, "serve"), [copies(&["l", "y"])]);
}

/// A loop whose copies are all lost is running, its learner's state on its device: they are placed
/// again on what there is, though the loop then runs below the rate it needs, as it was weighed
/// against that when it was placed. The same loop with no learner placed waits for that rate.
#[test]
fn a_running_loop_below_its_need_is_given_its_lost_copies_again() {
    let mut graph = looped();
    graph.job.need.rate_per_second = Some(1.5);
    let learn = [("learn", 0.5)];
    let slow = [("roll", 1.0)];
    let mut running = pool(&[("a", 2, &[("roll", 0.5)]), ("l", 6, &learn)]);
    told(&mut running, submit_items(graph.clone(), 400), 0.0);
    assert_eq!(places(&running, "rl"), [copies(&["a"]), on("l")]);
    told(&mut running, leaves("a"), 1.0);
    assert_eq!(places(&running, "rl"), [Place::Waiting, on("l")]);
    told(&mut running, joins("c", 2, &slow), 2.0);
    assert_eq!(places(&running, "rl"), [copies(&["c"]), on("l")]);

    let mut waiting = pool(&[("c", 2, &slow), ("l", 6, &learn)]);
    told(&mut waiting, submit_items(graph, 400), 0.0);
    assert_eq!(
        places(&waiting, "rl"),
        [Place::Waiting, Place::Waiting],
        "below its need"
    );
}

/// `n` settled steps of `rl`'s `part` on `d`, each of `seconds`, the first told after `at`.
fn steps(pool: &mut Pool, part: &str, d: &DeviceId, n: u64, seconds: f64, at: &mut f64) {
    for item in 0..n {
        *at += seconds;
        let step = Change::Step {
            job: "rl".into(),
            part: part.into(),
            item,
            device: d.clone(),
            arrangement: pool.arranged("rl").unwrap(),
            seconds,
            settled: true,
            copy: 0,
            sent: 0,
            version: 0,
            seed: None,
            took: vec![],
        };
        told(pool, step, *at);
    }
}

/// A pool of `a`, `b` and `l`, whose members fetch a version of 1 MiB in the seconds given last:
/// each its name, its GiB, its costs and those seconds.
fn fetching(of: &[(&str, u64, Costs<'_>, f64)]) -> Pool {
    let members = (of.iter())
        .map(|(name, _, costs, fetch)| Member {
            fetch_bytes_per_second: Some(f64::from(1u32 << 20) / fetch),
            ..only(name, &costs.iter().map(|c| c.0).collect::<Vec<_>>())
        })
        .collect();
    let offers = (of.iter())
        .map(|(name, gib, costs, _)| offer(device(name, 0), Backend::Cuda, *gib, costs))
        .collect();
    Pool::new(members, offers)
}

/// `graph` submitted to `pool` is placed as `placed`, rated at `rate`; each part `of` names, on a
/// member's device, then tells its seconds, settled, and the loop runs. Whether nothing was late.
fn settled(
    pool: &mut Pool,
    graph: Graph,
    (placed, rate): (&[Place], f64),
    of: &[(&str, &str, f64)],
) -> bool {
    assert_eq!(graph.parts[0].weights[0].bytes, 1 << 20);
    told(pool, submit_items(graph, 4000), 0.0);
    assert_eq!(places(pool, "rl"), placed);
    let (rated, _) = pool.rate("rl").unwrap();
    assert!((rated - rate).abs() < 1e-9, "{rated}, not {rate}");
    let mut at = 0.0;
    for &(part, name, seconds) in of {
        let d = device(name, 0);
        steps(pool, part, &d, TRIAL_STEPS, seconds, &mut at);
    }
    let late = pool.late_due();
    told(pool, Change::Tick, at + 1.0);
    !late
}

/// The bound is the last moment at which a result is in time, not the first at which it is late: a
/// copy whose item and lag come to it exactly is counted, and stays once its figure settles. Every
/// figure here is a sum of powers of two, so that both sides are exact: a version of 1 MiB fetched
/// in 1 s to the coordinator and in 1 s from it to `b`, a lag of 2 s; copies of 1 s under K = 4, a
/// period of 4 / 2 = 2 s, and a learner's step of 1 s, which holds neither copy back; and a
/// staleness of 2, so a bound of 2 × 2 - 1 = 3 s, against `b`'s 1 + 2. `a`'s lag is 1.5 s. At 4 s
/// an item `b` is 0.6 s past a bound of 2 × 3.2 - 1 = 5.4, though within the two periods, and is
/// taken off.
#[test]
fn a_copy_exactly_at_its_bound_is_in_time_and_stays() {
    for (seconds, rate, stays) in [(1.0, 2.0, true), (4.0, 1.0, false)] {
        let mut pool = fetching(&[
            ("a", 2, &[("roll", 1.0)], 0.5),
            ("b", 2, &[("roll", seconds)], 1.0),
            ("l", 6, &[("learn", 1.0)], 1.0),
        ]);
        let graph = rollout_and_learn("rl", (4, 2), (2, 6));
        let both = [copies(&["a", "b"]), on("l")];
        let steps = [
            ("learn", "l", 1.0),
            ("rollout", "a", 1.0),
            ("rollout", "b", seconds),
        ];
        let in_time = settled(&mut pool, graph, (&both, rate), &steps);
        assert_eq!(in_time, stays, "`b` at {seconds} s");
        match stays {
            true => {
                assert_eq!(places(&pool, "rl"), both);
                // What the rule weighed: 1 + 1.5 + 1 and 1 + 2 + 1 of 2 × 2.
                let aged = pool.aged("rl");
                let figures: Vec<_> = (aged.iter())
                    .map(|a| {
                        (
                            &*a.device.member,
                            a.item,
                            a.lag,
                            a.learner,
                            a.period,
                            a.share(),
                        )
                    })
                    .collect();
                assert_eq!(
                    figures,
                    [
                        ("a", 1.0, 1.5, 1.0, 2.0, 0.875),
                        ("b", 1.0, 2.0, 1.0, 2.0, 1.0)
                    ]
                );
            }
            false => assert_eq!(places(&pool, "rl"), [copies(&["a"]), on("l")]),
        }
    }
}

/// Beside a learner whose steps are the whole period the bound leaves no time: whatever a copy
/// takes is past all of it, also where it takes none.
#[test]
fn a_share_of_a_bound_that_leaves_no_time_is_infinite() {
    for item in [1.0, 0.0] {
        let aged = Aged {
            part: "rollout".into(),
            device: device("l", 0),
            item,
            lag: 0.0,
            learner: 3.0,
            period: 3.0,
            stale: 2.0,
            beside: true,
        };
        assert_eq!(aged.share(), f64::INFINITY, "{item} s");
    }
}

/// What the rule weighs is told of settled figures alone, as it judges by them: none before the
/// learner's step has settled, and then of a copy whose own has, its period of those copies alone:
/// `a`'s of 1 s makes K = 4 in 4 s, and in 2 s once `b`'s has settled too.
#[test]
fn what_the_device_rule_weighs_is_told_of_settled_figures_alone() {
    let mut pool = fetching(&[
        ("a", 2, &[("roll", 1.0)], 0.5),
        ("b", 2, &[("roll", 1.0)], 1.0),
        ("l", 6, &[("learn", 1.0)], 1.0),
    ]);
    let graph = rollout_and_learn("rl", (4, 2), (2, 6));
    told(&mut pool, submit_items(graph, 4000), 0.0);
    let mut at = 0.0;
    let after = [
        ("rollout", "a", vec![]),
        ("learn", "l", vec![("a", 4.0)]),
        ("rollout", "b", vec![("a", 2.0), ("b", 2.0)]),
    ];
    for (part, member, periods) in after {
        steps(
            &mut pool,
            part,
            &device(member, 0),
            TRIAL_STEPS,
            1.0,
            &mut at,
        );
        let aged = pool.aged("rl");
        let told: Vec<_> = (aged.iter())
            .map(|a| (&*a.device.member, a.period))
            .collect();
        assert_eq!(told, periods, "after `{part}` on `{member}`");
    }
    assert_eq!(pool.aged("another"), []);
}

/// So is one beside the learner at the bound of its own, the staleness in periods less the
/// learner's step in each. Copies of 1 s on `a` and 2 s beside a step of 1 s, under K = 4: a period
/// of (4 + 1 / 2) / 1.5 = 3 s, and at a staleness of 2 a bound of 2 × (3 - 1) = 4 s, against that
/// copy's 2 s and its lag of 2. The other copy is bound to 2 × 3 - 1 = 5 s, and `a`, at 1 s and
/// 1.5 s, is within them. At 4 s an item it is 1.2 s past a bound of 2 × (3.4 - 1), and taken off.
#[test]
fn a_copy_beside_the_learner_exactly_at_its_own_bound_is_in_time_and_stays() {
    for (seconds, rate, stays) in [(2.0, 4.0 / 3.0, true), (4.0, 1.0, false)] {
        let mut pool = fetching(&[
            ("a", 2, &[("roll", 1.0)], 0.5),
            ("l", 8, &[("roll", seconds), ("learn", 1.0)], 1.0),
        ]);
        let graph = rollout_and_learn("rl", (4, 2), (2, 6));
        let both = [copies(&["a", "l"]), on("l")];
        let steps = [
            ("learn", "l", 1.0),
            ("rollout", "a", 1.0),
            ("rollout", "l", seconds),
        ];
        let in_time = settled(&mut pool, graph, (&both, rate), &steps);
        assert_eq!(in_time, stays, "beside the learner at {seconds} s");
        match stays {
            true => {
                assert_eq!(places(&pool, "rl"), both);
                // Beside the learner 2 + 2 of 2 × (3 - 1), and `a`'s 1 + 1.5 + 1 of 2 × 3.
                let aged = pool.aged("rl");
                let figures: Vec<_> = (aged.iter())
                    .map(|a| (&*a.device.member, a.beside, a.item, a.period, a.share()))
                    .collect();
                assert_eq!(
                    figures,
                    [
                        ("a", false, 1.0, 3.0, 3.5 / 6.0),
                        ("l", true, 2.0, 3.0, 1.0)
                    ]
                );
            }
            false => assert_eq!(places(&pool, "rl"), [copies(&["a"]), on("l")]),
        }
    }
}
