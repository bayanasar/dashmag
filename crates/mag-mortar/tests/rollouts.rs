//! M-2: a loop, the copies of a replicable part `rollout` feeding an atomic `learn` that takes K
//! of their results a step ([`mag_by::Edge::take`]), holds state and gives the next version of
//! `rollout`'s adapter. State is the part's: the rules M-6.4 gave a job with state hold for
//! `learn`'s place, and `rollout`'s copies are placed, spread, raised and placed again as any
//! copies are.

mod common;

use common::*;
use mag_by::{Backend, Blob, Change, Dtype, Edge, Graph, Mark, Place, Record, Removal, VersionOf};
use mag_mortar::{ChangeError, Pool, SHARE_STEPS, TRIAL_STEPS};

/// The loop's graph: `rollout`, replicable, of the unit `roll` and `roll_gib` GiB, its items the
/// problems of `x`, with an adapter of 1 MiB; `learn`, atomic, of the unit `learn` and
/// `learn_gib` GiB, which takes `take` of `rollout`'s results a step, at most `stale` versions
/// old, has its state edge, gives the next version of the adapter, and writes a result for each
/// item it takes.
fn rollout_and_learn(
    name: &str,
    (take, stale): (u32, u32),
    (roll_gib, learn_gib): (u64, u64),
) -> Graph {
    let mut rollout = part("rollout", "roll", Mark::Replicable, roll_gib);
    rollout.weights.push(Blob {
        hash: "adapter-0".into(),
        bytes: 1 << 20,
        keep: Outside,
    });
    let whole = |from: &str| Edge {
        dtype: Dtype::Bytes,
        bytes: 0,
        ..edge(from, None)
    };
    let mut g = job(
        name,
        1,
        vec![input("x", Owner)],
        vec![rollout, part("learn", "learn", Mark::Atomic, learn_gib)],
        vec![
            edge("x", Some("rollout")),
            Edge {
                take: Some(take),
                stale: Some(stale),
                ..edge("rollout", Some("learn"))
            },
            whole("learn"),
            Edge {
                version_of: Some(VersionOf {
                    part: "rollout".into(),
                    blob: 0,
                }),
                ..whole("learn")
            },
            edge("learn", None),
        ],
    );
    g.job.seed = Some(7);
    g.check().unwrap();
    assert!(g.holds_state(1) && !g.holds_state(0));
    g
}

/// [`rollout_and_learn`] with K = 4, a staleness of 2, `rollout` of 2 GiB and `learn` of 6.
fn looped(name: &str) -> Graph {
    rollout_and_learn(name, (4, 2), (2, 6))
}

/// The costs of every device: a rollout 1 s, a learner's step 0.5 s, and `u` 0.01 s.
const COSTS: [(&str, f64); 3] = [("roll", 1.0), ("learn", 0.5), ("u", 0.01)];

/// A pool of the members `l`, of 6 GiB, which only `learn` fits, and each of `copies`, of 2 GiB,
/// which only a copy of `rollout` fits; one device each.
fn pool(copies: &[&str]) -> Pool {
    let mut members = vec![member("l", Owner)];
    let mut offers = vec![offer(device("l", 0), Backend::Cuda, 6, &COSTS)];
    for m in copies {
        members.push(member(m, Owner));
        offers.push(offer(device(m, 0), Backend::Cuda, 2, &COSTS));
    }
    Pool::new(members, offers)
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

/// A job of one atomic part `p` of the unit `u`, of `gib` GiB, with 100 items.
fn other(name: &str, gib: u64) -> Change {
    submit_items(
        job(
            name,
            1,
            vec![input("y", Owner)],
            vec![part("p", "u", Mark::Atomic, gib)],
            vec![edge("y", Some("p")), edge("p", None)],
        ),
        100,
    )
}

#[test]
fn the_learner_goes_on_one_device_and_the_rollouts_on_every_other_that_holds_one() {
    let mut pool = pool(&["a", "b"]);
    pool.apply(submit_items(looped("rl"), 400), 0.0).unwrap();
    assert_eq!(places(&pool, "rl"), [copies(&["a", "b"]), on("l")]);
}

/// A job with a learner has an end, where its state is written: submitted with no items, or as a
/// service, it is refused, as a training job is.
#[test]
fn a_job_with_a_learner_is_submitted_with_its_items() {
    let mut pool = pool(&["a"]);
    let err = pool
        .submit(looped("rl"), Stamp::default(), 0.0)
        .unwrap_err();
    assert_eq!(err, ChangeError::StatefulWithoutEnd { job: "rl".into() });
    let mut served = submit_items(looped("rl"), 400);
    if let Change::Submit { service, .. } = &mut served {
        *service = true;
    }
    let err = pool.apply(served, 0.0).unwrap_err();
    assert_eq!(err, ChangeError::StatefulWithoutEnd { job: "rl".into() });
}

/// A device that holds a copy of `rollout` leaves: the job runs on, `learn` where it was and
/// `rollout` on its other copies, and nothing is lost. The ledger replays to the same.
#[test]
fn a_lost_rollout_copy_leaves_the_learner_where_it_is() {
    let mut pool = pool(&["a", "b"]);
    pool.apply(submit_items(looped("rl"), 400), 0.0).unwrap();
    let record = pool
        .apply(
            Change::Leave {
                device: device("a", 0),
            },
            1.0,
        )
        .unwrap()
        .clone();
    assert!(record.lost.is_empty(), "{record:#?}");
    assert_eq!(places(&pool, "rl"), [copies(&["b"]), on("l")]);
    assert_eq!(Pool::replay(pool.ledger()).unwrap().ledger(), pool.ledger());
}

/// The last copy of `rollout` lost, the part waits, `learn` on its device; a device that joins
/// then takes a copy, and `learn` is where it was.
#[test]
fn the_last_rollout_copy_lost_is_placed_again_around_the_learner() {
    let mut pool = pool(&["a"]);
    pool.apply(submit_items(looped("rl"), 400), 0.0).unwrap();
    let record = pool
        .apply(
            Change::Leave {
                device: device("a", 0),
            },
            1.0,
        )
        .unwrap()
        .clone();
    assert!(record.lost.is_empty(), "{record:#?}");
    assert_eq!(places(&pool, "rl"), [Place::Waiting, on("l")]);
    // A device of 16 GiB, which `learn` would fit too, joins: only a copy goes there.
    pool.join(
        Some(member("c", Owner)),
        offer(device("c", 0), Backend::Cuda, 16, &COSTS),
        2.0,
    )
    .unwrap();
    assert_eq!(places(&pool, "rl"), [copies(&["c"]), on("l")]);
    assert_eq!(Pool::replay(pool.ledger()).unwrap().ledger(), pool.ledger());
}

/// The learner's device leaves: its state goes with it, and the job ends as failed in that
/// change, its failure `learn`'s.
#[test]
fn a_lost_learner_place_ends_the_job() {
    let mut pool = pool(&["a", "b"]);
    pool.apply(submit_items(looped("rl"), 400), 0.0).unwrap();
    let record = pool
        .apply(
            Change::Leave {
                device: device("l", 0),
            },
            1.0,
        )
        .unwrap()
        .clone();
    let [lost] = &record.lost[..] else {
        panic!("{record:#?}")
    };
    assert_eq!(
        (lost.job.as_str(), lost.failure.part.as_str()),
        ("rl", "learn")
    );
    assert!(pool.arrangement("rl").is_none());
}

/// A report that leaves a copy of `rollout` where it may not be takes that copy off alone; one
/// that leaves `learn` where it may not be ends the job.
#[test]
fn an_ineligible_rollout_copy_is_taken_off_and_an_ineligible_learner_ends_the_job() {
    let mut pool = pool(&["a", "b"]);
    pool.apply(submit_items(looped("rl"), 400), 0.0).unwrap();
    let report = |name: &str| Change::Report {
        member: member(name, Outside),
    };
    let record = pool.apply(report("a"), 1.0).unwrap().clone();
    assert!(record.lost.is_empty(), "{record:#?}");
    assert_eq!(places(&pool, "rl"), [copies(&["b"]), on("l")]);
    let record = pool.apply(report("l"), 2.0).unwrap().clone();
    let [lost] = &record.lost[..] else {
        panic!("{record:#?}")
    };
    assert_eq!(lost.failure.part, "learn");
    assert!(lost.failure.reason.ends_with("cannot be moved"));
    assert!(pool.arrangement("rl").is_none());
}

fn differs(pool: &mut Pool, member: &str, parts: &[&str], at: f64) -> Record {
    let arranged = pool.arranged("rl").unwrap();
    pool.apply(
        Change::Differs {
            member: member.into(),
            placed: vec![mag_by::Runs {
                job: "rl".into(),
                submission: arranged,
                arrangement: arranged,
                parts: parts.iter().map(|p| p.to_string()).collect(),
            }],
            said: vec![],
        },
        at,
    )
    .unwrap()
    .clone()
}

/// A member that begins its runners again where only copies of `rollout` run has lost nothing the
/// job cannot run again: the job is among those begun again. One where `learn` runs has lost its
/// state, and the job ends.
#[test]
fn a_member_that_held_only_rollouts_begins_them_again_and_the_learner_s_ends_the_job() {
    let mut pool = pool(&["a", "b"]);
    pool.apply(submit_items(looped("rl"), 400), 0.0).unwrap();
    let record = differs(&mut pool, "a", &["rollout"], 1.0);
    assert!(record.lost.is_empty(), "{record:#?}");
    assert_eq!(
        record.event,
        mag_by::Event::Differs {
            member: "a".into(),
            began: vec!["rl".into()],
        }
    );
    let record = differs(&mut pool, "l", &["learn"], 2.0);
    let [lost] = &record.lost[..] else {
        panic!("{record:#?}")
    };
    assert_eq!(lost.failure.part, "learn");
    assert!(pool.arrangement("rl").is_none());
}

/// A device given up for a need is one that holds only copies of `rollout` before the learner's,
/// though the learner's alone holds no copy: the job would end with it.
#[test]
fn a_device_of_rollouts_alone_is_given_up_before_the_learner_s() {
    let mut pool = Pool::new(
        vec![member("l", Owner), member("a", Owner)],
        vec![
            offer(device("a", 0), Backend::Cuda, 6, &COSTS),
            offer(device("l", 0), Backend::Cuda, 6, &COSTS),
        ],
    );
    pool.apply(submit_items(looped("rl"), 400), 0.0).unwrap();
    let learner = match &places(&pool, "rl")[1] {
        Place::On(d) => d.clone(),
        p => panic!("{p:?}"),
    };
    let kind = mag_by::DeviceKind {
        memory_bytes: Some(6 << 30),
        ..Default::default()
    };
    let chosen = pool.give_up("none", &kind, 10.0, 1.0).unwrap();
    assert_ne!(chosen.device, learner, "{chosen:#?}");
    assert_eq!(chosen.ranked.last().unwrap().0, learner);
}

/// On a device's join the learner is not moved onto it, however much faster: every candidate that
/// would is removed for its state. A copy of `rollout` is added there as any copy is. The items
/// left are those without both `rollout`'s result, which counts when `learn` takes it, and
/// `learn`'s: `learn`'s version edge is no item's result.
#[test]
fn on_a_join_the_learner_stays_and_a_rollout_copy_is_added() {
    let mut pool = pool(&["a"]);
    pool.apply(submit_items(looped("rl"), 400), 0.0).unwrap();
    let result = |part: &str, item: u64| Change::Result {
        job: "rl".into(),
        part: part.into(),
        item,
        member: "l".into(),
        hash: format!("sha256:{item:064x}"),
        dtype: Dtype::Bf16,
        shape: vec![1],
    };
    // Ten items taken and learnt from, and ten more `learn` wrote a result of alone.
    for item in 0..10 {
        pool.apply(result("rollout", item), 0.5).unwrap();
        pool.apply(result("learn", item), 0.5).unwrap();
        pool.apply(result("learn", 100 + item), 0.5).unwrap();
    }
    let fast = [("roll", 0.1), ("learn", 0.05), ("u", 0.01)];
    let r = pool
        .join(
            Some(member("c", Owner)),
            offer(device("c", 0), Backend::Cuda, 16, &fast),
            1.0,
        )
        .unwrap()
        .clone();
    let stateful = Removal::Stateful { job: "rl".into() };
    let moving: Vec<_> = (r.candidates.iter())
        .filter(|c| {
            c.arrangements
                .last()
                .is_some_and(|a| a.places[1] == on("c"))
        })
        .collect();
    assert!(!moving.is_empty(), "{r:#?}");
    assert!(
        moving.iter().all(|c| c.removed.as_ref() == Some(&stateful)),
        "{r:#?}"
    );
    let left: Vec<u64> = (r.candidates.iter())
        .flat_map(|c| c.moved.iter().map(|m| m.items_left))
        .collect();
    assert!(
        !left.is_empty() && left.iter().all(|&n| n == 390),
        "{left:?}"
    );
    assert_eq!(places(&pool, "rl"), [copies(&["a", "c"]), on("l")]);
}

/// `learn` is never placed from waiting beside another job's part; its copies of `rollout` are,
/// as any copies are.
#[test]
fn the_learner_is_kept_off_another_job_s_device_and_its_rollouts_are_not() {
    let mut pool = Pool::new(
        vec![member("l", Owner), member("x", Owner)],
        vec![
            offer(device("l", 0), Backend::Cuda, 6, &COSTS),
            offer(device("x", 0), Backend::Cuda, 16, &COSTS),
        ],
    );
    pool.apply(other("o", 8), 0.0).unwrap();
    assert_eq!(places(&pool, "o"), [on("x")]);
    // Of a priority that outweighs slowing `o`: a job with state is never on a share's trial, so
    // its copies beside a running job are placed only where the summed figure scores above.
    let mut g = looped("rl");
    g.job.priority = 10;
    pool.apply(submit_items(g, 400), 1.0).unwrap();
    assert_eq!(places(&pool, "rl"), [copies(&["x"]), on("l")]);

    // With `l` too small for it, `learn` would fit only beside `o`: the job waits, and the record
    // says why.
    let mut pool = Pool::new(
        vec![member("l", Owner), member("x", Owner)],
        vec![
            offer(device("l", 0), Backend::Cuda, 2, &COSTS),
            offer(device("x", 0), Backend::Cuda, 16, &COSTS),
        ],
    );
    pool.apply(other("o", 8), 0.0).unwrap();
    let r = pool
        .apply(submit_items(looped("rl"), 400), 1.0)
        .unwrap()
        .clone();
    assert!(places(&pool, "rl").iter().all(|p| *p == Place::Waiting));
    let stateful = Removal::Stateful { job: "rl".into() };
    assert!(
        r.candidates
            .iter()
            .any(|c| c.removed.as_ref() == Some(&stateful)),
        "{r:#?}"
    );
}

/// A device another job held, once it is freed, takes a copy of `rollout`: the job spreads onto
/// it, `learn` where it was.
#[test]
fn rollouts_spread_onto_a_device_freed() {
    let mut pool = pool(&["a", "b"]);
    pool.apply(other("o", 2), 0.0).unwrap();
    let held = match &places(&pool, "o")[0] {
        Place::On(d) => d.clone(),
        p => panic!("{p:?}"),
    };
    assert_ne!(held, device("l", 0));
    pool.apply(submit_items(looped("rl"), 400), 1.0).unwrap();
    let free = if held == device("a", 0) { "b" } else { "a" };
    assert_eq!(places(&pool, "rl"), [copies(&[free]), on("l")]);
    pool.end("o", 2.0).unwrap();
    assert_eq!(places(&pool, "rl"), [copies(&["a", "b"]), on("l")]);
}

/// A step of `part` of `rl` on `device`, settled, told at `at`.
fn step(pool: &mut Pool, part: &str, device: mag_by::DeviceId, item: u64, seconds: f64, at: f64) {
    let step = Change::Step {
        job: "rl".into(),
        part: part.into(),
        item,
        device,
        arrangement: pool.arranged("rl").unwrap(),
        seconds,
        settled: true,
        copy: 0,
        sent: 0,
        version: 0,
        seed: Some(mag_by::item_seed(7, item)),
        took: vec![],
    };
    pool.apply(step, at).unwrap();
}

/// A device that holds only copies of `rollout`, measured there alone, has their count raised on
/// a tick, as any copies' is (J11): the job's state is `learn`'s, which does not move.
#[test]
fn rollout_copies_alone_on_a_device_are_raised() {
    let mut pool = Pool::new(
        vec![member("l", Owner), member("a", Owner)],
        vec![
            offer(device("l", 0), Backend::Cuda, 6, &COSTS),
            // Room for two copies, and not for `learn`.
            offer(device("a", 0), Backend::Cuda, 5, &COSTS),
        ],
    );
    pool.apply(submit_items(looped("rl"), 400), 0.0).unwrap();
    assert_eq!(places(&pool, "rl"), [copies(&["a"]), on("l")]);
    let mut at = 0.0;
    for item in 0..TRIAL_STEPS + SHARE_STEPS {
        at += 1.0;
        step(&mut pool, "rollout", device("a", 0), item, 1.0, at);
    }
    let r = pool.apply(Change::Tick, at + 0.1).unwrap().clone();
    let chosen = &r.candidates[r.chosen.expect("raised")];
    assert_eq!(chosen.removed, None);
    let counts = &pool.arrangement("rl").unwrap().counts;
    assert_eq!(counts.len(), 1, "{counts:?}");
    assert_eq!((counts[0].part, counts[0].copies), (0, 2));
    assert_eq!(places(&pool, "rl"), [copies(&["a"]), on("l")]);
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
}

/// A pool of `l`, of 6 GiB, where a learner's step takes `learner` seconds, and one device of
/// 2 GiB for each of `rollouts`, a member's name and a rollout's seconds there.
fn rated(learner: f64, rollouts: &[(&str, f64)]) -> Pool {
    let mut members = vec![member("l", Owner)];
    let mut offers = vec![offer(
        device("l", 0),
        Backend::Cuda,
        6,
        &[("learn", learner)],
    )];
    for &(m, seconds) in rollouts {
        members.push(member(m, Owner));
        offers.push(offer(device(m, 0), Backend::Cuda, 2, &[("roll", seconds)]));
    }
    Pool::new(members, offers)
}

/// The job's rate is the lesser of the copies' summed rate and K times the learner's steps a
/// second, both in items: where the copies bound it, their sum; where the learner does, K over
/// its step, not its steps alone. The chosen candidate promises it.
#[test]
fn a_loop_runs_at_the_lesser_of_its_copies_sum_and_k_times_its_learner_s_steps() {
    // Copies of 1 s and 2 s: 1.5 items a second; the learner takes 4 in 0.5 s, 8 a second.
    let mut pool = rated(0.5, &[("a", 1.0), ("b", 2.0)]);
    let record = pool
        .apply(submit_items(looped("rl"), 400), 0.0)
        .unwrap()
        .clone();
    assert_eq!(places(&pool, "rl"), [copies(&["a", "b"]), on("l")]);
    let (rate, _) = pool.rate("rl").unwrap();
    assert!(close(rate, 1.5), "{rate}");
    let promised = &record.candidates[record.chosen.unwrap()].rates;
    assert_eq!((promised[0].job.as_str(), promised[0].rate), ("rl", rate));

    // A learner's step of 4 s takes 4 items: 1 a second, under the copies' 1.5, though it steps
    // a quarter as often as a copy of 1 s.
    let mut pool = rated(4.0, &[("a", 1.0), ("b", 2.0)]);
    pool.apply(submit_items(looped("rl"), 400), 0.0).unwrap();
    let (rate, _) = pool.rate("rl").unwrap();
    assert!(close(rate, 1.0), "{rate}");
}

/// A copy on the learner's device loses the learner's share of the device's time: L of every
/// period P. With the designer's figures, copies of 4.9 s, 4.9 s beside the learner and 9.8 s,
/// a learner's step of 2.5 s and K = 4, P solves to (4 + 2.5 / 4.9) / (2 / 4.9 + 1 / 9.8), about
/// 8.84 s, and the job runs at K / P.
#[test]
fn the_copy_beside_the_learner_loses_the_learner_s_share_of_its_device() {
    let costs = |roll: f64| [("roll", roll), ("learn", 2.5)];
    let mut pool = Pool::new(
        vec![member("l", Owner), member("a", Owner), member("b", Owner)],
        vec![
            // `learn` and a copy fit here, and nowhere else does `learn`.
            offer(device("l", 0), Backend::Cuda, 8, &costs(4.9)),
            offer(device("a", 0), Backend::Cuda, 2, &costs(4.9)),
            offer(device("b", 0), Backend::Cuda, 2, &costs(9.8)),
        ],
    );
    pool.apply(submit_items(looped("rl"), 400), 0.0).unwrap();
    assert_eq!(places(&pool, "rl"), [copies(&["a", "b", "l"]), on("l")]);
    let period: f64 = (4.0 + 2.5 / 4.9) / (2.0 / 4.9 + 1.0 / 9.8);
    assert!((period - 8.84).abs() < 0.005, "{period}");
    let (rate, _) = pool.rate("rl").unwrap();
    assert!(close(rate, 4.0 / period), "{rate} against {}", 4.0 / period);
    // The copies' own rates summed, the one beside the learner losing 2.5 s of each period.
    let summed = 1.0 / 4.9 + 1.0 / 9.8 + (1.0 - 2.5 / period) / 4.9;
    assert!(close(rate, summed), "{rate} against {summed}");
}
