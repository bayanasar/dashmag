//! M-2: a loop, the copies of a replicable part `rollout` feeding an atomic `learn` that takes K
//! of their results a step ([`mag_by::Edge::take`]), holds state and gives the next version of
//! `rollout`'s adapter. State is the part's: the rules M-6.4 gave a job with state hold for
//! `learn`'s place, and `rollout`'s copies are placed, spread, raised and placed again as any
//! copies are.

mod common;

use common::*;
use mag_by::{Backend, Change, Dtype, Graph, Mark, Place, Record, Removal};
use mag_mortar::{ChangeError, Pool, SHARE_STEPS, TRIAL_STEPS};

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
    one_part(name, Mark::Atomic, gib)
}

/// [`other`], its part marked `mark`.
fn one_part(name: &str, mark: Mark, gib: u64) -> Change {
    submit_items(
        job(
            name,
            1,
            vec![input("y", Owner)],
            vec![part("p", "u", mark, gib)],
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

/// [`looped`] with its problems kept at outside, and a reward kept at owner that only `learn`
/// reads: the versions it makes of `rollout`'s adapter are kept at owner.
fn rewarded(name: &str) -> Graph {
    let mut g = looped(name);
    g.inputs[0].keep = Outside;
    g.inputs.push(input("reward", Owner));
    g.edges.push(edge("reward", Some("learn")));
    g.check().unwrap();
    g
}

/// A pool of the member `l`, of 6 GiB, which carries only `learn`'s unit, and of `copies`, each
/// of 2 GiB and trusted as it says.
fn trusted(copies: &[(&str, mag_by::Trust)]) -> Pool {
    let l = mag_by::Member {
        units: Some(vec![unit("learn")]),
        ..member("l", Owner)
    };
    let mut members = vec![l];
    let mut offers = vec![offer(device("l", 0), Backend::Cuda, 6, &COSTS)];
    for &(m, trust) in copies {
        members.push(member(m, trust));
        offers.push(offer(device(m, 0), Backend::Cuda, 2, &COSTS));
    }
    Pool::new(members, offers)
}

/// The versions a learner makes from a reward kept at owner are kept at owner, though `rollout`
/// reads nothing above outside: a device trusted below it is cut from `rollout`'s at submit,
/// and a pool that leaves `rollout` no device refuses the job.
#[test]
fn a_learner_s_local_only_input_keeps_rollout_copies_off_a_device_not_trusted_with_it() {
    let mut pool = trusted(&[("a", Owner), ("b", Outside)]);
    pool.apply(submit_items(rewarded("rl"), 400), 0.0).unwrap();
    assert_eq!(places(&pool, "rl"), [copies(&["a"]), on("l")]);
    // The same loop with the reward at outside goes on both.
    let mut graph = rewarded("open");
    graph.inputs[1].keep = Outside;
    let mut pool = trusted(&[("a", Owner), ("b", Outside)]);
    pool.apply(submit_items(graph, 400), 0.0).unwrap();
    assert_eq!(places(&pool, "open"), [copies(&["a", "b"]), on("l")]);
    // Only `b` left for `rollout`: refused, and nothing is written.
    let mut pool = trusted(&[("b", Outside)]);
    let refused = pool.apply(submit_items(rewarded("rl"), 400), 0.0);
    let Err(ChangeError::VersionsUntrusted { job, part, keep }) = refused else {
        panic!("{refused:#?}")
    };
    assert_eq!((&job[..], &part[..], keep), ("rl", "rollout", Owner));
    assert!(pool.arrangement("rl").is_none());
    assert!(pool.ledger().entries.is_empty());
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
    differs_from(pool, member, parts, (0, arranged), at)
}

/// `member` runs nothing of the parts `parts` of `rl` it held under the arrangement `arranged` of
/// the submission `submission`, the place of its entry in the ledger.
fn differs_from(
    pool: &mut Pool,
    member: &str,
    parts: &[&str],
    (submission, arranged): (u64, u64),
    at: f64,
) -> Record {
    pool.apply(
        Change::Differs {
            member: member.into(),
            placed: vec![mag_by::Runs {
                job: "rl".into(),
                submission,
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

/// A member's program begins again, and offers a device more than before: its join puts a copy of
/// `rollout` there, so the job is under another arrangement by the time what the member runs of the
/// one before is weighed. Where only copies ran, the runners begin again under the new one, and
/// nothing is written as begun again or lost; the learner's state is gone, and the job ends.
#[test]
fn a_learner_begun_again_with_a_device_more_on_its_member_ends_the_job() {
    let mut pool = pool(&["a"]);
    pool.apply(submit_items(looped("rl"), 400), 0.0).unwrap();
    for (at, (name, part)) in [("a", "rollout"), ("l", "learn")].into_iter().enumerate() {
        let (at, before) = (1.0 + at as f64, pool.arranged("rl").unwrap());
        pool.join(None, offer(device(name, 1), Backend::Cuda, 2, &COSTS), at)
            .unwrap();
        assert_ne!(pool.arranged("rl").unwrap(), before);
        let record = differs_from(&mut pool, name, &[part], (0, before), at);
        let began = mag_by::Event::Differs {
            member: name.into(),
            began: vec![],
        };
        assert_eq!(record.event, began);
        let lost = record.lost.iter().map(|l| (&*l.job, &*l.failure.part));
        let ends: &[(&str, &str)] = if name == "l" { &[("rl", "learn")] } else { &[] };
        assert_eq!(Vec::from_iter(lost), ends);
    }
    assert!(pool.arrangement("rl").is_none());
    assert_eq!(Pool::replay(pool.ledger()).unwrap().ledger(), pool.ledger());
}

/// A word of a job that has ended says nothing of the next of its name: `rl` ends and is submitted
/// again, its learner on the same member, and the member is said to run nothing of the first. The
/// second runs on, and ends when the word is of it.
#[test]
fn a_learner_s_member_that_runs_nothing_of_a_job_ended_does_not_end_the_next_of_its_name() {
    let mut pool = pool(&["a"]);
    pool.apply(submit_items(looped("rl"), 400), 0.0).unwrap();
    let first = pool.arranged("rl").unwrap();
    pool.apply(Change::End { job: "rl".into() }, 1.0).unwrap();
    pool.apply(submit_items(looped("rl"), 400), 2.0).unwrap();
    let second = pool.arranged("rl").unwrap();
    assert_eq!((first, second), (0, 2));
    let record = differs_from(&mut pool, "l", &["learn"], (0, first), 3.0);
    let nothing = mag_by::Event::Differs {
        member: "l".into(),
        began: vec![],
    };
    assert_eq!(record.event, nothing);
    assert!(record.lost.is_empty(), "{record:#?}");
    assert_eq!(pool.arranged("rl"), Some(second));
    let record = differs_from(&mut pool, "l", &["learn"], (2, second), 4.0);
    assert_eq!(record.lost.len(), 1, "{record:#?}");
    assert!(pool.arrangement("rl").is_none());
    assert_eq!(Pool::replay(pool.ledger()).unwrap().ledger(), pool.ledger());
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

/// A learner's step is numbered by its step, not by an item: `learn`'s step 3, of 2 s, is no part
/// of item 3's, which no move runs again. Nor does a move of the copies onto a device that joins
/// run again the rollouts' steps on items without a result, 0.5 s on item 3 and 0.25 s on item 4:
/// their copy stays. Counted by its number, the learner's step was priced to run again.
#[test]
fn a_learner_s_step_is_not_counted_as_the_item_of_its_number() {
    let mut pool = pool(&["a"]);
    pool.apply(submit_items(looped("rl"), 400), 0.0).unwrap();
    step(&mut pool, "rollout", device("a", 0), 3, 0.5, 1.0);
    step(&mut pool, "rollout", device("a", 0), 4, 0.25, 1.5);
    step(&mut pool, "learn", device("l", 0), 3, 2.0, 2.0);
    let fast = [("roll", 0.1), ("learn", 0.05), ("u", 0.01)];
    let r = pool
        .join(
            Some(member("c", Owner)),
            offer(device("c", 0), Backend::Cuda, 2, &fast),
            3.0,
        )
        .unwrap()
        .clone();
    let seconds: Vec<f64> = (r.candidates.iter())
        .flat_map(|c| c.moved.iter().map(|m| m.rerun_seconds))
        .collect();
    assert!(
        !seconds.is_empty() && seconds.iter().all(|&s| s == 0.0),
        "{seconds:?}"
    );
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
    step_of(pool, part, (device, 0), item, seconds, at);
}

/// [`step`], told by the copy `copy` of those on `device`: the record.
fn step_of(
    pool: &mut Pool,
    part: &str,
    (device, copy): (mag_by::DeviceId, u32),
    item: u64,
    seconds: f64,
    at: f64,
) -> Record {
    let step = Change::Step {
        job: "rl".into(),
        part: part.into(),
        item,
        device,
        arrangement: pool.arranged("rl").unwrap(),
        seconds,
        settled: true,
        copy,
        sent: 0,
        version: 0,
        seed: Some(mag_by::item_seed(7, item)),
        took: vec![],
    };
    pool.apply(step, at).unwrap().clone()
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

/// The copy beside the learner is not raised, with room there for more and its steps measured, and
/// though the loop would run faster so: what of the learner's steps lies in a copy's step is taken
/// off the one copy's.
#[test]
fn a_rollout_copy_beside_the_learner_is_not_raised() {
    let mut pool = Pool::new(
        vec![member("l", Owner)],
        vec![offer(device("l", 0), Backend::Cuda, 64, &COSTS)],
    );
    pool.apply(submit_items(looped("rl"), 400), 0.0).unwrap();
    assert_eq!(places(&pool, "rl"), [copies(&["l"]), on("l")]);
    let mut at = 0.0;
    for item in 0..4 * (TRIAL_STEPS + SHARE_STEPS) {
        at += 1.0;
        step(&mut pool, "rollout", device("l", 0), item, 1.0, at);
        assert!(!pool.raise_due());
        pool.apply(Change::Tick, at + 0.1).unwrap();
        assert_eq!(pool.arrangement("rl").unwrap().counts, []);
    }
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
/// 8.84 s, and the job runs at K / P. At a staleness of 3 the device rule counts the copy of 9.8 s:
/// that, its fetch and the step are well within 3 periods.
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
    pool.apply(
        submit_items(rollout_and_learn("rl", (4, 3), (2, 6)), 400),
        0.0,
    )
    .unwrap();
    assert_eq!(places(&pool, "rl"), [copies(&["a", "b", "l"]), on("l")]);
    let period: f64 = (4.0 + 2.5 / 4.9) / (2.0 / 4.9 + 1.0 / 9.8);
    assert!((period - 8.84).abs() < 0.005, "{period}");
    let (rate, _) = pool.rate("rl").unwrap();
    assert!(close(rate, 4.0 / period), "{rate} against {}", 4.0 / period);
    // The copies' own rates summed, the one beside the learner losing 2.5 s of each period.
    let summed = 1.0 / 4.9 + 1.0 / 9.8 + (1.0 - 2.5 / period) / 4.9;
    assert!(close(rate, summed), "{rate} against {summed}");
}

/// A loop of K = `take` whose learner's step takes `learner` seconds, submitted to a pool with a
/// copy on a device for each of `rollouts`, its item's seconds there, and, where `beside` gives
/// one, a copy on the learner's device too: the version period the pool rates it at, K over its
/// rate, which the candidate that placed it promised. The staleness counts every copy.
fn period(take: u32, learner: f64, beside: Option<f64>, rollouts: &[f64]) -> f64 {
    let mut costs = vec![("learn", learner)];
    costs.extend(beside.map(|s| ("roll", s)));
    let gib = if beside.is_some() { 8 } else { 6 };
    let mut members = vec![member("l", Owner)];
    let mut offers = vec![offer(device("l", 0), Backend::Cuda, gib, &costs)];
    for (n, &seconds) in rollouts.iter().enumerate() {
        let name = format!("c{n:02}");
        members.push(member(&name, Owner));
        offers.push(offer(
            device(&name, 0),
            Backend::Cuda,
            2,
            &[("roll", seconds)],
        ));
    }
    let mut pool = Pool::new(members, offers);
    let graph = rollout_and_learn("rl", (take, 40), (2, 6));
    let record = pool.apply(submit_items(graph, 400), 0.0).unwrap().clone();
    let Place::Copies(on) = &places(&pool, "rl")[0] else {
        panic!("not placed")
    };
    assert_eq!(on.len(), rollouts.len() + usize::from(beside.is_some()));
    let rate = pool.rate("rl").unwrap().0;
    let promised = &record.candidates[record.chosen.unwrap()].rates;
    assert_eq!((promised[0].job.as_str(), promised[0].rate), ("rl", rate));
    f64::from(take) / rate
}

/// The version period of the same loop run in virtual time, paced as a coordinator paces one
/// (mag-mar's `cap`): while the learner waits every idle copy is given an item, for the hold then,
/// the staleness times K, is past what these copies come to at one of 40; and while it steps one
/// is only while the items out and the results not taken are fewer than K. A copy's pull is heard
/// before its result, and the copy beside the learner stands still while it steps. Each item's
/// seconds are drawn within a fifth of the copy's, the same on every machine.
fn paced(take: usize, learner: f64, beside: Option<f64>, rollouts: &[f64]) -> f64 {
    const FIRST: usize = 100;
    const PERIODS: usize = 4000;
    const NEVER: f64 = f64::INFINITY;
    let copies: Vec<f64> = beside.iter().chain(rollouts).copied().collect();
    let mut state = 1u64;
    let mut item = |seconds: f64| {
        state = (state.wrapping_mul(6364136223846793005)).wrapping_add(1442695040888963407);
        seconds * (0.8 + 0.4 * (state >> 40) as f64 / (1u64 << 24) as f64)
    };
    // When each copy's item ends, and the learner's step: never, where it holds none or waits.
    let mut ends: Vec<f64> = copies.iter().map(|&s| item(s)).collect();
    let mut step = NEVER;
    let mut give = |ends: &mut [f64], step: f64, results: usize, now: f64| {
        for c in 0..ends.len() {
            let out = ends.iter().filter(|e| e.is_finite()).count();
            if ends[c] == NEVER && (step == NEVER || out + results < take) {
                let held_up = c == 0 && beside.is_some() && step != NEVER;
                ends[c] = if held_up { step } else { now } + item(copies[c]);
            }
        }
    };
    let (mut results, mut steps, mut began) = (0, 0, 0.0);
    loop {
        let c = (0..ends.len())
            .min_by(|&a, &b| ends[a].total_cmp(&ends[b]))
            .unwrap();
        let now = ends[c].min(step);
        if ends[c] < step {
            ends[c] = NEVER;
            // Its pull, the item it ended still out, and then its result.
            give(&mut ends, step, results + 1, now);
            results += 1;
        } else {
            step = NEVER;
        }
        if step == NEVER && results >= take {
            results -= take;
            step = now + learner;
            if beside.is_some() {
                ends[0] += learner;
            }
            steps += 1;
            if steps == FIRST {
                began = now;
            }
            if steps == FIRST + PERIODS {
                return (now - began) / PERIODS as f64;
            }
        }
        give(&mut ends, step, results, now);
    }
}

/// The version period counts what the pacing holds back, as that pacing run in virtual time does:
/// within 1% of it for copies fewer than K, as many and more, alike and not, and for M-2's own
/// three, one beside the learner. With nothing held it would be up to 7% short of it.
#[test]
fn the_version_period_counts_what_the_pacing_holds_back() {
    let sixteen: Vec<f64> = [5.0, 6.0, 7.0, 8.0].repeat(4);
    let loops: [(u32, f64, Option<f64>, &[f64]); 7] = [
        // Fewer copies than K, and the second to end its item in a step stands idle to its end.
        (4, 1.8, None, &[2.0, 3.0, 4.0]),
        (4, 2.5, None, &[4.17, 5.0, 8.0]),
        // As many as K, and more.
        (8, 2.0, None, &[3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]),
        (4, 1.4, None, &[3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0]),
        (8, 0.8, None, &sixteen),
        (4, 2.5, None, &[26.4; 12]),
        // One beside the learner.
        (4, 3.3, Some(4.9), &[4.17, 6.1]),
    ];
    let mut most: f64 = 0.0;
    for (take, learner, beside, rollouts) in loops {
        let rated = period(take, learner, beside, rollouts);
        let run = paced(take as usize, learner, beside, rollouts);
        let said = format!("K {take}, L {learner}, {beside:?} {rollouts:?}: {rated} against {run}");
        assert!((rated / run - 1.0).abs() < 0.01, "{said}");
        // With nothing held.
        let one = beside.map_or(0.0, |s| 1.0 / s);
        let rate = one + rollouts.iter().map(|s| 1.0 / s).sum::<f64>();
        let free = (f64::from(take) + one * learner) / rate;
        assert!(free < run && free <= rated * (1.0 + 1e-9), "{said}");
        most = most.max(1.0 - free / run);
    }
    assert!((0.06..0.07).contains(&most), "{most}");
}

/// The seconds of a step of `learner` seconds in which no item is begun, of K = `take` with a copy
/// of each of `rollouts`, and `beside` more on the learner's device: past the K less the copies
/// that the first of `rollouts` to end an item begin.
fn held(take: u32, learner: f64, beside: usize, rollouts: &[f64]) -> f64 {
    let free = (take as usize).saturating_sub(beside + rollouts.len());
    learner - free as f64 / rollouts.iter().map(|s| 1.0 / s).sum::<f64>()
}

/// Twelve copies of 26.4 s an item under K = 4, with a learner's step of 2.5 s: 8.8 s a period
/// with nothing held. Each copy but the one that made the batch whole ends an item in a step with
/// a chance of 2.5 / 26.4, and stands idle for half of the step on average then: eleven twelfths
/// of 2.5² / (2 × 26.4) s more, 8.909 s, a loss of 1.2%. Two thirds of them idle for the whole
/// step would lose 16%.
#[test]
fn twelve_copies_under_k_of_4_lose_what_the_items_ended_in_a_step_cost() {
    let rated = period(4, 2.5, None, &[26.4; 12]);
    let idle = 2.5 * 2.5 / (2.0 * 26.4);
    assert!(close(rated, 8.8 + idle * 11.0 / 12.0), "{rated}");
    let loss = 1.0 - 8.8 / rated;
    assert!((loss - 0.0122).abs() < 0.0001, "{loss}");
}

/// M-2's own three under K = 4, items of 4.9 s beside the learner, 4.17 and 6.1 s: a step of
/// 2.5 s costs them nothing past the learner's share of its device but for a ten-thousandth of
/// a second, as one item is begun in it, by the first of the two others to end one, 2.48 s in on
/// average. One of 3.3 s holds them for 0.82 s of it, and costs 0.4%, of 7.72 s.
#[test]
fn three_copies_one_beside_the_learner_lose_the_part_of_its_step_past_the_one_item_begun_in_it() {
    let rollouts = [4.17, 6.1];
    let rate = 1.0 / 4.9 + 1.0 / 4.17 + 1.0 / 6.1;
    for (learner, free, want, lost) in [(2.5, 7.4202, 7.4203, 0.0), (3.3, 7.6889, 7.7192, 0.0039)] {
        let left = held(4, learner, 1, &rollouts);
        let idled = (rollouts.iter())
            .map(|s| left * left / (2.0 * s * s) * (1.0 - 1.0 / (s * rate)))
            .sum::<f64>();
        let rated = period(4, learner, Some(4.9), &rollouts);
        assert!(
            close(rated, (4.0 + learner / 4.9 + idled) / rate),
            "{rated}"
        );
        assert!((rated - want).abs() < 0.0001, "{rated}");
        let unheld = (4.0 + learner / 4.9) / rate;
        assert!((unheld - free).abs() < 0.0001, "{unheld}");
        assert!((1.0 - unheld / rated - lost).abs() < 0.0001, "{rated}");
    }
}

/// A copy whose item is shorter than what is held of the step ends the one it has in it always,
/// half an item in on average, and stands idle for the rest: one of 1.5 s beside five of 6 s
/// under K = 4, a step of 2 s, for 2 - 0.75 s. That pacing run in virtual time is within 2%.
#[test]
fn a_copy_that_always_ends_an_item_in_a_step_stands_idle_for_the_rest_of_it() {
    let rate = 1.0 / 1.5 + 5.0 / 6.0;
    let short = 1.25 / 1.5 * (1.0 - 1.0 / (1.5 * rate));
    let others = 5.0 * 2.0 * 2.0 / (2.0 * 6.0 * 6.0) * (1.0 - 1.0 / (6.0 * rate));
    let rollouts = [1.5, 6.0, 6.0, 6.0, 6.0, 6.0];
    let rated = period(4, 2.0, None, &rollouts);
    assert!(close(rated, (4.0 + short + others) / rate), "{rated}");
    let run = paced(4, 2.0, None, &rollouts);
    assert!((rated / run - 1.0).abs() < 0.02, "{rated} against {run}");
}

/// Copies that make K results in a step, each beginning an item with it, have the next batch
/// whole as it ends: the step is the period, as in that pacing run in virtual time. Two of 2 s
/// under K = 2 do in 2.5 s, three under K = 4 in 4.4 s. In 2.7 s the three do not, though they
/// have time for four: the fourth is begun as the first ends, and runs on past the step. Nor do
/// four in 2.5 s where one is beside the learner, which stands still for the step, nor two in
/// 2.2 s under K = 2 beside one of 5 s, whose item is one of the K given out for steps on end.
#[test]
fn copies_that_make_k_results_in_a_step_run_at_the_learner_s_rate() {
    let runs = |rated: f64, run: f64| (rated / run - 1.0).abs();
    for (take, learner, rollouts) in [(2, 2.5, &[2.0; 2][..]), (4, 4.4, &[2.0; 3])] {
        let rated = period(take, learner, None, rollouts);
        assert!(close(rated, learner), "{rated}");
        let run = paced(take as usize, learner, None, rollouts);
        assert!(runs(rated, run) < 0.01, "{rated} against {run}");
    }
    // Idle for all but half an item of the 2.7 s past the 2 / 3 s in which one is begun.
    let left = held(4, 2.7, 0, &[2.0; 3]);
    let rated = period(4, 2.7, None, &[2.0; 3]);
    let idled = 3.0 * (left - 1.0) / 2.0 * (1.0 - 1.0 / 3.0);
    assert!(close(rated, (4.0 + idled) / 1.5), "{rated}");
    let run = paced(4, 2.7, None, &[2.0; 3]);
    assert!(runs(rated, run) < 0.02, "{rated} against {run}");
    let rated = period(4, 2.5, Some(2.0), &[2.0; 3]);
    let idled = 3.0 * (2.5 - 1.0) / 2.0 * (1.0 - 1.0 / 4.0);
    assert!(close(rated, (4.0 + 2.5 / 2.0 + idled) / 2.0), "{rated}");
    let run = paced(4, 2.5, Some(2.0), &[2.0; 3]);
    assert!(runs(rated, run) < 0.05, "{rated} against {run}");
    let rated = period(2, 2.2, None, &[2.0, 2.0, 5.0]);
    let rate = 1.0 / 2.0 + 1.0 / 2.0 + 1.0 / 5.0;
    let idled = 2.0 * (2.2 - 1.0) / 2.0 * (1.0 - 0.5 / rate)
        + 2.2 * 2.2 / (2.0 * 5.0 * 5.0) * (1.0 - 0.2 / rate);
    assert!(close(rated, (2.0 + idled) / rate), "{rated}");
    let run = paced(2, 2.2, None, &[2.0, 2.0, 5.0]);
    assert!(runs(rated, run) < 0.05, "{rated} against {run}");
}

/// K less the copies are begun in a step, by the first to end theirs, and none stands idle until
/// they are: of copies of 2, 3 and 4 s under K = 4 one is, within 12/13 s of the step on average,
/// so a step no longer than that costs nothing. Nor does one copy alone under K = 1, whose own
/// item makes each batch whole and whose next begins with the step.
#[test]
fn a_loop_loses_nothing_while_its_copies_begin_no_more_than_k_items_in_a_step() {
    let rate: f64 = 1.0 / 2.0 + 1.0 / 3.0 + 1.0 / 4.0;
    let begun = 1.0 / rate;
    let rated = period(4, begun, None, &[2.0, 3.0, 4.0]);
    assert!(close(rated, 4.0 / rate), "{rated}");
    // A second longer, each that did not make the batch whole stands idle for its item's share
    // of that second, half of it.
    let rated = period(4, begun + 1.0, None, &[2.0, 3.0, 4.0]);
    let idled: f64 = ([2.0, 3.0, 4.0].iter())
        .map(|s| 1.0 / (2.0 * s * s) * (1.0 - 1.0 / (s * rate)))
        .sum();
    assert!(close(rated, (4.0 + idled) / rate), "{rated}");
    assert!(close(period(1, 1.5, None, &[2.0]), 2.0));
    let run = paced(1, 1.5, None, &[2.0]);
    assert!((run / 2.0 - 1.0).abs() < 0.01, "{run}");
}

/// The learner on `l` tells `TRIAL_STEPS` settled steps of `learner` seconds, without which no copy
/// is judged, and each of `devices` as many of `rollout`, each of the seconds given; then the loop
/// runs on the coordinator's timer.
fn settle(pool: &mut Pool, learner: f64, devices: &[(&str, f64)], at: &mut f64) -> Record {
    for i in 0..TRIAL_STEPS {
        *at += 1.0;
        step(pool, "learn", device("l", 0), i, learner, *at);
    }
    for (n, &(m, seconds)) in devices.iter().enumerate() {
        for i in 0..TRIAL_STEPS {
            *at += 1.0;
            step(
                pool,
                "rollout",
                device(m, 0),
                100 * n as u64 + i,
                seconds,
                *at,
            );
        }
    }
    *at += 1.0;
    pool.apply(Change::Tick, *at).unwrap().clone()
}

/// The copies that every candidate of `record` leaves out as late ([`Removal::Late`]): each
/// device's member, its item and lag, and its bound.
fn late(record: &Record) -> Vec<(String, f64, f64)> {
    let of = |c: &mag_by::Candidate| -> Vec<(String, f64, f64)> {
        (c.left_out.iter())
            .filter_map(|(part, r)| match r {
                Removal::Late {
                    part: named,
                    device,
                    seconds,
                    bound,
                } => {
                    assert_eq!(part, named);
                    Some((device.member.clone(), *seconds, *bound))
                }
                _ => None,
            })
            .collect()
    };
    let all: Vec<_> = record.candidates.iter().map(of).collect();
    assert!(!all.is_empty(), "{record:#?}");
    assert!(all.iter().all(|l| l == &all[0]), "{all:?}");
    all[0].clone()
}

/// The seconds a version of the loop's 1 MiB blob takes to reach a copy: from the learner's
/// member to the coordinator and from it to the copy's, each at the fetch rate a member states
/// none of.
fn lag() -> f64 {
    2.0 * f64::from(1u32 << 20) / mag_mortar::FETCH_BYTES_PER_SECOND
}

/// A copy whose member says a rate so low, or steps so long, that its lag or its steps' mean would
/// not be finite is taken off as late at finite figures, and the ledger is read back.
#[test]
fn a_late_copy_s_figures_are_finite_whatever_its_member_says() {
    for (rate, seconds, least) in [(1e-303, 1.0, 1e6), (1e9, 1e308, 1e9)] {
        let mut pool = rated(0.1, &[("a", 1.0), ("b", 1.0)]);
        pool.apply(submit_items(looped("rl"), 1_000_000), 0.0)
            .unwrap();
        let member = mag_by::Member {
            fetch_bytes_per_second: Some(rate),
            ..member("a", Owner)
        };
        pool.apply(Change::Report { member }, 0.0).unwrap();
        let r = settle(&mut pool, 0.1, &[("a", seconds), ("b", 1.0)], &mut 0.0);
        let late = late(&r);
        assert_eq!((late.len(), late[0].0.as_str()), (1, "a"), "{late:?}");
        let (seconds, bound) = (late[0].1, late[0].2);
        assert!(seconds.is_finite() && seconds >= least, "{late:?}");
        assert!(bound.is_finite(), "{late:?}");
        let read = mag_by::Ledger::from_lines(&pool.ledger().to_lines()).unwrap();
        assert_eq!(&read.ledger, pool.ledger());
    }
}

/// At the least staleness the check takes, a copy whose items take almost no time is placed and
/// counted, and stays once its figure settles: what the check takes, the loop can place. The
/// learner bounds the loop here, so that one below it would leave the copy no time at all.
#[test]
fn at_the_least_staleness_the_check_takes_a_fast_copy_is_placed_and_stays() {
    // The learner's step of 0.5 s is the period: the bound is the staleness less one of them.
    assert_eq!(mag_by::STALE_FLOOR, 2);
    let mut pool = rated(0.5, &[("a", 0.001)]);
    let graph = rollout_and_learn("rl", (4, mag_by::STALE_FLOOR), (2, 6));
    pool.apply(submit_items(graph, 400), 0.0).unwrap();
    assert_eq!(places(&pool, "rl"), [copies(&["a"]), on("l")]);
    let (rate, _) = pool.rate("rl").unwrap();
    assert!(close(rate, 4.0 / 0.5), "{rate}");
    let mut at = 0.0;
    settle(&mut pool, 0.5, &[("a", 0.001)], &mut at);
    assert_eq!(places(&pool, "rl"), [copies(&["a"]), on("l")]);
    assert!(!pool.late_due());
}

/// A copy counts while its item, its version's lag and the learner's step are within the staleness,
/// in periods worked with it counted: of copies of 1 s and 9 s under K = 4 and a step of 0.5 s, the
/// period is 3.6 s. At a staleness of 2 the copy of 9 s breaks it and is left out, the job rated at
/// the other's 1 item a second: placed while its figure is the offer's, to be measured, and taken
/// off once its own figure says the same, the record of the run that takes it off saying why, its
/// item and lag against its bound. At 4 it keeps it, is counted, and stays.
#[test]
fn a_copy_counts_within_the_staleness_and_is_taken_off_once_its_figure_settles_past_it() {
    for (stale, counted) in [(2, false), (4, true)] {
        let mut pool = rated(0.5, &[("a", 1.0), ("b", 9.0)]);
        let graph = rollout_and_learn("rl", (4, stale), (2, 6));
        pool.apply(submit_items(graph, 400), 0.0).unwrap();
        assert_eq!(places(&pool, "rl"), [copies(&["a", "b"]), on("l")]);
        let period = 4.0 / (1.0 + 1.0 / 9.0);
        let bound = f64::from(stale) * period - 0.5;
        assert_eq!(9.0 + lag() <= bound, counted);
        let (rate, _) = pool.rate("rl").unwrap();
        let want = if counted { 1.0 + 1.0 / 9.0 } else { 1.0 };
        assert!(close(rate, want), "stale {stale}: {rate} against {want}");
        assert!(!pool.late_due(), "stale {stale}: no figure has settled");

        let mut at = 0.0;
        let record = settle(&mut pool, 0.5, &[("a", 1.0), ("b", 9.0)], &mut at);
        match counted {
            true => assert_eq!(late(&record), []),
            false => {
                let [(member, seconds, at_most)] = &late(&record)[..] else {
                    panic!("{record:#?}");
                };
                assert_eq!(member, "b");
                assert!(close(*seconds, 9.0 + lag()) && close(*at_most, bound));
            }
        }
        let left = if counted {
            copies(&["a", "b"])
        } else {
            copies(&["a"])
        };
        assert_eq!(
            places(&pool, "rl"),
            [left.clone(), on("l")],
            "stale {stale}"
        );
        assert!(!pool.late_due(), "stale {stale}");
        at += 1.0;
        pool.apply(Change::Tick, at).unwrap();
        assert_eq!(places(&pool, "rl"), [left, on("l")], "stale {stale}");
    }
}

/// A device at the edge of the rule has one answer, either side of it. Copies on `e`, `f` and a
/// slow `x` (20 s) under K = 4 at a staleness of 2 and a step of 0.5 s, `f` of 1 s and `e` measured
/// at 6.3 s or 6.5 s: worked with `x` counted two periods less the step are under 6.15 s either
/// way, and `e` would break it; worked without `x`, which breaks it by far and is left out first,
/// they are 6.40 s with `e` at 6.3 s and 6.43 s at 6.5 s, its item and lag 6.32 s and 6.52 s. So
/// `e` at 6.3 s is placed and stays, and `x` taken off does not move it; at 6.5 s it is taken off
/// with `x`, and the loop places neither again, not on a timer, not for a job of the same parts
/// after, whose candidates leave them out as late, as the record that took them off says, `x`
/// first, each with its bound.
#[test]
fn a_device_at_the_edge_is_placed_once_and_stays_or_is_not_placed_again() {
    for (e, stays) in [(6.3, true), (6.5, false)] {
        let mut pool = rated(0.5, &[("e", 1.0), ("f", 1.0), ("x", 1.0)]);
        pool.apply(submit_items(looped("rl"), 400), 0.0).unwrap();
        assert_eq!(places(&pool, "rl"), [copies(&["e", "f", "x"]), on("l")]);
        // The figures as the test reads them.
        let all = 2.0 * 4.0 / (1.0 / e + 1.0 + 1.0 / 20.0) - 0.5;
        let without_x = 2.0 * 4.0 / (1.0 / e + 1.0) - 0.5;
        assert!(e + lag() > all && 20.0 > without_x);
        assert_eq!(e + lag() <= without_x, stays);

        let mut at = 0.0;
        let record = settle(
            &mut pool,
            0.5,
            &[("e", e), ("f", 1.0), ("x", 20.0)],
            &mut at,
        );
        let mut said = vec![("x".to_string(), 20.0 + lag(), all)];
        if !stays {
            said.push(("e".to_string(), e + lag(), without_x));
        }
        let near = |got: &[(String, f64, f64)]| {
            got.len() == said.len()
                && (got.iter().zip(&said))
                    .all(|(g, w)| g.0 == w.0 && close(g.1, w.1) && close(g.2, w.2))
        };
        assert!(near(&late(&record)), "e at {e}: {:?}", late(&record));
        let left = if stays {
            copies(&["e", "f"])
        } else {
            copies(&["f"])
        };
        assert_eq!(places(&pool, "rl"), [left.clone(), on("l")], "e at {e}");
        for _ in 0..3 {
            at += 1.0;
            pool.apply(Change::Tick, at).unwrap();
            assert_eq!(places(&pool, "rl"), [left.clone(), on("l")], "e at {e}");
        }
        // The job ended, one of the same parts is placed on the figures settled: as `rl` was.
        at += 1.0;
        pool.apply(Change::End { job: "rl".into() }, at).unwrap();
        let record = pool
            .apply(submit_items(looped("again"), 400), at)
            .unwrap()
            .clone();
        assert_eq!(places(&pool, "again"), [left, on("l")], "e at {e}");
        let chosen = &record.candidates[record.chosen.unwrap()];
        let again: Vec<&str> = (chosen.left_out.iter())
            .filter_map(|(_, r)| match r {
                Removal::Late { device, .. } => Some(device.member.as_str()),
                _ => None,
            })
            .collect();
        let want: Vec<&str> = said.iter().map(|s| s.0.as_str()).collect();
        assert_eq!(again, want, "e at {e}");
    }
}

/// Of three copies alike the rule counts two, and not one: items of 3.41 s, a version 0.31 s on its
/// way, K = 2, a staleness of 2 and a learner's step of 1.35 s. With all three a period is 2.45 s,
/// and an item, its lag and the step, 5.07 s, are past two of it; with two it is 3.54 s, and they
/// are well within. A rule that counts a whole period for a result's wait, T + F ≤ (s − 1) × P,
/// would leave out the second as well, for half of the rate.
#[test]
fn of_three_copies_alike_past_the_rule_together_two_are_counted() {
    let three = [("a", 3.41), ("b", 3.41), ("c", 3.41)];
    let mut pool = rated(1.35, &three);
    let member = mag_by::Member {
        fetch_bytes_per_second: Some(f64::from(1u32 << 20) / 0.3),
        ..member("l", Owner)
    };
    pool.apply(Change::Report { member }, 0.0).unwrap();
    let graph = rollout_and_learn("rl", (2, 2), (2, 6));
    pool.apply(submit_items(graph, 400), 0.0).unwrap();
    let mut at = 0.0;
    let record = settle(&mut pool, 1.35, &three, &mut at);
    let left: Vec<String> = late(&record).into_iter().map(|l| l.0).collect();
    assert_eq!(left, ["c"]);
    assert_eq!(places(&pool, "rl"), [copies(&["a", "b"]), on("l")]);
    // Each of the two, but the one that made the batch whole, may end an item in the step.
    let period = (2.0 + 1.35 * 1.35 / (2.0 * 3.41 * 3.41)) / (2.0 / 3.41);
    let (rate, _) = pool.rate("rl").unwrap();
    assert!(close(rate, 2.0 / period), "{rate}");
    assert!(!pool.late_due());
}

/// The device rule's period counts what the pacing holds back, as the rate's does. Fourteen copies
/// of 17.3 s at a staleness of 4 and a step of 2.5 s: an item, its lag and the step are past four
/// periods of the 4.943 s there would be with nothing held, and within four of the 5.111 s there
/// are, so every copy counts and stays once its figure settles. And a copy taken off is held to the
/// bound so worked: of copies of 2, 3 and 20 s at a staleness of 2 and a step of 1.8 s that of
/// 20 s, two periods of them 4.574 s each, and 4.528 s with nothing held, less the step. A step
/// longer than its copies take is the period: a copy of 12 s beside one of 1 s under K = 3, which
/// make 3 results in 2.91 s, is with the step within five steps of 3.2 s at a staleness of 5, and
/// not within five of their periods.
#[test]
fn the_device_rule_s_bound_counts_what_the_pacing_holds_back() {
    let names: Vec<String> = (0..14).map(|n| format!("c{n:02}")).collect();
    let fourteen: Vec<(&str, f64)> = names.iter().map(|n| (n.as_str(), 17.3)).collect();
    let mut pool = rated(2.5, &fourteen);
    let graph = rollout_and_learn("rl", (4, 4), (2, 6));
    pool.apply(submit_items(graph, 4000), 0.0).unwrap();
    let unheld: f64 = 4.0 * 17.3 / 14.0;
    let period = unheld + 2.5 * 2.5 / (2.0 * 17.3) * 13.0 / 14.0;
    assert!((unheld - 4.943).abs() < 0.0005 && (period - 5.111).abs() < 0.0005);
    let aged = 17.3 + lag() + 2.5;
    assert!(aged > 4.0 * unheld && aged < 4.0 * period);
    let (rate, _) = pool.rate("rl").unwrap();
    assert!(close(rate, 4.0 / period), "{rate}");
    let mut at = 0.0;
    let record = settle(&mut pool, 2.5, &fourteen, &mut at);
    assert_eq!(late(&record), []);
    let on: Vec<&str> = names.iter().map(String::as_str).collect();
    assert_eq!(places(&pool, "rl")[0], copies(&on));

    let mut pool = rated(1.8, &[("a", 2.0), ("b", 3.0), ("x", 20.0)]);
    pool.apply(submit_items(looped("rl"), 400), 0.0).unwrap();
    let rate: f64 = 1.0 / 2.0 + 1.0 / 3.0 + 1.0 / 20.0;
    // One item is begun in a step, and past it each copy that ends one stands idle.
    let left = held(4, 1.8, 0, &[2.0, 3.0, 20.0]);
    let idled: f64 = ([2.0, 3.0, 20.0].iter())
        .map(|s| left * left / (2.0 * s * s) * (1.0 - 1.0 / (s * rate)))
        .sum();
    let period = (4.0 + idled) / rate;
    assert!((period - 4.574).abs() < 0.0005 && (4.0 / rate - 4.528).abs() < 0.0005);
    let bound = 2.0 * period - 1.8;
    let mut at = 0.0;
    let record = settle(
        &mut pool,
        1.8,
        &[("a", 2.0), ("b", 3.0), ("x", 20.0)],
        &mut at,
    );
    let [(member, seconds, at_most)] = &late(&record)[..] else {
        panic!("{record:#?}")
    };
    assert_eq!(member, "x");
    assert!(close(*seconds, 20.0 + lag()) && close(*at_most, bound));

    let slow = [("a", 1.0), ("x", 12.0)];
    let mut pool = rated(3.2, &slow);
    let graph = rollout_and_learn("rl", (3, 5), (2, 6));
    pool.apply(submit_items(graph, 400), 0.0).unwrap();
    let rate = 1.0 + 1.0 / 12.0;
    let left = held(3, 3.2, 0, &[1.0, 12.0]);
    let idled = (left - 0.5) * (1.0 - 1.0 / rate)
        + left * left / (2.0 * 12.0 * 12.0) * (1.0 - 1.0 / (12.0 * rate));
    let made = (3.0 + idled) / rate;
    assert!((made - 2.91).abs() < 0.005, "{made}");
    let aged = 12.0 + lag() + 3.2;
    assert!(aged > 5.0 * made && aged < 5.0 * 3.2);
    let mut at = 0.0;
    let record = settle(&mut pool, 3.2, &slow, &mut at);
    assert_eq!(late(&record), []);
    assert_eq!(places(&pool, "rl")[0], copies(&["a", "x"]));
}

/// Where a copy the device rule takes off is said ([`Removal::Late`]): first in what every
/// candidate leaves out in the record of the run that takes it off, one that leaves a job waiting
/// among them; from then on in what a candidate leaves out that places the part without it, and
/// in no other: not in one that leaves the job waiting, nor on a run that lists no candidate for
/// the part, since no way to spread onto the device is listed at all.
#[test]
fn a_late_copy_is_said_by_every_candidate_once_and_then_by_those_that_place_without_it() {
    let mut pool = pool(&["a", "b"]);
    pool.apply(submit_items(looped("rl"), 400), 0.0).unwrap();
    let mut at = 0.0;
    for i in 0..TRIAL_STEPS {
        at += 1.0;
        step(&mut pool, "learn", device("l", 0), i, 0.5, at);
    }
    for (n, (m, seconds)) in [("a", 1.0), ("b", 9.0)].into_iter().enumerate() {
        for i in 0..TRIAL_STEPS {
            at += 1.0;
            let item = 100 * n as u64 + i;
            step(&mut pool, "rollout", device(m, 0), item, seconds, at);
        }
    }
    // The run that takes it off is another job's, whose copies fit only on the device it frees:
    // the job waits, or goes there and leaves out the devices with no room, said after it.
    assert!(pool.late_due());
    let record = pool
        .apply(one_part("o", Mark::Replicable, 2), at)
        .unwrap()
        .clone();
    let waits = |c: &mag_by::Candidate, k: usize| c.arrangements[k].places[0] == Place::Waiting;
    let (waiting, placing): (Vec<_>, Vec<_>) =
        (record.candidates.iter()).partition(|c| waits(c, 0));
    assert!(
        !waiting.is_empty() && !placing.is_empty(),
        "{:#?}",
        record.candidates
    );
    let said = late(&record);
    assert_eq!(said.len(), 1);
    assert_eq!(said[0].0, "b");
    for c in &record.candidates {
        assert!(
            matches!(&c.left_out[0].1, Removal::Late { .. }),
            "{:#?}",
            c.left_out
        );
    }
    let full = |c: &&mag_by::Candidate| {
        (c.left_out[1..].iter()).any(|(_, why)| matches!(why, Removal::Memory { .. }))
    };
    assert!(placing.iter().all(full), "{placing:#?}");
    assert_eq!(places(&pool, "rl"), [copies(&["a"]), on("l")]);
    assert_eq!(places(&pool, "o"), [copies(&["b"])]);

    // The device freed again, no candidate has `rl` spread onto it, and no record says so.
    let silent = |r: &Record| {
        (r.candidates.iter()).all(|c| {
            let said = (c.left_out.iter()).any(|(_, why)| matches!(why, Removal::Late { .. }));
            let spread = (c.arrangements.iter()).any(|a| a.places[0] == copies(&["a", "b"]));
            !said && !spread
        })
    };
    at += 1.0;
    let record = pool.end("o", at).unwrap().clone();
    assert!(silent(&record), "{record:#?}");
    at += 1.0;
    let record = pool.apply(Change::Tick, at).unwrap().clone();
    assert!(silent(&record), "{record:#?}");
    assert_eq!(places(&pool, "rl"), [copies(&["a"]), on("l")]);

    // A job of the same parts, placed anew: each candidate that places it says the copy it leaves
    // out, and the one that leaves it waiting says nothing of it.
    at += 1.0;
    pool.end("rl", at).unwrap();
    let record = pool
        .apply(submit_items(looped("again"), 400), at)
        .unwrap()
        .clone();
    let (waiting, placing): (Vec<_>, Vec<_>) =
        (record.candidates.iter()).partition(|c| waits(c, 0));
    assert!(
        !waiting.is_empty() && !placing.is_empty(),
        "{:#?}",
        record.candidates
    );
    let of = |c: &mag_by::Candidate| -> Vec<String> {
        (c.left_out.iter())
            .filter_map(|(_, why)| match why {
                Removal::Late { device, .. } => Some(device.member.clone()),
                _ => None,
            })
            .collect()
    };
    assert!(waiting.iter().all(|c| of(c).is_empty()), "{waiting:#?}");
    let without: Vec<_> = (placing.iter())
        .filter(|c| c.arrangements[0].places[0] == copies(&["a"]))
        .collect();
    assert!(!without.is_empty(), "{placing:#?}");
    assert!(without.iter().all(|c| of(c) == ["b"]), "{without:#?}");
}

/// [`step_of`] for `rollout`, and the item's results of both parts with it, so that a raise has no
/// item to run again.
fn made(pool: &mut Pool, on: (mag_by::DeviceId, u32), item: u64, seconds: f64, at: f64) -> Record {
    let record = step_of(pool, "rollout", on, item, seconds, at);
    for part in ["rollout", "learn"] {
        let result = Change::Result {
            job: "rl".into(),
            part: part.into(),
            item,
            member: "l".into(),
            hash: format!("sha256:{item:064x}"),
            dtype: Dtype::Bf16,
            shape: vec![1],
        };
        pool.apply(result, at).unwrap();
    }
    record
}

/// A loop of K = 4 placed on the devices `l`, for `learn` alone, whose step takes `learner`
/// seconds, `a`, with room for two copies of `rollout`, and each of `others`, with room for one;
/// every copy told the steps a raise asks for (J11), an item each in the seconds given, and the
/// time then.
fn measured_loop(learner: f64, a: f64, others: &[(&str, f64)]) -> (Pool, f64) {
    let all: Vec<(&str, f64)> = std::iter::once(("a", a))
        .chain(others.iter().copied())
        .collect();
    let mut members = vec![member("l", Owner)];
    let mut offers = vec![offer(
        device("l", 0),
        Backend::Cuda,
        6,
        &[("learn", learner)],
    )];
    for &(m, seconds) in &all {
        let gib = if m == "a" { 5 } else { 2 };
        members.push(member(m, Owner));
        offers.push(offer(
            device(m, 0),
            Backend::Cuda,
            gib,
            &[("roll", seconds)],
        ));
    }
    let mut pool = Pool::new(members, offers);
    let graph = rollout_and_learn("rl", (4, 40), (2, 6));
    pool.apply(submit_items(graph, 4000), 0.0).unwrap();
    let mut at = 0.0;
    for (n, &(m, seconds)) in all.iter().enumerate() {
        for i in 0..TRIAL_STEPS + SHARE_STEPS {
            at += seconds;
            made(
                &mut pool,
                (device(m, 0), 0),
                1000 * n as u64 + i,
                seconds,
                at,
            );
        }
    }
    (pool, at + 1.0)
}

/// The count of copies of `rollout` on `a`.
fn on_a(pool: &Pool) -> u32 {
    pool.arrangement("rl").unwrap().copies(0, &device("a", 0))
}

/// Copies a learner takes from are raised only where the loop could run faster so, each at best at
/// the seconds an item takes it now. Beside two copies of 1 s under K = 4, one of 20 s raised to
/// two adds a twentieth of an item a second and holds one more of the K items the pacing gives
/// out: with a step of 1.5 s the period would be 2.41 s for 2.21, and no raise is weighed, nor a
/// tick asked for. With a step of 0.1 s the pacing costs next to nothing, and the raise is made.
/// That pacing run in virtual time says the same of both.
#[test]
fn a_raise_the_pacing_would_eat_is_not_made() {
    for (learner, raised) in [(1.5, false), (0.1, true)] {
        let once = period(4, learner, None, &[20.0, 1.0, 1.0]);
        let twice = period(4, learner, None, &[20.0, 20.0, 1.0, 1.0]);
        assert_eq!(twice < once, raised, "L {learner}: {twice} for {once}");
        let ran = |rollouts: &[f64]| paced(4, learner, None, rollouts);
        let faster = ran(&[20.0, 20.0, 1.0, 1.0]) < ran(&[20.0, 1.0, 1.0]);
        assert_eq!(faster, raised, "L {learner}");
        let (mut pool, at) = measured_loop(learner, 20.0, &[("b", 1.0), ("c", 1.0)]);
        assert_eq!(pool.raise_due(), raised, "L {learner}");
        let record = pool.apply(Change::Tick, at).unwrap().clone();
        assert_eq!(record.chosen.is_some(), raised, "L {learner}");
        assert_eq!(on_a(&pool), if raised { 2 } else { 1 }, "L {learner}");
        let weighed =
            (record.candidates.iter()).any(|c| c.arrangements.iter().any(|a| !a.counts.is_empty()));
        assert_eq!(weighed, raised, "L {learner}: {record:#?}");
    }
}

/// Where the learner's step is the period already more copies make the loop no faster, and none
/// is raised: a copy of 1 s makes K = 4 results in 4 s, within a step of 4.5 s and not of 3 s.
#[test]
fn copies_are_not_raised_where_the_learner_s_step_is_the_period() {
    for (learner, raised) in [(4.5, false), (3.0, true)] {
        let (mut pool, at) = measured_loop(learner, 1.0, &[]);
        assert_eq!(pool.raise_due(), raised, "L {learner}");
        pool.apply(Change::Tick, at).unwrap();
        assert_eq!(on_a(&pool), if raised { 2 } else { 1 }, "L {learner}");
    }
}

/// A raise's trial of copies a learner takes from is judged by the rate their loop runs at, which
/// its record says, before and measured. Beside copies of 1.3 and 1.7 s under K = 4 with a step of
/// 1.3 s, one of 1 s raised to two of 1.9 s runs 5% more items a second there, and the loop fewer,
/// its period 2.04 s for 1.90: the count goes back. To two of 1.2 s, the period is 1.80 s, and it
/// stays. So does one of 2 s alone raised to two of 2 s with a step of 4.4 s, in which the two
/// make K between them: the step is the period, for 8 s. That pacing run in virtual time says the
/// same of each.
#[test]
fn a_raise_of_rollouts_is_judged_by_the_rate_their_loop_runs_at() {
    let beside = [("b", 1.3), ("c", 1.7)];
    for (learner, alone, others, seconds, goes_back) in [
        (1.3, 1.0, &beside[..], 1.9, true),
        (1.3, 1.0, &beside[..], 1.2, false),
        (4.4, 2.0, &[], 2.0, false),
    ] {
        let with = |raised: &[f64]| -> Vec<f64> {
            (raised.iter().copied())
                .chain(others.iter().map(|o| o.1))
                .collect()
        };
        let (one, two) = (with(&[alone]), with(&[seconds, seconds]));
        let once = period(4, learner, None, &one);
        let twice = period(4, learner, None, &two);
        assert!(2.0 / seconds > 1.0 / alone, "the copies alone run faster");
        assert_eq!(twice > once, goes_back, "{twice} for {once}");
        let slower = paced(4, learner, None, &two) > paced(4, learner, None, &one);
        assert_eq!(slower, goes_back);
        let (mut pool, mut at) = measured_loop(learner, alone, others);
        pool.apply(Change::Tick, at).unwrap();
        assert_eq!(on_a(&pool), 2);
        let mut ended = Vec::new();
        for n in 0..2 * (TRIAL_STEPS + SHARE_STEPS) {
            at += seconds / 2.0;
            let copy = (device("a", 0), (n % 2) as u32);
            ended.extend(made(&mut pool, copy, 3000 + n, seconds, at).trials);
        }
        let [t] = &ended[..] else {
            panic!("{ended:#?}")
        };
        assert_eq!(t.went_back, goes_back, "{t:#?}");
        assert!(
            close(t.rate_before, 4.0 / once) && close(t.rate_measured, 4.0 / twice),
            "{t:#?}"
        );
        assert_eq!(on_a(&pool), if goes_back { 1 } else { 2 });
        assert_eq!(Pool::replay(pool.ledger()).unwrap().ledger(), pool.ledger());
    }
}

/// A raise's trial of copies a learner takes from that told no step at the count raised by its
/// deadline is not judged, as any raise's is not: its record measures no rate, the one before
/// being their loop's, and the count stays.
#[test]
fn a_raise_of_rollouts_that_told_no_step_is_not_judged() {
    let (mut pool, at) = measured_loop(1.3, 1.0, &[("b", 1.3), ("c", 1.7)]);
    pool.apply(Change::Tick, at).unwrap();
    assert_eq!(on_a(&pool), 2);
    let record = pool.apply(Change::Tick, at + 1e5).unwrap().clone();
    let [t] = &record.trials[..] else {
        panic!("{record:#?}")
    };
    let once = period(4, 1.3, None, &[1.0, 1.3, 1.7]);
    assert!(close(t.rate_before, 4.0 / once), "{t:#?}");
    assert_eq!((t.rate_measured, t.went_back), (0.0, false));
    assert_eq!(on_a(&pool), 2);
}
