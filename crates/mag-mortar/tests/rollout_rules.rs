//! M-2: the rules that place a loop's copies of `rollout`, keep them where they are or take them
//! off, and leave its learner alone, one condition of a rule a test. `rollouts.rs` places the same
//! job and shows what the rules come to; each test here fails without the condition it names. The
//! figures keep off the edge of a rule: each holds with the version period about a third longer or
//! shorter than its formula gives it.

mod common;

use std::collections::BTreeMap;

use common::*;
use mag_by::{Backend, Change, Graph, Mark, Place, Record, Removal};
use mag_mortar::{FETCH_BYTES_PER_SECOND, Pool, SHARE_STEPS, TRIAL_STEPS};

/// The bytes of a version of the adapter [`rollout_and_learn`] gives `rollout`.
const VERSION: f64 = (1u32 << 20) as f64;

/// The loop `rl`, K = `take` and the staleness `stale`, its `rollout` of 2 GiB and `learn` of 6.
fn rl(take: u32, stale: u32) -> Graph {
    rollout_and_learn("rl", (take, stale), (2, 6))
}

fn copies(on: &[&str]) -> Place {
    Place::Copies(on.iter().map(|m| device(m, 0)).collect())
}

fn on(member: &str) -> Place {
    Place::On(device(member, 0))
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
}

/// A pool told its changes in turn.
struct Run {
    pool: Pool,
    at: f64,
    /// How many steps each part told on each device.
    told: BTreeMap<(String, String), u64>,
}

impl Run {
    /// A pool of `l`, of 6 GiB, where a step of `learn` takes `learner` seconds, and of a device
    /// for each of `rollouts`: a member's name, its GiB, and a rollout's seconds there.
    fn new(learner: f64, rollouts: &[(&str, u64, f64)]) -> Run {
        let mut members = vec![member("l", Owner)];
        let mut offers = vec![offer(
            device("l", 0),
            Backend::Cuda,
            6,
            &[("learn", learner)],
        )];
        for &(m, gib, seconds) in rollouts {
            members.push(member(m, Owner));
            offers.push(offer(
                device(m, 0),
                Backend::Cuda,
                gib,
                &[("roll", seconds)],
            ));
        }
        Run::of(Pool::new(members, offers))
    }

    fn of(pool: Pool) -> Run {
        Run {
            pool,
            at: 0.0,
            told: BTreeMap::new(),
        }
    }

    /// `change`, told `after` seconds after the one before it.
    fn apply(&mut self, change: Change, after: f64) -> Record {
        self.at += after;
        self.pool.apply(change, self.at).unwrap().clone()
    }

    /// The loop run on the coordinator's timer.
    fn tick(&mut self) -> Record {
        self.apply(Change::Tick, 0.001)
    }

    /// The places of `job`'s parts.
    fn places(&self, job: &str) -> Vec<Place> {
        self.pool.arrangement(job).unwrap().places.clone()
    }

    /// `part` of `job` ran its next item on `member`'s device in `seconds`, settled: the copies
    /// there take the items in turn, each its own runner's step.
    fn step(&mut self, job: &str, part: &str, member: &str, seconds: f64) -> Record {
        let told = self.told.entry((part.into(), member.into())).or_default();
        let item = *told;
        *told += 1;
        let device = device(member, 0);
        let index = usize::from(part == "learn");
        let there = self
            .pool
            .arrangement(job)
            .map_or(1, |a| a.copies(index, &device).max(1));
        let step = Change::Step {
            job: job.into(),
            part: part.into(),
            item,
            device,
            arrangement: self.pool.arranged(job).unwrap(),
            seconds,
            settled: true,
            copy: (item % u64::from(there)) as u32,
            sent: 0,
            version: 0,
            seed: None,
            took: vec![],
        };
        self.apply(step, seconds / f64::from(there))
    }

    /// `n` steps of `rl`'s `part` on `member`'s device, each in `seconds`.
    fn steps(&mut self, part: &str, member: &str, n: u64, seconds: f64) {
        for _ in 0..n {
            self.step("rl", part, member, seconds);
        }
    }
}

/// The copies the run of `record` took off as late ([`Removal::Late`]), as every candidate of it
/// leaves them out: each device's member, its item and lag, and its bound.
fn late(record: &Record) -> Vec<(String, f64, f64)> {
    let of = |c: &mag_by::Candidate| -> Vec<(String, f64, f64)> {
        (c.left_out.iter())
            .filter_map(|(_, r)| match r {
                Removal::Late {
                    device,
                    seconds,
                    bound,
                    ..
                } => Some((device.member.clone(), *seconds, *bound)),
                _ => None,
            })
            .collect()
    };
    let all: Vec<_> = record.candidates.iter().map(of).collect();
    assert!(!all.is_empty(), "{record:#?}");
    assert!(all.iter().all(|l| l == &all[0]), "{all:?}");
    all[0].clone()
}

/// The device rule weighs a copy's item with its version's lag, not its item alone: copies of 1 s
/// on `a` and `b` under K = 4 make a period of 2 s, and at a staleness of 2 a copy is bound to
/// one. `b` fetches a version from the coordinator in 3 s, and the learner's member gives it there
/// in 0.1 s: `b`'s item is well within the bound and its results are too old all the same. It is
/// not counted, and is taken off once its figure settles, its item and both hops of its lag said
/// against the bound. Where `b` fetches as fast as any, it is counted and stays.
#[test]
fn a_copy_whose_item_is_within_the_bound_and_its_version_s_lag_past_it_is_taken_off() {
    for (fetch, stays) in [(3.0, false), (VERSION / FETCH_BYTES_PER_SECOND, true)] {
        let rate = |seconds: f64| Some(VERSION / seconds);
        let mut l = member("l", Owner);
        l.fetch_bytes_per_second = rate(0.1);
        let mut b = member("b", Owner);
        b.fetch_bytes_per_second = rate(fetch);
        let copy = |m: &str| offer(device(m, 0), Backend::Cuda, 2, &[("roll", 1.0)]);
        let mut run = Run::of(Pool::new(
            vec![l, member("a", Owner), b],
            vec![
                offer(device("l", 0), Backend::Cuda, 6, &[("learn", 0.5)]),
                copy("a"),
                copy("b"),
            ],
        ));
        run.apply(submit_items(rl(4, 2), 400), 1.0);
        assert_eq!(run.places("rl"), [copies(&["a", "b"]), on("l")]);
        // Its items a second: `b`'s are counted only where its results are taken.
        let (rate, _) = run.pool.rate("rl").unwrap();
        assert!(
            close(rate, if stays { 2.0 } else { 1.0 }),
            "{fetch}: {rate}"
        );
        // No copy is judged before the learner's step has settled.
        run.steps("learn", "l", TRIAL_STEPS, 0.5);
        for m in ["a", "b"] {
            run.steps("rollout", m, TRIAL_STEPS, 1.0);
        }
        assert_eq!(run.pool.late_due(), !stays, "{fetch}");
        let record = run.tick();
        if stays {
            assert_eq!(late(&record), []);
            assert_eq!(run.places("rl"), [copies(&["a", "b"]), on("l")]);
            continue;
        }
        let [(member, seconds, bound)] = &late(&record)[..] else {
            panic!("{record:#?}")
        };
        assert_eq!(member, "b");
        assert!(close(*seconds, 1.0 + 3.0 + 0.1), "{seconds}");
        assert!(1.0 < *bound && *bound < *seconds, "{bound}");
        assert_eq!(run.places("rl"), [copies(&["a"]), on("l")]);
    }
}

/// A copy's own figure is settled at its eighth settled step on its device and not before: `b`,
/// stated at `a`'s 1 s an item, tells 9 s, far past a bound of 3.6 s. Through seven steps nothing
/// is due and the timer's run leaves it where it is, however late they say it is: a runner's first
/// items make its kernels, and are no measure of the copy. The eighth makes its figure, and the
/// next run takes it off, the learner's step and `a`'s item having settled before.
#[test]
fn a_copy_is_not_taken_off_for_its_first_seven_steps() {
    let mut run = Run::new(0.5, &[("a", 2, 1.0), ("b", 2, 1.0)]);
    run.apply(submit_items(rl(4, 2), 400), 1.0);
    let both = [copies(&["a", "b"]), on("l")];
    assert_eq!(run.places("rl"), both);
    run.steps("learn", "l", TRIAL_STEPS, 0.5);
    run.steps("rollout", "a", TRIAL_STEPS, 1.0);
    for n in 1..TRIAL_STEPS {
        run.step("rl", "rollout", "b", 9.0);
        assert!(!run.pool.late_due(), "after {n} steps");
        let record = run.tick();
        assert_eq!(late(&record), [], "after {n} steps");
        assert_eq!(run.places("rl"), both, "after {n} steps");
    }
    run.step("rl", "rollout", "b", 9.0);
    assert!(run.pool.late_due());
    let record = run.tick();
    let taken: Vec<String> = late(&record).into_iter().map(|l| l.0).collect();
    assert_eq!(taken, ["b"]);
    assert_eq!(run.places("rl"), [copies(&["a"]), on("l")]);
    assert!(!run.pool.late_due());
}

/// A loop is refused for its versions' level only where that level is what leaves `rollout` no
/// device: where no device would take a copy at the level of what `rollout` itself reads either,
/// it waits for one, as any job does. The reward kept at owner makes the versions kept at owner;
/// a pool of the learner's device alone, which does not carry `rollout`'s unit, takes the job and
/// holds it waiting. A device trusted below the versions joins, and it still waits; one trusted
/// with them joins, and it is placed.
#[test]
fn a_loop_with_no_device_for_its_rollouts_at_any_level_waits_and_is_not_refused() {
    let mut graph = rl(4, 2);
    graph.inputs[0].keep = Outside;
    graph.inputs.push(input("reward", Owner));
    graph.edges.push(edge("reward", Some("learn")));
    graph.check().unwrap();
    let l = mag_by::Member {
        units: Some(vec![unit("learn")]),
        ..member("l", Owner)
    };
    let costs = [("roll", 1.0), ("learn", 0.5)];
    let mut run = Run::of(Pool::new(
        vec![l],
        vec![offer(device("l", 0), Backend::Cuda, 6, &costs)],
    ));
    let taken = run.pool.apply(submit_items(graph, 400), 1.0);
    assert!(taken.is_ok(), "refused: {taken:?}");
    run.at = 1.0;
    let waiting = [Place::Waiting, Place::Waiting];
    assert_eq!(run.places("rl"), waiting);
    let join = |name: &str, trust| Change::Join {
        member: Some(member(name, trust)),
        offer: offer(device(name, 0), Backend::Cuda, 2, &costs),
    };
    run.apply(join("outside", Outside), 1.0);
    assert_eq!(run.places("rl"), waiting);
    run.apply(join("owner", Owner), 1.0);
    assert_eq!(run.places("rl"), [copies(&["owner"]), on("l")]);
}

/// A job of one atomic part `p` of the unit `u`, of 8 GiB and `priority`, with 1000 items.
fn other(priority: u32) -> Change {
    submit_items(
        job(
            "o",
            priority,
            vec![input("y", Owner)],
            vec![part("p", "u", Mark::Atomic, 8)],
            vec![edge("y", Some("p")), edge("p", None)],
        ),
        1000,
    )
}

/// A pool of `l`, which only `learn` fits, and of `x`, of 16 GiB, where a copy of `rollout` would
/// take 0.2 s an item and `o`, of priority `theirs`, runs one in `seconds`; and the loop submitted
/// after it, of priority `ours`.
fn beside_another(seconds: f64, theirs: u32, ours: u32) -> Run {
    let costs = [("roll", 0.2), ("learn", 0.05), ("u", seconds)];
    let mut run = Run::of(Pool::new(
        vec![member("l", Owner), member("x", Owner)],
        vec![
            offer(device("l", 0), Backend::Cuda, 6, &costs),
            offer(device("x", 0), Backend::Cuda, 16, &costs),
        ],
    ));
    run.apply(other(theirs), 1.0);
    assert_eq!(run.places("o"), [on("x")]);
    let mut graph = rl(4, 2);
    graph.job.priority = ours;
    run.apply(submit_items(graph, 1000), 1.0);
    run
}

/// A loop is never on a share's trial: one that went back would send the learner to waiting with
/// its copies, and its state would be lost. Its copy placed beside another job's part, where the
/// sum scores above leaving it out, is placed for good: whatever the two then measure, and however
/// long after, no trial of it ends. Where the sum scores below, the loop waits: it is not placed to
/// be tried, as a job with no state is.
#[test]
fn a_loop_s_copy_beside_another_job_s_part_is_on_no_trial() {
    let mut run = beside_another(0.01, 1, 10);
    let placed = [copies(&["x"]), on("l")];
    assert_eq!(run.places("rl"), placed);
    // Each a hundred times and more what it was stated at, through any share's seconds and past.
    for _ in 0..2 * (TRIAL_STEPS + SHARE_STEPS) {
        for (job, part, seconds) in [("rl", "rollout", 40.0), ("o", "p", 4.0)] {
            let record = run.step(job, part, "x", seconds);
            assert!(record.trials.is_empty(), "{:#?}", record.trials);
        }
    }
    let record = run.apply(Change::Tick, 100_000.0);
    assert!(record.trials.is_empty(), "{:#?}", record.trials);
    assert_eq!(run.places("rl"), placed);

    // `o` of twice the priority and 1 s an item, a copy of 0.2 s: beside it the two score 2.2 / 1.2
    // at the sum, under `o`'s 2 alone and within the sum's band of it, where a share is tried.
    let run = beside_another(1.0, 2, 1);
    assert_eq!(run.places("rl"), [Place::Waiting, Place::Waiting]);
}

/// `learn` holds state and stays where it is through what moves only the job's copies, so its
/// runner runs on: once past its settled window, every step it tells is counted, across a copy
/// added on a device that joins and across one lost with a device that leaves. What becomes of the
/// copies' own steps in such a move is not this test's.
#[test]
fn a_learner_s_steps_go_on_being_counted_through_a_move_of_its_copies() {
    let mut run = Run::new(0.5, &[("a", 2, 1.0)]);
    run.apply(submit_items(rl(4, 2), 400), 1.0);
    assert_eq!(run.places("rl"), [copies(&["a"]), on("l")]);
    // The learner's steps counted past its window.
    let past = |run: &Run| -> u64 {
        (run.pool.shared("rl", "learn", &device("l", 0), &[]).iter())
            .map(|s| s.count)
            .sum()
    };
    run.steps("learn", "l", TRIAL_STEPS + 3, 0.5);
    assert_eq!(past(&run), 3);

    let began = run.pool.arranged("rl");
    let join = Change::Join {
        member: Some(member("b", Owner)),
        offer: offer(device("b", 0), Backend::Cuda, 2, &[("roll", 1.0)]),
    };
    run.apply(join, 1.0);
    assert_eq!(run.places("rl"), [copies(&["a", "b"]), on("l")]);
    let joined = run.pool.arranged("rl");
    assert_ne!(joined, began);
    run.steps("learn", "l", 1, 0.5);
    assert_eq!(past(&run), 4, "after a copy is added");

    let leave = Change::Leave {
        device: device("a", 0),
    };
    run.apply(leave, 1.0);
    assert_eq!(run.places("rl"), [copies(&["b"]), on("l")]);
    assert_ne!(run.pool.arranged("rl"), joined);
    run.steps("learn", "l", 1, 0.5);
    assert_eq!(past(&run), 5, "after a copy is lost");
}
