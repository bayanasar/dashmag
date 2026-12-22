//! M-2: the rules that place a loop's copies of `rollout`, keep them where they are or take them
//! off, and leave its learner alone, one condition of a rule a test. `rollouts.rs` places the same
//! job and shows what the rules come to; each test here fails without the condition it names. The
//! figures keep off the edge of a rule: each holds with the version period about a third longer or
//! shorter than its formula gives it.

mod common;

use std::collections::BTreeMap;

use common::*;
use mag_by::{Backend, Change, Dtype, Graph, Mark, Move, Place, Record, Removal};
use mag_mortar::{FETCH_BYTES_PER_SECOND, Pool, SHARE_STEPS, TRIAL_SHARE, TRIAL_STEPS};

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
    /// How many items were stepped.
    items: u64,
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
            items: 0,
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
        let there = self.there(job, part, member);
        self.told_after(job, part, member, seconds, seconds / f64::from(there))
    }

    /// How many copies of `part` of `job` `member`'s device holds.
    fn there(&self, job: &str, part: &str, member: &str) -> u32 {
        let index = usize::from(part == "learn");
        (self.pool.arrangement(job)).map_or(1, |a| a.copies(index, &device(member, 0)).max(1))
    }

    /// [`Run::step`], its end told `after` seconds after the change before it.
    fn told_after(
        &mut self,
        job: &str,
        part: &str,
        member: &str,
        seconds: f64,
        after: f64,
    ) -> Record {
        let there = self.there(job, part, member);
        let told = self.told.entry((part.into(), member.into())).or_default();
        let turn = *told;
        *told += 1;
        let item = self.items;
        self.items += 1;
        let device = device(member, 0);
        let step = Change::Step {
            job: job.into(),
            part: part.into(),
            item,
            device,
            arrangement: self.pool.arranged(job).unwrap(),
            seconds,
            settled: true,
            copy: (turn % u64::from(there)) as u32,
            sent: 0,
            version: 0,
            seed: None,
            took: vec![],
        };
        self.apply(step, after)
    }

    /// `n` steps of `rl`'s `part` on `member`'s device, each in `seconds`.
    fn steps(&mut self, part: &str, member: &str, n: u64, seconds: f64) {
        for _ in 0..n {
            self.step("rl", part, member, seconds);
        }
    }

    /// `n` items of `rl` run by `rollout` on `member`'s device in `seconds` each, and taken: both
    /// parts' results are told, so that no move would run them again.
    fn items(&mut self, member: &str, n: u64, seconds: f64) {
        for _ in 0..n {
            let item = self.items;
            self.step("rl", "rollout", member, seconds);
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
                self.apply(result, 0.001);
            }
        }
    }

    /// How many copies of `rl`'s `rollout` `member`'s device holds.
    fn count(&self, member: &str) -> u32 {
        (self.pool.arrangement("rl").unwrap()).copies(0, &device(member, 0))
    }

    /// The items a second the pool rates `rl` at.
    fn rate(&self) -> f64 {
        self.pool.rate("rl").unwrap().0
    }
}

/// The steps a copy tells before the pool has its figure at its count: its window, and a share's
/// past it.
const MEASURED: u64 = TRIAL_STEPS + SHARE_STEPS;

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
/// on `a` and `b` under K = 4 make a period of 2 s, and at a staleness of 2 a copy is bound to two
/// of them less the learner's step of 0.5 s. `b` fetches a version from the coordinator in 3 s, and
/// the learner's member gives it there in 0.1 s: `b`'s item is well within the bound and its
/// results are too old all the same. It is not counted, and is taken off once its figure settles,
/// its item and both hops of its lag said against the bound. Where `b` fetches as fast as any, it
/// is counted and stays.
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

/// Two copies on a device take turns of it, so where they gain nothing each takes twice as long an
/// item: `d` runs one in 16 s, and two in 31.2 s each, 1.03 of what one ran. Under K = 16 beside
/// `a`'s 1 s the period is 15 s, and at a staleness of 2 an item may take two of them less the
/// learner's step, 29.6 s: at one copy `d` is within it, and at two, though it runs no fewer items,
/// every one is too old to take. The raise goes back once it is measured; `d` keeps its one copy,
/// counted, and is not raised again, however long the job runs on.
#[test]
fn a_raise_that_puts_a_device_s_items_past_the_bound_goes_back() {
    let mut run = Run::new(0.5, &[("a", 2, 1.0), ("d", 5, 16.0)]);
    run.apply(submit_items(rl(16, 2), 4000), 1.0);
    let placed = [copies(&["a", "d"]), on("l")];
    assert_eq!(run.places("rl"), placed);
    run.steps("learn", "l", TRIAL_STEPS, 0.5);
    run.items("a", MEASURED, 1.0);
    run.items("d", MEASURED, 16.0);
    assert!(close(run.rate(), 1.0 + 1.0 / 16.0), "{}", run.rate());
    run.tick();
    assert_eq!(run.count("d"), 2, "raised, on trial");

    run.items("d", 2 * MEASURED, 31.2);
    run.tick();
    assert_eq!(run.count("d"), 1, "its items past the bound at two copies");
    assert_eq!(run.places("rl"), placed);
    assert!(close(run.rate(), 1.0 + 1.0 / 16.0), "{}", run.rate());
    for _ in 0..3 {
        run.items("d", MEASURED, 16.0);
        run.tick();
        assert_eq!(run.count("d"), 1);
        assert_eq!(run.places("rl"), placed);
        assert!(!run.pool.late_due());
    }
    let replayed = Pool::replay(run.pool.ledger()).unwrap();
    assert_eq!(replayed.ledger(), run.pool.ledger());
}

/// A device that joins under `name`, of `gib` GiB, where a rollout takes `seconds`.
fn joins(name: &str, gib: u64, seconds: f64) -> Change {
    Change::Join {
        member: Some(member(name, Owner)),
        offer: offer(
            device(name, 0),
            Backend::Cuda,
            gib,
            &[("roll", seconds), ("learn", 0.05), ("u", 0.01)],
        ),
    }
}

/// Two copies within the bound when they were raised, and kept, are past it once the period is
/// shorter: `d` alone makes one of 250 s, and with `a`, 16 times as fast, which joins, one of
/// 15 s. Once `a`'s own figure has settled the loop's next run, which is due, takes the count
/// back to one and says so as of any late copy, a copy's item and lag at two against the bound;
/// `d` stays, counted, at one.
#[test]
fn copies_raised_within_the_bound_go_back_once_a_shorter_period_puts_them_past_it() {
    let mut run = Run::new(0.5, &[("d", 5, 16.0)]);
    run.apply(submit_items(rl(16, 2), 4000), 1.0);
    run.steps("learn", "l", TRIAL_STEPS, 0.5);
    run.items("d", MEASURED, 16.0);
    run.tick();
    run.items("d", 2 * MEASURED, 31.2);
    run.tick();
    assert_eq!(run.count("d"), 2, "the raise pays, and stays");
    assert!(!run.pool.late_due());
    run.apply(joins("a", 2, 1.0), 1.0);
    assert_eq!(run.places("rl"), [copies(&["a", "d"]), on("l")]);

    run.items("d", 2 * TRIAL_STEPS, 31.2);
    assert!(!run.pool.late_due(), "`a` has told no step");
    run.items("a", TRIAL_STEPS, 1.0);
    assert!(run.pool.late_due());
    let record = run.tick();
    let [(member, seconds, bound)] = &late(&record)[..] else {
        panic!("{record:#?}")
    };
    assert_eq!(member, "d");
    let lag = 2.0 * VERSION / FETCH_BYTES_PER_SECOND;
    assert!(close(*seconds, 31.2 + lag), "{seconds}");
    assert!(16.0 < *bound && *bound < 31.2, "{bound}");
    // The count alone changed: `d` was not taken off and spread onto again.
    assert_eq!(record.chosen, None);
    assert_eq!(run.count("d"), 1);
    assert_eq!(run.places("rl"), [copies(&["a", "d"]), on("l")]);
    assert!(close(run.rate(), 1.0 + 1.0 / 16.0), "{}", run.rate());
    assert!(!run.pool.late_due());
}

/// A raise its trial did not judge, for want of steps by its deadline, keeps its count, and is
/// weighed by the rule once the count is measured: past the bound it goes back, and counts as
/// tried, so that the next run does not raise it to be measured late again.
#[test]
fn a_count_gone_back_as_late_is_not_raised_to_again_though_no_trial_judged_it() {
    let mut run = Run::new(0.5, &[("a", 2, 1.0), ("d", 5, 16.0)]);
    run.apply(submit_items(rl(16, 2), 4000), 1.0);
    run.steps("learn", "l", TRIAL_STEPS, 0.5);
    run.items("a", MEASURED, 1.0);
    run.items("d", MEASURED, 16.0);
    run.tick();
    let record = run.apply(Change::Tick, 100_000.0);
    assert_eq!(record.trials.len(), 1, "{:#?}", record.trials);
    assert!(!record.trials[0].went_back);
    assert_eq!(run.count("d"), 2, "not judged");
    // One step short of the count's figure, nothing is late; with it, the copies are.
    run.items("d", 2 * MEASURED - 1, 31.2);
    assert!(!run.pool.late_due());
    run.items("d", 1, 31.2);
    assert!(run.pool.late_due());
    run.tick();
    assert_eq!(run.count("d"), 1);
    for _ in 0..3 {
        run.items("d", MEASURED, 16.0);
        run.tick();
        assert_eq!(run.count("d"), 1);
    }
}

/// A count goes back to the one before it and no further than the rule asks: of 8 s an item
/// alone, 15.8 s at two copies and 31.3 s at four, beside `a`'s 1 s under K = 16, a period of about
/// 14 s, `d` is past the bound at four and within it at two, and stays at two.
#[test]
fn four_copies_past_the_bound_go_back_to_two_that_are_within_it() {
    // `d` would hold `learn` too, and does not carry its unit.
    let rolls = mag_by::Member {
        units: Some(vec![unit("roll")]),
        ..member("d", Owner)
    };
    let mut run = Run::of(Pool::new(
        vec![member("l", Owner), member("a", Owner), rolls],
        vec![
            offer(device("l", 0), Backend::Cuda, 6, &[("learn", 0.5)]),
            offer(device("a", 0), Backend::Cuda, 2, &[("roll", 1.0)]),
            offer(device("d", 0), Backend::Cuda, 9, &[("roll", 8.0)]),
        ],
    ));
    run.apply(submit_items(rl(16, 2), 4000), 1.0);
    let placed = [copies(&["a", "d"]), on("l")];
    assert_eq!(run.places("rl"), placed);
    run.steps("learn", "l", TRIAL_STEPS, 0.5);
    run.items("a", MEASURED, 1.0);
    run.items("d", MEASURED, 8.0);
    run.tick();
    assert_eq!(run.count("d"), 2);
    run.items("d", 2 * MEASURED, 15.8);
    run.tick();
    assert_eq!(run.count("d"), 4, "two were judged, and stayed");
    // Its trial left unjudged, the rule alone sends the count back.
    let record = run.apply(Change::Tick, 100_000.0);
    assert!(!record.trials[0].went_back);
    run.items("d", 4 * MEASURED, 31.3);
    assert_eq!(run.count("d"), 4);
    for _ in 0..3 {
        run.tick();
        assert_eq!(run.count("d"), 2);
        assert_eq!(run.places("rl"), placed);
        run.items("d", 2 * MEASURED, 15.8);
    }
    assert!(close(run.rate(), 1.0 + 2.0 / 15.8), "{}", run.rate());
}

/// The last device of a loop is never taken off, and more than one copy on it goes back all the
/// same: `d` runs an item in 10 s alone, and two in 19.5 s each. Under K = 1 and a staleness of 2
/// one copy is within its bound, two periods of its own item less the learner's step; two are past
/// theirs, of two periods of 9.75 s less the step. The count goes back to one, is not raised again,
/// and the one copy stays.
#[test]
fn two_copies_past_the_bound_on_the_last_device_go_back_to_one() {
    let mut run = Run::new(0.5, &[("d", 5, 10.0)]);
    run.apply(submit_items(rl(1, 2), 4000), 1.0);
    let placed = [copies(&["d"]), on("l")];
    assert_eq!(run.places("rl"), placed);
    run.steps("learn", "l", TRIAL_STEPS, 0.5);
    run.items("d", MEASURED, 10.0);
    run.tick();
    assert_eq!(run.count("d"), 2, "raised, on trial");

    run.items("d", 2 * MEASURED, 19.5);
    run.tick();
    assert_eq!(run.count("d"), 1, "its items past the bound at two copies");
    for _ in 0..3 {
        run.items("d", MEASURED, 10.0);
        assert!(!run.pool.late_due());
        run.tick();
        assert_eq!(run.count("d"), 1);
        assert_eq!(run.places("rl"), placed);
    }
}

fn leaves(name: &str) -> Change {
    Change::Leave {
        device: device(name, 0),
    }
}

/// `run` with four jobs that wait, their need more than any device meets: with four devices each
/// may go on, a run has more candidates than it lists one by one, and is greedy.
fn crowd(mut run: Run) -> Run {
    for k in 0..4 {
        let mut waits = job(
            &format!("waits{k}"),
            1,
            vec![input("y", Owner)],
            vec![part("p", "u", Mark::Atomic, 1)],
            vec![edge("y", Some("p")), edge("p", None)],
        );
        waits.job.need.rate_per_second = Some(1e9);
        run.apply(submit_items(waits, 10), 1.0);
    }
    run
}

/// [`crowd`] of a pool of a device for each of `offers`: a member's name and its GiB, each with the
/// costs `costs`.
fn crowded(costs: &[(&str, f64)], offers: &[(&str, u64)]) -> Run {
    let members = offers.iter().map(|o| member(o.0, Owner)).collect();
    let offers = (offers.iter())
        .map(|&(m, gib)| offer(device(m, 0), Backend::Cuda, gib, costs))
        .collect();
    crowd(Run::of(Pool::new(members, offers)))
}

/// In a greedy run too the learner stays where its state is: the loop's last copy lost, a device
/// joins that `learn` would fit and run ten times as fast on. A copy goes there, and `learn` does
/// not.
#[test]
fn a_greedy_run_places_a_loop_s_copies_again_around_its_learner() {
    let costs = [("roll", 1.0), ("learn", 0.5), ("u", 0.01)];
    let mut run = crowded(&costs, &[("l", 6), ("a", 2), ("s", 1), ("t", 1)]);
    let record = run.apply(submit_items(rl(4, 2), 400), 1.0);
    assert!(record.greedy);
    assert_eq!(run.places("rl"), [copies(&["a"]), on("l")]);
    run.apply(leaves("a"), 1.0);
    assert_eq!(run.places("rl"), [Place::Waiting, on("l")]);
    let record = run.apply(joins("c", 16, 1.0), 1.0);
    assert!(record.greedy);
    assert_eq!(run.places("rl"), [copies(&["c"]), on("l")]);
}

/// Nor does it take a learner placed already for one it places: `o`, which only `l` holds, goes
/// there beside `learn`, and the loop's copies, lost, are placed again with `o` there.
#[test]
fn a_greedy_run_places_beside_a_learner_and_its_copies_again_after() {
    let costs = [("roll", 1.0), ("learn", 0.05), ("u", 0.01)];
    let mut offers = vec![offer(device("l", 0), Backend::Cuda, 16, &costs)];
    for (m, gib) in [("a", 2), ("s", 1), ("t", 1)] {
        offers.push(offer(device(m, 0), Backend::Cuda, gib, &costs));
    }
    let l = mag_by::Member {
        units: Some(vec![unit("learn"), unit("u")]),
        ..member("l", Owner)
    };
    let others = ["a", "s", "t"].map(|m| member(m, Owner));
    let members = std::iter::once(l).chain(others).collect();
    let mut run = crowd(Run::of(Pool::new(members, offers)));
    run.apply(submit_items(rl(4, 2), 400), 1.0);
    assert_eq!(run.places("rl"), [copies(&["a"]), on("l")]);
    let record = run.apply(other(1), 1.0);
    assert!(record.greedy);
    assert_eq!(run.places("o"), [on("l")]);
    run.apply(leaves("a"), 1.0);
    assert_eq!(run.places("rl"), [Place::Waiting, on("l")]);
    let record = run.apply(joins("b", 2, 1.0), 1.0);
    assert!(record.greedy);
    assert_eq!(run.places("rl"), [copies(&["b"]), on("l")]);
    assert_eq!(run.places("o"), [on("l")]);
}

/// The loop `rl`, K = `take`, with a third part, `score`, atomic and with no state, of `gib` GiB,
/// that reads the job's items on its own.
fn scoring(take: u32, gib: u64) -> Graph {
    let mut graph = rl(take, 2);
    graph.parts.push(part("score", "score", Mark::Atomic, gib));
    graph.edges.push(edge("x", Some("score")));
    graph.edges.push(edge("score", None));
    graph.check().unwrap();
    graph
}

/// [`scoring`] placed: `learn` on `l`, `rollout` on `a` and on `d`, raised to two copies there, and
/// `score` on `s`, which `d` carries too, a hundred times slower.
fn scored(gib: u64) -> Run {
    let only = |name: &str, units: &[&str]| mag_by::Member {
        units: Some(units.iter().map(|u| unit(u)).collect()),
        ..member(name, Owner)
    };
    let holds =
        |m: &str, gib: u64, costs: &[(&str, f64)]| offer(device(m, 0), Backend::Cuda, gib, costs);
    let mut run = Run::of(Pool::new(
        vec![
            only("l", &["learn"]),
            only("a", &["roll"]),
            only("d", &["roll", "score"]),
            only("s", &["score"]),
        ],
        vec![
            holds("l", 6, &[("learn", 0.5)]),
            holds("a", 2, &[("roll", 1.0)]),
            holds("d", 5, &[("roll", 5.0), ("score", 1.0)]),
            holds("s", 2, &[("score", 0.01)]),
        ],
    ));
    run.apply(submit_items(scoring(16, gib), 4000), 1.0);
    let placed = [copies(&["a", "d"]), on("l"), on("s")];
    assert_eq!(run.places("rl"), placed);
    run.items("a", MEASURED, 1.0);
    run.items("d", MEASURED, 5.0);
    for item in 0..run.items {
        let result = Change::Result {
            job: "rl".into(),
            part: "score".into(),
            item,
            member: "s".into(),
            hash: format!("sha256:{item:064x}"),
            dtype: Dtype::Bf16,
            shape: vec![1],
        };
        run.apply(result, 0.001);
    }
    run.tick();
    assert_eq!((run.places("rl"), run.count("d")), (placed.to_vec(), 2));
    run
}

/// A part with no state lost, the job waits with its other parts where they are, and is placed
/// whole once a device holds the part: the copies of `rollout` that stayed fill their devices, and
/// are not counted against themselves. Both of `d`'s stay.
#[test]
fn a_part_lost_beside_copies_that_stay_is_placed_again() {
    let mut run = scored(1);
    // `d` is full but for 1 GiB, and `s` alone takes `score` in good time.
    run.apply(leaves("s"), 1.0);
    let mut t = joins("t", 2, 1.0);
    if let Change::Join { member, offer } = &mut t {
        member.as_mut().unwrap().units = Some(vec![unit("score")]);
        offer.costs[0].unit = unit("score");
        offer.costs[0].seconds_per_step = 0.01;
    }
    run.apply(t, 1.0);
    let places = run.places("rl");
    assert_eq!(places[..2], [copies(&["a", "d"]), on("l")]);
    assert_ne!(places[2], Place::Waiting);
    assert_eq!(run.count("d"), 2);
}

/// Where the part lost goes on a device its job's copies fill, the copies make room: `score`, of
/// 2 GiB, fits nowhere but on `d`, of 5, beside one copy of 2 and not beside two. `d`'s copies go,
/// and their count with them.
#[test]
fn copies_that_leave_no_room_for_a_part_lost_give_up_their_device_and_its_count() {
    let mut run = scored(2);
    run.apply(leaves("s"), 1.0);
    assert_eq!(run.places("rl"), [copies(&["a"]), on("l"), on("d")]);
    assert!(run.pool.arrangement("rl").unwrap().counts.is_empty());
}

/// The service `serve`, copies of 4 GiB of the unit `u`.
fn serve() -> Change {
    Change::Submit {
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
    }
}

/// A squeeze frees a device for what a job has yet to place, not for what it has there: a service
/// has copies beside `learn` on `l` and on `x` and `y`, and the loop, its one copy lost, needs a
/// device for another. The service gives up `x` or `y`, and keeps its copy on `l`.
#[test]
fn a_squeeze_for_a_loop_s_copy_leaves_its_learner_s_device_alone() {
    let only = |name: &str, units: &[&str]| mag_by::Member {
        units: Some(units.iter().map(|u| unit(u)).collect()),
        ..member(name, Owner)
    };
    // The learner bounds the loop at one copy, so that it takes no device it does not need.
    let costs = [("roll", 1.0), ("learn", 4.0), ("u", 0.01), ("h", 0.01)];
    let holds = |m: &str, gib: u64| offer(device(m, 0), Backend::Cuda, gib, &costs);
    let mut run = Run::of(Pool::new(
        vec![
            only("l", &["learn", "u"]),
            only("a", &["roll"]),
            only("x", &["roll", "u", "h"]),
            only("y", &["roll", "u", "h"]),
        ],
        vec![holds("l", 11), holds("a", 2), holds("x", 4), holds("y", 4)],
    ));
    // `x` and `y` held while the loop is placed, and freed for the service after.
    for k in 0..2 {
        let held = job(
            &format!("h{k}"),
            1,
            vec![input("y", Owner)],
            vec![part("p", "h", Mark::Atomic, 4)],
            vec![edge("y", Some("p")), edge("p", None)],
        );
        run.apply(submit_items(held, 100), 1.0);
    }
    run.apply(submit_items(rl(4, 2), 400), 1.0);
    assert_eq!(run.places("rl"), [copies(&["a"]), on("l")]);
    run.apply(serve(), 1.0);
    // Past the deadline of the service's trial beside the learner, which is not judged.
    run.apply(Change::End { job: "h0".into() }, 1000.0);
    run.apply(Change::End { job: "h1".into() }, 1.0);
    assert_eq!(run.places("serve"), [copies(&["l", "x", "y"])]);

    run.apply(leaves("a"), 1.0);
    let Place::Copies(serve) = &run.places("serve")[0] else {
        panic!("{:?}", run.places("serve"))
    };
    assert_eq!(serve.len(), 2, "one device given up: {serve:?}");
    assert!(serve.contains(&device("l", 0)), "{serve:?}");
    let [Place::Copies(rollouts), learner] = &run.places("rl")[..] else {
        panic!("{:?}", run.places("rl"))
    };
    assert_eq!((rollouts.len(), learner), (1, &on("l")));
}

/// Nor for the copies it has: `score` lost, and `x`, the one device for it, full. The service gives
/// up its copy there, and keeps the one on `a` beside `rollout`, which stays.
#[test]
fn a_squeeze_for_a_part_lost_leaves_the_devices_of_the_copies_alone() {
    let only = |name: &str, units: &[&str]| mag_by::Member {
        units: Some(units.iter().map(|u| unit(u)).collect()),
        ..member(name, Owner)
    };
    let costs = [("roll", 1.0), ("learn", 4.0), ("score", 0.01), ("u", 0.01)];
    let holds = |m: &str, gib: u64| offer(device(m, 0), Backend::Cuda, gib, &costs);
    let mut run = Run::of(Pool::new(
        vec![
            only("l", &["learn"]),
            only("a", &["roll", "u"]),
            only("s", &["score"]),
            only("x", &["score", "u"]),
            only("y", &["u"]),
        ],
        vec![
            holds("l", 6),
            holds("a", 6),
            holds("s", 2),
            holds("x", 4),
            holds("y", 4),
        ],
    ));
    run.apply(serve(), 1.0);
    run.apply(submit_items(scoring(4, 1), 400), 1.0);
    assert_eq!(run.places("serve"), [copies(&["a", "x", "y"])]);
    assert_eq!(run.places("rl"), [copies(&["a"]), on("l"), on("s")]);

    run.apply(leaves("s"), 1000.0);
    assert_eq!(run.places("rl"), [copies(&["a"]), on("l"), on("x")]);
    assert_eq!(run.places("serve"), [copies(&["a", "y"])]);
}

/// `learn` and the copies on `a` and `b` told as many steps as settle their figures, `b`'s `b`
/// seconds each, and the loop run.
fn all_settle(run: &mut Run, b: f64) {
    run.steps("learn", "l", TRIAL_STEPS, 0.5);
    run.steps("rollout", "a", TRIAL_STEPS, 1.0);
    run.steps("rollout", "b", TRIAL_STEPS, b);
    run.tick();
}

/// The device rule holds for a copy a running loop would add as for one it has: `b`, taken off at
/// its settled 9 s against a bound of 3.6 s, leaves and joins again as it was, and the figure the
/// pool kept of it keeps the loop from spreading back onto it. One it has no figure of is spread
/// onto, and that one's joining with another offer says nothing of `b`.
#[test]
fn a_device_known_late_that_joins_again_gets_no_copy_of_a_running_loop() {
    let mut run = Run::new(0.5, &[("a", 2, 1.0)]);
    run.apply(joins("b", 2, 1.0), 1.0);
    run.apply(submit_items(rl(4, 2), 400), 1.0);
    all_settle(&mut run, 9.0);
    let without = [copies(&["a"]), on("l")];
    assert_eq!(run.places("rl"), without);
    run.apply(leaves("b"), 1.0);
    let record = run.apply(joins("b", 2, 1.0), 1.0);
    assert_eq!(run.places("rl"), without);
    // Nor is a move onto it weighed.
    let on_b = |p: &Place| matches!(p, Place::Copies(on) if on.contains(&device("b", 0)));
    assert!(
        (record.candidates.iter())
            .flat_map(|c| &c.arrangements)
            .all(|a| !a.places.iter().any(on_b)),
        "{record:#?}"
    );
    run.apply(joins("c", 2, 1.0), 1.0);
    assert_eq!(run.places("rl"), [copies(&["a", "c"]), on("l")]);
    run.apply(joins("c", 2, 1.1), 1.0);
    run.apply(leaves("b"), 1.0);
    run.apply(joins("b", 2, 1.0), 1.0);
    assert_eq!(run.places("rl"), [copies(&["a", "c"]), on("l")]);
}

/// A device that joins again with another offer is another device to the rule: `b`, late at 9 s,
/// leaves and joins with its costs measured again. A copy is placed there to be measured, and is
/// judged by the steps it runs now: kept at 1 s, taken off at 9 s.
#[test]
fn a_device_known_late_that_joins_with_another_offer_is_measured_anew() {
    for (now, stays) in [(1.0, true), (9.0, false)] {
        let mut run = Run::new(0.5, &[("a", 2, 1.0), ("b", 2, 1.0)]);
        run.apply(submit_items(rl(4, 2), 400), 1.0);
        all_settle(&mut run, 9.0);
        let (without, with) = ([copies(&["a"]), on("l")], [copies(&["a", "b"]), on("l")]);
        assert_eq!(run.places("rl"), without);
        run.apply(leaves("b"), 1.0);
        run.apply(joins("b", 2, 1.1), 1.0);
        assert_eq!(run.places("rl"), with);
        let on_b = |m: &mag_by::Measured| m.device == device("b", 0);
        assert!(!run.pool.measured().iter().any(on_b));
        run.steps("rollout", "b", TRIAL_STEPS - 1, now);
        run.tick();
        assert_eq!(run.places("rl"), with, "not judged before it has settled");
        run.steps("rollout", "b", 1, now);
        run.tick();
        assert_eq!(run.places("rl"), if stays { with } else { without });
    }
}

/// A raise of the copies that goes back does not begin the learner's count of steps again: `d` runs
/// fewer items a second with two copies than with one, its trial takes the count back, and
/// `learn`, on its own device, is past its window all along.
#[test]
fn a_learner_s_steps_go_on_being_counted_through_a_raise_that_goes_back() {
    let mut run = Run::new(0.5, &[("d", 5, 10.0)]);
    run.apply(submit_items(rl(16, 2), 4000), 1.0);
    let past = |run: &Run| -> u64 {
        (run.pool.shared("rl", "learn", &device("l", 0), &[]).iter())
            .map(|s| s.count)
            .sum()
    };
    run.steps("learn", "l", TRIAL_STEPS + 3, 0.5);
    assert_eq!(past(&run), 3);
    run.items("d", MEASURED, 10.0);
    run.tick();
    assert_eq!(run.count("d"), 2);
    run.steps("learn", "l", 1, 0.5);
    assert_eq!(past(&run), 4, "after the raise");
    run.items("d", 2 * MEASURED, 30.0);
    assert_eq!(run.count("d"), 1, "gone back");
    run.steps("learn", "l", 1, 0.5);
    assert_eq!(past(&run), 5, "after it went back");
}

/// A learner with another job's part beside it, placed there after it, is where it was: when the
/// loop's last copy is lost, the copies are placed again. Only a learner placed from waiting is
/// kept off a device another job's part is on.
#[test]
fn a_loop_whose_learner_has_a_job_beside_it_gets_its_copies_back() {
    let costs = [("roll", 1.0), ("learn", 0.05), ("u", 0.01)];
    let l = mag_by::Member {
        units: Some(vec![unit("learn"), unit("u")]),
        ..member("l", Owner)
    };
    let mut run = Run::of(Pool::new(
        vec![l, member("a", Owner)],
        vec![
            offer(device("l", 0), Backend::Cuda, 16, &costs),
            offer(device("a", 0), Backend::Cuda, 2, &costs),
        ],
    ));
    run.apply(submit_items(rl(4, 2), 400), 1.0);
    run.apply(other(1), 1.0);
    assert_eq!(run.places("rl"), [copies(&["a"]), on("l")]);
    assert_eq!(run.places("o"), [on("l")]);
    run.apply(leaves("a"), 1.0);
    assert_eq!(run.places("rl"), [Place::Waiting, on("l")]);
    run.apply(joins("b", 2, 1.0), 1.0);
    assert_eq!(run.places("rl"), [copies(&["b"]), on("l")]);
    assert_eq!(run.places("o"), [on("l")]);
}

/// The learner's own settled figure rates a loop as its copies' do theirs, for any job of its unit
/// after: stated at 0.5 s a step and measured at 6 s, it bounds the next loop at 4 items in 6 s,
/// under its copies' 2 a second.
#[test]
fn a_loop_is_rated_at_the_figure_its_learner_s_unit_settled_at() {
    let mut run = Run::new(0.5, &[("a", 2, 1.0), ("b", 2, 1.0)]);
    run.apply(submit_items(rl(4, 2), 400), 1.0);
    assert!(close(run.rate(), 2.0), "{}", run.rate());
    run.steps("learn", "l", TRIAL_STEPS, 6.0);
    run.apply(Change::End { job: "rl".into() }, 1.0);
    let again = rollout_and_learn("again", (4, 2), (2, 6));
    run.apply(submit_items(again, 400), 1.0);
    let (rate, _) = run.pool.rate("again").unwrap();
    assert!(close(rate, 4.0 / 6.0), "{rate}");
}

/// A device's count of copies goes with it: `d`, raised to two, leaves and joins again, and holds
/// one copy, whether the loop has copies elsewhere meanwhile or its copies wait.
#[test]
fn a_raised_device_that_leaves_and_joins_again_holds_one_copy() {
    for beside in [&[("a", 2, 1.0), ("d", 5, 10.0)][..], &[("d", 5, 10.0)][..]] {
        let mut run = Run::new(0.5, beside);
        run.apply(submit_items(rl(16, 2), 4000), 1.0);
        for &(m, _, seconds) in beside {
            run.items(m, MEASURED, seconds);
        }
        run.tick();
        assert_eq!(run.count("d"), 2);
        let placed = run.places("rl");
        run.apply(leaves("d"), 1.0);
        assert!(run.pool.arrangement("rl").unwrap().counts.is_empty());
        run.apply(joins("d", 5, 10.0), 1.0);
        assert_eq!(run.places("rl"), placed);
        assert_eq!(run.count("d"), 1);
    }
}

/// A loop is planned as it would be submitted, though it is given no items to plan with: where it
/// goes does not depend on how many.
#[test]
fn a_loop_is_planned_where_its_submission_would_place_it() {
    let run = Run::new(0.5, &[("a", 2, 1.0), ("b", 2, 1.0)]);
    let planned = run.pool.plan(&rl(4, 2), &Stamp::default(), 1.0).unwrap();
    let chosen = &planned.candidates[planned.chosen.expect("placed")];
    assert_eq!(
        chosen.arrangements[0].places,
        [copies(&["a", "b"]), on("l")]
    );
    assert!(run.pool.arrangement("rl").is_none());
}

/// A greedy run too puts no learner from waiting beside another job's part: `x`, where `o` runs, is
/// where `learn` would run fastest, and it goes on `l`, its copy on `x`.
#[test]
fn a_greedy_run_keeps_a_learner_off_another_job_s_device() {
    let costs = |learn: f64| [("roll", 1.0), ("learn", learn), ("u", 0.01)];
    let (slow, fast) = (costs(0.5), costs(0.05));
    let devices = [
        ("l", 6, &slow),
        ("x", 16, &fast),
        ("s", 1, &slow),
        ("t", 1, &slow),
    ];
    let mut run = crowd(Run::of(Pool::new(
        devices.map(|(m, ..)| member(m, Owner)).to_vec(),
        devices
            .map(|(m, gib, costs)| offer(device(m, 0), Backend::Cuda, gib, costs))
            .to_vec(),
    )));
    run.apply(other(1), 1.0);
    assert_eq!(run.places("o"), [on("x")]);
    let mut graph = rl(4, 2);
    graph.job.priority = 10;
    let record = run.apply(submit_items(graph, 400), 1.0);
    assert!(record.greedy);
    assert_eq!(run.places("rl"), [copies(&["x"]), on("l")]);
}

/// What `rollout` reads itself is its weights and its inputs: where either alone keeps it off
/// every device, the versions' level is not what does, and the loop waits.
#[test]
fn a_loop_whose_rollouts_own_weights_or_inputs_have_no_device_waits() {
    for (weights, input) in [(Owner, Outside), (Outside, Owner)] {
        let mut graph = rl(4, 2);
        graph.parts[0].weights[0].keep = weights;
        graph.inputs[0].keep = input;
        let l = mag_by::Member {
            units: Some(vec![unit("learn")]),
            ..member("l", Owner)
        };
        let mut run = Run::of(Pool::new(
            vec![l, member("b", Outside)],
            vec![
                offer(device("l", 0), Backend::Cuda, 6, &[("learn", 0.5)]),
                offer(device("b", 0), Backend::Cuda, 2, &[("roll", 1.0)]),
            ],
        ));
        let taken = run.pool.apply(submit_items(graph, 400), 1.0);
        assert!(taken.is_ok(), "refused: {taken:?}");
        assert_eq!(run.places("rl"), [Place::Waiting, Place::Waiting]);
    }
}

/// Where the device that leaves held a copy beside the learner, the job ends for the learner's
/// state and says so: `learn` failed, not the copy listed before it, which runs elsewhere too.
#[test]
fn a_loop_ended_with_its_learner_s_device_names_the_learner() {
    let costs = [("roll", 1.0), ("learn", 0.05)];
    let mut run = Run::of(Pool::new(
        vec![member("l", Owner), member("a", Owner)],
        vec![
            offer(device("l", 0), Backend::Cuda, 8, &costs),
            offer(device("a", 0), Backend::Cuda, 2, &costs),
        ],
    ));
    run.apply(submit_items(rl(4, 2), 400), 1.0);
    assert_eq!(run.places("rl"), [copies(&["a", "l"]), on("l")]);
    let record = run.apply(leaves("l"), 1.0);
    let failed: Vec<&str> = (record.lost.iter())
        .map(|l| l.failure.part.as_str())
        .collect();
    assert_eq!(failed, ["learn"]);
}

/// Two copies on a loop's last device whose item and version's lag come to the bound exactly are in
/// time, as one is, and stay. The figures are sums of powers of two, so that both sides are exact:
/// a version fetched in 1 s to the coordinator and in 1 s from it, a lag of 2 s; two copies of 1 s
/// under K = 4, a period of 2 s, and at a staleness of 2 and a learner's step of 1 s a bound of
/// 3 s, against 1 + 2. At 0.75 s each two periods less the step are 2.03 s, and they are 0.72 s
/// past it: the count goes back.
#[test]
fn two_copies_exactly_at_the_bound_on_the_last_device_stay() {
    for (one, two, count) in [(0.75, 1.0, 2), (0.5, 0.75, 1)] {
        let members = ["l", "d"].map(|m| mag_by::Member {
            fetch_bytes_per_second: Some(VERSION),
            ..member(m, Owner)
        });
        let mut run = Run::of(Pool::new(
            members.to_vec(),
            vec![
                offer(device("l", 0), Backend::Cuda, 6, &[("learn", 1.0)]),
                offer(device("d", 0), Backend::Cuda, 5, &[("roll", one)]),
            ],
        ));
        run.apply(submit_items(rl(4, 2), 4000), 1.0);
        run.steps("learn", "l", TRIAL_STEPS, 1.0);
        run.items("d", MEASURED, one);
        run.tick();
        assert_eq!(run.count("d"), 2, "raised, on trial");

        run.items("d", 2 * MEASURED, two);
        run.tick();
        assert_eq!(run.count("d"), count, "two copies of {two} s");
        assert!(!run.pool.late_due());
        assert_eq!(run.places("rl"), [copies(&["d"]), on("l")]);
    }
}

/// A loop of 16 results a step and six versions, its learner's steps and its copies' on `a` (1 s)
/// and `d` (10 s) measured, whose count on `d` a tick has raised to two, on trial.
fn on_a_raise_s_trial() -> Run {
    let mut run = Run::new(0.5, &[("a", 2, 1.0), ("d", 5, 10.0)]);
    run.apply(submit_items(rl(16, 6), 100_000), 0.0);
    run.steps("learn", "l", MEASURED, 0.5);
    run.items("a", MEASURED, 1.0);
    run.items("d", MEASURED, 10.0);
    run.tick();
    assert_eq!((run.count("a"), run.count("d")), (1, 2));
    run
}

/// Items of `rl` on `d`, two copies there, until the trial there ends: whether it went back.
fn judged(run: &mut Run, seconds: f64) -> bool {
    for _ in 0..4 * MEASURED {
        if let [ended] = run.step("rl", "rollout", "d", seconds).trials.as_slice() {
            return ended.went_back;
        }
    }
    panic!("no trial ended")
}

/// A device that joins while a count of the loop's copies is on trial gets no copy then, a job on
/// trial being moved by no join. It is weighed as one freed once the trial is over, whichever way
/// it was judged: the step that ends the trial runs no loop, so the pool says that a tick is due,
/// and the tick places a copy there. A trial that a run of the loop ends, past its deadline, has
/// the device weighed in that run.
#[test]
fn a_device_that_joins_while_a_count_is_on_trial_gets_a_copy_once_the_trial_is_over() {
    // Two copies on `d` in 30 s each run fewer items than one in 10 s; in 12 s each, more.
    for (seconds, back) in [(30.0, true), (12.0, false)] {
        let mut run = on_a_raise_s_trial();
        let r = run.apply(joins("b", 2, 1.0), 0.001);
        assert_eq!(r.chosen, None, "{r:#?}");
        assert!(!run.pool.freed_due());
        // Nor does a run of the loop during the trial weigh it, or lose it.
        run.tick();
        assert!(!run.pool.freed_due());
        assert_eq!(run.places("rl")[0], copies(&["a", "d"]));
        assert_eq!(judged(&mut run, seconds), back);
        assert_eq!(run.count("d"), if back { 1 } else { 2 });
        assert_eq!(run.places("rl")[0], copies(&["a", "d"]));
        assert!(run.pool.freed_due());
        let r = run.tick();
        assert!(r.chosen.is_some(), "{r:#?}");
        assert_eq!(run.places("rl")[0], copies(&["a", "b", "d"]));
        assert!(!run.pool.freed_due());
        // Its ledger replays: the device kept is kept from the changes alone.
        let again = Pool::replay(run.pool.ledger()).unwrap();
        assert_eq!(again.ledger(), run.pool.ledger());
    }
    let mut run = on_a_raise_s_trial();
    run.apply(joins("b", 2, 1.0), 0.001);
    let r = run.apply(Change::Tick, 1e6);
    assert_eq!(r.trials.len(), 1);
    assert_eq!(run.places("rl")[0], copies(&["a", "b", "d"]));
}

/// The same of a spread's trial (J6), which another device's leaving ends as it changes where the
/// loop is, judged by nothing: the device that joined meanwhile is weighed on the next run.
#[test]
fn a_device_that_joins_during_a_spread_s_trial_gets_a_copy_once_a_leave_has_ended_it() {
    let mut run = Run::new(0.5, &[("a", 2, 1.0), ("c", 2, 1.0)]);
    run.apply(submit_items(rl(16, 6), 100_000), 0.0);
    run.steps("learn", "l", MEASURED, 0.5);
    run.items("a", MEASURED, 1.0);
    run.items("c", MEASURED, 1.0);
    // `b` states no cost: the copy there is an estimate, tried.
    let unstated = Change::Join {
        member: Some(member("b", Owner)),
        offer: offer(device("b", 0), Backend::Cuda, 2, &[]),
    };
    let r = run.apply(unstated, 0.001);
    let moved = &r.candidates[r.chosen.unwrap()].moved;
    assert!(moved[0].trial_seconds.is_some(), "{r:#?}");
    run.apply(joins("e", 2, 1.0), 0.001);
    assert_eq!(run.places("rl")[0], copies(&["a", "b", "c"]));
    assert!(!run.pool.freed_due());
    run.apply(leaves("c"), 0.001);
    assert_eq!(run.places("rl")[0], copies(&["a", "b"]));
    assert!(run.pool.freed_due());
    run.tick();
    assert_eq!(run.places("rl")[0], copies(&["a", "b", "e"]));
    assert!(!run.pool.freed_due());
}

/// A count raised on `d` is judged though another device of the loop's leaves during its trial, or
/// loses its copy as late: what the trial measures is the copies on `d` alone, and they run on.
/// Two copies there that run fewer items than one go back to one, and two that run more stay;
/// either way the count is tried, and not raised to again.
#[test]
fn a_raise_is_judged_through_another_device_s_leaving_or_losing_its_copy() {
    for leaving in [true, false] {
        for (seconds, back) in [(30.0, true), (12.0, false)] {
            // `z` states 1 s, and is told to take 100 s an item on the trial: past the bound, five
            // periods of 16 s at most.
            let mut run = Run::new(0.5, &[("a", 2, 1.0), ("d", 5, 10.0), ("z", 2, 1.0)]);
            run.apply(submit_items(rl(16, 6), 100_000), 0.0);
            run.steps("learn", "l", MEASURED, 0.5);
            run.items("a", MEASURED, 1.0);
            run.items("d", MEASURED, 10.0);
            run.tick();
            assert_eq!(run.count("d"), 2);
            for _ in 0..4 {
                assert!(run.step("rl", "rollout", "d", seconds).trials.is_empty());
            }
            if leaving {
                run.apply(leaves("z"), 0.001);
            } else {
                run.items("z", TRIAL_STEPS, 100.0);
                assert_eq!(late(&run.tick())[0].0, "z");
            }
            assert_eq!(run.places("rl")[0], copies(&["a", "d"]));
            assert_eq!(
                run.count("d"),
                2,
                "the count is not lost with the other device"
            );
            assert_eq!(judged(&mut run, seconds), back);
            assert_eq!(run.count("d"), if back { 1 } else { 2 });
            assert!(!run.pool.raise_due());
            let again = Pool::replay(run.pool.ledger()).unwrap();
            assert_eq!(again.ledger(), run.pool.ledger());
        }
    }
}

/// A raise that goes back sets back the count it raised, and no other: a device that held two
/// copies as the trial began, and has left since, is named by no count after.
#[test]
fn a_raise_that_goes_back_leaves_no_count_of_a_device_that_left_meanwhile() {
    let mut run = Run::new(0.5, &[("d", 5, 10.0), ("e", 5, 10.0), ("a", 2, 1.0)]);
    run.apply(submit_items(rl(16, 6), 100_000), 0.0);
    run.steps("learn", "l", MEASURED, 0.5);
    run.items("a", MEASURED, 1.0);
    run.items("e", MEASURED, 10.0);
    run.tick();
    assert_eq!(run.count("e"), 2);
    // Two copies on `e` run more than one: judged, they stay.
    run.items("e", 2 * MEASURED, 12.0);
    run.items("d", MEASURED, 10.0);
    run.tick();
    assert_eq!((run.count("d"), run.count("e")), (2, 2));
    run.apply(leaves("e"), 0.001);
    assert!(judged(&mut run, 30.0));
    let counts = &run.pool.arrangement("rl").unwrap().counts;
    assert!(counts.is_empty(), "{counts:?}");
}

/// A job in copies with no part that holds state is placed again whole as a device it holds
/// leaves, one copy on each: its trial is over, judged by nothing, and the count is raised again.
#[test]
fn a_raise_s_trial_of_a_job_placed_again_whole_is_over() {
    let g = job(
        "map",
        1,
        vec![input("x", Owner)],
        vec![part("rollout", "roll", Mark::Replicable, 2)],
        vec![edge("x", Some("rollout")), edge("rollout", None)],
    );
    let mut run = Run::new(0.5, &[("a", 2, 1.0), ("b", 2, 1.0), ("d", 5, 10.0)]);
    run.apply(submit_items(g, 100_000), 0.0);
    let steps = |run: &mut Run, n: u64, seconds: f64| {
        (0..n)
            .map(|_| run.step("map", "rollout", "d", seconds).trials.len())
            .sum::<usize>()
    };
    let count = |run: &Run| {
        run.pool
            .arrangement("map")
            .unwrap()
            .copies(0, &device("d", 0))
    };
    steps(&mut run, MEASURED, 10.0);
    run.tick();
    assert_eq!(count(&run), 2);
    run.apply(leaves("b"), 0.001);
    assert_eq!(count(&run), 1);
    assert_eq!(steps(&mut run, 2 * MEASURED, 10.0), 0);
    run.tick();
    assert_eq!(count(&run), 2);
}

/// A raise is tried because the sum predicts no gain of it, and until the count raised is measured
/// the loop is rated at just that: the count's turns at the figure the pool has of one copy, and
/// not at the cost stated, a tenth of it here. Copies of 5 s on `a` and `d` make 0.4 items a
/// second, and as many with `d` raised to two of 10 s.
#[test]
fn a_loop_is_rated_on_a_raise_s_trial_at_the_figure_measured_of_one_copy() {
    let mut run = Run::new(0.5, &[("a", 2, 0.5), ("d", 5, 0.5)]);
    run.apply(submit_items(rl(4, 4), 4000), 1.0);
    run.steps("learn", "l", TRIAL_STEPS, 0.5);
    run.items("a", MEASURED, 5.0);
    run.items("d", MEASURED, 5.0);
    assert!(close(run.rate(), 0.4), "{}", run.rate());
    let record = run.tick();
    assert_eq!(run.count("d"), 2, "raised, on trial");
    assert!(close(run.rate(), 0.4), "on trial: {}", run.rate());
    let raised = &record.candidates[record.chosen.unwrap()].moved[0];
    assert!(close(raised.rate, 0.4), "as weighed: {}", raised.rate);
}

/// So is a copy that another job's part is placed beside, until the two are measured together: at
/// the figure the pool has of it alone and the other's cost. Stated at 0.2 s and measured at 2 s,
/// a copy beside a part of 1 s takes 3 s an item, longer than alone and not shorter.
#[test]
fn a_loop_s_copy_beside_a_job_just_placed_is_rated_at_its_own_figure_and_the_other_s_cost() {
    let costs = [("roll", 0.2), ("learn", 0.05), ("u", 1.0)];
    // `x` would hold `learn` too, and does not carry its unit.
    let x = mag_by::Member {
        units: Some(vec![unit("roll"), unit("u")]),
        ..member("x", Owner)
    };
    let mut run = Run::of(Pool::new(
        vec![member("l", Owner), x],
        vec![
            offer(device("l", 0), Backend::Cuda, 6, &costs),
            offer(device("x", 0), Backend::Cuda, 16, &costs),
        ],
    ));
    run.apply(submit_items(rl(4, 2), 1000), 1.0);
    assert_eq!(run.places("rl"), [copies(&["x"]), on("l")]);
    run.steps("learn", "l", TRIAL_STEPS, 0.05);
    run.items("x", MEASURED, 2.0);
    assert!(close(run.rate(), 0.5), "{}", run.rate());
    run.apply(other(1), 1.0);
    assert_eq!(run.places("o"), [on("x")]);
    assert!(close(run.rate(), 1.0 / 3.0), "{}", run.rate());
}

/// What the copies raised took themselves goes before that figure, however few their steps: where
/// they ran faster than turns would, 8 s an item each and not 10, and the trial ended by its
/// deadline without a judgement, the trial of a move to a device that joins is given its share of
/// the time left at the rate they ran at, 0.45 items a second and not 0.4.
#[test]
fn a_loop_s_next_trial_is_given_its_time_at_what_the_copies_raised_took() {
    let mut run = Run::new(0.5, &[("a", 2, 0.5), ("d", 5, 0.5)]);
    run.apply(submit_items(rl(4, 4), 4000), 1.0);
    run.steps("learn", "l", TRIAL_STEPS, 0.5);
    run.items("a", MEASURED, 5.0);
    run.items("d", MEASURED, 5.0);
    run.tick();
    run.items("d", 2 * TRIAL_STEPS + 2, 8.0);
    let record = run.apply(Change::Tick, 100_000.0);
    assert_eq!(record.trials.len(), 1, "{:#?}", record.trials);
    assert_eq!(run.count("d"), 2, "not judged");
    let record = run.apply(joins("b", 2, 20.0), 1.0);
    let moved = &record.candidates[record.chosen.unwrap()].moved[0];
    let seconds = moved
        .trial_seconds
        .expect("tried on the device that joined");
    let rate = TRIAL_SHARE * moved.items_left as f64 / seconds;
    assert!(close(rate, 0.45), "{rate}");
}

/// A copy, its learner and another job's part on one device: the copy's item and the learner's
/// step each are what they were measured to take beside that part, which is in both, and the copy's
/// what is left of its steps without the learner's, for which it stands still. Alone an item takes
/// 1 s and a step 2 s. Beside a part of 1 s, a device that takes a step of each in turn runs an
/// item in 2 s and a step in 3 s, four items and a step in 11 s; and one that runs both at once at
/// half their speed in 2 s and 4 s, 12 s in all. Before a step is told, the costs stated say 11 s.
#[test]
fn a_copy_its_learner_and_another_job_on_one_device_are_rated_at_what_each_was_measured_at() {
    for (learner, period) in [(3.0, 11.0), (4.0, 12.0)] {
        let costs = [("roll", 1.0), ("learn", 2.0), ("u", 1.0)];
        let mut run = Run::of(Pool::new(
            vec![member("l", Owner)],
            vec![offer(device("l", 0), Backend::Cuda, 16, &costs)],
        ));
        run.apply(submit_items(rl(4, 3), 4000), 1.0);
        run.apply(other(100), 1.0);
        assert_eq!(run.places("rl"), [copies(&["l"]), on("l")]);
        assert_eq!(run.places("o"), [on("l")]);
        assert!(close(run.rate(), 4.0 / 11.0), "stated: {}", run.rate());
        for _ in 0..MEASURED + 4 {
            // The learner steps from the last of its batch on; the copy, given its next item then,
            // stands still to the step's end and tells both as one step.
            run.told_after("rl", "learn", "l", learner, learner);
            for seconds in [learner + 2.0, 2.0, 2.0, 2.0] {
                run.told_after("o", "p", "l", 2.0, 0.0);
                run.told_after("rl", "rollout", "l", seconds, 2.0);
            }
        }
        assert_eq!(run.places("o"), [on("l")]);
        assert!(close(run.rate(), 4.0 / period), "{period}: {}", run.rate());
    }
}

/// A learner left where it is runs on through what moves only its job's copies, so a spread of
/// them loses no step of it, however long its step: nothing the loop runs begins again, and the
/// stop is what the new copy fetches.
#[test]
fn a_spread_of_a_loop_s_copies_is_charged_no_step_of_the_learner_that_stays() {
    let mut run = Run::new(8.0, &[("a", 2, 10.0)]);
    run.apply(submit_items(rl(4, 3), 400), 1.0);
    run.steps("learn", "l", TRIAL_STEPS, 8.0);
    run.items("a", MEASURED, 10.0);
    let record = run.apply(joins("b", 2, 10.0), 1.0);
    assert_eq!(run.places("rl"), [copies(&["a", "b"]), on("l")]);
    let moved = &record.candidates[record.chosen.unwrap()].moved[0];
    assert_eq!(moved.in_flight_seconds, 0.0, "{moved:#?}");
    assert_eq!(moved.stop_seconds, moved.fetch_seconds, "{moved:#?}");
    assert!(moved.fetch_seconds > 0.0, "{moved:#?}");
}

/// A loop whose learner is the slower gains nothing by one device more, and one that joins gets no
/// copy. Once a device of the loop's is lost, the idle one is of use and is weighed in the same
/// run: as one leaves, and as one gives its copy up, late. Where the learner is the slower still,
/// it stays idle; and it is weighed for that loss alone, not on every run.
#[test]
fn a_device_idle_for_a_loop_bound_by_its_learner_gets_a_copy_once_one_is_lost() {
    // K = 4 and a step of 1 s: four copies of 1 s an item keep the learner busy, three do not.
    let loops = |rollouts: &[(&str, u64, f64)]| {
        let mut run = Run::new(1.0, rollouts);
        run.apply(submit_items(rl(4, 3), 100_000), 0.0);
        run.steps("learn", "l", MEASURED, 1.0);
        run.apply(joins("e", 2, 1.0), 0.001);
        run
    };
    let four = [("a", 2, 1.0), ("b", 2, 1.0), ("c", 2, 1.0), ("d", 2, 1.0)];
    let mut run = loops(&four);
    assert_eq!(run.places("rl")[0], copies(&["a", "b", "c", "d"]));
    run.tick();
    assert_eq!(run.places("rl")[0], copies(&["a", "b", "c", "d"]));
    let r = run.apply(leaves("a"), 0.001);
    assert!(r.chosen.is_some(), "{r:#?}");
    assert_eq!(run.places("rl")[0], copies(&["b", "c", "d", "e"]));
    let again = Pool::replay(run.pool.ledger()).unwrap();
    assert_eq!(again.ledger(), run.pool.ledger());
    // Five copies, `e` idle: one leaves, and the four left are enough.
    let mut run = loops(&[&four[..], &[("f", 2, 1.0)]].concat());
    let r = run.apply(leaves("a"), 0.001);
    assert_eq!(r.chosen, None, "{r:#?}");
    assert_eq!(run.places("rl")[0], copies(&["b", "c", "d", "f"]));
    let spread = |r: &Record| (r.candidates.iter()).any(|c| c.moves.contains(&Move::Spread));
    assert!(spread(&r) && !spread(&run.tick()));
    // `x` runs another job's part: it is not idle, and no copy beside that part is weighed.
    let mut run = loops(&four);
    run.apply(other(1), 0.001);
    run.apply(joins("x", 16, 1.0), 0.001);
    assert_eq!(run.places("o"), [on("x")]);
    let r = run.apply(leaves("a"), 0.001);
    assert_eq!(run.places("rl")[0], copies(&["b", "c", "d", "e"]));
    let on_x = |a: &mag_by::Arrangement| {
        a.job == "rl" && matches!(&a.places[0], Place::Copies(on) if on.contains(&device("x", 0)))
    };
    assert!(
        !r.candidates.iter().flat_map(|c| &c.arrangements).any(on_x),
        "{r:#?}"
    );
    // `d` takes 20 s an item, not the 1 s stated: late, its copy is taken off, and `e` takes one.
    let mut run = loops(&four);
    for member in ["a", "b", "c"] {
        run.items(member, MEASURED, 1.0);
    }
    run.items("d", TRIAL_STEPS, 20.0);
    assert_eq!(late(&run.tick())[0].0, "d");
    assert_eq!(run.places("rl")[0], copies(&["a", "b", "c", "e"]));
}

/// A figure is settled at [`TRIAL_STEPS`] settled steps and none before, a copy's and a learner's
/// alike: until the last of them the loop is rated at the costs stated, and from it on at the mean
/// of them all.
#[test]
fn a_loop_is_rated_at_the_costs_stated_until_the_eighth_step_settles_a_figure() {
    let mut run = Run::new(0.5, &[("a", 2, 1.0), ("b", 2, 1.0)]);
    run.apply(submit_items(rl(4, 2), 4000), 1.0);
    let stated = run.rate();
    assert!(close(stated, 2.0), "{stated}");
    for part in [("rollout", "a", 2.0, 1.5), ("learn", "l", 8.0, 0.5)] {
        let (part, member, seconds, settled) = part;
        let before = run.rate();
        run.steps(part, member, TRIAL_STEPS - 1, seconds);
        assert!(close(run.rate(), before), "{part}: {}", run.rate());
        run.steps(part, member, 1, seconds);
        assert!(close(run.rate(), settled), "{part}: {}", run.rate());
    }
}

/// Whether a raise could run a loop faster is asked of the loop as the device rule counts its
/// copies. `a` alone is counted, 1 s an item, and makes K = 2 in 2 s, where the learner steps in
/// 1.2 s: a second copy there pays. With the six copies of 4 s in the sum, each past the rule and
/// placed to be measured, the learner's step would seem the period already, and a raise no use.
#[test]
fn a_raise_is_weighed_against_the_loop_without_the_copies_the_rule_does_not_count() {
    let slow = ["w0", "w1", "w2", "w3", "w4", "w5"];
    let mut rollouts = vec![("a", 5, 1.0)];
    rollouts.extend(slow.map(|w| (w, 2, 4.0)));
    let mut run = Run::new(1.2, &rollouts);
    run.apply(submit_items(rl(2, 2), 4000), 1.0);
    let mut placed = vec!["a"];
    placed.extend(slow);
    assert_eq!(run.places("rl"), [copies(&placed), on("l")]);
    run.steps("learn", "l", TRIAL_STEPS, 1.2);
    run.items("a", MEASURED, 1.0);
    assert!(close(run.rate(), 1.0), "`a` alone: {}", run.rate());
    assert!(run.pool.raise_due());
    run.tick();
    assert_eq!(run.count("a"), 2);
}

/// A count gone back as late leaves the rule to be judged again at once, in the same run: two
/// copies on `d` are past the bound once `a`, `b` and `c` have joined and settled, and so is the
/// one they go back to, whose figure the pool has from before the raise. It is taken off then, and
/// not in a run of its own once it has settled a window more.
#[test]
fn a_copy_left_of_a_count_gone_back_is_taken_off_in_the_same_run_where_it_is_late_too() {
    let mut run = Run::new(0.5, &[("d", 5, 10.0)]);
    run.apply(submit_items(rl(16, 2), 4000), 1.0);
    run.steps("learn", "l", TRIAL_STEPS, 0.5);
    run.items("d", MEASURED, 10.0);
    run.tick();
    run.items("d", 2 * MEASURED, 19.5);
    run.tick();
    assert_eq!(run.count("d"), 2, "the raise pays, and stays");
    for m in ["a", "b", "c"] {
        run.apply(joins(m, 2, 1.0), 1.0);
    }
    assert_eq!(run.places("rl"), [copies(&["a", "b", "c", "d"]), on("l")]);
    run.items("d", 2 * TRIAL_STEPS, 19.5);
    for m in ["a", "b", "c"] {
        run.items(m, TRIAL_STEPS, 1.0);
    }
    let record = run.tick();
    assert_eq!(run.places("rl"), [copies(&["a", "b", "c"]), on("l")]);
    // At two copies first, then at one, each with its own seconds against the bound.
    let lag = 2.0 * VERSION / FETCH_BYTES_PER_SECOND;
    let said = late(&record);
    let seconds: Vec<(&str, f64)> = said.iter().map(|(m, s, _)| (m.as_str(), *s)).collect();
    assert_eq!(seconds, [("d", 19.5 + lag), ("d", 10.0 + lag)]);
    assert!(!run.pool.late_due());
}

/// The items a second [`beside_another`]'s loop is rated at with `o` gone, its one copy on `x` at
/// the cost stated.
const STATED: f64 = 1.0 / 0.2;

/// A step told just after another job's part has left the device was partly run beside it, and is
/// no step of the copy alone: `o` moves to `c` as that joins, and the copy's next step, of 9 s,
/// does not count. Seven more of 1 s settle no figure, and the eighth settles it at 1 s.
#[test]
fn a_step_told_just_after_another_job_left_the_device_is_not_the_copy_s_alone() {
    let mut run = beside_another(0.01, 1, 10);
    assert_eq!(run.places("rl"), [copies(&["x"]), on("l")]);
    for _ in 0..3 {
        run.step("rl", "rollout", "x", 1.0);
        run.step("o", "p", "x", 1.0);
    }
    let c = mag_by::Member {
        units: Some(vec![unit("u")]),
        ..member("c", Owner)
    };
    let join = Change::Join {
        member: Some(c),
        offer: offer(device("c", 0), Backend::Cuda, 8, &[("u", 0.01)]),
    };
    run.apply(join, 1.0);
    assert_eq!(run.places("o"), [on("c")]);
    assert_eq!(run.places("rl"), [copies(&["x"]), on("l")]);
    run.step("rl", "rollout", "x", 9.0);
    run.steps("rollout", "x", TRIAL_STEPS - 1, 1.0);
    assert!(close(run.rate(), STATED), "{}", run.rate());
    run.steps("rollout", "x", 1, 1.0);
    assert!(close(run.rate(), 1.0), "{}", run.rate());
}

/// Nor is a step beside a part that has told none yet, whether it waits for its input or is at its
/// first item: what the copy took meanwhile is not its own, and once `o` has ended the pool has no
/// figure of it. The next steps, with nothing beside it, settle one.
#[test]
fn a_step_beside_a_job_that_has_told_none_is_not_the_copy_s_alone() {
    let mut run = beside_another(0.01, 1, 10);
    assert_eq!(run.places("rl"), [copies(&["x"]), on("l")]);
    run.steps("rollout", "x", MEASURED, 9.0);
    run.apply(Change::End { job: "o".into() }, 1.0);
    assert_eq!(run.places("rl"), [copies(&["x"]), on("l")]);
    assert!(close(run.rate(), STATED), "{}", run.rate());
    run.steps("rollout", "x", TRIAL_STEPS, 1.0);
    assert!(close(run.rate(), 1.0), "{}", run.rate());
}

/// A learner that a move takes along does lose its step. The pool lists the move of `learn` to a
/// faster device that joins, removed for `learn`'s state, with half its step of 8 s charged.
#[test]
fn a_move_that_takes_the_learner_along_is_charged_half_its_step() {
    let mut run = Run::new(8.0, &[("a", 2, 0.2)]);
    run.apply(submit_items(rl(4, 3), 400), 1.0);
    let record = run.apply(joins("c", 16, 0.1), 1.0);
    let moving: Vec<_> = (record.candidates.iter())
        .filter(|c| (c.arrangements.last()).is_some_and(|a| a.places[1] == on("c")))
        .collect();
    assert!(!moving.is_empty(), "{:#?}", record.candidates);
    for c in moving {
        let moved = &c.moved[0];
        assert!(moved.in_flight_seconds >= 4.0, "{moved:#?}");
    }
}

/// A device that joins a running loop with no cost stated is given a copy, to be measured, though
/// the figure that stands for its cost, the slowest any device states, is past the bound: `z`,
/// too small for a rollout, states 9 s where a period is 2 s. Measured within the bound it stays,
/// and past it is taken off at the next run and not tried again, as it joins again too. A device
/// that states a cost past the bound gets no copy: that is its own word.
#[test]
fn a_device_that_joins_a_running_loop_with_no_cost_stated_is_measured() {
    let running = || {
        let mut run = Run::new(0.1, &[("a", 2, 1.0), ("b", 2, 1.0), ("z", 1, 9.0)]);
        run.apply(submit_items(rl(4, 2), 100_000), 0.0);
        run.steps("learn", "l", MEASURED, 0.1);
        run.items("a", MEASURED, 1.0);
        run.items("b", MEASURED, 1.0);
        run
    };
    let unstated = Change::Join {
        member: Some(member("c", Owner)),
        offer: offer(device("c", 0), Backend::Cuda, 2, &[]),
    };
    for (seconds, stays) in [(1.0, true), (9.0, false)] {
        let mut run = running();
        let before = run.rate();
        let r = run.apply(unstated.clone(), 0.001);
        let moved = &r.candidates[r.chosen.unwrap()].moved[0];
        assert!(moved.trial_seconds.is_some(), "tried, being an estimate");
        assert_eq!(run.places("rl")[0], copies(&["a", "b", "c"]));
        // Nor does the estimate put out a copy measured, or have its own taken off unmeasured.
        run.tick();
        assert_eq!(run.places("rl")[0], copies(&["a", "b", "c"]));
        // Once it has a figure of its own the loop is rated by that, before any run of it.
        run.items("c", 2 * TRIAL_STEPS, seconds);
        assert_eq!(run.rate() > before, stays, "{} {before}", run.rate());
        run.tick();
        let after: &[&str] = if stays { &["a", "b", "c"] } else { &["a", "b"] };
        assert_eq!(run.places("rl")[0], copies(after));
        run.tick();
        run.apply(leaves("c"), 0.001);
        run.apply(unstated.clone(), 0.001);
        assert_eq!(run.places("rl")[0], copies(after));
    }
    let mut run = running();
    run.apply(joins("c", 2, 9.0), 0.001);
    assert_eq!(run.places("rl")[0], copies(&["a", "b"]));
    // The slowest that stands for `c` is `d`'s, within the bound beside `a` alone, and past it with
    // a third as slow: the guess puts neither itself nor `d` out of what the loop is rated at. Of
    // two as slow the rule leaves out the last by name, so `d` is named after `c`.
    let mut run = Run::new(0.1, &[("a", 2, 1.0), ("d", 2, 6.5)]);
    run.apply(submit_items(rl(4, 2), 100_000), 0.0);
    let before = run.rate();
    run.apply(unstated, 0.001);
    assert_eq!(run.places("rl")[0], copies(&["a", "c", "d"]));
    assert!(run.rate() > before);
}

/// Copies raised on a device that states no cost are no guess where one copy there was measured:
/// at 16 s an item, two take 32 s each until they are measured, past the 29.6 s an item may take
/// here, and the loop is rated on the raise's trial without them, as where the 16 s were stated.
#[test]
fn copies_raised_where_no_cost_is_stated_are_rated_by_the_figure_of_one() {
    // `z` is too small for a rollout: its 16 s stand for the cost `d` does not state.
    for costs in [&[][..], &[("roll", 16.0)]] {
        let mut run = Run::new(0.5, &[("a", 2, 1.0), ("z", 1, 16.0)]);
        let d = Change::Join {
            member: Some(member("d", Owner)),
            offer: offer(device("d", 0), Backend::Cuda, 5, costs),
        };
        run.apply(d, 0.0);
        run.apply(submit_items(rl(16, 2), 4000), 1.0);
        run.steps("learn", "l", TRIAL_STEPS, 0.5);
        run.items("a", MEASURED, 1.0);
        run.items("d", MEASURED, 16.0);
        assert!(close(run.rate(), 1.0 + 1.0 / 16.0), "{}", run.rate());
        run.tick();
        assert_eq!(run.count("d"), 2, "raised, on trial");
        assert!(close(run.rate(), 1.0), "{}", run.rate());
    }
}
