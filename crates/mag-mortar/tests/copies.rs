//! J11: a count of a part's copies on a device, raised on a tick where the job holds the device
//! alone and its figure there is measured, and tried as a share is: the part beside its own copies.

mod common;

use common::*;
use mag_by::{
    Backend, Change, CopyCount, DeviceId, Dtype, Figure, Ledger, Mark, Move, Pin, Place, Record,
};
use mag_mortar::{ESTIMATE_BAND, Pool, SHARE_STEPS, Sharing, TRIAL_STEPS};

/// A pool told its changes a millisecond apart.
struct Run {
    pool: Pool,
    t: f64,
}

impl Run {
    /// A pool of one member `a` with one device of 16 GiB, where `u` takes 0.01 s a step.
    fn new() -> Run {
        Run {
            pool: Pool::new(
                vec![member("a", Owner)],
                vec![offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.01)])],
            ),
            t: 0.0,
        }
    }

    fn apply(&mut self, change: Change) -> Record {
        self.t += 0.001;
        self.pool.apply(change, self.t).unwrap().clone()
    }

    fn tick(&mut self) -> Record {
        self.apply(Change::Tick)
    }

    /// A pool of two members `a` and `b`, a device of 16 GiB each, where `u` takes 0.01 s a
    /// step on `a/0` and is stated at 0.05 s on `b/0`.
    fn two() -> Run {
        Run {
            pool: Pool::new(
                vec![member("a", Owner), member("b", Owner)],
                vec![
                    offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.01)]),
                    offer(device("b", 0), Backend::Cuda, 16, &[("u", 0.05)]),
                ],
            ),
            t: 0.0,
        }
    }

    /// `job`'s part `f` ran item `item` on `a/0`, settled, in `seconds`, told that long after the
    /// change before: the record.
    fn step(&mut self, job: &str, item: u64, seconds: f64) -> Record {
        self.step_on(job, device("a", 0), item, seconds)
    }

    /// The same, on `device`, and its result counted: the step's record, with any trial the
    /// result ended. Told by the copy there that `item` falls to, its copies taking the items in
    /// turn.
    fn step_on(&mut self, job: &str, device: DeviceId, item: u64, seconds: f64) -> Record {
        self.t += seconds;
        let member = device.member.clone();
        let copies = self
            .pool
            .arrangement(job)
            .map_or(1, |a| a.copies(0, &device));
        let copy = (item % u64::from(copies.max(1))) as u32;
        let mut r = self.apply(Change::Step {
            job: job.into(),
            part: "f".into(),
            item,
            device,
            arrangement: self.pool.arranged(job).unwrap_or(0),
            seconds,
            settled: true,
            copy,
            sent: 0,
            version: 0,
            seed: None,
            took: vec![],
        });
        let result = self.apply(Change::Result {
            job: job.into(),
            part: "f".into(),
            item,
            member,
            hash: format!("{job}-{item}"),
            dtype: Dtype::Bf16,
            shape: vec![1],
        });
        r.trials.extend(result.trials);
        r
    }

    /// `n` steps of `job`'s `f` from item `from`, each in `seconds`: the records.
    fn steps(&mut self, job: &str, from: u64, n: u64, seconds: f64) -> Vec<Record> {
        (from..from + n)
            .map(|item| self.step(job, item, seconds))
            .collect()
    }

    fn counts(&self, job: &str) -> Vec<CopyCount> {
        self.pool.arrangement(job).unwrap().counts.clone()
    }
}

/// A job of one replicable part `f` of the unit `u`, of `gib` GiB, `priority`, with 1000 items.
fn single(name: &str, priority: u32, gib: u64) -> Change {
    submit_items(
        job(
            name,
            priority,
            vec![input("x", Owner)],
            vec![part("f", "u", Mark::Replicable, gib)],
            vec![edge("x", Some("f")), edge("f", None)],
        ),
        1000,
    )
}

/// `single`, its need `need` items a second.
fn needing(name: &str, need: f64) -> Change {
    let mut change = single(name, 1, 1);
    if let Change::Submit { graph, .. } = &mut change {
        graph.job.need.rate_per_second = Some(need);
    }
    change
}

/// `single`, of 1 GiB, its part pinned to member `on`.
fn pinned_single(name: &str, on: &str) -> Change {
    submit_items(
        job(
            name,
            1,
            vec![input("x", Owner)],
            vec![pinned(
                part("f", "u", Mark::Replicable, 1),
                Pin::Member(on.into()),
            )],
            vec![edge("x", Some("f")), edge("f", None)],
        ),
        1000,
    )
}

/// A service of the one part `f` of `single`, of 1 GiB: it has no end.
fn served_single(name: &str) -> Change {
    Change::Submit {
        graph: job(
            name,
            1,
            vec![input("x", Owner)],
            vec![part("f", "u", Mark::Replicable, 1)],
            vec![edge("x", Some("f")), edge("f", None)],
        ),
        stamp: Stamp::default(),
        items: vec![],
        service: true,
    }
}

fn count(copies: u32) -> Vec<CopyCount> {
    vec![CopyCount {
        part: 0,
        device: device("a", 0),
        copies,
    }]
}

/// Whether a record weighed no raise: none of its candidates moves a running job, and none counts
/// more than one copy on a device.
fn no_raise(r: &Record) -> bool {
    (r.candidates.iter())
        .all(|c| c.moved.is_empty() && c.arrangements.iter().all(|a| a.counts.is_empty()))
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
}

/// `one`, alone on `a/0`, measured past its window: `SHARE_STEPS` steps of 0.01 s.
fn measured_alone() -> Run {
    let mut run = Run::new();
    run.apply(single("one", 1, 1));
    let on_a = Place::Copies(vec![device("a", 0)]);
    assert_eq!(run.pool.arrangement("one").unwrap().places, [on_a]);
    run.steps("one", 0, TRIAL_STEPS + SHARE_STEPS, 0.010);
    run
}

#[test]
fn a_job_alone_on_a_device_is_raised_to_two_copies_on_a_tick_once_its_figure_is_measured() {
    let mut run = Run::new();
    run.apply(single("one", 1, 1));
    // One step short of its figure measured: a tick weighs no raise.
    run.steps("one", 0, TRIAL_STEPS + SHARE_STEPS - 1, 0.010);
    let r = run.tick();
    assert!(no_raise(&r));
    assert!(run.counts("one").is_empty());

    run.step("one", TRIAL_STEPS + SHARE_STEPS - 1, 0.010);
    let r = run.tick();
    // Staying as things are, then the raise.
    assert_eq!(r.candidates.len(), 2);
    let raise = &r.candidates[1];
    assert_eq!(r.chosen, Some(1));
    assert_eq!(raise.moves, [Move::Spread]);
    assert_eq!(
        raise.arrangements[0].places,
        [Place::Copies(vec![device("a", 0)])]
    );
    assert_eq!(raise.arrangements[0].counts, count(2));
    // Two copies take two turns of the device a round: the sum predicts no gain, with the
    // estimate's band.
    let m = &raise.moved[0];
    assert!(close(m.rate_now, 100.0) && close(m.rate, 100.0));
    assert!(m.gain_seconds.abs() < 1e-6);
    assert!(raise.band.unwrap() >= ESTIMATE_BAND);
    // Its trial is a share's: the window and SHARE_STEPS past it, of each copy, at the device's
    // step, a round of two copies' 0.01 s.
    let seconds = (TRIAL_STEPS + SHARE_STEPS + 1) as f64 * 0.02;
    assert!(close(m.trial_seconds.unwrap(), seconds));
    assert_eq!(run.counts("one"), count(2));
}

/// A raise's trial is given its seconds at a copy's step as the sum gives it from what the count
/// measured, where that is slower than the stated cost gives.
#[test]
fn a_raise_s_trial_takes_its_seconds_from_the_count_measured_where_it_is_slower() {
    let mut run = Run::new();
    run.apply(single("one", 1, 1));
    // Stated 0.01 s, measured 0.03 s alone: two copies each take 0.06 s, as the sum gives them.
    run.steps("one", 0, TRIAL_STEPS + SHARE_STEPS, 0.030);
    let r = run.tick();
    let raise = &r.candidates[r.chosen.expect("raised")];
    assert_eq!(raise.arrangements[0].counts, count(2));
    let seconds = (TRIAL_STEPS + SHARE_STEPS + 1) as f64 * 0.06;
    assert!(
        close(raise.moved[0].trial_seconds.unwrap(), seconds),
        "{raise:#?}"
    );
}

#[test]
fn a_raise_whose_copies_run_more_items_a_second_stays_and_the_next_count_is_weighed_later() {
    let mut run = measured_alone();
    run.tick();
    assert_eq!(run.counts("one"), count(2));
    // Each copy runs an item in 0.012 s beside the other: 2 / 0.012 items a second, against 100
    // before. Judged once each copy has told its window and SHARE_STEPS past it.
    let records = run.steps("one", 100, 2 * (TRIAL_STEPS + SHARE_STEPS), 0.012);
    // Not before: its last step is the one that ends it.
    assert!(
        records[..records.len() - 1]
            .iter()
            .all(|r| r.trials.is_empty())
    );
    let ended: Vec<_> = records.iter().flat_map(|r| &r.trials).collect();
    assert_eq!(ended.len(), 1);
    let t = ended[0];
    assert!(!t.went_back);
    assert!(close(t.rate_before, 100.0));
    assert!(close(t.rate_measured, 2.0 / 0.012));
    assert!(t.slowed.is_empty() && t.back.is_none());
    assert_eq!(run.counts("one"), count(2));
    // Measured at two, the next tick raises it to four.
    let r = run.tick();
    assert_eq!(r.chosen, Some(1));
    assert_eq!(r.candidates[1].arrangements[0].counts, count(4));
    assert_eq!(run.counts("one"), count(4));
    // Its ledger, written and read, replays to the records it logged.
    let read = Ledger::from_lines(&run.pool.ledger().to_lines()).unwrap();
    assert_eq!(
        Pool::replay(&read.ledger).unwrap().ledger(),
        run.pool.ledger()
    );
}

#[test]
fn a_raise_whose_copies_run_fewer_items_a_second_goes_back_and_is_not_tried_again() {
    let mut run = measured_alone();
    run.tick();
    // Each copy runs an item in 0.025 s beside the other: 80 items a second, against 100.
    let records = run.steps("one", 100, 2 * (TRIAL_STEPS + SHARE_STEPS), 0.025);
    let ended: Vec<_> = records.iter().flat_map(|r| &r.trials).collect();
    assert_eq!(ended.len(), 1);
    assert!(ended[0].went_back);
    assert!(close(ended[0].rate_measured, 80.0));
    assert!(run.counts("one").is_empty());
    // Measured again at one copy, a tick weighs no raise to two: it was tried there.
    run.steps("one", 200, TRIAL_STEPS + SHARE_STEPS, 0.010);
    let r = run.tick();
    assert!(no_raise(&r));
}

/// What was measured and tried on a device is of the card it was. `a/0`, on which two copies went
/// back, leaves and joins again: with the offer it had it is that card, and two are not tried
/// again; with another offer it is another, and they are, once one copy is measured on it, not by
/// what the card before measured.
#[test]
fn a_count_that_went_back_is_tried_anew_on_another_card_joined_as_the_same_device() {
    for (now, another) in [(0.010, false), (0.002, true)] {
        let mut run = measured_alone();
        run.tick();
        run.steps("one", 100, 2 * (TRIAL_STEPS + SHARE_STEPS), 0.025);
        run.steps("one", 200, TRIAL_STEPS + SHARE_STEPS, 0.010);
        assert!(no_raise(&run.tick()), "tried there");
        run.apply(Change::Leave {
            device: device("a", 0),
        });
        run.apply(Change::Join {
            member: None,
            offer: offer(device("a", 0), Backend::Cuda, 16, &[("u", now)]),
        });
        run.steps("one", 300, TRIAL_STEPS + SHARE_STEPS - 1, now);
        assert!(no_raise(&run.tick()), "one step short of its own figure");
        run.step("one", 400, now);
        assert_eq!(!no_raise(&run.tick()), another, "at {now} s");
        assert_eq!(run.counts("one"), if another { count(2) } else { vec![] });
    }
}

#[test]
fn a_device_another_job_runs_on_is_not_raised_on() {
    let mut run = measured_alone();
    run.apply(single("two", 1, 1));
    assert_eq!(
        run.pool.arrangement("two").unwrap().places,
        [Place::Copies(vec![device("a", 0)])]
    );
    let r = run.tick();
    assert!(
        r.candidates
            .iter()
            .all(|c| c.arrangements.iter().all(|a| a.counts.is_empty()))
    );
    assert!(run.counts("one").is_empty());
}

#[test]
fn a_count_the_device_s_memory_does_not_hold_is_not_weighed() {
    let mut run = Run::new();
    // Two copies of 10 GiB do not fit in 16.
    run.apply(single("one", 1, 10));
    run.steps("one", 0, TRIAL_STEPS + SHARE_STEPS, 0.010);
    let r = run.tick();
    assert!(no_raise(&r));
    assert!(run.counts("one").is_empty());
}

#[test]
fn a_raise_not_measured_by_its_deadline_is_not_judged_keeps_its_count_and_is_not_tried_again() {
    let mut run = measured_alone();
    let r = run.tick();
    let seconds = r.candidates[1].moved[0].trial_seconds.unwrap();
    // Its copies step twice, then nothing is told until past its deadline.
    run.steps("one", 100, 2, 0.012);
    run.t += 3.0 * seconds;
    let r = run.tick();
    assert_eq!(r.trials.len(), 1);
    assert!(!r.trials[0].went_back);
    assert_eq!(run.counts("one"), count(2));
    // At two copies, unmeasured, a tick weighs no raise to four; nor with SHARE_STEPS past their
    // windows of both together, short of SHARE_STEPS of each; measured, it does.
    assert!(no_raise(&r));
    run.steps("one", 200, 2 * TRIAL_STEPS + SHARE_STEPS, 0.012);
    assert!(no_raise(&run.tick()));
    run.steps("one", 400, SHARE_STEPS, 0.012);
    let r = run.tick();
    assert_eq!(r.candidates[1].arrangements[0].counts, count(4));
}

#[test]
fn a_raise_whose_copies_have_fewer_than_two_steps_each_at_its_deadline_is_not_judged() {
    let mut run = measured_alone();
    let r = run.tick();
    let seconds = r.candidates[1].moved[0].trial_seconds.unwrap();
    // Its copies' windows and three steps past them, at 80 items a second, below the 100 before:
    // two of one copy and one of the other. Then nothing until past its deadline.
    run.steps("one", 100, 2 * TRIAL_STEPS + 3, 0.025);
    run.t += 3.0 * seconds;
    let r = run.tick();
    assert_eq!(r.trials.len(), 1);
    assert!(!r.trials[0].went_back);
    assert_eq!(r.trials[0].rate_measured, 0.0);
    assert_eq!(run.counts("one"), count(2));
}

#[test]
fn a_job_with_no_end_is_not_raised() {
    let mut run = Run::new();
    run.apply(served_single("one"));
    let on_a = Place::Copies(vec![device("a", 0)]);
    assert_eq!(run.pool.arrangement("one").unwrap().places, [on_a]);
    run.steps("one", 0, TRIAL_STEPS + SHARE_STEPS, 0.010);
    let r = run.tick();
    assert!(no_raise(&r));
    assert!(run.counts("one").is_empty());
}

#[test]
fn a_raise_measured_less_within_the_band_of_its_mean_stays() {
    let mut run = measured_alone();
    run.tick();
    // Each copy's item in 0.018 s and 0.0224 s by turns: a mean of 0.0202 s, 99.0 items a
    // second against 100, its spread over the root of its 32 steps above that 1 %.
    let records: Vec<Record> = (0..2 * (TRIAL_STEPS + SHARE_STEPS))
        .map(|k| run.step("one", 100 + k, if k % 2 == 0 { 0.018 } else { 0.0224 }))
        .collect();
    let ended: Vec<_> = records.iter().flat_map(|r| &r.trials).collect();
    assert_eq!(ended.len(), 1);
    assert!(ended[0].rate_measured < 100.0 && ended[0].rate_measured > 98.0);
    assert!(!ended[0].went_back);
    assert_eq!(run.counts("one"), count(2));
}

#[test]
fn a_raise_is_weighed_on_a_tick_only() {
    let mut run = measured_alone();
    // A job of 32 GiB the device cannot hold: the loop runs on its submission and places nothing.
    let r = run.apply(single("big", 1, 32));
    assert!(no_raise(&r));
    assert!(run.counts("one").is_empty());
    let r = run.tick();
    assert!(!no_raise(&r));
    assert_eq!(run.counts("one"), count(2));
}

/// A raise is due, so that a coordinator's timer ticks with no job waiting, while one may be
/// weighed: not before the figure is measured, nor on trial, nor once every count is tried.
#[test]
fn a_raise_is_due_while_one_may_be_weighed() {
    let mut run = Run::new();
    run.apply(single("one", 1, 1));
    assert!(!run.pool.raise_due());
    run.steps("one", 0, TRIAL_STEPS + SHARE_STEPS - 1, 0.010);
    assert!(!run.pool.raise_due());
    run.step("one", TRIAL_STEPS + SHARE_STEPS - 1, 0.010);
    assert!(run.pool.raise_due() && !run.pool.waits_with_members());
    run.tick();
    assert_eq!(run.counts("one"), count(2));
    assert!(!run.pool.raise_due());
    // Two copies that take twice as long each go back: then nothing is due, 2 tried.
    run.steps("one", 100, 2 * (TRIAL_STEPS + SHARE_STEPS), 0.025);
    assert!(run.counts("one").is_empty());
    assert!(!run.pool.raise_due());
    // Nor beside another job on the device.
    let mut run = measured_alone();
    run.apply(single("two", 1, 1));
    assert!(!run.pool.raise_due());
}

#[test]
fn two_copies_that_run_twice_the_items_are_raised_to_four_at_what_they_measured() {
    let mut run = measured_alone();
    run.tick();
    // Each copy's item in 0.009 s: above twice its rate alone, and above its stated cost.
    run.steps("one", 100, 2 * (TRIAL_STEPS + SHARE_STEPS), 0.009);
    assert_eq!(run.counts("one"), count(2));
    let r = run.tick();
    assert_eq!(r.chosen, Some(1));
    // Four, unmeasured, are priced at what two measured: no gain predicted over them.
    let m = &r.candidates[1].moved[0];
    assert!(close(m.rate_now, 2.0 / 0.009) && close(m.rate, 2.0 / 0.009));
    // Its two copies stay as two more begin: neither loses a step, in flight or run.
    assert_eq!((m.in_flight_seconds, m.rerun_seconds), (0.0, 0.0));
    assert_eq!(run.counts("one"), count(4));
}

#[test]
fn a_device_that_leaves_takes_its_counts_and_a_job_placed_again_holds_one_copy() {
    let mut run = measured_alone();
    run.tick();
    assert_eq!(run.counts("one"), count(2));
    run.apply(Change::Leave {
        device: device("a", 0),
    });
    let a = run.pool.arrangement("one").unwrap();
    assert_eq!(
        (a.places.as_slice(), a.counts.as_slice()),
        (&[Place::Waiting][..], &[][..])
    );
    run.apply(Change::Join {
        member: None,
        offer: offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.01)]),
    });
    let a = run.pool.arrangement("one").unwrap();
    assert_eq!(a.places, [Place::Copies(vec![device("a", 0)])]);
    assert!(a.counts.is_empty());
}

/// `one` measured alone at `alone` seconds a step, raised to two copies and left unjudged at the
/// trial's deadline, its two copies then measured at `two` seconds a step each; the device leaves
/// and joins again, and one copy is measured again at `alone`: the record of the tick after.
fn raised_again_after_two_were_measured(alone: f64, two: f64) -> (Run, Record) {
    let mut run = Run::new();
    run.apply(single("one", 1, 1));
    run.steps("one", 0, TRIAL_STEPS + SHARE_STEPS, alone);
    let r = run.tick();
    let raise = &r.candidates[r.chosen.expect("raised")];
    let seconds = raise.moved[0].trial_seconds.unwrap();
    run.steps("one", 100, 2, two);
    run.t += 3.0 * seconds;
    let r = run.tick();
    assert!(!r.trials[0].went_back && r.trials[0].rate_measured == 0.0);
    run.steps("one", 200, 2 * (TRIAL_STEPS + SHARE_STEPS), two);
    run.apply(Change::Leave {
        device: device("a", 0),
    });
    run.apply(Change::Join {
        member: None,
        offer: offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.01)]),
    });
    assert!(run.counts("one").is_empty());
    run.steps("one", 400, TRIAL_STEPS + SHARE_STEPS, alone);
    let r = run.tick();
    (run, r)
}

/// A count measured there before and never judged, as a raise left unjudged at its deadline
/// leaves it, is raised to again on trial, though its figure measured does not overlap the
/// stated cost one copy is priced at: a raise is judged on what both its counts measured.
#[test]
fn a_count_measured_before_and_not_judged_is_raised_to_again_on_trial() {
    // Two copies at 0.008 s each, 250 items a second, against one stated at 100.
    let (run, r) = raised_again_after_two_were_measured(0.010, 0.008);
    let chosen = &r.candidates[r.chosen.expect("a raise chosen")];
    assert_eq!(chosen.arrangements[0].counts, count(2));
    assert!(!chosen.moved[0].overlaps(), "{chosen:#?}");
    assert!(chosen.moved[0].trial_seconds.is_some());
    assert_eq!(run.counts("one"), count(2));
}

/// The same where two copies measured less than one copy's stated cost gives, 0.045 s each, 44
/// items a second against 100, and more than one copy measured, 33: tried, with no bar of score
/// against the stated cost, and judged on what its trial measures.
#[test]
fn a_count_measured_below_one_copy_s_stated_cost_is_still_tried() {
    let (run, r) = raised_again_after_two_were_measured(0.030, 0.045);
    let chosen = &r.candidates[r.chosen.expect("a raise chosen")];
    assert_eq!(chosen.arrangements[0].counts, count(2));
    assert!(chosen.moved[0].trial_seconds.is_some());
    assert_eq!(run.counts("one"), count(2));
}

#[test]
fn a_raise_another_job_is_placed_beside_is_not_judged_and_keeps_its_count() {
    let mut run = measured_alone();
    run.tick();
    // Its copies' windows and four steps past them alone, at 80 items a second: then `two` comes.
    run.steps("one", 100, 2 * TRIAL_STEPS + 4, 0.025);
    run.apply(single("two", 1, 1));
    assert_eq!(
        run.pool.arrangement("two").unwrap().places,
        [Place::Copies(vec![device("a", 0)])]
    );
    let mut ended = Vec::new();
    for k in 0..2 * (TRIAL_STEPS + SHARE_STEPS) {
        ended.extend(run.step("one", 200 + k, 0.025).trials);
        ended.extend(run.step("two", k, 0.025).trials);
    }
    run.t += 10.0;
    ended.extend(run.tick().trials);
    let raise = ended
        .iter()
        .find(|t| t.job == "one")
        .expect("its trial ended");
    assert!(!raise.went_back);
    assert_eq!(raise.rate_measured, 0.0);
    assert_eq!(run.counts("one"), count(2));
    // `two`'s steps are kept beside `one`'s two copies, the count named.
    let kept = run.pool.shared("two", "f", &device("a", 0), &[]);
    let beside = Sharing::from([("one".to_string(), "f×2".to_string())]);
    assert!(kept.iter().any(|s| s.sharing == beside), "{kept:#?}");
    // Its share's trial weighed `one` alone before it at what its two copies ran, each copy's
    // 0.025 s a turn of both: 80 items a second, not 40.
    let share = (ended.iter())
        .find(|t| t.job == "two")
        .expect("its share's trial ended");
    assert!(close(share.slowed[0].rate_alone, 80.0), "{share:#?}");
    // Judged, on `two`'s figure beside the two copies, found under the same set.
    assert!(share.rate_measured > 0.0, "{share:#?}");
    // Weighed next, `two` is priced at that figure, looked up beside `one`'s two copies.
    let r = run.tick();
    let two = (r.candidates[0].shares.iter())
        .find(|s| s.job == "two")
        .expect("it shares the device");
    assert_eq!(two.figure, Figure::Measured, "{two:#?}");
}

#[test]
fn a_raise_left_unjudged_at_its_deadline_is_not_priced_by_its_few_steps() {
    let mut run = Run::new();
    run.apply(needing("one", 90.0));
    run.steps("one", 0, TRIAL_STEPS + SHARE_STEPS, 0.010);
    let r = run.tick();
    assert_eq!(run.counts("one"), count(2), "{r:#?}");
    // Its copies' windows, then one step past them at 80 items a second, below its need; then
    // its deadline.
    run.steps("one", 100, 2 * TRIAL_STEPS, 0.010);
    run.step("one", 200, 0.025);
    run.t += 10.0;
    let r = run.tick();
    assert_eq!(r.trials.len(), 1);
    assert!(!r.trials[0].went_back);
    // Unjudged, its one step is no figure: it is priced by the sum, and stays placed.
    assert_eq!(run.counts("one"), count(2));
    assert_eq!(
        run.pool.arrangement("one").unwrap().places,
        [Place::Copies(vec![device("a", 0)])]
    );
}

#[test]
fn a_raise_that_goes_back_leaves_no_steps_of_its_copies_to_price_the_count_before() {
    let mut run = measured_alone();
    run.tick();
    // Its copies' windows and five steps past them at 80 items a second: then nothing until its
    // deadline.
    run.steps("one", 100, 2 * TRIAL_STEPS + 5, 0.025);
    run.t += 10.0;
    // `two` arrives past the deadline: the raise goes back first, then `two` is placed beside.
    let r = run.apply(single("two", 1, 1));
    assert!(r.trials.iter().any(|t| t.job == "one" && t.went_back));
    assert!(run.counts("one").is_empty());
    let mut ended = Vec::new();
    for k in 0..2 * (TRIAL_STEPS + SHARE_STEPS) {
        ended.extend(run.step("two", k, 0.02).trials);
        ended.extend(run.step("one", 300 + k, 0.02).trials);
    }
    let share = ended
        .iter()
        .find(|t| t.job == "two")
        .expect("its share's trial ended");
    // `one` alone before it at its cost, 100 items a second: not at its copies' 40.
    assert_eq!(share.slowed.len(), 1);
    assert!(close(share.slowed[0].rate_alone, 100.0), "{share:#?}");
}

#[test]
fn a_raise_on_one_device_is_judged_by_what_its_copies_run_there() {
    let mut run = Run::two();
    run.apply(single("one", 1, 1));
    let both = Place::Copies(vec![device("a", 0), device("b", 0)]);
    assert_eq!(run.pool.arrangement("one").unwrap().places, [both]);
    for k in 0..TRIAL_STEPS + SHARE_STEPS {
        run.step_on("one", device("a", 0), 2 * k, 0.010);
        run.step_on("one", device("b", 0), 2 * k + 1, 0.010);
    }
    let r = run.tick();
    assert_eq!(
        r.candidates[r.chosen.unwrap()].arrangements[0].counts,
        count(2)
    );
    // Its two copies on `a/0` run 2 / 0.012 items a second against 100; `b/0`, its trace begun
    // again, tells too few steps to be measured, and is priced at its stated cost meanwhile.
    let mut ended = Vec::new();
    for k in 0..2 * (TRIAL_STEPS + SHARE_STEPS) {
        ended.extend(run.step_on("one", device("a", 0), 100 + k, 0.012).trials);
        if k < TRIAL_STEPS {
            ended.extend(run.step_on("one", device("b", 0), 200 + k, 0.010).trials);
        }
    }
    assert_eq!(ended.len(), 1);
    assert!(close(ended[0].rate_before, 100.0) && close(ended[0].rate_measured, 2.0 / 0.012));
    assert!(!ended[0].went_back);
    assert_eq!(run.counts("one"), count(2));
}

#[test]
fn a_share_s_trial_beside_a_job_whose_count_was_raised_elsewhere_is_not_judged() {
    let mut run = Run::two();
    run.apply(single("one", 1, 1));
    for k in 0..TRIAL_STEPS + SHARE_STEPS {
        run.step_on("one", device("a", 0), 2 * k, 0.010);
        run.step_on("one", device("b", 0), 2 * k + 1, 0.010);
    }
    // `two`, pinned to `b`, is placed beside `one` there, on a share's trial.
    run.apply(pinned_single("two", "b"));
    assert_eq!(
        run.pool.arrangement("two").unwrap().places,
        [Place::Copies(vec![device("b", 0)])]
    );
    // A tick raises `one` on `a/0`, which it holds alone.
    run.tick();
    assert_eq!(run.counts("one"), count(2));
    let mut ended = Vec::new();
    for k in 0..2 * (TRIAL_STEPS + SHARE_STEPS) {
        ended.extend(run.step_on("two", device("b", 0), k, 0.02).trials);
        ended.extend(run.step_on("one", device("b", 0), 300 + k, 0.02).trials);
        ended.extend(run.step_on("one", device("a", 0), 600 + k, 0.012).trials);
    }
    run.t += 10.0;
    ended.extend(run.tick().trials);
    let share = ended
        .iter()
        .find(|t| t.job == "two")
        .expect("its share's trial ended");
    // `one` is not as it was when `two` was placed: the share is not judged.
    assert_eq!(share.slowed[0].rate_shared, None, "{share:#?}");
}

#[test]
fn a_copy_s_steps_are_kept_once_every_copy_is_past_its_window_beside_the_others() {
    let mut run = measured_alone();
    let before = run.pool.arranged("one").unwrap();
    let unit = run.pool.measured()[0].count;
    run.tick();
    assert_eq!(run.counts("one"), count(2));
    let step = |run: &mut Run, item: u64, copy: u32, arrangement: u64| {
        run.t += 0.02;
        run.apply(Change::Step {
            job: "one".into(),
            part: "f".into(),
            item,
            device: device("a", 0),
            arrangement,
            seconds: 0.02,
            settled: true,
            copy,
            sent: 0,
            version: 0,
            seed: None,
            took: vec![],
        });
    };
    let now = run.pool.arranged("one").unwrap();
    // A step of the runner the raise stopped, said under the arrangement before: kept nowhere.
    step(&mut run, 90, 0, before);
    // Copy 0 alone through its window and two steps past it: not kept, copy 1 not running.
    for item in 0..TRIAL_STEPS + 2 {
        step(&mut run, 100 + item, 0, now);
    }
    // Then both by turns: copy 1 through its window, copy 0 not kept meanwhile; from copy 0's
    // step after copy 1's window, past every window, each kept beside the other copy, the
    // count named: that one and four of each.
    for item in 0..TRIAL_STEPS + 4 {
        step(&mut run, 200 + 2 * item, 1, now);
        step(&mut run, 201 + 2 * item, 0, now);
    }
    let kept = run.pool.shared("one", "f", &device("a", 0), &[]);
    let beside = (kept.iter())
        .find(|s| s.sharing == Sharing::from([("one".to_string(), "f×2".to_string())]))
        .unwrap();
    assert_eq!(beside.count, 1 + 2 * 4);
    assert_eq!(kept.len(), 1);
    // The pool's tally of the unit there takes no step of two copies: each is two copies' turn.
    assert_eq!(run.pool.measured()[0].count, unit);
}

/// A raise is judged at the top of its mean's band, a step's spread over the root of the steps'
/// count, not at the top of one step's spread: copies that run a tenth under the count before, in
/// a spread of 0.3 a step, go back.
#[test]
fn a_raise_that_loses_a_tenth_goes_back_though_inside_its_steps_spread() {
    let mut run = measured_alone();
    run.tick();
    assert_eq!(run.counts("one"), count(2));
    // Each copy's item in 0.7 and 1.3 times 2 / 90 s by turns, both copies alike: 90 items a
    // second against 100, a spread of 0.3 a step, its mean's under 0.06.
    let mean = 2.0 / 90.0;
    let records: Vec<Record> = (0..2 * (TRIAL_STEPS + SHARE_STEPS))
        .map(|k| {
            run.step(
                "one",
                100 + k,
                mean * [0.7, 0.7, 1.3, 1.3][(k % 4) as usize],
            )
        })
        .collect();
    let ended: Vec<_> = records.iter().flat_map(|r| &r.trials).collect();
    assert_eq!(ended.len(), 1);
    assert!(
        (ended[0].rate_measured - 90.0).abs() < 1.0,
        "{:?}",
        ended[0]
    );
    assert!(ended[0].went_back);
    assert!(run.counts("one").is_empty());
}

/// A part's memory on a device is counted once a copy: a job that fits beside one copy of `one`
/// and not beside two waits while `one` holds two.
#[test]
fn a_job_that_fits_beside_one_copy_and_not_beside_two_waits_while_two_are_held() {
    let mut run = Run::new();
    run.apply(single("one", 1, 5));
    run.steps("one", 0, TRIAL_STEPS + SHARE_STEPS, 0.010);
    run.tick();
    assert_eq!(run.counts("one"), count(2));
    // 8 GiB beside two copies of 5 is 18 GiB, more than 16; beside one, 13.
    let r = run.apply(single("two", 1, 8));
    assert_eq!(
        run.pool.arrangement("two").unwrap().places,
        [Place::Waiting],
        "{r:#?}"
    );
    assert_eq!(run.counts("one"), count(2));
}

/// A raise whose copies run more items a second, within its band, but leave the job below its
/// need, goes back.
#[test]
fn a_raise_that_leaves_the_job_below_its_need_goes_back() {
    let mut run = Run::new();
    run.apply(needing("one", 99.5));
    run.steps("one", 0, TRIAL_STEPS + SHARE_STEPS, 0.010);
    run.tick();
    assert_eq!(run.counts("one"), count(2));
    // As in the raise that stays within its band: 99.0 items a second, under the need's 99.5.
    let records: Vec<Record> = (0..2 * (TRIAL_STEPS + SHARE_STEPS))
        .map(|k| run.step("one", 100 + k, if k % 2 == 0 { 0.018 } else { 0.0224 }))
        .collect();
    let ended: Vec<_> = records.iter().flat_map(|r| &r.trials).collect();
    assert_eq!(ended.len(), 1);
    assert!(ended[0].rate_measured < 99.5 && ended[0].rate_measured > 98.0);
    assert!(ended[0].went_back, "{:?}", ended[0]);
    assert!(run.counts("one").is_empty());
}

/// A job ended takes its own figures with it: one submitted again under its name is not measured
/// by the first's steps, and no raise is weighed for it before its own.
#[test]
fn a_job_submitted_again_under_its_name_is_not_measured_by_the_one_that_ended() {
    let mut run = measured_alone();
    assert!(run.pool.raise_due());
    run.apply(Change::End { job: "one".into() });
    run.apply(single("one", 1, 1));
    assert!(!run.pool.raise_due());
    let r = run.tick();
    assert!(no_raise(&r), "{r:#?}");
    assert!(run.counts("one").is_empty());
}
