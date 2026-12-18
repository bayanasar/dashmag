//! J11: a count of a part's copies on a device, raised on a tick where the job holds the device
//! alone and its figure there is measured, and tried as a share is: the part beside its own copies.

mod common;

use common::*;
use mag_by::{Backend, Change, CopyCount, Mark, Move, Place, Record};
use mag_mortar::{ESTIMATE_BAND, Pool, SHARE_STEPS, TRIAL_STEPS};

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

    /// `job`'s part `f` ran item `item` on `a/0`, settled, in `seconds`, told that long after the
    /// change before: the record.
    fn step(&mut self, job: &str, item: u64, seconds: f64) -> Record {
        self.t += seconds;
        self.apply(Change::Step {
            job: job.into(),
            part: "f".into(),
            item,
            device: device("a", 0),
            arrangement: 0,
            seconds,
            settled: true,
        })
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
    // Its trial is a share's: the window and SHARE_STEPS past it at the device's step, two
    // copies' 0.01 s.
    let seconds = (TRIAL_STEPS + SHARE_STEPS + 1) as f64 * 0.02;
    assert!(close(m.trial_seconds.unwrap(), seconds));
    assert_eq!(run.counts("one"), count(2));
}

#[test]
fn a_raise_whose_copies_run_more_items_a_second_stays_and_the_next_count_is_weighed_later() {
    let mut run = measured_alone();
    run.tick();
    assert_eq!(run.counts("one"), count(2));
    // Each copy runs an item in 0.012 s beside the other: 2 / 0.012 items a second, against 100
    // before. Judged once SHARE_STEPS are told past the window.
    let records = run.steps("one", 100, TRIAL_STEPS + SHARE_STEPS, 0.012);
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
}

#[test]
fn a_raise_whose_copies_run_fewer_items_a_second_goes_back_and_is_not_tried_again() {
    let mut run = measured_alone();
    run.tick();
    // Each copy runs an item in 0.025 s beside the other: 80 items a second, against 100.
    let records = run.steps("one", 100, TRIAL_STEPS + SHARE_STEPS, 0.025);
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
    // At two copies, unmeasured, a tick weighs no raise to four; measured, it does.
    assert!(no_raise(&r));
    run.steps("one", 200, TRIAL_STEPS + SHARE_STEPS, 0.012);
    let r = run.tick();
    assert_eq!(r.candidates[1].arrangements[0].counts, count(4));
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
    let records: Vec<Record> = (0..TRIAL_STEPS + SHARE_STEPS)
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
