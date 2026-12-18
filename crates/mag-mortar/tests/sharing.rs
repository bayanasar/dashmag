//! M-6.3: a part's steps past its runner's settled window are kept by the parts of other jobs that
//! stepped on its device between each and the one before: stepping, not merely placed.

mod common;

use common::*;
use mag_by::{Backend, Change, Figure, Mark, Place, Share};
use mag_mortar::{Pool, Shared, Sharing, TRIAL_STEPS};

/// A pool told its changes a millisecond apart.
struct Run {
    pool: Pool,
    t: f64,
}

impl Run {
    fn apply(&mut self, change: Change) {
        self.t += 0.001;
        self.pool.apply(change, self.t).unwrap();
    }

    /// `job`'s part `part` ran item `item` on `a/0`, settled, in `seconds`.
    fn step(&mut self, job: &str, part: &str, item: u64, seconds: f64) {
        self.apply(Change::Step {
            job: job.into(),
            part: part.into(),
            item,
            device: device("a", 0),
            arrangement: 0,
            seconds,
            settled: true,
        });
    }

    fn shared(&self, job: &str, part: &str) -> Vec<Shared> {
        self.pool.shared(job, part, &device("a", 0), &[])
    }
}

/// A job of one part `f` of the unit `u`, `priority`, with 1000 items.
fn single(name: &str, priority: u32) -> Change {
    submit_items(
        job(
            name,
            priority,
            vec![input("x", Owner)],
            vec![part("f", "u", Mark::Replicable, 1)],
            vec![edge("x", Some("f")), edge("f", None)],
        ),
        1000,
    )
}

fn set(parts: &[(&str, &str)]) -> Sharing {
    parts
        .iter()
        .map(|(j, p)| (j.to_string(), p.to_string()))
        .collect()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9
}

#[test]
fn a_part_s_steps_are_kept_by_the_other_jobs_parts_that_stepped_on_its_device_since_its_last() {
    let mut run = Run {
        pool: Pool::new(
            vec![member("a", Owner)],
            vec![offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.01)])],
        ),
        t: 0.0,
    };
    run.apply(single("one", 1));
    let on_a = Place::Copies(vec![device("a", 0)]);
    assert_eq!(
        run.pool.arrangement("one").unwrap().places,
        std::slice::from_ref(&on_a)
    );
    // `one` alone: its settled window, then four steps past it, alone.
    for item in 0..TRIAL_STEPS + 4 {
        run.step("one", "f", item, 0.010);
    }
    assert_eq!(run.shared("one", "f").len(), 1);
    let alone = &run.shared("one", "f")[0];
    assert_eq!((alone.sharing.len(), alone.count), (0, 4));
    assert!(close(alone.mean_seconds, 0.010));

    // `two` arrives at a higher priority and is placed beside it.
    run.apply(single("two", 2));
    assert_eq!(
        run.pool.arrangement("two").unwrap().places,
        std::slice::from_ref(&on_a)
    );
    assert_eq!(run.pool.arrangement("one").unwrap().places, [on_a]);
    // They step in turn: each of `one`'s steps after `two`'s first shares the device with it, and
    // `two`'s past its window with `one`.
    for k in 0..TRIAL_STEPS + 6 {
        run.step("two", "f", k, 0.016);
        run.step("one", "f", TRIAL_STEPS + 4 + k, 0.014);
    }
    let one = run.shared("one", "f");
    assert_eq!(one.len(), 2);
    assert_eq!((one[0].sharing.len(), one[0].count), (0, 4));
    assert_eq!(one[1].sharing, set(&[("two", "f")]));
    assert_eq!(one[1].count, TRIAL_STEPS + 6);
    assert!(close(one[1].mean_seconds, 0.014) && close(one[1].band, 0.0));
    let two = run.shared("two", "f");
    assert_eq!(two.len(), 1);
    assert_eq!(two[0].sharing, set(&[("one", "f")]));
    assert_eq!(two[0].count, 6);
    assert!(close(two[0].mean_seconds, 0.016));

    // `two` steps three times while `one` steps none: placed beside it, `one` is not stepping, so
    // the second and third of them ran alone.
    for k in 0..3 {
        run.step("two", "f", 100 + k, 0.009);
    }
    let two = run.shared("two", "f");
    assert_eq!(two.len(), 2);
    assert_eq!((two[0].sharing.len(), two[0].count), (0, 2));
    assert!(close(two[0].mean_seconds, 0.009));
    assert_eq!((&two[1].sharing, two[1].count), (&set(&[("one", "f")]), 7));

    // `two` ends with steps told since `one`'s last: `one`'s next step is not shared with a job
    // the pool no longer holds.
    run.apply(Change::End { job: "two".into() });
    run.step("one", "f", 500, 0.011);
    let one = run.shared("one", "f");
    assert_eq!((one[0].sharing.len(), one[0].count), (0, 5));
    assert_eq!(one[1].count, TRIAL_STEPS + 6);
    assert!(run.shared("two", "f").is_empty());
}

#[test]
fn the_parts_of_the_same_job_on_a_device_do_not_share_it() {
    let mut run = Run {
        pool: Pool::new(
            vec![member("a", Owner)],
            vec![offer(device("a", 0), Backend::Cuda, 16, &[("block", 0.01)])],
        ),
        t: 0.0,
    };
    run.apply(submit_items(chain("pair", &[1, 1]), 1000));
    let on_a = Place::On(device("a", 0));
    assert_eq!(
        run.pool.arrangement("pair").unwrap().places,
        [on_a.clone(), on_a]
    );
    for item in 0..TRIAL_STEPS + 3 {
        run.step("pair", "p0", item, 0.004);
        run.step("pair", "p1", item, 0.006);
    }
    for (part, seconds) in [("p0", 0.004), ("p1", 0.006)] {
        let traced = run.shared("pair", part);
        assert_eq!(traced.len(), 1, "{part}");
        assert_eq!((traced[0].sharing.len(), traced[0].count), (0, 3), "{part}");
        assert!(close(traced[0].mean_seconds, seconds), "{part}");
    }
}

/// `one` and `two` on `a/0`, 0.01 s a step of `u` stated, `two` placed beside `one` at twice its
/// priority; `one` stepped past its settled window alone.
fn pair() -> Run {
    let mut run = Run {
        pool: Pool::new(
            vec![member("a", Owner)],
            vec![offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.01)])],
        ),
        t: 0.0,
    };
    run.apply(single("one", 1));
    for item in 0..TRIAL_STEPS + 4 {
        run.step("one", "f", item, 0.010);
    }
    run.apply(single("two", 2));
    let on_a = Place::Copies(vec![device("a", 0)]);
    for job in ["one", "two"] {
        assert_eq!(
            run.pool.arrangement(job).unwrap().places,
            std::slice::from_ref(&on_a)
        );
    }
    run
}

/// The one candidate of a run that leaves `one` and `two` where they are, as a job that can go
/// nowhere arrives and waits: its score and band, and its figures for the shared device.
fn kept(run: &mut Run, name: &str) -> (f64, f64, Vec<Share>) {
    run.t += 0.001;
    let record = run.pool.apply(tick(name), run.t).unwrap().clone();
    assert_eq!(record.candidates.len(), 1);
    let c = &record.candidates[0];
    (c.score.unwrap(), c.band.unwrap(), c.shares.clone())
}

/// Whether `share` is `job`'s on `a/0`, `figure`, at `seconds` and the spread of `steps`.
fn is(share: &Share, job: &str, figure: Figure, seconds: f64, band: f64) -> bool {
    share.job == job
        && share.device == device("a", 0)
        && share.figure == figure
        && close(share.seconds, seconds)
        && close(share.band, band)
}

/// The steps' standard deviation over their mean.
fn spread(steps: &[f64]) -> f64 {
    let mean = steps.iter().sum::<f64>() / steps.len() as f64;
    let var = steps.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (steps.len() - 1) as f64;
    var.sqrt() / mean
}

#[test]
fn a_device_shared_by_the_same_parts_as_measured_rates_them_at_what_was_measured() {
    let mut run = pair();
    // `two` steps through its settled window beside `one`, which has one step fewer than
    // `TRIAL_STEPS` beside it: both are rated at the device's load, the sum of their stated
    // costs, 50 items a second each, each at its priority over its best alone of 100.
    for k in 0..TRIAL_STEPS - 1 {
        run.step("two", "f", k, 0.016);
        run.step("one", "f", 100 + k, 0.014);
    }
    let (score, band, shares) = kept(&mut run, "t1");
    assert!(close(band, 0.05), "{band}");
    assert!(close(score, (1.0 * 50.0 + 2.0 * 50.0) / 100.0), "{score}");
    assert_eq!(shares.len(), 2);
    assert!(
        is(&shares[0], "one", Figure::Summed, 0.02, 0.05),
        "{shares:?}"
    );
    assert!(
        is(&shares[1], "two", Figure::Summed, 0.02, 0.05),
        "{shares:?}"
    );

    // One more each: `one` has `TRIAL_STEPS` beside `two` and is rated at their 14 ms; `two`,
    // its window just past, at the load still.
    run.step("two", "f", TRIAL_STEPS - 1, 0.016);
    run.step("one", "f", 100 + TRIAL_STEPS - 1, 0.014);
    let (score, _, shares) = kept(&mut run, "t2");
    assert!(close(score, (1.0 / 0.014 + 2.0 * 50.0) / 100.0), "{score}");
    assert!(
        is(&shares[0], "one", Figure::Measured, 0.014, 0.0),
        "{shares:?}"
    );
    assert!(
        is(&shares[1], "two", Figure::Summed, 0.02, 0.05),
        "{shares:?}"
    );

    // `TRIAL_STEPS` more each, 4 ms over and under in turn: `two` is rated at its 16 ms too, and
    // each band is its steps' spread.
    let (mut one, mut two) = (vec![0.014; TRIAL_STEPS as usize], Vec::new());
    for k in 0..TRIAL_STEPS {
        let wide = if k % 2 == 0 { 0.004 } else { -0.004 };
        run.step("two", "f", 100 + k, 0.016 + wide);
        run.step("one", "f", 200 + k, 0.014 + wide);
        two.push(0.016 + wide);
        one.push(0.014 + wide);
    }
    let (score, band, shares) = kept(&mut run, "t3");
    assert!(close(score, (1.0 / 0.014 + 2.0 / 0.016) / 100.0), "{score}");
    // The candidate's band is its jobs' widest: `two`'s spread, wider than the costs stated.
    assert!(spread(&two) > spread(&one) && spread(&one) > 0.05);
    assert!(close(band, spread(&two)), "{band}");
    assert!(
        is(&shares[0], "one", Figure::Measured, 0.014, spread(&one)),
        "{shares:?}"
    );
    assert!(
        is(&shares[1], "two", Figure::Measured, 0.016, spread(&two)),
        "{shares:?}"
    );
}

#[test]
fn a_job_rated_at_seconds_measured_takes_their_spread_for_its_band_not_its_cost_s() {
    let mut run = pair();
    // Both step steadily beside each other, `two` through its window and as many past it.
    for k in 0..2 * TRIAL_STEPS {
        run.step("two", "f", k, 0.016);
        run.step("one", "f", 100 + k, 0.014);
    }
    let (score, band, shares) = kept(&mut run, "t");
    assert!(close(score, (1.0 / 0.014 + 2.0 / 0.016) / 100.0), "{score}");
    assert!(
        is(&shares[0], "one", Figure::Measured, 0.014, 0.0),
        "{shares:?}"
    );
    assert!(
        is(&shares[1], "two", Figure::Measured, 0.016, 0.0),
        "{shares:?}"
    );
    // The costs stated, 0.05 wide, rate neither job here.
    assert!(close(band, 0.0), "{band}");
}
