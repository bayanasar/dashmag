//! M-6.3: a part's steps past its runner's settled window are kept by the parts of other jobs that
//! stepped on its device between each and the one before: stepping, not merely placed.

mod common;

use common::*;
use mag_by::{Backend, Change, Figure, Mark, Place, Record, Share, Slowed, Trial};
use mag_mortar::{AGING_SECONDS, ESTIMATE_BAND, Pool, SHARE_STEPS, Shared, Sharing, TRIAL_STEPS};

/// A pool told its changes a millisecond apart.
struct Run {
    pool: Pool,
    t: f64,
}

impl Run {
    fn apply(&mut self, change: Change) -> Record {
        self.t += 0.001;
        self.pool.apply(change, self.t).unwrap().clone()
    }

    /// `job`'s part `part` ran item `item` on `a/0`, settled, in `seconds`, told that long after
    /// the change before: the record.
    fn step(&mut self, job: &str, part: &str, item: u64, seconds: f64) -> Record {
        self.t += seconds;
        self.apply(Change::Step {
            job: job.into(),
            part: part.into(),
            item,
            device: device("a", 0),
            arrangement: self.pool.arranged(job).unwrap_or(0),
            seconds,
            settled: true,
            copy: 0,
            sent: 0,
            version: 0,
            seed: None,
            took: vec![],
        })
    }

    /// `two` and `one` each ran a step of `f` on `a/0` at once, in their seconds, told as each
    /// ends: the records.
    fn together(&mut self, item: u64, seconds_one: f64, seconds_two: f64) -> [Record; 2] {
        let mut told = [(seconds_two, "two", item), (seconds_one, "one", 100 + item)];
        told.sort_by(|a, b| a.0.total_cmp(&b.0));
        let began = self.t;
        told.map(|(seconds, job, item)| {
            self.t = self.t.max(began + seconds);
            self.apply(Change::Step {
                job: job.into(),
                part: "f".into(),
                item,
                device: device("a", 0),
                arrangement: self.pool.arranged(job).unwrap_or(0),
                seconds,
                settled: true,
                copy: 0,
                sent: 0,
                version: 0,
                seed: None,
                took: vec![],
            })
        })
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
    // the pool no longer holds, and what it measured beside `two` goes with `two`.
    run.apply(Change::End { job: "two".into() });
    run.step("one", "f", 500, 0.011);
    let one = run.shared("one", "f");
    assert_eq!(one.len(), 1);
    assert_eq!((one[0].sharing.len(), one[0].count), (0, 5));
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
    // `two` steps through its settled window and on beside `one`, which has one step fewer than
    // `SHARE_STEPS` beside it: both are rated at the device's load, the sum of their stated
    // costs, 50 items a second each, each at its priority over its best alone of 100; the sum,
    // over two jobs' parts, an estimate.
    for k in 0..SHARE_STEPS - 1 {
        run.step("two", "f", k, 0.016);
        run.step("one", "f", 100 + k, 0.014);
    }
    let (score, band, shares) = kept(&mut run, "t1");
    assert!(close(band, ESTIMATE_BAND), "{band}");
    assert!(close(score, (1.0 * 50.0 + 2.0 * 50.0) / 100.0), "{score}");
    assert_eq!(shares.len(), 2);
    assert!(
        is(&shares[0], "one", Figure::Summed, 0.02, ESTIMATE_BAND),
        "{shares:?}"
    );
    assert!(
        is(&shares[1], "two", Figure::Summed, 0.02, ESTIMATE_BAND),
        "{shares:?}"
    );

    // One more each: `one` has `SHARE_STEPS` beside `two` and is rated at their 14 ms; `two`,
    // its window past, at the load still.
    run.step("two", "f", SHARE_STEPS - 1, 0.016);
    run.step("one", "f", 100 + SHARE_STEPS - 1, 0.014);
    let (score, _, shares) = kept(&mut run, "t2");
    assert!(close(score, (1.0 / 0.014 + 2.0 * 50.0) / 100.0), "{score}");
    assert!(
        is(&shares[0], "one", Figure::Measured, 0.014, 0.0),
        "{shares:?}"
    );
    assert!(
        is(&shares[1], "two", Figure::Summed, 0.02, ESTIMATE_BAND),
        "{shares:?}"
    );

    // `SHARE_STEPS` more each, 4 ms over and under in turn: `two` is rated at its 16 ms too, and
    // each band is its steps' spread.
    let (mut one, mut two) = (
        vec![0.014; SHARE_STEPS as usize],
        vec![0.016; (SHARE_STEPS - TRIAL_STEPS) as usize],
    );
    for k in 0..SHARE_STEPS {
        let wide = if k % 2 == 0 { 0.004 } else { -0.004 };
        run.step("two", "f", 100 + k, 0.016 + wide);
        run.step("one", "f", 200 + k, 0.014 + wide);
        two.push(0.016 + wide);
        one.push(0.014 + wide);
    }
    let (score, band, shares) = kept(&mut run, "t3");
    assert!(close(score, (1.0 / 0.014 + 2.0 / 0.016) / 100.0), "{score}");
    // The candidate's band is its jobs' widest: `two`'s spread, wider than the costs stated.
    assert!(spread(&one).min(spread(&two)) > 0.05);
    assert!(close(band, spread(&one).max(spread(&two))), "{band}");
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
    // Both step steadily beside each other, `two` through its window and a share's steps past it.
    for k in 0..TRIAL_STEPS + SHARE_STEPS {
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

/// `pair`'s jobs stepping at once beside each other, `two` through its settled window and on,
/// `one` past its: `one` in `seconds_one` a step, `two` in `seconds_two`, until a record ends a
/// trial; that trial.
fn until_judged(run: &mut Run, seconds_one: f64, seconds_two: f64) -> Trial {
    for k in 0..4 * SHARE_STEPS {
        for record in run.together(k, seconds_one, seconds_two) {
            if let Some(t) = record.trials.first() {
                return t.clone();
            }
        }
    }
    panic!("no trial ended");
}

fn placed(run: &Run, job: &str) -> bool {
    !(run.pool.arrangement(job).unwrap().places).contains(&Place::Waiting)
}

#[test]
fn a_share_placed_at_the_sum_is_tried_and_kept_where_the_jobs_measured_together_score_more() {
    // `two` arrives at twice `one`'s priority and is placed beside it at the sum, which says
    // each runs at 50 a second: on trial.
    let mut run = pair();
    // Each runs at 1 / 14 ms beside the other: together, at their priorities over their best
    // alone of 100, 2.14 against `one`'s 1 alone (its 12 steps at 10 ms).
    let t = until_judged(&mut run, 0.014, 0.014);
    assert_eq!(t.job, "two");
    assert!(!t.went_back);
    assert!(
        close(t.rate_predicted, 50.0) && close(t.rate_measured, 1.0 / 0.014),
        "{t:?}"
    );
    assert_eq!((t.rate_before, &t.back), (0.0, &None));
    assert_eq!(t.slowed.len(), 1);
    let Slowed {
        job,
        rate_alone,
        rate_shared,
    } = &t.slowed[0];
    assert_eq!(job, "one");
    assert!(close(*rate_alone, 100.0) && close(rate_shared.unwrap(), 1.0 / 0.014));
    assert!(placed(&run, "two") && placed(&run, "one"));
}

#[test]
fn a_share_that_loses_measured_goes_back_to_waiting_and_only_aging_places_it_again() {
    let mut run = pair();
    // Each runs at 20 a second beside the other: together 0.6 against `one`'s 1 alone.
    let t = until_judged(&mut run, 0.050, 0.050);
    assert_eq!(t.job, "two");
    assert!(t.went_back, "{t:?}");
    assert!(close(t.slowed[0].rate_shared.unwrap(), 20.0), "{t:?}");
    assert!(!placed(&run, "two") && placed(&run, "one"));

    // The next run weighs the share at what was measured, not the sum that placed it: 0.2 and
    // 0.4 against 1, and `two` waits; at the sum it would have been placed again (1.5).
    let r = run.apply(tick("t1"));
    assert!(!placed(&run, "two"), "{r:?}");
    let share = |r: &Record| {
        let c = (r.candidates.iter())
            .find(|c| {
                c.arrangements
                    .iter()
                    .any(|a| a.job == "two" && !a.places.contains(&Place::Waiting))
            })
            .expect("a candidate places two");
        c.shares.iter().find(|s| s.job == "two").unwrap().clone()
    };
    let s = share(&r);
    assert!(
        s.figure == Figure::Measured && close(s.seconds, 0.050) && s.band < 1e-6,
        "{s:?}"
    );

    // Aged past `0.2 + 0.4 × (1 + w / 60) = 1`, at w = 60 s, it is placed again, at the figure
    // measured, and not on trial: no trial ends however long the two run beside each other.
    run.t += AGING_SECONDS + 1.0;
    let r = run.apply(tick("t2"));
    assert!(placed(&run, "two"), "{r:?}");
    assert_eq!(share(&r).figure, Figure::Measured);
    for k in 0..4 * SHARE_STEPS {
        for record in [
            run.step("two", "f", 500 + k, 0.050),
            run.step("one", "f", 500 + k, 0.050),
        ] {
            assert!(record.trials.is_empty(), "{record:?}");
        }
    }
}

/// A pool of `a/0` alone, `seconds` a step of `u` stated, with `one` on it at priority 1 and
/// `need` items a second if any, stepped through its settled window and four past it at 10 ms.
fn alone(seconds: f64, need: Option<f64>) -> Run {
    let mut run = Run {
        pool: Pool::new(
            vec![member("a", Owner)],
            vec![offer(device("a", 0), Backend::Cuda, 16, &[("u", seconds)])],
        ),
        t: 0.0,
    };
    let mut one = single("one", 1);
    if let Change::Submit { graph, .. } = &mut one {
        graph.job.need.rate_per_second = need;
    }
    run.apply(one);
    for item in 0..TRIAL_STEPS + 4 {
        run.step("one", "f", item, 0.010);
    }
    run
}

#[test]
fn a_share_placed_after_a_wait_is_judged_at_the_priority_it_was_placed_at() {
    let mut run = alone(0.01, None);
    // `big` holds the card's memory left; `two`, at `one`'s priority, waits for it 30 s, and is
    // then placed beside `one` at its aged priority of 1.5, on trial.
    let big = submit_items(
        job(
            "big",
            1,
            vec![input("x", Owner)],
            vec![part("f", "u", Mark::Atomic, 15)],
            vec![edge("x", Some("f")), edge("f", None)],
        ),
        1000,
    );
    run.apply(big);
    assert!(placed(&run, "big"));
    run.apply(single("two", 1));
    assert!(!placed(&run, "two"));
    run.t += 30.0;
    run.apply(Change::End { job: "big".into() });
    assert!(placed(&run, "two"));
    // Each runs at 45 a second beside the other: at the 1.5 it was placed at, 1.125 against
    // `one`'s 1 alone, and it stays; at its priority unaged, 0.9, it would go back.
    let t = until_judged(&mut run, 1.0 / 45.0, 1.0 / 45.0);
    assert_eq!(t.job, "two");
    assert!(close(t.rate_measured, 45.0), "{t:?}");
    assert!(!t.went_back, "{t:?}");
    assert!(placed(&run, "two"));
}

#[test]
fn a_share_that_scores_more_measured_goes_back_where_it_breaks_a_need() {
    // 4 ms a step stated: `one` needs 80 a second, and the sum, 125 each, keeps it.
    let mut run = alone(0.004, Some(80.0));
    run.apply(single("two", 2));
    assert!(placed(&run, "two"));
    // Beside `two` it runs at 1 / 14 ms, 71: under its need, though the two together score 0.86
    // against its 0.4 alone (each over its best alone of 250).
    let t = until_judged(&mut run, 0.014, 0.014);
    assert_eq!(t.job, "two");
    assert!(t.went_back, "{t:?}");
    assert!(
        close(t.slowed[0].rate_shared.unwrap(), 1.0 / 0.014),
        "{t:?}"
    );
    assert!(!placed(&run, "two"));
}

#[test]
fn a_share_s_trial_past_its_deadline_unmeasured_is_not_judged_and_the_share_stays() {
    let mut run = pair();
    // Nothing steps beside `one`; past its deadline any change ends the trial.
    run.t += 60.0;
    let r = run.apply(tick("t"));
    let t = r.trials.first().expect("the trial ended");
    assert_eq!(t.job, "two");
    assert!(!t.went_back, "{t:?}");
    assert_eq!(t.slowed.len(), 1);
    assert_eq!(t.slowed[0].rate_shared, None, "{t:?}");
    assert!(placed(&run, "two"));
}

#[test]
fn a_share_s_trial_whose_slowed_job_moved_meanwhile_is_not_judged() {
    // `pair`, with member `c` in the pool and no device of it yet.
    let mut run = Run {
        pool: Pool::new(
            vec![member("a", Owner), member("c", Owner)],
            vec![offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.01)])],
        ),
        t: 0.0,
    };
    run.apply(single("one", 1));
    for item in 0..TRIAL_STEPS + 4 {
        run.step("one", "f", item, 0.010);
    }
    run.apply(single("two", 2));
    assert!(placed(&run, "two"));
    // `c/0` joins, as fast: `one` takes a copy there (J6), its places no longer those it was
    // measured alone in; `two`, on trial, moves on no join.
    run.apply(Change::Join {
        member: None,
        offer: offer(device("c", 0), Backend::Cuda, 16, &[("u", 0.01)]),
    });
    assert_eq!(
        run.pool.arrangement("one").unwrap().places,
        [Place::Copies(vec![device("a", 0), device("c", 0)])]
    );
    assert_eq!(
        run.pool.arrangement("two").unwrap().places,
        [Place::Copies(vec![device("a", 0)])]
    );
    // Measured beside each other on `a` at 20 a second, a share that would lose: not judged.
    let t = until_judged(&mut run, 0.050, 0.050);
    assert_eq!(t.job, "two");
    assert!(!t.went_back, "{t:?}");
    assert_eq!(t.slowed[0].rate_shared, None, "{t:?}");
    assert!(placed(&run, "two"));
}

#[test]
fn a_share_s_trial_waits_for_every_job_there_to_be_measured_beside_the_others() {
    let mut run = pair();
    // `two` steps twice for each of `one`'s, so only every other step of `two` has `one` beside
    // it: its window past at `one`'s 4th, it has `SHARE_STEPS` beside `one` at `one`'s 36th,
    // `one` its own at its 32nd. The trial waits for both, though `two`'s own trace has its
    // window and as many past it at `one`'s 8th.
    let mut ended = None;
    for k in 0..4 * SHARE_STEPS {
        let mut records = vec![
            run.step("two", "f", 2 * k, 0.014),
            run.step("two", "f", 2 * k + 1, 0.014),
        ];
        records.push(run.step("one", "f", 100 + k, 0.014));
        if let Some(t) = records.iter().find_map(|r| r.trials.first()) {
            ended = Some((t.clone(), k));
            break;
        }
    }
    let (t, k) = ended.expect("the trial ended");
    assert_eq!(
        k + 1,
        SHARE_STEPS + TRIAL_STEPS / 2,
        "ended with `one`'s step {k}"
    );
    assert!(
        close(t.slowed[0].rate_shared.unwrap(), 1.0 / 0.014),
        "{t:?}"
    );
}

#[test]
fn a_job_ended_takes_the_figures_measured_beside_it_with_it() {
    let mut run = pair();
    // `one` measured beside `two`, both past their windows.
    for k in 0..TRIAL_STEPS + SHARE_STEPS {
        run.step("two", "f", k, 0.016);
        run.step("one", "f", 100 + k, 0.014);
    }
    let (_, _, shares) = kept(&mut run, "t1");
    assert!(
        is(&shares[0], "one", Figure::Measured, 0.014, 0.0),
        "{shares:?}"
    );
    // `two` ends, and another job of its name and its part's name arrives: nothing measured
    // beside the first stands for it, and `one` is rated beside it at the sum.
    run.apply(Change::End { job: "two".into() });
    assert!(run.shared("one", "f").iter().all(|s| s.sharing.is_empty()));
    run.apply(single("two", 2));
    let (_, _, shares) = kept(&mut run, "t2");
    assert!(
        is(&shares[0], "one", Figure::Summed, 0.02, ESTIMATE_BAND),
        "{shares:?}"
    );
}

#[test]
fn a_job_rated_at_a_device_s_load_takes_the_widest_band_among_the_costs_summed() {
    // `a/0` states a cost for `u` alone: `two`'s unit `v` there is estimated, at a second and
    // `ESTIMATE_BAND`. `two` runs; `one`, of `u`, arrives beside it and is on trial at the load.
    let mut run = Run {
        pool: Pool::new(
            vec![member("a", Owner)],
            vec![offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.01)])],
        ),
        t: 0.0,
    };
    let mut two = single("two", 1);
    if let Change::Submit { graph, .. } = &mut two {
        graph.parts[0].unit = unit("v");
    }
    run.apply(two);
    run.apply(single("one", 4));
    assert!(placed(&run, "one") && placed(&run, "two"));
    // Its rate at the load, 1 / 1.01 s, is as wide as the estimate in it.
    run.t += 600.0;
    let r = run.apply(tick("t"));
    let t = r.trials.first().expect("the trial ended past its deadline");
    assert_eq!(t.job, "one");
    assert!(close(t.rate_predicted, 1.0 / 1.01), "{t:?}");
    assert!(
        close(t.rate_predicted_band, mag_mortar::ESTIMATE_BAND),
        "{t:?}"
    );
}

#[test]
fn a_move_s_trial_takes_its_rate_before_at_the_figure_measured_where_it_ran() {
    // `one`, atomic, on `a/0` beside `two`, pinned to `a`, each measured beside the other at
    // 14 ms: the score rates `one` there at 1 / 14 ms (loop 16).
    let mut run = Run {
        pool: Pool::new(
            vec![member("a", Owner), member("b", Owner)],
            vec![offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.01)])],
        ),
        t: 0.0,
    };
    // 5000 items, so that its trial may take what rerunning its steps so far stops.
    run.apply(submit_items(
        job(
            "one",
            1,
            vec![input("x", Owner)],
            vec![part("f", "u", Mark::Atomic, 1)],
            vec![edge("x", Some("f")), edge("f", None)],
        ),
        5000,
    ));
    let mut two = single("two", 2);
    if let Change::Submit { graph, .. } = &mut two {
        graph.parts[0] = pinned(graph.parts[0].clone(), mag_by::Pin::Member("a".into()));
    }
    run.apply(two);
    for k in 0..TRIAL_STEPS + SHARE_STEPS {
        run.step("two", "f", k, 0.014);
        run.step("one", "f", 100 + k, 0.014);
    }
    // `b/0` joins, estimated at twice as fast: `one` moves there on trial (J6).
    let mut fast = offer(device("b", 0), Backend::Cuda, 16, &[("u", 0.007)]);
    fast.costs[0].estimate = true;
    fast.costs[0].band = mag_mortar::ESTIMATE_BAND;
    let r = run.apply(Change::Join {
        member: None,
        offer: fast,
    });
    let m = &r.candidates[r.chosen.unwrap()].moved[0];
    assert!(m.trial_seconds.is_some(), "{m:?}");
    // The move is weighed from the rate the score gives `one` now, at the figure measured.
    assert!(close(m.rate_now, 1.0 / 0.014), "{m:?}");
    let mut ended = None;
    for k in 0..4 * SHARE_STEPS {
        let r = run.apply(Change::Step {
            job: "one".into(),
            part: "f".into(),
            item: 900 + k,
            device: device("b", 0),
            arrangement: run.pool.arranged("one").unwrap_or(0),
            seconds: 0.007,
            settled: true,
            copy: 0,
            sent: 0,
            version: 0,
            seed: None,
            took: vec![],
        });
        if let Some(t) = r.trials.first() {
            ended = Some(t.clone());
            break;
        }
    }
    let t = ended.expect("the trial ended");
    assert_eq!(t.job, "one");
    // Its trial's rate before is the rate the move was weighed from, at the figure measured on a
    // device it left.
    assert!(close(t.rate_before, 1.0 / 0.014), "{t:?}");
    assert!(close(t.rate_measured, 1.0 / 0.007) && !t.went_back, "{t:?}");
}

#[test]
fn a_share_short_of_its_steps_at_its_deadline_is_judged_on_what_it_has() {
    // `pair`: the sum says 50 a second each, so the trial waits for its window and
    // `SHARE_STEPS` past it, 41 steps at 50 a second, twice: 1.64 s. At 10 a second each, `two`
    // has 8 steps past its window then, steady: 0.1 and 0.2 against `one`'s 1, in a band of 0,
    // and it goes back on what it has.
    let mut run = pair();
    let t = until_judged(&mut run, 0.1, 0.1);
    assert_eq!(t.job, "two");
    assert!(t.went_back, "{t:?}");
    assert!(close(t.slowed[0].rate_shared.unwrap(), 10.0), "{t:?}");
    assert!(!placed(&run, "two") && placed(&run, "one"));
}

#[test]
fn a_share_s_trial_whose_slowed_job_ended_is_not_judged_and_says_so() {
    let mut run = pair();
    for k in 0..2 {
        run.together(k, 0.05, 0.05);
    }
    run.apply(Change::End { job: "one".into() });
    // `one` gone, nothing is measured beside it: past the deadline the trial ends, the job it
    // slowed still in its record.
    run.t += 60.0;
    let r = run.apply(tick("t"));
    let t = r.trials.first().expect("the trial ended");
    assert_eq!(t.job, "two");
    assert!(!t.went_back, "{t:?}");
    assert_eq!(t.slowed.len(), 1);
    assert_eq!(
        (t.slowed[0].job.as_str(), t.slowed[0].rate_shared),
        ("one", None)
    );
    assert!(placed(&run, "two"));
}

#[test]
fn a_share_s_trial_is_measured_on_the_devices_shared_alone() {
    // `one` pinned to `a`; `two` takes a copy on `a` beside it and one on `b` alone.
    let mut run = Run {
        pool: Pool::new(
            vec![member("a", Owner), member("b", Owner)],
            vec![
                offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.01)]),
                offer(device("b", 0), Backend::Cuda, 16, &[("u", 0.01)]),
            ],
        ),
        t: 0.0,
    };
    let mut one = single("one", 1);
    if let Change::Submit { graph, .. } = &mut one {
        graph.parts[0] = pinned(graph.parts[0].clone(), mag_by::Pin::Member("a".into()));
    }
    run.apply(one);
    for item in 0..TRIAL_STEPS + 4 {
        run.step("one", "f", item, 0.010);
    }
    run.apply(single("two", 2));
    let both = Place::Copies(vec![device("a", 0), device("b", 0)]);
    assert_eq!(run.pool.arrangement("two").unwrap().places, [both]);
    // Measured beside each other on `a`, the trial is judged, whatever `b` says.
    let t = until_judged(&mut run, 0.014, 0.014);
    assert_eq!(t.job, "two");
    assert!(
        close(t.slowed[0].rate_shared.unwrap(), 1.0 / 0.014),
        "{t:?}"
    );
}

/// `one` alone on `a/0` past its window, and `two` at its priority: placed beside it on trial, the
/// sum's 0.5 and 0.5 within [`ESTIMATE_BAND`] of `one`'s 1 alone. Both then step at once, each
/// step's seconds `seconds(k)`, until a record ends the trial; that trial.
fn equal_judged(seconds: impl Fn(u64) -> f64) -> (Run, Trial) {
    let mut run = alone(0.01, None);
    let r = run.apply(single("two", 1));
    assert!(placed(&run, "two"), "{r:?}");
    for k in 0..4 * SHARE_STEPS {
        let s = seconds(k);
        for record in run.together(k, s, s) {
            if let Some(t) = record.trials.first() {
                let t = t.clone();
                return (run, t);
            }
        }
    }
    panic!("no trial ended");
}

#[test]
fn a_share_of_equal_jobs_at_half_each_is_a_tie_and_stays() {
    // 20 ms a step, a millisecond over and under in turn: 0.5 and 0.5 against `one`'s 1, the
    // band of their means above it.
    let (run, t) = equal_judged(|k| if k % 2 == 0 { 0.021 } else { 0.019 });
    assert_eq!(t.job, "two");
    assert!(!t.went_back, "{t:?}");
    assert!(placed(&run, "two") && placed(&run, "one"));
}

#[test]
fn a_share_of_equal_jobs_at_four_tenths_each_goes_back() {
    // 25 ms a step, steady: 0.4 and 0.4 against 1, in a band of 0.
    let (run, t) = equal_judged(|_| 0.025);
    assert!(t.went_back, "{t:?}");
    assert!(close(t.slowed[0].rate_shared.unwrap(), 40.0), "{t:?}");
    assert!(!placed(&run, "two") && placed(&run, "one"));
}

#[test]
fn a_share_that_loses_past_the_error_of_its_mean_goes_back_though_within_its_spread() {
    // 23.5 ms a step, 7 ms over and under in turn: 0.85 against 1, in a spread of 0.30 a step,
    // which would hold 1; over the root of the steps' count, 0.05 or so, it does not.
    let (run, t) = equal_judged(|k| if k % 2 == 0 { 0.0305 } else { 0.0165 });
    let shared = t.slowed[0].rate_shared.unwrap();
    assert!((shared - 1.0 / 0.0235).abs() < 1.0, "{t:?}");
    assert!(t.went_back, "{t:?}");
    assert!(!placed(&run, "two"));
}

#[test]
fn a_share_that_pays_stays_with_one_stall_among_its_steps() {
    // 70 a second each, 1.4 against 1, but for one step of 282 ms, both jobs' at once, among the
    // steps they keep: their means read 22.7 ms, 0.88 against 1. The stall's spread, over the
    // root of the steps' count, puts 1 inside their band, and the share stays.
    let stall = TRIAL_STEPS + 10;
    let (run, t) = equal_judged(|k| if k == stall { 0.282 } else { 1.0 / 70.0 });
    let shared = t.slowed[0].rate_shared.unwrap();
    assert!(shared < 50.0, "{t:?}");
    assert!(!t.went_back, "{t:?}");
    assert!(placed(&run, "two"));
}

/// A job of one replicable part `f` of `u`, of priority `priority` and need `need`, on member
/// `on`'s devices alone.
fn on_member(name: &str, priority: u32, need: Option<f64>, on: &str) -> Change {
    let mut change = single(name, priority);
    if let Change::Submit { graph, .. } = &mut change {
        graph.job.need.rate_per_second = need;
        graph.parts[0] = pinned(graph.parts[0].clone(), mag_by::Pin::Member(on.into()));
    }
    change
}

#[test]
fn a_share_that_breaks_a_need_goes_back_though_a_job_elsewhere_is_under_its_own() {
    // `zero` on `b/0` and `one` on `a/0` each need 80 a second, are stated at 200, and run alone,
    // `one` measured at 100. `three` arrives beside `zero` and `two` beside `one`, at twice their
    // priority, each share keeping the need at the sum, 100 each: on trial. All four step at
    // once at 14 ms, 71 a second; `b`'s program is started again at the 21st, and `three`'s
    // runner begins again, so that its trial is not yet judged when `zero` is measured beside it,
    // under its need. `two`'s trial is judged then: `one`, under its own, sends it back, though
    // the two together score 1.07 against its 0.5 alone, and though `zero`, earlier among the
    // jobs, is under its need too.
    let mut run = Run {
        pool: Pool::new(
            vec![member("a", Owner), member("b", Owner)],
            vec![
                offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.005)]),
                offer(device("b", 0), Backend::Cuda, 16, &[("u", 0.005)]),
            ],
        ),
        t: 0.0,
    };
    let step = |run: &mut Run, job: &str, item: u64, on: &str, seconds: f64| {
        run.t += seconds;
        run.apply(Change::Step {
            job: job.into(),
            part: "f".into(),
            item,
            device: device(on, 0),
            arrangement: run.pool.arranged(job).unwrap_or(0),
            seconds,
            settled: true,
            copy: 0,
            sent: 0,
            version: 0,
            seed: None,
            took: vec![],
        })
        .trials
    };
    run.apply(on_member("zero", 1, Some(80.0), "b"));
    run.apply(on_member("one", 1, Some(80.0), "a"));
    for item in 0..TRIAL_STEPS + 4 {
        step(&mut run, "zero", item, "b", 0.005);
        step(&mut run, "one", item, "a", 0.010);
    }
    run.apply(on_member("two", 2, None, "a"));
    run.apply(on_member("three", 2, None, "b"));
    assert!(placed(&run, "two") && placed(&run, "three"));
    let mut ended = Vec::new();
    for k in 0..4 * SHARE_STEPS {
        if k == 20 {
            let three = run.pool.arranged("three").unwrap();
            run.apply(Change::Differs {
                member: "b".into(),
                placed: vec![mag_by::Runs {
                    job: "three".into(),
                    submission: three,
                    arrangement: three,
                    parts: vec!["f".into()],
                }],
                said: vec![],
            });
        }
        let began = run.t;
        for (job, on) in [("zero", "b"), ("three", "b"), ("one", "a"), ("two", "a")] {
            run.t = began;
            ended.extend(step(&mut run, job, 100 + k, on, 0.014));
        }
        if !ended.is_empty() {
            break;
        }
    }
    let [t] = &ended[..] else { panic!("{ended:?}") };
    assert_eq!(t.job, "two");
    // `zero` measured beside `three` (its first step was before `three`'s), `three` not yet.
    let beside = |job: &str| {
        let shared = run.pool.shared(job, "f", &device("b", 0), &[]);
        (shared.iter().find(|s| !s.sharing.is_empty())).map_or(0, |s| s.count)
    };
    assert_eq!((beside("zero"), beside("three")), (39, 24));
    assert!(t.went_back, "{t:?}");
    assert!(!placed(&run, "two") && placed(&run, "zero") && placed(&run, "three"));
}

#[test]
fn a_job_placed_again_beside_one_whose_figure_is_summed_is_on_trial() {
    // `one` on `a/0`; `two`, in copies on `a/0` and `b/0`, on trial beside it. They step in turn,
    // 40 steps each; at the first and the 21st `a`'s program is started again and `one`'s runner
    // begins again, its window again before its steps count: `two` is measured beside `one`, its
    // window and `SHARE_STEPS` past it, and `one`, 24 past its windows, is still rated at the
    // sum. `b/0` leaves: `two` is placed again on `a/0` alone, its own figure measured and
    // `one`'s summed, and is on trial again, judged once `one` is measured beside it.
    let mut run = Run {
        pool: Pool::new(
            vec![member("a", Owner), member("b", Owner)],
            vec![
                offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.01)]),
                offer(device("b", 0), Backend::Cuda, 16, &[("u", 0.01)]),
            ],
        ),
        t: 0.0,
    };
    run.apply(on_member("one", 1, None, "a"));
    for item in 0..TRIAL_STEPS + 4 {
        run.step("one", "f", item, 0.010);
    }
    run.apply(single("two", 2));
    let both = Place::Copies(vec![device("a", 0), device("b", 0)]);
    assert_eq!(run.pool.arrangement("two").unwrap().places, [both]);
    for k in 0..40 {
        if k == 0 || k == 20 {
            let one = run.pool.arranged("one").unwrap();
            run.apply(Change::Differs {
                member: "a".into(),
                placed: vec![mag_by::Runs {
                    job: "one".into(),
                    submission: one,
                    arrangement: one,
                    parts: vec!["f".into()],
                }],
                said: vec![],
            });
        }
        for r in run.together(k, 0.014, 0.014) {
            assert!(r.trials.is_empty(), "{r:?}");
        }
    }
    let beside = |job: &str| {
        let shared = run.shared(job, "f");
        (shared.iter().find(|s| !s.sharing.is_empty())).map_or(0, |s| s.count)
    };
    assert_eq!((beside("two"), beside("one")), (SHARE_STEPS, 24));
    let r = run.apply(Change::Leave {
        device: device("b", 0),
    });
    let chosen = &r.candidates[r.chosen.expect("`two` placed again")];
    let figure = |job: &str| (chosen.shares.iter().find(|s| s.job == job)).map(|s| s.figure);
    assert_eq!(figure("two"), Some(Figure::Measured), "{chosen:?}");
    assert_eq!(figure("one"), Some(Figure::Summed), "{chosen:?}");
    let t = until_judged(&mut run, 0.014, 0.014);
    assert_eq!(t.job, "two");
    assert!(
        close(t.slowed[0].rate_shared.unwrap(), 1.0 / 0.014),
        "{t:?}"
    );
    assert!(!t.went_back, "{t:?}");
}

#[test]
fn a_share_unmeasured_at_its_deadline_is_not_judged_on_the_sum_against_a_measured_rate() {
    // `a/0` states no cost for `u`: each job is estimated at a second a step. `one` runs alone
    // at 10 ms, measured; `two`, at its priority, is placed beside it, the estimate's sum within
    // its band. Nothing steps beside the other by the trial's deadline: the trial is not judged,
    // though the sum, 0.5 a second each, is far under `one`'s 100 measured alone; and its sets
    // are not taken as judged.
    let mut run = Run {
        pool: Pool::new(
            vec![member("a", Owner)],
            vec![offer(device("a", 0), Backend::Cuda, 16, &[])],
        ),
        t: 0.0,
    };
    run.apply(single("one", 1));
    for item in 0..TRIAL_STEPS + 4 {
        run.step("one", "f", item, 0.010);
    }
    run.apply(single("two", 1));
    assert!(placed(&run, "two"));
    run.t += 1000.0;
    let r = run.apply(Change::Tick);
    let t = r.trials.first().expect("the trial ended");
    assert_eq!(t.job, "two");
    assert!(!t.went_back, "{t:?}");
    assert_eq!(t.slowed[0].rate_shared, None, "{t:?}");
    assert!(placed(&run, "two"));
}

#[test]
fn a_share_with_one_step_measured_at_its_deadline_is_not_judged_on_it() {
    // `pair`: both step their windows, then one step each past them, slow, at 50 ms: on that
    // step alone the share would lose (0.6 against `one`'s 1 alone). Past the deadline, one
    // step has no spread to weigh it by, and the trial is not judged.
    let mut run = pair();
    for k in 0..TRIAL_STEPS {
        run.together(k, 0.02, 0.02);
    }
    run.together(TRIAL_STEPS, 0.05, 0.05);
    run.t += 10.0;
    let r = run.apply(Change::Tick);
    let t = r.trials.first().expect("the trial ended");
    assert!(!t.went_back, "{t:?}");
    assert_eq!(t.slowed[0].rate_shared, None, "{t:?}");
    assert!(placed(&run, "two"));
}

#[test]
fn a_share_is_tried_by_the_band_of_its_summed_terms_not_by_the_whole_score_s() {
    // `a/0` holds `high`, priority 10, at 1000 a second; `b/0` holds `other`, priority 10, as
    // fast. `slow`, priority 1, of a unit of 99 ms, may go only on `a/0`: beside `high`, at the
    // sum, each runs 10 a second, `high` scoring 0.1 for its 10 and `slow` 0.99. Widened by the
    // estimate's band, those terms are 2.18, and 12.18 in all, under the 20 the pool scores as
    // it is: `slow` waits. The whole score widened, 22.18, would have tried it.
    let mut run = Run {
        pool: Pool::new(
            vec![member("a", Owner), member("b", Owner)],
            vec![
                offer(
                    device("a", 0),
                    Backend::Cuda,
                    16,
                    &[("u", 0.001), ("v", 0.099)],
                ),
                offer(device("b", 0), Backend::Cuda, 16, &[("u", 0.001)]),
            ],
        ),
        t: 0.0,
    };
    run.apply(on_member("high", 10, None, "a"));
    run.apply(on_member("other", 10, None, "b"));
    let mut slow = on_member("slow", 1, None, "a");
    if let Change::Submit { graph, .. } = &mut slow {
        graph.parts[0].unit = unit("v");
    }
    let r = run.apply(slow);
    assert!(!placed(&run, "slow"), "{r:?}");
}

#[test]
fn a_share_s_trial_lasts_for_its_steps_on_each_device_however_many_copies_its_jobs_have() {
    // Three cards, and `one` and `two` in copies on all three: at the sum each card runs a step
    // of each every 20 ms, 50 a second, and each job 150 over its copies. The trial waits for
    // its window and `SHARE_STEPS` past it on each card, 41 steps of 20 ms; priced by the jobs'
    // 150 a second it would have ended at a third of that, short of them.
    let cards = ["a", "b", "c"];
    let mut run = Run {
        pool: Pool::new(
            cards.iter().map(|m| member(m, Owner)).collect(),
            (cards.iter())
                .map(|m| offer(device(m, 0), Backend::Cuda, 16, &[("u", 0.01)]))
                .collect(),
        ),
        t: 0.0,
    };
    let step = |run: &mut Run, job: &str, item: u64, on: &str, seconds: f64| {
        run.apply(Change::Step {
            job: job.into(),
            part: "f".into(),
            item,
            device: device(on, 0),
            arrangement: run.pool.arranged(job).unwrap_or(0),
            seconds,
            settled: true,
            copy: 0,
            sent: 0,
            version: 0,
            seed: None,
            took: vec![],
        })
        .trials
    };
    run.apply(single("one", 1));
    for k in 0..TRIAL_STEPS + 4 {
        run.t += 0.01;
        for card in cards {
            step(&mut run, "one", 1000 * k + 1, card, 0.01);
        }
    }
    run.apply(single("two", 2));
    let all = Place::Copies(cards.iter().map(|m| device(m, 0)).collect());
    assert_eq!(run.pool.arrangement("two").unwrap().places, [all]);
    let mut ended = Vec::new();
    for k in 0..4 * SHARE_STEPS {
        run.t += 0.02;
        for card in cards {
            for job in ["one", "two"] {
                ended.extend(step(&mut run, job, 100_000 + 1000 * k, card, 0.02));
            }
        }
        if !ended.is_empty() {
            break;
        }
    }
    let [t] = &ended[..] else { panic!("{ended:?}") };
    // Judged once measured on every card: each job's steps beside the other there.
    let beside = run.pool.shared("two", "f", &device("c", 0), &[]);
    let count = (beside.iter().find(|s| !s.sharing.is_empty())).map_or(0, |s| s.count);
    assert!(count >= SHARE_STEPS, "{count} {t:?}");
}

/// `job`'s part `part` ran item `item` on `on/0`, settled, in `seconds`: the trials it ended.
fn step_on(run: &mut Run, job: &str, part: &str, item: u64, on: &str, seconds: f64) -> Vec<Trial> {
    run.apply(Change::Step {
        job: job.into(),
        part: part.into(),
        item,
        device: device(on, 0),
        arrangement: run.pool.arranged(job).unwrap_or(0),
        seconds,
        settled: true,
        copy: 0,
        sent: 0,
        version: 0,
        seed: None,
        took: vec![],
    })
    .trials
}

/// `j` has `p` on `a/0` and `q` on `b/0`. Placed beside `two` on `b/0` at the sum, it was
/// measured there, losing, and went back; `one` then took `a/0`. Aged, `j` is placed again:
/// `p` beside `one` at the sum, `q` beside `two` at what was measured: on trial.
fn measured_beside_and_placed_again() -> Run {
    let mut run = Run {
        pool: Pool::new(
            vec![member("a", Owner), member("b", Owner)],
            vec![
                offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.01)]),
                offer(device("b", 0), Backend::Cuda, 16, &[("u", 0.01)]),
            ],
        ),
        t: 0.0,
    };
    run.apply(on_member("two", 1, None, "b"));
    for item in 0..TRIAL_STEPS + 4 {
        run.t += 0.01;
        step_on(&mut run, "two", "f", item, "b", 0.01);
    }
    let j = job(
        "j",
        1,
        vec![input("x", Owner)],
        vec![
            pinned(
                part("p", "u", Mark::Atomic, 1),
                mag_by::Pin::Member("a".into()),
            ),
            pinned(
                part("q", "u", Mark::Atomic, 1),
                mag_by::Pin::Member("b".into()),
            ),
        ],
        vec![edge("x", Some("p")), edge("p", Some("q")), edge("q", None)],
    );
    run.apply(submit_items(j, 1000));
    assert!(placed(&run, "j"));
    // On `b/0` at 30 ms each: 0.33 and 0.33 against `two`'s 1 alone.
    let mut ended = Vec::new();
    for k in 0..4 * SHARE_STEPS {
        run.t += 0.03;
        ended.extend(step_on(&mut run, "j", "p", k, "a", 0.01));
        ended.extend(step_on(&mut run, "j", "q", k, "b", 0.03));
        ended.extend(step_on(&mut run, "two", "f", 100 + k, "b", 0.03));
        if !ended.is_empty() {
            break;
        }
    }
    assert!(ended.len() == 1 && ended[0].went_back, "{ended:?}");
    run.apply(on_member("one", 1, None, "a"));
    assert!(placed(&run, "one") && !placed(&run, "j"));
    for item in 0..TRIAL_STEPS + 4 {
        run.t += 0.01;
        step_on(&mut run, "one", "f", item, "a", 0.01);
    }
    // Aged by a minute, `j` is placed again, on trial.
    run.t += AGING_SECONDS;
    let r = run.apply(Change::Tick);
    assert!(placed(&run, "j"), "{r:?}");
    run
}

#[test]
fn a_share_s_trial_weighs_the_jobs_beside_it_where_their_figures_are_measured_too() {
    // The trial weighs `two`, slowed on `b/0`, as well as `one`.
    let mut run = measured_beside_and_placed_again();
    let mut ended = Vec::new();
    for k in 0..4 * SHARE_STEPS {
        run.t += 0.03;
        ended.extend(step_on(&mut run, "j", "p", 1000 + k, "a", 0.02));
        ended.extend(step_on(&mut run, "one", "f", 1000 + k, "a", 0.02));
        ended.extend(step_on(&mut run, "j", "q", 1000 + k, "b", 0.03));
        ended.extend(step_on(&mut run, "two", "f", 1000 + k, "b", 0.03));
        if !ended.is_empty() {
            break;
        }
    }
    let [t] = &ended[..] else { panic!("{ended:?}") };
    let slowed: Vec<&str> = t.slowed.iter().map(|s| s.job.as_str()).collect();
    assert_eq!(slowed, ["one", "two"], "{t:?}");
}

#[test]
fn a_job_on_a_share_s_trial_may_be_stopped_and_its_trial_ends_with_it() {
    // `two`, with no end, is placed beside `one` on trial. `big`, of four times its priority,
    // fits only where `two` is: `two` is stopped for it, as any running job with no end, and its
    // trial ends there, unjudged and unrecorded: past its deadline nothing more of it is told.
    let mut run = alone(0.01, None);
    let two = job(
        "two",
        1,
        vec![input("x", Owner)],
        vec![part("f", "u", Mark::Replicable, 1)],
        vec![edge("x", Some("f")), edge("f", None)],
    );
    run.apply(Change::Submit {
        service: false,
        graph: two,
        stamp: Stamp::default(),
        items: vec![],
    });
    assert!(placed(&run, "two"));
    let big = job(
        "big",
        4,
        vec![input("x", Owner)],
        vec![part("f", "u", Mark::Atomic, 15)],
        vec![edge("x", Some("f")), edge("f", None)],
    );
    let r = run.apply(submit_items(big, 1000));
    let chosen = &r.candidates[r.chosen.expect("`big` placed")];
    assert!(chosen.moves.contains(&mag_by::Move::Stop), "{chosen:?}");
    assert!(placed(&run, "big") && !placed(&run, "two"));
    // `big`, placed beside `one` by a candidate that stops a running job, is not on trial: no
    // trial ends there.
    run.t += 1000.0;
    let r = run.apply(Change::Tick);
    assert!(r.trials.is_empty(), "{r:?}");
}

#[test]
fn a_share_is_tried_by_the_band_of_the_terms_on_its_own_devices_not_of_others_summed() {
    // As above, but on `b/0` `r1` and `r2`, priority 10 each, share at the sum, `r2` on trial:
    // 5 each. Beside `high`, `slow`'s terms, 1.09, widened by the band are 2.18: 12.18 in all,
    // under the 20 the pool scores as it is. Widening `r1` and `r2` too, 22.18, would try it.
    let mut run = Run {
        pool: Pool::new(
            vec![member("a", Owner), member("b", Owner)],
            vec![
                offer(
                    device("a", 0),
                    Backend::Cuda,
                    16,
                    &[("u", 0.001), ("v", 0.099)],
                ),
                offer(device("b", 0), Backend::Cuda, 16, &[("u", 0.001)]),
            ],
        ),
        t: 0.0,
    };
    run.apply(on_member("r1", 10, None, "b"));
    run.apply(on_member("r2", 10, None, "b"));
    assert!(placed(&run, "r2"));
    run.apply(on_member("high", 10, None, "a"));
    let mut slow = on_member("slow", 1, None, "a");
    if let Change::Submit { graph, .. } = &mut slow {
        graph.parts[0].unit = unit("v");
    }
    let r = run.apply(slow);
    let shares = |c: usize| -> Vec<(&str, Figure)> {
        (r.candidates[c].shares.iter())
            .map(|s| (s.job.as_str(), s.figure))
            .collect()
    };
    assert!(
        (0..r.candidates.len()).any(|c| shares(c).contains(&("r1", Figure::Summed))),
        "{r:#?}"
    );
    assert!(!placed(&run, "slow"), "{r:#?}");
}

#[test]
fn a_share_s_trial_weighs_the_spread_of_every_device_it_shares_measured_or_summed() {
    // As in the test above, `j` is placed again beside `one` on `a/0` at the sum and beside `two`
    // on `b/0` at what was measured. On `b/0` both step at 10 ms and 50 ms in turn; on `a/0`
    // `j` and `one` take 30.5 ms each. The spread on `b/0` is weighed as well as on `a/0`: at the
    // top of their bands the share holds, where on `a/0` alone it would lose.
    let mut run = measured_beside_and_placed_again();
    let mut ended = Vec::new();
    for k in 0..4 * SHARE_STEPS {
        run.t += 0.05;
        let on_b = if k % 2 == 0 { 0.01 } else { 0.05 };
        ended.extend(step_on(&mut run, "j", "p", 1000 + k, "a", 0.0305));
        ended.extend(step_on(&mut run, "one", "f", 1000 + k, "a", 0.0305));
        ended.extend(step_on(&mut run, "j", "q", 1000 + k, "b", on_b));
        ended.extend(step_on(&mut run, "two", "f", 1000 + k, "b", on_b));
        if !ended.is_empty() {
            break;
        }
    }
    let [t] = &ended[..] else { panic!("{ended:?}") };
    assert!(!t.went_back, "{t:?}");
    assert!(t.slowed.iter().all(|s| s.rate_shared.is_some()), "{t:?}");
}

#[test]
fn a_share_s_trial_lasts_as_long_as_the_slowest_part_of_a_job_there_takes() {
    // `two` is a chain: `q`, of a unit of 1 s on `b/0`, then `p` on `a/0` beside `one`, at 10 ms.
    // Its window and the share's steps past it take 41 of its items, 41 s: the trial does not
    // end 5 s on, as it would at `a/0`'s step of 20 ms.
    let mut run = Run {
        pool: Pool::new(
            vec![member("a", Owner), member("b", Owner)],
            vec![
                offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.01)]),
                offer(device("b", 0), Backend::Cuda, 16, &[("v", 1.0)]),
            ],
        ),
        t: 0.0,
    };
    run.apply(on_member("one", 2, None, "a"));
    for item in 0..TRIAL_STEPS + 4 {
        run.step("one", "f", item, 0.01);
    }
    let two = job(
        "two",
        2,
        vec![input("x", Owner)],
        vec![
            pinned(
                part("q", "v", Mark::Atomic, 1),
                mag_by::Pin::Member("b".into()),
            ),
            pinned(
                part("p", "u", Mark::Atomic, 1),
                mag_by::Pin::Member("a".into()),
            ),
        ],
        vec![edge("x", Some("q")), edge("q", Some("p")), edge("p", None)],
    );
    run.apply(submit_items(two, 1000));
    assert!(placed(&run, "two"));
    run.t += 5.0;
    let r = run.apply(Change::Tick);
    assert!(r.trials.is_empty(), "{r:#?}");
    run.t += 1000.0;
    let r = run.apply(Change::Tick);
    assert_eq!(r.trials.len(), 1, "{r:#?}");
}

#[test]
fn a_share_not_judged_leaves_its_jobs_priced_at_the_sum_together() {
    // As in `pair`, with a second card: `two` beside `one` on `a/0` steps once past its window
    // and is not judged at its deadline. Its one step is no figure: a job planned for `b/0` lists
    // the two on `a/0` at the sum.
    let mut run = Run {
        pool: Pool::new(
            vec![member("a", Owner), member("b", Owner)],
            vec![
                offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.01)]),
                offer(device("b", 0), Backend::Cuda, 16, &[("u", 0.01)]),
            ],
        ),
        t: 0.0,
    };
    run.apply(on_member("one", 1, None, "a"));
    for item in 0..TRIAL_STEPS + 4 {
        run.step("one", "f", item, 0.010);
    }
    run.apply(on_member("two", 2, None, "a"));
    for k in 0..TRIAL_STEPS {
        run.together(k, 0.02, 0.02);
    }
    run.together(TRIAL_STEPS, 0.05, 0.05);
    run.t += 10.0;
    let r = run.apply(Change::Tick);
    assert_eq!(r.trials.len(), 1, "{r:#?}");
    assert_eq!(r.trials[0].slowed[0].rate_shared, None);
    let Change::Submit { graph, stamp, .. } = on_member("far", 1, None, "b") else {
        unreachable!()
    };
    let plan = run.pool.plan(&graph, &stamp, run.t).unwrap();
    let on_a: Vec<(&str, Figure)> = (plan.candidates.iter())
        .flat_map(|c| &c.shares)
        .filter(|s| s.device == device("a", 0))
        .map(|s| (s.job.as_str(), s.figure))
        .collect();
    assert!(!on_a.is_empty(), "{plan:#?}");
    assert!(on_a.iter().all(|(_, f)| *f == Figure::Summed), "{on_a:?}");
}

#[test]
fn a_share_s_trial_rates_a_job_it_slowed_by_its_runners_trace_where_it_runs_alone() {
    // `one` is a chain: `p` on `a/0`, then `q` on `b/0`, whose unit `b/0` states no cost for, so
    // it is estimated, and is traced at 10 ms. `two` is placed beside `p` on `a/0`, and both step
    // at 14 ms. At the trial's end `one` is rated by its trace on `b/0`, as its rate alone was:
    // 1 / 14 ms, not the estimate's.
    let mut run = Run {
        pool: Pool::new(
            vec![member("a", Owner), member("b", Owner)],
            vec![
                offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.01)]),
                offer(device("b", 0), Backend::Cuda, 16, &[("u", 0.01)]),
            ],
        ),
        t: 0.0,
    };
    let one = job(
        "one",
        1,
        vec![input("x", Owner)],
        vec![
            pinned(
                part("p", "u", Mark::Atomic, 1),
                mag_by::Pin::Member("a".into()),
            ),
            pinned(
                part("q", "w", Mark::Atomic, 1),
                mag_by::Pin::Member("b".into()),
            ),
        ],
        vec![edge("x", Some("p")), edge("p", Some("q")), edge("q", None)],
    );
    run.apply(submit_items(one, 1000));
    for item in 0..TRIAL_STEPS + 4 {
        run.t += 0.01;
        step_on(&mut run, "one", "p", item, "a", 0.01);
        step_on(&mut run, "one", "q", item, "b", 0.01);
    }
    run.apply(on_member("two", 2, None, "a"));
    assert!(placed(&run, "two"));
    let mut ended = Vec::new();
    for k in 0..4 * SHARE_STEPS {
        run.t += 0.014;
        ended.extend(step_on(&mut run, "one", "p", 100 + k, "a", 0.014));
        ended.extend(step_on(&mut run, "two", "f", k, "a", 0.014));
        ended.extend(step_on(&mut run, "one", "q", 100 + k, "b", 0.01));
        if !ended.is_empty() {
            break;
        }
    }
    let [t] = &ended[..] else { panic!("{ended:?}") };
    let rate = t.slowed[0].rate_shared.expect("judged");
    assert!(close(rate, 1.0 / 0.014), "{t:?}");
}

#[test]
fn a_share_s_trial_lasts_as_long_as_any_job_placed_with_it_there_takes() {
    // `one` runs on `a/0`, `blocker` fills it. `w1` and `w2` wait for it, each pinned there:
    // `w2` a chain whose `q`, of 2 s an item, is on `b/0`. `blocker` ends, and both are placed
    // beside `one`. `w1`'s trial waits for `w2`'s steps there too, 2 s each: it does not end
    // 5 s on, as it would at `a/0`'s step of 30 ms.
    let mut run = Run {
        pool: Pool::new(
            vec![member("a", Owner), member("b", Owner)],
            vec![
                offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.01)]),
                offer(device("b", 0), Backend::Cuda, 16, &[("v", 2.0)]),
            ],
        ),
        t: 0.0,
    };
    run.apply(on_member("one", 1, None, "a"));
    for item in 0..TRIAL_STEPS + 4 {
        run.step("one", "f", item, 0.01);
    }
    let mut blocker = on_member("blocker", 1, None, "a");
    if let Change::Submit { graph, .. } = &mut blocker {
        graph.parts[0].mark = Mark::Atomic;
        graph.parts[0].memory_bytes = 15 << 30;
    }
    run.apply(blocker);
    assert!(placed(&run, "blocker"));
    run.apply(on_member("w1", 4, None, "a"));
    let w2 = job(
        "w2",
        4,
        vec![input("x", Owner)],
        vec![
            pinned(
                part("q", "v", Mark::Atomic, 1),
                mag_by::Pin::Member("b".into()),
            ),
            pinned(
                part("p", "u", Mark::Atomic, 1),
                mag_by::Pin::Member("a".into()),
            ),
        ],
        vec![edge("x", Some("q")), edge("q", Some("p")), edge("p", None)],
    );
    run.apply(submit_items(w2, 1000));
    assert!(!placed(&run, "w1") && !placed(&run, "w2"));
    run.apply(Change::End {
        job: "blocker".into(),
    });
    assert!(placed(&run, "w1") && placed(&run, "w2"));
    run.t += 5.0;
    let r = run.apply(Change::Tick);
    assert!(r.trials.is_empty(), "{r:#?}");
}

#[test]
fn a_job_placed_by_a_candidate_that_squeezes_another_is_placed_at_the_sum_untried() {
    // `other` runs on `m1/0`, `third`, with no end, in copies on both cards. `w`, of four times
    // their priority, fits on `m1/0` only if `third`'s copy there goes: the candidate squeezes it
    // and places `w` beside `other`, whose rate alone was measured with `third` beside it. No
    // trial is made, nor ends.
    let mut run = Run {
        pool: Pool::new(
            vec![member("m1", Owner), member("m2", Owner)],
            vec![
                offer(
                    device("m1", 0),
                    Backend::Cuda,
                    16,
                    &[("u", 0.01), ("s", 0.09)],
                ),
                offer(device("m2", 0), Backend::Cuda, 16, &[("s", 0.09)]),
            ],
        ),
        t: 0.0,
    };
    let mut other = on_member("other", 1, None, "m1");
    if let Change::Submit { graph, .. } = &mut other {
        graph.parts[0].mark = Mark::Atomic;
    }
    run.apply(other);
    let third = job(
        "third",
        1,
        vec![input("x", Owner)],
        vec![part("r", "s", Mark::Replicable, 10)],
        vec![edge("x", Some("r")), edge("r", None)],
    );
    run.apply(Change::Submit {
        service: false,
        graph: third,
        stamp: Stamp::default(),
        items: vec![],
    });
    assert_eq!(
        run.pool.arrangement("third").unwrap().places,
        [Place::Copies(vec![device("m1", 0), device("m2", 0)])]
    );
    let mut w = on_member("w", 4, None, "m1");
    if let Change::Submit { graph, .. } = &mut w {
        graph.parts[0].mark = Mark::Atomic;
        graph.parts[0].memory_bytes = 10 << 30;
    }
    let r = run.apply(w);
    assert!(placed(&run, "w"), "{r:#?}");
    assert_eq!(
        run.pool.arrangement("third").unwrap().places,
        [Place::Copies(vec![device("m2", 0)])]
    );
    run.t += 10_000.0;
    let r = run.apply(Change::Tick);
    assert!(r.trials.is_empty(), "{r:#?}");
}
