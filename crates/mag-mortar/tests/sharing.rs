//! M-6.3: a part's steps past its runner's settled window are kept by the parts of other jobs that
//! stepped on its device between each and the one before: stepping, not merely placed.

mod common;

use common::*;
use mag_by::{Backend, Change, Figure, Mark, Place, Record, Share, Slowed, Trial};
use mag_mortar::{AGING_SECONDS, Pool, Shared, Sharing, TRIAL_STEPS};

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

    /// `job`'s part `part` ran item `item` on `a/0`, settled, in `seconds`: the record.
    fn step(&mut self, job: &str, part: &str, item: u64, seconds: f64) -> Record {
        self.apply(Change::Step {
            job: job.into(),
            part: part.into(),
            item,
            device: device("a", 0),
            arrangement: 0,
            seconds,
            settled: true,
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

/// `pair`'s jobs stepping beside each other, `two` through its settled window and on, `one` past
/// its: `one` in `seconds_one` a step, `two` in `seconds_two`, until a record ends a trial; that
/// trial.
fn until_judged(run: &mut Run, seconds_one: f64, seconds_two: f64) -> Trial {
    for k in 0..4 * TRIAL_STEPS {
        for record in [
            run.step("two", "f", k, seconds_two),
            run.step("one", "f", 100 + k, seconds_one),
        ] {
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
    for k in 0..4 * TRIAL_STEPS {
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
fn a_share_placed_by_aging_is_judged_at_the_priority_it_was_placed_at() {
    let mut run = alone(0.01, None);
    // `two` at `one`'s priority ties with waiting at the sum, and waits; 30 s later its aged
    // priority of 1.5 places it beside `one`, on trial.
    run.apply(single("two", 1));
    assert!(!placed(&run, "two"));
    run.t += 30.0;
    run.apply(tick("t"));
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
fn a_share_s_trial_waits_for_the_jobs_it_slows_to_be_measured_beside_it_too() {
    let mut run = pair();
    // `two` steps twice for each of `one`'s, so only every other step of `two` has `one` beside
    // it. Past its window and 8 steps more at `one`'s 8th, it is measured beside `one` only at
    // `one`'s 12th, its 8th step beside it past the window: the trial waits for that, and is
    // judged, where it would have ended at the 8th, `one`'s figure measured and `two`'s not.
    let mut ended = None;
    for k in 0..4 * TRIAL_STEPS {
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
        TRIAL_STEPS + TRIAL_STEPS / 2,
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
    for k in 0..2 * TRIAL_STEPS {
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
        is(&shares[0], "one", Figure::Summed, 0.02, 0.05),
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
    let mut one = single("one", 1);
    if let Change::Submit { graph, .. } = &mut one {
        graph.parts[0].mark = Mark::Atomic;
    }
    run.apply(one);
    let mut two = single("two", 2);
    if let Change::Submit { graph, .. } = &mut two {
        graph.parts[0] = pinned(graph.parts[0].clone(), mag_by::Pin::Member("a".into()));
    }
    run.apply(two);
    for k in 0..2 * TRIAL_STEPS {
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
    for k in 0..4 * TRIAL_STEPS {
        let r = run.apply(Change::Step {
            job: "one".into(),
            part: "f".into(),
            item: 900 + k,
            device: device("b", 0),
            arrangement: 0,
            seconds: 0.007,
            settled: true,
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
