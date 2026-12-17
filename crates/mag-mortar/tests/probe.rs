//! J6's probe: a move whose gain and stop overlap in their bands is made on trial, when two
//! stops are no more than its trial may take; the trial ends with the eighth step of each part
//! moved on its new device, with the job's own step or result past its seconds once each part
//! moved has told one there, or with any change past twice its seconds, and the job goes back
//! where going back, weighed as any J6 move from the rates measured, pays its own stop.

mod common;

use common::*;
use mag_by::{Backend, Blob, Change, Cost, Graph, Mark, Moved, Place, Record, Removal, Trial};
use mag_mortar::{ESTIMATE_BAND, FETCH_BYTES_PER_SECOND, Pool, TRIAL_SHARE, TRIAL_STEPS};

/// A pool told its changes a millisecond apart, unless a test moves its time on.
struct Run {
    pool: Pool,
    t: f64,
}

impl Run {
    /// A pool of the members `a`, `b` and `c`, with `a/0` alone in it, 0.1 s a step of `u`, and
    /// `map` running on it: `items` items, its weights `fetch` seconds to fetch, the first ten
    /// items stepped on `a` in `before` seconds each and their results in.
    fn new(items: u64, fetch: f64, before: f64) -> Run {
        Run::with(items, fetch, before, 10)
    }

    /// [`Run::new`], the first `stepped` items stepped and their results in.
    fn with(items: u64, fetch: f64, before: f64, stepped: u64) -> Run {
        let mut run = Run {
            pool: Pool::new(
                ["a", "b", "c"].iter().map(|m| member(m, Owner)).collect(),
                vec![offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.1)])],
            ),
            t: 0.0,
        };
        run.apply(Change::Submit {
            graph: map((fetch * FETCH_BYTES_PER_SECOND) as u64),
            stamp: Stamp::default(),
            items: vec![mag_by::InputItems {
                input: "x".into(),
                dtype: mag_by::Dtype::Bf16,
                shape: vec![1],
                items: (0..items).map(|i| format!("sha256:{i:04}")).collect(),
            }],
        });
        assert_eq!(run.places(), [on("a")]);
        run.steps("a", 0..stepped, before);
        run.results(0..stepped);
        run
    }

    fn apply(&mut self, change: Change) -> Record {
        self.t += 0.001;
        self.pool.apply(change, self.t).unwrap().clone()
    }

    /// `member` ran `f` on each of `items`, each step taking `seconds`, settled: the records.
    fn steps(&mut self, member: &str, items: std::ops::Range<u64>, seconds: f64) -> Vec<Record> {
        self.steps_said(member, items, seconds, true)
    }

    /// [`Run::steps`], each said `settled` or not.
    fn steps_said(
        &mut self,
        member: &str,
        items: std::ops::Range<u64>,
        seconds: f64,
        settled: bool,
    ) -> Vec<Record> {
        items
            .map(|item| {
                self.apply(Change::Step {
                    job: "map".into(),
                    part: "f".into(),
                    item,
                    device: mag_by::DeviceId {
                        member: member.into(),
                        index: 0,
                    },
                    arrangement: 0,
                    seconds,
                    settled,
                })
            })
            .collect()
    }

    fn results(&mut self, items: std::ops::Range<u64>) {
        for item in items {
            self.apply(Change::Result {
                job: "map".into(),
                part: "f".into(),
                item,
                member: "a".into(),
                hash: format!("sha256:r{item}"),
                dtype: mag_by::Dtype::Bf16,
                shape: vec![1],
            });
        }
    }

    /// `member`'s device 0 joins, stating `u` at `seconds` a step, an estimate if `estimate`.
    fn join(&mut self, member: &str, seconds: f64, estimate: bool) -> Record {
        let mut o = offer(device(member, 0), Backend::Cuda, 16, &[]);
        o.costs = vec![Cost {
            unit: unit("u"),
            seconds_per_step: seconds,
            band: if estimate { ESTIMATE_BAND } else { 0.05 },
            estimate,
        }];
        self.apply(Change::Join {
            member: None,
            offer: o,
        })
    }

    fn places(&self) -> Vec<Place> {
        self.pool.arrangement("map").unwrap().places.clone()
    }
}

fn on(member: &str) -> Place {
    Place::On(device(member, 0))
}

/// `map`: one atomic part `f` of the unit `u`, holding `weights` bytes of weights, from the input
/// `x` to the job's results.
fn map(weights: u64) -> Graph {
    let mut f = part("f", "u", Mark::Atomic, 1);
    f.weights = vec![Blob {
        hash: "sha256:weights".into(),
        bytes: weights,
        keep: Outside,
    }];
    job(
        "map",
        1,
        vec![input("x", Outside)],
        vec![f],
        vec![edge("x", Some("f")), edge("f", None)],
    )
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
}

/// The figures of the move of `map` in `record`'s chosen candidate.
fn chosen_move(record: &Record) -> &Moved {
    let c = &record.candidates[record.chosen.expect("a candidate chosen")];
    c.moved
        .iter()
        .find(|m| m.job == "map")
        .expect("the chosen candidate moves map")
}

/// The one trial `record` ended.
fn ended(record: &Record) -> &Trial {
    assert_eq!(record.trials.len(), 1, "{record:#?}");
    &record.trials[0]
}

/// 990 items left at 10 a second on `a`, against 20 a second on `b` if its estimate holds: 49.5 s
/// saved, with a band of 54.45 s (5% of 99 s and all of 49.5 s), against 1.05 s stopped (a 1 s
/// fetch and half a step in flight), its band as much: the bands overlap.
fn tried() -> Run {
    let mut run = Run::new(1000, 1.0, 0.1);
    let r = run.join("b", 0.05, true);
    let m = chosen_move(&r);
    assert!(m.overlaps(), "{m:?}");
    // 5% of 99 s, the time left at the rate measured on `a`.
    assert!(
        close(m.trial_seconds.unwrap(), TRIAL_SHARE * 990.0 / 10.0),
        "{m:?}"
    );
    assert_eq!(run.places(), [on("b")]);
    run
}

#[test]
fn a_move_whose_bands_overlap_is_tried_and_one_whose_bands_do_not_is_made_as_predicted() {
    tried();

    // `b` stated, not estimated: the bands do not overlap, the move is made, on no trial.
    let mut run = Run::new(1000, 1.0, 0.1);
    let r = run.join("b", 0.05, false);
    let m = chosen_move(&r);
    assert!(!m.overlaps() && m.trial_seconds.is_none(), "{m:?}");
    assert_eq!(run.places(), [on("b")]);
    // However slow its steps, no trial ends and it stays.
    for r in run.steps("b", 10..30, 1.0) {
        assert!(r.trials.is_empty(), "{r:#?}");
    }
    run.t += 100.0;
    assert!(run.steps("b", 30..31, 1.0)[0].trials.is_empty());
    assert_eq!(run.places(), [on("b")]);
}

#[test]
fn a_trial_measured_slower_goes_back_and_its_record_holds_the_figures() {
    let mut run = tried();
    let arranged = run.pool.arranged("map").unwrap();
    // Seven steps on `b`, twice as long as on `a`: the trial goes on.
    for r in run.steps("b", 10..17, 0.2) {
        assert!(r.trials.is_empty(), "{r:#?}");
    }
    assert_eq!(run.places(), [on("b")]);
    // The eighth ends it.
    let r = &run.steps("b", 17..18, 0.2)[0];
    let t = ended(r);
    assert_eq!(t.job, "map");
    assert!(close(t.rate_predicted, 20.0) && close(t.rate_predicted_band, ESTIMATE_BAND));
    assert!(
        close(t.rate_measured, 5.0) && close(t.rate_before, 10.0),
        "{t:?}"
    );
    // Each unit on each device that ran it: `u` on `a`, as stated; on `b`, four times its
    // estimate.
    assert_eq!(t.costs.len(), 2, "{t:?}");
    let on_a = &t.costs[0];
    assert_eq!(on_a.device, device("a", 0));
    assert!(close(on_a.predicted_seconds, 0.1) && close(on_a.mean_seconds, 0.1));
    assert_eq!(on_a.count, 10);
    let on_b = &t.costs[1];
    assert_eq!(on_b.device, device("b", 0));
    assert!(close(on_b.predicted_seconds, 0.05) && close(on_b.predicted_band, ESTIMATE_BAND));
    assert!(close(on_b.mean_seconds, 0.2) && on_b.count == 8);
    assert!(close(on_b.difference(), 3.0));
    // Going back: 990 items at 5 a second, 198 s, against 99 s at 10; its stop the eight steps
    // run on `b` and half a step there in flight, `a` holding the weights.
    let back = t.back.as_ref().unwrap();
    assert!(
        close(back.rate_now, 5.0) && close(back.rate, 10.0),
        "{back:?}"
    );
    assert!(close(back.fetch_seconds, 0.0), "{back:?}");
    assert!(close(back.rerun_seconds, 1.6) && close(back.in_flight_seconds, 0.1));
    assert!(
        close(back.stop_seconds, 1.7) && close(back.gain_seconds, 99.0),
        "{back:?}"
    );
    assert!(back.trial_seconds.is_none());
    assert!(t.went_back);
    assert_eq!(run.places(), [on("a")]);
    assert!(run.pool.arranged("map").unwrap() > arranged);
    // Ended once: the next step ends nothing.
    assert!(run.steps("a", 18..19, 0.1)[0].trials.is_empty());
}

#[test]
fn a_trial_measured_faster_stands() {
    let mut run = tried();
    let r = run.steps("b", 10..18, 0.04).pop().unwrap();
    let t = ended(&r);
    assert!(close(t.rate_measured, 25.0), "{t:?}");
    let back = t.back.as_ref().unwrap();
    assert!(back.gain_seconds < 0.0, "{back:?}");
    assert!(!t.went_back);
    assert_eq!(run.places(), [on("b")]);
}

#[test]
fn going_back_is_charged_its_own_stop_and_not_the_first_again() {
    // 1.5 ms a step slower on `b`: 1.485 s saved going back, against its own stop of 0.86 s (eight
    // steps of 0.1015 s and half of one); with the first stop of 1.05 s too it would not go.
    let mut run = tried();
    let r = run.steps("b", 10..18, 0.1015).pop().unwrap();
    let back = ended(&r).back.clone().unwrap();
    assert!(
        close(back.stop_seconds, 8.0 * 0.1015 + 0.1015 / 2.0),
        "{back:?}"
    );
    assert!(close(back.gain_seconds, 990.0 * 0.0015), "{back:?}");
    assert!(ended(&r).went_back);
    assert_eq!(run.places(), [on("a")]);

    // 0.5 ms slower: 0.495 s saved, less than its own stop of 0.85 s: it stands.
    let mut run = tried();
    let r = run.steps("b", 10..18, 0.1005).pop().unwrap();
    assert!(!ended(&r).went_back, "{r:#?}");
    assert_eq!(run.places(), [on("b")]);
}

#[test]
fn a_trial_ends_with_its_own_step_past_its_seconds_or_any_change_past_twice_them() {
    // 4.95 s from the join at 0.022 s: steps on `b` of 1 s, a member's report just before the
    // seconds and one just after, which is not the job's and ends nothing; the job's next step on
    // `b` ends it.
    let report = || Change::Report {
        member: member("c", Owner),
    };
    let mut run = tried();
    let r = run.steps("b", 10..12, 1.0);
    assert!(r.iter().all(|r| r.trials.is_empty()));
    run.t += 4.9;
    assert!(run.apply(report()).trials.is_empty());
    run.t += 0.1;
    assert!(run.apply(report()).trials.is_empty());
    let r = run.steps("b", 12..13, 1.0).pop().unwrap();
    // Three steps of 1 s measured: 1 a second, against 10 on `a`.
    let t = ended(&r);
    assert!(close(t.rate_measured, 1.0), "{t:?}");
    assert!(t.went_back);
    assert_eq!(run.places(), [on("a")]);

    // A device that tells no step: a report past the seconds ends nothing, and one past twice
    // them, 9.9 s, ends the trial, the device taken at the trial's seconds so far a step at least.
    let mut run = tried();
    run.t += 6.0;
    assert!(run.apply(report()).trials.is_empty());
    run.t += 4.0;
    let r = run.apply(report());
    let t = ended(&r);
    assert!(t.rate_measured < 1.0 / 10.0, "{t:?}");
    assert!(t.went_back);
}

#[test]
fn a_tick_past_twice_a_trial_s_seconds_ends_it_as_any_change_does() {
    // As the report above: a device that tells no step, a tick past the trial's seconds ends
    // nothing, and one past twice them, 9.9 s, ends it, in a pool where nothing else happens.
    let mut run = tried();
    run.t += 6.0;
    assert!(run.apply(Change::Tick).trials.is_empty());
    run.t += 4.0;
    let r = run.apply(Change::Tick);
    let t = ended(&r);
    assert!(t.rate_measured < 1.0 / 10.0, "{t:?}");
    assert!(t.went_back);
    assert_eq!(run.places(), [on("a")]);
}

#[test]
fn another_job_s_submission_between_the_seconds_and_the_deadline_ends_no_trial() {
    let mut run = tried();
    run.t += 6.0;
    let r = run.apply(Change::Submit {
        graph: job(
            "other",
            1,
            vec![input("y", Outside)],
            vec![part("g", "u", Mark::Atomic, 1)],
            vec![edge("y", Some("g")), edge("g", None)],
        ),
        stamp: Stamp::default(),
        items: vec![mag_by::InputItems {
            input: "y".into(),
            dtype: mag_by::Dtype::Bf16,
            shape: vec![1],
            items: vec!["sha256:y0".into()],
        }],
    });
    assert!(r.trials.is_empty(), "{r:#?}");
    assert_eq!(run.places(), [on("b")]);
    // The job's step on `b` then ends it: 0.05 s measured, 20 a second against 10, and it stays.
    let r = run.steps("b", 10..11, 0.05).pop().unwrap();
    let t = ended(&r);
    assert!(close(t.rate_measured, 20.0), "{t:?}");
    assert!(!t.went_back);
}

#[test]
fn the_job_s_own_change_past_its_seconds_ends_nothing_until_the_part_moved_has_told_a_step() {
    // Past the seconds, a step said from `a`, the device the part left, and a result: the job's
    // own, with no step on `b` yet. Each ends nothing; the step on `b` ends the trial.
    let mut run = tried();
    run.t += 6.0;
    let r = run.steps("a", 10..11, 0.1).pop().unwrap();
    assert!(r.trials.is_empty(), "{r:#?}");
    run.results(10..11);
    assert!(run.pool.arrangement("map").is_some());
    let r = run.steps("b", 11..12, 0.05).pop().unwrap();
    let t = ended(&r);
    assert!(close(t.rate_measured, 20.0), "{t:?}");
    assert!(!t.went_back);
}

#[test]
fn staying_is_measured_from_the_steps_already_run_once_there_are_eight() {
    // Seven steps of 0.2 s on `a` since its runners began: its stated 0.1 s stands, and the trial
    // is 5% of the 99.3 s its 993 items take at 10 a second.
    let mut run = Run::with(1000, 1.0, 0.2, TRIAL_STEPS - 1);
    let r = run.join("b", 0.05, true);
    let m = chosen_move(&r);
    assert!(close(m.trial_seconds.unwrap(), TRIAL_SHARE * 99.3), "{m:?}");

    let mut run = Run::new(1000, 1.0, 0.2);
    let r = run.join("b", 0.05, true);
    // Ten steps of 0.2 s on `a`: 5 a second measured, 198 s left, a trial of 9.9 s.
    let m = chosen_move(&r);
    assert!(
        close(m.trial_seconds.unwrap(), TRIAL_SHARE * 198.0),
        "{m:?}"
    );
    // Staying is not run again: the trial measures `b` alone, against `a` as measured.
    let r = run.steps("b", 10..18, 0.1).pop().unwrap();
    let t = ended(&r);
    assert!(
        close(t.rate_before, 5.0) && close(t.rate_measured, 10.0),
        "{t:?}"
    );
    assert!(!t.went_back);
}

#[test]
fn the_live_trace_begins_again_with_each_move() {
    // Back on `a` after a trial lost, three steps of 0.2 s there since: fewer than eight, so its
    // stated 0.1 s stands, and the ten steps before the trial do not count.
    let mut run = tried();
    run.steps("b", 10..18, 0.2);
    assert_eq!(run.places(), [on("a")]);
    run.steps("a", 18..21, 0.2);
    let r = run.join("c", 0.05, true);
    let m = chosen_move(&r);
    assert!(
        close(m.trial_seconds.unwrap(), TRIAL_SHARE * 990.0 * 0.1),
        "{m:?}"
    );
}

#[test]
fn a_move_whose_bands_overlap_and_whose_trial_is_too_dear_is_not_made() {
    // A 3 s fetch: two stops of 3.05 s are more than the trial's 4.95 s.
    let mut run = Run::new(1000, 3.0, 0.1);
    let r = run.join("b", 0.05, true);
    assert!(r.chosen.is_none(), "{r:#?}");
    let c = r.candidates.iter().find(|c| !c.moved.is_empty()).unwrap();
    assert_eq!(c.removed, Some(Removal::Trial { job: "map".into() }));
    assert!(c.moved[0].overlaps() && 2.0 * c.moved[0].stop_seconds > 4.95);
    assert_eq!(run.places(), [on("a")]);

    // A 2.4 s fetch: two stops of 2.45 s are not.
    let mut run = Run::new(1000, 2.4, 0.1);
    run.join("b", 0.05, true);
    assert_eq!(run.places(), [on("b")]);
}

#[test]
fn a_job_on_trial_is_not_moved_again_and_a_move_of_another_kind_ends_its_trial() {
    let mut run = tried();
    // `c` joins faster still: the job on trial stays where it is tried.
    let r = run.join("c", 0.01, false);
    assert!(r.candidates.iter().all(|c| c.moved.is_empty()), "{r:#?}");
    assert_eq!(run.places(), [on("b")]);
    // `b` leaves: the job is placed afresh, and no trial is left to end.
    run.apply(Change::Leave {
        device: device("b", 0),
    });
    assert_ne!(run.places(), [on("b")]);
    run.t += 100.0;
    let r = run.steps("c", 10..20, 0.01);
    assert!(r.iter().all(|r| r.trials.is_empty()));
}

#[test]
fn the_steps_measured_on_each_device_are_given_with_their_predictions() {
    let mut run = tried();
    run.steps("b", 10..13, 0.2);
    let measured = run.pool.measured();
    assert_eq!(measured.len(), 2, "{measured:?}");
    assert_eq!(
        (measured[0].device.clone(), measured[0].count),
        (device("a", 0), 10)
    );
    assert_eq!(
        (measured[1].device.clone(), measured[1].count),
        (device("b", 0), 3)
    );
    assert!(close(measured[1].mean_seconds, 0.2) && close(measured[1].predicted_seconds, 0.05));
    // A step of a part on a member it is not placed on is not measured.
    run.steps("c", 13..14, 5.0);
    assert_eq!(run.pool.measured(), measured);
}

#[test]
fn a_pool_that_tried_a_move_and_went_back_replays_from_its_lines() {
    let mut run = tried();
    run.steps("b", 10..18, 0.2);
    assert_eq!(run.places(), [on("a")]);
    run.t += 10.0;
    run.steps("a", 18..20, 0.1);
    let lines = run.pool.ledger().to_lines();
    let read = mag_by::Ledger::from_lines(&lines).unwrap();
    let again = Pool::replay(&read.ledger).unwrap();
    assert_eq!(again.ledger(), run.pool.ledger());
    assert_eq!(again.arranged("map"), run.pool.arranged("map"));
    assert_eq!(again.measured(), run.pool.measured());
}

/// A runner leaves a step's work queued for the next part, which pays for it, and settles some
/// items, whose steps wait for the device at both ends (`Control::Stepped`). The pool measures a
/// part by its settled steps, and prices the parts of a job on a device at what all their steps
/// take an item: here `f` alone, so at the mean of all its steps.
#[test]
fn a_part_is_measured_by_its_settled_steps_and_priced_at_all_its_steps_take() {
    let mut run = Run::with(1000, 1.0, 0.2, 0);
    // A runner's first item makes the device's kernels, and is not settled: before the trace.
    run.steps_said("a", 0..1, 5.0, false);
    // Settled, 0.2 s; between them, steps that left their work queued, 0.05 s.
    for k in 0..9 {
        run.steps_said("a", 1 + 2 * k..2 + 2 * k, 0.2, true);
        run.steps_said("a", 2 + 2 * k..3 + 2 * k, 0.05, false);
    }
    run.results(0..19);
    let measured = run.pool.measured();
    assert_eq!(measured.len(), 1, "{measured:?}");
    assert_eq!(measured[0].count, 9);
    assert!(close(measured[0].mean_seconds, 0.2), "{measured:?}");
    // The trial is budgeted at the rate where it runs: f's steps take 0.125 s an item, all of
    // them, not the 0.2 s of its settled ones, nor the first's 5 s.
    let r = run.join("b", 0.05, true);
    let m = chosen_move(&r);
    assert!(
        close(m.trial_seconds.unwrap(), TRIAL_SHARE * 981.0 * 0.125),
        "{m:?}"
    );
}

/// Steps none of which is settled measure nothing: the part keeps its stated cost.
#[test]
fn steps_none_of_which_is_settled_leave_the_stated_cost() {
    let mut run = Run::with(1000, 1.0, 0.2, 0);
    run.steps_said("a", 0..10, 0.3, false);
    run.results(0..10);
    assert_eq!(run.pool.measured(), []);
    let r = run.join("b", 0.05, true);
    let m = chosen_move(&r);
    assert!(
        close(m.trial_seconds.unwrap(), TRIAL_SHARE * 990.0 * 0.1),
        "{m:?}"
    );
}

/// `pair`: `f` then `g`, each an atomic part of the unit `u`, `f` holding weights of 1 s to fetch,
/// from the input `x` to the job's results; 1000 items on `a/0`, as [`Run::new`] places `map`.
fn pair_run() -> Run {
    let mut f = part("f", "u", Mark::Atomic, 1);
    f.weights = vec![Blob {
        hash: "sha256:weights".into(),
        bytes: FETCH_BYTES_PER_SECOND as u64,
        keep: Outside,
    }];
    let g = part("g", "u", Mark::Atomic, 1);
    let graph = job(
        "pair",
        1,
        vec![input("x", Outside)],
        vec![f, g],
        vec![edge("x", Some("f")), edge("f", Some("g")), edge("g", None)],
    );
    let mut run = Run {
        pool: Pool::new(
            ["a", "b", "c"].iter().map(|m| member(m, Owner)).collect(),
            vec![offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.1)])],
        ),
        t: 0.0,
    };
    run.apply(Change::Submit {
        graph,
        stamp: Stamp::default(),
        items: vec![mag_by::InputItems {
            input: "x".into(),
            dtype: mag_by::Dtype::Bf16,
            shape: vec![1],
            items: (0..1000).map(|i| format!("sha256:{i:04}")).collect(),
        }],
    });
    run
}

/// Part `part` of `pair` ran on `a/0` on `item` in `seconds`, settled or not.
fn pair_step(run: &mut Run, part: &str, item: u64, seconds: f64, settled: bool) {
    run.apply(Change::Step {
        job: "pair".into(),
        part: part.into(),
        item,
        device: device("a", 0),
        arrangement: 0,
        seconds,
        settled,
    });
}

/// `pair`'s result for each of `items`.
fn pair_results(run: &mut Run, items: std::ops::Range<u64>) {
    for item in items {
        run.apply(Change::Result {
            job: "pair".into(),
            part: "g".into(),
            item,
            member: "a".into(),
            hash: format!("sha256:r{item}"),
            dtype: mag_by::Dtype::Bf16,
            shape: vec![1],
        });
    }
}

/// The seconds `pair`'s trial may take, as the move `b`'s join makes gives them.
fn pair_trial(run: &mut Run) -> f64 {
    let r = run.join("b", 0.05, true);
    let c = &r.candidates[r.chosen.expect("a candidate chosen")];
    let m = c
        .moved
        .iter()
        .find(|m| m.job == "pair")
        .expect("pair moved");
    m.trial_seconds.expect("pair on trial")
}

/// Two parts on one device, `f` leaving its work queued for `g`: priced together at what all their
/// steps take, each in proportion to its settled seconds; while `g` has no settled step, `f` at its
/// settled seconds, unscaled, and `g` at its stated cost.
#[test]
fn the_parts_on_a_device_are_priced_together_and_unscaled_while_one_has_no_settled_step() {
    // Item 0 makes the kernels; items 1 to 9 settled, `f` 0.2 s and `g` 0.1 s; items 10 to 19
    // not, `f` queuing in 0.01 s and `g` paying for it in 0.19 s.
    let mut run = pair_run();
    pair_step(&mut run, "f", 0, 5.0, false);
    pair_step(&mut run, "g", 0, 5.0, false);
    for item in 1..10 {
        pair_step(&mut run, "f", item, 0.2, true);
        pair_step(&mut run, "g", item, 0.1, true);
    }
    for item in 10..20 {
        pair_step(&mut run, "f", item, 0.01, false);
        pair_step(&mut run, "g", item, 0.19, false);
    }
    pair_results(&mut run, 0..20);
    let all = (9.0 * 0.2 + 10.0 * 0.01) / 19.0 + (9.0 * 0.1 + 10.0 * 0.19) / 19.0;
    let trial = pair_trial(&mut run);
    assert!(close(trial, TRIAL_SHARE * 980.0 * all), "{trial}");

    // `g` with no settled step: `f` at its settled 0.2 s, not scaled by its own steps alone (to
    // 0.1 s), and `g` at its stated 0.1 s.
    let mut run = pair_run();
    for item in 0..20 {
        let settled = item > 0 && item < 10;
        pair_step(
            &mut run,
            "f",
            item,
            if settled { 0.2 } else { 0.01 },
            settled,
        );
        pair_step(&mut run, "g", item, 0.1, false);
    }
    pair_results(&mut run, 0..20);
    let trial = pair_trial(&mut run);
    assert!(close(trial, TRIAL_SHARE * 980.0 * 0.3), "{trial}");
}

/// A runner begun again in place makes its kernels again: its first item, not settled, is not
/// told in the kept trace, nor any step until its next settled one.
#[test]
fn a_runner_begun_again_in_place_is_traced_again_from_its_next_settled_step() {
    let mut run = pair_run();
    pair_step(&mut run, "f", 0, 5.0, false);
    pair_step(&mut run, "g", 0, 5.0, false);
    for item in 1..10 {
        pair_step(&mut run, "f", item, 0.2, true);
        pair_step(&mut run, "g", item, 0.1, true);
    }
    // `a`'s program was started again: it runs nothing of `pair`.
    let placed = mag_by::Runs {
        job: "pair".into(),
        submission: 0,
        arrangement: run.pool.arranged("pair").unwrap(),
        parts: vec!["f".into(), "g".into()],
    };
    let record = run.apply(Change::Differs {
        member: "a".into(),
        placed: vec![placed],
        said: vec![],
    });
    assert!(matches!(&record.event, mag_by::Event::Differs { began, .. } if began == &["pair"]));
    // Its first item again, and one not settled after it, before the next settled one.
    pair_step(&mut run, "f", 10, 5.0, false);
    pair_step(&mut run, "g", 10, 5.0, false);
    pair_step(&mut run, "f", 11, 7.0, false);
    pair_step(&mut run, "g", 11, 7.0, false);
    pair_step(&mut run, "f", 12, 0.2, true);
    pair_step(&mut run, "g", 12, 0.1, true);
    pair_results(&mut run, 0..13);
    let trial = pair_trial(&mut run);
    assert!(close(trial, TRIAL_SHARE * 987.0 * 0.3), "{trial}");
}
