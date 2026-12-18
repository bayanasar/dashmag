//! M-6.3: a part's steps past its runner's settled window are kept by the parts of other jobs that
//! stepped on its device between each and the one before: stepping, not merely placed.

mod common;

use common::*;
use mag_by::{Backend, Change, Mark, Place};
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
        self.pool.shared(job, part, &device("a", 0))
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
