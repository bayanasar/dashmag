//! The pool's events beyond an arrival: a second job of one name, a member's trust, a device
//! leaving, and a job too large to list every placement of.

mod common;

use std::time::Instant;

use common::*;
use mag_by::{Backend, Change, Event, Mark, Need, Pin, Place, Removal};
use mag_mortar::{ChangeError, Pool};

#[test]
fn a_second_job_of_one_name_is_refused_and_the_first_is_kept() {
    let mut pool = Pool::new(
        vec![member("a", Owner)],
        vec![offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.01)])],
    );
    let g = || {
        job(
            "same",
            1,
            vec![],
            vec![part("p", "u", Mark::Atomic, 1)],
            vec![],
        )
    };
    pool.submit(g(), Stamp::default(), 0.0).unwrap();
    assert_eq!(
        pool.submit(g(), Stamp::default(), 1.0).unwrap_err(),
        ChangeError::Duplicate { job: "same".into() }
    );
    assert_eq!(pool.records().len(), 1);
    pool.end("same", 2.0).unwrap();
    assert!(pool.arrangement("same").is_none());
}

#[test]
fn a_later_report_of_a_lower_trust_stands_over_an_earlier_higher_one() {
    let mut pool = Pool::new(
        vec![member("m", Owner)],
        vec![offer(device("m", 0), Backend::Cuda, 16, &[("u", 0.05)])],
    );
    let r = pool
        .join(
            Some(member("m", Site)),
            offer(device("m", 1), Backend::Cuda, 16, &[("u", 0.01)]),
            0.0,
        )
        .unwrap();
    assert_eq!(r.lowered, ["m"]);
    // A higher report does not undo it.
    let r = pool
        .join(
            Some(member("m", Owner)),
            offer(device("m", 2), Backend::Cuda, 16, &[("u", 0.01)]),
            1.0,
        )
        .unwrap();
    assert!(r.lowered.is_empty());
    assert_eq!(pool.describe().members, [member("m", Site)]);
    // A lower one lowers it again.
    let r = pool
        .join(
            Some(member("m", Outside)),
            offer(device("m", 3), Backend::Cuda, 16, &[("u", 0.01)]),
            1.5,
        )
        .unwrap();
    assert_eq!(r.lowered, ["m"]);
    assert_eq!(pool.describe().members, [member("m", Outside)]);
    let g = job(
        "label",
        1,
        vec![input("frames", Owner)],
        vec![part("detect", "u", Mark::Atomic, 4)],
        vec![edge("frames", Some("detect"))],
    );
    let r = pool.submit(g, Stamp::default(), 2.0).unwrap();
    assert_eq!(r.chosen, None);
    assert!(
        r.candidates[1..]
            .iter()
            .all(|c| matches!(c.removed, Some(Removal::Guard { .. })))
    );
}

#[test]
fn a_job_placed_on_a_member_whose_trust_is_lowered_below_its_data_is_placed_again() {
    // `a`, faster, and `b`, both at `owner`; the job reads `owner` data, and lands on `a`.
    let mut pool = Pool::new(
        vec![member("a", Owner), member("b", Owner)],
        vec![
            offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.01)]),
            offer(device("b", 0), Backend::Rocm, 16, &[("u", 0.02)]),
        ],
    );
    let g = job(
        "label",
        1,
        vec![input("frames", Owner)],
        vec![part("detect", "u", Mark::Atomic, 4)],
        vec![edge("frames", Some("detect"))],
    );
    pool.submit(g, Stamp::default(), 0.0).unwrap();
    assert_eq!(
        pool.arrangement("label").unwrap().places,
        [Place::On(device("a", 0))]
    );
    // `a` reports `site`: the job may no longer be there, and moves to `b`.
    let r = pool
        .apply(
            Change::Report {
                member: member("a", Site),
            },
            1.0,
        )
        .unwrap();
    assert_eq!(r.lowered, ["a"]);
    assert_eq!(
        pool.arrangement("label").unwrap().places,
        [Place::On(device("b", 0))]
    );
    // `b` lowered too, by a join's report: nowhere left, it waits.
    let r = pool
        .join(
            Some(member("b", Outside)),
            offer(device("b", 1), Backend::Rocm, 16, &[("u", 0.02)]),
            2.0,
        )
        .unwrap();
    assert_eq!(r.lowered, ["b"]);
    assert_eq!(pool.arrangement("label").unwrap().places, [Place::Waiting]);
    // A job its member's lowered trust still allows stays where it is.
    let mut pool = Pool::new(
        vec![member("a", Owner)],
        vec![offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.01)])],
    );
    let g = job(
        "open",
        1,
        vec![input("frames", Site)],
        vec![part("detect", "u", Mark::Atomic, 4)],
        vec![edge("frames", Some("detect"))],
    );
    pool.submit(g, Stamp::default(), 0.0).unwrap();
    pool.apply(
        Change::Report {
            member: member("a", Site),
        },
        1.0,
    )
    .unwrap();
    assert_eq!(
        pool.arrangement("open").unwrap().places,
        [Place::On(device("a", 0))]
    );
}

#[test]
fn a_device_that_leaves_takes_nothing_with_it() {
    let mut pool = Pool::new(
        vec![member("a", Owner), member("b", Owner)],
        vec![
            offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.01)]),
            offer(device("b", 0), Backend::Rocm, 16, &[("u", 0.02)]),
        ],
    );
    pool.submit(
        job(
            "j",
            1,
            vec![],
            vec![part("p", "u", Mark::Atomic, 4)],
            vec![],
        ),
        Stamp::default(),
        0.0,
    )
    .unwrap();
    assert_eq!(
        pool.arrangement("j").unwrap().places,
        [Place::On(device("a", 0))]
    );
    let r = pool.leave(&device("a", 0), 5.0).unwrap();
    assert_eq!(
        r.event,
        Event::Leave {
            device: device("a", 0)
        }
    );
    assert_eq!(
        pool.arrangement("j").unwrap().places,
        [Place::On(device("b", 0))]
    );
    // With the last device gone the job waits; it names no device that has left.
    pool.leave(&device("b", 0), 6.0).unwrap();
    assert_eq!(pool.arrangement("j").unwrap().places, [Place::Waiting]);
}

#[test]
fn past_the_bound_the_loop_places_greedily_and_quickly() {
    // Twelve atomic parts on four cards are 4^12 placements; listing them would take minutes.
    let mut pool = Pool::new(
        (0..4).map(|i| member(&format!("m{i}"), Owner)).collect(),
        (0..4)
            .map(|i| {
                offer(
                    device(&format!("m{i}"), 0),
                    Backend::Cuda,
                    16,
                    &[("u", 0.01 * (i + 1) as f64)],
                )
            })
            .collect(),
    );
    let parts = (0..12)
        .map(|i| part(&format!("p{i}"), "u", Mark::Atomic, 4))
        .collect();
    let start = Instant::now();
    let r = pool
        .submit(job("wide", 1, vec![], parts, vec![]), Stamp::default(), 0.0)
        .unwrap();
    assert!(r.greedy);
    assert!(start.elapsed().as_secs_f64() < 1.0, "{:?}", start.elapsed());
    // Every part placed, four to a card at most, as memory allows.
    let a = pool.arrangement("wide").unwrap();
    assert!(a.places.iter().all(|p| matches!(p, Place::On(_))));
}

/// A member's report with no device (`Change::Report`): the pool holds the member, at the
/// stricter of its reports; a lower one is lowered as a join's report lowers it. A pool that
/// follows the ledger holds the member too.
#[test]
fn a_member_that_reports_with_no_device_is_held_at_the_stricter_of_its_reports() {
    let mut pool = Pool::new(
        vec![member("m", Owner)],
        vec![offer(device("m", 0), Backend::Cuda, 16, &[("u", 0.01)])],
    );
    let report = |m| Change::Report { member: m };
    // A member the pool did not know: held, with no device, and nothing lowered.
    let r = pool.apply(report(member("n", Site)), 1.0).unwrap();
    assert_eq!(r.event, Event::Reported { member: "n".into() });
    assert!(r.lowered.is_empty());
    assert_eq!(
        pool.describe().members,
        [member("m", Owner), member("n", Site)]
    );
    assert_eq!(pool.describe().offers.len(), 1);
    // A higher report does not raise it; a lower one lowers it.
    let r = pool.apply(report(member("n", Owner)), 2.0).unwrap();
    assert!(r.lowered.is_empty());
    assert_eq!(pool.describe().members[1], member("n", Site));
    let r = pool.apply(report(member("n", Outside)), 3.0).unwrap();
    assert_eq!(r.lowered, ["n"]);
    assert_eq!(pool.describe().members[1], member("n", Outside));
    assert_eq!(Pool::replay(pool.ledger()).unwrap().ledger(), pool.ledger());
    let (followed, refused) = Pool::follow(pool.ledger(), "old", 4.0);
    assert!(refused.is_empty(), "{refused:?}");
    assert_eq!(followed.describe().members, pool.describe().members);
}

#[test]
fn a_job_placed_on_a_device_whose_offer_no_longer_holds_it_is_placed_again() {
    // `a/0`, faster, holds the 12 GiB job; `b/0` could too.
    let mut pool = Pool::new(
        vec![member("a", Owner), member("b", Owner)],
        vec![
            offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.01)]),
            offer(device("b", 0), Backend::Rocm, 16, &[("u", 0.02)]),
        ],
    );
    let big = |name: &str| {
        job(
            name,
            1,
            vec![input("frames", Owner)],
            vec![part("detect", "u", Mark::Atomic, 12)],
            vec![edge("frames", Some("detect"))],
        )
    };
    pool.submit(big("first"), Stamp::default(), 0.0).unwrap();
    assert_eq!(
        pool.arrangement("first").unwrap().places,
        [Place::On(device("a", 0))]
    );
    // `a/0` joins again offering 8 GiB: the job no longer fits there, and moves to `b/0`.
    pool.join(
        Some(member("a", Owner)),
        offer(device("a", 0), Backend::Cuda, 8, &[("u", 0.01)]),
        1.0,
    )
    .unwrap();
    assert_eq!(
        pool.arrangement("first").unwrap().places,
        [Place::On(device("b", 0))]
    );
    // And the device holding no more than it offers, a job that fits it is placed there.
    let small = job(
        "second",
        1,
        vec![input("frames", Owner)],
        vec![part("detect", "u", Mark::Atomic, 4)],
        vec![edge("frames", Some("detect"))],
    );
    pool.submit(small, Stamp::default(), 2.0).unwrap();
    assert_eq!(
        pool.arrangement("second").unwrap().places,
        [Place::On(device("a", 0))]
    );
}

#[test]
fn a_job_an_offer_slows_below_its_need_on_another_members_device_is_placed_again() {
    // `b/0` has never run `u`: its cost is estimated as the slowest measured, `a/0`'s 0.1 s, so
    // the job pinned to `b` runs 10 steps a second, above the 5 it needs.
    let mut pool = Pool::new(
        vec![member("a", Owner), member("b", Owner)],
        vec![
            offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.1)]),
            offer(device("b", 0), Backend::Rocm, 16, &[]),
        ],
    );
    let mut steady = job(
        "steady",
        1,
        vec![],
        vec![pinned(
            part("p", "u", Mark::Atomic, 4),
            Pin::Member("b".into()),
        )],
        vec![],
    );
    steady.job.need = Need {
        rate_per_second: Some(5.0),
        deadline_seconds: None,
    };
    pool.submit(steady, Stamp::default(), 0.0).unwrap();
    assert_eq!(
        pool.arrangement("steady").unwrap().places,
        [Place::On(device("b", 0))]
    );
    // `c` joins having measured `u` at 0.5 s: `b/0`'s estimate is now 2 steps a second. The job
    // is on no device of `c`'s, and is taken off its own to wait.
    pool.join(
        Some(member("c", Owner)),
        offer(device("c", 0), Backend::Cuda, 16, &[("u", 0.5)]),
        1.0,
    )
    .unwrap();
    assert_eq!(pool.arrangement("steady").unwrap().places, [Place::Waiting]);
    // So it holds no later job back.
    let other = job(
        "other",
        1,
        vec![],
        vec![part("p", "u", Mark::Atomic, 4)],
        vec![],
    );
    pool.submit(other, Stamp::default(), 2.0).unwrap();
    assert!(matches!(
        pool.arrangement("other").unwrap().places[..],
        [Place::On(_)]
    ));
}

#[test]
fn a_job_a_leave_slows_below_its_need_on_another_members_device_is_placed_again() {
    // As above, `b/0`'s cost estimated from `a/0`'s 0.1 s; `a/0` leaves, and with no cost
    // measured anywhere `b/0`'s is taken as 1 s: 1 step a second, below the 5 needed.
    let mut pool = Pool::new(
        vec![member("a", Owner), member("b", Owner)],
        vec![
            offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.1)]),
            offer(device("b", 0), Backend::Rocm, 16, &[]),
        ],
    );
    let mut steady = job(
        "steady",
        1,
        vec![],
        vec![pinned(
            part("p", "u", Mark::Atomic, 4),
            Pin::Member("b".into()),
        )],
        vec![],
    );
    steady.job.need = Need {
        rate_per_second: Some(5.0),
        deadline_seconds: None,
    };
    pool.submit(steady, Stamp::default(), 0.0).unwrap();
    assert_eq!(
        pool.arrangement("steady").unwrap().places,
        [Place::On(device("b", 0))]
    );
    pool.leave(&device("a", 0), 1.0).unwrap();
    assert_eq!(pool.arrangement("steady").unwrap().places, [Place::Waiting]);
    let other = job(
        "other",
        1,
        vec![],
        vec![part("p", "u", Mark::Atomic, 4)],
        vec![],
    );
    pool.submit(other, Stamp::default(), 2.0).unwrap();
    assert_eq!(
        pool.arrangement("other").unwrap().places,
        [Place::On(device("b", 0))]
    );
}
