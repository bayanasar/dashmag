//! Each constraint the loop removes a candidate for, and the estimate of a cost never measured:
//! each test names what it holds.

mod common;

use common::*;
use mag_by::{Backend, Change, Dtype, Mark, Need, Pin, Place, Removal, Tolerance};
use mag_mortar::Pool;

fn two_cards() -> Pool {
    Pool::new(
        vec![member("a", Owner), member("b", Owner)],
        vec![
            offer(
                device("a", 0),
                Backend::Cuda,
                16,
                &[("u", 0.01), ("v", 0.01)],
            ),
            offer(
                device("b", 0),
                Backend::Rocm,
                16,
                &[("u", 0.02), ("v", 0.02)],
            ),
        ],
    )
}

#[test]
fn a_tolerance_no_device_meets_keeps_the_job_waiting_with_its_reason() {
    let mut pool = two_cards();
    let mut p = part("p", "u", Mark::Atomic, 1);
    p.tolerance = Tolerance::Int8;
    let r = pool
        .submit(
            job("int8", 1, vec![], vec![p], vec![]),
            Stamp::default(),
            0.0,
        )
        .unwrap()
        .clone();
    assert_eq!(r.chosen, None);
    // Neither card is listed: the job waits, each card kept off with why.
    assert_eq!(r.candidates.len(), 1);
    let tolerance = |m: &str| Removal::Tolerance {
        part: "p".into(),
        device: device(m, 0),
    };
    assert_eq!(
        pool.ledger().kept_off("int8"),
        [tolerance("a"), tolerance("b")]
    );
}

#[test]
fn a_dtype_a_device_does_not_compute_in_removes_it() {
    let mut pool = two_cards();
    let mut e = edge("p", None);
    e.dtype = Dtype::F64;
    let r = pool
        .submit(
            job(
                "f64",
                1,
                vec![],
                vec![part("p", "u", Mark::Atomic, 1)],
                vec![e],
            ),
            Stamp::default(),
            0.0,
        )
        .unwrap()
        .clone();
    assert_eq!(r.chosen, None);
    assert_eq!(r.candidates.len(), 1);
    let dtype = |m: &str| Removal::Dtype {
        part: "p".into(),
        device: device(m, 0),
    };
    assert_eq!(pool.ledger().kept_off("f64"), [dtype("a"), dtype("b")]);
}

#[test]
fn a_rate_the_pool_cannot_sustain_keeps_the_job_waiting() {
    let mut pool = two_cards();
    let mut g = job(
        "fast",
        1,
        vec![],
        vec![part("p", "u", Mark::Atomic, 1)],
        vec![],
    );
    // 0.01 s a step on the faster card is 100 steps a second.
    g.job.need = Need {
        rate_per_second: Some(150.0),
        deadline_seconds: None,
    };
    let r = pool.submit(g, Stamp::default(), 0.0).unwrap();
    assert_eq!(r.chosen, None);
    assert_eq!(
        r.candidates[1].removed,
        Some(Removal::Need { job: "fast".into() })
    );
}

#[test]
fn an_arrival_that_would_slow_a_running_job_below_its_need_goes_elsewhere() {
    let mut pool = two_cards();
    let mut service = job(
        "service",
        1,
        vec![],
        vec![part("p", "u", Mark::Atomic, 1)],
        vec![],
    );
    // 100 steps a second alone on the faster card; it needs 80.
    service.job.need = Need {
        rate_per_second: Some(80.0),
        deadline_seconds: None,
    };
    pool.submit(service, Stamp::default(), 0.0).unwrap();
    assert_eq!(
        pool.arrangement("service").unwrap().places,
        [Place::On(device("a", 0))]
    );
    let r = pool
        .submit(
            job(
                "batch",
                1,
                vec![],
                vec![part("q", "v", Mark::Atomic, 1)],
                vec![],
            ),
            Stamp::default(),
            1.0,
        )
        .unwrap();
    // Beside the service the card would take 0.02 s a step: 50, below 80.
    assert_eq!(
        r.candidates[1].removed,
        Some(Removal::Need {
            job: "service".into()
        })
    );
    assert_eq!(
        pool.arrangement("batch").unwrap().places,
        [Place::On(device("b", 0))]
    );
}

#[test]
fn a_pin_to_a_member_holds_however_slow_that_member_is() {
    let mut pool = two_cards();
    let g = job(
        "here",
        1,
        vec![],
        vec![pinned(
            part("p", "u", Mark::Atomic, 1),
            Pin::Member("b".into()),
        )],
        vec![],
    );
    let r = pool.submit(g, Stamp::default(), 0.0).unwrap().clone();
    // Waiting, and `b`'s card: `a` is never listed.
    assert_eq!(r.candidates.len(), 2);
    assert_eq!(
        pool.ledger().kept_off("here"),
        [Removal::Pin {
            part: "p".into(),
            device: device("a", 0)
        }]
    );
    assert_eq!(
        pool.arrangement("here").unwrap().places,
        [Place::On(device("b", 0))]
    );
}

#[test]
fn a_chain_s_parts_stay_on_one_device_where_dividing_them_would_score_higher() {
    // Divided, each card would take 0.01 s a step; together one takes 0.02. The chain stays
    // together: a chain some device holds whole is not divided (`divisions.rs`).
    let mut pool = Pool::new(
        vec![member("a", Owner), member("b", Owner)],
        vec![
            offer(device("a", 0), Backend::Cuda, 16, &[("block", 0.01)]),
            offer(device("b", 0), Backend::Cuda, 16, &[("block", 0.01)]),
        ],
    );
    let mut g = job(
        "model",
        1,
        vec![],
        vec![
            part("b0", "block", Mark::Atomic, 4),
            part("b1", "block", Mark::Atomic, 4),
        ],
        vec![edge("b0", Some("b1"))],
    );
    g.chains.push(mag_by::Chain {
        name: "blocks".into(),
        parts: vec!["b0".into(), "b1".into()],
    });
    let r = pool.submit(g, Stamp::default(), 0.0).unwrap();
    // Waiting, then the chain on a, then on b: no candidate divides it.
    assert_eq!(r.candidates.len(), 3);
    let places = &pool.arrangement("model").unwrap().places;
    assert_eq!(places[0], places[1]);
}

#[test]
fn a_cost_never_measured_is_estimated_as_the_slowest_measured_and_flagged() {
    // `c` measured the part kind at 0.05 and `a` at 0.02; `b` never ran it. Its estimate is the
    // slowest, 0.05, with the wide band: the job goes to `a`.
    let mut pool = Pool::new(
        vec![member("a", Owner), member("b", Owner), member("c", Owner)],
        vec![
            offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.02)]),
            offer(device("b", 0), Backend::Cuda, 16, &[]),
            offer(device("c", 0), Backend::Cuda, 16, &[("u", 0.05)]),
        ],
    );
    let r = pool
        .submit(
            job(
                "j",
                1,
                vec![],
                vec![part("p", "u", Mark::Atomic, 1)],
                vec![],
            ),
            Stamp::default(),
            0.0,
        )
        .unwrap();
    assert_eq!(r.candidates[2].band, Some(mag_mortar::ESTIMATE_BAND));
    assert_eq!(r.candidates[1].band, Some(0.05));
    assert_eq!(
        pool.arrangement("j").unwrap().places,
        [Place::On(device("a", 0))]
    );
}

#[test]
fn a_part_is_not_placed_on_a_member_whose_program_does_not_carry_its_unit() {
    // `a`, faster, carries only `v`; `b` has said nothing, and is taken to carry every unit.
    let mut a = member("a", Owner);
    a.units = Some(vec![unit("v")]);
    let mut pool = Pool::new(
        vec![a, member("b", Owner)],
        vec![
            offer(
                device("a", 0),
                Backend::Cuda,
                16,
                &[("u", 0.01), ("v", 0.01)],
            ),
            offer(
                device("b", 0),
                Backend::Rocm,
                16,
                &[("u", 0.02), ("v", 0.02)],
            ),
        ],
    );
    let r = pool
        .submit(
            job(
                "u",
                1,
                vec![],
                vec![part("p", "u", Mark::Atomic, 1)],
                vec![],
            ),
            Stamp::default(),
            0.0,
        )
        .unwrap()
        .clone();
    assert!(r.candidates.iter().all(|c| c.removed.is_none()));
    assert_eq!(
        pool.ledger().kept_off("u"),
        [Removal::Unit {
            part: "p".into(),
            device: device("a", 0)
        }]
    );
    assert_eq!(
        pool.arrangement("u").unwrap().places,
        [Place::On(device("b", 0))]
    );
    // A part of `v` goes to `a`, the faster.
    pool.submit(
        job(
            "v",
            1,
            vec![],
            vec![part("q", "v", Mark::Atomic, 1)],
            vec![],
        ),
        Stamp::default(),
        1.0,
    )
    .unwrap();
    assert_eq!(
        pool.arrangement("v").unwrap().places,
        [Place::On(device("a", 0))]
    );

    // `a` joins again with a program that carries `u` and not `v`: `v` moves to `b`, and `u`,
    // where it is, stays.
    let mut again = member("a", Owner);
    again.units = Some(vec![unit("u")]);
    pool.apply(Change::Report { member: again }, 2.0).unwrap();
    assert_eq!(
        pool.arrangement("v").unwrap().places,
        [Place::On(device("b", 0))]
    );
    assert_eq!(
        pool.arrangement("u").unwrap().places,
        [Place::On(device("b", 0))]
    );
    // A report that says nothing of its units leaves them as the last that did.
    pool.apply(
        Change::Report {
            member: member("a", Owner),
        },
        3.0,
    )
    .unwrap();
    assert_eq!(pool.describe().members[0].units, Some(vec![unit("u")]));
    assert_eq!(
        mag_mortar::Pool::replay(pool.ledger()).unwrap().ledger(),
        pool.ledger()
    );
}

/// A chain goes only on a device every part of it may go on: one part pinned away from a device
/// keeps the whole chain off it, and the record names that part alone.
#[test]
fn a_chain_is_kept_off_a_device_one_of_its_parts_may_not_go_on() {
    // `p`, pinned to CUDA, and `q`, free, in one chain, on two CUDA cards and a ROCm one: the
    // chain may go on `a` or `c`, 2 placements and waiting, 3 candidates; `b` is kept off for
    // `p`'s pin, and `q`, which `b` would take, is named nowhere.
    let mut pool = Pool::new(
        vec![member("a", Owner), member("b", Owner), member("c", Owner)],
        vec![
            offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.01)]),
            offer(device("b", 0), Backend::Rocm, 16, &[("u", 0.01)]),
            offer(device("c", 0), Backend::Cuda, 16, &[("u", 0.01)]),
        ],
    );
    let mut g = job(
        "chained",
        1,
        vec![],
        vec![
            pinned(part("p", "u", Mark::Atomic, 1), Pin::Backend(Backend::Cuda)),
            part("q", "u", Mark::Atomic, 1),
        ],
        vec![edge("p", Some("q"))],
    );
    g.chains.push(mag_by::Chain {
        name: "pq".into(),
        parts: vec!["p".into(), "q".into()],
    });
    let r = pool.submit(g, Stamp::default(), 0.0).unwrap().clone();
    assert_eq!(r.candidates.len(), 3, "{r:#?}");
    assert!(r.candidates.iter().all(|c| c.removed.is_none()));
    assert_eq!(
        pool.ledger().kept_off("chained"),
        [Removal::Pin {
            part: "p".into(),
            device: device("b", 0)
        }]
    );
}
