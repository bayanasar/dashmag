//! M-6.4: a training job, its graph unrolled, each back part bound to its forward part
//! ([`mag_by::Part::with`]) and placed as one group with it.

mod common;

use common::*;
use mag_by::{Backend, Change, Graph, Place, Removal, Stamp};
use mag_mortar::{ChangeError, Pool};

/// A chain of forward parts `p0`, `p1`, … of `gib` GiB each (as [`chain`]), and after it each
/// one's back part, last first, `p1.back` then `p0.back`, the gradients running back: each the
/// forward's unit's back, of no memory.
fn training(name: &str, gib: &[u64]) -> Graph {
    let mut g = chain(name, gib);
    let result = g.edges.pop().expect("a chain's last edge is its result");
    let mut from = result.from.clone();
    for k in (0..gib.len()).rev() {
        let forward = g.parts[k].clone();
        let back = format!("{}.back", forward.name);
        g.parts.push(mag_by::Part {
            name: back.clone(),
            unit: forward.unit.back(),
            memory_bytes: 0,
            weights: vec![],
            with: Some(forward.name.clone()),
            ..forward
        });
        g.edges.push(edge(&from, Some(&back)));
        from = back;
    }
    g.edges.push(edge(&from, None));
    g.check().unwrap();
    g
}

fn on(member: &str) -> Place {
    Place::On(device(member, 0))
}

/// A back part is placed on its forward part's device, the pair one group: a chain of two pairs
/// too large for one device is divided between the forward parts, each back part with its own.
#[test]
fn each_back_part_is_placed_with_its_forward_part() {
    let mut pool = Pool::new(
        vec![member("a", Owner), member("b", Owner)],
        vec![
            offer(
                device("a", 0),
                Backend::Cuda,
                8,
                &[("block", 0.01), ("block.back", 0.02)],
            ),
            offer(
                device("b", 0),
                Backend::Cuda,
                8,
                &[("block", 0.01), ("block.back", 0.02)],
            ),
        ],
    );
    pool.apply(submit_items(training("t", &[6, 6]), 100), 0.0)
        .unwrap();
    let places = pool.arrangement("t").unwrap().places.clone();
    // p0, p1, p1.back, p0.back.
    assert_ne!(places[0], places[1]);
    assert_eq!(places[3], places[0]);
    assert_eq!(places[2], places[1]);
    assert!(
        places.iter().all(|p| *p == on("a") || *p == on("b")),
        "{places:?}"
    );
}

/// A training job that waits asks for a device of its pair's memory, and asking ends: a back
/// part of no memory is in its forward part's group, never a group of none.
#[test]
fn a_training_job_that_waits_asks_for_a_device_its_pairs_fit() {
    let mut pool = Pool::new(
        vec![member("a", Owner)],
        vec![offer(device("a", 0), Backend::Cuda, 4, &[("block", 0.01)])],
    );
    pool.apply(submit_items(training("t", &[6, 6]), 100), 0.0)
        .unwrap();
    assert!(
        pool.arrangement("t")
            .unwrap()
            .places
            .iter()
            .all(|p| matches!(p, Place::Waiting))
    );
    // A device that holds the chain whole, as for any chain: the two pairs, their back parts
    // counted at none.
    let wanted = pool.wants(1.0).expect("it asks for a device");
    assert_eq!(wanted.memory_bytes, Some(12 << 30), "{wanted:?}");
}

/// The seconds an item an edge of [`edge`]'s bytes takes to cross between members.
fn crossing() -> f64 {
    (1 << 20) as f64 / mag_mortar::FETCH_BYTES_PER_SECOND + mag_mortar::CROSSING_SECONDS
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
}

/// A job with state runs one item at a time, so its stages overlap nothing: two pairs on two
/// members are priced at the sum of the devices' times, forward and back, and their crossing
/// twice; the same forward chain with no state at its slowest device's time and its crossing
/// once.
#[test]
fn a_training_job_is_priced_at_the_sum_of_its_devices_and_its_crossings_both_ways() {
    let costs = |forward: f64, back: f64| [("block", forward), ("block.back", back)];
    let pool = || {
        Pool::new(
            vec![member("a", Owner), member("b", Owner)],
            vec![
                offer(device("a", 0), Backend::Cuda, 8, &costs(0.01, 0.03)),
                offer(device("b", 0), Backend::Cuda, 8, &costs(0.02, 0.04)),
            ],
        )
    };
    let mut trained = pool();
    trained
        .apply(submit_items(training("t", &[6, 6]), 100), 0.0)
        .unwrap();
    let places = &trained.arrangement("t").unwrap().places;
    assert_ne!(places[0], places[1], "{places:?}");
    let (rate, _) = trained.rate("t").unwrap();
    // 0.01 + 0.03 on one device, 0.02 + 0.04 on the other, and the cut crossed both ways.
    let serial = 1.0 / (0.01 + 0.03 + 0.02 + 0.04 + 2.0 * crossing());
    assert!(close(rate, serial), "{rate} against {serial}");

    let mut forward = pool();
    forward
        .apply(submit_items(chain("f", &[6, 6]), 100), 0.0)
        .unwrap();
    let places = &forward.arrangement("f").unwrap().places;
    assert_ne!(places[0], places[1], "{places:?}");
    let (rate, _) = forward.rate("f").unwrap();
    let overlapped = 1.0 / (0.02 + crossing());
    assert!(close(rate, overlapped), "{rate} against {overlapped}");
    assert_eq!(forward.rate("none"), None);
}

/// A pool of `n` members `a`, `b`, …, one device each of `gib` GiB, at the same costs.
fn pool_of(n: usize, gib: u64) -> Pool {
    let names: Vec<String> = (0..n)
        .map(|k| ((b'a' + k as u8) as char).to_string())
        .collect();
    Pool::new(
        names.iter().map(|m| member(m, Owner)).collect(),
        names
            .iter()
            .map(|m| {
                offer(
                    device(m, 0),
                    Backend::Cuda,
                    gib,
                    &[("block", 0.01), ("block.back", 0.02), ("u", 0.01)],
                )
            })
            .collect(),
    )
}

/// A job with state runs its items to an end, where its state is written: one submitted with
/// no items, or as a service, is refused.
#[test]
fn a_training_job_with_no_end_is_refused() {
    let mut pool = pool_of(2, 8);
    let err = pool
        .submit(training("t", &[6, 6]), Stamp::default(), 0.0)
        .unwrap_err();
    assert_eq!(err, ChangeError::StatefulWithoutEnd { job: "t".into() });
    // As a service, even with items handed in.
    let mut served = submit_items(training("t", &[6, 6]), 100);
    if let Change::Submit { service, .. } = &mut served {
        *service = true;
    }
    let err = pool.apply(served, 0.0).unwrap_err();
    assert_eq!(err, ChangeError::StatefulWithoutEnd { job: "t".into() });
    assert!(pool.arrangement("t").is_none());
    // With its items it is taken.
    pool.apply(submit_items(training("t", &[6, 6]), 100), 0.0)
        .unwrap();
    assert!(pool.arrangement("t").is_some());
}

/// A job with state is never placed from waiting beside another job's part, so that it is never
/// on a share's trial: where only a shared device has room it waits, and the record says why.
#[test]
fn a_training_job_waits_rather_than_share_a_device() {
    let mut pool = pool_of(2, 16);
    // `other` holds `a/0`; `b/0` is free.
    pool.apply(submit_items(one("other", 4), 100), 0.0).unwrap();
    pool.apply(submit_items(training("t", &[6, 6]), 100), 1.0)
        .unwrap();
    let t = pool.arrangement("t").unwrap();
    let other = pool.arrangement("other").unwrap().places[0].clone();
    assert!(
        t.places.iter().all(|p| *p != other && *p != Place::Waiting),
        "{t:?}"
    );

    // On two devices both held, it waits: every candidate that places it is removed for it.
    let mut pool = pool_of(2, 16);
    pool.apply(submit_items(one("x", 4), 100), 0.0).unwrap();
    pool.apply(submit_items(one("y", 4), 100), 0.5).unwrap();
    let r = pool
        .apply(submit_items(training("t", &[6, 6]), 100), 1.0)
        .unwrap()
        .clone();
    assert!(
        pool.arrangement("t")
            .unwrap()
            .places
            .iter()
            .all(|p| *p == Place::Waiting)
    );
    let stateful = Removal::Stateful { job: "t".into() };
    assert!(
        r.candidates
            .iter()
            .any(|c| c.removed.as_ref() == Some(&stateful)),
        "{r:#?}"
    );
    // A job with no state beside a running one with state is placed, as any job is.
    let mut pool = pool_of(1, 16);
    pool.apply(submit_items(training("t", &[6, 6]), 100), 0.0)
        .unwrap();
    assert!(
        pool.arrangement("t")
            .unwrap()
            .places
            .iter()
            .all(|p| *p != Place::Waiting)
    );
    pool.apply(submit_items(one("x", 2), 100), 1.0).unwrap();
    assert_ne!(pool.arrangement("x").unwrap().places[0], Place::Waiting);
}

/// A running job with state is not moved onto a device that joins, however much faster: its
/// state is on its devices. The candidates that would move it are removed for it.
#[test]
fn a_running_training_job_is_not_moved_on_a_join() {
    let mut pool = Pool::new(
        vec![member("a", Owner), member("b", Owner), member("c", Owner)],
        vec![
            offer(
                device("a", 0),
                Backend::Cuda,
                8,
                &[("block", 1.0), ("block.back", 1.0)],
            ),
            offer(
                device("b", 0),
                Backend::Cuda,
                8,
                &[("block", 1.0), ("block.back", 1.0)],
            ),
        ],
    );
    pool.apply(submit_items(training("t", &[6, 6]), 1000), 0.0)
        .unwrap();
    let before = pool.arrangement("t").unwrap().places.clone();
    let r = pool
        .join(
            None,
            offer(
                device("c", 0),
                Backend::Cuda,
                8,
                &[("block", 0.001), ("block.back", 0.001)],
            ),
            1.0,
        )
        .unwrap()
        .clone();
    assert_eq!(pool.arrangement("t").unwrap().places, before);
    let stateful = Removal::Stateful { job: "t".into() };
    let moving: Vec<_> = (r.candidates.iter())
        .filter(|c| c.moved.iter().any(|m| m.job == "t"))
        .collect();
    assert!(!moving.is_empty(), "{r:#?}");
    assert!(
        moving.iter().all(|c| c.removed.as_ref() == Some(&stateful)),
        "{r:#?}"
    );
}

/// A job of one atomic part `p` of the unit `u`, of `gib` GiB.
fn one(name: &str, gib: u64) -> Graph {
    job(
        name,
        1,
        vec![input("x", Owner)],
        vec![part("p", "u", mag_by::Mark::Atomic, gib)],
        vec![edge("x", Some("p")), edge("p", None)],
    )
}
