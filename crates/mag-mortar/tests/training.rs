//! M-6.4: a training job, its graph unrolled, each back part bound to its forward part
//! ([`mag_by::Part::with`]) and placed as one group with it.

mod common;

use common::*;
use mag_by::{Backend, Graph, Place, Stamp};
use mag_mortar::Pool;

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
    pool.submit(training("t", &[6, 6]), Stamp::default(), 0.0)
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
    pool.submit(training("t", &[6, 6]), Stamp::default(), 0.0)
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
        .submit(training("t", &[6, 6]), Stamp::default(), 0.0)
        .unwrap();
    let places = &trained.arrangement("t").unwrap().places;
    assert_ne!(places[0], places[1], "{places:?}");
    let (rate, _) = trained.rate("t").unwrap();
    // 0.01 + 0.03 on one device, 0.02 + 0.04 on the other, and the cut crossed both ways.
    let serial = 1.0 / (0.01 + 0.03 + 0.02 + 0.04 + 2.0 * crossing());
    assert!(close(rate, serial), "{rate} against {serial}");

    let mut forward = pool();
    forward
        .submit(chain("f", &[6, 6]), Stamp::default(), 0.0)
        .unwrap();
    let places = &forward.arrangement("f").unwrap().places;
    assert_ne!(places[0], places[1], "{places:?}");
    let (rate, _) = forward.rate("f").unwrap();
    let overlapped = 1.0 / (0.02 + crossing());
    assert!(close(rate, overlapped), "{rate} against {overlapped}");
    assert_eq!(forward.rate("none"), None);
}
