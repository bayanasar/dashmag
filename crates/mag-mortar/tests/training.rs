//! M-6.4: a training job, its graph unrolled, each back part bound to its forward part
//! ([`mag_by::Part::with`]) and placed as one group with it.

mod common;

use common::*;
use mag_by::{Backend, Change, Graph, Place, Removal, Stamp};
use mag_mortar::{ChangeError, Pool};

/// A chain of forward parts `p0`, `p1`, … of `gib` GiB each (as [`chain`]), its result the last's,
/// and after it each one's back part, last first, `p1.back` then `p0.back`, the gradients running
/// back: each the forward's unit's back, of no memory, with its state edge.
fn training(name: &str, gib: &[u64]) -> Graph {
    let mut g = chain(name, gib);
    let mut from = g
        .edges
        .last()
        .expect("a chain's last edge is its result")
        .from
        .clone();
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
        // Its state edge.
        g.edges.push(mag_by::Edge {
            dtype: mag_by::Dtype::Bytes,
            bytes: 0,
            ..edge(&back, None)
        });
        from = back;
    }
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
    let record = trained
        .apply(submit_items(training("t", &[6, 6]), 100), 0.0)
        .unwrap()
        .clone();
    let places = &trained.arrangement("t").unwrap().places;
    assert_ne!(places[0], places[1], "{places:?}");
    let (rate, _) = trained.rate("t").unwrap();
    // 0.01 + 0.03 on one device, 0.02 + 0.04 on the other, and the cut crossed both ways.
    let serial = 1.0 / (0.01 + 0.03 + 0.02 + 0.04 + 2.0 * crossing());
    assert!(close(rate, serial), "{rate} against {serial}");
    // What the chosen candidate promised, in the ledger, is that serial rate.
    let promised = &record.candidates[record.chosen.unwrap()].rates;
    assert_eq!(promised.len(), 1);
    assert_eq!((promised[0].job.as_str(), promised[0].rate), ("t", rate));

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
    // 990 items' results in: a back part's state edge is no item's result, so 10 are left.
    for item in 0..990 {
        let result = Change::Result {
            job: "t".into(),
            part: "p1".into(),
            item,
            member: "a".into(),
            hash: format!("sha256:{item:064x}"),
            dtype: mag_by::Dtype::F32,
            shape: vec![1],
        };
        pool.apply(result, 0.5).unwrap();
    }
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
    let left: Vec<u64> = (moving.iter())
        .flat_map(|c| {
            c.moved
                .iter()
                .filter(|m| m.job == "t")
                .map(|m| m.items_left)
        })
        .collect();
    assert!(left.iter().all(|&n| n == 10), "{left:?}");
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

fn device_of(pool: &Pool, job: &str, part: usize) -> mag_by::DeviceId {
    match &pool.arrangement(job).unwrap().places[part] {
        Place::On(d) => d.clone(),
        p => panic!("{p:?}"),
    }
}

/// A device that a job with state holds leaves: the job ends as failed in the same change, its
/// failure the part that lost its place, and the run that follows places what waited. The
/// ledger replays to the same, and a pool that follows it does not hold the job again.
#[test]
fn a_training_job_ends_when_a_device_it_holds_leaves() {
    let mut pool = pool_of(2, 8);
    pool.apply(submit_items(training("t", &[6, 6]), 100), 0.0)
        .unwrap();
    pool.apply(submit_items(one("w", 6), 100), 1.0).unwrap();
    assert!(pool.arrangement("w").unwrap().places[0] == Place::Waiting);
    let gone = device_of(&pool, "t", 1);
    let record = pool
        .apply(
            Change::Leave {
                device: gone.clone(),
            },
            2.0,
        )
        .unwrap()
        .clone();
    let [lost] = &record.lost[..] else {
        panic!("{record:#?}")
    };
    assert_eq!(lost.job, "t");
    assert_eq!(lost.failure.part, "p1");
    assert_eq!(lost.failure.member, gone.member);
    assert_eq!(lost.failure.item, None);
    assert!(
        lost.failure.reason.contains("left the pool"),
        "{}",
        lost.failure.reason
    );
    assert!(pool.arrangement("t").is_none());
    assert_ne!(pool.arrangement("w").unwrap().places[0], Place::Waiting);
    // It is over: ending it again is refused.
    assert_eq!(
        pool.apply(Change::End { job: "t".into() }, 3.0)
            .unwrap_err(),
        ChangeError::NoJob { job: "t".into() }
    );

    let replayed = Pool::replay(pool.ledger()).unwrap();
    assert_eq!(replayed.ledger(), pool.ledger());
    let (followed, refused) = Pool::follow(pool.ledger(), "before", 4.0);
    assert!(refused.is_empty(), "{refused:?}");
    assert!(followed.arrangement("t").is_none());
    assert!(followed.arrangement("w").is_some());
}

/// A member's report that leaves a part of a job with state where it may no longer be ends the
/// job, with the reason the part may not be there; a job with no state is placed again.
#[test]
fn a_training_job_ends_when_a_part_of_it_is_no_longer_eligible() {
    let mut pool = pool_of(2, 8);
    pool.apply(submit_items(training("t", &[6, 6]), 100), 0.0)
        .unwrap();
    let on = device_of(&pool, "t", 0);
    let record = pool
        .apply(
            Change::Report {
                member: member(&on.member, Outside),
            },
            1.0,
        )
        .unwrap()
        .clone();
    let [lost] = &record.lost[..] else {
        panic!("{record:#?}")
    };
    assert_eq!((lost.job.as_str(), lost.failure.part.as_str()), ("t", "p0"));
    assert_eq!(lost.failure.member, on.member);
    assert!(
        lost.failure.reason.ends_with("cannot be moved"),
        "{}",
        lost.failure.reason
    );
    assert!(pool.arrangement("t").is_none());
}

/// A member that begins its runners again has lost a job with state's state on it: the job ends,
/// and is not among the jobs begun again.
#[test]
fn a_training_job_ends_when_its_member_begins_its_runners_again() {
    let mut pool = pool_of(2, 8);
    pool.apply(submit_items(training("t", &[6, 6]), 100), 0.0)
        .unwrap();
    let on = device_of(&pool, "t", 1);
    let arranged = pool.arranged("t").unwrap();
    let record = pool
        .apply(
            Change::Differs {
                member: on.member.clone(),
                placed: vec![mag_by::Runs {
                    job: "t".into(),
                    submission: arranged,
                    arrangement: arranged,
                    parts: vec!["p1".into(), "p1.back".into()],
                }],
                said: vec![],
            },
            1.0,
        )
        .unwrap()
        .clone();
    assert_eq!(
        record.event,
        mag_by::Event::Differs {
            member: on.member.clone(),
            began: vec![]
        }
    );
    let [lost] = &record.lost[..] else {
        panic!("{record:#?}")
    };
    assert_eq!((lost.job.as_str(), lost.failure.part.as_str()), ("t", "p1"));
    assert!(lost.failure.reason.contains("began its runners again"));
    assert!(pool.arrangement("t").is_none());
    assert_eq!(Pool::replay(pool.ledger()).unwrap().ledger(), pool.ledger());
}

/// A job with state that runs below its need, its costs risen since it was placed, is not
/// taken off for it; one at its need is still kept there: a job placed beside it that would slow
/// it below waits.
#[test]
fn a_training_job_is_not_taken_off_for_its_need_and_is_kept_at_it() {
    let mut pool = pool_of(2, 8);
    let mut g = training("t", &[6, 6]);
    // 0.01 + 0.02 on each device, twice the crossing: just above.
    g.job.need.rate_per_second = Some(0.99 / (0.06 + 2.0 * crossing()));
    pool.apply(submit_items(g, 100), 0.0).unwrap();
    let before = pool.arrangement("t").unwrap().places.clone();
    assert!(before.iter().all(|p| *p != Place::Waiting));
    // A job beside it would slow it below its need: it waits.
    pool.apply(submit_items(one("x", 1), 100), 1.0).unwrap();
    assert_eq!(pool.arrangement("x").unwrap().places[0], Place::Waiting);
    pool.end("x", 2.0).unwrap();

    // Its device offered again ten times slower: below its need, and it stays.
    let slow = device_of(&pool, "t", 1);
    let record = pool
        .join(
            None,
            offer(
                slow,
                Backend::Cuda,
                8,
                &[("block", 0.1), ("block.back", 0.2)],
            ),
            3.0,
        )
        .unwrap()
        .clone();
    assert!(record.lost.is_empty(), "{record:#?}");
    assert_eq!(pool.arrangement("t").unwrap().places, before);
    let need = pool
        .arrangement("t")
        .map(|_| 0.99 / (0.06 + 2.0 * crossing()))
        .unwrap();
    assert!(pool.rate("t").unwrap().0 < need);
    // Below it, it is left as slow, and no slower: a job beside it waits still.
    pool.apply(submit_items(one("x", 1), 100), 4.0).unwrap();
    assert_eq!(pool.arrangement("x").unwrap().places[0], Place::Waiting);
}

/// Asked to give a device up, the pool gives up one no job with state holds before one that
/// does, though the job with state lose less: the job would end with it.
#[test]
fn a_device_a_training_job_holds_is_given_up_last() {
    let mut pool = pool_of(3, 8);
    pool.apply(submit_items(training("t", &[6, 6]), 100), 0.0)
        .unwrap();
    let mut y = one("y", 6);
    y.job.priority = 10;
    pool.apply(submit_items(y, 100), 1.0).unwrap();
    let held = [device_of(&pool, "t", 0), device_of(&pool, "t", 1)];
    let y_on = device_of(&pool, "y", 0);
    assert!(!held.contains(&y_on));
    let kind = mag_by::DeviceKind {
        memory_bytes: Some(8 << 30),
        ..Default::default()
    };
    let chosen = pool.give_up("none", &kind, 10.0, 2.0).unwrap();
    assert_eq!(chosen.device, y_on, "{chosen:#?}");
    // Of the devices it weighed, the job with state's are last.
    let ranked: Vec<_> = chosen.ranked.iter().map(|(d, _)| d.clone()).collect();
    assert_eq!(&ranked[1..], &held[..]);
}

/// A device that runs the forward unit but not its back takes no pair: a chain that only it
/// could hold whole is divided over the devices that run both, and a division ranks only those.
#[test]
fn a_device_without_the_back_unit_neither_holds_a_chain_whole_nor_takes_a_pair() {
    let costs = [("block", 0.01), ("block.back", 0.02)];
    let unit = training("t", &[1, 1]).parts[0].unit.clone();
    let forward_only = |name: &str| mag_by::Member {
        units: Some(vec![unit.clone()]),
        ..member(name, Owner)
    };
    // Only `a/0` could hold the chain whole.
    let mut pool = Pool::new(
        vec![forward_only("a"), member("b", Owner), member("c", Owner)],
        vec![
            offer(device("a", 0), Backend::Cuda, 16, &[("block", 0.001)]),
            offer(device("b", 0), Backend::Cuda, 8, &costs),
            offer(device("c", 0), Backend::Cuda, 8, &costs),
        ],
    );
    pool.apply(submit_items(training("t", &[6, 6]), 100), 0.0)
        .unwrap();
    let places = &pool.arrangement("t").unwrap().places;
    assert!(places.iter().all(|p| *p != Place::Waiting), "{places:?}");
    assert!(places.iter().all(|p| *p != on("a")), "{places:?}");
    assert_eq!((&places[3], &places[2]), (&places[0], &places[1]));

    // `a/0`, the fastest at the forward unit, would be filled first by the forward costs alone.
    let mut pool = Pool::new(
        vec![
            forward_only("a"),
            member("b", Owner),
            member("c", Owner),
            member("d", Owner),
        ],
        vec![
            offer(device("a", 0), Backend::Cuda, 10, &[("block", 0.001)]),
            offer(device("b", 0), Backend::Cuda, 6, &costs),
            offer(device("c", 0), Backend::Cuda, 6, &costs),
            offer(device("d", 0), Backend::Cuda, 6, &costs),
        ],
    );
    pool.apply(submit_items(training("t", &[5, 5, 5]), 100), 0.0)
        .unwrap();
    let places = &pool.arrangement("t").unwrap().places;
    assert!(places.iter().all(|p| *p != Place::Waiting), "{places:?}");
    assert!(places.iter().all(|p| *p != on("a")), "{places:?}");
}

/// The chosen candidate records each job it places with the rate its score was worked from: a
/// job placed beside another lowers that other's too, and the score is the sum of each rate over
/// its job's best alone. No other candidate records any.
#[test]
fn the_chosen_candidate_records_the_rates_its_score_was_worked_from() {
    let mut pool = Pool::new(
        vec![member("a", Owner)],
        vec![offer(
            device("a", 0),
            Backend::Cuda,
            16,
            &[("u", 0.01), ("v", 0.03)],
        )],
    );
    pool.apply(submit_items(one("x", 4), 100), 0.0).unwrap();
    // One too large for the device waits, and is promised nothing.
    pool.apply(submit_items(one("big", 20), 100), 0.0).unwrap();
    let mut y = one("y", 4);
    y.parts[0].unit.name = "v".into();
    let record = pool.apply(submit_items(y, 100), 0.0).unwrap().clone();
    let chosen = record.chosen.expect("y is placed");
    let c = &record.candidates[chosen];
    let promised: Vec<(&str, f64)> = c.rates.iter().map(|r| (r.job.as_str(), r.rate)).collect();
    // Each a step in the device's turn of 0.04 s; `big` waits.
    assert_eq!(promised.len(), 2, "{promised:?}");
    assert_eq!((promised[0].0, promised[1].0), ("x", "y"));
    assert!(
        promised.iter().all(|&(_, r)| close(r, 25.0)),
        "{promised:?}"
    );
    // Scored from them: each over its best alone, 1 / 0.01 and 1 / 0.03, at priority 1.
    let score = promised[0].1 * 0.01 + promised[1].1 * 0.03;
    assert!(
        close(c.score.unwrap(), score),
        "{:?} against {score}",
        c.score
    );
    for r in &c.rates {
        assert_eq!(pool.rate(&r.job).unwrap(), (r.rate, r.band));
    }
    assert!(
        (record.candidates.iter().enumerate()).all(|(i, c)| i == chosen || c.rates.is_empty()),
        "{record:#?}"
    );
}

/// Four devices of one member, `a/0` ten times faster than the rest, and units its member carries
/// only once it says so: before, nothing may be placed.
fn uncarried() -> Pool {
    let fast = [("block", 0.001), ("block.back", 0.002), ("u", 0.001)];
    let slow = [("block", 0.01), ("block.back", 0.02), ("u", 0.01)];
    let offers = (0..4)
        .map(|k| {
            offer(
                device("a", k),
                Backend::Cuda,
                16,
                if k == 0 { &fast } else { &slow },
            )
        })
        .collect();
    Pool::new(
        vec![mag_by::Member {
            units: Some(vec![]),
            ..member("a", Owner)
        }],
        offers,
    )
}

/// Past the bound the loop places greedily, and keeps a job with state apart there too: it,
/// three jobs with none and one whose part's copies share the items, all waiting when the
/// devices come, are all placed, and none of the others beside it, no copy among them.
#[test]
fn a_greedy_placement_keeps_a_job_with_state_apart() {
    let mut pool = uncarried();
    let mut t = training("t", &[3, 3]);
    t.job.priority = 2;
    let units: Vec<mag_by::Unit> = (t.parts.iter().map(|p| p.unit.clone()))
        .chain([one("w", 2).parts[0].unit.clone()])
        .collect();
    pool.apply(submit_items(t, 100), 0.0).unwrap();
    for w in ["w1", "w2", "w3"] {
        pool.apply(submit_items(one(w, 2), 100), 0.0).unwrap();
    }
    let mut r = one("r", 2);
    r.parts[0].mark = mag_by::Mark::Replicable;
    assert!(r.shares(0, &Place::Copies(vec![])));
    pool.apply(submit_items(r, 100), 0.0).unwrap();
    let record = pool
        .apply(
            Change::Report {
                member: mag_by::Member {
                    units: Some(units),
                    ..member("a", Owner)
                },
            },
            1.0,
        )
        .unwrap()
        .clone();
    assert!(record.greedy, "{record:#?}");
    let t_on = device_of(&pool, "t", 0);
    for job in ["t", "w1", "w2", "w3", "r"] {
        let places = &pool.arrangement(job).unwrap().places;
        assert!(
            places.iter().all(|p| *p != Place::Waiting),
            "{job}: {places:?}"
        );
        if job != "t" {
            assert_ne!(places[0], Place::On(t_on.clone()), "{job}");
        }
    }
    match &pool.arrangement("r").unwrap().places[0] {
        Place::Copies(on) => assert!(!on.is_empty() && !on.contains(&t_on), "{on:?}"),
        other => panic!("`r` is not copied: {other:?}"),
    }
}

/// A job with state that would fit beside a service, but may not share its device, is starved
/// as one that would not fit is: the service is stopped for it.
#[test]
fn a_job_with_state_kept_from_a_shared_device_stops_a_service_for_it() {
    let mut pool = pool_of(1, 16);
    let mut serve = submit_items(one("serve", 4), 0);
    if let Change::Submit { service, .. } = &mut serve {
        *service = true;
    }
    pool.apply(serve, 0.0).unwrap();
    assert_ne!(pool.arrangement("serve").unwrap().places[0], Place::Waiting);
    let mut t = training("t", &[6, 6]);
    t.job.priority = 3;
    pool.apply(submit_items(t, 100), 1.0).unwrap();
    let places = &pool.arrangement("t").unwrap().places;
    assert!(places.iter().all(|p| *p != Place::Waiting), "{places:?}");
    assert_eq!(pool.arrangement("serve").unwrap().places[0], Place::Waiting);
}

/// A graph with state is planned as submitted with its items, and the pool is left as it is.
#[test]
fn a_graph_with_state_is_planned() {
    let pool = pool_of(2, 8);
    let record = pool
        .plan(&training("t", &[6, 6]), &Stamp::default(), 0.0)
        .unwrap();
    let chosen = &record.candidates[record.chosen.expect("it is placed")];
    assert!(
        chosen.arrangements[0]
            .places
            .iter()
            .all(|p| *p != Place::Waiting)
    );
    assert!(pool.arrangement("t").is_none());
    // Its time is checked as a submission's is.
    for at in [f64::NAN, f64::INFINITY] {
        let planned = pool.plan(&training("t", &[6, 6]), &Stamp::default(), at);
        assert!(matches!(planned, Err(ChangeError::Time)), "{planned:?}");
    }
}

/// A device offered again with less memory than a job with state holds there ends the job, its
/// reason the device's memory.
#[test]
fn a_training_job_ends_when_its_device_offers_less_than_it_holds() {
    let mut pool = pool_of(2, 8);
    pool.apply(submit_items(training("t", &[6, 6]), 100), 0.0)
        .unwrap();
    let on = device_of(&pool, "t", 1);
    let costs = [("block", 0.01), ("block.back", 0.02), ("u", 0.01)];
    let record = pool
        .join(None, offer(on.clone(), Backend::Cuda, 4, &costs), 1.0)
        .unwrap()
        .clone();
    let [lost] = &record.lost[..] else {
        panic!("{record:#?}")
    };
    assert_eq!((lost.job.as_str(), lost.failure.part.as_str()), ("t", "p1"));
    let memory = Removal::Memory { device: on }.to_string();
    assert!(
        lost.failure.reason.starts_with(&memory),
        "{} against {memory}",
        lost.failure.reason
    );
    assert!(pool.arrangement("t").is_none());
}
