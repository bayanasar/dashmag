//! A chain no device holds whole is divided between devices, fastest filled first, and the edges
//! its division makes cross between members are timed in its rate: each test names what it holds.

mod common;

use common::*;
use mag_by::{Backend, Place, Removal};
use mag_mortar::{CROSSING_SECONDS, FETCH_BYTES_PER_SECOND, Pool};
use std::collections::BTreeSet;

fn on(member: &str) -> Place {
    Place::On(device(member, 0))
}

/// A pool of one device a member, each `(member, memory in GiB, seconds a step of block)`.
fn pool(devices: &[(&str, u64, f64)]) -> Pool {
    Pool::new(
        devices.iter().map(|(m, ..)| member(m, Owner)).collect(),
        devices
            .iter()
            .map(|&(m, gib, s)| offer(device(m, 0), Backend::Cuda, gib, &[("block", s)]))
            .collect(),
    )
}

/// The seconds an edge of 1 MiB takes to cross to a member that states no rate.
fn crossing() -> f64 {
    (1u64 << 20) as f64 / FETCH_BYTES_PER_SECOND + CROSSING_SECONDS
}

#[test]
fn a_chain_no_device_holds_is_divided_the_fastest_device_filled_first() {
    // 24 GiB, on a card of 8 and a slower one of 16: `a`, the faster, is filled first and takes
    // the first part, `b` the other two. Filled slowest first, `b` would take the first two.
    let mut pool = pool(&[("b", 16, 0.02), ("a", 8, 0.01)]);
    let r = pool
        .submit(chain("model", &[8, 8, 8]), Stamp::default(), 0.0)
        .unwrap();
    assert!(r.chosen.is_some(), "{r:#?}");
    assert_eq!(
        pool.arrangement("model").unwrap().places,
        [on("a"), on("b"), on("b")]
    );
    // The second group, 16 GiB, is kept off the card of 8, as any group a device cannot hold.
    assert_eq!(
        pool.ledger().kept_off("model"),
        [Removal::Alone {
            parts: vec!["p1".into(), "p2".into()],
            device: device("a", 0),
        }]
    );
}

#[test]
fn devices_equally_fast_are_filled_in_the_pool_s_order() {
    // 24 GiB on two cards of one speed, of 8 and 16 GiB: the pool's order among equals is the
    // devices' names, so `a`, of 8, is filled first and takes the first part, `b` the other two.
    // Filled the other way among equals, `b` would take the first two and `a` the third.
    let mut pool = pool(&[("b", 16, 0.01), ("a", 8, 0.01)]);
    let r = pool
        .submit(chain("model", &[8, 8, 8]), Stamp::default(), 0.0)
        .unwrap();
    assert!(r.chosen.is_some(), "{r:#?}");
    assert_eq!(
        pool.arrangement("model").unwrap().places,
        [on("a"), on("b"), on("b")]
    );
}

#[test]
fn the_groups_of_a_division_go_on_any_device_that_holds_them_and_the_score_chooses() {
    // The division is two groups, the first two parts and the third. Placed the other way
    // round, `b` takes 16 GiB, the first two parts, and `a` the third: the busiest device then
    // takes 0.04 s an item against 0.02, both with the edge from `p1` to `p2` crossing. Both
    // ways the candidates list, each group on one device and both on one removed for memory.
    let mut pool = pool(&[("a", 16, 0.01), ("b", 16, 0.02)]);
    let r = pool
        .submit(chain("model", &[8, 8, 8]), Stamp::default(), 0.0)
        .unwrap();
    let placed: Vec<&mag_by::Candidate> = (r.candidates.iter())
        .filter(|c| c.removed.is_none() && c.score.is_some_and(|s| s > 0.0))
        .collect();
    assert_eq!(placed.len(), 2, "{r:#?}");
    let score = |places: &[Place]| {
        (placed.iter())
            .find(|c| c.arrangements[0].places == places)
            .and_then(|c| c.score)
            .unwrap_or_else(|| panic!("no candidate {places:?}: {r:#?}"))
    };
    let (ab, ba) = (
        score(&[on("a"), on("a"), on("b")]),
        score(&[on("b"), on("b"), on("a")]),
    );
    // Each item crosses one edge besides the busiest device's steps.
    let want = (0.02 + crossing()) / (0.04 + crossing());
    assert!((ba / ab - want).abs() < 1e-9, "{ba} / {ab} against {want}");
    assert_eq!(
        r.chosen
            .map(|c| &r.candidates[c].arrangements[0].places[..]),
        Some(&[on("a"), on("a"), on("b")][..])
    );
}

#[test]
fn a_division_over_a_slower_device_wins_where_the_faster_take_their_edge_slowly() {
    // `a` and `b` as fast as each other, `c` half as fast, each holding one of the chain's two
    // parts. `a` and `b` take an edge at 1 MB/s, a second an item; `c` at the rate assumed, some
    // 9 ms. So the part that takes the edge, `p1`, goes to `c`, and not to the faster two.
    let slow = |name: &str| {
        let mut m = member(name, Owner);
        m.fetch_bytes_per_second = Some(1e6);
        m
    };
    let mut pool = Pool::new(
        vec![slow("a"), slow("b"), member("c", Owner)],
        vec![
            offer(device("a", 0), Backend::Cuda, 8, &[("block", 0.01)]),
            offer(device("b", 0), Backend::Cuda, 8, &[("block", 0.01)]),
            offer(device("c", 0), Backend::Cuda, 8, &[("block", 0.02)]),
        ],
    );
    let r = pool
        .submit(chain("model", &[8, 8]), Stamp::default(), 0.0)
        .unwrap()
        .clone();
    assert!(r.chosen.is_some(), "{r:#?}");
    let places = &pool.arrangement("model").unwrap().places;
    assert_eq!(places[1], on("c"), "{r:#?}");
    assert_ne!(places[0], on("c"));
}

#[test]
fn a_chain_some_device_holds_whole_is_not_divided() {
    // 16 GiB, on a card of 16 and one of 8: on the large card, its edge never crossing.
    let mut pool = pool(&[("a", 8, 0.01), ("b", 16, 0.02)]);
    let r = pool
        .submit(chain("model", &[8, 8]), Stamp::default(), 0.0)
        .unwrap();
    assert!(r.chosen.is_some(), "{r:#?}");
    assert_eq!(
        pool.arrangement("model").unwrap().places,
        [on("b"), on("b")]
    );
}

#[test]
fn a_chain_the_devices_cannot_hold_between_them_waits_kept_off_each() {
    // 40 GiB on two cards of 16; and a part of 24 GiB, which no card holds.
    for gib in [&[8, 8, 8, 8, 8][..], &[8, 24]] {
        let mut pool = pool(&[("a", 16, 0.01), ("b", 16, 0.02)]);
        pool.submit(chain("model", gib), Stamp::default(), 0.0)
            .unwrap();
        let places = &pool.arrangement("model").unwrap().places;
        assert!(
            places.iter().all(|p| *p == Place::Waiting),
            "{gib:?}: {places:?}"
        );
        let kept = pool.ledger().kept_off("model");
        assert_eq!(kept.len(), 2, "{gib:?}: {kept:?}");
        assert!(
            kept.iter()
                .all(|r| matches!(r, Removal::Alone { parts, .. } if parts.len() == gib.len()))
        );
    }
}

#[test]
fn a_waiting_chain_is_divided_again_as_the_pool_changes() {
    // Waiting on one card of 16; divided once a second joins, and placed.
    let mut pool = pool(&[("a", 16, 0.01)]);
    pool.submit(chain("model", &[8, 8, 8]), Stamp::default(), 0.0)
        .unwrap();
    assert!(
        pool.arrangement("model")
            .unwrap()
            .places
            .iter()
            .all(|p| *p == Place::Waiting)
    );
    pool.join(
        Some(member("b", Owner)),
        offer(device("b", 0), Backend::Cuda, 16, &[("block", 0.02)]),
        1.0,
    )
    .unwrap();
    assert_eq!(
        pool.arrangement("model").unwrap().places,
        [on("a"), on("a"), on("b")]
    );
}

#[test]
fn a_running_divided_chain_keeps_its_division_and_a_move_times_its_edges_once() {
    // Divided on `a` and `b`, `p0` and `p1` on `a`, `p2` on `b`; `c` joins, fifty times as fast
    // as `b`, stating 1 MB/s, as large as `p2`, or as the whole chain. The stated costs have no
    // band, so the gain's band is the edges' estimate alone. A move onto `c` is weighed: the edge
    // from `p1` to `p2` is in the rate model before and after, crossing or not, so J6 times it
    // neither as beginning nor as stopping to cross; the members that take it are among the
    // move's rates, and its estimate is in the gain's band.
    for gib in [8, 24] {
        let banded = |mut o: mag_by::Offer| {
            o.costs.iter_mut().for_each(|c| c.band = 0.0);
            o
        };
        let mut pool = Pool::new(
            vec![member("a", Owner), member("b", Owner)],
            vec![
                banded(offer(device("a", 0), Backend::Cuda, 16, &[("block", 0.01)])),
                banded(offer(device("b", 0), Backend::Cuda, 16, &[("block", 0.02)])),
            ],
        );
        pool.apply(submit_items(chain("model", &[8, 8, 8]), 1000), 0.0)
            .unwrap();
        assert_eq!(
            pool.arrangement("model").unwrap().places,
            [on("a"), on("a"), on("b")]
        );
        let mut c = member("c", Owner);
        c.fetch_bytes_per_second = Some(1e6);
        let r = pool
            .join(
                Some(c),
                banded(offer(
                    device("c", 0),
                    Backend::Cuda,
                    gib,
                    &[("block", 0.0004)],
                )),
                1.0,
            )
            .unwrap()
            .clone();
        let moved: Vec<&mag_by::Moved> = (r.candidates.iter()).flat_map(|c| &c.moved).collect();
        assert!(!moved.is_empty(), "{gib}: {r:#?}");
        for m in &moved {
            assert_eq!(m.crossing_begins_seconds, 0.0, "{gib}: {m:?}");
            assert_eq!(m.crossing_stops_seconds, 0.0, "{gib}: {m:?}");
            let rate = |name: &str| m.fetch_rates.iter().find(|f| f.member == name);
            assert!(rate("b").is_some_and(|f| !f.stated), "{gib}: {m:?}");
            assert!(m.gain_band_seconds > 0.0, "{gib}: {m:?}");
        }
        // `p2` taken onto `c`, its edge then crossing to `c`, at the rate it stated.
        assert!(
            moved.iter().any(|m| m
                .fetch_rates
                .iter()
                .any(|f| f.member == "c" && f.stated && f.bytes_per_second == 1e6)),
            "{gib}: {r:#?}"
        );
        // Moved or not, the first two parts stay together: the division the job runs with.
        let places = &pool.arrangement("model").unwrap().places;
        assert_eq!(places[0], places[1], "{gib}: {places:?}");
    }
}

#[test]
fn a_divided_service_is_squeezed_off_one_device_for_a_job_and_spreads_back_when_it_ends() {
    let mut pool = served();
    let r = pool.apply(submit_items(urgent(), 10), 1.0).unwrap().clone();
    // One candidate a device that could be freed: `a`, the chain then `b` and `c`; or `b`, the
    // chain `a` and `c`. Not `c`: the other two do not hold the chain. The chain's rate is the
    // same either way, bound by `c`; `urgent` runs faster on `a`, and the score chooses it.
    let squeezes: Vec<(&Vec<mag_by::Arrangement>, &mag_by::Move)> = (r.candidates.iter())
        .flat_map(|c| (c.moves.iter()).map(move |m| (&c.arrangements, m)))
        .filter(|(_, m)| matches!(m, mag_by::Move::Squeeze { .. }))
        .collect();
    let freed: BTreeSet<String> = (squeezes.iter())
        .map(|(_, m)| match m {
            mag_by::Move::Squeeze { taken } => {
                assert_eq!(taken.len(), 1, "{m:?}");
                taken[0].1.member.clone()
            }
            _ => unreachable!(),
        })
        .collect();
    assert_eq!(freed, BTreeSet::from(["a".into(), "b".into()]), "{r:#?}");
    let chosen = &r.candidates[r.chosen.expect("a candidate chosen")];
    assert!(
        chosen.moves.contains(&mag_by::Move::Squeeze {
            taken: vec![("p0".into(), device("a", 0))]
        }),
        "{chosen:#?}"
    );
    assert_eq!(
        pool.arrangement("serve").unwrap().places,
        [on("b"), on("c"), on("c")]
    );
    assert_eq!(pool.arrangement("urgent").unwrap().places, [on("a")]);
    // The job ends: `a` is freed, and the service spreads back over the three, as before.
    let r = pool.end("urgent", 2.0).unwrap().clone();
    let chosen = &r.candidates[r.chosen.expect("a spread back chosen")];
    assert!(chosen.moves.contains(&mag_by::Move::Spread), "{chosen:#?}");
    assert_eq!(
        pool.arrangement("serve").unwrap().places,
        [on("a"), on("b"), on("c")]
    );
    // Replayed from its changes, the pool reaches each record again, its cuts with them.
    Pool::replay(pool.ledger()).unwrap();
}

#[test]
fn a_divided_service_moves_only_on_an_arrival_or_an_end_once_each() {
    // Three jobs, one after another, each arriving, the loop ticking while it runs, and ending:
    // each arrival squeezes the service once, each end spreads it back once, and nothing else
    // moves it.
    let mut pool = served();
    let moves_serve = |r: &mag_by::Record| {
        r.chosen.is_some_and(|c| {
            (r.candidates[c].arrangements.iter())
                .zip(&r.candidates[c].moves)
                .any(|(a, m)| a.job == "serve" && *m != mag_by::Move::Fit)
        })
    };
    let mut at = 1.0;
    for k in 0..3 {
        let mut g = urgent();
        g.job.name = format!("urgent-{k}");
        let r = pool.apply(submit_items(g, 10), at).unwrap().clone();
        assert!(moves_serve(&r), "{k}: {r:#?}");
        for _ in 0..3 {
            at += 0.5;
            let r = pool.apply(mag_by::Change::Tick, at).unwrap().clone();
            assert!(!moves_serve(&r), "{k}: {r:#?}");
        }
        at += 0.5;
        let r = pool.end(&format!("urgent-{k}"), at).unwrap().clone();
        assert!(moves_serve(&r), "{k}: {r:#?}");
        assert_eq!(
            pool.arrangement("serve").unwrap().places,
            [on("a"), on("b"), on("c")]
        );
        at += 0.5;
    }
    Pool::replay(pool.ledger()).unwrap();
}

#[test]
fn a_device_a_divided_service_holds_a_part_outside_its_chain_on_is_not_squeezed_for_a_job() {
    // `serve`'s chain over `a`, `b` and `c`, and its part `q`, outside the chain, pinned to `a`:
    // dividing the chain again off `a` would leave `q` there, so `a` is not freed for `urgent`;
    // `b`, which holds a group of the chain and nothing else of the job, is.
    let costs = |s: f64| [("block", s), ("u", if s == 0.01 { 0.005 } else { 0.01 })];
    let mut pool = Pool::new(
        vec![member("a", Owner), member("b", Owner), member("c", Owner)],
        vec![
            offer(device("a", 0), Backend::Cuda, 9, &costs(0.01)),
            offer(device("b", 0), Backend::Cuda, 8, &costs(0.02)),
            offer(device("c", 0), Backend::Cuda, 12, &costs(0.04)),
        ],
    );
    let mut serve = chain("serve", &[5, 5, 5]);
    let q = part("q", "u", mag_by::Mark::Atomic, 1);
    serve.parts.push(pinned(q, mag_by::Pin::Member("a".into())));
    serve.edges.push(edge("x", Some("q")));
    serve.edges.push(edge("q", None));
    pool.apply(
        mag_by::Change::Submit {
            graph: serve,
            stamp: mag_by::Stamp::default(),
            items: vec![],
            service: true,
        },
        0.0,
    )
    .unwrap();
    assert_eq!(
        pool.arrangement("serve").unwrap().places,
        [on("a"), on("b"), on("c"), on("a")]
    );
    let r = pool.apply(submit_items(urgent(), 10), 1.0).unwrap().clone();
    let freed: BTreeSet<String> = (r.candidates.iter())
        .flat_map(|c| c.moves.iter())
        .filter_map(|m| match m {
            mag_by::Move::Squeeze { taken } => Some(taken.iter().map(|(_, d)| d.member.clone())),
            _ => None,
        })
        .flatten()
        .collect();
    assert_eq!(freed, BTreeSet::from(["b".into()]), "{r:#?}");
    // Nor is the chain divided again off `a` with `q` left there: that frees nothing, and would
    // move a service by a migration, which no arrival does.
    assert!(
        !(r.candidates.iter()).any(|c| c.moves.contains(&mag_by::Move::Migrate)),
        "{r:#?}"
    );
}

#[test]
fn a_divided_service_spread_whole_onto_one_device_is_no_longer_divided_and_is_not_spread_again() {
    // `serve` divided over `a` and `b`, which neither holds it whole. `c` joins, holds it whole and
    // runs it faster: once a job on it ends, the service is moved there whole. Loop 14 divides a
    // chain only where it does not fit whole, so it is a chain on one device now: `d`, faster
    // still, joins, and once a job on it ends nothing spreads, where a chain still divided would be
    // spread over `d` and `c`.
    let mut pool = pool(&[("a", 8, 0.04), ("b", 8, 0.04)]);
    pool.apply(
        mag_by::Change::Submit {
            graph: chain("serve", &[5, 5]),
            stamp: mag_by::Stamp::default(),
            items: vec![],
            service: true,
        },
        0.0,
    )
    .unwrap();
    assert_eq!(
        pool.arrangement("serve").unwrap().places,
        [on("a"), on("b")]
    );
    let joins = |pool: &mut Pool, name: &str, gib: u64, s: f64, at: f64| {
        pool.apply(
            mag_by::Change::Join {
                member: Some(member(name, Owner)),
                offer: offer(device(name, 0), Backend::Cuda, gib, &[("block", s)]),
            },
            at,
        )
        .unwrap();
    };
    // A job of 1 GiB on `on`, and its end, which frees it: what may spread the service.
    let comes_and_goes = |pool: &mut Pool, name: &str, on: &str, at: f64| {
        let tiny = job(
            name,
            1,
            vec![input("y", Owner)],
            vec![pinned(
                part("t", "block", mag_by::Mark::Atomic, 1),
                mag_by::Pin::Member(on.into()),
            )],
            vec![edge("y", Some("t")), edge("t", None)],
        );
        pool.apply(submit_items(tiny, 10), at).unwrap();
        pool.end(name, at + 0.5).unwrap().clone()
    };
    joins(&mut pool, "c", 16, 0.01, 1.0);
    assert_eq!(
        pool.arrangement("serve").unwrap().places,
        [on("a"), on("b")]
    );
    let r = comes_and_goes(&mut pool, "one", "c", 2.0);
    assert!(r.chosen.is_some(), "{r:#?}");
    assert_eq!(
        pool.arrangement("serve").unwrap().places,
        [on("c"), on("c")]
    );

    joins(&mut pool, "d", 8, 0.005, 3.0);
    let r = comes_and_goes(&mut pool, "two", "d", 4.0);
    assert!(
        !(r.candidates.iter()).any(|c| c.moves.contains(&mag_by::Move::Spread)),
        "{r:#?}"
    );
    assert_eq!(
        pool.arrangement("serve").unwrap().places,
        [on("c"), on("c")]
    );
    Pool::replay(pool.ledger()).unwrap();
}
