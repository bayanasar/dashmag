//! Loop 11: a running job with no end gives up copies of a replicable part on the devices a
//! waiting job needs, where that job has no placement that touches no running job; loop 12: the
//! sets of devices it gives up are where a placement of the waiting job does not fit beside what
//! is held now, a part in copies given one device. Each test names the rule it checks; the J14
//! twins are `journeys.rs`' J14 tests with a holder that has no end.

mod common;

use common::*;
use mag_by::{Backend, Change, DeviceId, Mark, Move, Pin, Place, Record};
use mag_mortar::{AGING_SECONDS, Pool};

/// A fast CUDA card of 16 GiB, a ROCm card of 32 and an Apple GPU of 24, all on members of the
/// house: `journeys.rs`' pool.
fn three_cards() -> Pool {
    Pool::new(
        vec![member("a", Owner), member("b", Owner), member("c", Owner)],
        vec![
            offer(
                device("a", 0),
                Backend::Cuda,
                16,
                &[("u", 0.010), ("r", 0.010)],
            ),
            offer(
                device("b", 0),
                Backend::Rocm,
                32,
                &[("u", 0.020), ("r", 0.015)],
            ),
            offer(
                device("c", 0),
                Backend::Mlx,
                24,
                &[("u", 0.030), ("r", 0.030)],
            ),
        ],
    )
}

/// One replicable part of 17 GiB, `r`: too large for a's card, so its copies go on b and c.
fn wants_everything(name: &str, priority: u32) -> mag_by::Graph {
    job(
        name,
        priority,
        vec![input("items", Outside)],
        vec![part("r", "r", Mark::Replicable, 17)],
        vec![edge("items", Some("r"))],
    )
}

fn copies(on: &[(&str, u32)]) -> Vec<Place> {
    vec![Place::Copies(
        on.iter().map(|&(m, i)| device(m, i)).collect(),
    )]
}

fn squeezes(r: &Record) -> Vec<usize> {
    (0..r.candidates.len())
        .filter(|&c| (r.candidates[c].moves.iter()).any(|m| matches!(m, Move::Squeeze { .. })))
        .collect()
}

/// `blocker`, with no end, on b and c; `low` arrives at 1 s and wants the same devices.
fn behind_a_holder_with_no_end() -> (Pool, Record) {
    let mut pool = three_cards();
    pool.submit(wants_everything("blocker", 1), Stamp::default(), 0.0)
        .unwrap();
    assert_eq!(
        pool.arrangement("blocker").unwrap().places,
        copies(&[("b", 0), ("c", 0)])
    );
    let r = pool
        .submit(wants_everything("low", 1), Stamp::default(), 1.0)
        .unwrap()
        .clone();
    (pool, r)
}

#[test]
fn a_squeeze_is_taken_once_the_waiting_job_s_aged_priority_pays_its_charge() {
    // The charge, by hand. Taking copies off restarts every runner of the job, so a step is lost
    // in flight on each member it runs on now: half a step of `r` on b (0.015 s) and on c
    // (0.030 s), 0.0225 s. Nothing is fetched and no step had run, so that is its stop.
    let stop = 0.015 / 2.0 + 0.030 / 2.0;
    // `blocker` alone runs at 1 / 0.015 + 1 / 0.030 = 100 items a second, its best alone. Taking
    // b leaves it c's 33.3, charged its stop as a share of the aging time, and gives `low` b's
    // 66.7; taking c, the other way round.
    let charged = 1.0 - stop / AGING_SECONDS;
    let take_b = |p: f64| (100.0 / 3.0) / 100.0 * charged + p * (200.0 / 3.0) / 100.0;
    let take_c = |p: f64| (200.0 / 3.0) / 100.0 * charged + p * (100.0 / 3.0) / 100.0;

    // At its arrival `low` has waited nothing: both squeezes are listed, and neither beats
    // leaving things as they are, `blocker` at its best: 1.
    let (mut pool, r) = behind_a_holder_with_no_end();
    let listed = squeezes(&r);
    assert_eq!(listed.len(), 2, "{r:#?}");
    let scores: Vec<f64> = listed
        .iter()
        .map(|&c| r.candidates[c].score.unwrap())
        .collect();
    assert!((scores[0] - take_b(1.0)).abs() < 1e-12, "{scores:?}");
    assert!((scores[1] - take_c(1.0)).abs() < 1e-12, "{scores:?}");
    assert!(take_b(1.0) < 1.0 && take_c(1.0) < 1.0);
    assert_eq!(r.chosen.map(|c| r.candidates[c].moves[0].clone()), None);

    // A second on, `low` weighs 1 + 1 / 60: taking b now beats leaving things and taking c.
    let r = pool.apply(Change::Tick, 2.0).unwrap().clone();
    let p = 1.0 + 1.0 / AGING_SECONDS;
    let c = &r.candidates[r.chosen.expect("a squeeze is chosen")];
    assert_eq!(
        c.moves,
        [
            Move::Fit,
            Move::Squeeze {
                taken: vec![("r".into(), device("b", 0))]
            }
        ]
    );
    assert!((c.score.unwrap() - take_b(p)).abs() < 1e-12);
    assert!(take_b(p) > take_c(p) && take_b(p) > 1.0);
    // Its record: the stop is the steps in flight, and nothing else.
    let m = &c.moved[0];
    assert_eq!(m.job, "blocker");
    assert_eq!(m.fetch_seconds, 0.0);
    assert_eq!(m.rerun_seconds, 0.0);
    assert!((m.in_flight_seconds - stop).abs() < 1e-15);
    assert!((m.stop_seconds - stop).abs() < 1e-15);
    assert_eq!(m.trial_seconds, None);
    // Nothing stops: `blocker` keeps running on c, and `low` runs on b.
    assert_eq!(
        pool.arrangement("blocker").unwrap().places,
        copies(&[("c", 0)])
    );
    assert_eq!(pool.arrangement("low").unwrap().places, copies(&[("b", 0)]));
}

#[test]
fn after_a_squeeze_for_a_job_with_no_end_nothing_changes_over_many_ticks() {
    let (mut pool, _) = behind_a_holder_with_no_end();
    pool.apply(Change::Tick, 2.0).unwrap();
    let blocker = pool.arrangement("blocker").unwrap().clone();
    let low = pool.arrangement("low").unwrap().clone();
    assert_eq!(blocker.places, copies(&[("c", 0)]));
    // Both run, neither waits, and nothing takes back what the squeeze took.
    for k in 1..=1000 {
        let r = pool.apply(Change::Tick, 2.0 + 10.0 * k as f64).unwrap();
        assert_eq!(r.chosen, None);
        assert!(squeezes(r).is_empty());
    }
    assert_eq!(pool.arrangement("blocker"), Some(&blocker));
    assert_eq!(pool.arrangement("low"), Some(&low));
}

#[test]
fn no_squeeze_is_listed_where_the_waiting_job_fits_beside_the_holder() {
    // `blocker` leaves 15 GiB free on b and 7 on c: an atomic job of 4 GiB fits beside it on
    // either, and on a's card, so it never needs a squeeze, however long it would wait.
    let mut pool = three_cards();
    pool.submit(wants_everything("blocker", 1), Stamp::default(), 0.0)
        .unwrap();
    let small = job(
        "small",
        1,
        vec![],
        vec![part("p", "u", Mark::Atomic, 4)],
        vec![],
    );
    let r = pool.submit(small, Stamp::default(), 1.0).unwrap().clone();
    assert!(squeezes(&r).is_empty(), "{r:#?}");
    assert!(!matches!(
        pool.arrangement("small").unwrap().places[0],
        Place::Waiting
    ));
}

#[test]
fn no_job_with_an_end_is_squeezed_at_any_wait() {
    // `blocker` has an end: `low` waits for it, however long, and no candidate squeezes it.
    let mut pool = three_cards();
    pool.apply(submit_items(wants_everything("blocker", 1), 1000), 0.0)
        .unwrap();
    let r = pool
        .submit(wants_everything("low", 1), Stamp::default(), 1.0)
        .unwrap();
    assert!(squeezes(r).is_empty());
    for at in [2.0, 60.0, 3600.0, 1e6] {
        let r = pool.apply(Change::Tick, at).unwrap();
        assert!(squeezes(r).is_empty(), "{r:#?}");
        assert_eq!(r.chosen, None);
    }
    assert_eq!(pool.arrangement("low").unwrap().places, [Place::Waiting]);
}

#[test]
fn a_squeeze_never_leaves_a_part_without_a_copy() {
    // `blocker` has copies on b and c, and `low` may use both: taking both would leave `r` none,
    // so the sets are b alone and c alone.
    let (_, r) = behind_a_holder_with_no_end();
    for c in squeezes(&r) {
        let held = &r.candidates[c].arrangements[1];
        assert_eq!(held.job, "blocker");
        assert!(matches!(&held.places[0], Place::Copies(on) if on.len() == 1));
    }
    // A holder with a single copy has nothing to give up: `blocker` on b's card alone, the
    // other two too small for it, is never squeezed. From loop 13 a last copy is no longer the
    // end of the matter: once `low` clears the bar, it stops `blocker` (`stops.rs`).
    let mut pool = Pool::new(
        vec![member("a", Owner), member("b", Owner)],
        vec![
            offer(device("a", 0), Backend::Cuda, 16, &[("r", 0.010)]),
            offer(device("b", 0), Backend::Rocm, 32, &[("r", 0.015)]),
        ],
    );
    pool.submit(wants_everything("blocker", 1), Stamp::default(), 0.0)
        .unwrap();
    assert_eq!(
        pool.arrangement("blocker").unwrap().places,
        copies(&[("b", 0)])
    );
    pool.submit(wants_everything("low", 1), Stamp::default(), 1.0)
        .unwrap();
    for at in [2.0, 3600.0] {
        let r = pool.apply(Change::Tick, at).unwrap();
        assert!(squeezes(r).is_empty(), "{r:#?}");
    }
    assert!(matches!(
        pool.arrangement("low").unwrap().places[0],
        Place::Copies(_)
    ));
    assert_eq!(
        pool.arrangement("blocker").unwrap().places,
        [Place::Waiting]
    );
    let last = &pool.ledger().entries.last().unwrap().record;
    let chosen = &last.candidates[last.chosen.unwrap()];
    assert!(chosen.moves.contains(&Move::Stop), "{last:#?}");
}

#[test]
fn a_squeeze_takes_only_the_devices_the_waiting_job_is_placed_on() {
    // Three cards of 32 GiB, `blocker` with a copy on each. An atomic job of 20 GiB goes on one
    // device: of the 6 sets that keep a copy, only the 3 single devices are listed, each with the
    // job on the device taken.
    let mut pool = Pool::new(
        vec![member("a", Owner), member("b", Owner), member("c", Owner)],
        ["a", "b", "c"]
            .into_iter()
            .map(|m| offer(device(m, 0), Backend::Cuda, 32, &[("r", 0.01), ("u", 0.01)]))
            .collect(),
    );
    pool.submit(wants_everything("blocker", 1), Stamp::default(), 0.0)
        .unwrap();
    let wide = job(
        "wide",
        1,
        vec![],
        vec![part("p", "u", Mark::Atomic, 20)],
        vec![],
    );
    let r = pool.submit(wide, Stamp::default(), 1.0).unwrap();
    let listed = squeezes(r);
    assert_eq!(listed.len(), 3, "{r:#?}");
    for c in listed {
        let c = &r.candidates[c];
        let Move::Squeeze { taken } = &c.moves[1] else {
            panic!("{c:#?}")
        };
        assert_eq!(taken.len(), 1);
        assert_eq!(c.arrangements[0].places, [Place::On(taken[0].1.clone())]);
    }
}

/// J14's first test, `blocker` with no end: at `high`'s arrival both wait, and the higher
/// priority squeezes `blocker` first.
#[test]
fn j14_twin_of_two_jobs_the_higher_priority_squeezes_first() {
    let (mut pool, _) = behind_a_holder_with_no_end();
    let r = pool
        .submit(wants_everything("high", 2), Stamp::default(), 2.0)
        .unwrap()
        .clone();
    let c = &r.candidates[r.chosen.expect("a squeeze is chosen")];
    assert!(matches!(c.moves[2], Move::Squeeze { .. }), "{c:#?}");
    assert_eq!(
        pool.arrangement("high").unwrap().places,
        copies(&[("b", 0)])
    );
    assert_eq!(pool.arrangement("low").unwrap().places, [Place::Waiting]);
    assert_eq!(
        pool.arrangement("blocker").unwrap().places,
        copies(&[("c", 0)])
    );
}

/// J14's third test, `blocker` with no end: the order is taken at the first run where a squeeze
/// pays, which is `new`'s arrival; `old`, of priority 1 that has waited 300 s, weighs 6 against
/// `new`'s 2, and goes first. (J14's second test asks the same order at a later time, which this
/// pool never reaches with both waiting.)
#[test]
fn j14_twin_a_waiting_job_s_aged_priority_squeezes_before_a_newer_higher_one() {
    let mut pool = three_cards();
    pool.submit(wants_everything("blocker", 1), Stamp::default(), 0.0)
        .unwrap();
    pool.submit(wants_everything("old", 1), Stamp::default(), 0.0)
        .unwrap();
    assert_eq!(pool.arrangement("old").unwrap().places, [Place::Waiting]);
    pool.submit(wants_everything("new", 2), Stamp::default(), 300.0)
        .unwrap();
    assert_eq!(pool.arrangement("old").unwrap().places, copies(&[("b", 0)]));
    assert_eq!(pool.arrangement("new").unwrap().places, [Place::Waiting]);
}

/// A pool of `n` cards of `gib` GiB, one a member, `m1` to `mn`.
fn cards(n: u32, gib: u64) -> Pool {
    let names: Vec<String> = (1..=n).map(|k| format!("m{k}")).collect();
    Pool::new(
        names.iter().map(|m| member(m, Owner)).collect(),
        (names.iter())
            .map(|m| {
                offer(
                    device(m, 0),
                    Backend::Cuda,
                    gib,
                    &[("r", 0.01), ("u", 0.01)],
                )
            })
            .collect(),
    )
}

#[test]
fn a_device_holding_a_part_s_last_copy_is_never_taken() {
    // `holder` has `a` on all 9 cards, and `b1` to `b8` each with its one copy pinned to cards 1
    // to 8. `big` fits a card only once 32 GiB are free there, which only taking `a` off card 9
    // gives. Its placements are each card alone; cards 1 to 8 hold a part's last copy, so only
    // card 9 is a set the holder may give up, and the one squeeze listed.
    let mut pool = cards(9, 32);
    let mut parts = vec![part("a", "r", Mark::Replicable, 10)];
    let mut edges = vec![edge("items", Some("a"))];
    for k in 1..=8 {
        parts.push(pinned(
            part(&format!("b{k}"), "r", Mark::Replicable, 10),
            Pin::Member(format!("m{k}")),
        ));
        edges.push(edge("items", Some(&format!("b{k}"))));
    }
    let holder = job("holder", 1, vec![input("items", Outside)], parts, edges);
    pool.submit(holder, Stamp::default(), 0.0).unwrap();
    let held = pool.arrangement("holder").unwrap().places.clone();
    assert!(
        matches!(&held[0], Place::Copies(on) if on.len() == 9),
        "{held:?}"
    );
    for (k, place) in held[1..].iter().enumerate() {
        assert_eq!(
            place,
            &Place::Copies(vec![device(&format!("m{}", k + 1), 0)])
        );
    }
    let big = job(
        "big",
        5,
        vec![],
        vec![part("p", "u", Mark::Atomic, 25)],
        vec![],
    );
    let r = pool.submit(big, Stamp::default(), 1.0).unwrap().clone();
    let listed = squeezes(&r);
    assert_eq!(listed.len(), 1, "{r:#?}");
    let c = &r.candidates[listed[0]];
    assert_eq!(
        c.moves[1],
        Move::Squeeze {
            taken: vec![("a".into(), device("m9", 0))]
        }
    );
    assert_eq!(r.chosen, Some(listed[0]));
    assert_eq!(
        pool.arrangement("big").unwrap().places,
        [Place::On(device("m9", 0))]
    );
}

#[test]
fn two_holders_may_be_squeezed_in_one_candidate() {
    // `h1` and `h2`, 8 GiB each, are stamped to `m1`'s card of 16 GiB and a card of their own,
    // `m2`'s and `m3`'s: they share `m1`, which they fill. `pinned`, of 16 GiB, may go only on
    // `m1`: one squeeze frees 8 GiB, too little; both together free the card, and both are made
    // before it is placed.
    let mut pool = cards(3, 16);
    for (h, own) in [("h1", "m2"), ("h2", "m3")] {
        let g = job(
            h,
            1,
            vec![input("items", Outside)],
            vec![part("r", "r", Mark::Replicable, 8)],
            vec![edge("items", Some("r"))],
        );
        let stamp = Stamp {
            devices: Some(vec![device("m1", 0), device(own, 0)]),
            ..Stamp::default()
        };
        pool.submit(g, stamp, 0.0).unwrap();
        assert_eq!(
            pool.arrangement(h).unwrap().places,
            copies(&[("m1", 0), (own, 0)])
        );
    }
    let p = job(
        "pinned",
        5,
        vec![],
        vec![pinned(
            part("p", "u", Mark::Atomic, 16),
            Pin::Member("m1".into()),
        )],
        vec![],
    );
    let r = pool.submit(p, Stamp::default(), 1.0).unwrap().clone();
    let c = &r.candidates[r.chosen.expect("both are squeezed")];
    let taken = vec![("r".to_string(), device("m1", 0))];
    assert_eq!(
        c.moves,
        [
            Move::Fit,
            Move::Squeeze {
                taken: taken.clone()
            },
            Move::Squeeze { taken }
        ]
    );
    assert_eq!(
        pool.arrangement("pinned").unwrap().places,
        [Place::On(device("m1", 0))]
    );
    for (h, own) in [("h1", "m2"), ("h2", "m3")] {
        assert_eq!(pool.arrangement(h).unwrap().places, copies(&[(own, 0)]));
    }
    // One squeeze alone was listed and removed: 8 GiB do not hold `pinned`.
    assert!(r.candidates.iter().any(|c| {
        c.removed.is_some()
            && c.moves
                .iter()
                .filter(|m| matches!(m, Move::Squeeze { .. }))
                .count()
                == 1
    }));
}

/// `blocker`, with no end, squeezed off b for `low`, which has an end: a tick a second after
/// `low` arrives, as in the first test.
fn squeezed_for_a_job_with_an_end() -> Pool {
    let mut pool = three_cards();
    pool.submit(wants_everything("blocker", 1), Stamp::default(), 0.0)
        .unwrap();
    pool.apply(submit_items(wants_everything("low", 1), 1000), 1.0)
        .unwrap();
    let r = pool.apply(Change::Tick, 2.0).unwrap().clone();
    let c = &r.candidates[r.chosen.expect("a squeeze is chosen")];
    assert!(matches!(c.moves[1], Move::Squeeze { .. }), "{c:#?}");
    assert_eq!(
        pool.arrangement("blocker").unwrap().places,
        copies(&[("c", 0)])
    );
    pool
}

#[test]
fn a_job_with_no_end_squeezed_for_one_with_an_end_spreads_back_when_it_ends() {
    // The squeeze's price, b and c each losing half a step: 0.0225 s. When `low` ends, b is
    // freed, no job holds it and none waits: `blocker` spreads back, priced as any move: half a
    // step lost on c, where it runs, 0.015 s, nothing fetched. It scores its rate of 100 a
    // second, its best alone, times 1 − 0.015 / 60, against 1 / 3 for staying on c.
    let mut pool = squeezed_for_a_job_with_an_end();
    let r = pool.end("low", 10.0).unwrap().clone();
    let c = &r.candidates[r.chosen.expect("a spread is chosen")];
    assert_eq!(c.moves, [Move::Spread]);
    let m = &c.moved[0];
    assert_eq!(m.job, "blocker");
    assert_eq!(m.items_left, 0);
    assert_eq!(m.fetch_seconds, 0.0);
    // A part in copies has no edge to or from another part (loop 9): a copy begins no crossing.
    assert_eq!(m.crossing_begins_seconds, 0.0);
    assert!((m.stop_seconds - 0.015).abs() < 1e-15);
    assert_eq!(m.trial_seconds, None);
    assert!((c.score.unwrap() - (1.0 - 0.015 / AGING_SECONDS)).abs() < 1e-12);
    assert_eq!(
        pool.arrangement("blocker").unwrap().places,
        copies(&[("b", 0), ("c", 0)])
    );
}

#[test]
fn a_device_freed_goes_to_a_waiting_job_that_may_use_it_and_nothing_is_squeezed_after() {
    // `third` waits for the same devices when `low` ends: b goes to it, not back to `blocker`,
    // and the next tick squeezes nothing.
    let mut pool = squeezed_for_a_job_with_an_end();
    pool.apply(submit_items(wants_everything("third", 1), 1000), 3.0)
        .unwrap();
    assert_eq!(pool.arrangement("third").unwrap().places, [Place::Waiting]);
    let r = pool.end("low", 10.0).unwrap().clone();
    assert!(
        r.candidates
            .iter()
            .all(|c| !c.moves.contains(&Move::Spread)),
        "{r:#?}"
    );
    assert_eq!(
        pool.arrangement("third").unwrap().places,
        copies(&[("b", 0)])
    );
    assert_eq!(
        pool.arrangement("blocker").unwrap().places,
        copies(&[("c", 0)])
    );
    let r = pool.apply(Change::Tick, 11.0).unwrap();
    assert!(squeezes(r).is_empty());
    assert_eq!(r.chosen, None);
}

#[test]
fn a_spread_copy_slower_than_its_stated_cost_is_not_moved_back() {
    // `blocker` spreads back onto b, then b's steps of `r` take 0.15 s, 10 times its stated
    // 0.015. The pool records the measure; nothing moves the copy back, since a job with no end
    // runs on no trial and no change weighs a running job's move off a device. By the rate model
    // at the measured cost the job runs at 1 / 0.15 + 1 / 0.030 = 40 items a second, above the
    // 33.3 it had on c alone: a copy slower than predicted adds less, never takes away.
    let mut pool = squeezed_for_a_job_with_an_end();
    pool.end("low", 10.0).unwrap();
    let spread = pool.arrangement("blocker").unwrap().clone();
    assert_eq!(spread.places, copies(&[("b", 0), ("c", 0)]));
    let arrangement = pool.arranged("blocker").unwrap();
    for item in 0..20 {
        pool.apply(
            Change::Step {
                job: "blocker".into(),
                part: "r".into(),
                item,
                device: device("b", 0),
                arrangement,
                seconds: 0.15,
                settled: true,
                copy: 0,
                sent: 0,
                version: 0,
                seed: None,
                took: vec![],
            },
            11.0,
        )
        .unwrap();
    }
    let on_b = (pool.measured().into_iter())
        .find(|m| m.device == device("b", 0))
        .unwrap();
    // The mean of 20 steps of 0.15 s, summed: within a rounding of 0.15.
    assert_eq!(on_b.count, 20);
    assert!((on_b.mean_seconds - 0.15).abs() < 1e-15, "{on_b:?}");
    for k in 1..=100 {
        let r = pool.apply(Change::Tick, 11.0 + 10.0 * k as f64).unwrap();
        assert_eq!(r.chosen, None);
    }
    assert_eq!(pool.arrangement("blocker"), Some(&spread));
}

/// Two cards of 16 GiB, `m1` filled by `x` and `y`, 8 GiB each, pinned there and handed their
/// items; `z`, a replicable job of 8 GiB, on `m2` alone, with an end or not as `items` says.
/// `y` ends: `m1` has 8 GiB free and `x` still on it. The record of that end.
fn beside_a_job_that_stays(items: Option<u64>) -> Record {
    let mut pool = cards(2, 16);
    for name in ["x", "y"] {
        let g = job(
            name,
            1,
            vec![input("items", Owner)],
            vec![pinned(
                part("p", "u", Mark::Atomic, 8),
                Pin::Member("m1".into()),
            )],
            vec![edge("items", Some("p"))],
        );
        pool.apply(submit_items(g, 1000), 0.0).unwrap();
    }
    let z = job(
        "z",
        1,
        vec![input("items", Outside)],
        vec![part("r", "r", Mark::Replicable, 8)],
        vec![edge("items", Some("r"))],
    );
    match items {
        Some(n) => pool.apply(submit_items(z, n), 1.0).unwrap(),
        None => pool.submit(z, Stamp::default(), 1.0).unwrap(),
    };
    assert_eq!(pool.arrangement("z").unwrap().places, copies(&[("m2", 0)]));
    let r = pool.end("y", 10.0).unwrap().clone();
    assert_eq!(
        pool.arrangement("x").unwrap().places,
        [Place::On(device("m1", 0))]
    );
    r
}

#[test]
fn a_job_with_no_end_does_not_spread_onto_a_device_another_job_still_holds() {
    // With an end, `z`'s spread onto `m1` beside `x` is weighed: the device has room for it.
    let with_end = beside_a_job_that_stays(Some(1000));
    assert!(
        (with_end.candidates.iter()).any(|c| c.moves.contains(&Move::Spread)),
        "{with_end:#?}"
    );
    // With none, `m1` is not free for it while `x` holds it: no spread is listed.
    let no_end = beside_a_job_that_stays(None);
    assert!(
        (no_end.candidates.iter()).all(|c| !c.moves.contains(&Move::Spread)),
        "{no_end:#?}"
    );
}

#[test]
fn a_holder_s_devices_no_waiting_job_is_placed_on_are_not_taken() {
    // `h`, with no end, has a copy of 8 GiB on each of nine cards of 16 GiB. `w`, 16 GiB pinned
    // to `m9`, is placed only on `m9`: 1 set, listed.
    let mut pool = cards(9, 16);
    let h = job(
        "h",
        1,
        vec![input("items", Outside)],
        vec![part("r", "r", Mark::Replicable, 8)],
        vec![edge("items", Some("r"))],
    );
    pool.submit(h, Stamp::default(), 0.0).unwrap();
    let all: Vec<(String, u32)> = (1..=9).map(|k| (format!("m{k}"), 0)).collect();
    let all: Vec<(&str, u32)> = all.iter().map(|(m, i)| (m.as_str(), *i)).collect();
    assert_eq!(pool.arrangement("h").unwrap().places, copies(&all));
    let w = job(
        "w",
        1,
        vec![input("items", Owner)],
        vec![pinned(
            part("p", "u", Mark::Atomic, 16),
            Pin::Member("m9".into()),
        )],
        vec![edge("items", Some("p"))],
    );
    let r = pool.apply(submit_items(w, 1000), 1.0).unwrap().clone();
    let listed = squeezes(&r);
    assert_eq!(listed.len(), 1, "{r:#?}");
    let c = &r.candidates[listed[0]];
    assert!(c.moves.contains(&Move::Squeeze {
        taken: vec![("r".into(), device("m9", 0))]
    }));
}

#[test]
fn a_waiting_job_in_copies_has_a_set_for_each_device_its_copies_may_take() {
    // Nine cards of 16 GiB: three CUDA, two each of ROCm, Flex and MLX. `h`, with no end, has
    // four replicable parts of 4 GiB, each pinned to a backend, so a copy of one on each card.
    // `w`, with no end, needs a whole card for a copy and may use all nine. Its sets are each card
    // alone (loop 12): 9 squeezes listed, each keeping each part a copy, and `w` placed by one.
    // In loop 11 its sets were counted as 2^9 − 1 = 511, past the bound, so each card alone too;
    // in loop 10 none was listed, though 188 of the 511 kept each part a copy.
    let names: Vec<(String, Backend)> = [
        (Backend::Cuda, 3),
        (Backend::Rocm, 2),
        (Backend::Flex, 2),
        (Backend::Mlx, 2),
    ]
    .into_iter()
    .flat_map(|(b, n)| (0..n).map(move |k| (format!("{b:?}{k}").to_lowercase(), b)))
    .collect();
    let mut pool = Pool::new(
        names.iter().map(|(m, _)| member(m, Owner)).collect(),
        (names.iter())
            .map(|(m, b)| offer(device(m, 0), *b, 16, &[("r", 0.01)]))
            .collect(),
    );
    let backends = [Backend::Cuda, Backend::Rocm, Backend::Flex, Backend::Mlx];
    let h = job(
        "h",
        1,
        vec![input("items", Outside)],
        (backends.iter().enumerate())
            .map(|(k, b)| {
                pinned(
                    part(&format!("r{k}"), "r", Mark::Replicable, 4),
                    Pin::Backend(*b),
                )
            })
            .collect(),
        (0..backends.len())
            .flat_map(|k| {
                [
                    edge("items", Some(&format!("r{k}"))),
                    edge(&format!("r{k}"), None),
                ]
            })
            .collect(),
    );
    pool.submit(h, Stamp::default(), 0.0).unwrap();
    let held = pool.arrangement("h").unwrap().places.clone();
    for (k, b) in backends.iter().enumerate() {
        let on: Vec<DeviceId> = (names.iter())
            .filter(|(_, nb)| nb == b)
            .map(|(m, _)| device(m, 0))
            .collect();
        assert_eq!(held[k], Place::Copies(on));
    }
    let w = job(
        "w",
        1,
        vec![input("items", Outside)],
        vec![part("c", "r", Mark::Replicable, 16)],
        vec![edge("items", Some("c"))],
    );
    let r = pool.submit(w, Stamp::default(), 1.0).unwrap().clone();
    let listed = squeezes(&r);
    assert_eq!(listed.len(), 9, "{r:#?}");
    for c in listed {
        let taken = (r.candidates[c].moves.iter()).find_map(|m| match m {
            Move::Squeeze { taken } => Some(taken),
            _ => None,
        });
        assert_eq!(taken.unwrap().len(), 1, "one device a set");
    }
    // Chosen at once: `h` runs at its slowest part's rate, 200 items a second on two cards, and
    // a CUDA card taken leaves its CUDA part two copies, at that rate too; so it loses only the
    // stop, and `w` gains a card.
    let c = &r.candidates[r.chosen.expect("a squeeze is chosen")];
    let taken = (c.moves.iter())
        .find_map(|m| match m {
            Move::Squeeze { taken } => Some(taken),
            _ => None,
        })
        .expect("the chosen candidate squeezes");
    assert_eq!(taken.len(), 1);
    let card = taken[0].1.member.as_str();
    assert!(card.starts_with("cuda"), "{taken:?}");
    assert_eq!(pool.arrangement("w").unwrap().places, copies(&[(card, 0)]));
}

#[test]
fn a_part_with_edges_an_old_ledger_placed_as_copies_is_placed_again_and_never_squeezed() {
    // A ledger an earlier loop wrote, of version 3, holds `chain`, with no end: its replicable
    // part `r`, which feeds `s`, placed as copies on both cards (before loop 9 the loop placed
    // such a part so; it runs on its first copy alone). A pool that takes the ledger up follows
    // it: the jobs are submitted again and placed by this loop, which places `r` on one card. So
    // no pool holds a part in copies that do not share, and the rule that a squeeze or spread of
    // a job with no end takes only a part whose copies share has nothing to act on here.
    let mut old = cards(2, 16);
    let chain = job(
        "chain",
        1,
        vec![input("items", Outside)],
        vec![
            part("r", "r", Mark::Replicable, 4),
            part("s", "u", Mark::Atomic, 4),
        ],
        vec![
            edge("items", Some("r")),
            edge("r", Some("s")),
            edge("s", None),
        ],
    );
    old.submit(chain, Stamp::default(), 0.0).unwrap();
    let mut ledger = old.ledger().clone();
    ledger.written_by = Some("0.0.1+loop.8".into());
    let record = &mut ledger.entries[0].record;
    let c = record.chosen.unwrap();
    record.candidates[c].arrangements[0].places[0] =
        Place::Copies(vec![device("m1", 0), device("m2", 0)]);
    let (mut pool, refused) = Pool::follow(&ledger, "ledger.jsonl.1", 10.0);
    assert!(refused.is_empty(), "{refused:?}");
    let places = pool.arrangement("chain").unwrap().places.clone();
    assert!(matches!(places[0], Place::On(_)), "{places:?}");
    // A job that needs a whole card waits beside it, and nothing is squeezed for it.
    let w = job(
        "w",
        1,
        vec![input("items", Outside)],
        vec![part("c", "r", Mark::Replicable, 16)],
        vec![edge("items", Some("c"))],
    );
    let r = pool.submit(w, Stamp::default(), 11.0).unwrap();
    assert!(squeezes(r).is_empty(), "{r:#?}");
}

/// A job that needs two whole cards of 16 GiB at once: `p` pinned to `m1`, `q` to `second` or,
/// with none, on any card.
fn needs_two(second: Option<&str>) -> mag_by::Graph {
    let q = part("q", "u", Mark::Atomic, 16);
    job(
        "w",
        1,
        vec![input("items", Owner)],
        vec![
            pinned(part("p", "u", Mark::Atomic, 16), Pin::Member("m1".into())),
            match second {
                Some(m) => pinned(q, Pin::Member(m.into())),
                None => q,
            },
        ],
        vec![
            edge("items", Some("p")),
            edge("p", Some("q")),
            edge("q", None),
        ],
    )
}

/// The squeezes of `r` not removed, each as the devices it takes.
fn takings(r: &Record) -> Vec<Vec<DeviceId>> {
    squeezes(r)
        .into_iter()
        .filter(|&c| r.candidates[c].removed.is_none())
        .map(|c| {
            (r.candidates[c].moves.iter())
                .find_map(|m| match m {
                    Move::Squeeze { taken } => Some(taken.iter().map(|(_, d)| d.clone()).collect()),
                    _ => None,
                })
                .unwrap()
        })
        .collect()
}

#[test]
fn a_job_that_needs_two_cards_is_not_given_one_holding_a_part_s_last_copy() {
    // Nine cards of 16 GiB, `m1` to `m3` CUDA, `m4` to `m9` ROCm. `h`, with no end: `a`, 8 GiB,
    // pinned to CUDA, a copy on each of `m1` to `m3`; and six parts of 8 GiB, each pinned to one
    // ROCm card, its only copy there. `w` needs two cards at once, `p` on `m1`, `q` on any: its
    // placements are `m1` with each other card, 8 sets. Of `m1` with a ROCm card, `h` may give up
    // only `m1`, which frees too little (listed, removed for memory); the pairs with `m2` and
    // `m3` place `w`. In loop 11 the six last copies were left out of the count, and counting
    // them would have passed the bound, each card alone, and `w` would have got none.
    let mut pool = Pool::new(
        (1..=9).map(|k| member(&format!("m{k}"), Owner)).collect(),
        (1..=9)
            .map(|k| {
                let b = if k <= 3 { Backend::Cuda } else { Backend::Rocm };
                offer(
                    device(&format!("m{k}"), 0),
                    b,
                    16,
                    &[("r", 0.01), ("u", 0.01)],
                )
            })
            .collect(),
    );
    let mut parts = vec![pinned(
        part("a", "r", Mark::Replicable, 8),
        Pin::Backend(Backend::Cuda),
    )];
    let mut edges = vec![edge("items", Some("a"))];
    for k in 4..=9 {
        let name = format!("b{k}");
        parts.push(pinned(
            part(&name, "r", Mark::Replicable, 8),
            Pin::Member(format!("m{k}")),
        ));
        edges.push(edge("items", Some(&name)));
    }
    let h = job("h", 1, vec![input("items", Outside)], parts, edges);
    pool.submit(h, Stamp::default(), 0.0).unwrap();
    assert_eq!(
        pool.arrangement("h").unwrap().places[0],
        Place::Copies(vec![device("m1", 0), device("m2", 0), device("m3", 0)])
    );
    let r = pool
        .apply(submit_items(needs_two(None), 1000), 1.0)
        .unwrap()
        .clone();
    // One card alone frees too little for `w` (those candidates are listed, removed for memory):
    // the two pairs with `m1` are the squeezes that place it.
    assert_eq!(
        takings(&r),
        [
            vec![device("m1", 0), device("m2", 0)],
            vec![device("m1", 0), device("m3", 0)]
        ],
        "{r:#?}"
    );
}

#[test]
fn a_job_pinned_to_two_cards_takes_both_at_once() {
    // `h`, with no end, has a copy of 8 GiB on each of nine cards of 16 GiB. `w` needs `m1` and
    // `m2` at once: one placement, 1 set, the pair, and `w` on it. Loop 11 counted the two
    // devices `w` may use, 3 sets, and listed the two alone, removed for memory.
    let mut pool = cards(9, 16);
    let h = job(
        "h",
        1,
        vec![input("items", Outside)],
        vec![part("r", "r", Mark::Replicable, 8)],
        vec![edge("items", Some("r"))],
    );
    pool.submit(h, Stamp::default(), 0.0).unwrap();
    let r = pool
        .apply(submit_items(needs_two(Some("m2")), 1000), 1.0)
        .unwrap()
        .clone();
    assert_eq!(
        takings(&r),
        [vec![device("m1", 0), device("m2", 0)]],
        "{r:#?}"
    );
}

#[test]
fn a_job_that_needs_two_of_nine_cards_is_placed_on_two() {
    // `h`, with no end, has a copy of 8 GiB on each of nine cards of 16 GiB. `w` needs `m1` and
    // any other card at once: 8 placements, each a pair with `m1`, 8 sets, each placing `w`. In
    // loop 11 the nine cards `w` may use passed the bound, each was a set alone, and `w` waited.
    let mut pool = cards(9, 16);
    let h = job(
        "h",
        1,
        vec![input("items", Outside)],
        vec![part("r", "r", Mark::Replicable, 8)],
        vec![edge("items", Some("r"))],
    );
    pool.submit(h, Stamp::default(), 0.0).unwrap();
    let r = pool
        .apply(submit_items(needs_two(None), 1000), 1.0)
        .unwrap()
        .clone();
    let pairs: Vec<Vec<DeviceId>> = (2..=9)
        .map(|k| vec![device("m1", 0), device(&format!("m{k}"), 0)])
        .collect();
    assert_eq!(takings(&r), pairs, "{r:#?}");
    assert!(r.chosen.is_some_and(|c| squeezes(&r).contains(&c)));
    let w = pool.arrangement("w").unwrap().places.clone();
    assert_eq!(w[0], Place::On(device("m1", 0)));
    assert!(matches!(&w[1], Place::On(d) if d.member != "m1"), "{w:?}");
}

/// `h`, with no end and priority 10, with a copy of 8 GiB on each of three cards of 16 GiB; and
/// `w1` and `w2`, of priority 1, each needing a whole card, pinned to `m1` and to `m2`, arriving
/// at 1 s and 2 s.
fn two_starved_behind_one_holder() -> Pool {
    let mut pool = cards(3, 16);
    let h = job(
        "h",
        10,
        vec![input("items", Outside)],
        vec![part("r", "r", Mark::Replicable, 8)],
        vec![edge("items", Some("r"))],
    );
    pool.submit(h, Stamp::default(), 0.0).unwrap();
    for (k, (name, m)) in [("w1", "m1"), ("w2", "m2")].into_iter().enumerate() {
        let w = job(
            name,
            1,
            vec![input("items", Outside)],
            vec![pinned(
                part("p", "u", Mark::Atomic, 16),
                Pin::Member(m.into()),
            )],
            vec![edge("items", Some("p"))],
        );
        pool.submit(w, Stamp::default(), 1.0 + k as f64).unwrap();
    }
    pool
}

#[test]
fn two_starved_jobs_that_want_different_devices_of_one_holder_are_served_one_a_run() {
    // Taking a card costs `h` a third of its rate, 10 / 3 of score, so neither waiting job pays
    // it before its aged priority passes 10 / 3: after about 140 s. At 200 s both pay, and both
    // are starved, but each set of `h`'s is one job's placement, so one candidate serves one of
    // them: `w1` first, aged a second more. The next run serves `w2`.
    let mut pool = two_starved_behind_one_holder();
    for t in [3.0, 100.0] {
        let r = pool.apply(Change::Tick, t).unwrap().clone();
        assert_eq!(r.chosen.map(|c| r.candidates[c].moves.clone()), None);
    }
    let r = pool.apply(Change::Tick, 200.0).unwrap().clone();
    for c in squeezes(&r) {
        let n = (r.candidates[c].moves.iter())
            .find_map(|m| match m {
                Move::Squeeze { taken } => Some(taken.len()),
                _ => None,
            })
            .unwrap();
        assert_eq!(n, 1, "a set is one job's placement");
    }
    assert_eq!(
        pool.arrangement("w1").unwrap().places,
        [Place::On(device("m1", 0))]
    );
    assert_eq!(pool.arrangement("w2").unwrap().places, [Place::Waiting]);
    pool.apply(Change::Tick, 201.0).unwrap();
    assert_eq!(
        pool.arrangement("w2").unwrap().places,
        [Place::On(device("m2", 0))]
    );
    assert_eq!(pool.arrangement("h").unwrap().places, copies(&[("m3", 0)]));
}

/// The devices `job` holds in `pool`.
fn devices_held(pool: &Pool, job: &str) -> Vec<DeviceId> {
    (pool.arrangement(job).unwrap().places.iter())
        .flat_map(|p| match p {
            Place::On(d) => vec![d.clone()],
            Place::Copies(on) => on.clone(),
            Place::Waiting => Vec::new(),
        })
        .collect()
}

#[test]
fn a_waiting_job_in_copies_is_given_one_device_at_any_priority() {
    // `h`, with no end and priority 1, has a copy of 8 GiB on each of four cards of 16 GiB; `w`,
    // with no end, needs a whole card for each copy and may take any. Each card alone is a set:
    // `w` is given one at arrival, as with priority 4, `h` keeping three copies: 3/4 of its rate,
    // its stop charged, and `w` a quarter of its best at its priority, 0.75 + 4 × 0.25 = 1.75
    // less the charge. In loop 11, at priority 4, the set of three cards scored 0.25 + 4 × 0.75 =
    // 3.25 less the charge and was chosen.
    for priority in [4, 100] {
        let mut pool = cards(4, 16);
        let h = job(
            "h",
            1,
            vec![input("items", Outside)],
            vec![part("r", "r", Mark::Replicable, 8)],
            vec![edge("items", Some("r"))],
        );
        pool.submit(h, Stamp::default(), 0.0).unwrap();
        let w = job(
            "w",
            priority,
            vec![input("items", Outside)],
            vec![part("c", "r", Mark::Replicable, 16)],
            vec![edge("items", Some("c"))],
        );
        let r = pool.submit(w, Stamp::default(), 1.0).unwrap().clone();
        assert_eq!(squeezes(&r).len(), 4, "each card alone");
        let c = &r.candidates[r.chosen.expect("a squeeze is chosen")];
        if priority == 4 {
            let stop = 4.0 * 0.01 / 2.0;
            let want = 0.75 * (1.0 - stop / AGING_SECONDS) + 4.0 * 0.25;
            assert!((c.score.unwrap() - want).abs() < 1e-12, "{:?}", c.score);
        }
        assert_eq!(devices_held(&pool, "w").len(), 1, "priority {priority}");
        assert_eq!(devices_held(&pool, "h").len(), 3);
        // Later runs give `w` nothing more: it is placed, so nothing is squeezed for it.
        for t in [100.0, 1000.0] {
            pool.apply(Change::Tick, t).unwrap();
        }
        assert_eq!(devices_held(&pool, "w").len(), 1);
    }
}

#[test]
fn a_starved_job_behind_one_the_holder_cannot_serve_is_served_in_the_same_run() {
    // Three cards of 16 GiB. `h`, with no end: `a`, 8 GiB, pinned to `m1`, its only copy there;
    // and `b`, 8 GiB, a copy on each card. `w1`, 16 GiB pinned to `m1`, arrives first: `m1` holds
    // `a`'s last copy, so no squeeze frees it, and it waits. `w2`, 16 GiB pinned to `m2`, arrives
    // next: both are starved in that run, and `w2`'s set, `m2`, is listed beside `w1`'s and
    // chosen. `h` runs at its slowest part's rate, `a`'s on one card, so `b` on two loses it only
    // the stop.
    let mut pool = cards(3, 16);
    let h = job(
        "h",
        1,
        vec![input("items", Outside)],
        vec![
            pinned(
                part("a", "r", Mark::Replicable, 8),
                Pin::Member("m1".into()),
            ),
            part("b", "r", Mark::Replicable, 8),
        ],
        vec![edge("items", Some("a")), edge("items", Some("b"))],
    );
    pool.submit(h, Stamp::default(), 0.0).unwrap();
    assert_eq!(
        pool.arrangement("h").unwrap().places,
        [
            Place::Copies(vec![device("m1", 0)]),
            Place::Copies(vec![device("m1", 0), device("m2", 0), device("m3", 0)])
        ]
    );
    for (k, (name, m)) in [("w1", "m1"), ("w2", "m2")].into_iter().enumerate() {
        let w = job(
            name,
            1,
            vec![input("items", Outside)],
            vec![pinned(
                part("p", "u", Mark::Atomic, 16),
                Pin::Member(m.into()),
            )],
            vec![edge("items", Some("p"))],
        );
        pool.submit(w, Stamp::default(), 1.0 + k as f64).unwrap();
    }
    assert_eq!(pool.arrangement("w1").unwrap().places, [Place::Waiting]);
    assert_eq!(
        pool.arrangement("w2").unwrap().places,
        [Place::On(device("m2", 0))]
    );
}

#[test]
fn a_set_with_a_device_holding_a_last_copy_still_frees_its_other_devices() {
    // Nine cards of 16 GiB, as in the test of a job that needs two cards: `h` has `a` on `m1` to
    // `m3` and the last copy of a part on each of `m4` to `m9`. `w`, of priority 4, needs `m1` for
    // `p`, 16 GiB, and `m4` for `q`, 8 GiB, which fits beside the last copy there. Its one
    // placement is the set `m1` and `m4`; `h` gives up `m1` alone, and `w` is placed (`q` shares
    // `m4`'s time with the copy there, so both run at half: 0.5 less the charge, and 4 × 0.5).
    // Were `m4` taken with it, the part there would be left no copy and the set dropped, and `w`
    // would wait.
    let mut pool = Pool::new(
        (1..=9).map(|k| member(&format!("m{k}"), Owner)).collect(),
        (1..=9)
            .map(|k| {
                let b = if k <= 3 { Backend::Cuda } else { Backend::Rocm };
                offer(
                    device(&format!("m{k}"), 0),
                    b,
                    16,
                    &[("r", 0.01), ("u", 0.01)],
                )
            })
            .collect(),
    );
    let mut parts = vec![pinned(
        part("a", "r", Mark::Replicable, 8),
        Pin::Backend(Backend::Cuda),
    )];
    let mut edges = vec![edge("items", Some("a"))];
    for k in 4..=9 {
        let name = format!("b{k}");
        parts.push(pinned(
            part(&name, "r", Mark::Replicable, 8),
            Pin::Member(format!("m{k}")),
        ));
        edges.push(edge("items", Some(&name)));
    }
    let h = job("h", 1, vec![input("items", Outside)], parts, edges);
    pool.submit(h, Stamp::default(), 0.0).unwrap();
    let w = job(
        "w",
        4,
        vec![input("items", Owner)],
        vec![
            pinned(part("p", "u", Mark::Atomic, 16), Pin::Member("m1".into())),
            pinned(part("q", "u", Mark::Atomic, 8), Pin::Member("m4".into())),
        ],
        vec![
            edge("items", Some("p")),
            edge("p", Some("q")),
            edge("q", None),
        ],
    );
    let r = pool.apply(submit_items(w, 1000), 1.0).unwrap().clone();
    assert_eq!(takings(&r), [vec![device("m1", 0)]], "{r:#?}");
    assert_eq!(
        pool.arrangement("w").unwrap().places,
        [Place::On(device("m1", 0)), Place::On(device("m4", 0))]
    );
}

/// `h`, with no end, with a copy of 8 GiB on each of `n` cards of 16 GiB.
fn copies_on_every_card(n: u32) -> Pool {
    let mut pool = cards(n, 16);
    let h = job(
        "h",
        1,
        vec![input("items", Outside)],
        vec![part("r", "r", Mark::Replicable, 8)],
        vec![edge("items", Some("r"))],
    );
    pool.submit(h, Stamp::default(), 0.0).unwrap();
    pool
}

#[test]
fn a_device_where_the_waiting_job_fits_beside_the_holder_is_not_taken() {
    // Two cards. `w`, of priority 4, needs 16 GiB on `m1` and 8 on `m2`, both pinned: its one
    // placement is both cards, but its 8 GiB fit beside `h`'s copy on `m2`, so the set is `m1`
    // alone. Taking both would leave `h` no copy, and the set would be dropped (the reviewing
    // model's finding on the step).
    let mut pool = copies_on_every_card(2);
    let w = job(
        "w",
        4,
        vec![input("items", Owner)],
        vec![
            pinned(part("p", "u", Mark::Atomic, 16), Pin::Member("m1".into())),
            pinned(part("q", "u", Mark::Atomic, 8), Pin::Member("m2".into())),
        ],
        vec![
            edge("items", Some("p")),
            edge("p", Some("q")),
            edge("q", None),
        ],
    );
    let r = pool.apply(submit_items(w, 1000), 1.0).unwrap().clone();
    assert_eq!(takings(&r), [vec![device("m1", 0)]], "{r:#?}");
    assert_eq!(
        pool.arrangement("w").unwrap().places,
        [Place::On(device("m1", 0)), Place::On(device("m2", 0))]
    );
    assert_eq!(pool.arrangement("h").unwrap().places, copies(&[("m2", 0)]));
}

#[test]
fn a_job_with_two_parts_in_copies_is_given_a_device_for_each() {
    // Three cards. `w`, with no end and priority 4, has two replicable parts of 16 GiB, pinned to
    // `m1` and to `m2`: its candidates alone leave both waiting, and its set is one device a part,
    // `m1` and `m2`; `h` keeps `m3`. Each card alone would place one part and leave the other
    // waiting (the reviewing model's finding on the step).
    let mut pool = copies_on_every_card(3);
    let w = job(
        "w",
        4,
        vec![input("items", Outside)],
        vec![
            pinned(
                part("a", "r", Mark::Replicable, 16),
                Pin::Member("m1".into()),
            ),
            pinned(
                part("b", "r", Mark::Replicable, 16),
                Pin::Member("m2".into()),
            ),
        ],
        vec![edge("items", Some("a")), edge("items", Some("b"))],
    );
    let r = pool.submit(w, Stamp::default(), 1.0).unwrap().clone();
    assert_eq!(
        takings(&r),
        [vec![device("m1", 0), device("m2", 0)]],
        "{r:#?}"
    );
    assert_eq!(
        pool.arrangement("w").unwrap().places,
        [
            Place::Copies(vec![device("m1", 0)]),
            Place::Copies(vec![device("m2", 0)])
        ]
    );
    assert_eq!(pool.arrangement("h").unwrap().places, copies(&[("m3", 0)]));
}

#[test]
fn past_the_bound_a_job_s_parts_in_copies_have_each_device_alone() {
    // Nine cards. `w`, with no end, has four replicable parts of 16 GiB, each of which may take
    // any card: one device a part is 9^4 = 6561 choices, past the bound, so its sets are each
    // card alone, 9. Each frees one card, which places one part and leaves three waiting: no
    // squeeze places `w`, and it waits (J14, Unbounded).
    let mut pool = copies_on_every_card(9);
    let w = job(
        "w",
        4,
        vec![input("items", Outside)],
        (0..4)
            .map(|k| part(&format!("c{k}"), "r", Mark::Replicable, 16))
            .collect(),
        (0..4)
            .map(|k| edge("items", Some(&format!("c{k}"))))
            .collect(),
    );
    let r = pool.submit(w, Stamp::default(), 1.0).unwrap().clone();
    assert_eq!(squeezes(&r).len(), 9, "{r:#?}");
    assert!(takings(&r).is_empty());
    assert!(
        pool.arrangement("w")
            .unwrap()
            .places
            .iter()
            .all(|p| *p == Place::Waiting)
    );
}

#[test]
fn a_holder_gives_up_the_rest_of_a_set_where_another_frees_its_last_copy_s_device() {
    // Four cards of 16 GiB, `m1` and `m2` CUDA, `m3` and `m4` ROCm. `h`, with no end: `a`, 8 GiB,
    // pinned to CUDA, a copy on `m1` and `m2`; `b`, 8 GiB, pinned to `m4`, its only copy there.
    // `g`, with no end: `c`, 8 GiB, pinned to ROCm, a copy on `m3` and `m4`. `w`, of priority 4,
    // needs 16 GiB on `m1` and 8 on `m4`: neither fits now, so its set is both. `h` gives up
    // `m1` alone, since `m4` holds `b`'s last copy, and `g` gives up `m4`: in one candidate, `w`
    // is placed, `q` beside `b`. Were `h`'s way the whole set, `b` would be left no copy, the way
    // dropped, and `w` would wait.
    let mut pool = Pool::new(
        (1..=4).map(|k| member(&format!("m{k}"), Owner)).collect(),
        (1..=4)
            .map(|k| {
                let b = if k <= 2 { Backend::Cuda } else { Backend::Rocm };
                offer(
                    device(&format!("m{k}"), 0),
                    b,
                    16,
                    &[("r", 0.01), ("u", 0.01)],
                )
            })
            .collect(),
    );
    let h = job(
        "h",
        1,
        vec![input("items", Outside)],
        vec![
            pinned(
                part("a", "r", Mark::Replicable, 8),
                Pin::Backend(Backend::Cuda),
            ),
            pinned(
                part("b", "r", Mark::Replicable, 8),
                Pin::Member("m4".into()),
            ),
        ],
        vec![edge("items", Some("a")), edge("items", Some("b"))],
    );
    pool.submit(h, Stamp::default(), 0.0).unwrap();
    let g = job(
        "g",
        1,
        vec![input("items", Outside)],
        vec![pinned(
            part("c", "r", Mark::Replicable, 8),
            Pin::Backend(Backend::Rocm),
        )],
        vec![edge("items", Some("c"))],
    );
    pool.submit(g, Stamp::default(), 0.5).unwrap();
    assert_eq!(
        pool.arrangement("g").unwrap().places,
        copies(&[("m3", 0), ("m4", 0)])
    );
    let w = job(
        "w",
        4,
        vec![input("items", Owner)],
        vec![
            pinned(part("p", "u", Mark::Atomic, 16), Pin::Member("m1".into())),
            pinned(part("q", "u", Mark::Atomic, 8), Pin::Member("m4".into())),
        ],
        vec![
            edge("items", Some("p")),
            edge("p", Some("q")),
            edge("q", None),
        ],
    );
    pool.apply(submit_items(w, 1000), 1.0).unwrap();
    assert_eq!(
        pool.arrangement("w").unwrap().places,
        [Place::On(device("m1", 0)), Place::On(device("m4", 0))]
    );
    assert_eq!(
        pool.arrangement("h").unwrap().places,
        [
            Place::Copies(vec![device("m2", 0)]),
            Place::Copies(vec![device("m4", 0)])
        ]
    );
    assert_eq!(pool.arrangement("g").unwrap().places, copies(&[("m3", 0)]));
}

#[test]
fn of_a_part_s_choices_the_one_its_holder_can_free_is_taken() {
    // Three cards of 16 GiB, `m1` and `m2` CUDA, `m3` ROCm. `h`, with no end: `a`, 8 GiB, pinned
    // to `m1`, its only copy there; `c`, 8 GiB, a copy on each card. `w`, with no end and priority
    // 4, has `x`, 16 GiB, pinned to CUDA, and `y`, 16 GiB, pinned to `m3`, both replicable. Its
    // choices are `m1` or `m2` for `x`, with `m3` for `y`. With `m1`, `h` may give up `m3` alone
    // (`m1` holds `a`'s last copy), and `x` does not fit; with `m2`, it gives up both, keeping
    // `c` on `m1`, and `w` is placed (the reviewing model's case on the step).
    let mut pool = Pool::new(
        (1..=3).map(|k| member(&format!("m{k}"), Owner)).collect(),
        (1..=3)
            .map(|k| {
                let b = if k <= 2 { Backend::Cuda } else { Backend::Rocm };
                offer(device(&format!("m{k}"), 0), b, 16, &[("r", 0.01)])
            })
            .collect(),
    );
    let h = job(
        "h",
        1,
        vec![input("items", Outside)],
        vec![
            pinned(
                part("a", "r", Mark::Replicable, 8),
                Pin::Member("m1".into()),
            ),
            part("c", "r", Mark::Replicable, 8),
        ],
        vec![edge("items", Some("a")), edge("items", Some("c"))],
    );
    pool.submit(h, Stamp::default(), 0.0).unwrap();
    assert_eq!(
        pool.arrangement("h").unwrap().places[1],
        Place::Copies(vec![device("m1", 0), device("m2", 0), device("m3", 0)])
    );
    let w = job(
        "w",
        4,
        vec![input("items", Outside)],
        vec![
            pinned(
                part("x", "r", Mark::Replicable, 16),
                Pin::Backend(Backend::Cuda),
            ),
            pinned(
                part("y", "r", Mark::Replicable, 16),
                Pin::Member("m3".into()),
            ),
        ],
        vec![edge("items", Some("x")), edge("items", Some("y"))],
    );
    let r = pool.submit(w, Stamp::default(), 1.0).unwrap().clone();
    assert_eq!(
        takings(&r),
        [vec![device("m2", 0), device("m3", 0)]],
        "{r:#?}"
    );
    assert_eq!(
        pool.arrangement("w").unwrap().places,
        [
            Place::Copies(vec![device("m2", 0)]),
            Place::Copies(vec![device("m3", 0)])
        ]
    );
}

#[test]
fn a_part_in_copies_a_candidate_put_on_free_memory_may_go_elsewhere_for_a_squeeze() {
    // CUDA cards `m1` of 24 GiB, `m2` and `m3` of 16; a ROCm card `m4` of 16. `h`, with no end,
    // has `r` and `s`, 8 GiB each, pinned to CUDA, a copy of each on every CUDA card: 8 GiB free
    // on `m1`. `w`, of priority 4: `z`, 1 GiB, atomic, pinned to ROCm; `x`, 24 GiB, pinned to
    // `m1`; `y`, 8 GiB, pinned to CUDA, `x` and `y` replicable. Its candidates alone put `z` on
    // `m4` and `y` on `m1`'s free 8 GiB, and leave `x` waiting: kept there, `y` and `x` would not
    // fit on `m1` together, whatever is freed. Every part in copies is given a choice of device,
    // so `y` on `m2` (or `m3`) with `x` on `m1` is a set, and `w` is placed (the reviewing model's
    // finding on the step).
    let cuda = |m: &str, gib| offer(device(m, 0), Backend::Cuda, gib, &[("r", 0.01)]);
    let mut pool = Pool::new(
        (1..=4).map(|k| member(&format!("m{k}"), Owner)).collect(),
        vec![
            cuda("m1", 24),
            cuda("m2", 16),
            cuda("m3", 16),
            offer(device("m4", 0), Backend::Rocm, 16, &[("r", 0.01)]),
        ],
    );
    let h = job(
        "h",
        1,
        vec![input("items", Outside)],
        ["r", "s"]
            .iter()
            .map(|n| {
                pinned(
                    part(n, "r", Mark::Replicable, 8),
                    Pin::Backend(Backend::Cuda),
                )
            })
            .collect(),
        vec![edge("items", Some("r")), edge("items", Some("s"))],
    );
    pool.submit(h, Stamp::default(), 0.0).unwrap();
    let on_cuda = vec![device("m1", 0), device("m2", 0), device("m3", 0)];
    assert_eq!(
        pool.arrangement("h").unwrap().places,
        [Place::Copies(on_cuda.clone()), Place::Copies(on_cuda)]
    );
    let w = job(
        "w",
        4,
        vec![input("items", Outside)],
        vec![
            pinned(part("z", "r", Mark::Atomic, 1), Pin::Backend(Backend::Rocm)),
            pinned(
                part("x", "r", Mark::Replicable, 24),
                Pin::Member("m1".into()),
            ),
            pinned(
                part("y", "r", Mark::Replicable, 8),
                Pin::Backend(Backend::Cuda),
            ),
        ],
        vec![
            edge("items", Some("z")),
            edge("items", Some("x")),
            edge("items", Some("y")),
        ],
    );
    let r = pool.submit(w, Stamp::default(), 1.0).unwrap().clone();
    assert!(!takings(&r).is_empty(), "{r:#?}");
    let placed = pool.arrangement("w").unwrap().places.clone();
    assert_eq!(placed[0], Place::On(device("m4", 0)));
    assert_eq!(placed[1], Place::Copies(vec![device("m1", 0)]));
    assert!(
        matches!(&placed[2], Place::Copies(on) if on.len() == 1 && on[0] != device("m1", 0)),
        "{placed:?}"
    );
}

#[test]
fn a_squeeze_that_scores_under_leaving_things_as_they_are_is_not_tried_as_a_share() {
    // As above, `w` at `h`'s priority, 1: taking `h` off `m1` and placing `q` beside it on `m2`
    // scores 0.75 against `h`'s 1 in copies, at the sum. Widened by the estimate's band, the
    // terms there make 1.5: a share within its band, but one that moves a running job, which no
    // trial undoes, and it is not tried.
    let mut pool = copies_on_every_card(2);
    let w = job(
        "w",
        1,
        vec![input("items", Owner)],
        vec![
            pinned(part("p", "u", Mark::Atomic, 16), Pin::Member("m1".into())),
            pinned(part("q", "u", Mark::Atomic, 8), Pin::Member("m2".into())),
        ],
        vec![
            edge("items", Some("p")),
            edge("p", Some("q")),
            edge("q", None),
        ],
    );
    let r = pool.apply(submit_items(w, 1000), 1.0).unwrap().clone();
    assert_eq!(r.chosen, None, "{r:#?}");
    assert_eq!(
        pool.arrangement("h").unwrap().places,
        copies(&[("m1", 0), ("m2", 0)])
    );
}

#[test]
fn a_job_placed_beside_one_its_candidate_squeezes_is_placed_at_the_sum_untried() {
    // As above, `w` squeezes `h` off `m1` and is placed beside it on `m2`, at the sum. `h`'s rate
    // alone was measured where it ran before the squeeze, not where it runs now: the share is
    // not tried against it, and no trial of it ends, at its deadline or ever.
    let mut pool = copies_on_every_card(2);
    let w = job(
        "w",
        4,
        vec![input("items", Owner)],
        vec![
            pinned(part("p", "u", Mark::Atomic, 16), Pin::Member("m1".into())),
            pinned(part("q", "u", Mark::Atomic, 8), Pin::Member("m2".into())),
        ],
        vec![
            edge("items", Some("p")),
            edge("p", Some("q")),
            edge("q", None),
        ],
    );
    pool.apply(submit_items(w, 1000), 1.0).unwrap();
    assert_eq!(pool.arrangement("h").unwrap().places, copies(&[("m2", 0)]));
    let r = pool.apply(Change::Tick, 10_000.0).unwrap().clone();
    assert!(r.trials.is_empty(), "{r:#?}");
}
