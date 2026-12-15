//! Loop 13: a running job with no end is stopped whole for a starved job that no candidate
//! without a stop places, where the waiting job's aged priority is at least `STOP_BAR` times the
//! holder's; a job a stop placed is not stopped itself until its floor has passed. Each test names
//! the rule it checks; the turns are worked on J14's pool with a part only one card holds.

mod common;

use common::*;
use mag_by::{Backend, Change, DeviceId, Mark, Move, Place, Record};
use mag_mortar::{AGING_SECONDS, Pool, STOP_BAR, STOP_FLOOR_TIMES};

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

/// A job whose one part, of 25 GiB, only b's card of 32 holds: as a copy it is its last, so a
/// holder of it can give nothing up, and only a stop places another job of it.
fn only_one_card_holds(name: &str, priority: u32, mark: Mark) -> mag_by::Graph {
    job(
        name,
        priority,
        vec![input("items", Outside)],
        vec![part("r", "r", mark, 25)],
        vec![edge("items", Some("r"))],
    )
}

/// J14's `wants_everything`: one replicable part of 17 GiB, which b's card and c's hold.
fn wants_everything(name: &str, priority: u32) -> mag_by::Graph {
    job(
        name,
        priority,
        vec![input("items", Outside)],
        vec![part("r", "r", Mark::Replicable, 17)],
        vec![edge("items", Some("r"))],
    )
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

/// Whether every part of `job` is placed.
fn runs(pool: &Pool, job: &str) -> bool {
    !pool
        .arrangement(job)
        .unwrap()
        .places
        .contains(&Place::Waiting)
}

/// The jobs the candidate `c` of `r` stops.
fn stopped(r: &Record, c: usize) -> Vec<&str> {
    let c = &r.candidates[c];
    (c.arrangements.iter().zip(&c.moves))
        .filter(|(_, m)| **m == Move::Stop)
        .map(|(a, _)| a.job.as_str())
        .collect()
}

/// The jobs the candidates of `r` not removed stop, each candidate's as one list.
fn stops_listed(r: &Record) -> Vec<Vec<&str>> {
    (0..r.candidates.len())
        .filter(|&c| r.candidates[c].removed.is_none())
        .map(|c| stopped(r, c))
        .filter(|s| !s.is_empty())
        .collect()
}

/// `h`, of priority `holder`, arrives at 0 on the part only one card holds, and `w`, of priority
/// `waiter`, at 1 s; both have no end. The loop then runs on a tick each second to `until`: the
/// times at which the job running changes, and which runs after each.
fn turns(holder: u32, waiter: u32, mark: Mark, until: u32) -> Vec<(u32, &'static str)> {
    let mut pool = three_cards();
    pool.submit(
        only_one_card_holds("h", holder, mark),
        Stamp::default(),
        0.0,
    )
    .unwrap();
    assert!(runs(&pool, "h"));
    pool.submit(
        only_one_card_holds("w", waiter, mark),
        Stamp::default(),
        1.0,
    )
    .unwrap();
    let running = |p: &Pool| match (runs(p, "h"), runs(p, "w")) {
        (true, false) => "h",
        (false, true) => "w",
        other => panic!("both or neither run: {other:?}"),
    };
    let mut seen = vec![(1, running(&pool))];
    for t in 2..=until {
        pool.apply(Change::Tick, f64::from(t)).unwrap();
        if running(&pool) != seen.last().unwrap().1 {
            seen.push((t, running(&pool)));
        }
    }
    seen
}

#[test]
fn two_jobs_of_equal_priority_take_turns_of_the_floor() {
    // Each runs its floor, 60 s, and the other has then waited as long: `p × (1 + 60 / 60)` is
    // twice `p`, the bar.
    assert_eq!(STOP_BAR, 2.0);
    assert_eq!(AGING_SECONDS, 60.0);
    for mark in [Mark::Atomic, Mark::Replicable] {
        assert_eq!(
            turns(1, 1, mark, 250),
            [(1, "h"), (61, "w"), (121, "h"), (181, "w"), (241, "h")]
        );
    }
}

#[test]
fn of_priorities_2_and_1_the_higher_runs_180_s_to_the_lower_s_60() {
    // The lower clears the bar against the higher once `1 × (1 + w / 60) ≥ 4`, at 180 s; it is
    // then stopped as soon as its floor is over, the higher clearing the bar at once.
    for mark in [Mark::Atomic, Mark::Replicable] {
        assert_eq!(
            turns(2, 1, mark, 500),
            [(1, "h"), (181, "w"), (241, "h"), (421, "w"), (481, "h")]
        );
        // Arriving, the higher stops the lower at once: the lower has no floor, since no stop
        // placed it.
        assert_eq!(
            turns(1, 2, mark, 500),
            [(1, "w"), (181, "h"), (241, "w"), (421, "h"), (481, "w")]
        );
    }
}

#[test]
fn j14_a_waiting_job_behind_a_holder_with_no_end_is_placed_within_its_bound() {
    // `60 × max(0, 2q / p − 1)` s for priority p behind q, plus what is left of the holder's
    // floor: none here, since no stop placed the holder.
    for (q, p, bound) in [(1, 1, 60), (2, 1, 180), (3, 1, 300), (4, 1, 420), (1, 2, 0)] {
        let first = turns(q, p, Mark::Atomic, bound + 2)
            .into_iter()
            .find(|&(_, job)| job == "w");
        assert_eq!(first, Some((1 + bound, "w")), "{q}, {p}");
    }
}

#[test]
fn a_job_with_an_end_is_never_stopped() {
    let mut pool = three_cards();
    pool.apply(
        submit_items(only_one_card_holds("h", 1, Mark::Atomic), 1000),
        0.0,
    )
    .unwrap();
    pool.submit(
        only_one_card_holds("w", 100, Mark::Atomic),
        Stamp::default(),
        1.0,
    )
    .unwrap();
    for at in [2.0, 1e6] {
        let r = pool.apply(Change::Tick, at).unwrap();
        assert!(stops_listed(r).is_empty(), "{r:#?}");
    }
    assert!(runs(&pool, "h") && !runs(&pool, "w"));
}

#[test]
fn a_job_a_squeeze_can_place_is_squeezed_for_and_nothing_is_stopped() {
    // J14's pool as it is: `h` has copies on b and c, and gives up one for `w`, at any priority.
    let mut pool = three_cards();
    pool.submit(wants_everything("h", 1), Stamp::default(), 0.0)
        .unwrap();
    let r = pool
        .submit(wants_everything("w", 4), Stamp::default(), 1.0)
        .unwrap()
        .clone();
    let c = r.chosen.unwrap();
    assert!(
        (r.candidates[c].moves.iter()).any(|m| matches!(m, Move::Squeeze { .. })),
        "{r:#?}"
    );
    assert!(stops_listed(&r).is_empty(), "{r:#?}");
    assert!(runs(&pool, "h") && runs(&pool, "w"));
}

#[test]
fn a_job_that_needs_two_cards_each_another_s_last_copy_stops_both_in_one_candidate() {
    let mut pool = cards(2, 32);
    for (h, at) in [("h1", 0.0), ("h2", 1.0)] {
        pool.submit(
            only_one_card_holds(h, 1, Mark::Atomic),
            Stamp::default(),
            at,
        )
        .unwrap();
    }
    assert!(runs(&pool, "h1") && runs(&pool, "h2"));
    // Two parts of 25 GiB in a chain: one on each card, and neither fits beside a holder. The
    // bar is against each holder, and the score weighs `w` against both: 3 over 1 and 1.
    let two = job(
        "w",
        3,
        vec![input("items", Outside)],
        vec![
            part("p", "r", Mark::Atomic, 25),
            part("q", "r", Mark::Atomic, 25),
        ],
        vec![
            edge("items", Some("p")),
            edge("p", Some("q")),
            edge("q", None),
        ],
    );
    let r = pool.submit(two, Stamp::default(), 2.0).unwrap().clone();
    let c = r.chosen.unwrap();
    let mut both = stopped(&r, c);
    both.sort_unstable();
    assert_eq!(both, ["h1", "h2"], "{r:#?}");
    assert!(runs(&pool, "w") && !runs(&pool, "h1") && !runs(&pool, "h2"));
}

#[test]
fn where_stopping_one_holder_places_the_job_no_candidate_stops_two() {
    let mut pool = cards(2, 32);
    for (h, at) in [("h1", 0.0), ("h2", 1.0)] {
        pool.submit(
            only_one_card_holds(h, 1, Mark::Atomic),
            Stamp::default(),
            at,
        )
        .unwrap();
    }
    let r = pool
        .submit(
            only_one_card_holds("w", 2, Mark::Atomic),
            Stamp::default(),
            2.0,
        )
        .unwrap()
        .clone();
    // Each holder's stop is listed alone, and no candidate stops both.
    let mut listed = stops_listed(&r);
    listed.sort_unstable();
    assert_eq!(listed, [vec!["h1"], vec!["h2"]], "{r:#?}");
    assert_eq!(stopped(&r, r.chosen.unwrap()).len(), 1);
    assert!(runs(&pool, "w"));
    assert!(runs(&pool, "h1") != runs(&pool, "h2"));
}

#[test]
fn a_job_a_squeeze_placed_has_no_floor_and_may_be_stopped_at_once() {
    // `w` is placed by a squeeze of `h`'s copy on b; `x`, of twice their priority, arrives the
    // second after, and may stop either: `w` has no floor, since no stop placed it.
    let mut pool = three_cards();
    pool.submit(wants_everything("h", 1), Stamp::default(), 0.0)
        .unwrap();
    pool.submit(wants_everything("w", 1), Stamp::default(), 1.0)
        .unwrap();
    pool.apply(Change::Tick, 2.0).unwrap();
    assert!(runs(&pool, "h") && runs(&pool, "w"));
    let r = pool
        .submit(wants_everything("x", 2), Stamp::default(), 3.0)
        .unwrap()
        .clone();
    let listed = stops_listed(&r);
    assert!(listed.contains(&vec!["w"]), "{r:#?}");
    assert!(listed.contains(&vec!["h"]), "{r:#?}");
}

#[test]
fn a_stop_that_loses_more_than_3_s_gives_the_job_it_places_a_floor_of_20_times_that() {
    // J14's pool with b's card stating 20 s a step of `r`: stopping `h`, a job with no end, loses
    // its step in flight, half a step, 10 s. Its steps run before are not kept: the pool knows
    // no items of a job with no end. `w`, of twice its priority, stops it on arrival and holds b's
    // card for 20 times that, 200 s: past the 180 s at which `h` clears the bar again.
    let mut pool = Pool::new(
        vec![member("a", Owner), member("b", Owner), member("c", Owner)],
        vec![
            offer(device("a", 0), Backend::Cuda, 16, &[("r", 0.010)]),
            offer(device("b", 0), Backend::Rocm, 32, &[("r", 20.0)]),
            offer(device("c", 0), Backend::Mlx, 24, &[("r", 0.030)]),
        ],
    );
    pool.submit(
        only_one_card_holds("h", 1, Mark::Atomic),
        Stamp::default(),
        0.0,
    )
    .unwrap();
    let r = pool
        .submit(
            only_one_card_holds("w", 2, Mark::Atomic),
            Stamp::default(),
            40.0,
        )
        .unwrap()
        .clone();
    let c = &r.candidates[r.chosen.unwrap()];
    assert_eq!(stopped(&r, r.chosen.unwrap()), ["h"]);
    let h = c.moved.iter().find(|m| m.job == "h").unwrap();
    assert_eq!(
        (h.in_flight_seconds, h.rerun_seconds, h.stop_seconds),
        (10.0, 0.0, 10.0)
    );
    // A stopped job gains nothing, by rule.
    assert_eq!(
        (h.rate, h.gain_seconds, h.gain_band_seconds),
        (0.0, 0.0, 0.0)
    );
    let end = 40.0 + STOP_FLOOR_TIMES * h.stop_seconds;
    assert_eq!(end, 240.0);

    // The ledger replays to the same records, and its pool to the same floor.
    let mut again = Pool::replay(pool.ledger()).unwrap();
    for at in [220.0, end - 0.5] {
        let r = pool.apply(Change::Tick, at).unwrap().clone();
        assert_eq!(again.apply(Change::Tick, at).unwrap(), &r);
        assert!(stops_listed(&r).is_empty(), "{at}: {r:#?}");
        assert!(runs(&pool, "w") && !runs(&pool, "h"));
    }
    let r = pool.apply(Change::Tick, end).unwrap().clone();
    assert_eq!(again.apply(Change::Tick, end).unwrap(), &r);
    assert!(runs(&pool, "h") && !runs(&pool, "w"), "{r:#?}");
}

#[test]
fn a_job_stopped_waits_with_its_wait_counted_from_0() {
    let mut pool = three_cards();
    pool.submit(
        only_one_card_holds("h", 1, Mark::Atomic),
        Stamp::default(),
        0.0,
    )
    .unwrap();
    pool.submit(
        only_one_card_holds("w", 2, Mark::Atomic),
        Stamp::default(),
        1.0,
    )
    .unwrap();
    let held: Vec<DeviceId> = vec![device("b", 0)];
    assert_eq!(
        pool.arrangement("w").unwrap().places,
        [Place::On(held[0].clone())]
    );
    let h = (pool.describe().jobs.into_iter())
        .find(|j| j.arrangement.job == "h")
        .unwrap();
    assert_eq!(h.arrangement.places, [Place::Waiting]);
    assert_eq!(h.waited_seconds, 0.0);
}

#[test]
fn a_move_removed_as_too_dear_to_try_does_not_keep_a_stop_from_a_starved_job() {
    // `h`, with no end, on b's card; `f`, with an end, on c's. `w` fits on neither beside them.
    // When a card of 20 GiB joins, moving `f` there would free c's for `w`; but the prediction
    // cannot say the move pays, and with 10 items left a trial's share of them is less than twice
    // the step the move loses, so the candidate is removed as too dear. `w` has then no
    // placement but by a stop, and has waited long enough to clear the bar against `h`.
    let mut pool = Pool::new(
        vec![member("b", Owner), member("c", Owner), member("d", Owner)],
        vec![
            offer(
                device("b", 0),
                Backend::Cuda,
                32,
                &[("r", 0.01), ("u", 0.01)],
            ),
            offer(
                device("c", 0),
                Backend::Cuda,
                32,
                &[("r", 0.01), ("u", 0.01)],
            ),
        ],
    );
    pool.submit(
        only_one_card_holds("h", 1, Mark::Atomic),
        Stamp::default(),
        0.0,
    )
    .unwrap();
    let f = job(
        "f",
        1,
        vec![input("items", Outside)],
        vec![part("p", "u", Mark::Atomic, 18)],
        vec![edge("items", Some("p"))],
    );
    pool.apply(submit_items(f, 10), 0.0).unwrap();
    assert!(runs(&pool, "h") && runs(&pool, "f"));
    pool.submit(
        only_one_card_holds("w", 1, Mark::Atomic),
        Stamp::default(),
        1.0,
    )
    .unwrap();
    assert!(!runs(&pool, "w"));
    let r = pool
        .join(
            Some(member("d", Owner)),
            offer(
                device("d", 0),
                Backend::Cuda,
                20,
                &[("r", 0.01), ("u", 0.01)],
            ),
            70.0,
        )
        .unwrap()
        .clone();
    // The one candidate that places `w` with no stop moves `f` to d's card, and is too dear.
    let placing: Vec<&mag_by::Candidate> = (r.candidates.iter())
        .filter(|c| {
            !c.moves.contains(&Move::Stop)
                && c.arrangements[0].places == [Place::On(device("c", 0))]
                && c.removed
                    != Some(mag_by::Removal::Memory {
                        device: device("c", 0),
                    })
        })
        .collect();
    assert_eq!(placing.len(), 1, "{r:#?}");
    assert_eq!(
        placing[0].removed,
        Some(mag_by::Removal::Trial { job: "f".into() })
    );
    assert_eq!(stopped(&r, r.chosen.unwrap()), ["h"], "{r:#?}");
    assert!(runs(&pool, "w") && runs(&pool, "f") && !runs(&pool, "h"));
}

#[test]
fn a_stop_is_kept_only_for_a_job_that_clears_the_bar_and_is_placed_on_the_holder_s_device() {
    // `w1`, of `h`'s priority, wants b's card; `w2`, of twice it, is pinned to c's, which `x`
    // holds at a priority no one clears. Each is starved, and `w2` clears the bar against `h`, but
    // a stop of `h` would place only `w1`, which does not.
    let mut pool = three_cards();
    pool.submit(
        only_one_card_holds("h", 1, Mark::Atomic),
        Stamp::default(),
        0.0,
    )
    .unwrap();
    let mut x = only_one_card_holds("x", 10, Mark::Atomic);
    x.parts[0].memory_bytes = 20 << 30;
    x.parts[0].pin = Some(mag_by::Pin::Member("c".into()));
    pool.submit(x, Stamp::default(), 0.0).unwrap();
    let mut w2 = only_one_card_holds("w2", 2, Mark::Atomic);
    w2.parts[0].memory_bytes = 20 << 30;
    w2.parts[0].pin = Some(mag_by::Pin::Member("c".into()));
    pool.submit(w2, Stamp::default(), 1.0).unwrap();
    let r = pool
        .submit(
            only_one_card_holds("w1", 1, Mark::Atomic),
            Stamp::default(),
            1.0,
        )
        .unwrap()
        .clone();
    assert!(stops_listed(&r).is_empty(), "{r:#?}");
    assert!(runs(&pool, "h") && runs(&pool, "x"));
    assert!(!runs(&pool, "w1") && !runs(&pool, "w2"));
}

#[test]
fn a_job_a_stop_placed_that_waits_again_loses_its_floor() {
    // `w` stops `h` and is placed with a floor to 61 s; b's card leaves at 5 s and joins again at
    // 6 s, and `w` is placed again, by no stop. `x`, of twice its priority, stops it at once.
    let mut pool = three_cards();
    pool.submit(
        only_one_card_holds("h", 1, Mark::Atomic),
        Stamp::default(),
        0.0,
    )
    .unwrap();
    pool.submit(
        only_one_card_holds("w", 2, Mark::Atomic),
        Stamp::default(),
        1.0,
    )
    .unwrap();
    assert!(runs(&pool, "w"));
    let b = device("b", 0);
    pool.leave(&b, 5.0).unwrap();
    assert!(!runs(&pool, "w") && !runs(&pool, "h"));
    pool.join(
        None,
        offer(b, Backend::Rocm, 32, &[("u", 0.020), ("r", 0.015)]),
        6.0,
    )
    .unwrap();
    assert!(runs(&pool, "w"));
    let r = pool
        .submit(
            only_one_card_holds("x", 4, Mark::Atomic),
            Stamp::default(),
            10.0,
        )
        .unwrap()
        .clone();
    assert_eq!(stopped(&r, r.chosen.unwrap()), ["w"], "{r:#?}");
    assert!(runs(&pool, "x") && !runs(&pool, "w"));
}

#[test]
fn a_job_a_stop_placed_and_placed_again_in_the_run_that_unplaced_it_loses_its_floor() {
    // `w` stops `h` and is placed on b's card with a floor to 61 s. A free card of 32 GiB joins;
    // b's leaves at 5 s and `w` is placed on the new one in that run, by no stop: it has no floor
    // there, and `x`, of twice its priority, stops it at once.
    let mut pool = three_cards();
    pool.submit(
        only_one_card_holds("h", 1, Mark::Atomic),
        Stamp::default(),
        0.0,
    )
    .unwrap();
    pool.submit(
        only_one_card_holds("w", 2, Mark::Atomic),
        Stamp::default(),
        1.0,
    )
    .unwrap();
    pool.end("h", 3.0).unwrap();
    pool.join(
        Some(member("d", Owner)),
        offer(device("d", 0), Backend::Cuda, 32, &[("r", 0.015)]),
        4.0,
    )
    .unwrap();
    assert_eq!(
        pool.arrangement("w").unwrap().places,
        [Place::On(device("b", 0))]
    );
    pool.leave(&device("b", 0), 5.0).unwrap();
    assert_eq!(
        pool.arrangement("w").unwrap().places,
        [Place::On(device("d", 0))]
    );
    let r = pool
        .submit(
            only_one_card_holds("x", 4, Mark::Atomic),
            Stamp::default(),
            10.0,
        )
        .unwrap()
        .clone();
    assert_eq!(stopped(&r, r.chosen.unwrap()), ["w"], "{r:#?}");
    assert!(runs(&pool, "x") && !runs(&pool, "w"));
}
