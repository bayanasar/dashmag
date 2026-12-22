//! M-1's placement lines, on pools of offers written by hand: each test names the journey or the
//! rule it checks.

mod common;

use common::*;
use mag_by::{Backend, Mark, Pin, Place, Removal};
use mag_mortar::Pool;

/// A fast CUDA card, a slower ROCm card and a slower Apple GPU, all on members of the house.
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

#[test]
fn j1_an_atomic_job_lands_on_the_fastest_device_that_holds_it() {
    let mut pool = three_cards();
    let g = job(
        "small",
        1,
        vec![],
        vec![part("p", "u", Mark::Atomic, 8)],
        vec![],
    );
    pool.submit(g, Stamp::default(), 0.0).unwrap();
    assert_eq!(
        pool.arrangement("small").unwrap().places,
        [Place::On(device("a", 0))]
    );
    // Too large for the fastest card: the next fastest that holds it.
    let g = job(
        "large",
        1,
        vec![],
        vec![part("p", "u", Mark::Atomic, 20)],
        vec![],
    );
    pool.submit(g, Stamp::default(), 1.0).unwrap();
    assert_eq!(
        pool.arrangement("large").unwrap().places,
        [Place::On(device("b", 0))]
    );
}

#[test]
fn j1_a_replicable_job_runs_a_copy_on_every_device_that_holds_it() {
    let mut pool = three_cards();
    let g = job(
        "map",
        1,
        vec![input("items", Outside)],
        vec![part("r", "r", Mark::Replicable, 12)],
        vec![edge("items", Some("r"))],
    );
    pool.submit(g, Stamp::default(), 0.0).unwrap();
    assert_eq!(
        pool.arrangement("map").unwrap().places,
        [Place::Copies(vec![
            device("a", 0),
            device("b", 0),
            device("c", 0)
        ])]
    );
    // A copy needing more than the first card holds runs on the other two.
    let mut pool = three_cards();
    let g = job(
        "map",
        1,
        vec![input("items", Outside)],
        vec![part("r", "r", Mark::Replicable, 20)],
        vec![edge("items", Some("r"))],
    );
    pool.submit(g, Stamp::default(), 0.0).unwrap();
    assert_eq!(
        pool.arrangement("map").unwrap().places,
        [Place::Copies(vec![device("b", 0), device("c", 0)])]
    );
}

#[test]
fn j1_copies_go_where_they_fit_beside_what_runs_and_the_rest_is_recorded() {
    // An atomic job of 12 GiB fills the 16 GiB card; a replicable job of 12 GiB a copy then
    // runs on the other two, and the record says why the first was left out.
    let mut pool = three_cards();
    let g = job(
        "first",
        1,
        vec![],
        vec![part("p", "u", Mark::Atomic, 12)],
        vec![],
    );
    pool.submit(g, Stamp::default(), 0.0).unwrap();
    let g = job(
        "map",
        1,
        vec![input("items", Outside)],
        vec![part("r", "r", Mark::Replicable, 12)],
        vec![edge("items", Some("r"))],
    );
    let r = pool.submit(g, Stamp::default(), 1.0).unwrap();
    let chosen = &r.candidates[r.chosen.unwrap()];
    assert!(chosen.left_out.contains(&(
        "r".into(),
        Removal::Memory {
            device: device("a", 0)
        }
    )));
    assert_eq!(
        pool.arrangement("map").unwrap().places,
        [Place::Copies(vec![device("b", 0), device("c", 0)])]
    );
}

#[test]
fn j1_a_copy_and_an_atomic_part_share_two_cards_between_them() {
    let mut pool = Pool::new(
        vec![member("a", Owner), member("b", Owner)],
        vec![
            offer(
                device("a", 0),
                Backend::Cuda,
                16,
                &[("r", 0.01), ("u", 0.01)],
            ),
            offer(
                device("b", 0),
                Backend::Cuda,
                16,
                &[("r", 0.01), ("u", 0.01)],
            ),
        ],
    );
    let g = job(
        "mixed",
        1,
        vec![input("items", Outside)],
        vec![
            part("r", "r", Mark::Replicable, 10),
            part("p", "u", Mark::Atomic, 10),
        ],
        vec![edge("items", Some("r")), edge("items", Some("p"))],
    );
    pool.submit(g, Stamp::default(), 0.0).unwrap();
    assert_eq!(
        pool.arrangement("mixed").unwrap().places,
        [
            Place::Copies(vec![device("b", 0)]),
            Place::On(device("a", 0))
        ]
    );
}

#[test]
fn j13_a_job_pinned_to_a_backend_no_device_offers_waits_until_one_joins() {
    let mut pool = Pool::new(
        vec![member("a", Owner)],
        vec![offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.01)])],
    );
    let g = job(
        "pinned",
        1,
        vec![],
        vec![pinned(
            part("p", "u", Mark::Atomic, 4),
            Pin::Backend(Backend::Mlx),
        )],
        vec![],
    );
    let r = pool.submit(g, Stamp::default(), 0.0).unwrap().clone();
    assert_eq!(r.chosen, None);
    assert_eq!(r.candidates.len(), 1);
    assert_eq!(
        pool.ledger().kept_off("pinned"),
        [Removal::Pin {
            part: "p".into(),
            device: device("a", 0)
        }]
    );
    assert_eq!(pool.arrangement("pinned").unwrap().places, [Place::Waiting]);
    let r = pool
        .join(
            Some(member("c", Owner)),
            offer(device("c", 0), Backend::Mlx, 24, &[("u", 0.03)]),
            5.0,
        )
        .unwrap();
    assert!(r.chosen.is_some());
    assert_eq!(
        pool.arrangement("pinned").unwrap().places,
        [Place::On(device("c", 0))]
    );
}

/// A job that wants every device it can have: copies of 17 GiB, one on each card of 24 and
/// 32 GiB and none on the card of 16, so that two such jobs cannot run at once.
fn wants_everything(name: &str, priority: u32) -> mag_by::Graph {
    job(
        name,
        priority,
        vec![input("items", Outside)],
        vec![part("r", "r", Mark::Replicable, 17)],
        vec![edge("items", Some("r"))],
    )
}

#[test]
fn j14_of_two_jobs_that_each_want_every_device_the_higher_priority_runs_first() {
    let mut pool = three_cards();
    // The blocker has an end: J14's bound is for a holder with one (`j14_twin_*` for none).
    pool.apply(submit_items(wants_everything("blocker", 1), 1000), 0.0)
        .unwrap();
    pool.submit(wants_everything("low", 1), Stamp::default(), 1.0)
        .unwrap();
    pool.submit(wants_everything("high", 2), Stamp::default(), 2.0)
        .unwrap();
    assert!(matches!(
        pool.arrangement("low").unwrap().places[0],
        Place::Waiting
    ));
    assert!(matches!(
        pool.arrangement("high").unwrap().places[0],
        Place::Waiting
    ));
    // The blocker ends: both wait, and the higher priority takes the devices.
    pool.end("blocker", 10.0).unwrap();
    assert!(matches!(
        pool.arrangement("high").unwrap().places[0],
        Place::Copies(_)
    ));
    assert!(matches!(
        pool.arrangement("low").unwrap().places[0],
        Place::Waiting
    ));
    // It ends: the other starts at once, in the same run of the loop.
    let r = pool.end("high", 100.0).unwrap();
    assert!(r.chosen.is_some());
    assert!(matches!(
        pool.arrangement("low").unwrap().places[0],
        Place::Copies(_)
    ));
}

#[test]
fn j14_a_waiting_job_s_priority_grows_until_it_passes_a_newer_higher_one() {
    let mut pool = three_cards();
    // The blocker has an end: J14's bound is for a holder with one (`j14_twin_*` for none).
    pool.apply(submit_items(wants_everything("blocker", 1), 1000), 0.0)
        .unwrap();
    pool.submit(wants_everything("old", 1), Stamp::default(), 0.0)
        .unwrap();
    // Priority 2 but newly arrived, against priority 1 that has waited 300 s: 1 x (1 + 300/60).
    pool.submit(wants_everything("new", 2), Stamp::default(), 300.0)
        .unwrap();
    pool.end("blocker", 300.0).unwrap();
    assert!(matches!(
        pool.arrangement("old").unwrap().places[0],
        Place::Copies(_)
    ));
    assert!(matches!(
        pool.arrangement("new").unwrap().places[0],
        Place::Waiting
    ));
}

/// Which of two jobs that want the same devices is placed when they come free at `free`: `low`,
/// of priority 1, waiting since 0, or `high`, of priority 2, since 300 s. `low` goes first exactly
/// when `1 × (60 + free) > 2 × (60 + free − 300)`: while `free` is below 540 s.
fn which_goes_first(free: f64) -> &'static str {
    let mut pool = three_cards();
    // The blocker has an end: J14's bound is for a holder with one (`j14_twin_*` for none).
    pool.apply(submit_items(wants_everything("blocker", 1), 1000), 0.0)
        .unwrap();
    pool.submit(wants_everything("low", 1), Stamp::default(), 0.0)
        .unwrap();
    pool.submit(wants_everything("high", 2), Stamp::default(), 300.0)
        .unwrap();
    pool.end("blocker", free).unwrap();
    let placed = |job: &str| !matches!(pool.arrangement(job).unwrap().places[0], Place::Waiting);
    match (placed("low"), placed("high")) {
        (true, false) => "low",
        (false, true) => "high",
        other => panic!("both or neither placed at {free} s: {other:?}"),
    }
}

#[test]
fn j14_a_lower_job_goes_first_exactly_while_its_aged_priority_is_the_greater() {
    // Waiting jobs are ranked by `priority × (1 + waited / AGING_SECONDS)`: of two, the one of
    // priority p that has waited w goes before the one of priority q that has waited v exactly
    // when p × (60 + w) > q × (60 + v). Both waits grow alike, and the higher's ranking grows
    // q / p times as fast: a lower job that leads a higher one loses the lead if they both wait
    // on. So aging bounds no wait by itself; it orders the jobs that wait when devices come free.
    assert_eq!(mag_mortar::AGING_SECONDS, 60.0);
    // Freed when the newer higher job has just come, `low`'s 300 s more pass it: 360 > 120.
    assert_eq!(which_goes_first(300.0), "low");
    // Either side of 540 s, where 60 + 540 = 2 × (60 + 240).
    assert_eq!(which_goes_first(539.0), "low");
    assert_eq!(which_goes_first(541.0), "high");
}

#[test]
fn j14_aging_takes_no_device_from_a_running_job() {
    // `high`, a job with an end, runs on every device. However long `low` waits, aging only
    // orders the jobs that wait: nothing preempts a running job with an end, so `low`'s wait is
    // bounded by `high`'s run, not by aging. Once `high` ends, `low` starts in the same run of
    // the loop. A holder with no end gives up copies instead (`j14_twin_*`).
    let mut pool = three_cards();
    pool.apply(submit_items(wants_everything("high", 2), 1000), 0.0)
        .unwrap();
    pool.submit(wants_everything("low", 1), Stamp::default(), 1.0)
        .unwrap();
    let held = pool.arrangement("high").unwrap().clone();
    assert!(matches!(held.places[0], Place::Copies(_)));
    // A million seconds on, the loop runs again on an arrival that can be placed nowhere.
    let mut nowhere = wants_everything("nowhere", 1);
    nowhere.parts[0].pin = Some(Pin::Member("absent".into()));
    pool.submit(nowhere, Stamp::default(), 1e6).unwrap();
    assert_eq!(pool.arrangement("high"), Some(&held));
    assert!(matches!(
        pool.arrangement("low").unwrap().places[0],
        Place::Waiting
    ));
    pool.end("high", 1e6 + 1.0).unwrap();
    assert!(matches!(
        pool.arrangement("low").unwrap().places[0],
        Place::Copies(_)
    ));
}

#[test]
fn j14_a_waiting_job_starts_in_the_run_on_its_holder_s_failure_as_on_its_end() {
    // The holder of every device fails, a part's failure ending the job: `low` starts in the run
    // of the loop on that change, as on the holder's end or its being done. Its wait is at most
    // the holder's remaining run.
    let mut pool = three_cards();
    pool.submit(wants_everything("high", 2), Stamp::default(), 0.0)
        .unwrap();
    pool.submit(wants_everything("low", 1), Stamp::default(), 1.0)
        .unwrap();
    assert!(matches!(
        pool.arrangement("low").unwrap().places[0],
        Place::Waiting
    ));
    let r = pool
        .apply(
            mag_by::Change::Failed {
                job: "high".into(),
                failure: mag_by::Failure {
                    part: "r".into(),
                    item: Some(0),
                    member: "a".into(),
                    reason: "a test".into(),
                },
            },
            1e6,
        )
        .unwrap();
    assert!(r.chosen.is_some(), "{r:#?}");
    assert!(pool.arrangement("high").is_none());
    assert!(matches!(
        pool.arrangement("low").unwrap().places[0],
        Place::Copies(_)
    ));
}

/// A card of the owner's, slower, and a rented one, faster, on a member trusted only at outside.
fn house_and_rented() -> Pool {
    Pool::new(
        vec![member("house", Owner), member("rented", Outside)],
        vec![
            offer(
                device("house", 0),
                Backend::Cuda,
                16,
                &[("u", 0.05), ("c", 0.05)],
            ),
            offer(
                device("rented", 0),
                Backend::Cuda,
                80,
                &[("u", 0.01), ("c", 0.01)],
            ),
        ],
    )
}

#[test]
fn the_guard_keeps_data_kept_at_owner_off_an_outside_member_however_fast() {
    let mut pool = house_and_rented();
    let g = job(
        "label",
        1,
        vec![input("frames", Owner)],
        vec![
            part("detect", "u", Mark::Atomic, 4),
            part("count", "c", Mark::Atomic, 1),
        ],
        vec![
            edge("frames", Some("detect")),
            edge("detect", Some("count")),
            edge("count", None),
        ],
    );
    pool.submit(g, Stamp::default(), 0.0).unwrap();
    // Both parts read the frames' data, so both are kept off the rented card before listing.
    let guard = |part: &str| Removal::Guard {
        part: part.into(),
        device: device("rented", 0),
        keep: Owner,
        trust: Outside,
    };
    assert_eq!(
        pool.ledger().kept_off("label"),
        [guard("detect"), guard("count")]
    );
    let a = pool.arrangement("label").unwrap();
    assert_eq!(
        a.places,
        [Place::On(device("house", 0)), Place::On(device("house", 0))]
    );
}

#[test]
fn the_guard_holds_for_a_part_whose_weights_are_kept_at_owner() {
    let mut pool = house_and_rented();
    let mut adapter = part("adapter", "u", Mark::Atomic, 4);
    adapter.weights.push(local_weights());
    let g = job(
        "serve",
        1,
        vec![input("prompts", Outside)],
        vec![adapter],
        vec![edge("prompts", Some("adapter"))],
    );
    pool.submit(g, Stamp::default(), 0.0).unwrap();
    assert_eq!(
        pool.arrangement("serve").unwrap().places,
        [Place::On(device("house", 0))]
    );
}

#[test]
fn the_guard_keeps_a_replicable_part_s_copies_off_an_outside_member_and_says_so() {
    let mut pool = house_and_rented();
    let g = job(
        "map",
        1,
        vec![input("frames", Owner)],
        vec![part("r", "u", Mark::Replicable, 4)],
        vec![edge("frames", Some("r"))],
    );
    let r = pool.submit(g, Stamp::default(), 0.0).unwrap();
    let chosen = &r.candidates[r.chosen.unwrap()];
    assert!(chosen.left_out.contains(&(
        "r".into(),
        Removal::Guard {
            part: "r".into(),
            device: device("rented", 0),
            keep: Owner,
            trust: Outside,
        }
    )));
    assert_eq!(
        pool.arrangement("map").unwrap().places,
        [Place::Copies(vec![device("house", 0)])]
    );
}

#[test]
fn the_guard_trusts_a_member_the_pool_was_never_told_of_at_outside() {
    let mut pool = Pool::new(vec![], vec![]);
    // A device joins with no report of its member.
    pool.join(
        None,
        offer(device("stranger", 0), Backend::Cuda, 80, &[("u", 0.01)]),
        0.0,
    )
    .unwrap();
    let g = job(
        "label",
        1,
        vec![input("frames", Owner)],
        vec![part("detect", "u", Mark::Atomic, 4)],
        vec![edge("frames", Some("detect"))],
    );
    let r = pool.submit(g, Stamp::default(), 1.0).unwrap().clone();
    assert_eq!(r.chosen, None);
    assert_eq!(
        pool.ledger().kept_off("label"),
        [Removal::Guard {
            part: "detect".into(),
            device: device("stranger", 0),
            keep: Owner,
            trust: Outside,
        }]
    );
}

#[test]
fn an_output_released_to_outside_lets_its_consumer_go_to_the_outside_member() {
    let mut pool = house_and_rented();
    let mut released = edge("detect", Some("count"));
    released.release = Some(Outside);
    let g = job(
        "label",
        1,
        vec![input("frames", Owner)],
        vec![
            part("detect", "u", Mark::Atomic, 4),
            part("count", "c", Mark::Atomic, 1),
        ],
        vec![
            edge("frames", Some("detect")),
            released,
            edge("count", None),
        ],
    );
    pool.submit(g, Stamp::default(), 0.0).unwrap();
    assert_eq!(
        pool.arrangement("label").unwrap().places,
        [
            Place::On(device("house", 0)),
            Place::On(device("rented", 0))
        ]
    );
}

#[test]
fn work_others_wait_on_lands_on_the_fastest_device() {
    // Two parts fit a card. The hub feeds the other two; on the fast card it is a third of the
    // time it is on the slow one. Edges are not timed in this step, so the hub lands there for
    // its own time: a leaf as slow would land the same way.
    let mut pool = Pool::new(
        vec![member("a", Owner), member("b", Owner)],
        vec![
            offer(
                device("a", 0),
                Backend::Cuda,
                16,
                &[("hub", 0.01), ("x", 0.05), ("y", 0.05)],
            ),
            offer(
                device("b", 0),
                Backend::Rocm,
                16,
                &[("hub", 0.03), ("x", 0.05), ("y", 0.05)],
            ),
        ],
    );
    let g = job(
        "fan",
        1,
        vec![],
        vec![
            part("hub", "hub", Mark::Atomic, 6),
            part("x", "x", Mark::Atomic, 6),
            part("y", "y", Mark::Atomic, 6),
        ],
        vec![edge("hub", Some("x")), edge("hub", Some("y"))],
    );
    pool.submit(g, Stamp::default(), 0.0).unwrap();
    assert_eq!(
        pool.arrangement("fan").unwrap().places[0],
        Place::On(device("a", 0))
    );
}

#[test]
fn a_model_that_takes_memory_lands_where_its_measured_rate_is_highest() {
    // Measured at the batch each card's memory allows: the larger card runs the large model
    // faster, though the smaller card is faster at everything else.
    let mut pool = Pool::new(
        vec![member("a", Owner), member("b", Owner)],
        vec![
            offer(
                device("a", 0),
                Backend::Cuda,
                16,
                &[("model", 0.040), ("u", 0.01)],
            ),
            offer(
                device("b", 0),
                Backend::Rocm,
                32,
                &[("model", 0.020), ("u", 0.02)],
            ),
        ],
    );
    let g = job(
        "big",
        1,
        vec![],
        vec![part("m", "model", Mark::Atomic, 14)],
        vec![],
    );
    pool.submit(g, Stamp::default(), 0.0).unwrap();
    assert_eq!(
        pool.arrangement("big").unwrap().places,
        [Place::On(device("b", 0))]
    );
}

#[test]
fn every_part_kept_off_a_device_has_a_reason_that_names_what_broke() {
    let mut pool = house_and_rented();
    let g = job(
        "label",
        1,
        vec![input("frames", Owner)],
        vec![part("detect", "u", Mark::Atomic, 40)],
        vec![edge("frames", Some("detect"))],
    );
    let r = pool.submit(g, Stamp::default(), 0.0).unwrap().clone();
    // Only waiting is listed: the house's card is too small for `detect` alone, and the rented
    // card is trusted only at outside. Each reason names its part and its device.
    assert_eq!(r.candidates.len(), 1);
    assert_eq!(r.candidates[0].removed, None);
    assert_eq!(
        pool.ledger().kept_off("label"),
        [
            Removal::Alone {
                parts: vec!["detect".into()],
                device: device("house", 0)
            },
            Removal::Guard {
                part: "detect".into(),
                device: device("rented", 0),
                keep: Owner,
                trust: Outside,
            }
        ]
    );
    assert_eq!(r.chosen, None);
}

/// The pool of M-1's three-machine inference run once its server's card had left: the laptop
/// runs `atomic`, and `infer`, replicable, of the same unit, is placed again. The standalone
/// rates are the run's own, measured on idle cards: 299.7 items a second on the laptop, 129.1 on
/// the workstation and 20.6 on the server. Every change comes at one time, so `infer` has waited
/// no time when it is placed again, as in the run: there, before these copies, it tied with
/// waiting and waited.
#[test]
fn j1_a_replicable_job_takes_the_device_no_one_holds_rather_than_share_a_busy_one_or_wait() {
    let cost = |rate: f64| [("u", 1.0 / rate)];
    let mut pool = Pool::new(
        vec![
            member("laptop", Owner),
            member("workstation", Owner),
            member("server", Owner),
        ],
        vec![
            offer(device("laptop", 0), Backend::Mlx, 64, &cost(299.7)),
            offer(device("workstation", 0), Backend::Cuda, 16, &cost(129.1)),
            offer(device("server", 0), Backend::Rocm, 16, &cost(20.6)),
        ],
    );
    let atomic = job(
        "atomic",
        1,
        vec![],
        vec![part("p", "u", Mark::Atomic, 1)],
        vec![],
    );
    pool.apply(submit_items(atomic, 200), 0.0).unwrap();
    assert_eq!(
        pool.arrangement("atomic").unwrap().places,
        [Place::On(device("laptop", 0))]
    );
    let infer = job(
        "infer",
        1,
        vec![input("items", Owner)],
        vec![part("r", "u", Mark::Replicable, 1)],
        vec![edge("items", Some("r"))],
    );
    pool.apply(submit_items(infer, 3925), 0.0).unwrap();
    let r = pool
        .apply(
            mag_by::Change::Leave {
                device: device("server", 0),
            },
            0.0,
        )
        .unwrap()
        .clone();
    // Copies on both members left share the laptop with `atomic`: the laptop runs a step of
    // each in turn, so each runs 149.85 items a second there, and `infer` 149.85 + 129.1 with
    // its copy on the workstation: 149.85 / 299.7 + 278.95 / 428.8 = 1.151, more than waiting.
    // Copies on the workstation alone leave `atomic` its laptop: 1 + 129.1 / 428.8 = 1.301.
    let chosen = &r.candidates[r.chosen.expect("`infer` placed")];
    assert!(
        (chosen.score.unwrap() - (1.0 + 129.1 / 428.8)).abs() < 1e-3,
        "{chosen:#?}"
    );
    assert_eq!(
        pool.arrangement("infer").unwrap().places,
        [Place::Copies(vec![device("workstation", 0)])]
    );
    assert_eq!(
        pool.arrangement("atomic").unwrap().places,
        [Place::On(device("laptop", 0))]
    );
    // The copies on both are still a candidate, scored as before.
    let both = r
        .candidates
        .iter()
        .find(|c| {
            c.arrangements.iter().any(|a| {
                a.places
                    == [Place::Copies(vec![
                        device("laptop", 0),
                        device("workstation", 0),
                    ])]
            })
        })
        .unwrap_or_else(|| panic!("{:#?}", r.candidates));
    assert!(
        (both.score.unwrap() - (0.5 + 278.95 / 428.8)).abs() < 1e-3,
        "{both:#?}"
    );
    // And waiting, which tied with the copies on both when a copy was rated at its share of the
    // items by speed, and kept `infer` waiting before.
    assert_eq!(r.candidates[0].arrangements[0].places, [Place::Waiting]);
    assert!((r.candidates[0].score.unwrap() - 1.0).abs() < 1e-9);
}

/// A job of two atomic parts and a replicable one arrives on `n` devices, each holding a copy of
/// a job already running: its candidates are its `n²` placements, each with copies on every
/// device, or leaving out one of the `n` the other job holds, or all of them, and waiting.
fn arrive_beside_a_job_on_every_device(n: u32) -> mag_by::Record {
    let names: Vec<String> = (0..n).map(|i| format!("m{i}")).collect();
    let mut pool = Pool::new(
        names.iter().map(|m| member(m, Owner)).collect(),
        names
            .iter()
            .map(|m| offer(device(m, 0), Backend::Cuda, 16, &[("u", 0.01), ("r", 0.01)]))
            .collect(),
    );
    let everywhere = job(
        "everywhere",
        1,
        vec![input("items", Owner)],
        vec![part("r", "r", Mark::Replicable, 1)],
        vec![edge("items", Some("r"))],
    );
    pool.apply(submit_items(everywhere, 1000), 0.0).unwrap();
    assert!(matches!(
        &pool.arrangement("everywhere").unwrap().places[0],
        Place::Copies(c) if c.len() == n as usize
    ));
    let wide = job(
        "wide",
        1,
        vec![input("items", Owner)],
        vec![
            part("a", "u", Mark::Atomic, 1),
            part("b", "u", Mark::Atomic, 1),
            part("r", "r", Mark::Replicable, 1),
        ],
        vec![
            edge("items", Some("a")),
            edge("a", Some("b")),
            edge("items", Some("r")),
        ],
    );
    pool.apply(submit_items(wide, 1000), 1.0).unwrap().clone()
}

#[test]
fn j1_the_ways_copies_leave_devices_out_count_toward_the_bound_on_candidates() {
    // 7 devices: 49 placements, each with 1 + 7 + 1 ways for the copies, and waiting: 442.
    let r = arrive_beside_a_job_on_every_device(7);
    assert!(!r.greedy);
    assert!(
        r.candidates.len() <= mag_mortar::EXHAUSTIVE,
        "{}",
        r.candidates.len()
    );
    // Copies that leave out one device, and copies that leave out every device the other job
    // holds, are among them (a copy then has nowhere to go, so the latter is not listed).
    assert!(r.candidates.iter().any(|c| {
        c.arrangements
            .iter()
            .any(|a| a.job == "wide" && matches!(&a.places[2], Place::Copies(d) if d.len() == 6))
    }));
    // 8 devices: 64 × 10 + 1 = 641, past the bound, where with one way it is 65: the copies
    // leave nothing out, and the 65 are listed, as they were before these ways.
    let r = arrive_beside_a_job_on_every_device(8);
    assert!(!r.greedy);
    assert_eq!(r.candidates.len(), 65);
    assert!(r.candidates[1..].iter().all(|c| {
        c.arrangements
            .iter()
            .all(|a| a.job != "wide" || matches!(&a.places[2], Place::Copies(d) if d.len() == 8))
    }));
}

/// `other` runs on the MLX card, and `j`'s atomic part is pinned to it, so it goes there too.
/// Each part costs 0.01 s a step on either card.
fn beside_other(r_reads: &str) -> (Pool, mag_by::Record) {
    let costs = [("u", 0.01), ("r", 0.01)];
    let mut pool = Pool::new(
        vec![member("a", Owner), member("b", Owner)],
        vec![
            offer(device("a", 0), Backend::Mlx, 16, &costs),
            offer(device("b", 0), Backend::Cuda, 16, &costs),
        ],
    );
    let other = job(
        "other",
        1,
        vec![],
        vec![pinned(
            part("p", "u", Mark::Atomic, 1),
            Pin::Backend(Backend::Mlx),
        )],
        vec![],
    );
    pool.submit(other, Stamp::default(), 0.0).unwrap();
    let j = job(
        "j",
        1,
        vec![input("items", Owner)],
        vec![
            pinned(part("a", "u", Mark::Atomic, 1), Pin::Backend(Backend::Mlx)),
            part("r", "r", Mark::Replicable, 1),
        ],
        vec![edge("items", Some("a")), edge(r_reads, Some("r"))],
    );
    let r = pool.apply(submit_items(j, 1000), 1.0).unwrap().clone();
    (pool, r)
}

#[test]
fn j1_copies_may_leave_out_a_device_their_own_job_shares_with_another() {
    // `r` reads the input, so its copies share the items. `j` alone runs 50 a second at best: `a`
    // and a copy of `r` on the MLX card run 50 each, and the copy on the CUDA card adds 100 to
    // `r`, not to `a`. With `other`, copies on both cards make the MLX card run three parts, 33.3
    // each: 33.3 / 100 + 33.3 / 50 = 1.000, no more than waiting. The MLX card holds `other`, so
    // it is contended, though `j`'s own atomic part is there too, and the copies may leave it
    // out: `r` on the CUDA card alone, `other` and `a` at 50, `r` at 100, and `j` at 50:
    // 50 / 100 + 50 / 50 = 1.500.
    let (pool, r) = beside_other("items");
    let chosen = &r.candidates[r.chosen.expect("`j` placed")];
    assert!((chosen.score.unwrap() - 1.5).abs() < 1e-9, "{chosen:#?}");
    let both = r.candidates.iter().find(|c| {
        c.arrangements.iter().any(|a| {
            a.job == "j" && a.places[1] == Place::Copies(vec![device("a", 0), device("b", 0)])
        })
    });
    assert!(
        (both.unwrap().score.unwrap() - 1.0).abs() < 1e-9,
        "{both:#?}"
    );
    assert_eq!(
        pool.arrangement("j").unwrap().places,
        [
            Place::On(device("a", 0)),
            Place::Copies(vec![device("b", 0)])
        ]
    );
}

#[test]
fn j1_a_part_that_cannot_share_goes_on_one_device_and_a_tie_with_running_is_tried() {
    // `r` reads what `a` makes, so its copies could not share the items, and it is placed as an
    // atomic part is. `j` alone runs 100 a second at best, `a` on the MLX card and `r` on the CUDA
    // card. Beside `other`, the MLX card runs `other` and `a` at 50 each, `r` runs 100, and `j`
    // 50: 50 / 100 + 50 / 100 = 1.000, the same as waiting. Under loop 15 the tie waited a run
    // and aging broke it; now the sum on the shared card is an estimate (`ESTIMATE_BAND`), the
    // tie within its band, and the share is placed on trial, to be judged on what it measures.
    let (pool, r) = beside_other("a");
    let placed = |r: &mag_by::Record| {
        r.candidates
            .iter()
            .find(|c| {
                c.arrangements.iter().any(|a| {
                    a.job == "j"
                        && a.places == [Place::On(device("a", 0)), Place::On(device("b", 0))]
                })
            })
            .and_then(|c| c.score)
            .unwrap()
    };
    assert!((placed(&r) - 1.0).abs() < 1e-9, "{r:#?}");
    assert!(
        (r.candidates[0].score.unwrap() - 1.0).abs() < 1e-9,
        "{r:#?}"
    );
    assert!(r.chosen.is_some());
    assert_eq!(
        pool.arrangement("j").unwrap().places,
        [Place::On(device("a", 0)), Place::On(device("b", 0))]
    );
}

#[test]
fn j1_a_replicable_part_that_feeds_another_part_goes_on_one_device() {
    // `r` reads the input, but `p` reads what `r` makes: copies of `r` could not share the items,
    // so `r` is placed as an atomic part is, on one device, and it and `p` go on one card each.
    let costs = [("u", 0.01), ("r", 0.01)];
    let mut pool = Pool::new(
        vec![member("a", Owner), member("b", Owner)],
        vec![
            offer(device("a", 0), Backend::Cuda, 16, &costs),
            offer(device("b", 0), Backend::Cuda, 16, &costs),
        ],
    );
    let j = job(
        "j",
        1,
        vec![input("items", Owner)],
        vec![
            part("r", "r", Mark::Replicable, 1),
            part("p", "u", Mark::Atomic, 1),
        ],
        vec![
            edge("items", Some("r")),
            edge("r", Some("p")),
            edge("p", None),
        ],
    );
    pool.apply(submit_items(j, 1000), 0.0).unwrap();
    let places = &pool.arrangement("j").unwrap().places;
    assert!(
        places.iter().all(|p| matches!(p, Place::On(_))) && places[0] != places[1],
        "{places:?}"
    );
}

#[test]
fn a_tick_runs_the_loop_as_a_report_does_and_moves_no_running_job() {
    // The tie of `j1_a_part_that_cannot_share_goes_on_one_device…`, tried as it arrives; the
    // coordinator's timer 0.5 s later, no member reporting, runs the loop as a report would.
    let (mut pool, r) = beside_other("a");
    assert!(r.chosen.is_some());
    let r = pool.apply(mag_by::Change::Tick, 1.5).unwrap().clone();
    assert_eq!(r.event, mag_by::Event::Tick);
    assert_eq!(
        pool.arrangement("j").unwrap().places,
        [Place::On(device("a", 0)), Place::On(device("b", 0))]
    );
    // `other` runs: no candidate of the tick's run moves it, nor lists it.
    assert!(
        (r.candidates.iter()).all(|c| c.arrangements.iter().all(|a| a.job != "other")),
        "{r:#?}"
    );
    // A replay reads the ticks and makes the same records.
    let again = Pool::replay(pool.ledger()).unwrap();
    assert_eq!(again.describe(), pool.describe());
}

#[test]
fn a_tick_takes_a_waiting_job_once_its_aging_has_made_up_what_it_costs_a_running_one() {
    // `sweep`, beside `label` at priority 3, is tried at the sum as it arrives (loop 16), and,
    // measured there, goes back to wait: until its aging makes up 0.111, at 7.5 s, with nothing
    // else happening. At the sum `house` runs a step of each of the three parts in 0.15 s:
    // `label`'s two take 0.075 each of it, as the job's step is measured, and `sweep`'s 0.15.
    let (mut pool, r) = label_and_sweep(3);
    assert!(r.chosen.is_some());
    let mut ended = None;
    'steps: for item in 0..200 {
        for (job, part, seconds) in [
            ("label", "detect", 0.075),
            ("label", "count", 0.075),
            ("sweep", "try", 0.15),
        ] {
            let step = mag_by::Change::Step {
                job: job.into(),
                part: part.into(),
                item,
                device: device("house", 0),
                arrangement: pool.arranged(job).unwrap_or(0),
                seconds,
                settled: true,
                copy: 0,
                sent: 0,
                version: 0,
                seed: None,
                took: vec![],
            };
            let record = pool.apply(step, 0.0).unwrap();
            if let Some(t) = record.trials.first() {
                ended = Some(t.clone());
                break 'steps;
            }
        }
    }
    assert!(ended.is_some_and(|t| t.job == "sweep" && t.went_back));
    assert_eq!(pool.arrangement("sweep").unwrap().places, [Place::Waiting]);
    // Its aging turns between the ticks at 7.4 s and 10 s, and the first tick after places it, 10 s
    // after the last change that ran the loop: at most one interval after the turn. Judged, the
    // share is priced at what it measured, and is no trial.
    for at in [5.0, 7.4] {
        let r = pool.apply(mag_by::Change::Tick, at).unwrap().clone();
        assert_eq!(r.chosen, None, "{at}");
        assert_eq!(pool.arrangement("sweep").unwrap().places, [Place::Waiting]);
    }
    let r = pool.apply(mag_by::Change::Tick, 10.0).unwrap().clone();
    assert!(r.chosen.is_some(), "{r:#?}");
    assert_eq!(
        pool.arrangement("sweep").unwrap().places,
        [Place::Copies(vec![device("house", 0), device("rented", 0)])]
    );
}

#[test]
fn a_leave_of_a_device_a_replicable_part_that_cannot_share_is_not_on_leaves_its_job_running() {
    // `r` reads what `p` makes, so it is placed on one device, `a`, the first of the two MLX
    // cards it is pinned to, and `p` on the CUDA card `b`. Under loop 8 `r` was placed as copies
    // on `a` and `c`, running on `a` alone, and `c`'s leave unplaced the whole job, to begin
    // again. Now `j` holds nothing on `c`, and `c`'s leave leaves it where it is.
    let costs = [("u", 0.01), ("r", 0.01)];
    let mut pool = Pool::new(
        vec![member("a", Owner), member("b", Owner), member("c", Owner)],
        vec![
            offer(device("a", 0), Backend::Mlx, 16, &costs),
            offer(device("b", 0), Backend::Cuda, 16, &costs),
            offer(device("c", 0), Backend::Mlx, 16, &costs),
        ],
    );
    let j = job(
        "j",
        1,
        vec![input("items", Owner)],
        vec![
            pinned(part("p", "u", Mark::Atomic, 1), Pin::Backend(Backend::Cuda)),
            pinned(
                part("r", "r", Mark::Replicable, 1),
                Pin::Backend(Backend::Mlx),
            ),
        ],
        vec![
            edge("items", Some("p")),
            edge("p", Some("r")),
            edge("r", None),
        ],
    );
    pool.apply(submit_items(j, 1000), 0.0).unwrap();
    let placed = [Place::On(device("b", 0)), Place::On(device("a", 0))];
    assert_eq!(pool.arrangement("j").unwrap().places, placed);
    let r = pool
        .apply(
            mag_by::Change::Leave {
                device: device("c", 0),
            },
            1.0,
        )
        .unwrap()
        .clone();
    assert_eq!(pool.arrangement("j").unwrap().places, placed, "{r:#?}");
    // Not taken off and placed again on the same devices: the leave's run weighs no arrangement
    // of `j`.
    assert!(
        (r.candidates.iter()).all(|c| c.arrangements.iter().all(|a| a.job != "j")),
        "{r:#?}"
    );
}

/// `label`, priority `p`, runs on `house`, and `sweep`, priority 1 and no end the pool knows,
/// arrives at 0.0 (the kept ledger's second record).
fn label_and_sweep(p: u32) -> (Pool, mag_by::Record) {
    let mut pool = Pool::new(
        vec![member("house", Owner), member("rented", Outside)],
        vec![
            offer(
                device("house", 0),
                Backend::Cuda,
                16,
                &[("u", 0.05), ("c", 0.05)],
            ),
            offer(
                device("rented", 0),
                Backend::Cuda,
                80,
                &[("u", 0.01), ("c", 0.01)],
            ),
        ],
    );
    let label = job(
        "label",
        p,
        vec![input("frames", Owner)],
        vec![
            part("detect", "u", Mark::Atomic, 4),
            part("count", "c", Mark::Atomic, 1),
        ],
        vec![
            edge("frames", Some("detect")),
            edge("detect", Some("count")),
            edge("count", None),
        ],
    );
    pool.submit(label, Stamp::default(), 0.0).unwrap();
    let sweep = job(
        "sweep",
        1,
        vec![input("grid", Outside)],
        vec![part("try", "u", Mark::Replicable, 2)],
        vec![edge("grid", Some("try")), edge("try", None)],
    );
    let r = pool.submit(sweep, Stamp::default(), 0.0).unwrap().clone();
    (pool, r)
}

/// The kept ledger's second record, with `label`'s priority p: `label` runs alone on `house`, 10
/// items a second, and `sweep`, priority 1 and no end the pool knows, arrives in copies. On `house`
/// and `rented`, `house` runs a step of each in turn, 0.15 s: `label` 6.67, and `sweep` 6.67 + 100
/// of its 120 at best. Sharing scores p × 2/3 + 0.889 against p waiting, so it wins while p is
/// under 2.667: at 2, 2.222 against 2.0. At 3, 2.889 against 3.0: under loop 15 `sweep` waited
/// until its aging made up the 0.111; now the sum on the shared card is an estimate, 2.889 within
/// its band of 3.0, and the share is tried as it arrives.
#[test]
fn j1_a_job_with_no_end_shares_a_running_job_s_device_only_where_the_score_says() {
    let arrive = label_and_sweep;
    let both = Place::Copies(vec![device("house", 0), device("rented", 0)]);

    let (pool, r) = arrive(2);
    assert!(
        (r.candidates[0].score.unwrap() - 2.0).abs() < 1e-9,
        "{r:#?}"
    );
    let chosen = &r.candidates[r.chosen.expect("`sweep` placed")];
    assert!((chosen.score.unwrap() - (4.0 / 3.0 + 106.67 / 120.0)).abs() < 1e-3);
    assert_eq!(
        pool.arrangement("sweep").unwrap().places,
        std::slice::from_ref(&both)
    );

    let (pool, r) = arrive(3);
    assert!((r.candidates[1].score.unwrap() - (2.0 + 106.67 / 120.0)).abs() < 1e-3);
    assert_eq!(r.chosen, Some(1));
    assert_eq!(pool.arrangement("sweep").unwrap().places, [both]);
}

/// A job whose placements on the devices each part may go on are within the bound, and whose
/// placements on every device are not, has its best alone found exhaustively, as its candidates
/// are listed: the chosen candidate scores its priority, 1.000, not more.
#[test]
fn a_job_listed_exhaustively_is_scored_against_its_exhaustive_best_alone() {
    // An MLX device of 4 GiB first in order, then CUDA devices of 1, 2 and 1 GiB, offering no
    // costs: every part's cost is the same estimate, so an arrangement runs at a rate inverse to
    // the most parts on one device. The chain: `s1` of 1 GiB pinned to CUDA, `s2` of 1 GiB, `l1`
    // and `l2` of 2 GiB, `head` of 1 GiB pinned to MLX. On the devices each may go on: 3 × 4 × 2
    // × 2 × 1 = 48 placements; on every device, 4^5 = 1024, past `EXHAUSTIVE`.
    //
    // Exhaustively, two parts at most on a device (`s1` on b, `s2` on f, `l1` on d, `l2` and
    // `head` on a). Part by part, first of equal loads in order: `s1` on b, `s2` on a, `l1` on
    // d, `l2` on a (d is full), `head` on a, three parts there, a rate two thirds of the best.
    // Scored against that, the best candidate would score 1.500.
    let cost_free = |m: &str, backend, gib| offer(device(m, 0), backend, gib, &[]);
    let mut pool = Pool::new(
        ["a", "b", "d", "f"].map(|m| member(m, Owner)).to_vec(),
        vec![
            cost_free("a", Backend::Mlx, 4),
            cost_free("b", Backend::Cuda, 1),
            cost_free("d", Backend::Cuda, 2),
            cost_free("f", Backend::Cuda, 1),
        ],
    );
    let parts = vec![
        pinned(
            part("s1", "u", Mark::Atomic, 1),
            Pin::Backend(Backend::Cuda),
        ),
        part("s2", "u", Mark::Atomic, 1),
        part("l1", "u", Mark::Atomic, 2),
        part("l2", "u", Mark::Atomic, 2),
        pinned(
            part("head", "u", Mark::Atomic, 1),
            Pin::Backend(Backend::Mlx),
        ),
    ];
    let edges = vec![
        edge("s1", Some("s2")),
        edge("s2", Some("l1")),
        edge("l1", Some("l2")),
        edge("l2", Some("head")),
    ];
    let r = pool
        .submit(job("chain", 1, vec![], parts, edges), Stamp::default(), 0.0)
        .unwrap()
        .clone();
    assert!(!r.greedy);
    assert_eq!(r.candidates.len(), 48 + 1);
    let best = r.candidates[r.chosen.unwrap()].score.unwrap();
    assert!((best - 1.0).abs() < 1e-9, "{best}");
    let three = ["b", "a", "d", "a", "a"].map(|m| Place::On(device(m, 0)));
    let three = (r.candidates.iter())
        .find(|c| c.arrangements[0].places == three)
        .and_then(|c| c.score)
        .unwrap();
    assert!((three - 2.0 / 3.0).abs() < 1e-9, "{three}");
}

/// What a job is kept off by is written only where it differs, and the ledger tells three things
/// apart: unchanged (the job absent), changed to these reasons, and changed to none (the job
/// present with no reason). A job kept off the only device, whose member does not carry its unit,
/// waits; a tick leaves its reasons as they were; a report that the member carries the unit takes
/// them away, and the job, which still waits for the device's memory, is then kept off nothing.
/// (A report cannot raise a member's trust: the pool keeps the lower of what it was told.)
#[test]
fn a_report_that_a_member_carries_the_unit_leaves_the_job_kept_off_nothing() {
    let with_units = |units: &[&str]| {
        let mut m = member("rented", Owner);
        m.units = Some(units.iter().map(|u| unit(u)).collect());
        m
    };
    let mut pool = Pool::new(
        vec![with_units(&["v"])],
        vec![offer(
            device("rented", 0),
            Backend::Cuda,
            16,
            &[("u", 0.01), ("v", 0.01)],
        )],
    );
    let blocker = job(
        "blocker",
        1,
        vec![],
        vec![part("b", "v", Mark::Atomic, 16)],
        vec![],
    );
    let r = pool.submit(blocker, Stamp::default(), 0.0).unwrap();
    assert!(r.kept_off.is_empty());
    let g = job(
        "label",
        1,
        vec![],
        vec![part("detect", "u", Mark::Atomic, 1)],
        vec![],
    );
    let r = pool.submit(g, Stamp::default(), 1.0).unwrap().clone();
    let no_unit = Removal::Unit {
        part: "detect".into(),
        device: device("rented", 0),
    };
    assert_eq!(r.kept_off["label"], std::slice::from_ref(&no_unit));
    assert_eq!(
        pool.ledger().kept_off("label"),
        std::slice::from_ref(&no_unit)
    );

    // A tick: unchanged, so not written, and read from the submission's record.
    let r = pool.apply(mag_by::Change::Tick, 2.0).unwrap().clone();
    assert!(!r.kept_off.contains_key("label"), "{:?}", r.kept_off);
    assert_eq!(pool.ledger().kept_off("label"), [no_unit]);

    // The report: `label` is written with no reason, and still waits beside `blocker`.
    let r = pool
        .apply(
            mag_by::Change::Report {
                member: with_units(&["u", "v"]),
            },
            3.0,
        )
        .unwrap()
        .clone();
    assert_eq!(r.kept_off.get("label"), Some(&vec![]));
    assert_eq!(pool.ledger().kept_off("label"), []);
    assert_eq!(pool.arrangement("label").unwrap().places, [Place::Waiting]);
    assert!(r.candidates.iter().any(|c| c.removed
        == Some(Removal::Memory {
            device: device("rented", 0)
        })));
}

/// A job submitted under the name of one that ended has reasons of its own, from its submission:
/// written with it even where they are the ended job's, and read from there on, none if none are
/// written.
#[test]
fn a_job_submitted_again_under_an_ended_job_s_name_is_kept_off_from_its_submission() {
    let mut pool = Pool::new(
        vec![member("a", Owner)],
        vec![offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.01)])],
    );
    let pinned_away = || {
        job(
            "j",
            1,
            vec![],
            vec![pinned(
                part("p", "u", Mark::Atomic, 1),
                Pin::Backend(Backend::Mlx),
            )],
            vec![],
        )
    };
    let pin = Removal::Pin {
        part: "p".into(),
        device: device("a", 0),
    };
    let r = pool.submit(pinned_away(), Stamp::default(), 0.0).unwrap();
    assert_eq!(r.kept_off["j"], std::slice::from_ref(&pin));
    pool.apply(mag_by::Change::End { job: "j".into() }, 1.0)
        .unwrap();
    let r = pool.submit(pinned_away(), Stamp::default(), 2.0).unwrap();
    assert_eq!(r.kept_off["j"], std::slice::from_ref(&pin));
    assert_eq!(pool.ledger().kept_off("j"), [pin]);
    // Submitted once more with no pin: kept off nothing, which is not written, and read as none,
    // the reader stopping at this submission.
    pool.apply(mag_by::Change::End { job: "j".into() }, 3.0)
        .unwrap();
    let free = job(
        "j",
        1,
        vec![],
        vec![part("p", "u", Mark::Atomic, 1)],
        vec![],
    );
    let r = pool.submit(free, Stamp::default(), 4.0).unwrap();
    assert!(r.kept_off.is_empty());
    assert_eq!(pool.ledger().kept_off("j"), []);
}
