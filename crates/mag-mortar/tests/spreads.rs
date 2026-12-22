//! Copies that leave out a device another job holds or wants, and their return: a running job
//! with an end the pool knows spreads a copy onto a device as it is freed, priced as J6 prices a
//! move; and a job with no end the pool knows leaves no device out.

mod common;

use common::*;
use mag_by::{Backend, Change, Cost, DeviceId, Mark, Move, Need, Pin, Place, Record};
use mag_mortar::{ESTIMATE_BAND, EXHAUSTIVE, Pool};

/// A job of `parts` atomic parts of `u` that needs a million items a second, more than any
/// device here gives: each part may go on every device, and is listed there, but every placement
/// misses its need, so it waits.
fn unmet(name: &str, parts: usize) -> Change {
    let parts = (0..parts)
        .map(|i| part(&format!("p{i}"), "u", Mark::Atomic, 1))
        .collect();
    let mut g = job(name, 1, vec![], parts, vec![]);
    g.job.need = Need {
        rate_per_second: Some(1e6),
        deadline_seconds: None,
    };
    Change::Submit {
        service: false,
        graph: g,
        stamp: Stamp::default(),
        items: vec![],
    }
}

fn on(member: &str) -> Place {
    Place::On(device(member, 0))
}

fn copies(members: &[&str]) -> Place {
    Place::Copies(members.iter().map(|m| device(m, 0)).collect())
}

fn places(pool: &Pool, job: &str) -> Vec<Place> {
    pool.arrangement(job).unwrap().places.clone()
}

fn chosen(r: &Record) -> &mag_by::Candidate {
    &r.candidates[r
        .chosen
        .unwrap_or_else(|| panic!("a candidate chosen: {r:#?}"))]
}

/// Whether a candidate of `r` spreads `job` to `places`.
fn spread_listed(r: &Record, job: &str, to: &[Place]) -> bool {
    r.candidates.iter().any(|c| {
        c.moves.contains(&Move::Spread)
            && c.arrangements
                .iter()
                .any(|a| a.job == job && a.places == to)
    })
}

/// A replicable job of the unit `u`, `n` parts of it, each reading the input and giving a result,
/// so that each part's copies share the items ([`mag_by::Graph::shares`]).
fn replicable(name: &str, n: usize) -> mag_by::Graph {
    let parts: Vec<_> = (0..n)
        .map(|k| part(&format!("r{k}"), "u", Mark::Replicable, 1))
        .collect();
    let edges = (0..n)
        .flat_map(|k| {
            let r = format!("r{k}");
            [edge("items", Some(&r)), edge(&r, None)]
        })
        .collect();
    job(name, 1, vec![input("items", Owner)], parts, edges)
}

fn atomic(name: &str) -> mag_by::Graph {
    job(
        name,
        1,
        vec![input("items", Owner)],
        vec![part("p", "u", Mark::Atomic, 1)],
        vec![edge("items", Some("p"))],
    )
}

/// The pool of M-1's three-machine inference run once its server's card has left, every change at
/// one time: `atomic`, 200 items, on the laptop, and `infer`, 3925, in copies on the workstation
/// alone, the laptop left out (`j1_a_replicable_job_takes_the_device_no_one_holds…`).
fn m1_after_the_leave() -> Pool {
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
    pool.apply(submit_items(atomic("atomic"), 200), 0.0)
        .unwrap();
    pool.apply(submit_items(replicable("infer", 1), 3925), 0.0)
        .unwrap();
    pool.apply(
        Change::Leave {
            device: device("server", 0),
        },
        0.0,
    )
    .unwrap();
    assert_eq!(places(&pool, "atomic"), [on("laptop")]);
    assert_eq!(places(&pool, "infer"), [copies(&["workstation"])]);
    pool
}

/// The replay of `pool`'s ledger is the same pool: every record the same, and the next change
/// recorded alike, so the devices freed and not yet weighed came back too.
fn replays(pool: &Pool, next: Change, at: f64) {
    let mut again = Pool::replay(pool.ledger()).expect("replays");
    assert_eq!(again.ledger(), pool.ledger());
    let mut pool = pool.clone();
    let a = pool.apply(next.clone(), at).unwrap().clone();
    let b = again.apply(next, at).unwrap().clone();
    assert_eq!(a, b);
}

#[test]
fn copies_left_off_a_device_spread_onto_it_when_the_job_holding_it_is_done_ends_or_fails() {
    for end in [
        Change::Done {
            job: "atomic".into(),
        },
        Change::End {
            job: "atomic".into(),
        },
        Change::Failed {
            job: "atomic".into(),
            failure: mag_by::Failure {
                part: "p".into(),
                item: Some(0),
                member: "laptop".into(),
                reason: "a test".into(),
            },
        },
    ] {
        let mut pool = m1_after_the_leave();
        let r = pool.apply(end, 1.0).unwrap().clone();
        // Staying: 129.1 / 428.8 = 0.30107. The spread: the workstation's copy stays, so nothing
        // stops; 3925 items at 428.8 a second, over 428.8 alone: 1. The bands do not overlap: no
        // trial.
        assert!((r.candidates[0].score.unwrap() - 129.1 / 428.8).abs() < 1e-9);
        let c = chosen(&r);
        assert_eq!(c.moves, [Move::Spread]);
        assert!((c.score.unwrap() - 1.0).abs() < 1e-9, "{c:#?}");
        assert_eq!(c.moved[0].stop_seconds, 0.0);
        assert!(c.moved[0].trial_seconds.is_none());
        assert_eq!(places(&pool, "infer"), [copies(&["laptop", "workstation"])]);
        replays(&pool, tick("t"), 2.0);
    }
}

#[test]
fn a_job_with_no_end_the_pool_knows_leaves_no_device_out() {
    // `infer` handed no items: no rule could bring back a device its copies left out, so none is
    // left out. Its copies on the laptop and the workstation share the laptop with `atomic`, each
    // running 149.85 a second there, and score 149.85 / 299.7 + 278.95 / 428.8 = 1.151, more
    // than waiting: it is placed so, beside `atomic`, and the laptop is not left to `atomic`
    // alone, which would score 1.301.
    let cost = |rate: f64| [("u", 1.0 / rate)];
    let mut pool = Pool::new(
        vec![member("laptop", Owner), member("workstation", Owner)],
        vec![
            offer(device("laptop", 0), Backend::Mlx, 64, &cost(299.7)),
            offer(device("workstation", 0), Backend::Cuda, 16, &cost(129.1)),
        ],
    );
    pool.apply(submit_items(atomic("atomic"), 200), 0.0)
        .unwrap();
    let r = pool
        .submit(replicable("infer", 1), Stamp::default(), 0.0)
        .unwrap()
        .clone();
    assert_eq!(r.candidates.len(), 2, "{r:#?}");
    assert_eq!(
        r.candidates[1].arrangements[0].places,
        [copies(&["laptop", "workstation"])]
    );
    assert!((r.candidates[1].score.unwrap() - (0.5 + 278.95 / 428.8)).abs() < 1e-9);
    assert_eq!(places(&pool, "infer"), [copies(&["laptop", "workstation"])]);
}

/// Devices `a` (MLX), `b` (CUDA) and `c` (ROCm), one step of `u` 0.01 s on each; `pair`, of a
/// part pinned to MLX and one to ROCm, running on `a` and `c`; and `infer`, replicable, 1000
/// items, in copies on `b` alone: leaving out `a` and `c` at once.
fn beside_a_pair() -> (Pool, Record) {
    let costs = [("u", 0.01)];
    let mut pool = Pool::new(
        vec![member("a", Owner), member("b", Owner), member("c", Owner)],
        vec![
            offer(device("a", 0), Backend::Mlx, 16, &costs),
            offer(device("b", 0), Backend::Cuda, 16, &costs),
            offer(device("c", 0), Backend::Rocm, 16, &costs),
        ],
    );
    let pair = job(
        "pair",
        1,
        vec![input("items", Owner)],
        vec![
            pinned(part("p", "u", Mark::Atomic, 1), Pin::Backend(Backend::Mlx)),
            pinned(part("q", "u", Mark::Atomic, 1), Pin::Backend(Backend::Rocm)),
        ],
        vec![edge("items", Some("p")), edge("p", Some("q"))],
    );
    pool.apply(submit_items(pair, 1000), 0.0).unwrap();
    assert_eq!(places(&pool, "pair"), [on("a"), on("c")]);
    let r = pool
        .apply(submit_items(replicable("infer", 1), 1000), 0.0)
        .unwrap()
        .clone();
    (pool, r)
}

#[test]
fn copies_may_leave_out_every_device_they_contend_for_at_once() {
    // `pair` keeps its rate only where `infer` leaves both `a` and `c` out: 1 + 100 / 300 =
    // 1.333, `infer` at 100 a second on `b` against 300 on all three alone. Leaving out one of
    // them still shares the other with `pair`.
    let (pool, r) = beside_a_pair();
    assert!(
        (chosen(&r).score.unwrap() - (1.0 + 1.0 / 3.0)).abs() < 1e-9,
        "{r:#?}"
    );
    assert_eq!(places(&pool, "infer"), [copies(&["b"])]);
}

#[test]
fn copies_spread_onto_a_device_a_leave_frees() {
    // `c` leaves: `pair`'s ROCm part has nowhere to go and it waits, so `a` is freed before the
    // loop runs, and `infer` spreads onto it in the same run.
    let (mut pool, _) = beside_a_pair();
    let r = pool
        .apply(
            Change::Leave {
                device: device("c", 0),
            },
            1.0,
        )
        .unwrap()
        .clone();
    assert_eq!(places(&pool, "pair"), [Place::Waiting, Place::Waiting]);
    assert_eq!(chosen(&r).moves, [Move::Wait, Move::Spread], "{r:#?}");
    assert_eq!(places(&pool, "infer"), [copies(&["a", "b"])]);
    replays(&pool, tick("t"), 2.0);
}

#[test]
fn copies_spread_onto_two_devices_freed_at_once_each_alone_or_both() {
    // `pair` done frees `a` and `c`: `infer` may spread onto `a`, onto `c`, or onto both at
    // once, and both pays most.
    let (mut pool, _) = beside_a_pair();
    let r = pool
        .apply(Change::Done { job: "pair".into() }, 1.0)
        .unwrap()
        .clone();
    assert_eq!(r.candidates.len(), 4, "{r:#?}");
    for to in [&["a", "b"][..], &["b", "c"], &["a", "b", "c"]] {
        assert!(spread_listed(&r, "infer", &[copies(to)]), "{to:?}: {r:#?}");
    }
    assert_eq!(places(&pool, "infer"), [copies(&["a", "b", "c"])]);
}

#[test]
fn copies_spread_onto_a_device_a_lowered_trust_frees() {
    // `kept` reads data kept at `owner`, on `a` alone; `a` reports itself at `outside`, so `kept`
    // leaves it, and `infer`, whose items any member may read, spreads onto it.
    let costs = [("u", 0.01)];
    let mut pool = Pool::new(
        vec![member("a", Owner), member("b", Owner)],
        vec![
            offer(device("a", 0), Backend::Cuda, 16, &costs),
            offer(device("b", 0), Backend::Cuda, 16, &costs),
        ],
    );
    let only_a = Stamp {
        devices: Some(vec![device("a", 0)]),
        ..Stamp::default()
    };
    let mut kept = submit_items(atomic("kept"), 1000);
    if let Change::Submit { stamp, .. } = &mut kept {
        *stamp = only_a;
    }
    pool.apply(kept, 0.0).unwrap();
    let mut infer = replicable("infer", 1);
    infer.inputs[0].keep = Outside;
    pool.apply(submit_items(infer, 1000), 0.0).unwrap();
    assert_eq!(places(&pool, "infer"), [copies(&["b"])]);
    let r = pool
        .apply(
            Change::Report {
                member: member("a", Outside),
            },
            1.0,
        )
        .unwrap()
        .clone();
    assert_eq!(r.lowered, ["a"]);
    assert_eq!(places(&pool, "kept"), [Place::Waiting]);
    assert!(chosen(&r).moves.contains(&Move::Spread), "{r:#?}");
    assert_eq!(places(&pool, "infer"), [copies(&["a", "b"])]);
    replays(&pool, tick("t"), 2.0);
}

/// Devices `a` and `b`; `mover`, atomic, on `a`, 0.01 s a step there and 0.02 on `b`; and
/// `infer`, replicable, kept to `a` and `b` by its stamp, in copies on `b` alone.
fn beside_a_mover() -> Pool {
    let mut pool = Pool::new(
        vec![member("a", Owner), member("b", Owner), member("d", Owner)],
        vec![
            offer(
                device("a", 0),
                Backend::Cuda,
                16,
                &[("u", 0.01), ("v", 0.01)],
            ),
            offer(
                device("b", 0),
                Backend::Cuda,
                16,
                &[("u", 0.02), ("v", 0.01)],
            ),
        ],
    );
    pool.apply(submit_items(atomic("mover"), 100_000), 0.0)
        .unwrap();
    assert_eq!(places(&pool, "mover"), [on("a")]);
    let mut infer = job(
        "infer",
        1,
        vec![input("items", Owner)],
        vec![part("r", "v", Mark::Replicable, 1)],
        vec![edge("items", Some("r"))],
    );
    infer.job.name = "infer".into();
    let mut change = submit_items(infer, 100_000);
    if let Change::Submit { stamp, .. } = &mut change {
        stamp.devices = Some(vec![device("a", 0), device("b", 0)]);
    }
    pool.apply(change, 0.0).unwrap();
    assert_eq!(places(&pool, "infer"), [copies(&["b"])]);
    pool
}

#[test]
fn a_device_a_move_frees_is_weighed_at_the_next_run() {
    // `d` joins, ten times as fast at `u`: `mover` moves to it (J6), freeing `a`. That run has
    // chosen already, so `a` is weighed at the next: a job arriving that waits.
    let mut pool = beside_a_mover();
    let r = pool
        .apply(
            Change::Join {
                member: None,
                offer: offer(device("d", 0), Backend::Cuda, 16, &[("u", 0.001)]),
            },
            1.0,
        )
        .unwrap()
        .clone();
    assert_eq!(places(&pool, "mover"), [on("d")], "{r:#?}");
    assert!(!spread_listed(&r, "infer", &[copies(&["a", "b"])]));
    assert_eq!(places(&pool, "infer"), [copies(&["b"])]);
    // Replayed to here, the pool weighs `a` at the next run as this one does.
    replays(&pool, tick("t"), 2.0);
    let r = pool.apply(tick("t"), 2.0).unwrap().clone();
    assert!(chosen(&r).moves.contains(&Move::Spread), "{r:#?}");
    assert_eq!(places(&pool, "infer"), [copies(&["a", "b"])]);
    // Weighed once: the next run weighs nothing more.
    let r = pool.apply(tick("u"), 3.0).unwrap().clone();
    assert!(!r.candidates.iter().any(|c| c.moves.contains(&Move::Spread)));
}

#[test]
fn a_device_freed_past_the_bound_stays_to_be_weighed_under_it() {
    // Six jobs that wait on a need no device meets, each with 2 + 1 choices on the two devices:
    // 3⁶ = 729 candidates, greedy. `atomic` done frees the laptop, and no spread is weighed; one
    // job withdrawn brings it to 243, and `infer`'s one spread to 486, under the bound: made.
    let mut pool = m1_after_the_leave();
    for name in ["t0", "t1", "t2", "t3", "t4", "t5"] {
        pool.apply(unmet(name, 1), 0.0).unwrap();
        assert_eq!(places(&pool, name), [Place::Waiting]);
    }
    let r = pool
        .apply(
            Change::Done {
                job: "atomic".into(),
            },
            1.0,
        )
        .unwrap()
        .clone();
    assert!(r.greedy);
    assert!(!r.candidates.iter().any(|c| c.moves.contains(&Move::Spread)));
    assert_eq!(places(&pool, "infer"), [copies(&["workstation"])]);
    replays(&pool, Change::End { job: "t0".into() }, 2.0);
    let r = pool
        .apply(Change::End { job: "t0".into() }, 2.0)
        .unwrap()
        .clone();
    assert!(!r.greedy);
    assert_eq!(r.candidates.len(), 486, "{}", r.candidates.len());
    assert!(chosen(&r).moves.contains(&Move::Spread));
    assert_eq!(places(&pool, "infer"), [copies(&["laptop", "workstation"])]);
}

/// `wide`, of `r` replicable parts of `u`, 1000 items, on `b` alone beside `pair` on `a` and `c`
/// (as [`beside_a_pair`]).
fn wide_beside_a_pair(r: usize) -> Pool {
    let (mut pool, _) = beside_a_pair();
    pool.apply(
        Change::End {
            job: "infer".into(),
        },
        0.0,
    )
    .unwrap();
    pool.apply(submit_items(replicable("wide", r), 1000), 0.0)
        .unwrap();
    assert!(places(&pool, "wide").iter().all(|p| *p == copies(&["b"])));
    pool
}

#[test]
fn a_spread_has_a_way_for_each_set_of_parts_on_each_freed_device_and_one_onto_all() {
    // Two parts, two devices freed: 3 ways on each, and both parts on both, 7, and staying: 8.
    let mut pool = wide_beside_a_pair(2);
    let r = pool
        .apply(Change::Done { job: "pair".into() }, 1.0)
        .unwrap()
        .clone();
    assert_eq!(r.candidates.len(), 8, "{r:#?}");
}

#[test]
fn the_ways_to_spread_count_toward_the_bound() {
    // Eight parts: 2⁸ − 1 = 255 ways a device. `unmet`, of two parts, waits on a need no device
    // meets. `c` leaves and frees `a`; `pair` waits with no device for `q`, one choice, and
    // `unmet` has 1 + 2 × 2 = 5 on the two devices left: 5 × 256, past the bound. So no spread is
    // weighed, and `a` stays to be.
    let mut pool = wide_beside_a_pair(8);
    pool.apply(unmet("unmet", 2), 0.0).unwrap();
    assert_eq!(places(&pool, "unmet"), [Place::Waiting, Place::Waiting]);
    let r = pool
        .apply(
            Change::Leave {
                device: device("c", 0),
            },
            1.0,
        )
        .unwrap()
        .clone();
    assert!(!r.candidates.iter().any(|c| c.moves.contains(&Move::Spread)));
    assert_eq!(r.candidates.len(), 5, "{r:#?}");
    // `unmet` withdrawn: `pair` has its one choice, and 256 candidates are listed, the spreads
    // onto `a`.
    let r = pool
        .apply(
            Change::End {
                job: "unmet".into(),
            },
            2.0,
        )
        .unwrap()
        .clone();
    assert_eq!(r.candidates.len(), 256, "{}", r.candidates.len());
    assert!(r.candidates.len() <= EXHAUSTIVE);

    // Two devices freed at once: 2 × 255 + 1 = 511 sets, past the bound, so `wide` has one way a
    // device, all eight parts there, and the one onto both: 3 ways and staying, 4 candidates.
    let mut pool = wide_beside_a_pair(8);
    let r = pool
        .apply(Change::Done { job: "pair".into() }, 1.0)
        .unwrap()
        .clone();
    assert_eq!(r.candidates.len(), 4, "{r:#?}");
    let ways: Vec<&Vec<Place>> = r.candidates[1..]
        .iter()
        .map(|c| &c.arrangements[0].places)
        .collect();
    for on in [&["a", "b"][..], &["b", "c"], &["a", "b", "c"]] {
        assert!(
            ways.iter().any(|w| w.iter().all(|p| *p == copies(on))),
            "{on:?}: {ways:?}"
        );
    }
}

/// Two waiting jobs, each of an atomic part and a replicable one, 1000 items, and a blocker that
/// fills every device of `n`: once it ends, both are placed in one run.
fn two_behind_a_blocker(n: u32) -> Record {
    let names: Vec<String> = (0..n).map(|i| format!("m{i}")).collect();
    let mut pool = Pool::new(
        names.iter().map(|m| member(m, Owner)).collect(),
        names
            .iter()
            .map(|m| offer(device(m, 0), Backend::Cuda, 16, &[("u", 0.01)]))
            .collect(),
    );
    let blocker = job(
        "blocker",
        1,
        vec![input("i", Owner)],
        vec![part("b", "u", Mark::Replicable, 16)],
        vec![edge("i", Some("b"))],
    );
    // The blocker has an end, so that it is not squeezed for the jobs that wait behind it.
    pool.apply(submit_items(blocker, 1000), 0.0).unwrap();
    for name in ["x", "y"] {
        let g = job(
            name,
            1,
            vec![input("items", Owner)],
            vec![
                part("a", "u", Mark::Atomic, 1),
                part("r", "u", Mark::Replicable, 1),
            ],
            vec![edge("items", Some("a")), edge("items", Some("r"))],
        );
        pool.apply(submit_items(g, 1000), 0.0).unwrap();
        assert_eq!(places(&pool, name), [Place::Waiting, Place::Waiting]);
    }
    pool.apply(
        Change::End {
            job: "blocker".into(),
        },
        1.0,
    )
    .unwrap()
    .clone()
}

#[test]
fn where_the_ways_to_leave_devices_out_pass_the_bound_each_job_has_one_as_before() {
    // 4 devices: each job may contend for every device, the other placed beside it: (4 × (1 + 4
    // + 1) + 1)² = 625, past the bound; with one way a job, (4 + 1)² = 25, listed: the candidates
    // before the copies could leave a device out, and the same choice.
    let r = two_behind_a_blocker(4);
    assert!(!r.greedy);
    assert_eq!(r.candidates.len(), 25, "{}", r.candidates.len());
    for c in &r.candidates {
        for a in &c.arrangements {
            if let Place::Copies(d) = &a.places[1] {
                assert_eq!(d.len(), 4, "{c:#?}");
            }
        }
    }
    // 3 devices: (3 × 6 + 1)² = 361, listed with the ways, and a device left out is chosen.
    let r = two_behind_a_blocker(3);
    assert!(!r.greedy);
    assert!(r.candidates.len() > 16);
    assert!(
        chosen(&r)
            .arrangements
            .iter()
            .any(|a| { matches!(&a.places[1], Place::Copies(d) if d.len() < 3) }),
        "{r:#?}"
    );
}

#[test]
fn the_count_takes_all_at_once_as_a_way_where_two_or_more_are_contended() {
    // 8 devices, `wide` of two atomic parts and a replicable one arriving beside a job on six of
    // them: 64 × (1 + 6 + 1) + 1 = 513, past the bound, where without the way that leaves all
    // six out it would be 449. So one way: 65 candidates.
    let names: Vec<String> = (0..8).map(|i| format!("m{i}")).collect();
    let mut pool = Pool::new(
        names.iter().map(|m| member(m, Owner)).collect(),
        names
            .iter()
            .map(|m| offer(device(m, 0), Backend::Cuda, 16, &[("u", 0.01), ("r", 0.01)]))
            .collect(),
    );
    let mut six = submit_items(replicable("six", 1), 1000);
    if let Change::Submit { stamp, .. } = &mut six {
        stamp.devices = Some((0..6).map(|i| device(&format!("m{i}"), 0)).collect());
    }
    pool.apply(six, 0.0).unwrap();
    assert!(matches!(&places(&pool, "six")[0], Place::Copies(d) if d.len() == 6));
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
    let r = pool.apply(submit_items(wide, 1000), 1.0).unwrap().clone();
    assert!(!r.greedy);
    assert_eq!(r.candidates.len(), 65, "{}", r.candidates.len());
}

#[test]
fn copies_may_leave_out_a_device_a_job_placed_after_them_wants() {
    // `fan`, replicable, and `pin`, pinned to MLX, wait behind a blocker. `fan` is placed first;
    // `pin` wants `a`, the MLX card. Copies on both share `a` with `pin`; copies on `b` alone
    // leave it to `pin`, which only a device wanted by a job placed after counts.
    let mut pool = Pool::new(
        vec![member("a", Owner), member("b", Owner)],
        vec![
            offer(device("a", 0), Backend::Mlx, 16, &[("u", 0.01)]),
            offer(device("b", 0), Backend::Cuda, 16, &[("u", 0.01)]),
        ],
    );
    let blocker = job(
        "blocker",
        1,
        vec![input("i", Owner)],
        vec![part("b", "u", Mark::Replicable, 16)],
        vec![edge("i", Some("b"))],
    );
    // The blocker has an end, so that it is not squeezed for the jobs that wait behind it.
    pool.apply(submit_items(blocker, 1000), 0.0).unwrap();
    pool.apply(submit_items(replicable("fan", 1), 1000), 0.0)
        .unwrap();
    let pin = job(
        "pin",
        1,
        vec![input("items", Owner)],
        vec![pinned(
            part("p", "u", Mark::Atomic, 1),
            Pin::Backend(Backend::Mlx),
        )],
        vec![edge("items", Some("p"))],
    );
    pool.apply(submit_items(pin, 1000), 0.0).unwrap();
    let r = pool
        .apply(
            Change::End {
                job: "blocker".into(),
            },
            1.0,
        )
        .unwrap()
        .clone();
    // `pin` alone on `a`, 1, and `fan` on `b` alone, 100 / 200, both having waited 1 s: 1.5 × (1
    // + 1 / 60) = 1.525, against 1.017 for copies on both beside `pin`.
    assert!(
        (chosen(&r).score.unwrap() - 1.5 * (1.0 + 1.0 / 60.0)).abs() < 1e-9,
        "{r:#?}"
    );
    assert_eq!(places(&pool, "fan"), [copies(&["b"])]);
    assert_eq!(places(&pool, "pin"), [on("a")]);
}

#[test]
fn a_trial_gone_back_frees_its_device_for_the_next_run() {
    // `map` moves on trial to `b`, an estimate; `infer`, kept to `b` and `c` by its stamp, takes
    // `c` alone, leaving out `b`. Eight slow steps on `b` send `map` back to `a`: `b` is freed by
    // a step, which runs no loop, and is weighed at the next run.
    let mut pool = Pool::new(
        ["a", "b", "c"].iter().map(|m| member(m, Owner)).collect(),
        vec![offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.1)])],
    );
    pool.apply(submit_items(atomic("map"), 1000), 0.0).unwrap();
    let mut t = 0.0;
    let mut next = |pool: &mut Pool, mut change: Change| {
        if let Change::Step {
            job, arrangement, ..
        } = &mut change
        {
            *arrangement = pool.arranged(job).unwrap_or(0);
        }
        t += 0.001;
        pool.apply(change, t).unwrap().clone()
    };
    let step = |item: u64, member: &str, seconds: f64| Change::Step {
        job: "map".into(),
        part: "p".into(),
        item,
        device: DeviceId {
            member: member.into(),
            index: 0,
        },
        arrangement: 0,
        seconds,
        settled: true,
        copy: 0,
        sent: 0,
        version: 0,
        seed: None,
        took: vec![],
    };
    for item in 0..10 {
        next(&mut pool, step(item, "a", 0.1));
        next(
            &mut pool,
            Change::Result {
                job: "map".into(),
                part: "p".into(),
                item,
                member: "a".into(),
                hash: format!("sha256:r{item}"),
                dtype: mag_by::Dtype::Bf16,
                shape: vec![1],
            },
        );
    }
    let mut b = offer(device("b", 0), Backend::Cuda, 16, &[]);
    b.costs = vec![
        Cost {
            unit: unit("u"),
            seconds_per_step: 0.05,
            band: ESTIMATE_BAND,
            estimate: true,
        },
        Cost {
            unit: unit("v"),
            seconds_per_step: 0.01,
            band: 0.05,
            estimate: false,
        },
    ];
    next(
        &mut pool,
        Change::Join {
            member: None,
            offer: b,
        },
    );
    assert_eq!(places(&pool, "map"), [on("b")]);
    next(
        &mut pool,
        Change::Join {
            member: None,
            offer: offer(device("c", 0), Backend::Cuda, 16, &[("v", 0.01)]),
        },
    );
    let infer = job(
        "infer",
        1,
        vec![input("items", Owner)],
        vec![part("r", "v", Mark::Replicable, 1)],
        vec![edge("items", Some("r"))],
    );
    let mut change = submit_items(infer, 100_000);
    if let Change::Submit { stamp, .. } = &mut change {
        stamp.devices = Some(vec![device("b", 0), device("c", 0)]);
    }
    next(&mut pool, change);
    assert_eq!(places(&pool, "infer"), [copies(&["c"])]);
    for item in 10..26 {
        next(&mut pool, step(item, "b", 0.2));
    }
    assert_eq!(places(&pool, "map"), [on("a")]);
    assert_eq!(places(&pool, "infer"), [copies(&["c"])]);
    replays(&pool, tick("t"), 1.0);
    let r = pool.apply(tick("t"), 1.0).unwrap().clone();
    assert!(chosen(&r).moves.contains(&Move::Spread), "{r:#?}");
    assert_eq!(places(&pool, "infer"), [copies(&["b", "c"])]);
}

#[test]
fn a_job_whose_sets_pass_the_bound_has_one_way_a_device_and_stops_no_other() {
    // `pair` on `a` and `c`; `infer`, of one part, kept by its stamp to `a`, `b` and `c`, on `b`;
    // `wide`, of nine, kept to `a`, `c` and `d`, on `d`. `pair` done frees `a` and `c`. `wide`'s
    // sets would be 2 × (2⁹ − 1) + 1 = 1023, past the bound, so it has one way a device, all nine
    // parts there, and the one onto both: 3, as `infer` has. (3 + 1) × (3 + 1) = 16 candidates,
    // every one listed: `wide`'s one way a device stops none of `infer`'s. The copies there stay
    // as more begin, so no way stops anything, and the scores are of rates alone. A step of
    // `infer`'s takes twice as long on `c` as elsewhere, and one of `wide`'s on `a`: so each job
    // taking the device it is fast on wins, 200 of its best 250 each, 0.8 + 0.8 = 1.6, against
    // 0.4 + 0.4 staying, 1.5 where one of them takes both and shares one, and 1.4 where one takes
    // both alone. Nothing is left to weigh after.
    let costs = |u: f64, v: f64| [("u", u), ("v", v)];
    let mut pool = Pool::new(
        ["a", "b", "c", "d"]
            .iter()
            .map(|m| member(m, Owner))
            .collect(),
        vec![
            offer(device("a", 0), Backend::Mlx, 16, &costs(0.01, 0.02)),
            offer(device("b", 0), Backend::Cuda, 16, &costs(0.01, 0.01)),
            offer(device("c", 0), Backend::Rocm, 16, &costs(0.02, 0.01)),
            offer(device("d", 0), Backend::Cuda, 16, &costs(0.01, 0.01)),
        ],
    );
    let pair = job(
        "pair",
        1,
        vec![input("items", Owner)],
        vec![
            pinned(part("p", "u", Mark::Atomic, 1), Pin::Backend(Backend::Mlx)),
            pinned(part("q", "v", Mark::Atomic, 1), Pin::Backend(Backend::Rocm)),
        ],
        vec![edge("items", Some("p")), edge("p", Some("q"))],
    );
    pool.apply(submit_items(pair, 1000), 0.0).unwrap();
    for (name, parts, to) in [("infer", 1, ["a", "b", "c"]), ("wide", 9, ["a", "c", "d"])] {
        let mut graph = replicable(name, parts);
        if name == "wide" {
            graph
                .parts
                .iter_mut()
                .for_each(|p| p.unit.name = "v".into());
        }
        let mut change = submit_items(graph, 1000);
        if let Change::Submit { stamp, .. } = &mut change {
            stamp.devices = Some(to.iter().map(|m| device(m, 0)).collect());
        }
        pool.apply(change, 0.0).unwrap();
    }
    assert_eq!(places(&pool, "pair"), [on("a"), on("c")]);
    assert_eq!(places(&pool, "infer"), [copies(&["b"])]);
    assert!(places(&pool, "wide").iter().all(|p| *p == copies(&["d"])));
    let r = pool
        .apply(Change::Done { job: "pair".into() }, 1.0)
        .unwrap()
        .clone();
    assert_eq!(r.candidates.len(), 16, "{r:#?}");
    assert!((chosen(&r).score.unwrap() - 1.6).abs() < 1e-9, "{r:#?}");
    assert_eq!(chosen(&r).moved.len(), 2, "{r:#?}");
    assert!(chosen(&r).moved.iter().all(|m| m.stop_seconds == 0.0));
    assert_eq!(places(&pool, "infer"), [copies(&["a", "b"])]);
    assert!(
        places(&pool, "wide")
            .iter()
            .all(|p| *p == copies(&["c", "d"]))
    );
    assert!(r.candidates.iter().any(|c| {
        c.arrangements
            .iter()
            .any(|a| a.job == "infer" && a.places == [copies(&["a", "b", "c"])])
    }));
    replays(&pool, tick("t"), 2.0);
    let r = pool.apply(tick("t"), 2.0).unwrap().clone();
    assert!(!r.candidates.iter().any(|c| c.moves.contains(&Move::Spread)));
}

#[test]
fn a_job_of_twenty_replicable_parts_has_its_sets_counted_and_one_way_built() {
    // Twenty parts of 1 MiB each. `c` leaves and `pair` waits, freeing `a`: 2²⁰ − 1 sets onto it,
    // counted, past the bound, and none of the million built; the one way built is every part
    // on `a` too.
    let (mut pool, _) = beside_a_pair();
    pool.apply(
        Change::End {
            job: "infer".into(),
        },
        0.0,
    )
    .unwrap();
    let mut wide = replicable("wide", 20);
    wide.parts.iter_mut().for_each(|p| p.memory_bytes = 1 << 20);
    pool.apply(submit_items(wide, 1000), 0.0).unwrap();
    assert!(places(&pool, "wide").iter().all(|p| *p == copies(&["b"])));
    let r = pool
        .apply(
            Change::Leave {
                device: device("c", 0),
            },
            1.0,
        )
        .unwrap()
        .clone();
    let mut spread: Vec<&Vec<Place>> = r
        .candidates
        .iter()
        .filter(|c| c.moves.contains(&Move::Spread))
        .flat_map(|c| c.arrangements.iter().filter(|a| a.job == "wide"))
        .map(|a| &a.places)
        .collect();
    spread.sort_by_key(|w| format!("{w:?}"));
    spread.dedup();
    assert_eq!(spread.len(), 1, "{spread:?}");
    assert!(
        spread
            .iter()
            .all(|w| w.iter().all(|p| *p == copies(&["a", "b"])))
    );
}

#[test]
fn a_job_of_seventy_parts_with_a_copy_on_the_freed_device_already_has_no_spread() {
    // `infer` and `wide`, of seventy parts, both have copies on `b` alone. `infer` ends, freeing
    // `b`, where each of `wide`'s parts has a copy: nothing to add, so no set of them is tried,
    // of 2⁷⁰ − 1, and none overflows.
    let costs = [("u", 0.01)];
    let mut pool = Pool::new(
        vec![member("b", Owner)],
        vec![offer(device("b", 0), Backend::Cuda, 16, &costs)],
    );
    pool.apply(submit_items(replicable("infer", 1), 1000), 0.0)
        .unwrap();
    let mut wide = replicable("wide", 70);
    wide.parts.iter_mut().for_each(|p| p.memory_bytes = 1 << 20);
    // Sharing `b` ties with waiting, 0.5 + 0.5 against 1; six seconds of waiting place it.
    pool.apply(submit_items(wide, 1000), 0.0).unwrap();
    pool.apply(tick("t"), 6.0).unwrap();
    assert_eq!(places(&pool, "infer"), [copies(&["b"])]);
    assert!(places(&pool, "wide").iter().all(|p| *p == copies(&["b"])));
    let r = pool
        .apply(
            Change::End {
                job: "infer".into(),
            },
            1.0,
        )
        .unwrap()
        .clone();
    assert!(!r.candidates.iter().any(|c| c.moves.contains(&Move::Spread)));
}

#[test]
fn a_device_freed_or_joined_while_a_job_is_on_trial_is_weighed_once_the_trial_is_over() {
    // `atomic`, kept to `c`, runs there; `infer`, 1000 items, takes `a` alone, leaving `c` out.
    // `b` joins with an estimate, and `infer` spreads onto it on trial. `atomic` ends during the
    // trial, and `d` joins: a job on trial has no spread, so both stay to be weighed. Sixteen
    // steps on `b` end the trial, `infer` staying; a step runs no loop, so a tick is due, which
    // weighs `c` and `d`, and `infer` spreads onto both.
    let mut pool = Pool::new(
        (["a", "b", "c", "d"].iter())
            .map(|m| member(m, Owner))
            .collect(),
        vec![
            offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.1)]),
            offer(device("c", 0), Backend::Cuda, 16, &[("u", 0.1)]),
        ],
    );
    let mut atomic = submit_items(atomic("atomic"), 1000);
    if let Change::Submit { stamp, .. } = &mut atomic {
        stamp.devices = Some(vec![device("c", 0)]);
    }
    pool.apply(atomic, 0.0).unwrap();
    pool.apply(submit_items(replicable("infer", 1), 1000), 0.0)
        .unwrap();
    assert_eq!(places(&pool, "atomic"), [on("c")]);
    assert_eq!(places(&pool, "infer"), [copies(&["a"])]);
    let mut t = 0.0;
    let mut next = |pool: &mut Pool, mut change: Change| {
        if let Change::Step {
            job, arrangement, ..
        } = &mut change
        {
            *arrangement = pool.arranged(job).unwrap_or(0);
        }
        t += 0.001;
        pool.apply(change, t).unwrap().clone()
    };
    let step = |item: u64, member: &str, seconds: f64| Change::Step {
        job: "infer".into(),
        part: "r0".into(),
        item,
        device: device(member, 0),
        arrangement: 0,
        seconds,
        settled: true,
        copy: 0,
        sent: 0,
        version: 0,
        seed: None,
        took: vec![],
    };
    for item in 0..10 {
        next(&mut pool, step(item, "a", 0.1));
    }
    let mut b = offer(device("b", 0), Backend::Cuda, 16, &[]);
    b.costs = vec![Cost {
        unit: unit("u"),
        seconds_per_step: 0.1,
        band: ESTIMATE_BAND,
        estimate: true,
    }];
    let r = next(
        &mut pool,
        Change::Join {
            member: None,
            offer: b,
        },
    );
    assert!(
        chosen(&r).moved.iter().any(|m| m.trial_seconds.is_some()),
        "{r:#?}"
    );
    assert_eq!(places(&pool, "infer"), [copies(&["a", "b"])]);
    let r = next(
        &mut pool,
        Change::End {
            job: "atomic".into(),
        },
    );
    assert!(r.trials.is_empty(), "{r:#?}");
    assert!(!r.candidates.iter().any(|c| c.moves.contains(&Move::Spread)));
    let r = next(
        &mut pool,
        Change::Join {
            member: None,
            offer: offer(device("d", 0), Backend::Cuda, 16, &[("u", 0.1)]),
        },
    );
    assert!(!r.candidates.iter().any(|c| c.moves.contains(&Move::Spread)));
    assert_eq!(places(&pool, "infer"), [copies(&["a", "b"])]);
    assert!(!pool.freed_due());
    // Sixteen steps on `b`, the runner's settled window and as many past it, each item's result
    // in after its step.
    let mut ended = Vec::new();
    for item in 10..26 {
        ended.extend(next(&mut pool, step(item, "b", 0.05)).trials);
        next(
            &mut pool,
            Change::Result {
                job: "infer".into(),
                part: "r0".into(),
                item,
                member: "b".into(),
                hash: format!("sha256:r{item}"),
                dtype: mag_by::Dtype::Bf16,
                shape: vec![1],
            },
        );
    }
    assert_eq!(ended.len(), 1, "{ended:#?}");
    assert!(!ended[0].went_back, "{ended:#?}");
    assert!(pool.freed_due());
    replays(&pool, Change::Tick, 1.0);
    let r = pool.apply(Change::Tick, 1.0).unwrap().clone();
    assert!(chosen(&r).moves.contains(&Move::Spread), "{r:#?}");
    assert_eq!(places(&pool, "infer"), [copies(&["a", "b", "c", "d"])]);
    assert!(!pool.freed_due());
}

/// As a device freed past the bound: one that joins there is weighed for no spread then, and is
/// on the next run under the bound. No tick is due for it: the next run would list no more.
#[test]
fn a_device_that_joins_past_the_bound_stays_to_be_weighed_under_it() {
    let mut pool = Pool::new(
        ["a", "b"].iter().map(|m| member(m, Owner)).collect(),
        vec![offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.1)])],
    );
    pool.apply(submit_items(replicable("infer", 1), 1000), 0.0)
        .unwrap();
    // Six jobs that wait on a need no device meets: 2 + 1 choices each once `b` is there.
    for name in ["t0", "t1", "t2", "t3", "t4", "t5"] {
        pool.apply(unmet(name, 1), 0.0).unwrap();
    }
    let join = Change::Join {
        member: None,
        offer: offer(device("b", 0), Backend::Cuda, 16, &[("u", 0.1)]),
    };
    let r = pool.apply(join, 1.0).unwrap().clone();
    assert!(r.greedy);
    assert_eq!(places(&pool, "infer"), [copies(&["a"])]);
    assert!(!pool.freed_due());
    replays(&pool, Change::End { job: "t0".into() }, 2.0);
    let r = pool
        .apply(Change::End { job: "t0".into() }, 2.0)
        .unwrap()
        .clone();
    assert!(!r.greedy);
    assert!(chosen(&r).moves.contains(&Move::Spread), "{r:#?}");
    assert_eq!(places(&pool, "infer"), [copies(&["a", "b"])]);
    assert!(!pool.freed_due());
}

/// A device freed by a move waits to be weighed too, and no tick is due for it where no job that
/// runs may take a copy there.
#[test]
fn no_tick_is_due_for_a_freed_device_no_job_may_take_a_copy_on() {
    let mut pool = Pool::new(
        ["a", "b"].iter().map(|m| member(m, Owner)).collect(),
        vec![offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.1)])],
    );
    pool.apply(submit_items(atomic("one"), 1000), 0.0).unwrap();
    let join = Change::Join {
        member: None,
        offer: offer(device("b", 0), Backend::Cuda, 16, &[("u", 0.01)]),
    };
    pool.apply(join, 1.0).unwrap();
    assert_eq!(places(&pool, "one"), [on("b")]);
    assert!(!pool.freed_due());
}
