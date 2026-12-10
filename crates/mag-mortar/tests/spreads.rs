//! Copies that leave out a device another job holds or wants: which ways are listed, how they
//! count toward the bound, and a job with no end the pool knows leaving no device out.

mod common;

use common::*;
use mag_by::{Backend, Change, Mark, Pin, Place, Record};
use mag_mortar::Pool;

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

/// A replicable job of the unit `u`, `n` parts of it.
fn replicable(name: &str, n: usize) -> mag_by::Graph {
    let parts: Vec<_> = (0..n)
        .map(|k| part(&format!("r{k}"), "u", Mark::Replicable, 1))
        .collect();
    let mut edges = vec![edge("items", Some("r0"))];
    edges.extend((1..n).map(|k| edge(&format!("r{}", k - 1), Some(&format!("r{k}")))));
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

#[test]
fn a_job_with_no_end_the_pool_knows_leaves_no_device_out() {
    // `infer` handed no items: no rule could bring back a device its copies left out, so none is
    // left out. Copies on the laptop and the workstation tie with waiting, 1.000, and it waits,
    // as before the copies could leave a device out.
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
    assert!((r.candidates[1].score.unwrap() - 1.0).abs() < 1e-9);
    assert_eq!(places(&pool, "infer"), [Place::Waiting]);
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
    pool.submit(blocker, Stamp::default(), 0.0).unwrap();
    for name in ["x", "y"] {
        let g = job(
            name,
            1,
            vec![input("items", Owner)],
            vec![
                part("a", "u", Mark::Atomic, 1),
                part("r", "u", Mark::Replicable, 1),
            ],
            vec![edge("items", Some("a")), edge("a", Some("r"))],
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
            edge("b", Some("r")),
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
    pool.submit(blocker, Stamp::default(), 0.0).unwrap();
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
