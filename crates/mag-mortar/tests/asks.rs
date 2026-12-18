//! What the pool asks of its host: the kind of device it most wants while jobs wait, and the
//! members it would give back once they have held no part for the idle time.

mod common;

use common::*;
use mag_by::{Backend, DeviceKind, Dtype, Ledger, Mark, Pin, Place, Tolerance};
use mag_mortar::Pool;

const GIB: u64 = 1 << 30;

/// The kind the test jobs' parts ask for: `common`'s parts are of tolerance bf16, and their edges
/// carry bf16.
fn kind(memory_gib: u64, edges: bool) -> DeviceKind {
    DeviceKind {
        memory_bytes: Some(memory_gib * GIB),
        tolerances: vec![Tolerance::Bf16],
        dtypes: if edges { vec![Dtype::Bf16] } else { vec![] },
        ..DeviceKind::default()
    }
}

fn one_part(name: &str, priority: u32, memory_gib: u64) -> mag_by::Graph {
    job(
        name,
        priority,
        vec![],
        vec![part("p", "u", Mark::Atomic, memory_gib)],
        vec![],
    )
}

fn waits(pool: &Pool, job: &str) -> bool {
    pool.arrangement(job)
        .unwrap()
        .places
        .iter()
        .any(|p| matches!(p, Place::Waiting))
}

#[test]
fn a_job_wanting_more_memory_asks_for_a_device_with_that_much_and_one_joining_places_it() {
    let mut pool = Pool::new(
        vec![member("a", Owner)],
        vec![offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.01)])],
    );
    assert_eq!(pool.wants(0.0), None);
    pool.submit(one_part("big", 1, 24), Stamp::default(), 0.0)
        .unwrap();
    assert!(waits(&pool, "big"));
    let wanted = pool.wants(1.0).unwrap();
    assert_eq!(wanted, kind(24, false));
    // Asking changes nothing.
    assert_eq!(pool.records().len(), 1);
    assert_eq!(pool.describe().at, 0.0);

    // A device of that kind, from a member the host trusts least, joins and takes it.
    let joining = offer(device("b", 0), Backend::Flex, 24, &[]);
    assert!(wanted.admits(&joining, Outside));
    pool.join(Some(member("b", Outside)), joining, 2.0).unwrap();
    assert!(!waits(&pool, "big"));
    assert_eq!(pool.wants(3.0), None);
}

#[test]
fn a_replicable_part_with_room_for_no_copy_asks_for_one_copy() {
    let mut pool = Pool::new(
        vec![member("a", Owner)],
        vec![offer(device("a", 0), Backend::Cuda, 4, &[("u", 0.01)])],
    );
    // A part of 1 GiB the pool holds, then copies of 6 GiB: one copy is asked for, not the job.
    let g = job(
        "map",
        1,
        vec![input("items", Outside)],
        vec![
            part("first", "u", Mark::Atomic, 1),
            part("copy", "u", Mark::Replicable, 6),
        ],
        vec![edge("items", Some("first")), edge("first", Some("copy"))],
    );
    pool.submit(g, Stamp::default(), 0.0).unwrap();
    assert!(waits(&pool, "map"));
    assert_eq!(pool.wants(0.0), Some(kind(6, true)));
}

#[test]
fn a_pin_to_a_backend_the_pool_lacks_asks_for_that_backend() {
    let mut pool = Pool::new(
        vec![member("a", Owner)],
        vec![offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.01)])],
    );
    let g = job(
        "on-rocm",
        1,
        vec![],
        vec![pinned(
            part("p", "u", Mark::Atomic, 1),
            Pin::Backend(Backend::Rocm),
        )],
        vec![],
    );
    pool.submit(g, Stamp::default(), 0.0).unwrap();
    assert!(waits(&pool, "on-rocm"));
    let wanted = pool.wants(0.0).unwrap();
    assert_eq!(
        wanted,
        DeviceKind {
            backend: Some(Backend::Rocm),
            ..kind(1, false)
        }
    );
    pool.join(
        Some(member("b", Owner)),
        offer(device("b", 0), Backend::Rocm, 1, &[]),
        1.0,
    )
    .unwrap();
    assert!(!waits(&pool, "on-rocm"));
}

#[test]
fn a_kind_that_names_no_backend_is_not_taken_to_meet_a_pin() {
    // Two jobs wait on a pool with no room: `any` asks for any device of 1 GiB, and `on-cpu`, of
    // a higher priority, for a CPU of 1 GiB. Tried first, as the smaller kind, any device would
    // be the CPU's gain too if it met the pin; it does not, so the CPU is asked for.
    let mut pool = Pool::new(
        vec![member("a", Owner)],
        vec![offer(device("a", 0), Backend::Cuda, 0, &[("u", 0.01)])],
    );
    pool.submit(one_part("any", 1, 1), Stamp::default(), 0.0)
        .unwrap();
    let g = job(
        "on-cpu",
        5,
        vec![],
        vec![pinned(
            part("p", "u", Mark::Atomic, 1),
            Pin::Backend(Backend::Flex),
        )],
        vec![],
    );
    pool.submit(g, Stamp::default(), 0.0).unwrap();
    assert!(waits(&pool, "any") && waits(&pool, "on-cpu"));
    assert_eq!(
        pool.wants(0.0),
        Some(DeviceKind {
            backend: Some(Backend::Flex),
            ..kind(1, false)
        })
    );
}

#[test]
fn data_kept_above_every_members_trust_asks_for_a_member_trusted_that_far() {
    let mut pool = Pool::new(
        vec![member("a", Site), member("b", Outside)],
        vec![
            offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.01)]),
            offer(device("b", 0), Backend::Cuda, 16, &[("u", 0.01)]),
        ],
    );
    let g = job(
        "label",
        1,
        vec![input("frames", Owner)],
        vec![part("detect", "u", Mark::Atomic, 1)],
        vec![edge("frames", Some("detect"))],
    );
    pool.submit(g, Stamp::default(), 0.0).unwrap();
    assert!(waits(&pool, "label"));
    let wanted = pool.wants(0.0).unwrap();
    assert_eq!(
        wanted,
        DeviceKind {
            trust: Some(Owner),
            ..kind(1, true)
        }
    );
    // A device of the same offer at `site` is not of it; at `owner` it is, and takes the job.
    let joining = offer(device("c", 0), Backend::Cuda, 16, &[]);
    assert!(!wanted.admits(&joining, Site));
    assert!(wanted.admits(&joining, Owner));
    pool.join(Some(member("c", Owner)), joining, 1.0).unwrap();
    assert!(!waits(&pool, "label"));

    // Kept at `site`, the kind asks for that much and no more; a member already at `site` has
    // no room, so it is the trust a new one must have.
    let mut pool = Pool::new(
        vec![member("a", Site), member("b", Outside)],
        vec![
            offer(device("a", 0), Backend::Cuda, 0, &[("u", 0.01)]),
            offer(device("b", 0), Backend::Cuda, 16, &[("u", 0.01)]),
        ],
    );
    let g = job(
        "label",
        1,
        vec![input("frames", Site)],
        vec![part("detect", "u", Mark::Atomic, 1)],
        vec![edge("frames", Some("detect"))],
    );
    pool.submit(g, Stamp::default(), 0.0).unwrap();
    assert_eq!(
        pool.wants(0.0),
        Some(DeviceKind {
            trust: Some(Site),
            ..kind(1, true)
        })
    );
}

#[test]
fn a_tolerance_class_and_a_dtype_no_device_meets_are_asked_for() {
    let mut pool = Pool::new(
        vec![member("a", Owner)],
        vec![offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.01)])],
    );
    let mut exact = part("p", "u", Mark::Atomic, 1);
    exact.tolerance = Tolerance::Exact;
    let mut wide = edge("x", Some("p"));
    wide.dtype = Dtype::F64;
    let mut bytes = edge("p", None);
    bytes.dtype = Dtype::Bytes;
    let g = job(
        "exact",
        1,
        vec![input("x", Outside)],
        vec![exact],
        vec![wide, bytes],
    );
    pool.submit(g, Stamp::default(), 0.0).unwrap();
    assert!(waits(&pool, "exact"));
    // The bytes edge asks nothing of a device.
    assert_eq!(
        pool.wants(0.0),
        Some(DeviceKind {
            memory_bytes: Some(GIB),
            tolerances: vec![Tolerance::Exact],
            dtypes: vec![Dtype::F64],
            ..DeviceKind::default()
        })
    );
}

#[test]
fn of_equal_gains_the_smaller_kind_is_asked_for_and_a_greater_gain_wins_over_size() {
    let empty = || {
        Pool::new(
            vec![member("a", Owner)],
            vec![offer(device("a", 0), Backend::Cuda, 2, &[("u", 0.01)])],
        )
    };
    // Two jobs alike but for their memory, arrived together: the smaller is asked for, whichever
    // arrived first.
    for order in [["eight", "four"], ["four", "eight"]] {
        let mut pool = empty();
        for name in order {
            let gib = if name == "eight" { 8 } else { 4 };
            pool.submit(one_part(name, 1, gib), Stamp::default(), 0.0)
                .unwrap();
        }
        assert_eq!(pool.wants(0.0), Some(kind(4, false)), "{order:?}");
    }

    // Of equal memory, the lower trust.
    let mut pool = empty();
    let kept = job(
        "kept",
        1,
        vec![input("x", Owner)],
        vec![part("p", "u", Mark::Atomic, 4)],
        vec![edge("x", Some("p"))],
    );
    let free = job(
        "free",
        1,
        vec![input("x", Outside)],
        vec![part("p", "u", Mark::Atomic, 4)],
        vec![edge("x", Some("p"))],
    );
    pool.submit(kept, Stamp::default(), 0.0).unwrap();
    pool.submit(free, Stamp::default(), 0.0).unwrap();
    assert_eq!(pool.wants(0.0), Some(kind(4, true)));

    // Of equal memory and trust, no backend before one named, and then the backends in order.
    let mut pool = empty();
    let on = |name: &str, b: Backend| {
        job(
            name,
            1,
            vec![],
            vec![pinned(part("p", "u", Mark::Atomic, 4), Pin::Backend(b))],
            vec![],
        )
    };
    pool.submit(on("mlx", Backend::Mlx), Stamp::default(), 0.0)
        .unwrap();
    pool.submit(on("rocm", Backend::Rocm), Stamp::default(), 0.0)
        .unwrap();
    assert_eq!(
        pool.wants(0.0),
        Some(DeviceKind {
            backend: Some(Backend::Rocm),
            ..kind(4, false)
        })
    );
    pool.submit(one_part("any", 1, 4), Stamp::default(), 0.0)
        .unwrap();
    assert_eq!(pool.wants(0.0), Some(kind(4, false)));

    // A higher priority wins over a smaller kind.
    let mut pool = empty();
    pool.submit(one_part("small", 1, 4), Stamp::default(), 0.0)
        .unwrap();
    pool.submit(one_part("urgent", 3, 8), Stamp::default(), 0.0)
        .unwrap();
    assert_eq!(pool.wants(0.0), Some(kind(8, false)));

    // So may a longer wait, at the time of asking. At 90 `old`, of priority 1, has waited 90 s,
    // which counts as 2.5, and `new`, of priority 2, has just come: 2. At 200 they count as 4.3
    // and 5.7.
    let mut pool = empty();
    pool.submit(one_part("old", 1, 8), Stamp::default(), 0.0)
        .unwrap();
    pool.submit(one_part("new", 2, 4), Stamp::default(), 90.0)
        .unwrap();
    assert_eq!(pool.wants(90.0), Some(kind(8, false)));
    assert_eq!(pool.wants(200.0), Some(kind(4, false)));
}

#[test]
fn a_kinds_device_takes_only_what_the_kind_names() {
    let full = || {
        Pool::new(
            vec![member("a", Owner)],
            vec![offer(device("a", 0), Backend::Cuda, 0, &[("u", 0.01)])],
        )
    };
    // `free` asks for any member, `kept`, of the higher priority, for one at `owner`. Tried
    // first, a device of a member at `outside` would be `kept`'s gain too if the guard let it
    // hold the part; it does not, so the member at `owner` is asked for.
    let mut pool = full();
    let kept = job(
        "kept",
        5,
        vec![input("x", Owner)],
        vec![part("p", "u", Mark::Atomic, 4)],
        vec![edge("x", Some("p"))],
    );
    let free = job(
        "free",
        1,
        vec![input("x", Outside)],
        vec![part("p", "u", Mark::Atomic, 4)],
        vec![edge("x", Some("p"))],
    );
    pool.submit(kept, Stamp::default(), 0.0).unwrap();
    pool.submit(free, Stamp::default(), 0.0).unwrap();
    assert_eq!(
        pool.wants(0.0),
        Some(DeviceKind {
            trust: Some(Owner),
            ..kind(4, true)
        })
    );

    // The same for a tolerance class: a device meeting `exact`, tried first, does not meet
    // `bf16` unless the kind names it.
    let mut pool = full();
    let mut exact = part("p", "u", Mark::Atomic, 4);
    exact.tolerance = Tolerance::Exact;
    pool.submit(
        job("exact", 1, vec![], vec![exact], vec![]),
        Stamp::default(),
        0.0,
    )
    .unwrap();
    pool.submit(one_part("bf16", 5, 4), Stamp::default(), 0.0)
        .unwrap();
    assert_eq!(pool.wants(0.0), Some(kind(4, false)));

    // And for a dtype: a device computing in f64 alone, tried first, does not compute in f32.
    let mut pool = full();
    let on = |name: &str, priority: u32, dtype: Dtype| {
        let mut e = edge("x", Some("p"));
        e.dtype = dtype;
        job(
            name,
            priority,
            vec![input("x", Outside)],
            vec![part("p", "u", Mark::Atomic, 4)],
            vec![e],
        )
    };
    pool.submit(on("f64", 1, Dtype::F64), Stamp::default(), 0.0)
        .unwrap();
    pool.submit(on("f32", 5, Dtype::F32), Stamp::default(), 0.0)
        .unwrap();
    assert_eq!(
        pool.wants(0.0),
        Some(DeviceKind {
            dtypes: vec![Dtype::F32],
            ..kind(4, false)
        })
    );
}

#[test]
fn only_the_waiting_jobs_parts_make_the_kinds_asked_for() {
    // `placed` holds the pool's one device with an exact part and a bf16 one; its whole job's
    // kind, of 2 GiB meeting both, comes before `waits`'s, of 2 GiB meeting bf16, and would take
    // it as well. It is no waiting job's, so it is not asked for.
    let mut both = offer(device("a", 0), Backend::Cuda, 2, &[("u", 0.01)]);
    both.tolerances.push(Tolerance::Exact);
    let mut pool = Pool::new(vec![member("a", Owner)], vec![both]);
    let mut exact = part("e", "u", Mark::Atomic, 1);
    exact.tolerance = Tolerance::Exact;
    pool.submit(
        job(
            "placed",
            1,
            vec![],
            vec![exact, part("b", "u", Mark::Atomic, 1)],
            vec![],
        ),
        Stamp::default(),
        0.0,
    )
    .unwrap();
    assert!(!waits(&pool, "placed"));
    pool.submit(one_part("waits", 1, 2), Stamp::default(), 0.0)
        .unwrap();
    assert!(waits(&pool, "waits"));
    assert_eq!(pool.wants(0.0), Some(kind(2, false)));
}

#[test]
fn a_job_the_pool_would_place_on_its_own_devices_asks_for_no_new_one() {
    // `low` waits beside `high`, which it halves, and is stamped to that device alone: tried
    // there as it arrives, it was measured at the sum and went back. By 600 s its wait has raised
    // it past half of `high`, so the loop, run then, would place it there: the gain is the pool's
    // own, not a new device's.
    let mut pool = Pool::new(
        vec![member("a", Owner)],
        vec![offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.01)])],
    );
    pool.submit(one_part("high", 10, 1), Stamp::default(), 0.0)
        .unwrap();
    let only_a = Stamp {
        devices: Some(vec![device("a", 0)]),
        ..Stamp::default()
    };
    pool.submit(one_part("low", 1, 1), only_a, 0.0).unwrap();
    tried_and_sent_back(&mut pool, ("high", "low"), "p", &device("a", 0), 0.02, 0.0);
    assert!(waits(&pool, "low"));
    assert_eq!(pool.wants(0.0), None);
    assert_eq!(pool.wants(600.0), None);
    // Told of a change at 600, the pool places it so.
    pool.join(None, offer(device("a", 1), Backend::Cuda, 0, &[]), 600.0)
        .unwrap();
    assert!(!waits(&pool, "low"));
}

#[test]
fn a_group_is_asked_for_rather_than_the_whole_job_when_the_pool_has_room_for_the_rest() {
    // Two parts of 4 GiB and one device of 4 GiB: one more device of 4 GiB places the job.
    let mut pool = Pool::new(
        vec![member("a", Owner)],
        vec![offer(device("a", 0), Backend::Cuda, 4, &[("u", 0.01)])],
    );
    let g = job(
        "two",
        1,
        vec![],
        vec![
            part("p", "u", Mark::Atomic, 4),
            part("q", "u", Mark::Atomic, 4),
        ],
        vec![edge("p", Some("q"))],
    );
    pool.submit(g, Stamp::default(), 0.0).unwrap();
    assert!(waits(&pool, "two"));
    assert_eq!(pool.wants(0.0), Some(kind(4, true)));

    // With no device of its own able to take either part, a device of 4 GiB takes only one: the
    // whole job is asked for.
    let mut pool = Pool::new(
        vec![member("a", Owner)],
        vec![offer(device("a", 0), Backend::Cuda, 2, &[("u", 0.01)])],
    );
    let g = job(
        "two",
        1,
        vec![],
        vec![
            part("p", "u", Mark::Atomic, 4),
            part("q", "u", Mark::Atomic, 4),
        ],
        vec![edge("p", Some("q"))],
    );
    pool.submit(g, Stamp::default(), 0.0).unwrap();
    assert_eq!(pool.wants(0.0), Some(kind(8, true)));
}

const MIB: u64 = 1 << 20;

/// A part of `mib` MiB, pinned to `backend` if one is given.
fn part_of(name: &str, mib: u64, backend: Option<Backend>) -> mag_by::Part {
    let mut p = part(name, "u", Mark::Atomic, 0);
    p.memory_bytes = mib * MIB;
    p.pin = backend.map(Pin::Backend);
    p
}

/// A job of `parts`, each feeding the next.
fn chain_of(name: &str, priority: u32, parts: Vec<mag_by::Part>) -> mag_by::Graph {
    let edges = parts
        .windows(2)
        .map(|w| edge(&w[0].name, Some(&w[1].name)))
        .collect();
    job(name, priority, vec![], parts, edges)
}

/// A pool of one CUDA device of each of `mibs` MiB, offering no costs, of members named from `b`
/// on, every other letter, so that a device can join before, between and after them.
fn pool_of(mibs: &[u64]) -> Pool {
    let names = ["b", "d", "f"];
    Pool::new(
        names[..mibs.len()]
            .iter()
            .map(|&m| member(m, Owner))
            .collect(),
        names
            .iter()
            .zip(mibs)
            .map(|(&m, &mib)| {
                let mut o = offer(device(m, 0), Backend::Cuda, 0, &[]);
                o.memory_bytes = mib * MIB;
                o
            })
            .collect(),
    )
}

/// The pool once a device of `kind` but of `mib` MiB joins at `at`, of a member `name` trusted no
/// further than the kind asks, the join's run placing part by part past `EXHAUSTIVE` or not as
/// `greedy` says.
fn joined_as(pool: &Pool, kind: &DeviceKind, name: &str, mib: u64, at: f64, greedy: bool) -> Pool {
    let joining = mag_by::Offer {
        device: device(name, 0),
        backend: kind.backend.expect("the kinds here name a backend"),
        memory_bytes: mib * MIB,
        tolerances: kind.tolerances.clone(),
        dtypes: kind.dtypes.clone(),
        costs: vec![],
    };
    let mut pool = pool.clone();
    let trust = kind.trust.unwrap_or(Outside);
    let was = pool
        .join(Some(member(name, trust)), joining, at)
        .unwrap()
        .greedy;
    assert_eq!(was, greedy);
    pool
}

/// [`joined_as`], the join's run placing part by part, past `EXHAUSTIVE`.
fn joined(pool: &Pool, kind: &DeviceKind, name: &str, mib: u64, at: f64) -> Pool {
    joined_as(pool, kind, name, mib, at, true)
}

/// How many parts of `jobs` are on member `name`'s devices.
fn parts_on(pool: &Pool, jobs: &[&str], name: &str) -> usize {
    jobs.iter()
        .flat_map(|j| pool.arrangement(j).unwrap().places.iter())
        .filter(|p| matches!(p, Place::On(d) if d.member == name))
        .count()
}

#[test]
fn past_the_bound_the_kind_asked_for_places_the_job_part_by_part_wherever_its_id_sorts() {
    // An MLP of nine parts of 16 MiB, three of its layers pinned to CUDA, ROCm and MLX, on a CUDA
    // and a ROCm device of 1 GiB that offer no costs: no device is MLX, and it waits. With an MLX
    // device more, each of its six parts not pinned may go on any of the three, and each pinned
    // layer on one: 3^6 = 729 placements, past `EXHAUSTIVE`. So the loop places part by part,
    // each where it adds least to the busiest device's time, and of equal times, every cost
    // being the same estimate, on the first device in order. Worked by hand, the MLX device `X`
    // first, between and last in order, b and d the pool's:
    //
    //   X, b, d: split on X, layer1 on b, relu1 on d, layer2 on d, relu2 on X (X and b tie at
    //            two parts, X first): X holds 32 MiB before layer3.
    //   b, X, d: split and layer1 on b, relu1 on X (X and d tie), layer2 on d, relu2 on X (X and
    //            d tie again): X holds 32 MiB before layer3.
    //   b, d, X: split and layer1 on b, relu1 and layer2 on d, relu2 on X, the one at no part:
    //            X holds 16 MiB before layer3.
    //
    // Each of 16 and 32 MiB fails where `X` falls first, so the kind asked for, tried at
    // layer3's 16 MiB and then doubled, is 64 MiB, the first memory that places it wherever `X`
    // falls. The six parts' count of 3^6 needs each eligible on the three devices: had the loop
    // counted only the four of the original MLP, 3^4 = 81, it would list them.
    let mut pool = Pool::new(
        vec![member("b", Owner), member("d", Owner)],
        vec![
            offer(device("b", 0), Backend::Cuda, 1, &[]),
            offer(device("d", 0), Backend::Rocm, 1, &[]),
        ],
    );
    let mlp = chain_of(
        "mlp",
        1,
        vec![
            part_of("split", 16, None),
            part_of("layer1", 16, Some(Backend::Cuda)),
            part_of("relu1", 16, None),
            part_of("layer2", 16, Some(Backend::Rocm)),
            part_of("relu2", 16, None),
            part_of("layer3", 16, Some(Backend::Mlx)),
            part_of("relu3", 16, None),
            part_of("scale", 16, None),
            part_of("sum", 16, None),
        ],
    );
    pool.submit(mlp, Stamp::default(), 0.0).unwrap();
    assert!(waits(&pool, "mlp"));

    let wanted = pool.wants(1.0).unwrap();
    assert_eq!(
        wanted,
        DeviceKind {
            backend: Some(Backend::Mlx),
            memory_bytes: Some(64 * MIB),
            ..kind(0, true)
        }
    );
    let placed = |name: &str, mib: u64| !waits(&joined(&pool, &wanted, name, mib, 2.0), "mlp");
    // Exactly the kind, its id first, between and last among the pool's devices.
    for name in ["a", "c", "e"] {
        assert!(placed(name, 64), "{name}");
    }
    // Half that places it last in order, where the trial's device was put before; first, it is
    // given `split` and then `relu2`, and places nothing. A quarter places it nowhere.
    assert!(placed("e", 32) && !placed("a", 32));
    assert!(!placed("a", 16) && !placed("e", 16));
}

#[test]
fn a_device_last_in_order_can_be_given_more_than_one_first_so_every_place_is_tried() {
    // A part of 16 MiB pinned to CUDA, one of 16 MiB, two of 32 MiB, then one of 16 MiB pinned
    // to MLX, on CUDA devices of 16, 32 and 16 MiB that offer no costs. A device that joins of
    // at least 32 MiB is listed for the parts of 32 MiB beside the pool's device of 32 MiB, and
    // for nothing else of 32 MiB: 3 × 4 × 2 × 2 × 1 = 48 placements, within `EXHAUSTIVE`, so
    // every place is tried wherever the device falls in order. The two parts of 32 MiB do not
    // fit together on the pool's device of 32 MiB, so one goes on the device that joins, with
    // the part on MLX: 48 MiB. The kind, tried at the part on MLX's 16 MiB and doubled, places
    // nothing at 32 and is asked for at 64, wherever it falls. (Before loop 10 every device was
    // counted for every part, 4^5 placements, past the bound, and placed part by part, a device
    // last in order given both parts of 32 MiB: the kind grew to 112 MiB.) The whole job's kind
    // is no help: its first pin, CUDA, is its backend.
    let mut pool = pool_of(&[16, 32, 16]);
    let j = chain_of(
        "j",
        1,
        vec![
            part_of("s1", 16, Some(Backend::Cuda)),
            part_of("s2", 16, None),
            part_of("l1", 32, None),
            part_of("l2", 32, None),
            part_of("on-mlx", 16, Some(Backend::Mlx)),
        ],
    );
    pool.submit(j, Stamp::default(), 0.0).unwrap();
    assert!(waits(&pool, "j"));

    let wanted = pool.wants(1.0).unwrap();
    assert_eq!(
        wanted,
        DeviceKind {
            backend: Some(Backend::Mlx),
            memory_bytes: Some(64 * MIB),
            ..kind(0, true)
        }
    );
    let placed =
        |name: &str, mib: u64| !waits(&joined_as(&pool, &wanted, name, mib, 2.0, false), "j");
    for name in ["a", "c", "e", "g"] {
        assert!(placed(name, 64) && placed(name, 48), "{name}");
        assert!(!placed(name, 32), "{name}");
    }

    // Its scores, a device of 64 MiB joining last at 1 s: `j` has waited 1 s and counts
    // 1 + 1/60. Every cost is the same estimate, so an arrangement runs at a rate inverse to the
    // most parts on one device. Alone on the pool with the device, `j` has 48 placements, so its
    // best alone is found exhaustively: five parts on four devices, two at most on one (`s1` on
    // `b`, `s2` on `f`, `l1` on `d`, `l2` and the part on MLX on `g`). The chosen candidate runs
    // at that best, 1 + 1/60 = 1.0167. `s1` on `b`, `l1` on `d` and the rest on `g`, three parts
    // there, runs at two thirds of it: 0.6778. Before loop 10, `j` alone counted 4^5 = 1024
    // placements, past `EXHAUSTIVE`, its best alone was placed part by part, three on the device
    // that joins, and that candidate scored 1.0167: the score falls by the ratio of the two
    // bests, 1.5, only where the best alone turns exhaustive.
    let mut after = pool.clone();
    let joining = mag_by::Offer {
        device: device("g", 0),
        backend: Backend::Mlx,
        memory_bytes: 64 * MIB,
        tolerances: wanted.tolerances.clone(),
        dtypes: wanted.dtypes.clone(),
        costs: vec![],
    };
    let r = after
        .join(Some(member("g", Owner)), joining, 1.0)
        .unwrap()
        .clone();
    let counts = 1.0 + 1.0 / 60.0;
    let best = r.candidates[r.chosen.unwrap()].score.unwrap();
    assert!((best - counts).abs() < 1e-9, "{best}");
    let three = ["b", "g", "d", "g", "g"].map(|m| Place::On(device(m, 0)));
    let three = (r.candidates.iter())
        .find(|c| c.arrangements[0].places == three)
        .and_then(|c| c.score)
        .unwrap();
    assert!((three - counts * 2.0 / 3.0).abs() < 1e-9, "{three}");
    assert_eq!(format!("{best:.4} {three:.4}"), "1.0167 0.6778");
}

#[test]
fn a_job_waiting_for_a_device_that_has_left_still_counts_in_the_most_a_kind_grows_to() {
    // A part of 8 MiB pinned to CUDA, one of 32 MiB and one of 16 MiB pinned to MLX, on a CUDA
    // device of 8 MiB: the first fills it, and the two others go on a device that joins, 48 MiB.
    // The kind for the part on MLX, tried at its 16 MiB and doubled, places nothing at 32, and
    // grows next to the memory of every waiting part, 56 MiB, short of 64. The whole job's kind
    // is no help: its first pin, CUDA, is its backend.
    let mut pool = pool_of(&[8]);
    let j = chain_of(
        "j",
        1,
        vec![
            part_of("s", 8, Some(Backend::Cuda)),
            part_of("l", 32, None),
            part_of("on-mlx", 16, Some(Backend::Mlx)),
        ],
    );
    pool.submit(j, Stamp::default(), 0.0).unwrap();
    assert!(waits(&pool, "j"));
    assert_eq!(pool.wants(1.0).unwrap().memory_bytes, Some(56 * MIB));

    // A job waiting for a device that has left, which the loop places nowhere, still counts in
    // the most: 72 MiB, so the kind doubles to 64.
    let gone = Stamp {
        devices: Some(vec![device("gone", 0)]),
        ..Stamp::default()
    };
    let stuck = chain_of("stuck", 1, vec![part_of("p", 16, None)]);
    pool.submit(stuck, gone, 1.0).unwrap();
    let wanted = pool.wants(1.0).unwrap();
    assert_eq!(wanted.memory_bytes, Some(64 * MIB));
    assert!(!waits(&joined_as(&pool, &wanted, "g", 64, 2.0, false), "j"));
}

#[test]
fn a_kinds_gain_is_the_least_of_those_wherever_its_device_falls() {
    // `j`, four parts of 32 MiB and one pinned to MLX, and `k`, of priority 2, one part of 32 MiB
    // pinned to MLX, wait on devices of 96, 32 and 80 MiB that offer no costs. With a device of
    // the whole's kind, every device holds each part of 32 MiB: (4^4 + 1) × (1 + 1) = 514
    // candidates, past `EXHAUSTIVE`.
    // At 100 s their waits make them count 2.67 and 4.67. A device of 32 MiB runs `k` alone, at
    // its best rate: a gain of 4.67. One of 160 MiB, `j`'s whole, places both jobs, and gains
    // according to where it falls. Last in order it is given `j`'s part on MLX and `k`'s, `j`
    // runs at its best rate and `k` at half of it: 2.67 + 2.33 = 5.0. First, it is given `j`'s
    // fourth part as well, and they run at two thirds and a third: 1.78 + 1.56 = 3.33. Counting
    // the least, the pool asks for the device of 32 MiB.
    let mut pool = pool_of(&[96, 32, 80]);
    let j = chain_of(
        "j",
        1,
        vec![
            part_of("p1", 32, None),
            part_of("p2", 32, None),
            part_of("p3", 32, None),
            part_of("p4", 32, None),
            part_of("on-mlx", 32, Some(Backend::Mlx)),
        ],
    );
    pool.submit(j, Stamp::default(), 0.0).unwrap();
    let k = chain_of("k", 2, vec![part_of("on-mlx", 32, Some(Backend::Mlx))]);
    pool.submit(k, Stamp::default(), 20.0).unwrap();
    assert!(waits(&pool, "j") && waits(&pool, "k"));

    let wanted = pool.wants(100.0).unwrap();
    let small = DeviceKind {
        backend: Some(Backend::Mlx),
        memory_bytes: Some(32 * MIB),
        ..kind(0, false)
    };
    assert_eq!(wanted, small);
    let whole = DeviceKind {
        memory_bytes: Some(160 * MIB),
        dtypes: vec![Dtype::Bf16],
        ..small.clone()
    };
    for (name, given) in [("a", 3), ("g", 2)] {
        let after = joined(&pool, &whole, name, 160, 100.0);
        assert!(!waits(&after, "j") && !waits(&after, "k"), "{name}");
        assert_eq!(parts_on(&after, &["j", "k"], name), given, "{name}");
    }
    // The device of 32 MiB computes in no dtype `j`'s edges carry, so `j` has no placement and
    // only `k` is listed: 1 + 1 for `j`, waiting, times 1 + 1 for `k`, within the bound.
    for name in ["a", "g"] {
        let after = joined_as(&pool, &small, name, 32, 100.0, false);
        assert!(waits(&after, "j") && !waits(&after, "k"), "{name}");
    }
}

#[test]
fn nothing_is_wanted_while_nothing_waits_or_no_device_kind_would_serve() {
    let mut pool = Pool::new(
        vec![member("a", Owner)],
        vec![offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.01)])],
    );
    assert_eq!(pool.wants(0.0), None);
    pool.submit(one_part("fits", 1, 1), Stamp::default(), 0.0)
        .unwrap();
    assert!(!waits(&pool, "fits"));
    assert_eq!(pool.wants(0.0), None);
    assert_eq!(pool.asks("a", 0.0, 0.0).wants, None);

    // Pinned to a member the pool lacks: no kind of device is that member.
    let g = job(
        "on-b",
        1,
        vec![],
        vec![pinned(
            part("p", "u", Mark::Atomic, 1),
            Pin::Member("b".into()),
        )],
        vec![],
    );
    pool.submit(g, Stamp::default(), 1.0).unwrap();
    assert!(waits(&pool, "on-b"));
    assert_eq!(pool.wants(1.0), None);

    // Stamped to a device that has left: no new device is among those its stamp allows.
    let stamped = Stamp {
        devices: Some(vec![device("c", 0)]),
        ..Stamp::default()
    };
    pool.submit(one_part("on-c", 1, 32), stamped, 2.0).unwrap();
    assert!(waits(&pool, "on-c"));
    assert_eq!(pool.wants(2.0), None);
}

/// A pool of the coordinator `a` and members `b` and `c`, each with one device, begun at 0.
fn three() -> Pool {
    Pool::new(
        vec![member("a", Owner), member("b", Owner), member("c", Owner)],
        vec![
            offer(device("a", 0), Backend::Cuda, 1, &[("u", 0.01)]),
            offer(device("b", 0), Backend::Cuda, 16, &[("u", 0.01)]),
            offer(device("c", 0), Backend::Cuda, 16, &[("u", 0.02)]),
        ],
    )
}

#[test]
fn a_member_is_given_back_once_it_has_held_no_part_for_the_idle_time() {
    let mut pool = three();
    // Nothing held since the pool began: at the idle time, each member but the coordinator.
    assert_eq!(pool.gives_back("a", 50.0, 49.0), Vec::<String>::new());
    assert_eq!(pool.gives_back("a", 50.0, 50.0), ["b", "c"]);

    // `b` takes a job at 10, the fastest device that holds it, and holds it until it ends at 120.
    pool.submit(one_part("j", 1, 2), Stamp::default(), 10.0)
        .unwrap();
    assert_eq!(
        pool.arrangement("j").unwrap().places,
        [Place::On(device("b", 0))]
    );
    assert_eq!(pool.gives_back("a", 50.0, 100.0), ["c"]);
    pool.end("j", 120.0).unwrap();
    assert_eq!(pool.gives_back("a", 50.0, 169.0), ["c"]);
    // Longest idle first.
    assert_eq!(pool.gives_back("a", 50.0, 170.0), ["c", "b"]);
    // An idle time of 0 gives back every member holding nothing, at once.
    assert_eq!(pool.gives_back("a", 0.0, 120.0), ["c", "b"]);
    // A time earlier than the pool's is the pool's.
    assert_eq!(pool.gives_back("a", 0.0, 0.0), ["c", "b"]);
    assert_eq!(pool.asks("a", 50.0, 170.0).gives_back, ["c", "b"]);
}

#[test]
fn idle_time_is_counted_from_when_a_part_left_or_a_member_joined() {
    let mut pool = three();
    pool.submit(one_part("j", 1, 2), Stamp::default(), 0.0)
        .unwrap();
    // `b`'s device leaves at 40: the job goes to `c`, and `b`, with a second device that joined
    // at 30, has held nothing since 40.
    pool.join(None, offer(device("b", 1), Backend::Cuda, 1, &[]), 30.0)
        .unwrap();
    pool.leave(&device("b", 0), 40.0).unwrap();
    assert_eq!(
        pool.arrangement("j").unwrap().places,
        [Place::On(device("c", 0))]
    );
    assert_eq!(pool.gives_back("a", 100.0, 139.0), Vec::<String>::new());
    assert_eq!(pool.gives_back("a", 100.0, 140.0), ["b"]);

    // A member whose first device joins at 200 is idle from then, and a second device joining
    // does not start it again.
    pool.join(
        Some(member("d", Owner)),
        offer(device("d", 0), Backend::Cuda, 1, &[]),
        200.0,
    )
    .unwrap();
    pool.join(None, offer(device("d", 1), Backend::Cuda, 1, &[]), 250.0)
        .unwrap();
    assert_eq!(pool.gives_back("a", 100.0, 299.0), ["b"]);
    assert_eq!(pool.gives_back("a", 100.0, 300.0), ["b", "d"]);

    // A member with no device left is no member to give back; joining again starts it anew.
    pool.leave(&device("b", 1), 310.0).unwrap();
    assert_eq!(pool.gives_back("a", 100.0, 400.0), ["d"]);
    pool.join(None, offer(device("b", 0), Backend::Cuda, 1, &[]), 400.0)
        .unwrap();
    assert_eq!(pool.gives_back("a", 100.0, 499.0), ["d"]);
    assert_eq!(pool.gives_back("a", 100.0, 500.0), ["d", "b"]);
}

#[test]
fn a_change_told_late_counts_idle_time_from_the_pools_time() {
    let mut pool = three();
    pool.submit(one_part("j", 1, 2), Stamp::default(), 10.0)
        .unwrap();
    pool.join(None, offer(device("c", 1), Backend::Cuda, 1, &[]), 100.0)
        .unwrap();
    // The end is told at 100's pool time with the time 50: `b` held the part until 100.
    pool.end("j", 50.0).unwrap();
    assert_eq!(pool.gives_back("a", 50.0, 149.0), ["c"]);
    assert_eq!(pool.gives_back("a", 50.0, 150.0), ["c", "b"]);
}

#[test]
fn the_coordinator_is_never_given_back() {
    let mut pool = three();
    assert_eq!(pool.gives_back("a", 0.0, 1e9), ["b", "c"]);
    assert_eq!(pool.gives_back("b", 0.0, 1e9), ["a", "c"]);
    // A coordinator holding nothing, whatever it offers and however long.
    pool.submit(one_part("j", 1, 2), Stamp::default(), 0.0)
        .unwrap();
    assert_eq!(pool.gives_back("c", 0.0, 1e9), ["a"]);
    assert!(!pool.asks("a", 0.0, 1e9).gives_back.contains(&"a".into()));
}

#[test]
fn the_asks_are_the_same_after_a_replay_in_memory_and_through_the_ledgers_lines() {
    let mut pool = three();
    pool.submit(one_part("j", 1, 2), Stamp::default(), 10.0)
        .unwrap();
    pool.submit(one_part("big", 1, 32), Stamp::default(), 20.0)
        .unwrap();
    pool.join(
        Some(member("d", Site)),
        offer(device("d", 0), Backend::Rocm, 8, &[]),
        30.0,
    )
    .unwrap();
    let g = job(
        "kept",
        2,
        vec![input("x", Owner)],
        vec![part("p", "u", Mark::Atomic, 8)],
        vec![edge("x", Some("p"))],
    );
    pool.submit(g, Stamp::default(), 40.0).unwrap();
    pool.end("j", 50.0).unwrap();
    pool.leave(&device("c", 0), 60.0).unwrap();
    pool.submit(one_part("small", 1, 1), Stamp::default(), 70.0)
        .unwrap();

    let asked = |p: &Pool| {
        [80.0, 200.0, 1000.0].map(|at| {
            (
                p.asks("a", 100.0, at),
                p.wants(at),
                p.gives_back("a", 100.0, at),
            )
        })
    };
    let mine = asked(&pool);
    // Something is asked of both kinds, so the comparison is not of nothing with nothing.
    assert!(mine[0].0.wants.is_some());
    assert!(!mine[2].0.gives_back.is_empty());
    assert_eq!(asked(&Pool::replay(pool.ledger()).unwrap()), mine);
    let lines = Ledger::from_lines(&pool.ledger().to_lines())
        .unwrap()
        .ledger;
    assert_eq!(asked(&Pool::replay(&lines).unwrap()), mine);

    // Every prefix replays to the asks the pool made at that point.
    let mut again = three();
    for (n, e) in pool.ledger().entries.iter().enumerate() {
        again.apply(e.change.clone(), e.at).unwrap();
        let mut upto = pool.ledger().clone();
        upto.entries.truncate(n + 1);
        assert_eq!(
            asked(&Pool::replay(&upto).unwrap()),
            asked(&again),
            "entry {n}"
        );
    }
}
