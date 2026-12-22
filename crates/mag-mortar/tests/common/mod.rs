//! Pools and jobs written by hand, for the loop's tests.

#![allow(dead_code)]

use mag_by::{
    Backend, Blob, Chain, Change, Cost, DeviceId, Dtype, Edge, Graph, Input, Job, Mark, Member,
    Need, Offer, Part, Pin, Place, Step, Tolerance, Unit, VersionOf,
};
// The words most tests use, so that each test names a level as it reads.
#[allow(unused_imports)]
pub use mag_by::Stamp;
#[allow(unused_imports)]
pub use mag_by::Trust::{self, Outside, Owner, Site};

pub fn member(name: &str, trust: Trust) -> Member {
    Member {
        name: name.into(),
        trust,
        give_back_seconds: 5.0,
        units: None,
        fetch_bytes_per_second: None,
    }
}

pub fn device(member: &str, index: u32) -> DeviceId {
    DeviceId {
        member: member.into(),
        index,
    }
}

pub fn unit(name: &str) -> Unit {
    Unit {
        name: name.into(),
        version: 1,
    }
}

/// A device offering `memory_gib`, f32 and bf16, and `costs` as (unit, seconds per step).
pub fn offer(d: DeviceId, backend: Backend, memory_gib: u64, costs: &[(&str, f64)]) -> Offer {
    Offer {
        device: d,
        backend,
        memory_bytes: memory_gib << 30,
        tolerances: vec![Tolerance::F32, Tolerance::Bf16],
        dtypes: vec![Dtype::F32, Dtype::Bf16, Dtype::I32],
        costs: costs
            .iter()
            .map(|&(u, s)| Cost {
                unit: unit(u),
                seconds_per_step: s,
                band: 0.05,
                estimate: false,
            })
            .collect(),
    }
}

pub fn part(name: &str, unit_name: &str, mark: Mark, memory_gib: u64) -> Part {
    Part {
        name: name.into(),
        unit: unit(unit_name),
        mark,
        step: Step::Item,
        memory_bytes: memory_gib << 30,
        weights: vec![],
        tolerance: Tolerance::Bf16,
        pin: None,
        note: None,
        with: None,
    }
}

pub fn edge(from: &str, to: Option<&str>) -> Edge {
    Edge {
        from: from.into(),
        to: to.map(Into::into),
        dtype: Dtype::Bf16,
        bytes: 1 << 20,
        release: None,
        take: None,
        stale: None,
        version_of: None,
        note: None,
    }
}

pub fn job(
    name: &str,
    priority: u32,
    inputs: Vec<Input>,
    parts: Vec<Part>,
    edges: Vec<Edge>,
) -> Graph {
    Graph {
        job: Job {
            name: name.into(),
            priority,
            need: Need::default(),
            seed: None,
            note: None,
        },
        inputs,
        parts,
        chains: Vec::<Chain>::new(),
        edges,
        note: None,
    }
}

pub fn input(name: &str, keep: Trust) -> Input {
    Input {
        name: name.into(),
        bytes: 1 << 20,
        keep,
    }
}

pub fn local_weights() -> Blob {
    Blob {
        hash: "trained-on-local-data".into(),
        bytes: 1 << 20,
        keep: Owner,
    }
}

pub fn pinned(mut p: Part, pin: Pin) -> Part {
    p.pin = Some(pin);
    p
}

/// A change that moves the pool's time and nothing its other jobs see: a job named `name` arrives
/// that may use only a device no member has, so it waits and takes nothing. The end of a job the
/// pool does not hold would move the time too, but the pool refuses it.
pub fn tick(name: &str) -> Change {
    Change::Submit {
        service: false,
        graph: job(
            name,
            1,
            vec![],
            vec![part("p", "u", Mark::Atomic, 1)],
            vec![],
        ),
        stamp: Stamp {
            devices: Some(vec![device("nobody", 0)]),
            ..Stamp::default()
        },
        items: vec![],
    }
}

/// `graph` arrives with `n` items on its first input, or with none if it has no input: a job
/// handed its items has an end the pool knows.
pub fn submit_items(graph: Graph, n: u64) -> Change {
    let items = graph
        .inputs
        .first()
        .map(|i| {
            vec![mag_by::InputItems {
                input: i.name.clone(),
                dtype: Dtype::Bf16,
                shape: vec![1],
                items: (0..n).map(|k| format!("sha256:{k:05}")).collect(),
            }]
        })
        .unwrap_or_default();
    Change::Submit {
        service: false,
        graph,
        stamp: Stamp::default(),
        items,
    }
}

/// A chain of `gib.len()` parts of the unit `block`, `p0`, `p1` and on, each of the memory given,
/// each edge between two of them 1 MiB; its items come in at `x` and its result is the last's.
pub fn chain(name: &str, gib: &[u64]) -> Graph {
    let names: Vec<String> = (0..gib.len()).map(|k| format!("p{k}")).collect();
    let parts = (names.iter().zip(gib))
        .map(|(n, &g)| part(n, "block", Mark::Atomic, g))
        .collect();
    let mut edges = vec![edge("x", Some(&names[0]))];
    edges.extend(names.windows(2).map(|w| edge(&w[0], Some(&w[1]))));
    edges.push(edge(names.last().unwrap(), None));
    let mut g = job(name, 1, vec![input("x", Owner)], parts, edges);
    g.chains.push(mag_by::Chain {
        name: "blocks".into(),
        parts: names,
    });
    g
}

/// A pool of `a`, `b` and `c`, one device each, of 8, 8 and 12 GiB, `a` the fastest at `block`
/// and at `u`, `c` the slowest at `block`; with `serve`, a chain of three parts of 5 GiB, as a
/// service: divided over all three, one part on each.
pub fn served() -> mag_mortar::Pool {
    let costs = |s: f64| [("block", s), ("u", if s == 0.01 { 0.005 } else { 0.01 })];
    let mut pool = mag_mortar::Pool::new(
        vec![member("a", Owner), member("b", Owner), member("c", Owner)],
        vec![
            offer(device("a", 0), Backend::Cuda, 8, &costs(0.01)),
            offer(device("b", 0), Backend::Cuda, 8, &costs(0.02)),
            offer(device("c", 0), Backend::Cuda, 12, &costs(0.04)),
        ],
    );
    pool.apply(
        Change::Submit {
            graph: chain("serve", &[5, 5, 5]),
            stamp: Stamp::default(),
            items: vec![],
            service: true,
        },
        0.0,
    )
    .unwrap();
    assert_eq!(
        pool.arrangement("serve").unwrap().places,
        [
            Place::On(device("a", 0)),
            Place::On(device("b", 0)),
            Place::On(device("c", 0))
        ]
    );
    pool
}

/// `urgent`, of priority 2: one atomic part of 8 GiB, which no device holds beside a part of
/// `serve`.
pub fn urgent() -> Graph {
    job(
        "urgent",
        2,
        vec![input("y", Owner)],
        vec![part("u0", "u", Mark::Atomic, 8)],
        vec![edge("y", Some("u0")), edge("u0", None)],
    )
}

/// Steps `arriving`, placed beside `running` on `device` on a share's trial, and `running`, each
/// its part `part` in `seconds` a step, all told at `at`, until the trial ends; asserts it sent
/// `arriving` back to waiting, its share measured. A waiting job beside a running one is tried
/// at the sum (loop 16): a test of a job that waits for aging begins here.
pub fn tried_and_sent_back(
    pool: &mut mag_mortar::Pool,
    (running, arriving): (&str, &str),
    part: &str,
    device: &DeviceId,
    seconds: f64,
    at: f64,
) {
    for k in 0..200 {
        for (job, item) in [(arriving, k), (running, 10_000 + k)] {
            let step = Change::Step {
                job: job.into(),
                part: part.into(),
                item,
                device: device.clone(),
                arrangement: pool.arranged(job).unwrap_or(0),
                seconds,
                settled: true,
                copy: 0,
                sent: 0,
                version: 0,
                seed: None,
                took: vec![],
            };
            let record = pool.apply(step, at).unwrap();
            if let Some(t) = record.trials.first() {
                assert!(t.job == arriving && t.went_back, "{t:?}");
                return;
            }
        }
    }
    panic!("no trial ended");
}

/// The loop's graph: `rollout`, replicable, of the unit `roll` and `roll_gib` GiB, its items the
/// problems of `x`, with an adapter of 1 MiB; `learn`, atomic, of the unit `learn` and
/// `learn_gib` GiB, which takes `take` of `rollout`'s results a step, at most `stale` versions
/// old, has its state edge, gives the next version of the adapter, and writes a result for each
/// item it takes.
pub fn rollout_and_learn(
    name: &str,
    (take, stale): (u32, u32),
    (roll_gib, learn_gib): (u64, u64),
) -> Graph {
    let mut rollout = part("rollout", "roll", Mark::Replicable, roll_gib);
    rollout.weights.push(Blob {
        hash: "adapter-0".into(),
        bytes: 1 << 20,
        keep: Outside,
    });
    let whole = |from: &str| Edge {
        dtype: Dtype::Bytes,
        bytes: 0,
        ..edge(from, None)
    };
    let mut g = job(
        name,
        1,
        vec![input("x", Owner)],
        vec![rollout, part("learn", "learn", Mark::Atomic, learn_gib)],
        vec![
            edge("x", Some("rollout")),
            Edge {
                take: Some(take),
                stale: Some(stale),
                ..edge("rollout", Some("learn"))
            },
            whole("learn"),
            Edge {
                version_of: Some(VersionOf {
                    part: "rollout".into(),
                    blob: 0,
                }),
                ..whole("learn")
            },
            edge("learn", None),
        ],
    );
    g.job.seed = Some(7);
    g.check().unwrap();
    assert!(g.holds_state(1) && !g.holds_state(0));
    g
}
