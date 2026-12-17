//! Pools and jobs written by hand, for the loop's tests.

#![allow(dead_code)]

use mag_by::{
    Backend, Blob, Chain, Change, Cost, DeviceId, Dtype, Edge, Graph, Input, Job, Mark, Member,
    Need, Offer, Part, Pin, Step, Tolerance, Unit,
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
    }
}

pub fn edge(from: &str, to: Option<&str>) -> Edge {
    Edge {
        from: from.into(),
        to: to.map(Into::into),
        dtype: Dtype::Bf16,
        bytes: 1 << 20,
        release: None,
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
