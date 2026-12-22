//! A ledger this loop wrote, kept in `tests/kept/ledger.jsonl`, replays to the records it logged.
//!
//! A coordinator replays a ledger whose `written_by` is its own [`VERSION`], and stops at the first
//! record that differs; one of another `written_by` it follows. So a change to what the loop
//! records for the same changes must raise the loop's number in [`VERSION`], or a coordinator would
//! refuse to start on a ledger the loop before it wrote. This test is what says so: it fails when
//! the loop no longer makes the records it made, and when the number was raised and the ledger
//! not written again. Write it again with
//! `MAG_KEEP_LEDGER=1 cargo test -p mag-mortar --test kept_ledger`.

mod common;

use std::path::PathBuf;

use common::*;
use mag_by::{
    Backend, Change, DeviceKind, Dtype, Event, Failure, InputItems, Ledger, Mark, Removal, Runs,
};
use mag_mortar::{Pool, VERSION};

fn kept() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/kept/ledger.jsonl")
}

/// The changes the kept ledger was written from: each kind of change, and the loop's decisions
/// that a change of this milestone altered among them (the guard, units, a lowered trust, an
/// offer of less memory, the steps and results of a job done, a job's runners begun again, a move
/// priced at the fetch rate a member said, copies leaving out a device another job holds and
/// spreading onto it once it is freed).
fn written() -> Pool {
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
    let mut t = 0.0;
    let mut next = |pool: &mut Pool, change: Change| {
        t += 1.0;
        pool.apply(change, t).unwrap();
    };
    // A job whose input is kept at `owner`: the guard keeps it off `rented`.
    let label = job(
        "label",
        2,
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
    next(
        &mut pool,
        Change::Submit {
            service: false,
            graph: label,
            stamp: Stamp::default(),
            items: vec![],
        },
    );
    // One that may run anywhere, in copies.
    let sweep = job(
        "sweep",
        1,
        vec![input("grid", Outside)],
        vec![part("try", "u", Mark::Replicable, 2)],
        vec![edge("grid", Some("try")), edge("try", None)],
    );
    next(
        &mut pool,
        Change::Submit {
            service: false,
            graph: sweep,
            stamp: Stamp::default(),
            items: vec![],
        },
    );
    // A member that carries only `u` joins, saying the rate it fetched at: `c` is removed from
    // its device.
    let mut lab = member("lab", Site);
    lab.units = Some(vec![unit("u")]);
    lab.fetch_bytes_per_second = Some(16e6);
    next(
        &mut pool,
        Change::Join {
            member: Some(lab),
            offer: offer(
                device("lab", 0),
                Backend::Rocm,
                32,
                &[("u", 0.02), ("c", 0.001)],
            ),
        },
    );
    // A job of `c` on `site` data: `lab`, the fastest at `c`, is removed for the unit.
    let tally = job(
        "tally",
        1,
        vec![input("counts", Site)],
        vec![part("sum", "c", Mark::Atomic, 1)],
        vec![edge("counts", Some("sum")), edge("sum", None)],
    );
    next(
        &mut pool,
        Change::Submit {
            service: false,
            graph: tally,
            stamp: Stamp::default(),
            items: vec![],
        },
    );
    // `house` reports itself at `site`: what reads `owner` data leaves it.
    next(
        &mut pool,
        Change::Report {
            member: member("house", Site),
        },
    );
    // It held an `owner` blob, and drops it.
    next(
        &mut pool,
        Change::Dropped {
            member: "house".into(),
            trust: Site,
            blobs: vec!["sha256:01".into()],
        },
    );
    // `rented` offers less memory than its copy needs.
    next(
        &mut pool,
        Change::Join {
            member: None,
            offer: offer(device("rented", 0), Backend::Cuda, 1, &[("u", 0.01)]),
        },
    );
    // The copies' job runs an item and is done.
    let sweep_at = pool.arranged("sweep").unwrap_or(0);
    next(
        &mut pool,
        Change::Step {
            job: "sweep".into(),
            part: "try".into(),
            item: 0,
            device: mag_by::DeviceId {
                member: "lab".into(),
                index: 0,
            },
            arrangement: sweep_at,
            seconds: 0.02,
            settled: true,
            copy: 0,
            sent: 0,
            version: 0,
            seed: None,
            took: vec![],
        },
    );
    next(
        &mut pool,
        Change::Result {
            job: "sweep".into(),
            part: "try".into(),
            item: 0,
            member: "lab".into(),
            hash: "sha256:00".into(),
            dtype: Dtype::Bf16,
            shape: vec![1],
        },
    );
    next(
        &mut pool,
        Change::Done {
            job: "sweep".into(),
        },
    );
    // A part of the tally failed.
    next(
        &mut pool,
        Change::Failed {
            job: "tally".into(),
            failure: Failure {
                part: "sum".into(),
                item: Some(0),
                member: "lab".into(),
                reason: "its unit refused the step".into(),
            },
        },
    );
    // A device given up, one left, and the other job withdrawn.
    next(
        &mut pool,
        Change::GiveUp {
            device: device("lab", 0),
            kind: DeviceKind {
                backend: Some(Backend::Rocm),
                ..DeviceKind::default()
            },
            deadline_seconds: 60.0,
            coordinator: "house".into(),
        },
    );
    next(
        &mut pool,
        Change::Leave {
            device: device("rented", 0),
        },
    );
    next(
        &mut pool,
        Change::End {
            job: "label".into(),
        },
    );
    // A job handed its items runs on `house`, one step run and one result in; `lab` joins again,
    // fifty times as fast, and the job moves to it (J6), its weights fetched at the rate `lab`
    // said.
    let mut read = part("read", "u", Mark::Atomic, 1);
    read.weights = vec![mag_by::Blob {
        hash: "sha256:read".into(),
        bytes: 1_000_000,
        keep: Outside,
    }];
    let scan = job(
        "scan",
        1,
        vec![input("pages", Outside)],
        vec![read],
        vec![edge("pages", Some("read")), edge("read", None)],
    );
    next(
        &mut pool,
        Change::Submit {
            service: false,
            graph: scan,
            stamp: Stamp::default(),
            items: vec![InputItems {
                input: "pages".into(),
                dtype: Dtype::Bf16,
                shape: vec![1],
                items: (0..100).map(|i| format!("sha256:{i:02}")).collect(),
            }],
        },
    );
    for item in 0..2 {
        let scan_at = pool.arranged("scan").unwrap_or(0);
        next(
            &mut pool,
            Change::Step {
                job: "scan".into(),
                part: "read".into(),
                item,
                device: mag_by::DeviceId {
                    member: "house".into(),
                    index: 0,
                },
                arrangement: scan_at,
                seconds: 0.05,
                settled: true,
                copy: 0,
                sent: 0,
                version: 0,
                seed: None,
                took: vec![],
            },
        );
    }
    next(
        &mut pool,
        Change::Result {
            job: "scan".into(),
            part: "read".into(),
            item: 0,
            member: "house".into(),
            hash: "sha256:10".into(),
            dtype: Dtype::Bf16,
            shape: vec![1],
        },
    );
    // `house`'s program was started again, its runner of `scan` gone: the job's runners begin
    // again where they are.
    let scan = pool.arranged("scan").unwrap();
    next(
        &mut pool,
        Change::Differs {
            member: "house".into(),
            placed: vec![Runs {
                job: "scan".into(),
                submission: scan,
                arrangement: scan,
                parts: vec!["read".into()],
            }],
            said: vec![],
        },
    );
    next(
        &mut pool,
        Change::Join {
            member: None,
            offer: offer(device("lab", 0), Backend::Rocm, 32, &[("u", 0.001)]),
        },
    );
    // A job of copies handed its items arrives while `scan` runs on `lab`: its copies leave `lab`
    // out. `scan` ends, and they spread onto `lab` as it is freed.
    let fan = job(
        "fan",
        1,
        vec![input("grid", Outside)],
        vec![part("try", "u", Mark::Replicable, 1)],
        vec![edge("grid", Some("try")), edge("try", None)],
    );
    next(
        &mut pool,
        Change::Submit {
            service: false,
            graph: fan,
            stamp: Stamp::default(),
            items: vec![InputItems {
                input: "grid".into(),
                dtype: Dtype::Bf16,
                shape: vec![1],
                items: (0..1000).map(|i| format!("sha256:{i:03}")).collect(),
            }],
        },
    );
    // A run on the coordinator's timer, nothing else having happened (ledger version 4).
    next(&mut pool, Change::Tick);
    next(&mut pool, Change::End { job: "scan".into() });
    // `fan` withdrawn; then a chain of 36 GiB, which no device holds whole: divided, `lab` filled
    // first, its edge across timed in its rate (loop 14).
    next(&mut pool, Change::End { job: "fan".into() });
    let mut deep = job(
        "deep",
        1,
        vec![],
        vec![
            part("d0", "u", Mark::Atomic, 12),
            part("d1", "u", Mark::Atomic, 12),
            part("d2", "u", Mark::Atomic, 12),
        ],
        vec![
            edge("d0", Some("d1")),
            edge("d1", Some("d2")),
            edge("d2", None),
        ],
    );
    deep.chains.push(mag_by::Chain {
        name: "layers".into(),
        parts: vec!["d0".into(), "d1".into(), "d2".into()],
    });
    next(
        &mut pool,
        Change::Submit {
            service: false,
            graph: deep,
            stamp: Stamp::default(),
            items: vec![],
        },
    );
    pool
}

#[test]
fn a_ledger_this_loop_wrote_replays_to_the_records_it_logged() {
    let path = kept();
    if std::env::var_os("MAG_KEEP_LEDGER").is_some() {
        std::fs::write(&path, written().ledger().to_lines()).unwrap();
    }
    let read = Ledger::from_lines(&std::fs::read_to_string(&path).unwrap()).unwrap();
    assert_eq!(
        read.ledger.written_by.as_deref(),
        Some(VERSION),
        "the kept ledger was written by another loop: if the loop's number in `VERSION` was \
         raised, write it again (`MAG_KEEP_LEDGER=1 cargo test -p mag-mortar --test kept_ledger`)"
    );
    match Pool::replay(&read.ledger) {
        Ok(pool) => assert_eq!(pool.ledger(), &read.ledger),
        Err(e) => panic!(
            "{e:?}: the loop no longer makes the records it made for these changes, and a \
             coordinator would refuse a ledger the loop before it wrote. Raise the loop's number \
             in `VERSION` (src/lib.rs), then write the kept ledger again \
             (`MAG_KEEP_LEDGER=1 cargo test -p mag-mortar --test kept_ledger`)"
        ),
    }
}

/// The kept ledger holds the decisions it is kept for.
#[test]
fn the_kept_ledger_holds_the_decisions_it_is_kept_for() {
    let read = Ledger::from_lines(&std::fs::read_to_string(kept()).unwrap()).unwrap();
    let records: Vec<_> = read.ledger.entries.iter().map(|e| &e.record).collect();
    // Parts kept off a device before listing, by the guard and by a member's units.
    let kept_off =
        |f: &dyn Fn(&Removal) -> bool| records.iter().any(|r| r.kept_off.values().flatten().any(f));
    assert!(kept_off(&|r| matches!(r, Removal::Guard { .. })));
    assert!(kept_off(&|r| matches!(r, Removal::Unit { .. })));
    assert!(records.iter().any(|r| r.lowered == ["house"]));
    assert!(
        records
            .iter()
            .any(|r| r.chosen.is_some_and(|c| !r.candidates[c].moved.is_empty()))
    );
    // The move made is priced at the rate `lab` said.
    assert!(records.iter().any(|r| r.chosen.is_some_and(|c| {
        r.candidates[c].moved.iter().any(|m| {
            m.fetch_rates
                .iter()
                .any(|f| f.member == "lab" && f.stated && f.bytes_per_second == 16e6)
        })
    })));
    // Copies placed leaving out a device another job holds, and spread onto it as it is freed.
    assert!(records.iter().any(|r| {
        matches!(&r.event, Event::Arrival { job } if job == "fan")
            && r.chosen.is_some_and(|c| {
                r.candidates[c].arrangements[0].places
                    == [mag_by::Place::Copies(vec![device("house", 0)])]
            })
    }));
    assert!(records.iter().any(|r| {
        matches!(&r.event, Event::End { job } if job == "scan")
            && r.chosen
                .is_some_and(|c| r.candidates[c].moves == [mag_by::Move::Spread])
    }));
    // A chain divided between two devices.
    assert!(records.iter().any(|r| {
        matches!(&r.event, Event::Arrival { job } if job == "deep")
            && r.chosen.is_some_and(|c| {
                let places = &r.candidates[c]
                    .arrangements
                    .iter()
                    .find(|a| a.job == "deep");
                places.is_some_and(|a| {
                    a.places[0] == a.places[1]
                        && a.places[1] != a.places[2]
                        && !a.places.contains(&mag_by::Place::Waiting)
                })
            })
    }));
    for event in [
        |e: &Event| matches!(e, Event::Step { .. }),
        |e: &Event| matches!(e, Event::Result { .. }),
        |e: &Event| matches!(e, Event::Done { .. }),
        |e: &Event| matches!(e, Event::GivenUp { .. }),
        |e: &Event| matches!(e, Event::Differs { began, .. } if !began.is_empty()),
    ] {
        assert!(records.iter().any(|r| event(&r.event)));
    }
}

fn kept_squeeze() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/kept/squeeze.jsonl")
}

/// The changes the second kept ledger was written from: a service whose chain is divided over
/// three devices, squeezed off one for a job of twice its priority, the loop ticking while the
/// job runs, and spread back when it ends (loop 15).
fn squeezed() -> Pool {
    let mut pool = served();
    pool.apply(submit_items(urgent(), 10), 1.0).unwrap();
    pool.apply(Change::Tick, 2.0).unwrap();
    pool.end("urgent", 3.0).unwrap();
    pool
}

#[test]
fn a_ledger_of_a_squeezed_chain_replays_to_the_records_it_logged() {
    let path = kept_squeeze();
    if std::env::var_os("MAG_KEEP_LEDGER").is_some() {
        std::fs::write(&path, squeezed().ledger().to_lines()).unwrap();
    }
    let read = Ledger::from_lines(&std::fs::read_to_string(&path).unwrap()).unwrap();
    assert_eq!(read.ledger.written_by.as_deref(), Some(VERSION));
    let pool = Pool::replay(&read.ledger).unwrap_or_else(|e| {
        panic!("{e:?}: raise the loop's number, and write the kept ledgers again")
    });
    assert_eq!(pool.ledger(), &read.ledger);
    // It holds the squeeze of the chain and its spread back, each the chosen candidate's.
    let chosen: Vec<&mag_by::Candidate> = (read.ledger.entries.iter())
        .filter_map(|e| e.record.chosen.map(|c| &e.record.candidates[c]))
        .collect();
    assert!(chosen.iter().any(|c| {
        c.moves.iter().any(|m| {
            matches!(m, mag_by::Move::Squeeze { taken } if taken.iter().any(|(p, _)| p == "p0"))
        })
    }));
    assert!(chosen.iter().any(|c| {
        (c.arrangements.iter().zip(&c.moves))
            .any(|(a, m)| a.job == "serve" && *m == mag_by::Move::Spread)
    }));
}
