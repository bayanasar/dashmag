//! The words of the door, written as JSON and read back.

use mag_by::{
    Arrangement, Asks, Backend, Description, DeviceId, DeviceKind, DoorAnswer, DoorRefusal,
    DoorRequest, Dtype, Event, Failure, Graph, Items, Measured, Place, Progress, Record,
    ResultFile, Stamp, TakeBack, Trust, Unit,
};
use serde_json::{Value, json};

fn round_trip<T>(value: &T, expected: Value)
where
    T: serde::Serialize + serde::de::DeserializeOwned + PartialEq + std::fmt::Debug,
{
    assert_eq!(serde_json::to_value(value).unwrap(), expected);
    assert_eq!(&serde_json::from_value::<T>(expected).unwrap(), value);
}

fn example() -> Graph {
    Graph::from_json(include_str!("../graphs/example.json")).unwrap()
}

fn id(member: &str, index: u32) -> DeviceId {
    DeviceId {
        member: member.into(),
        index,
    }
}

fn record(job: &str) -> Record {
    Record {
        event: Event::Arrival { job: job.into() },
        candidates: vec![],
        chosen: None,
        greedy: false,
        lowered: vec![],
        trials: vec![],
        kept_off: Default::default(),
        fetch_ahead: Vec::new(),
        lost: Vec::new(),
    }
}

#[test]
fn a_request_submits_a_graph_with_its_stamp_ends_a_job_or_asks_the_status() {
    let graph = example();
    let stamp = Stamp {
        by: Some("ops".into()),
        devices: None,
        priority_ceiling: Some(2),
    };
    let submit = DoorRequest::Submit {
        graph: graph.clone(),
        stamp: stamp.clone(),
        inputs: vec![],
        weights: vec![],
        service: false,
    };
    round_trip(
        &submit,
        json!({ "submit": {
            "graph": serde_json::to_value(&graph).unwrap(),
            "stamp": { "by": "ops", "priority_ceiling": 2 }
        } }),
    );
    // With the data it reads: each input's items in order, and the files of weights.
    let with_data = DoorRequest::Submit {
        graph: graph.clone(),
        stamp: stamp.clone(),
        inputs: vec![Items {
            input: "frames".into(),
            files: vec!["/srv/a.bin".into(), "/srv/b.bin".into()],
        }],
        weights: vec!["/srv/w.safetensors".into()],
        service: false,
    };
    round_trip(
        &with_data,
        json!({ "submit": {
            "graph": serde_json::to_value(&graph).unwrap(),
            "stamp": { "by": "ops", "priority_ceiling": 2 },
            "inputs": [{ "input": "frames", "files": ["/srv/a.bin", "/srv/b.bin"] }],
            "weights": ["/srv/w.safetensors"]
        } }),
    );
    for bad in [
        json!([{ "input": "frames" }]),
        json!([{ "input": "frames", "files": ["/srv/a.bin"], "keep": "site" }]),
        json!([{ "files": [] }]),
    ] {
        let mut v = serde_json::to_value(&with_data).unwrap();
        v["submit"]["inputs"] = bad.clone();
        assert!(serde_json::from_value::<DoorRequest>(v).is_err(), "{bad}");
    }
    round_trip(
        &DoorRequest::End {
            job: "label-frames".into(),
        },
        json!({ "end": { "job": "label-frames" } }),
    );
    round_trip(&DoorRequest::Status, json!("status"));
    // A service: said only when it is one.
    round_trip(
        &DoorRequest::Submit {
            graph: graph.clone(),
            stamp: stamp.clone(),
            inputs: vec![],
            weights: vec![],
            service: true,
        },
        json!({ "submit": {
            "graph": serde_json::to_value(&graph).unwrap(),
            "stamp": { "by": "ops", "priority_ceiling": 2 },
            "service": true
        } }),
    );
    round_trip(
        &DoorRequest::Result {
            job: "tally".into(),
            directory: "/out".into(),
        },
        json!({ "result": { "job": "tally", "directory": "/out" } }),
    );
    // Items asked of a service, under the asker's key; interactive said only when it is.
    round_trip(
        &DoorRequest::Ask {
            job: "serve".into(),
            key: "client-1/7".into(),
            inputs: vec![Items {
                input: "frames".into(),
                files: vec!["/srv/c.bin".into()],
            }],
            interactive: false,
        },
        json!({ "ask": {
            "job": "serve",
            "key": "client-1/7",
            "inputs": [{ "input": "frames", "files": ["/srv/c.bin"] }]
        } }),
    );
    round_trip(
        &DoorRequest::Ask {
            job: "serve".into(),
            key: "k".into(),
            inputs: vec![],
            interactive: true,
        },
        json!({ "ask": { "job": "serve", "key": "k", "inputs": [], "interactive": true } }),
    );
    round_trip(
        &DoorRequest::Answer {
            job: "serve".into(),
            item: 7,
            directory: "/out".into(),
        },
        json!({ "answer": { "job": "serve", "item": 7, "directory": "/out" } }),
    );
    for bad in [
        json!({ "ask": { "job": "serve", "inputs": [] } }),
        json!({ "ask": { "job": "serve", "key": "k" } }),
        json!({ "answer": { "job": "serve", "directory": "/out" } }),
    ] {
        assert!(
            serde_json::from_value::<DoorRequest>(bad.clone()).is_err(),
            "{bad}"
        );
    }
    for bad in [
        json!({ "submit": { "graph": serde_json::to_value(&graph).unwrap() } }),
        json!({ "end": { "job": "label-frames", "by": "ops" } }),
        json!({ "end": {} }),
        json!({ "status": {} }),
        json!({ "take_back": { "need": {}, "deadline_seconds": 1.0 } }),
        json!({ "take_back": { "need": { "kind": {} } } }),
        json!({ "take_back": { "need": { "kind": { "cores": 8 }, "deadline_seconds": 1.0 } } }),
        json!({ "take_back": null }),
        json!("take_back"),
        json!("stop"),
    ] {
        assert!(
            serde_json::from_value::<DoorRequest>(bad.clone()).is_err(),
            "{bad}"
        );
    }
}

#[test]
fn a_request_takes_a_device_back_by_need_and_may_name_one_which_the_door_refuses() {
    let need = DoorRequest::TakeBack(TakeBack::Need {
        kind: DeviceKind {
            backend: Some(Backend::Cuda),
            memory_bytes: Some(1 << 30),
            ..DeviceKind::default()
        },
        deadline_seconds: 30.0,
    });
    round_trip(
        &need,
        json!({ "take_back": { "need": {
            "kind": { "backend": "cuda", "memory_bytes": 1073741824u64 },
            "deadline_seconds": 30.0
        } } }),
    );
    round_trip(
        &DoorRequest::TakeBack(TakeBack::Need {
            kind: DeviceKind::default(),
            deadline_seconds: 0.0,
        }),
        json!({ "take_back": { "need": { "kind": {}, "deadline_seconds": 0.0 } } }),
    );
    // By name it is a word too, which the coordinator refuses.
    round_trip(
        &DoorRequest::TakeBack(TakeBack::Member {
            member: "laptop".into(),
            deadline_seconds: 5.0,
        }),
        json!({ "take_back": { "member": { "member": "laptop", "deadline_seconds": 5.0 } } }),
    );
}

#[test]
fn an_answer_carries_the_record_and_where_the_job_is_or_the_pool_or_a_typed_refusal() {
    let device = DeviceId {
        member: "server".into(),
        index: 0,
    };
    let placed = DoorAnswer::Submitted {
        record: record("tally"),
        arrangement: Arrangement {
            job: "tally".into(),
            places: vec![Place::On(device.clone())],
            counts: Vec::new(),
        },
    };
    round_trip(
        &placed,
        json!({ "submitted": {
            "record": serde_json::to_value(record("tally")).unwrap(),
            "arrangement": { "job": "tally", "places": [{ "on": { "member": "server",
                                                                 "index": 0 } }] }
        } }),
    );
    assert_eq!(placed.placed(), Some(true));
    let waits = DoorAnswer::Submitted {
        record: record("tally"),
        arrangement: Arrangement {
            job: "tally".into(),
            places: vec![Place::On(device), Place::Waiting],
            counts: Vec::new(),
        },
    };
    assert_eq!(waits.placed(), Some(false));

    let ended = DoorAnswer::Ended {
        record: record("tally"),
    };
    round_trip(
        &ended,
        json!({ "ended": { "record": serde_json::to_value(record("tally")).unwrap() } }),
    );
    assert_eq!(ended.placed(), None);

    let pool = Description {
        at: 12.5,
        members: vec![],
        offers: vec![],
        jobs: vec![],
        formats: vec![],
    };
    // The pool's asks have their place, and are left out by a coordinator that does not say them.
    let status = DoorAnswer::Status {
        pool: pool.clone(),
        asks: None,
        progress: vec![],
        measured: vec![],
    };
    round_trip(
        &status,
        json!({ "status": { "pool": serde_json::to_value(&pool).unwrap() } }),
    );
    round_trip(
        &DoorAnswer::Status {
            pool: pool.clone(),
            asks: Some(Asks {
                wants: None,
                gives_back: vec!["laptop".into()],
            }),
            progress: vec![],
            measured: vec![],
        },
        json!({ "status": {
            "pool": serde_json::to_value(&pool).unwrap(),
            "asks": { "gives_back": ["laptop"] }
        } }),
    );
    // Each unit on each device measured, with its prediction, left out when there is none.
    let measured = Measured {
        unit: Unit {
            name: "label".into(),
            version: 1,
        },
        device: DeviceId {
            member: "laptop".into(),
            index: 0,
        },
        predicted_seconds: 0.05,
        predicted_band: 1.0,
        mean_seconds: 0.2,
        count: 8,
    };
    assert!((measured.difference() - 3.0).abs() < 1e-12);
    round_trip(
        &DoorAnswer::Status {
            pool: pool.clone(),
            asks: None,
            progress: vec![],
            measured: vec![measured],
        },
        json!({ "status": {
            "pool": serde_json::to_value(&pool).unwrap(),
            "measured": [{
                "unit": { "name": "label", "version": 1 },
                "device": { "member": "laptop", "index": 0 },
                "predicted_seconds": 0.05,
                "predicted_band": 1.0,
                "mean_seconds": 0.2,
                "count": 8
            }]
        } }),
    );
    // How far each job with data has run: one done, one not, one failed, left out when there is
    // none.
    let failure = Failure {
        part: "sum".into(),
        item: Some(2),
        member: "server".into(),
        reason: "the unit refused the step".into(),
    };
    let progress = vec![
        Progress {
            job: "tally".into(),
            results: 3,
            of: 3,
            failed: None,
            service: false,
        },
        Progress {
            job: "label".into(),
            results: 1,
            of: 4,
            failed: None,
            service: false,
        },
        Progress {
            job: "count".into(),
            results: 2,
            of: 4,
            failed: Some(failure.clone()),
            service: false,
        },
    ];
    assert!(progress[0].done() && !progress[1].done() && !progress[2].done());
    // A service is never done, every result asked of it in or not.
    let serving = Progress {
        job: "serve".into(),
        results: 3,
        of: 3,
        failed: None,
        service: true,
    };
    assert!(!serving.done());
    assert_eq!(
        serde_json::to_value(&serving).unwrap(),
        json!({ "job": "serve", "results": 3, "of": 3, "service": true })
    );
    round_trip(
        &DoorAnswer::Status {
            pool: pool.clone(),
            asks: None,
            progress,
            measured: vec![],
        },
        json!({ "status": {
            "pool": serde_json::to_value(&pool).unwrap(),
            "progress": [
                { "job": "tally", "results": 3, "of": 3 },
                { "job": "label", "results": 1, "of": 4 },
                { "job": "count", "results": 2, "of": 4, "failed": {
                    "part": "sum", "item": 2, "member": "server",
                    "reason": "the unit refused the step"
                } }
            ]
        } }),
    );
    // A job's results, written to files.
    round_trip(
        &DoorAnswer::Results {
            job: "tally".into(),
            files: vec![ResultFile {
                part: "sum".into(),
                item: 0,
                hash: "sha256:00".into(),
                dtype: Dtype::F32,
                shape: vec![],
                path: "/out/sum-0".into(),
                state: false,
            }],
        },
        json!({ "results": { "job": "tally", "files": [
            { "part": "sum", "item": 0, "hash": "sha256:00", "dtype": "f32", "shape": [],
              "path": "/out/sum-0" }
        ] } }),
    );
    // A back part's state, written as a file of its own.
    round_trip(
        &DoorAnswer::Results {
            job: "train".into(),
            files: vec![ResultFile {
                part: "f.back".into(),
                item: 0,
                hash: "sha256:0b".into(),
                dtype: Dtype::Bytes,
                shape: vec![],
                path: "/out/f.back-state.safetensors".into(),
                state: true,
            }],
        },
        json!({ "results": { "job": "train", "files": [
            { "part": "f.back", "item": 0, "hash": "sha256:0b", "dtype": "bytes", "shape": [],
              "path": "/out/f.back-state.safetensors", "state": true }
        ] } }),
    );
    // Items asked, their numbers; said again, the same numbers.
    round_trip(
        &DoorAnswer::Asked {
            job: "serve".into(),
            first: 12,
            count: 2,
            again: false,
        },
        json!({ "asked": { "job": "serve", "first": 12, "count": 2 } }),
    );
    round_trip(
        &DoorAnswer::Asked {
            job: "serve".into(),
            first: 12,
            count: 2,
            again: true,
        },
        json!({ "asked": { "job": "serve", "first": 12, "count": 2, "again": true } }),
    );
    // One item's results, written to files.
    round_trip(
        &DoorAnswer::Answered {
            job: "serve".into(),
            item: 12,
            files: vec![ResultFile {
                part: "f".into(),
                item: 12,
                hash: "sha256:0c".into(),
                dtype: Dtype::F32,
                shape: vec![10],
                path: "/out/f-12.safetensors".into(),
                state: false,
            }],
        },
        json!({ "answered": { "job": "serve", "item": 12, "files": [
            { "part": "f", "item": 12, "hash": "sha256:0c", "dtype": "f32", "shape": [10],
              "path": "/out/f-12.safetensors" }
        ] } }),
    );

    for (refusal, expected) in [
        (
            DoorRefusal::NotService {
                job: "tally".into(),
            },
            json!({ "not_service": { "job": "tally" } }),
        ),
        (
            DoorRefusal::KeyReused {
                job: "serve".into(),
                key: "k".into(),
            },
            json!({ "key_reused": { "job": "serve", "key": "k" } }),
        ),
        (
            DoorRefusal::NotAnswered {
                job: "serve".into(),
                item: 12,
                results: 0,
                of: 1,
            },
            json!({ "not_answered": { "job": "serve", "item": 12, "results": 0, "of": 1 } }),
        ),
        (
            DoorRefusal::NoItem {
                job: "serve".into(),
                item: 14,
                items: 14,
            },
            json!({ "no_item": { "job": "serve", "item": 14, "items": 14 } }),
        ),
        (
            DoorRefusal::Unreadable {
                error: "not JSON".into(),
            },
            json!({ "unreadable": { "error": "not JSON" } }),
        ),
        (
            DoorRefusal::Pool {
                reason: "the pool already holds a job named `tally`".into(),
            },
            json!({ "pool": { "reason": "the pool already holds a job named `tally`" } }),
        ),
        (
            DoorRefusal::NoJob {
                job: "tally".into(),
            },
            json!({ "no_job": { "job": "tally" } }),
        ),
        (
            DoorRefusal::NotDone {
                job: "tally".into(),
                results: 1,
                of: 3,
            },
            json!({ "not_done": { "job": "tally", "results": 1, "of": 3 } }),
        ),
        (
            DoorRefusal::Failed {
                job: "count".into(),
                failure: failure.clone(),
            },
            json!({ "failed": { "job": "count", "failure": {
                "part": "sum", "item": 2, "member": "server",
                "reason": "the unit refused the step"
            } } }),
        ),
        (
            DoorRefusal::Unwritten {
                reason: "/out/sum-0: File exists".into(),
            },
            json!({ "unwritten": { "reason": "/out/sum-0: File exists" } }),
        ),
        (
            DoorRefusal::Unmet { slow: vec![] },
            json!({ "unmet": { "slow": [] } }),
        ),
        (
            DoorRefusal::Unmet {
                slow: vec![id("laptop", 0)],
            },
            json!({ "unmet": { "slow": [{ "member": "laptop", "index": 0 }] } }),
        ),
        (DoorRefusal::ByName, json!("by_name")),
        (DoorRefusal::NoStore, json!("no_store")),
        (
            DoorRefusal::Data {
                reason: "no input named `pixels`".into(),
            },
            json!({ "data": { "reason": "no input named `pixels`" } }),
        ),
        (
            DoorRefusal::NotHeld {
                hash: "sha256:00".into(),
            },
            json!({ "not_held": { "hash": "sha256:00" } }),
        ),
        (
            DoorRefusal::AboveCoordinator {
                what: "the input `frames`".into(),
                keep: Trust::Owner,
                coordinator: Trust::Site,
            },
            json!({ "above_coordinator": {
                "what": "the input `frames`", "keep": "owner", "coordinator": "site"
            } }),
        ),
        (
            DoorRefusal::BelowKnown {
                hash: "sha256:00".into(),
                known: Trust::Owner,
                asked: Trust::Outside,
            },
            json!({ "below_known": {
                "hash": "sha256:00", "known": "owner", "asked": "outside"
            } }),
        ),
    ] {
        round_trip(
            &DoorAnswer::Refused {
                refusal: refusal.clone(),
            },
            json!({ "refused": { "refusal": expected } }),
        );
    }
    assert_eq!(
        DoorRefusal::NoJob {
            job: "tally".into()
        }
        .to_string(),
        "the pool holds no job named `tally`"
    );
    assert_eq!(
        DoorRefusal::Unmet { slow: vec![] }.to_string(),
        "no device in the pool is of the kind asked for"
    );
    assert_eq!(
        DoorRefusal::Unmet {
            slow: vec![id("laptop", 0), id("server", 1)]
        }
        .to_string(),
        "the devices of the kind asked for (laptop/0, server/1) are each of a member that takes \
         longer than the deadline to give a device back"
    );
    assert!(DoorRefusal::ByName.to_string().contains("SIGTERM"));
    assert_eq!(
        DoorRefusal::Failed {
            job: "count".into(),
            failure: Failure {
                item: None,
                ..failure.clone()
            },
        }
        .to_string(),
        "`count` failed: the part `sum` failed on `server`: the unit refused the step"
    );
    assert_eq!(
        failure.to_string(),
        "the part `sum` failed at item 2 on `server`: the unit refused the step"
    );
    assert_eq!(
        DoorRefusal::AboveCoordinator {
            what: "the input `frames`".into(),
            keep: Trust::Owner,
            coordinator: Trust::Site,
        }
        .to_string(),
        "the input `frames` is kept at `owner`, above the coordinator's own trust, `site`"
    );
    assert_eq!(
        DoorRefusal::BelowKnown {
            hash: "sha256:00".into(),
            known: Trust::Owner,
            asked: Trust::Outside,
        }
        .to_string(),
        "sha256:00 is kept at `owner` in this pool, and the submission gives it `outside`: a \
         blob's level is never lowered"
    );

    // A device taken back: the one chosen, the record of its leave, and whether its member said
    // it gave it back in time.
    let leave = Record {
        event: Event::Leave {
            device: id("laptop", 0),
        },
        ..record("tally")
    };
    for given_back in [true, false] {
        round_trip(
            &DoorAnswer::TakenBack {
                device: id("laptop", 0),
                record: leave.clone(),
                given_back,
            },
            json!({ "taken_back": {
                "device": { "member": "laptop", "index": 0 },
                "record": serde_json::to_value(&leave).unwrap(),
                "given_back": given_back
            } }),
        );
    }

    for bad in [
        json!({ "status": { "pool": serde_json::to_value(&pool).unwrap(), "asks": null } }),
        json!({ "ended": {} }),
        json!({ "refused": { "refusal": { "busy": {} } } }),
        json!({ "submitted": { "record": serde_json::to_value(record("tally")).unwrap() } }),
        json!({ "refused": { "refusal": { "unmet": {} } } }),
        json!({ "refused": { "refusal": { "by_name": {} } } }),
        json!({ "taken_back": {
            "device": { "member": "laptop", "index": 0 },
            "record": serde_json::to_value(record("tally")).unwrap()
        } }),
    ] {
        assert!(
            serde_json::from_value::<DoorAnswer>(bad.clone()).is_err(),
            "{bad}"
        );
    }
}
