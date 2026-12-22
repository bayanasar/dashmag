//! The words of a link between two members, written as JSON and read back.

use mag_by::{
    Announced, Arrangement, Backend, CONTROL, Control, DeviceId, Dtype, Fetch, Graph, Holding,
    InputItems, ItemsHeld, Member, Offer, Open, PROBE, Place, Refusal, Refused, Runs, Taken,
    Tensor, Tolerance, Trust, WIRE_VERSION, Work, WorkTold,
};
use serde_json::{Value, json};

fn round_trip<T>(value: &T, expected: Value)
where
    T: serde::Serialize + serde::de::DeserializeOwned + PartialEq + std::fmt::Debug,
{
    assert_eq!(serde_json::to_value(value).unwrap(), expected);
    assert_eq!(&serde_json::from_value::<T>(expected).unwrap(), value);
}

#[test]
fn the_wire_has_its_own_version() {
    // 2: a join says where its member answers, and the coordinator says what is placed.
    // 3: a step says whether it is settled.
    // 4: a step says the version of its weights, and a weight's next version is told.
    assert_eq!(WIRE_VERSION, 4);
}

#[test]
fn an_opening_names_its_wire_version_and_its_job() {
    round_trip(
        &Open {
            wire: WIRE_VERSION,
            job: "label".into(),
        },
        json!({ "wire": 4, "job": "label" }),
    );
    for bad in [
        json!({ "job": "label" }),
        json!({ "wire": 1 }),
        json!({ "wire": 1, "job": "label", "member": "laptop" }),
    ] {
        assert!(serde_json::from_value::<Open>(bad).is_err());
    }
}

#[test]
fn a_tensor_names_its_edge_step_arrangement_dtype_shape_and_bytes() {
    let into_part = Tensor {
        from: "b0".into(),
        to: Some("b1".into()),
        step: 7,
        arrangement: 41,
        dtype: Dtype::Bf16,
        shape: vec![2, 3],
        bytes: 12,
    };
    round_trip(
        &into_part,
        json!({ "from": "b0", "to": "b1", "step": 7, "arrangement": 41, "dtype": "bf16",
                "shape": [2, 3], "bytes": 12 }),
    );
    // A result of the job has no `to`.
    let result = Tensor {
        to: None,
        ..into_part
    };
    round_trip(
        &result,
        json!({ "from": "b0", "step": 7, "arrangement": 41, "dtype": "bf16", "shape": [2, 3],
                "bytes": 12 }),
    );
    for bad in [
        json!({ "from": "b0", "to": null, "step": 7, "arrangement": 0, "dtype": "bf16",
                "shape": [], "bytes": 0 }),
        json!({ "from": "b0", "step": 7, "arrangement": 0, "dtype": "bf16", "shape": [] }),
        json!({ "from": "b0", "step": -1, "arrangement": 0, "dtype": "bf16", "shape": [],
                "bytes": 0 }),
        json!({ "from": "b0", "step": 0, "arrangement": 0, "dtype": "bf16", "shape": [],
                "bytes": 0, "data": [] }),
        // Every tensor says the arrangement it was made under.
        json!({ "from": "b0", "step": 0, "dtype": "bf16", "shape": [], "bytes": 0 }),
        json!({ "from": "b0", "step": 0, "arrangement": -1, "dtype": "bf16", "shape": [],
                "bytes": 0 }),
    ] {
        assert!(serde_json::from_value::<Tensor>(bad).is_err());
    }
}

#[test]
fn the_control_channel_is_for_no_job_a_name_no_job_may_have() {
    assert_eq!(CONTROL, "");
    round_trip(
        &Open {
            wire: WIRE_VERSION,
            job: CONTROL.into(),
        },
        json!({ "wire": 4, "job": "" }),
    );
    let mut graph = Graph::from_json(include_str!("../graphs/example.json")).unwrap();
    assert_eq!(graph.check(), Ok(()));
    graph.job.name = CONTROL.into();
    assert_eq!(graph.check(), Err(Refusal::EmptyName { what: "job" }));
}

#[test]
fn the_probe_channel_is_for_no_job_a_name_no_job_may_have() {
    assert_eq!(PROBE, "/probe");
    round_trip(
        &Open {
            wire: WIRE_VERSION,
            job: PROBE.into(),
        },
        json!({ "wire": 4, "job": "/probe" }),
    );
    let mut graph = Graph::from_json(include_str!("../graphs/example.json")).unwrap();
    graph.job.name = PROBE.into();
    assert_eq!(
        graph.check(),
        Err(Refusal::ReservedName { name: PROBE.into() })
    );
    // A name that only holds it is a job's.
    graph.job.name = "/probe2".into();
    assert_eq!(graph.check(), Ok(()));
}

#[test]
fn a_member_joins_is_told_it_joined_leaves_and_gives_a_device_back_when_the_coordinator_says() {
    let join = Control::Join {
        member: Member {
            name: "laptop".into(),
            trust: Trust::Site,
            give_back_seconds: 2.0,
            units: None,
            fetch_bytes_per_second: None,
        },
        offers: vec![Offer {
            device: DeviceId {
                member: "laptop".into(),
                index: 0,
            },
            backend: Backend::Flex,
            memory_bytes: 1 << 30,
            tolerances: vec![Tolerance::Exact],
            dtypes: vec![Dtype::F32],
            costs: vec![],
        }],
        port: None,
        runs: vec![],
    };
    round_trip(
        &join,
        json!({ "join": {
            "member": { "name": "laptop", "trust": "site", "give_back_seconds": 2.0 },
            "offers": [{
                "device": { "member": "laptop", "index": 0 },
                "backend": "flex",
                "memory_bytes": 1073741824u64,
                "tolerances": ["exact"],
                "dtypes": ["f32"],
                "costs": []
            }]
        } }),
    );
    // A member that answers says at which port.
    let Control::Join { member, offers, .. } = join.clone() else {
        unreachable!()
    };
    let answers = Control::Join {
        member: member.clone(),
        offers: offers.clone(),
        port: Some(7070),
        runs: vec![],
    };
    let mut written = serde_json::to_value(&join).unwrap();
    written["join"]["port"] = json!(7070);
    round_trip(&answers, written.clone());
    for bad in [Value::Null, json!(70000), json!("192.0.2.7:7070")] {
        written["join"]["port"] = bad;
        assert!(serde_json::from_value::<Control>(written.clone()).is_err());
    }
    // A member whose runners run a job says, for each, its submission, its arrangement and the
    // parts they run; one that runs none says nothing, as a program just started.
    let running = Control::Join {
        member,
        offers,
        port: None,
        runs: vec![Runs {
            job: "two".into(),
            submission: 4,
            arrangement: 9,
            parts: vec!["sum".into()],
        }],
    };
    let mut written = serde_json::to_value(&join).unwrap();
    written["join"]["runs"] =
        json!([{ "job": "two", "submission": 4, "arrangement": 9, "parts": ["sum"] }]);
    round_trip(&running, written.clone());
    for bad in [
        Value::Null,
        json!([{ "job": "two", "submission": 4, "parts": ["sum"] }]),
        json!([{ "job": "two", "submission": 4, "arrangement": 9, "parts": ["sum"], "at": 1 }]),
    ] {
        written["join"]["runs"] = bad;
        assert!(serde_json::from_value::<Control>(written.clone()).is_err());
    }
    // Where it answers is the coordinator's to say: a join naming an address is refused.
    let mut written = serde_json::to_value(&join).unwrap();
    written["join"]["address"] = json!("192.0.2.7:7070");
    assert!(serde_json::from_value::<Control>(written).is_err());
    round_trip(
        &Control::Joined {
            give_back_seconds: 2.5,
        },
        json!({ "joined": { "give_back_seconds": 2.5 } }),
    );
    round_trip(&Control::Leave, json!("leave"));
    // The coordinator's word to give a device back, and the member's that it has.
    let device = DeviceId {
        member: "laptop".into(),
        index: 0,
    };
    round_trip(
        &Control::GiveBack {
            device: device.clone(),
            deadline_seconds: 30.0,
        },
        json!({ "give_back": { "device": { "member": "laptop", "index": 0 },
                               "deadline_seconds": 30.0 } }),
    );
    round_trip(
        &Control::GaveBack { device },
        json!({ "gave_back": { "device": { "member": "laptop", "index": 0 } } }),
    );
    for bad in [
        json!({ "give_back": { "device": { "member": "laptop", "index": 0 } } }),
        json!({ "give_back": { "deadline_seconds": 30.0 } }),
        json!({ "gave_back": { "device": { "member": "laptop", "index": 0 },
                               "deadline_seconds": 30.0 } }),
        json!({ "gave_back": {} }),
        json!("gave_back"),
        json!({ "join": { "offers": [] } }),
        json!({ "join": {
            "member": { "name": "laptop", "trust": "site", "give_back_seconds": 2.0 },
            "offers": [], "listen": "192.0.2.1:7340"
        } }),
        json!("join"),
        json!({ "leave": {} }),
        json!({ "joined": {} }),
        json!({ "joined": { "devices": [] } }),
        json!("joined"),
        json!({ "joined": { "give_back_seconds": 2.0, "devices": [] } }),
        json!("stay"),
    ] {
        assert!(
            serde_json::from_value::<Control>(bad.clone()).is_err(),
            "{bad}"
        );
    }
}

#[test]
fn a_reader_asks_a_holder_for_a_blob_and_is_given_it_or_told_why_not() {
    round_trip(
        &Fetch::Ask {
            hash: "sha256:00".into(),
        },
        json!({ "ask": { "hash": "sha256:00" } }),
    );
    round_trip(
        &Fetch::Blob {
            hash: "sha256:00".into(),
            bytes: 4096,
        },
        json!({ "blob": { "hash": "sha256:00", "bytes": 4096 } }),
    );
    round_trip(
        &Fetch::NotGiven {
            hash: "sha256:00".into(),
            reason: "not named for it".into(),
        },
        json!({ "not_given": { "hash": "sha256:00", "reason": "not named for it" } }),
    );
    // On a probe channel: the member's one ask, of bytes the coordinator makes, and the answer,
    // the bytes following in the body.
    round_trip(
        &Fetch::Probe { bytes: 8_000_000 },
        json!({ "probe": { "bytes": 8000000 } }),
    );
    round_trip(
        &Fetch::Probed { bytes: 8_000_000 },
        json!({ "probed": { "bytes": 8000000 } }),
    );
    for bad in [
        json!({ "ask": {} }),
        json!({ "blob": { "hash": "sha256:00" } }),
        json!({ "not_given": { "hash": "sha256:00" } }),
        json!({ "ask": { "hash": "sha256:00", "job": "two" } }),
        json!({ "probe": {} }),
        json!({ "probe": { "bytes": -1 } }),
        json!({ "probe": { "bytes": 8000000, "hash": "sha256:00" } }),
        json!({ "probed": { "bytes": "eight" } }),
    ] {
        assert!(
            serde_json::from_value::<Fetch>(bad.clone()).is_err(),
            "{bad}"
        );
    }
}

#[test]
fn a_receiver_says_how_many_tensors_it_has_taken_on_a_channel() {
    round_trip(&Taken { tensors: 3 }, json!({ "tensors": 3 }));
    for bad in [
        json!({}),
        json!({ "tensors": -1 }),
        json!({ "tensors": 3, "job": "two" }),
    ] {
        assert!(
            serde_json::from_value::<Taken>(bad.clone()).is_err(),
            "{bad}"
        );
    }
}

#[test]
fn a_receiver_says_why_it_refuses_and_whether_a_word_from_the_coordinator_could_lift_it() {
    round_trip(
        &Refused {
            reason: "the job has no part here".into(),
            until_told: true,
            submission: None,
            taken: None,
        },
        json!({ "reason": "the job has no part here", "until_told": true }),
    );
    round_trip(
        &Refused {
            reason: "its step is 9, and the job has 3 items".into(),
            until_told: false,
            submission: Some(4),
            taken: None,
        },
        json!({ "reason": "its step is 9, and the job has 3 items", "until_told": false,
                "submission": 4 }),
    );
    // Of a tensor, it says how many it took on the channel before it.
    round_trip(
        &Refused {
            reason: "its step is 9, and the job has 3 items".into(),
            until_told: false,
            submission: Some(4),
            taken: Some(5),
        },
        json!({ "reason": "its step is 9, and the job has 3 items", "until_told": false,
                "submission": 4, "taken": 5 }),
    );
    for bad in [
        json!({ "reason": "no" }),
        json!({ "until_told": true }),
        json!({ "reason": "no", "until_told": true, "submission": null }),
        json!({ "reason": "no", "until_told": true, "taken": null }),
        json!({ "reason": "no", "until_told": true, "taken": -1 }),
        json!({ "reason": "no", "until_told": true, "tensors": 3 }),
    ] {
        assert!(
            serde_json::from_value::<Refused>(bad.clone()).is_err(),
            "{bad}"
        );
    }
    // A count is not a refusal, nor a refusal a count: the sender tells them apart.
    assert!(serde_json::from_value::<Refused>(json!({ "tensors": 3 })).is_err());
    assert!(
        serde_json::from_value::<Taken>(json!({ "reason": "no", "until_told": true })).is_err()
    );
}

#[test]
fn the_coordinator_says_what_is_placed_on_a_member_and_whom_it_shares_it_with() {
    let device = |member: &str, index| DeviceId {
        member: member.into(),
        index,
    };
    let placed = Control::Placed {
        jobs: vec![Arrangement {
            job: "label".into(),
            places: vec![
                Place::On(device("laptop", 0)),
                Place::Copies(vec![device("server", 0), device("server", 1)]),
                Place::Waiting,
            ],
            counts: Vec::new(),
        }],
        peers: vec![
            Announced {
                member: "server".into(),
                address: Some("192.0.2.7:7070".into()),
                serial: "4f0a".into(),
                trust: Trust::Owner,
            },
            Announced {
                member: "phone".into(),
                address: None,
                serial: "77".into(),
                trust: Trust::Outside,
            },
        ],
        blobs: vec![Holding {
            job: "label".into(),
            hash: "sha256:00".into(),
            bytes: 4096,
            keep: Trust::Site,
            holder: "server".into(),
            reader: "laptop".into(),
        }],
        items_held: vec![],
        work: vec![],
    };
    let written = json!({ "placed": {
        "jobs": [{ "job": "label", "places": [
            { "on": { "member": "laptop", "index": 0 } },
            { "copies": [{ "member": "server", "index": 0 }, { "member": "server", "index": 1 }] },
            "waiting"
        ] }],
        "peers": [
            { "member": "server", "address": "192.0.2.7:7070", "serial": "4f0a", "trust": "owner" },
            { "member": "phone", "serial": "77", "trust": "outside" }
        ],
        "blobs": [{ "job": "label", "hash": "sha256:00", "bytes": 4096, "keep": "site",
                    "holder": "server", "reader": "laptop" }],
        "work": []
    } });
    round_trip(&placed, written.clone());
    // Nothing placed, and no one to share it with: said too, when the last job leaves.
    round_trip(
        &Control::Placed {
            jobs: vec![],
            peers: vec![],
            blobs: vec![],
            items_held: vec![],
            work: vec![],
        },
        json!({ "placed": { "jobs": [], "peers": [], "blobs": [], "work": [] } }),
    );
    // A whole input's items held for a reader, said as one.
    round_trip(
        &Control::Placed {
            jobs: vec![],
            peers: vec![],
            blobs: vec![],
            items_held: vec![ItemsHeld {
                job: "label".into(),
                input: "pages".into(),
                holder: "server".into(),
                reader: "laptop".into(),
            }],
            work: vec![],
        },
        json!({ "placed": { "jobs": [], "peers": [], "blobs": [], "items_held": [
            { "job": "label", "input": "pages", "holder": "server", "reader": "laptop" }
        ], "work": [] } }),
    );
    for bad in [
        json!({ "placed": { "jobs": [], "peers": [], "work": [] } }),
        json!({ "placed": { "jobs": [], "blobs": [], "work": [] } }),
        json!({ "placed": { "jobs": [], "peers": [], "blobs": [] } }),
        json!({ "placed": { "jobs": [], "peers": [{ "member": "server" }], "blobs": [], "work": [] } }),
        json!({ "placed": { "jobs": [], "blobs": [], "peers": [
            { "member": "server", "address": null, "serial": "4f0a", "trust": "owner" }
        ], "work": [] } }),
        json!({ "placed": { "jobs": [], "blobs": [], "peers": [
            { "member": "server", "serial": "4f0a" }
        ], "work": [] } }),
        json!({ "placed": { "jobs": [], "blobs": [], "peers": [
            { "member": "server", "serial": "4f0a", "trust": "owner", "keep": "owner" }
        ], "work": [] } }),
        json!({ "placed": { "jobs": [], "peers": [], "blobs": [
            { "job": "label", "hash": "sha256:00", "bytes": 1, "keep": "site", "holder": "server" }
        ], "work": [] } }),
    ] {
        assert!(
            serde_json::from_value::<Control>(bad.clone()).is_err(),
            "{bad}"
        );
    }
}

#[test]
fn a_member_is_told_each_jobs_work_and_says_each_step_it_ran() {
    let graph = json!({
        "job": { "name": "tally", "priority": 1, "need": {} },
        "inputs": [{ "name": "numbers", "bytes": 16, "keep": "site" }],
        "parts": [
            { "name": "halves", "unit": { "name": "split", "version": 1 }, "mark": "atomic",
              "step": "item", "memory_bytes": 1024, "weights": [], "tolerance": "exact" },
            { "name": "total", "unit": { "name": "sum", "version": 1 }, "mark": "atomic",
              "step": "item", "memory_bytes": 1024, "weights": [], "tolerance": "exact" }
        ],
        "chains": [],
        "edges": [
            { "from": "numbers", "to": "halves", "dtype": "f32", "bytes": 16 },
            { "from": "halves", "to": "total", "dtype": "f32", "bytes": 16 },
            { "from": "total", "dtype": "f32", "bytes": 4 }
        ]
    });
    let work = Work {
        submission: 4,
        arrangement: 9,
        graph: serde_json::from_value::<Graph>(graph.clone()).unwrap(),
        items: vec![InputItems {
            input: "numbers".into(),
            dtype: Dtype::F32,
            shape: vec![2],
            items: vec!["sha256:01".into(), "sha256:02".into(), "sha256:03".into()],
        }],
        pending: vec![1, 2],
        service: false,
        interactive: vec![],
    };
    let written = json!({
        "submission": 4,
        "arrangement": 9,
        "graph": graph,
        "items": [{ "input": "numbers", "dtype": "f32", "shape": [2],
                    "items": ["sha256:01", "sha256:02", "sha256:03"] }],
        "pending": [1, 2]
    });
    round_trip(&work, written.clone());
    for missing in ["submission", "arrangement", "graph", "items", "pending"] {
        let mut bad = written.clone();
        bad.as_object_mut().unwrap().remove(missing);
        assert!(serde_json::from_value::<Work>(bad).is_err(), "{missing}");
    }
    // As a `Placed` says it: the pending items as runs, and its items the first time only.
    let told = WorkTold {
        submission: 4,
        arrangement: 9,
        graph: work.graph.clone(),
        items: Some(work.items.clone()),
        pending: vec![[1, 3]],
        service: false,
        interactive: vec![],
    };
    let written = json!({
        "submission": 4,
        "arrangement": 9,
        "graph": graph,
        "items": [{ "input": "numbers", "dtype": "f32", "shape": [2],
                    "items": ["sha256:01", "sha256:02", "sha256:03"] }],
        "pending": [[1, 3]]
    });
    round_trip(&told, written.clone());
    let mut again = written.clone();
    again.as_object_mut().unwrap().remove("items");
    round_trip(
        &WorkTold {
            items: None,
            ..told.clone()
        },
        again,
    );
    // A service's work says so; another's does not say `service` at all.
    let mut served = written.clone();
    served["service"] = json!(true);
    round_trip(
        &WorkTold {
            service: true,
            ..told.clone()
        },
        served.clone(),
    );
    // Its items asked interactively, as runs, said only when there are some.
    served["interactive"] = json!([[2, 3]]);
    round_trip(
        &WorkTold {
            service: true,
            interactive: vec![[2, 3]],
            ..told.clone()
        },
        served,
    );
    let mut null = written;
    null["items"] = Value::Null;
    assert!(serde_json::from_value::<WorkTold>(null).is_err());
    round_trip(
        &Control::Stepped {
            job: "tally".into(),
            part: "total".into(),
            item: 2,
            device: DeviceId {
                member: "laptop".into(),
                index: 1,
            },
            arrangement: 7,
            seconds: 0.25,
            settled: true,
            copy: 0,
            sent: 0,
            version: 0,
        },
        json!({ "stepped": {
            "job": "tally",
            "part": "total",
            "item": 2,
            "device": { "member": "laptop", "index": 1 },
            "arrangement": 7,
            "seconds": 0.25,
        } }),
    );
    // Not settled: said, as false; settled, left unsaid.
    round_trip(
        &Control::Stepped {
            job: "tally".into(),
            part: "total".into(),
            item: 3,
            device: DeviceId {
                member: "laptop".into(),
                index: 1,
            },
            arrangement: 7,
            seconds: 0.125,
            settled: false,
            copy: 0,
            sent: 0,
            version: 0,
        },
        json!({ "stepped": {
            "job": "tally",
            "part": "total",
            "item": 3,
            "device": { "member": "laptop", "index": 1 },
            "arrangement": 7,
            "seconds": 0.125,
            "settled": false,
        } }),
    );
    // Bytes sent to other members: said when not 0.
    round_trip(
        &Control::Stepped {
            job: "tally".into(),
            part: "total".into(),
            item: 4,
            device: DeviceId {
                member: "laptop".into(),
                index: 1,
            },
            arrangement: 7,
            seconds: 0.125,
            settled: true,
            copy: 0,
            sent: 602_112,
            version: 0,
        },
        json!({ "stepped": {
            "job": "tally",
            "part": "total",
            "item": 4,
            "device": { "member": "laptop", "index": 1 },
            "arrangement": 7,
            "seconds": 0.125,
            "sent": 602_112,
        } }),
    );
    assert!(
        serde_json::from_value::<Control>(
            json!({ "stepped": { "job": "tally", "part": "total", "seconds": 0.25 } })
        )
        .is_err()
    );
    // A step that does not say its device and arrangement, as one before them did, is refused.
    assert!(
        serde_json::from_value::<Control>(json!({ "stepped": {
            "job": "tally", "part": "total", "item": 2, "seconds": 0.25
        } }))
        .is_err()
    );
    // Items asked of a service, numbered from `first`; interactive said only when it is.
    let asked = |interactive| Control::Asked {
        job: "serve".into(),
        submission: 4,
        first: 12,
        items: vec![mag_by::InputItems {
            input: "frames".into(),
            dtype: Dtype::Bf16,
            shape: vec![2],
            items: vec!["sha256:0c".into()],
        }],
        interactive,
    };
    let said = json!({ "asked": {
        "job": "serve", "submission": 4, "first": 12,
        "items": [{ "input": "frames", "dtype": "bf16", "shape": [2], "items": ["sha256:0c"] }]
    } });
    round_trip(&asked(false), said.clone());
    let mut interactive = said;
    interactive["asked"]["interactive"] = json!(true);
    round_trip(&asked(true), interactive);
    // The coordinator's word that the first so many steps said on the channel are recorded.
    round_trip(
        &Control::Recorded { steps: 7 },
        json!({ "recorded": { "steps": 7 } }),
    );
    for bad in [
        json!({ "recorded": {} }),
        json!({ "recorded": { "steps": -1 } }),
        json!("recorded"),
    ] {
        assert!(
            serde_json::from_value::<Control>(bad.clone()).is_err(),
            "{bad}"
        );
    }
    // A copy's pull of a batch of items, and the coordinator's answer, the items as runs.
    let device = json!({ "member": "laptop", "index": 1 });
    round_trip(
        &Control::Pull {
            job: "tally".into(),
            submission: 4,
            arrangement: 9,
            part: "total".into(),
            device: mag_by::DeviceId {
                member: "laptop".into(),
                index: 1,
            },
            holds: vec![[7, 9]],
            copy: 0,
        },
        json!({ "pull": {
            "job": "tally", "submission": 4, "arrangement": 9, "part": "total", "device": device,
            "holds": [[7, 9]]
        } }),
    );
    round_trip(
        &Control::Given {
            job: "tally".into(),
            submission: 4,
            arrangement: 9,
            part: "total".into(),
            device: mag_by::DeviceId {
                member: "laptop".into(),
                index: 1,
            },
            items: vec![[0, 3], [5, 6]],
            copy: 0,
            batch: None,
        },
        json!({ "given": {
            "job": "tally", "submission": 4, "arrangement": 9, "part": "total", "device": device,
            "items": [[0, 3], [5, 6]]
        } }),
    );
    // A copy after the first on its device names itself in its pull, its answer and its steps.
    round_trip(
        &Control::Pull {
            job: "tally".into(),
            submission: 4,
            arrangement: 9,
            part: "total".into(),
            device: mag_by::DeviceId {
                member: "laptop".into(),
                index: 1,
            },
            copy: 1,
            holds: vec![],
        },
        json!({ "pull": {
            "job": "tally", "submission": 4, "arrangement": 9, "part": "total", "device": device,
            "copy": 1, "holds": []
        } }),
    );
    round_trip(
        &Control::Given {
            job: "tally".into(),
            submission: 4,
            arrangement: 9,
            part: "total".into(),
            device: mag_by::DeviceId {
                member: "laptop".into(),
                index: 1,
            },
            copy: 3,
            items: vec![[0, 1]],
            batch: None,
        },
        json!({ "given": {
            "job": "tally", "submission": 4, "arrangement": 9, "part": "total", "device": device,
            "copy": 3, "items": [[0, 1]]
        } }),
    );
    round_trip(
        &Control::Stepped {
            job: "tally".into(),
            part: "total".into(),
            item: 2,
            device: mag_by::DeviceId {
                member: "laptop".into(),
                index: 1,
            },
            arrangement: 9,
            seconds: 0.25,
            settled: true,
            copy: 1,
            sent: 0,
            version: 0,
        },
        json!({ "stepped": {
            "job": "tally", "part": "total", "item": 2, "device": device, "arrangement": 9,
            "seconds": 0.25, "copy": 1
        } }),
    );
    for bad in [
        json!({ "pull": { "job": "tally", "submission": 4, "arrangement": 9, "part": "total" } }),
        json!({ "pull": {
            "job": "tally", "submission": 4, "arrangement": -1, "part": "total", "device": device,
            "holds": []
        } }),
        json!({ "pull": {
            "job": "tally", "submission": 4, "arrangement": 9, "part": "total", "device": device
        } }),
        json!({ "given": {
            "job": "tally", "submission": 4, "arrangement": 9, "part": "total", "device": device
        } }),
        json!({ "given": {
            "job": "tally", "submission": 4, "arrangement": 9, "part": "total", "device": device,
            "items": [[0, 3, 4]]
        } }),
        json!({ "given": {
            "job": "tally", "submission": 4, "arrangement": 9, "part": "total", "device": device,
            "items": [3], "more": 1
        } }),
        json!("pull"),
    ] {
        assert!(
            serde_json::from_value::<Control>(bad.clone()).is_err(),
            "{bad}"
        );
    }
    // A part that failed: on an item, or before it began one.
    round_trip(
        &Control::Failed {
            job: "tally".into(),
            submission: 4,
            part: "total".into(),
            places: vec![mag_by::Place::Waiting],
            arrangement: Some(9),
            item: Some(2),
            reason: "the unit refused the step".into(),
        },
        json!({ "failed": {
            "job": "tally", "submission": 4, "part": "total", "places": ["waiting"],
            "arrangement": 9, "item": 2, "reason": "the unit refused the step"
        } }),
    );
    round_trip(
        &Control::Failed {
            job: "tally".into(),
            submission: 4,
            part: "total".into(),
            places: vec![],
            arrangement: None,
            item: None,
            reason: "its unit could not be made".into(),
        },
        // A member before version 3 names no arrangement.
        json!({ "failed": {
            "job": "tally", "submission": 4, "part": "total", "places": [],
            "reason": "its unit could not be made"
        } }),
    );
    assert!(
        serde_json::from_value::<Control>(json!({ "failed": {
            "job": "tally", "submission": 4, "part": "total", "places": [], "item": null,
            "reason": "x"
        } }))
        .is_err()
    );
    assert!(
        serde_json::from_value::<Control>(json!({ "failed": {
            "job": "tally", "submission": 4, "part": "total", "places": [], "arrangement": null,
            "reason": "x"
        } }))
        .is_err()
    );
    // The blobs a member may not hold, and those of them it held.
    let hash = format!("sha256:{}", "b".repeat(64));
    round_trip(
        &Control::Drop {
            blobs: vec![hash.clone()],
        },
        json!({ "drop": { "blobs": [hash] } }),
    );
    round_trip(
        &Control::Dropped { blobs: vec![] },
        json!({ "dropped": { "blobs": [] } }),
    );
    // Weights to fetch ahead of a move onto a device, and that the store holds them.
    let on = DeviceId {
        member: "laptop".into(),
        index: 0,
    };
    round_trip(
        &Control::FetchAhead {
            job: "j".into(),
            device: on.clone(),
            blobs: vec![hash.clone()],
        },
        json!({ "fetch_ahead": {
            "job": "j",
            "device": { "member": "laptop", "index": 0 },
            "blobs": [hash],
        } }),
    );
    round_trip(
        &Control::FetchedAhead {
            device: on,
            blobs: vec![hash.clone()],
        },
        json!({ "fetched_ahead": {
            "device": { "member": "laptop", "index": 0 },
            "blobs": [hash],
        } }),
    );
    // That an end is there, on a quiet channel: a bare word.
    round_trip(&Control::Alive, json!("alive"));
    assert!(serde_json::from_value::<Control>(json!({ "alive": {} })).is_err());
    // The rate a joined member's fetches keep blobs at: a float, bytes a second.
    round_trip(
        &Control::FetchRate {
            bytes_per_second: 2.8e6,
        },
        json!({ "fetch_rate": { "bytes_per_second": 2800000.0 } }),
    );
    for bad in [
        json!({ "fetch_rate": {} }),
        json!({ "fetch_rate": { "bytes_per_second": "fast" } }),
        json!({ "fetch_rate": { "bytes_per_second": null } }),
        json!({ "fetch_rate": { "bytes_per_second": 1.0, "member": "laptop" } }),
    ] {
        assert!(
            serde_json::from_value::<Control>(bad.clone()).is_err(),
            "{bad}"
        );
    }
    // As many as one word names, at the longest a hash is, fit a header.
    let most = Control::Drop {
        blobs: vec![hash; mag_by::DROP_AT_ONCE],
    };
    assert!(serde_json::to_vec(&most).unwrap().len() < 1 << 20);
}

/// A loop's words, version 4's: a step says the version of its part's weights it began under,
/// when not 0, the coordinator tells a member a weight's next version by its hash, and gives a
/// learner its batch by the hash of the blob that holds it.
#[test]
fn a_step_says_its_weights_version_a_member_is_told_the_next_and_a_learner_its_batch() {
    let stepped = |version| Control::Stepped {
        job: "loop".into(),
        part: "rollout".into(),
        item: 9,
        device: DeviceId {
            member: "laptop".into(),
            index: 0,
        },
        arrangement: 2,
        seconds: 4.5,
        settled: true,
        copy: 1,
        sent: 0,
        version,
    };
    let said = |version: Option<u64>| {
        let mut word = json!({ "stepped": {
            "job": "loop",
            "part": "rollout",
            "item": 9,
            "device": { "member": "laptop", "index": 0 },
            "arrangement": 2,
            "seconds": 4.5,
            "copy": 1,
        } });
        if let Some(v) = version {
            word["stepped"]["version"] = v.into();
        }
        word
    };
    round_trip(&stepped(3), said(Some(3)));
    // Under the submitted weights, version 0: left unsaid.
    round_trip(&stepped(0), said(None));
    round_trip(
        &Control::Weights {
            job: "loop".into(),
            part: "rollout".into(),
            blob: 0,
            version: 3,
            hash: format!("sha256:{}", "d".repeat(64)),
        },
        json!({ "weights": {
            "job": "loop",
            "part": "rollout",
            "blob": 0,
            "version": 3,
            "hash": format!("sha256:{}", "d".repeat(64)),
        } }),
    );
    // A learner is given its batch's blob by hash; a copy's answer names none, as above.
    let batch = format!("sha256:{}", "b".repeat(64));
    round_trip(
        &Control::Given {
            job: "loop".into(),
            submission: 1,
            arrangement: 2,
            part: "learn".into(),
            device: DeviceId {
                member: "workstation".into(),
                index: 0,
            },
            copy: 0,
            items: vec![[4, 6]],
            batch: Some(batch.clone()),
        },
        json!({ "given": {
            "job": "loop", "submission": 1, "arrangement": 2, "part": "learn",
            "device": { "member": "workstation", "index": 0 },
            "items": [[4, 6]], "batch": batch,
        } }),
    );
    // A batch is named or left out, never `null`.
    assert!(
        serde_json::from_value::<Control>(json!({ "given": {
            "job": "loop", "submission": 1, "arrangement": 2, "part": "learn",
            "device": { "member": "workstation", "index": 0 },
            "items": [[4, 6]], "batch": null,
        } }))
        .is_err()
    );
    // Every field is said: a version told without its blob is refused.
    assert!(
        serde_json::from_value::<Control>(json!({ "weights": {
            "job": "loop", "part": "rollout", "version": 3, "hash": "h"
        } }))
        .is_err()
    );
}
