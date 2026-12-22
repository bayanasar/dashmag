//! The graph file: read, checked, and written back.

use mag_by::{
    Backend, Blob, Dtype, Edge, Graph, Input, Job, Mark, Need, Part, Pin, ReadError, Refusal, Step,
    TakeFault, Tolerance, Trust, Unit, VersionOf,
};

const EXAMPLE: &str = include_str!("../graphs/example.json");

/// The example with one change made to its JSON.
fn changed(change: impl FnOnce(&mut serde_json::Value)) -> String {
    let mut v: serde_json::Value = serde_json::from_str(EXAMPLE).unwrap();
    change(&mut v);
    serde_json::to_string(&v).unwrap()
}

#[test]
fn the_example_reads_and_writes_back_byte_for_byte() {
    let g = Graph::from_json(EXAMPLE).unwrap();
    assert_eq!(g.parts.len(), 5);
    assert_eq!(g.to_json(), EXAMPLE);
}

#[test]
fn the_examples_counts_are_released_and_its_labels_stay_at_owner() {
    let g = Graph::from_json(EXAMPLE).unwrap();
    let k = g.keeps().unwrap();
    let names: Vec<_> = g.parts.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(names, ["decode", "b0", "b1", "head", "count"]);
    // Every part reads data kept at owner, the count included: it stays at owner.
    assert_eq!(k.parts, [Trust::Owner; 5]);
    // The labels reach the count and leave the job unreleased; only the count leaves, released
    // to outside.
    assert_eq!(k.edges[5..], [Trust::Owner, Trust::Owner, Trust::Outside]);
}

#[test]
fn a_wrong_format_is_refused_first() {
    let other = changed(|v| v["format"] = "other".into());
    assert!(matches!(
        Graph::from_json(&other),
        Err(ReadError::Format { found: Some(f) }) if f == "\"other\""
    ));
    let missing = changed(|v| {
        v.as_object_mut().unwrap().remove("format");
    });
    assert!(matches!(
        Graph::from_json(&missing),
        Err(ReadError::Format { found: None })
    ));
    assert!(matches!(
        Graph::from_json("[]"),
        Err(ReadError::Format { found: None })
    ));
}

#[test]
fn a_newer_version_is_refused_as_newer_not_for_its_fields() {
    let newer = changed(|v| {
        v["version"] = 5.into();
        v["objective"] = "makespan".into();
    });
    let err = Graph::from_json(&newer).unwrap_err();
    assert!(matches!(&err, ReadError::Version { found: Some(f) } if f == "5"));
    assert_eq!(
        err.to_string(),
        "the version is 5; this reader reads versions 1 to 4"
    );
    let zero = changed(|v| v["version"] = 0.into());
    assert!(matches!(
        Graph::from_json(&zero),
        Err(ReadError::Version { found: Some(f) }) if f == "0"
    ));
    let missing = changed(|v| {
        v.as_object_mut().unwrap().remove("version");
    });
    assert!(matches!(
        Graph::from_json(&missing),
        Err(ReadError::Version { found: None })
    ));
}

#[test]
fn unknown_fields_are_refused() {
    for change in [
        (|v: &mut serde_json::Value| v["objective"] = "makespan".into()) as fn(&mut _),
        |v| v["job"]["deadline"] = 1.into(),
        |v| v["parts"][0]["memory"] = 1.into(),
        |v| v["edges"][0]["size"] = 1.into(),
        |v| v["parts"][0]["mark"] = "replicated".into(),
    ] {
        let err = Graph::from_json(&changed(change)).unwrap_err();
        assert!(matches!(err, ReadError::Json(_)), "{err}");
    }
}

#[test]
fn an_input_s_level_must_be_written() {
    let missing = changed(|v| {
        v["inputs"][0].as_object_mut().unwrap().remove("keep");
    });
    let err = Graph::from_json(&missing).unwrap_err();
    assert!(err.to_string().contains("keep"), "{err}");
    // A level not among the three is refused.
    let unknown = changed(|v| v["inputs"][0]["keep"] = "anyone".into());
    assert!(matches!(
        Graph::from_json(&unknown),
        Err(ReadError::Json(_))
    ));
}

#[test]
fn null_is_not_an_absent_option() {
    let null_pin = changed(|v| v["parts"][0]["pin"] = serde_json::Value::Null);
    assert!(matches!(
        Graph::from_json(&null_pin),
        Err(ReadError::Json(_))
    ));
    // A need that is not finite is written as null, and so cannot come back as no need.
    let mut g = Graph::from_json(EXAMPLE).unwrap();
    g.job.need.rate_per_second = Some(f64::NAN);
    assert!(g.to_json().contains("\"rate_per_second\": null"));
    assert!(matches!(
        Graph::from_json(&g.to_json()),
        Err(ReadError::Json(_))
    ));
}

#[test]
fn a_graph_that_fails_its_check_is_refused() {
    let duplicate = changed(|v| v["parts"][1]["name"] = "decode".into());
    assert!(matches!(
        Graph::from_json(&duplicate),
        Err(ReadError::Refused(Refusal::DuplicateName { name })) if name == "decode"
    ));
}

#[test]
fn left_out_fields_take_their_defaults() {
    let text = r#"{
        "format": "mag-graph",
        "version": 2,
        "job": { "name": "j", "priority": 1 },
        "parts": [{
            "name": "p",
            "unit": { "name": "u", "version": 3 },
            "step": "token",
            "memory_bytes": 10,
            "tolerance": "bf16"
        }]
    }"#;
    let g = Graph::from_json(text).unwrap();
    assert_eq!(g.job.need, Need::default());
    assert!(g.inputs.is_empty() && g.chains.is_empty() && g.edges.is_empty());
    let p = &g.parts[0];
    assert_eq!(p.mark, Mark::Atomic);
    assert!(p.weights.is_empty());
    assert_eq!(p.pin, None);
    // Written back, every field is present but the absent options.
    let written = g.to_json();
    assert!(written.contains("\"mark\": \"atomic\""));
    assert!(written.contains("\"weights\": []"));
    assert!(!written.contains("\"pin\""));
    assert!(!written.contains("\"need\": {\n      \""));
    assert_eq!(Graph::from_json(&written).unwrap(), g);
}

/// A graph using every variant and every field.
fn everything() -> Graph {
    let steps = [Step::Item, Step::Token, Step::OptimiserStep, Step::Round];
    let tolerances = [
        Tolerance::Exact,
        Tolerance::F32,
        Tolerance::Bf16,
        Tolerance::Int8,
    ];
    let pins = [
        None,
        Some(Pin::Member("member-b".into())),
        Some(Pin::Backend(Backend::Cuda)),
        Some(Pin::Backend(Backend::Rocm)),
        Some(Pin::Backend(Backend::Mlx)),
        Some(Pin::Backend(Backend::Flex)),
    ];
    let parts: Vec<Part> = pins
        .into_iter()
        .enumerate()
        .map(|(i, pin)| Part {
            name: format!("p{i}"),
            unit: Unit {
                name: format!("u{i}"),
                version: i as u32 + 1,
            },
            mark: if i == 5 {
                Mark::Replicable
            } else {
                Mark::Atomic
            },
            step: steps[i % 4],
            memory_bytes: u64::MAX - i as u64,
            weights: (0..i)
                .map(|w| Blob {
                    hash: format!("h{w}"),
                    bytes: w as u64,
                    keep: [Trust::Outside, Trust::Site, Trust::Owner][w % 3],
                })
                .collect(),
            tolerance: tolerances[i % 4],
            pin,
            note: (i % 2 == 0).then(|| format!("part {i}: why it is here")),
            with: None,
        })
        .collect();
    Graph {
        job: Job {
            name: "everything".into(),
            priority: u32::MAX,
            need: Need {
                rate_per_second: Some(0.1),
                deadline_seconds: Some(1e300),
            },
            seed: None,
            note: Some("the job's note, with \"quotes\" and a\nnewline".into()),
        },
        inputs: vec![
            Input {
                name: "local".into(),
                bytes: 0,
                keep: Trust::Owner,
            },
            Input {
                name: "public".into(),
                bytes: 7,
                keep: Trust::Outside,
            },
        ],
        chains: vec![mag_by::Chain {
            name: "c".into(),
            parts: vec!["p0".into(), "p1".into(), "p2".into()],
        }],
        edges: vec![
            Edge {
                from: "local".into(),
                to: Some("p0".into()),
                dtype: Dtype::F64,
                bytes: 1,
                release: None,
                take: None,
                stale: None,
                version_of: None,
                note: None,
            },
            Edge {
                from: "p0".into(),
                to: Some("p1".into()),
                dtype: Dtype::F32,
                bytes: 2,
                release: Some(Trust::Site),
                take: None,
                stale: None,
                version_of: None,
                note: Some("an edge's note".into()),
            },
            Edge {
                from: "p1".into(),
                to: Some("p2".into()),
                dtype: Dtype::Bf16,
                bytes: 3,
                release: None,
                take: None,
                stale: None,
                version_of: None,
                note: None,
            },
            Edge {
                from: "public".into(),
                to: Some("p5".into()),
                dtype: Dtype::F16,
                bytes: 4,
                release: None,
                take: None,
                stale: None,
                version_of: None,
                note: None,
            },
            Edge {
                from: "p5".into(),
                to: None,
                dtype: Dtype::I64,
                bytes: 5,
                release: Some(Trust::Outside),
                take: None,
                stale: None,
                version_of: None,
                note: None,
            },
        ],
        parts,
        note: Some("a graph-wide note".into()),
    }
}

#[test]
fn every_field_and_variant_round_trips() {
    let g = everything();
    g.check().unwrap();
    let text = g.to_json();
    let back = Graph::from_json(&text).unwrap();
    assert_eq!(back, g);
    assert_eq!(back.to_json(), text);
    for word in [
        "\"optimiser_step\"",
        "\"round\"",
        "\"int8\"",
        "\"replicable\"",
        "\"member\": \"member-b\"",
        "\"backend\": \"rocm\"",
        "\"backend\": \"flex\"",
        "\"rate_per_second\": 0.1",
        "\"dtype\": \"f64\"",
        "\"dtype\": \"i64\"",
        "\"note\": \"a graph-wide note\"",
        "\"keep\": \"site\"",
        "\"release\": \"site\"",
    ] {
        assert!(text.contains(word), "{word} not in\n{text}");
    }
}

#[test]
fn every_dtype_round_trips() {
    for dtype in [
        Dtype::F64,
        Dtype::F32,
        Dtype::Bf16,
        Dtype::F16,
        Dtype::I64,
        Dtype::I32,
        Dtype::I8,
        Dtype::U8,
        Dtype::Bool,
        Dtype::Bytes,
    ] {
        let mut g = everything();
        g.edges[0].dtype = dtype;
        assert_eq!(Graph::from_json(&g.to_json()).unwrap(), g, "{dtype:?}");
    }
}

#[test]
fn an_edge_without_a_dtype_is_refused() {
    let missing = changed(|v| {
        v["edges"][0].as_object_mut().unwrap().remove("dtype");
    });
    let err = Graph::from_json(&missing).unwrap_err();
    assert!(err.to_string().contains("dtype"), "{err}");
}

/// The example's text with `insert` placed just after the first occurrence of `after`.
fn with_text(after: &str, insert: &str) -> String {
    let at = EXAMPLE.find(after).expect("the example has it") + after.len();
    format!("{}{insert}{}", &EXAMPLE[..at], &EXAMPLE[at..])
}

#[test]
fn a_repeated_key_is_refused_wherever_it_stands() {
    let cases = [
        (
            with_text("\"keep\": \"owner\"", ", \"keep\": \"outside\""),
            "inputs[0].keep",
        ),
        (
            with_text("\"keep\": \"outside\"", ", \"keep\": \"owner\""),
            "inputs[1].keep",
        ),
        (
            with_text("\"release\": \"outside\"", ", \"release\": \"owner\""),
            "edges[7].release",
        ),
        (with_text("\"version\": 4", ", \"version\": 4"), "version"),
    ];
    for (text, at) in cases {
        let err = Graph::from_json(&text).unwrap_err();
        assert!(
            matches!(&err, ReadError::RepeatedKey { at: got } if got == at),
            "{at}: {err}"
        );
    }
}

#[test]
fn format_and_version_are_still_checked_before_a_repeated_key() {
    let text = with_text("\"keep\": \"owner\"", ", \"keep\": \"outside\"")
        .replace("\"version\": 4", "\"version\": 5");
    assert!(matches!(
        Graph::from_json(&text),
        Err(ReadError::Version { .. })
    ));
}

#[test]
fn a_weights_blob_without_its_level_is_refused() {
    let missing = changed(|v| {
        v["parts"][1]["weights"][0]
            .as_object_mut()
            .unwrap()
            .remove("keep");
    });
    let err = Graph::from_json(&missing).unwrap_err();
    assert!(err.to_string().contains("keep"), "{err}");
}

/// The example with a back part added to its first atomic part with no pin, as a training job's
/// graph has: a graph of version 3.
fn with_a_back_part() -> Graph {
    let mut g = Graph::from_json(EXAMPLE).unwrap();
    let forward = (g.parts.iter())
        .find(|p| p.mark == Mark::Atomic && p.pin.is_none())
        .expect("the example has an atomic part")
        .clone();
    g.parts.push(Part {
        name: format!("{}.back", forward.name),
        unit: forward.unit.back(),
        memory_bytes: 0,
        weights: vec![],
        with: Some(forward.name.clone()),
        note: None,
        ..forward.clone()
    });
    // Its state edge.
    g.edges.push(Edge {
        from: format!("{}.back", forward.name),
        to: None,
        dtype: Dtype::Bytes,
        bytes: 0,
        release: None,
        take: None,
        stale: None,
        version_of: None,
        note: None,
    });
    g.check().unwrap();
    g
}

#[test]
fn a_back_part_reads_and_writes_back_and_is_version_3s() {
    let g = with_a_back_part();
    let text = g.to_json();
    let forward = g.parts.last().unwrap().with.clone().unwrap();
    assert!(text.contains(&format!("\"with\": \"{forward}\"")), "{text}");
    assert_eq!(Graph::from_json(&text).unwrap(), g);
    assert_eq!(Graph::from_json(&text).unwrap().to_json(), text);
    // A part with no `with` writes none.
    assert!(!EXAMPLE.contains("\"with\""));
    // A file of version 2 has no `with`: one that has is refused for it.
    let two = text.replacen("\"version\": 4", "\"version\": 2", 1);
    let err = Graph::from_json(&two).unwrap_err();
    assert!(
        matches!(&err, ReadError::Json(_)) && err.to_string().contains("version 3"),
        "{err}"
    );
    // And one of version 2 without it is read as it was.
    let example_two = EXAMPLE.replacen("\"version\": 4", "\"version\": 2", 1);
    assert_eq!(
        Graph::from_json(&example_two).unwrap(),
        Graph::from_json(EXAMPLE).unwrap()
    );
}

/// M-2's loop as a file of version 4: `rollout`, replicable, holds an adapter; `learn` takes 4 of
/// its results a step, at most 2 versions old, holds state on its state edge, and gives the next
/// version of the adapter on its version edge. The job states its seed.
fn rollout_and_learn() -> serde_json::Value {
    let part = |name: &str, mark: &str| {
        serde_json::json!({
            "name": name,
            "unit": { "name": name, "version": 1 },
            "mark": mark,
            "step": "item",
            "memory_bytes": 1024,
            "weights": [{ "hash": format!("{name}-weights"), "bytes": 4, "keep": "outside" }],
            "tolerance": "bf16"
        })
    };
    serde_json::json!({
        "format": "mag-graph",
        "version": 4,
        "job": { "name": "loop", "priority": 1, "seed": 7 },
        "inputs": [{ "name": "prompts", "bytes": 512, "keep": "owner" }],
        "parts": [part("rollout", "replicable"), part("learn", "atomic")],
        "edges": [
            { "from": "prompts", "to": "rollout", "dtype": "bytes", "bytes": 512 },
            {
                "from": "rollout", "to": "learn", "dtype": "bytes", "bytes": 4096,
                "take": 4, "stale": 2
            },
            { "from": "learn", "dtype": "bytes", "bytes": 0 },
            {
                "from": "learn", "dtype": "bytes", "bytes": 0,
                "version_of": { "part": "rollout", "blob": 0 }
            }
        ]
    })
}

#[test]
fn a_loop_reads_and_writes_back_and_is_version_4s() {
    let text = rollout_and_learn().to_string();
    let g = Graph::from_json(&text).unwrap();
    assert_eq!(g.job.seed, Some(7));
    assert_eq!((g.edges[1].take, g.edges[1].stale), (Some(4), Some(2)));
    assert_eq!(
        g.edges[3].version_of,
        Some(VersionOf {
            part: "rollout".into(),
            blob: 0
        })
    );
    assert!(g.holds_state(1) && g.is_state(2) && !g.is_state(3));
    let written = g.to_json();
    assert!(written.contains("\"take\": 4") && written.contains("\"seed\": 7"));
    assert_eq!(Graph::from_json(&written).unwrap(), g);
    assert_eq!(Graph::from_json(&written).unwrap().to_json(), written);
    // An edge or a job without them writes none.
    assert!(!EXAMPLE.contains("\"take\"") && !EXAMPLE.contains("\"seed\""));
    assert!(!EXAMPLE.contains("\"stale\"") && !EXAMPLE.contains("\"version_of\""));
}

/// A change made to a file's JSON.
type FileChange = fn(&mut serde_json::Value);

/// Each of version 4's fields in a file of version 2 or 3 is refused for it, and the same file with
/// none of them is read as that version read it: `learn`'s edge to no part a result, not a state.
#[test]
fn a_file_of_version_2_or_3_with_a_field_of_version_4_is_refused() {
    let earlier = |version: u64, change: FileChange| {
        let mut v = rollout_and_learn();
        v["version"] = version.into();
        change(&mut v);
        Graph::from_json(&v.to_string())
    };
    let cases: [(&str, FileChange); 4] = [
        ("an edge's `take`", |v| {
            v["edges"][1].as_object_mut().unwrap().remove("stale");
            v["edges"].as_array_mut().unwrap().pop();
            v["job"].as_object_mut().unwrap().remove("seed");
        }),
        ("an edge's `stale`", |v| {
            v["edges"][1].as_object_mut().unwrap().remove("take");
            v["edges"].as_array_mut().unwrap().pop();
            v["job"].as_object_mut().unwrap().remove("seed");
        }),
        ("an edge's `version_of`", |v| {
            let e = v["edges"][1].as_object_mut().unwrap();
            e.remove("take");
            e.remove("stale");
            v["job"].as_object_mut().unwrap().remove("seed");
        }),
        ("the job's `seed`", |v| {
            let e = v["edges"][1].as_object_mut().unwrap();
            e.remove("take");
            e.remove("stale");
            v["edges"].as_array_mut().unwrap().pop();
        }),
    ];
    for version in [2, 3] {
        for (what, change) in cases {
            let err = earlier(version, change).unwrap_err();
            assert!(
                matches!(&err, ReadError::Json(_))
                    && err.to_string().contains(&format!(
                        "{what} is a field of version 4, and the file is of an earlier version"
                    )),
                "{what} in version {version}: {err}"
            );
        }
        let g = earlier(version, |v| {
            let e = v["edges"][1].as_object_mut().unwrap();
            e.remove("take");
            e.remove("stale");
            v["edges"].as_array_mut().unwrap().pop();
            v["job"].as_object_mut().unwrap().remove("seed");
        })
        .unwrap();
        assert!(!g.holds_state(1) && !g.is_state(2), "version {version}");
    }
}

/// A refusal of a loop's edge reads back as the check's.
#[test]
fn a_loop_s_refusal_is_the_check_s() {
    let mut v = rollout_and_learn();
    v["edges"][1]["take"] = 0.into();
    let err = Graph::from_json(&v.to_string()).unwrap_err();
    assert!(matches!(
        err,
        ReadError::Refused(Refusal::BadTake {
            edge: 1,
            why: TakeFault::Zero
        })
    ));
}
