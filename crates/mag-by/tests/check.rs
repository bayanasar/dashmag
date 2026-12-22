//! Each refusal of `Graph::check`, triggered once, and graphs that pass.

use mag_by::{
    Backend, Blob, Chain, Dtype, Edge, Graph, Input, Job, Mark, Need, Part, Pin, Refusal,
    STALE_FLOOR, Step, TakeFault, Tolerance, Trust, Unit, VersionOf, VersionOfFault, WithFault,
    item_seed,
};

fn part(name: &str, mark: Mark) -> Part {
    Part {
        name: name.into(),
        unit: Unit {
            name: "block".into(),
            version: 1,
        },
        mark,
        step: Step::Item,
        memory_bytes: 1 << 20,
        weights: vec![Blob {
            hash: "h".into(),
            bytes: 4,
            keep: Trust::Outside,
        }],
        tolerance: Tolerance::F32,
        pin: None,
        note: None,
        with: None,
    }
}

fn edge(from: &str, to: Option<&str>) -> Edge {
    Edge {
        from: from.into(),
        to: to.map(Into::into),
        dtype: Dtype::Bf16,
        bytes: 8,
        release: None,
        take: None,
        stale: None,
        version_of: None,
        note: None,
    }
}

/// An input read by a replicable part, a chain of three blocks after it, and a result.
fn valid() -> Graph {
    Graph {
        job: Job {
            name: "job".into(),
            priority: 1,
            need: Need {
                rate_per_second: Some(20.0),
                deadline_seconds: None,
            },
            seed: None,
            note: None,
        },
        inputs: vec![Input {
            name: "frames".into(),
            bytes: 1000,
            keep: Trust::Owner,
        }],
        parts: vec![
            part("decode", Mark::Replicable),
            part("b0", Mark::Atomic),
            part("b1", Mark::Atomic),
            part("b2", Mark::Atomic),
        ],
        chains: vec![Chain {
            name: "model".into(),
            parts: vec!["b0".into(), "b1".into(), "b2".into()],
        }],
        edges: vec![
            edge("frames", Some("decode")),
            edge("decode", Some("b0")),
            edge("b0", Some("b1")),
            edge("b1", Some("b2")),
            edge("b2", None),
        ],
        note: None,
    }
}

fn refused(change: impl FnOnce(&mut Graph)) -> Refusal {
    let mut g = valid();
    change(&mut g);
    g.check().expect_err("the change should be refused")
}

#[test]
fn a_valid_graph_passes() {
    valid().check().unwrap();
}

#[test]
fn a_cycle_and_pins_pass() {
    let mut g = valid();
    // The last block feeds the first again: the check looks for no cycle.
    g.edges.push(edge("b2", Some("b0")));
    g.parts[0].pin = Some(Pin::Backend(Backend::Rocm));
    g.parts[1].pin = Some(Pin::Member("member-a".into()));
    g.edges[2].release = Some(Trust::Site);
    g.check().unwrap();
}

#[test]
fn empty_names() {
    for (what, change) in [
        (
            "job",
            (|g: &mut Graph| g.job.name.clear()) as fn(&mut Graph),
        ),
        ("input", |g| g.inputs[0].name.clear()),
        ("part", |g| g.parts[3].name.clear()),
        ("chain", |g| g.chains[0].name.clear()),
        ("unit", |g| g.parts[1].unit.name.clear()),
        ("blob's hash", |g| g.parts[2].weights[0].hash.clear()),
        ("pinned member", |g| {
            g.parts[0].pin = Some(Pin::Member(String::new()))
        }),
    ] {
        assert_eq!(refused(change), Refusal::EmptyName { what }, "{what}");
    }
}

#[test]
fn duplicate_names_across_inputs_parts_and_chains() {
    let name = |n: &str| Refusal::DuplicateName { name: n.into() };
    assert_eq!(refused(|g| g.parts[1].name = "b1".into()), name("b1"));
    assert_eq!(
        refused(|g| g.inputs[0].name = "decode".into()),
        name("decode")
    );
    assert_eq!(
        refused(|g| g.chains[0].name = "frames".into()),
        name("frames")
    );
}

#[test]
fn no_parts() {
    let mut g = valid();
    g.parts.clear();
    g.chains.clear();
    g.edges.clear();
    assert_eq!(g.check(), Err(Refusal::NoParts));
}

#[test]
fn a_part_needs_some_memory() {
    assert_eq!(
        refused(|g| g.parts[2].memory_bytes = 0),
        Refusal::ZeroMemory { part: "b1".into() }
    );
    // An edge may carry nothing but an order.
    let mut g = valid();
    g.edges[2].bytes = 0;
    g.check().unwrap();
}

#[test]
fn zero_priority() {
    assert_eq!(refused(|g| g.job.priority = 0), Refusal::ZeroPriority);
}

#[test]
fn bad_needs() {
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            refused(|g| g.job.need.rate_per_second = Some(bad)),
            Refusal::BadNeed {
                field: "rate_per_second"
            }
        );
        assert_eq!(
            refused(|g| g.job.need.deadline_seconds = Some(bad)),
            Refusal::BadNeed {
                field: "deadline_seconds"
            }
        );
    }
}

#[test]
fn edges_with_unknown_ends() {
    assert_eq!(
        refused(|g| g.edges[1].from = "nothing".into()),
        Refusal::UnknownSource {
            edge: 1,
            name: "nothing".into()
        }
    );
    // A chain is a name, but not something data leaves or enters.
    assert_eq!(
        refused(|g| g.edges[1].from = "model".into()),
        Refusal::UnknownSource {
            edge: 1,
            name: "model".into()
        }
    );
    assert_eq!(
        refused(|g| g.edges[4].to = Some("model".into())),
        Refusal::UnknownTarget {
            edge: 4,
            name: "model".into()
        }
    );
    assert_eq!(
        refused(|g| g.edges[0].to = Some("frames".into())),
        Refusal::EdgeIntoInput {
            edge: 0,
            name: "frames".into()
        }
    );
}

#[test]
fn a_replicable_part_needs_a_source_of_items() {
    assert_eq!(
        refused(|g| {
            g.edges.remove(0);
        }),
        Refusal::ReplicableWithoutSource {
            part: "decode".into()
        }
    );
}

#[test]
fn an_input_is_never_released() {
    assert_eq!(
        refused(|g| g.edges[0].release = Some(Trust::Outside)),
        Refusal::ReleaseFromInput {
            edge: 0,
            name: "frames".into()
        }
    );
}

#[test]
fn chains() {
    let chain = || "model".to_string();
    assert_eq!(
        refused(|g| g.chains[0].parts.truncate(1)),
        Refusal::ShortChain { chain: chain() }
    );
    assert_eq!(
        refused(|g| g.chains[0].parts[1] = "frames".into()),
        Refusal::UnknownChainPart {
            chain: chain(),
            part: "frames".into()
        }
    );
    assert_eq!(
        refused(|g| g.chains[0].parts[0] = "decode".into()),
        Refusal::ReplicableInChain {
            chain: chain(),
            part: "decode".into()
        }
    );
    assert_eq!(
        refused(|g| g.chains.push(Chain {
            name: "again".into(),
            parts: vec!["b2".into(), "b0".into()],
        })),
        Refusal::RepeatedChainPart { part: "b2".into() }
    );
    assert_eq!(
        refused(|g| g.chains[0].parts.push("b0".into())),
        Refusal::RepeatedChainPart { part: "b0".into() }
    );
    // The edge between the second and third block is gone.
    assert_eq!(
        refused(|g| {
            g.edges.remove(3);
        }),
        Refusal::ChainGap {
            chain: chain(),
            from: "b1".into(),
            to: "b2".into()
        }
    );
}

#[test]
fn refusals_say_what_is_wrong() {
    let text = Refusal::ChainGap {
        chain: "model".into(),
        from: "b1".into(),
        to: "b2".into(),
    }
    .to_string();
    assert_eq!(
        text,
        "in the chain `model`, no edge goes from `b1` to the next part, `b2`"
    );
}

/// A training job's graph, unrolled: the forward chain `f0`, `f1`, then each back part on its
/// forward part's device, `f1.back` (the loss in it) and `f0.back`, the gradients running back.
fn training() -> Graph {
    let mut g = valid();
    let forward = |name: &str| part(name, Mark::Atomic);
    let back = |of: &Part| Part {
        name: format!("{}.back", of.name),
        unit: of.unit.back(),
        memory_bytes: 0,
        weights: vec![],
        with: Some(of.name.clone()),
        ..of.clone()
    };
    let (f0, f1) = (forward("f0"), forward("f1"));
    g.parts = vec![back(&f1), back(&f0), f0, f1];
    g.chains = vec![Chain {
        name: "forward".into(),
        parts: vec!["f0".into(), "f1".into()],
    }];
    g.edges = vec![
        edge("frames", Some("f0")),
        edge("f0", Some("f1")),
        edge("f1", Some("f1.back")),
        edge("f1", None),
        edge("f1.back", Some("f0.back")),
        state("f1.back"),
        state("f0.back"),
    ];
    g
}

/// The state edge of back part `from`: to no part, `bytes`, of no stated size.
fn state(from: &str) -> Edge {
    Edge {
        dtype: Dtype::Bytes,
        bytes: 0,
        ..edge(from, None)
    }
}

fn with_refused(change: impl FnOnce(&mut Graph)) -> (String, WithFault) {
    let mut g = training();
    change(&mut g);
    match g.check().expect_err("the change should be refused") {
        Refusal::BadWith { part, why } => (part, why),
        other => panic!("refused for another reason: {other}"),
    }
}

#[test]
fn a_training_graph_with_back_parts_passes() {
    let g = training();
    g.check().unwrap();
    assert_eq!(
        g.parts[0].unit,
        Unit {
            name: "block.back".into(),
            version: 1
        }
    );
}

/// A change made to a graph.
type Change = Box<dyn FnOnce(&mut Graph)>;

/// The second back part of [`training`], `f0.back`.
fn back(g: &mut Graph) -> &mut Part {
    &mut g.parts[1]
}

#[test]
fn a_back_part_is_refused_unless_it_is_as_its_forward_part_s_back() {
    let cases: Vec<(Change, WithFault)> = vec![
        (
            Box::new(|g| back(g).with = Some("f9".into())),
            WithFault::Unknown { name: "f9".into() },
        ),
        (
            Box::new(|g| back(g).with = Some("f0.back".into())),
            WithFault::NamesBack {
                name: "f0.back".into(),
            },
        ),
        (
            Box::new(|g| back(g).with = Some("f1.back".into())),
            WithFault::NamesBack {
                name: "f1.back".into(),
            },
        ),
        (
            Box::new(|g| back(g).with = Some("f1".into())),
            WithFault::NamedTwice { name: "f1".into() },
        ),
        (
            Box::new(|g| back(g).unit.name = "block".into()),
            WithFault::Unit,
        ),
        (Box::new(|g| back(g).unit.version = 2), WithFault::Unit),
        (
            Box::new(|g| {
                back(g).weights = vec![Blob {
                    hash: "h".into(),
                    bytes: 4,
                    keep: Trust::Outside,
                }]
            }),
            WithFault::Weights,
        ),
        (Box::new(|g| back(g).memory_bytes = 1), WithFault::Memory),
        (
            Box::new(|g| {
                back(g).with = None;
                back(g).memory_bytes = 1;
            }),
            WithFault::NoWith,
        ),
        // `f0.back`'s state edge is the last.
        (
            Box::new(|g| {
                g.edges.pop();
            }),
            WithFault::State,
        ),
        (
            Box::new(|g| g.edges.push(state("f0.back"))),
            WithFault::State,
        ),
        (
            Box::new(|g| g.edges.last_mut().unwrap().dtype = Dtype::F32),
            WithFault::State,
        ),
        (
            Box::new(|g| g.edges.last_mut().unwrap().bytes = 1),
            WithFault::State,
        ),
        (
            Box::new(|g| back(g).mark = Mark::Replicable),
            WithFault::Mark,
        ),
        (
            Box::new(|g| {
                // Out of its chain, which refuses a replicable part first.
                g.chains.clear();
                g.parts[2].mark = Mark::Replicable;
            }),
            WithFault::Mark,
        ),
        (
            Box::new(|g| {
                g.chains[0].parts.push("f0.back".into());
                g.edges.push(edge("f1", Some("f0.back")));
            }),
            WithFault::InChain,
        ),
        (
            Box::new(|g| back(g).pin = Some(Pin::Backend(Backend::Cuda))),
            WithFault::Placement,
        ),
        (
            Box::new(|g| back(g).tolerance = Tolerance::Bf16),
            WithFault::Placement,
        ),
    ];
    for (change, fault) in cases {
        let what = format!("{fault:?}");
        let (part, why) = with_refused(change);
        assert_eq!(part, "f0.back", "{what}");
        assert_eq!(why, fault, "{what}");
        assert!(
            Refusal::BadWith { part, why }
                .to_string()
                .starts_with("the part `f0.back`: "),
            "{what}"
        );
    }
}

/// A back part needs no memory of its own; a forward part still needs some.
#[test]
fn a_back_part_needs_no_memory_and_its_forward_part_does() {
    training().check().unwrap();
    let mut g = training();
    g.parts[2].memory_bytes = 0;
    assert_eq!(
        g.check().unwrap_err(),
        Refusal::ZeroMemory { part: "f0".into() }
    );
}

#[test]
fn a_back_part_s_state_edge_is_known_as_such() {
    let g = training();
    let states: Vec<usize> = (0..g.edges.len()).filter(|&k| g.is_state(k)).collect();
    assert_eq!(states, [5, 6]);
    assert!(!g.is_state(g.edges.len()));
}

/// M-2's loop, graph version 4: `rollout`, replicable, reads the frames and holds two blobs;
/// `learn`, atomic, takes 4 of its results a step (edge 1, at most 2 versions old), holds state on
/// its state edge (edge 2), gives the next version of `rollout`'s second blob on its version edge
/// (edge 3), and has a result of its own (edge 4).
fn rollout_and_learn() -> Graph {
    let mut g = valid();
    g.job.seed = Some(7);
    let mut rollout = part("rollout", Mark::Replicable);
    rollout.weights.push(Blob {
        hash: "adapter".into(),
        bytes: 4,
        keep: Trust::Outside,
    });
    g.parts = vec![rollout, part("learn", Mark::Atomic)];
    g.chains = vec![];
    g.edges = vec![
        edge("frames", Some("rollout")),
        Edge {
            take: Some(4),
            stale: Some(2),
            ..edge("rollout", Some("learn"))
        },
        state("learn"),
        version_of("learn", "rollout", 1),
        edge("learn", None),
    ];
    g
}

/// An edge from `from` that gives the next version of blob `blob` of `part`.
fn version_of(from: &str, part: &str, blob: usize) -> Edge {
    Edge {
        version_of: Some(VersionOf {
            part: part.into(),
            blob,
        }),
        ..state(from)
    }
}

/// Why [`rollout_and_learn`], changed, is refused: the edge and the fault.
fn loop_refused(change: impl FnOnce(&mut Graph)) -> Refusal {
    let mut g = rollout_and_learn();
    change(&mut g);
    g.check().expect_err("the change should be refused")
}

#[test]
fn a_loop_passes_and_its_learner_holds_state() {
    let g = rollout_and_learn();
    g.check().unwrap();
    assert_eq!(
        (0..2).map(|p| g.holds_state(p)).collect::<Vec<_>>(),
        [false, true]
    );
    // Its state edge is a state edge; its version edge and its result are not.
    let states: Vec<usize> = (0..g.edges.len()).filter(|&k| g.is_state(k)).collect();
    assert_eq!(states, [2]);
    // The copies of `rollout` share the items: its one edge out has a `take`.
    assert!(g.shares_items(0));
    assert!(!g.shares_items(1));
    assert!(!g.holds_state(2));
}

/// The parts of a `with` pair hold state, both of them; no part of a graph without a pair or a
/// `take` does.
#[test]
fn a_pair_holds_state_and_other_parts_do_not() {
    let g = training();
    assert!((0..g.parts.len()).all(|p| g.holds_state(p)));
    let g = valid();
    assert!((0..g.parts.len()).all(|p| !g.holds_state(p)));
}

/// Without graph version 4's words, the same graph means what version 3 made it mean: the edge
/// to no part of `bytes` and 0 bytes is a result of `learn`, which holds no state, and `rollout`,
/// with an edge to another part, does not share the items.
#[test]
fn without_a_take_an_older_graph_means_what_it_meant() {
    let mut g = rollout_and_learn();
    g.job.seed = None;
    g.edges[1].take = None;
    g.edges[1].stale = None;
    g.edges.remove(3);
    g.check().unwrap();
    assert!(!g.holds_state(1));
    assert!((0..g.edges.len()).all(|k| !g.is_state(k)));
    assert!(!g.shares_items(0));
}

#[test]
fn a_take_or_a_stale_is_refused_unless_it_is_as_the_edge_s_docs_say() {
    let cases: Vec<(Change, usize, TakeFault)> = vec![
        (Box::new(|g| g.edges[1].take = Some(0)), 1, TakeFault::Zero),
        (
            Box::new(|g| g.edges[0].take = Some(1)),
            0,
            TakeFault::NotReplicable {
                name: "frames".into(),
            },
        ),
        (
            Box::new(|g| g.parts[0].mark = Mark::Atomic),
            1,
            TakeFault::NotReplicable {
                name: "rollout".into(),
            },
        ),
        // The copies of `rollout` do not share the items with a part before it, nor with another
        // part than `learn` after it.
        (
            Box::new(|g| {
                g.parts.push(part("decode", Mark::Atomic));
                g.edges[0].to = Some("decode".into());
                g.edges.push(edge("decode", Some("rollout")));
            }),
            1,
            TakeFault::NotShared {
                name: "rollout".into(),
            },
        ),
        (
            Box::new(|g| {
                g.parts.push(part("score", Mark::Atomic));
                g.edges.push(edge("rollout", Some("score")));
            }),
            1,
            TakeFault::NotShared {
                name: "rollout".into(),
            },
        ),
        (
            Box::new(|g| {
                g.edges.push(Edge {
                    take: Some(1),
                    ..edge("rollout", None)
                })
            }),
            5,
            TakeFault::ToNoPart,
        ),
        // `learn` with no state edge, with two, or replicable holds no state.
        (
            Box::new(|g| {
                g.edges.remove(2);
            }),
            1,
            TakeFault::NoState {
                name: "learn".into(),
            },
        ),
        (
            Box::new(|g| g.edges.push(state("learn"))),
            1,
            TakeFault::NoState {
                name: "learn".into(),
            },
        ),
        (
            Box::new(|g| g.parts[1].mark = Mark::Replicable),
            1,
            TakeFault::NoState {
                name: "learn".into(),
            },
        ),
        (
            Box::new(|g| {
                g.parts.push(part("rollout2", Mark::Replicable));
                g.edges.push(edge("frames", Some("rollout2")));
                g.edges.push(Edge {
                    take: Some(1),
                    ..edge("rollout2", Some("learn"))
                });
            }),
            6,
            TakeFault::Twice {
                name: "learn".into(),
            },
        ),
        (
            Box::new(|g| g.edges[0].stale = Some(2)),
            0,
            TakeFault::StaleWithoutTake,
        ),
        (
            Box::new(|g| g.edges[1].stale = Some(0)),
            1,
            TakeFault::StaleFloor { stale: 0 },
        ),
        (
            Box::new(|g| {
                g.edges.remove(3);
            }),
            1,
            TakeFault::StaleUnversioned {
                name: "rollout".into(),
            },
        ),
    ];
    for (change, edge, fault) in cases {
        let what = format!("{fault:?}");
        assert_eq!(
            loop_refused(change),
            Refusal::BadTake {
                edge,
                why: fault.clone()
            },
            "{what}"
        );
    }
    // A result of `rollout`'s own leaves its copies sharing the items.
    let mut g = rollout_and_learn();
    g.edges.push(edge("rollout", None));
    g.check().unwrap();
    assert!(g.shares_items(0));
}

/// A `take` enters no part of a `with` pair, though both of its parts hold state: neither the
/// forward part nor the back part, whose edge to no part is the pair's state edge, nor a forward
/// part with an edge of that form of its own, which is a result there, as in version 3.
#[test]
fn a_take_into_a_part_of_a_pair_is_refused() {
    let taking = |to: &str| {
        let mut g = training();
        g.parts.push(part("rollout", Mark::Replicable));
        g.edges.push(edge("frames", Some("rollout")));
        g.edges.push(Edge {
            take: Some(4),
            ..edge("rollout", Some(to))
        });
        g
    };
    let in_pair = |name: &str| {
        Err(Refusal::BadTake {
            edge: 8,
            why: TakeFault::InPair { name: name.into() },
        })
    };
    assert_eq!(taking("f0").check(), in_pair("f0"));
    assert_eq!(taking("f0.back").check(), in_pair("f0.back"));
    let mut g = taking("f0");
    g.edges.push(state("f0"));
    assert_eq!(g.check(), in_pair("f0"));
    assert!(!g.is_state(9));
}

#[test]
fn a_version_of_is_refused_unless_it_is_as_the_edge_s_docs_say() {
    let cases: Vec<(Change, usize, VersionOfFault)> = vec![
        (
            Box::new(|g| g.edges[3].to = Some("rollout".into())),
            3,
            VersionOfFault::ToPart,
        ),
        (
            Box::new(|g| g.edges[3].dtype = Dtype::F32),
            3,
            VersionOfFault::Form,
        ),
        (Box::new(|g| g.edges[3].bytes = 1), 3, VersionOfFault::Form),
        // A release to any level, one that would lower nothing too.
        (
            Box::new(|g| g.edges[3].release = Some(Trust::Outside)),
            3,
            VersionOfFault::Released,
        ),
        (
            Box::new(|g| g.edges[3].release = Some(Trust::Owner)),
            3,
            VersionOfFault::Released,
        ),
        (
            Box::new(|g| g.edges[3].from = "rollout".into()),
            3,
            VersionOfFault::NoState {
                name: "rollout".into(),
            },
        ),
        (
            Box::new(|g| g.edges[3].from = "frames".into()),
            3,
            VersionOfFault::NoState {
                name: "frames".into(),
            },
        ),
        // With no `stale` on the `take` edge, which would be refused first for naming a part no
        // version is given of.
        (
            Box::new(|g| {
                g.edges[1].stale = None;
                g.edges[3] = version_of("learn", "nothing", 0);
            }),
            3,
            VersionOfFault::Unknown {
                name: "nothing".into(),
            },
        ),
        (
            Box::new(|g| g.edges[3] = version_of("learn", "rollout", 2)),
            3,
            VersionOfFault::Blob { blob: 2, count: 2 },
        ),
        (
            Box::new(|g| {
                g.edges[1].stale = None;
                g.edges[3] = version_of("learn", "learn", 0);
            }),
            3,
            VersionOfFault::NoTake {
                name: "learn".into(),
            },
        ),
        (
            Box::new(|g| g.edges.push(version_of("learn", "rollout", 1))),
            5,
            VersionOfFault::Twice,
        ),
    ];
    for (change, edge, fault) in cases {
        let what = format!("{fault:?}");
        assert_eq!(
            loop_refused(change),
            Refusal::BadVersionOf {
                edge,
                why: fault.clone()
            },
            "{what}"
        );
    }
    // Another blob of the same part is another version's.
    let mut g = rollout_and_learn();
    g.edges.push(version_of("learn", "rollout", 0));
    g.check().unwrap();
    // The learner's result, its state and the rollouts' results are released where they leave.
    for edge in [1, 2, 4] {
        let mut g = rollout_and_learn();
        g.edges[edge].release = Some(Trust::Outside);
        g.check().unwrap();
        assert_eq!(g.keeps().unwrap().edges[edge], Trust::Outside);
    }
}

/// The least staleness the check takes is taken, and one below it is not. That a graph with it is
/// one the loop can place, `mag-mortar`'s tests hold.
#[test]
fn the_least_stale_taken_is_the_floor() {
    let mut g = rollout_and_learn();
    g.edges[1].stale = Some(STALE_FLOOR);
    g.check().unwrap();
    g.edges[1].stale = Some(STALE_FLOOR - 1);
    assert_eq!(
        g.check().unwrap_err(),
        Refusal::BadTake {
            edge: 1,
            why: TakeFault::StaleFloor {
                stale: STALE_FLOOR - 1
            }
        }
    );
    // No staleness at all is taken: the edge then states no bound.
    g.edges[1].stale = None;
    g.check().unwrap();
}

#[test]
fn a_loop_s_refusals_say_what_is_wrong() {
    let bad = |why| Refusal::BadTake { edge: 1, why }.to_string();
    let name = || "p".to_string();
    assert_eq!(
        bad(TakeFault::NotShared { name: name() }),
        "edge 1: it has a `take` and leaves `p`, whose copies do not share the job's items: an \
         edge enters it from a part, or one with no `take` leaves it for one"
    );
    assert_eq!(
        bad(TakeFault::InPair { name: name() }),
        "edge 1: it has a `take` and enters `p`, a part of a `with` pair, which steps once an item"
    );
    let take = Refusal::BadTake {
        edge: 1,
        why: TakeFault::StaleFloor { stale: 0 },
    };
    assert_eq!(
        take.to_string(),
        format!(
            "edge 1: its `stale` is 0; it must be at least {STALE_FLOOR}, as below it a result's \
             wait in its learner's queue leaves no copy time to run its item"
        )
    );
    let version = Refusal::BadVersionOf {
        edge: 3,
        why: VersionOfFault::NoTake {
            name: "learn".into(),
        },
    };
    assert_eq!(
        version.to_string(),
        "edge 3: its `version_of` names `learn`, which has no edge with a `take` into the edge's \
         source"
    );
    let released = Refusal::BadVersionOf {
        edge: 3,
        why: VersionOfFault::Released,
    };
    assert_eq!(
        released.to_string(),
        "edge 3: it has a `version_of` and a `release`; a version goes to every member running a \
         copy, at the level of what made it, and what a learner releases is its result"
    );
}

/// An item's seed is SplitMix64's output of the item's number, begun at the job's seed: the
/// generator's published outputs from the seed 1234567.
#[test]
fn an_item_s_seed_is_splitmix64_s() {
    let seeds: Vec<u64> = (0..5).map(|i| item_seed(1234567, i)).collect();
    assert_eq!(
        seeds,
        [
            6457827717110365317,
            3203168211198807973,
            9817491932198370423,
            4593380528125082431,
            16408922859458223821,
        ]
    );
    // It wraps, and any item's is had alone.
    assert_eq!(item_seed(0, 0), 16294208416658607535);
    assert_eq!(item_seed(u64::MAX, 1 << 40), 7550352060150933567);
}
