//! The ledger's lines: written, read back, refused as the graph file is, and held to their kept
//! schema.

use std::path::Path;

use mag_by::{
    Arrangement, Backend, Candidate, Change, CopyCount, Cost, DeviceId, DeviceKind, Dtype, Entry,
    Event, FetchAhead, Figure, Graph, InputItems, Ledger, LedgerError, Measured, Member, Move,
    Moved, Offer, Place, Record, Removal, Share, Slowed, Stamp, Tolerance, Trial, Trust, Unit,
    Weighed, ledger_schema,
};
use serde_json::Value;

const EXAMPLE: &str = include_str!("../graphs/example.json");

fn device(member: &str, index: u32) -> DeviceId {
    DeviceId {
        member: member.into(),
        index,
    }
}

fn member(name: &str, trust: Trust) -> Member {
    Member {
        name: name.into(),
        trust,
        give_back_seconds: 5.0,
        units: None,
        fetch_bytes_per_second: None,
    }
}

fn offer(d: DeviceId) -> Offer {
    Offer {
        device: d,
        backend: Backend::Cuda,
        memory_bytes: 16 << 30,
        tolerances: vec![Tolerance::Bf16],
        dtypes: vec![Dtype::Bf16, Dtype::F32],
        costs: vec![Cost {
            unit: Unit {
                name: "u".into(),
                version: 1,
            },
            seconds_per_step: 0.01,
            band: 0.05,
            estimate: false,
        }],
    }
}

fn record(event: Event, candidates: Vec<Candidate>, chosen: Option<usize>) -> Record {
    Record {
        event,
        candidates,
        chosen,
        greedy: false,
        lowered: vec![],
        trials: vec![],
        kept_off: Default::default(),
        fetch_ahead: Vec::new(),
        lost: Vec::new(),
    }
}

/// A ledger with each kind of change, and records with every option both present and left out.
fn sample() -> Ledger {
    let graph = Graph::from_json(EXAMPLE).unwrap();
    let job = graph.job.name.clone();
    let placed = Arrangement {
        job: job.clone(),
        places: vec![
            Place::On(device("a", 0)),
            Place::Copies(vec![device("a", 0), device("b", 0)]),
            Place::Waiting,
        ],
        counts: Vec::new(),
    };
    Ledger {
        at: 0.0,
        written_by: Some("0.0.1".into()),
        follows: Some("the ledger before".into()),
        members: vec![member("a", Trust::Owner), member("b", Trust::Site)],
        offers: vec![offer(device("a", 0))],
        entries: vec![
            Entry {
                at: 0.0,
                change: Change::Submit {
                    service: false,
                    graph,
                    stamp: Stamp {
                        by: Some("someone".into()),
                        devices: Some(vec![device("a", 0), device("b", 0)]),
                        priority_ceiling: Some(1),
                    },
                    items: vec![InputItems {
                        input: "frames".into(),
                        dtype: Dtype::F32,
                        shape: vec![2],
                        items: vec![
                            format!("sha256:{}", "a".repeat(64)),
                            format!("sha256:{}", "b".repeat(64)),
                        ],
                    }],
                },
                record: record(
                    Event::Arrival { job: job.clone() },
                    vec![
                        Candidate {
                            arrangements: vec![placed.clone()],
                            moves: vec![Move::Fit],
                            removed: Some(Removal::Guard {
                                part: "decode".into(),
                                device: device("b", 0),
                                keep: Trust::Owner,
                                trust: Trust::Site,
                            }),
                            left_out: vec![],
                            score: None,
                            band: None,
                            moved: vec![],
                            shares: vec![],
                            rates: Vec::new(),
                        },
                        Candidate {
                            arrangements: vec![placed],
                            moves: vec![Move::Wait],
                            removed: None,
                            left_out: vec![
                                (
                                    "b0".into(),
                                    Removal::Memory {
                                        device: device("b", 0),
                                    },
                                ),
                                (
                                    "decode".into(),
                                    Removal::Stamp {
                                        job: job.clone(),
                                        device: device("c", 0),
                                    },
                                ),
                            ],
                            score: Some(1.0 / 3.0),
                            band: Some(0.05),
                            moved: vec![],
                            shares: vec![],
                            rates: Vec::new(),
                        },
                    ],
                    Some(1),
                ),
            },
            Entry {
                at: 1.5,
                change: Change::Join {
                    member: Some(member("b", Trust::Outside)),
                    offer: offer(device("b", 1)),
                },
                record: Record {
                    greedy: true,
                    lowered: vec!["b".into()],
                    trials: vec![],
                    kept_off: Default::default(),
                    ..record(
                        Event::Join {
                            device: device("b", 1),
                        },
                        vec![],
                        None,
                    )
                },
            },
            Entry {
                at: 2.0,
                change: Change::Join {
                    member: None,
                    offer: offer(device("a", 1)),
                },
                record: record(
                    Event::Join {
                        device: device("a", 1),
                    },
                    vec![],
                    None,
                ),
            },
            Entry {
                at: 3.0,
                change: Change::Leave {
                    device: device("a", 0),
                },
                record: record(
                    Event::Leave {
                        device: device("a", 0),
                    },
                    vec![],
                    None,
                ),
            },
            Entry {
                at: 4.25,
                change: Change::End { job: job.clone() },
                record: record(Event::End { job }, vec![], None),
            },
        ],
    }
}

/// The sample's lines with one line's JSON changed.
fn changed(line: usize, change: impl FnOnce(&mut Value)) -> String {
    let text = sample().to_lines();
    let mut lines: Vec<String> = text.lines().map(String::from).collect();
    let mut v: Value = serde_json::from_str(&lines[line - 1]).unwrap();
    change(&mut v);
    lines[line - 1] = v.to_string();
    lines.join("\n") + "\n"
}

#[test]
fn a_ledger_written_as_lines_reads_back_and_writes_back_byte_for_byte() {
    let ledger = sample();
    let text = ledger.to_lines();
    assert_eq!(text.lines().count(), 1 + ledger.entries.len());
    assert!(text.starts_with(
        r#"{"format":"mag-ledger","version":5,"at":0.0,"written_by":"0.0.1","follows":"the ledger before","members":"#
    ));
    assert!(text.contains(r#""stamp":{"by":"someone","devices":"#));
    assert!(
        text.contains(
            r#""items":[{"input":"frames","dtype":"f32","shape":[2],"items":["sha256:aaaa"#
        )
    );
    let read = Ledger::from_lines(&text).unwrap();
    assert_eq!(read.dropped, None);
    assert_eq!(read.ledger, ledger);
    assert_eq!(read.ledger.to_lines(), text);
    // Options left out are not written as null; a join without a report has no member.
    assert!(!text.contains("null"));
    assert!(text.lines().nth(3).unwrap().contains(r#""join":{"offer""#));
    // A ledger begun and not yet told anything is its header alone.
    let empty = Ledger {
        entries: vec![],
        ..ledger
    };
    assert_eq!(
        Ledger::from_lines(&empty.header_line()).unwrap().ledger,
        empty
    );
    // A header that knows neither its writer nor a ledger it follows leaves both out, and an
    // empty stamp is written as `{}`.
    let first = Ledger {
        written_by: None,
        follows: None,
        ..empty
    };
    let header = first.header_line();
    assert!(!header.contains("written_by") && !header.contains("follows"));
    assert_eq!(Ledger::from_lines(&header).unwrap().ledger, first);
    let mut unstamped = sample();
    unstamped.entries[0].change = Change::Submit {
        service: false,
        graph: Graph::from_json(EXAMPLE).unwrap(),
        stamp: Stamp::default(),
        items: vec![],
    };
    let line = Ledger::line(&unstamped.entries[0]);
    assert!(line.contains(r#""stamp":{}"#), "{line}");
    // A submission that handed in no data writes no `items`.
    assert!(!line.contains("items"), "{line}");
    let read = Ledger::from_lines(&unstamped.to_lines()).unwrap();
    assert_eq!((read.ledger, read.version), (unstamped.clone(), 5));
    // Its lines under a header of version 2 are read as they are: version 3 only adds to 2.
    let two = unstamped
        .to_lines()
        .replacen(r#""version":5"#, r#""version":2"#, 1);
    let read = Ledger::from_lines(&two).unwrap();
    assert_eq!((read.ledger, read.version), (unstamped, 2));
}

#[test]
fn the_end_of_a_lease_is_written_and_read_back() {
    let mut ledger = sample();
    ledger.entries.push(Entry {
        at: 3.0,
        change: Change::Ended {
            member: "b".into(),
            serial: "4f0a".into(),
        },
        record: Record {
            event: Event::LeaseEnded { member: "b".into() },
            candidates: vec![],
            chosen: None,
            greedy: false,
            lowered: vec![],
            trials: vec![],
            kept_off: Default::default(),
            fetch_ahead: Vec::new(),
            lost: Vec::new(),
        },
    });
    let text = ledger.to_lines();
    let last = text.lines().last().unwrap();
    assert!(
        last.contains(r#""change":{"ended":{"member":"b","serial":"4f0a"}}"#),
        "{last}"
    );
    assert!(
        last.contains(r#""event":{"lease_ended":{"member":"b"}}"#),
        "{last}"
    );
    assert_eq!(Ledger::from_lines(&text).unwrap().ledger, ledger);
    // Under a header of version 2: refused, at its line.
    let mut two = sample();
    if let Change::Submit { items, .. } = &mut two.entries[0].change {
        items.clear();
    }
    two.entries.push(ledger.entries.last().unwrap().clone());
    let lines = two
        .to_lines()
        .replacen(r#""version":5"#, r#""version":2"#, 1);
    let err = Ledger::from_lines(&lines).unwrap_err();
    assert!(
        matches!(err, LedgerError::Later { line, version: 3, .. } if line == 1 + two.entries.len()),
        "{err:?}"
    );
}

#[test]
fn a_device_given_up_for_a_need_is_written_and_read_back() {
    let mut ledger = sample();
    let weighed = vec![
        Weighed {
            device: device("b", 0),
            loss: 0.0,
        },
        Weighed {
            device: device("a", 0),
            loss: 0.75,
        },
    ];
    ledger.entries.push(Entry {
        at: 3.0,
        change: Change::GiveUp {
            device: device("b", 0),
            kind: DeviceKind {
                memory_bytes: Some(16 << 30),
                ..DeviceKind::default()
            },
            deadline_seconds: 10.0,
            coordinator: "a".into(),
        },
        record: record(
            Event::GivenUp {
                device: device("b", 0),
                weighed,
            },
            vec![],
            None,
        ),
    });
    let text = ledger.to_lines();
    let last = text.lines().last().unwrap();
    assert!(
        last.contains(
            r#""change":{"give_up":{"device":{"member":"b","index":0},"kind":{"memory_bytes":17179869184},"deadline_seconds":10.0,"coordinator":"a"}}"#
        ),
        "{last}"
    );
    assert!(
        last.contains(r#""event":{"given_up":{"device":{"member":"b","index":0},"weighed":[{"device":{"member":"b","index":0},"loss":0.0},{"device":{"member":"a","index":0},"loss":0.75}]}}"#),
        "{last}"
    );
    assert_eq!(Ledger::from_lines(&text).unwrap().ledger, ledger);
    let line: Value = serde_json::from_str(last).unwrap();
    assert!(validator().is_valid(&line), "{last}");
    // Under a header of version 2, the change is refused at its line, and so is its record under
    // a leave's change.
    let mut two = sample();
    if let Change::Submit { items, .. } = &mut two.entries[0].change {
        items.clear();
    }
    let given_up = ledger.entries.last().unwrap().clone();
    let mut as_leave = given_up.clone();
    as_leave.change = Change::Leave {
        device: device("b", 0),
    };
    for (entry, what) in [
        (given_up, "a device given up for a need (`give_up`)"),
        (as_leave, "a record of a device given up (`given_up`)"),
    ] {
        let mut two = two.clone();
        two.entries.push(entry);
        let lines = two
            .to_lines()
            .replacen(r#""version":5"#, r#""version":2"#, 1);
        let err = Ledger::from_lines(&lines).unwrap_err();
        let line = 1 + two.entries.len();
        assert!(
            matches!(err, LedgerError::Later { line: l, what: w, version: 3 } if l == line && w == what),
            "{err:?}"
        );
    }
}

#[test]
fn a_members_report_with_no_device_is_written_and_read_back() {
    let mut ledger = sample();
    let reported = member("c", Trust::Site);
    ledger.entries.push(Entry {
        at: 3.0,
        change: Change::Report {
            member: reported.clone(),
        },
        record: record(Event::Reported { member: "c".into() }, vec![], None),
    });
    let text = ledger.to_lines();
    let last = text.lines().last().unwrap();
    assert!(
        last.contains(r#""change":{"report":{"member":{"name":"c","trust":"site","#),
        "{last}"
    );
    assert!(
        last.contains(r#""event":{"reported":{"member":"c"}}"#),
        "{last}"
    );
    assert_eq!(Ledger::from_lines(&text).unwrap().ledger, ledger);
    let line: Value = serde_json::from_str(last).unwrap();
    assert!(validator().is_valid(&line), "{last}");
    // Under a header of version 2, refused at its line, the change and its record each.
    let mut two = sample();
    if let Change::Submit { items, .. } = &mut two.entries[0].change {
        items.clear();
    }
    let report = ledger.entries.last().unwrap().clone();
    let mut as_leave = report.clone();
    as_leave.change = Change::Leave {
        device: device("c", 0),
    };
    for (entry, what) in [
        (report, "a member's report (`report`)"),
        (as_leave, "a record of a member's report (`reported`)"),
    ] {
        let mut two = two.clone();
        two.entries.push(entry);
        let lines = two
            .to_lines()
            .replacen(r#""version":5"#, r#""version":2"#, 1);
        let err = Ledger::from_lines(&lines).unwrap_err();
        let line = 1 + two.entries.len();
        assert!(
            matches!(err, LedgerError::Later { line: l, what: w, version: 3 } if l == line && w == what),
            "{err:?}"
        );
    }
}

/// What a record says parts were kept off before listing, version 4's: written as `kept_off`,
/// a job with no reason left written with an empty list, and read back, and the schema takes it.
/// Under a header of version 3 a record that carries any, or an `alone` removal, is refused at its
/// line.
#[test]
fn parts_kept_off_before_listing_are_written_and_read_back_and_are_version_4s() {
    let alone = Removal::Alone {
        parts: vec!["p".into(), "q".into()],
        device: device("a", 0),
    };
    let mut ledger = sample();
    let mut kept = record(Event::Arrival { job: "j".into() }, vec![], None);
    kept.kept_off.insert("j".into(), vec![alone.clone()]);
    kept.kept_off.insert("k".into(), vec![]);
    ledger.entries.push(Entry {
        at: 13.0,
        change: Change::End { job: "x".into() },
        record: kept.clone(),
    });
    let text = ledger.to_lines();
    let last = text.lines().last().unwrap();
    assert!(
        last.contains(
            r#""kept_off":{"j":[{"alone":{"parts":["p","q"],"device":{"member":"a","index":0}}}],"k":[]}"#
        ),
        "{last}"
    );
    assert_eq!(Ledger::from_lines(&text).unwrap().ledger, ledger);
    let line: Value = serde_json::from_str(last).unwrap();
    assert!(validator().is_valid(&line), "{last}");
    // None written: the field is left out.
    assert!(!sample().to_lines().contains("kept_off"));

    let mut only_none = kept.clone();
    only_none.kept_off.remove("j");
    let mut removed = record(Event::Arrival { job: "j".into() }, vec![], None);
    let mut c = sample().entries[0].record.candidates[0].clone();
    c.removed = Some(alone);
    removed.candidates = vec![c];
    for (r, what) in [
        (kept, "parts kept off devices before listing (`kept_off`)"),
        (
            only_none,
            "parts kept off devices before listing (`kept_off`)",
        ),
        (removed, "a group too large for a device alone (`alone`)"),
    ] {
        let mut three = sample();
        three.entries.push(Entry {
            at: 13.0,
            change: Change::End { job: "x".into() },
            record: r,
        });
        let lines = three
            .to_lines()
            .replacen(r#""version":5"#, r#""version":3"#, 1);
        let err = Ledger::from_lines(&lines).unwrap_err();
        let line = 1 + three.entries.len();
        assert!(
            matches!(err, LedgerError::Later { line: l, what: w, version: 4 } if l == line && w == what),
            "{err:?}"
        );
    }
}

/// A stop, version 4's too (loop 13): written as its name, read back, and the schema takes it.
/// Under a header of version 3 a record with a candidate that stops a job is refused at its line.
#[test]
fn a_stop_is_written_as_its_name_and_is_version_4s() {
    let mut ledger = sample();
    let mut stopped = record(Event::Arrival { job: "j".into() }, vec![], None);
    let mut c = sample().entries[0].record.candidates[0].clone();
    c.moves.push(Move::Stop);
    stopped.candidates = vec![c];
    ledger.entries.push(Entry {
        at: 13.0,
        change: Change::End { job: "x".into() },
        record: stopped,
    });
    let text = ledger.to_lines();
    let last = text.lines().last().unwrap();
    assert!(last.contains(r#""stop"]"#), "{last}");
    assert_eq!(Ledger::from_lines(&text).unwrap().ledger, ledger);
    let line: Value = serde_json::from_str(last).unwrap();
    assert!(validator().is_valid(&line), "{last}");

    let lines = text.replacen(r#""version":5"#, r#""version":3"#, 1);
    let err = Ledger::from_lines(&lines).unwrap_err();
    let line = ledger.entries.len() + 1;
    assert!(
        matches!(
            err,
            LedgerError::Later {
                line: l,
                what: "a candidate that stops a running job (`stop`)",
                version: 4
            } if l == line
        ),
        "{err:?}"
    );
}

/// A squeeze, version 4's: written with the copies it takes, each its part and device, read back,
/// and the schema takes it. Under a header of version 3 a record with a candidate that squeezes
/// is refused at its line.
#[test]
fn a_squeeze_is_written_with_the_copies_it_takes_and_is_version_4s() {
    let mut ledger = sample();
    let mut squeezed = record(Event::Arrival { job: "j".into() }, vec![], None);
    let mut c = sample().entries[0].record.candidates[0].clone();
    c.moves.push(Move::Squeeze {
        taken: vec![("r".into(), device("a", 1)), ("s".into(), device("a", 1))],
    });
    squeezed.candidates = vec![c];
    ledger.entries.push(Entry {
        at: 13.0,
        change: Change::End { job: "x".into() },
        record: squeezed,
    });
    let text = ledger.to_lines();
    let last = text.lines().last().unwrap();
    assert!(
        last.contains(
            r#"{"squeeze":{"taken":[["r",{"member":"a","index":1}],["s",{"member":"a","index":1}]]}}"#
        ),
        "{last}"
    );
    assert_eq!(Ledger::from_lines(&text).unwrap().ledger, ledger);
    let line: Value = serde_json::from_str(last).unwrap();
    assert!(validator().is_valid(&line), "{last}");
    // A field it does not know is refused.
    let unknown = last.replacen(r#""taken":"#, r#""more":1,"taken":"#, 1);
    let line: Value = serde_json::from_str(&unknown).unwrap();
    assert!(!validator().is_valid(&line), "{unknown}");
    let lines = text.replacen(last, &unknown, 1);
    assert!(Ledger::from_lines(&lines).is_err());

    let lines = text.replacen(r#""version":5"#, r#""version":3"#, 1);
    let err = Ledger::from_lines(&lines).unwrap_err();
    let line = ledger.entries.len() + 1;
    assert!(
        matches!(
            err,
            LedgerError::Later {
                line: l,
                what: "a candidate that takes copies off a running job (`squeeze`)",
                version: 4
            } if l == line
        ),
        "{err:?}"
    );
}

/// A candidate's figures where jobs share a device, version 4's: written with each job, device,
/// figure, seconds and band, read back, and the schema takes them. Under a header of version 3 a
/// record with a candidate that has any is refused at its line.
#[test]
fn a_candidate_s_shares_are_written_with_their_figures_and_are_version_4s() {
    let mut ledger = sample();
    let mut shared = record(Event::Arrival { job: "j".into() }, vec![], None);
    let mut c = sample().entries[0].record.candidates[0].clone();
    c.shares = vec![
        Share {
            job: "j".into(),
            device: device("a", 0),
            figure: Figure::Measured,
            seconds: 0.0116,
            band: 0.34,
        },
        Share {
            job: "k".into(),
            device: device("a", 0),
            figure: Figure::Summed,
            seconds: 0.02,
            band: 0.05,
        },
    ];
    shared.candidates = vec![c];
    ledger.entries.push(Entry {
        at: 13.0,
        change: Change::End { job: "x".into() },
        record: shared,
    });
    let text = ledger.to_lines();
    let last = text.lines().last().unwrap();
    assert!(
        last.contains(
            r#""shares":[{"job":"j","device":{"member":"a","index":0},"figure":"measured","seconds":0.0116,"band":0.34},"#
        ) && last.contains(r#""figure":"summed""#),
        "{last}"
    );
    assert_eq!(Ledger::from_lines(&text).unwrap().ledger, ledger);
    let line: Value = serde_json::from_str(last).unwrap();
    assert!(validator().is_valid(&line), "{last}");
    // A figure it does not know is refused.
    let unknown = last.replacen(r#""summed""#, r#""guessed""#, 1);
    let line: Value = serde_json::from_str(&unknown).unwrap();
    assert!(!validator().is_valid(&line), "{unknown}");
    let lines = text.replacen(last, &unknown, 1);
    assert!(Ledger::from_lines(&lines).is_err());

    let lines = text.replacen(r#""version":5"#, r#""version":3"#, 1);
    let err = Ledger::from_lines(&lines).unwrap_err();
    let line = ledger.entries.len() + 1;
    assert!(
        matches!(
            err,
            LedgerError::Later {
                line: l,
                what: "a candidate's figures where jobs share a device (`shares`)",
                version: 4
            } if l == line
        ),
        "{err:?}"
    );
}

/// The end of a share's trial, version 4's: each job it slowed written with its rates alone and
/// beside it, `rate_shared` left out where the trial was not judged; read back, and the schema
/// takes it. Under a header of version 3 such an end is refused at its line.
#[test]
fn a_share_s_trial_is_written_with_the_jobs_it_slowed_and_is_version_4s() {
    let mut ledger = sample();
    let mut ended = record(Event::Arrival { job: "j".into() }, vec![], None);
    ended.trials = vec![Trial {
        job: "two".into(),
        rate_predicted: 50.0,
        rate_predicted_band: 0.05,
        rate_measured: 20.0,
        rate_before: 0.0,
        costs: vec![],
        back: None,
        went_back: true,
        slowed: vec![
            Slowed {
                job: "one".into(),
                rate_alone: 100.0,
                rate_shared: Some(20.0),
            },
            Slowed {
                job: "three".into(),
                rate_alone: 10.0,
                rate_shared: None,
            },
        ],
    }];
    ledger.entries.push(Entry {
        at: 13.0,
        change: Change::End { job: "x".into() },
        record: ended,
    });
    let text = ledger.to_lines();
    let last = text.lines().last().unwrap();
    assert!(
        last.contains(
            r#""went_back":true,"slowed":[{"job":"one","rate_alone":100.0,"rate_shared":20.0},{"job":"three","rate_alone":10.0}]"#
        ),
        "{last}"
    );
    assert_eq!(Ledger::from_lines(&text).unwrap().ledger, ledger);
    let line: Value = serde_json::from_str(last).unwrap();
    assert!(validator().is_valid(&line), "{last}");
    // A `null` for a rate not judged is refused, as every `null` is.
    let null = last.replacen(
        r#""rate_alone":10.0}"#,
        r#""rate_alone":10.0,"rate_shared":null}"#,
        1,
    );
    let lines = text.replacen(last, &null, 1);
    assert!(Ledger::from_lines(&lines).is_err());

    let lines = text.replacen(r#""version":5"#, r#""version":3"#, 1);
    let err = Ledger::from_lines(&lines).unwrap_err();
    let line = ledger.entries.len() + 1;
    assert!(
        matches!(
            err,
            LedgerError::Later {
                line: l,
                what: "the end of a share's trial (`slowed`)",
                version: 4
            } if l == line
        ),
        "{err:?}"
    );
}

/// The coordinator's timer, version 4's one word: a tick and its record are written as `"tick"`
/// and read back, and the schema takes them. Under a header of version 3 each is refused at its
/// line; a ledger of version 3 with none reads as it did.
/// A service, items asked of it and the record of the asking are version 4's, each written as
/// such; a submission that is not a service says nothing of it, as before.
#[test]
fn a_service_and_its_asks_are_written_so_and_are_version_4s() {
    let mut service = sample();
    if let Change::Submit { service, .. } = &mut service.entries[0].change {
        *service = true;
    }
    let items = vec![InputItems {
        input: "frames".into(),
        dtype: Dtype::F32,
        shape: vec![2],
        items: vec!["sha256:0c".into()],
    }];
    let ask = |interactive| Entry {
        at: 13.0,
        change: Change::Ask {
            job: "label".into(),
            key: "k".into(),
            items: items.clone(),
            interactive,
        },
        record: record(
            Event::Asked {
                job: "label".into(),
                key: "k".into(),
                first: 2,
                count: 1,
            },
            vec![],
            None,
        ),
    };
    let mut asking = service.clone();
    asking.entries.push(ask(false));
    asking.entries.push(Entry {
        at: 14.0,
        ..ask(true)
    });
    let text = asking.to_lines();
    let lines: Vec<&str> = text.lines().collect();
    assert!(lines[1].contains(r#""service":true"#), "{}", lines[1]);
    assert!(
        sample()
            .to_lines()
            .lines()
            .nth(1)
            .is_some_and(|l| !l.contains("service"))
    );
    let last = lines[lines.len() - 2];
    assert!(
        last.contains(r#""change":{"ask":{"job":"label","key":"k","items":"#)
            && !last.contains("interactive"),
        "{last}"
    );
    assert!(lines[lines.len() - 1].contains(r#""interactive":true"#));
    assert_eq!(Ledger::from_lines(&text).unwrap().ledger, asking);
    for line in &lines[1..] {
        let value: Value = serde_json::from_str(line).unwrap();
        assert!(validator().is_valid(&value), "{line}");
    }
    // Under version 3: the service at its line, an ask at its, its record without the ask.
    let three = |ledger: &Ledger| {
        Ledger::from_lines(
            &ledger
                .to_lines()
                .replacen(r#""version":5"#, r#""version":3"#, 1),
        )
    };
    let err = three(&service).unwrap_err();
    assert!(
        matches!(
            err,
            LedgerError::Later {
                line: 2,
                what: "a service (`service`)",
                version: 4
            }
        ),
        "{err:?}"
    );
    let mut asked = sample();
    asked.entries.push(ask(false));
    let line = 1 + asked.entries.len();
    let err = three(&asked).unwrap_err();
    assert!(
        matches!(
            err,
            LedgerError::Later { line: l, what: "items asked of a service (`ask`)", version: 4 }
                if l == line
        ),
        "{err:?}"
    );
    // The record alone, under another change.
    let mut recorded = sample();
    recorded.entries.push(ask(false));
    recorded.entries.last_mut().unwrap().change = Change::Leave {
        device: device("b", 0),
    };
    let err = three(&recorded).unwrap_err();
    assert!(
        matches!(
            err,
            LedgerError::Later {
                what: "a record of items asked of a service (`asked`)",
                version: 4,
                ..
            }
        ),
        "{err:?}"
    );
}

/// A step not settled says so, and is version 4's; a settled one says nothing, as every step
/// before version 4, and reads back settled under any header.
#[test]
fn a_step_not_settled_is_written_so_and_is_version_4s() {
    let step = |settled: bool| Entry {
        at: 13.0,
        change: Change::Step {
            job: "label".into(),
            part: "b0".into(),
            item: 2,
            device: device("b", 0),
            arrangement: 0,
            seconds: 0.25,
            settled,
            copy: 0,
            sent: 0,
            version: 0,
            seed: None,
            took: vec![],
        },
        record: record(
            Event::Step {
                job: "label".into(),
                part: "b0".into(),
                item: 2,
            },
            vec![],
            None,
        ),
    };
    for settled in [false, true] {
        let mut ledger = sample();
        ledger.entries.push(step(settled));
        let text = ledger.to_lines();
        let last = text.lines().last().unwrap();
        assert_eq!(last.contains(r#""settled":false"#), !settled, "{last}");
        assert!(!last.contains(r#""settled":true"#), "{last}");
        assert_eq!(Ledger::from_lines(&text).unwrap().ledger, ledger);
        let line: Value = serde_json::from_str(last).unwrap();
        assert!(validator().is_valid(&line), "{last}");
        let three = text.replacen(r#""version":5"#, r#""version":3"#, 1);
        let read = Ledger::from_lines(&three);
        if settled {
            assert_eq!(read.unwrap().ledger, ledger);
        } else {
            let err = read.unwrap_err();
            let line = 1 + ledger.entries.len();
            assert!(
                matches!(err, LedgerError::Later { line: l, what: "a step not settled (`settled`)", version: 4 } if l == line),
                "{err:?}"
            );
        }
    }
}

#[test]
fn a_run_on_the_timer_is_written_and_read_back_and_is_version_4s() {
    let mut ledger = sample();
    ledger.entries.push(Entry {
        at: 13.0,
        change: Change::Tick,
        record: record(Event::Tick, vec![], None),
    });
    let text = ledger.to_lines();
    let last = text.lines().last().unwrap();
    assert!(
        last.starts_with(r#"{"at":13.0,"change":"tick","record":{"event":"tick","#),
        "{last}"
    );
    assert_eq!(Ledger::from_lines(&text).unwrap().ledger, ledger);
    let line: Value = serde_json::from_str(last).unwrap();
    assert!(validator().is_valid(&line), "{last}");
    let tick = ledger.entries.last().unwrap().clone();
    let mut as_leave = tick.clone();
    as_leave.change = Change::Leave {
        device: device("b", 0),
    };
    for (entry, what) in [
        (
            tick,
            "a run of the loop on the coordinator's timer (`tick`)",
        ),
        (
            as_leave,
            "a record of a run on the coordinator's timer (`tick`)",
        ),
    ] {
        let mut three = sample();
        three.entries.push(entry);
        let lines = three
            .to_lines()
            .replacen(r#""version":5"#, r#""version":3"#, 1);
        let err = Ledger::from_lines(&lines).unwrap_err();
        let line = 1 + three.entries.len();
        assert!(
            matches!(err, LedgerError::Later { line: l, what: w, version: 4 } if l == line && w == what),
            "{err:?}"
        );
    }
    let three = sample()
        .to_lines()
        .replacen(r#""version":5"#, r#""version":3"#, 1);
    let read = Ledger::from_lines(&three).unwrap();
    assert_eq!((read.ledger, read.version), (sample(), 3));
}

/// A fetch ahead of a move, asked in a record and said done by a member, is version 4's: each is
/// written and read back, the schema takes it, and under a header of version 3 each is refused
/// at its line.
#[test]
fn a_fetch_ahead_and_its_end_are_written_and_read_back_and_are_version_4s() {
    let mut ledger = sample();
    let mut asked = record(
        Event::Join {
            device: device("b", 0),
        },
        vec![],
        None,
    );
    asked.fetch_ahead = vec![FetchAhead {
        job: "j".into(),
        device: device("b", 0),
        blobs: vec!["sha256:w".into()],
    }];
    ledger.entries.push(Entry {
        at: 13.0,
        change: Change::Leave {
            device: device("c", 0),
        },
        record: asked,
    });
    ledger.entries.push(Entry {
        at: 14.0,
        change: Change::Fetched {
            device: device("b", 0),
            blobs: vec!["sha256:w".into()],
        },
        record: record(
            Event::Fetched {
                device: device("b", 0),
            },
            vec![],
            None,
        ),
    });
    let text = ledger.to_lines();
    let lines: Vec<&str> = text.lines().collect();
    let (asked, fetched) = (lines[lines.len() - 2], lines[lines.len() - 1]);
    assert!(
        asked.contains(
            r#""fetch_ahead":[{"job":"j","device":{"member":"b","index":0},"blobs":["sha256:w"]}]"#
        ),
        "{asked}"
    );
    assert!(
        fetched.starts_with(
            r#"{"at":14.0,"change":{"fetched":{"device":{"member":"b","index":0},"blobs":["sha256:w"]}},"record":{"event":{"fetched":{"device":{"member":"b","index":0}}}"#
        ),
        "{fetched}"
    );
    assert_eq!(Ledger::from_lines(&text).unwrap().ledger, ledger);
    for line in [asked, fetched] {
        let value: Value = serde_json::from_str(line).unwrap();
        assert!(validator().is_valid(&value), "{line}");
    }
    let n = ledger.entries.len();
    let fetched = ledger.entries[n - 1].clone();
    let mut as_leave = fetched.clone();
    as_leave.change = Change::Leave {
        device: device("b", 0),
    };
    for (entry, what) in [
        (
            ledger.entries[n - 2].clone(),
            "a fetch ahead of a move (`fetch_ahead`)",
        ),
        (fetched, "blobs fetched ahead of a move (`fetched`)"),
        (
            as_leave,
            "a record of blobs fetched ahead of a move (`fetched`)",
        ),
    ] {
        let mut three = sample();
        three.entries.push(entry);
        let lines = three
            .to_lines()
            .replacen(r#""version":5"#, r#""version":3"#, 1);
        let err = Ledger::from_lines(&lines).unwrap_err();
        let line = 1 + three.entries.len();
        assert!(
            matches!(err, LedgerError::Later { line: l, what: w, version: 4 } if l == line && w == what),
            "{err:?}"
        );
    }
}

/// A step of a copy after the first on its device names its copy, and is version 4's; the first
/// copy's says nothing, as every step before version 4, and reads back as the first under any
/// header.
#[test]
fn a_step_of_a_copy_after_the_first_names_it_and_is_version_4s() {
    let step = |copy: u32| Entry {
        at: 13.0,
        change: Change::Step {
            job: "label".into(),
            part: "b0".into(),
            item: 2,
            device: device("b", 0),
            arrangement: 0,
            seconds: 0.25,
            settled: true,
            copy,
            sent: 0,
            version: 0,
            seed: None,
            took: vec![],
        },
        record: record(
            Event::Step {
                job: "label".into(),
                part: "b0".into(),
                item: 2,
            },
            vec![],
            None,
        ),
    };
    for copy in [0, 1, 3] {
        let mut ledger = sample();
        ledger.entries.push(step(copy));
        let text = ledger.to_lines();
        let last = text.lines().last().unwrap();
        assert_eq!(
            last.contains(&format!(r#""copy":{copy}"#)),
            copy > 0,
            "{last}"
        );
        assert!(!last.contains(r#""copy":0"#), "{last}");
        assert_eq!(Ledger::from_lines(&text).unwrap().ledger, ledger);
        let line: Value = serde_json::from_str(last).unwrap();
        assert!(validator().is_valid(&line), "{last}");
        let three = text.replacen(r#""version":5"#, r#""version":3"#, 1);
        let read = Ledger::from_lines(&three);
        if copy == 0 {
            assert_eq!(read.unwrap().ledger, ledger);
        } else {
            let err = read.unwrap_err();
            let line = 1 + ledger.entries.len();
            let what = "a step of a copy after the first on its device (`copy`)";
            match err {
                LedgerError::Later {
                    line: l,
                    what: w,
                    version: 4,
                } => assert!(l == line && w == what, "{l} {w}"),
                e => panic!("{e:?}"),
            }
        }
    }
}

/// A part's copies counted on a device are version 4's: written only where a device holds more
/// than one, read back, taken by the schema, and refused under a header of version 3.
#[test]
fn copies_counted_on_a_device_are_written_only_above_one_and_are_version_4s() {
    let mut ledger = sample();
    let mut two = Arrangement::new(
        "j",
        vec![Place::Copies(vec![device("a", 0), device("b", 0)])],
    );
    let one = two.clone();
    two.counts = vec![CopyCount {
        part: 0,
        device: device("b", 0),
        copies: 2,
    }];
    assert_eq!(
        (
            two.copies(0, &device("b", 0)),
            two.copies(0, &device("a", 0))
        ),
        (2, 1)
    );
    assert_eq!(
        (
            two.copies(0, &device("c", 0)),
            two.copies(1, &device("b", 0))
        ),
        (0, 0)
    );
    let candidate = |a: Arrangement| Candidate {
        arrangements: vec![a],
        moves: vec![Move::Spread],
        removed: None,
        left_out: vec![],
        score: Some(1.0),
        band: Some(0.0),
        moved: vec![],
        shares: vec![],
        rates: Vec::new(),
    };
    let event = || Event::Join {
        device: device("b", 0),
    };
    let leave = || Change::Leave {
        device: device("c", 0),
    };
    for a in [one, two] {
        ledger.entries.push(Entry {
            at: 13.0,
            change: leave(),
            record: record(event(), vec![candidate(a)], Some(0)),
        });
    }
    let text = ledger.to_lines();
    let lines: Vec<&str> = text.lines().collect();
    let (one, two) = (lines[lines.len() - 2], lines[lines.len() - 1]);
    assert!(!one.contains("counts"), "{one}");
    assert!(
        two.contains(r#""counts":[{"part":0,"device":{"member":"b","index":0},"copies":2}]"#),
        "{two}"
    );
    assert_eq!(Ledger::from_lines(&text).unwrap().ledger, ledger);
    let value: Value = serde_json::from_str(two).unwrap();
    assert!(validator().is_valid(&value), "{two}");
    for (entry, refused) in [
        (ledger.entries.len() - 2, false),
        (ledger.entries.len() - 1, true),
    ] {
        let mut three = sample();
        three.entries.push(ledger.entries[entry].clone());
        let lines = three
            .to_lines()
            .replacen(r#""version":5"#, r#""version":3"#, 1);
        let read = Ledger::from_lines(&lines);
        let line = 1 + three.entries.len();
        let what = "more than one copy of a part on a device (`counts`)";
        match read {
            Err(LedgerError::Later {
                line: l,
                what: w,
                version: 4,
            }) => {
                assert!(refused && l == line && w == what)
            }
            Err(e) => panic!("{e:?}"),
            Ok(_) => assert!(!refused),
        }
    }
}

#[test]
fn what_version_3_adds_is_refused_under_an_earlier_header() {
    let two = sample()
        .to_lines()
        .replacen(r#""version":5"#, r#""version":2"#, 1);
    let err = Ledger::from_lines(&two).unwrap_err();
    assert!(
        matches!(
            err,
            LedgerError::Later {
                line: 2,
                version: 3,
                ..
            }
        ),
        "{err:?}"
    );
    assert_eq!(
        err.to_string(),
        "line 2: a submission's `items` is version 3's, and the header says an earlier version"
    );
}

#[test]
fn the_header_s_format_and_version_are_checked_first() {
    let other = changed(1, |v| v["format"] = "mag-graph".into());
    assert!(matches!(
        Ledger::from_lines(&other),
        Err(LedgerError::Format { found: Some(f) }) if f == "\"mag-graph\""
    ));
    let newer = changed(1, |v| {
        v["version"] = 6.into();
        v["checkpoints"] = Value::Array(vec![]);
    });
    let err = Ledger::from_lines(&newer).unwrap_err();
    assert!(matches!(&err, LedgerError::Version { found: Some(f) } if f == "6"));
    assert_eq!(
        err.to_string(),
        "the version is 6; this reader reads versions 1 to 5"
    );
    assert!(matches!(
        Ledger::from_lines(""),
        Err(LedgerError::Format { found: None })
    ));
    assert!(matches!(
        Ledger::from_lines("[]\n"),
        Err(LedgerError::Format { found: None })
    ));
}

#[test]
fn unknown_fields_repeated_keys_and_null_are_refused_with_their_line() {
    let unknown = [
        changed(1, |v| v["owner"] = "x".into()),
        changed(2, |v| v["note"] = "x".into()),
        changed(2, |v| v["record"]["candidates"][0]["why"] = "x".into()),
        changed(3, |v| v["change"]["join"]["owner"] = "x".into()),
    ];
    for (text, line) in unknown.iter().zip([1, 2, 2, 3]) {
        let err = Ledger::from_lines(text).unwrap_err();
        assert!(
            matches!(err, LedgerError::Json { line: l, .. } if l == line),
            "{err}"
        );
    }

    let nulls = [
        (changed(2, |v| v["record"]["chosen"] = Value::Null), 2),
        (
            changed(2, |v| v["record"]["candidates"][1]["score"] = Value::Null),
            2,
        ),
        (
            changed(3, |v| v["change"]["join"]["member"] = Value::Null),
            3,
        ),
        (
            changed(4, |v| v["change"]["join"]["member"] = Value::Null),
            4,
        ),
        (changed(1, |v| v["follows"] = Value::Null), 1),
        (
            changed(2, |v| v["change"]["submit"]["stamp"]["by"] = Value::Null),
            2,
        ),
    ];
    for (text, line) in nulls {
        let err = Ledger::from_lines(&text).unwrap_err();
        assert!(
            matches!(err, LedgerError::Json { line: l, .. } if l == line),
            "{err}"
        );
    }

    let text = sample().to_lines();
    let repeated = text.replacen(
        r#""trust":"owner","#,
        r#""trust":"owner","trust":"outside","#,
        1,
    );
    assert!(matches!(
        Ledger::from_lines(&repeated),
        Err(LedgerError::RepeatedKey { line: 1, at }) if at == "members[0].trust"
    ));
    let repeated = text.replacen(r#""chosen":1,"#, r#""chosen":1,"chosen":0,"#, 1);
    assert!(matches!(
        Ledger::from_lines(&repeated),
        Err(LedgerError::RepeatedKey { line: 2, at }) if at == "record.chosen"
    ));
}

#[test]
fn a_line_that_is_not_json_is_refused_and_one_that_ends_early_is_torn() {
    let text = sample().to_lines();
    let lines: Vec<&str> = text.split_inclusive('\n').collect();
    let garbage = format!(
        "{}x{}\n{}",
        lines[..2].concat(),
        lines[2],
        lines[3..].concat()
    );
    assert!(matches!(
        Ledger::from_lines(&garbage),
        Err(LedgerError::Json { line: 3, .. })
    ));
    // An empty line between two others ends before it begins.
    let empty = format!("{}\n{}", lines[..2].concat(), lines[2..].concat());
    assert!(matches!(
        Ledger::from_lines(&empty),
        Err(LedgerError::Torn { line: 3 })
    ));
}

#[test]
fn each_step_each_result_counted_and_a_job_done_are_written_and_read_back() {
    let mut ledger = sample();
    let quiet = |event: Event| Record {
        event,
        candidates: vec![],
        chosen: None,
        greedy: false,
        lowered: vec![],
        trials: vec![],
        kept_off: Default::default(),
        fetch_ahead: Vec::new(),
        lost: Vec::new(),
    };
    let added = [
        (
            Change::Step {
                job: "label".into(),
                part: "b0".into(),
                item: 2,
                device: DeviceId {
                    member: "laptop".into(),
                    index: 0,
                },
                arrangement: 0,
                seconds: 0.25,
                settled: true,
                copy: 0,
                sent: 0,
                version: 0,
                seed: None,
                took: vec![],
            },
            quiet(Event::Step {
                job: "label".into(),
                part: "b0".into(),
                item: 2,
            }),
            r#""change":{"step":{"job":"label","part":"b0","item":2,"device":{"member":"laptop","index":0},"arrangement":0,"seconds":0.25}}"#,
        ),
        (
            Change::Result {
                job: "label".into(),
                part: "head".into(),
                item: 2,
                member: "server".into(),
                hash: "sha256:00".into(),
                dtype: mag_by::Dtype::F32,
                shape: vec![10],
            },
            quiet(Event::Result {
                job: "label".into(),
                part: "head".into(),
                item: 2,
            }),
            r#""change":{"result":{"job":"label","part":"head","item":2,"member":"server","hash":"sha256:00","dtype":"f32","shape":[10]}}"#,
        ),
        (
            Change::Done {
                job: "label".into(),
            },
            quiet(Event::Done {
                job: "label".into(),
            }),
            r#""change":{"done":{"job":"label"}}"#,
        ),
        (
            Change::Failed {
                job: "count".into(),
                failure: mag_by::Failure {
                    part: "sum".into(),
                    item: Some(2),
                    member: "server".into(),
                    reason: "the unit refused the step".into(),
                },
            },
            quiet(Event::Failed {
                job: "count".into(),
            }),
            r#""change":{"failed":{"job":"count","failure":{"part":"sum","item":2,"member":"server","reason":"the unit refused the step"}}}"#,
        ),
        (
            Change::Dropped {
                member: "lab".into(),
                trust: Trust::Site,
                blobs: vec![format!("sha256:{}", "a".repeat(64))],
            },
            quiet(Event::Dropped {
                member: "lab".into(),
            }),
            r#""change":{"dropped":{"member":"lab","trust":"site","blobs":["sha256:aaaa"#,
        ),
    ];
    for (i, (change, record, written)) in added.into_iter().enumerate() {
        ledger.entries.push(Entry {
            at: 4.0 + i as f64,
            change,
            record,
        });
        let text = ledger.to_lines();
        let last = text.lines().last().unwrap();
        assert!(last.contains(written), "{last}");
        assert_eq!(Ledger::from_lines(&text).unwrap().ledger, ledger);
        // Each is version 3's: refused under a header of version 2, at its line.
        let mut two = sample();
        if let Change::Submit { items, .. } = &mut two.entries[0].change {
            items.clear();
        }
        two.entries.push(ledger.entries.last().unwrap().clone());
        let lines = two
            .to_lines()
            .replacen(r#""version":5"#, r#""version":2"#, 1);
        let err = Ledger::from_lines(&lines).unwrap_err();
        assert!(
            matches!(err, LedgerError::Later { line, version: 3, .. } if line == 1 + two.entries.len()),
            "{err:?}"
        );
    }
}

#[test]
fn the_units_a_member_carries_a_removal_for_a_unit_a_job_moved_and_a_trial_are_version_3s() {
    let offer = sample().offers[0].clone();
    let carrying = Member {
        units: Some(vec![Unit {
            name: "split".into(),
            version: 1,
        }]),
        ..member(&offer.device.member, Trust::Owner)
    };
    let quiet = |event: Event| Record {
        event,
        candidates: vec![],
        chosen: None,
        greedy: false,
        lowered: vec![],
        trials: vec![],
        kept_off: Default::default(),
        fetch_ahead: Vec::new(),
        lost: Vec::new(),
    };
    // A join whose member says its units: only they are version 3's here.
    let join = Entry {
        at: 4.0,
        change: Change::Join {
            member: Some(carrying),
            offer: offer.clone(),
        },
        record: quiet(Event::Join {
            device: offer.device.clone(),
        }),
    };
    // An end whose record removed a candidate for a unit: only that is.
    let mut end = Entry {
        at: 4.0,
        change: Change::End {
            job: "label".into(),
        },
        record: quiet(Event::End {
            job: "label".into(),
        }),
    };
    end.record.candidates = vec![Candidate {
        arrangements: vec![],
        moves: vec![],
        removed: Some(Removal::Unit {
            part: "b0".into(),
            device: offer.device.clone(),
        }),
        left_out: vec![],
        score: None,
        band: None,
        moved: vec![],
        shares: vec![],
        rates: Vec::new(),
    }];
    // A join whose record moves a running job (J6): only that is.
    let mut moving = Entry {
        at: 5.0,
        change: Change::Join {
            member: None,
            offer: offer.clone(),
        },
        record: quiet(Event::Join {
            device: offer.device.clone(),
        }),
    };
    moving.record.candidates = vec![Candidate {
        arrangements: vec![Arrangement {
            job: "label".into(),
            places: vec![Place::On(offer.device.clone())],
            counts: Vec::new(),
        }],
        moves: vec![Move::Migrate],
        removed: None,
        left_out: vec![],
        score: Some(0.5),
        band: Some(0.05),
        moved: vec![Moved {
            job: "label".into(),
            items_left: 100,
            rate_now: 10.0,
            rate: 100.0,
            fetch_seconds: 1.0,
            fetch_rates: vec![],
            rerun_seconds: 0.1,
            in_flight_seconds: 0.05,
            crossing_begins_seconds: 0.0,
            crossing_stops_seconds: 0.0094,
            stop_seconds: 1.15,
            stop_band_seconds: 1.0,
            gain_seconds: 9.0,
            gain_band_seconds: 0.5,
            trial_seconds: Some(5.0),
        }],
        shares: vec![],
        rates: Vec::new(),
    }];
    // A join whose candidate is removed for a trial too dear, moving nothing: only that is.
    let mut dear = moving.clone();
    dear.record.candidates[0].moves = vec![];
    dear.record.candidates[0].moved = vec![];
    dear.record.candidates[0].score = None;
    dear.record.candidates[0].band = None;
    dear.record.candidates[0].removed = Some(Removal::Trial {
        job: "label".into(),
    });
    // A join that ends a move's trial, its own candidates moving nothing.
    let mut tried = moving.clone();
    tried.record.candidates = vec![];
    let back = moving.record.candidates[0].moved[0].clone();
    tried.record.trials = vec![Trial {
        job: "label".into(),
        rate_predicted: 100.0,
        rate_predicted_band: 1.0,
        rate_measured: 8.0,
        rate_before: 10.0,
        costs: vec![Measured {
            unit: Unit {
                name: "label".into(),
                version: 1,
            },
            device: offer.device.clone(),
            predicted_seconds: 0.01,
            predicted_band: 1.0,
            mean_seconds: 0.125,
            count: 8,
        }],
        back: Some(Moved {
            trial_seconds: None,
            ..back
        }),
        went_back: true,
        slowed: vec![],
    }];
    for (entry, written) in [
        (join, r#""units":[{"name":"split","version":1}]"#),
        (end, r#""removed":{"unit":{"part":"b0","device":"#),
        (moving, r#""moves":["migrate"],"#),
        (dear, r#""removed":{"trial":{"job":"label"}}"#),
        (tried, r#""went_back":true"#),
    ] {
        let mut ledger = sample();
        if let Change::Submit { items, .. } = &mut ledger.entries[0].change {
            items.clear();
        }
        ledger.entries.push(entry);
        let text = ledger.to_lines();
        assert!(text.lines().last().unwrap().contains(written), "{text}");
        assert_eq!(Ledger::from_lines(&text).unwrap().ledger, ledger);
        let two = text.replacen(r#""version":5"#, r#""version":2"#, 1);
        let err = Ledger::from_lines(&two).unwrap_err();
        assert!(
            matches!(err, LedgerError::Later { line, version: 3, .. } if line == 1 + ledger.entries.len()),
            "{err:?}"
        );
    }
}

#[test]
fn a_header_member_carrying_units_and_a_version_3_record_are_refused_under_version_2() {
    let mut ledger = sample();
    if let Change::Submit { items, .. } = &mut ledger.entries[0].change {
        items.clear();
    }
    let at_2 = |l: &Ledger| l.to_lines().replacen(r#""version":5"#, r#""version":2"#, 1);
    assert!(Ledger::from_lines(&at_2(&ledger)).is_ok());

    // A member the pool began with, saying its units.
    let mut carrying = ledger.clone();
    carrying.members[0].units = Some(vec![Unit {
        name: "split".into(),
        version: 1,
    }]);
    let err = Ledger::from_lines(&at_2(&carrying)).unwrap_err();
    assert!(
        matches!(
            err,
            LedgerError::Later {
                line: 1,
                version: 3,
                ..
            }
        ),
        "{err:?}"
    );

    // A change of version 2 whose record is of an event version 3 added.
    for event in [
        Event::LeaseEnded { member: "a".into() },
        Event::Done {
            job: "label".into(),
        },
    ] {
        let mut recorded = ledger.clone();
        recorded.entries.push(Entry {
            at: 4.0,
            change: Change::End {
                job: "label".into(),
            },
            record: Record {
                event,
                candidates: vec![],
                chosen: None,
                greedy: false,
                lowered: vec![],
                trials: vec![],
                kept_off: Default::default(),
                fetch_ahead: Vec::new(),
                lost: Vec::new(),
            },
        });
        let err = Ledger::from_lines(&at_2(&recorded)).unwrap_err();
        assert!(
            matches!(err, LedgerError::Later { version: 3, .. }),
            "{err:?}"
        );
    }
}

fn kept() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("schemas/mag-ledger.schema.json")
}

/// Fails when the kept schema is not what the types generate. `MAG_BY_WRITE_SCHEMA=1` writes it.
#[test]
fn the_kept_schema_is_the_generated_one() {
    let generated = ledger_schema();
    if std::env::var_os("MAG_BY_WRITE_SCHEMA").is_some() {
        std::fs::write(kept(), &generated).unwrap();
    }
    let on_disk = std::fs::read_to_string(kept()).unwrap_or_default();
    assert!(
        on_disk == generated,
        "schemas/mag-ledger.schema.json differs from the types; run the tests with \
         MAG_BY_WRITE_SCHEMA=1 to write it"
    );
}

/// A change made to a line's JSON.
type Edit = fn(&mut Value);

fn validator() -> jsonschema::Validator {
    let schema: Value = serde_json::from_str(&ledger_schema()).unwrap();
    jsonschema::draft202012::new(&schema).expect("the schema is a valid draft 2020-12 schema")
}

#[test]
fn every_line_the_reader_takes_is_valid() {
    let v = validator();
    for line in sample().to_lines().lines() {
        let value: Value = serde_json::from_str(line).unwrap();
        assert!(v.is_valid(&value), "{line}");
    }
}

/// Each change the reader refuses for its form, the schema refuses too. (A repeated key, which
/// JSON allows, a schema cannot see.)
#[test]
fn lines_the_reader_refuses_for_their_form_are_invalid() {
    let v = validator();
    let changes: [(&str, usize, Edit); 10] = [
        ("another format", 1, |v| v["format"] = "mag-graph".into()),
        ("a newer version", 1, |v| v["version"] = 6.into()),
        ("a submission without its stamp", 2, |v| {
            v["change"]["submit"]
                .as_object_mut()
                .unwrap()
                .remove("stamp");
        }),
        ("a guard without its levels", 2, |v| {
            v["record"]["candidates"][0]["removed"]["guard"]
                .as_object_mut()
                .unwrap()
                .remove("trust");
        }),
        ("an unknown field in the header", 1, |v| {
            v["owner"] = "x".into()
        }),
        ("an unknown field in an entry", 2, |v| {
            v["note"] = "x".into()
        }),
        ("a null choice", 2, |v| v["record"]["chosen"] = Value::Null),
        ("a null score", 2, |v| {
            v["record"]["candidates"][1]["score"] = Value::Null
        }),
        ("an unknown change", 3, |v| {
            v["change"] = serde_json::json!({ "squeeze": {} })
        }),
        ("an entry without its record", 4, |v| {
            v.as_object_mut().unwrap().remove("record");
        }),
    ];
    for (what, line, change) in changes {
        let text = changed(line, change);
        assert!(
            Ledger::from_lines(&text).is_err(),
            "the reader takes {what}"
        );
        let value: Value = serde_json::from_str(text.lines().nth(line - 1).unwrap()).unwrap();
        assert!(!v.is_valid(&value), "the schema takes {what}");
    }
}

#[test]
fn a_last_line_cut_short_is_dropped_and_its_number_given() {
    let ledger = sample();
    let text = ledger.to_lines();
    let lines: Vec<&str> = text.split_inclusive('\n').collect();
    let n = lines.len();
    let but_last = Ledger {
        entries: ledger.entries[..ledger.entries.len() - 1].to_vec(),
        ..ledger.clone()
    };

    // Cut in the middle of its JSON.
    let last = lines[n - 1];
    let cut = format!("{}{}", lines[..n - 1].concat(), &last[..last.len() / 2]);
    let read = Ledger::from_lines(&cut).unwrap();
    assert_eq!((read.dropped, &read.ledger), (Some(n), &but_last));

    // Whole but for its newline: not written until its newline is.
    let read = Ledger::from_lines(text.strip_suffix('\n').unwrap()).unwrap();
    assert_eq!((read.dropped, &read.ledger), (Some(n), &but_last));

    // A whole ledger drops nothing.
    assert_eq!(Ledger::from_lines(&text).unwrap().dropped, None);

    // A header alone, cut short or without its newline: there is no ledger to read.
    let header = lines[0];
    for torn in [
        &header[..header.len() / 2],
        header.strip_suffix('\n').unwrap(),
    ] {
        assert!(matches!(
            Ledger::from_lines(torn),
            Err(LedgerError::Torn { line: 1 })
        ));
    }
}

/// A step that sent bytes, a back part's state written and a candidate removed for a job's state
/// are written and read back, and each is refused under a header of version 3; so is a submission
/// of a job with a back part.
#[test]
fn a_job_with_state_its_bytes_sent_and_its_state_are_written_and_are_version_4s() {
    let step = Entry {
        at: 13.0,
        change: Change::Step {
            job: "label".into(),
            part: "b0".into(),
            item: 2,
            device: device("b", 0),
            arrangement: 0,
            seconds: 0.25,
            settled: true,
            copy: 0,
            sent: 4096,
            version: 0,
            seed: None,
            took: vec![],
        },
        record: record(
            Event::Step {
                job: "label".into(),
                part: "b0".into(),
                item: 2,
            },
            vec![],
            None,
        ),
    };
    let state = Entry {
        at: 14.0,
        change: Change::State {
            job: "label".into(),
            part: "b0.back".into(),
            hash: format!("sha256:{}", "c".repeat(64)),
        },
        record: record(
            Event::State {
                job: "label".into(),
                part: "b0.back".into(),
            },
            vec![],
            None,
        ),
    };
    let mut stateful = step.clone();
    stateful.change = Change::Leave {
        device: device("b", 0),
    };
    stateful.record = record(
        Event::Leave {
            device: device("b", 0),
        },
        vec![Candidate {
            arrangements: vec![],
            moves: vec![Move::Wait],
            removed: Some(Removal::Stateful {
                job: "label".into(),
            }),
            left_out: vec![],
            score: None,
            band: None,
            moved: vec![],
            shares: vec![],
            rates: Vec::new(),
        }],
        None,
    );
    // The record alone, under a change of version 3, so that its own guard is what refuses it.
    let mut recorded = state.clone();
    recorded.change = Change::Leave {
        device: device("b", 0),
    };
    // The rates the candidate chosen promised.
    let mut promised = stateful.clone();
    if let Some(c) = promised.record.candidates.first_mut() {
        c.removed = None;
        c.score = Some(1.0);
        c.rates = vec![mag_by::Predicted {
            job: "label".into(),
            rate: 2.5,
            band: 0.1,
        }];
    }
    promised.record.chosen = Some(0);
    // A job with state ended for the place its device's leave took.
    let mut lost = stateful.clone();
    lost.record = record(
        Event::Leave {
            device: device("b", 0),
        },
        vec![],
        None,
    );
    lost.record.lost = vec![mag_by::Lost {
        job: "label".into(),
        failure: mag_by::Failure {
            part: "b0".into(),
            item: None,
            member: "b".into(),
            reason: "its device `b/0` left the pool, and its state there with it".into(),
        },
    }];
    let mut unsent = step.clone();
    if let Change::Step { sent, .. } = &mut unsent.change {
        *sent = 0;
    }
    // One byte is a step that sent something.
    let mut byte = step.clone();
    if let Change::Step { sent, .. } = &mut byte.change {
        *sent = 1;
    }
    for (entry, what, text) in [
        (
            &step,
            Some("the bytes a step sent to other members (`sent`)"),
            r#""sent":4096"#,
        ),
        (
            &byte,
            Some("the bytes a step sent to other members (`sent`)"),
            r#""sent":1"#,
        ),
        (&unsent, None, r#""seconds":0.25}"#),
        (
            &state,
            Some("a part's state written (`state`)"),
            r#""change":{"state":{"job":"label","part":"b0.back","hash":"#,
        ),
        (
            &recorded,
            Some("a record of a part's state written (`state`)"),
            r#""event":{"state":{"job":"label","part":"b0.back"}}"#,
        ),
        (
            &stateful,
            Some("a candidate removed for a job's state (`stateful`)"),
            r#""removed":{"stateful":{"job":"label"}}"#,
        ),
        (
            &promised,
            Some("the rates a chosen candidate promised (`rates`)"),
            r#""rates":[{"job":"label","rate":2.5,"band":0.1}]"#,
        ),
        (
            &lost,
            Some("a job with state ended for a place it lost (`lost`)"),
            r#""lost":[{"job":"label","failure":{"part":"b0","member":"b","reason":"#,
        ),
    ] {
        let mut ledger = sample();
        ledger.entries.push(entry.clone());
        let lines = ledger.to_lines();
        let last = lines.lines().last().unwrap();
        assert!(last.contains(text), "{last}");
        assert!(!(what.is_none() && last.contains("\"sent\"")), "{last}");
        assert_eq!(Ledger::from_lines(&lines).unwrap().ledger, ledger);
        let line: Value = serde_json::from_str(last).unwrap();
        assert!(validator().is_valid(&line), "{last}");
        let three = lines.replacen(r#""version":5"#, r#""version":3"#, 1);
        match what {
            None => assert_eq!(Ledger::from_lines(&three).unwrap().ledger, ledger),
            Some(what) => {
                let err = Ledger::from_lines(&three).unwrap_err();
                let line = 1 + ledger.entries.len();
                assert!(
                    matches!(err, LedgerError::Later { line: l, what: w, version: 4 } if l == line && w == what),
                    "{err:?}"
                );
            }
        }
    }
    // A submission of a job with a back part.
    let mut ledger = sample();
    if let Change::Submit { graph, .. } = &mut ledger.entries[0].change {
        let forward = (graph.parts.iter())
            .find(|p| p.mark == mag_by::Mark::Atomic && p.pin.is_none())
            .unwrap()
            .clone();
        graph.parts.push(mag_by::Part {
            name: format!("{}.back", forward.name),
            unit: forward.unit.back(),
            memory_bytes: 0,
            weights: vec![],
            with: Some(forward.name.clone()),
            note: None,
            ..forward.clone()
        });
        graph.edges.push(mag_by::Edge {
            from: format!("{}.back", forward.name),
            to: None,
            dtype: mag_by::Dtype::Bytes,
            bytes: 0,
            release: None,
            take: None,
            stale: None,
            version_of: None,
            note: None,
        });
        graph.check().unwrap();
    }
    let lines = ledger.to_lines();
    assert_eq!(Ledger::from_lines(&lines).unwrap().ledger, ledger);
    let three = lines.replacen(r#""version":5"#, r#""version":3"#, 1);
    let err = Ledger::from_lines(&three).unwrap_err();
    assert!(
        matches!(
            err,
            LedgerError::Later {
                line: 2,
                what: "a job with state, a part with a `with` (`with`)",
                version: 4
            }
        ),
        "{err:?}"
    );
    // A field neither a lost job nor a promised rate has is refused, as anywhere in a line.
    for (entry, field) in [(&lost, r#""failure":"#), (&promised, r#""band":0.1"#)] {
        let mut ledger = sample();
        ledger.entries.push(entry.clone());
        let lines = ledger.to_lines();
        let extra = lines.replacen(field, &format!(r#""extra":1,{field}"#), 1);
        assert_ne!(extra, lines);
        assert!(
            matches!(Ledger::from_lines(&extra), Err(LedgerError::Json { .. })),
            "{field}"
        );
    }
}

/// M-2's loop as a graph of version 4, read from its file: `rollout`, replicable, holds an
/// adapter; `learn` takes 4 of its results a step, at most 2 versions old, holds state, and gives
/// the adapter's next version. The job states its seed.
fn rollout_and_learn() -> Graph {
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
    let file = serde_json::json!({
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
    });
    Graph::from_json(&file.to_string()).unwrap()
}

/// A step of `part` of the loop on `item`, with none of version 5's fields.
fn loop_step(part: &str, item: u64) -> Entry {
    Entry {
        at: 3.0,
        change: Change::Step {
            job: "loop".into(),
            part: part.into(),
            item,
            device: device("a", 0),
            arrangement: 1,
            seconds: 0.5,
            settled: true,
            copy: 0,
            sent: 0,
            version: 0,
            seed: None,
            took: vec![],
        },
        record: record(
            Event::Step {
                job: "loop".into(),
                part: part.into(),
                item,
            },
            vec![],
            None,
        ),
    }
}

/// A loop's words, version 5's: a step's version, seed and the items it took, a weight's next
/// version, a version given to a member, a result too old to be taken, and each one's record, and
/// a copy left out as late, are written, read back and valid by the schema. Under a header of
/// version 4 each is refused at its line, the record alone under a change of version 4 too; a step
/// with none of them reads as it did.
#[test]
fn a_loop_s_versions_seeds_takes_and_stale_results_are_written_and_are_version_5s() {
    let plain = loop_step("rollout", 9);
    let set = |change: fn(&mut Change)| {
        let mut e = plain.clone();
        change(&mut e.change);
        e
    };
    let versioned = set(|c| {
        if let Change::Step { version, .. } = c {
            *version = 3;
        }
    });
    let seeded = set(|c| {
        if let Change::Step { seed, .. } = c {
            *seed = Some(mag_by::item_seed(7, 9));
        }
    });
    let mut took = loop_step("learn", 2);
    if let Change::Step { took: t, .. } = &mut took.change {
        *t = vec![8, 9, 10, 11];
    }
    let weights = Entry {
        at: 4.0,
        change: Change::Weights {
            job: "loop".into(),
            part: "rollout".into(),
            blob: 0,
            version: 3,
            hash: format!("sha256:{}", "d".repeat(64)),
        },
        record: record(
            Event::Weights {
                job: "loop".into(),
                part: "rollout".into(),
                blob: 0,
                version: 3,
            },
            vec![],
            None,
        ),
    };
    let given = Entry {
        at: 5.0,
        change: Change::WeightsGiven {
            job: "loop".into(),
            part: "rollout".into(),
            blob: 0,
            version: 3,
            member: "b".into(),
        },
        record: record(
            Event::WeightsGiven {
                job: "loop".into(),
                part: "rollout".into(),
                blob: 0,
                version: 3,
                member: "b".into(),
            },
            vec![],
            None,
        ),
    };
    let stale = Entry {
        at: 6.0,
        change: Change::Stale {
            job: "loop".into(),
            part: "rollout".into(),
            item: 9,
            version: 0,
            current: 3,
        },
        record: record(
            Event::Stale {
                job: "loop".into(),
                part: "rollout".into(),
                item: 9,
            },
            vec![],
            None,
        ),
    };
    // A copy taken off as late, in a run on the coordinator's timer: under a change and an event
    // of version 4, so that its own guard is what refuses it.
    let late = Entry {
        at: 7.0,
        change: Change::Leave {
            device: device("b", 0),
        },
        record: record(
            Event::Leave {
                device: device("b", 0),
            },
            vec![Candidate {
                arrangements: vec![],
                moves: vec![],
                removed: None,
                left_out: vec![(
                    "rollout".into(),
                    Removal::Late {
                        part: "rollout".into(),
                        device: device("c", 0),
                        seconds: 3.5,
                        bound: 2.25,
                    },
                )],
                score: Some(1.0),
                band: Some(0.05),
                moved: vec![],
                shares: vec![],
                rates: Vec::new(),
            }],
            Some(0),
        ),
    };
    // The same reason in the two other places a record may hold one: why a candidate is removed,
    // and why a part of a waiting job is kept off a device.
    let why = late.record.candidates[0].left_out[0].1.clone();
    let mut removed = late.clone();
    removed.record.candidates[0].left_out.clear();
    removed.record.candidates[0].removed = Some(why.clone());
    let mut kept_off = late.clone();
    kept_off.record.candidates[0].left_out.clear();
    kept_off.record.kept_off = [("loop".into(), vec![why])].into();
    // Each record alone, under a change of version 4, so that its own guard is what refuses it.
    let alone = |e: &Entry| Entry {
        change: Change::Leave {
            device: device("b", 0),
        },
        ..e.clone()
    };
    let cases = [
        (
            &versioned,
            Some("the version of the weights a step began under (`version`)"),
            r#""version":3}"#.to_string(),
        ),
        (
            &seeded,
            Some("a step's item's seed (`seed`)"),
            format!(r#""seed":{}"#, mag_by::item_seed(7, 9)),
        ),
        (
            &took,
            Some("the items whose results a step took (`took`)"),
            r#""took":[8,9,10,11]"#.to_string(),
        ),
        (&plain, None, r#""seconds":0.5}"#.to_string()),
        (
            &weights,
            Some("a weight's next version (`weights`)"),
            r#""change":{"weights":{"job":"loop","part":"rollout","blob":0,"version":3,"hash":"#
                .to_string(),
        ),
        (
            &alone(&weights),
            Some("a record of a weight's next version (`weights`)"),
            r#""event":{"weights":{"job":"loop","part":"rollout","blob":0,"version":3}}"#
                .to_string(),
        ),
        (
            &given,
            Some("a weight's version given to a member (`weights_given`)"),
            r#""change":{"weights_given":{"job":"loop","part":"rollout","blob":0,"version":3,"#
                .to_string(),
        ),
        (
            &alone(&given),
            Some("a record of a weight's version given to a member (`weights_given`)"),
            r#""event":{"weights_given":{"job":"loop","part":"rollout","blob":0,"version":3,"#
                .to_string(),
        ),
        (
            &stale,
            Some("a result too old to be taken (`stale`)"),
            r#""change":{"stale":{"job":"loop","part":"rollout","item":9,"version":0,"current":3}}"#
                .to_string(),
        ),
        (
            &alone(&stale),
            Some("a record of a result too old to be taken (`stale`)"),
            r#""event":{"stale":{"job":"loop","part":"rollout","item":9}}"#.to_string(),
        ),
        (
            &late,
            Some("a copy left out as late (`late`)"),
            r#"{"late":{"part":"rollout","device":{"member":"c","index":0},"seconds":3.5,"bound":2.25}}"#
                .to_string(),
        ),
        (
            &removed,
            Some("a copy left out as late (`late`)"),
            r#""removed":{"late":{"part":"rollout","#.to_string(),
        ),
        (
            &kept_off,
            Some("a copy left out as late (`late`)"),
            r#""kept_off":{"loop":[{"late":{"part":"rollout","#.to_string(),
        ),
    ];
    for (entry, what, text) in cases {
        let mut ledger = sample();
        ledger.entries.push(entry.clone());
        let lines = ledger.to_lines();
        let last = lines.lines().last().unwrap();
        assert!(last.contains(&text), "{last}");
        // A step writes none of version 5's fields it does not have.
        if what.is_none() {
            assert!(
                !last.contains("\"version\"") && !last.contains("\"seed\""),
                "{last}"
            );
            assert!(!last.contains("\"took\""), "{last}");
        }
        assert_eq!(Ledger::from_lines(&lines).unwrap().ledger, ledger);
        let line: Value = serde_json::from_str(last).unwrap();
        assert!(validator().is_valid(&line), "{last}");
        let four = lines.replacen(r#""version":5"#, r#""version":4"#, 1);
        assert_ne!(four, lines);
        match what {
            None => assert_eq!(Ledger::from_lines(&four).unwrap().ledger, ledger),
            Some(what) => {
                let err = Ledger::from_lines(&four).unwrap_err();
                let line = 1 + ledger.entries.len();
                assert!(
                    matches!(err, LedgerError::Later { line: l, what: w, version: 5 } if l == line && w == what),
                    "{what}: {err:?}"
                );
            }
        }
    }
}

/// A step's item has a seed or none, which is left out: a null one is refused, by the reader at its
/// line and by the schema.
#[test]
fn a_step_s_null_seed_is_refused() {
    let mut seeded = loop_step("rollout", 9);
    let Change::Step { seed, .. } = &mut seeded.change else {
        panic!("{seeded:?}")
    };
    *seed = Some(7);
    let mut ledger = sample();
    ledger.entries.push(seeded);
    let lines = ledger.to_lines();
    assert_eq!(Ledger::from_lines(&lines).unwrap().ledger, ledger);
    let null = lines.replacen(r#""seed":7"#, r#""seed":null"#, 1);
    assert_ne!(null, lines);
    let err = Ledger::from_lines(&null).unwrap_err();
    let last = 1 + ledger.entries.len();
    assert!(
        matches!(err, LedgerError::Json { line, .. } if line == last),
        "{err}"
    );
    let line: Value = serde_json::from_str(null.lines().last().unwrap()).unwrap();
    assert!(!validator().is_valid(&line), "{line}");
}

/// A submission of a job whose graph has any of graph version 4's words is version 5's, each
/// refused under a header of version 4 for its own; the loop's graph is written and read back.
#[test]
fn a_submission_of_a_graph_of_version_4_is_version_5s() {
    let looped = rollout_and_learn();
    let with = |change: fn(&mut Graph)| {
        let mut g = sample()
            .entries
            .iter()
            .find_map(|e| match &e.change {
                Change::Submit { graph, .. } => Some(graph.clone()),
                _ => None,
            })
            .unwrap();
        change(&mut g);
        g
    };
    // The reader does not check a graph, so each word is refused alone, as it is written.
    let cases = [
        (
            looped,
            "a job's graph of version 4, an edge's `take` (`take`)",
        ),
        (
            with(|g| g.edges[0].stale = Some(2)),
            "a job's graph of version 4, an edge's staleness (`stale`)",
        ),
        (
            with(|g| {
                g.edges.last_mut().unwrap().version_of = Some(mag_by::VersionOf {
                    part: "b0".into(),
                    blob: 0,
                })
            }),
            "a job's graph of version 4, an edge of a weight's versions (`version_of`)",
        ),
        (
            with(|g| g.job.seed = Some(7)),
            "a job's graph of version 4, the job's seed (`seed`)",
        ),
    ];
    for (graph, what) in cases {
        let mut ledger = sample();
        if let Change::Submit { graph: g, .. } = &mut ledger.entries[0].change {
            *g = graph;
        }
        let lines = ledger.to_lines();
        assert_eq!(Ledger::from_lines(&lines).unwrap().ledger, ledger);
        let first: Value = serde_json::from_str(lines.lines().nth(1).unwrap()).unwrap();
        assert!(validator().is_valid(&first), "{what}");
        let four = lines.replacen(r#""version":5"#, r#""version":4"#, 1);
        let err = Ledger::from_lines(&four).unwrap_err();
        assert!(
            matches!(err, LedgerError::Later { line: 2, what: w, version: 5 } if w == what),
            "{what}: {err:?}"
        );
    }
}

/// A ledger of the loop ([`rollout_and_learn`]) submitted, then `changes`, each with a record
/// that does not matter here.
fn loop_ledger(changes: Vec<Change>) -> String {
    let entry = |change: Change| Entry {
        at: 1.0,
        change,
        record: record(Event::Arrival { job: "loop".into() }, vec![], None),
    };
    let submit = Change::Submit {
        service: false,
        graph: rollout_and_learn(),
        stamp: Stamp::default(),
        items: vec![],
    };
    Ledger {
        at: 0.0,
        written_by: None,
        follows: None,
        members: vec![],
        offers: vec![],
        entries: std::iter::once(submit).chain(changes).map(entry).collect(),
    }
    .to_lines()
}

/// `rollout`'s result for `item`, written as `learn` takes it.
fn rolled(item: u64) -> Change {
    Change::Result {
        job: "loop".into(),
        part: "rollout".into(),
        item,
        member: "b".into(),
        hash: format!("sha256:{item:064}"),
        dtype: Dtype::Bytes,
        shape: vec![4096],
    }
}

/// `rollout`'s result for `item` too old to be taken.
fn too_old(item: u64) -> Change {
    Change::Stale {
        job: "loop".into(),
        part: "rollout".into(),
        item,
        version: 0,
        current: 3,
    }
}

/// A step of `part` numbered `item` that took `took`.
fn taking(part: &str, item: u64, took: &[u64]) -> Change {
    let mut step = loop_step(part, item).change;
    if let Change::Step { took: t, .. } = &mut step {
        *t = took.to_vec();
    }
    step
}

/// A learner's step takes only results written before it, once each: a `took` naming an item with
/// no result of `rollout`, one taken already, one too old to be taken with no result since, or on
/// a part no `take` edge enters, is refused at its line. The coordinator writes the results as it
/// gives them, before the step it hears after, as the ledgers of its loops show.
#[test]
fn a_learner_s_step_takes_each_result_written_before_it_once() {
    let good = |end: Vec<Change>| {
        let mut changes: Vec<Change> = (0..4).map(rolled).collect();
        changes.push(taking("learn", 0, &[0, 1, 2, 3]));
        changes.extend([too_old(4), rolled(5), rolled(4), rolled(6), rolled(7)]);
        changes.push(taking("learn", 1, &[5, 4, 6, 7]));
        changes.extend(end);
        loop_ledger(changes)
    };
    let read = Ledger::from_lines(&good(vec![])).unwrap();
    assert_eq!(read.ledger.entries.len(), 12);
    // Line 1 is the header, 2 the submission, so the end's first change is line 14.
    let refused = |end: Vec<Change>| match Ledger::from_lines(&good(end)) {
        Err(LedgerError::Took { line, item, why }) => (line, item, why),
        other => panic!("{other:?}"),
    };
    assert_eq!(
        refused(vec![rolled(8), taking("learn", 2, &[8, 9])]),
        (
            15,
            9,
            "which has no result of the part its `take` edge leaves"
        )
    );
    assert_eq!(
        refused(vec![rolled(8), taking("learn", 2, &[8, 3])]),
        (15, 3, "which was taken already")
    );
    assert_eq!(
        refused(vec![too_old(8), taking("learn", 2, &[8])]),
        (
            15,
            8,
            "whose result was too old to be taken, with no result since"
        )
    );
    // A result taken, then written again, is still taken.
    assert_eq!(
        refused(vec![rolled(3), taking("learn", 2, &[3])]),
        (15, 3, "which was taken already")
    );
    // So is one written as too old after it was taken, and then written again.
    assert_eq!(
        refused(vec![too_old(3), rolled(3), taking("learn", 2, &[3])]),
        (16, 3, "which was taken already")
    );
    // The step before its results.
    assert_eq!(
        refused(vec![taking("learn", 2, &[8]), rolled(8)]),
        (
            14,
            8,
            "which has no result of the part its `take` edge leaves"
        )
    );
    assert_eq!(
        refused(vec![rolled(8), taking("rollout", 8, &[8])]),
        (15, 8, "and its part has no `take` edge into it")
    );
    let text = LedgerError::Took {
        line: 15,
        item: 9,
        why: "which was taken already",
    }
    .to_string();
    assert_eq!(
        text,
        "line 15: the step's `took` names the item 9, which was taken already"
    );
}
