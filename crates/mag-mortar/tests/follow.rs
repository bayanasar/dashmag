//! A pool that follows a ledger another version of this crate wrote: begun from what that ledger
//! was told, its members, the devices it held and the jobs it held, and none of its decisions.

mod common;

use common::*;
use mag_by::{Backend, Change, Event, Graph, Ledger, Mark, Member, Place};
use mag_mortar::{ChangeError, Pool, VERSION};

fn one_part(name: &str, gib: u64) -> Graph {
    job(
        name,
        1,
        vec![],
        vec![part("p", "u", Mark::Atomic, gib)],
        vec![],
    )
}

fn submit(graph: Graph) -> Change {
    Change::Submit {
        service: false,
        graph,
        stamp: Stamp::default(),
        items: vec![],
    }
}

fn cuda(member: &str, index: u32, gib: u64) -> mag_by::Offer {
    offer(device(member, index), Backend::Cuda, gib, &[("u", 0.01)])
}

/// A ledger as a pool of another version might leave it: members that joined, one of them
/// lowered, a device that left, three jobs, one of them ended, and the version that wrote it.
fn old_ledger() -> Ledger {
    let mut pool = Pool::new(vec![member("a", Owner)], vec![cuda("a", 0, 16)]);
    let at = |s: f64| 1000.0 + s;
    let joins = [
        (member("b", Owner), cuda("b", 0, 32)),
        (member("b", Owner), cuda("b", 1, 8)),
        (member("c", Owner), cuda("c", 0, 24)),
        // `b` again, at a lower trust: the lower stands.
        (member("b", Site), cuda("b", 0, 32)),
    ];
    for (i, (m, o)) in joins.into_iter().enumerate() {
        pool.apply(
            Change::Join {
                member: Some(m),
                offer: o,
            },
            at(i as f64),
        )
        .unwrap();
    }
    pool.apply(
        Change::Leave {
            device: device("c", 0),
        },
        at(10.0),
    )
    .unwrap();
    for (i, name) in ["first", "second", "third"].into_iter().enumerate() {
        pool.apply(submit(one_part(name, 4)), at(20.0 + i as f64))
            .unwrap();
    }
    pool.apply(
        Change::End {
            job: "second".into(),
        },
        at(30.0),
    )
    .unwrap();
    let mut ledger = pool.ledger().clone();
    ledger.written_by = Some("0.0.0-elsewhere".into());
    ledger
}

#[test]
fn a_pool_follows_an_old_ledger_from_its_members_devices_and_jobs_and_replays_by_itself() {
    let old = old_ledger();
    let (pool, refused) = Pool::follow(&old, "ledger.jsonl.1", 5000.0);
    assert_eq!(refused, []);
    let ledger = pool.ledger();

    // Its header: this version, the old ledger named, the time it began at, and the facts.
    assert_eq!(ledger.written_by.as_deref(), Some(VERSION));
    assert_eq!(ledger.follows.as_deref(), Some("ledger.jsonl.1"));
    assert_eq!(ledger.at, 5000.0);
    assert_eq!(
        ledger.members,
        [
            member("a", Owner),
            Member {
                trust: Site,
                ..member("b", Owner)
            },
            member("c", Owner),
        ]
    );
    let offered: Vec<_> = ledger.offers.iter().map(|o| o.device.clone()).collect();
    assert_eq!(offered, [device("a", 0), device("b", 0), device("b", 1)]);

    // Its entries: the jobs held, submitted again in the order they arrived, at its time; the
    // ended one not.
    let submitted: Vec<(&str, f64)> = ledger
        .entries
        .iter()
        .map(|e| match &e.change {
            Change::Submit { graph, .. } => (graph.job.name.as_str(), e.at),
            other => panic!("{other:?}"),
        })
        .collect();
    assert_eq!(submitted, [("first", 5000.0), ("third", 5000.0)]);
    // Placed afresh, each on a device: the pool holds them, waiting from 0.
    let described = pool.describe();
    assert_eq!(described.jobs.len(), 2);
    for held in &described.jobs {
        assert!(
            held.arrangement
                .places
                .iter()
                .all(|p| matches!(p, Place::On(_))),
            "{held:?}"
        );
        assert_eq!(held.waited_seconds, 0.0);
    }

    // The new ledger replays by itself, to the same lines, its header too.
    let replayed = Pool::replay(ledger).unwrap();
    assert_eq!(replayed.ledger(), ledger);
    assert_eq!(replayed.ledger().to_lines(), ledger.to_lines());
}

#[test]
fn a_job_this_version_refuses_is_left_out_and_returned_with_why() {
    let mut old = old_ledger();
    // A job the old version took and this one refuses: a stamp whose ceiling is 0.
    old.entries.push(mag_by::Entry {
        at: 2000.0,
        change: Change::Submit {
            service: false,
            graph: one_part("zero", 1),
            stamp: Stamp {
                priority_ceiling: Some(0),
                ..Stamp::default()
            },
            items: vec![],
        },
        record: old.entries.last().unwrap().record.clone(),
    });
    let (pool, refused) = Pool::follow(&old, "old", 5000.0);
    assert_eq!(refused, [("zero".to_string(), ChangeError::ZeroCeiling)]);
    assert!(pool.arrangement("zero").is_none());
    assert!(pool.arrangement("first").is_some());
    assert!(pool.arrangement("third").is_some());
    assert_eq!(pool.ledger().entries.len(), 2);
}

#[test]
fn a_ledger_of_no_entries_is_followed_by_its_header_alone() {
    let pool = Pool::new(vec![member("a", Owner)], vec![cuda("a", 0, 16)]);
    let (followed, refused) = Pool::follow(pool.ledger(), "first", 7.0);
    assert_eq!(refused, []);
    assert_eq!(followed.ledger().members, pool.ledger().members);
    assert_eq!(followed.ledger().offers, pool.ledger().offers);
    assert_eq!(followed.ledger().entries, []);
    assert_eq!(followed.ledger().follows.as_deref(), Some("first"));
}

#[test]
fn the_leases_an_old_ledger_ended_are_ended_in_the_one_that_follows_it() {
    let mut pool = Pool::new(vec![member("a", Owner)], vec![cuda("a", 0, 16)]);
    let ended = |member: &str, serial: &str| Change::Ended {
        member: member.into(),
        serial: serial.into(),
    };
    pool.apply(ended("b", "01"), 1.0).unwrap();
    pool.apply(ended("c", "02"), 2.0).unwrap();
    // Taken without the loop running, and replayed so.
    let record = &pool.ledger().entries[0].record;
    assert_eq!(record.candidates, []);
    assert_eq!(record.chosen, None);
    assert_eq!(Pool::replay(pool.ledger()).unwrap().ledger(), pool.ledger());

    let (followed, refused) = Pool::follow(pool.ledger(), "old", 7.0);
    assert_eq!(refused, []);
    let changes: Vec<Change> = followed
        .ledger()
        .entries
        .iter()
        .map(|e| e.change.clone())
        .collect();
    assert_eq!(changes, [ended("b", "01"), ended("c", "02")]);
    assert_eq!(
        Pool::replay(followed.ledger()).unwrap().ledger(),
        followed.ledger()
    );
}

#[test]
fn a_job_done_ends_and_its_steps_and_results_change_no_arrangement() {
    let mut pool = Pool::new(vec![member("a", Owner)], vec![cuda("a", 0, 16)]);
    pool.apply(submit(one_part("tally", 1)), 1.0).unwrap();
    let placed = pool.arrangement("tally").unwrap().clone();
    pool.apply(
        Change::Step {
            job: "tally".into(),
            part: "p".into(),
            item: 0,
            device: mag_by::DeviceId {
                member: "a".into(),
                index: 0,
            },
            arrangement: pool.arranged("tally").unwrap_or(0),
            seconds: 0.5,
            settled: true,
            copy: 0,
            sent: 0,
            version: 0,
            seed: None,
            took: vec![],
        },
        2.0,
    )
    .unwrap();
    pool.apply(
        Change::Result {
            job: "tally".into(),
            part: "p".into(),
            item: 0,
            member: "a".into(),
            hash: "sha256:00".into(),
            dtype: mag_by::Dtype::F32,
            shape: vec![],
        },
        3.0,
    )
    .unwrap();
    // Taken without the loop running: the job is where it was.
    for entry in &pool.ledger().entries[1..] {
        assert_eq!(entry.record.candidates, []);
        assert_eq!(entry.record.chosen, None);
    }
    assert_eq!(pool.arrangement("tally"), Some(&placed));
    // Done, it ends, as an end does, its record saying why.
    let record = pool
        .apply(
            Change::Done {
                job: "tally".into(),
            },
            4.0,
        )
        .unwrap();
    assert_eq!(
        record.event,
        Event::Done {
            job: "tally".into()
        }
    );
    assert_eq!(pool.arrangement("tally"), None);
    assert!(matches!(
        pool.apply(
            Change::Done {
                job: "tally".into()
            },
            5.0
        ),
        Err(ChangeError::NoJob { .. })
    ));
    assert_eq!(Pool::replay(pool.ledger()).unwrap().ledger(), pool.ledger());
    // Another version following the ledger holds no job done, and none of its steps or results.
    let (followed, refused) = Pool::follow(pool.ledger(), "old", 7.0);
    assert_eq!(refused, []);
    assert_eq!(followed.ledger().entries, []);
}

#[test]
fn a_job_a_part_of_which_failed_ends_and_its_devices_are_free() {
    let mut pool = Pool::new(vec![member("a", Owner)], vec![cuda("a", 0, 16)]);
    pool.apply(submit(one_part("tally", 1)), 1.0).unwrap();
    let failed = || Change::Failed {
        job: "tally".into(),
        failure: mag_by::Failure {
            part: "p".into(),
            item: Some(0),
            member: "a".into(),
            reason: "the unit refused the step".into(),
        },
    };
    // It ends, as an end does, its record saying why; and a job waiting for its device is placed.
    pool.apply(submit(one_part("next", 16)), 2.0).unwrap();
    let waiting = |pool: &Pool| pool.arrangement("next").unwrap().places == [Place::Waiting];
    assert!(waiting(&pool));
    let record = pool.apply(failed(), 3.0).unwrap();
    assert_eq!(
        record.event,
        Event::Failed {
            job: "tally".into()
        }
    );
    assert_eq!(pool.arrangement("tally"), None);
    assert!(!waiting(&pool));
    assert!(matches!(
        pool.apply(failed(), 4.0),
        Err(ChangeError::NoJob { .. })
    ));
    assert_eq!(Pool::replay(pool.ledger()).unwrap().ledger(), pool.ledger());
    // Another version following the ledger holds no job failed.
    let (followed, _) = Pool::follow(pool.ledger(), "old", 7.0);
    assert!(followed.arrangement("tally").is_none());
}

#[test]
fn a_pool_following_a_ledger_holds_each_member_at_the_units_it_said_last() {
    let unit = |name: &str| mag_by::Unit {
        name: name.into(),
        version: 1,
    };
    let carrying = |names: &[&str]| Member {
        units: Some(names.iter().map(|n| unit(n)).collect()),
        ..member("a", Owner)
    };
    // Begun with `a` saying nothing of its units; it joins saying `split`, then `sum`, then
    // nothing again.
    let mut pool = Pool::new(vec![member("a", Owner)], vec![]);
    pool.join(Some(carrying(&["split"])), cuda("a", 0, 16), 1.0)
        .unwrap();
    pool.join(Some(carrying(&["sum"])), cuda("a", 1, 16), 2.0)
        .unwrap();
    pool.join(Some(member("a", Owner)), cuda("a", 2, 16), 3.0)
        .unwrap();
    assert_eq!(pool.describe().members, [carrying(&["sum"])]);
    let (followed, _) = Pool::follow(pool.ledger(), "old", 7.0);
    assert_eq!(followed.ledger().members, [carrying(&["sum"])]);
}

#[test]
fn a_member_and_a_pool_following_its_ledger_keep_the_fetch_rate_it_stated_last() {
    let stating = |rate: Option<f64>| Member {
        fetch_bytes_per_second: rate,
        ..member("a", Owner)
    };
    // Begun with `a` stating no rate; it joins stating 1 MB/s, then 2.8 MB/s, then none, as a
    // program just restarted does: the rate it stated last stands.
    let mut pool = Pool::new(vec![member("a", Owner)], vec![]);
    pool.join(Some(stating(Some(1e6))), cuda("a", 0, 16), 1.0)
        .unwrap();
    pool.join(Some(stating(Some(2.8e6))), cuda("a", 1, 16), 2.0)
        .unwrap();
    pool.join(Some(stating(None)), cuda("a", 2, 16), 3.0)
        .unwrap();
    assert_eq!(pool.describe().members, [stating(Some(2.8e6))]);
    let (followed, _) = Pool::follow(pool.ledger(), "old", 7.0);
    assert_eq!(followed.ledger().members, [stating(Some(2.8e6))]);
}

#[test]
fn a_step_is_measured_on_the_device_that_ran_it_and_only_where_its_part_is_placed() {
    // Two devices of one member; the part, of 16 GiB, fits only on the second.
    let mut pool = Pool::new(
        vec![member("b", Owner)],
        vec![cuda("b", 0, 8), cuda("b", 1, 32)],
    );
    pool.apply(submit(one_part("tally", 16)), 1.0).unwrap();
    assert_eq!(
        pool.arrangement("tally").unwrap().places,
        [Place::On(device("b", 1))]
    );
    let at = pool.arranged("tally").unwrap();
    let step = |index: u32, item: u64| Change::Step {
        job: "tally".into(),
        part: "p".into(),
        item,
        device: device("b", index),
        arrangement: at,
        seconds: 0.5,
        settled: true,
        copy: 0,
        sent: 0,
        version: 0,
        seed: None,
        took: vec![],
    };
    // A step said of the member's other device, where the part is not placed, as one of an
    // arrangement before would be: not this placement's rate.
    pool.apply(step(0, 0), 2.0).unwrap();
    assert_eq!(pool.measured(), []);
    // On the device it is placed on: measured there.
    pool.apply(step(1, 1), 3.0).unwrap();
    let measured = pool.measured();
    assert_eq!(measured.len(), 1);
    assert_eq!(measured[0].device, device("b", 1));
    assert_eq!(measured[0].count, 1);
    // Said under another arrangement, on the device it is placed on, as a runner its change
    // stopped says one: measured nowhere.
    let mut before = step(1, 2);
    if let Change::Step { arrangement, .. } = &mut before {
        *arrangement = at + 1;
    }
    pool.apply(before, 4.0).unwrap();
    assert_eq!(pool.measured()[0].count, 1);
}
