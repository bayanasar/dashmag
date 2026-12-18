//! A ledger of version 3, as loop 9 wrote it, read by the version-4 reader: no job is kept off
//! anything in its records, which carry no `kept_off`, and the loop now makes each of its records
//! again but for the candidates it no longer lists, those of a part on a device it may not go on,
//! and the figures it records where jobs share a device and the trials of such shares.
//!
//! The ledger is `tests/kept/loop-9-version-3.jsonl`: the kept ledger loop 9 wrote, up to the
//! tick (version 4's) it gained, under a header of version 3.

use std::path::Path;

use mag_by::{Change, Ledger, Record, Removal};
use mag_mortar::{Pool, ReplayError};

#[test]
fn a_ledger_loop_9_wrote_in_version_3_replays_but_for_the_candidates_no_longer_listed() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/kept/loop-9-version-3.jsonl");
    let read = Ledger::from_lines(&std::fs::read_to_string(path).unwrap()).unwrap();
    assert_eq!(read.version, 3);
    assert_eq!(read.ledger.written_by.as_deref(), Some("0.0.1+loop.9"));
    assert!(
        (read.ledger.entries.iter()).all(|e| e.record.kept_off.is_empty()),
        "a record of version 3 has no kept-off entry"
    );
    // Its first record lists candidates loop 10 keeps off before listing: replayed whole, it
    // differs there. (A coordinator of loop 10 follows it, as a ledger of another loop.)
    assert!(matches!(
        Pool::replay(&read.ledger),
        Err(ReplayError::Differs { entry: 0 })
    ));
    let mut head = read.ledger.clone();
    head.entries.clear();
    let mut pool = Pool::replay(&head).unwrap();
    let mut jobs: Vec<String> = Vec::new();
    let mut dropped = 0;
    for (i, logged) in read.ledger.entries.iter().enumerate() {
        if let Change::Submit { graph, .. } = &logged.change {
            jobs.push(graph.job.name.clone());
        }
        let mut now = pool
            .apply(logged.change.clone(), logged.at)
            .unwrap()
            .clone();
        // Every job's reasons, as the ledger's one reader gives them after this record.
        let kept: Vec<Removal> = (jobs.iter())
            .flat_map(|job| pool.ledger().kept_off(job).to_vec())
            .collect();
        let mut was: Record = logged.record.clone();
        let chosen = was.chosen.map(|c| was.candidates[c].clone());
        let before = was.candidates.len();
        was.candidates
            .retain(|c| !c.removed.as_ref().is_some_and(|r| kept.contains(r)));
        dropped += before - was.candidates.len();
        was.chosen = chosen.map(|c| {
            (was.candidates.iter())
                .position(|n| *n == c)
                .expect("the chosen candidate is listed")
        });
        now.kept_off.clear();
        // Nor the figures loop 16 records where jobs share a device, nor the ends of the trials it
        // places a share on at a figure summed, which version 3 has not. None of them is judged
        // here, with no step beside another job's, so none sends a job back.
        for c in &mut now.candidates {
            c.shares.clear();
        }
        now.trials.retain(|t| t.slowed.is_empty());
        assert_eq!(now, was, "entry {i}");
    }
    // Every candidate it logged as removed, all for a part on a device it may not go on: 3, 2,
    // 38, 18, 9, 9, 4 and 1 in entries 0, 3, 4, 6, 9, 10, 11 and 12.
    assert_eq!(dropped, 84);
}
