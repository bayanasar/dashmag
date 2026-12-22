//! A ledger of version 3, as loop 9 wrote it, read by the version-4 reader: no job is kept off
//! anything in its records, which carry no `kept_off`, and the loop now makes each of its records
//! again but for the candidates it no longer lists, those of a part on a device it may not go on,
//! and the figures it records where jobs share a device and the trials of such shares, with the
//! band of an estimate where they share at the sum; and a share loop 9 left waiting is tried at
//! the sum and sent back, as loop 9 left it, once measured there.
//!
//! The ledger is `tests/kept/loop-9-version-3.jsonl`: the kept ledger loop 9 wrote, up to the
//! tick (version 4's) it gained, under a header of version 3.

use std::collections::BTreeMap;
use std::path::Path;

use mag_by::{Candidate, Change, Figure, Ledger, Part, Place, Record, Removal};
use mag_mortar::{ESTIMATE_BAND, Pool, ReplayError};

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
    let mut widened = 0;
    let mut parts: BTreeMap<String, Vec<Part>> = BTreeMap::new();
    let mut tried = Vec::new();
    let mut added = 0;
    for (i, logged) in read.ledger.entries.iter().enumerate() {
        if let Change::Submit { graph, .. } = &logged.change {
            jobs.push(graph.job.name.clone());
            parts.insert(graph.job.name.clone(), graph.parts.clone());
        }
        // The steps a trial below is judged on are entries of the replay, numbered as the ledger's
        // are: a word that names an entry's number by its place names it that many later.
        let mut change = logged.change.clone();
        if let Change::Differs { placed, .. } = &mut change {
            for runs in placed {
                runs.submission += added;
                runs.arrangement += added;
            }
        }
        let mut now = pool.apply(change, logged.at).unwrap().clone();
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
        // A share loop 9 left waiting that loop 16 tries at the sum, within the sum's band: chosen
        // where loop 9 chose nothing, and sent back once measured at the sum, as loop 9 left it.
        if now.chosen != was.chosen && was.chosen.is_none() {
            let c = &now.candidates[now.chosen.unwrap()];
            added += judged_at_the_sum(&mut pool, c, &parts, logged.at);
            tried.push(i);
            now.chosen = None;
        }
        // Nor the figures loop 16 records where jobs share a device, nor the ends of the trials it
        // places a share on at a figure summed, which version 3 has not. None of them is judged
        // here, with no step beside another job's, so none sends a job back. A candidate whose
        // jobs share a device at a figure summed takes that estimate's band, `ESTIMATE_BAND`,
        // where loop 9 recorded its costs' (loop 16).
        for (c, w) in now.candidates.iter_mut().zip(&was.candidates) {
            let summed = c.shares.iter().any(|s| s.figure == Figure::Summed);
            if summed && c.band == Some(ESTIMATE_BAND) {
                c.band = w.band;
                widened += 1;
            }
            c.shares.clear();
            // Nor the rates a chosen candidate promised (M-6.4).
            c.rates.clear();
        }
        now.trials.retain(|t| t.slowed.is_empty());
        assert_eq!(now, was, "entry {i}");
    }
    // Every candidate it logged as removed, all for a part on a device it may not go on: 3, 2,
    // 38, 18, 9, 9, 4 and 1 in entries 0, 3, 4, 6, 9, 10, 11 and 12.
    assert_eq!(dropped, 84);
    // 7 candidates sharing at the sum, and one share loop 9 left waiting, `tally`'s at its
    // arrival, 1.868 against 1.961 waiting.
    assert_eq!(widened, 7);
    assert_eq!(tried, [3]);
}

/// Steps every job on a device `chosen` shares at a figure summed, at the seconds that figure
/// gives it, at `at`, until the share's trial ends; asserts it sent its job back. The steps it
/// told the pool.
fn judged_at_the_sum(
    pool: &mut Pool,
    chosen: &Candidate,
    parts: &BTreeMap<String, Vec<Part>>,
    at: f64,
) -> u64 {
    let mut steps = Vec::new();
    for share in chosen.shares.iter().filter(|s| s.figure == Figure::Summed) {
        let places = &pool.arrangement(&share.job).unwrap().places;
        for (place, part) in places.iter().zip(&parts[&share.job]) {
            let on = match place {
                Place::On(d) => d == &share.device,
                Place::Copies(ds) => ds.contains(&share.device),
                Place::Waiting => false,
            };
            if on {
                steps.push((
                    share.job.clone(),
                    part.name.clone(),
                    share.device.clone(),
                    share.seconds,
                ));
            }
        }
    }
    let mut told = 0;
    for item in 0..200 {
        for (job, part, device, seconds) in &steps {
            told += 1;
            let step = Change::Step {
                job: job.clone(),
                part: part.clone(),
                item,
                device: device.clone(),
                arrangement: pool.arranged(job).unwrap_or(0),
                seconds: *seconds,
                settled: true,
                copy: 0,
                sent: 0,
                version: 0,
                seed: None,
                took: vec![],
            };
            let record = pool.apply(step, at).unwrap();
            if let Some(t) = record.trials.first() {
                assert!(t.went_back, "{t:?}");
                return told;
            }
        }
    }
    panic!("no trial ended: {steps:?}");
}
