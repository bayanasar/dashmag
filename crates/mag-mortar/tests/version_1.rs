//! Files of version 1 mean to the loop what they meant: a ledger version 1 wrote replays to the
//! records it logged, in substance, until a member is lowered below a job placed on it, which the
//! loop now places again; and the example files as version 1 wrote them plan as the kept plan
//! says.

#[path = "../examples/mag.rs"]
mod example;

use std::path::{Path, PathBuf};

use mag_by::{Ledger, Place, Removal};
use mag_mortar::{Pool, ReplayError};

fn v1(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../mag-by/tests/v1")
        .join(name)
}

/// Every record the loop made under version 1 is the record it makes now from the same changes
/// read in version 2's words, in substance, up to the member lowered below the data of a job
/// placed on it. In substance: every candidate logged and not removed is listed, each place
/// holding the same devices (`label`'s `decode`, logged as copies on `house` alone, is now on
/// `house`), with the same moves and, up to `lab`'s join, where `label`'s copies are rated as they
/// run, the same score; every candidate logged as removed is either listed, removed too, or not
/// listed, its reason among those its job's parts are kept off by before listing (loop 10), as
/// the ledger reads them; and the same one is chosen, but at `served`'s arrival, where a share
/// version 1 left waiting is now tried at the sum and sent back (loop 16).
/// Then
/// the member lowered: version 1 left that job where it was, and the guard it then broke removed
/// every candidate of that run and the next; now the job is taken off the member and placed
/// again.
#[test]
fn a_ledger_of_version_1_replays_to_the_records_it_logged_until_a_member_is_lowered_under_a_job() {
    let text = std::fs::read_to_string(v1("ledger.jsonl")).unwrap();
    let read = Ledger::from_lines(&text).unwrap();
    assert_eq!(read.version, 1);
    // Entry 0, `label`'s submission: `decode` feeds `count`, so its copies could not share the
    // items, and since loop 9 it is placed on one device, not as copies. The record differs.
    assert!(matches!(
        Pool::replay(&read.ledger),
        Err(ReplayError::Differs { entry: 0 })
    ));
    let mut head = read.ledger.clone();
    head.entries.clear();
    let mut pool = Pool::replay(&head).unwrap();
    let devices = |p: &Place| -> Vec<mag_by::DeviceId> {
        match p {
            Place::On(d) => vec![d.clone()],
            Place::Copies(ds) => ds.clone(),
            Place::Waiting => Vec::new(),
        }
    };
    let substance = |c: &mag_by::Candidate| -> Vec<(String, Vec<Vec<mag_by::DeviceId>>)> {
        (c.arrangements.iter())
            .map(|a| (a.job.clone(), a.places.iter().map(devices).collect()))
            .collect()
    };
    for entry in 0..3 {
        let logged = &read.ledger.entries[entry];
        let record = pool
            .apply(logged.change.clone(), logged.at)
            .unwrap()
            .clone();
        for c in &logged.record.candidates {
            let Some(now) = (record.candidates.iter()).find(|n| substance(n) == substance(c))
            else {
                // As the ledger reads it: written at this run, or at an earlier one, unchanged.
                let kept = (c.arrangements.iter())
                    .flat_map(|a| pool.ledger().kept_off(&a.job))
                    .collect::<Vec<_>>();
                let reason = c.removed.as_ref();
                assert!(
                    reason.is_some_and(|r| kept.contains(&r)),
                    "entry {entry}: {c:?} not listed, and not kept off"
                );
                continue;
            };
            assert_eq!(now.moves, c.moves, "entry {entry}");
            assert_eq!(now.removed.is_some(), c.removed.is_some(), "entry {entry}");
            if entry < 2 {
                assert_eq!(now.score, c.score, "entry {entry}");
            }
        }
        let chosen = |r: &mag_by::Record| r.chosen.map(|i| substance(&r.candidates[i]));
        if entry == 1 {
            // Entry 1, `served`'s submission: beside `label`'s `decode` on `house` it scores 1.5
            // against 2.0 waiting, at the sum. Version 1 left it waiting; since loop 16 a figure
            // summed on a shared device is an estimate, 1.5 within its band of 2.0, and `served`
            // is placed there on trial. Measured at the sum, it goes back to wait, as version 1
            // left it, before the entries that follow.
            let house = vec![vec![house(0)]];
            assert_eq!(chosen(&record), Some(vec![("served".into(), house)]));
            assert_eq!(chosen(&logged.record), None);
            judged_at_the_sum(&mut pool);
            assert_eq!(pool.arrangement("served").unwrap().places, [Place::Waiting]);
            continue;
        }
        assert_eq!(chosen(&record), chosen(&logged.record), "entry {entry}");
        // Entry 2: `lab` joins. Since loop 8 `label`'s `decode`, which does not share, runs on
        // one device, `house`: `label` runs 50 a second at best, where version 1 rated its
        // copies over `house` and `lab` at 100. Its term doubles in every candidate (waiting
        // 1.000 there, 2.000 now).
        if entry == 2 {
            let waiting = |r: &mag_by::Record| r.candidates[0].score.unwrap();
            assert!((waiting(&logged.record) - 1.0).abs() < 1e-9);
            assert!((waiting(&record) - 2.0).abs() < 1e-9);
        }
    }
    assert_eq!(
        pool.arrangement("label").unwrap().places,
        [Place::On(house(0)), Place::On(rented(0))]
    );
    assert_eq!(
        pool.arrangement("served").unwrap().places,
        [Place::On(lab(0))]
    );
    // Entry 3: `lab` joins again, at a lower trust than `served`'s weight is kept at. Version 1
    // kept `served` on it, and every candidate broke the guard; now it moves off `lab`.
    let lowered = &read.ledger.entries[3];
    assert_eq!(lowered.record.lowered, ["lab"]);
    assert!(lowered.record.candidates.iter().all(|c| matches!(
        &c.removed,
        Some(Removal::Guard { part, device, .. }) if part == "serve" && *device == lab(0)
    )));
    let mut now = pool;
    let record = now
        .apply(lowered.change.clone(), lowered.at)
        .unwrap()
        .clone();
    assert_eq!(record.lowered, ["lab"]);
    // No longer every candidate removed: the run scores the ones the guard allows.
    assert!(record.candidates.iter().any(|c| c.removed.is_none()));
    let places = &now.arrangement("served").unwrap().places;
    assert!(
        places.iter().all(|p| match p {
            Place::On(d) => d.member != "lab",
            Place::Copies(ds) => ds.iter().all(|d| d.member != "lab"),
            Place::Waiting => true,
        }),
        "{places:?}"
    );
    // Written again whole as version 5, the entries it replays read back and replay the same.
    let again = Ledger::from_lines(&now.ledger().to_lines()).unwrap();
    assert_eq!(again.version, 5);
    assert_eq!(
        Pool::replay(&again.ledger).unwrap().describe(),
        now.describe()
    );
}

/// Steps `served`'s `serve` and `label`'s `decode` on `house`, each at 40 ms, the sum of their
/// costs alone there, until `served`'s share trial ends; asserts it went back.
fn judged_at_the_sum(pool: &mut Pool) {
    for item in 0..200 {
        for (job, part) in [("served", "serve"), ("label", "decode")] {
            let step = mag_by::Change::Step {
                job: job.into(),
                part: part.into(),
                item,
                device: house(0),
                arrangement: pool.arranged(job).unwrap_or(0),
                seconds: 0.04,
                settled: true,
                copy: 0,
                sent: 0,
                version: 0,
                seed: None,
                took: vec![],
            };
            let record = pool.apply(step, 1.0).unwrap();
            if let Some(t) = record.trials.first() {
                assert!(t.job == "served" && t.went_back, "{t:?}");
                return;
            }
        }
    }
    panic!("no trial ended");
}

fn device(member: &str, index: u32) -> mag_by::DeviceId {
    mag_by::DeviceId {
        member: member.into(),
        index,
    }
}

fn lab(index: u32) -> mag_by::DeviceId {
    device("lab", index)
}

fn house(index: u32) -> mag_by::DeviceId {
    device("house", index)
}

fn rented(index: u32) -> mag_by::DeviceId {
    device("rented", index)
}

#[test]
fn the_example_files_of_version_1_plan_as_the_kept_plan_says() {
    let args = [
        "plan".to_string(),
        v1("pool.json").display().to_string(),
        v1("graph.json").display().to_string(),
    ];
    let out = example::run(&args);
    assert_eq!((out.code, out.stderr.as_str()), (0, ""));
    let kept = Path::new(env!("CARGO_MANIFEST_DIR")).join("plans/example.txt");
    assert_eq!(out.stdout, std::fs::read_to_string(kept).unwrap());
}
