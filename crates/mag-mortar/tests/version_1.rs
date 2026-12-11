//! Files of version 1 mean to the loop what they meant: a ledger version 1 wrote replays to the
//! records it logged, until a member is lowered below a job placed on it, which the loop now
//! places again; and the example files as version 1 wrote them plan as the kept plan says.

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
/// read in version 2's words, up to `lab`'s join, where `label`'s copies are rated as they run:
/// its scores differ there, its choice does not. Then the member lowered below the data of a job
/// placed on it: version 1 left that job where it was, and the guard it then broke removed every
/// candidate of that run and the next; now the job is taken off the member and placed again.
#[test]
fn a_ledger_of_version_1_replays_to_the_records_it_logged_until_a_member_is_lowered_under_a_job() {
    let text = std::fs::read_to_string(v1("ledger.jsonl")).unwrap();
    let read = Ledger::from_lines(&text).unwrap();
    assert_eq!(read.version, 1);
    assert!(matches!(
        Pool::replay(&read.ledger),
        Err(ReplayError::Differs { entry: 2 })
    ));
    let mut head = read.ledger.clone();
    head.entries.truncate(2);
    let mut pool = Pool::replay(&head).unwrap();
    assert_eq!(pool.ledger(), &head);
    // Entry 2: `lab` joins. `label`'s `decode` feeds `count`, so its copies do not share the
    // items and run on the first, on `house`: `label` runs 50 a second at best, where version 1
    // rated its copies over `house` and `lab` at 100. Its term doubles in every candidate
    // (waiting 1.000 there, 2.000 now), and the same candidates are listed and the same chosen.
    let joined = &read.ledger.entries[2];
    let record = pool
        .apply(joined.change.clone(), joined.at)
        .unwrap()
        .clone();
    let arrangements = |r: &mag_by::Record| -> Vec<_> {
        r.candidates
            .iter()
            .map(|c| c.arrangements.clone())
            .collect()
    };
    assert_eq!(arrangements(&record), arrangements(&joined.record));
    assert_eq!(record.chosen, joined.record.chosen);
    let waiting = |r: &mag_by::Record| r.candidates[0].score.unwrap();
    assert!((waiting(&joined.record) - 1.0).abs() < 1e-9);
    assert!((waiting(&record) - 2.0).abs() < 1e-9);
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
    // Written again whole as version 3, the entries it replays read back and replay the same.
    let again = Ledger::from_lines(&now.ledger().to_lines()).unwrap();
    assert_eq!(again.version, 3);
    assert_eq!(
        Pool::replay(&again.ledger).unwrap().describe(),
        now.describe()
    );
}

fn lab(index: u32) -> mag_by::DeviceId {
    mag_by::DeviceId {
        member: "lab".into(),
        index,
    }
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
