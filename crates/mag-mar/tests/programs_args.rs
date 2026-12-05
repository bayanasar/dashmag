//! The arguments `cargo test` hands a test of programs of one's own, which runs without libtest's
//! harness (`tests/programs`): what they choose is what libtest would run, and an argument not
//! known is refused rather than taken for a name, so that a run never passes by running nothing.

#![cfg(unix)]

mod programs;

use programs::Chosen;

const NAMES: [&str; 2] = [
    "a_unit_of_ones_own_runs_only_on_a_member_whose_program_carries_it",
    "a_coordinator_of_ones_own_runs_its_unit_on_its_own_device",
];

fn chosen(args: &[&str]) -> Result<Chosen, String> {
    Chosen::from(args.iter().map(|a| a.to_string()))
}

fn of(args: &[&str]) -> Vec<&'static str> {
    chosen(args).unwrap().of(&NAMES)
}

#[test]
fn a_flag_and_its_value_choose_no_test_by_name() {
    assert_eq!(of(&[]), NAMES);
    assert_eq!(of(&["--test-threads", "1"]), NAMES);
    assert_eq!(of(&["--test-threads=1"]), NAMES);
    assert_eq!(of(&["--nocapture", "--quiet", "-q"]), NAMES);
}

#[test]
fn names_choose_skip_leaves_out_and_exact_matches_whole_names() {
    assert_eq!(of(&["coordinator"]), [NAMES[1]]);
    assert_eq!(of(&["--skip", "coordinator"]), [NAMES[0]]);
    assert_eq!(of(&["--skip=coordinator"]), [NAMES[0]]);
    assert_eq!(of(&["own", "--skip", "member"]), [NAMES[1]]);
    assert_eq!(of(&["--exact", "coordinator"]), Vec::<&str>::new());
    assert_eq!(of(&["--exact", NAMES[0]]), [NAMES[0]]);
    assert!(chosen(&["--list"]).unwrap().list);
}

#[test]
fn an_argument_not_known_or_without_its_value_is_refused() {
    assert_eq!(
        chosen(&["--ignored"]),
        Err("`--ignored` is not known here".into())
    );
    assert_eq!(
        chosen(&["--test-threads"]),
        Err("`--test-threads` takes a value".into())
    );
    assert_eq!(
        chosen(&["--test-threads", "many"]),
        Err("`--test-threads` takes a number, not `many`".into())
    );
    assert_eq!(chosen(&["--skip"]), Err("`--skip` takes a value".into()));
    assert_eq!(
        chosen(&["--exact=yes"]),
        Err("`--exact` takes no value".into())
    );
}
