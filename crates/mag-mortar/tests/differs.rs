//! What a member said it runs at its join, where it differs from the ledger: written, the ledger
//! winning on where parts are. Only a job placed on the member that it runs nothing of begins its
//! runners again, under the entry's place as its arrangement number, no part moving.

mod common;

use common::*;
use mag_by::{Backend, Change, Dtype, Event, Graph, InputItems, Mark, Place, Record, Runs};
use mag_mortar::Pool;

struct Run {
    pool: Pool,
    t: f64,
}

impl Run {
    /// A pool of the members `a` and `b`, with `a/0` alone in it, 0.1 s a step of `u`, and the
    /// job [`map`] of 1000 items running on it, submitted at the entry 1.
    fn new() -> Run {
        let mut run = Run {
            pool: Pool::new(
                ["a", "b"].iter().map(|m| member(m, Owner)).collect(),
                vec![offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.1)])],
            ),
            t: 0.0,
        };
        // A job that waits, so that `map` is submitted at the entry 1, and 0 is an earlier number.
        run.apply(tick("waits"));
        run.apply(Change::Submit {
            service: false,
            graph: map(),
            stamp: Stamp::default(),
            items: vec![InputItems {
                input: "x".into(),
                dtype: Dtype::Bf16,
                shape: vec![1],
                items: (0..1000).map(|i| format!("sha256:{i:04}")).collect(),
            }],
        });
        assert_eq!(run.places(), [Place::On(device("a", 0))]);
        run
    }

    fn apply(&mut self, change: Change) -> Record {
        self.t += 1.0;
        self.pool.apply(change, self.t).unwrap().clone()
    }

    /// `a` ran `f` on each of `items`, 0.1 s each.
    fn steps(&mut self, items: std::ops::Range<u64>) {
        for item in items {
            self.apply(Change::Step {
                job: "map".into(),
                part: "f".into(),
                item,
                device: mag_by::DeviceId {
                    member: "a".into(),
                    index: 0,
                },
                arrangement: self.pool.arranged("map").unwrap_or(0),
                seconds: 0.1,
                settled: true,
                copy: 0,
                sent: 0,
                version: 0,
                seed: None,
                took: vec![],
            });
        }
    }

    fn places(&self) -> Vec<Place> {
        self.pool.arrangement("map").unwrap().places.clone()
    }

    fn arranged(&self) -> u64 {
        self.pool.arranged("map").unwrap()
    }

    /// What `a` runs of `map`, or the ledger places on it, under `arrangement`.
    fn runs(&self, arrangement: u64) -> Runs {
        Runs {
            job: "map".into(),
            submission: 1,
            arrangement,
            parts: vec!["f".into()],
        }
    }

    /// `a` says it runs `said`, where the ledger places `placed` on it.
    fn differs(&mut self, placed: Vec<Runs>, said: Vec<Runs>) -> Record {
        self.apply(Change::Differs {
            member: "a".into(),
            placed,
            said,
        })
    }

    /// The next entry's place.
    fn next(&self) -> u64 {
        self.pool.ledger().entries.len() as u64
    }
}

/// `map`: one atomic part `f` of the unit `u`, from the input `x` to the job's results.
fn map() -> Graph {
    job(
        "map",
        1,
        vec![input("x", Outside)],
        vec![part("f", "u", Mark::Atomic, 1)],
        vec![edge("x", Some("f")), edge("f", None)],
    )
}

#[test]
fn a_job_placed_on_a_member_that_runs_nothing_of_it_begins_its_runners_again_where_they_are() {
    let mut run = Run::new();
    let first = run.arranged();
    // Two steps run, neither result in: a move now would run them again.
    run.steps(0..2);
    // `a`'s program was started again: it runs nothing.
    let entry = run.next();
    let record = run.differs(vec![run.runs(first)], vec![]);
    assert_eq!(
        record.event,
        Event::Differs {
            member: "a".into(),
            began: vec!["map".into()],
        }
    );
    // The loop does not run on it, and no part moves; the job's number is the entry's place.
    assert!(record.candidates.is_empty() && record.chosen.is_none());
    assert_eq!(run.places(), [Place::On(device("a", 0))]);
    assert_eq!(run.arranged(), entry);
    assert!(first < entry);
    // Kept from the changes alone: a replay gives the same number.
    let again = Pool::replay(run.pool.ledger()).unwrap();
    assert_eq!(again.arranged("map"), Some(entry));
    assert_eq!(again.ledger(), run.pool.ledger());
    // The steps before it are lost already: a move now would run none of them again.
    let joined = run.apply(Change::Join {
        member: None,
        offer: offer(device("b", 0), Backend::Cuda, 16, &[("u", 0.01)]),
    });
    let chosen = joined.chosen.expect("the move pays");
    let moved = &joined.candidates[chosen].moved[0];
    assert_eq!(moved.rerun_seconds, 0.0, "{moved:?}");
}

#[test]
fn a_member_that_runs_an_earlier_arrangement_or_a_job_not_placed_on_it_changes_no_number() {
    let mut run = Run::new();
    let first = run.arranged();
    run.steps(0..2);
    // It runs the job under an earlier number: it missed a word, and is told again.
    let earlier = run.differs(vec![run.runs(first)], vec![run.runs(first - 1)]);
    // It runs it with other parts, under the same number.
    let mut fewer = run.runs(first);
    fewer.parts.clear();
    let parts = run.differs(vec![run.runs(first)], vec![fewer]);
    // It runs a job the ledger does not place on it: told so, it stops it.
    let mut other = run.runs(first);
    other.job = "gone".into();
    let not_placed = run.differs(vec![], vec![other]);
    // The ledger's side names an arrangement the job is no longer under: placed anew since, its
    // runners begin again anyway.
    let stale = run.differs(vec![run.runs(first - 1)], vec![]);
    for record in [earlier, parts, not_placed, stale] {
        assert_eq!(
            record.event,
            Event::Differs {
                member: "a".into(),
                began: vec![],
            }
        );
    }
    assert_eq!(run.arranged(), first);
    // The steps since the runners began are still what a move would run again.
    let joined = run.apply(Change::Join {
        member: None,
        offer: offer(device("b", 0), Backend::Cuda, 16, &[("u", 0.01)]),
    });
    let chosen = joined.chosen.expect("the move pays");
    let moved = &joined.candidates[chosen].moved[0];
    assert!((moved.rerun_seconds - 0.2).abs() < 1e-9, "{moved:?}");
}
