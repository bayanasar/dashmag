//! A copy that stays where it is through an arrangement of its job runs on (mag.md 8.8, rule 3), so
//! the pool keeps what it measured of it, as it keeps a learner's: the job's rate where it runs,
//! which the next move is tried against, is worked from it. What a move is charged for the copies
//! that stay, and what becomes of the steps they ran, is shown in the crate's own tests, on moves
//! the loop does not come to by itself.
//!
//! A copy's figure is told here by steps of two kinds: those of its settled window, which take
//! twice as long as the steps after it, as a device waited for at every part makes them. The
//! copy's trace prices it at the steps after the window. Where the trace is gone the pool has only
//! its tally of the unit's settled steps on the device, at half the rate: so the rate says which.
//! The rate is read from a move tried: a trial lasts a share of the seconds the items left take at
//! the rate measured. A loop's rate is worked from the tally, trace or none: there the trace shows
//! in the steps past the window alone, by which a trial of a count is judged.

mod common;

use common::*;
use mag_by::{Backend, Change, CopyCount, Dtype, Graph, Mark, Place, Record, Runs};
use mag_mortar::{Pool, SHARE_STEPS, TRIAL_SHARE, TRIAL_STEPS};

/// A pool told its changes in turn, of a job whose part 0 is in copies.
struct Run {
    pool: Pool,
    job: String,
    /// The job's parts.
    parts: Vec<String>,
    at: f64,
    items: u64,
}

impl Run {
    /// `graph`'s job of 100000 items, on the device of `l`, where a step of `learn` takes 0.01 s
    /// and which no copy fits, and one of each of `members`, whose items take the seconds given.
    fn new(graph: Graph, members: &[(&str, f64)]) -> Run {
        let job = graph.job.name.clone();
        let parts = graph.parts.iter().map(|p| p.name.clone()).collect();
        let l = offer(device("l", 0), Backend::Cuda, 1, &[("learn", 0.01)]);
        let pool = Pool::new(vec![member("l", Owner)], vec![l]);
        let mut run = Run {
            pool,
            job,
            parts,
            at: 0.0,
            items: 0,
        };
        for &(name, seconds) in members {
            run.join(name, seconds);
        }
        run.apply(submit_items(graph, 100_000));
        run
    }

    fn apply(&mut self, change: Change) -> Record {
        self.at += 0.001;
        self.pool.apply(change, self.at).unwrap().clone()
    }

    fn join(&mut self, name: &str, seconds: f64) {
        self.apply(Change::Join {
            member: Some(member(name, Owner)),
            offer: offer(device(name, 0), Backend::Cuda, 2, &[("roll", seconds)]),
        });
    }

    fn leave(&mut self, name: &str) {
        self.apply(Change::Leave {
            device: device(name, 0),
        });
    }

    fn arranged(&self) -> u64 {
        self.pool.arranged(&self.job).unwrap()
    }

    /// The members its copies are on, one device each.
    fn copies(&self) -> Vec<String> {
        match &self.pool.arrangement(&self.job).unwrap().places[0] {
            Place::Copies(on) => on.iter().map(|d| d.member.clone()).collect(),
            place => panic!("not in copies: {place:?}"),
        }
    }

    /// Copy `copy` on `name`'s device ran the next item in `seconds`, and its result is in.
    fn item(&mut self, name: &str, copy: u32, seconds: f64, settled: bool) {
        let item = self.items;
        self.items += 1;
        self.at += seconds;
        self.apply(Change::Step {
            job: self.job.clone(),
            part: self.parts[0].clone(),
            item,
            device: device(name, 0),
            arrangement: self.arranged(),
            seconds,
            settled,
            copy,
            sent: 0,
            version: 0,
            seed: None,
            took: vec![],
        });
        for part in self.parts.clone() {
            self.apply(Change::Result {
                job: self.job.clone(),
                part,
                item,
                member: name.into(),
                hash: format!("sha256:{item:064x}"),
                dtype: Dtype::Bf16,
                shape: vec![1],
            });
        }
    }

    /// `name`'s copy tells its settled window and three steps after it, which take `seconds`, half
    /// of what the window's do.
    fn measured(&mut self, name: &str, seconds: f64) {
        for _ in 0..TRIAL_STEPS {
            self.item(name, 0, 2.0 * seconds, true);
        }
        for _ in 0..3 {
            self.item(name, 0, seconds, false);
        }
    }

    /// How many steps of `name`'s copy past its settled window the pool has counted.
    fn past(&self, name: &str) -> u64 {
        let shared = (self.pool).shared(&self.job, &self.parts[0], &device(name, 0), &[]);
        shared.iter().map(|s| s.count).sum()
    }

    /// The job's rate where it runs, measured: as a member that joins with a cost it knows little
    /// of has a copy there tried.
    fn rate(mut self) -> f64 {
        let mut offer = offer(device("tried", 0), Backend::Cuda, 2, &[("roll", 2.0)]);
        offer.costs[0].band = 10.0;
        let record = self.apply(Change::Join {
            member: Some(member("tried", Owner)),
            offer,
        });
        let moved = (record.candidates.iter().flat_map(|c| &c.moved))
            .find(|m| m.job == self.job)
            .expect("a move of the job is weighed");
        let trial = moved.trial_seconds.expect("the move is tried");
        TRIAL_SHARE * moved.items_left as f64 / trial
    }
}

/// The two jobs whose copies share the items: one of copies alone, and a loop, whose learner takes
/// eight a step.
fn jobs() -> [Graph; 2] {
    let copies = job(
        "map",
        1,
        vec![input("x", Owner)],
        vec![part("f", "roll", Mark::Replicable, 2)],
        vec![edge("x", Some("f")), edge("f", None)],
    );
    [copies, rollout_and_learn("rl", (8, 8), (2, 1))]
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
}

/// The counterpart, for the copies, of a learner's steps being counted through a move of them.
/// `a`'s copy measured at an item a second, `b` joins and is given a copy, and leaves: `a`'s stays
/// through both, and its figure with it.
#[test]
fn a_copy_that_stays_keeps_its_figure_as_others_come_and_go() {
    let measured = || {
        let mut run = Run::new(jobs()[0].clone(), &[("a", 2.0)]);
        assert_eq!(run.copies(), ["a"]);
        run.measured("a", 1.0);
        run
    };
    let rate = measured().rate();
    assert!(close(rate, 1.0), "{rate}");

    let joined = || {
        let mut run = measured();
        let began = run.arranged();
        run.join("b", 2.0);
        assert_eq!(run.copies(), ["a", "b"]);
        assert_ne!(run.arranged(), began);
        run
    };
    // One copy more, at its cost stated, half an item a second.
    let rate = joined().rate();
    assert!(close(rate, 1.0 + 0.5), "after a copy is added: {rate}");

    let mut run = joined();
    run.leave("b");
    assert_eq!(run.copies(), ["a"]);
    let rate = run.rate();
    assert!(close(rate, 1.0), "after a copy is lost: {rate}");
}

/// Under each arrangement a copy that stays settles a window again: those steps, the device waited
/// for at every part, are not counted as the member runs, and those after them are.
#[test]
fn a_copy_that_stays_settles_a_window_again_and_is_counted_on_after_it() {
    for graph in jobs() {
        let mut run = Run::new(graph, &[("a", 2.0)]);
        run.measured("a", 1.0);
        assert_eq!(run.past("a"), 3);
        run.join("b", 2.0);
        for _ in 0..TRIAL_STEPS {
            run.item("a", 0, 2.0, true);
        }
        assert_eq!(run.past("a"), 3, "{}", run.job);
        run.item("a", 0, 1.0, false);
        assert_eq!(run.past("a"), 4, "{}", run.job);
    }
}

/// A copy whose device leaves and joins again is another, begun again: what it told before is no
/// figure of it, while that of the copy that stayed is.
#[test]
fn a_copy_that_left_and_came_back_has_no_figure() {
    let mut run = Run::new(jobs()[0].clone(), &[("a", 2.0), ("b", 2.0)]);
    assert_eq!(run.copies(), ["a", "b"]);
    run.measured("a", 1.0);
    run.measured("b", 1.0);
    run.leave("b");
    run.join("b", 2.0);
    assert_eq!(run.copies(), ["a", "b"]);
    let rate = run.rate();
    assert!(close(rate, 1.0 + 0.5), "{rate}");
}

/// A member's program was started again, and its copy with it: the job's number changes, no part
/// moving, and each copy settles a window again. A learner, on a member that was not, settles none:
/// it runs on, and its steps are counted on.
#[test]
fn a_learner_s_steps_go_on_being_counted_as_a_copy_begins_again_where_it_is() {
    let mut run = Run::new(jobs()[1].clone(), &[("a", 2.0)]);
    run.measured("a", 1.0);
    let learns = |run: &mut Run, n: u64, settled: bool| {
        for item in 0..n {
            run.apply(Change::Step {
                job: "rl".into(),
                part: "learn".into(),
                item,
                device: device("l", 0),
                arrangement: run.arranged(),
                seconds: 0.01,
                settled,
                copy: 0,
                sent: 0,
                version: 0,
                seed: None,
                took: vec![],
            });
        }
        let shared = run.pool.shared("rl", "learn", &device("l", 0), &[]);
        shared.iter().map(|s| s.count).sum::<u64>()
    };
    assert_eq!(learns(&mut run, TRIAL_STEPS, true), 0);
    assert_eq!(learns(&mut run, 3, false), 3);
    let before = run.arranged();
    run.apply(Change::Differs {
        member: "a".into(),
        placed: vec![Runs {
            job: "rl".into(),
            submission: 1,
            arrangement: before,
            parts: vec!["rollout".into()],
        }],
        said: vec![],
    });
    assert_ne!(run.arranged(), before);
    assert_eq!(learns(&mut run, 1, false), 4);
    run.item("a", 0, 1.0, false);
    assert_eq!(run.past("a"), 3);
}

/// A count of `a`'s copies raised and gone back: `b`'s copy stayed through both, and keeps its
/// figure; `a`'s have none at the count they went back to but the device's own tally.
#[test]
fn a_count_gone_back_leaves_the_figures_of_copies_elsewhere() {
    let mut run = Run::new(jobs()[0].clone(), &[("a", 1.0), ("b", 2.0)]);
    // Eight GiB on `a`: more than one copy fits.
    run.apply(Change::Join {
        member: None,
        offer: offer(device("a", 0), Backend::Cuda, 8, &[("roll", 1.0)]),
    });
    assert_eq!(run.copies(), ["a", "b"]);
    run.measured("b", 1.0);
    for _ in 0..TRIAL_STEPS + SHARE_STEPS {
        run.item("a", 0, 1.0, true);
    }
    run.apply(Change::Tick);
    let raised = CopyCount {
        part: 0,
        device: device("a", 0),
        copies: 2,
    };
    let counts = |run: &Run| run.pool.arrangement("map").unwrap().counts.clone();
    assert_eq!(counts(&run), [raised]);
    // Each of two takes more than twice as long: the count goes back.
    let mut told = 0;
    while !counts(&run).is_empty() {
        run.item("a", told % 2, 2.5, true);
        told += 1;
        assert!(told <= 4 * (TRIAL_STEPS + SHARE_STEPS) as u32, "not back");
    }
    let rate = run.rate();
    assert!(close(rate, 1.0 + 1.0), "{rate}");
}
