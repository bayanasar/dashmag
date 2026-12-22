//! J6: a running job moved onto a device that joins, only when the seconds it saves on the items
//! it has left are more than the seconds its progress stops, the fetch of the weights the device's
//! member lacks and the steps run again; and moved on a join alone.

mod common;

use common::*;
use mag_by::{
    Backend, Blob, Change, Cost, Dtype, Graph, InputItems, Mark, Move, Moved, Pin, Place, Record,
};
use mag_mortar::{
    CROSSING_SECONDS, ESTIMATE_BAND, FETCH_BYTES_PER_SECOND, LEAST_FETCH_BYTES_PER_SECOND,
    MOST_SECONDS, Pool,
};

/// One item a second at the slow device, the time a test's changes are told at.
struct Run {
    pool: Pool,
    t: f64,
}

impl Run {
    /// A pool of the members `a`, `b`, `c` and `d`, with `a/0` alone in it, 0.1 s a step of `u`.
    fn new() -> Run {
        Run {
            pool: Pool::new(
                ["a", "b", "c", "d"]
                    .iter()
                    .map(|m| member(m, Owner))
                    .collect(),
                vec![offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.1)])],
            ),
            t: 0.0,
        }
    }

    fn apply(&mut self, change: Change) -> Record {
        self.t += 1.0;
        self.pool.apply(change, self.t).unwrap().clone()
    }

    /// `graph` arrives with `items` items, or with none handed in.
    fn submit(&mut self, graph: Graph, items: Option<u64>) -> Record {
        let items = items
            .map(|n| {
                vec![InputItems {
                    input: "x".into(),
                    dtype: Dtype::Bf16,
                    shape: vec![1],
                    items: (0..n).map(|i| format!("sha256:{i:04}")).collect(),
                }]
            })
            .unwrap_or_default();
        self.apply(Change::Submit {
            service: false,
            graph,
            stamp: Stamp::default(),
            items,
        })
    }

    /// `member` ran `part` of `job` on each of `items`, each step taking `seconds`.
    fn steps(&mut self, job: &str, part: &str, member: &str, items: std::ops::Range<u64>, s: f64) {
        for item in items {
            self.apply(Change::Step {
                job: job.into(),
                part: part.into(),
                item,
                device: mag_by::DeviceId {
                    member: member.into(),
                    index: 0,
                },
                arrangement: self.pool.arranged(job).unwrap_or(0),
                seconds: s,
                settled: true,
                copy: 0,
                sent: 0,
                version: 0,
                seed: None,
                took: vec![],
            });
        }
    }

    /// The results of `part` of `job` for each of `items`.
    fn results(&mut self, job: &str, part: &str, items: std::ops::Range<u64>) {
        for item in items {
            self.apply(Change::Result {
                job: job.into(),
                part: part.into(),
                item,
                member: "a".into(),
                hash: format!("sha256:r{item}"),
                dtype: Dtype::Bf16,
                shape: vec![1],
            });
        }
    }

    /// `member`'s device 0 joins, `costs` its seconds a step.
    fn join(&mut self, member: &str, costs: &[(&str, f64)]) -> Record {
        self.apply(Change::Join {
            member: None,
            offer: offer(device(member, 0), Backend::Cuda, 16, costs),
        })
    }

    fn places(&self, job: &str) -> Vec<Place> {
        self.pool.arrangement(job).unwrap().places.clone()
    }
}

fn on(member: &str) -> Place {
    Place::On(device(member, 0))
}

/// `map`: one atomic part `f` of the unit `u`, holding `weights` bytes of weights if any, from
/// the input `x` to the job's results.
fn map(weights: Option<u64>) -> Graph {
    let mut f = part("f", "u", Mark::Atomic, 1);
    f.weights = weights
        .map(|bytes| {
            vec![Blob {
                hash: "sha256:weights".into(),
                bytes,
                keep: Outside,
            }]
        })
        .unwrap_or_default();
    job(
        "map",
        1,
        vec![input("x", Outside)],
        vec![f],
        vec![edge("x", Some("f")), edge("f", None)],
    )
}

/// The candidates of `record` that move `job`, with its figures in each.
fn moving<'a>(record: &'a Record, job: &str) -> Vec<(usize, &'a Moved)> {
    record
        .candidates
        .iter()
        .enumerate()
        .filter_map(|(i, c)| c.moved.iter().find(|m| m.job == job).map(|m| (i, m)))
        .collect()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
}

/// The seconds an item an edge of [`edge`]'s bytes takes to cross between members.
fn crossing() -> f64 {
    (1 << 20) as f64 / FETCH_BYTES_PER_SECOND + CROSSING_SECONDS
}

/// Bytes that take `seconds` to fetch.
fn fetched_in(seconds: f64) -> u64 {
    (seconds * FETCH_BYTES_PER_SECOND) as u64
}

/// A step said under an arrangement before, by a runner its change stopped, is not in flight: its
/// output was dropped with its runner, and its item runs again under the arrangement now.
#[test]
fn a_step_said_under_another_arrangement_is_not_charged_to_run_again() {
    let mut run = Run::new();
    run.submit(map(Some(fetched_in(1.0))), Some(1000));
    let arranged = run.pool.arranged("map").unwrap();
    run.steps("map", "f", "a", 0..1, 0.1);
    run.apply(Change::Step {
        job: "map".into(),
        part: "f".into(),
        item: 1,
        device: mag_by::DeviceId {
            member: "a".into(),
            index: 0,
        },
        arrangement: arranged + 1,
        seconds: 0.1,
        settled: true,
        copy: 0,
        sent: 0,
        version: 0,
        seed: None,
        took: vec![],
    });
    let r = run.join("b", &[("u", 0.01)]);
    let m = &r.candidates[r.chosen.expect("the move is made")].moved[0];
    assert!(close(m.rerun_seconds, 0.1), "{m:?}");
}

#[test]
fn a_move_that_pays_is_made_and_its_cost_charged_once() {
    let mut run = Run::new();
    run.submit(map(Some(fetched_in(1.0))), Some(1000));
    assert_eq!(run.places("map"), [on("a")]);
    let arranged = run.pool.arranged("map").unwrap();
    // Item 0's step ran, and its result is not in: it runs again.
    run.steps("map", "f", "a", 0..1, 0.1);

    // Ten times as fast: 100 s left at 10 items a second, 10 s at 100, against a stop of 1.15 s:
    // the fetch, the step to run again and half the step in flight on a.
    let r = run.join("b", &[("u", 0.01)]);
    let chosen = r.chosen.expect("the move is made");
    let c = &r.candidates[chosen];
    assert_eq!(c.moves, [Move::Migrate]);
    assert_eq!(c.arrangements[0].job, "map");
    assert_eq!(c.arrangements[0].places, [on("b")]);
    let m = &c.moved[0];
    assert_eq!((m.job.as_str(), m.items_left), ("map", 1000));
    assert!(close(m.rate_now, 10.0) && close(m.rate, 100.0), "{m:?}");
    assert!(close(m.fetch_seconds, 1.0), "{m:?}");
    assert!(close(m.rerun_seconds, 0.1), "{m:?}");
    assert!(close(m.in_flight_seconds, 0.05), "{m:?}");
    assert_eq!(
        (m.crossing_begins_seconds, m.crossing_stops_seconds),
        (0.0, 0.0)
    );
    assert!(close(m.stop_seconds, 1.15), "{m:?}");
    assert!(close(m.stop_band_seconds, ESTIMATE_BAND + 0.05), "{m:?}");
    assert!(close(m.gain_seconds, 90.0), "{m:?}");
    // The costs' bands, 5% of each side's time.
    assert!(
        close(m.gain_band_seconds, 0.05 * 100.0 + 0.05 * 10.0),
        "{m:?}"
    );
    assert!(!m.overlaps());
    // Scored at its rate over what it has left, once: 1000 items in 11.15 s.
    let best = 1000.0 / 11.15 / 100.0;
    assert!(close(c.score.unwrap(), best), "{c:?}");
    assert_eq!(run.places("map"), [on("b")]);
    assert!(run.pool.arranged("map").unwrap() > arranged);
}

#[test]
fn a_job_near_its_end_is_not_moved() {
    let mut run = Run::new();
    run.submit(map(Some(fetched_in(1.0))), Some(1000));
    run.results("map", "f", 0..995);
    // Five items left: 0.5 s at 10 a second, 0.05 s at 100, against a fetch of 1 s and half
    // the step in flight.
    let r = run.join("b", &[("u", 0.01)]);
    let moves = moving(&r, "map");
    assert_eq!(moves.len(), 1);
    let (i, m) = moves[0];
    assert_eq!(m.items_left, 5);
    assert!(
        close(m.gain_seconds, 0.45) && close(m.stop_seconds, 1.05),
        "{m:?}"
    );
    assert_ne!(r.chosen, Some(i));
    assert_eq!(run.places("map"), [on("a")]);
}

#[test]
fn the_steps_to_run_again_are_charged() {
    // Twenty items left save 1.8 s on the faster device.
    for (stepped, moves) in [(20, false), (10, true)] {
        let mut run = Run::new();
        run.submit(map(None), Some(20));
        // Each item stepped and without a result runs again: 2 s, or 1 s.
        run.steps("map", "f", "a", 0..stepped, 0.1);
        let r = run.join("b", &[("u", 0.01)]);
        let (_, m) = moving(&r, "map")[0];
        assert!(close(m.rerun_seconds, stepped as f64 * 0.1), "{m:?}");
        assert!(close(m.fetch_seconds, 0.0), "{m:?}");
        assert_eq!(
            run.places("map") == [on("b")],
            moves,
            "{stepped} stepped: {m:?}"
        );
    }
}

#[test]
fn an_item_with_its_result_is_neither_left_nor_run_again() {
    let mut run = Run::new();
    run.submit(map(None), Some(20));
    run.steps("map", "f", "a", 0..20, 0.1);
    // Half of them in: ten left, 0.9 s saved, against 1 s of their steps.
    run.results("map", "f", 0..10);
    // A step said late, for an item whose result is in, is not run again.
    run.steps("map", "f", "a", 0..1, 0.1);
    let r = run.join("b", &[("u", 0.01)]);
    let (_, m) = moving(&r, "map")[0];
    assert_eq!(m.items_left, 10);
    assert!(close(m.rerun_seconds, 1.0), "{m:?}");
    assert_eq!(run.places("map"), [on("a")]);
}

#[test]
fn the_fetch_is_charged_unless_the_member_holds_the_weights() {
    // Fifty items left save 4.5 s; the weights take 8 s to fetch to a member without them.
    let mut run = Run::new();
    run.submit(map(Some(fetched_in(8.0))), Some(50));
    let r = run.join("b", &[("u", 0.01)]);
    let (_, m) = moving(&r, "map")[0];
    assert!(close(m.fetch_seconds, 8.0), "{m:?}");
    assert_eq!(run.places("map"), [on("a")]);

    // `b` ran a step of a part holding the same weights, for another job: it holds them.
    let mut run = Run::new();
    run.join("b", &[("u", 0.01)]);
    let mut warm = map(Some(fetched_in(8.0)));
    warm.job.name = "warm".into();
    warm.parts[0].pin = Some(Pin::Member("b".into()));
    run.submit(warm, Some(1));
    assert_eq!(run.places("warm"), [on("b")]);
    run.steps("warm", "f", "b", 0..1, 0.01);
    run.apply(Change::End { job: "warm".into() });
    run.apply(Change::Leave {
        device: device("b", 0),
    });
    run.submit(map(Some(fetched_in(8.0))), Some(50));
    assert_eq!(run.places("map"), [on("a")]);
    let r = run.join("b", &[("u", 0.01)]);
    let (_, m) = moving(&r, "map")[0];
    assert!(close(m.fetch_seconds, 0.0), "{m:?}");
    assert_eq!(run.places("map"), [on("b")]);

    // Unless it said it dropped them.
    let mut run = Run::new();
    run.join("b", &[("u", 0.01)]);
    let mut warm = map(Some(fetched_in(8.0)));
    warm.job.name = "warm".into();
    warm.parts[0].pin = Some(Pin::Member("b".into()));
    run.submit(warm, Some(1));
    run.steps("warm", "f", "b", 0..1, 0.01);
    run.apply(Change::End { job: "warm".into() });
    run.apply(Change::Dropped {
        member: "b".into(),
        trust: Outside,
        blobs: vec!["sha256:weights".into()],
    });
    run.apply(Change::Leave {
        device: device("b", 0),
    });
    run.submit(map(Some(fetched_in(8.0))), Some(50));
    let r = run.join("b", &[("u", 0.01)]);
    let (_, m) = moving(&r, "map")[0];
    assert!(close(m.fetch_seconds, 8.0), "{m:?}");
    assert_eq!(run.places("map"), [on("a")]);
}

/// A blob of weights `hash`, of `bytes` bytes.
fn weights(hash: &str, bytes: u64) -> Blob {
    Blob {
        hash: hash.into(),
        bytes,
        keep: Outside,
    }
}

/// The candidate of `record` that places `job`'s parts at `places`, with its figures for `job`.
fn placing<'a>(record: &'a Record, job: &str, places: &[Place]) -> &'a Moved {
    let c = record
        .candidates
        .iter()
        .find(|c| {
            c.arrangements
                .iter()
                .any(|a| a.job == job && a.places == places)
        })
        .unwrap_or_else(|| panic!("no candidate places {job} at {places:?}: {record:#?}"));
    c.moved.iter().find(|m| m.job == job).unwrap()
}

#[test]
fn a_blob_two_parts_hold_is_fetched_once_to_a_member() {
    let mut run = Run::new();
    run.pool = Pool::new(
        vec![member("a", Owner), member("b", Owner)],
        vec![offer(
            device("a", 0),
            Backend::Cuda,
            16,
            &[("u", 0.1), ("v", 0.1)],
        )],
    );
    let mut f = part("f", "u", Mark::Atomic, 1);
    let mut g = part("g", "v", Mark::Atomic, 1);
    f.weights = vec![weights("sha256:shared", fetched_in(1.0))];
    g.weights = vec![weights("sha256:shared", fetched_in(1.0))];
    let pair = job(
        "pair",
        1,
        vec![input("x", Outside)],
        vec![f, g],
        vec![edge("x", Some("f")), edge("f", Some("g")), edge("g", None)],
    );
    run.submit(pair, Some(1000));
    assert_eq!(run.places("pair"), [on("a"), on("a")]);
    let r = run.join("b", &[("u", 0.01), ("v", 0.01)]);
    let m = placing(&r, "pair", &[on("b"), on("b")]);
    assert!(close(m.fetch_seconds, 1.0), "{m:?}");
    assert_eq!(run.places("pair"), [on("b"), on("b")]);
}

#[test]
fn a_part_that_stays_is_charged_no_fetch() {
    // `f` on `a` and `g` on `b`, neither having run a step: `b` does not hold `g`'s weights.
    let mut run = Run::new();
    run.pool = Pool::new(
        vec![member("a", Owner), member("b", Owner), member("c", Owner)],
        vec![
            offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.2), ("v", 1.0)]),
            offer(device("b", 0), Backend::Cuda, 16, &[("u", 1.0), ("v", 0.1)]),
        ],
    );
    let mut f = part("f", "u", Mark::Atomic, 1);
    let mut g = part("g", "v", Mark::Atomic, 1);
    f.weights = vec![weights("sha256:f", fetched_in(1.0))];
    g.weights = vec![weights("sha256:g", fetched_in(4.0))];
    let two = job(
        "two",
        1,
        vec![input("x", Outside)],
        vec![f, g],
        vec![edge("x", Some("f")), edge("f", Some("g")), edge("g", None)],
    );
    run.submit(two, Some(1000));
    assert_eq!(run.places("two"), [on("a"), on("b")]);
    // `f` alone onto `c`: its weights are fetched, and `g`'s stay where they are.
    let r = run.join("c", &[("u", 0.01), ("v", 1.0)]);
    let m = placing(&r, "two", &[on("c"), on("b")]);
    assert!(close(m.fetch_seconds, 1.0), "{m:?}");
    assert_eq!(run.places("two"), [on("c"), on("b")]);
}

/// A part that stays where it is as another part of its job moves begins again all the same: it
/// shares no items, so what it holds of one came from the runner that is gone. Its steps on items
/// without a result are charged with those of the part that moves, and once: they are no steps of
/// the arrangement after.
#[test]
fn the_steps_of_a_part_that_stays_run_again_as_another_part_moves() {
    let mut run = Run::new();
    run.pool = Pool::new(
        vec![member("a", Owner), member("b", Owner), member("c", Owner)],
        vec![
            offer(device("a", 0), Backend::Cuda, 16, &[("u", 0.4), ("v", 4.0)]),
            offer(device("b", 0), Backend::Cuda, 16, &[("u", 4.0), ("v", 0.1)]),
        ],
    );
    let two = job(
        "two",
        1,
        vec![input("x", Outside)],
        vec![
            part("f", "u", Mark::Atomic, 1),
            part("g", "v", Mark::Atomic, 1),
        ],
        vec![edge("x", Some("f")), edge("f", Some("g")), edge("g", None)],
    );
    run.submit(two, Some(1000));
    assert_eq!(run.places("two"), [on("a"), on("b")]);
    run.steps("two", "f", "a", 0..3, 0.4);
    run.steps("two", "g", "b", 0..2, 0.1);
    let r = run.join("c", &[("u", 0.2), ("v", 4.0)]);
    let m = placing(&r, "two", &[on("c"), on("b")]);
    assert!(close(m.rerun_seconds, 3.0 * 0.4 + 2.0 * 0.1), "{m:?}");
    assert_eq!(run.places("two"), [on("c"), on("b")]);
    let r = run.join("d", &[("u", 0.05), ("v", 4.0)]);
    let m = placing(&r, "two", &[on("d"), on("b")]);
    assert_eq!(m.rerun_seconds, 0.0, "{m:?}");
}

#[test]
fn the_step_in_flight_on_each_member_is_charged_and_an_edge_that_stops_crossing_credited() {
    // `f` and `g` on `a`, `h` on `b`, as fast as each other.
    let mut run = Run::new();
    run.pool = Pool::new(
        vec![member("a", Owner), member("b", Owner), member("c", Owner)],
        vec![
            offer(
                device("a", 0),
                Backend::Cuda,
                16,
                &[("u", 0.2), ("v", 0.1), ("w", 1.0)],
            ),
            offer(
                device("b", 0),
                Backend::Cuda,
                16,
                &[("u", 1.0), ("v", 1.0), ("w", 0.3)],
            ),
        ],
    );
    let three = job(
        "three",
        1,
        vec![input("x", Outside)],
        vec![
            part("f", "u", Mark::Atomic, 1),
            part("g", "v", Mark::Atomic, 1),
            part("h", "w", Mark::Atomic, 1),
        ],
        vec![
            edge("x", Some("f")),
            edge("f", Some("g")),
            edge("g", Some("h")),
            edge("h", None),
        ],
    );
    run.submit(three, Some(1000));
    assert_eq!(run.places("three"), [on("a"), on("a"), on("b")]);
    let r = run.join("c", &[("u", 0.01), ("v", 0.01), ("w", 0.01)]);
    let c = &r.candidates[r.chosen.expect("the move is made")];
    let m = &c.moved[0];
    assert_eq!(c.arrangements[0].places, [on("c"), on("c"), on("c")]);
    // Half a step of `f` on `a`, the costlier there, and half a step of `h` on `b`.
    assert!(close(m.in_flight_seconds, 0.1 + 0.15), "{m:?}");
    assert!(close(m.stop_seconds, 0.25), "{m:?}");
    assert!(close(m.stop_band_seconds, 0.25), "{m:?}");
    // The edge from `g` to `h` stops crossing: timed now, where it crosses, 0.3 s an item and
    // its crossing against the 0.03 s the model gives `c`.
    assert_eq!(m.crossing_begins_seconds, 0.0);
    assert!(close(m.crossing_stops_seconds, crossing()), "{m:?}");
    let scale = 0.3 / (0.3 + crossing());
    assert!(close(m.rate, (0.3 + crossing()) / 0.3 / 0.03), "{m:?}");
    // The gain's band: 5% of 300 s now, and of the 30 s the model gives `c`, and all of the
    // edge's seconds, an estimate, both scaled as the rate is.
    assert!(
        close(
            m.gain_band_seconds,
            0.05 * 300.0 + scale * (0.05 * 30.0 + 1000.0 * crossing())
        ),
        "{m:?}"
    );
    assert!(
        close(
            c.score.unwrap(),
            1000.0 / (0.25 + 1000.0 * 0.03 * scale) * 0.03
        ),
        "{c:?}"
    );
    assert_eq!(run.places("three"), [on("c"), on("c"), on("c")]);
}

/// `pair`: `f` of `u` on `a` and `g` of `v` on `b`, 1.1 ms a step each, an edge of `bytes` from
/// `f` to `g`; and `c` joining at `seconds` a step of each.
fn reunited(bytes: u64, seconds: f64) -> Record {
    let mut run = Run::new();
    run.pool = Pool::new(
        vec![member("a", Owner), member("b", Owner), member("c", Owner)],
        vec![
            offer(
                device("a", 0),
                Backend::Cuda,
                16,
                &[("u", 0.0011), ("v", 1.0)],
            ),
            offer(
                device("b", 0),
                Backend::Cuda,
                16,
                &[("u", 1.0), ("v", 0.0011)],
            ),
        ],
    );
    let mut between = edge("f", Some("g"));
    between.bytes = bytes;
    let pair = job(
        "pair",
        1,
        vec![input("x", Outside)],
        vec![
            part("f", "u", Mark::Atomic, 1),
            part("g", "v", Mark::Atomic, 1),
        ],
        vec![edge("x", Some("f")), between, edge("g", None)],
    );
    run.submit(pair, Some(1000));
    assert_eq!(run.places("pair"), [on("a"), on("b")]);
    let r = run.join("c", &[("u", seconds), ("v", seconds)]);
    let chosen = r.chosen.map(|c| &r.candidates[c]);
    assert_eq!(
        chosen.map(|c| &c.arrangements[0].places[..]),
        Some(&[on("c"), on("c")][..]),
        "{r:#?}"
    );
    r
}

#[test]
fn two_parts_reunited_gain_the_edge_they_crossed_timed_where_it_crossed() {
    // 1.1 ms an item in the model now and on `c`, across an edge of 1 ms now: 2.1 ms against
    // 1.1 ms, 1.9 times as fast, and not the 10 times a credit off the candidate's side gave.
    let r = reunited(0, 0.00055);
    let m = &r.candidates[r.chosen.unwrap()].moved[0];
    assert_eq!(m.crossing_begins_seconds, 0.0);
    assert!(close(m.crossing_stops_seconds, CROSSING_SECONDS), "{m:?}");
    assert!(close(m.rate / m.rate_now, 2.1 / 1.1), "{m:?}");
}

#[test]
fn an_edge_stopping_to_cross_longer_than_the_models_seconds_gives_a_finite_rate() {
    // An edge of 1 MiB, 9.4 ms an item now, against the 0.5 ms the model gives `c`: the rate is
    // (1.1 + 9.4) / 0.5 times the rate now, finite, and the move is made.
    let r = reunited(1 << 20, 0.00025);
    let m = &r.candidates[r.chosen.unwrap()].moved[0];
    assert!(crossing() > 0.0005);
    assert!(close(m.crossing_stops_seconds, crossing()), "{m:?}");
    assert!(m.rate.is_finite(), "{m:?}");
    assert!(
        close(m.rate / m.rate_now, (0.0011 + crossing()) / 0.0005),
        "{m:?}"
    );
}

#[test]
fn a_job_with_no_known_end_is_not_moved() {
    let mut run = Run::new();
    // Handed in no items, as a service would be: the pool does not know what it has left.
    run.submit(map(None), None);
    let r = run.join("b", &[("u", 0.01)]);
    assert!(moving(&r, "map").is_empty(), "{r:#?}");
    assert!(r.candidates.iter().all(|c| c.moved.is_empty()));
    assert_eq!(run.places("map"), [on("a")]);
}

#[test]
fn a_running_job_moves_on_a_join_alone_and_onto_the_device_that_joined() {
    let mut run = Run::new();
    // A device of `d` that holds nothing, to leave later.
    run.join("d", &[("u", 1.0)]);
    run.submit(map(None), Some(1000));
    assert_eq!(run.places("map"), [on("a")]);
    // 95 s of steps to run again, against 90 s saved: `b` joins, and the job stays.
    run.steps("map", "f", "a", 0..950, 0.1);
    let r = run.join("b", &[("u", 0.01)]);
    assert_eq!(moving(&r, "map").len(), 1);
    assert_eq!(run.places("map"), [on("a")]);

    // Their results in, a move to `b` would now pay; but no change other than a join moves it.
    run.results("map", "f", 0..950);
    let other = job(
        "other",
        1,
        vec![],
        vec![pinned(
            part("p", "u", Mark::Atomic, 1),
            Pin::Member("d".into()),
        )],
        vec![],
    );
    for r in [
        run.submit(other, None),
        run.apply(Change::End {
            job: "other".into(),
        }),
        run.apply(Change::Report {
            member: member("c", Owner),
        }),
        run.apply(Change::Leave {
            device: device("d", 0),
        }),
    ] {
        assert!(moving(&r, "map").is_empty(), "{r:#?}");
        assert_eq!(run.places("map"), [on("a")]);
    }
    // A slower device joining: the job is not moved onto `b`, which did not join now.
    let r = run.join("c", &[("u", 0.2)]);
    assert!(
        moving(&r, "map")
            .iter()
            .all(|(i, _)| r.candidates[*i].arrangements[0].places == [on("c")]),
        "{r:#?}"
    );
    assert_eq!(run.places("map"), [on("a")]);
}

#[test]
fn steps_run_before_the_job_last_moved_are_not_charged_again() {
    let mut run = Run::new();
    run.submit(map(None), Some(1000));
    // 50 s of steps to run again, against 90 s saved on `b`: it moves.
    run.steps("map", "f", "a", 0..500, 0.1);
    run.join("b", &[("u", 0.01)]);
    assert_eq!(run.places("map"), [on("b")]);
    // Twice as fast again saves 5 s, and the steps on `a` ran again already.
    let r = run.join("c", &[("u", 0.005)]);
    let (_, m) = moving(&r, "map")[0];
    assert!(close(m.rerun_seconds, 0.0), "{m:?}");
    assert_eq!(run.places("map"), [on("c")]);
}

#[test]
fn a_group_alone_moves_and_a_copy_added_is_a_spread() {
    // Two atomic parts: `b` is fast at `u` and slow at `v`, so only `f` moves.
    let mut run = Run::new();
    run.pool = Pool::new(
        vec![member("a", Owner), member("b", Owner)],
        vec![offer(
            device("a", 0),
            Backend::Cuda,
            16,
            &[("u", 0.1), ("v", 0.01)],
        )],
    );
    let two = job(
        "two",
        1,
        vec![input("x", Outside)],
        vec![
            part("f", "u", Mark::Atomic, 1),
            part("g", "v", Mark::Atomic, 1),
        ],
        vec![edge("x", Some("f")), edge("f", Some("g")), edge("g", None)],
    );
    run.submit(two, Some(1000));
    let r = run.join("b", &[("u", 0.01), ("v", 1.0)]);
    let c = &r.candidates[r.chosen.unwrap()];
    assert_eq!(c.moves, [Move::Migrate]);
    assert_eq!(run.places("two"), [on("b"), on("a")]);
    // The edge from `f` to `g` begins to cross, and is charged an item.
    let m = &c.moved[0];
    assert!(close(m.crossing_begins_seconds, crossing()), "{m:?}");
    assert_eq!(m.crossing_stops_seconds, 0.0);
    assert!(close(m.rate, 1.0 / (0.01 + crossing())), "{m:?}");
    // The gain's band: 5% of 110 s now and of the 10 s the model gives, and all of the edge's.
    assert!(
        close(
            m.gain_band_seconds,
            0.05 * 110.0 + 0.05 * 10.0 + 1000.0 * crossing()
        ),
        "{m:?}"
    );

    // A replicable part: a copy on `b` besides `a`'s.
    let mut run = Run::new();
    let mut copies = map(None);
    copies.parts[0].mark = Mark::Replicable;
    run.submit(copies, Some(1000));
    assert_eq!(run.places("map"), [Place::Copies(vec![device("a", 0)])]);
    let r = run.join("b", &[("u", 0.01)]);
    let c = &r.candidates[r.chosen.unwrap()];
    assert_eq!(c.moves, [Move::Spread]);
    assert_eq!(
        run.places("map"),
        [Place::Copies(vec![device("a", 0), device("b", 0)])]
    );
}

#[test]
fn a_group_whose_unit_the_joined_member_does_not_carry_is_not_weighed_onto_it() {
    // Three atomic parts, each of its own unit, slow on `a`. `b` joins, fast at each, but its
    // member does not carry `w`: `h` is kept off `b`, and only `f` and `g` are weighed onto it,
    // 2^2 - 1 = 3 ways, and staying, 4 candidates. (Loop 9 weighed `h` onto it as well: 2^3 - 1
    // = 7 ways and 8 candidates, as run, the 4 holding `h` removed for the unit, and chose the
    // same.)
    let mut b = member("b", Owner);
    b.units = Some(vec![unit("u"), unit("v")]);
    let mut run = Run::new();
    run.pool = Pool::new(
        vec![member("a", Owner), b],
        vec![offer(
            device("a", 0),
            Backend::Cuda,
            16,
            &[("u", 0.1), ("v", 0.1), ("w", 0.1)],
        )],
    );
    let three = job(
        "three",
        1,
        vec![input("x", Outside)],
        vec![
            part("f", "u", Mark::Atomic, 1),
            part("g", "v", Mark::Atomic, 1),
            part("h", "w", Mark::Atomic, 1),
        ],
        vec![
            edge("x", Some("f")),
            edge("f", Some("g")),
            edge("g", Some("h")),
            edge("h", None),
        ],
    );
    let r = run.submit(three, Some(1000));
    assert!(r.kept_off.is_empty());
    let r = run.join("b", &[("u", 0.01), ("v", 0.01), ("w", 0.01)]);
    assert_eq!(r.candidates.len(), 4, "{r:#?}");
    assert!(r.candidates.iter().all(|c| c.removed.is_none()));
    assert_eq!(
        r.kept_off["three"],
        [mag_by::Removal::Unit {
            part: "h".into(),
            device: device("b", 0)
        }]
    );
    let c = &r.candidates[r.chosen.unwrap()];
    assert_eq!(c.moves, [Move::Migrate]);
    assert_eq!(run.places("three"), [on("b"), on("b"), on("a")]);
}

#[test]
fn a_rate_estimated_has_a_wide_band_and_overlapping_bands_are_recorded() {
    let estimated = |seconds: f64| Cost {
        unit: unit("u"),
        seconds_per_step: seconds,
        band: ESTIMATE_BAND,
        estimate: true,
    };
    // 25 items left: 2.25 s saved, if `b`'s estimate holds, against 1.15 s stopped.
    let mut run = Run::new();
    run.submit(map(Some(fetched_in(1.0))), Some(25));
    run.steps("map", "f", "a", 0..1, 0.1);
    let mut b = offer(device("b", 0), Backend::Cuda, 16, &[]);
    b.costs = vec![estimated(0.01)];
    let r = run.apply(Change::Join {
        member: None,
        offer: b,
    });
    let (i, m) = moving(&r, "map")[0];
    // 5% of 2.5 s now, all of 0.25 s on `b`.
    assert!(close(m.gain_band_seconds, 0.05 * 2.5 + 0.25), "{m:?}");
    assert!(m.overlaps(), "{m:?}");
    // Tried only if two stops are within 5% of its 2.5 s left: they are not, and it stays
    // (`tests/probe.rs` tries one).
    assert!(close(m.trial_seconds.unwrap(), 0.125), "{m:?}");
    assert_eq!(
        r.candidates[i].removed,
        Some(mag_by::Removal::Trial { job: "map".into() })
    );
    assert_eq!(run.places("map"), [on("a")]);

    // A device that states no cost for the unit is taken at the slowest measured, estimated,
    // and the job does not move to it.
    let mut run = Run::new();
    run.submit(map(None), Some(1000));
    let r = run.join("b", &[]);
    let (_, m) = moving(&r, "map")[0];
    assert!(
        close(m.rate, m.rate_now) && m.gain_band_seconds >= 100.0,
        "{m:?}"
    );
    assert_eq!(run.places("map"), [on("a")]);
}

#[test]
fn a_pool_that_moved_a_running_job_replays_from_its_lines() {
    let mut run = Run::new();
    run.submit(map(Some(fetched_in(1.0))), Some(1000));
    run.steps("map", "f", "a", 0..3, 0.1);
    run.results("map", "f", 0..2);
    run.join("b", &[("u", 0.01)]);
    assert_eq!(run.places("map"), [on("b")]);
    let lines = run.pool.ledger().to_lines();
    let read = mag_by::Ledger::from_lines(&lines).unwrap();
    let again = Pool::replay(&read.ledger).unwrap();
    assert_eq!(again.ledger(), run.pool.ledger());
    assert_eq!(again.arranged("map"), run.pool.arranged("map"));
}

#[test]
fn a_move_is_priced_at_the_fetch_rate_its_member_states() {
    // 1000 items at 10 a second where they run, 100 on `b`: 90 s saved. The weights, 500 MB, take
    // 4 s at the estimate, and 179 s at the 2.8 MB/s a member fetched at through a relay.
    let joined = |rate: Option<f64>| {
        let mut run = Run::new();
        run.submit(map(Some(fetched_in(4.0))), Some(1000));
        run.steps("map", "f", "a", 0..1, 0.1);
        let r = run.apply(Change::Join {
            member: Some(mag_by::Member {
                fetch_bytes_per_second: rate,
                ..member("b", Owner)
            }),
            offer: offer(device("b", 0), Backend::Cuda, 16, &[("u", 0.01)]),
        });
        (run, r)
    };
    let rate = |member: &str, bytes_per_second: f64, stated: bool| mag_by::FetchRate {
        member: member.into(),
        bytes_per_second,
        stated,
    };

    // Stating none, `b` is priced at the estimate, and the move is made.
    let (run, r) = joined(None);
    let m = placing(&r, "map", &[on("b")]);
    assert!(close(m.fetch_seconds, 4.0), "{m:?}");
    assert_eq!(m.fetch_rates, [rate("b", FETCH_BYTES_PER_SECOND, false)]);
    assert_eq!(run.places("map"), [on("b")]);

    // Stating 2.8 MB/s, it is priced at that: the move costs more than it saves, and is not made.
    let (run, r) = joined(Some(2.8e6));
    let m = placing(&r, "map", &[on("b")]);
    assert!(
        close(m.fetch_seconds, fetched_in(4.0) as f64 / 2.8e6),
        "{m:?}"
    );
    assert_eq!(m.fetch_rates, [rate("b", 2.8e6, true)]);
    assert!(m.stop_seconds > m.gain_seconds, "{m:?}");
    assert_eq!(run.places("map"), [on("a")]);

    // A rate not above 0, or not finite, is taken as none stated.
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let (run, r) = joined(Some(bad));
        let m = placing(&r, "map", &[on("b")]);
        assert_eq!(m.fetch_rates, [rate("b", FETCH_BYTES_PER_SECOND, false)]);
        assert_eq!(run.places("map"), [on("b")]);
    }
}

/// A figure a member says that is finite, and that a sum or a quotient of it is not, is held to
/// its bound: the move weighed by it is priced in finite figures, and the ledger is read back.
/// One figure not finite is written as `null`, and its reader refuses every line for it.
#[test]
fn a_figure_a_member_says_past_its_bound_leaves_the_ledger_readable() {
    // Nine steps of `seconds` on `a`; then `b` joins, its member stating `rate`, its offer `cost`.
    let joined = |seconds: f64, rate: Option<f64>, cost: (f64, f64)| {
        let mut run = Run::new();
        run.submit(map(Some(fetched_in(4.0))), Some(1000));
        run.steps("map", "f", "a", 0..9, seconds);
        let mut offer = offer(device("b", 0), Backend::Cuda, 16, &[("u", cost.0)]);
        offer.costs[0].band = cost.1;
        let r = run.apply(Change::Join {
            member: Some(mag_by::Member {
                fetch_bytes_per_second: rate,
                ..member("b", Owner)
            }),
            offer,
        });
        let lines = run.pool.ledger().to_lines();
        let read = mag_by::Ledger::from_lines(&lines);
        let said = format!("{seconds:e} s, {rate:?}, {cost:?}");
        match read {
            Ok(read) => assert_eq!(&read.ledger, run.pool.ledger(), "{said}"),
            Err(e) => panic!("{said}: the ledger is not read back: {e}"),
        }
        placing(&r, "map", &[on("b")]).clone()
    };
    let usual = (0.01, 0.05);
    let m = joined(1e308, None, usual);
    assert!(close(m.rerun_seconds, 9.0 * MOST_SECONDS), "{m:?}");
    assert_eq!(joined(-1e308, None, usual).rerun_seconds, 0.0);
    let m = joined(0.1, Some(1e-303), usual);
    assert_eq!(
        m.fetch_rates[0].bytes_per_second,
        LEAST_FETCH_BYTES_PER_SECOND
    );
    assert!(m.fetch_rates[0].stated, "{m:?}");
    assert!(close(m.fetch_seconds, fetched_in(4.0) as f64), "{m:?}");
    joined(0.1, None, (1e308, 0.05));
    joined(0.1, None, (0.01, 1e308));
    joined(1e308, Some(1e-303), (1e308, 1e308));
    // `b` states no cost of the unit: estimated as the slowest another device states, `c`'s.
    let mut run = Run::new();
    run.submit(map(None), Some(1000));
    run.steps("map", "f", "a", 0..1, 0.1);
    run.join("c", &[("u", 1e308)]);
    let r = run.join("b", &[]);
    placing(&r, "map", &[on("b")]);
    let read = mag_by::Ledger::from_lines(&run.pool.ledger().to_lines()).unwrap();
    assert_eq!(&read.ledger, run.pool.ledger());
}

#[test]
fn an_edge_is_priced_at_the_rate_of_the_member_that_takes_its_tensors() {
    // `f` on `a` sends `g` on `b` an edge of 1 MiB an item; `c` joining takes both, and the edge
    // stops crossing. It crosses to `b`, so it is timed at the rate `b` states, if it states one.
    for (stated, bytes_per_second) in [(None, FETCH_BYTES_PER_SECOND), (Some(2.8e6), 2.8e6)] {
        let mut run = Run::new();
        let b = mag_by::Member {
            fetch_bytes_per_second: stated,
            ..member("b", Owner)
        };
        run.pool = Pool::new(
            vec![member("a", Owner), b, member("c", Owner)],
            vec![
                offer(
                    device("a", 0),
                    Backend::Cuda,
                    16,
                    &[("u", 0.0011), ("v", 1.0)],
                ),
                offer(
                    device("b", 0),
                    Backend::Cuda,
                    16,
                    &[("u", 1.0), ("v", 0.0011)],
                ),
            ],
        );
        let mut between = edge("f", Some("g"));
        between.bytes = 1 << 20;
        let pair = job(
            "pair",
            1,
            vec![input("x", Outside)],
            vec![
                part("f", "u", Mark::Atomic, 1),
                part("g", "v", Mark::Atomic, 1),
            ],
            vec![edge("x", Some("f")), between, edge("g", None)],
        );
        run.submit(pair, Some(1000));
        assert_eq!(run.places("pair"), [on("a"), on("b")]);
        let r = run.join("c", &[("u", 0.00025), ("v", 0.00025)]);
        let m = placing(&r, "pair", &[on("c"), on("c")]);
        let want = (1 << 20) as f64 / bytes_per_second + CROSSING_SECONDS;
        assert!(close(m.crossing_stops_seconds, want), "{m:?}");
        assert_eq!(
            m.fetch_rates,
            [mag_by::FetchRate {
                member: "b".into(),
                bytes_per_second,
                stated: stated.is_some(),
            }]
        );
    }
}

#[test]
fn an_edge_to_a_part_moved_onto_a_member_is_priced_at_that_member_s_rate() {
    // `f` and `g` on `a` share an edge of 1 MiB an item. `g` reads what `f` makes, so though it is
    // marked replicable it is placed on one device. The candidate moving `g` onto `b` as `b` joins
    // makes the edge begin to cross, and its tensors go to `b`: it is timed at `b`'s rate, 2.8
    // MB/s, not `a`'s, 1 GB/s.
    let mut run = Run::new();
    let stating = |name: &str, rate: f64| mag_by::Member {
        fetch_bytes_per_second: Some(rate),
        ..member(name, Owner)
    };
    run.pool = Pool::new(
        vec![stating("a", 1e9), stating("b", 2.8e6)],
        vec![offer(
            device("a", 0),
            Backend::Cuda,
            16,
            &[("u", 0.001), ("v", 0.001)],
        )],
    );
    let mut between = edge("f", Some("g"));
    between.bytes = 1 << 20;
    let pair = job(
        "pair",
        1,
        vec![input("x", Outside)],
        vec![
            part("f", "u", Mark::Atomic, 1),
            part("g", "v", Mark::Replicable, 1),
        ],
        vec![edge("x", Some("f")), between, edge("g", None)],
    );
    run.submit(pair, Some(1000));
    assert_eq!(run.places("pair"), [on("a"), on("a")]);
    let r = run.join("b", &[("v", 0.001)]);
    let m = placing(&r, "pair", &[on("a"), on("b")]);
    let want = (1 << 20) as f64 / 2.8e6 + CROSSING_SECONDS;
    assert!(close(m.crossing_begins_seconds, want), "{m:?}");
}

#[test]
fn a_move_with_nothing_to_fetch_or_run_again_records_both_as_zero() {
    // No weights, `b` holds every unit, and no step has run: the move fetches nothing and runs
    // nothing again, and its record says 0.0 for each, not the -0.0 an empty sum of floats gives.
    let mut run = Run::new();
    run.submit(map(None), Some(1000));
    let r = run.join("b", &[("u", 0.01)]);
    let m = placing(&r, "map", &[on("b")]);
    for (what, seconds) in [("fetch", m.fetch_seconds), ("rerun", m.rerun_seconds)] {
        assert!(
            seconds == 0.0 && seconds.is_sign_positive(),
            "{what}: {m:?}"
        );
    }
    let lines = run.pool.ledger().to_lines();
    let line = lines
        .lines()
        .rev()
        .find(|l| l.contains("\"fetch_seconds\""))
        .expect("the join's record");
    for key in ["fetch_seconds", "rerun_seconds"] {
        assert!(line.contains(&format!("\"{key}\":0.0")), "{key}: {line}");
    }
}

#[test]
fn a_rate_a_joined_member_reports_moves_nothing_and_prices_the_moves_weighed_after_it() {
    // `b` holds a slow device, and the job stays on `a`; then `b` says the rate it fetches at,
    // as a member joined does after a round of fetches (`Control::FetchRate`), once or twice,
    // and a fast device of it joins: 90 s saved there, against the weights' 500 MB fetched at
    // the rate `b` said last.
    let reported = |rates: &[f64]| {
        let mut run = Run::new();
        run.submit(map(Some(fetched_in(4.0))), Some(1000));
        run.steps("map", "f", "a", 0..1, 0.1);
        run.join("b", &[("u", 1.0)]);
        assert_eq!(run.places("map"), [on("a")]);
        for &rate in rates {
            let r = run.apply(Change::Report {
                member: mag_by::Member {
                    fetch_bytes_per_second: Some(rate),
                    ..member("b", Owner)
                },
            });
            // A report weighs no move of the running job, as a join does.
            assert_eq!(r.event, mag_by::Event::Reported { member: "b".into() });
            assert!(moving(&r, "map").is_empty(), "{r:#?}");
            assert_eq!(run.places("map"), [on("a")]);
        }
        let fast = Place::On(device("b", 1));
        let r = run.apply(Change::Join {
            member: None,
            offer: offer(device("b", 1), Backend::Cuda, 16, &[("u", 0.01)]),
        });
        let m = placing(&r, "map", std::slice::from_ref(&fast)).clone();
        (run.places("map"), m, fast)
    };
    let rate = |bytes_per_second: f64, stated: bool| mag_by::FetchRate {
        member: "b".into(),
        bytes_per_second,
        stated,
    };

    // No report: the move is priced at the estimate, and made.
    let (places, m, fast) = reported(&[]);
    assert_eq!(m.fetch_rates, [rate(FETCH_BYTES_PER_SECOND, false)]);
    assert_eq!(places, [fast]);

    // Reported at 2.8 MB/s: the fetch takes 179 s, more than the move saves, and it is not made.
    let (places, m, _) = reported(&[2.8e6]);
    assert_eq!(m.fetch_rates, [rate(2.8e6, true)]);
    assert!(
        close(m.fetch_seconds, fetched_in(4.0) as f64 / 2.8e6),
        "{m:?}"
    );
    assert!(m.stop_seconds > m.gain_seconds, "{m:?}");
    assert_eq!(places, [on("a")]);

    // Reported again, at 16 MB/s: the later report stands, the fetch takes 31 s, and it is made.
    let (places, m, fast) = reported(&[2.8e6, 16e6]);
    assert_eq!(m.fetch_rates, [rate(16e6, true)]);
    assert!(m.gain_seconds > m.stop_seconds, "{m:?}");
    assert_eq!(places, [fast]);
}

#[test]
fn a_join_keeps_a_running_job_s_reasons_for_the_other_devices() {
    // `p`, pinned to CUDA, is kept off the ROCm device `a` and runs on `b`. `c`, CUDA and
    // faster, joins and takes it; the job's reasons are still the pin on `a`, unchanged, so not
    // written, where the join's own device alone would have given none.
    let mut run = Run::new();
    run.pool = Pool::new(
        vec![member("a", Owner), member("b", Owner), member("c", Owner)],
        vec![
            offer(device("a", 0), Backend::Rocm, 16, &[("u", 0.1)]),
            offer(device("b", 0), Backend::Cuda, 16, &[("u", 0.1)]),
        ],
    );
    let mut g = map(None);
    g.parts[0].pin = Some(Pin::Backend(Backend::Cuda));
    let r = run.submit(g, Some(1000));
    let pin = mag_by::Removal::Pin {
        part: "f".into(),
        device: device("a", 0),
    };
    assert_eq!(r.kept_off["map"], std::slice::from_ref(&pin));
    let r = run.join("c", &[("u", 0.01)]);
    assert_eq!(run.places("map"), [on("c")]);
    assert!(!r.kept_off.contains_key("map"), "{:?}", r.kept_off);
    assert_eq!(run.pool.ledger().kept_off("map"), [pin]);
}

#[test]
fn a_copy_too_large_for_the_device_that_joins_is_kept_off_it() {
    // A replicable part of 4 GiB in copies on `a`; a device of 2 GiB joins: no copy is weighed
    // there, and the record says why.
    let mut run = Run::new();
    let mut copies = map(None);
    copies.parts[0].mark = Mark::Replicable;
    copies.parts[0].memory_bytes = 4 << 30;
    run.submit(copies, Some(1000));
    assert_eq!(run.places("map"), [Place::Copies(vec![device("a", 0)])]);
    let r = run.apply(Change::Join {
        member: None,
        offer: offer(device("b", 0), Backend::Cuda, 2, &[("u", 0.01)]),
    });
    assert_eq!(r.candidates.len(), 1, "{r:#?}");
    assert_eq!(
        r.kept_off["map"],
        [mag_by::Removal::Alone {
            parts: vec!["f".into()],
            device: device("b", 0)
        }]
    );
}

#[test]
fn a_spread_is_charged_no_step_of_the_copies_that_stay() {
    // `map`'s replicable part has copies on `a`'s two devices, 2 s a step each: 1 item a second,
    // 10 items left. `b` joins at 7/3 s a step: a copy there runs the 10 in 7 s, 3 s gained, its
    // band 5% of 10 s and 7 s, 0.85 s. Both of `a`'s copies stay, and run on through it: neither
    // loses its step in flight, nothing is fetched, and the move is made outright. Charged half a
    // step each, 2.0 s and its band as much, the bands overlapped (3 − 2 = 1), nothing measured
    // gave a trial no time, and `map` stayed.
    let mut run = Run::new();
    run.pool = Pool::new(
        vec![member("a", Owner), member("b", Owner)],
        vec![
            offer(device("a", 0), Backend::Cuda, 16, &[("u", 2.0)]),
            offer(device("a", 1), Backend::Cuda, 16, &[("u", 2.0)]),
        ],
    );
    let mut copies = map(None);
    copies.parts[0].mark = Mark::Replicable;
    run.submit(copies, Some(10));
    let both = vec![Place::Copies(vec![device("a", 0), device("a", 1)])];
    assert_eq!(run.places("map"), both);
    let r = run.join("b", &[("u", 7.0 / 3.0)]);
    let spread = moving(&r, "map");
    assert_eq!(spread.len(), 1, "{r:#?}");
    let (c, m) = spread[0];
    assert_eq!(m.in_flight_seconds, 0.0, "{m:?}");
    assert_eq!((m.stop_seconds, m.stop_band_seconds), (0.0, 0.0), "{m:?}");
    assert!(close(m.gain_seconds, 3.0), "{m:?}");
    assert!(close(m.gain_band_seconds, 0.85), "{m:?}");
    assert!(!m.overlaps());
    assert_eq!(r.chosen, Some(c));
    let three = [device("a", 0), device("a", 1), device("b", 0)];
    assert_eq!(run.places("map"), [Place::Copies(three.into())]);
}

fn fetched(run: &mut Run, member: &str) -> Record {
    run.apply(Change::Fetched {
        device: device(member, 0),
        blobs: vec!["sha256:weights".into()],
    })
}

#[test]
fn d_a_move_its_fetch_alone_keeps_from_paying_has_its_fetch_asked_ahead() {
    // Fifty items left save 4.5 s on `b`; the weights take 8 s to fetch there. With the fetch at
    // no seconds the move would pay: its fetch is asked of `b` ahead, and the job stays.
    let mut run = Run::new();
    run.submit(map(Some(fetched_in(8.0))), Some(50));
    let r = run.join("b", &[("u", 0.01)]);
    assert_eq!(r.chosen, None, "{r:#?}");
    assert_eq!(run.places("map"), [on("a")]);
    let asked = [mag_by::FetchAhead {
        job: "map".into(),
        device: device("b", 0),
        blobs: vec!["sha256:weights".into()],
    }];
    assert_eq!(r.fetch_ahead, asked);
    assert_eq!(
        run.pool.fetching_ahead().cloned().collect::<Vec<_>>(),
        asked
    );
    // A coordinator begun again from its ledger holds it as asked, to ask it again.
    let replayed = Pool::replay(run.pool.ledger()).unwrap();
    assert_eq!(
        replayed.fetching_ahead().cloned().collect::<Vec<_>>(),
        asked
    );

    // The loop runs again, and a second device of `b`'s joins, whose move would fetch the same:
    // one fetch ahead is asked of a job at a time, and nothing more is asked.
    let r = run.apply(Change::Tick);
    assert!(r.fetch_ahead.is_empty(), "{r:#?}");
    let r = run.apply(Change::Join {
        member: None,
        offer: offer(device("b", 1), Backend::Cuda, 16, &[("u", 0.01)]),
    });
    assert!(moving(&r, "map").iter().any(|(_, m)| m.fetch_seconds > 0.0));
    assert!(r.fetch_ahead.is_empty(), "{r:#?}");
    assert_eq!(run.pool.fetching_ahead().count(), 1);

    // Fetched, `b` holds the weights, and the move is weighed again at no fetch: it pays.
    let r = fetched(&mut run, "b");
    assert_eq!(
        r.event,
        mag_by::Event::Fetched {
            device: device("b", 0)
        }
    );
    let c = &r.candidates[r.chosen.expect("the move is made")];
    assert_eq!(c.moves, [Move::Migrate]);
    assert!(close(c.moved[0].fetch_seconds, 0.0), "{c:?}");
    assert_eq!(run.places("map"), [on("b")]);
    assert_eq!(run.pool.fetching_ahead().count(), 0);
    // And the ledger replays, the fetch asked and said fetched.
    let replayed = Pool::replay(run.pool.ledger()).unwrap();
    assert_eq!(replayed.arrangement("map"), run.pool.arrangement("map"));
}

#[test]
fn d_a_move_that_pays_with_its_fetch_is_made_with_nothing_asked_ahead() {
    let mut run = Run::new();
    run.submit(map(Some(fetched_in(1.0))), Some(1000));
    let r = run.join("b", &[("u", 0.01)]);
    assert!(r.chosen.is_some());
    assert!(r.fetch_ahead.is_empty(), "{r:#?}");
}

#[test]
fn d_a_move_that_would_not_pay_with_no_fetch_is_not_asked_ahead() {
    // Five items left: 0.45 s saved against the step in flight alone, half of 0.1 s, would pay;
    // against the step that runs again, 1 s, it would not.
    let mut run = Run::new();
    run.submit(map(Some(fetched_in(8.0))), Some(20));
    run.steps("map", "f", "a", 0..20, 0.1);
    run.results("map", "f", 0..15);
    let r = run.join("b", &[("u", 0.01)]);
    assert_eq!(r.chosen, None);
    assert!(r.fetch_ahead.is_empty(), "{r:#?}");
}

#[test]
fn d_a_fetch_ahead_is_dropped_when_its_device_leaves_or_its_job_ends() {
    let mut run = Run::new();
    run.submit(map(Some(fetched_in(8.0))), Some(50));
    run.join("b", &[("u", 0.01)]);
    assert_eq!(run.pool.fetching_ahead().count(), 1);
    run.apply(Change::Leave {
        device: device("b", 0),
    });
    assert_eq!(run.pool.fetching_ahead().count(), 0);
    // Joined again, it is asked again.
    let r = run.join("b", &[("u", 0.01)]);
    assert_eq!(r.fetch_ahead.len(), 1, "{r:#?}");
    run.apply(Change::End { job: "map".into() });
    assert_eq!(run.pool.fetching_ahead().count(), 0);
    // What it fetched for a job gone stays: held, as a cache. A job with the same weights, placed
    // on `a` while `b` is away, moves to `b` when it joins again, at no fetch.
    let r = fetched(&mut run, "b");
    assert_eq!(r.chosen, None);
    run.apply(Change::Leave {
        device: device("b", 0),
    });
    run.submit(map(Some(fetched_in(8.0))), Some(50));
    assert_eq!(run.places("map"), [on("a")]);
    let r = run.join("b", &[("u", 0.01)]);
    let (_, m) = moving(&r, "map")[0];
    assert!(close(m.fetch_seconds, 0.0), "{m:?}");
    assert!(r.fetch_ahead.is_empty(), "{r:#?}");
    assert_eq!(run.places("map"), [on("b")]);
}

#[test]
fn d_a_word_that_names_none_of_the_blobs_asked_answers_nothing_and_asks_nothing() {
    let mut run = Run::new();
    run.submit(map(Some(fetched_in(8.0))), Some(50));
    run.join("b", &[("u", 0.01)]);
    // `b` fetched something else: the move is weighed again at the fetch, still asked, and
    // nothing more is asked, on this word or any but a join.
    let r = run.apply(Change::Fetched {
        device: device("b", 0),
        blobs: vec!["sha256:other".into()],
    });
    assert_eq!(r.chosen, None);
    assert!(r.fetch_ahead.is_empty(), "{r:#?}");
    assert_eq!(run.pool.fetching_ahead().count(), 1);
    assert_eq!(run.places("map"), [on("a")]);
}

/// A pool of `a/0` and `c/0`, each running a job of 20 items and 10 GiB at a second a step,
/// `j1` with weights `w1` that take `fetch_1` seconds to fetch, `j2` with `w2` of `fetch_2`.
fn two_slow_jobs(fetch_1: f64, fetch_2: f64) -> Run {
    let blob = |hash: &str, seconds| Blob {
        hash: hash.into(),
        bytes: fetched_in(seconds),
        keep: Outside,
    };
    two_slow_jobs_reading(vec![blob("w1", fetch_1)], vec![blob("w2", fetch_2)])
}

/// [`two_slow_jobs`], `j1` reading the weights `w1` and `j2` the weights `w2`.
fn two_slow_jobs_reading(w1: Vec<Blob>, w2: Vec<Blob>) -> Run {
    let slow = |m: &str| offer(device(m, 0), Backend::Cuda, 16, &[("u", 1.0)]);
    let mut run = Run {
        pool: Pool::new(
            ["a", "b", "c"].iter().map(|m| member(m, Owner)).collect(),
            vec![slow("a"), slow("c")],
        ),
        t: 0.0,
    };
    for (name, weights) in [("j1", w1), ("j2", w2)] {
        let mut g = map(None);
        g.job.name = name.into();
        g.parts[0].memory_bytes = 10 << 30;
        g.parts[0].weights = weights;
        run.submit(g, Some(20));
    }
    assert_eq!(run.places("j1"), [on("a")]);
    assert_eq!(run.places("j2"), [on("c")]);
    run
}

fn joins_b(run: &mut Run) -> Record {
    run.apply(Change::Join {
        member: None,
        offer: offer(device("b", 0), Backend::Cuda, 32, &[("u", 0.01)]),
    })
}

fn asked_of(r: &Record) -> Vec<&str> {
    r.fetch_ahead.iter().map(|f| f.job.as_str()).collect()
}

#[test]
fn d_a_job_the_choice_moves_now_is_not_asked_ahead() {
    // On `b/0` `j1` pays with its fetch of 0.2 s, and is moved; `j2`'s 20 s keep it from paying.
    // With the fetches at no seconds both would move: `j2`'s fetch is asked, not `j1`'s.
    let mut run = two_slow_jobs(0.2, 20.0);
    let r = joins_b(&mut run);
    assert_eq!(run.places("j1"), [on("b")], "{r:#?}");
    assert_eq!(run.places("j2"), [on("c")]);
    assert_eq!(asked_of(&r), ["j2"], "{r:#?}");
}

#[test]
fn d_a_word_that_answers_one_job_s_fetch_ahead_leaves_another_s_asked_of_the_device() {
    let mut run = two_slow_jobs(20.0, 20.0);
    let r = joins_b(&mut run);
    assert_eq!(asked_of(&r), ["j1", "j2"], "{r:#?}");
    run.apply(Change::Fetched {
        device: device("b", 0),
        blobs: vec!["w1".into()],
    });
    let left: Vec<String> = run.pool.fetching_ahead().map(|f| f.job.clone()).collect();
    assert_eq!(left, ["j2"]);
}

#[test]
fn d_a_word_for_a_blob_two_asks_share_answers_only_the_ask_it_completes() {
    // `j2` reads `w1`, as `j1` does, and `w2` besides. `b`'s word that it fetched `w1` answers
    // `j1`'s ask; `j2`'s stays asked until `b` holds `w2` too.
    let w = |hash: &str| weights(hash, fetched_in(20.0));
    let mut run = two_slow_jobs_reading(vec![w("w1")], vec![w("w1"), w("w2")]);
    let r = joins_b(&mut run);
    assert_eq!(asked_of(&r), ["j1", "j2"], "{r:#?}");
    run.apply(Change::Fetched {
        device: device("b", 0),
        blobs: vec!["w1".into()],
    });
    let left: Vec<String> = run.pool.fetching_ahead().map(|f| f.job.clone()).collect();
    assert_eq!(left, ["j2"]);
    run.apply(Change::Fetched {
        device: device("b", 0),
        blobs: vec!["w2".into()],
    });
    assert_eq!(run.pool.fetching_ahead().count(), 0);
}

#[test]
fn d_a_fetch_ahead_of_weights_no_part_that_reads_them_may_now_take_is_dropped() {
    // `pair`'s `f` reads no weights and goes anywhere; `g` reads `w`, kept by the owner, and runs
    // ten times faster on `b`, `f` ten times slower: `g` would move there, but for the fetch of
    // `w`. Once `b` is trusted with no more than the site, `f` may still go there and `g` may not:
    // the fetch of `w` ahead is dropped.
    let mut run = Run::new();
    run.pool = Pool::new(
        vec![member("a", Owner), member("b", Owner)],
        vec![offer(
            device("a", 0),
            Backend::Cuda,
            16,
            &[("u", 0.1), ("v", 0.1)],
        )],
    );
    let f = part("f", "u", Mark::Atomic, 1);
    let mut g = part("g", "v", Mark::Atomic, 1);
    g.weights = vec![Blob {
        keep: Owner,
        ..weights("w", fetched_in(20.0))
    }];
    let pair = job(
        "pair",
        1,
        vec![input("x", Outside)],
        vec![f, g],
        vec![edge("x", Some("f")), edge("f", Some("g")), edge("g", None)],
    );
    run.submit(pair, Some(50));
    let r = run.join("b", &[("u", 1.0), ("v", 0.01)]);
    assert_eq!(r.chosen, None, "{r:#?}");
    assert_eq!(asked_of(&r), ["pair"], "{r:#?}");
    run.apply(Change::Report {
        member: member("b", Site),
    });
    assert_eq!(run.pool.fetching_ahead().count(), 0);
}

#[test]
fn d_nothing_is_asked_ahead_but_on_a_join_for_a_job_with_an_end() {
    // `svc`, with no end, in copies on `a/0`; `hold` on `b/0` ends, and `b/0` is freed: a copy of
    // `svc` there would fetch weights of 40 s. With no fetch it would spread; nothing is asked
    // ahead, since no run on the member's word would weigh that spread again.
    let card = |m: &str| offer(device(m, 0), Backend::Cuda, 16, &[("u", 0.1)]);
    let mut run = Run {
        pool: Pool::new(
            ["a", "b"].iter().map(|m| member(m, Owner)).collect(),
            vec![card("a"), card("b")],
        ),
        t: 0.0,
    };
    let mut hold = map(None);
    hold.job.name = "hold".into();
    hold.parts[0].memory_bytes = 16 << 30;
    hold.parts[0].pin = Some(Pin::Member("b".into()));
    run.submit(hold, Some(1000));
    let mut svc = map(Some(fetched_in(40.0)));
    svc.job.name = "svc".into();
    svc.parts[0].mark = Mark::Replicable;
    run.submit(svc, None);
    assert_eq!(run.places("svc"), [Place::Copies(vec![device("a", 0)])]);
    let r = run.apply(Change::End { job: "hold".into() });
    assert!(r.fetch_ahead.is_empty(), "{r:#?}");
    assert_eq!(run.pool.fetching_ahead().count(), 0);
}

#[test]
fn d_a_fetch_ahead_onto_a_member_whose_trust_falls_below_the_weights_is_dropped() {
    let mut run = Run::new();
    let mut g = map(Some(fetched_in(8.0)));
    g.parts[0].weights[0].keep = Owner;
    run.submit(g, Some(50));
    let r = run.join("b", &[("u", 0.01)]);
    assert_eq!(asked_of(&r), ["map"], "{r:#?}");
    run.apply(Change::Report {
        member: member("b", Site),
    });
    assert_eq!(run.pool.fetching_ahead().count(), 0);
}

#[test]
fn d_a_word_that_it_fetched_from_a_device_gone_moves_nothing_onto_it() {
    let mut run = Run::new();
    run.submit(map(Some(fetched_in(8.0))), Some(50));
    run.join("b", &[("u", 0.01)]);
    run.apply(Change::Leave {
        device: device("b", 0),
    });
    let r = fetched(&mut run, "b");
    assert!(moving(&r, "map").is_empty(), "{r:#?}");
    assert_eq!(run.places("map"), [on("a")]);
}

#[test]
fn d_a_move_too_dear_to_try_even_with_no_fetch_is_not_asked_ahead() {
    // `b` estimates `u` at 50 ms: 1.25 s saved on 25 items, its band all of `b`'s 1.25 s. With
    // the fetch at no seconds the bands still overlap, and two stops of 0.15 s are more than its
    // trial may take, 5% of the 2.5 s left: removed as with the fetch, and nothing is asked.
    let mut run = Run::new();
    run.submit(map(Some(fetched_in(8.0))), Some(25));
    run.steps("map", "f", "a", 0..1, 0.1);
    let mut b = offer(device("b", 0), Backend::Cuda, 16, &[]);
    b.costs = vec![Cost {
        unit: unit("u"),
        seconds_per_step: 0.05,
        band: ESTIMATE_BAND,
        estimate: true,
    }];
    let r = run.apply(Change::Join {
        member: None,
        offer: b,
    });
    assert_eq!(r.chosen, None);
    assert!(r.fetch_ahead.is_empty(), "{r:#?}");
}

#[test]
fn d_a_copy_of_a_job_with_no_end_onto_a_device_that_joins_is_not_asked_ahead() {
    // `svc`, with no end, in copies on `a/0`; a copy on `b/0`, which joins, would fetch weights
    // of 40 s. No run on the member's word would weigh that copy again: nothing is asked.
    let mut run = Run::new();
    let mut svc = map(Some(fetched_in(40.0)));
    svc.job.name = "svc".into();
    svc.parts[0].mark = Mark::Replicable;
    run.submit(svc, None);
    let r = run.join("b", &[("u", 0.1)]);
    assert!(r.fetch_ahead.is_empty(), "{r:#?}");
}

/// What a join asks ahead is asked of the device that joined alone: a spread onto a device freed
/// by the run before, weighed on the join's run, that its fetch alone keeps from paying, has
/// nothing asked ahead.
#[test]
fn d_a_spread_onto_a_device_freed_before_a_join_is_not_asked_ahead_on_the_join() {
    let mut run = Run::new();
    run.pool = Pool::new(
        ["a", "b", "c", "d"]
            .iter()
            .map(|m| member(m, Owner))
            .collect(),
        vec![
            offer(device("a", 0), Backend::Cuda, 4, &[("u", 0.1)]),
            offer(device("c", 0), Backend::Cuda, 16, &[("u", 0.1), ("m", 0.1)]),
        ],
    );
    // `m` holds 15 GiB of `c/0`, and does not fit in `a/0`'s 4; `copies`, of 2 GiB, fits only on
    // `a/0`, its weights 8 s to fetch to another member.
    run.submit(
        job(
            "m",
            1,
            vec![input("x", Outside)],
            vec![part("f", "m", Mark::Atomic, 15)],
            vec![edge("x", Some("f")), edge("f", None)],
        ),
        Some(1000),
    );
    assert_eq!(run.places("m"), [on("c")]);
    let mut graph = map(Some(fetched_in(8.0)));
    graph.job.name = "copies".into();
    graph.parts[0].mark = Mark::Replicable;
    graph.parts[0].memory_bytes = 2 << 30;
    run.submit(graph, Some(50));
    assert_eq!(run.places("copies"), [Place::Copies(vec![device("a", 0)])]);
    // `b` joins, where `m` runs ten times as fast: `m` moves there, and `c/0` is freed for the
    // next run to weigh.
    let r = run.join("b", &[("m", 0.01)]);
    assert!(r.chosen.is_some(), "{r:#?}");
    assert_eq!(run.places("m"), [on("b")]);
    assert!(r.fetch_ahead.is_empty());
    // `d` joins, of 1 GiB, where nothing of either fits: its run weighs a copy of `copies` on
    // `c/0`, which would pay with its fetch at no seconds and does not with it. `c/0` did not
    // join.
    let r = run.apply(Change::Join {
        member: None,
        offer: offer(device("d", 0), Backend::Cuda, 1, &[("u", 0.1)]),
    });
    let spread = moving(&r, "copies");
    assert!(spread.iter().any(|(_, m)| m.fetch_seconds > 0.0), "{r:#?}");
    assert_eq!(r.chosen, None, "{r:#?}");
    assert!(r.fetch_ahead.is_empty(), "{r:#?}");
    assert_eq!(run.places("copies"), [Place::Copies(vec![device("a", 0)])]);
}
