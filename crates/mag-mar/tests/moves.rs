//! J6 in a running pool: a member that joins while a job runs on the coordinator's device takes
//! the job when the seconds it would save on the items left are more than the seconds the move
//! stops it, the fetch of the weights it lacks, the steps run again and those in flight, and not
//! when the job is near its end, nor a part of it alone; and a member whose cost is an estimate,
//! the move's bands overlapping, takes it on trial, and gives it back when its steps are slower.
//! Each time each result is right bit for bit and counted once.
//!
//! Both members are this test's binary as a program of one's own, carrying `weighed`, a unit
//! that holds one weight and takes its time over each step, and writes down each step it runs in
//! a file of its member's. The test runs without libtest's harness, so that its binary is also
//! that program (`programs::main`).

#[cfg(unix)]
mod programs;

fn main() -> std::process::ExitCode {
    #[cfg(unix)]
    return programs::main(
        test::units,
        &[
            (
                "a_member_that_joins_takes_a_long_running_job",
                test::a_member_that_joins_takes_a_long_running_job,
            ),
            (
                "a_job_near_its_end_is_not_moved_to_a_member_that_joins",
                test::a_job_near_its_end_is_not_moved_to_a_member_that_joins,
            ),
            (
                "a_move_tried_on_a_member_slower_than_it_estimated_goes_back",
                test::a_move_tried_on_a_member_slower_than_it_estimated_goes_back,
            ),
            (
                "d_a_move_its_fetch_alone_keeps_from_paying_is_made_once_fetched_ahead",
                test::d_a_move_its_fetch_alone_keeps_from_paying_is_made_once_fetched_ahead,
            ),
        ],
    );
    #[cfg(not(unix))]
    std::process::ExitCode::SUCCESS
}

#[cfg(unix)]
mod test {
    use std::io::Write;
    use std::path::{Path, PathBuf};
    use std::thread;
    use std::time::{Duration, Instant};

    use mag_by::{Cost, Description, Unit as UnitName};
    use mag_mar::unit::{self, HostTensor, Registry, Unit, UnitError, Value, Weight};
    use mag_mortar::TRIAL_DEADLINE;

    use super::programs::{
        Files, HUNG, Program, door, free_address, path, patient, pool, results, without_probe,
    };

    /// The file each step of `weighed` is written down in, a line each: its item's first element.
    const STEPS: &str = "MAG_MAR_TEST_STEPS";

    /// The item from which each step of `weighed` takes [`LONG`], if set.
    const LONG_FROM: &str = "MAG_MAR_TEST_LONG_FROM";

    /// The item from which each step of `weighed` waits, before it begins, until the file
    /// [`HOLD`] names is there, if set.
    const HOLD_FROM: &str = "MAG_MAR_TEST_HOLD_FROM";

    /// The file a held step waits for: the test writes it once the laptop has joined.
    const HOLD: &str = "MAG_MAR_TEST_HOLD";

    /// How long each step of `weighed` takes, beyond its arithmetic.
    const STEP: Duration = Duration::from_millis(100);

    /// How long a step of an item from [`LONG_FROM`] on takes.
    const LONG: Duration = Duration::from_secs(3);

    const ELEMENTS: usize = 8;
    const ITEMS: usize = 40;

    /// The weight's bytes: 0.2 s to fetch at the 125 MB a second the pool takes a link to give.
    const WEIGHT_BYTES: usize = 25_000_000;

    /// A run of `j6`: its items, its weight's bytes, the laptop's cost of `weighed` (stated at
    /// 0.001 s, or estimated at 0.03 s), the results counted before the laptop starts, and the
    /// item from which each member's steps of `weighed` take [`LONG`], and whether the
    /// workstation's steps after the first results wait for the laptop's join.
    struct Case {
        items: usize,
        weight_bytes: usize,
        laptop_estimated: bool,
        results_first: usize,
        long_from: Option<usize>,
        laptop_long_from: Option<usize>,
        hold: bool,
        /// Whether a held step waits until the ledger says the laptop fetched ahead, not only
        /// for its join.
        hold_until_fetched: bool,
    }

    impl Case {
        /// [`ITEMS`] items, a weight of [`WEIGHT_BYTES`], the laptop's cost stated, no step long.
        fn new(results_first: usize) -> Case {
            Case {
                items: ITEMS,
                weight_bytes: WEIGHT_BYTES,
                laptop_estimated: false,
                results_first,
                long_from: None,
                laptop_long_from: None,
                hold: false,
                hold_until_fetched: false,
            }
        }
    }

    /// `weighed`, version 1: each item's squares, holding one weight it does not read, each step
    /// taking [`STEP`], or [`LONG`] from the item [`LONG_FROM`] names, held from the item
    /// [`HOLD_FROM`] names until the file [`HOLD`] names is there, and written down in the file
    /// [`STEPS`] names.
    struct Weighed {
        steps: std::fs::File,
        long_from: Option<f32>,
        hold: Option<(f32, PathBuf)>,
    }

    impl Weighed {
        fn make(weights: &[Weight<'_>]) -> Result<Box<dyn Unit>, UnitError> {
            if weights.len() != 1 {
                return Err(UnitError::Weights {
                    unit: "weighed",
                    holds: 1,
                    given: weights.len(),
                });
            }
            let path = std::env::var_os(STEPS).expect("the file its steps are written in");
            let steps = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .unwrap();
            let long_from = std::env::var(LONG_FROM).ok().map(|v| v.parse().unwrap());
            let hold = std::env::var(HOLD_FROM).ok().map(|v| {
                let file = std::env::var_os(HOLD).expect("the file a held step waits for");
                (v.parse().unwrap(), PathBuf::from(file))
            });
            Ok(Box::new(Weighed {
                steps,
                long_from,
                hold,
            }))
        }
    }

    impl Unit for Weighed {
        fn step(&mut self, inputs: &[Value]) -> Result<Vec<Value>, UnitError> {
            let (x, _) = unit::one_f32("weighed", inputs)?;
            let values: Vec<f32> = x
                .bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|e| f32::from_le_bytes(*e))
                .collect();
            if let Some((from, file)) = &self.hold
                && values[0] >= *from
            {
                while !file.exists() {
                    thread::sleep(Duration::from_millis(10));
                }
            }
            let long = self.long_from.is_some_and(|from| values[0] >= from);
            thread::sleep(if long { LONG } else { STEP });
            writeln!(self.steps, "{}", values[0]).unwrap();
            Ok(vec![Value::Host(HostTensor {
                dtype: x.dtype,
                shape: x.shape.clone(),
                bytes: values.iter().flat_map(|v| (v * v).to_le_bytes()).collect(),
            })])
        }
    }

    /// The units of the program this binary is: `mag-mar`'s own, and `weighed`.
    pub fn units() -> Registry {
        let mut units = Registry::builtin();
        units.register("weighed", 1, Weighed::make);
        units
    }

    /// Item `i` of `n`: `i` and the numbers after it, so that its first element names it.
    fn items(n: usize) -> Vec<Vec<f32>> {
        (0..n)
            .map(|i| (0..ELEMENTS).map(|j| (i + j) as f32).collect())
            .collect()
    }

    /// The pool of `programs::pool`, both devices of 1 GiB, stating each unit's seconds a step:
    /// `weighed` 0.05 s on the workstation's and 0.001 s on the laptop's, the built-in units
    /// 0.0001 s on each. The laptop saves 0.049 s on each item left. If `estimated`, the laptop
    /// estimates `weighed` at 0.03 s instead, with the estimate's band, 100%.
    fn stated(estimated: bool) -> Description {
        let mut pool = pool(1 << 30);
        for offer in &mut pool.offers {
            let laptop = offer.device.member == "laptop";
            let weighed = match (laptop, estimated) {
                (false, _) => 0.05,
                (true, false) => 0.001,
                (true, true) => 0.03,
            };
            offer.costs = [("split", 0.0001), ("weighed", weighed), ("sum", 0.0001)]
                .iter()
                .map(|&(name, seconds)| {
                    let estimate = laptop && estimated && name == "weighed";
                    Cost {
                        unit: UnitName {
                            name: name.into(),
                            version: 1,
                        },
                        seconds_per_step: seconds,
                        band: if estimate { 1.0 } else { 0.05 },
                        estimate,
                    }
                })
                .collect();
        }
        pool
    }

    /// The job `j6`'s graph, `split`, `weighed` holding the weight `hash`, and `sum`, three parts
    /// that may each move alone, written in the directory: its path.
    fn graph(files: &Files, hash: &str, bytes: usize) -> PathBuf {
        let part = |name: &str, weights: serde_json::Value| {
            serde_json::json!({
                "name": name,
                "unit": { "name": name, "version": 1 },
                "mark": "atomic",
                "step": "item",
                "memory_bytes": 1 << 20,
                "weights": weights,
                "tolerance": "f32"
            })
        };
        let edge = |from: &str, to: &str| serde_json::json!({ "from": from, "to": to, "dtype": "f32", "bytes": ELEMENTS * 4 });
        let weight = serde_json::json!([{ "hash": hash, "bytes": bytes, "keep": "site" }]);
        let graph = serde_json::json!({
            "format": "mag-graph",
            "version": 2,
            "job": { "name": "j6", "priority": 1 },
            "inputs": [{ "name": "numbers", "bytes": ELEMENTS * 4, "keep": "site" }],
            "parts": [part("split", serde_json::json!([])), part("weighed", weight),
                      part("sum", serde_json::json!([]))],
            "edges": [
                edge("numbers", "split"),
                edge("split", "weighed"),
                edge("weighed", "sum"),
                { "from": "sum", "dtype": "f32", "bytes": 4 }
            ]
        });
        let text = serde_json::to_string_pretty(&graph).unwrap();
        mag_by::Graph::from_json(&text).unwrap();
        let file = files.dir.join("j6.json");
        std::fs::write(&file, text).unwrap();
        file
    }

    /// Submits `j6` at the door of `start`, with its items and the weight.
    fn submit(files: &Files, start: &Path, case: &Case) {
        let weight: Vec<u8> = (0..case.weight_bytes).map(|i| (i % 251) as u8).collect();
        let weight_file = files.dir.join("weight");
        std::fs::write(&weight_file, &weight).unwrap();
        let hash = mag_mar::store::hash_of(&weight);
        let graph = graph(files, &hash, case.weight_bytes);
        let mut args = vec!["submit".to_string(), path(&graph)];
        for (i, values) in items(case.items).iter().enumerate() {
            let file = files.f32_file(&format!("j6-item{i}"), "item", values);
            args.extend(["--item".into(), "numbers".into(), path(&file)]);
        }
        args.extend(["--weight".into(), path(&weight_file)]);
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        let (code, said, _) = door(start, &args);
        assert_eq!(code, Some(0), "{said}");
    }

    /// The items whose steps of `weighed` the member that writes to `file` ran.
    fn steps(file: &str) -> Vec<u64> {
        std::fs::read_to_string(file)
            .unwrap_or_default()
            .lines()
            .map(|l| l.parse::<f32>().unwrap() as u64)
            .collect()
    }

    /// The items of `j6` whose results the ledger counts, in the order counted.
    fn counted(files: &Files) -> Vec<u64> {
        files
            .ledger()
            .iter()
            .filter_map(|e| e.pointer("/change/result"))
            .filter(|r| r["job"] == "j6")
            .map(|r| r["item"].as_u64().unwrap())
            .collect()
    }

    /// Waits until the ledger file holds `j6`'s end, reading it alone: nothing is asked at the
    /// door meanwhile. A line being written when it is read is read again at the next turn.
    fn done(files: &Files, workstation: &mut Program) {
        let limit = Instant::now() + HUNG;
        let ledger = files.dir.join("ledger.jsonl");
        loop {
            let text = std::fs::read_to_string(&ledger).unwrap();
            if text
                .lines()
                .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
                .any(|e| e.pointer("/change/done/job") == Some(&"j6".into()))
            {
                return;
            }
            assert!(
                Instant::now() < limit,
                "not done after {HUNG:?}: {:#?}",
                workstation.all_said()
            );
            thread::sleep(Duration::from_millis(50));
        }
    }

    /// The record of the laptop's device's join.
    fn laptop_join(files: &Files) -> serde_json::Value {
        files
            .ledger()
            .into_iter()
            .find(|e| e.pointer("/change/join/offer/device/member") == Some(&"laptop".into()))
            .expect("the laptop's join in the ledger")["record"]
            .clone()
    }

    /// Runs `j6` on the workstation, the coordinator, starts the laptop once the case's first
    /// results are counted, and waits for the job's end in the ledger, asking nothing at the door
    /// until then: the laptop's join's record, the steps of `weighed` each member ran, the
    /// ledger, and the door's status at the end. If the case holds, the workstation's steps from
    /// the item after the first results wait until the laptop has joined, so that the items left
    /// at the join do not depend on how long the laptop takes to start and join.
    fn run(test: &str, case: &Case) -> Ran {
        let files = Files::new("moves", test);
        let pool = patient(stated(case.laptop_estimated));
        let at = free_address();
        let start = files.start(&pool, "workstation", &at, None);
        // The laptop dials the coordinator through an address that drops its probe: the cases
        // are reckoned in the estimate the pool takes for a member that states no fetch rate.
        let laptop_start = files.start(&pool, "laptop", "127.0.0.1:0", Some(&without_probe(&at)));
        let (workstation_steps, laptop_steps) = (files.path("ws-steps"), files.path("lt-steps"));
        let env = |steps: &str, long_from: Option<usize>| {
            let mut env = vec![(STEPS, steps.to_string())];
            if let Some(from) = long_from {
                env.push((LONG_FROM, from.to_string()));
            }
            env
        };
        let mut ws_env = env(&workstation_steps, case.long_from);
        let hold = files.path("joined");
        if case.hold {
            ws_env.push((HOLD_FROM, case.results_first.to_string()));
            ws_env.push((HOLD, hold.clone()));
        }
        let ws_env: Vec<(&str, &str)> = ws_env.iter().map(|(k, v)| (*k, v.as_str())).collect();
        let mut workstation = Program::start(&start, true, &ws_env);
        workstation.says("serves the door");
        submit(&files, &start, case);

        let limit = Instant::now() + HUNG;
        while counted(&files).len() < case.results_first {
            assert!(Instant::now() < limit, "{:#?}", workstation.all_said());
            thread::sleep(Duration::from_millis(10));
        }
        let lt_env = env(&laptop_steps, case.laptop_long_from.or(case.long_from));
        let lt_env: Vec<(&str, &str)> = lt_env.iter().map(|(k, v)| (*k, v.as_str())).collect();
        let mut laptop = Program::start(&laptop_start, true, &lt_env);
        laptop.says("did not time a probe");
        laptop.says("joined the pool");
        let limit = Instant::now() + HUNG;
        while case.hold_until_fetched
            && !files
                .ledger()
                .iter()
                .any(|e| e.pointer("/change/fetched").is_some())
        {
            assert!(Instant::now() < limit, "{:#?}", laptop.all_said());
            thread::sleep(Duration::from_millis(10));
        }
        std::fs::write(&hold, "").unwrap();

        // Waited for on the ledger alone: the coordinator acts on the steps and results between
        // door requests, and none comes until the job is done.
        done(&files, &mut workstation);
        let sums = results(&files, &start, "j6", case.items);
        for (i, (got, item)) in sums.iter().zip(items(case.items)).enumerate() {
            let want: f32 = item.iter().map(|v| v * v).sum();
            assert_eq!(got.to_bits(), want.to_bits(), "item {i}: {got}");
        }
        let mut counted = counted(&files);
        counted.sort_unstable();
        assert_eq!(counted, (0..case.items as u64).collect::<Vec<_>>());
        let (code, said, status) = door(&start, &["status"]);
        assert_eq!(code, Some(0), "{said}");
        let ran = Ran {
            join: laptop_join(&files),
            workstation: steps(&workstation_steps),
            laptop: steps(&laptop_steps),
            ledger: files.ledger(),
            status: serde_json::from_str(&status).unwrap(),
            said,
        };
        assert!(laptop.terminate().success(), "{:#?}", laptop.said);
        assert!(workstation.terminate().success(), "{:#?}", workstation.said);
        ran
    }

    struct Ran {
        join: serde_json::Value,
        workstation: Vec<u64>,
        laptop: Vec<u64>,
        ledger: Vec<serde_json::Value>,
        status: serde_json::Value,
        said: String,
    }

    /// The figures of each candidate of `record` that moves `j6`, with whether it was chosen and
    /// the members its parts would be on.
    fn moving(record: &serde_json::Value) -> Vec<(bool, serde_json::Value, Vec<String>)> {
        let chosen = record["chosen"].as_u64();
        record["candidates"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
            .filter_map(|(i, c)| {
                let moved = c["moved"].as_array()?.iter().find(|m| m["job"] == "j6")?;
                let places = c["arrangements"]
                    .as_array()?
                    .iter()
                    .find(|a| a["job"] == "j6")?["places"]
                    .as_array()?
                    .iter()
                    .map(|p| p.to_string())
                    .collect();
                Some((chosen == Some(i as u64), moved.clone(), places))
            })
            .collect()
    }

    pub fn a_member_that_joins_takes_a_long_running_job() {
        // At most 39 items left, 1.9 s saved, against 0.2 s to fetch the weight and a few steps.
        // The workstation's steps from item 1 wait for the join: at least 38 items are left.
        let ran = run(
            "long",
            &Case {
                hold: true,
                ..Case::new(1)
            },
        );
        let moves = moving(&ran.join);
        let (chosen, m, _) = moves
            .iter()
            .find(|(chosen, _, _)| *chosen)
            .unwrap_or_else(|| panic!("the job did not move: {:#}", ran.join));
        assert!(chosen);
        assert!(m["items_left"].as_u64().unwrap() >= 38, "{m:#}");
        assert!(m["fetch_seconds"].as_f64().unwrap() > 0.19, "{m:#}");
        assert!(
            m["gain_seconds"].as_f64().unwrap() > m["stop_seconds"].as_f64().unwrap(),
            "{m:#}"
        );
        // The laptop ran the rest: the workstation stopped, and every item ran.
        assert!(!ran.laptop.is_empty(), "the laptop ran nothing");
        assert!(ran.workstation.len() < ITEMS, "{:?}", ran.workstation);
        let mut all: Vec<u64> = ran.workstation.iter().chain(&ran.laptop).copied().collect();
        all.sort_unstable();
        all.dedup();
        assert_eq!(all, (0..ITEMS as u64).collect::<Vec<_>>());
    }

    pub fn a_job_near_its_end_is_not_moved_to_a_member_that_joins() {
        // The steps of the last three items wait for the laptop's join, so that it joins with
        // three left, one of them in flight: 0.15 s saved at most, against 0.2 s to fetch the
        // weight. Not moved at the join; the weight is fetched ahead, and the move weighed again
        // then, the three taking 3 s a step so that the job is not done before.
        let ran = run(
            "near-end",
            &Case {
                long_from: Some(ITEMS - 3),
                hold: true,
                ..Case::new(ITEMS - 3)
            },
        );
        let moves = moving(&ran.join);
        assert!(
            !moves.is_empty(),
            "no candidate moved the job: {:#}",
            ran.join
        );
        for (chosen, m, places) in &moves {
            assert!(!chosen, "moved to {places:?}: {m:#}");
            assert!(m["items_left"].as_u64().unwrap() <= 3, "{m:#}");
        }
        // Each stops the job for half a step of `weighed`, the costliest part.
        for (_, m, _) in &moves {
            assert!(m["in_flight_seconds"].as_f64().unwrap() >= 0.025, "{m:#}");
        }
        // `split` alone onto the laptop saves its own 0.1 ms on the workstation, and its edge to
        // `weighed` begins to cross, a millisecond and more an item: it is not moved.
        let laptop = |p: &String| p.contains("laptop");
        let (_, alone, _) = moves
            .iter()
            .find(|(_, _, places)| laptop(&places[0]) && !places[1..].iter().any(laptop))
            .unwrap_or_else(|| panic!("no candidate moved `split` alone: {:#}", ran.join));
        assert!(
            alone["crossing_begins_seconds"].as_f64().unwrap() > 0.001,
            "{alone:#}"
        );
        assert!(
            alone["rate"].as_f64().unwrap() < alone["rate_now"].as_f64().unwrap(),
            "{alone:#}"
        );
        // With the fetch at no seconds the move would pay, 0.147 s against half a step stated:
        // the weight is asked of the laptop ahead (D). The laptop runs only what a move made on
        // its word that it fetched gives it.
        assert_eq!(ran.join["fetch_ahead"][0]["job"], "j6", "{:#}", ran.join);
        let fetched = ran
            .ledger
            .iter()
            .position(|e| e.pointer("/change/fetched").is_some());
        if !ran.laptop.is_empty() {
            let at = fetched.expect("the laptop ran, and never said it fetched");
            assert!(
                (moving(&ran.ledger[at]["record"]).iter()).any(|(chosen, _, _)| *chosen),
                "{:#}",
                ran.ledger[at]
            );
        }
    }

    pub fn a_move_tried_on_a_member_slower_than_it_estimated_goes_back() {
        // 70 items left as the laptop joins, the workstation's steps held until it has: at the
        // workstation's stated 0.05 s a step 3.5 s, at the laptop's estimate of 0.03 s 2.1 s, its
        // band all of that: the bands overlap. Its trial may take 5% of the 7 s left at the 0.1 s
        // a step measured on the workstation, 0.35 s, and two stops, of a 1 MB weight and half a
        // step in flight, are less. The laptop takes 3 s a step: the trial ends with its first
        // step, past the deadline of 0.7 s, and the job goes back.
        let case = Case {
            items: 82,
            weight_bytes: 1_000_000,
            laptop_estimated: true,
            laptop_long_from: Some(0),
            hold: true,
            ..Case::new(12)
        };
        let ran = run("tried", &case);
        let moves = moving(&ran.join);
        let (_, m, _) = moves
            .iter()
            .find(|(chosen, _, _)| *chosen)
            .unwrap_or_else(|| panic!("the job did not move: {:#}", ran.join));
        // The seconds the ledger says the steps of `part` took on `member`, before its entry `at`,
        // all of them or only those settled.
        let took = |member: &str, part: &str, settled: bool, at: usize| -> Vec<f64> {
            (ran.ledger[..at].iter())
                .filter_map(|e| e.pointer("/change/step"))
                .filter(|s| s["device"]["member"] == member && s["part"] == part)
                .filter(|s| !settled || s["settled"] != false)
                .map(|s| s["seconds"].as_f64().unwrap())
                .collect()
        };
        // The trial is 5% of the time left at the seconds an item measured on the workstation,
        // 0.35 s at 0.1 s a step: between the least and the most its steps of the three parts
        // took, as long as the machine made them, and never the 0.05 s stated.
        let trial = m["trial_seconds"].as_f64().expect("the move on trial");
        assert_eq!(m["items_left"], 70, "{m:#}");
        let joined = (ran.ledger.iter())
            .position(|e| e.pointer("/change/join/offer/device/member") == Some(&"laptop".into()))
            .unwrap();
        let (mut least, mut most) = (0.0, 0.0);
        for part in ["split", "weighed", "sum"] {
            let took = took("workstation", part, false, joined);
            least += took.iter().copied().fold(f64::MAX, f64::min);
            most += took.iter().copied().fold(0.0, f64::max);
        }
        let an_item = trial / (0.05 * 70.0);
        assert!(
            least >= 0.1 && (least..=most).contains(&an_item),
            "{an_item} s an item, its steps from {least} to {most} s: {m:#}"
        );
        let trials: Vec<(usize, &serde_json::Value)> = (ran.ledger.iter().enumerate())
            .filter_map(|(at, e)| Some((at, e.pointer("/record/trials")?)))
            .flat_map(|(at, t)| t.as_array().unwrap().iter().map(move |t| (at, t)))
            .collect();
        assert_eq!(trials.len(), 1, "{trials:#?}");
        let (ended, t) = trials[0];
        assert_eq!(t["job"], "j6");
        assert_eq!(t["went_back"], true, "{t:#}");
        // The laptop's report of its fetch rate, once its first round is kept, is not the job's,
        // so it ends nothing before the deadline, 0.7 s. Idle, the trial ends with the laptop's
        // first step of `weighed`, 3 s: `sum`, moved too and with no step settled, is taken at the
        // trial's seconds so far, about 3 s more, and the rate measured is about 1/6. Whatever
        // change ends it, a part with no step settled on the laptop is taken at the deadline at
        // least, which only a trial past it leaves so, and one with some at what they took: at
        // most one over the two together, below the rate before.
        let measured = t["rate_measured"].as_f64().unwrap();
        let taken: f64 = ["weighed", "sum"]
            .iter()
            .map(|part| match &took("laptop", part, true, ended + 1)[..] {
                [] => TRIAL_DEADLINE * trial,
                took => took.iter().sum::<f64>() / took.len() as f64,
            })
            .sum();
        assert!(
            measured > 0.0
                && measured * taken <= 1.0 + 1e-9
                && measured < t["rate_before"].as_f64().unwrap(),
            "a step of 3 s on the laptop, {taken} s an item at the least: {t:#}"
        );
        // It ended with the laptop's first step, or its second where a loaded machine made the
        // workstation's steps, and so the trial, many times as long; and the laptop ran no more
        // than what it had begun by the time it was told: fewer than the eight steps a trial is
        // measured over. The workstation ran the rest.
        let told = took("laptop", "weighed", false, ended + 1).len();
        assert!(told <= 2, "{told} steps: {t:#}");
        assert!(ran.laptop.len() < 8, "{:?}", ran.laptop);
        let mut all: Vec<u64> = ran.workstation.iter().chain(&ran.laptop).copied().collect();
        all.sort_unstable();
        all.dedup();
        assert_eq!(all, (0..case.items as u64).collect::<Vec<_>>());
        // The door's status: `weighed` on the workstation, predicted 0.05 s and measured near
        // 0.1 s, a line said for it.
        let measured = ran
            .status
            .pointer("/status/measured")
            .unwrap()
            .as_array()
            .unwrap();
        let weighed = measured
            .iter()
            .find(|m| m["unit"]["name"] == "weighed" && m["device"]["member"] == "workstation")
            .unwrap_or_else(|| panic!("{measured:#?}"));
        assert_eq!(weighed["predicted_seconds"].as_f64(), Some(0.05));
        assert!(
            weighed["mean_seconds"].as_f64().unwrap() >= 0.1,
            "{weighed:#}"
        );
        assert!(weighed["count"].as_u64().unwrap() >= 70, "{weighed:#}");
        assert!(
            ran.said
                .lines()
                .any(|l| l.starts_with("`weighed` version 1 on workstation/0: 0.05 s")),
            "{}",
            ran.said
        );
    }

    pub fn d_a_move_its_fetch_alone_keeps_from_paying_is_made_once_fetched_ahead() {
        // Six items, the workstation's steps from item 1 held: at the join five are left, 0.245 s
        // saved on the laptop against 0.4 s to fetch a weight of 50 MB, its band all of it, and
        // two stops more than a trial may take. With the fetch at no seconds the move pays: the
        // laptop is asked to fetch the weight ahead, and once it says it holds it, the move is
        // weighed again, now at no fetch, and made. The workstation's steps wait for that.
        let case = Case {
            items: 6,
            weight_bytes: 50_000_000,
            hold: true,
            hold_until_fetched: true,
            ..Case::new(1)
        };
        let ran = run("ahead", &case);
        assert!(
            moving(&ran.join).iter().all(|(chosen, _, _)| !chosen),
            "{:#}",
            ran.join
        );
        let asked = ran.join["fetch_ahead"].as_array().expect("a fetch ahead");
        assert_eq!(asked.len(), 1, "{asked:#?}");
        assert_eq!(asked[0]["job"], "j6");
        assert_eq!(asked[0]["device"]["member"], "laptop");
        let fetched = ran
            .ledger
            .iter()
            .find(|e| e.pointer("/change/fetched").is_some())
            .expect("the laptop's word that it fetched");
        assert_eq!(fetched["change"]["fetched"]["blobs"], asked[0]["blobs"]);
        let record = &fetched["record"];
        let (_, m, places) = moving(record)
            .into_iter()
            .find(|(chosen, _, _)| *chosen)
            .unwrap_or_else(|| panic!("the job did not move once fetched: {record:#}"));
        assert_eq!(m["fetch_seconds"].as_f64(), Some(0.0), "{m:#}");
        assert!(places[1].contains("laptop"), "{places:?}");
        // The laptop ran the rest.
        assert!(!ran.laptop.is_empty(), "the laptop ran nothing");
        assert!(ran.workstation.len() < case.items, "{:?}", ran.workstation);
    }
}
