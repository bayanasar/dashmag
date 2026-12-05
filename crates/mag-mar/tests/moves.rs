//! J6 in a running pool: a member that joins while a job runs on the coordinator's device takes
//! the job when the seconds it would save on the items left are more than the seconds the move
//! stops it, the fetch of the weights it lacks, the steps run again and those in flight, and not
//! when the job is near its end, nor a part of it alone. Either way each result is right bit for
//! bit and counted once.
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

    use super::programs::{Files, Program, door, free_address, path, pool, results};

    /// The file each step of `weighed` is written down in, a line each: its item's first element.
    const STEPS: &str = "MAG_MAR_TEST_STEPS";

    /// The item from which each step of `weighed` takes [`LONG`], if set.
    const LONG_FROM: &str = "MAG_MAR_TEST_LONG_FROM";

    /// How long each step of `weighed` takes, beyond its arithmetic.
    const STEP: Duration = Duration::from_millis(100);

    /// How long a step of an item from [`LONG_FROM`] on takes.
    const LONG: Duration = Duration::from_secs(3);

    const ELEMENTS: usize = 8;
    const ITEMS: usize = 40;

    /// The weight's bytes: 0.2 s to fetch at the 125 MB a second the pool takes a link to give.
    const WEIGHT_BYTES: usize = 25_000_000;

    /// `weighed`, version 1: each item's squares, holding one weight it does not read, each step
    /// taking [`STEP`], or [`LONG`] from the item [`LONG_FROM`] names, and written down in the
    /// file [`STEPS`] names.
    struct Weighed {
        steps: std::fs::File,
        long_from: Option<f32>,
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
            Ok(Box::new(Weighed { steps, long_from }))
        }
    }

    impl Unit for Weighed {
        fn step(&mut self, inputs: &[Value]) -> Result<Vec<Value>, UnitError> {
            let (x, _) = unit::one_f32("weighed", inputs)?;
            let values: Vec<f32> = x
                .bytes
                .chunks_exact(4)
                .map(|e| f32::from_le_bytes([e[0], e[1], e[2], e[3]]))
                .collect();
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

    /// Item `i`: `i` and the numbers after it, so that its first element names it.
    fn items() -> Vec<Vec<f32>> {
        (0..ITEMS)
            .map(|i| (0..ELEMENTS).map(|j| (i + j) as f32).collect())
            .collect()
    }

    /// The pool of `programs::pool`, both devices of 1 GiB, stating each unit's seconds a step:
    /// `weighed` 0.05 s on the workstation's and 0.001 s on the laptop's, the built-in units
    /// 0.0001 s on each. The laptop saves 0.049 s on each item left.
    fn stated() -> Description {
        let mut pool = pool(1 << 30);
        for offer in &mut pool.offers {
            let weighed = if offer.device.member == "workstation" {
                0.05
            } else {
                0.001
            };
            offer.costs = [("split", 0.0001), ("weighed", weighed), ("sum", 0.0001)]
                .iter()
                .map(|&(name, seconds)| Cost {
                    unit: UnitName {
                        name: name.into(),
                        version: 1,
                    },
                    seconds_per_step: seconds,
                    band: 0.05,
                    estimate: false,
                })
                .collect();
        }
        pool
    }

    /// The job `j6`'s graph, `split`, `weighed` holding the weight `hash`, and `sum`, three parts
    /// that may each move alone, written in the directory: its path.
    fn graph(files: &Files, hash: &str) -> PathBuf {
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
        let weight = serde_json::json!([{ "hash": hash, "bytes": WEIGHT_BYTES, "keep": "site" }]);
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
    fn submit(files: &Files, start: &Path) {
        let weight: Vec<u8> = (0..WEIGHT_BYTES).map(|i| (i % 251) as u8).collect();
        let weight_file = files.dir.join("weight");
        std::fs::write(&weight_file, &weight).unwrap();
        let graph = graph(files, &mag_mar::store::hash_of(&weight));
        let mut args = vec!["submit".to_string(), path(&graph)];
        for (i, values) in items().iter().enumerate() {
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

    /// The record of the laptop's device's join.
    fn laptop_join(files: &Files) -> serde_json::Value {
        files
            .ledger()
            .into_iter()
            .find(|e| e.pointer("/change/join/offer/device/member") == Some(&"laptop".into()))
            .expect("the laptop's join in the ledger")["record"]
            .clone()
    }

    /// Runs `j6` on the workstation, the coordinator, starts the laptop once `results` of its
    /// results are counted, and waits for the job's results: the laptop's join's record, and the
    /// steps of `weighed` each member ran.
    fn run(test: &str, results_first: usize, long_from: Option<usize>) -> Ran {
        let files = Files::new("moves", test);
        let pool = stated();
        let at = free_address();
        let start = files.start(&pool, "workstation", &at, None);
        let laptop_start = files.start(&pool, "laptop", "127.0.0.1:0", Some(&at));
        let (workstation_steps, laptop_steps) = (files.path("ws-steps"), files.path("lt-steps"));
        let long = long_from.map(|i| i.to_string()).unwrap_or_default();
        let mut env = vec![(STEPS, workstation_steps.as_str())];
        if long_from.is_some() {
            env.push((LONG_FROM, long.as_str()));
        }
        let mut workstation = Program::start(&start, true, &env);
        workstation.says("serves the door");
        submit(&files, &start);

        let limit = Instant::now() + Duration::from_secs(120);
        while counted(&files).len() < results_first {
            assert!(Instant::now() < limit, "{:#?}", workstation.all_said());
            thread::sleep(Duration::from_millis(10));
        }
        env[0].1 = laptop_steps.as_str();
        let mut laptop = Program::start(&laptop_start, true, &env);
        laptop.says("joined the pool");

        let sums = results(&files, &start, "j6", ITEMS);
        for (i, (got, item)) in sums.iter().zip(items()).enumerate() {
            let want: f32 = item.iter().map(|v| v * v).sum();
            assert_eq!(got.to_bits(), want.to_bits(), "item {i}: {got}");
        }
        let mut counted = counted(&files);
        counted.sort_unstable();
        assert_eq!(counted, (0..ITEMS as u64).collect::<Vec<_>>());
        let ran = Ran {
            join: laptop_join(&files),
            workstation: steps(&workstation_steps),
            laptop: steps(&laptop_steps),
        };
        assert!(laptop.terminate().success(), "{:#?}", laptop.said);
        assert!(workstation.terminate().success(), "{:#?}", workstation.said);
        ran
    }

    struct Ran {
        join: serde_json::Value,
        workstation: Vec<u64>,
        laptop: Vec<u64>,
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
        let ran = run("long", 1, None);
        let moves = moving(&ran.join);
        let (chosen, m, _) = moves
            .iter()
            .find(|(chosen, _, _)| *chosen)
            .unwrap_or_else(|| panic!("the job did not move: {:#}", ran.join));
        assert!(chosen);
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
        // The last three items take 3 s a step, so the laptop joins with at most three left and
        // a step of 3 s in flight: 0.15 s saved at most, against 0.2 s to fetch the weight.
        let ran = run("near-end", ITEMS - 3, Some(ITEMS - 3));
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
        assert!(ran.laptop.is_empty(), "the laptop ran {:?}", ran.laptop);
        assert_eq!(ran.workstation.len(), ITEMS, "{:?}", ran.workstation);
    }
}
