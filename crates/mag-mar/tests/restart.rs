//! A coordinator killed while a member's parts run, and started again on its ledger at its
//! address (mag.md 8.8, rule 6; M-1's restart): the parts running are not interrupted, no result
//! is lost or counted twice, the door answers no one while it is down, and a job that was waiting
//! still waits, its time waited kept.
//!
//! The member is this test's binary as a program of one's own, carrying `slow`, a unit whose
//! steps take long enough for the coordinator to be killed among them, and which writes down
//! each step it runs. The test runs without libtest's harness, so that its binary is also that
//! program (`programs::main`).

#[cfg(unix)]
mod programs;

fn main() -> std::process::ExitCode {
    #[cfg(unix)]
    return programs::main(
        test::units,
        &[(
            "a_coordinator_killed_while_parts_run_takes_them_up_where_they_are",
            test::a_coordinator_killed_while_parts_run_takes_them_up_where_they_are,
        )],
    );
    #[cfg(not(unix))]
    std::process::ExitCode::SUCCESS
}

#[cfg(unix)]
mod test {
    use std::io::Write;
    use std::thread;
    use std::time::{Duration, Instant};

    use mag_mar::unit::{self, HostTensor, Registry, Unit, UnitError, Value, Weight};

    use super::programs::{Files, Program, door, free_address, graph, pool, results, submit};

    /// The file each step of `slow` is written down in, a line each: its item's first element.
    const STEPS: &str = "MAG_MAR_TEST_STEPS";

    /// How long each step of `slow` takes, beyond its arithmetic.
    const SLOW: Duration = Duration::from_millis(40);

    const ELEMENTS: usize = 8;
    const ITEMS: usize = 40;

    /// `slow`, version 1: `square`'s arithmetic, each step taking [`SLOW`] longer, and written
    /// down in the file [`STEPS`] names.
    struct Slow {
        steps: std::fs::File,
    }

    impl Slow {
        fn make(weights: &[Weight<'_>]) -> Result<Box<dyn Unit>, UnitError> {
            unit::no_weights("slow", weights)?;
            let path = std::env::var_os(STEPS).expect("the file its steps are written in");
            let steps = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .unwrap();
            Ok(Box::new(Slow { steps }))
        }
    }

    impl Unit for Slow {
        fn step(&mut self, inputs: &[Value]) -> Result<Vec<Value>, UnitError> {
            let (x, _) = unit::one_f32("slow", inputs)?;
            thread::sleep(SLOW);
            let values: Vec<f32> = x
                .bytes
                .chunks_exact(4)
                .map(|e| f32::from_le_bytes([e[0], e[1], e[2], e[3]]))
                .collect();
            writeln!(self.steps, "{}", values[0]).unwrap();
            Ok(vec![Value::Host(HostTensor {
                dtype: x.dtype,
                shape: x.shape.clone(),
                bytes: values.iter().flat_map(|v| (v * v).to_le_bytes()).collect(),
            })])
        }
    }

    /// The units of the program this binary is: `mag-mar`'s own, and `slow`.
    pub fn units() -> Registry {
        let mut units = Registry::builtin();
        units.register("slow", 1, Slow::make);
        units
    }

    /// Item `i`: `i` and the numbers after it, so that its first element names it.
    fn items() -> Vec<Vec<f32>> {
        (0..ITEMS)
            .map(|i| (0..ELEMENTS).map(|j| (i + j) as f32).collect())
            .collect()
    }

    /// The steps `slow` has run, by their items, in the order run.
    fn steps(files: &Files) -> Vec<u64> {
        std::fs::read_to_string(files.dir.join("steps"))
            .unwrap_or_default()
            .lines()
            .map(|l| l.parse::<f32>().unwrap() as u64)
            .collect()
    }

    /// The items of `job` whose results the ledger counts, in the order counted.
    fn counted(files: &Files, job: &str) -> Vec<u64> {
        files
            .ledger()
            .iter()
            .filter_map(|e| e.pointer("/change/result"))
            .filter(|r| r["job"] == job)
            .map(|r| r["item"].as_u64().unwrap())
            .collect()
    }

    /// The door's status at `start`, as JSON.
    fn status(start: &std::path::Path) -> serde_json::Value {
        let (code, said, answer) = door(start, &["status"]);
        assert_eq!(code, Some(0), "{said}");
        serde_json::from_str(&answer).unwrap()
    }

    /// The job `job` as the status holds it.
    fn held<'a>(status: &'a serde_json::Value, job: &str) -> &'a serde_json::Value {
        status
            .pointer("/status/pool/jobs")
            .and_then(|j| j.as_array())
            .unwrap_or_else(|| panic!("{status:#}"))
            .iter()
            .find(|h| h["arrangement"]["job"] == job)
            .unwrap_or_else(|| panic!("no `{job}` in {status:#}"))
    }

    pub fn a_coordinator_killed_while_parts_run_takes_them_up_where_they_are() {
        let files = Files::new("restart", "mid-run");
        // The workstation's device holds no part, so that every part runs on the laptop, whose
        // runners the kill does not touch.
        let pool = pool(1 << 10);
        let at = free_address();
        let start = files.start(&pool, "workstation", &at, None);
        let laptop_start = files.start(&pool, "laptop", "127.0.0.1:0", Some(&at));
        let mut workstation = Program::start(&start, false, &[]);
        workstation.says("serves the door");
        let steps_file = files.path("steps");
        let mut laptop = Program::start(&laptop_start, true, &[(STEPS, &steps_file)]);
        laptop.says("joined the pool");

        // A job no member can run, `cube` being no one's unit: it waits.
        let cubes = graph(&files, "cubes", "cube", ELEMENTS);
        let (code, said, _) = submit(&files, &start, &cubes, &items()[..1]);
        assert_eq!(code, Some(3), "{said}");
        // The job that runs, its parts on the laptop.
        let slows = graph(&files, "slows", "slow", ELEMENTS);
        let (code, said, _) = submit(&files, &start, &slows, &items());
        assert_eq!(code, Some(0), "{said}");

        // Killed once a few results are counted, and the laptop is among its steps.
        let limit = Instant::now() + Duration::from_secs(60);
        while counted(&files, "slows").len() < 5 {
            assert!(
                Instant::now() < limit,
                "no results: {:#?}",
                laptop.all_said()
            );
            thread::sleep(Duration::from_millis(10));
        }
        let before = status(&start);
        let waited = held(&before, "cubes")["waited_seconds"].as_f64().unwrap();
        workstation.kill();
        let at_kill = steps(&files).len();
        assert!(
            at_kill < ITEMS,
            "every step ran before the kill: make `slow` slower"
        );

        // While it is down the door answers no one, and the laptop's parts run on.
        let (code, said, _) = door(&start, &["status"]);
        assert_eq!(code, Some(5), "{said}");
        let (code, said, _) = submit(&files, &start, &cubes, &items()[..1]);
        assert_eq!(code, Some(5), "{said}");
        let limit = Instant::now() + Duration::from_secs(10);
        while steps(&files).len() <= at_kill {
            assert!(
                Instant::now() < limit,
                "the laptop's parts stopped with the coordinator"
            );
            thread::sleep(Duration::from_millis(10));
        }

        // Started again on its ledger, at its address: the laptop joins again, and the job
        // runs to its end.
        let mut again = Program::start(&start, false, &[]);
        again.says("serves the door");
        let results = results(&files, &start, "slows", ITEMS);
        for (i, (got, item)) in results.iter().zip(items()).enumerate() {
            let want: f32 = item.iter().map(|v| v * v).sum();
            assert_eq!(got.to_bits(), want.to_bits(), "item {i}: {got}");
        }

        // Each item's result counted once across both coordinators, and each item's step run
        // once: no part was started again, nor any step run twice.
        let mut counted = counted(&files, "slows");
        counted.sort_unstable();
        assert_eq!(counted, (0..ITEMS as u64).collect::<Vec<_>>());
        let mut ran = steps(&files);
        ran.sort_unstable();
        assert_eq!(ran, (0..ITEMS as u64).collect::<Vec<_>>());
        // Each step in the ledger once, those run while the coordinator was down among them.
        let mut recorded: Vec<u64> = files
            .ledger()
            .iter()
            .filter_map(|e| e.pointer("/change/step"))
            .filter(|s| s["job"] == "slows" && s["part"] == "slow")
            .map(|s| s["item"].as_u64().unwrap())
            .collect();
        recorded.sort_unstable();
        assert_eq!(
            recorded,
            (0..ITEMS as u64).collect::<Vec<_>>(),
            "steps in the ledger"
        );
        assert!(
            !laptop
                .all_said()
                .iter()
                .any(|l| l.contains("stopped its parts")),
            "{:#?}",
            laptop.said
        );

        // The job that waited waits still, its time waited kept.
        let after = status(&start);
        let cubes_now = held(&after, "cubes");
        assert!(
            cubes_now["arrangement"]["places"]
                .as_array()
                .unwrap()
                .iter()
                .all(|p| p == "waiting"),
            "{cubes_now:#}"
        );
        assert!(
            cubes_now["waited_seconds"].as_f64().unwrap() >= waited,
            "waited {waited} s before, {cubes_now:#} after"
        );

        assert!(laptop.terminate().success(), "{:#?}", laptop.said);
        assert!(again.terminate().success(), "{:#?}", again.said);
    }
}
