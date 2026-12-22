//! A part whose unit panics, as one over a library that does so when its device is out of memory:
//! the part fails with what the panic said, as it does where its unit refuses a step, and its job
//! ends. The member runs on, and its other jobs with it. A panic that ended the part's runner and
//! no more was said to nobody, and the job held its devices for good.
//!
//! The pool is whole: the workstation's program, its coordinator, and the laptop's, each this
//! test's binary carrying units that panic at a number. The test runs without libtest's harness, so
//! that its binary is also those programs (`programs::main`).

#[cfg(unix)]
mod programs;

fn main() -> std::process::ExitCode {
    #[cfg(unix)]
    return programs::main(
        test::units,
        &[
            (
                "a_copy_whose_unit_panics_fails_its_job",
                test::a_copy_whose_unit_panics_fails_its_job,
            ),
            (
                "a_learner_whose_unit_panics_fails_its_job",
                test::a_learner_whose_unit_panics_fails_its_job,
            ),
            (
                "a_learner_whose_unit_panics_as_it_is_told_the_versions_fails_its_job",
                test::a_learner_whose_unit_panics_as_it_is_told_the_versions_fails_its_job,
            ),
            (
                "a_part_whose_unit_panics_in_a_step_or_as_it_is_made_fails_its_job",
                test::a_part_whose_unit_panics_in_a_step_or_as_it_is_made_fails_its_job,
            ),
        ],
    );
    #[cfg(not(unix))]
    std::process::ExitCode::SUCCESS
}

#[cfg(unix)]
mod test {
    use std::path::{Path, PathBuf};
    use std::thread;
    use std::time::{Duration, Instant};

    use mag_mar::unit::{self, HostTensor, Registry, Unit, UnitError, Value, Weight};

    use super::programs::{Files, Program, free_address, graph, pool, results, submit};

    /// How long the test waits for a job to fail: more than any machine takes.
    const PATIENCE: Duration = Duration::from_secs(120);

    /// The number at which `roll` panics, and the one at which `learn` does.
    const ROLL_PANICS: f32 = -1.0;
    const LEARN_PANICS: f32 = -2.0;

    /// What each says as it panics.
    const WHY: &str = "out of the device's memory, a test's";

    /// `roll` and `same`, version 1: its one number, or its tensor, as it came; it panics where the
    /// first number is [`ROLL_PANICS`].
    struct Same;

    impl Unit for Same {
        fn step(&mut self, inputs: &[Value]) -> Result<Vec<Value>, UnitError> {
            let (x, _) = unit::one_f32("same", inputs)?;
            assert_ne!(x.bytes[..4], ROLL_PANICS.to_le_bytes(), "{WHY}");
            Ok(vec![Value::Host(x.clone())])
        }
    }

    /// `learn`, version 1: its batch as it came; it panics at one that holds [`LEARN_PANICS`].
    struct Learn;

    impl Unit for Learn {
        fn step(&mut self, inputs: &[Value]) -> Result<Vec<Value>, UnitError> {
            let [Value::Host(batch)] = inputs else {
                panic!("the learner takes its batch");
            };
            let mut numbers = batch.bytes.chunks(4);
            if numbers.any(|x| x == LEARN_PANICS.to_le_bytes()) {
                // Of a `&str`, as `panic!` with no argument, where the other's is of a `String`.
                std::panic::panic_any(WHY);
            }
            Ok(vec![Value::Host(batch.clone())])
        }

        fn state(&self) -> Result<Vec<(String, HostTensor)>, UnitError> {
            Ok(vec![])
        }
    }

    /// `told`, version 1: `learn`, which panics as it is told the versions of its batch.
    struct Told;

    impl Unit for Told {
        fn step(&mut self, inputs: &[Value]) -> Result<Vec<Value>, UnitError> {
            Learn.step(inputs)
        }

        fn versions(&mut self, _: &[u64]) {
            panic!("{WHY}");
        }

        fn state(&self) -> Result<Vec<(String, HostTensor)>, UnitError> {
            Learn.state()
        }
    }

    fn unmade(_: &[Weight<'_>]) -> Result<Box<dyn Unit>, UnitError> {
        panic!("{WHY}");
    }

    /// The units of the program this binary is: `mag-mar`'s own, `roll`, `same`, `learn`, `told`
    /// and `unmade`, which panics as it is made.
    pub fn units() -> Registry {
        let mut units = Registry::builtin();
        units.register("roll", 1, |_| Ok(Box::new(Same)));
        units.register("same", 1, |_| Ok(Box::new(Same)));
        units.register("learn", 1, |_| Ok(Box::new(Learn)));
        units.register("told", 1, |_| Ok(Box::new(Told)));
        units.register("unmade", 1, unmade);
        units
    }

    /// The pool of the workstation, whose device `learn` does not fit, and the laptop, running:
    /// their programs, and the coordinator's start file.
    fn running(files: &Files) -> ([Program; 2], PathBuf) {
        let pool = pool(256 << 20);
        let at = free_address();
        let start = files.start(&pool, "workstation", &at, None);
        let mut workstation = Program::start(&start, true, &[]);
        workstation.says("serves the door");
        let joins = files.start(&pool, "laptop", "127.0.0.1:0", Some(&at));
        let mut laptop = Program::start(&joins, true, &[]);
        laptop.says("joined the pool");
        ([workstation, laptop], start)
    }

    /// The graph file of the job `loop`: `roll`, in copies, on the input `numbers` of one f32 an
    /// item, taken two at a time by `learn`, of the unit `learner`, which writes each item's
    /// result.
    fn loops(files: &Files, learner: &str) -> PathBuf {
        let part = |name: &str, unit: &str, mark: &str, memory: u64| {
            serde_json::json!({
                "name": name, "unit": { "name": unit, "version": 1 }, "mark": mark,
                "step": "item", "memory_bytes": memory, "weights": [], "tolerance": "f32"
            })
        };
        let graph = serde_json::json!({
            "format": "mag-graph",
            "version": 4,
            "job": { "name": "loop", "priority": 1 },
            "inputs": [{ "name": "numbers", "bytes": 4, "keep": "site" }],
            "parts": [
                part("roll", "roll", "replicable", 1 << 20),
                part("learn", learner, "atomic", 512 << 20)
            ],
            "chains": [],
            "edges": [
                { "from": "numbers", "to": "roll", "dtype": "f32", "bytes": 4 },
                { "from": "roll", "to": "learn", "dtype": "f32", "bytes": 4, "take": 2 },
                { "from": "learn", "dtype": "bytes", "bytes": 0 },
                { "from": "learn", "dtype": "f32", "bytes": 4 }
            ]
        });
        let file = files.dir.join("loop.json");
        std::fs::write(&file, graph.to_string()).unwrap();
        file
    }

    /// Submits the job of `graph` on `items`, and waits until the ledger says that it failed: its
    /// failure, as the ledger has it.
    fn fails(
        files: &Files,
        (start, job): (&Path, &str),
        graph: &Path,
        items: &[Vec<f32>],
    ) -> serde_json::Value {
        let (code, said, _) = submit(files, start, graph, items);
        assert_eq!(code, Some(0), "{said}");
        let limit = Instant::now() + PATIENCE;
        loop {
            for entry in files.ledger() {
                let change = &entry["change"];
                assert_ne!(change["done"]["job"], job, "`{job}` is done");
                if change["failed"]["job"] == job {
                    return change["failed"]["failure"].clone();
                }
            }
            assert!(Instant::now() < limit, "`{job}` neither failed nor ended");
            thread::sleep(Duration::from_millis(20));
        }
    }

    /// Runs a job of parts on both members to its end: each runs on.
    fn runs_on(files: &Files, start: &Path) {
        let items: Vec<Vec<f32>> = (0..4).map(|i| vec![i as f32; 4]).collect();
        let after = graph(files, "after", "same", 4);
        let (code, said, _) = submit(files, start, &after, &items);
        assert_eq!(code, Some(0), "{said}");
        assert_eq!(results(files, start, "after", 4).len(), 4);
    }

    pub fn a_copy_whose_unit_panics_fails_its_job() {
        let files = Files::new("fails", "copy");
        let (_programs, start) = running(&files);
        let mut items: Vec<Vec<f32>> = (0..8).map(|i| vec![i as f32]).collect();
        items[5] = vec![ROLL_PANICS];
        let failure = fails(&files, (&start, "loop"), &loops(&files, "learn"), &items);
        assert_eq!(
            (&failure["part"], &failure["item"]),
            (&"roll".into(), &5.into())
        );
        let reason = failure["reason"].as_str().unwrap();
        assert!(
            reason.contains("its unit refused the step: it panicked"),
            "{reason}"
        );
        assert!(reason.contains(WHY), "{reason}");
        runs_on(&files, &start);
    }

    pub fn a_learner_whose_unit_panics_fails_its_job() {
        let files = Files::new("fails", "learner");
        let (_programs, start) = running(&files);
        let mut items: Vec<Vec<f32>> = (0..8).map(|i| vec![i as f32]).collect();
        items[5] = vec![LEARN_PANICS];
        let failure = fails(&files, (&start, "loop"), &loops(&files, "learn"), &items);
        assert_eq!(
            (&failure["part"], &failure["member"]),
            (&"learn".into(), &"laptop".into())
        );
        let reason = failure["reason"].as_str().unwrap();
        assert!(
            reason.contains("its unit refused the step: it panicked"),
            "{reason}"
        );
        assert!(reason.contains(WHY), "{reason}");
        runs_on(&files, &start);
    }

    /// The versions its batch's results were made under are told the unit in a call of its own,
    /// before the step: a panic there fails the job as one in the step does.
    pub fn a_learner_whose_unit_panics_as_it_is_told_the_versions_fails_its_job() {
        let files = Files::new("fails", "versions");
        let (_programs, start) = running(&files);
        let items: Vec<Vec<f32>> = (0..4).map(|i| vec![i as f32]).collect();
        let failure = fails(&files, (&start, "loop"), &loops(&files, "told"), &items);
        assert_eq!(
            (&failure["part"], &failure["member"]),
            (&"learn".into(), &"laptop".into())
        );
        let reason = failure["reason"].as_str().unwrap();
        assert!(
            reason.contains("its unit did not take its batch's versions: it panicked"),
            "{reason}"
        );
        assert!(reason.contains(WHY), "{reason}");
        runs_on(&files, &start);
    }

    /// The runner of a job's parts, one after another: a part's unit that panics in its step, and
    /// one that panics as it is made, before any item.
    pub fn a_part_whose_unit_panics_in_a_step_or_as_it_is_made_fails_its_job() {
        let files = Files::new("fails", "parts");
        let (_programs, start) = running(&files);
        let mut items: Vec<Vec<f32>> = (0..4).map(|i| vec![i as f32; 4]).collect();
        let made = graph(&files, "made", "unmade", 4);
        let failure = fails(&files, (&start, "made"), &made, &items);
        assert_eq!(
            (&failure["part"], &failure["item"]),
            (&"unmade".into(), &().into())
        );
        let reason = failure["reason"].as_str().unwrap();
        assert!(
            reason.contains("its unit could not be made: it panicked"),
            "{reason}"
        );
        assert!(reason.contains(WHY), "{reason}");
        items[2] = vec![ROLL_PANICS; 4];
        let steps = graph(&files, "steps", "same", 4);
        let failure = fails(&files, (&start, "steps"), &steps, &items);
        assert_eq!(
            (&failure["part"], &failure["item"]),
            (&"same".into(), &2.into())
        );
        let reason = failure["reason"].as_str().unwrap();
        assert!(reason.contains(WHY), "{reason}");
        runs_on(&files, &start);
    }
}
