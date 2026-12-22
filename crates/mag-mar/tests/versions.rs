//! The versions a loop's learner is told its batch's results were made under (graph version 4;
//! M-2): the coordinator's word, those the ledger names for the steps that made them, and not
//! what a result says of itself.
//!
//! A pool of three: `roll`, replicable, on a laptop and a phone, and `learn`, which takes 2 of
//! its results a step and gives the next version of its weight, on the workstation, which
//! coordinates. Each result says, as its own version, the one it was made under and 1000 more:
//! what a program of another build, or one that lies, might. The learner gives back for each item
//! the version it was told and the one the result says.
//!
//! The phone's copies stay under the version 0, its member waiting an hour before it changes
//! (`mag_mar::rollouts::VERSION_LAG`), and the laptop's take each version as it comes. The learner
//! runs a step once the test says so: once the items of the step after are made, and the laptop
//! was given the version the step runs under, so that its items two steps on are made under that
//! version or a later one. Both copies wait for an item when a step's are let go, so that a batch
//! has one of each as a rule, and mixes two versions; the test fails if none did.
//!
//! The loop is run twice under one name, as the second job of a name begins with the weight it was
//! submitted with and its own versions, whatever the first came to.
//!
//! A learner may also give no versions: such a loop is run to its end, its learner on a member that
//! does not coordinate, and told 0 for each result.
//!
//! The test runs without libtest's harness, so that its binary is also the members' program,
//! carrying `roll` and `learn` (`programs::main`).

#[cfg(unix)]
mod programs;

fn main() -> std::process::ExitCode {
    #[cfg(unix)]
    return programs::main(
        test::units,
        &[
            (
                "a_learner_is_told_the_versions_the_ledger_has_whatever_a_result_says",
                test::a_learner_is_told_the_versions_the_ledger_has_whatever_a_result_says,
            ),
            (
                "a_loop_whose_learner_gives_no_versions_runs_to_its_end_on_another_member",
                test::a_loop_whose_learner_gives_no_versions_runs_to_its_end_on_another_member,
            ),
        ],
    );
    #[cfg(not(unix))]
    std::process::ExitCode::SUCCESS
}

#[cfg(unix)]
mod test {
    use std::collections::{BTreeMap, BTreeSet};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::thread;
    use std::time::{Duration, Instant};

    use mag_by::{
        Change, Cost, Description, DeviceId, Dtype, Member, Offer, Tolerance, Trust, Unit as Named,
    };
    use mag_mar::unit::{self, HostTensor, Registry, Unit, UnitError, Value, Weight};

    use super::programs::{BACKEND, Files, Program, door, free_address, path};

    /// The file that holds how many steps the learner may run.
    const STEPS: &str = "MAG_MAR_TEST_LEARN_STEPS";

    /// What a result adds to its version as it says it.
    const FALSELY: u64 = 1000;

    /// K, and how old a result may be: older than the last version, so that none is stale.
    const K: u64 = 2;
    const STALE: u64 = 8;

    /// The items of a job, and so its learner's steps, K a step.
    const N: u64 = 12;

    /// `roll`, version 1: `[x, the version it runs under and 1000 more]`, the version as the first
    /// 4 of its weight's 8 bytes say it. The other 4 say which learner made it, so that no two
    /// jobs' versions are one blob: the laptop is given each.
    struct Roll {
        version: u64,
    }

    fn version_of(path: &Path) -> u64 {
        let bytes = std::fs::read(path).unwrap();
        u32::from_le_bytes(*bytes.first_chunk().unwrap()).into()
    }

    impl Roll {
        fn make(weights: &[Weight<'_>]) -> Result<Box<dyn Unit>, UnitError> {
            let [weight] = weights else {
                return Err(UnitError::Weights {
                    unit: "roll",
                    holds: 1,
                    given: weights.len(),
                });
            };
            let version = version_of(weight.path);
            Ok(Box::new(Roll { version }))
        }
    }

    impl Unit for Roll {
        fn step(&mut self, inputs: &[Value]) -> Result<Vec<Value>, UnitError> {
            let (x, _) = unit::one_f32("roll", inputs)?;
            let says = (self.version + FALSELY) as f32;
            let mut bytes = x.bytes.clone();
            bytes.extend(says.to_le_bytes());
            Ok(vec![Value::Host(HostTensor {
                dtype: Dtype::F32,
                shape: vec![2],
                bytes,
            })])
        }

        fn weight(&mut self, _: usize, weight: Weight<'_>) -> Result<bool, UnitError> {
            self.version = version_of(weight.path);
            Ok(true)
        }
    }

    /// `learn`, version 1: once [`STEPS`] lets it run its step, the weight's next version, its
    /// number and the learner's, 4 bytes each, and for each item `[x, the version told, the
    /// version the result says]`. `tell`, version 1, is `learn` without the weight's versions.
    struct Learn {
        gives: bool,
        /// Which of its program's learners it is, from 1.
        learner: u32,
        steps: u32,
        told: Vec<u64>,
    }

    impl Learn {
        fn learn(weights: &[Weight<'_>]) -> Result<Box<dyn Unit>, UnitError> {
            Learn::make("learn", weights, true)
        }

        fn tell(weights: &[Weight<'_>]) -> Result<Box<dyn Unit>, UnitError> {
            Learn::make("tell", weights, false)
        }

        fn make(
            unit: &'static str,
            weights: &[Weight<'_>],
            gives: bool,
        ) -> Result<Box<dyn Unit>, UnitError> {
            static MADE: AtomicU32 = AtomicU32::new(0);
            unit::no_weights(unit, weights)?;
            Ok(Box::new(Learn {
                gives,
                learner: MADE.fetch_add(1, Ordering::Relaxed) + 1,
                steps: 0,
                told: vec![],
            }))
        }
    }

    impl Unit for Learn {
        fn step(&mut self, inputs: &[Value]) -> Result<Vec<Value>, UnitError> {
            let [Value::Host(batch)] = inputs else {
                return Err(UnitError::Inputs {
                    unit: "learn",
                    takes: 1,
                    given: inputs.len(),
                });
            };
            let steps = PathBuf::from(std::env::var_os(STEPS).expect("its steps' file"));
            let may = || -> u32 {
                std::fs::read_to_string(&steps)
                    .unwrap()
                    .parse()
                    .unwrap_or(0)
            };
            while may() <= self.steps {
                thread::sleep(Duration::from_millis(5));
            }
            self.steps += 1;
            let told = std::mem::take(&mut self.told);
            let rows = batch.bytes.as_chunks::<8>().0;
            assert_eq!(told.len(), rows.len(), "told before each step");
            let mut bytes = Vec::new();
            for (row, version) in rows.iter().zip(&told) {
                bytes.extend(&row[..4]);
                bytes.extend((*version as f32).to_le_bytes());
                bytes.extend(&row[4..]);
            }
            let version = self.gives.then(|| HostTensor {
                dtype: Dtype::Bytes,
                shape: vec![8],
                bytes: [self.steps, self.learner].map(u32::to_le_bytes).concat(),
            });
            let told = HostTensor {
                dtype: Dtype::F32,
                shape: vec![rows.len() as u64, 3],
                bytes,
            };
            Ok(version.into_iter().chain([told]).map(Value::Host).collect())
        }

        fn versions(&mut self, versions: &[u64]) {
            self.told = versions.to_vec();
        }

        fn state(&self) -> Result<Vec<(String, HostTensor)>, UnitError> {
            Ok(vec![])
        }
    }

    /// The units of the program this binary is: `mag-mar`'s own, `roll`, `learn` and `tell`.
    pub fn units() -> Registry {
        let mut units = Registry::builtin();
        units.register("roll", 1, Roll::make);
        units.register("learn", 1, Learn::learn);
        units.register("tell", 1, Learn::tell);
        units
    }

    /// The pool's members, the one that coordinates first.
    const MEMBERS: [&str; 3] = ["workstation", "laptop", "phone"];

    /// The pool: `learner`, whose device holds the part `learn` and no copy beside it, and two
    /// more, each of whose holds a copy and not `learn`.
    fn pool(learner: &str) -> Description {
        let member = |name: &str| Member {
            name: name.into(),
            trust: Trust::Owner,
            give_back_seconds: 10.0,
            units: None,
            fetch_bytes_per_second: None,
        };
        let offer = |member: &str| {
            let (memory, units, seconds): (u64, &[&str], f64) = if member == learner {
                (512 + 32, &["learn", "tell"], 0.2)
            } else {
                (256, &["roll"], 0.01)
            };
            let cost = |unit: &&str| Cost {
                unit: Named {
                    name: unit.to_string(),
                    version: 1,
                },
                seconds_per_step: seconds,
                band: 0.05,
                estimate: false,
            };
            Offer {
                device: DeviceId {
                    member: member.into(),
                    index: 0,
                },
                backend: BACKEND,
                memory_bytes: memory << 20,
                tolerances: vec![Tolerance::F32],
                dtypes: vec![Dtype::F32],
                costs: units.iter().map(cost).collect(),
            }
        };
        Description {
            at: 0.0,
            members: MEMBERS.map(member).to_vec(),
            offers: MEMBERS.map(offer).to_vec(),
            jobs: vec![],
            formats: vec![],
        }
    }

    /// Starts the pool's programs, the workstation's first. The phone's copies change no version
    /// of their weight in this test's time, and a learner runs the steps the file `steps` says.
    /// The file the workstation started from, and the programs.
    fn begin(files: &Files, learner: &str, steps: &Path) -> (PathBuf, Vec<Program>) {
        let (pool, steps) = (pool(learner), path(steps));
        let at = free_address();
        let mut programs = Vec::new();
        for member in MEMBERS {
            let first = member == MEMBERS[0];
            let others: Vec<&str> = MEMBERS.into_iter().filter(|m| *m != member).collect();
            let dials = if first {
                (at.as_str(), None)
            } else {
                ("127.0.0.1:0", Some(at.as_str()))
            };
            let start = files.start_among(&pool, member, dials, &others);
            let lag = if member == "phone" { "3600" } else { "0" };
            let env = [
                (STEPS, steps.as_str()),
                (mag_mar::rollouts::VERSION_LAG, lag),
            ];
            let mut program = Program::start(&start, true, &env);
            program.says(if first {
                "serves the door"
            } else {
                "joined the pool"
            });
            programs.push(program);
        }
        (files.dir.join("workstation.json"), programs)
    }

    /// Submits the loop with its items, the item `i` the number `i`, and version 0 of its weight.
    /// Its learner gives the weight's versions if `gives`.
    fn submit(files: &Files, start: &Path, gives: bool) {
        let weight = files.dir.join("weight");
        std::fs::write(&weight, [0; 8]).unwrap();
        let graph = graph(files, &mag_mar::store::hash_of(&[0; 8]), gives);
        let mut args = vec!["submit".to_string(), path(&graph)];
        for i in 0..N {
            let item = files.f32_file(&format!("x{i}"), "x", &[i as f32]);
            args.extend(["--item".into(), "x".into(), path(&item)]);
        }
        args.extend(["--weight".into(), path(&weight)]);
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        let (code, said, _) = door(start, &args);
        assert_eq!(code, Some(0), "{said}");
    }

    /// Waits until the ledger has of the loop submitted last what `until` asks: at most 60 s.
    fn wait(
        files: &Files,
        programs: &mut [Program],
        what: &str,
        until: &dyn Fn(&Lines) -> bool,
    ) -> Lines {
        let limit = Instant::now() + Duration::from_secs(60);
        loop {
            let l = lines(files);
            if until(&l) {
                return l;
            }
            if Instant::now() > limit {
                let said: Vec<Vec<String>> =
                    programs.iter_mut().map(|p| p.all_said().to_vec()).collect();
                panic!("not {what} in 60 s: {said:#?}");
            }
            thread::sleep(Duration::from_millis(10));
        }
    }

    /// What the learner made of each item of the loop, which is done, its files written to the
    /// directory `to`.
    fn rows(files: &Files, start: &Path, to: &str) -> Vec<Vec<f32>> {
        let dir = files.dir.join(to);
        // The job's end is in the ledger's file a moment before the door answers by it.
        let limit = Instant::now() + Duration::from_secs(60);
        loop {
            let (code, said, _) = door(start, &["result", "loop", &path(&dir)]);
            if code == Some(0) {
                break;
            }
            let yet = said.contains("is not done") && Instant::now() < limit;
            assert!(yet, "{said}");
            thread::sleep(Duration::from_millis(20));
        }
        let row = |item: u64| {
            let file = std::fs::read(dir.join(format!("learn-{item}.safetensors"))).unwrap();
            let tensors = safetensors::SafeTensors::deserialize(&file).unwrap();
            let row = tensors.tensor("learn").unwrap();
            (row.data().as_chunks().0.iter())
                .map(|e| f32::from_le_bytes(*e))
                .collect()
        };
        (0..N).map(row).collect()
    }

    /// The loop's graph, of the job `loop`, the weight's version 0 the blob `weight`, and its next
    /// ones the learner's if it `gives` them. Its path.
    fn graph(files: &Files, weight: &str, gives: bool) -> PathBuf {
        let part = |name: &str, unit: &str, mark: &str, memory: u64, weights: serde_json::Value| {
            serde_json::json!({
                "name": name, "unit": { "name": unit, "version": 1 }, "mark": mark,
                "step": "item", "memory_bytes": memory << 20, "weights": weights,
                "tolerance": "f32"
            })
        };
        let weight = serde_json::json!([{ "hash": weight, "bytes": 8, "keep": "site" }]);
        let learner = if gives { "learn" } else { "tell" };
        let mut graph = serde_json::json!({
            "format": "mag-graph",
            "version": 4,
            "job": { "name": "loop", "priority": 1, "seed": 7 },
            "inputs": [{ "name": "x", "bytes": 4, "keep": "site" }],
            "parts": [
                part("roll", "roll", "replicable", 64, weight),
                part("learn", learner, "atomic", 512, serde_json::json!([]))
            ],
            "chains": [],
            "edges": [
                { "from": "x", "to": "roll", "dtype": "f32", "bytes": 4 },
                {
                    "from": "roll", "to": "learn", "dtype": "f32", "bytes": 8,
                    "take": K, "stale": STALE
                },
                { "from": "learn", "dtype": "bytes", "bytes": 0 },
                {
                    "from": "learn", "dtype": "bytes", "bytes": 0,
                    "version_of": { "part": "roll", "blob": 0 }
                },
                { "from": "learn", "dtype": "f32", "bytes": 12 }
            ]
        });
        if !gives {
            // Without versions nothing is stale, and the graph's check asks that none be said.
            let edges = graph["edges"].as_array_mut().unwrap();
            edges.remove(3);
            edges[1].as_object_mut().unwrap().remove("stale");
        }
        let text = serde_json::to_string_pretty(&graph).unwrap();
        mag_by::Graph::from_json(&text).unwrap();
        let file = files.dir.join("loop.json");
        std::fs::write(&file, text).unwrap();
        file
    }

    /// What the ledger has of the job submitted last.
    #[derive(Default)]
    struct Lines {
        /// The steps of `roll`: the item, the member and the version.
        rolls: Vec<(u64, String, u64)>,
        /// The results of `roll` taken: the item, and the version of the step that made it, the
        /// last of the item's on the member that made it.
        taken: BTreeMap<u64, u64>,
        /// What each step of the learner took.
        took: Vec<Vec<u64>>,
        /// The versions given the laptop.
        given: BTreeSet<u64>,
        stale: usize,
        done: bool,
    }

    fn lines(files: &Files) -> Lines {
        let mut l = Lines::default();
        for e in files.ledger() {
            let change: Change = serde_json::from_value(e["change"].clone()).unwrap();
            match change {
                Change::Submit { .. } => l = Lines::default(),
                Change::Step {
                    part,
                    item,
                    device,
                    version,
                    took,
                    ..
                } => match part.as_str() {
                    "roll" => l.rolls.push((item, device.member, version)),
                    _ => l.took.push(took),
                },
                Change::Result {
                    part, item, member, ..
                } if part == "roll" => {
                    let made = l.rolls.iter().rfind(|r| r.0 == item && r.1 == member);
                    l.taken.insert(item, made.expect("written before it").2);
                }
                Change::WeightsGiven {
                    member, version, ..
                } if member == "laptop" => {
                    l.given.insert(version);
                }
                Change::Stale { .. } => l.stale += 1,
                Change::Done { .. } => l.done = true,
                Change::Failed { failure, .. } => panic!("the loop failed: {failure}"),
                _ => {}
            }
        }
        l
    }

    pub fn a_learner_is_told_the_versions_the_ledger_has_whatever_a_result_says() {
        let files = Files::new("versions", "told");
        let steps = files.dir.join("steps");
        std::fs::write(&steps, "0").unwrap();
        let (start, mut programs) = begin(&files, "workstation", &steps);
        for run in ["first", "second"] {
            std::fs::write(&steps, "0").unwrap();
            submit(&files, &start, true);
            // Its step is let run once the items of the step after are made, one by each copy,
            // and the laptop holds the version it runs under.
            for step in 0..N / K {
                let made = ((step + 2) * K).min(N) as usize;
                let what = format!("ready for step {step} of the {run} loop");
                wait(&files, &mut programs, &what, &|l| {
                    let items: BTreeSet<u64> = l.rolls.iter().map(|r| r.0).collect();
                    items.len() >= made && (step == 0 || l.given.contains(&step))
                });
                std::fs::write(&steps, (step + 1).to_string()).unwrap();
            }
            let what = format!("done with the {run} loop");
            let l = wait(&files, &mut programs, &what, &|l| {
                l.done && l.took.len() as u64 == N / K
            });
            assert_eq!(l.stale, 0, "the {run} loop");
            let ran = &l.taken;
            assert_eq!(ran.len() as u64, N, "the {run} loop");
            for (item, row) in (0u64..).zip(rows(&files, &start, run)) {
                let is = [item, ran[&item], ran[&item] + FALSELY].map(|v| v as f32);
                assert_eq!(row, is, "the {run} loop, item {item}");
            }
            // The first job's versions are not the second's: both began under 0, and came to
            // run batches of two versions, the phone's under 0 still.
            let mixed: Vec<Vec<u64>> = (l.took.iter())
                .map(|items| items.iter().map(|i| ran[i]).collect::<Vec<u64>>())
                .filter(|versions| versions.iter().any(|v| *v != versions[0]))
                .collect();
            println!("the {run} loop: batches of two versions {mixed:?}");
            assert!(!mixed.is_empty(), "the {run} loop: {:?}", l.rolls);
            for (item, member, version) in &l.rolls {
                assert!(member == "laptop" || *version == 0, "item {item}");
            }
            for (step, items) in (0..).zip(&l.took) {
                assert!(
                    items.iter().all(|i| ran[i] <= step),
                    "the {run} loop: {ran:?}"
                );
            }
        }
    }

    /// Each step of the learner is in the ledger, none waits for a version, and the job ends with
    /// the learner's state, the one thing it sends of opaque bytes. The coordinator takes what the
    /// learner sends from a channel, by the edge it is on.
    pub fn a_loop_whose_learner_gives_no_versions_runs_to_its_end_on_another_member() {
        let files = Files::new("versions", "none");
        let steps = files.dir.join("steps");
        std::fs::write(&steps, (N / K).to_string()).unwrap();
        let (start, mut programs) = begin(&files, "laptop", &steps);
        submit(&files, &start, false);
        let l = wait(&files, &mut programs, "done", &|l| {
            l.done && l.took.len() as u64 == N / K
        });
        let mut took = l.took.concat();
        took.sort_unstable();
        assert_eq!(took, Vec::from_iter(0..N));
        assert!(l.taken.values().all(|version| *version == 0));
        for (item, row) in (0..).zip(rows(&files, &start, "results")) {
            assert_eq!(row, [item, 0, FALSELY].map(|v| v as f32), "item {item}");
        }
    }
}
