//! A job with state, end to end (M-6.4): forward parts and their back parts, each pair one unit
//! that trains, run one item at a time, the item's step back after its step; each pair's state
//! sent once after the last item, and written at the door beside the results. Whole on one member,
//! and divided across two, the weights are the same, bit for bit, as the same arithmetic run here
//! in order, so that no item is applied twice or skipped. A coordinator begun again while such a
//! job runs ends it as failed, as does a member of it let go for its silence, heard again.
//!
//! The members are this test's binary as a program of one's own, carrying `scale` and `first`,
//! units that train; the test runs without libtest's harness, so that its binary is also that
//! program (`programs::main`).

#[cfg(unix)]
mod programs;

fn main() -> std::process::ExitCode {
    #[cfg(unix)]
    return programs::main(
        test::units,
        &[
            (
                "a_job_with_state_trains_on_one_member_and_its_states_are_written",
                test::a_job_with_state_trains_on_one_member_and_its_states_are_written,
            ),
            (
                "a_job_with_state_divided_across_two_members_trains_as_it_would_whole",
                test::a_job_with_state_divided_across_two_members_trains_as_it_would_whole,
            ),
            (
                "a_coordinator_begun_again_while_a_job_with_state_runs_ends_it",
                test::a_coordinator_begun_again_while_a_job_with_state_runs_ends_it,
            ),
            (
                "a_member_let_go_for_its_silence_ends_its_job_with_state_and_joins_again",
                test::a_member_let_go_for_its_silence_ends_its_job_with_state_and_joins_again,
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

    use super::programs::{Files, Program, door, free_address, path, pool, submit};

    /// Items, each of so many elements.
    const ELEMENTS: usize = 4;
    const ITEMS: usize = 6;
    /// The learning rate: a power of two, so that its products round as the gradient's do.
    const RATE: f32 = 1.0 / 64.0;
    /// Set in a member's environment: how long each forward step of `scale` sleeps, in ms, so
    /// that a coordinator can be killed among them.
    const STEP_MS: &str = "MAG_MAR_TRAIN_STEP_MS";

    /// One weight `w`, from 1: its step `y = w x`, elementwise; its step back, from the
    /// cotangent `g` of `y` and the `x` it kept, `w g` to the part before (none for `first`) and
    /// `w` less `RATE` times the sum of `g x`, in element order. Its state: `w`, and how many
    /// items it applied.
    struct Scale {
        w: f32,
        x: Option<Vec<f32>>,
        applied: i64,
        first: bool,
    }

    impl Scale {
        fn new(first: bool) -> Scale {
            Scale {
                w: 1.0,
                x: None,
                applied: 0,
                first,
            }
        }

        fn forward(&mut self, x: Vec<f32>) -> Vec<f32> {
            let y = x.iter().map(|v| self.w * v).collect();
            self.x = Some(x);
            y
        }

        /// The step back of the last item: the cotangent of its input.
        fn back(&mut self, g: &[f32]) -> Option<Vec<f32>> {
            let x = self.x.take()?;
            let dx = g.iter().map(|v| self.w * v).collect();
            let mut grad = 0.0f32;
            for (g, x) in g.iter().zip(&x) {
                grad += g * x;
            }
            self.w -= RATE * grad;
            self.applied += 1;
            Some(dx)
        }

        fn make_scale(weights: &[Weight<'_>]) -> Result<Box<dyn Unit>, UnitError> {
            unit::no_weights("scale", weights)?;
            Ok(Box::new(Scale::new(false)))
        }

        fn make_first(weights: &[Weight<'_>]) -> Result<Box<dyn Unit>, UnitError> {
            unit::no_weights("first", weights)?;
            Ok(Box::new(Scale::new(true)))
        }
    }

    fn f32s(t: &HostTensor) -> Vec<f32> {
        (t.bytes.as_chunks::<4>().0.iter())
            .map(|e| f32::from_le_bytes(*e))
            .collect()
    }

    fn tensor(values: &[f32]) -> Value {
        Value::Host(HostTensor {
            dtype: mag_by::Dtype::F32,
            shape: vec![values.len() as u64],
            bytes: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        })
    }

    impl Unit for Scale {
        fn step(&mut self, inputs: &[Value]) -> Result<Vec<Value>, UnitError> {
            if let Some(ms) = std::env::var(STEP_MS).ok().and_then(|v| v.parse().ok()) {
                thread::sleep(Duration::from_millis(ms));
            }
            let (x, _) = unit::one_f32("scale", inputs)?;
            let y = self.forward(f32s(x));
            // `first`'s `y` goes to the part after; `scale`'s to its back part and as a result.
            Ok(match self.first {
                true => vec![tensor(&y)],
                false => vec![tensor(&y), tensor(&y)],
            })
        }

        fn back(&mut self, cotangents: &[Value]) -> Result<Vec<Value>, UnitError> {
            let (g, _) = unit::one_f32("scale.back", cotangents)?;
            let dx = self.back(&f32s(g)).ok_or(UnitError::Device {
                unit: "scale",
                why: "a step back with no step before it".into(),
            })?;
            Ok(match self.first {
                true => vec![],
                false => vec![tensor(&dx)],
            })
        }

        fn state(&self) -> Result<Vec<(String, HostTensor)>, UnitError> {
            Ok(vec![
                (
                    "w".into(),
                    HostTensor {
                        dtype: mag_by::Dtype::F32,
                        shape: vec![1],
                        bytes: self.w.to_le_bytes().to_vec(),
                    },
                ),
                (
                    "applied".into(),
                    HostTensor {
                        dtype: mag_by::Dtype::I64,
                        shape: vec![1],
                        bytes: self.applied.to_le_bytes().to_vec(),
                    },
                ),
            ])
        }
    }

    /// The units this program carries: `mag-mar`'s own, and `scale` and `first`, which train.
    pub fn units() -> Registry {
        let mut units = Registry::builtin();
        units.register_trained("scale", 1, Scale::make_scale);
        units.register_trained("first", 1, Scale::make_first);
        units
    }

    /// Item `i`'s elements, small integers, no two items alike.
    fn items() -> Vec<Vec<f32>> {
        (0..ITEMS)
            .map(|i| {
                (0..ELEMENTS)
                    .map(|j| (((3 * i + 5 * j) % 7) as i64 - 3) as f32)
                    .collect()
            })
            .collect()
    }

    /// What the job comes to, worked out here, one item after another: each item's result,
    /// and each pair's `w` at the end. The loss is half `y`'s square, whose cotangent is `y`.
    fn expected() -> (Vec<Vec<f32>>, f32, f32) {
        let (mut s0, mut s1) = (Scale::new(true), Scale::new(false));
        let results = items()
            .into_iter()
            .map(|x| {
                let h = s0.forward(x);
                let y = s1.forward(h);
                let dh = s1.back(&y).unwrap();
                s0.back(&dh).unwrap();
                y
            })
            .collect();
        (results, s0.w, s1.w)
    }

    /// The graph of `train`: `s0` (`first`) then `s1` (`scale`), each with its back part, `s1`'s
    /// `y` its result and its back part's cotangent; `s0` and `s1` pinned to the members named.
    fn graph(files: &Files, pins: [Option<&str>; 2]) -> PathBuf {
        let part = |name: &str, unit: &str, pin: Option<&str>| {
            let mut part = serde_json::json!({
                "name": name,
                "unit": { "name": unit, "version": 1 },
                "mark": "atomic",
                "step": "item",
                "memory_bytes": 1 << 20,
                "weights": [],
                "tolerance": "f32"
            });
            if let Some(member) = pin {
                part["pin"] = serde_json::json!({ "member": member });
            }
            part
        };
        let back = |name: &str, unit: &str| {
            serde_json::json!({
                "name": format!("{name}.back"),
                "unit": { "name": format!("{unit}.back"), "version": 1 },
                "mark": "atomic",
                "step": "item",
                "memory_bytes": 0,
                "weights": [],
                "tolerance": "f32",
                "with": name
            })
        };
        let bytes = ELEMENTS * 4;
        let edge = |from: &str, to: &str| {
            serde_json::json!({
                "from": from,
                "to": to,
                "dtype": "f32",
                "bytes": bytes
            })
        };
        let state = |from: &str| serde_json::json!({ "from": from, "dtype": "bytes", "bytes": 0 });
        let graph = serde_json::json!({
            "format": "mag-graph",
            "version": 3,
            "job": { "name": "train", "priority": 1 },
            "inputs": [{ "name": "numbers", "bytes": bytes, "keep": "site" }],
            "parts": [
                part("s0", "first", pins[0]),
                part("s1", "scale", pins[1]),
                back("s1", "scale"),
                back("s0", "first"),
            ],
            "chains": [],
            "edges": [
                edge("numbers", "s0"),
                edge("s0", "s1"),
                edge("s1", "s1.back"),
                { "from": "s1", "dtype": "f32", "bytes": bytes },
                edge("s1.back", "s0.back"),
                state("s1.back"),
                state("s0.back"),
            ]
        });
        let text = serde_json::to_string_pretty(&graph).unwrap();
        mag_by::Graph::from_json(&text).unwrap().check().unwrap();
        let file = files.dir.join("train.json");
        std::fs::write(&file, text).unwrap();
        file
    }

    /// Waits for `train` to be done, writes it out at the door of `start`, and checks it against
    /// [`expected`], bit for bit: each item's result, and each pair's state, `w` and every item
    /// applied once.
    fn trained_as_worked_out(files: &Files, start: &Path) {
        let dir = files.dir.join("results-train");
        let limit = Instant::now() + Duration::from_secs(120);
        let answer = loop {
            let (code, said, answer) = door(start, &["result", "train", &path(&dir)]);
            if code == Some(0) {
                break answer;
            }
            assert!(matches!(code, Some(4) | Some(5)), "{said}");
            assert!(Instant::now() < limit, "not done after two minutes: {said}");
            thread::sleep(Duration::from_millis(50));
        };
        let (results, w0, w1) = expected();
        for (i, want) in results.iter().enumerate() {
            let file = std::fs::read(dir.join(format!("s1-{i}.safetensors"))).unwrap();
            let tensors = safetensors::SafeTensors::deserialize(&file).unwrap();
            let got: Vec<f32> = (tensors.tensor("s1").unwrap().data().as_chunks::<4>().0)
                .iter()
                .map(|e| f32::from_le_bytes(*e))
                .collect();
            let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&got), bits(want), "item {i}: {got:?}");
        }
        for (part, w) in [("s0.back", w0), ("s1.back", w1)] {
            let file = std::fs::read(dir.join(format!("{part}-state.safetensors"))).unwrap();
            let tensors = safetensors::SafeTensors::deserialize(&file).unwrap();
            let got = f32::from_le_bytes(tensors.tensor("w").unwrap().data().try_into().unwrap());
            assert_eq!(got.to_bits(), w.to_bits(), "{part}: {got}, worked out {w}");
            let applied = tensors.tensor("applied").unwrap().data();
            let applied = i64::from_le_bytes(applied.try_into().unwrap());
            assert_eq!(applied, ITEMS as i64, "{part}");
        }
        // The door says which files are states.
        let answer: serde_json::Value = serde_json::from_str(&answer).unwrap();
        let mut states: Vec<&str> = (answer["results"]["files"].as_array().unwrap().iter())
            .filter(|f| f["state"] == true)
            .map(|f| f["part"].as_str().unwrap())
            .collect();
        states.sort_unstable();
        assert_eq!(states, ["s0.back", "s1.back"], "{answer:#}");
    }

    /// By the ledger: each pair's state written once, after the last item's results, and the
    /// job's `done` after both.
    fn states_before_done(files: &Files) {
        let entries = files.ledger();
        let at = |key: &str| -> Vec<usize> {
            (entries.iter().enumerate())
                .filter(|(_, e)| e.pointer(&format!("/change/{key}")).is_some())
                .map(|(i, _)| i)
                .collect()
        };
        let (states, results, done) = (at("state"), at("result"), at("done"));
        assert_eq!((states.len(), results.len(), done.len()), (2, ITEMS, 1));
        assert!(states.iter().all(|s| s < &done[0]), "{entries:#?}");
        let mut parts: Vec<&str> = (states.iter())
            .map(|&i| entries[i]["change"]["state"]["part"].as_str().unwrap())
            .collect();
        parts.sort_unstable();
        assert_eq!(parts, ["s0.back", "s1.back"]);
    }

    /// The steps the ledger holds: each part's, by item, with the bytes it sent, and its member.
    fn steps(files: &Files) -> Vec<(String, u64, u64, String)> {
        (files.ledger().iter())
            .filter_map(|e| e.pointer("/change/step"))
            .map(|s| {
                (
                    s["part"].as_str().unwrap().into(),
                    s["item"].as_u64().unwrap(),
                    s["sent"].as_u64().unwrap_or(0),
                    s["device"]["member"].as_str().unwrap().into(),
                )
            })
            .collect()
    }

    /// The steps, once the ledger holds `n`: a member says its steps on its control channel,
    /// apart from its results and states, so the last may be written after the job's `done`.
    fn steps_when(files: &Files, n: usize) -> Vec<(String, u64, u64, String)> {
        let limit = Instant::now() + Duration::from_secs(20);
        loop {
            let ran = steps(files);
            if ran.len() >= n || Instant::now() > limit {
                return ran;
            }
            thread::sleep(Duration::from_millis(20));
        }
    }

    pub fn a_job_with_state_trains_on_one_member_and_its_states_are_written() {
        let files = Files::new("train", "whole");
        let start = files.start(&pool(1 << 30), "workstation", "127.0.0.1:0", None);
        let mut workstation = Program::start(&start, true, &[]);
        workstation.says("serves the door");
        let (code, said, _) = submit(&files, &start, &graph(&files, [None, None]), &items());
        assert_eq!(code, Some(0), "{said}");
        trained_as_worked_out(&files, &start);
        states_before_done(&files);
        // Every part ran each item once, on the one member, sending nothing to another.
        let mut ran = steps_when(&files, 4 * ITEMS);
        ran.sort_unstable();
        let mut want: Vec<(String, u64, u64, String)> = ["s0", "s0.back", "s1", "s1.back"]
            .iter()
            .flat_map(|p| {
                (0..ITEMS as u64).map(move |i| (p.to_string(), i, 0, "workstation".into()))
            })
            .collect();
        want.sort_unstable();
        assert_eq!(ran, want);
        assert!(workstation.terminate().success(), "{:#?}", workstation.said);
    }

    pub fn a_job_with_state_divided_across_two_members_trains_as_it_would_whole() {
        let files = Files::new("train", "divided");
        let pool = pool(1 << 30);
        let start = files.start(&pool, "workstation", "127.0.0.1:0", None);
        let mut workstation = Program::start(&start, true, &[]);
        let line = workstation.says("answers at ");
        let at = line.rsplit("answers at ").next().unwrap().to_string();
        workstation.says("serves the door");
        let laptop_start = files.start(&pool, "laptop", "127.0.0.1:0", Some(&at));
        let mut laptop = Program::start(&laptop_start, true, &[]);
        laptop.says("joined the pool");
        let graph = graph(&files, [Some("workstation"), Some("laptop")]);
        let (code, said, _) = submit(&files, &start, &graph, &items());
        assert_eq!(code, Some(0), "{said}");
        trained_as_worked_out(&files, &start);
        states_before_done(&files);
        // Each pair on its forward part's member; what crosses between them is counted, each way:
        // `s0`'s output to `s1`, `s1.back`'s to `s0.back`. A result and a back part's own
        // cotangent, on its member, are not.
        let bytes = (ELEMENTS * 4) as u64;
        let mut ran = steps_when(&files, 4 * ITEMS);
        ran.sort_unstable();
        let mut want: Vec<(String, u64, u64, String)> = [
            ("s0", bytes, "workstation"),
            ("s0.back", 0, "workstation"),
            ("s1", 0, "laptop"),
            ("s1.back", bytes, "laptop"),
        ]
        .iter()
        .flat_map(|&(p, sent, m)| {
            (0..ITEMS as u64).map(move |i| (p.to_string(), i, sent, m.to_string()))
        })
        .collect();
        want.sort_unstable();
        assert_eq!(ran, want);
        assert!(laptop.terminate().success(), "{:#?}", laptop.said);
        assert!(workstation.terminate().success(), "{:#?}", workstation.said);
    }

    pub fn a_coordinator_begun_again_while_a_job_with_state_runs_ends_it() {
        let files = Files::new("train", "restart");
        // The workstation's device holds no part, so that the job runs on the laptop alone, whose
        // runners the kill does not touch.
        let pool = pool(1 << 10);
        let at = free_address();
        let start = files.start(&pool, "workstation", &at, None);
        let laptop_start = files.start(&pool, "laptop", "127.0.0.1:0", Some(&at));
        let mut workstation = Program::start(&start, false, &[]);
        workstation.says("serves the door");
        let mut laptop = Program::start(&laptop_start, true, &[(STEP_MS, "200")]);
        laptop.says("joined the pool");
        let (code, said, _) = submit(&files, &start, &graph(&files, [None, None]), &items());
        assert_eq!(code, Some(0), "{said}");

        // Killed once a result is counted, the laptop among its items.
        let limit = Instant::now() + Duration::from_secs(60);
        let results = |files: &Files| {
            (files.ledger().iter())
                .filter(|e| e.pointer("/change/result").is_some())
                .count()
        };
        while results(&files) < 1 {
            assert!(
                Instant::now() < limit,
                "no results: {:#?}",
                laptop.all_said()
            );
            thread::sleep(Duration::from_millis(10));
        }
        workstation.kill();
        assert!(results(&files) < ITEMS, "every item ran before the kill");

        // Begun again on its ledger: the job ends as failed, for the restart, and its results are
        // refused at the door with why.
        let mut again = Program::start(&start, false, &[]);
        again.says("serves the door");
        let failed: Vec<serde_json::Value> = (files.ledger().iter())
            .filter_map(|e| e.pointer("/change/failed").cloned())
            .collect();
        assert_eq!(failed.len(), 1, "{failed:#?}");
        assert_eq!(failed[0]["job"], "train");
        let reason = failed[0]["failure"]["reason"].as_str().unwrap();
        assert!(reason.contains("began again"), "{reason}");
        let dir = files.dir.join("results-train");
        let (code, said, _) = door(&start, &["result", "train", &path(&dir)]);
        assert_ne!(code, Some(0), "{said}");
        assert!(said.contains("began again"), "{said}");
        assert!(again.terminate().success(), "{:#?}", again.said);
        assert!(laptop.terminate().success(), "{:#?}", laptop.said);
    }

    /// The case J5 holds for a service, for a job with state: a member silent past its grace, its
    /// connections open, is let go; its device leaves and the job ends as failed, for the state
    /// that left with it, said a grace after the coordinator said why, the silence; its results
    /// are refused at the door with why. The member heard again joins again, and runs nothing of
    /// the job.
    pub fn a_member_let_go_for_its_silence_ends_its_job_with_state_and_joins_again() {
        let files = Files::new("train", "silent");
        // The workstation's device holds no part, so that the job runs on the laptop alone.
        let pool = pool(1 << 10);
        let start = files.start(&pool, "workstation", "127.0.0.1:0", None);
        let mut workstation = Program::start(&start, true, &[]);
        let line = workstation.says("answers at ");
        let at = line.rsplit("answers at ").next().unwrap().to_string();
        workstation.says("serves the door");
        let laptop_start = files.start(&pool, "laptop", "127.0.0.1:0", Some(&at));
        let mut laptop = Program::start(&laptop_start, true, &[(STEP_MS, "200")]);
        laptop.says("joined the pool");
        let (code, said, _) = submit(&files, &start, &graph(&files, [None, None]), &items());
        assert_eq!(code, Some(0), "{said}");
        laptop.says("of the job `train` on");
        // Among its items: one of its steps is written first.
        let limit = Instant::now() + Duration::from_secs(60);
        while steps(&files).is_empty() {
            assert!(Instant::now() < limit, "no step: {:#?}", laptop.all_said());
            thread::sleep(Duration::from_millis(10));
        }

        // Silent among its items: the coordinator says so once it has heard nothing for half
        // the grace, and lets it go a grace after that.
        laptop.signal(libc::SIGSTOP);
        let silent = Instant::now();
        workstation.says("`laptop` went without leaving (nothing came from the other end");
        let said = Instant::now();
        assert!(
            silent.elapsed() >= Duration::from_secs(4),
            "{:?}",
            silent.elapsed()
        );
        let lost = |files: &Files| -> Vec<serde_json::Value> {
            (files.ledger().iter())
                .filter_map(|e| {
                    e.pointer("/record/lost")
                        .and_then(|l| l.as_array())
                        .cloned()
                })
                .flatten()
                .collect()
        };
        let limit = Instant::now() + Duration::from_secs(60);
        while lost(&files).is_empty() {
            assert!(
                Instant::now() < limit,
                "never lost: {:#?}",
                workstation.all_said()
            );
            thread::sleep(Duration::from_millis(20));
        }
        let lost = lost(&files);
        assert_eq!(lost.len(), 1, "{lost:#?}");
        assert_eq!(lost[0]["job"], "train");
        let reason = lost[0]["failure"]["reason"].as_str().unwrap();
        assert!(reason.contains("left the pool"), "{reason}");
        // Let go no sooner than its grace (10 s) after the coordinator said why: a second is
        // left for the line to come through the pipe.
        assert!(
            said.elapsed() >= Duration::from_secs(9),
            "{:?}",
            said.elapsed()
        );
        workstation.says("`train` failed: the part `s0` failed on `laptop`");
        let dir = files.dir.join("results-train");
        let (code, said, _) = door(&start, &["result", "train", &path(&dir)]);
        assert_ne!(code, Some(0), "{said}");
        assert!(said.contains("left the pool"), "{said}");

        // Heard again, it joins again and is told the job is not placed on it, and nothing of
        // the job runs after. A step it held across the silence, or ran before it was told, may
        // be said late, as J5 has it: a step in flight when it is told ends within its 200 ms,
        // and its runner then waits up to `FLUSH` (1 s) for its outboxes before the member's
        // loop says the step, so three seconds are given it.
        let told = |l: &mut Program| {
            (l.all_said().iter())
                .filter(|l| l.contains("is told what is placed on it: 0 jobs"))
                .count()
        };
        let before = told(&mut laptop);
        laptop.signal(libc::SIGCONT);
        let limit = Instant::now() + Duration::from_secs(60);
        while told(&mut laptop) <= before {
            assert!(Instant::now() < limit, "{:#?}", laptop.said);
            thread::sleep(Duration::from_millis(20));
        }
        thread::sleep(Duration::from_secs(3));
        let at_join = steps(&files).len();
        thread::sleep(Duration::from_secs(1));
        let (ledger, steps_after) = (files.ledger(), steps(&files).len());
        assert_eq!(steps_after, at_join, "{ledger:#?}");
        // Not all of them: else a member that ran on would pass.
        assert!(at_join < 4 * ITEMS, "{ledger:#?}");
        assert!(
            ledger.iter().all(|e| e.pointer("/change/state").is_none()),
            "{ledger:#?}"
        );
        assert!(laptop.terminate().success(), "{:#?}", laptop.said);
        assert!(workstation.terminate().success(), "{:#?}", workstation.said);
    }
}
