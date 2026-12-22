//! A loop of rollouts and a learner run by a pool of three (graph version 4; M-2): `rollout`,
//! replicable, on a laptop and a phone, and `learn`, which takes K of its results a step and
//! gives the next version of its adapter each step, on the workstation, which coordinates. The
//! staleness `s` bounds how many versions old a result may be when taken.
//!
//! What is stated: T, a rollout's seconds on each member, from its environment, as its offer
//! states them; L, the learner's step; and F, a version's lag, the seconds from a version's
//! making to a copy running under it. The pool prices F as the adapter's bytes over the
//! coordinator's stated fetch rate and over the copy's member's; on a loopback the fetch takes
//! next to nothing, and each copy's member waits F once it holds every byte of a version before
//! its copies run under it (`mag_mar::rollouts::VERSION_LAG`), which so stands for the fetch.
//! In the regime run, the learner bounds the loop: the version period P is L.
//!
//! - A quarter of a period inside the device rule's bound, `T + F` within `(s − c) × P` with c
//!   `QUEUE_PERIODS`, no result is stale. The wait of each result in the coordinator's queue,
//!   from its step's line to the line that takes it or writes it stale, is measured, in periods:
//!   what `QUEUE_PERIODS` is set from.
//! - A period past it, the phone's results come stale, each run again under its own number, and
//!   once its rollouts' figure settles the pool takes its copy off, recorded as `Removal::Late`.
//!   Less far past, the learner's step waits for the phone's result rather than leave it to come
//!   stale: a copy is given an item only while the results made and being made are fewer than
//!   the next step takes, and the step takes whole batches.
//! - The phone leaving while it runs loses only the rollout it holds, which runs again on the
//!   laptop and is counted once; the learner runs on where it is.
//! - In each, every step's version and seed are in the ledger, each item a step took has one
//!   result of `rollout`, no result written stale is taken, and a version is given a member at
//!   most once; the ledger reads back, its reader refusing a `took` that names an item with no
//!   result before it, or one taken already.
//! - A learner given two batches before it has fetched either takes each by the hash its word
//!   names (`Control::Given`'s `batch`), its steps in the order given: a member alone, the test
//!   standing in for its coordinator.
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
                "at_the_bound_no_result_is_stale_and_each_waits_at_most_its_periods",
                test::at_the_bound_no_result_is_stale_and_each_waits_at_most_its_periods,
            ),
            (
                "past_the_bound_results_come_stale_and_the_late_copy_is_taken_off",
                test::past_the_bound_results_come_stale_and_the_late_copy_is_taken_off,
            ),
            (
                "a_copy_s_member_leaving_loses_only_the_rollout_it_holds",
                test::a_copy_s_member_leaving_loses_only_the_rollout_it_holds,
            ),
            (
                "a_learner_given_two_batches_at_once_takes_each_by_the_hash_its_word_names",
                test::a_learner_given_two_batches_at_once_takes_each_by_the_hash_its_word_names,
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
    use std::thread;
    use std::time::{Duration, Instant};

    use mag_by::{
        Cost, Description, DeviceId, Dtype, Member, Offer, Tolerance, Trust, Unit as Named,
    };
    use mag_mar::unit::{self, HostTensor, Registry, Unit, UnitError, Value, Weight};

    use super::programs::{BACKEND, Files, Program, door, free_address, path};

    /// A rollout's seconds on its member.
    const ROLL_SECONDS: &str = "MAG_MAR_TEST_ROLL_SECONDS";

    /// The learner's step's seconds.
    const LEARN_SECONDS: &str = "MAG_MAR_TEST_LEARN_SECONDS";

    /// The adapter's bytes: each version of it is as many.
    const ADAPTER: u64 = 1 << 20;

    /// The fetch rate the pool states for the coordinator, from which each version reaches the
    /// copies: so the pool prices a version's lag at 0.4 s and a little, the adapter's bytes
    /// over it and over the copy's member's.
    const COORDINATOR_RATE: f64 = 2.5 * (1 << 20) as f64;

    /// L, K and s of the loop run. L is 1.2 s, and the copies' items and the version's lag are
    /// in step with it, so that a member standing still for a quarter of a second, as one does on
    /// a loaded machine, is a fifth of a period, within [`INSIDE`], where with L at 0.3 s it was
    /// near a whole one.
    const L: f64 = 1.2;
    const K: u32 = 2;
    const STALE: u32 = 2;

    /// The laptop's rollout: fast enough that the learner bounds the loop beside it.
    const T_LAPTOP: f64 = 0.2;

    /// F: what each copy's member waits once it holds a version, as the pool prices it from the
    /// rates, the coordinator's stated and a copy's member's estimated.
    fn lag() -> f64 {
        ADAPTER as f64 / COORDINATOR_RATE + ADAPTER as f64 / mag_mortar::FETCH_BYTES_PER_SECOND
    }

    /// The f32 an item's rollout says its seed by: its top 24 bits, which an f32 holds whole.
    fn seed_said(item: u64) -> f32 {
        (mag_by::item_seed(7, item) >> 40) as f32
    }

    /// `roll`, version 1: for an item `x`, after its member's [`ROLL_SECONDS`], `[x, version,
    /// seed]`, the version its adapter is, as the adapter's first 8 bytes say it, and its item's
    /// seed as [`seed_said`] says it.
    struct Roll {
        wait: Duration,
        version: u64,
        seed: Option<u64>,
    }

    fn version_of(path: &Path) -> u64 {
        let bytes = std::fs::read(path).unwrap();
        u64::from_le_bytes(bytes[..8].try_into().unwrap())
    }

    impl Roll {
        fn make(weights: &[Weight<'_>]) -> Result<Box<dyn Unit>, UnitError> {
            let [adapter] = weights else {
                return Err(UnitError::Weights {
                    unit: "roll",
                    holds: 1,
                    given: weights.len(),
                });
            };
            let seconds: f64 = std::env::var(ROLL_SECONDS)
                .expect("a rollout's seconds")
                .parse()
                .unwrap();
            Ok(Box::new(Roll {
                wait: Duration::from_secs_f64(seconds),
                version: version_of(adapter.path),
                seed: None,
            }))
        }
    }

    impl Unit for Roll {
        fn step(&mut self, inputs: &[Value]) -> Result<Vec<Value>, UnitError> {
            let (x, _) = unit::one_f32("roll", inputs)?;
            let item = f32::from_le_bytes(x.bytes[..4].try_into().unwrap());
            thread::sleep(self.wait);
            let seed = self.seed.take().expect("a seed said before the step");
            let out = [item, self.version as f32, (seed >> 40) as f32];
            Ok(vec![Value::Host(HostTensor {
                dtype: Dtype::F32,
                shape: vec![3],
                bytes: out.iter().flat_map(|v| v.to_le_bytes()).collect(),
            })])
        }

        fn seed(&mut self, seed: u64) {
            self.seed = Some(seed);
        }

        fn weight(&mut self, blob: usize, weight: Weight<'_>) -> Result<bool, UnitError> {
            assert_eq!(blob, 0);
            self.version = version_of(weight.path);
            Ok(true)
        }
    }

    /// `learn`, version 1: each step, after [`LEARN_SECONDS`], the adapter's next version, its
    /// first 8 bytes its number, and its batch as it came, each item's result its rollout's.
    /// Its state is its count of steps.
    struct Learn {
        wait: Duration,
        steps: u64,
    }

    impl Learn {
        fn make(weights: &[Weight<'_>]) -> Result<Box<dyn Unit>, UnitError> {
            unit::no_weights("learn", weights)?;
            let seconds: f64 = std::env::var(LEARN_SECONDS)
                .expect("a learner's seconds")
                .parse()
                .unwrap();
            Ok(Box::new(Learn {
                wait: Duration::from_secs_f64(seconds),
                steps: 0,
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
            assert_eq!(batch.dtype, Dtype::F32);
            assert_eq!(batch.shape[1], 3);
            thread::sleep(self.wait);
            self.steps += 1;
            let mut version = vec![0u8; ADAPTER as usize];
            version[..8].copy_from_slice(&self.steps.to_le_bytes());
            Ok(vec![
                Value::Host(HostTensor {
                    dtype: Dtype::Bytes,
                    shape: vec![ADAPTER],
                    bytes: version,
                }),
                Value::Host(batch.clone()),
            ])
        }

        fn state(&self) -> Result<Vec<(String, HostTensor)>, UnitError> {
            Ok(vec![(
                "steps".into(),
                HostTensor {
                    dtype: Dtype::I64,
                    shape: vec![1],
                    bytes: (self.steps as i64).to_le_bytes().to_vec(),
                },
            )])
        }
    }

    /// The units of the program this binary is: `mag-mar`'s own, `roll` and `learn`.
    pub fn units() -> Registry {
        let mut units = Registry::builtin();
        units.register("roll", 1, Roll::make);
        units.register("learn", 1, Learn::make);
        units
    }

    /// The pool: the workstation, whose device holds `learn` and no copy beside it, and the
    /// laptop and the phone, each of whose holds a copy and not `learn`. Each offer states the
    /// seconds of the unit it runs, `roll`'s as `t_phone` on the phone; the coordinator states
    /// its fetch rate.
    fn pool(t_phone: f64) -> Description {
        let member = |name: &str| Member {
            name: name.into(),
            trust: Trust::Owner,
            give_back_seconds: 10.0,
            units: None,
            fetch_bytes_per_second: (name == "workstation").then_some(COORDINATOR_RATE),
        };
        let offer = |member: &str, memory_bytes: u64, unit: &str, seconds: f64| Offer {
            device: DeviceId {
                member: member.into(),
                index: 0,
            },
            backend: BACKEND,
            memory_bytes,
            tolerances: vec![Tolerance::F32],
            dtypes: vec![Dtype::F32],
            costs: vec![Cost {
                unit: Named {
                    name: unit.into(),
                    version: 1,
                },
                seconds_per_step: seconds,
                band: 0.05,
                estimate: false,
            }],
        };
        Description {
            at: 0.0,
            members: vec![member("workstation"), member("laptop"), member("phone")],
            offers: vec![
                offer("workstation", (512 + 32) << 20, "learn", L),
                offer("laptop", 256 << 20, "roll", T_LAPTOP),
                offer("phone", 256 << 20, "roll", t_phone),
            ],
            jobs: vec![],
            formats: vec![],
        }
    }

    /// The loop's graph, of the job `loop`: the input `x` of one f32 an item into `rollout`,
    /// whose adapter `adapter` hashes to, and `learn`, which takes K results at most `STALE`
    /// versions old, writes its state, gives the adapter's versions, and writes each item's
    /// result. Its seed is 7. Written in the directory; its path.
    fn graph(files: &Files, adapter: &str) -> PathBuf {
        let graph = serde_json::json!({
            "format": "mag-graph",
            "version": 4,
            "job": { "name": "loop", "priority": 1, "seed": 7 },
            "inputs": [{ "name": "x", "bytes": 4, "keep": "site" }],
            "parts": [
                {
                    "name": "rollout",
                    "unit": { "name": "roll", "version": 1 },
                    "mark": "replicable",
                    "step": "item",
                    "memory_bytes": 64 << 20,
                    "weights": [{ "hash": adapter, "bytes": ADAPTER, "keep": "site" }],
                    "tolerance": "f32"
                },
                {
                    "name": "learn",
                    "unit": { "name": "learn", "version": 1 },
                    "mark": "atomic",
                    "step": "item",
                    "memory_bytes": 512 << 20,
                    "weights": [],
                    "tolerance": "f32"
                }
            ],
            "chains": [],
            "edges": [
                { "from": "x", "to": "rollout", "dtype": "f32", "bytes": 4 },
                {
                    "from": "rollout", "to": "learn", "dtype": "f32", "bytes": 12,
                    "take": K, "stale": STALE
                },
                { "from": "learn", "dtype": "bytes", "bytes": 0 },
                {
                    "from": "learn", "dtype": "bytes", "bytes": 0,
                    "version_of": { "part": "rollout", "blob": 0 }
                },
                { "from": "learn", "dtype": "f32", "bytes": 12 }
            ]
        });
        let text = serde_json::to_string_pretty(&graph).unwrap();
        mag_by::Graph::from_json(&text).unwrap();
        let file = files.dir.join("loop.json");
        std::fs::write(&file, text).unwrap();
        file
    }

    /// The pool of three running, the phone's rollouts `t_phone` s: the members' programs, in
    /// order, and the coordinator's start file. The phone's member holds each step it begins
    /// while the file `hold` names is there, if one is named (`mag_mar::member::HOLD_STEP`).
    fn three(files: &Files, t_phone: f64, hold: Option<&Path>) -> ([Program; 3], PathBuf) {
        let pool = pool(t_phone);
        let at = free_address();
        let start = files.start_among(&pool, "workstation", (&at, None), &["laptop", "phone"]);
        let lag = format!("{}", lag());
        let mut workstation = Program::start(&start, true, &[(LEARN_SECONDS, &format!("{L}"))]);
        workstation.says("serves the door");
        let copy = |member: &str, seconds: f64, hold: Option<&Path>| {
            let start = files.start_among(
                &pool,
                member,
                ("127.0.0.1:0", Some(&at)),
                &[
                    "workstation",
                    if member == "laptop" {
                        "phone"
                    } else {
                        "laptop"
                    },
                ],
            );
            let seconds = format!("{seconds}");
            let mut env = vec![
                (ROLL_SECONDS, seconds.as_str()),
                (mag_mar::rollouts::VERSION_LAG, lag.as_str()),
            ];
            let hold = hold.map(|h| h.to_str().unwrap().to_string());
            if let Some(hold) = &hold {
                env.push((mag_mar::member::HOLD_STEP, hold.as_str()));
            }
            let mut program = Program::start(&start, true, &env);
            program.says("joined the pool");
            program
        };
        let laptop = copy("laptop", T_LAPTOP, None);
        let phone = copy("phone", t_phone, hold);
        ([workstation, laptop, phone], start)
    }

    /// Submits the loop of `n` items at the door of `start`, item `i` the number `i`, with the
    /// adapter's first version, all zeros.
    fn submit(files: &Files, start: &Path, n: usize) {
        let adapter = vec![0u8; ADAPTER as usize];
        let file = files.dir.join("adapter");
        std::fs::write(&file, &adapter).unwrap();
        let graph = graph(files, &mag_mar::store::hash_of(&adapter));
        let mut args = vec!["submit".to_string(), path(&graph)];
        for i in 0..n {
            let item = files.f32_file(&format!("x{i}"), "x", &[i as f32]);
            args.extend(["--item".into(), "x".into(), path(&item)]);
        }
        args.extend(["--weight".into(), path(&file)]);
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        let (code, said, _) = door(start, &args);
        assert_eq!(code, Some(0), "{said}");
    }

    /// Waits until the ledger holds the loop's end, as done; the programs' words if not in
    /// `seconds`.
    fn done(files: &Files, programs: &mut [Program], seconds: u64) {
        let limit = Instant::now() + Duration::from_secs(seconds);
        loop {
            let ledger = files.ledger();
            if ledger
                .iter()
                .any(|e| e.pointer("/change/done/job") == Some(&"loop".into()))
            {
                return;
            }
            if let Some(failed) = ledger.iter().find_map(|e| e.pointer("/change/failed")) {
                panic!("the loop failed: {failed:#}");
            }
            if Instant::now() > limit {
                let said: Vec<Vec<String>> =
                    programs.iter_mut().map(|p| p.all_said().to_vec()).collect();
                panic!("not done in {seconds} s: {said:#?}");
            }
            thread::sleep(Duration::from_millis(100));
        }
    }

    /// A step of `learn`: its step, the version, the seed, the items it took, and when.
    type Learned = (u64, u64, Option<u64>, Vec<u64>, f64);

    /// The loop's lines in the ledger, each with its time and its change, by kind.
    struct Lines {
        /// `rollout`'s steps: the item, the member, the version, the seed, and when.
        rolls: Vec<(u64, String, u64, Option<u64>, f64)>,
        /// `learn`'s steps.
        learns: Vec<Learned>,
        /// `rollout`'s results, as taken: the item, the member that made it, and when.
        taken: Vec<(u64, String, f64)>,
        /// `learn`'s results, by item.
        learned: BTreeMap<u64, u64>,
        /// The results written stale: the item, the version its step began under, the version
        /// current, and when.
        stale: Vec<(u64, u64, u64, f64)>,
        /// The versions written, in order, and those given each member.
        versions: Vec<u64>,
        given: Vec<(String, u64)>,
        /// The records whose candidates leave the phone's copy out as late.
        late: Vec<serde_json::Value>,
    }

    fn lines(files: &Files) -> Lines {
        let mut l = Lines {
            rolls: vec![],
            learns: vec![],
            taken: vec![],
            learned: BTreeMap::new(),
            stale: vec![],
            versions: vec![],
            given: vec![],
            late: vec![],
        };
        for e in files.ledger() {
            let at = e["at"].as_f64().unwrap();
            let change = &e["change"];
            let u = |v: &serde_json::Value| v.as_u64().unwrap();
            if let Some(s) = change.get("step").filter(|s| s["job"] == "loop") {
                let version = s.get("version").map_or(0, u);
                let seed = s.get("seed").map(u);
                match s["part"].as_str().unwrap() {
                    "rollout" => l.rolls.push((
                        u(&s["item"]),
                        s["device"]["member"].as_str().unwrap().into(),
                        version,
                        seed,
                        at,
                    )),
                    "learn" => l.learns.push((
                        u(&s["item"]),
                        version,
                        seed,
                        (s.get("took").and_then(|t| t.as_array()))
                            .map(|t| t.iter().map(u).collect())
                            .unwrap_or_default(),
                        at,
                    )),
                    other => panic!("a step of `{other}`"),
                }
            }
            if let Some(r) = change.get("result").filter(|r| r["job"] == "loop") {
                match r["part"].as_str().unwrap() {
                    "rollout" => {
                        l.taken
                            .push((u(&r["item"]), r["member"].as_str().unwrap().into(), at))
                    }
                    _ => *l.learned.entry(u(&r["item"])).or_default() += 1,
                }
            }
            if let Some(s) = change.get("stale") {
                l.stale
                    .push((u(&s["item"]), u(&s["version"]), u(&s["current"]), at));
            }
            if let Some(w) = change.get("weights") {
                l.versions.push(u(&w["version"]));
            }
            if let Some(w) = change.get("weights_given") {
                l.given
                    .push((w["member"].as_str().unwrap().into(), u(&w["version"])));
            }
            let candidates = e.pointer("/record/candidates").and_then(|c| c.as_array());
            for c in candidates.into_iter().flatten() {
                let late = |r: &serde_json::Value| r.get("late").is_some();
                let left: Vec<&serde_json::Value> = (c["left_out"].as_array())
                    .into_iter()
                    .flatten()
                    .filter_map(|p| p.get(1))
                    .chain(c.get("removed"))
                    .filter(|r| late(r))
                    .collect();
                l.late.extend(left.into_iter().cloned());
            }
        }
        l
    }

    /// What every run of the loop holds to, of `n` items: each item's rollout taken once and
    /// learned once; every step's seed its item's, and its version one written before it; each
    /// step of the learner took its batch whole, K or what was left, every item once, each its
    /// result's line once; no result written stale taken from that step; a version given each
    /// member once at most; and the versions one a step. Each item's result is its rollout's, of
    /// its seed, under the version its taken step began under.
    fn holds(files: &Files, start: &Path, n: u64) -> Lines {
        // The ledger reads back, its reader judging each step's `took` against the results
        // before it (`mag_by::LedgerError::Took`).
        let text = std::fs::read_to_string(files.dir.join("ledger.jsonl")).unwrap();
        if let Err(e) = mag_by::Ledger::from_lines(&text) {
            panic!("the ledger does not read back: {e}");
        }
        let l = lines(files);
        let taken: BTreeMap<u64, usize> = l.taken.iter().fold(BTreeMap::new(), |mut m, t| {
            *m.entry(t.0).or_default() += 1;
            m
        });
        assert_eq!(taken.len() as u64, n, "every item's rollout taken");
        assert!(taken.values().all(|&c| c == 1), "each once: {taken:?}");
        assert_eq!(l.learned.len() as u64, n);
        assert!(l.learned.values().all(|&c| c == 1), "{:?}", l.learned);
        for &(item, _, version, seed, _) in &l.rolls {
            assert_eq!(seed, Some(mag_by::item_seed(7, item)), "item {item}");
            assert!(version <= l.versions.len() as u64, "item {item}: {version}");
        }
        let mut took = BTreeSet::new();
        for (i, (step, version, seed, items, _)) in l.learns.iter().enumerate() {
            assert_eq!(*step, i as u64, "the learner's steps in order, once each");
            assert_eq!(*version, *step);
            assert_eq!(*seed, Some(mag_by::item_seed(7, *step)));
            let left = n - took.len() as u64;
            assert_eq!(items.len() as u64, left.min(u64::from(K)), "step {step}");
            for item in items {
                assert!(took.insert(*item), "item {item} taken twice");
            }
        }
        assert_eq!(took.len() as u64, n);
        assert_eq!(
            l.versions,
            (1..=l.learns.len() as u64).collect::<Vec<_>>(),
            "a version a step"
        );
        let given: BTreeSet<&(String, u64)> = l.given.iter().collect();
        assert_eq!(
            given.len(),
            l.given.len(),
            "a version given twice: {:?}",
            l.given
        );
        // A result written stale is not the one taken: its item's is taken after, from a step
        // begun later.
        for &(item, version, current, at) in &l.stale {
            assert!(current - version > u64::from(STALE));
            let (_, _, when) = l.taken.iter().find(|t| t.0 == item).unwrap();
            assert!(*when > at, "item {item} taken before it was stale");
        }
        // Each learner's result is its item's rollout, of its seed, under the version of the
        // last step of it begun before it was taken.
        let dir = files.dir.join("results");
        let (code, said, _) = door(start, &["result", "loop", &path(&dir)]);
        assert_eq!(code, Some(0), "{said}");
        for &(item, _, when) in &l.taken {
            let file = std::fs::read(dir.join(format!("learn-{item}.safetensors"))).unwrap();
            let tensors = safetensors::SafeTensors::deserialize(&file).unwrap();
            let got: Vec<f32> = (tensors.tensor("learn").unwrap().data().as_chunks::<4>().0)
                .iter()
                .map(|e| f32::from_le_bytes(*e))
                .collect();
            let ran = (l.rolls.iter())
                .filter(|r| r.0 == item && r.4 <= when)
                .map(|r| r.2)
                .collect::<Vec<_>>();
            assert_eq!(got[0], item as f32);
            assert!(
                ran.contains(&(got[1] as u64)),
                "item {item}: {got:?}, {ran:?}"
            );
            assert_eq!(got[2], seed_said(item), "item {item}");
        }
        l
    }

    /// The wait of each result in the coordinator's queue, in periods: from the line of the step
    /// that made it to the line that takes it, or that writes it stale, over the version period,
    /// the mean time between the learner's steps. A result written stale waited at least so
    /// long, and is counted too: left out, the waits would leave out the very results that waited
    /// too long. The period, the most and the mean.
    fn waits(l: &Lines) -> (f64, f64, f64) {
        let at: Vec<f64> = l.learns.iter().map(|s| s.4).collect();
        let period = (at[at.len() - 1] - at[0]) / (at.len() - 1) as f64;
        let ended = (l.taken.iter().map(|t| (t.0, t.2))).chain(l.stale.iter().map(|s| (s.0, s.3)));
        let waits: Vec<f64> = ended
            .map(|(item, when)| {
                let made = (l.rolls.iter())
                    .filter(|r| r.0 == item && r.4 <= when)
                    .map(|r| r.4)
                    .fold(f64::NAN, f64::max);
                (when - made) / period
            })
            .collect();
        let most = waits.iter().copied().fold(0.0, f64::max);
        let mean = waits.iter().sum::<f64>() / waits.len() as f64;
        (period, most, mean)
    }

    /// How far inside the device rule's bound the phone's rollout is, in periods of L, where the
    /// test holds it near the bound: a quarter. Measured in the CI runner's image with L at
    /// 0.3 s, at a twentieth the pool's figure of the phone's item and lag rose past the bound
    /// under load, by up to 0.024 s, and the phone's copy was taken off as late in 6 runs of 10
    /// on two loaded CPUs; and a result arriving just after K others of its version waited a
    /// second step, up to 1.49 periods, and came stale in 3 runs of 10 with no load. At a quarter
    /// neither happened in 20 runs with no load; on two loaded CPUs results came stale in 5 runs
    /// of 20, where the laptop's member had stood still for a quarter of a second, near a period
    /// then, its version and its steps late with it. Hence [`L`] as it is.
    const INSIDE: f64 = 0.25;

    /// The phone's rollout `notch` periods of L past the device rule's bound, `T + F` against
    /// `(s − c) × P`, P being L here.
    fn t_phone(notch: f64) -> f64 {
        (f64::from(STALE) - mag_mortar::QUEUE_PERIODS + notch) * L - lag()
    }

    /// At a bound [`INSIDE`] periods inside the device rule, the phone's rollout taking what the
    /// rule leaves it less a quarter of a period, no result is stale and the phone's copy stays.
    /// A result's age when taken is its version's lag, its item and its wait, so within the
    /// staleness while its wait is within `QUEUE_PERIODS` and the margin: each wait, a stale
    /// result's to its stale line, is held to that, and printed, what the constant is set from.
    pub fn at_the_bound_no_result_is_stale_and_each_waits_at_most_its_periods() {
        let files = Files::new("rollouts", "bound");
        let n = 60;
        let t = t_phone(-INSIDE);
        assert!(t > 0.05, "{t}");
        let (mut programs, start) = three(&files, t, None);
        submit(&files, &start, n as usize);
        done(&files, &mut programs, 300);
        let l = holds(&files, &start, n);
        let phone = l.taken.iter().filter(|t| t.1 == "phone").count();
        let (period, most, mean) = waits(&l);
        println!(
            "T phone {t:.3} s, F {:.3} s, L {L} s: period {period:.3} s; a result's wait in the \
             queue {most:.2} periods at most, {mean:.2} on average; the phone made {phone} of \
             {n}",
            lag()
        );
        assert!(l.stale.is_empty(), "stale at the bound: {:?}", l.stale);
        assert!(l.late.is_empty(), "taken off at the bound: {:?}", l.late);
        assert!(phone > 0, "the phone made no result taken");
        assert!(
            most <= mag_mortar::QUEUE_PERIODS + INSIDE,
            "a result waited {most:.2} periods, and QUEUE_PERIODS is {}, the margin {INSIDE}",
            mag_mortar::QUEUE_PERIODS
        );
    }

    /// A period past the bound, the phone's rollout outlasts the learner's step and the laptop's
    /// next: its results come stale, each run again; once its figure settles, its copy is taken
    /// off as late, and the laptop's runs the rest.
    pub fn past_the_bound_results_come_stale_and_the_late_copy_is_taken_off() {
        let files = Files::new("rollouts", "past");
        let n = 60;
        let t = t_phone(1.0);
        let (mut programs, start) = three(&files, t, None);
        submit(&files, &start, n as usize);
        done(&files, &mut programs, 300);
        let l = holds(&files, &start, n);
        println!(
            "T phone {t:.3} s: {} results stale, {} records leave the phone out as late",
            l.stale.len(),
            l.late.len()
        );
        assert!(!l.stale.is_empty(), "no result stale past the bound");
        assert!(!l.late.is_empty(), "the phone's copy not taken off as late");
        let late = &l.late[0]["late"];
        assert_eq!(late["device"]["member"], "phone", "{late:#}");
        // Each stale result was the phone's.
        for &(item, version, ..) in &l.stale {
            assert!(
                l.rolls
                    .iter()
                    .any(|r| r.0 == item && r.1 == "phone" && r.2 == version),
                "item {item}"
            );
        }
    }

    /// The items the coordinator `workstation` has given the phone's copy, as it says them, in
    /// order: one at a time, as a loop's source is given.
    fn given_the_phone(workstation: &mut Program) -> Vec<u64> {
        let given = "gives `rollout` of `loop` on phone/0 1 items, from ";
        (workstation.all_said().iter())
            .filter_map(|l| l.split_once(given))
            .map(|(_, rest)| rest.split(':').next().unwrap().parse().unwrap())
            .collect()
    }

    /// The phone leaving while its copy runs an item loses only that rollout: the item runs
    /// again on the laptop, and is taken once, and every result the phone made before is taken
    /// as it was. The learner runs on where it is, its steps one after another, through the
    /// arrangement that took the phone's copy away. The phone's rollout takes what the device
    /// rule leaves it, [`INSIDE`] periods under it, as at the bound. So that it leaves
    /// holding an item, whatever the ledger's lag behind its steps, its member holds each step it
    /// begins once the test lays a file down, and it leaves once it is given an item after.
    pub fn a_copy_s_member_leaving_loses_only_the_rollout_it_holds() {
        let files = Files::new("rollouts", "leaving");
        let n = 60;
        let t = t_phone(-INSIDE);
        let hold = files.dir.join("hold-the-phone");
        let (mut programs, start) = three(&files, t, Some(&hold));
        submit(&files, &start, n as usize);
        // Once the phone has made some results, its steps are held, and it leaves holding the
        // item it is given next.
        let limit = Instant::now() + Duration::from_secs(60);
        while lines(&files)
            .rolls
            .iter()
            .filter(|r| r.1 == "phone")
            .count()
            < 5
        {
            assert!(Instant::now() < limit, "the phone made no results");
            thread::sleep(Duration::from_millis(10));
        }
        let before = given_the_phone(&mut programs[0]).len();
        std::fs::write(&hold, b"").unwrap();
        let held = loop {
            assert!(Instant::now() < limit, "the phone was given nothing more");
            let given = given_the_phone(&mut programs[0]);
            if given.len() > before {
                break given[given.len() - 1];
            }
            thread::sleep(Duration::from_millis(10));
        };
        programs[2].terminate();
        done(&files, &mut programs[..2], 300);
        let l = holds(&files, &start, n);
        // What the phone was given and whose result was not taken from it is what it held when
        // it left: the item it ran, and one it stepped whose result it had not sent, if the
        // SIGTERM came between the two. Each runs again on the laptop, and is taken once.
        let given = given_the_phone(&mut programs[0]);
        let from_phone: BTreeSet<u64> = (l.taken.iter())
            .filter(|t| t.1 == "phone")
            .map(|t| t.0)
            .collect();
        let stale: BTreeSet<u64> = l.stale.iter().map(|s| s.0).collect();
        let lost: Vec<u64> = (given.iter())
            .filter(|i| !from_phone.contains(i) && !stale.contains(i))
            .copied()
            .collect();
        println!("the phone left holding item {held}; lost {lost:?}");
        assert!(lost.contains(&held), "{lost:?}");
        assert!(
            lost.iter()
                .all(|i| given[given.len().saturating_sub(2)..].contains(i)),
            "{lost:?}"
        );
        for item in &lost {
            assert!(
                l.taken.iter().any(|t| t.0 == *item && t.1 == "laptop"),
                "item {item}"
            );
        }
        // The learner was not begun again: one runner's steps.
        let said = programs[0].all_said().join("\n");
        assert_eq!(
            said.matches("runs `learn` of the job `loop`, the learner")
                .count(),
            1,
            "{said}"
        );
    }
    /// A learner given two batches before it has fetched either takes each by the hash its word
    /// names: the laptop's member alone, the learner placed on it, its coordinator the test's
    /// stand-in. The stand-in names the member a reader of both batches' blobs, of the same size,
    /// and gives both at its first pull; the learner runs its steps 0 and 1 on items 0 and 1 and on
    /// 2 and 3, each result its own row of its own batch. Told apart by elimination, as before the
    /// word, neither blob is the one blob new to the member at the first batch, and the learner
    /// failed.
    pub fn a_learner_given_two_batches_at_once_takes_each_by_the_hash_its_word_names() {
        use mag_by::{
            Announced, Arrangement, Control, Fetch, Holding, InputItems, PROBE, Place, Taken,
            Tensor, Trust, WorkTold,
        };
        use mag_mar::{ChannelEnd, Link, Receiver, Sender, TlsLink};
        use std::sync::{Arc, mpsc};

        let files = Files::new("rollouts", "two-batches");
        let link = TlsLink::bind(files.credentials("workstation"), "127.0.0.1:0")
            .unwrap()
            .with_silence(Some(Duration::from_secs(20)));
        let link = Arc::new(link);
        let at = link.local_addr().unwrap().to_string();
        // The next word that is not `Alive`, which either end says on a quiet channel; and the
        // next message so.
        fn word(channel: &mut impl Receiver) -> Control {
            loop {
                match channel.recv_word::<Control>().unwrap() {
                    Control::Alive => {}
                    word => return word,
                }
            }
        }
        fn frame(channel: &mut impl Receiver) -> Option<mag_mar::Incoming> {
            loop {
                let incoming = channel.recv().ok()?;
                if incoming.header != b"\"alive\"" || incoming.body != 0 {
                    return Some(incoming);
                }
            }
        }
        let start = files.start_among(
            &pool(0.1),
            "laptop",
            ("127.0.0.1:0", Some(&at)),
            &["workstation"],
        );
        let mut laptop = Program::start(&start, true, &[(LEARN_SECONDS, "0.05")]);
        let mut control = link.accept(&["laptop"]).unwrap();
        let probe = link.accept(&["laptop"]).unwrap();
        assert_eq!(probe.job(), PROBE);
        probe.close().unwrap();
        assert!(matches!(word(&mut control), Control::Join { .. }));
        control
            .send_word(&Control::Joined {
                give_back_seconds: 10.0,
            })
            .unwrap();
        laptop.says("joined the pool");
        // Two batches of two results each, `[item, 10 + item, 20 + item]`, of the same bytes.
        let row = |i: u64| [i as f32, 10.0 + i as f32, 20.0 + i as f32];
        let batch = |items: [u64; 2]| -> Vec<u8> {
            (items.iter())
                .flat_map(|&i| row(i))
                .flat_map(f32::to_le_bytes)
                .collect()
        };
        let blobs = [batch([0, 1]), batch([2, 3])];
        let hashes: Vec<String> = blobs.iter().map(|b| mag_mar::store::hash_of(b)).collect();
        let held: std::collections::BTreeMap<String, Vec<u8>> =
            hashes.iter().cloned().zip(blobs.iter().cloned()).collect();
        let adapter = mag_mar::store::hash_of(&vec![0u8; ADAPTER as usize]);
        let graph =
            mag_by::Graph::from_json(&std::fs::read_to_string(graph(&files, &adapter)).unwrap())
                .unwrap();
        let learner = DeviceId {
            member: "laptop".into(),
            index: 0,
        };
        control
            .send_word(&Control::Placed {
                jobs: vec![Arrangement {
                    job: "loop".into(),
                    places: vec![
                        Place::Copies(vec![DeviceId {
                            member: "phone".into(),
                            index: 0,
                        }]),
                        Place::On(learner.clone()),
                    ],
                    counts: Vec::new(),
                }],
                peers: vec![Announced {
                    member: "workstation".into(),
                    address: Some(at.clone()),
                    serial: "01".into(),
                    trust: Trust::Owner,
                }],
                blobs: (hashes.iter())
                    .map(|hash| Holding {
                        job: "loop".into(),
                        hash: hash.clone(),
                        bytes: 2 * 12,
                        keep: Trust::Site,
                        holder: "workstation".into(),
                        reader: "laptop".into(),
                    })
                    .collect(),
                items_held: vec![],
                work: vec![WorkTold {
                    submission: 1,
                    arrangement: 1,
                    graph,
                    items: Some(vec![InputItems {
                        input: "x".into(),
                        dtype: Dtype::F32,
                        shape: vec![1],
                        items: (0..4).map(|i| format!("sha256:{:064x}", i)).collect(),
                    }]),
                    pending: vec![[0, 4]],
                    service: false,
                    interactive: vec![],
                }],
            })
            .unwrap();
        // The stand-in's other end: each blob asked for, given; each tensor sent, said taken,
        // and reported with its bytes.
        let (sent, tensors) = mpsc::channel::<(Tensor, Vec<u8>)>();
        {
            let link = link.clone();
            thread::spawn(move || {
                while let Ok(mut channel) = link.accept(&["laptop"]) {
                    let (held, sent) = (held.clone(), sent.clone());
                    thread::spawn(move || {
                        let Some(first) = frame(&mut channel) else {
                            return;
                        };
                        if let Ok(Fetch::Ask { hash }) = serde_json::from_slice(&first.header) {
                            let mut hash = hash;
                            loop {
                                let body = &held[&hash];
                                let word = Fetch::Blob {
                                    hash: hash.clone(),
                                    bytes: body.len() as u64,
                                };
                                let word = serde_json::to_vec(&word).unwrap();
                                if channel.send(&word, body).is_err() {
                                    return;
                                }
                                match channel.recv_word::<Fetch>() {
                                    Ok(Fetch::Ask { hash: next }) => hash = next,
                                    _ => return,
                                }
                            }
                        }
                        let mut incoming = first;
                        let mut taken = 0;
                        loop {
                            let tensor: Tensor = serde_json::from_slice(&incoming.header).unwrap();
                            let mut bytes = vec![0; incoming.body as usize];
                            if channel.read_body(&mut bytes).is_err() {
                                return;
                            }
                            taken += 1;
                            let _ = sent.send((tensor, bytes));
                            if channel.send_word(&Taken { tensors: taken }).is_err() {
                                return;
                            }
                            match frame(&mut channel) {
                                Some(next) => incoming = next,
                                None => return,
                            }
                        }
                    });
                }
            });
        }
        // Its learner pulls: both batches given at once, each by its blob's hash.
        let limit = Instant::now() + Duration::from_secs(30);
        let mut steps = Vec::new();
        let mut pulls = 0;
        while steps.len() < 2 {
            assert!(Instant::now() < limit, "{:#?}", laptop.all_said());
            match word(&mut control) {
                Control::Pull { part, .. } if part == "learn" => {
                    pulls += 1;
                    if pulls == 1 {
                        for (k, items) in [[0, 2], [2, 4]].into_iter().enumerate() {
                            control
                                .send_word(&Control::Given {
                                    job: "loop".into(),
                                    submission: 1,
                                    arrangement: 1,
                                    part: "learn".into(),
                                    device: learner.clone(),
                                    copy: 0,
                                    items: vec![items],
                                    batch: Some(hashes[k].clone()),
                                })
                                .unwrap();
                        }
                    }
                }
                Control::Stepped { part, item, .. } if part == "learn" => steps.push(item),
                Control::Failed { reason, .. } => panic!("the learner failed: {reason}"),
                _ => {}
            }
        }
        assert_eq!(steps, [0, 1]);
        // Each item's result is its own row, of the batch given with it.
        let mut results = std::collections::BTreeMap::new();
        while results.len() < 4 {
            let (tensor, bytes) = tensors
                .recv_timeout(Duration::from_secs(30))
                .expect("the learner's results within 30 s");
            if tensor.from == "learn" && tensor.dtype == Dtype::F32 {
                results.insert(tensor.step, bytes);
            }
        }
        for (item, bytes) in results {
            let got: Vec<f32> = (bytes.as_chunks::<4>().0.iter())
                .map(|e| f32::from_le_bytes(*e))
                .collect();
            assert_eq!(got, row(item), "item {item}");
        }
    }
}
