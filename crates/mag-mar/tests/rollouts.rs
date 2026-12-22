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
//! What each run holds to is what the rules give, whatever the machine under it does: a member
//! may stand still for seconds on a loaded one, so nothing is asserted of how long a result
//! waited or of a run in which nothing came stale, and both are printed.
//!
//! - In each, every step's version and seed are in the ledger, each item a step took has one
//!   result of `rollout`, and a version is given a member at most once; the ledger reads back, its
//!   reader refusing a `took` that names an item with no result before it, or one taken already.
//! - The staleness holds of the results themselves: each taken is of a version, as its own bytes
//!   say it, at most s before the step's that took it; and one older is written stale, not taken,
//!   and its item run again under its own number.
//! - Each result is in the first batch given after it came, however long that was: at most K are
//!   made or being made while the learner steps (the coordinator's `cap`), so that a batch leaves
//!   none held. It is what the device rule's c, `mag_mortar::QUEUE_PERIODS`, stands for. The wait
//!   of each result, from its step's line to the line that takes it or writes it stale, is
//!   printed, in periods.
//! - A quarter of a period inside the device rule's bound, `T + F` within `(s − c) × P`, the
//!   phone's copy is not taken off for its true speed: a run that takes it off as late does so for
//!   what its steps and its fetches took there, by the ledger's own lines.
//! - A period past it, the pool takes the phone's copy off once its rollouts' figure settles,
//!   recorded as `Removal::Late`. Its first step is held until too many versions are made for its
//!   result to be taken: it comes stale, and its item runs again.
//! - The phone leaving while it runs loses only the rollout it holds, which runs again on the
//!   laptop and is counted once; one it made before, held for the learner as it leaves, is taken;
//!   and the learner runs on where it is.
//! - A learner given two batches before it has fetched either takes each by the hash its word
//!   names (`Control::Given`'s `batch`), its steps in the order given, and whichever arrangement
//!   each is given under: a member alone, the test standing in for its coordinator.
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
                "inside_the_bound_the_copy_is_not_late_for_its_true_speed",
                test::inside_the_bound_the_copy_is_not_late_for_its_true_speed,
            ),
            (
                "past_the_bound_the_copy_is_taken_off_and_a_result_too_old_comes_stale",
                test::past_the_bound_the_copy_is_taken_off_and_a_result_too_old_comes_stale,
            ),
            (
                "a_copy_s_member_leaving_loses_only_the_rollout_it_holds",
                test::a_copy_s_member_leaving_loses_only_the_rollout_it_holds,
            ),
            (
                "a_learner_given_two_batches_at_once_takes_each_by_the_hash_its_word_names",
                test::a_learner_given_two_batches_at_once_takes_each_by_the_hash_its_word_names,
            ),
            (
                "a_member_leaving_runs_no_item_of_a_copy_that_stays_again",
                test::a_member_leaving_runs_no_item_of_a_copy_that_stays_again,
            ),
            (
                "a_member_joining_mid_run_runs_no_item_of_a_copy_that_stays_again",
                test::a_member_joining_mid_run_runs_no_item_of_a_copy_that_stays_again,
            ),
        ],
    );
    #[cfg(not(unix))]
    std::process::ExitCode::SUCCESS
}

#[cfg(unix)]
mod test {
    use std::collections::{BTreeMap, BTreeSet};
    use std::io::Write;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};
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

    /// Names the file a member's rollouts say each step they begin in, a line each ([`begun`]).
    const BEGUN: &str = "MAG_MAR_TEST_BEGUN";

    /// How many steps a member's rollouts end, if it is said: the next one never does.
    const ENDS: &str = "MAG_MAR_TEST_ENDS";

    /// The adapter's bytes: each version of it is as many. Few, so that a run fetches fewer than
    /// its members' probes did, and each member's rate stays the one its probe found: a rate found
    /// on a loaded machine by fetches of a few bytes would price a version's lag by the machine.
    const ADAPTER: u64 = 1 << 16;

    /// The fetch rate the pool states for the coordinator, from which each version reaches the
    /// copies: so the pool prices a version's lag at 0.4 s and a little, the adapter's bytes
    /// over it and over the copy's member's.
    const COORDINATOR_RATE: f64 = ADAPTER as f64 / 0.4;

    /// L, K and s of the loop run. L is 1.2 s, and the copies' items and the version's lag are
    /// in step with it, so that a member standing still for a quarter of a second, as one does on
    /// a loaded machine, is a fifth of a period, within [`INSIDE`].
    const L: f64 = 1.2;
    const K: u32 = 2;
    const STALE: u32 = 2;

    /// How long a test waits for what is to come, on a machine whose members may stand still for
    /// seconds: it is a run that hangs that this ends, not one that is slow.
    const PATIENCE: Duration = Duration::from_secs(600);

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
    /// seed as [`seed_said`] says it. It says each step it begins in the file [`BEGUN`] names, as
    /// it is told the step's seed: its version is the step's by then, and the step is not held yet
    /// (`mag_mar::member::HOLD_STEP`). Of a member told how many steps it ends ([`ENDS`]), the
    /// next step stays where it is until the process ends.
    struct Roll {
        wait: Duration,
        version: u64,
        seed: Option<u64>,
        begun: Option<PathBuf>,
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
                begun: std::env::var_os(BEGUN).map(PathBuf::from),
            }))
        }
    }

    impl Unit for Roll {
        fn step(&mut self, inputs: &[Value]) -> Result<Vec<Value>, UnitError> {
            let (x, _) = unit::one_f32("roll", inputs)?;
            let item = f32::from_le_bytes(x.bytes[..4].try_into().unwrap());
            static BEGAN: AtomicU64 = AtomicU64::new(0);
            let before = BEGAN.fetch_add(1, Ordering::Relaxed);
            let ends = std::env::var(ENDS).ok().map(|n| n.parse().unwrap());
            while ends.is_some_and(|ends: u64| before >= ends) {
                thread::sleep(Duration::from_secs(1));
            }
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
            if let Some(file) = &self.begun {
                let mut file = (std::fs::OpenOptions::new().create(true).append(true))
                    .open(file)
                    .unwrap();
                writeln!(file, "{seed} {}", self.version).unwrap();
            }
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

    /// The time to give back of each member of a pool in which none is to leave: so long, since a
    /// member heard nothing of for half of it is cut off, and joins again.
    const STAYS: f64 = 120.0;

    /// The pool: the workstation, whose device holds `learn` and no copy beside it, and the
    /// laptop and the phone, each of whose holds one copy, not a second and not `learn`. Each offer
    /// states the seconds of the unit it runs, `roll`'s as `t_phone` on the phone; the coordinator
    /// states its fetch rate. Each member gives its device back in `give_back` seconds.
    fn pool(t_phone: f64, give_back: f64) -> Description {
        let member = |name: &str| Member {
            name: name.into(),
            trust: Trust::Owner,
            give_back_seconds: give_back,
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
                offer("laptop", (64 + 32) << 20, "roll", T_LAPTOP),
                offer("phone", (64 + 32) << 20, "roll", t_phone),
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

    /// The pool of three `pool` running: the members' programs, in order, and the coordinator's
    /// start file. A rollout takes the seconds its member's offer states. `env` is what a copy's
    /// member has in its environment besides, by its name. The phone's member says each step it
    /// begins ([`begun`]).
    fn three(
        files: &Files,
        pool: &Description,
        env: &[(&str, &str, &str)],
    ) -> ([Program; 3], PathBuf) {
        let at = free_address();
        let start = files.start_among(pool, "workstation", (&at, None), &["laptop", "phone"]);
        let lag = format!("{}", lag());
        let begun = path(&files.dir.join(PHONE_BEGUN));
        let mut workstation = Program::start(&start, true, &[(LEARN_SECONDS, &format!("{L}"))]);
        workstation.says("serves the door");
        let copy = |member: &str, other: &str| {
            let start = files.start_among(
                pool,
                member,
                ("127.0.0.1:0", Some(&at)),
                &["workstation", other],
            );
            let offer = pool.offers.iter().find(|o| o.device.member == member);
            let seconds = format!("{}", offer.unwrap().costs[0].seconds_per_step);
            let mut all = vec![
                (ROLL_SECONDS, seconds.as_str()),
                (mag_mar::rollouts::VERSION_LAG, lag.as_str()),
            ];
            if member == "phone" {
                all.push((BEGUN, begun.as_str()));
            }
            let its = env.iter().filter(|(of, _, _)| *of == member);
            all.extend(its.map(|(_, name, value)| (*name, *value)));
            let mut program = Program::start(&start, true, &all);
            program.says("joined the pool");
            program
        };
        let laptop = copy("laptop", "phone");
        let phone = copy("phone", "laptop");
        ([workstation, laptop, phone], start)
    }

    /// The file the phone's rollouts say each step they begin in, in the directory.
    const PHONE_BEGUN: &str = "phone-begun";

    /// The steps the phone's rollouts say they began, in order: each the item, of the `n`, whose
    /// seed the step was told, and the version it began under. A line being written is not yet
    /// one of them.
    fn begun(files: &Files, n: u64) -> Vec<(u64, u64)> {
        let Ok(text) = std::fs::read_to_string(files.dir.join(PHONE_BEGUN)) else {
            return Vec::new();
        };
        let whole = text.rfind('\n').map_or("", |end| &text[..end]);
        (whole.lines())
            .map(|line| {
                let (seed, version) = line.split_once(' ').unwrap();
                let seed: u64 = seed.parse().unwrap();
                let item = (0..n).find(|&i| mag_by::item_seed(7, i) == seed).unwrap();
                (item, version.parse().unwrap())
            })
            .collect()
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

    /// Waits until the ledger holds the loop's end, as done, and the coordinator, the first of
    /// `programs`, has said it, so that every word it said of the loop is read; the programs'
    /// words if not within [`PATIENCE`].
    fn done(files: &Files, programs: &mut [Program]) {
        let limit = Instant::now() + PATIENCE;
        loop {
            let ledger = files.ledger();
            if ledger
                .iter()
                .any(|e| e.pointer("/change/done/job") == Some(&"loop".into()))
            {
                programs[0].says("`loop` is done, its ");
                return;
            }
            if let Some(failed) = ledger.iter().find_map(|e| e.pointer("/change/failed")) {
                panic!("the loop failed: {failed:#}");
            }
            if Instant::now() > limit {
                let said: Vec<Vec<String>> =
                    programs.iter_mut().map(|p| p.all_said().to_vec()).collect();
                panic!("not done in {PATIENCE:?}: {said:#?}");
            }
            thread::sleep(Duration::from_millis(100));
        }
    }

    /// A step of `learn`: its step, the version, the seed, the items it took, and when.
    type Learned = (u64, u64, Option<u64>, Vec<u64>, f64);

    /// A step of `rollout`, as its line in the ledger has it: that line, and its time.
    #[derive(Debug)]
    struct Rolled {
        line: usize,
        at: f64,
        item: u64,
        member: String,
        version: u64,
        seed: Option<u64>,
        /// The arrangement of the job it ran under.
        arrangement: u64,
        seconds: f64,
        settled: bool,
    }

    /// A result of `rollout` taken: its line in the ledger, and that line's time.
    #[derive(Debug)]
    struct Taken {
        line: usize,
        at: f64,
        item: u64,
        member: String,
    }

    /// A copy left out as late, as a record of the pool's loop has it: the record's line, the
    /// member, its item's seconds and its version's lag together, and the bound they are past.
    #[derive(Debug)]
    struct Late {
        line: usize,
        at: f64,
        member: String,
        seconds: f64,
        bound: f64,
    }

    /// The loop's lines in the ledger, by kind.
    struct Lines {
        /// `rollout`'s steps.
        rolls: Vec<Rolled>,
        /// `learn`'s steps.
        learns: Vec<Learned>,
        /// `rollout`'s results, as taken.
        taken: Vec<Taken>,
        /// `learn`'s results, by item.
        learned: BTreeMap<u64, u64>,
        /// The results written stale: the item, the version its step began under, the version
        /// current, and when.
        stale: Vec<(u64, u64, u64, f64)>,
        /// The versions written, in order, and those given each member.
        versions: Vec<u64>,
        given: Vec<(String, u64)>,
        /// The copies the pool's records leave out as late.
        late: Vec<Late>,
        /// The rate each member says it fetches at, in bytes a second, as it joins and whenever it
        /// says it again: with the line.
        rates: Vec<(usize, String, f64)>,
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
            rates: vec![],
        };
        for (line, e) in files.ledger().into_iter().enumerate() {
            let at = e["at"].as_f64().unwrap();
            let change = &e["change"];
            let u = |v: &serde_json::Value| v.as_u64().unwrap();
            if let Some(s) = change.get("step").filter(|s| s["job"] == "loop") {
                let version = s.get("version").map_or(0, u);
                let seed = s.get("seed").map(u);
                match s["part"].as_str().unwrap() {
                    "rollout" => l.rolls.push(Rolled {
                        line,
                        at,
                        item: u(&s["item"]),
                        member: s["device"]["member"].as_str().unwrap().into(),
                        version,
                        seed,
                        arrangement: u(&s["arrangement"]),
                        seconds: s["seconds"].as_f64().unwrap(),
                        settled: s.get("settled") != Some(&false.into()),
                    }),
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
                    "rollout" => l.taken.push(Taken {
                        line,
                        at,
                        item: u(&r["item"]),
                        member: r["member"].as_str().unwrap().into(),
                    }),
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
            for member in [
                change.pointer("/join/member"),
                change.pointer("/report/member"),
            ] {
                let Some(member) = member else { continue };
                if let Some(rate) = member["fetch_bytes_per_second"].as_f64() {
                    l.rates
                        .push((line, member["name"].as_str().unwrap().into(), rate));
                }
            }
            let candidates = e.pointer("/record/candidates").and_then(|c| c.as_array());
            for c in candidates.into_iter().flatten() {
                let left = (c["left_out"].as_array().into_iter().flatten())
                    .filter_map(|p| p.get(1))
                    .chain(c.get("removed"));
                let late = left.filter_map(|r| r.get("late")).map(|r| Late {
                    line,
                    at,
                    member: r["device"]["member"].as_str().unwrap().into(),
                    seconds: r["seconds"].as_f64().unwrap(),
                    bound: r["bound"].as_f64().unwrap(),
                });
                l.late.extend(late);
            }
        }
        l
    }

    /// The bytes of each result of `learn`, by item, once the job is done, as its three `f32`s:
    /// written by the door into a directory of `files`. The door refuses them until the job's end
    /// is synced, which its line in the ledger is written before: asked again until then.
    fn results(files: &Files, start: &Path, n: u64) -> BTreeMap<u64, Vec<f32>> {
        let dir = files.dir.join("results");
        let limit = Instant::now() + PATIENCE;
        loop {
            let (code, said, _) = door(start, &["result", "loop", &path(&dir)]);
            if code == Some(0) {
                break;
            }
            assert!(
                said.contains("is not done") && Instant::now() < limit,
                "{said}"
            );
            thread::sleep(Duration::from_millis(100));
        }
        (0..n)
            .map(|item| {
                let file = std::fs::read(dir.join(format!("learn-{item}.safetensors"))).unwrap();
                let tensors = safetensors::SafeTensors::deserialize(&file).unwrap();
                let row = (tensors.tensor("learn").unwrap().data().as_chunks::<4>().0)
                    .iter()
                    .map(|e| f32::from_le_bytes(*e))
                    .collect();
                (item, row)
            })
            .collect()
    }

    /// What every run of the loop holds to, of `n` items, `said` its coordinator's words: each
    /// item's rollout taken once and learned once; every step's seed its item's, and its version
    /// one written before it; each step of the learner took its batch whole, K or what was left,
    /// every item once, each its result's line once; no result written stale taken from that step;
    /// a version given each member once at most; and the versions one a step. Each item's result
    /// is its rollout's, of its seed, under the version its taken step began under, and no more
    /// than `STALE` versions before that of the step that took it. Each result that came is taken
    /// or written stale, and is in the first batch given after it came ([`left_held`]). The
    /// learner's steps are one runner's.
    fn holds(files: &Files, start: &Path, said: &[String], n: u64) -> Lines {
        // The ledger reads back, its reader judging each step's `took` against the results
        // before it (`mag_by::LedgerError::Took`).
        let text = std::fs::read_to_string(files.dir.join("ledger.jsonl")).unwrap();
        if let Err(e) = mag_by::Ledger::from_lines(&text) {
            panic!("the ledger does not read back: {e}");
        }
        let l = lines(files);
        let taken: BTreeMap<u64, usize> = l.taken.iter().fold(BTreeMap::new(), |mut m, t| {
            *m.entry(t.item).or_default() += 1;
            m
        });
        assert_eq!(taken.len() as u64, n, "every item's rollout taken");
        assert!(taken.values().all(|&c| c == 1), "each once: {taken:?}");
        assert_eq!(l.learned.len() as u64, n);
        assert!(l.learned.values().all(|&c| c == 1), "{:?}", l.learned);
        for r in &l.rolls {
            assert_eq!(r.seed, Some(mag_by::item_seed(7, r.item)), "{r:?}");
            assert!(r.version <= l.versions.len() as u64, "{r:?}");
        }
        // The version of the step that took each item.
        let mut took: BTreeMap<u64, u64> = BTreeMap::new();
        for (i, (step, version, seed, items, _)) in l.learns.iter().enumerate() {
            assert_eq!(*step, i as u64, "the learner's steps in order, once each");
            assert_eq!(*version, *step);
            assert_eq!(*seed, Some(mag_by::item_seed(7, *step)));
            let left = n - took.len() as u64;
            assert_eq!(items.len() as u64, left.min(u64::from(K)), "step {step}");
            for item in items {
                let before = took.insert(*item, *version);
                assert_eq!(before, None, "item {item} taken twice");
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
            let taken = l.taken.iter().find(|t| t.item == item).unwrap();
            assert!(taken.at > at, "item {item} taken before it was stale");
        }
        // Each learner's result is its item's rollout, of its seed, under the version of a step
        // of it begun before it was taken; and that version, which the rollout's own bytes say, is
        // within the staleness of the step that took it.
        let results = results(files, start, n);
        for t in &l.taken {
            let (item, got) = (t.item, &results[&t.item]);
            let ran: Vec<u64> = (l.rolls.iter())
                .filter(|r| r.item == item && r.line < t.line)
                .map(|r| r.version)
                .collect();
            assert_eq!(got[0], item as f32);
            let version = got[1] as u64;
            assert!(ran.contains(&version), "item {item}: {got:?}, {ran:?}");
            assert_eq!(got[2], seed_said(item), "item {item}");
            let at = took[&item];
            assert!(
                at.saturating_sub(version) <= u64::from(STALE),
                "item {item}, of version {version}, was taken by the step of version {at}"
            );
        }
        // Each time a result came and was held for the learner, by its item: all but the one taken
        // were written stale, and none was lost.
        let mut came: BTreeMap<u64, usize> = BTreeMap::new();
        for (item, _) in said.iter().filter_map(|line| held_from(line)) {
            *came.entry(item).or_default() += 1;
        }
        for (item, came) in came {
            let stale = l.stale.iter().filter(|s| s.0 == item).count();
            assert_eq!(
                came,
                stale + 1,
                "item {item}: held, and neither taken nor stale"
            );
        }
        // One runner's steps: the learner was not begun again as the copies' arrangement changed.
        let begun = "runs `learn` of the job `loop`, the learner";
        let begun: Vec<&String> = said.iter().filter(|line| line.contains(begun)).collect();
        assert_eq!(begun.len(), 1, "{begun:?}");
        let left = left_held(said, &l);
        assert!(
            left.is_empty(),
            "results that came before a batch and were not in it: {left:?}"
        );
        l
    }

    /// The number that follows `what` in the word `line`, if it is there.
    fn after(line: &str, what: &str) -> Option<u64> {
        let rest = line.split_once(what)?.1;
        let digits = rest.find(|c: char| !c.is_ascii_digit());
        rest[..digits.unwrap_or(rest.len())].parse().ok()
    }

    /// The item and the member whose result the coordinator says in `line` it holds for the
    /// learner, if it says so there.
    fn held_from(line: &str) -> Option<(u64, &str)> {
        let item = after(line, "holds the result of `rollout` for item ")?;
        let member = line.split_once("from `")?.1.split_once('`')?.0;
        Some((item, member))
    }

    /// The results a batch left held though it could have been their own: each the learner's step
    /// and the items, as the coordinator says in `said` what it holds, gives and lets go, in
    /// order. A result is its step's once both are heard, on two channels: one whose step's line
    /// is after the batch's was not to be given yet. The copies make K at most for a batch under
    /// one arrangement of the job, and where the arrangement changes, those on their way from the
    /// copies before come besides: only past K of one arrangement's are any left.
    fn left_held(said: &[String], l: &Lines) -> Vec<(u64, Vec<u64>)> {
        let mut held: BTreeMap<u64, String> = BTreeMap::new();
        let mut left = Vec::new();
        let mut given = 0;
        for line in said {
            if let Some((item, member)) = held_from(line) {
                held.insert(item, member.into());
            } else if let Some(item) = after(line, "takes no result of `rollout` for item ") {
                held.remove(&item);
            } else if after(line, "gives `learn` of `loop` its step ") == Some(given) {
                let step = given;
                given += 1;
                let items = &l.learns[step as usize].3;
                let batch = (l.taken.iter())
                    .filter(|t| items.contains(&t.item))
                    .map(|t| t.line)
                    .min()
                    .unwrap();
                // Those it could give, by the arrangement each ran under.
                let mut could: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
                for (&item, member) in &held {
                    let ran = (l.rolls.iter().rev())
                        .find(|r| r.item == item && r.member == *member && r.line < batch);
                    if let Some(ran) = ran {
                        could.entry(ran.arrangement).or_default().push(item);
                    }
                }
                for of in could.into_values().filter(|of| of.len() > K as usize) {
                    left.push((step, of));
                }
                held.retain(|item, _| !items.contains(item));
            }
        }
        assert_eq!(given, l.learns.len() as u64, "a step given is not said");
        left
    }

    /// The wait of each result in the coordinator's queue, in periods: from the line of the step
    /// that made it to the line that takes it, or that writes it stale, over the version period,
    /// the mean time between the learner's steps. A result written stale waited at least so
    /// long, and is counted too: left out, the waits would leave out the very results that waited
    /// too long. The period, the most and the mean; and the longest the ledger stood still, which
    /// on a loaded machine tells a wait of the rule's from one of the machine's.
    fn waits(l: &Lines) -> (f64, f64, f64, f64) {
        let at: Vec<f64> = l.learns.iter().map(|s| s.4).collect();
        let period = (at[at.len() - 1] - at[0]) / (at.len() - 1) as f64;
        let ended =
            (l.taken.iter().map(|t| (t.item, t.at))).chain(l.stale.iter().map(|s| (s.0, s.3)));
        let waits: Vec<f64> = ended
            .map(|(item, when)| {
                let made = (l.rolls.iter())
                    .filter(|r| r.item == item && r.at <= when)
                    .map(|r| r.at)
                    .fold(f64::NAN, f64::max);
                (when - made) / period
            })
            .collect();
        let most = waits.iter().copied().fold(0.0, f64::max);
        let mean = waits.iter().sum::<f64>() / waits.len() as f64;
        let mut all: Vec<f64> = (l.rolls.iter().map(|r| r.at))
            .chain(l.taken.iter().map(|t| t.at))
            .chain(at)
            .collect();
        all.sort_by(f64::total_cmp);
        let still = all.windows(2).map(|w| w[1] - w[0]).fold(0.0, f64::max);
        (period, most, mean, still)
    }

    /// The lag of a version to `member`, as the pool prices it at the ledger's line `line`: the
    /// adapter's bytes at the rate the coordinator states, and at the last rate `member` said.
    fn lag_at(l: &Lines, member: &str, line: usize) -> f64 {
        let said = (l.rates.iter().rev()).find(|(at, of, _)| *at < line && of == member);
        let rate = said.map_or(mag_mortar::FETCH_BYTES_PER_SECOND, |(_, _, rate)| *rate);
        ADAPTER as f64 / COORDINATOR_RATE + ADAPTER as f64 / rate
    }

    /// Holds that a copy the pool left out as late, where it did one, was past the bound, `(s − c)`
    /// periods, none shorter than L, and for what it took there: its figure is the mean of its
    /// settled steps' seconds by the ledger's own lines, with its version's lag.
    fn late_by_its_steps(l: &Lines) {
        let bound = (f64::from(STALE) - mag_mortar::QUEUE_PERIODS) * L;
        for late in &l.late {
            let settled: Vec<f64> = (l.rolls.iter())
                .filter(|r| r.member == late.member && r.settled && r.line < late.line)
                .map(|r| r.seconds)
                .collect();
            let mean = settled.iter().sum::<f64>() / settled.len() as f64;
            let lag = lag_at(l, &late.member, late.line);
            assert!(
                late.seconds > late.bound
                    && late.bound > bound - 1e-6
                    && settled.len() as u64 >= mag_mortar::TRIAL_STEPS
                    && (late.seconds - lag - mean).abs() < 1e-6,
                "{late:?}, where L gives a bound of {bound} s, {} settled steps took {mean:.3} s on \
                 average, and a version's lag is {lag:.3} s",
                settled.len()
            );
        }
    }

    /// How far inside the device rule's bound the phone's rollout is, in periods of L, where the
    /// test holds it near the bound: a quarter, 0.3 s an item, so that it takes a member that
    /// stands still for that long an item, on average, for its copy to be late.
    const INSIDE: f64 = 0.25;

    /// The phone's rollout `notch` periods of L past the device rule's bound, `T + F` against
    /// `(s − c) × P`, P being L here.
    fn t_phone(notch: f64) -> f64 {
        (f64::from(STALE) - mag_mortar::QUEUE_PERIODS + notch) * L - lag()
    }

    /// The loop's end, as the tests print it: its period and the waits in it, in periods; what
    /// came stale; the copies left out as late; and how long the ledger once stood still.
    fn said_of(l: &Lines, t: f64, n: u64) -> String {
        let (period, most, mean, still) = waits(l);
        let by = |member: &str| {
            let taken = l.taken.iter().filter(|t| t.member == member).count();
            let stale = l.stale.iter().filter(|s| made_by(l, s) == member).count();
            format!("{member} made {taken} taken and {stale} stale")
        };
        format!(
            "T phone {t:.3} s, F {:.3} s, L {L} s: period {period:.3} s; a result's wait in the \
             queue {most:.2} periods at most, {mean:.2} on average; of {n}, the {} and the {}; \
             {} records leave a copy out as late; the ledger stood still for {still:.2} s once",
            lag(),
            by("laptop"),
            by("phone"),
            l.late.len()
        )
    }

    /// The member whose step of the item the stale line `stale` is of: the last to begin it under
    /// the version the line names, before it.
    fn made_by<'a>(l: &'a Lines, &(item, version, _, at): &(u64, u64, u64, f64)) -> &'a str {
        (l.rolls.iter().rev())
            .find(|r| r.item == item && r.version == version && r.at <= at)
            .map(|r| r.member.as_str())
            .expect("a step of the item under the version")
    }

    /// At a bound [`INSIDE`] periods inside the device rule, the phone's rollout taking what the
    /// rule leaves it less a quarter of a period: the phone's results are taken beside the
    /// laptop's, and its copy is not taken off for its true speed. Where the machine held its
    /// member up so long that its steps' own mean passes the bound, the pool takes it off for
    /// that, which its record has to bear out ([`late_by_its_steps`]).
    pub fn inside_the_bound_the_copy_is_not_late_for_its_true_speed() {
        let files = Files::new("rollouts", "bound");
        let n = 60;
        let t = t_phone(-INSIDE);
        assert!(t > 0.05, "{t}");
        let (mut programs, start) = three(&files, &pool(t, STAYS), &[]);
        submit(&files, &start, n as usize);
        done(&files, &mut programs);
        let l = holds(&files, &start, programs[0].all_said(), n);
        println!("{}", said_of(&l, t, n));
        late_by_its_steps(&l);
        let phone = l.taken.iter().filter(|t| t.member == "phone").count();
        assert!(phone > 0, "the phone made no result taken");
    }

    /// A period past the bound, the phone's copy is taken off as late once its figure settles, and
    /// the laptop's runs the rest. Its first step is held as it begins until more versions are
    /// made than a result may be old: its result comes stale whatever the machine does, is not
    /// taken, and its item runs again. The step's seconds are not the hold's.
    pub fn past_the_bound_the_copy_is_taken_off_and_a_result_too_old_comes_stale() {
        let files = Files::new("rollouts", "past");
        let n = 100;
        let t = t_phone(1.0);
        let hold = path(&files.dir.join("hold-the-phone"));
        std::fs::write(&hold, b"").unwrap();
        let held = [("phone", mag_mar::member::HOLD_STEP, hold.as_str())];
        let (mut programs, start) = three(&files, &pool(t, STAYS), &held);
        submit(&files, &start, n as usize);
        let limit = Instant::now() + PATIENCE;
        let (item, version) = loop {
            assert!(Instant::now() < limit, "the phone began no step");
            if let [first, ..] = begun(&files, n)[..] {
                break first;
            }
            thread::sleep(Duration::from_millis(10));
        };
        while lines(&files).versions.len() as u64 <= version + u64::from(STALE) {
            assert!(Instant::now() < limit, "the learner made no more versions");
            thread::sleep(Duration::from_millis(10));
        }
        std::fs::remove_file(&hold).unwrap();
        done(&files, &mut programs);
        let l = holds(&files, &start, programs[0].all_said(), n);
        println!("{}", said_of(&l, t, n));
        let stale = |s: &&(u64, u64, u64, f64)| (s.0, s.1) == (item, version);
        assert!(
            (l.stale.iter().find(stale)).is_some_and(|s| made_by(&l, s) == "phone"),
            "item {item}, begun under version {version}, is not stale: {:?}",
            l.stale
        );
        late_by_its_steps(&l);
        let Some(late) = l.late.iter().find(|r| r.member == "phone") else {
            panic!("the phone's copy not taken off as late: {:?}", l.late);
        };
        let (first, last) = (l.rolls[0].at, l.learns[l.learns.len() - 1].4);
        println!(
            "the phone's copy taken off {:.0} s into the loop's {:.0}",
            late.at - first,
            last - first
        );
        // Off for good: an arrangement is named by its entry in the ledger, and under the one that
        // took the copy off, or any after, the phone runs nothing and the laptop the rest.
        let after = |r: &&Rolled| r.arrangement >= late.line as u64;
        let ran: BTreeSet<&str> = (l.rolls.iter().filter(after))
            .map(|r| r.member.as_str())
            .collect();
        assert_eq!(ran, BTreeSet::from(["laptop"]), "{late:?}");
    }

    /// The items the coordinator `workstation` has given the phone's copy, as it says them: one
    /// at a time, as a loop's source is given.
    fn given_the_phone(workstation: &mut Program) -> BTreeSet<u64> {
        let given = "gives `rollout` of `loop` on phone/0 1 items, from ";
        (workstation.all_said().iter())
            .filter_map(|l| l.split_once(given))
            .map(|(_, rest)| rest.split(':').next().unwrap().parse().unwrap())
            .collect()
    }

    /// The phone leaving while its copy runs an item loses only that rollout: the item runs
    /// again on the laptop, and is taken once, and every result the phone made before is taken
    /// as it was, the one held for the learner as it leaves among them. The learner runs on where
    /// it is, through the arrangement that took the phone's copy away ([`holds`]).
    ///
    /// What is held and what runs as the phone leaves is laid down, whatever the machine does. The
    /// laptop's first step is held as it begins, so that the phone alone makes results: K, which
    /// the learner takes, and one more, which waits, there being no other to make K with it. The
    /// phone's step after that never ends ([`ENDS`]): it leaves running it, at the end of its time
    /// to give back. The laptop's goes on once the pool has written the phone's leave.
    pub fn a_copy_s_member_leaving_loses_only_the_rollout_it_holds() {
        let files = Files::new("rollouts", "leaving");
        let n = 20;
        let hold = path(&files.dir.join("hold-the-laptop"));
        std::fs::write(&hold, b"").unwrap();
        let ends = K as usize + 1;
        let held = [
            ("laptop", mag_mar::member::HOLD_STEP, hold.as_str()),
            ("phone", ENDS, &format!("{ends}")),
        ];
        let (mut programs, start) = three(&files, &pool(t_phone(-INSIDE), 10.0), &held);
        submit(&files, &start, n as usize);
        let limit = Instant::now() + PATIENCE;
        let (waits, runs) = loop {
            assert!(Instant::now() < limit, "the phone made no {ends} results");
            let came: Vec<u64> = (programs[0].all_said().iter())
                .filter_map(|line| held_from(line))
                .map(|(item, member)| {
                    assert_eq!(member, "phone", "item {item}");
                    item
                })
                .collect();
            let begun = begun(&files, n);
            if came.len() == ends && begun.len() > ends {
                break (came[ends - 1], begun[ends].0);
            }
            thread::sleep(Duration::from_millis(10));
        };
        programs[2].terminate();
        let leave = loop {
            assert!(Instant::now() < limit, "the phone's leave is not written");
            let of = |e: &serde_json::Value| {
                e.pointer("/change/leave/device/member") == Some(&"phone".into())
            };
            if let Some(line) = files.ledger().iter().position(of) {
                break line;
            }
            thread::sleep(Duration::from_millis(10));
        };
        std::fs::remove_file(&hold).unwrap();
        done(&files, &mut programs[..2]);
        let l = holds(&files, &start, programs[0].all_said(), n);
        let by = |member: &str| -> BTreeSet<u64> {
            let taken = l.taken.iter().filter(|t| t.member == member);
            taken.map(|t| t.item).collect()
        };
        println!(
            "the phone left running item {runs}, its result of item {waits} held; of {n}, it made \
             {:?}",
            by("phone")
        );
        // The result that waited is the phone's still, and was taken after it left.
        let waited = l.taken.iter().find(|t| t.item == waits).unwrap();
        assert!(
            waited.member == "phone" && waited.line > leave,
            "{waited:?}, the phone's leave at line {leave}"
        );
        // What the phone was given and whose result was not taken from it is what it ran.
        let given = given_the_phone(&mut programs[0]);
        let lost: BTreeSet<u64> = given.difference(&by("phone")).copied().collect();
        assert_eq!(lost, BTreeSet::from([runs]), "given {given:?}");
        assert!(by("laptop").contains(&runs), "item {runs}");
    }

    /// A learner given two batches before it has fetched either takes each by the hash its word
    /// names: the laptop's member alone, the learner placed on it, its coordinator the test's
    /// stand-in. The stand-in names the member a reader of both batches' blobs, of the same size,
    /// and gives both at its first pull; the learner runs its steps 0 and 1 on items 0 and 1 and on
    /// 2 and 3, each result its own row of its own batch. Told apart by elimination, as before the
    /// word, neither blob is the one blob new to the member at the first batch, and the learner
    /// failed. The second batch is given under the next arrangement, as where one moved only the
    /// copies in between: the learner runs on across it, and takes that batch too.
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
            .with_silence(Some(PATIENCE));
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
            &pool(0.1, STAYS),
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
        // Two batches of two results each, `[item, 10 + item, 20 + item]`, of as many bytes, and
        // after them the version each was made under, 0, in 8 bytes.
        let row = |i: u64| [i as f32, 10.0 + i as f32, 20.0 + i as f32];
        let batch = |items: [u64; 2]| -> Vec<u8> {
            (items.iter())
                .flat_map(|&i| row(i))
                .flat_map(f32::to_le_bytes)
                .chain([0; 2 * 8])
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
                        bytes: 2 * (12 + 8),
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
        let limit = Instant::now() + PATIENCE;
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
                                    arrangement: 1 + k as u64,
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
                .recv_timeout(PATIENCE)
                .expect("the learner's results");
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

    /// `member`'s program, which joins the pool `pool` coordinated at `at` and runs a rollout in
    /// `seconds`, holding each step it begins while the file `hold` names is there.
    fn joins(
        files: &Files,
        (pool, at): (&Description, &str),
        (member, seconds): (&str, f64),
        hold: &Path,
    ) -> Program {
        let peer = match member {
            "laptop" => "phone",
            _ => "laptop",
        };
        let start = files.start_among(
            pool,
            member,
            ("127.0.0.1:0", Some(at)),
            &["workstation", peer],
        );
        let mut program = Program::start(
            &start,
            true,
            &[
                (ROLL_SECONDS, &format!("{seconds}")),
                (mag_mar::rollouts::VERSION_LAG, &format!("{}", lag())),
                (mag_mar::member::HOLD_STEP, hold.to_str().unwrap()),
            ],
        );
        program.says("joined the pool");
        program
    }

    /// The loop of `n` items submitted to a pool of `workstation`, which learns, and the laptop,
    /// held in its first item, and the phone too if `phone`: the programs, the pool and its
    /// address, and the files whose being there holds the laptop's steps and the phone's.
    #[allow(clippy::type_complexity)]
    fn held_apart(
        files: &Files,
        phone: bool,
        n: usize,
    ) -> (Vec<Program>, (Description, String), [PathBuf; 2]) {
        let mut pool = pool(t_phone(-INSIDE), STAYS);
        if !phone {
            // Stated slower than the learner takes its items, though it is not, so that the phone
            // adds to the loop as it joins; and within the device rule, as the phone's.
            pool.offers[1].costs[0].seconds_per_step = 0.75;
        }
        let at = free_address();
        let start = files.start_among(&pool, "workstation", (&at, None), &["laptop", "phone"]);
        let mut workstation = Program::start(&start, true, &[(LEARN_SECONDS, &format!("{L}"))]);
        workstation.says("serves the door");
        let hold = ["laptop", "phone"].map(|m| files.dir.join(format!("hold-{m}")));
        std::fs::write(&hold[0], b"").unwrap();
        let mut programs = vec![workstation];
        programs.push(joins(files, (&pool, &at), ("laptop", T_LAPTOP), &hold[0]));
        if phone {
            let t = t_phone(-INSIDE);
            programs.push(joins(files, (&pool, &at), ("phone", t), &hold[1]));
        }
        submit(files, &start, n);
        (programs, (pool, at), hold)
    }

    /// The first item that `workstation` gives `member`'s copy, as it says: the one the copy
    /// holds, where its steps are held.
    fn first_given(workstation: &mut Program, member: &str) -> u64 {
        let given = format!("gives `rollout` of `loop` on {member}/0 1 items, from ");
        let limit = Instant::now() + Duration::from_secs(600);
        loop {
            let said = workstation.all_said();
            if let Some((_, rest)) = said.iter().find_map(|l| l.split_once(&given)) {
                return rest.split(':').next().unwrap().parse().unwrap();
            }
            assert!(Instant::now() < limit, "`{member}` was given no item");
            thread::sleep(Duration::from_millis(10));
        }
    }

    /// Whether the ledger's steps say that item `item`, which the laptop's copy held as an
    /// arrangement moved another copy, was run once: by the laptop, and again only as often as a
    /// result of it was written stale. And its result is taken once, as each item's is.
    fn run_once(files: &Files, item: u64) {
        let ledger = files.ledger();
        let of = |what: &str| -> Vec<&serde_json::Value> {
            (ledger.iter())
                .filter_map(|e| e.pointer(&format!("/change/{what}")))
                .filter(|c| c["job"] == "loop" && c["part"] == "rollout" && c["item"] == item)
                .collect()
        };
        let (steps, stale, taken) = (of("step"), of("stale"), of("result"));
        assert_eq!(steps[0]["device"]["member"], "laptop", "{steps:#?}");
        assert_eq!(steps.len(), 1 + stale.len(), "{steps:#?}, {stale:#?}");
        assert_eq!(taken.len(), 1, "{taken:#?}");
    }

    /// The laptop's copy held in an item, the phone leaves: the laptop's runner runs on, ends the
    /// item, and it is not run again, nor the runner begun again. A copy that stays loses nothing
    /// of what another's leaving moves.
    pub fn a_member_leaving_runs_no_item_of_a_copy_that_stays_again() {
        let files = Files::new("rollouts", "stays-leave");
        let (mut programs, _, [hold, _]) = held_apart(&files, true, 24);
        let item = first_given(&mut programs[0], "laptop");
        first_given(&mut programs[0], "phone");
        assert!(programs[2].terminate().success(), "{:#?}", programs[2].said);
        programs[1].says("runs on under its arrangement");
        std::fs::remove_file(&hold).unwrap();
        done(&files, &mut programs[..2]);
        run_once(&files, item);
        let said = programs[1].all_said().join("\n");
        assert_eq!(
            said.matches("runs copy 0 of `rollout`").count(),
            1,
            "{said}"
        );
    }

    /// The laptop's copy held in an item, the phone joins, and its copy is given its first: not
    /// the item the laptop holds, though it is the first without a result. That one ends on the
    /// laptop, whose runner runs on, and is not run again.
    pub fn a_member_joining_mid_run_runs_no_item_of_a_copy_that_stays_again() {
        let files = Files::new("rollouts", "stays-join");
        let (mut programs, (pool, at), [hold, holds_phone]) = held_apart(&files, false, 48);
        let item = first_given(&mut programs[0], "laptop");
        // The phone's first item is held too, so that no version the laptop's item is not of is
        // made of its results meanwhile.
        std::fs::write(&holds_phone, b"").unwrap();
        let t = t_phone(-INSIDE);
        programs.push(joins(&files, (&pool, &at), ("phone", t), &holds_phone));
        let phones = first_given(&mut programs[0], "phone");
        assert_ne!(
            phones, item,
            "the item the laptop holds was given the phone"
        );
        programs[1].says("runs on under its arrangement");
        std::fs::remove_file(&hold).unwrap();
        std::fs::remove_file(&holds_phone).unwrap();
        done(&files, &mut programs);
        run_once(&files, item);
        let said = programs[1].all_said().join("\n");
        assert_eq!(
            said.matches("runs copy 0 of `rollout`").count(),
            1,
            "{said}"
        );
    }
}
