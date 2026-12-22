//! A loop of rollouts and a learner (graph version 4; M-2) where `tests/rollouts.rs` does not
//! reach: a learner on another member than the coordinator, cut off from it; words said twice, or
//! out of order; and what is kept, where, and at which level.
//!
//! Every order of events a test needs it makes itself, and waits for nothing but what must come:
//! the learner's unit is held at the steps a test names ([`Steps`]), a member's channels are cut
//! at a relay ([`Relay`]), the ledger's writer is held by the coordinator's own hook
//! (`mag_mar::coordinator::HOLD_SYNC`), and where a member must say what no member says, the test
//! speaks for it ([`Played`]). What each run is held to is read from the ledger and from the bytes
//! of its results ([`holds`]).
//!
//! The tests run without libtest's harness, so that their binary is also the members' program,
//! carrying `roll` and `learn` (`programs::main`).

#[cfg(unix)]
mod programs;

fn main() -> std::process::ExitCode {
    #[cfg(unix)]
    return programs::main(
        test::units,
        &[
            (
                "a_learner_cut_off_as_a_copy_s_member_leaves_loses_nothing_it_made",
                test::a_learner_cut_off_as_a_copy_s_member_leaves_loses_nothing_it_made,
            ),
            (
                "what_is_said_twice_or_out_of_order_is_counted_once_and_in_order",
                test::what_is_said_twice_or_out_of_order_is_counted_once_and_in_order,
            ),
            (
                "what_rests_on_a_line_is_said_once_it_is_written_and_kept_at_its_level",
                test::what_rests_on_a_line_is_said_once_it_is_written_and_kept_at_its_level,
            ),
            (
                "a_copy_whose_unit_is_made_anew_runs_under_the_version_it_says",
                test::a_copy_whose_unit_is_made_anew_runs_under_the_version_it_says,
            ),
            (
                "a_loop_ends_as_failed_when_its_coordinator_begins_again",
                test::a_loop_ends_as_failed_when_its_coordinator_begins_again,
            ),
            (
                "a_rollout_whose_result_is_on_its_way_is_not_run_again",
                test::a_rollout_whose_result_is_on_its_way_is_not_run_again,
            ),
        ],
    );
    #[cfg(not(unix))]
    std::process::ExitCode::SUCCESS
}

#[cfg(unix)]
mod test {
    use std::collections::{BTreeMap, BTreeSet};
    use std::net::{Shutdown, TcpListener, TcpStream};
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Mutex, mpsc};
    use std::thread;
    use std::time::{Duration, Instant};

    use mag_by::{
        CONTROL, Control, Cost, Description, DeviceId, DoorAnswer, DoorRefusal, Dtype, Holding,
        Member, Offer, Taken, Tensor, Tolerance, Trust, Unit as Named,
    };
    use mag_mar::unit::{self, HostTensor, Registry, Unit, UnitError, Value, Weight};
    use mag_mar::{Channel, Link, Receiver, Sender, TlsLink, TlsSender};

    use super::programs::{BACKEND, Files, HUNG, HeldUp, Program, door, free_address, path};

    /// The adapter's bytes: each version of it is as many.
    const ADAPTER: u64 = 4096;

    /// The bytes of a rollout's result, and of the learner's of it: four numbers ([`row`]).
    const RESULT: u64 = 16;

    /// The job's seed.
    const SEED: u64 = 7;

    /// The members' time to give their devices back, and so their grace, in seconds: one no load
    /// on the machine reaches, so that a member is away only when a test cuts it off.
    const PATIENT: f64 = 60.0;

    /// How long a test waits to see that a word held is not said: long beside the coordinator's
    /// answers when nothing is held, a few milliseconds.
    const HELD: Duration = Duration::from_millis(600);

    /// The directory of [`Steps`], and the learner's steps held there, with commas between them.
    const STEPS: &str = "MAG_MAR_TEST_STEPS";
    const HELD_AT: &str = "MAG_MAR_TEST_HELD_AT";

    /// Set for a member whose `roll` takes no version while it runs, and is made anew for each.
    const ANEW: &str = "MAG_MAR_TEST_ANEW";

    /// Set for a member whose `learn` changes nothing in its first step: the version it makes is
    /// the adapter as it was submitted, byte for byte.
    const SAME: &str = "MAG_MAR_TEST_SAME";

    /// The f32 a seed is said by: its top 24 bits, which an f32 holds whole.
    fn seed_said(step: u64) -> f32 {
        (mag_by::item_seed(SEED, step) >> 40) as f32
    }

    /// The adapter's version `number`: its number, then, as its tag, the seed of the learner's
    /// step that made it as [`seed_said`] says it, 0 for the one submitted.
    fn version_bytes(number: u64, tag: f32) -> Vec<u8> {
        let mut bytes = vec![0; ADAPTER as usize];
        bytes[..8].copy_from_slice(&number.to_le_bytes());
        bytes[8..12].copy_from_slice(&tag.to_le_bytes());
        bytes
    }

    /// What the version `number` of a loop's adapter is tagged with.
    fn tag_of(number: u64) -> f32 {
        number.checked_sub(1).map_or(0.0, seed_said)
    }

    /// The result of the rollout of `item` under the version `number`: the item, the version and
    /// its tag as its adapter says them, and its seed.
    fn row(item: u64, number: u64) -> [f32; 4] {
        [item as f32, number as f32, tag_of(number), seed_said(item)]
    }

    fn bytes_of(numbers: &[f32]) -> Vec<u8> {
        numbers.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// `roll`, version 1: for an item `x`, `[x, version, tag, seed]`, the version its adapter is
    /// and its tag as the adapter's bytes say them, and the seed it was told.
    struct Roll {
        version: (u64, f32),
        seed: Option<u64>,
        anew: bool,
    }

    fn version_of(file: &Path) -> (u64, f32) {
        let bytes = std::fs::read(file).unwrap();
        (
            u64::from_le_bytes(bytes[..8].try_into().unwrap()),
            f32::from_le_bytes(bytes[8..12].try_into().unwrap()),
        )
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
            Ok(Box::new(Roll {
                version: version_of(adapter.path),
                seed: None,
                anew: std::env::var_os(ANEW).is_some(),
            }))
        }
    }

    impl Unit for Roll {
        fn step(&mut self, inputs: &[Value]) -> Result<Vec<Value>, UnitError> {
            let (x, _) = unit::one_f32("roll", inputs)?;
            let item = f32::from_le_bytes(x.bytes[..4].try_into().unwrap());
            let seed = self.seed.take().map_or(-1.0, |s| (s >> 40) as f32);
            let out = [item, self.version.0 as f32, self.version.1, seed];
            Ok(vec![Value::Host(HostTensor {
                dtype: Dtype::F32,
                shape: vec![4],
                bytes: bytes_of(&out),
            })])
        }

        fn seed(&mut self, seed: u64) {
            self.seed = Some(seed);
        }

        fn weight(&mut self, _: usize, weight: Weight<'_>) -> Result<bool, UnitError> {
            if self.anew {
                return Ok(false);
            }
            self.version = version_of(weight.path);
            Ok(true)
        }
    }

    /// `learn`, version 1: each step the adapter's next version, tagged with the seed the step was
    /// told, and its batch as it came, each item's result its rollout's. It waits at the steps it
    /// is held at ([`Steps`]). Its state is its count of steps.
    struct Learn {
        steps: u64,
        seed: Option<u64>,
        held: Option<(PathBuf, Vec<u64>)>,
    }

    impl Learn {
        fn make(weights: &[Weight<'_>]) -> Result<Box<dyn Unit>, UnitError> {
            unit::no_weights("learn", weights)?;
            let held = std::env::var_os(STEPS).map(|dir| {
                let at = std::env::var(HELD_AT).unwrap();
                (
                    dir.into(),
                    at.split(',').map(|s| s.parse().unwrap()).collect(),
                )
            });
            Ok(Box::new(Learn {
                steps: 0,
                seed: None,
                held,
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
            if let Some((dir, _)) = (self.held.as_ref()).filter(|(_, at)| at.contains(&self.steps))
            {
                std::fs::write(dir.join(format!("held-{}", self.steps)), b"").unwrap();
                while !dir.join(format!("go-{}", self.steps)).exists() {
                    thread::sleep(Duration::from_millis(5));
                }
            }
            self.steps += 1;
            let tag = self.seed.take().map_or(-1.0, |s| (s >> 40) as f32);
            let same = self.steps == 1 && std::env::var_os(SAME).is_some();
            let (number, tag) = if same { (0, 0.0) } else { (self.steps, tag) };
            Ok(vec![
                Value::Host(HostTensor {
                    dtype: Dtype::Bytes,
                    shape: vec![ADAPTER],
                    bytes: version_bytes(number, tag),
                }),
                Value::Host(batch.clone()),
            ])
        }

        fn seed(&mut self, seed: u64) {
            self.seed = Some(seed);
        }

        fn state(&self) -> Result<Vec<(String, HostTensor)>, UnitError> {
            Ok(vec![("steps".into(), count_of_steps(self.steps))])
        }
    }

    fn count_of_steps(steps: u64) -> HostTensor {
        HostTensor {
            dtype: Dtype::I64,
            shape: vec![1],
            bytes: (steps as i64).to_le_bytes().to_vec(),
        }
    }

    /// The units of the program this binary is: `mag-mar`'s own, `roll` and `learn`.
    pub fn units() -> Registry {
        let mut units = Registry::builtin();
        units.register("roll", 1, Roll::make);
        units.register("learn", 1, Learn::make);
        units
    }

    /// The steps the learner's unit is held at, in a directory it is told of: at each it says so
    /// by a file and waits until the test lets it go on, so that a test acts while the learner is
    /// inside a step it chose, however long the machine takes over anything.
    struct Steps {
        dir: PathBuf,
        at: String,
    }

    impl Steps {
        fn new(files: &Files, at: &[u64]) -> Steps {
            let dir = files.dir.join("steps");
            std::fs::create_dir_all(&dir).unwrap();
            let at: Vec<String> = at.iter().map(u64::to_string).collect();
            Steps {
                dir,
                at: at.join(","),
            }
        }

        fn env(&self) -> [(&str, &str); 2] {
            [(STEPS, self.dir.to_str().unwrap()), (HELD_AT, &self.at)]
        }

        /// Waits until the learner is inside its step `step`.
        fn held(&self, step: u64) {
            let file = self.dir.join(format!("held-{step}"));
            let limit = Instant::now() + HUNG;
            while !file.exists() {
                assert!(
                    Instant::now() < limit,
                    "the learner never began step {step}"
                );
                thread::sleep(Duration::from_millis(5));
            }
        }

        fn go(&self, step: u64) {
            std::fs::write(self.dir.join(format!("go-{step}")), b"").unwrap();
        }
    }

    /// A pool of `members`, the first the coordinator, each with its devices: a device's memory in
    /// MiB, and the unit it runs. A copy of `rollout` takes 64 MiB and `learn` 512, so a device of
    /// 96 holds one copy and no second, and one of 544 the learner and no copy beside it.
    fn pool(members: &[(&str, &[(u64, &str)])]) -> Description {
        let offers = members.iter().flat_map(|(name, devices)| {
            devices.iter().zip(0..).map(|((mib, unit), index)| Offer {
                device: DeviceId {
                    member: name.to_string(),
                    index,
                },
                backend: BACKEND,
                memory_bytes: mib << 20,
                tolerances: vec![Tolerance::F32],
                dtypes: vec![Dtype::F32],
                costs: vec![Cost {
                    unit: Named {
                        name: unit.to_string(),
                        version: 1,
                    },
                    seconds_per_step: 0.1,
                    band: 0.05,
                    estimate: false,
                }],
            })
        });
        Description {
            at: 0.0,
            members: (members.iter())
                .map(|(name, _)| Member {
                    name: name.to_string(),
                    trust: Trust::Owner,
                    give_back_seconds: PATIENT,
                    units: None,
                    fetch_bytes_per_second: Some(1e9),
                })
                .collect(),
            offers: offers.collect(),
            jobs: vec![],
            formats: vec![],
        }
    }

    /// The start file of `member` in `pool`, whose coordinator, the first member, it dials at
    /// `at`, or, for the coordinator, which listens there.
    fn start_of(files: &Files, pool: &Description, member: &str, at: &str) -> PathBuf {
        let others: Vec<&str> = (pool.members.iter())
            .map(|m| m.name.as_str())
            .filter(|m| *m != member)
            .collect();
        let dials = (member != "workstation").then_some(at);
        let listens = if dials.is_some() { "127.0.0.1:0" } else { at };
        files.start_among(pool, member, (listens, dials), &others)
    }

    /// `member`'s program, once it has joined, or, the coordinator, once it serves the door.
    fn started(start: &Path, member: &str, env: &[(&str, &str)]) -> Program {
        let mut program = Program::start(start, true, env);
        program.says(if member == "workstation" {
            "serves the door"
        } else {
            "joined the pool"
        });
        program
    }

    /// Submits the job `loop` at the door of `start`: `n` items, item `i` the number `i`, each a
    /// rollout's, and `learn`, which takes `k` of their results a step, whatever their versions.
    /// The adapter's hash.
    fn submit(files: &Files, start: &Path, n: u64, k: u64) -> String {
        let adapter = files.dir.join("adapter");
        std::fs::write(&adapter, version_bytes(0, 0.0)).unwrap();
        let hash = mag_mar::store::hash_of(&version_bytes(0, 0.0));
        let graph = serde_json::json!({
            "format": "mag-graph",
            "version": 4,
            "job": { "name": "loop", "priority": 1, "seed": SEED },
            "inputs": [{ "name": "x", "bytes": 4, "keep": "site" }],
            "parts": [
                {
                    "name": "rollout",
                    "unit": { "name": "roll", "version": 1 },
                    "mark": "replicable",
                    "step": "item",
                    "memory_bytes": 64 << 20,
                    "weights": [{ "hash": hash, "bytes": ADAPTER, "keep": "site" }],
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
                { "from": "rollout", "to": "learn", "dtype": "f32", "bytes": RESULT, "take": k },
                { "from": "learn", "dtype": "bytes", "bytes": 0 },
                {
                    "from": "learn", "dtype": "bytes", "bytes": 0,
                    "version_of": { "part": "rollout", "blob": 0 }
                },
                { "from": "learn", "dtype": "f32", "bytes": RESULT }
            ]
        });
        let text = serde_json::to_string_pretty(&graph).unwrap();
        mag_by::Graph::from_json(&text).unwrap();
        let file = files.dir.join("loop.json");
        std::fs::write(&file, text).unwrap();
        let mut args = vec!["submit".to_string(), path(&file)];
        for i in 0..n {
            let item = files.f32_file(&format!("x{i}"), "x", &[i as f32]);
            args.extend(["--item".into(), "x".into(), path(&item)]);
        }
        args.extend(["--weight".into(), path(&adapter)]);
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        let (code, said, _) = door(start, &args);
        assert_eq!(code, Some(0), "{said}");
        hash
    }

    /// Whether `member`'s store keeps the blob `hash`.
    fn keeps(files: &Files, member: &str, hash: &str) -> bool {
        let blobs = files.dir.join(format!("state-{member}/blobs"));
        assert!(blobs.is_dir(), "{}", blobs.display());
        blobs.join(&hash["sha256:".len()..]).exists()
    }

    /// A relay between a member and the coordinator it dials, which passes the bytes of each of
    /// its connections on both ways, until it is barred: it then cuts them all, and takes none.
    struct Relay {
        at: String,
        /// Whether it is barred, and its connections' ends.
        ends: Arc<Mutex<(bool, Vec<TcpStream>)>>,
    }

    impl Relay {
        fn to(coordinator: &str) -> Relay {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let at = listener.local_addr().unwrap().to_string();
            let coordinator = coordinator.to_string();
            let ends: Arc<Mutex<(bool, Vec<TcpStream>)>> = Arc::default();
            let taken = ends.clone();
            let pass = |mut from: TcpStream, mut to: TcpStream| {
                thread::spawn(move || {
                    let _ = std::io::copy(&mut from, &mut to);
                    let _ = to.shutdown(Shutdown::Write);
                });
            };
            thread::spawn(move || {
                for member in listener.incoming() {
                    let Ok(member) = member else { continue };
                    let mut ends = taken.lock().unwrap();
                    if ends.0 {
                        continue;
                    }
                    let Ok(to) = TcpStream::connect(&coordinator) else {
                        continue;
                    };
                    let copy = |s: &TcpStream| s.try_clone().unwrap();
                    ends.1.extend([copy(&member), copy(&to)]);
                    pass(copy(&member), copy(&to));
                    pass(to, member);
                }
            });
            Relay { at, ends }
        }

        fn bar(&self) {
            let mut ends = self.ends.lock().unwrap();
            ends.0 = true;
            for end in ends.1.drain(..) {
                let _ = end.shutdown(Shutdown::Both);
            }
        }

        fn unbar(&self) {
            self.ends.lock().unwrap().0 = false;
        }
    }

    /// The first change of the loop's in the ledger that `find` finds something in, waited for.
    fn written<T>(files: &Files, what: &str, find: impl Fn(&serde_json::Value) -> Option<T>) -> T {
        let limit = Instant::now() + HUNG;
        loop {
            let ledger = files.ledger();
            if let Some(found) = ledger.iter().find_map(|e| find(&e["change"])) {
                return found;
            }
            if let Some(failed) = ledger.iter().find_map(|e| e.pointer("/change/failed")) {
                panic!("the loop failed, and {what} was to come: {failed:#}");
            }
            let last = ledger.last();
            assert!(Instant::now() < limit, "{what} never came; last: {last:#?}");
            thread::sleep(Duration::from_millis(20));
        }
    }

    /// The hash of the adapter's version `number`, once the ledger holds it.
    fn version_written(files: &Files, number: u64) -> String {
        written(files, &format!("version {number}"), |change| {
            let weights = change.get("weights")?;
            (weights["version"] == number).then(|| weights["hash"].as_str().unwrap().to_string())
        })
    }

    /// A rollout's step in the ledger: its item, its member and its version.
    type Rolled = (u64, String, u64);

    /// What a loop of `n` items, its learner taking `k` a step, is held to once it is done,
    /// whatever its members said, and when: the ledger reads back; each item's rollout is taken
    /// once, and learned once; no step names a version not written before it; the learner's steps
    /// are each there with the items they took, every item named once, its seed the step's; the
    /// versions are one a step, in order; and each item's result is its rollout's, by its bytes:
    /// of its seed, under the version its step's line names, itself made by the learner's step
    /// before it under that step's seed; and the state is of a learner that ran every step once.
    /// The rollouts' steps, in order.
    fn holds(files: &Files, start: &Path, n: u64, k: u64) -> Vec<Rolled> {
        holds_as(files, start, (n, k), |version| version)
    }

    /// The same, the bytes of the adapter's version `v` those a learner makes as its version
    /// `made(v)`.
    fn holds_as(
        files: &Files,
        start: &Path,
        (n, k): (u64, u64),
        made: impl Fn(u64) -> u64,
    ) -> Vec<Rolled> {
        written(files, "its end", |c| {
            (c.pointer("/done/job")? == "loop").then_some(())
        });
        // A step can be said after its job is done, on another channel than its results.
        let steps = n.div_ceil(k);
        let part = |c: &serde_json::Value, kind: &str, part: &str| -> Option<serde_json::Value> {
            let said = c.get(kind).filter(|s| s["job"] == "loop")?;
            (said["part"] == part).then(|| said.clone())
        };
        written(files, "the learner's last step", |c| {
            (part(c, "step", "learn")?["item"] == steps - 1).then_some(())
        });
        let text = std::fs::read_to_string(files.dir.join("ledger.jsonl")).unwrap();
        if let Err(e) = mag_by::Ledger::from_lines(&text) {
            panic!("the ledger does not read back: {e}\n{text}");
        }
        let u = |v: &serde_json::Value| v.as_u64().unwrap();
        let (mut rolled, mut taken) = (Vec::<Rolled>::new(), BTreeMap::new());
        let (mut learned, mut took) = (Vec::new(), BTreeMap::<u64, Vec<u64>>::new());
        let mut versions = Vec::new();
        for entry in files.ledger() {
            let c = &entry["change"];
            for name in ["rollout", "learn"] {
                let Some(step) = part(c, "step", name) else {
                    continue;
                };
                let (item, version) = (u(&step["item"]), step.get("version").map_or(0, u));
                assert!(
                    version <= versions.len() as u64,
                    "a step under a version not written: {step:#}"
                );
                assert_eq!(
                    step.get("seed").map(u),
                    Some(mag_by::item_seed(SEED, item)),
                    "{step:#}"
                );
                if name == "rollout" {
                    let member = step["device"]["member"].as_str().unwrap();
                    rolled.push((item, member.into(), version));
                    continue;
                }
                assert_eq!(version, item, "{step:#}");
                let items = step.get("took").and_then(|t| t.as_array());
                let items: Vec<u64> = items.into_iter().flatten().map(u).collect();
                took.entry(item).or_default().extend(items);
            }
            if let Some(result) = part(c, "result", "rollout") {
                let (item, member) = (u(&result["item"]), result["member"].as_str().unwrap());
                let under = (rolled.iter().rev())
                    .find(|r| r.0 == item && r.1 == member)
                    .unwrap_or_else(|| panic!("taken, and never run there: {result:#}"));
                let before = taken.insert(item, under.2);
                assert!(before.is_none(), "item {item}'s rollout taken twice");
            }
            if let Some(result) = part(c, "result", "learn") {
                learned.push(u(&result["item"]));
            }
            if let Some(weights) = c.get("weights") {
                versions.push(u(&weights["version"]));
            }
        }
        let every: Vec<u64> = (0..n).collect();
        assert_eq!(taken.keys().copied().collect::<Vec<_>>(), every);
        learned.sort_unstable();
        assert_eq!(learned, every);
        assert_eq!(
            took.keys().copied().collect::<Vec<_>>(),
            (0..steps).collect::<Vec<_>>()
        );
        for (step, items) in &took {
            assert_eq!(items.len() as u64, k.min(n - step * k), "{took:?}");
        }
        let mut named: Vec<u64> = took.values().flatten().copied().collect();
        named.sort_unstable();
        assert_eq!(named, every, "{took:?}");
        assert_eq!(
            versions,
            (1..=steps).collect::<Vec<_>>(),
            "a version a step"
        );
        // The door gives them once the job's end is synced, which its line is written before.
        let dir = files.dir.join("results");
        let limit = Instant::now() + HUNG;
        loop {
            let (code, said, _) = door(start, &["result", "loop", &path(&dir)]);
            if code == Some(0) {
                break;
            }
            let early = said.contains("is not done") && Instant::now() < limit;
            assert!(early, "{said}");
            thread::sleep(Duration::from_millis(20));
        }
        let tensor = |file: String, name: &str| -> Vec<u8> {
            let file = std::fs::read(dir.join(file)).unwrap();
            let tensors = safetensors::SafeTensors::deserialize(&file).unwrap();
            tensors.tensor(name).unwrap().data().to_vec()
        };
        for (&item, &under) in &taken {
            assert_eq!(
                tensor(format!("learn-{item}.safetensors"), "learn"),
                bytes_of(&row(item, made(under))),
                "item {item}, taken from a step under version {under}"
            );
        }
        let ran = tensor("learn-state.safetensors".into(), "steps");
        assert_eq!(ran, (steps as i64).to_le_bytes());
        rolled
    }

    /// The learner on the laptop, its copies on the coordinator's own device and on the phone.
    /// Cut off from the coordinator while it is inside a step, it makes its step's version and
    /// results with no one to send them to, and asks for its next batch with no one to hear;
    /// meanwhile the phone leaves, so that the job is placed anew while the laptop is away. Once
    /// it is back, what it made is taken, though it was made before the word of the new placing;
    /// it asks again; and it takes what is given it under the new one. It runs through the rest,
    /// one result a step, so that its last tensor, its state, is at a step as large as the job's
    /// count of items, and each before is at the number of an item no longer pending. The copies
    /// on the coordinator run under its versions too, and the coordinator's store keeps each.
    pub fn a_learner_cut_off_as_a_copy_s_member_leaves_loses_nothing_it_made() {
        let files = Files::new("loops", "cut-off");
        let pool = pool(&[
            ("workstation", &[(96, "roll")]),
            ("laptop", &[(544, "learn")]),
            ("phone", &[(96, "roll")]),
        ]);
        let at = free_address();
        let start = start_of(&files, &pool, "workstation", &at);
        let mut workstation = started(&start, "workstation", &[]);
        let relay = Relay::to(&at);
        let steps = Steps::new(&files, &[4, 5]);
        let laptop = start_of(&files, &pool, "laptop", &relay.at);
        let mut laptop = started(&laptop, "laptop", &steps.env());
        let phone = start_of(&files, &pool, "phone", &at);
        let mut phone = started(&phone, "phone", &[]);
        let n = 10;
        submit(&files, &start, n, 1);
        steps.held(4);

        relay.bar();
        workstation.says("`laptop` went without leaving");
        phone.terminate();
        workstation.says("`phone` left, its 1 devices recorded");
        steps.go(4);
        laptop.says("tensors of `loop` for `workstation`: its channel to");
        relay.unbar();
        laptop.says_times("joined the pool", 2);

        // What its step 4 made, and its next batch, under the placing it was told of since.
        version_written(&files, 5);
        steps.held(5);
        steps.go(5);
        let rolled = holds(&files, &start, n, 1);
        let last = rolled.last().unwrap();
        assert_eq!(last.1, "workstation");
        assert!(
            last.2 >= 5,
            "the coordinator's own copy ran under {rolled:?}"
        );
        let mut given = BTreeSet::new();
        for entry in files.ledger() {
            if let Some(w) = entry["change"].get("weights") {
                let hash = w["hash"].as_str().unwrap();
                assert!(keeps(&files, "workstation", hash), "dropped: {w:#}");
            }
            if let Some(g) = entry["change"].get("weights_given")
                && g["member"] == "workstation"
            {
                assert!(given.insert(g["version"].as_u64().unwrap()), "{g:#}");
            }
        }
        assert_eq!(given, (1..=n).collect());
    }

    /// A member the test speaks for, joined: its words on its control channel, on which it says
    /// besides that it is there, as a member does, and, once opened, its channel of the job.
    struct Played {
        name: &'static str,
        link: TlsLink,
        at: String,
        control: Arc<Mutex<TlsSender>>,
        words: mpsc::Receiver<Control>,
        /// The loop's submission and arrangement, as last told.
        under: (u64, u64),
        /// The blobs it was named a reader of.
        reads: Vec<Holding>,
        job: Option<(TlsSender, mpsc::Receiver<serde_json::Value>)>,
        sent: u64,
        counted: u64,
    }

    impl Played {
        fn join(files: &Files, pool: &Description, name: &'static str, at: &str) -> Played {
            let link = TlsLink::new(files.credentials(name)).unwrap();
            let (sending, mut receiving) = link.open("workstation", at, CONTROL).unwrap().split();
            let (tx, words) = mpsc::channel();
            thread::spawn(move || {
                while let Ok(word) = receiving.recv_word::<Control>() {
                    if !matches!(word, Control::Alive) && tx.send(word).is_err() {
                        return;
                    }
                }
            });
            let control = Arc::new(Mutex::new(sending));
            let saying = Arc::downgrade(&control);
            thread::spawn(move || {
                loop {
                    thread::sleep(Duration::from_millis(500));
                    let Some(control) = saying.upgrade() else {
                        return;
                    };
                    if control.lock().unwrap().send_word(&Control::Alive).is_err() {
                        return;
                    }
                }
            });
            let mut played = Played {
                name,
                link,
                at: at.into(),
                control,
                words,
                under: (0, 0),
                reads: Vec::new(),
                job: None,
                sent: 0,
                counted: 0,
            };
            played.say(Control::Join {
                member: (pool.members.iter())
                    .find(|m| m.name == name)
                    .unwrap()
                    .clone(),
                offers: (pool.offers.iter())
                    .filter(|o| o.device.member == name)
                    .cloned()
                    .collect(),
                port: None,
                runs: vec![],
            });
            played.hears("`Joined`", |w| matches!(w, Control::Joined { .. }));
            played
        }

        fn say(&self, word: Control) {
            self.control.lock().unwrap().send_word(&word).unwrap();
        }

        /// The next word `wanted` holds of, said within `within`, past the others: what each says
        /// is placed is kept in mind.
        fn hears_within(
            &mut self,
            within: Duration,
            wanted: impl Fn(&Control) -> bool,
        ) -> Option<Control> {
            let limit = Instant::now() + within;
            loop {
                let left = limit.saturating_duration_since(Instant::now());
                let word = self.words.recv_timeout(left).ok()?;
                if let Control::Placed { blobs, work, .. } = &word {
                    self.reads.extend(blobs.iter().cloned());
                    if let Some(work) = work.iter().find(|w| w.graph.job.name == "loop") {
                        self.under = (work.submission, work.arrangement);
                    }
                }
                if wanted(&word) {
                    return Some(word);
                }
            }
        }

        fn hears(&mut self, what: &str, wanted: impl Fn(&Control) -> bool) -> Control {
            self.hears_within(HUNG, wanted)
                .unwrap_or_else(|| panic!("`{}` was never told {what}", self.name))
        }

        /// Waits until it is told of the loop under another arrangement than `before`.
        fn placed_after(&mut self, before: (u64, u64)) {
            self.hears("of the loop's placing", |w| {
                matches!(w, Control::Placed { work, .. } if work.iter().any(|w| {
                    w.graph.job.name == "loop" && (w.submission, w.arrangement) != before
                }))
            });
        }

        fn device(&self, index: u32) -> DeviceId {
            DeviceId {
                member: self.name.into(),
                index,
            }
        }

        /// The copy on its second device asks for its next item, holding none.
        fn pull_item(&self) {
            self.pull("rollout", 1, vec![]);
        }

        /// The learner on its first asks for its next batch, having run `steps` steps.
        fn pull_batch(&self, steps: u64) {
            let ran = (steps > 0).then_some([0, steps]);
            self.pull("learn", 0, ran.into_iter().collect());
        }

        fn pull(&self, part: &str, index: u32, holds: Vec<[u64; 2]>) {
            self.say(Control::Pull {
                job: "loop".into(),
                submission: self.under.0,
                arrangement: self.under.1,
                part: part.into(),
                device: self.device(index),
                copy: 0,
                holds,
            });
        }

        /// What `part` is given within `within`: its items, and the blob they are, if a batch.
        fn given_within(
            &mut self,
            within: Duration,
            part: &str,
        ) -> Option<(Vec<u64>, Option<String>)> {
            let word = self.hears_within(
                within,
                |w| matches!(w, Control::Given { part: p, .. } if p == part),
            )?;
            let Control::Given { items, batch, .. } = word else {
                unreachable!()
            };
            let items = items.iter().flat_map(|&[first, end]| first..end).collect();
            Some((items, batch))
        }

        fn given(&mut self, part: &str) -> (Vec<u64>, Option<String>) {
            self.given_within(HUNG, part)
                .unwrap_or_else(|| panic!("`{part}` was given nothing"))
        }

        /// The item its copy, on its second device, is given for the asking.
        fn item(&mut self) -> u64 {
            self.pull_item();
            let (items, _) = self.given("rollout");
            assert_eq!(items.len(), 1, "one at a time: {items:?}");
            items[0]
        }

        /// Says that `part`, the learner on its first device or the copy on its second, ran the
        /// step `item` under `version` in `seconds`: two steps of one item are told apart by their
        /// seconds, and one said again in the same is counted once.
        fn stepped(&self, part: &str, item: u64, version: u64, seconds: f64) {
            self.say(Control::Stepped {
                job: "loop".into(),
                part: part.into(),
                item,
                device: self.device(u32::from(part == "rollout")),
                arrangement: self.under.1,
                seconds,
                settled: true,
                copy: 0,
                sent: 0,
                version,
            });
        }

        /// Sends the coordinator what `from` made for `to` at `step`, on its channel of the job.
        fn sends(&mut self, from: &str, to: Option<&str>, step: u64, tensor: HostTensor) {
            if self.job.is_none() {
                let channel = self.link.open("workstation", &self.at, "loop").unwrap();
                let (sending, mut receiving) = channel.split();
                let (tx, heard) = mpsc::channel();
                thread::spawn(move || {
                    while let Ok(word) = receiving.recv_word::<serde_json::Value>() {
                        if tx.send(word).is_err() {
                            return;
                        }
                    }
                });
                self.job = Some((sending, heard));
            }
            let said = Tensor {
                from: from.into(),
                to: to.map(Into::into),
                step,
                arrangement: self.under.1,
                dtype: tensor.dtype,
                shape: tensor.shape,
                bytes: tensor.bytes.len() as u64,
            };
            let (sending, _) = self.job.as_mut().unwrap();
            sending.send_tensor(&said, &tensor.bytes).unwrap();
            self.sent += 1;
        }

        /// Its channel of the job is lost: what it sends next goes on another.
        fn loses_its_channel(&mut self) {
            self.job = None;
            (self.sent, self.counted) = (0, 0);
        }

        /// Waits until everything it sent on its channel is counted: taken, or dropped as not
        /// needed.
        fn all_counted(&mut self) {
            let (_, heard) = self.job.as_ref().unwrap();
            let limit = Instant::now() + HUNG;
            while self.counted < self.sent {
                let left = limit.saturating_duration_since(Instant::now());
                let word = heard.recv_timeout(left).unwrap_or_else(|_| {
                    panic!("{} of {} sent were counted", self.counted, self.sent)
                });
                match serde_json::from_value::<Taken>(word.clone()) {
                    Ok(Taken { tensors }) => self.counted = tensors,
                    Err(_) => panic!("refused: {word:#}"),
                }
            }
        }

        /// Sends the result of its copy's rollout of `item` under `version`.
        fn sends_rollout(&mut self, item: u64, version: u64) {
            let result = HostTensor {
                dtype: Dtype::F32,
                shape: vec![4],
                bytes: bytes_of(&row(item, version)),
            };
            self.sends("rollout", Some("learn"), item, result);
        }

        /// Its copy ran `item` under `version`: its step, and its result.
        fn rolls(&mut self, item: u64, version: u64) {
            self.stepped("rollout", item, version, 0.1);
            self.sends_rollout(item, version);
        }

        /// Sends the version that its learner's step `step` makes.
        fn sends_version(&mut self, step: u64) {
            let version = HostTensor {
                dtype: Dtype::Bytes,
                shape: vec![ADAPTER],
                bytes: version_bytes(step + 1, seed_said(step)),
            };
            self.sends("learn", None, step, version);
        }

        /// Sends its learner's results of `items`, each a rollout's under the version beside it.
        fn sends_learned(&mut self, items: &[(u64, u64)]) {
            for &(item, version) in items {
                let result = HostTensor {
                    dtype: Dtype::F32,
                    shape: vec![4],
                    bytes: bytes_of(&row(item, version)),
                };
                self.sends("learn", None, item, result);
            }
        }

        /// Sends the state of its learner, which ran `steps` steps: its last word of the job.
        fn sends_state(&mut self, steps: u64) {
            let count = count_of_steps(steps);
            let view = safetensors::tensor::TensorView::new(
                safetensors::Dtype::I64,
                vec![1],
                &count.bytes,
            )
            .unwrap();
            let bytes = safetensors::serialize([("steps", view)], None).unwrap();
            let state = HostTensor {
                dtype: Dtype::Bytes,
                shape: vec![bytes.len() as u64],
                bytes,
            };
            self.sends("learn", None, steps, state);
        }
    }

    /// The coordinator's program, and the pool a test speaks for a member of: the laptop has the
    /// learner on its first device and a copy on its second, and the phone a copy on its own. The
    /// coordinator offers nothing the loop fits. Its `env` besides; its address too.
    fn spoken_for(files: &Files, env: &[(&str, &str)]) -> (Program, PathBuf, Description, String) {
        let pool = pool(&[
            ("workstation", &[(16, "roll")]),
            ("laptop", &[(544, "learn"), (96, "roll")]),
            ("phone", &[(96, "roll")]),
        ]);
        let at = free_address();
        let start = start_of(files, &pool, "workstation", &at);
        (started(&start, "workstation", env), start, pool, at)
    }

    /// Words no member that runs well says: the test speaks for the laptop, which runs the learner
    /// and a copy, and for the phone, whose copy asks for nothing. A result comes twice, the second
    /// time on another channel, as from a sender that lost the first before it heard it counted; a
    /// version comes that is not the next; a step names a version that is not written; the
    /// learner's first step is said twice, as one run again; and the phone leaves while a result
    /// waits for its learner, so that the job is placed anew. Each result is taken once all the
    /// same, each step takes what no other took, the item whose step names no version there is runs
    /// again, and the one whose result waits does not.
    pub fn what_is_said_twice_or_out_of_order_is_counted_once_and_in_order() {
        let files = Files::new("loops", "twice");
        let (_workstation, start, pool, at) = spoken_for(&files, &[]);
        let mut laptop = Played::join(&files, &pool, "laptop", &at);
        let phone = Played::join(&files, &pool, "phone", &at);
        submit(&files, &start, 4, 2);
        laptop.placed_after((0, 0));

        laptop.pull_batch(0);
        let a = laptop.item();
        laptop.rolls(a, 0);
        laptop.all_counted();
        laptop.loses_its_channel();
        laptop.sends_rollout(a, 0);
        laptop.all_counted();
        let b = laptop.item();
        laptop.rolls(b, 0);
        let (items, _) = laptop.given("learn");
        assert_eq!(items, [a, b], "each once, in the order they came");

        // The learner's first step: a version further on first, then its own.
        laptop.stepped("learn", 0, 0, 0.1);
        laptop.sends_version(5);
        laptop.sends_version(0);
        laptop.sends_learned(&[(a, 0), (b, 0)]);
        laptop.all_counted();
        laptop.stepped("learn", 0, 0, 0.2);

        // A rollout said to have run under a version there is not: its result is not held.
        let unjudged = laptop.item();
        laptop.stepped("rollout", unjudged, 9, 0.2);
        laptop.sends_rollout(unjudged, 0);
        laptop.all_counted();

        // The result of the next waits, for a second, as the phone leaves. The two left are the
        // one not judged and the one not given yet, whichever comes first.
        let c = laptop.item();
        laptop.rolls(c, 1);
        laptop.all_counted();
        let before = laptop.under;
        phone.say(Control::Leave);
        laptop.placed_after(before);
        let d = laptop.item();
        assert_eq!(
            BTreeSet::from([a, b, c, d]),
            (0..4).collect(),
            "{unjudged} is to run again, and {c} is not"
        );
        laptop.rolls(d, 1);
        laptop.pull_batch(1);
        let (items, _) = laptop.given("learn");
        assert_eq!(items, [c, d]);
        laptop.stepped("learn", 1, 1, 0.1);
        // Its step is heard before the job is done: it comes on another channel than what ends it.
        written(&files, "the learner's second step", |c| {
            let step = c.get("step").filter(|s| s["part"] == "learn")?;
            (step["item"] == 1).then_some(())
        });
        laptop.sends_version(1);
        laptop.sends_learned(&[(c, 1), (d, 1)]);
        laptop.sends_state(2);
        holds(&files, &start, 4, 2);
    }

    /// The ledger's writer held, the test speaking for the laptop as above: the learner is not
    /// told of its batch before the lines that say what it took are written, nor the copy of a
    /// version before the version's; once each is told, its lines are there. The batch and the
    /// version are kept at the level of what they were made from, `site`: the batch's reader is
    /// told so, and the pool gives the version to no later job at `outside`.
    pub fn what_rests_on_a_line_is_said_once_it_is_written_and_kept_at_its_level() {
        let files = Files::new("loops", "written");
        let hold = files.dir.join("hold");
        let env = [(mag_mar::coordinator::HOLD_SYNC, hold.to_str().unwrap())];
        let (_workstation, start, pool, at) = spoken_for(&files, &env);
        let mut laptop = Played::join(&files, &pool, "laptop", &at);
        submit(&files, &start, 2, 2);
        laptop.placed_after((0, 0));

        laptop.pull_batch(0);
        let a = laptop.item();
        laptop.rolls(a, 0);
        laptop.all_counted();
        let b = laptop.item();
        std::fs::write(&hold, b"").unwrap();
        laptop.rolls(b, 0);
        let early = laptop.given_within(HELD, "learn");
        assert!(early.is_none(), "given before its lines: {early:?}");
        std::fs::remove_file(&hold).unwrap();
        let (items, batch) = laptop.given("learn");
        let taken: Vec<u64> = (files.ledger().iter())
            .filter_map(|e| e["change"].get("result")?["item"].as_u64())
            .collect();
        assert_eq!((&items, &taken), (&vec![a, b], &vec![a, b]));
        let batch = batch.expect("a batch named by its blob");
        let read = (laptop.reads.iter().find(|h| h.hash == batch)).expect("a reader of its batch");
        assert_eq!(read.keep, Trust::Site);

        laptop.stepped("learn", 0, 0, 0.1);
        std::fs::write(&hold, b"").unwrap();
        laptop.sends_version(0);
        let told = |w: &Control| matches!(w, Control::Weights { .. });
        let early = laptop.hears_within(HELD, told);
        assert!(early.is_none(), "told before its line: {early:?}");
        std::fs::remove_file(&hold).unwrap();
        let word = laptop.hears("of the version", told);
        let Control::Weights { version, hash, .. } = word else {
            unreachable!()
        };
        let written = (files.ledger().iter())
            .find_map(|e| Some(e["change"].get("weights")?["hash"].as_str()?.to_string()));
        assert_eq!((version, Some(&hash)), (1, written.as_ref()));
        laptop.sends_learned(&[(a, 0), (b, 0)]);
        laptop.sends_state(1);
        holds(&files, &start, 2, 2);

        let graph = serde_json::json!({
            "format": "mag-graph",
            "version": 2,
            "job": { "name": "reuse", "priority": 1 },
            "inputs": [{ "name": "x", "bytes": 4, "keep": "outside" }],
            "parts": [{
                "name": "roll",
                "unit": { "name": "roll", "version": 1 },
                "mark": "atomic",
                "step": "item",
                "memory_bytes": 1 << 20,
                "weights": [{ "hash": hash, "bytes": ADAPTER, "keep": "outside" }],
                "tolerance": "f32"
            }],
            "chains": [],
            "edges": [
                { "from": "x", "to": "roll", "dtype": "f32", "bytes": 4 },
                { "from": "roll", "dtype": "f32", "bytes": RESULT }
            ]
        });
        let file = files.dir.join("reuse.json");
        std::fs::write(&file, graph.to_string()).unwrap();
        let item = files.f32_file("reused", "x", &[0.0]);
        let args = ["submit", &path(&file), "--item", "x", &path(&item)];
        let (code, said, answer) = door(&start, &args);
        assert_eq!(code, Some(4), "{said}");
        let refusal = match serde_json::from_str(&answer).unwrap() {
            DoorAnswer::Refused { refusal } => refusal,
            other => panic!("{other:?}"),
        };
        let expected = DoorRefusal::BelowKnown {
            hash,
            known: Trust::Site,
            asked: Trust::Outside,
        };
        assert_eq!(refusal, expected);
    }

    /// A copy whose unit does not take a version as it runs, and is made anew for it: its results
    /// are under the version its steps say. The learner, on the coordinator, is held at its third
    /// step until the laptop holds the second version, so that the last items are run under it or
    /// a later one. Its first version is the adapter as it was submitted, and stays in the
    /// laptop's store once it is too old to run under, not fetched again: a copy begun there later
    /// starts from it.
    pub fn a_copy_whose_unit_is_made_anew_runs_under_the_version_it_says() {
        let files = Files::new("loops", "anew");
        let pool = pool(&[
            ("workstation", &[(544, "learn")]),
            ("laptop", &[(96, "roll")]),
        ]);
        let at = free_address();
        let start = start_of(&files, &pool, "workstation", &at);
        let steps = Steps::new(&files, &[2]);
        let [dir, held] = steps.env();
        let _workstation = started(&start, "workstation", &[dir, held, (SAME, "1")]);
        let laptop = start_of(&files, &pool, "laptop", &at);
        let mut laptop = started(&laptop, "laptop", &[(ANEW, "1")]);
        let adapter = submit(&files, &start, 10, 2);
        steps.held(2);
        assert_eq!(version_written(&files, 1), adapter);
        let second = version_written(&files, 2);
        laptop.says(&format!("fetched {second}"));
        steps.go(2);
        let made = |version| if version == 1 { 0 } else { version };
        let rolled = holds_as(&files, &start, (10, 2), made);
        assert!(rolled.last().unwrap().2 >= 2, "{rolled:?}");
        let fetched = format!("fetched {adapter}");
        let said = laptop.all_said();
        let times = said.iter().filter(|line| line.contains(&fetched)).count();
        assert_eq!(times, 1, "dropped, and fetched again: {said:#?}");
        assert!(keeps(&files, "laptop", &adapter), "dropped");
    }

    /// One copy, whose results are all on their way until it has run as many rollouts as there are
    /// items: each is of an item of its own, and none is run again after.
    pub fn a_rollout_whose_result_is_on_its_way_is_not_run_again() {
        let files = Files::new("loops", "on-its-way");
        let pool = pool(&[
            ("workstation", &[(544, "learn")]),
            ("laptop", &[(96, "roll")]),
        ]);
        let at = free_address();
        let way = HeldUp::to(&at);
        let start = start_of(&files, &pool, "workstation", &at);
        let _workstation = started(&start, "workstation", &[]);
        let laptop = start_of(&files, &pool, "laptop", &way.at);
        let _laptop = started(&laptop, "laptop", &[]);
        let (n, k) = (12, 2);
        files.keep("laptop", &version_bytes(0, 0.0));
        (0..n).for_each(|i| files.keep("laptop", &bytes_of(&[i as f32])));
        submit(&files, &start, n, k);
        files.ran("loop", "rollout", n as usize);
        way.lets_go();
        holds(&files, &start, n, k);
        let runs = files.runs("loop", "rollout");
        assert_eq!(runs, (0..n).map(|item| (item, 1)).collect());
    }

    /// The coordinator killed while its learner is inside its second step, and started again, the
    /// copy's member running on: the loop ends as failed at its learner, whose state is lost, and
    /// is not run on from its first step.
    pub fn a_loop_ends_as_failed_when_its_coordinator_begins_again() {
        let files = Files::new("loops", "again");
        let pool = pool(&[
            ("workstation", &[(544, "learn")]),
            ("laptop", &[(96, "roll")]),
        ]);
        let at = free_address();
        let start = start_of(&files, &pool, "workstation", &at);
        let steps = Steps::new(&files, &[1]);
        let mut workstation = started(&start, "workstation", &steps.env());
        let laptop = start_of(&files, &pool, "laptop", &at);
        let _laptop = started(&laptop, "laptop", &[]);
        submit(&files, &start, 6, 2);
        steps.held(1);
        workstation.kill();
        steps.go(1);
        // Read once it serves its door again: a line the kill cut short is mended by then.
        let _again = started(&start, "workstation", &steps.env());
        let limit = Instant::now() + HUNG;
        let failed = loop {
            let ledger = files.ledger();
            let learned = (ledger.iter())
                .filter(|e| e.pointer("/change/step/part") == Some(&"learn".into()))
                .count();
            assert!(learned <= 1, "run on from its first step: {ledger:#?}");
            if let Some(failed) = ledger.iter().find_map(|e| e.pointer("/change/failed")) {
                break failed.clone();
            }
            assert!(Instant::now() < limit, "never ended: {ledger:#?}");
            thread::sleep(Duration::from_millis(20));
        };
        assert_eq!(failed["job"], "loop");
        assert_eq!(failed["failure"]["part"], "learn", "{failed:#}");
    }
}
