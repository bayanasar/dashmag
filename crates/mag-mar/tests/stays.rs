//! A runner that stays where it is through an arrangement of its job (mag.md 8.8, rule 3): that of
//! a copy which shares the job's items, and a learner's. It is not begun again: the item it runs
//! ends, and what it says from then on, its steps, its results, its pulls and its failure, it says
//! under the arrangement now. And a copy that runs on while its member fetches the next version of
//! its weight (question 21): neither its items nor a learner's batches wait for a version's bytes.
//!
//! In most, the laptop's member runs alone, its coordinator the test's stand-in, so that each word
//! comes to it at the moment a case is about: while a runner of it is in a step, which its unit
//! holds for as long as a file is there. In the rest the pool is whole, and the copy that stays, or
//! is taken off, is the coordinator's own. Each member is this test's binary as a program of one's
//! own, carrying `pick` and `learn`. The test runs without libtest's harness, so that its binary is
//! also that program (`programs::main`).

#[cfg(unix)]
mod programs;

fn main() -> std::process::ExitCode {
    #[cfg(unix)]
    let tests: &[(&str, fn())] = &[
        (
            "a_copy_that_stays_ends_its_item_and_speaks_under_the_arrangement_now",
            test::a_copy_that_stays_ends_its_item_and_speaks_under_the_arrangement_now,
        ),
        (
            "a_copy_names_an_item_until_its_result_is_said_taken",
            test::a_copy_names_an_item_until_its_result_is_said_taken,
        ),
        (
            "an_item_given_before_an_arrangement_is_fetched_and_run_after_it",
            test::an_item_given_before_an_arrangement_is_fetched_and_run_after_it,
        ),
        (
            "a_copy_that_stays_and_fails_says_so_under_the_arrangement_now",
            test::a_copy_that_stays_and_fails_says_so_under_the_arrangement_now,
        ),
        (
            "a_copy_taken_off_its_device_and_put_back_begins_again",
            test::a_copy_taken_off_its_device_and_put_back_begins_again,
        ),
        (
            "a_learner_that_fails_after_an_arrangement_says_so_under_it",
            test::a_learner_that_fails_after_an_arrangement_says_so_under_it,
        ),
        (
            "a_learner_s_step_an_arrangement_comes_in_is_said_under_it",
            test::a_learner_s_step_an_arrangement_comes_in_is_said_under_it,
        ),
        (
            "a_learner_that_failed_before_an_arrangement_says_so_again_under_it",
            test::a_learner_that_failed_before_an_arrangement_says_so_again_under_it,
        ),
        (
            "a_copy_runs_on_while_a_version_is_fetched_and_takes_it_once_it_is_whole",
            test::a_copy_runs_on_while_a_version_is_fetched_and_takes_it_once_it_is_whole,
        ),
        (
            "one_version_is_fetched_at_a_time_and_none_superseded",
            test::one_version_is_fetched_at_a_time_and_none_superseded,
        ),
        (
            "a_learner_s_batch_and_a_copy_s_item_wait_for_neither_s_bytes_nor_a_version_s",
            test::a_learner_s_batch_and_a_copy_s_item_wait_for_neither_s_bytes_nor_a_version_s,
        ),
        (
            "a_copy_whose_version_is_too_old_waits_for_a_later_one",
            test::a_copy_whose_version_is_too_old_waits_for_a_later_one,
        ),
        (
            "a_part_whose_member_cannot_keep_a_blob_it_reads_fails_and_says_why",
            test::a_part_whose_member_cannot_keep_a_blob_it_reads_fails_and_says_why,
        ),
        (
            "a_member_leaving_runs_no_item_of_the_coordinator_s_own_copy_again",
            test::a_member_leaving_runs_no_item_of_the_coordinator_s_own_copy_again,
        ),
        (
            "the_door_is_answered_while_a_copy_taken_off_ends_its_step",
            test::the_door_is_answered_while_a_copy_taken_off_ends_its_step,
        ),
    ];
    // On a member of two devices. One built for a backend runs on one, and refuses to start with
    // more listed.
    #[cfg(unix)]
    let on_two: &[(&str, fn())] = &[
        (
            "a_learner_runs_on_when_the_device_of_a_copy_beside_it_is_given_back",
            test::a_learner_runs_on_when_the_device_of_a_copy_beside_it_is_given_back,
        ),
        (
            "a_version_a_copy_is_reading_is_not_dropped_for_the_copy_beside_it",
            test::a_version_a_copy_is_reading_is_not_dropped_for_the_copy_beside_it,
        ),
    ];
    #[cfg(unix)]
    return if cfg!(any(
        feature = "flex",
        feature = "cuda",
        feature = "rocm",
        feature = "mlx"
    )) {
        programs::main(test::units, tests)
    } else {
        programs::main(test::units, &[tests, on_two].concat())
    };
    #[cfg(not(unix))]
    std::process::ExitCode::SUCCESS
}

#[cfg(unix)]
mod test {
    use std::collections::{BTreeMap, BTreeSet};
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Mutex, mpsc};
    use std::thread;
    use std::time::{Duration, Instant};

    use mag_by::{
        Announced, Arrangement, Control, Description, DeviceId, Dtype, Fetch, Graph, Holding,
        InputItems, PROBE, Place, Taken, Tensor, Trust, WorkTold,
    };
    use mag_mar::unit::{self, HostTensor, Registry, Unit, UnitError, Value, Weight};
    use mag_mar::{Channel, ChannelEnd, Link, Receiver, Sender, TlsLink, TlsReceiver, TlsSender};

    use super::programs::{Files, Program, door, free_address, path, pool, submit};

    /// How long the test waits for a word: more than any machine takes to say one.
    const PATIENCE: Duration = Duration::from_secs(120);

    /// `pick`, version 1: its one number squared; refused where it is below zero. It may hold a
    /// weight, of which it takes the next version as it comes.
    struct Pick;

    impl Pick {
        fn make(_: &[Weight<'_>]) -> Result<Box<dyn Unit>, UnitError> {
            Ok(Box::new(Pick))
        }
    }

    /// The bytes of the version `version` of `pick`'s weight.
    fn version_bytes(version: u64) -> Vec<u8> {
        [version as f32, 0.5]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect()
    }

    /// The file a member's environment names: while it is there, each step of the member's units
    /// is held in its middle, and says so by the file [`within`] names; or, if it holds a version's
    /// number, no step, but each unit that takes that version, before it reads it.
    const HOLD: &str = "MAG_MAR_TEST_HOLD";

    /// The file that is there once a step is held by `hold`.
    fn within(hold: &Path) -> PathBuf {
        hold.with_extension("within")
    }

    /// Holds a unit's step, or its taking the version `version`, as [`HOLD`] says.
    fn held(version: Option<f32>) {
        let hold = PathBuf::from(std::env::var_os(HOLD).expect("the file that holds its steps"));
        let what = version.map(|v| v.to_string()).unwrap_or_default();
        if std::fs::read_to_string(&hold).is_ok_and(|held| held == what) {
            std::fs::write(within(&hold), b"").unwrap();
            while hold.exists() {
                thread::sleep(Duration::from_millis(10));
            }
        }
    }

    /// Waits until a step is held by `hold`.
    fn wait_within(hold: &Path) {
        let limit = Instant::now() + PATIENCE;
        while !within(hold).exists() {
            assert!(Instant::now() < limit, "no step was begun");
            thread::sleep(Duration::from_millis(10));
        }
    }

    /// The first number of `value`, or why `unit` refuses it: it is below zero.
    fn first(unit: &'static str, value: &HostTensor) -> Result<f32, UnitError> {
        let x = f32::from_le_bytes(value.bytes[..4].try_into().unwrap());
        match x < 0.0 {
            true => Err(UnitError::Input {
                unit,
                index: 0,
                why: format!("{x} is below zero"),
            }),
            false => Ok(x),
        }
    }

    impl Unit for Pick {
        fn step(&mut self, inputs: &[Value]) -> Result<Vec<Value>, UnitError> {
            let (x, _) = unit::one_f32("pick", inputs)?;
            held(None);
            let y = first("pick", x)?;
            Ok(vec![Value::Host(HostTensor {
                bytes: (y * y).to_le_bytes().to_vec(),
                ..x.clone()
            })])
        }

        fn weight(&mut self, _: usize, weight: Weight<'_>) -> Result<bool, UnitError> {
            let bytes = std::fs::read(weight.path).unwrap();
            held(Some(f32::from_le_bytes(bytes[..4].try_into().unwrap())));
            assert_eq!(std::fs::read(weight.path).unwrap(), bytes);
            Ok(true)
        }
    }

    /// `learn`, version 1: the next version of `pick`'s weight, and its batch as it came, each
    /// item's result its row; refused where the batch's first number is below zero.
    struct Learn {
        steps: u64,
    }

    impl Learn {
        fn make(weights: &[Weight<'_>]) -> Result<Box<dyn Unit>, UnitError> {
            unit::no_weights("learn", weights)?;
            Ok(Box::new(Learn { steps: 0 }))
        }
    }

    impl Unit for Learn {
        fn step(&mut self, inputs: &[Value]) -> Result<Vec<Value>, UnitError> {
            let [Value::Host(batch)] = inputs else {
                panic!("the learner takes its batch");
            };
            held(None);
            first("learn", batch)?;
            self.steps += 1;
            let bytes = version_bytes(self.steps);
            let version = HostTensor {
                dtype: Dtype::Bytes,
                shape: vec![bytes.len() as u64],
                bytes,
            };
            Ok(vec![Value::Host(version), Value::Host(batch.clone())])
        }

        fn state(&self) -> Result<Vec<(String, HostTensor)>, UnitError> {
            Ok(vec![])
        }
    }

    /// The units of the program this binary is: `mag-mar`'s own, `pick` and `learn`.
    pub fn units() -> Registry {
        let mut units = Registry::builtin();
        units.register("pick", 1, Pick::make);
        units.register("learn", 1, Learn::make);
        units
    }

    fn device(member: &str) -> DeviceId {
        DeviceId {
            member: member.into(),
            index: 0,
        }
    }

    /// The laptop's other device, which only [`Stand::on_two`] lists.
    fn second() -> DeviceId {
        DeviceId {
            index: 1,
            ..device("laptop")
        }
    }

    fn copies(members: &[&str]) -> Place {
        Place::Copies(members.iter().map(|m| device(m)).collect())
    }

    /// The graph file of the job `job`: `pick`, replicable, on the input `numbers` of one f32 an
    /// item, its output the result; or, with `learner`, taken two at a time and two versions old
    /// at most by `learn`, which gives the versions of `pick`'s weight and whose output is the
    /// result.
    fn graph_file(job: &str, learner: bool) -> String {
        let part = |name: &str, mark: &str, weights: serde_json::Value| {
            serde_json::json!({
                "name": name,
                "unit": { "name": name, "version": 1 },
                "mark": mark,
                "step": "item",
                "memory_bytes": 1 << 20,
                "weights": weights,
                "tolerance": "f32"
            })
        };
        let none = serde_json::json!([]);
        let weight = version_bytes(0);
        let weight = serde_json::json!([{
            "hash": mag_mar::store::hash_of(&weight), "bytes": weight.len(), "keep": "site"
        }]);
        let (parts, edges) = match learner {
            false => (
                vec![part("pick", "replicable", none)],
                vec![serde_json::json!({ "from": "pick", "dtype": "f32", "bytes": 4 })],
            ),
            true => (
                vec![
                    part("pick", "replicable", weight),
                    part("learn", "atomic", none),
                ],
                vec![
                    serde_json::json!({
                        "from": "pick", "to": "learn", "dtype": "f32", "bytes": 4, "take": 2,
                        "stale": 2
                    }),
                    serde_json::json!({ "from": "learn", "dtype": "bytes", "bytes": 0 }),
                    serde_json::json!({
                        "from": "learn", "dtype": "bytes", "bytes": 0,
                        "version_of": { "part": "pick", "blob": 0 }
                    }),
                    serde_json::json!({ "from": "learn", "dtype": "f32", "bytes": 4 }),
                ],
            ),
        };
        let input =
            serde_json::json!({ "from": "numbers", "to": "pick", "dtype": "f32", "bytes": 4 });
        let edges = [vec![input], edges].concat();
        serde_json::json!({
            "format": "mag-graph",
            "version": 4,
            "job": { "name": job, "priority": 1 },
            "inputs": [{ "name": "numbers", "bytes": 4, "keep": "site" }],
            "parts": parts,
            "chains": [],
            "edges": edges
        })
        .to_string()
    }

    fn graph(learner: bool) -> Graph {
        Graph::from_json(&graph_file("picked", learner)).unwrap()
    }

    /// What the stand-in holds.
    #[derive(Default)]
    struct Blobs {
        /// By hash: each item's number, and what a test adds.
        bytes: BTreeMap<String, Vec<u8>>,
        /// Those asked for that it gives only once they are taken out of here.
        kept_back: BTreeSet<String>,
        /// The hash of each it was asked for, in the order asked.
        asked: Vec<String>,
    }

    /// How the tensors a member sends are said taken: each as it comes, or as the test says.
    #[derive(Default)]
    struct Counts {
        by_test: bool,
        /// Where the test says it: the last channel tensors came on.
        on: Option<TlsSender>,
    }

    /// The laptop's member running, and the test its coordinator.
    struct Stand {
        laptop: Program,
        /// What the member says, but `Alive` and what its fetches took, in order.
        words: mpsc::Receiver<Control>,
        /// Said on by a thread of its own too: that its coordinator is there, however long a test
        /// has nothing else to say.
        control: Arc<Mutex<TlsSender>>,
        /// The tensors it sent, each said taken as `counts` says.
        tensors: mpsc::Receiver<(Tensor, Vec<u8>)>,
        counts: Arc<Mutex<Counts>>,
        graph: Graph,
        blobs: Arc<Mutex<Blobs>>,
        items: Vec<String>,
        /// The coordinator's address.
        at: String,
        /// The file that holds each step while it is there.
        hold: PathBuf,
        files: Files,
    }

    impl Stand {
        /// Runs the job of `graph` on the items `items`, one number each, for the test `test`.
        fn new(test: &str, graph: Graph, items: &[f32]) -> Stand {
            Stand::of(pool(1 << 30), test, graph, items)
        }

        /// [`Stand::new`], the laptop with a second device.
        fn on_two(test: &str, graph: Graph, items: &[f32]) -> Stand {
            let mut pool = pool(1 << 30);
            let mut offer = pool.offers.last().unwrap().clone();
            assert_eq!(offer.device, device("laptop"));
            offer.device = second();
            pool.offers.push(offer);
            Stand::of(pool, test, graph, items)
        }

        /// [`Stand::new`] in the pool `pool`.
        fn of(pool: Description, test: &str, graph: Graph, items: &[f32]) -> Stand {
            let files = Files::new("stays", test);
            let link = TlsLink::bind(files.credentials("workstation"), "127.0.0.1:0").unwrap();
            let link = Arc::new(link.with_silence(Some(PATIENCE)));
            let at = link.local_addr().unwrap().to_string();
            let start = files.start(&pool, "laptop", "127.0.0.1:0", Some(&at));
            let hold = files.dir.join("hold");
            let env = [(HOLD, hold.to_str().unwrap())];
            let mut laptop = Program::start(&start, true, &env);
            // A member that refuses its start file ends before it says this, and dials no one: the
            // test fails with what it said.
            laptop.says("keeps blobs in");
            let (came, dialled) = mpsc::channel();
            let taking = link.clone();
            thread::spawn(move || {
                for _ in 0..2 {
                    let _ = came.send(taking.accept(&["laptop"]));
                }
            });
            let mut next = || match dialled.recv_timeout(PATIENCE) {
                Ok(channel) => channel.unwrap(),
                Err(_) => panic!("the laptop did not dial: {:#?}", laptop.all_said()),
            };
            let (mut control, probe) = (next(), next());
            assert_eq!(probe.job(), PROBE);
            probe.close().unwrap();
            assert!(matches!(
                control.recv_word::<Control>().unwrap(),
                Control::Join { .. }
            ));
            control
                .send_word(&Control::Joined {
                    give_back_seconds: 10.0,
                })
                .unwrap();
            laptop.says("joined the pool");
            let (control, mut hearing) = control.split();
            let control = Arc::new(Mutex::new(control));
            let alive = control.clone();
            thread::spawn(move || {
                while alive.lock().unwrap().send_word(&Control::Alive).is_ok() {
                    thread::sleep(Duration::from_millis(500));
                }
            });
            let (said, words) = mpsc::channel();
            thread::spawn(move || {
                while let Ok(word) = hearing.recv_word::<Control>() {
                    if matches!(
                        word,
                        Control::Pull { .. } | Control::Stepped { .. } | Control::Failed { .. }
                    ) && said.send(word).is_err()
                    {
                        return;
                    }
                }
            });
            let mut blobs = Blobs::default();
            let items: Vec<String> = (items.iter())
                .map(|x| {
                    let bytes = x.to_le_bytes().to_vec();
                    let hash = mag_mar::store::hash_of(&bytes);
                    blobs.bytes.insert(hash.clone(), bytes);
                    hash
                })
                .collect();
            let blobs = Arc::new(Mutex::new(blobs));
            let (sent, tensors) = mpsc::channel();
            let counts: Arc<Mutex<Counts>> = Arc::default();
            let (serving, counting) = (blobs.clone(), counts.clone());
            thread::spawn(move || {
                while let Ok(channel) = link.accept(&["laptop"]) {
                    let (blobs, sent, counts) = (serving.clone(), sent.clone(), counting.clone());
                    thread::spawn(move || serve(channel.split(), &blobs, &sent, &counts));
                }
            });
            Stand {
                laptop,
                words,
                control,
                tensors,
                counts,
                graph,
                blobs,
                items,
                at,
                hold,
                files,
            }
        }

        /// Tells it the job placed at `places` under `arrangement`, the items of `pending` with no
        /// result, naming it a reader of the blobs of the items before `named`, and of `more`.
        fn placed(
            &mut self,
            arrangement: u64,
            places: &[Place],
            pending: [u64; 2],
            (named, more): (usize, &[String]),
        ) {
            let blobs = (self.items[..named].iter().chain(more))
                .map(|hash| Holding {
                    job: "picked".into(),
                    hash: hash.clone(),
                    bytes: self.blobs.lock().unwrap().bytes[hash].len() as u64,
                    keep: Trust::Site,
                    holder: "workstation".into(),
                    reader: "laptop".into(),
                })
                .collect();
            let word = Control::Placed {
                jobs: vec![Arrangement {
                    job: "picked".into(),
                    places: places.to_vec(),
                    counts: Vec::new(),
                }],
                peers: vec![Announced {
                    member: "workstation".into(),
                    address: Some(self.at.clone()),
                    serial: "01".into(),
                    trust: Trust::Owner,
                }],
                blobs,
                items_held: vec![],
                work: vec![WorkTold {
                    submission: 1,
                    arrangement,
                    graph: self.graph.clone(),
                    items: Some(vec![InputItems {
                        input: "numbers".into(),
                        dtype: Dtype::F32,
                        shape: vec![1],
                        items: self.items.clone(),
                    }]),
                    pending: vec![pending],
                    service: false,
                    interactive: vec![],
                }],
            };
            self.control.lock().unwrap().send_word(&word).unwrap();
        }

        /// Gives its runner of `part` the items `items` under `arrangement`: a copy, or, with the
        /// hash of a batch, the learner.
        fn gives(&mut self, part: &str, arrangement: u64, items: [u64; 2], batch: Option<String>) {
            self.gives_on(device("laptop"), part, arrangement, items, batch);
        }

        /// [`Stand::gives`], to a runner on its device `device`.
        fn gives_on(
            &mut self,
            device: DeviceId,
            part: &str,
            arrangement: u64,
            items: [u64; 2],
            batch: Option<String>,
        ) {
            let word = Control::Given {
                job: "picked".into(),
                submission: 1,
                arrangement,
                part: part.into(),
                device,
                copy: 0,
                items: vec![items],
                batch,
            };
            self.control.lock().unwrap().send_word(&word).unwrap();
        }

        /// Keeps the blob `bytes` for its member to ask for; its hash.
        fn holds(&self, bytes: Vec<u8>) -> String {
            let hash = mag_mar::store::hash_of(&bytes);
            let mut blobs = self.blobs.lock().unwrap();
            blobs.bytes.insert(hash.clone(), bytes);
            hash
        }

        /// A batch of two results the stand-in gives as a blob, each made under version 0, as the
        /// blob says after them: its hash.
        fn batch(&self, numbers: [f32; 2]) -> String {
            let mut bytes = numbers.map(f32::to_le_bytes).concat();
            bytes.extend([0u64; 2].map(u64::to_le_bytes).concat());
            self.holds(bytes)
        }

        /// Tells its copies of `pick` that the version `version` of their weight is the blob
        /// `hash`.
        fn version(&mut self, version: u64, hash: &str) {
            let word = Control::Weights {
                job: "picked".into(),
                part: "pick".into(),
                blob: 0,
                version,
                hash: hash.into(),
            };
            self.control.lock().unwrap().send_word(&word).unwrap();
        }

        /// Gives the blob `hash`, asked for from now on, only once it is let go.
        fn keeps_back(&self, hash: &str) {
            (self.blobs.lock().unwrap().kept_back).insert(hash.into());
        }

        /// Leaves the laptop no way to write the blob `hash` to its store, whoever it runs as: a
        /// directory is where the blob's file would be.
        fn cannot_keep(&self, hash: &str) {
            let store = self.files.dir.join("state-laptop").join("blobs");
            std::fs::create_dir(store.join(hash.strip_prefix("sha256:").unwrap())).unwrap();
        }

        fn lets_go(&self, hash: &str) {
            assert!(self.blobs.lock().unwrap().kept_back.remove(hash));
        }

        /// Waits until it was asked for the blob `hash`.
        fn asked_for(&mut self, hash: &str) {
            let limit = Instant::now() + PATIENCE;
            while !self.asked().iter().any(|h| h == hash) {
                let said = Instant::now() < limit;
                assert!(said, "{hash} not asked for: {:#?}", self.laptop.all_said());
                thread::sleep(Duration::from_millis(5));
            }
        }

        /// The blobs it was asked for, in the order asked.
        fn asked(&self) -> Vec<String> {
            self.blobs.lock().unwrap().asked.clone()
        }

        /// Its next word.
        fn next(&mut self) -> Control {
            match self.words.recv_timeout(PATIENCE) {
                Ok(word) => word,
                Err(e) => panic!("no word ({e}): {:#?}", self.laptop.all_said()),
            }
        }

        /// Its next word, which is a pull: the arrangement it is said under, and what it holds.
        fn pulls(&mut self) -> (u64, Vec<u64>) {
            match self.next() {
                Control::Pull {
                    arrangement, holds, ..
                } => {
                    let holds = holds.iter().flat_map(|&[a, b]| a..b).collect();
                    (arrangement, holds)
                }
                word => panic!("not a pull: {word:?}"),
            }
        }

        /// Its next word, which is a step: its item, the arrangement it is said under, and whether
        /// it is settled.
        fn steps(&mut self) -> (u64, u64, bool) {
            match self.next() {
                Control::Stepped {
                    item,
                    arrangement,
                    settled,
                    ..
                } => (item, arrangement, settled),
                word => panic!("not a step: {word:?}"),
            }
        }

        /// Its next word, which is a step: its item, and the version of its weight it ran under.
        fn runs_under(&mut self) -> (u64, u64) {
            match self.next() {
                Control::Stepped { item, version, .. } => (item, version),
                word => panic!("not a step: {word:?}"),
            }
        }

        /// Its next word, which is a failure: the arrangement it is said under, the places, the
        /// item and why.
        fn fails(&mut self) -> (Option<u64>, Vec<Place>, Option<u64>, String) {
            match self.next() {
                Control::Failed {
                    arrangement,
                    places,
                    item,
                    reason,
                    ..
                } => (arrangement, places, item, reason),
                word => panic!("not a failure: {word:?}"),
            }
        }

        /// The next tensor it sent: its item, the arrangement it says, and its first number.
        fn sends(&mut self) -> (u64, u64, f32) {
            match self.tensors.recv_timeout(PATIENCE) {
                Ok((tensor, bytes)) => {
                    let x = f32::from_le_bytes(bytes[..4].try_into().unwrap());
                    (tensor.step, tensor.arrangement, x)
                }
                Err(e) => panic!("no tensor ({e}): {:#?}", self.laptop.all_said()),
            }
        }

        /// Says no tensor taken from now on, but as the test does ([`Stand::says_taken`]).
        fn counts_none(&self) {
            self.counts.lock().unwrap().by_test = true;
        }

        /// Says the first `tensors` of the last channel tensors came on taken, and closes it.
        fn says_taken(&self, tensors: u64) {
            let mut on = self.counts.lock().unwrap().on.take().unwrap();
            on.send_word(&Taken { tensors }).unwrap();
            on.close().unwrap();
        }

        /// What a step of its learner sent, in order of item and of number: the version it made,
        /// at the step, and its items' results.
        fn sends_batch(&mut self) -> [(u64, u64, f32); 3] {
            let mut sent = [self.sends(), self.sends(), self.sends()];
            sent.sort_by(|a, b| a.partial_cmp(b).unwrap());
            sent
        }

        /// Holds its units' steps from the next on.
        fn hold(&self) {
            std::fs::write(&self.hold, b"").unwrap();
        }

        /// Holds each unit of its that takes the version `version` from now on.
        fn hold_version(&self, version: u64) {
            let whole = self.hold.with_extension("new");
            std::fs::write(&whole, version.to_string()).unwrap();
            std::fs::rename(&whole, &self.hold).unwrap();
        }

        /// Waits until a step is held.
        fn in_step(&self) {
            wait_within(&self.hold);
        }

        fn release(&self) {
            std::fs::remove_file(&self.hold).unwrap();
        }
    }

    /// Serves what the member opened `channel` for: each blob it asks for, given, or each tensor
    /// it sends, reported, and said taken as `counts` says.
    fn serve(
        (back, mut channel): (TlsSender, TlsReceiver),
        blobs: &Mutex<Blobs>,
        sent: &mpsc::Sender<(Tensor, Vec<u8>)>,
        counts: &Mutex<Counts>,
    ) {
        let (mut back, mut taken) = (Some(back), 0);
        while let Ok(incoming) = channel.recv() {
            if let Ok(Fetch::Ask { hash }) = serde_json::from_slice(&incoming.header) {
                blobs.lock().unwrap().asked.push(hash.clone());
                while blobs.lock().unwrap().kept_back.contains(&hash) {
                    thread::sleep(Duration::from_millis(5));
                }
                let body = blobs.lock().unwrap().bytes[&hash].clone();
                let word = Fetch::Blob {
                    hash,
                    bytes: body.len() as u64,
                };
                let back = back.as_mut().unwrap();
                if back
                    .send(&serde_json::to_vec(&word).unwrap(), &body)
                    .is_err()
                {
                    return;
                }
                continue;
            }
            // Either end says it lives on a channel with nothing else to say.
            let Ok(tensor) = serde_json::from_slice::<Tensor>(&incoming.header) else {
                continue;
            };
            let mut bytes = vec![0; incoming.body as usize];
            if channel.read_body(&mut bytes).is_err() {
                return;
            }
            taken += 1;
            {
                let mut counts = counts.lock().unwrap();
                if counts.by_test {
                    counts.on = back.take().or(counts.on.take());
                }
            }
            let _ = sent.send((tensor, bytes));
            let said = (back.as_mut()).map(|back| back.send_word(&Taken { tensors: taken }));
            if said.is_some_and(|said| said.is_err()) {
                return;
            }
        }
    }

    /// The phone's copy is taken away while the laptop's is in a step. The laptop's runs on: the
    /// step ends, once, said under the arrangement now and settled no more, its result is sent
    /// under the same number, and the pull that waited in the queue before is made again, naming
    /// what the first one named, whose results are on their way. Then it runs on what it is given
    /// under this arrangement, and names what it ran under the one before still.
    pub fn a_copy_that_stays_ends_its_item_and_speaks_under_the_arrangement_now() {
        let mut stand = Stand::new("ends", graph(false), &[1.0, 2.0, 3.0]);
        stand.counts_none();
        stand.placed(1, &[copies(&["laptop", "phone"])], [0, 3], (3, &[]));
        assert_eq!(stand.pulls(), (1, vec![]));
        // The first item: its runner's first, which is not settled.
        stand.gives("pick", 1, [0, 1], None);
        assert_eq!(stand.pulls(), (1, vec![0]));
        assert_eq!(stand.steps(), (0, 1, false));
        assert_eq!(stand.sends(), (0, 1, 1.0));
        // The second held in its step, the next pull said as it began.
        stand.hold();
        stand.gives("pick", 1, [1, 2], None);
        assert_eq!(stand.pulls(), (1, vec![0, 1]));
        stand.in_step();
        stand.placed(2, &[copies(&["laptop"])], [0, 3], (3, &[]));
        stand.laptop.says("runs on under its arrangement 2");
        stand.release();
        assert_eq!(stand.steps(), (1, 2, false));
        assert_eq!(stand.sends(), (1, 2, 4.0));
        assert_eq!(stand.pulls(), (2, vec![0, 1]));
        stand.gives("pick", 2, [2, 3], None);
        assert_eq!(stand.pulls(), (2, vec![0, 1, 2]));
        assert_eq!(stand.steps(), (2, 2, true));
        assert_eq!(stand.sends(), (2, 2, 9.0));
        let said = stand.laptop.all_said().join("\n");
        assert_eq!(said.matches("pulling its items").count(), 1, "{said}");
    }

    /// An item is named in every pull until its result is said taken, however many are answered
    /// meanwhile: the coordinator frees one that is not, and gives it again while its result is on
    /// the way. So in a job with no loop, and in one, whose copy pulls once it has run what it
    /// holds; and over the loss of a channel on which the first result was said taken and the
    /// others were not: those are sent again, and named, and the first no more.
    pub fn a_copy_names_an_item_until_its_result_is_said_taken() {
        for of_loop in [false, true] {
            let test = format!("named-{of_loop}");
            let mut stand = Stand::new(&test, graph(of_loop), &[1.0, 2.0, 3.0, 4.0]);
            stand.counts_none();
            let weight = of_loop.then(|| stand.holds(version_bytes(0)));
            let on = match of_loop {
                true => vec![copies(&["laptop"]), Place::On(device("phone"))],
                false => vec![copies(&["laptop"])],
            };
            stand.placed(1, &on, [0, 4], (4, weight.as_slice()));
            assert_eq!(stand.pulls(), (1, vec![]));
            // A loop's copy pulls after its step; another as it begins it.
            let runs = |stand: &mut Stand, item: u64, named: &[u64]| {
                stand.gives("pick", 1, [item, item + 1], None);
                if of_loop {
                    assert_eq!(stand.steps().0, item);
                }
                assert_eq!(stand.pulls(), (1, named.to_vec()), "{of_loop}");
                if !of_loop {
                    assert_eq!(stand.steps().0, item);
                }
            };
            for item in 0..3 {
                runs(&mut stand, item, &Vec::from_iter(0..=item));
                assert_eq!(stand.sends().0, item);
            }
            stand.says_taken(1);
            (stand.laptop).says("holds 2 tensors of `picked` for `workstation`: its channel ended");
            runs(&mut stand, 3, &[1, 2, 3]);
            assert_eq!([(); 3].map(|()| stand.sends().0), [1, 2, 3]);
        }
    }

    /// An item given under one arrangement, its blob not yet fetched when the next comes, is
    /// fetched all the same: the copy that holds it runs on, and waits for it.
    pub fn an_item_given_before_an_arrangement_is_fetched_and_run_after_it() {
        let mut stand = Stand::new("fetched", graph(false), &[1.0, 2.0]);
        stand.counts_none();
        // Item 1's blob is told of only with the second arrangement.
        stand.placed(1, &[copies(&["laptop", "phone"])], [0, 2], (1, &[]));
        assert_eq!(stand.pulls(), (1, vec![]));
        stand.gives("pick", 1, [0, 2], None);
        assert_eq!(stand.pulls(), (1, vec![0, 1]));
        assert_eq!(stand.steps(), (0, 1, false));
        assert_eq!(stand.sends(), (0, 1, 1.0));
        stand.placed(2, &[copies(&["laptop"])], [0, 2], (2, &[]));
        // Its step begins after the word, and so is settled as any but the first.
        assert_eq!(stand.steps(), (1, 2, true));
        assert_eq!(stand.sends(), (1, 2, 4.0));
        assert_eq!(stand.pulls(), (2, vec![0, 1]));
    }

    /// A copy whose unit refuses the item it runs, the arrangement changed meanwhile, says it
    /// under the arrangement now, by which its coordinator judges a failure: and at no item where
    /// that one's result came from the other copy before, as no failure is taken at an item that
    /// is not pending.
    pub fn a_copy_that_stays_and_fails_says_so_under_the_arrangement_now() {
        for (pending, item) in [([0, 2], Some(0)), ([1, 2], None)] {
            let test = format!("fails-{}", pending[0]);
            let mut stand = Stand::new(&test, graph(false), &[-1.0, 2.0]);
            stand.placed(1, &[copies(&["laptop", "phone"])], [0, 2], (2, &[]));
            assert_eq!(stand.pulls(), (1, vec![]));
            stand.hold();
            stand.gives("pick", 1, [0, 1], None);
            assert_eq!(stand.pulls(), (1, vec![0]));
            stand.in_step();
            let now = [copies(&["laptop"])];
            stand.placed(2, &now, pending, (2, &[]));
            stand.laptop.says("runs on under its arrangement 2");
            stand.release();
            let (arrangement, places, at, reason) = stand.fails();
            assert_eq!((arrangement, at), (Some(2), item), "{reason}");
            assert_eq!(places, now);
            assert!(reason.contains("-1 is below zero"), "{reason}");
            assert_eq!(item.is_none(), reason.contains("item 0"), "{reason}");
            // It is over: under the next arrangement the copy begins again.
            stand.placed(3, &[copies(&["laptop", "server"])], pending, (2, &[]));
            assert_eq!(stand.pulls(), (3, vec![]));
        }
    }

    /// A copy taken off its device and put back there while it is in a step is not one that stayed:
    /// its runner begins again, holding nothing, once the step it was in has ended.
    pub fn a_copy_taken_off_its_device_and_put_back_begins_again() {
        let mut stand = Stand::new("back", graph(false), &[1.0, 2.0]);
        stand.placed(1, &[copies(&["laptop", "phone"])], [0, 2], (2, &[]));
        assert_eq!(stand.pulls(), (1, vec![]));
        stand.hold();
        stand.gives("pick", 1, [0, 1], None);
        assert_eq!(stand.pulls(), (1, vec![0]));
        stand.in_step();
        stand.placed(2, &[copies(&["phone"])], [0, 2], (2, &[]));
        stand.placed(3, &[copies(&["laptop", "phone"])], [0, 2], (2, &[]));
        stand.release();
        assert_eq!(stand.steps(), (0, 1, false));
        assert_eq!(stand.pulls(), (3, vec![]));
        // Its unit is made again: its first item is not settled.
        stand.gives("pick", 3, [1, 2], None);
        assert_eq!(stand.pulls(), (3, vec![1]));
        assert_eq!(stand.steps(), (1, 3, false));
    }

    /// A learner in its step as an arrangement of its job's copies comes: the step, its results and
    /// its next pull are said under the arrangement now. Said under the one before, its coordinator
    /// would measure the step nowhere.
    pub fn a_learner_s_step_an_arrangement_comes_in_is_said_under_it() {
        let mut stand = Stand::new("learner-step", graph(true), &[0.0, 1.0, 2.0, 3.0]);
        let batch = stand.batch([0.0, 1.0]);
        let blobs = [batch.clone()];
        let on = |members: &[&str]| [copies(members), Place::On(device("laptop"))];
        stand.placed(1, &on(&["phone", "server"]), [0, 4], (0, &blobs));
        assert_eq!(stand.pulls(), (1, vec![]));
        stand.hold();
        stand.gives("learn", 1, [0, 2], Some(batch));
        stand.in_step();
        stand.placed(2, &on(&["phone"]), [0, 4], (0, &blobs));
        stand.laptop.says("runs on under its arrangement 2");
        stand.release();
        assert_eq!(stand.steps(), (0, 2, false));
        assert_eq!(stand.sends_batch(), [(0, 2, 0.0), (0, 2, 1.0), (1, 2, 1.0)]);
        assert_eq!(stand.pulls(), (2, vec![0]));
    }

    /// A learner refused its second batch, an arrangement of its job's copies having come while it
    /// was in that step, says it under the arrangement now, and at no item: its step's number is no
    /// pending item's. Said as it began, or at the step, the coordinator would not take it, and the
    /// job would wait for ever.
    pub fn a_learner_that_fails_after_an_arrangement_says_so_under_it() {
        let mut stand = Stand::new("learner", graph(true), &[0.0, 1.0, 2.0, 3.0]);
        let first = stand.batch([0.0, 1.0]);
        let second = stand.batch([-1.0, 1.0]);
        let blobs = [first.clone(), second.clone()];
        let on = |members: &[&str]| [copies(members), Place::On(device("laptop"))];
        stand.placed(1, &on(&["phone", "server"]), [0, 4], (0, &blobs));
        assert_eq!(stand.pulls(), (1, vec![]));
        stand.gives("learn", 1, [0, 2], Some(first));
        assert_eq!(stand.steps(), (0, 1, false));
        assert_eq!(stand.sends_batch(), [(0, 1, 0.0), (0, 1, 1.0), (1, 1, 1.0)]);
        assert_eq!(stand.pulls(), (1, vec![0]));
        stand.hold();
        stand.gives("learn", 1, [2, 4], Some(second));
        stand.in_step();
        let now = on(&["phone"]);
        stand.placed(2, &now, [2, 4], (0, &blobs));
        stand.laptop.says("runs on under its arrangement 2");
        stand.release();
        let (arrangement, places, at, reason) = stand.fails();
        assert_eq!((arrangement, at), (Some(2), None), "{reason}");
        assert_eq!(places, now);
        assert!(reason.contains("item 1"), "{reason}");
    }

    /// The same, its step failing before the member is told: its word is of the arrangement
    /// before, and a coordinator that has made the next may drop it for that. Told the next, the
    /// member says it again, under that one, and begins no learner again, whose state is gone.
    pub fn a_learner_that_failed_before_an_arrangement_says_so_again_under_it() {
        let mut stand = Stand::new("learner-before", graph(true), &[-1.0, 1.0]);
        let batch = stand.batch([-1.0, 1.0]);
        let blobs = [batch.clone()];
        let on = |members: &[&str]| vec![copies(members), Place::On(device("laptop"))];
        let before = on(&["phone", "server"]);
        stand.placed(1, &before, [0, 2], (0, &blobs));
        assert_eq!(stand.pulls(), (1, vec![]));
        stand.gives("learn", 1, [0, 2], Some(batch));
        let (arrangement, places, _, reason) = stand.fails();
        assert_eq!((arrangement, places), (Some(1), before), "{reason}");
        let now = on(&["phone"]);
        stand.placed(2, &now, [0, 2], (0, &blobs));
        let (arrangement, places, _, again) = stand.fails();
        assert_eq!((arrangement, places), (Some(2), now), "{again}");
        assert_eq!(again, reason);
        let said = stand.laptop.all_said().join("\n");
        assert_eq!(said.matches("runs `learn`").count(), 1, "{said}");
    }

    /// A copy on one of the laptop's devices, the first of the part's, and the learner on the
    /// other. The copy's device is given back: the learner's runner, whose device it is not, goes
    /// on from the step it was at, with the state it has, under the arrangement that follows.
    pub fn a_learner_runs_on_when_the_device_of_a_copy_beside_it_is_given_back() {
        let mut stand = Stand::on_two("beside", graph(true), &[0.0, 1.0, 2.0, 3.0]);
        let zero = stand.holds(version_bytes(0));
        let [first, next] = [[0.0, 1.0], [2.0, 3.0]].map(|numbers| stand.batch(numbers));
        let blobs = [zero, first.clone(), next.clone()];
        let on = |members: &[&str]| [copies(members), Place::On(second())];
        // The copy pulls too, and is given nothing.
        stand.placed(1, &on(&["laptop", "phone"]), [0, 4], (0, &blobs));
        stand.pulls();
        stand.pulls();
        stand.gives_on(second(), "learn", 1, [0, 2], Some(first));
        assert_eq!(stand.steps(), (0, 1, false));
        stand.pulls();
        let word = Control::GiveBack {
            device: device("laptop"),
            deadline_seconds: 10.0,
        };
        stand.control.lock().unwrap().send_word(&word).unwrap();
        stand.laptop.says("gives laptop/0 back");
        stand.placed(2, &on(&["phone"]), [2, 4], (0, &blobs));
        stand.gives_on(second(), "learn", 2, [2, 4], Some(next));
        assert_eq!(stand.steps(), (1, 2, true));
    }

    /// The loop's copy on the laptop, its learner elsewhere, its weight's version 0 held: it is
    /// told of a version whose bytes do not come. It runs the item it is given meanwhile, under the
    /// version it holds; and the next, whose input comes once the version is whole, under that.
    pub fn a_copy_runs_on_while_a_version_is_fetched_and_takes_it_once_it_is_whole() {
        let mut stand = Stand::new("version", graph(true), &[1.0, 2.0, 3.0]);
        let on = [copies(&["laptop"]), Place::On(device("phone"))];
        let [zero, one] = [0, 1].map(|v| stand.holds(version_bytes(v)));
        stand.placed(1, &on, [0, 3], (3, std::slice::from_ref(&zero)));
        assert_eq!(stand.pulls(), (1, vec![]));
        stand.gives("pick", 1, [0, 1], None);
        assert_eq!(stand.runs_under(), (0, 0));
        stand.pulls();
        stand.keeps_back(&one);
        stand.placed(1, &on, [0, 3], (3, &[zero, one.clone()]));
        stand.version(1, &one);
        stand.asked_for(&one);
        stand.gives("pick", 1, [1, 2], None);
        assert_eq!(stand.runs_under(), (1, 0));
        stand.pulls();
        let last = stand.items[2].clone();
        stand.keeps_back(&last);
        stand.gives("pick", 1, [2, 3], None);
        stand.asked_for(&last);
        stand.lets_go(&one);
        stand.laptop.says(&format!("fetched {one}"));
        stand.lets_go(&last);
        assert_eq!(stand.runs_under(), (2, 1));
    }

    /// Two versions more are told while a blob is on its way: the first version, or a batch the
    /// learner was not given yet, which its member cannot tell from one. None is asked for
    /// meanwhile, and once that blob is whole the newest is, those before it never.
    pub fn one_version_is_fetched_at_a_time_and_none_superseded() {
        for batch in [false, true] {
            let mut stand = Stand::new("superseded", graph(true), &[1.0, 2.0]);
            let on = [copies(&["laptop"]), Place::On(device("phone"))];
            let versions = [0, 1, 2, 3].map(|v| stand.holds(version_bytes(v)));
            let [zero, one, _, three] = &versions;
            // Before the versions in the order of their hashes, in which they are asked for.
            let ahead = (0..)
                .map(|n| stand.batch([n as f32, 4.0]))
                .find(|hash| versions.iter().all(|version| hash < version));
            let slow = if batch { &ahead.unwrap() } else { one };
            stand.placed(1, &on, [0, 2], (2, std::slice::from_ref(zero)));
            stand.pulls();
            stand.keeps_back(slow);
            for (v, told) in versions.iter().enumerate().skip(1) {
                let mut named = vec![zero.clone(), told.clone()];
                if batch {
                    named.push(slow.clone());
                }
                stand.placed(1, &on, [0, 2], (2, &named));
                stand.version(v as u64, told);
                stand.laptop.says(&format!("version {v} of the weight"));
                stand.asked_for(slow);
                // An item asked for after the second was told, and here before any of its bytes.
                if v == 2 {
                    stand.gives("pick", 1, [0, 1], None);
                    assert_eq!(stand.runs_under(), (0, 0));
                    stand.pulls();
                }
            }
            stand.lets_go(slow);
            stand.laptop.says(&format!("fetched {three}"));
            stand.gives("pick", 1, [1, 2], None);
            assert_eq!(stand.runs_under(), (1, 3));
            let [first, second] = [0, 1].map(|i| stand.items[i].clone());
            let asked = [zero, slow, &first, three, &second];
            assert_eq!(stand.asked(), asked.map(String::clone));
        }
    }

    /// The laptop runs the learner and a copy. The version its learner's last step made and the
    /// next batch are told in one word, as they are once a version is written: the batch comes, and
    /// its step is run, while the version is on its way; and the copy's item while a batch is.
    pub fn a_learner_s_batch_and_a_copy_s_item_wait_for_neither_s_bytes_nor_a_version_s() {
        let mut stand = Stand::new("batch", graph(true), &[1.0, 2.0, 3.0, 4.0]);
        let on = [copies(&["laptop"]), Place::On(device("laptop"))];
        let [zero, one] = [0, 1].map(|v| stand.holds(version_bytes(v)));
        // The first after the version in the order of their hashes, in which they are asked for.
        let first = (0..)
            .map(|n| stand.batch([n as f32, 4.0]))
            .find(|hash| *hash > one);
        let (first, second) = (first.unwrap(), stand.batch([9.0, 16.0]));
        let mut named = vec![zero, one.clone(), first.clone()];
        stand.keeps_back(&one);
        stand.placed(1, &on, [0, 4], (4, &named));
        stand.version(1, &one);
        // The copy's pull and the learner's.
        stand.pulls();
        stand.pulls();
        stand.asked_for(&one);
        stand.gives("learn", 1, [0, 2], Some(first));
        assert_eq!(stand.runs_under(), (0, 0));
        stand.pulls();
        stand.keeps_back(&second);
        named.push(second.clone());
        stand.placed(1, &on, [2, 4], (4, &named));
        stand.gives("learn", 1, [2, 4], Some(second.clone()));
        stand.asked_for(&second);
        stand.gives("pick", 1, [2, 3], None);
        assert_eq!(stand.runs_under(), (2, 0));
        stand.pulls();
        stand.lets_go(&second);
        assert_eq!(stand.runs_under(), (1, 1));
    }

    /// A copy begun late in the loop, as one is once its member's program began again, holds the
    /// weight the job was submitted with, and is told the version now. Two versions older, the
    /// most the learner takes, it runs its item at once; three, it runs it once it holds a later
    /// one, since the learner would take no result of it.
    pub fn a_copy_whose_version_is_too_old_waits_for_a_later_one() {
        for (now, under) in [(2, 0), (3, 3)] {
            let mut stand = Stand::new(&format!("late-{now}"), graph(true), &[1.0]);
            let on = [copies(&["laptop"]), Place::On(device("phone"))];
            let [zero, newest] = [0, now].map(|v| stand.holds(version_bytes(v)));
            stand.keeps_back(&newest);
            stand.placed(1, &on, [0, 1], (1, &[zero, newest.clone()]));
            stand.version(now, &newest);
            stand.pulls();
            stand.asked_for(&newest);
            stand.gives("pick", 1, [0, 1], None);
            if under == 0 {
                assert_eq!(stand.runs_under(), (0, 0));
            } else {
                stand.laptop.says("waits with item 0 for a later version");
            }
            stand.lets_go(&newest);
            if under > 0 {
                assert_eq!(stand.runs_under(), (0, under));
            }
        }
    }

    /// Two copies on the laptop. The first is reading version 1 when the second goes on to version
    /// 4, under which no result made under 1 is taken: it has the versions before 2 dropped, but
    /// not the one the first is reading, which then runs its item under it.
    pub fn a_version_a_copy_is_reading_is_not_dropped_for_the_copy_beside_it() {
        let mut stand = Stand::on_two("reading", graph(true), &[1.0, 2.0]);
        let on = [
            Place::Copies(vec![device("laptop"), second()]),
            Place::On(device("phone")),
        ];
        let [zero, one, four] = [0, 1, 4].map(|v| stand.holds(version_bytes(v)));
        stand.placed(1, &on, [0, 2], (2, &[zero.clone(), one.clone()]));
        stand.version(1, &one);
        stand.laptop.says(&format!("fetched {one}"));
        stand.pulls();
        stand.pulls();
        stand.hold_version(1);
        stand.gives("pick", 1, [0, 1], None);
        stand.in_step();
        stand.placed(1, &on, [0, 2], (2, &[zero, four.clone()]));
        stand.version(4, &four);
        stand.laptop.says(&format!("fetched {four}"));
        stand.gives_on(second(), "pick", 1, [1, 2], None);
        assert_eq!(stand.runs_under(), (1, 4));
        stand.pulls();
        stand.release();
        assert_eq!(stand.runs_under(), (0, 1));
    }

    /// A blob comes whole and its member cannot write it to its store, as on a full disk: a copy's
    /// item, the version a copy waits for as its own is too old, or the learner's batch. The part
    /// that needs it fails and says why. Left to wait, its job would keep its devices for good.
    pub fn a_part_whose_member_cannot_keep_a_blob_it_reads_fails_and_says_why() {
        for what in ["item", "version", "batch"] {
            let mut stand = Stand::new(&format!("unkept-{what}"), graph(true), &[1.0, 2.0]);
            let [zero, four] = [0, 4].map(|v| stand.holds(version_bytes(v)));
            let batch = stand.batch([1.0, 4.0]);
            let (hash, copy, learner) = match what {
                "item" => (stand.items[0].clone(), "laptop", "phone"),
                "version" => (four.clone(), "laptop", "phone"),
                _ => (batch.clone(), "phone", "laptop"),
            };
            stand.cannot_keep(&hash);
            let on = [copies(&[copy]), Place::On(device(learner))];
            let named = match what {
                "item" => vec![zero],
                _ => vec![zero, hash.clone()],
            };
            stand.placed(1, &on, [0, 2], (2, &named));
            if what == "version" {
                stand.version(4, &four);
            }
            assert_eq!(stand.pulls(), (1, vec![]));
            match what {
                "batch" => stand.gives("learn", 1, [0, 2], Some(batch)),
                _ => stand.gives("pick", 1, [0, 1], None),
            }
            let (arrangement, places, _, reason) = stand.fails();
            assert_eq!(
                (arrangement, &*places),
                (Some(1), &on[..]),
                "{what}: {reason}"
            );
            let why = format!("{hash} was not kept (the store: ");
            assert!(reason.contains(&why), "{what}: {reason}");
        }
    }

    /// `member`'s program in the pool of [`pool`], coordinated by `workstation` at `at`, each step
    /// held while the file `hold` names is there; and the start file.
    fn in_pool(files: &Files, member: &str, at: &str, hold: &Path) -> (Program, PathBuf) {
        let pool = pool(1 << 30);
        let start = match member {
            "workstation" => files.start(&pool, member, at, None),
            _ => files.start(&pool, member, "127.0.0.1:0", Some(at)),
        };
        let env = [(HOLD, hold.to_str().unwrap())];
        let mut program = Program::start(&start, true, &env);
        program.says(match member {
            "workstation" => "serves the door",
            _ => "joined the pool",
        });
        (program, start)
    }

    /// Submits the job `job` of `pick`, its items the numbers from 1 to `n`.
    fn submits(files: &Files, start: &Path, job: &str, n: usize) {
        let graph = files.dir.join(format!("{job}.json"));
        std::fs::write(&graph, graph_file(job, false)).unwrap();
        let items: Vec<Vec<f32>> = (1..=n).map(|x| vec![x as f32]).collect();
        let (code, said, _) = submit(files, start, &graph, &items);
        assert_eq!(code, Some(0), "{said}");
    }

    /// Waits for `job` to be done, and gives each item's result, in order.
    fn results(files: &Files, start: &Path, job: &str, items: usize) -> Vec<f32> {
        let dir = files.dir.join(format!("results-{job}"));
        let limit = Instant::now() + PATIENCE;
        loop {
            let (code, said, _) = door(start, &["result", job, &path(&dir)]);
            if code == Some(0) {
                break;
            }
            assert!(Instant::now() < limit, "not done: {said}");
            thread::sleep(Duration::from_millis(50));
        }
        (0..items)
            .map(|i| {
                let file = std::fs::read(dir.join(format!("pick-{i}.safetensors"))).unwrap();
                let tensors = safetensors::SafeTensors::deserialize(&file).unwrap();
                let square = tensors.tensor("pick").unwrap();
                f32::from_le_bytes(square.data().try_into().unwrap())
            })
            .collect()
    }

    /// The item `workstation` says it gives the copy of `job`'s `pick` on `member`, its first.
    fn first_given(workstation: &mut Program, job: &str, member: &str) -> u64 {
        let given = format!("gives `pick` of `{job}` on {member}/0 1 items, from ");
        let line = workstation.says(&given);
        let rest = line.split_once(&given).unwrap().1;
        rest.split(':').next().unwrap().parse().unwrap()
    }

    /// A job of copies alone, one on the coordinator's own device, held in its first item, and
    /// one on the laptop, which leaves. The coordinator's runs on: the item ends, is taken, and is
    /// run by nobody again, and the runner is begun once. So it was the coordinator's own copy,
    /// staying, that lost its item to another's leave.
    pub fn a_member_leaving_runs_no_item_of_the_coordinator_s_own_copy_again() {
        let files = Files::new("stays", "own");
        let holds = ["workstation", "laptop"].map(|m| files.dir.join(format!("hold-{m}")));
        for hold in &holds {
            std::fs::write(hold, b"").unwrap();
        }
        let at = free_address();
        let (mut workstation, start) = in_pool(&files, "workstation", &at, &holds[0]);
        let (mut laptop, _) = in_pool(&files, "laptop", &at, &holds[1]);
        submits(&files, &start, "picked", 12);
        let item = first_given(&mut workstation, "picked", "workstation");
        let theirs = first_given(&mut workstation, "picked", "laptop");
        holds.iter().for_each(|hold| wait_within(hold));
        // The laptop's copy ends its step once its member has its notice, and it leaves.
        laptop.signal(libc::SIGTERM);
        laptop.says("has its notice");
        std::fs::remove_file(&holds[1]).unwrap();
        workstation.says("runs on under its arrangement");
        std::fs::remove_file(&holds[0]).unwrap();
        let squares: Vec<f32> = (1..=12).map(|x| (x * x) as f32).collect();
        assert_eq!(results(&files, &start, "picked", 12), squares);
        let ledger = files.ledger();
        let ran = |item: u64| -> Vec<&str> {
            (ledger.iter())
                .filter_map(|e| e.pointer("/change/step"))
                .filter(|s| s["item"] == item)
                .map(|s| s["device"]["member"].as_str().unwrap())
                .collect()
        };
        assert_eq!(ran(item), ["workstation"]);
        assert!(ran(theirs).contains(&"workstation") || ran(theirs) == ["laptop"]);
        let said = workstation.all_said().join("\n");
        assert_eq!(said.matches("runs copy 0 of `pick`").count(), 1, "{said}");
    }

    /// The coordinator's own copy taken off while it is in a step, as its job is ended at the
    /// door: the step ends when it does, and what else is said to the coordinator is answered
    /// meanwhile, a job placed on the same device among it. That one's copy waits for the step's
    /// end, and then runs.
    pub fn the_door_is_answered_while_a_copy_taken_off_ends_its_step() {
        let files = Files::new("stays", "door");
        let hold = files.dir.join("hold");
        std::fs::write(&hold, b"").unwrap();
        let (mut workstation, start) = in_pool(&files, "workstation", &free_address(), &hold);
        submits(&files, &start, "picked", 2);
        wait_within(&hold);
        // The step held no longer than this, so that a coordinator that waits for it fails the
        // test rather than hang it.
        let (answered, waits) = mpsc::channel::<()>();
        let held = hold.clone();
        let release = thread::spawn(move || {
            let in_time = waits.recv_timeout(PATIENCE / 4).is_ok();
            std::fs::remove_file(held).unwrap();
            in_time
        });
        let (code, said, _) = door(&start, &["end", "picked"]);
        assert_eq!(code, Some(0), "{said}");
        let (code, said, _) = door(&start, &["status"]);
        assert_eq!(code, Some(0), "{said}");
        submits(&files, &start, "again", 2);
        let begins = "runs copy 0 of `pick` of the job `again`";
        let begun = (workstation.all_said().iter()).any(|l| l.contains(begins));
        answered.send(()).unwrap();
        assert!(release.join().unwrap(), "the door waited for the step");
        assert!(!begun, "begun while the step before it ran");
        workstation.says(begins);
        assert_eq!(results(&files, &start, "again", 2), [1.0, 4.0]);
    }
}
