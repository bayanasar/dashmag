//! A runner that stays where it is through an arrangement of its job (mag.md 8.8, rule 3): that of
//! a copy which shares the job's items, and a learner's. It is not begun again: the item it runs
//! ends, and what it says from then on, its steps, its results, its pulls and its failure, it says
//! under the arrangement now.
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
    return programs::main(
        test::units,
        &[
            (
                "a_copy_that_stays_ends_its_item_and_speaks_under_the_arrangement_now",
                test::a_copy_that_stays_ends_its_item_and_speaks_under_the_arrangement_now,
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
                "a_member_leaving_runs_no_item_of_the_coordinator_s_own_copy_again",
                test::a_member_leaving_runs_no_item_of_the_coordinator_s_own_copy_again,
            ),
            (
                "the_door_is_answered_while_a_copy_taken_off_ends_its_step",
                test::the_door_is_answered_while_a_copy_taken_off_ends_its_step,
            ),
        ],
    );
    #[cfg(not(unix))]
    std::process::ExitCode::SUCCESS
}

#[cfg(unix)]
mod test {
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Mutex, mpsc};
    use std::thread;
    use std::time::{Duration, Instant};

    use mag_by::{
        Announced, Arrangement, Control, DeviceId, Dtype, Fetch, Graph, Holding, InputItems, PROBE,
        Place, Taken, Tensor, Trust, WorkTold,
    };
    use mag_mar::unit::{self, HostTensor, Registry, Unit, UnitError, Value, Weight};
    use mag_mar::{Channel, ChannelEnd, Link, Receiver, Sender, TlsLink, TlsSender};

    use super::programs::{Files, Program, door, free_address, path, pool, submit};

    /// How long the test waits for a word: more than any machine takes to say one.
    const PATIENCE: Duration = Duration::from_secs(120);

    /// `pick`, version 1: its one number squared; refused where it is below zero.
    struct Pick;

    impl Pick {
        fn make(weights: &[Weight<'_>]) -> Result<Box<dyn Unit>, UnitError> {
            unit::no_weights("pick", weights)?;
            Ok(Box::new(Pick))
        }
    }

    /// The file a member's environment names: while it is there, each step of the member's units
    /// is held in its middle, and says so by the file [`within`] names.
    const HOLD: &str = "MAG_MAR_TEST_HOLD";

    /// The file that is there once a step is held by `hold`.
    fn within(hold: &Path) -> PathBuf {
        hold.with_extension("within")
    }

    /// Holds a unit's step, as [`HOLD`] says.
    fn held() {
        let hold = PathBuf::from(std::env::var_os(HOLD).expect("the file that holds its steps"));
        if hold.exists() {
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
            held();
            let y = first("pick", x)?;
            Ok(vec![Value::Host(HostTensor {
                bytes: (y * y).to_le_bytes().to_vec(),
                ..x.clone()
            })])
        }
    }

    /// `learn`, version 1: its batch as it came, each item's result its row; refused where the
    /// batch's first number is below zero.
    struct Learn;

    impl Learn {
        fn make(weights: &[Weight<'_>]) -> Result<Box<dyn Unit>, UnitError> {
            unit::no_weights("learn", weights)?;
            Ok(Box::new(Learn))
        }
    }

    impl Unit for Learn {
        fn step(&mut self, inputs: &[Value]) -> Result<Vec<Value>, UnitError> {
            let [Value::Host(batch)] = inputs else {
                panic!("the learner takes its batch");
            };
            held();
            first("learn", batch)?;
            Ok(vec![Value::Host(batch.clone())])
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

    fn copies(members: &[&str]) -> Place {
        Place::Copies(members.iter().map(|m| device(m)).collect())
    }

    /// The graph file of the job `job`: `pick`, replicable, on the input `numbers` of one f32 an
    /// item, its output the result; or, with `learner`, taken two at a time by `learn`, whose
    /// output is the result.
    fn graph_file(job: &str, learner: bool) -> String {
        let part = |name: &str, mark: &str| {
            serde_json::json!({
                "name": name,
                "unit": { "name": name, "version": 1 },
                "mark": mark,
                "step": "item",
                "memory_bytes": 1 << 20,
                "weights": [],
                "tolerance": "f32"
            })
        };
        let (parts, edges) = match learner {
            false => (
                vec![part("pick", "replicable")],
                vec![serde_json::json!({ "from": "pick", "dtype": "f32", "bytes": 4 })],
            ),
            true => (
                vec![part("pick", "replicable"), part("learn", "atomic")],
                vec![
                    serde_json::json!({
                        "from": "pick", "to": "learn", "dtype": "f32", "bytes": 4, "take": 2
                    }),
                    serde_json::json!({ "from": "learn", "dtype": "bytes", "bytes": 0 }),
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

    /// The laptop's member running, and the test its coordinator.
    struct Stand {
        laptop: Program,
        /// What the member says, but `Alive` and what its fetches took, in order.
        words: mpsc::Receiver<Control>,
        control: TlsSender,
        /// The tensors it sent, each said taken.
        tensors: mpsc::Receiver<(Tensor, Vec<u8>)>,
        graph: Graph,
        /// The blobs the stand-in gives, by hash: each item's number, and what a test adds.
        blobs: Arc<Mutex<BTreeMap<String, Vec<u8>>>>,
        items: Vec<String>,
        /// The coordinator's address.
        at: String,
        /// The file that holds each step while it is there.
        hold: PathBuf,
        _files: Files,
    }

    impl Stand {
        /// Runs the job of `graph` on the items `items`, one number each, for the test `test`.
        fn new(test: &str, graph: Graph, items: &[f32]) -> Stand {
            let files = Files::new("stays", test);
            let link = TlsLink::bind(files.credentials("workstation"), "127.0.0.1:0").unwrap();
            let link = Arc::new(link.with_silence(Some(PATIENCE)));
            let at = link.local_addr().unwrap().to_string();
            let start = files.start(&pool(1 << 30), "laptop", "127.0.0.1:0", Some(&at));
            let hold = files.dir.join("hold");
            let env = [(HOLD, hold.to_str().unwrap())];
            let mut laptop = Program::start(&start, true, &env);
            let mut control = link.accept(&["laptop"]).unwrap();
            let probe = link.accept(&["laptop"]).unwrap();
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
            let mut blobs = BTreeMap::new();
            let items: Vec<String> = (items.iter())
                .map(|x| {
                    let bytes = x.to_le_bytes().to_vec();
                    let hash = mag_mar::store::hash_of(&bytes);
                    blobs.insert(hash.clone(), bytes);
                    hash
                })
                .collect();
            let blobs = Arc::new(Mutex::new(blobs));
            let (sent, tensors) = mpsc::channel();
            let serving = blobs.clone();
            thread::spawn(move || {
                while let Ok(channel) = link.accept(&["laptop"]) {
                    let (blobs, sent) = (serving.clone(), sent.clone());
                    thread::spawn(move || serve(channel, &blobs, &sent));
                }
            });
            Stand {
                laptop,
                words,
                control,
                tensors,
                graph,
                blobs,
                items,
                at,
                hold,
                _files: files,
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
                    bytes: self.blobs.lock().unwrap()[hash].len() as u64,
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
            self.control.send_word(&word).unwrap();
        }

        /// Gives its runner of `part` the items `items` under `arrangement`: a copy, or, with the
        /// hash of a batch, the learner.
        fn gives(&mut self, part: &str, arrangement: u64, items: [u64; 2], batch: Option<String>) {
            let word = Control::Given {
                job: "picked".into(),
                submission: 1,
                arrangement,
                part: part.into(),
                device: device("laptop"),
                copy: 0,
                items: vec![items],
                batch,
            };
            self.control.send_word(&word).unwrap();
        }

        /// A batch of two results the stand-in gives as a blob, each made under version 0, as the
        /// blob says after them: its hash.
        fn batch(&self, numbers: [f32; 2]) -> String {
            let mut bytes = numbers.map(f32::to_le_bytes).concat();
            bytes.extend([0u64; 2].map(u64::to_le_bytes).concat());
            let hash = mag_mar::store::hash_of(&bytes);
            self.blobs.lock().unwrap().insert(hash.clone(), bytes);
            hash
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

        /// Holds its units' steps from the next on.
        fn hold(&self) {
            std::fs::write(&self.hold, b"").unwrap();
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
    /// it sends, said taken and reported.
    fn serve(
        mut channel: impl Channel,
        blobs: &Mutex<BTreeMap<String, Vec<u8>>>,
        sent: &mpsc::Sender<(Tensor, Vec<u8>)>,
    ) {
        let mut taken = 0;
        while let Ok(incoming) = channel.recv() {
            if let Ok(Fetch::Ask { hash }) = serde_json::from_slice(&incoming.header) {
                let body = blobs.lock().unwrap()[&hash].clone();
                let word = Fetch::Blob {
                    hash,
                    bytes: body.len() as u64,
                };
                if channel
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
            let _ = sent.send((tensor, bytes));
            if channel.send_word(&Taken { tensors: taken }).is_err() {
                return;
            }
        }
    }

    /// The phone's copy is taken away while the laptop's is in a step. The laptop's runs on: the
    /// step ends, once, said under the arrangement now and settled no more, its result is sent
    /// under the same number, and the pull that waited in the queue before is made again, naming
    /// what the first one named and the item it ran since, whose results may be on their way.
    /// Then it runs on what it is given under this arrangement.
    pub fn a_copy_that_stays_ends_its_item_and_speaks_under_the_arrangement_now() {
        let mut stand = Stand::new("ends", graph(false), &[1.0, 2.0, 3.0]);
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
        stand.placed(2, &[copies(&["laptop"])], [1, 3], (3, &[]));
        stand.laptop.says("runs on under its arrangement 2");
        stand.release();
        assert_eq!(stand.steps(), (1, 2, false));
        assert_eq!(stand.sends(), (1, 2, 4.0));
        assert_eq!(stand.pulls(), (2, vec![0, 1]));
        // Answered, that pull was heard with what it named: the next names no more what it ran
        // before, unless it was sent since.
        stand.gives("pick", 2, [2, 3], None);
        let (under, holds) = stand.pulls();
        assert_eq!(under, 2);
        assert!(holds.ends_with(&[2]) && !holds.contains(&0), "{holds:?}");
        assert_eq!(stand.steps(), (2, 2, true));
        assert_eq!(stand.sends(), (2, 2, 9.0));
        let said = stand.laptop.all_said().join("\n");
        assert_eq!(said.matches("pulling its items").count(), 1, "{said}");
    }

    /// An item given under one arrangement, its blob not yet fetched when the next comes, is
    /// fetched all the same: the copy that holds it runs on, and waits for it.
    pub fn an_item_given_before_an_arrangement_is_fetched_and_run_after_it() {
        let mut stand = Stand::new("fetched", graph(false), &[1.0, 2.0]);
        // Item 1's blob is told of only with the second arrangement.
        stand.placed(1, &[copies(&["laptop", "phone"])], [0, 2], (1, &[]));
        assert_eq!(stand.pulls(), (1, vec![]));
        stand.gives("pick", 1, [0, 2], None);
        assert_eq!(stand.pulls(), (1, vec![0, 1]));
        assert_eq!(stand.steps(), (0, 1, false));
        assert_eq!(stand.sends(), (0, 1, 1.0));
        stand.placed(2, &[copies(&["laptop"])], [1, 2], (2, &[]));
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
        assert_eq!(stand.sends(), (0, 2, 0.0));
        assert_eq!(stand.sends(), (1, 2, 1.0));
        assert_eq!(stand.pulls(), (2, vec![]));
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
        assert_eq!(stand.sends(), (0, 1, 0.0));
        assert_eq!(stand.sends(), (1, 1, 1.0));
        assert_eq!(stand.pulls(), (1, vec![]));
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
