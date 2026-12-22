//! M-2's loop end to end, in a pool of two members or three, each running this crate's program
//! with one device of the build's backend: the workstation, which coordinates, the laptop and
//! the phone. The policy is the small Qwen2-shaped decoder dash-models' tests hold to
//! transformers', in f32, with a tokenizer of its ids word by word (`pool::tiny` in the
//! program's own tests, written again here), so that it needs no download. `prepare` writes the
//! run's files, the door submits them, and `report` reads the finished run's ledger and the
//! learner's results.
//!
//! What is held of a run that nothing disturbs: the job is done; every item's rollout is taken
//! once and in one learner step, none older than the bound, its version and seed in the ledger
//! and the learner's row naming the same; each version given each member once at most; each
//! pair of devices' gaps, the learner's log-probabilities under the rollout's version against
//! the rollout's own, within the decoder's tolerance on one side in f32; and the report's lines
//! hold together. Of one that diverges, that it ends as failed, by name. And of one whose
//! member is killed in the middle of a rollout, that the leave costs that rollout and nothing
//! else, whether the member comes back or not.

#![cfg(all(
    unix,
    any(feature = "flex", feature = "cuda", feature = "rocm", feature = "mlx")
))]

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use mag_by::{
    Backend, Cost, Description, DeviceId, Dtype, Member, Offer, Peer, Start, Tolerance, Trust, Unit,
};
use mag_mar::issue::Authority;
use mag_mar::member::HOLD_STEP;

/// The program: a member, the door's command, `prepare` and `report`.
const PROGRAM: &str = env!("CARGO_BIN_EXE_rollout-learn");

/// The build's backend, as `mag-mar` takes them: `cuda` over `rocm` over Flex, MLX on macOS.
const BACKEND: Backend = if cfg!(target_os = "macos") {
    Backend::Mlx
} else if cfg!(feature = "cuda") {
    Backend::Cuda
} else if cfg!(feature = "rocm") {
    Backend::Rocm
} else {
    Backend::Flex
};

/// The largest gap held, as the program's own test of the units holds it: the decoder's states
/// through the cache are within 1e-5 of the whole forward's size in f32, and a log-probability
/// is a logit less their log-sum-exp.
const TOLERANCE: f64 = 1e-4;

/// The loop's K, `stale` and learner steps.
const K: usize = 2;
const STALE: u64 = 2;
const STEPS: usize = 4;

/// A device of a test's pool, its member's only one.
#[derive(Clone, Copy)]
struct Device {
    member: &'static str,
    /// Its memory in MiB.
    mib: u64,
    /// Whether the start file states what its steps cost: an item of `rollout`, a step of `learn`.
    costs: bool,
}

/// The two members a run that nothing disturbs has: room for both parts on each, no costs.
const TWO: [Device; 2] = [plain("workstation"), plain("laptop")];

const fn plain(member: &'static str) -> Device {
    Device {
        member,
        mib: 1024,
        costs: false,
    }
}

/// The memory, in MiB, the graph's two parts are given for the pool of [`THREE`], and its three:
/// the learner on the workstation, which has no room for a copy beside it, and one copy on each of
/// the others, which have none for a second.
const ROLLOUT_MIB: u64 = 64;
const LEARN_MIB: u64 = 512;
const THREE: [Device; 3] = [
    alone("workstation", LEARN_MIB),
    alone("laptop", ROLLOUT_MIB),
    alone("phone", ROLLOUT_MIB),
];

const fn alone(member: &'static str, mib: u64) -> Device {
    Device {
        member,
        mib,
        costs: true,
    }
}

/// How long a member of the pool of three may be away before it has left, in seconds: longer than
/// a busy machine keeps a member from saying a word.
const GRACE: f64 = 5.0;

/// How long an item stays with no step before the tests take it for held: many times what the
/// small decoder's group takes, some tens of milliseconds.
const SETTLED: Duration = Duration::from_secs(1);

/// The pool's files in a directory of their own, removed when dropped.
struct Files {
    dir: PathBuf,
    authority: Authority,
    devices: Vec<Device>,
}

impl Files {
    fn new(test: &str, devices: &[Device]) -> Files {
        let dir = std::env::temp_dir().join(format!("rollout-learn-{test}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Files {
            dir,
            authority: Authority::new(1).unwrap(),
            devices: devices.to_vec(),
        }
    }

    fn path(&self, name: &str) -> String {
        self.dir.join(name).to_str().unwrap().into()
    }

    /// `member`'s start file: the pool of [`pool`], which `workstation` coordinates at
    /// `coordinator`, and the others join.
    fn start(&self, member: &str, listen: &str, coordinator: &str) -> PathBuf {
        let issued = self.authority.issue(member, 1).unwrap();
        let (cert, key) = (format!("{member}.pem"), format!("{member}.key"));
        std::fs::write(self.dir.join(&cert), &issued.certificate).unwrap();
        std::fs::write(self.dir.join(&key), &issued.key).unwrap();
        std::fs::set_permissions(
            self.dir.join(&key),
            std::os::unix::fs::PermissionsExt::from_mode(0o600),
        )
        .unwrap();
        let others = self.devices.iter().filter(|d| d.member != member);
        let start = Start {
            member: member.into(),
            listen: Some(listen.into()),
            pool: pool(&self.devices),
            authority: self.authority.certificate().into(),
            peers: others
                .map(|d| Peer {
                    member: d.member.into(),
                    address: (d.member == "workstation").then(|| coordinator.into()),
                })
                .collect(),
            coordinator: "workstation".into(),
            ledger: self.path("ledger.jsonl"),
            door: self.path("door.sock"),
            idle_seconds: 900.0,
            certificate_file: self.path(&cert),
            key_file: self.path(&key),
            state_directory: Some(self.path(&format!("state-{member}"))),
        };
        let file = self.dir.join(format!("{member}.json"));
        std::fs::write(&file, start.to_json()).unwrap();
        file
    }

    /// The ledger's changes, after its header, every line whole.
    fn ledger(&self) -> Vec<serde_json::Value> {
        let text = std::fs::read_to_string(self.dir.join("ledger.jsonl")).unwrap_or_default();
        (text.lines().skip(1))
            .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
            .map(|mut e| e["change"].take())
            .collect()
    }

    /// The ledger's steps of `part`, in order: the item, the member and the line.
    fn steps(&self, part: &str) -> Vec<(u64, String, usize)> {
        (self.ledger().iter().enumerate())
            .filter_map(|(line, c)| Some((c.get("step")?, line)))
            .filter(|(s, _)| s["part"] == part)
            .map(|(s, line)| {
                let member = s["device"]["member"].as_str().unwrap();
                (s["item"].as_u64().unwrap(), member.into(), line)
            })
            .collect()
    }

    /// The file whose being there holds each step `member` begins ([`HOLD_STEP`]).
    fn hold(&self, member: &str) -> PathBuf {
        self.dir.join(format!("hold-{member}"))
    }
}

impl Drop for Files {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// The pool of `devices`, each of the build's backend.
fn pool(devices: &[Device]) -> Description {
    let member = |d: &Device| Member {
        name: d.member.into(),
        trust: Trust::Owner,
        give_back_seconds: if d.costs { GRACE } else { 10.0 },
        units: None,
        fetch_bytes_per_second: None,
    };
    let cost = |unit: &str, seconds| Cost {
        unit: Unit {
            name: unit.into(),
            version: 1,
        },
        seconds_per_step: seconds,
        band: 0.5,
        estimate: false,
    };
    let offer = |d: &Device| Offer {
        device: DeviceId {
            member: d.member.into(),
            index: 0,
        },
        backend: BACKEND,
        memory_bytes: d.mib << 20,
        tolerances: vec![Tolerance::F32],
        dtypes: vec![Dtype::F32],
        costs: match d.costs {
            true => vec![
                cost("rollout-learn.rollout", 0.1),
                cost("rollout-learn.learn", 0.1),
            ],
            false => vec![],
        },
    };
    Description {
        at: 0.0,
        members: devices.iter().map(member).collect(),
        offers: devices.iter().map(offer).collect(),
        jobs: vec![],
        formats: vec![],
    }
}

/// A loopback address no one listened on a moment ago.
fn free_address() -> String {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    format!("127.0.0.1:{}", listener.local_addr().unwrap().port())
}

/// A member's program, running, its standard error read a line at a time. Killed when dropped.
struct Program {
    child: Child,
    lines: mpsc::Receiver<String>,
    said: Vec<String>,
}

impl Program {
    fn start(start: &Path, hold: &Path) -> Program {
        let mut child = Command::new(PROGRAM)
            .env("MAG_START", start)
            .env(HOLD_STEP, hold)
            .env("CUBECL_CUDA_TF32", "0")
            .env("MLX_ENABLE_TF32", "0")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let stderr = child.stderr.take().unwrap();
        let (tx, lines) = mpsc::channel();
        thread::spawn(move || {
            for line in BufReader::new(stderr).lines() {
                let Ok(line) = line else { return };
                if tx.send(line).is_err() {
                    return;
                }
            }
        });
        Program {
            child,
            lines,
            said: Vec::new(),
        }
    }

    /// Waits for a line that holds `what`.
    fn says(&mut self, what: &str) {
        let limit = Instant::now() + Duration::from_secs(60);
        while !self.said.iter().any(|l| l.contains(what)) {
            match (self.lines).recv_timeout(limit.saturating_duration_since(Instant::now())) {
                Ok(line) => self.said.push(line),
                Err(_) => panic!("no line with `{what}`; it said {:#?}", self.said),
            }
        }
    }

    fn all_said(&mut self) -> &[String] {
        while let Ok(line) = self.lines.try_recv() {
            self.said.push(line);
        }
        &self.said
    }
}

impl Drop for Program {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// The program with `args`, `MAG_START` naming `start` if given: its exit status, standard
/// error and standard output.
fn program(start: Option<&Path>, args: &[&str]) -> (Option<i32>, String, String) {
    let mut command = Command::new(PROGRAM);
    command.args(args).stdin(Stdio::null());
    if let Some(start) = start {
        command.env("MAG_START", start);
    }
    let out = command.output().unwrap();
    (
        out.status.code(),
        String::from_utf8(out.stderr).unwrap(),
        String::from_utf8(out.stdout).unwrap(),
    )
}

/// A snapshot of dash-models' small Qwen2-shaped decoder, with a tokenizer of its 128 ids word
/// by word, whose words of every third id hold `\boxed{1}` and of the next `\boxed{2}`; and
/// `n` problems whose answer is 1: a sample's reward is 1 or 0 about as often.
fn tiny(dir: &Path, n: usize) -> (PathBuf, PathBuf) {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../crates/dash-models/tests/fixtures/decoder/qwen2");
    let snapshot = dir.join("snapshot");
    std::fs::create_dir_all(&snapshot).unwrap();
    for file in ["config.json", "model.safetensors"] {
        std::fs::copy(fixture.join(file), snapshot.join(file)).unwrap();
    }
    let mut vocab = serde_json::Map::new();
    for id in 0..128u32 {
        let word = match id {
            0 => "<unk>".to_string(),
            1 => "<|im_end|>".into(),
            2 => "<|endoftext|>".into(),
            _ if id % 3 == 0 => format!("a{id}\\boxed{{1}}"),
            _ if id % 3 == 1 => format!("b{id}\\boxed{{2}}"),
            _ => format!("w{id}"),
        };
        vocab.insert(word, id.into());
    }
    let tokenizer = serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": { "type": "WhitespaceSplit" },
        "post_processor": null, "decoder": null,
        "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "<unk>" }
    });
    std::fs::write(snapshot.join("tokenizer.json"), tokenizer.to_string()).unwrap();
    let lines: Vec<String> = (0..n)
        .map(|i| {
            serde_json::json!({ "question": format!("q{i}?"), "answer": "so\n#### 1" }).to_string()
        })
        .collect();
    let train = dir.join("train.jsonl");
    std::fs::write(&train, lines.join("\n") + "\n").unwrap();
    (snapshot, train)
}

/// A pool running the loop: its programs, by their members' order in [`Files::devices`].
struct Loop {
    /// Before the files, so that they are stopped before those are removed.
    programs: Vec<Program>,
    files: Files,
    /// The coordinator's start file, whose door it asks, and its address.
    door: PathBuf,
    address: String,
    steps: usize,
}

impl Loop {
    /// The pool of `devices` started and the loop submitted: `prepare`'s files for `steps` learner
    /// steps at the rate `rate`, the parts' memory [`ROLLOUT_MIB`] and [`LEARN_MIB`] where the
    /// devices state their costs.
    fn begin(test: &str, devices: &[Device], steps: usize, rate: &str) -> Loop {
        let files = Files::new(test, devices);
        let (snapshot, train) = tiny(&files.dir, 5);
        let run = files.dir.join("run");
        let settings = format!(
            "--k {K} --stale {STALE} --steps {steps} --group 4 --max-new 8 --positions 64 \
             --dtype f32 --rank 4 --alpha 8 --rate {rate} --seed 3 --job loop"
        );
        let mut args = vec!["prepare"];
        args.extend([&run, &snapshot, &train].map(|p| p.to_str().unwrap()));
        args.extend(settings.split(' '));
        let (code, said, out) = program(None, &args);
        assert_eq!(code, Some(0), "{said}");
        println!("{out}");
        if devices[0].costs {
            let file = run.join("loop.json");
            let mut graph: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
            for (part, mib) in [ROLLOUT_MIB, LEARN_MIB].into_iter().enumerate() {
                graph["parts"][part]["memory_bytes"] = (mib << 20).into();
            }
            std::fs::write(&file, graph.to_string()).unwrap();
        }
        let address = free_address();
        let door = files.start("workstation", &address, &address);
        let mut workstation = Program::start(&door, &files.hold("workstation"));
        workstation.says("serves the door");
        let mut running = Loop {
            files,
            programs: vec![workstation],
            door,
            address,
            steps,
        };
        for d in &devices[1..] {
            let joined = running.join(d.member);
            running.programs.push(joined);
        }
        let submit = std::fs::read_to_string(run.join("submit.args")).unwrap();
        let mut args = vec!["door", "submit"];
        args.extend(submit.lines());
        let (code, said, _) = program(Some(&running.door), &args);
        assert_eq!(code, Some(0), "{said}");
        running
    }

    /// `member`'s program, started and joined.
    fn join(&self, member: &str) -> Program {
        let start = self.files.start(member, "127.0.0.1:0", &self.address);
        let mut program = Program::start(&start, &self.files.hold(member));
        program.says("joined the pool");
        program
    }

    /// Waits until `f`, for at most 60 s, `what` the test waits for.
    fn until(&mut self, what: &str, mut f: impl FnMut(&mut Loop) -> bool) {
        let limit = Instant::now() + Duration::from_secs(60);
        while !f(self) {
            if Instant::now() > limit {
                panic!("{what}: not in 60 s: {:#?}", self.said());
            }
            thread::sleep(Duration::from_millis(20));
        }
    }

    /// What each program said.
    fn said(&mut self) -> Vec<Vec<String>> {
        (self.programs.iter_mut())
            .map(|p| p.all_said().to_vec())
            .collect()
    }

    /// Waits for the job's end, for at most 300 s: whether it is done, or its failure. The line
    /// of the learner's last step may come after that of the end, and is waited for.
    fn end(&mut self) -> Result<(), serde_json::Value> {
        let limit = Instant::now() + Duration::from_secs(300);
        loop {
            let ledger = self.files.ledger();
            if let Some(failed) = ledger.iter().find_map(|c| c.pointer("/failed/failure")) {
                return Err(failed.clone());
            }
            let done = |c: &serde_json::Value| c.pointer("/done/job") == Some(&"loop".into());
            if ledger.iter().any(done) && self.files.steps("learn").len() == self.steps {
                return Ok(());
            }
            if Instant::now() > limit {
                panic!("no end in 300 s: {:#?}", self.said());
            }
            thread::sleep(Duration::from_millis(100));
        }
    }

    /// `door result` of the job, asked again while the door says it is not done: the end is in the
    /// ledger's file a moment before it is synced, and the door answers by it only then.
    fn results(&self, dir: &Path) -> (Option<i32>, String) {
        let limit = Instant::now() + Duration::from_secs(60);
        loop {
            let args = ["door", "result", "loop", dir.to_str().unwrap()];
            let (code, said, _) = program(Some(&self.door), &args);
            if !said.contains("is not done") || Instant::now() > limit {
                return (code, said);
            }
            thread::sleep(Duration::from_millis(100));
        }
    }

    /// The report on the finished run, which must hold: its lines.
    fn report(&self) -> Vec<serde_json::Value> {
        let results = self.files.dir.join("results");
        let (code, said) = self.results(&results);
        assert_eq!(code, Some(0), "{said}");
        let ledger = self.files.dir.join("ledger.jsonl");
        let paths = [&ledger, &results].map(|p| p.to_str().unwrap());
        let (code, table, out) = program(None, &["report", paths[0], paths[1]]);
        println!("{table}");
        assert_eq!(code, Some(0), "{table}\n{out}");
        (out.lines())
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    /// The items the coordinator has given `member`'s copy, as it says them, in order: one at a
    /// time, as a loop's source is given.
    fn given(&mut self, member: &str) -> Vec<u64> {
        let given = format!("gives `rollout` of `loop` on {member}/0 1 items, from ");
        (self.programs[0].all_said().iter())
            .filter_map(|l| l.split_once(&given))
            .map(|(_, rest)| rest.split(':').next().unwrap().parse().unwrap())
            .collect()
    }

    /// Holds `member`'s steps from the next it begins, and waits until it holds one: the item it
    /// was given last, still with no step of its in the ledger [`SETTLED`] later. One it had begun
    /// when the hold was put is ended by then, and it was given another.
    fn holding(&mut self, member: &str) -> u64 {
        std::fs::write(self.files.hold(member), b"").unwrap();
        let mut held = (None, Instant::now());
        self.until("an item held", |l| {
            let given = l.given(member);
            let ran = l.files.steps("rollout");
            let item = given.last().copied().filter(|item| {
                let times = given.iter().filter(|g| *g == item).count();
                let ended = ran.iter().filter(|s| s.0 == *item && s.1 == member);
                ended.count() < times
            });
            if item != held.0 {
                held = (item, Instant::now());
            }
            held.0.is_some() && held.1.elapsed() > SETTLED
        });
        held.0.unwrap()
    }
}

#[test]
fn a_run_of_the_loop_holds_to_m2_s_checks() {
    let mut run = Loop::begin("loop", &TWO, STEPS, "1e-2");
    run.end().unwrap();
    let lines = run.report();
    let of = |kind: &str| -> Vec<&serde_json::Value> {
        lines.iter().filter_map(|l| l.get(kind)).collect()
    };
    let items = (K * STEPS) as u64;
    let summary = of("summary")[0];
    assert_eq!(summary["holds"], true, "{summary:#}");
    assert_eq!(summary["taken"], items, "{summary:#}");
    assert_eq!(summary["learner_steps"], STEPS, "{summary:#}");
    let rollouts = of("rollout");
    assert_eq!(rollouts.len() as u64, items);
    for r in &rollouts {
        assert!(r["staleness"].as_u64().unwrap() <= STALE, "{r:#}");
        assert_eq!(r["agrees"], true, "{r:#}");
        assert_eq!(r["seed_is_the_item_s"], true, "{r:#}");
    }
    let given = of("weights_given");
    assert!(!given.is_empty(), "no version given a member");
    for g in given {
        assert!(g["count"].as_u64().unwrap() <= 1, "{g:#}");
    }
    let gaps = of("gaps");
    assert!(!gaps.is_empty());
    let counted: u64 = gaps.iter().map(|g| g["count"].as_u64().unwrap()).sum();
    let tokens = of("throughput")
        .into_iter()
        .find(|t| t["device"] == "total")
        .unwrap()["tokens"]
        .as_u64()
        .unwrap();
    assert_eq!(counted, tokens, "a gap for every token sampled and taken");
    for g in &gaps {
        assert_eq!(g["nan"], 0, "{g:#}");
        assert!(g["max"].as_f64().unwrap() <= TOLERANCE, "{g:#}");
    }
    // Each learner step's line, its items K, and the versions written one a step.
    let learner = of("learner");
    assert_eq!(learner.len(), STEPS);
    for (i, s) in learner.iter().enumerate() {
        assert_eq!(s["step"], i as u64);
        assert_eq!(s["took"].as_array().unwrap().len(), K, "{s:#}");
    }
    let versions = (run.files.ledger().iter())
        .filter_map(|c| c.pointer("/weights/version")?.as_u64())
        .collect::<Vec<_>>();
    assert_eq!(versions, (1..=STEPS as u64).collect::<Vec<_>>());
}

/// AdamW's rate so large that version 1 of the adapter is no policy: the job ends as failed, the
/// reason the step or the version that diverged, and the door gives that reason for a result.
#[test]
fn a_run_that_diverges_ends_as_failed_and_says_so() {
    let mut run = Loop::begin("diverges", &TWO, 2 * STEPS, "1e25");
    let failure = run.end().expect_err("done, its adapter not a number");
    let reason = failure["reason"].as_str().unwrap();
    println!("{failure}");
    assert!(reason.ends_with("the run diverged"), "{reason}");
    assert!(
        reason.contains("step 1: ") || reason.contains("sampled under version "),
        "{reason}"
    );
    let (code, said) = run.results(&run.files.dir.join("results"));
    assert_ne!(code, Some(0), "{said}");
    assert!(said.contains(reason), "{said}");
}

/// The phone's process killed as its copy runs an item, the laptop's copy in the middle of one of
/// its own when the pool writes that the phone left: the item the phone held is made by the laptop
/// and taken once, and nothing else runs again, neither the laptop's rollout nor the learner. With
/// `returns`, the phone is started again once it has left, over the same state, and the run goes on
/// through its joining as through its leaving.
fn a_member_killed_in_a_rollout(test: &str, steps: usize, returns: bool) {
    let mut run = Loop::begin(test, &THREE, steps, "1e-2");
    let rolls = |l: &Loop, member: &str| {
        let steps = l.files.steps("rollout");
        steps.iter().filter(|s| s.1 == member).count()
    };
    run.until("rollouts of both copies", |l| {
        ["laptop", "phone"].iter().all(|m| rolls(l, m) >= 3)
    });
    let held = run.holding("phone");
    // The items the phone was given last: the one it holds, and the one before, whose result it
    // may have had still to send.
    let mut its = run.given("phone").split_off(1);
    its.drain(..its.len() - 2);
    let killed = run.files.ledger().len();
    run.programs[2].child.kill().unwrap();
    run.programs[2].child.wait().unwrap();
    // A later item is given out while the phone's is: without one the ledger, and so the report,
    // has nothing that tells the phone's from one never given.
    run.until("a later item given to the laptop", |l| {
        l.given("laptop").iter().any(|item| *item > held)
    });
    // The laptop is held too, so that it is in a rollout when the leave is written, however long
    // the pool takes to see that the phone has gone.
    let through = run.holding("laptop");
    let left = |l: &Loop| {
        let ledger = l.files.ledger();
        ledger.iter().position(|c| {
            let device = c.pointer("/leave/device/member");
            device == Some(&"phone".into())
        })
    };
    run.until("the phone's leave", |l| left(l).is_some());
    let left = left(&run).unwrap();
    if returns {
        std::fs::remove_file(run.files.hold("phone")).unwrap();
        run.programs[2] = run.join("phone");
        let joined =
            |c: &serde_json::Value| c.pointer("/join/offer/device/member") == Some(&"phone".into());
        run.until("the phone's join", |l| {
            l.files.ledger()[left..].iter().any(joined)
        });
    }
    std::fs::remove_file(run.files.hold("laptop")).unwrap();
    run.end().unwrap();
    let rollouts = run.files.steps("rollout");
    let ran = |item: u64| -> Vec<&(u64, String, usize)> {
        rollouts.iter().filter(|s| s.0 == item).collect()
    };
    println!(
        "the phone left holding {held}, the laptop in {through}; the phone's last {its:?}; after \
         the leave the laptop ran {} and the phone {}",
        rollouts
            .iter()
            .filter(|s| s.1 == "laptop" && s.2 > left)
            .count(),
        rollouts
            .iter()
            .filter(|s| s.1 == "phone" && s.2 > left)
            .count(),
    );
    // The item it held has no step of the phone's, and was made once, after its leave.
    let made = ran(held);
    assert!(made.len() == 1 && made[0].2 > left, "item {held}: {made:?}");
    // The laptop's rollout went through the leave: one step, written after it.
    let went = ran(through);
    assert!(
        went.len() == 1 && went[0].2 > left,
        "item {through}: {went:?}"
    );
    // No item run since the kill was run twice, but the one whose result the phone had to send.
    for (item, member, line) in &rollouts {
        assert!(
            *line < killed || its.contains(item) || ran(*item).len() == 1,
            "item {item}, run by {member} after the kill: {:?}",
            ran(*item)
        );
    }
    // The learner ran on: begun once, its steps one after another.
    let said = run.programs[0].all_said().join("\n");
    let begun = "runs `learn` of the job `loop`, the learner";
    assert_eq!(said.matches(begun).count(), 1, "{said}");
    let learned: Vec<u64> = run.files.steps("learn").iter().map(|s| s.0).collect();
    assert_eq!(learned, (0..steps as u64).collect::<Vec<_>>());
    // Each item's rollout one result, taken by one step.
    let ledger = run.files.ledger();
    let mut results: Vec<u64> = (ledger.iter())
        .filter_map(|c| c.get("result"))
        .filter(|r| r["part"] == "rollout")
        .map(|r| r["item"].as_u64().unwrap())
        .collect();
    results.sort();
    let mut taken: Vec<u64> = (ledger.iter())
        .filter_map(|c| c.pointer("/step/took")?.as_array())
        .flatten()
        .map(|i| i.as_u64().unwrap())
        .collect();
    taken.sort();
    let items: Vec<u64> = (0..(K * steps) as u64).collect();
    assert_eq!((&results, &taken), (&items, &items));
    // The report tells the same from the ledger alone, which has no line of the item held.
    let lines = run.report();
    let went: Vec<&serde_json::Value> = lines.iter().filter_map(|l| l.get("went")).collect();
    let how: Vec<&str> = went.iter().map(|w| w["how"].as_str().unwrap()).collect();
    let expected = ["left", "joined again"];
    assert_eq!(how, expected[..1 + usize::from(returns)], "{went:#?}");
    let lost = &went[0]["in_flight"];
    assert_eq!(lost.as_array().unwrap().len(), 1, "{went:#?}");
    assert_eq!(
        (&lost[0]["item"], &lost[0]["or_another_s"]),
        (&held.into(), &false.into()),
        "{went:#?}"
    );
    for w in &went {
        for none in ["made_before", "of_the_others"] {
            assert_eq!(w[none], serde_json::json!([]), "{went:#?}");
        }
    }
    let summary = lines.iter().find_map(|l| l.get("summary")).unwrap();
    assert_eq!(summary["conditions"]["5"]["holds"], true, "{summary:#}");
}

#[test]
fn a_member_killed_in_a_rollout_costs_that_rollout_alone() {
    a_member_killed_in_a_rollout("killed", 12, false);
}

#[test]
fn a_member_killed_in_a_rollout_and_started_again_costs_no_more() {
    a_member_killed_in_a_rollout("returns", 60, true);
}
