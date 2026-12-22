//! M-2's loop end to end, in a pool of two members, each running this crate's program with one
//! device of the build's backend: the workstation, which coordinates, and the laptop. The policy
//! is the small Qwen2-shaped decoder dash-models' tests hold to transformers', in f32, with a
//! tokenizer of its ids word by word (`pool::tiny` in the program's own tests, written again
//! here), so that it needs no download. `prepare` writes the run's files, the door submits them,
//! and `report` reads the finished run's ledger and the learner's results.
//!
//! What is held: the job is done; every item's rollout is taken once and in one learner step,
//! none older than the bound, its version and seed in the ledger and the learner's row naming the
//! same; each version given each member once at most; each pair of devices' gaps, the learner's
//! log-probabilities under the rollout's version against the rollout's own, within the decoder's
//! tolerance on one side in f32; and the report's lines hold together.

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

use mag_by::{Backend, Description, DeviceId, Dtype, Member, Offer, Peer, Start, Tolerance, Trust};
use mag_mar::issue::Authority;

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

/// The pool's files in a directory of their own, removed when dropped.
struct Files {
    dir: PathBuf,
    authority: Authority,
}

impl Files {
    fn new(test: &str) -> Files {
        let dir = std::env::temp_dir().join(format!("rollout-learn-{test}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Files {
            dir,
            authority: Authority::new(1).unwrap(),
        }
    }

    fn path(&self, name: &str) -> String {
        self.dir.join(name).to_str().unwrap().into()
    }

    /// `member`'s start file: the pool of [`pool`], which `workstation` coordinates at
    /// `coordinator`, and `laptop` joins.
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
        let other = if member == "workstation" {
            "laptop"
        } else {
            "workstation"
        };
        let start = Start {
            member: member.into(),
            listen: Some(listen.into()),
            pool: pool(),
            authority: self.authority.certificate().into(),
            peers: vec![Peer {
                member: other.into(),
                address: (member != "workstation").then(|| coordinator.into()),
            }],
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

    /// The ledger's entries, after its header, every line whole.
    fn ledger(&self) -> Vec<serde_json::Value> {
        let text = std::fs::read_to_string(self.dir.join("ledger.jsonl")).unwrap_or_default();
        (text.lines().skip(1))
            .filter_map(|l| serde_json::from_str(l).ok())
            .collect()
    }
}

impl Drop for Files {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// `workstation` and `laptop`, one device of the build's backend each, of 1 GiB.
fn pool() -> Description {
    let member = |name: &str| Member {
        name: name.into(),
        trust: Trust::Owner,
        give_back_seconds: 10.0,
        units: None,
        fetch_bytes_per_second: None,
    };
    let offer = |member: &str| Offer {
        device: DeviceId {
            member: member.into(),
            index: 0,
        },
        backend: BACKEND,
        memory_bytes: 1 << 30,
        tolerances: vec![Tolerance::F32],
        dtypes: vec![Dtype::F32],
        costs: vec![],
    };
    Description {
        at: 0.0,
        members: vec![member("workstation"), member("laptop")],
        offers: vec![offer("workstation"), offer("laptop")],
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
    fn start(start: &Path) -> Program {
        let mut child = Command::new(PROGRAM)
            .env("MAG_START", start)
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

#[test]
fn a_run_of_the_loop_holds_to_m2_s_checks() {
    let files = Files::new("loop");
    let (snapshot, train) = tiny(&files.dir, 5);
    let run = files.dir.join("run");
    let (k, stale, steps) = (K.to_string(), STALE.to_string(), STEPS.to_string());
    let (code, said, out) = program(
        None,
        &[
            "prepare",
            run.to_str().unwrap(),
            snapshot.to_str().unwrap(),
            train.to_str().unwrap(),
            "--k",
            &k,
            "--stale",
            &stale,
            "--steps",
            &steps,
            "--group",
            "4",
            "--max-new",
            "8",
            "--positions",
            "64",
            "--dtype",
            "f32",
            "--rank",
            "4",
            "--alpha",
            "8",
            "--rate",
            "1e-2",
            "--seed",
            "3",
            "--job",
            "loop",
        ],
    );
    assert_eq!(code, Some(0), "{said}");
    println!("{out}");
    let at = free_address();
    let start = files.start("workstation", &at, &at);
    let laptop_start = files.start("laptop", "127.0.0.1:0", &at);
    let mut workstation = Program::start(&start);
    workstation.says("serves the door");
    let mut laptop = Program::start(&laptop_start);
    laptop.says("joined the pool");
    let submit = std::fs::read_to_string(run.join("submit.args")).unwrap();
    let mut args = vec!["door", "submit"];
    args.extend(submit.lines());
    let (code, said, _) = program(Some(&start), &args);
    assert_eq!(code, Some(0), "{said}");
    let limit = Instant::now() + Duration::from_secs(300);
    loop {
        let ledger = files.ledger();
        if (ledger.iter()).any(|e| e.pointer("/change/done/job") == Some(&"loop".into())) {
            break;
        }
        if let Some(failed) = ledger.iter().find_map(|e| e.pointer("/change/failed")) {
            panic!("the loop failed: {failed:#}");
        }
        if Instant::now() > limit {
            let said = [workstation.all_said().to_vec(), laptop.all_said().to_vec()];
            panic!("not done in 300 s: {said:#?}");
        }
        thread::sleep(Duration::from_millis(100));
    }
    let results = files.dir.join("results");
    let (code, said, _) = program(
        Some(&start),
        &["door", "result", "loop", results.to_str().unwrap()],
    );
    assert_eq!(code, Some(0), "{said}");
    let ledger = files.dir.join("ledger.jsonl");
    let (code, table, out) = program(
        None,
        &[
            "report",
            ledger.to_str().unwrap(),
            results.to_str().unwrap(),
        ],
    );
    println!("{table}");
    assert_eq!(code, Some(0), "{table}\n{out}");
    let lines: Vec<serde_json::Value> = out
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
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
    let versions = (files.ledger().iter())
        .filter_map(|e| {
            e.pointer("/change/weights/version")
                .and_then(|v| v.as_u64())
        })
        .collect::<Vec<_>>();
    assert_eq!(versions, (1..=STEPS as u64).collect::<Vec<_>>());
}
