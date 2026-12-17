//! The inference job end to end, in a pool of two members, each running this crate's program with
//! one device of the build's backend and a copy of `resnet18`: the copies share the job's items,
//! each item's result is counted once, and each is, bit for bit, the logits `dash-models`' own
//! forward gives for that item on the same backend, run alone in this process.
//!
//! The first test runs on a ResNet-18 drawn from a seed, as safetensors, over small random
//! images: it needs no network, and runs in the workflow. The second runs on torchvision's
//! published checkpoint, the `.pth` as downloaded, and is ignored by default, as dash-models'
//! own checkpoint tests are; it needs `resnet18-f37072fd.pth` at `DASH_TORCHVISION` (default:
//! torch hub's cache, `~/.cache/torch/hub/checkpoints/`) and torchvision's preprocessing of the
//! Samoyed, `input_1x3x224x224.f32`, at `DASH_FIXTURES` (default: the repository's `fixtures/`):
//!
//!     curl -LO https://download.pytorch.org/models/resnet18-f37072fd.pth
//!     cargo test --release -p machine-list-infer --features flex -- --include-ignored

#![cfg(all(
    unix,
    any(feature = "flex", feature = "cuda", feature = "rocm", feature = "mlx")
))]

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use dash_mag::random::Rng;
use dash_mag::{DType, Tensor};
use dash_models::resnet::{Depth, ResNet};
use mag_by::{Backend, Description, DeviceId, Dtype, Member, Offer, Peer, Start, Tolerance, Trust};
use mag_mar::issue::Authority;

use machine_list_infer::{CLASSES, UNIT, item};

/// The program, as a member and as the door's command.
const PROGRAM: &str = env!("CARGO_BIN_EXE_machine-list-infer");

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

/// The pool's files in a directory of their own, removed when dropped.
struct Files {
    dir: PathBuf,
    authority: Authority,
    /// What each device offers: 1 GiB, or less, for a job that must be divided.
    memory: u64,
}

impl Files {
    fn new(test: &str) -> Files {
        let dir =
            std::env::temp_dir().join(format!("machine-list-infer-{test}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Files {
            dir,
            authority: Authority::new(1).unwrap(),
            memory: 1 << 30,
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
            pool: pool(self.memory),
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

    /// The ledger's entries, after its header.
    fn ledger(&self) -> Vec<serde_json::Value> {
        std::fs::read_to_string(self.dir.join("ledger.jsonl"))
            .unwrap()
            .lines()
            .skip(1)
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }
}

impl Drop for Files {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// `workstation` and `laptop`, one device of the build's backend each, each offering `memory`.
fn pool(memory: u64) -> Description {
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
        memory_bytes: memory,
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

/// A member's program, running, its standard error read a line at a time. Killed if dropped
/// still running.
struct Program {
    child: Child,
    lines: mpsc::Receiver<String>,
    said: Vec<String>,
}

impl Program {
    fn start(start: &Path) -> Program {
        let mut child = Command::new(PROGRAM)
            .env("MAG_START", start)
            // f32 products kept out of TF32, as dash-mag asks: the bits are what this process
            // works out.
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
        if self.said.iter().any(|l| l.contains(what)) {
            return;
        }
        let limit = Instant::now() + Duration::from_secs(60);
        loop {
            match self
                .lines
                .recv_timeout(limit.saturating_duration_since(Instant::now()))
            {
                Ok(line) => {
                    let found = line.contains(what);
                    self.said.push(line);
                    if found {
                        return;
                    }
                }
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

    /// SIGTERM, and whether it then exits 0.
    fn terminate(&mut self) -> bool {
        // SAFETY: kill(2) on the child this test started and has not waited for.
        assert_eq!(
            unsafe { libc::kill(self.child.id() as libc::pid_t, libc::SIGTERM) },
            0
        );
        let limit = Instant::now() + Duration::from_secs(60);
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                return status.success();
            }
            assert!(Instant::now() < limit, "still running: {:#?}", self.said);
            thread::sleep(Duration::from_millis(5));
        }
    }
}

impl Drop for Program {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// The door's command: its exit status, what it said on standard error, and its answer.
fn door(start: &Path, args: &[&str]) -> (Option<i32>, String, String) {
    let out = Command::new(PROGRAM)
        .arg("door")
        .args(args)
        .env("MAG_START", start)
        .stdin(Stdio::null())
        .output()
        .unwrap();
    (
        out.status.code(),
        String::from_utf8(out.stderr).unwrap(),
        String::from_utf8(out.stdout).unwrap(),
    )
}

/// A tensor's elements' bits.
fn bits(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|e| u32::from_le_bytes([e[0], e[1], e[2], e[3]]))
        .collect()
}

/// The logits the model gives `image` in this process, alone: `dash-models`' forward.
fn forward(model: &ResNet, image: &[f32], shape: [usize; 4]) -> Vec<u32> {
    let bytes: Vec<u8> = image.iter().flat_map(|v| v.to_le_bytes()).collect();
    let x = Tensor::from_bytes(&bytes, &shape, DType::F32).unwrap();
    let logits = model.forward(&x).unwrap().remove(0);
    assert_eq!(logits.shape(), [shape[0], CLASSES]);
    bits(&logits.to_bytes().unwrap())
}

/// Item `i`'s logits from the pool, `got`, are `want` bit for bit; or which of them are not.
fn same_bits(i: usize, got: &[u32], want: &[u32]) {
    assert_eq!(got.len(), want.len(), "item {i}");
    let differ: Vec<usize> = (0..got.len()).filter(|&k| got[k] != want[k]).collect();
    if let Some(&k) = differ.first() {
        panic!(
            "item {i}: {} of {} logits differ, the first at {k}: {} from the pool, {} alone",
            differ.len(),
            got.len(),
            f32::from_bits(got[k]),
            f32::from_bits(want[k])
        );
    }
}

/// What a run of the job gave: each item's logits' bits, and the member each result was counted
/// from.
struct Ran {
    logits: Vec<Vec<u32>>,
    by: BTreeMap<u64, String>,
    /// How many times the coordinator gave a batch to each device.
    gifts: BTreeMap<String, usize>,
    /// The steps each member ran, as the ledger has them.
    steps: BTreeMap<String, usize>,
}

/// The job `job` of `resnet18` holding the weight `weight`, over `images` each of `shape`, run in
/// a pool of two members, each one device and a copy; checked to have two copies and each item's
/// result counted once.
fn run(files: &Files, job: &str, weight: &Path, images: &[Vec<f32>], shape: [usize; 4]) -> Ran {
    let at = free_address();
    let start = files.start("workstation", &at, &at);
    let laptop_start = files.start("laptop", "127.0.0.1:0", &at);
    let mut workstation = Program::start(&start);
    workstation.says("serves the door");
    let mut laptop = Program::start(&laptop_start);
    laptop.says("joined the pool");

    let mut args = vec!["submit".to_string()];
    let items = files.dir.join("items");
    std::fs::create_dir_all(&items).unwrap();
    for (i, image) in images.iter().enumerate() {
        let file = items.join(format!("{i:05}.safetensors"));
        std::fs::write(&file, item::file(&shape, image)).unwrap();
        args.extend([
            "--item".into(),
            "images".into(),
            file.to_str().unwrap().into(),
        ]);
    }
    let weight_bytes = std::fs::read(weight).unwrap();
    let item_bytes = (shape.iter().product::<usize>() * 4) as u64;
    let graph =
        machine_list_infer::graph(job, &machine_list_infer::blob(&weight_bytes), item_bytes);
    let graph_file = files.dir.join(format!("{job}.json"));
    std::fs::write(&graph_file, serde_json::to_string_pretty(&graph).unwrap()).unwrap();
    args.insert(1, graph_file.to_str().unwrap().into());
    args.extend(["--weight".into(), weight.to_str().unwrap().into()]);
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (code, said, answer) = door(&start, &args);
    assert_eq!(code, Some(0), "{said}");
    let answer: serde_json::Value = serde_json::from_str(&answer).unwrap();
    let copies = answer
        .pointer("/submitted/arrangement/places/0/copies")
        .and_then(|c| c.as_array())
        .unwrap_or_else(|| panic!("{answer:#}"));
    assert_eq!(copies.len(), 2, "a copy on each member: {answer:#}");

    let results = files.dir.join(format!("results-{job}"));
    let limit = Instant::now() + Duration::from_secs(600);
    loop {
        let (code, said, _) = door(&start, &["result", job, results.to_str().unwrap()]);
        if code == Some(0) {
            break;
        }
        assert!(matches!(code, Some(4) | Some(5)), "{said}");
        assert!(!said.contains("` failed: "), "{said}");
        assert!(
            Instant::now() < limit,
            "not done in time: {said}\n{:#?}\n{:#?}",
            workstation.all_said(),
            laptop.all_said()
        );
        thread::sleep(Duration::from_millis(50));
    }
    let logits = (0..images.len())
        .map(|i| {
            let file = std::fs::read(results.join(format!("{UNIT}-{i}.safetensors"))).unwrap();
            let tensors = safetensors::SafeTensors::deserialize(&file).unwrap();
            let t = tensors.tensor(UNIT).unwrap();
            assert_eq!(t.shape(), [shape[0], CLASSES], "item {i}");
            bits(t.data())
        })
        .collect();

    // Each item's result counted once.
    let counted: Vec<(u64, String)> = files
        .ledger()
        .iter()
        .filter_map(|e| e.pointer("/change/result"))
        .filter(|r| r["job"] == job)
        .map(|r| {
            (
                r["item"].as_u64().unwrap(),
                r["member"].as_str().unwrap().into(),
            )
        })
        .collect();
    let by: BTreeMap<u64, String> = counted.iter().cloned().collect();
    assert_eq!(counted.len(), images.len(), "{counted:?}");
    assert_eq!(
        by.keys().copied().collect::<Vec<_>>(),
        (0..images.len() as u64).collect::<Vec<_>>()
    );
    let mut steps = BTreeMap::new();
    for step in (files.ledger().iter())
        .filter_map(|e| e.pointer("/change/step"))
        .filter(|s| s["job"] == job)
    {
        *steps
            .entry(step["device"]["member"].as_str().unwrap().into())
            .or_insert(0) += 1;
    }
    let mut gifts = BTreeMap::new();
    for device in ["workstation/0", "laptop/0"] {
        let given = format!("gives `{UNIT}` of `{job}` on {device}");
        let n = (workstation.all_said().iter())
            .filter(|l| l.contains(&given))
            .count();
        gifts.insert(device.to_string(), n);
    }
    assert!(laptop.terminate(), "{:#?}", laptop.all_said());
    assert!(workstation.terminate(), "{:#?}", workstation.all_said());
    Ran {
        logits,
        by,
        gifts,
        steps,
    }
}

/// Item `i` of `n` values, from the seed: from -2 to 2, about the range of a normalised image.
fn image(seed: u64, n: usize) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    (0..n).map(|_| rng.range(-2.0, 2.0) as f32).collect()
}

#[test]
fn two_copies_share_the_items_and_each_result_is_the_models_own_bit_for_bit() {
    let files = Files::new("drawn");
    let model = ResNet::init(Depth::R18, &[CLASSES], &mut Rng::new(18)).unwrap();
    let weight = files.dir.join("resnet18.safetensors");
    std::fs::write(&weight, model.to_safetensors().unwrap()).unwrap();
    // Small images: ResNet pools whatever is left of them at the end.
    let shape = [1, 3, 32, 32];
    let n: usize = 24;
    let images: Vec<Vec<f32>> = (0..n)
        .map(|i| image(1000 + i as u64, 3 * 32 * 32))
        .collect();
    let ran = run(&files, "drawn", &weight, &images, shape);
    for (i, image) in images.iter().enumerate() {
        same_bits(i, &ran.logits[i], &forward(&model, image, shape));
    }
    // The copies shared the items, not ran them twice: each copy's results are a quarter of
    // them at least, the two copies being as fast as each other; and the steps run twice, by a
    // copy taking over at the end what the other holds, are a quarter at most.
    let mut counted = BTreeMap::<&str, usize>::new();
    for member in ran.by.values() {
        *counted.entry(member).or_default() += 1;
    }
    println!(
        "results counted by member {counted:?}; steps run {:?}; batches given {:?}",
        ran.steps, ran.gifts
    );
    for member in ["workstation", "laptop"] {
        let share = counted.get(member).copied().unwrap_or(0);
        assert!(4 * share >= n, "{member}'s results: {counted:?}");
    }
    let twice = ran.steps.values().sum::<usize>() - n;
    assert!(4 * twice <= n, "{twice} steps run twice: {:?}", ran.steps);
    for (device, gifts) in &ran.gifts {
        assert!(*gifts > 1, "{device} was given {gifts} batches");
    }
}

/// ResNet-18 as a chain of ten parts, one piece each, every part holding only its piece's tensors,
/// in a pool whose two devices each offer less than the chain's predicted memory and more than
/// half of it: the loop divides the chain between them, the edge at the division crosses from
/// one member to the other as a host value, and each item's logits are, bit for bit, the whole
/// model's run alone in this process. The offers are what the loop is told: set here to force a
/// division, nothing limits what either member allocates.
#[test]
fn a_chain_no_device_holds_is_divided_between_two_and_gives_the_models_logits_bit_for_bit() {
    use dash_models::resnet::Piece;
    use machine_list_infer::chain;

    let mut files = Files::new("chain");
    let model = ResNet::init(Depth::R18, &[CLASSES], &mut Rng::new(18)).unwrap();
    let shape = [1usize, 3, 32, 32];
    let item = [1u64, 32, 32];
    let mut weights: Vec<(Piece, mag_by::Blob)> = Vec::new();
    let mut paths: Vec<PathBuf> = Vec::new();
    for piece in Depth::R18.pieces() {
        let bytes = model.piece(piece).unwrap().to_safetensors().unwrap();
        let path = files
            .dir
            .join(format!("{}.safetensors", chain::part(piece)));
        std::fs::write(&path, &bytes).unwrap();
        weights.push((piece, machine_list_infer::blob(&bytes)));
        paths.push(path);
    }
    let graph = chain::graph("deep", &weights, item);
    let needs: Vec<u64> = (graph["parts"].as_array().unwrap().iter())
        .map(|p| p["memory_bytes"].as_u64().unwrap())
        .collect();
    let whole: u64 = needs.iter().sum();
    // Less than the whole chain, more than half of it and its largest part.
    files.memory = (whole / 2 + needs.iter().max().unwrap()).min(whole - 1);
    assert!(files.memory < whole);

    let at = free_address();
    let start = files.start("workstation", &at, &at);
    let laptop_start = files.start("laptop", "127.0.0.1:0", &at);
    let mut workstation = Program::start(&start);
    workstation.says("serves the door");
    let mut laptop = Program::start(&laptop_start);
    laptop.says("joined the pool");

    let n = 6;
    let images: Vec<Vec<f32>> = (0..n)
        .map(|i| image(2000 + i as u64, 3 * 32 * 32))
        .collect();
    let graph_file = files.dir.join("deep.json");
    std::fs::write(&graph_file, serde_json::to_string_pretty(&graph).unwrap()).unwrap();
    let mut args = vec!["submit".to_string(), graph_file.to_str().unwrap().into()];
    let items = files.dir.join("items");
    std::fs::create_dir_all(&items).unwrap();
    for (i, image) in images.iter().enumerate() {
        let file = items.join(format!("{i:05}.safetensors"));
        std::fs::write(&file, item::file(&shape, image)).unwrap();
        args.extend([
            "--item".into(),
            "images".into(),
            file.to_str().unwrap().into(),
        ]);
    }
    for path in &paths {
        args.extend(["--weight".into(), path.to_str().unwrap().into()]);
    }
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (code, said, answer) = door(&start, &args);
    assert_eq!(code, Some(0), "{said}");
    let answer: serde_json::Value = serde_json::from_str(&answer).unwrap();
    let places = answer
        .pointer("/submitted/arrangement/places")
        .and_then(|p| p.as_array())
        .unwrap_or_else(|| panic!("{answer:#}"))
        .clone();
    let members: std::collections::BTreeSet<&str> = (places.iter())
        .map(|p| {
            p.pointer("/on/member")
                .and_then(|m| m.as_str())
                .unwrap_or_else(|| panic!("{p}"))
        })
        .collect();
    assert_eq!(members.len(), 2, "divided between the two: {places:#?}");
    // Each member's run of parts is one stretch of the chain.
    let changes = places.windows(2).filter(|w| w[0] != w[1]).count();
    assert_eq!(changes, 1, "{places:#?}");

    let results = files.dir.join("results-deep");
    let limit = Instant::now() + Duration::from_secs(600);
    loop {
        let (code, said, _) = door(&start, &["result", "deep", results.to_str().unwrap()]);
        if code == Some(0) {
            break;
        }
        assert!(matches!(code, Some(4) | Some(5)), "{said}");
        assert!(!said.contains("` failed: "), "{said}");
        assert!(
            Instant::now() < limit,
            "not done in time: {said}\n{:#?}\n{:#?}",
            workstation.all_said(),
            laptop.all_said()
        );
        thread::sleep(Duration::from_millis(50));
    }
    for (i, image) in images.iter().enumerate() {
        let file = std::fs::read(results.join(format!("heads-{i}.safetensors"))).unwrap();
        let tensors = safetensors::SafeTensors::deserialize(&file).unwrap();
        let t = tensors.tensor("heads").unwrap();
        assert_eq!(t.shape(), [1, CLASSES], "item {i}");
        same_bits(i, &bits(t.data()), &forward(&model, image, shape));
    }
    // Each item's result counted once, and each part's steps on the member it was placed on.
    let ledger = files.ledger();
    let counted = (ledger.iter())
        .filter_map(|e| e.pointer("/change/result"))
        .filter(|r| r["job"] == "deep")
        .count();
    assert_eq!(counted, n);
    let stepped: std::collections::BTreeSet<&str> = (ledger.iter())
        .filter_map(|e| e.pointer("/change/step"))
        .filter(|s| s["job"] == "deep")
        .map(|s| s["device"]["member"].as_str().unwrap())
        .collect();
    assert_eq!(stepped, members);
    assert!(laptop.terminate(), "{:#?}", laptop.all_said());
    assert!(workstation.terminate(), "{:#?}", workstation.all_said());
}

/// `DASH_TORCHVISION`, or torch hub's cache.
fn checkpoints() -> PathBuf {
    std::env::var("DASH_TORCHVISION")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let home = std::env::var("HOME").expect("HOME unset; set DASH_TORCHVISION");
            PathBuf::from(home).join(".cache/torch/hub/checkpoints")
        })
}

/// `DASH_FIXTURES`, or the repository's `fixtures/`.
fn fixtures() -> PathBuf {
    std::env::var("DASH_FIXTURES")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../fixtures"))
}

fn read_f32(path: &Path) -> Vec<f32> {
    let raw = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Samoyed, in ImageNet's classes.
const SAMOYED: usize = 258;

fn top1(bits: &[u32]) -> usize {
    let logits: Vec<f32> = bits.iter().map(|&b| f32::from_bits(b)).collect();
    (0..logits.len())
        .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
        .unwrap()
}

#[test]
#[ignore = "needs torchvision's ResNet-18 checkpoint and the Samoyed's recorded input"]
fn torchvisions_checkpoint_as_published_runs_in_the_pool() {
    let files = Files::new("torchvision");
    let weight = checkpoints().join("resnet18-f37072fd.pth");
    // Read here as dash-models' own tests read it, not through the unit's code.
    let bytes = dash_models::pytorch::to_safetensors(&weight, None, &[(r"^fc\.", "heads.0.")])
        .unwrap_or_else(|e| panic!("{e}"));
    let model = ResNet::from_safetensors(Depth::R18, &[CLASSES], &bytes).unwrap();
    let dog = read_f32(&fixtures().join("input_1x3x224x224.f32"));
    let mirrored: Vec<f32> = dog
        .chunks_exact(224)
        .flat_map(|row| row.iter().rev().copied())
        .collect();
    let shape = [1, 3, 224, 224];
    let mut images = vec![dog, mirrored];
    images.extend((0..4).map(|i| image(2000 + i, 3 * 224 * 224)));
    let ran = run(&files, "torchvision", &weight, &images, shape);
    for (i, image) in images.iter().enumerate() {
        same_bits(i, &ran.logits[i], &forward(&model, image, shape));
    }
    assert_eq!(top1(&ran.logits[0]), SAMOYED);
    assert_eq!(top1(&ran.logits[1]), SAMOYED);
}

#[test]
#[ignore = "needs the Samoyed's JPEG and torchvision's preprocessing of it"]
fn an_image_is_made_the_item_torchvisions_transform_makes() {
    let jpeg = std::fs::read(fixtures().join("dog.jpg")).unwrap();
    let made = item::from_jpeg(&jpeg).unwrap();
    let torch = read_f32(&fixtures().join("input_1x3x224x224.f32"));
    assert_eq!(made.len(), torch.len());
    // Decoding is the one step not the same: zune-jpeg and libjpeg-turbo a few levels apart on
    // some pixels, as dash-image's own test bounds it, in the channel of the smallest std.
    let bound = 3.0 / 255.0 / 0.224;
    let worst = made
        .iter()
        .zip(&torch)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(worst <= bound, "{worst} > {bound}");
}
