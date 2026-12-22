//! A member built for a backend (`flex`, `cuda`, `rocm` or `mlx`) as it starts: it runs on one
//! device, of its backend, the one its start file lists for it, and refuses any other list before
//! it touches a device or begins a ledger; and a job of units over tensors, handed in at the door
//! with its items and weights, runs on that device to its results. Each member here is the
//! coordinator of a pool of its own, on loopback.
//!
//! The member program's other tests (`tests/member.rs`) run in a build without a backend, whose
//! members offer what is listed: their pool gives the server two devices.

#![cfg(all(
    unix,
    any(feature = "flex", feature = "cuda", feature = "rocm", feature = "mlx")
))]

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use mag_by::{Backend, Description, DeviceId, Dtype, Member, Offer, Start, Tolerance, Trust};
use mag_mar::issue::Authority;

/// The backend this build runs on, as `mag-mar` takes them: `cuda` over `rocm` over Flex, and MLX
/// on macOS.
const BACKEND: Backend = if cfg!(target_os = "macos") {
    Backend::Mlx
} else if cfg!(feature = "cuda") {
    Backend::Cuda
} else if cfg!(feature = "rocm") {
    Backend::Rocm
} else {
    Backend::Flex
};

/// Another backend than the build's.
const OTHER: Backend = if matches!(BACKEND, Backend::Flex) {
    Backend::Cuda
} else {
    Backend::Flex
};

/// The switch that keeps f32 products out of TF32 on the build's backend, `0` keeping them in f32:
/// MLX's on macOS, and CUDA's (with dash-mag's patch of cubecl-cuda) elsewhere, where Flex and ROCm
/// read none.
const TF32_SWITCH: &str = if cfg!(target_os = "macos") {
    "MLX_ENABLE_TF32"
} else {
    "CUBECL_CUDA_TF32"
};

/// More memory than any device holds: what the backend reports of a card is less.
const PLENTY: u64 = 1 << 50;

/// How long a test waits for what must come before it says that it never did: no claim about
/// time, the machine the tests run on holding a program still for seconds at times.
const HUNG: Duration = Duration::from_secs(120);

/// The pool's files in a directory of their own.
struct Files {
    dir: PathBuf,
}

impl Files {
    fn new(test: &str) -> Files {
        let dir =
            std::env::temp_dir().join(format!("mag-mar-backend-{test}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Files { dir }
    }

    fn ledger(&self) -> PathBuf {
        self.dir.join("ledger.jsonl")
    }

    /// The ledger's entries, after its header, those written whole: a line the coordinator is
    /// writing as it is read, which no newline ends yet, is left out.
    fn entries(&self) -> Vec<serde_json::Value> {
        let text = std::fs::read_to_string(self.ledger()).unwrap();
        let whole = &text[..text.rfind('\n').map_or(0, |end| end + 1)];
        (whole.lines().skip(1))
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    /// The start file of `workstation`, the coordinator of a pool of its own, which lists
    /// `devices` for it, each an index and a backend, with the tolerance `f32`. Its path.
    fn start(&self, devices: &[(u32, Backend)]) -> PathBuf {
        self.start_with(devices, &[Tolerance::F32])
    }

    /// [`Files::start`], each device listed with `tolerances`.
    fn start_with(&self, devices: &[(u32, Backend)], tolerances: &[Tolerance]) -> PathBuf {
        let authority = Authority::new(1).unwrap();
        let issued = authority.issue("workstation", 1).unwrap();
        let (cert, key) = (self.dir.join("cert.pem"), self.dir.join("cert.key"));
        std::fs::write(&cert, &issued.certificate).unwrap();
        std::fs::write(&key, &issued.key).unwrap();
        std::fs::set_permissions(&key, std::os::unix::fs::PermissionsExt::from_mode(0o600))
            .unwrap();
        let path = |p: &Path| p.to_str().unwrap().to_string();
        let offers = devices
            .iter()
            .map(|&(index, backend)| Offer {
                device: DeviceId {
                    member: "workstation".into(),
                    index,
                },
                backend,
                memory_bytes: PLENTY,
                tolerances: tolerances.to_vec(),
                dtypes: vec![Dtype::F32],
                costs: vec![],
            })
            .collect();
        let start = Start {
            member: "workstation".into(),
            listen: Some("127.0.0.1:0".into()),
            pool: Description {
                at: 0.0,
                members: vec![Member {
                    name: "workstation".into(),
                    trust: Trust::Owner,
                    give_back_seconds: 10.0,
                    units: None,
                    fetch_bytes_per_second: None,
                }],
                offers,
                jobs: vec![],
                formats: vec![],
            },
            authority: authority.certificate().into(),
            peers: vec![],
            coordinator: "workstation".into(),
            ledger: path(&self.ledger()),
            door: path(&self.dir.join("door.sock")),
            idle_seconds: 900.0,
            certificate_file: path(&cert),
            key_file: path(&key),
            state_directory: None,
        };
        let file = self.dir.join("start.json");
        std::fs::write(&file, start.to_json()).unwrap();
        file
    }

    /// [`Files::start`], with a state directory, in which the coordinator keeps what is handed in
    /// at the door and the results.
    fn start_keeping(&self, devices: &[(u32, Backend)]) -> PathBuf {
        let file = self.start(devices);
        let mut start = Start::from_json(&std::fs::read_to_string(&file).unwrap()).unwrap();
        start.state_directory = Some(self.dir.join("state").to_str().unwrap().into());
        std::fs::write(&file, start.to_json()).unwrap();
        file
    }

    /// A safetensors file of the one `f32` tensor `name`, of `shape`, at `file` in the directory:
    /// its path, and its bytes.
    fn f32_file(
        &self,
        file: &str,
        name: &str,
        shape: &[usize],
        values: &[f32],
    ) -> (PathBuf, Vec<u8>) {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let view =
            safetensors::tensor::TensorView::new(safetensors::Dtype::F32, shape.to_vec(), &bytes)
                .unwrap();
        let data = safetensors::serialize([(name, view)], None).unwrap();
        let path = self.dir.join(file);
        std::fs::write(&path, &data).unwrap();
        (path, data)
    }
}

impl Drop for Files {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// The member program, running, its standard error read a line at a time. Killed if dropped
/// still running.
struct Program {
    child: Child,
    lines: mpsc::Receiver<String>,
    said: Vec<String>,
}

impl Program {
    fn start(start: &Path, tf32: Option<&str>) -> Program {
        let mut command = Command::new(env!("CARGO_BIN_EXE_mag-mar"));
        command.env("MAG_START", start);
        match tf32 {
            Some(value) => command.env(TF32_SWITCH, value),
            None => command.env_remove(TF32_SWITCH),
        };
        let mut child = command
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

    /// Waits for a line that holds `what`, and returns it.
    fn says(&mut self, what: &str) -> String {
        let limit = Instant::now() + HUNG;
        if let Some(line) = self.said.iter().find(|l| l.contains(what)) {
            return line.clone();
        }
        loop {
            let left = limit.saturating_duration_since(Instant::now());
            match self.lines.recv_timeout(left) {
                Ok(line) => {
                    self.said.push(line.clone());
                    if line.contains(what) {
                        return line;
                    }
                }
                Err(_) => panic!("no line with `{what}`; it said {:#?}", self.said),
            }
        }
    }

    /// Its exit status, once it ends, failing the test after [`HUNG`]; with all it said.
    fn ends(&mut self) -> ExitStatus {
        let limit = Instant::now() + HUNG;
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                while let Ok(line) = self.lines.recv_timeout(Duration::from_secs(1)) {
                    self.said.push(line);
                }
                return status;
            }
            if Instant::now() > limit {
                let _ = self.child.kill();
                panic!("still running after {HUNG:?}; it said {:#?}", self.said);
            }
            thread::sleep(Duration::from_millis(5));
        }
    }

    fn terminate(&mut self) -> ExitStatus {
        // SAFETY: kill(2) on the child this test started and has not waited for.
        assert_eq!(
            unsafe { libc::kill(self.child.id() as libc::pid_t, libc::SIGTERM) },
            0
        );
        self.ends()
    }

    /// Ends with exit 2, saying `why`, before it binds its address or begins a ledger.
    fn refuses(mut self, files: &Files, why: &str) {
        let status = self.ends();
        assert_eq!(status.code(), Some(2), "{:#?}", self.said);
        let line = self.said.iter().find(|l| l.contains(why));
        let line = line.unwrap_or_else(|| panic!("no line with `{why}`: {:#?}", self.said));
        assert!(line.starts_with("mag-mar: "), "{line}");
        assert!(
            !self.said.iter().any(|l| l.contains("answers at")),
            "{:#?}",
            self.said
        );
        assert!(!files.ledger().exists(), "a ledger was begun");
    }
}

impl Drop for Program {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// A backend's name, as the pool file writes it.
fn name(backend: Backend) -> &'static str {
    match backend {
        Backend::Cuda => "cuda",
        Backend::Rocm => "rocm",
        Backend::Mlx => "mlx",
        Backend::Flex => "flex",
    }
}

#[test]
fn a_member_runs_on_the_one_device_listed_for_it_and_offers_no_more_than_it_reports() {
    let files = Files::new("one");
    let mut program = Program::start(&files.start(&[(0, BACKEND)]), Some("0"));
    let line = program.says("runs its units over tensors on ");
    assert!(
        line.contains(", its device workstation/0, which reports "),
        "{line}"
    );
    program.says("serves the door");
    // The offer the coordinator wrote to its ledger as its own device joined: no more memory than
    // the backend reports of the device, where it reports any.
    let reported: Option<u64> = line
        .split("which reports ")
        .nth(1)
        .and_then(|r| r.strip_suffix(" bytes"))
        .map(|bytes| bytes.parse().unwrap());
    assert_eq!(reported.is_none(), BACKEND == Backend::Flex, "{line}");
    let ledger = mag_by::Ledger::from_lines(&std::fs::read_to_string(files.ledger()).unwrap())
        .unwrap()
        .ledger;
    let offered: Vec<(DeviceId, u64)> = ledger
        .offers
        .iter()
        .map(|o| (o.device.clone(), o.memory_bytes))
        .collect();
    let device = DeviceId {
        member: "workstation".into(),
        index: 0,
    };
    assert_eq!(offered, [(device, reported.unwrap_or(PLENTY))]);
    assert!(program.terminate().success(), "{:#?}", program.said);
}

#[test]
fn a_second_device_listed_for_the_member_is_refused_as_it_starts() {
    let files = Files::new("second");
    let program = Program::start(&files.start(&[(0, BACKEND), (1, BACKEND)]), Some("0"));
    program.refuses(
        &files,
        &format!(
            "2 devices are listed for this member (workstation/0, workstation/1): built for {}, \
             it runs on one device, so each other device of the machine is a member of its own: \
             a CPU a member built with flex, a second card a member that sees its own card by \
             CUDA_VISIBLE_DEVICES or HIP_VISIBLE_DEVICES",
            name(BACKEND)
        ),
    );
}

#[test]
fn a_device_of_another_backend_is_refused_as_it_starts() {
    let files = Files::new("other");
    let program = Program::start(&files.start(&[(0, OTHER)]), Some("0"));
    program.refuses(
        &files,
        &format!(
            "workstation/0 is listed as a {} device, and this member is built for {}",
            name(OTHER),
            name(BACKEND)
        ),
    );
}

/// Flex and MLX have one device, 0, and refuse to choose another; CUDA and ROCm refuse an index
/// past the cards the process sees, and none here has 64.
#[test]
fn a_device_its_backend_does_not_have_is_refused_as_it_starts() {
    let index = if cfg!(any(feature = "cuda", feature = "rocm")) {
        63
    } else {
        1
    };
    let files = Files::new("index");
    let program = Program::start(&files.start(&[(index, BACKEND)]), Some("0"));
    program.refuses(
        &files,
        &format!("workstation/{index} is refused by its backend: use_device: "),
    );
}

/// With `CUBECL_CUDA_TF32` unset, CUDA refuses the member's first tensor on a card that would run
/// f32 products in TF32, and so the member, as it starts, rather than the first part placed on it.
/// On a card of compute capability 8.0 or later.
#[cfg(feature = "cuda")]
#[test]
fn a_card_that_would_run_f32_products_in_tf32_is_refused_as_it_starts() {
    let files = Files::new("tf32");
    let program = Program::start(&files.start(&[(0, BACKEND)]), None);
    program.refuses(
        &files,
        "workstation/0 is refused by its backend: this device would run f32 matmuls in TF32",
    );
}

/// With TF32 taken as wanted (`1`, on CUDA `CUBECL_CUDA_TF32` and on MLX `MLX_ENABLE_TF32`, whose
/// default it is), a device that runs f32 products in TF32 and is listed with `f32` or `exact`,
/// which TF32 does not meet, is refused as it starts, saying the two ways out. On CUDA a card of
/// compute capability 8.0 or later; on MLX any GPU, as dash-mag cannot tell which have TF32.
#[cfg(any(feature = "cuda", target_os = "macos"))]
#[test]
fn a_device_in_tf32_listed_with_f32_or_exact_is_refused_as_it_starts() {
    let way_out = if cfg!(target_os = "macos") {
        "with MLX_ENABLE_TF32=0"
    } else {
        "with CUBECL_CUDA_TF32=0, under dash-mag's patch of cubecl-cuda"
    };
    for (test, tolerances, named) in [
        ("tf32-f32", vec![Tolerance::F32], "f32"),
        (
            "tf32-exact",
            vec![Tolerance::Exact, Tolerance::Bf16],
            "exact",
        ),
        (
            "tf32-both",
            vec![Tolerance::Exact, Tolerance::Bf16, Tolerance::F32],
            "exact and f32",
        ),
    ] {
        let files = Files::new(test);
        let start = files.start_with(&[(0, BACKEND)], &tolerances);
        Program::start(&start, Some("1")).refuses(
            &files,
            &format!(
                "workstation/0 runs f32 products in TF32, and is listed with {named}, which TF32 \
                 does not meet: list neither for it, or start the member {way_out}"
            ),
        );
    }
}

/// Listed with neither `f32` nor `exact`, a device in TF32 is taken, and the member says, as it
/// starts, that it runs f32 products in TF32; with the switch at `0`, it says nothing of TF32.
#[cfg(any(feature = "cuda", target_os = "macos"))]
#[test]
fn a_device_in_tf32_listed_with_neither_starts_and_says_so() {
    for (switch, says) in [("1", true), ("0", false)] {
        let files = Files::new(&format!("tf32-bf16-{switch}"));
        let start = files.start_with(&[(0, BACKEND)], &[Tolerance::Bf16]);
        let mut program = Program::start(&start, Some(switch));
        let line = program.says("runs its units over tensors on ");
        assert_eq!(line.contains("runs f32 products in TF32"), says, "{line}");
        program.says("serves the door");
        assert!(program.terminate().success(), "{:#?}", program.said);
    }
}

/// What `mag-mar door ARGS` did, run with `MAG_START` naming `start`: its exit status, and what it
/// said on standard error.
fn door(start: &Path, args: &[&str]) -> (Option<i32>, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_mag-mar"))
        .arg("door")
        .args(args)
        .env("MAG_START", start)
        .stdin(Stdio::null())
        .output()
        .unwrap();
    (out.status.code(), String::from_utf8(out.stderr).unwrap())
}

/// The MLP's two layers: `W`, its rows, and `b`, each of small integers.
const W1: [[i64; 4]; 3] = [[1, -2, 3, 0], [-1, 2, 1, -3], [2, 0, -1, 1]];
const B1: [i64; 3] = [1, -2, 0];
const W2: [[i64; 3]; 2] = [[2, -1, 1], [-3, 1, 2]];
const B2: [i64; 2] = [-1, 3];
/// Items, each of 8 elements, and how many.
const ELEMENTS: usize = 8;
const ITEMS: usize = 5;

/// Item `i`'s elements, small integers. No two of the five items are alike, nor are their
/// results, so that a result written for another item is seen.
fn item(i: usize) -> Vec<i64> {
    (0..ELEMENTS)
        .map(|j| ((7 * i + 5 * j) % 11) as i64 - 5)
        .collect()
}

/// Item `i`'s result, worked out in integers: `split` to two rows of 4, each through `linear`
/// (`W1`, `B1`), `relu` and `linear` (`W2`, `B2`), and `sum` over both rows' outputs.
fn expected(i: usize) -> i64 {
    let linear = |x: &[i64], w: &[&[i64]], b: &[i64]| -> Vec<i64> {
        w.iter()
            .zip(b)
            .map(|(row, b)| row.iter().zip(x).map(|(w, x)| w * x).sum::<i64>() + b)
            .collect()
    };
    let w1: Vec<&[i64]> = W1.iter().map(|r| r.as_slice()).collect();
    let w2: Vec<&[i64]> = W2.iter().map(|r| r.as_slice()).collect();
    item(i)
        .chunks(ELEMENTS / 2)
        .map(|row| {
            let hidden: Vec<i64> = linear(row, &w1, &B1)
                .into_iter()
                .map(|h| h.max(0))
                .collect();
            linear(&hidden, &w2, &B2).iter().sum::<i64>()
        })
        .sum()
}

fn f32s(values: impl IntoIterator<Item = i64>) -> Vec<f32> {
    values.into_iter().map(|v| v as f32).collect()
}

/// Submits the MLP job, `split`, `linear`, `relu`, `linear` and `sum`, at the door of the member
/// started from `start`, with `items` items and its weights, and waits until it is done: where its
/// results are.
fn run_mlp(files: &Files, start: &Path, items: usize) -> PathBuf {
    let flat = |w: &[&[i64]]| f32s(w.iter().flat_map(|r| r.iter().copied()));
    let w1: Vec<&[i64]> = W1.iter().map(|r| r.as_slice()).collect();
    let w2: Vec<&[i64]> = W2.iter().map(|r| r.as_slice()).collect();
    let weights = [
        files.f32_file("w1", "w", &[3, 4], &flat(&w1)),
        files.f32_file("b1", "b", &[3], &f32s(B1)),
        files.f32_file("w2", "w", &[2, 3], &flat(&w2)),
        files.f32_file("b2", "b", &[2], &f32s(B2)),
    ];
    let blob = |(_, data): &(PathBuf, Vec<u8>)| {
        serde_json::json!({
            "hash": mag_mar::store::hash_of(data),
            "bytes": data.len(),
            "keep": "site"
        })
    };
    let part = |name: &str, unit: &str, weights: Vec<serde_json::Value>| {
        serde_json::json!({
            "name": name,
            "unit": { "name": unit, "version": 1 },
            "mark": "atomic",
            "step": "item",
            "memory_bytes": 1 << 20,
            "weights": weights,
            "tolerance": "f32"
        })
    };
    let edge = |from: &str, to: &str, elements: usize| {
        let bytes = elements * 4;
        serde_json::json!({ "from": from, "to": to, "dtype": "f32", "bytes": bytes })
    };
    let graph = serde_json::json!({
        "format": "mag-graph",
        "version": 2,
        "job": { "name": "mlp", "priority": 1 },
        "inputs": [{ "name": "numbers", "bytes": ELEMENTS * 4, "keep": "site" }],
        "parts": [
            part("split", "split", vec![]),
            part("layer1", "linear", vec![blob(&weights[0]), blob(&weights[1])]),
            part("relu", "relu", vec![]),
            part("layer2", "linear", vec![blob(&weights[2]), blob(&weights[3])]),
            part("sum", "sum", vec![]),
        ],
        "chains": [],
        "edges": [
            edge("numbers", "split", ELEMENTS),
            edge("split", "layer1", ELEMENTS),
            edge("layer1", "relu", 2 * 3),
            edge("relu", "layer2", 2 * 3),
            edge("layer2", "sum", 2 * 2),
            { "from": "sum", "dtype": "f32", "bytes": 4 }
        ]
    });
    let text = serde_json::to_string_pretty(&graph).unwrap();
    mag_by::Graph::from_json(&text).unwrap();
    let graph = files.dir.join("mlp.json");
    std::fs::write(&graph, text).unwrap();

    let path = |p: &Path| p.to_str().unwrap().to_string();
    let mut args = vec!["submit".to_string(), path(&graph)];
    for i in 0..items {
        let (file, _) = files.f32_file(&format!("item{i}"), "item", &[ELEMENTS], &f32s(item(i)));
        args.extend(["--item".into(), "numbers".into(), path(&file)]);
    }
    for (file, _) in &weights {
        args.extend(["--weight".into(), path(file)]);
    }
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (code, said) = door(start, &args);
    assert_eq!(code, Some(0), "{said}");

    // Asked for its results until it is done: refused (4) while it runs.
    let results = files.dir.join("results");
    let limit = Instant::now() + HUNG;
    loop {
        let (code, said) = door(start, &["result", "mlp", &path(&results)]);
        if code == Some(0) {
            break;
        }
        assert_eq!(code, Some(4), "{said}");
        assert!(said.contains("not done"), "{said}");
        assert!(Instant::now() < limit, "not done after {HUNG:?}: {said}");
        thread::sleep(Duration::from_millis(50));
    }
    results
}

/// A job of units over tensors, `split`, `linear`, `relu`, `linear` and `sum`, handed in at the
/// door with its items and its weights, runs on the member's one device, and its results come
/// back at the door: each the value worked out here in integers, bit for bit, and each in the
/// ledger once. Every element, product and sum is a small integer, exact in f32 on any backend.
/// The layers are of 4 inputs to 3 outputs and 3 to 2, so that a layer's output has another shape
/// than its input.
#[test]
fn a_job_of_units_over_tensors_handed_in_at_the_door_runs_to_its_results() {
    let files = Files::new("job");
    let start = files.start_keeping(&[(0, BACKEND)]);
    let mut program = Program::start(&start, Some("0"));
    program.says("serves the door");
    let results = run_mlp(&files, &start, ITEMS);
    for i in 0..ITEMS {
        let file = std::fs::read(results.join(format!("sum-{i}.safetensors"))).unwrap();
        let tensors = safetensors::SafeTensors::deserialize(&file).unwrap();
        let sum = tensors.tensor("sum").unwrap();
        assert_eq!(sum.dtype(), safetensors::Dtype::F32);
        assert_eq!(sum.shape(), [0usize; 0]);
        let got = f32::from_le_bytes(sum.data().try_into().unwrap());
        assert_eq!(
            got.to_bits(),
            (expected(i) as f32).to_bits(),
            "item {i}: {got}"
        );
    }
    let mut distinct: Vec<i64> = (0..ITEMS).map(expected).collect();
    distinct.sort();
    distinct.dedup();
    assert_eq!(
        distinct.len(),
        ITEMS,
        "two items' results alike: {distinct:?}"
    );
    let mut results: Vec<std::fs::DirEntry> = std::fs::read_dir(&results)
        .unwrap()
        .map(Result::unwrap)
        .collect();
    results.sort_by_key(|e| e.file_name());
    assert_eq!(results.len(), ITEMS);

    // The ledger counts each item's result once.
    let mut counted: Vec<(String, String, u64)> = files
        .entries()
        .iter()
        .filter_map(|entry| {
            let result = entry["change"].get("result")?;
            Some((
                result["job"].as_str().unwrap().to_string(),
                result["part"].as_str().unwrap().to_string(),
                result["item"].as_u64().unwrap(),
            ))
        })
        .collect();
    counted.sort();
    let each_once: Vec<(String, String, u64)> = (0..ITEMS as u64)
        .map(|i| ("mlp".into(), "sum".into(), i))
        .collect();
    assert_eq!(counted, each_once);
    assert!(program.terminate().success(), "{:#?}", program.said);
}

/// A runner leaves the work of a part that keeps its value on the device queued for the part after
/// it, and settles some items: the first is settled in none (it makes the kernels), the next
/// eight are, and then one in every 32 (the runner's `SETTLE_EVERY`). A step is settled where
/// nothing of the runner's was queued when it began and it waited for what it kept: in the MLP,
/// whose `linear` and `relu` keep their outputs on the device, every part's step is settled in a
/// settled item, and in another only `split`'s right after a settled item, when nothing is queued:
/// `sum` takes host values, and its input is brought back inside its step, which pays for what
/// the layers left queued.
#[test]
fn a_step_is_settled_in_a_settled_item_and_one_that_pays_for_queued_work_is_not() {
    let files = Files::new("settled");
    let start = files.start_keeping(&[(0, BACKEND)]);
    let mut program = Program::start(&start, Some("0"));
    program.says("serves the door");
    let items = 2 * 32 + 2;
    run_mlp(&files, &start, items);
    // A step is said apart from its item's result: the last can reach the ledger after the job is
    // done, so they are waited for.
    let limit = Instant::now() + HUNG;
    let mut steps: Vec<(u64, String, bool)> = loop {
        let steps: Vec<_> = files
            .entries()
            .iter()
            .filter_map(|entry| {
                let step = entry["change"].get("step")?;
                Some((
                    step["item"].as_u64().unwrap(),
                    step["part"].as_str().unwrap().to_string(),
                    // Written only when false.
                    step.get("settled").is_none_or(|s| s.as_bool().unwrap()),
                ))
            })
            .collect();
        if steps.len() >= 5 * items || Instant::now() > limit {
            break steps;
        }
        thread::sleep(Duration::from_millis(20));
    };
    steps.sort();
    assert_eq!(steps.len(), 5 * items, "{steps:?}");
    let settles = |item: u64| item >= 1 && (item <= 8 || item.is_multiple_of(32));
    for (item, part, settled) in &steps {
        // `split` takes and gives host values: after a settled item nothing is queued, and its
        // step is its own; after another, the layers' work is queued still.
        let own = settles(*item) || (part == "split" && *item >= 1 && settles(item - 1));
        assert_eq!(*settled, own, "item {item}, `{part}`");
    }
    // Between settled items, `sum` pays for what the layers left queued: not settled.
    assert!(steps.contains(&(12, "sum".into(), false)), "{steps:?}");
    assert!(program.terminate().success(), "{:#?}", program.said);
}

/// A member with no device listed for it touches none, and says so. It starts with
/// `CUBECL_CUDA_TF32` unset, so that on a CUDA card that would run f32 products in TF32 a device
/// touched anyway is refused and the member exits.
#[test]
fn a_member_with_no_device_listed_runs_no_unit_over_tensors() {
    let files = Files::new("none");
    let mut program = Program::start(&files.start(&[]), None);
    program.says("offers no device, so runs no unit over tensors");
    program.says("serves the door");
    assert!(program.terminate().success(), "{:#?}", program.said);
}
