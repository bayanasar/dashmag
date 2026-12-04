//! A member built for a backend (`flex`, `cuda`, `rocm` or `mlx`) as it starts: it runs on one
//! device, of its backend, the one its start file lists for it, and refuses any other list before
//! it touches a device or begins a ledger. Each member here is the coordinator of a pool of its
//! own, on loopback.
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

/// More memory than any device holds: what the backend reports of a card is less.
const PLENTY: u64 = 1 << 50;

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

    /// The start file of `workstation`, the coordinator of a pool of its own, which lists
    /// `devices` for it, each an index and a backend. Its path.
    fn start(&self, devices: &[(u32, Backend)]) -> PathBuf {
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
                tolerances: vec![Tolerance::F32],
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
            Some(value) => command.env("CUBECL_CUDA_TF32", value),
            None => command.env_remove("CUBECL_CUDA_TF32"),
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
        let limit = Instant::now() + Duration::from_secs(60);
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

    /// Its exit status, once it ends, failing the test after a minute; with all it said.
    fn ends(&mut self) -> ExitStatus {
        let limit = Instant::now() + Duration::from_secs(60);
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                while let Ok(line) = self.lines.recv_timeout(Duration::from_secs(1)) {
                    self.said.push(line);
                }
                return status;
            }
            if Instant::now() > limit {
                let _ = self.child.kill();
                panic!("still running after a minute; it said {:#?}", self.said);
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
             it runs on one device, so a machine's second card is a second member",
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

/// Flex and MLX have one device, 0, and refuse to choose another. (CUDA and ROCm see the cards
/// the machine has, which these tests do not know.)
#[cfg(not(any(feature = "cuda", feature = "rocm")))]
#[test]
fn a_device_its_backend_does_not_have_is_refused_as_it_starts() {
    let files = Files::new("index");
    let program = Program::start(&files.start(&[(1, BACKEND)]), Some("0"));
    program.refuses(
        &files,
        "workstation/1 is refused by its backend: use_device: ",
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
