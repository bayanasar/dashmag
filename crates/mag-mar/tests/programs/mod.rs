//! What the tests of programs of one's own share: a pool's files in a directory of its own, a
//! member's program started and read, and the door's command. Each such test runs without
//! libtest's harness, so that its binary is also a member program carrying units of its own: run
//! with [`AS_MEMBER`] set, it is `mag_mar::program` with them ([`main`]).

#![allow(dead_code)] // Each test binary uses its own share of these.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitCode, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use mag_by::{Backend, Description, DeviceId, Dtype, Member, Offer, Peer, Start, Tolerance, Trust};
use mag_mar::issue::Authority;
use mag_mar::unit::Registry;

/// How long a test waits for what must come before it says that it never did. It is no claim
/// about time: the machine the tests run on may hold a program still for seconds, on the CPU or
/// in a sync, so a test that says when something comes asks the ledger or the programs' own
/// words, or holds the step before it. It is longer than every limit the programs keep
/// themselves, the longest the door's 60 s, so that one that gives up says so first.
pub const HUNG: Duration = Duration::from_secs(120);

/// Set in the environment of a test's binary started as a member's program.
pub const AS_MEMBER: &str = "MAG_MAR_TEST_PROGRAM";

/// Set in the environment of a member's program: the file that holds its units' steps, those that
/// call [`step_ends`]. While it is there, as many of them may end as it has bytes, those that
/// ended before counted ([`Files::let_end`]); where it is not there, or not set, none is held. So
/// a test acts among a member's steps without a race against them.
pub const TURNS: &str = "MAG_MAR_TEST_TURNS";

/// A unit's step come to its end: it waits here for as long as [`TURNS`] holds it.
pub fn step_ends() {
    /// The steps that have come here in this program, held or not.
    static CAME: AtomicU64 = AtomicU64::new(0);
    let step = CAME.fetch_add(1, Ordering::Relaxed) + 1;
    let Some(turns) = std::env::var_os(TURNS) else {
        return;
    };
    while std::fs::metadata(&turns).is_ok_and(|held| held.len() < step) {
        thread::sleep(Duration::from_millis(1));
    }
}

/// The backend this build's members run on, as `mag-mar` takes them: `cuda` over `rocm` over Flex,
/// and MLX on macOS. A member built for a backend takes only a device of it, so the pool offers
/// these; a member built without one takes what is listed.
pub const BACKEND: Backend = if cfg!(target_os = "macos") {
    Backend::Mlx
} else if cfg!(feature = "cuda") {
    Backend::Cuda
} else if cfg!(feature = "rocm") {
    Backend::Rocm
} else {
    Backend::Flex
};

/// The test binary's `main`: the member program carrying `units` when started as one, and
/// otherwise the `tests` its arguments choose ([`Chosen`]). An argument it does not know ends it
/// with 2, saying which, so that a run never passes by running nothing.
pub fn main(units: fn() -> Registry, tests: &[(&str, fn())]) -> ExitCode {
    if std::env::var_os(AS_MEMBER).is_some() {
        return mag_mar::program(units());
    }
    let chosen = match Chosen::from(std::env::args().skip(1)) {
        Ok(chosen) => chosen,
        Err(why) => {
            eprintln!("error: {why}");
            return ExitCode::from(2);
        }
    };
    let names: Vec<&str> = tests.iter().map(|(name, _)| *name).collect();
    if chosen.list {
        for name in chosen.of(&names) {
            println!("{name}: test");
        }
        return ExitCode::SUCCESS;
    }
    let run: Vec<&(&str, fn())> = tests
        .iter()
        .filter(|(name, _)| chosen.of(&names).contains(name))
        .collect();
    println!("\nrunning {} tests", run.len());
    for (name, test) in run {
        test();
        println!("test {name} ... ok");
    }
    println!();
    ExitCode::SUCCESS
}

/// What the arguments `cargo test` hands a test binary choose, read as libtest reads the few of
/// them in use: names to filter by, `--skip NAME`, `--exact`, `--list`, and `--test-threads N`,
/// `--nocapture` and `--quiet`, which change nothing here, the tests running one after another
/// and saying what they say.
#[derive(Debug, Default, PartialEq)]
pub struct Chosen {
    pub filters: Vec<String>,
    pub skip: Vec<String>,
    pub exact: bool,
    pub list: bool,
}

impl Chosen {
    /// Read from `args`, or why not: a flag not known, or one without the value it takes.
    pub fn from(args: impl IntoIterator<Item = String>) -> Result<Chosen, String> {
        let mut chosen = Chosen::default();
        let mut args = args.into_iter();
        while let Some(arg) = args.next() {
            let (flag, inline) = match arg.split_once('=') {
                Some((flag, value)) if flag.starts_with("--") => (flag, Some(value.to_string())),
                _ => (arg.as_str(), None),
            };
            let mut value = |flag: &str| {
                inline
                    .clone()
                    .or_else(|| args.next())
                    .ok_or_else(|| format!("`{flag}` takes a value"))
            };
            match flag {
                "--skip" => chosen.skip.push(value(flag)?),
                "--test-threads" => {
                    let n = value(flag)?;
                    n.parse::<usize>()
                        .map_err(|_| format!("`--test-threads` takes a number, not `{n}`"))?;
                }
                "--exact" | "--list" | "--nocapture" | "--quiet" | "-q" if inline.is_some() => {
                    return Err(format!("`{flag}` takes no value"));
                }
                "--exact" => chosen.exact = true,
                "--list" => chosen.list = true,
                "--nocapture" | "--quiet" | "-q" => {}
                _ if arg.starts_with('-') => return Err(format!("`{arg}` is not known here")),
                _ => chosen.filters.push(arg),
            }
        }
        Ok(chosen)
    }

    /// Those of `names` chosen: each a filter matches (all, if none is given) and no `--skip`
    /// does, a name matching when it holds the filter, or with `--exact` when it is the filter.
    pub fn of<'a>(&self, names: &[&'a str]) -> Vec<&'a str> {
        let matches = |name: &str, f: &String| {
            if self.exact {
                name == f
            } else {
                name.contains(f.as_str())
            }
        };
        names
            .iter()
            .copied()
            .filter(|name| self.filters.is_empty() || self.filters.iter().any(|f| matches(name, f)))
            .filter(|name| !self.skip.iter().any(|f| matches(name, f)))
            .collect()
    }
}

/// The pool's files in a directory of their own, removed when dropped.
pub struct Files {
    pub dir: PathBuf,
    authority: Authority,
}

impl Files {
    /// For the test `test` of the binary `binary`.
    pub fn new(binary: &str, test: &str) -> Files {
        Files::under(&std::env::temp_dir(), binary, test)
    }

    fn under(base: &Path, binary: &str, test: &str) -> Files {
        let dir = base.join(format!("mag-mar-{binary}-{test}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Files {
            dir,
            authority: Authority::new(1).unwrap(),
        }
    }

    pub fn path(&self, name: &str) -> String {
        self.dir.join(name).to_str().unwrap().into()
    }

    /// The file that holds the steps of `member`'s program ([`TURNS`]).
    pub fn turns(&self, member: &str) -> String {
        self.path(&format!("turns-{member}"))
    }

    /// Lets `more` steps of `member`'s units end, past those it let before: from the first time
    /// on, no other does ([`TURNS`]).
    pub fn let_end(&self, member: &str, more: usize) {
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.turns(member))
            .unwrap()
            .write_all(&vec![b'.'; more])
            .unwrap();
    }

    /// Lets every step of `member`'s units end from now on.
    pub fn let_all_end(&self, member: &str) {
        std::fs::remove_file(self.turns(member)).unwrap();
    }

    /// `member`'s start file in the pool `pool`, which `workstation` coordinates and `laptop`
    /// joins: it listens at `listen`, dials the coordinator at `coordinator` if given, and keeps
    /// blobs in a state directory of its own. Its path.
    pub fn start(
        &self,
        pool: &Description,
        member: &str,
        listen: &str,
        coordinator: Option<&str>,
    ) -> PathBuf {
        let other = if member == "workstation" {
            "laptop"
        } else {
            "workstation"
        };
        self.start_among(pool, member, (listen, coordinator), &[other])
    }

    /// [`Files::start`], in a pool that `workstation` coordinates and `peers` join besides
    /// `member`: the coordinator at `coordinator`, if given, for the one of them it is, and no
    /// address for the rest, which the coordinator announces.
    pub fn start_among(
        &self,
        pool: &Description,
        member: &str,
        (listen, coordinator): (&str, Option<&str>),
        peers: &[&str],
    ) -> PathBuf {
        let issued = self.authority.issue(member, 1).unwrap();
        let (cert, key) = (format!("{member}.pem"), format!("{member}.key"));
        std::fs::write(self.dir.join(&cert), &issued.certificate).unwrap();
        std::fs::write(self.dir.join(&key), &issued.key).unwrap();
        std::fs::set_permissions(
            self.dir.join(&key),
            std::os::unix::fs::PermissionsExt::from_mode(0o600),
        )
        .unwrap();
        let start = Start {
            member: member.into(),
            listen: Some(listen.into()),
            pool: pool.clone(),
            authority: self.authority.certificate().into(),
            peers: (peers.iter())
                .map(|&other| Peer {
                    member: other.into(),
                    address: coordinator
                        .filter(|_| other == "workstation")
                        .map(String::from),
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

    /// `member`'s credentials, from a certificate of its own the pool's authority issues: for a
    /// test that speaks for a member, as a stand-in coordinator does.
    pub fn credentials(&self, member: &str) -> mag_mar::Credentials {
        let issued = self.authority.issue(member, 1).unwrap();
        mag_mar::Credentials::from_pem(
            member,
            self.authority.certificate(),
            &issued.certificate,
            &issued.key,
        )
        .unwrap()
    }

    /// Keeps the blob `bytes` in the store of `member`, whose program has started: it is not
    /// fetched when a job reads it there.
    pub fn keep(&self, member: &str, bytes: &[u8]) {
        let hash = mag_mar::store::hash_of(bytes);
        let blobs = self.dir.join(format!("state-{member}/blobs"));
        std::fs::write(blobs.join(hash.strip_prefix("sha256:").unwrap()), bytes).unwrap();
    }

    /// How many steps of `part` of `job` the ledger holds, by item.
    pub fn runs(&self, job: &str, part: &str) -> BTreeMap<u64, usize> {
        let mut runs = BTreeMap::new();
        for entry in self.ledger() {
            let step = entry.pointer("/change/step");
            if let Some(step) = step.filter(|s| s["job"] == job && s["part"] == part) {
                *runs.entry(step["item"].as_u64().unwrap()).or_default() += 1;
            }
        }
        runs
    }

    /// Waits until the ledger holds `n` steps of `part` of `job`, whichever items they are of.
    pub fn ran(&self, job: &str, part: &str, n: usize) {
        let limit = Instant::now() + HUNG;
        loop {
            let runs = self.runs(job, part);
            if runs.values().sum::<usize>() >= n {
                return;
            }
            assert!(Instant::now() < limit, "{n} steps never ran: {runs:?}");
            thread::sleep(Duration::from_millis(20));
        }
    }

    /// A safetensors file of the one `f32` tensor `name` of `values`, in the directory.
    pub fn f32_file(&self, file: &str, name: &str, values: &[f32]) -> PathBuf {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let view = safetensors::tensor::TensorView::new(
            safetensors::Dtype::F32,
            vec![values.len()],
            &bytes,
        )
        .unwrap();
        let data = safetensors::serialize([(name, view)], None).unwrap();
        let path = self.dir.join(file);
        std::fs::write(&path, data).unwrap();
        path
    }

    /// The ledger's entries, after its header, every line whole. A read may land while the
    /// coordinator writes a line, between its bytes and its newline, as the tests that poll the
    /// ledger read it: a last line cut short is read again until it is whole, and the test fails
    /// only if it never is, as a line the coordinator left so would be.
    pub fn ledger(&self) -> Vec<serde_json::Value> {
        let limit = Instant::now() + HUNG;
        loop {
            let text = std::fs::read_to_string(self.dir.join("ledger.jsonl")).unwrap();
            let lines: Vec<&str> = text.lines().skip(1).collect();
            let read: Result<Vec<serde_json::Value>, _> =
                lines.iter().map(|l| serde_json::from_str(l)).collect();
            match read {
                Ok(entries) => return entries,
                // Only the last line may be cut short, and only while no newline ends it.
                Err(e) if !text.ends_with('\n') => assert!(
                    Instant::now() < limit,
                    "a last line left cut short ({e}): {text}"
                ),
                Err(e) => panic!("a ledger line is not JSON ({e}): {text}"),
            }
            thread::sleep(Duration::from_millis(10));
        }
    }
}

impl Drop for Files {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// The pool `workstation` coordinates and `laptop` joins, one device of the build's [`BACKEND`]
/// each, the workstation's of `workstation_memory` bytes and the laptop's of 1 GiB, every member
/// trusted at `owner`.
pub fn pool(workstation_memory: u64) -> Description {
    let member = |name: &str| Member {
        name: name.into(),
        trust: Trust::Owner,
        give_back_seconds: 10.0,
        units: None,
        fetch_bytes_per_second: None,
    };
    let offer = |member: &str, memory_bytes: u64| Offer {
        device: DeviceId {
            member: member.into(),
            index: 0,
        },
        backend: BACKEND,
        memory_bytes,
        tolerances: vec![Tolerance::F32],
        dtypes: vec![Dtype::F32],
        costs: vec![],
    };
    Description {
        at: 0.0,
        members: vec![member("workstation"), member("laptop")],
        offers: vec![
            offer("workstation", workstation_memory),
            offer("laptop", 1 << 30),
        ],
        jobs: vec![],
        formats: vec![],
    }
}

/// `pool`, each of its members given so long to give a device back that none is taken as gone,
/// nor cuts itself off, before a test that waits for it has failed ([`HUNG`]): half that time is
/// the silence that cuts a member off.
pub fn patient(mut pool: Description) -> Description {
    for member in &mut pool.members {
        member.give_back_seconds = 2.0 * HUNG.as_secs_f64();
    }
    pool
}

/// A loopback address whose port no one listened on a moment ago: one a coordinator started again
/// takes again, so that its members dial it where they dialled it before. The port is below those
/// Linux and macOS give a socket that asks for any (from 32768 and from 49152), which another
/// test, or any connection made on the machine, could be given before the coordinator takes it.
pub fn free_address() -> String {
    use std::sync::atomic::{AtomicU32, Ordering};
    const PORTS: std::ops::Range<u32> = 20_000..32_000;
    static NEXT: AtomicU32 = AtomicU32::new(0);
    for _ in PORTS {
        let nth = std::process::id()
            .wrapping_mul(97)
            .wrapping_add(NEXT.fetch_add(1, Ordering::SeqCst));
        let at = format!(
            "127.0.0.1:{}",
            PORTS.start + nth % (PORTS.end - PORTS.start)
        );
        if std::net::TcpListener::bind(&at).is_ok() {
            return at;
        }
    }
    panic!("no port of {PORTS:?} is free");
}

/// An address on loopback that passes each connection on to `to`, the coordinator's, byte for
/// byte both ways, but the second it takes, which it closes unanswered. A member program started
/// with it as the coordinator's address opens its control channel first and its probe channel
/// second (`mag_by::PROBE`): its probe fails, it joins stating no fetch rate, and the pool prices
/// its fetches at its estimate, as a case reckoned in that estimate needs. A probe on loopback
/// states a rate of a gigabyte a second or so, which no weight a test can afford makes slow.
/// Every other channel, a dial again or a fetch, goes through.
pub fn without_probe(to: &str) -> String {
    use std::net::{Shutdown, TcpListener, TcpStream};
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let at = listener.local_addr().unwrap().to_string();
    let to = to.to_string();
    let pass = |mut from: TcpStream, mut to: TcpStream| {
        thread::spawn(move || {
            let _ = std::io::copy(&mut from, &mut to);
            let _ = to.shutdown(Shutdown::Write);
        });
    };
    thread::spawn(move || {
        for (n, taken) in listener.incoming().enumerate() {
            let Ok(member) = taken else { continue };
            if n == 1 {
                drop(member);
                continue;
            }
            let Ok(coordinator) = TcpStream::connect(&to) else {
                continue;
            };
            let (Ok(m), Ok(c)) = (member.try_clone(), coordinator.try_clone()) else {
                continue;
            };
            pass(member, coordinator);
            pass(c, m);
        }
    });
    at
}

/// An address on loopback that passes each connection on to the coordinator, byte for byte both
/// ways, but holds what a member sends on every one after its first two, which are its control
/// channel's and its probe's ([`without_probe`]), until it is let go. So the member's words are
/// heard and the coordinator's come to it, while its results are all on their way. Its asks for
/// blobs are held too: it must have what it reads already ([`Files::keep`]).
pub struct HeldUp {
    pub at: String,
    held: Arc<AtomicBool>,
}

impl HeldUp {
    /// To the coordinator at `to`, holding from now on.
    pub fn to(to: &str) -> HeldUp {
        use std::net::{Shutdown, TcpListener, TcpStream};
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let at = listener.local_addr().unwrap().to_string();
        let to = to.to_string();
        let held = Arc::new(AtomicBool::new(true));
        let holds = held.clone();
        let pass = |mut from: TcpStream, mut to: TcpStream, held: Option<Arc<AtomicBool>>| {
            thread::spawn(move || {
                while held.as_ref().is_some_and(|h| h.load(Ordering::SeqCst)) {
                    thread::sleep(Duration::from_millis(5));
                }
                let _ = std::io::copy(&mut from, &mut to);
                let _ = to.shutdown(Shutdown::Write);
            });
        };
        thread::spawn(move || {
            for (n, taken) in listener.incoming().enumerate() {
                let Ok(member) = taken else { continue };
                let Ok(coordinator) = TcpStream::connect(&to) else {
                    continue;
                };
                let (Ok(m), Ok(c)) = (member.try_clone(), coordinator.try_clone()) else {
                    continue;
                };
                pass(member, coordinator, (n > 1).then(|| holds.clone()));
                pass(c, m, None);
            }
        });
        HeldUp { at, held }
    }

    /// Passes on what it held, and all that comes from now on.
    pub fn lets_go(&self) {
        self.held.store(false, Ordering::SeqCst);
    }
}

/// A member's program, running, its standard error read a line at a time. Killed if dropped
/// still running.
pub struct Program {
    child: Child,
    lines: mpsc::Receiver<String>,
    pub said: Vec<String>,
}

impl Program {
    /// `mag-mar`'s own binary, or, `own`, this test's binary as the program of one's own, each
    /// with `env` in its environment besides.
    pub fn start(start: &Path, own: bool, env: &[(&str, &str)]) -> Program {
        let mut command = if own {
            let mut command = Command::new(std::env::current_exe().unwrap());
            command.env(AS_MEMBER, "1");
            command
        } else {
            Command::new(env!("CARGO_BIN_EXE_mag-mar"))
        };
        let mut child = command
            .envs(env.iter().copied())
            .env("MAG_START", start)
            // f32 products kept out of TF32 on CUDA and on MLX: a unit's bits are what the
            // tests work out.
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

    /// Waits for a line that holds `what`, and returns it.
    pub fn says(&mut self, what: &str) -> String {
        if let Some(line) = self.said.iter().find(|l| l.contains(what)) {
            return line.clone();
        }
        let limit = Instant::now() + HUNG;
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

    /// Waits until it has said `times` lines that hold `what`.
    pub fn says_times(&mut self, what: &str, times: usize) {
        let limit = Instant::now() + HUNG;
        while self.said.iter().filter(|l| l.contains(what)).count() < times {
            let left = limit.saturating_duration_since(Instant::now());
            match self.lines.recv_timeout(left) {
                Ok(line) => self.said.push(line),
                Err(_) => panic!("not {times} lines with `{what}`; it said {:#?}", self.said),
            }
        }
    }

    /// Every line it has said so far, those not yet read among them.
    pub fn all_said(&mut self) -> &[String] {
        while let Ok(line) = self.lines.try_recv() {
            self.said.push(line);
        }
        &self.said
    }

    /// SIGTERM, and its exit status once it ends.
    pub fn terminate(&mut self) -> ExitStatus {
        // SAFETY: kill(2) on the child this test started and has not waited for.
        assert_eq!(
            unsafe { libc::kill(self.child.id() as libc::pid_t, libc::SIGTERM) },
            0
        );
        let limit = Instant::now() + HUNG;
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                return status;
            }
            assert!(Instant::now() < limit, "still running: {:#?}", self.said);
            thread::sleep(Duration::from_millis(5));
        }
    }

    /// `signal` sent to it: SIGSTOP to make it silent, its connections open, as a member whose
    /// machine stalls; SIGCONT to have it heard again.
    pub fn signal(&self, signal: libc::c_int) {
        // SAFETY: kill(2) on the child this test started and has not waited for.
        assert_eq!(
            unsafe { libc::kill(self.child.id() as libc::pid_t, signal) },
            0
        );
    }

    /// SIGKILL: no notice, nothing more written.
    pub fn kill(&mut self) {
        self.child.kill().unwrap();
        self.child.wait().unwrap();
    }
}

impl Drop for Program {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// The door's command, `mag-mar door ARGS`: its exit status, what it said on standard error,
/// and its answer, on standard output.
pub fn door(start: &Path, args: &[&str]) -> (Option<i32>, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_mag-mar"))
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

pub fn path(p: &Path) -> String {
    p.to_str().unwrap().to_string()
}

/// The graph of the job `job`: `split`, a part of the unit `unit` and `sum`, over the input
/// `numbers` of `elements` `f32`s an item, the part named as its unit is. Written in the
/// directory; its path.
pub fn graph(files: &Files, job: &str, unit: &str, elements: usize) -> PathBuf {
    let part = |name: &str| {
        serde_json::json!({
            "name": name,
            "unit": { "name": name, "version": 1 },
            "mark": "atomic",
            "step": "item",
            "memory_bytes": 1 << 20,
            "weights": [],
            "tolerance": "f32"
        })
    };
    let edge = |from: &str, to: &str| serde_json::json!({ "from": from, "to": to, "dtype": "f32", "bytes": elements * 4 });
    let graph = serde_json::json!({
        "format": "mag-graph",
        "version": 2,
        "job": { "name": job, "priority": 1 },
        "inputs": [{ "name": "numbers", "bytes": elements * 4, "keep": "site" }],
        "parts": [part("split"), part(unit), part("sum")],
        "chains": [],
        "edges": [
            edge("numbers", "split"),
            edge("split", unit),
            edge(unit, "sum"),
            { "from": "sum", "dtype": "f32", "bytes": 4 }
        ]
    });
    let text = serde_json::to_string_pretty(&graph).unwrap();
    mag_by::Graph::from_json(&text).unwrap();
    let file = files.dir.join(format!("{job}.json"));
    std::fs::write(&file, text).unwrap();
    file
}

/// Submits `graph` at the door of `start`, with `items`, each a list of numbers, as its input's
/// items: as [`door`] answers.
pub fn submit(
    files: &Files,
    start: &Path,
    graph: &Path,
    items: &[Vec<f32>],
) -> (Option<i32>, String, String) {
    let mut args = vec!["submit".to_string(), path(graph)];
    for (i, values) in items.iter().enumerate() {
        let stem = graph.file_stem().unwrap().to_str().unwrap();
        let file = files.f32_file(&format!("{stem}-item{i}"), "item", values);
        args.extend(["--item".into(), "numbers".into(), path(&file)]);
    }
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    door(start, &args)
}

/// Waits for `job` to be done, writes its results out at the door of `start`, and returns each
/// item's sum, in item order.
pub fn results(files: &Files, start: &Path, job: &str, items: usize) -> Vec<f32> {
    let dir = files.dir.join(format!("results-{job}"));
    let limit = Instant::now() + HUNG;
    loop {
        let (code, said, _) = door(start, &["result", job, &path(&dir)]);
        if code == Some(0) {
            break;
        }
        assert!(matches!(code, Some(4) | Some(5)), "{said}");
        assert!(Instant::now() < limit, "not done after {HUNG:?}: {said}");
        thread::sleep(Duration::from_millis(50));
    }
    (0..items)
        .map(|i| {
            let file = std::fs::read(dir.join(format!("sum-{i}.safetensors"))).unwrap();
            let tensors = safetensors::SafeTensors::deserialize(&file).unwrap();
            let sum = tensors.tensor("sum").unwrap();
            f32::from_le_bytes(sum.data().try_into().unwrap())
        })
        .collect()
}
